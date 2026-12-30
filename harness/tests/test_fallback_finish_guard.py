"""Pure offline unittest & graph-replay smoke suite for Lỗi #3 (fallback finish guard)."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from openai import APITimeoutError

from harness.graph import build_agent_graph
from harness.models import build_model_roster
from harness.ratelimit import RateLimiter
from harness.tools import ToolResult
from harness.trajectory import TrajectoryLogger

ENV_MODELS = "vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-pro"


def _make_tc(tc_id: str, name: str, args: dict | str):
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return SimpleNamespace(id=tc_id, function=SimpleNamespace(name=name, arguments=raw))


def _make_finish_tc(tc_id: str = "fin_1", summary: str = "done"):
    return _make_tc(tc_id, "finish", {"summary": summary})


def _make_response(
    *,
    content: str = "",
    tool_calls=None,
    finish_reason: str = "tool_calls",
    response_id: str = "resp-1",
):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    return SimpleNamespace(id=response_id, choices=[choice], usage=usage)


def _initial_state(
    *,
    model_id: str = "vnptai-hackathon-2026/v-swift",
    short_name: str = "v-swift",
    prompt: str = "Process all vouchers and write /app/output/answer.json.",
) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": prompt},
        ],
        "step": 0,
        "done": False,
        "stop_reason": "",
        "last_prompt_tokens": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "tool_image_fallback": False,
        "reasoning_override": None,
        "active_model_id": model_id,
        "active_short_name": short_name,
        "active_tool_choice": "auto",
        "max_tokens_override": None,
        "text_only_retries": 0,
        "length_retries": 0,
    }


class _FakeExec:
    def __init__(self, *, gui_unchanged_count: int = 0) -> None:
        self._env = None
        self.inspected_files: set[str] = set()
        self.inspected_patterns: set[str] = set()
        self._gui_unchanged_left = gui_unchanged_count

    async def execute(self, name: str, raw_args: str, *, max_timeout_sec=None) -> ToolResult:
        _ = (raw_args, max_timeout_sec)
        if name == "finish":
            return ToolResult(text="done", is_finish=True)
        if name == "gui_act":
            if self._gui_unchanged_left > 0:
                self._gui_unchanged_left -= 1
                res = ToolResult(
                    text="gui_act unchanged",
                    image_data_uri="data:image/png;base64,AA==",
                    screen_changed=False,
                )
            else:
                res = ToolResult(
                    text="gui_act ok",
                    image_data_uri="data:image/png;base64,AA==",
                    screen_changed=True,
                )
            res.state_changing = True  # type: ignore[attr-defined]
            return res
        return ToolResult(text="ok")


class TestFallbackFinishGuard(unittest.IsolatedAsyncioTestCase):
    async def test_audit_guard_catches_rate_limit_wait_switch_to_swift(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        now = [1000.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )

        async def _llm_side_effect(**kwargs):
            idx = cm.call_count - 1
            if idx == 0:
                # Step 0: v-swift calls finish
                return _make_response(tool_calls=[_make_finish_tc("f0")], response_id="r0")
            if idx == 1:
                # Critic (v-pro) returns FAIL -> activates audit_patching_active, escalates state to v-pro
                # Saturate v-pro (>25s wait) so step 1 hits rate_limit_wait_switch to v-swift!
                limiter._records[900] = [now[0], 52_000, "pro", True]
                return _make_response(
                    content="VERDICT: FAIL\n1. Fix missing voucher updates.",
                    tool_calls=None,
                    finish_reason="stop",
                    response_id="c1",
                )
            if idx == 2:
                # Step 1: fallback v-swift tries to finish during active audit -> MUST be blocked by Audit guard!
                # Advance clock so v-pro is free for step 2.
                now[0] += 70.0
                return _make_response(tool_calls=[_make_finish_tc("f1")], response_id="r1")
            if idx == 3:
                # Step 2: v-pro verifies and calls finish
                return _make_response(tool_calls=[_make_finish_tc("f2")], response_id="r2")
            # Critic cycle 2 passes
            return _make_response(
                content="VERDICT: PASS\nok",
                tool_calls=None,
                finish_reason="stop",
                response_id="c2",
            )

        cm = AsyncMock(side_effect=_llm_side_effect)
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_FakeExec(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=8,
                time_budget_sec=300,
                started_at=time.monotonic() - 10,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=limiter,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
            )
            final = await g.ainvoke(_initial_state())
            data = json.loads((Path(tmp) / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(cm.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(cm.call_args_list[3].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        outputs = [
            str(tr.get("output") or "")
            for st in data["steps"]
            for tr in (st.get("tool_results") or [])
        ]
        self.assertTrue(
            any("Audit guard: finish() cannot be approved from fallback v-swift" in o for o in outputs),
            outputs,
        )

    async def test_escalated_gui_x11_blocks_rate_limit_fallback_swift_finish(self) -> None:
        """Offline replay of b0103 d2.duyet-chi-quy.s0101 s29 (v-pro -> v-swift finish below Critic 50s floor)."""
        roster = build_model_roster(ENV_MODELS)
        now = [2000.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )

        click_tc = _make_tc("g0", "gui_act", {"actions": [{"type": "click", "x": 100, "y": 240}]})
        click_tc2 = _make_tc("g1", "gui_act", {"actions": [{"type": "click", "x": 100, "y": 240}]})
        real_act_tc = _make_tc("g2", "gui_act", {"actions": [{"type": "click", "x": 100, "y": 154}]})

        async def _llm_side_effect(**kwargs):
            idx = cm.call_count - 1
            if idx == 0:
                return _make_response(tool_calls=[click_tc], response_id="r0")
            if idx == 1:
                # 2nd unchanged click escalates gui_x11 task to v-pro(low); saturate v-pro for step 2
                limiter._records[901] = [now[0], 52_000, "pro", True]
                return _make_response(tool_calls=[click_tc2], response_id="r1")
            if idx == 2:
                # Step 2: rate_limit_wait_switch pushed v-pro -> v-swift, which tries to finish prematurely!
                # Advance clock so v-pro clears for step 3.
                now[0] += 70.0
                return _make_response(tool_calls=[_make_finish_tc("f_premature")], response_id="r2")
            if idx == 3:
                # Step 3: returned to v-pro(low) to perform real action
                return _make_response(tool_calls=[real_act_tc], response_id="r3")
            # Step 4: v-pro(low) finishes cleanly (below Critic's 50s threshold)
            return _make_response(tool_calls=[_make_finish_tc("f_pro")], response_id="r4")

        cm = AsyncMock(side_effect=_llm_side_effect)
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_FakeExec(gui_unchanged_count=2),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # ~40s remaining (<50s Critic, >=25s fallback finish guard!)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=limiter,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
                gui_mode="gui_x11",
            )
            final = await g.ainvoke(_initial_state())
            data = json.loads((Path(tmp) / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(cm.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(cm.call_args_list[3].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(cm.call_args_list[4].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        outputs = [
            str(tr.get("output") or "")
            for st in data["steps"]
            for tr in (st.get("tool_results") or [])
        ]
        self.assertTrue(
            any(
                "Fallback model guard: finish() cannot be finalized by temporary rate-limit fallback v-swift"
                in o
                for o in outputs
            ),
            outputs,
        )
        err_types = [st.get("error_type") for st in data["steps"] if st.get("error_type")]
        self.assertIn("fallback_finish_guard_pro", err_types)

    async def test_fallback_finish_guard_bounds_rejections_and_low_remaining(self) -> None:
        roster = build_model_roster(ENV_MODELS)

        # Case A: v-pro stays congested across 3 turns -> rejected max 2 times, 3rd finish succeeds
        now_a = [3000.0]
        lim_a = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            clock=lambda: now_a[0],
        )
        lim_a._records[902] = [now_a[0], 52_000, "pro", True]

        cm_a = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[_make_finish_tc("fa0")], response_id="a0"),
                _make_response(tool_calls=[_make_finish_tc("fa1")], response_id="a1"),
                _make_response(tool_calls=[_make_finish_tc("fa2")], response_id="a2"),
            ]
        )
        fc_a = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_a)))
        with tempfile.TemporaryDirectory() as tmp:
            traj_a = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
            g_a = build_agent_graph(
                client=fc_a,  # type: ignore[arg-type]
                executor=_FakeExec(),  # type: ignore[arg-type]
                trajectory=traj_a,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=8,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # ~40s remaining
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=lim_a,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
            )
            final_a = await g_a.ainvoke(
                _initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro")
            )
            data_a = json.loads((Path(tmp) / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final_a["stop_reason"], "finish_tool")
        self.assertEqual(cm_a.call_count, 3)
        guard_errs = [
            st for st in data_a["steps"] if st.get("error_type") == "fallback_finish_guard_pro"
        ]
        self.assertEqual(len(guard_errs), 2)

        # Case B: remaining ~18s (<25s) -> NOT rejected
        now_b = [4000.0]
        lim_b = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            clock=lambda: now_b[0],
        )
        lim_b._records[903] = [now_b[0], 52_000, "pro", True]

        cm_b = AsyncMock(return_value=_make_response(tool_calls=[_make_finish_tc("fb0")], response_id="b0"))
        fc_b = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_b)))
        with tempfile.TemporaryDirectory() as tmp:
            traj_b = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
            g_b = build_agent_graph(
                client=fc_b,  # type: ignore[arg-type]
                executor=_FakeExec(),  # type: ignore[arg-type]
                trajectory=traj_b,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=8,
                time_budget_sec=300,
                started_at=time.monotonic() - 282,  # ~18s remaining (<25s!)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=lim_b,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
            )
            final_b = await g_b.ainvoke(
                _initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro")
            )
        self.assertEqual(final_b["stop_reason"], "finish_tool")
        self.assertEqual(cm_b.call_count, 1)

    async def test_non_escalated_swift_and_timeout_fallback_unaffected(self) -> None:
        roster = build_model_roster(ENV_MODELS)

        # Non-escalated v-swift finishes immediately (no rejection)
        cm_sw = AsyncMock(return_value=_make_response(tool_calls=[_make_finish_tc("fs0")], response_id="s0"))
        fc_sw = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_sw)))
        with tempfile.TemporaryDirectory() as tmp:
            traj_sw = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_sw = build_agent_graph(
                client=fc_sw,  # type: ignore[arg-type]
                executor=_FakeExec(),  # type: ignore[arg-type]
                trajectory=traj_sw,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # ~40s remaining (skip Critic)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
            )
            final_sw = await g_sw.ainvoke(_initial_state())
        self.assertEqual(final_sw["stop_reason"], "finish_tool")
        self.assertEqual(cm_sw.call_count, 1)

        # APITimeoutError fallback v-pro -> v-swift finishes immediately (no guard rejection)
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        to_err = APITimeoutError(request=req)
        cm_to = AsyncMock(
            side_effect=[
                to_err,
                _make_response(tool_calls=[_make_finish_tc("ft0")], response_id="t0"),
            ]
        )
        fc_to = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_to)))
        with tempfile.TemporaryDirectory() as tmp:
            traj_to = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
            g_to = build_agent_graph(
                client=fc_to,  # type: ignore[arg-type]
                executor=_FakeExec(),  # type: ignore[arg-type]
                trajectory=traj_to,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # ~40s remaining (early v-pro timeout fallback to v-swift, skips Critic)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift")],
            )
            final_to = await g_to.ainvoke(
                _initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro")
            )
        self.assertEqual(final_to["stop_reason"], "finish_tool")
        self.assertEqual(cm_to.call_count, 2)
        self.assertEqual(cm_to.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")


if __name__ == "__main__":
    unittest.main()
