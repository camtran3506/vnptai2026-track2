"""Pure unittest suite covering safe Nhóm 2 fixes (#5a, #5b, and safe #6)."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from harness.graph import (
    GUI_SYSTEM_ADDENDUM,
    _CRITIC_SYSTEM_PROMPT,
    _format_critic_user_message,
    _is_mutation_shell_command,
    _is_output_write_shell_command,
    _is_script_execution_command,
    build_agent_graph,
)
from harness.models import build_model_roster
from harness.probe import EnvProbe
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


def _initial_state() -> dict:
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Approve eligible vouchers and write /app/output/answer.json."},
        ],
        "step": 0,
        "done": False,
        "stop_reason": "",
        "last_prompt_tokens": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "tool_image_fallback": False,
        "reasoning_override": None,
        "active_model_id": "vnptai-hackathon-2026/v-swift",
        "active_short_name": "v-swift",
        "active_tool_choice": "auto",
        "max_tokens_override": None,
        "text_only_retries": 0,
        "length_retries": 0,
    }


def _extract_user_text(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "\n".join(str(part.get("text") or "") for part in c if isinstance(part, dict))
    return ""


class TestFix5aOutputWriteAndMutationRegex(unittest.TestCase):
    def test_is_output_write_shell_command(self) -> None:
        self.assertTrue(
            _is_output_write_shell_command(
                "python3 << 'PYEOF'\nimport json\njson.dump({'ok': 1}, open('/app/output/answer.json', 'w'))\nPYEOF"
            )
        )
        self.assertTrue(
            _is_output_write_shell_command(
                "python3 -c \"import pathlib; pathlib.Path('/app/output/answer.json').write_text('{}')\""
            )
        )
        self.assertTrue(_is_output_write_shell_command("cat /tmp/a.json > /app/output/answer.json"))
        self.assertTrue(_is_output_write_shell_command("cp /tmp/a.json /app/output/answer.json"))

        self.assertFalse(_is_output_write_shell_command("ls -la /app/output/"))
        self.assertFalse(_is_output_write_shell_command("cat /app/output/answer.json"))
        self.assertFalse(
            _is_output_write_shell_command(
                "python3 -c \"import json; print(json.load(open('/app/output/answer.json')))\""
            )
        )
        self.assertFalse(_is_output_write_shell_command("echo hi > /tmp/foo.txt"))

    def test_is_mutation_shell_command_urllib_data(self) -> None:
        self.assertTrue(_is_mutation_shell_command("urllib.request.Request(url, data=payload)"))
        self.assertTrue(_is_mutation_shell_command("urllib.request.urlopen(url, data=b'x=1')"))
        self.assertFalse(_is_mutation_shell_command("urllib.request.Request(url, data=None)"))
        self.assertFalse(_is_mutation_shell_command("urllib.request.urlopen(url)"))

    def test_is_script_execution_command(self) -> None:
        scripts = {"/tmp/solve.py"}
        self.assertTrue(_is_script_execution_command("python3 /tmp/solve.py", scripts))
        self.assertTrue(_is_script_execution_command("cd /tmp && python /tmp/solve.py --apply", scripts))
        self.assertFalse(_is_script_execution_command("python3 -m py_compile /tmp/solve.py", scripts))
        self.assertFalse(_is_script_execution_command("python3 /tmp/solve.py --dry-run", scripts))
        self.assertFalse(_is_script_execution_command("cat /tmp/solve.py", scripts))


class TestFix5bCriticServiceMutationUnit(unittest.TestCase):
    def test_format_critic_user_message_live_service_warning(self) -> None:
        msg_warn = _format_critic_user_message(
            instruction="Approve vouchers",
            finish_summary="wrote answer.json",
            pinned_policy="",
            evidence={},
            action_log=[],
            gui_mode="none",
            gui_act_count=0,
            gui_state_changing_count=0,
            latest_gui_screenshot=None,
            service_mutation_count=0,
            has_session_cookie=True,
        )
        self.assertIn("## Live Web/Service Mutation Summary", msg_warn)
        self.assertIn("has_session_cookie=True", msg_warn)
        self.assertIn("service_mutation_count=0", msg_warn)
        self.assertIn("WARNING: 0 live HTTP/DB/email mutation commands succeeded", msg_warn)

        msg_ok = _format_critic_user_message(
            instruction="Approve vouchers",
            finish_summary="approved and wrote answer.json",
            pinned_policy="",
            evidence={},
            action_log=[],
            gui_mode="none",
            gui_act_count=0,
            gui_state_changing_count=0,
            latest_gui_screenshot=None,
            service_mutation_count=2,
            has_session_cookie=True,
        )
        self.assertIn("## Live Web/Service Mutation Summary", msg_ok)
        self.assertIn("service_mutation_count=2", msg_ok)
        self.assertNotIn("WARNING: 0 live HTTP/DB/email mutation commands succeeded", msg_ok)

        msg_no_cookie = _format_critic_user_message(
            instruction="Compute CSV",
            finish_summary="done",
            pinned_policy="",
            evidence={},
            action_log=[],
            gui_mode="none",
            gui_act_count=0,
            gui_state_changing_count=0,
            latest_gui_screenshot=None,
            service_mutation_count=0,
            has_session_cookie=False,
        )
        self.assertNotIn("## Live Web/Service Mutation Summary", msg_no_cookie)

        msg_gui = _format_critic_user_message(
            instruction="Click save",
            finish_summary="done",
            pinned_policy="",
            evidence={},
            action_log=[],
            gui_mode="gui_desktop",
            gui_act_count=1,
            gui_state_changing_count=1,
            latest_gui_screenshot=None,
            service_mutation_count=0,
            has_session_cookie=True,
        )
        self.assertNotIn("## Live Web/Service Mutation Summary", msg_gui)

    def test_prompts_include_nhom2_guidance(self) -> None:
        self.assertIn("has_session_cookie=True", _CRITIC_SYSTEM_PROMPT)
        self.assertIn("service_mutation_count == 0", _CRITIC_SYSTEM_PROMPT)
        self.assertIn("clipboard is isolated from `run_shell`", GUI_SYSTEM_ADDENDUM)
        self.assertIn("ctrl+minus", GUI_SYSTEM_ADDENDUM)
        # Preserve existing checked phrases
        self.assertIn("1 / 1", GUI_SYSTEM_ADDENDUM)
        self.assertIn("always prefer `clear_field`", GUI_SYSTEM_ADDENDUM)
        self.assertIn("last_gui_state_changing_screen_changed=False", _CRITIC_SYSTEM_PROMPT)


class TestFix5AndFix6GraphIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_output_heredoc_blocks_flash_next_step_and_ls_does_not(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        now = [1000.0]
        limiter = RateLimiter(max_rpm=18, max_tpm=185_000, window_sec=61.0, min_interval_sec=0.0, clock=lambda: now[0])
        # Saturate v-swift using a high slot id so acquire() starting at slot_id=1 never overwrites it
        limiter._records[999] = [now[0], 56_000, "swift", True]

        heredoc_cmd = "python3 << 'PYEOF'\nimport json\njson.dump({'ok': True}, open('/app/output/answer.json', 'w'))\nPYEOF"
        tc_ls = _make_tc("s0", "run_shell", {"command": "ls -la /app/output/"})
        tc_write = _make_tc("s1", "run_shell", {"command": heredoc_cmd})
        tc_fin = _make_finish_tc("f2")

        cm = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[tc_ls], response_id="r0"),
                _make_response(tool_calls=[tc_write], response_id="r1"),
                _make_response(tool_calls=[tc_fin], response_id="r2"),
            ]
        )
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

        class _Exec:
            _env = None
            inspected_files: set[str] = set()
            inspected_patterns: set[str] = set()

            async def execute(self, name: str, raw_args: str, *, max_timeout_sec=None) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                return ToolResult(text="exit_code: 0\nstdout:\nok", is_finish=(name == "finish"))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_Exec(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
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
            await g.ainvoke(_initial_state())

        # After step 0 `ls -la /app/output/`, v-flash is still allowed on step 1
        self.assertEqual(cm.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-flash")
        # After step 1 heredoc write to /app/output/answer.json, v-flash MUST be blocked on step 2
        self.assertNotEqual(cm.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-flash")

    async def test_critic_receives_service_mutation_warning_when_zero_and_no_warning_after_script(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        probe = EnvProbe(
            gui_mode="none",
            has_session_cookie=True,
            has_gui_token=False,
            app_tree="",
            available_tools=[],
            summary_text="",
        )

        # Case A: 0 POSTs, only /app/output/answer.json heredoc -> finish
        heredoc_cmd = "python3 << 'PYEOF'\nimport json\njson.dump({'ok': True}, open('/app/output/answer.json', 'w'))\nPYEOF"
        cm_a = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[_make_tc("s0", "run_shell", {"command": heredoc_cmd})], response_id="a0"),
                _make_response(tool_calls=[_make_finish_tc("af")], response_id="a1"),
                _make_response(content="VERDICT: PASS\nok", tool_calls=None, finish_reason="stop", response_id="ac"),
            ]
        )
        fc_a = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_a)))

        class _Exec:
            _env = None
            inspected_files: set[str] = set()
            inspected_patterns: set[str] = set()

            async def execute(self, name: str, raw_args: str, *, max_timeout_sec=None) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                return ToolResult(text="exit_code: 0\nstdout:\nok", is_finish=(name == "finish"))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_a = build_agent_graph(
                client=fc_a,  # type: ignore[arg-type]
                executor=_Exec(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=8,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                env_probe=probe,
                instruction="Approve eligible payment vouchers in ERP and write /app/output/answer.json.",
            )
            await g_a.ainvoke(_initial_state())

        critic_text_a = _extract_user_text(cm_a.call_args_list[2].kwargs["messages"])
        self.assertIn("service_mutation_count=0", critic_text_a)
        self.assertIn("WARNING: 0 live HTTP/DB/email mutation commands succeeded", critic_text_a)

        # Case B: write_file(/tmp/solve.py with kh.http_post) -> run_shell(python3 /tmp/solve.py) -> GET verify -> finish
        cm_b = AsyncMock(
            side_effect=[
                _make_response(
                    tool_calls=[
                        _make_tc(
                            "b0",
                            "write_file",
                            {"path": "/tmp/solve.py", "content": "import kit_helpers as kh\nkh.http_post('http://erp.local/approve', {'id': 1})\n"},
                        )
                    ],
                    response_id="b0",
                ),
                _make_response(
                    tool_calls=[_make_tc("b1", "run_shell", {"command": "python3 /tmp/solve.py"})],
                    response_id="b1",
                ),
                _make_response(
                    tool_calls=[_make_tc("b2", "run_shell", {"command": "curl -s http://erp.local/list"})],
                    response_id="b2",
                ),
                _make_response(tool_calls=[_make_finish_tc("bf")], response_id="b3"),
                _make_response(content="VERDICT: PASS\nok", tool_calls=None, finish_reason="stop", response_id="bc"),
            ]
        )
        fc_b = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_b)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_b = build_agent_graph(
                client=fc_b,  # type: ignore[arg-type]
                executor=_Exec(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=8,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                env_probe=probe,
                instruction="Approve eligible payment vouchers in ERP and write /app/output/answer.json.",
            )
            await g_b.ainvoke(_initial_state())

        critic_text_b = _extract_user_text(cm_b.call_args_list[4].kwargs["messages"])
        self.assertIn("service_mutation_count=1", critic_text_b)
        self.assertNotIn("WARNING: 0 live HTTP/DB/email mutation commands succeeded", critic_text_b)

    async def test_gui_desktop_clipboard_copy_hint(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        hint_fragment = "[GUI hint: On gui_desktop, Chromium's clipboard is isolated"

        async def _run_case(gui_mode: str, actions: list[dict]) -> str:
            cm = AsyncMock(
                side_effect=[
                    _make_response(tool_calls=[_make_tc("g0", "gui_act", {"actions": actions})], response_id="g0"),
                    _make_response(tool_calls=[_make_finish_tc("gf")], response_id="g1"),
                    _make_response(content="VERDICT: PASS\nok", tool_calls=None, finish_reason="stop", response_id="gc"),
                ]
            )
            fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

            class _GuiExec:
                _env = None
                inspected_files: set[str] = set()
                inspected_patterns: set[str] = set()

                async def execute(self, name: str, raw_args: str, *, max_timeout_sec=None) -> ToolResult:
                    _ = (raw_args, max_timeout_sec)
                    if name == "gui_act":
                        res = ToolResult(
                            text="gui_act ok",
                            screen_changed=True,  # ctrl+a highlight causes tiny pixel diff -> True
                            image_data_uri="data:image/png;base64,AA==",
                        )
                        res.state_changing = True  # type: ignore[attr-defined]
                        return res
                    return ToolResult(text="done", is_finish=(name == "finish"))

            with tempfile.TemporaryDirectory() as tmp:
                traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
                g = build_agent_graph(
                    client=fc,  # type: ignore[arg-type]
                    executor=_GuiExec(),  # type: ignore[arg-type]
                    trajectory=traj,
                    full_model_id="vnptai-hackathon-2026/v-pro",
                    short_name="v-pro",
                    reasoning="low",
                    max_tokens=8192,
                    tool_choice="auto",
                    max_steps=4,
                    time_budget_sec=300,
                    started_at=time.monotonic(),
                    request_timeout_sec=30,
                    backoff_base_sec=0.0,
                    gui_mode=gui_mode,
                    model_roster=roster,
                    primary_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                )
                await g.ainvoke(_initial_state())

            # Inspect tool message seen by step 1 LLM call
            msgs = cm.call_args_list[1].kwargs["messages"]
            tool_texts = [str(m.get("content") or "") for m in msgs if m.get("role") == "tool"]
            return "\n".join(tool_texts)

        out_hint = await _run_case(
            "gui_desktop",
            [{"type": "click", "x": 640, "y": 400}, {"type": "key", "key": "ctrl+a"}, {"type": "key", "key": "ctrl+c"}],
        )
        self.assertIn(hint_fragment, out_hint)

        out_list_keys = await _run_case(
            "gui_desktop",
            [{"type": "key", "keys": ["ctrl", "a"]}, {"type": "key", "keys": ["ctrl", "c"]}],
        )
        self.assertIn(hint_fragment, out_list_keys)

        out_paste = await _run_case(
            "gui_desktop",
            [
                {"type": "key", "key": "ctrl+a"},
                {"type": "key", "key": "ctrl+c"},
                {"type": "key", "key": "ctrl+v"},
            ],
        )
        self.assertNotIn(hint_fragment, out_paste)

        out_x11 = await _run_case(
            "gui_x11",
            [{"type": "click", "x": 640, "y": 400}, {"type": "key", "key": "ctrl+a"}, {"type": "key", "key": "ctrl+c"}],
        )
        self.assertNotIn(hint_fragment, out_x11)


if __name__ == "__main__":
    unittest.main()
