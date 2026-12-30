"""Unit tests for the minimal VNPT Track 2 LangGraph baseline harness."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from openai import (
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

from harness.agent import BaselineAgent
from harness.graph import AgentState, SYSTEM_PROMPT, _compute_rate_limit_wait, build_agent_graph
from harness.models import (
    build_completion_kwargs,
    default_tool_choice_for_model,
    get_context_limit,
    get_fallback_models,
    resolve_model,
    step_down_reasoning,
)
from harness.ratelimit import (
    RateLimiter,
    SAFE_MAX_RPM,
    SAFE_MAX_TPM,
    SAFE_MIN_INTERVAL_SEC,
    SAFE_WINDOW_SEC,
    clear_rate_limiters,
    get_rate_limiter,
)
from harness.tools import ToolExecutor, ToolResult, _looks_binary_text, _parse_and_validate_args
from harness.trajectory import (
    DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
    TrajectoryLogger,
    compact_messages,
    convert_multimodal_tool_messages,
    estimate_messages_tokens,
)

ENV_MODELS = "vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-pro"


class TestModels(unittest.TestCase):
    def test_resolve_short_aliases(self) -> None:
        self.assertEqual(
            resolve_model("v-swift", ENV_MODELS),
            ("vnptai-hackathon-2026/v-swift", "v-swift"),
        )
        self.assertEqual(
            resolve_model("v-flash", ENV_MODELS),
            ("vnptai-hackathon-2026/v-flash", "v-flash"),
        )
        self.assertEqual(
            resolve_model("v-pro", ENV_MODELS),
            ("vnptai-hackathon-2026/v-pro", "v-pro"),
        )

    def test_resolve_full_id_and_default(self) -> None:
        self.assertEqual(
            resolve_model("vnptai-hackathon-2026/v-pro", ENV_MODELS),
            ("vnptai-hackathon-2026/v-pro", "v-pro"),
        )
        self.assertEqual(
            resolve_model(None, ENV_MODELS, "openai/vnptai-hackathon-2026/v-flash"),
            ("vnptai-hackathon-2026/v-flash", "v-flash"),
        )
        self.assertEqual(
            resolve_model("", ENV_MODELS, None),
            ("vnptai-hackathon-2026/v-swift", "v-swift"),
        )

    def test_resolve_invalid_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_model("gpt-4o", ENV_MODELS)

    def test_context_limits(self) -> None:
        self.assertEqual(get_context_limit("v-flash"), 128_000)
        self.assertEqual(get_context_limit("v-swift"), 64_000)
        self.assertEqual(get_context_limit("v-pro"), 64_000)

    def test_completion_kwargs_swift_and_flash(self) -> None:
        off_kw = build_completion_kwargs("v-swift", reasoning="off", tool_choice="auto")
        self.assertFalse(off_kw["stream"])
        self.assertEqual(off_kw["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(off_kw["max_tokens"], 4096)

        on_kw = build_completion_kwargs("v-flash", reasoning="on", max_tokens=2048, tool_choice="required")
        self.assertEqual(on_kw["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}})
        self.assertEqual(on_kw["tool_choice"], "required")
        self.assertGreaterEqual(on_kw["max_tokens"], 8192)

    def test_completion_kwargs_pro(self) -> None:
        off_kw = build_completion_kwargs("v-pro", reasoning="off")
        self.assertNotIn("reasoning_effort", off_kw)
        self.assertNotIn("extra_body", off_kw)

        for level in ("low", "medium", "xhigh"):
            kw = build_completion_kwargs("v-pro", reasoning=level, max_tokens=1000)
            self.assertEqual(kw["reasoning_effort"], level)
            self.assertGreaterEqual(kw["max_tokens"], 8192)
            kw_default = build_completion_kwargs("v-pro", reasoning=level, max_tokens=None)
            self.assertEqual(kw_default["max_tokens"], 12288)

        for bad in ("minimal", "high", "max"):
            with self.assertRaises(ValueError):
                build_completion_kwargs("v-pro", reasoning=bad)

    def test_fallback_models_and_reasoning_step_down(self) -> None:
        self.assertEqual(
            get_fallback_models("vnptai-hackathon-2026/v-swift", ENV_MODELS),
            [
                ("vnptai-hackathon-2026/v-flash", "v-flash"),
                ("vnptai-hackathon-2026/v-pro", "v-pro"),
            ],
        )
        self.assertEqual(step_down_reasoning("v-pro", "xhigh"), "medium")
        self.assertEqual(step_down_reasoning("v-pro", "medium"), "low")
        self.assertEqual(step_down_reasoning("v-pro", "low"), "off")
        self.assertIsNone(step_down_reasoning("v-pro", "off"))
        self.assertEqual(step_down_reasoning("v-swift", "on"), "off")
        self.assertEqual(step_down_reasoning("v-flash", "on"), "off")
        self.assertIsNone(step_down_reasoning("v-flash", "off"))

    def test_default_tool_choice_for_v_flash(self) -> None:
        self.assertEqual(default_tool_choice_for_model("v-flash", None), "required")
        self.assertEqual(default_tool_choice_for_model("v-flash", ""), "required")
        self.assertEqual(default_tool_choice_for_model("v-swift", None), "auto")
        self.assertEqual(default_tool_choice_for_model("v-pro", None), "auto")
        self.assertEqual(default_tool_choice_for_model("v-flash", "auto"), "auto")
        with self.assertRaises(ValueError):
            default_tool_choice_for_model("v-swift", "invalid")


class TestToolsValidation(unittest.TestCase):
    def test_valid_args(self) -> None:
        args, err = _parse_and_validate_args("run_shell", '{"command": "ls -la"}')
        self.assertIsNone(err)
        self.assertEqual(args["command"], "ls -la")

        args, err = _parse_and_validate_args("view_image", '{"path": "/tmp/a.png", "crop": [0, 0, 100, 100]}')
        self.assertIsNone(err)
        self.assertEqual(args["crop"], [0, 0, 100, 100])

    def test_invalid_args(self) -> None:
        _, err = _parse_and_validate_args("run_shell", "{bad json")
        self.assertIn("invalid JSON", err)
        _, err = _parse_and_validate_args("read_file", "{}")
        self.assertIn("requires", err)
        _, err = _parse_and_validate_args("view_image", '{"path": "/tmp/a.png", "crop": [1, 2]}')
        self.assertIn("crop", err)
        _, err = _parse_and_validate_args("unknown_tool", "{}")
        self.assertIn("unknown tool", err)

    def test_unknown_tool_arg_rejected(self) -> None:
        _, err = _parse_and_validate_args("run_shell", '{"cmd": "ls"}')
        self.assertIsNotNone(err)
        self.assertIn("unexpected parameter", err)
        _, err = _parse_and_validate_args("read_file", '{"path": "/a.txt", "extra": 1}')
        self.assertIsNotNone(err)
        self.assertIn("unexpected parameter", err)


class TestReadFileDefaults(unittest.IsolatedAsyncioTestCase):
    async def test_read_file_default_end_line_after_start_line(self) -> None:
        executor = ToolExecutor(environment=None)  # type: ignore[arg-type]
        captured: dict[str, int] = {}

        async def fake_read(path: str, start_line: int = 1, end_line: int = 200) -> ToolResult:
            captured["start_line"] = start_line
            captured["end_line"] = end_line
            return ToolResult(text="ok")

        executor._read_file = fake_read  # type: ignore[method-assign]
        res = await executor.execute("read_file", '{"path": "/app/a.txt", "start_line": 250}')
        self.assertEqual(res.text, "ok")
        self.assertEqual(captured["start_line"], 250)
        self.assertEqual(captured["end_line"], 449)


class TestTrajectoryAndCompaction(unittest.TestCase):
    def test_trajectory_logger_strips_images_and_writes_response_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            logger = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            logger.record_llm_step(
                step=0,
                model="vnptai-hackathon-2026/v-swift",
                response_id="chatcmpl-test-123",
                finish_reason="tool_calls",
                usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                content=None,
                reasoning_content="thinking...",
                tool_calls=[
                    {"id": "call_1", "function": {"name": "view_image", "arguments": '{"path": "/a.png"}'}}
                ],
            )
            logger.record_tool_results(
                [
                    {
                        "tool_call_id": "call_1",
                        "name": "view_image",
                        "output": "data:image/png;base64,AAAA",
                        "has_image": True,
                        "is_error": False,
                    }
                ]
            )
            logger.set_stop_reason("finish_tool")

            data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(data["totals"]["total_tokens"], 120)
            self.assertEqual(data["steps"][0]["response_id"], "chatcmpl-test-123")
            self.assertNotIn("base64,AAAA", json.dumps(data))
            self.assertEqual(data["stop_reason"], "finish_tool")

    def test_compaction_keeps_tool_pairs_and_strips_old_images(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        for i in range(6):
            tc_id = f"call_{i}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": tc_id, "type": "function", "function": {"name": "view_image", "arguments": "{}"}}
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": [
                        {"type": "text", "text": "x" * 1200},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
                    ],
                }
            )

        compacted, did_compact = compact_messages(msgs, context_limit=64_000, last_prompt_tokens=50_000)
        self.assertTrue(did_compact)
        self.assertEqual(compacted[0]["role"], "system")
        self.assertEqual(compacted[1]["role"], "user")

        # Verify every tool message still matches an immediately preceding assistant tool_call id.
        valid_ids = set()
        for m in compacted:
            if m["role"] == "assistant" and m.get("tool_calls"):
                valid_ids = {tc["id"] for tc in m["tool_calls"]}
            elif m["role"] == "tool":
                self.assertIn(m["tool_call_id"], valid_ids)

        # Older image should be stripped.
        first_tool = next(m for m in compacted if m["role"] == "tool")
        self.assertNotIn("data:image/png;base64,BBBB", json.dumps(first_tool))

    def test_convert_multimodal_tool_messages(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "view_image", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [
                    {"type": "text", "text": "Image loaded"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,CCCC"}},
                ],
            },
        ]
        out, converted = convert_multimodal_tool_messages(msgs)
        self.assertTrue(converted)
        self.assertEqual(out[3]["role"], "tool")
        self.assertIsInstance(out[3]["content"], str)
        self.assertEqual(out[4]["role"], "user")
        self.assertEqual(out[4]["content"][1]["type"], "image_url")

    def test_trajectory_redacts_api_key_secret(self) -> None:
        secret = "sk-vnpt-super-secret-12345"
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            logger = TrajectoryLogger(
                logs_dir,
                {"model": "vnptai-hackathon-2026/v-swift"},
                secrets=[secret],
            )
            logger.record_llm_step(
                step=0,
                model="vnptai-hackathon-2026/v-swift",
                response_id="chatcmpl-sec",
                finish_reason="tool_calls",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                content=f"echo {secret}",
                reasoning_content=f"key={secret}",
                tool_calls=[
                    {"id": "c1", "function": {"name": "run_shell", "arguments": f'{{"command":"echo {secret}"}}'}}
                ],
            )
            logger.record_tool_results(
                [{"tool_call_id": "c1", "name": "run_shell", "output": f"out: {secret}", "has_image": False, "is_error": False}]
            )
            logger.record_error(
                step=1,
                model="vnptai-hackathon-2026/v-swift",
                error_type="APIError",
                message=f"leak {secret}",
                status_code=500,
                error_code="http_500",
            )
            raw = (logs_dir / "trajectory.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, raw)
            self.assertIn("[REDACTED]", raw)

    def test_trajectory_flush_retries_and_falls_back_on_permission_error(self) -> None:
        real_replace = os.replace
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            logger = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})

            # Case 1: transient PermissionError resolves on retry.
            attempts = 0

            def _flaky_replace(src, dst):
                nonlocal attempts
                attempts += 1
                if attempts <= 2:
                    raise PermissionError("locked by AV")
                return real_replace(src, dst)

            with patch("harness.trajectory.os.replace", side_effect=_flaky_replace), patch(
                "harness.trajectory.time.sleep"
            ):
                logger.set_stop_reason("retry_ok")
            self.assertEqual(attempts, 3)
            data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(data["stop_reason"], "retry_ok")

            # Case 2: persistent PermissionError triggers direct-write fallback.
            with patch(
                "harness.trajectory.os.replace",
                side_effect=PermissionError("always locked"),
            ), patch("harness.trajectory.time.sleep"):
                logger.set_stop_reason("fallback_ok")
            data2 = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(data2["stop_reason"], "fallback_ok")
            # No stray .traj_*.tmp files left behind.
            self.assertEqual(list(logs_dir.glob(".traj_*.tmp")), [])

    def test_compaction_single_huge_group_force(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": '{"command":"cat big"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "A" * 10_000},
        ]
        compacted, did_compact = compact_messages(msgs, context_limit=64_000, last_prompt_tokens=60_000, force=True)
        self.assertTrue(did_compact)
        self.assertLess(len(compacted[3]["content"]), 10_000)

    def test_compaction_dense_vietnamese_tokens_under_4_groups(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        for i in range(3):
            tc_id = f"c_{i}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": tc_id, "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}
                    ],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": tc_id, "content": "Đ" * 18_000})

        # Simulated dense Vietnamese ratio: ~1.2 chars/token => ~45k prompt tokens on 64K limit
        compacted, did_compact = compact_messages(msgs, context_limit=64_000, last_prompt_tokens=46_000)
        self.assertTrue(did_compact)
        total_after = sum(len(str(m.get("content") or "")) for m in compacted)
        total_before = sum(len(str(m.get("content") or "")) for m in msgs)
        self.assertLess(total_after, total_before)


def _make_response(
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str = "stop",
    response_id: str = "chatcmpl-mock",
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
) -> SimpleNamespace:
    msg = SimpleNamespace(content=content, reasoning_content=None, tool_calls=tool_calls)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(id=response_id, choices=[choice], usage=usage)


def _make_finish_tc(tc_id: str = "call_finish") -> SimpleNamespace:
    return SimpleNamespace(
        id=tc_id,
        function=SimpleNamespace(name="finish", arguments='{"summary":"done"}'),
    )


def _make_http_error(
    cls: type[Exception],
    status_code: int,
    message: str,
    code: str | None = None,
) -> Exception:
    req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
    body = {"error": {"code": code, "message": message}} if code else {"error": {"message": message}}
    resp = httpx.Response(status_code=status_code, request=req, json=body)
    return cls(message, response=resp, body=body["error"])


class _FakeExecutor:
    async def execute(self, name: str, raw_args: str, *, max_timeout_sec: int | None = None) -> ToolResult:
        _ = max_timeout_sec
        if name == "finish":
            return ToolResult(text="Task marked finished: done", is_finish=True)
        return ToolResult(text="ok")


def _initial_state(
    *,
    model_id: str = "vnptai-hackathon-2026/v-swift",
    short_name: str = "v-swift",
    tool_choice: str = "auto",
) -> AgentState:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Complete task"},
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
        "active_tool_choice": tool_choice,
        "max_tokens_override": None,
        "text_only_retries": 0,
        "length_retries": 0,
    }


class TestGraphRecovery(unittest.IsolatedAsyncioTestCase):
    async def _run_graph(
        self,
        side_effects: list[object],
        *,
        model_id: str = "vnptai-hackathon-2026/v-swift",
        short_name: str = "v-swift",
        reasoning: str = "off",
        tool_choice: str = "auto",
        fallback_models: list[tuple[str, str]] | None = None,
        initial_state: AgentState | None = None,
    ) -> tuple[dict, dict, AsyncMock]:
        create_mock = AsyncMock(side_effect=side_effects)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": model_id})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id=model_id,
                short_name=short_name,
                reasoning=reasoning,
                max_tokens=None,
                tool_choice=tool_choice,
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                fallback_models=fallback_models or [],
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            state = initial_state or _initial_state(
                model_id=model_id,
                short_name=short_name,
                tool_choice=tool_choice,
            )
            final = await graph.ainvoke(state)
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            return final, traj_data, create_mock

    async def test_rate_limit_retries_and_succeeds(self) -> None:
        err = _make_http_error(RateLimitError, 429, "Rate limit exceeded")
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        final, traj, create_mock = await self._run_graph([err, ok])
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_count, 2)
        self.assertEqual(traj["stop_reason"], "finish_tool")

    async def test_persistent_rate_limit_reraises_for_harbor(self) -> None:
        err = _make_http_error(RateLimitError, 429, "Rate limit exceeded")
        create_mock = AsyncMock(side_effect=[err] * 8)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                fallback_models=[],
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            with self.assertRaises(RateLimitError):
                await graph.ainvoke(_initial_state())
            # 1 initial + 6 retries = 7 calls
            self.assertEqual(create_mock.call_count, 7)
            traj = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(traj["stop_reason"], "infra_error")

    async def test_rate_limit_retries_without_model_switch(self) -> None:
        err = _make_http_error(RateLimitError, 429, "Rate limit exceeded")
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        # With fallback_models=[], retries stay strictly on v-swift.
        final, _, create_mock = await self._run_graph(
            [err, err, err, err, err, ok],
            fallback_models=[],
        )
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_count, 6)
        models_called = [call.kwargs["model"] for call in create_mock.call_args_list]
        self.assertTrue(all(m == "vnptai-hackathon-2026/v-swift" for m in models_called))

    async def test_http_500_invalid_param_relaxes_and_succeeds(self) -> None:
        err = _make_http_error(
            InternalServerError,
            500,
            "Invalid parameter: reasoning_effort is not supported",
            code="http_500",
        )
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        final, _, create_mock = await self._run_graph(
            [err, ok],
            model_id="vnptai-hackathon-2026/v-pro",
            short_name="v-pro",
            reasoning="medium",
            tool_choice="required",
        )
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_count, 2)
        second_kwargs = create_mock.call_args_list[1].kwargs
        self.assertNotIn("reasoning_effort", second_kwargs)

    async def test_context_overflow_compacts_and_succeeds(self) -> None:
        state = _initial_state()
        state["messages"].extend(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "X" * 12_000},
            ]
        )
        err = _make_http_error(BadRequestError, 400, "maximum context length exceeded", code="bad_request")
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        final, _, create_mock = await self._run_graph([err, ok], initial_state=state)
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_count, 2)

    async def test_403_model_unavailable_falls_back(self) -> None:
        err = _make_http_error(
            PermissionDeniedError,
            403,
            "Model not allowed for this key",
            code="IDG-00000403",
        )
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        final, _, create_mock = await self._run_graph(
            [err, ok],
            fallback_models=[("vnptai-hackathon-2026/v-flash", "v-flash")],
        )
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-flash")

    async def test_timeout_stops_cleanly_without_crash(self) -> None:
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err = APITimeoutError(request=req)
        final, traj, create_mock = await self._run_graph([err, err, err])
        self.assertEqual(final["stop_reason"], "api_timeout")
        self.assertEqual(traj["stop_reason"], "api_timeout")
        self.assertEqual(create_mock.call_count, 3)

    async def test_length_empty_content_steps_down_reasoning(self) -> None:
        trunc = _make_response(content="", tool_calls=None, finish_reason="length")
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        final, _, create_mock = await self._run_graph(
            [trunc, ok],
            model_id="vnptai-hackathon-2026/v-pro",
            short_name="v-pro",
            reasoning="medium",
        )
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_args_list[1].kwargs["reasoning_effort"], "low")
        self.assertEqual(create_mock.call_args_list[1].kwargs["max_tokens"], 16384)
        # Empty assistant message must not have been appended.
        sent_msgs = create_mock.call_args_list[1].kwargs["messages"]
        self.assertFalse(any(m.get("role") == "assistant" and not m.get("content") and not m.get("tool_calls") for m in sent_msgs))

    async def test_v_pro_empty_length_loop_steps_medium_low_off_and_falls_back_to_swift(self) -> None:
        empty_len = _make_response(content="", tool_calls=None, finish_reason="length")
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        final, _, create_mock = await self._run_graph(
            [empty_len, empty_len, empty_len, ok],
            model_id="vnptai-hackathon-2026/v-pro",
            short_name="v-pro",
            reasoning="medium",
            fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift")],
        )
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_count, 4)
        # Call 0: v-pro medium
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[0].kwargs["reasoning_effort"], "medium")
        # Call 1: v-pro low + max_tokens=16384
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[1].kwargs["reasoning_effort"], "low")
        self.assertEqual(create_mock.call_args_list[1].kwargs["max_tokens"], 16384)
        # Call 2: v-pro off + max_tokens=16384
        self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertNotIn("reasoning_effort", create_mock.call_args_list[2].kwargs)
        self.assertEqual(create_mock.call_args_list[2].kwargs["max_tokens"], 16384)
        # Call 3: fallback to v-swift off + max_tokens=16384
        self.assertEqual(create_mock.call_args_list[3].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertNotIn("reasoning_effort", create_mock.call_args_list[3].kwargs)
        self.assertEqual(create_mock.call_args_list[3].kwargs["max_tokens"], 16384)

    async def test_v_pro_timeout_falls_back_to_v_swift_not_v_flash(self) -> None:
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err = APITimeoutError(request=req)
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        create_mock = AsyncMock(side_effect=[err, err, ok])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift")],
                long_context_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
        self.assertEqual(final["stop_reason"], "finish_tool")
        # Call 0: v-pro low times out -> Call 1: v-pro off times out -> Call 2: v-swift off succeeds (NEVER v-flash!)
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(
            create_mock.call_args_list[2].kwargs["extra_body"],
            {"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertFalse(any("v-flash" in c.kwargs["model"] for c in create_mock.call_args_list))

    async def test_plain_text_response_nudges_and_sets_required(self) -> None:
        text_only = _make_response(content="I will run ls now", tool_calls=None, finish_reason="stop")
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        final, _, create_mock = await self._run_graph([text_only, ok], tool_choice="auto")
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_args_list[1].kwargs["tool_choice"], "required")


class TestAgentContract(unittest.TestCase):
    def test_agent_capabilities(self) -> None:
        self.assertIsNotNone(BaselineAgent.MODEL_CONNECTION)
        self.assertTrue(BaselineAgent.capabilities.base_url)
        self.assertEqual(BaselineAgent.name(), "vnpt-baseline-agent")

    def test_no_third_party_or_heavy_imports(self) -> None:
        import os
        import subprocess

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8").lower()
        self.assertNotIn("langgraph", text)
        self.assertNotIn("langsmith", text)
        # Verify in a clean subprocess so pytest plugins (e.g. langsmith) in the venv
        # do not cause false positives.
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env = {**os.environ, "PYTHONPATH": src_dir}
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, harness.agent, harness.graph, harness.models, "
                    "harness.ratelimit, harness.trajectory; "
                    "bad = [k for k in sys.modules if k in ('langgraph','langsmith') "
                    "or k.startswith(('langgraph.','langsmith.'))]; "
                    "assert not bad, f'unexpected imports: {bad}'"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Unexpected heavy imports: {proc.stderr}")


class TestRateLimiter(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        clear_rate_limiters()

    async def test_rate_limiter_rpm_tpm_and_key_isolation(self) -> None:
        l1 = get_rate_limiter("https://api.genai.vnpt.vn/llm/v1", "key-aaa", max_rpm=18, max_tpm=180_000)
        l2 = get_rate_limiter("https://api.genai.vnpt.vn/llm/v1/", "key-aaa", max_rpm=18, max_tpm=180_000)
        l3 = get_rate_limiter("https://api.genai.vnpt.vn/llm/v1", "key-bbb", max_rpm=18, max_tpm=180_000)
        self.assertIs(l1, l2)
        self.assertIsNot(l1, l3)

        # Short window to keep test fast and deterministic.
        limiter = RateLimiter(max_rpm=2, max_tpm=100, window_sec=0.12)
        s1, w1 = await limiter.acquire(40)
        self.assertEqual(w1, 0.0)
        await limiter.record_usage(s1, 60)

        s2, w2 = await limiter.acquire(30)
        self.assertEqual(w2, 0.0)
        # Third call must wait for window expiry (RPM=2 reached).
        s3, w3 = await limiter.acquire(10)
        self.assertGreater(w3, 0.05)
        await limiter.release(s2)
        await limiter.release(s3)

        # Cooldown from 429 pauses next caller.
        await limiter.record_rate_limit(0.08)
        _, w4 = await limiter.acquire(10)
        self.assertGreater(w4, 0.04)


class _FakeEnvForTools:
    def __init__(self, files: dict[str, bytes] | None = None, stdout: str = "") -> None:
        self.files = dict(files or {})
        self.stdout = stdout

    async def exec(self, command: str, timeout_sec: int = 60) -> SimpleNamespace:
        _ = (command, timeout_sec)
        return SimpleNamespace(return_code=0, stdout=self.stdout, stderr="")

    async def download_file(self, source_path: str, target_path: Path) -> None:
        if source_path not in self.files:
            raise FileNotFoundError(source_path)
        target_path.write_bytes(self.files[source_path])

    async def upload_file(self, source_path: Path, target_path: str) -> None:
        self.files[target_path] = source_path.read_bytes()


class TestNewToolFeatures(unittest.IsolatedAsyncioTestCase):
    async def test_edit_file_validation_and_execution(self) -> None:
        _, err = _parse_and_validate_args("edit_file", '{"path": "/a.py", "old_text": "x", "new_text": "y", "bad": 1}')
        self.assertIsNotNone(err)
        self.assertIn("unexpected parameter", err)

        env = _FakeEnvForTools(files={"/app/a.py": b"alpha = 1\nbeta = 2\nalpha_dup = 1\n"})
        executor = ToolExecutor(env)  # type: ignore[arg-type]

        # 0 match
        r0 = await executor.execute("edit_file", json.dumps({"path": "/app/a.py", "old_text": "missing", "new_text": "x"}))
        self.assertTrue(r0.is_error)
        self.assertIn("not found", r0.text)

        # >1 match
        r_dup = await executor.execute("edit_file", json.dumps({"path": "/app/a.py", "old_text": "= 1", "new_text": "= 9"}))
        self.assertTrue(r_dup.is_error)
        self.assertIn("matched 2 times", r_dup.text)

        # Unique match
        r_ok = await executor.execute("edit_file", json.dumps({"path": "/app/a.py", "old_text": "beta = 2", "new_text": "beta = 42"}))
        self.assertFalse(r_ok.is_error)
        self.assertIn("beta = 42", env.files["/app/a.py"].decode("utf-8"))

    async def test_run_shell_suppresses_binary_stdout(self) -> None:
        binary_pdf = "%PDF-1.4\n" + ("\ufffd\x01\x02\x03" * 200)
        self.assertTrue(_looks_binary_text(binary_pdf))
        env = _FakeEnvForTools(stdout=binary_pdf)
        executor = ToolExecutor(env)  # type: ignore[arg-type]
        res = await executor.execute("run_shell", '{"command": "cat file.pdf"}')
        self.assertFalse(res.is_error)
        self.assertIn("binary/non-text output suppressed", res.text)
        self.assertNotIn("\ufffd\x01\x02\x03", res.text)


class TestRollingCompaction(unittest.TestCase):
    def test_rolling_observation_masking_and_soft_ceiling(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        # Build 7 groups: group 0 has an old image + huge HTML dump (>4000 chars) with /tmp/ocr_batch_1.json;
        # group 1 has a policy snippet (<=4000 chars, stays intact);
        # group 2 has a 5000-char dump (>=4 turns old -> compacted to ~2000 chars with path hint preserved!).
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "view_image", "arguments": "{}"}}],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": "c0",
                "content": [
                    {"type": "text", "text": ("H" * 2_500) + " saved to /tmp/ocr_batch_1.json " + ("H" * 2_500)},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLDIMG"}},
                ],
            }
        )
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            }
        )
        policy_text = "POLICY_RULE:" + ("R" * 1_200)
        msgs.append({"role": "tool", "tool_call_id": "c1", "content": policy_text})
        for i in (2, 3, 4, 5, 6):
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}],
                }
            )
            content: object = "ok"
            if i == 2:
                content = ("D" * 2_500) + " /tmp/ocr_batch_2.json " + ("D" * 2_500)
            elif i == 6:
                content = [
                    {"type": "text", "text": "latest"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,NEWIMG"}},
                ]
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": content})

        compacted, did_compact = compact_messages(
            msgs,
            context_limit=64_000,
            last_prompt_tokens=8_000,
            soft_token_limit=DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
        )
        self.assertTrue(did_compact)
        dumped = json.dumps(compacted)
        # Old image stripped, latest image kept.
        self.assertNotIn("OLDIMG", dumped)
        self.assertIn("NEWIMG", dumped)
        # Policy snippet stays intact.
        self.assertIn(policy_text, dumped)
        # Oversized dumps (>4000 chars, >=4 turns old) compacted to ~2000 chars while preserving /tmp/ocr_batch_* paths!
        self.assertIn("compacted", dumped)
        self.assertIn("/tmp/ocr_batch_1.json", dumped)
        self.assertIn("/tmp/ocr_batch_2.json", dumped)

        # Soft prompt token ceiling (28,000) triggers Tier 2 well before 64K.
        self.assertEqual(DEFAULT_SOFT_PROMPT_TOKEN_LIMIT, 28_000)
        compacted_soft, did_soft = compact_messages(
            msgs,
            context_limit=64_000,
            last_prompt_tokens=30_000,
            soft_token_limit=DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
        )
        self.assertTrue(did_soft)
        self.assertLessEqual(len(compacted_soft), len(msgs))


class TestCompetitionCeilingsAndUnlimitedSteps(unittest.IsolatedAsyncioTestCase):
    def test_agent_defaults_match_competition_ceilings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = BaselineAgent(logs_dir=Path(tmp))
            self.assertIsNone(agent._max_steps)
            self.assertEqual(agent._time_budget_sec, 520)
            self.assertEqual(agent._max_rpm, 20)
            self.assertEqual(agent._max_tpm, 200_000)
            self.assertEqual(agent._soft_prompt_token_limit, 28_000)
            self.assertFalse(agent._allow_fallback)

            explicit = BaselineAgent(logs_dir=Path(tmp), max_steps="12")
            self.assertEqual(explicit._max_steps, 12)
            unlimited = BaselineAgent(logs_dir=Path(tmp), max_steps="0")
            self.assertIsNone(unlimited._max_steps)

    async def test_unlimited_max_steps_and_time_warning(self) -> None:
        shell_tc = SimpleNamespace(
            id="c_shell",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo hi"}'),
        )
        r1 = _make_response(tool_calls=[shell_tc], finish_reason="tool_calls")
        r2 = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        create_mock = AsyncMock(side_effect=[r1, r2])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-pro"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=None,
                time_budget_sec=100,
                started_at=time.monotonic() - 50,  # ~50s left -> <=60s warning triggers
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final = await loop.ainvoke(
                _initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro")
            )
            self.assertEqual(final["stop_reason"], "finish_tool")
            second_call_msgs = create_mock.call_args_list[1].kwargs["messages"]
            tool_msg = next(m for m in second_call_msgs if m.get("role") == "tool")
            self.assertIn("System notice:", tool_msg["content"])
            self.assertIn("remaining", tool_msg["content"])

    async def test_rate_limiter_defaults_and_start_timestamp(self) -> None:
        now = [100.0]
        limiter = RateLimiter(clock=lambda: now[0])
        self.assertEqual(limiter.max_rpm, 20)
        self.assertEqual(limiter.max_tpm, 200_000)
        self.assertEqual(limiter.window_sec, 60.0)

        sid, slept = await limiter.acquire(1000)
        self.assertEqual(slept, 0.0)
        now[0] = 107.5
        await limiter.record_usage(sid, 2500)
        # v2.0.0 preserves original request start timestamp so sliding window stays accurate.
        self.assertEqual(limiter._records[sid][0], 100.0)
        self.assertEqual(limiter._records[sid][1], 2500)

    async def test_rate_limiter_aimd_and_min_interval(self) -> None:
        limiter = RateLimiter(max_rpm=10, max_tpm=100_000, window_sec=60.0, min_interval_sec=0.05)
        self.assertEqual(SAFE_MAX_RPM, 18)
        self.assertEqual(SAFE_MAX_TPM, 185_000)
        self.assertEqual(SAFE_WINDOW_SEC, 61.0)
        self.assertEqual(SAFE_MIN_INTERVAL_SEC, 0.4)
        s1, w1 = await limiter.acquire(100)
        self.assertEqual(w1, 0.0)
        await limiter.release(s1)
        s2, w2 = await limiter.acquire(100)
        self.assertGreater(w2, 0.01)
        # 429 zeroes reserved tokens on slot_id and raises AIMD floor to 2.0s.
        await limiter.on_rate_limit(0.05, slot_id=s2)
        self.assertEqual(limiter._records[s2][1], 0)
        self.assertAlmostEqual(limiter._adaptive_interval, 2.0, places=5)
        await limiter.release(s2)
        # on_success decays adaptive interval by 0.90x down toward min_interval_sec.
        await limiter.on_success()
        self.assertAlmostEqual(limiter._adaptive_interval, 1.8, places=5)

    def test_vietnamese_token_estimator_does_not_underestimate_after_growth(self) -> None:
        msgs = [
            {"role": "system", "content": "Bạn là trợ lý phân tích dữ liệu kế toán."},
            {"role": "user", "content": "Đ" * 9_000},
        ]
        # Uncalibrated turn uses 2.5 chars/token (9040 / 2.5 = 3616).
        est_init = estimate_messages_tokens(msgs, last_prompt_tokens=0)
        self.assertEqual(est_init, 3616)
        # Steady turn (ratio ~2.51 inside [1.5, 3.5]) tracks ~1.0x actual prompt tokens.
        est_steady = estimate_messages_tokens(msgs, last_prompt_tokens=3_600)
        self.assertAlmostEqual(est_steady, 3_600, delta=5)
        # Sudden large growth (ratio > 3.5) caps cpt at 3.5 so estimate scales up cleanly.
        est_grown = estimate_messages_tokens(msgs, last_prompt_tokens=2_000)
        self.assertGreater(est_grown, 2_500)
        # Post-compaction shrink (ratio < 1.5) floors cpt at 1.5 so estimate scales down cleanly.
        est_shrunk = estimate_messages_tokens(msgs, last_prompt_tokens=10_000)
        self.assertLess(est_shrunk, 6_500)

    async def test_graph_rate_limiter_acquire_model_aware_no_15s_bypass(self) -> None:
        calls: list[tuple[str, int, float | None, float | None]] = []

        class _RecordingLimiter:
            async def acquire(
                self,
                model_id: str,
                est_tokens: int,
                *,
                max_wait_sec: float | None = None,
                deadline: float | None = None,
                remaining_budget_sec: float | None = None,
            ) -> float:
                _ = max_wait_sec
                calls.append((model_id, est_tokens, deadline, remaining_budget_sec))
                return 0.0

            async def record_usage(
                self,
                model_id: str,
                actual_tokens: int,
                *,
                reserved_tokens: int = 0,
            ) -> None:
                _ = (model_id, actual_tokens, reserved_tokens)

            async def release(self, model_id: str, *, reserved_tokens: int = 0) -> None:
                _ = (model_id, reserved_tokens)

            async def on_success(self, model_id: str | None = None) -> None:
                _ = model_id
                return None

            async def on_rate_limit(
                self,
                model_id: str,
                retry_after: float | None = None,
                *,
                reserved_tokens: int = 0,
            ) -> float:
                _ = (model_id, retry_after, reserved_tokens)
                return 0.0

        shell_tc = SimpleNamespace(
            id="c_1",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo hi"}'),
        )
        r1 = _make_response(tool_calls=[shell_tc], finish_reason="tool_calls", prompt_tokens=1_200)
        r2 = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls", prompt_tokens=1_300)
        create_mock = AsyncMock(side_effect=[r1, r2])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=540,
                started_at=time.monotonic(),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                rate_limiter=_RecordingLimiter(),  # type: ignore[arg-type]
            )
            final = await loop.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(len(calls), 2)
        # Model-aware acquire passes model_id, deadline, and remaining_budget_sec (NO 15s bypass!).
        for model_id, _, dl, rem_b in calls:
            self.assertEqual(model_id, "vnptai-hackathon-2026/v-swift")
            self.assertIsNotNone(dl)
            self.assertIsNotNone(rem_b)
            self.assertGreater(rem_b or 0.0, 500.0)
        # Turn 0 adds schema_overhead=800 + output_allowance=1200; turn 1 omits schema_overhead.
        _, est_turn0, _, _ = calls[0]
        _, est_turn1, _, _ = calls[1]
        self.assertGreater(est_turn0, 2_000)
        self.assertLess(est_turn1, 3_500)

    async def test_rate_limit_sticky_failover_and_allow_fallback_false(self) -> None:
        err = _make_http_error(RateLimitError, 429, "Rate limit exceeded", code="IDG_00000429")
        shell_tc = SimpleNamespace(
            id="c_s1",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo step1"}'),
        )
        ok_step1 = _make_response(tool_calls=[shell_tc], finish_reason="tool_calls")
        ok_step2 = _make_response(
            tool_calls=[SimpleNamespace(id="c_s2", function=SimpleNamespace(name="run_shell", arguments='{"command":"echo step2"}'))],
            finish_reason="tool_calls",
        )
        ok_step3 = _make_response(
            tool_calls=[SimpleNamespace(id="c_s3", function=SimpleNamespace(name="run_shell", arguments='{"command":"echo step3"}'))],
            finish_reason="tool_calls",
        )
        ok_finish = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")

        # 1) With v-pro in fallbacks: 1st 429 retries v-swift, 2nd 429 triggers STICKY failover to v-pro
        #    for >=3 steps (eliminating 1-step ping-pong), then returns to v-swift after cooldown!
        create_mock = AsyncMock(side_effect=[err, err, ok_step1, ok_step2, ok_step3, ok_finish])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # <50s left so Layer-2 Critic does not trigger
                fallback_models=[
                    ("vnptai-hackathon-2026/v-swift", "v-swift"),
                    ("vnptai-hackathon-2026/v-pro", "v-pro"),
                ],
                request_timeout_sec=100,
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(_initial_state())
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_count, 6)
        # Call 0 & 1: v-swift (initial + 1st retry)
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        # Calls 2, 3, 4 (steps 0, 1, 2): STICKY on v-pro(low, max_tokens>=12288) — no 1-step ping-pong!
        for idx in (2, 3, 4):
            self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[idx].kwargs["reasoning_effort"], "low")
            self.assertGreaterEqual(create_mock.call_args_list[idx].kwargs["max_tokens"], 12288)
        # Call 5 (step 3): sticky cooldown expired -> cleanly back on v-swift(off)
        self.assertEqual(create_mock.call_args_list[5].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertNotIn("reasoning_effort", create_mock.call_args_list[5].kwargs)
        self.assertTrue(any(s.get("error_type") == "rate_limit_failover" for s in traj_data["steps"]))

        # 2) With allow_fallback=False (fallback_models=[]): stays on v-swift for all 429 retries.
        create_mock_no_fb = AsyncMock(side_effect=[err, err, ok_finish])
        fake_client_no_fb = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock_no_fb)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph_no_fb = build_agent_graph(
                client=fake_client_no_fb,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                fallback_models=[],
                request_timeout_sec=100,
                backoff_base_sec=0.0,
            )
            final_no_fb = await graph_no_fb.ainvoke(_initial_state())
            traj_no_fb = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final_no_fb["stop_reason"], "finish_tool")
        self.assertEqual(create_mock_no_fb.call_count, 3)
        self.assertTrue(
            all(c.kwargs["model"] == "vnptai-hackathon-2026/v-swift" for c in create_mock_no_fb.call_args_list)
        )
        self.assertFalse(any(s.get("error_type") == "rate_limit_failover" for s in traj_no_fb["steps"]))

    async def test_run_shell_respects_max_timeout_sec(self) -> None:
        seen: dict[str, int] = {}

        class _TimeoutEnv:
            async def exec(self, command: str, timeout_sec: int = 60) -> SimpleNamespace:
                _ = command
                seen["timeout_sec"] = timeout_sec
                return SimpleNamespace(return_code=0, stdout="ok", stderr="")

        executor = ToolExecutor(_TimeoutEnv())  # type: ignore[arg-type]
        res = await executor.execute(
            "run_shell",
            '{"command":"sleep 10","timeout_sec":180}',
            max_timeout_sec=15,
        )
        self.assertFalse(res.is_error)
        self.assertEqual(seen["timeout_sec"], 15)

    def test_compute_rate_limit_wait_jittered_exponential_backoff(self) -> None:
        err = _make_http_error(RateLimitError, 429, "Rate limit exceeded")
        expected_ranges = [(3.0, 6.0), (7.0, 13.0), (14.0, 22.0), (22.0, 35.0), (30.0, 45.0)]
        for attempt, (lo, hi) in enumerate(expected_ranges):
            wait_s = _compute_rate_limit_wait(err, attempt, 3.0, 200.0, wall_now=1200.0 + 47.0)
            self.assertGreaterEqual(wait_s, lo)
            self.assertLessEqual(wait_s, hi)
        # Clamped to remaining - 15.0
        clamped = _compute_rate_limit_wait(err, 4, 3.0, 25.0)
        self.assertLessEqual(clamped, 10.0)
        # Disabled when backoff_base_sec == 0
        self.assertEqual(_compute_rate_limit_wait(err, 0, 0.0, 200.0), 0.0)
        # Respects Retry-After header
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        resp = httpx.Response(status_code=429, request=req, headers={"Retry-After": "12"}, json={"error": {"message": "429"}})
        err_ra = RateLimitError("429", response=resp, body={"message": "429"})
        self.assertEqual(_compute_rate_limit_wait(err_ra, 0, 3.0, 200.0), 12.0)

    async def test_persistent_rate_limit_preserves_progress_after_step_0(self) -> None:
        err = _make_http_error(RateLimitError, 429, "Rate limit exceeded")
        create_mock = AsyncMock(side_effect=[err] * 8)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        state = _initial_state()
        state["step"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                fallback_models=[],
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(state)
            self.assertEqual(final["stop_reason"], "api_error")
            traj = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(traj["stop_reason"], "api_error")

        # When remaining <= 20s after step 0, return stop_reason="time_budget" cleanly.
        create_mock_2 = AsyncMock(side_effect=[err])
        fake_client_2 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock_2)))
        state_2 = _initial_state()
        state_2["step"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client_2,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=100,
                started_at=time.monotonic() - 85.0,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(state_2)
            self.assertEqual(final["stop_reason"], "time_budget")

    async def test_timeout_steps_down_reasoning_one_notch_and_tight_non_reasoning_timeout(self) -> None:
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err = APITimeoutError(request=req)
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        create_mock = AsyncMock(side_effect=[err, ok])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-pro"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="medium",
                max_tokens=12288,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
            self.assertEqual(final["stop_reason"], "finish_tool")
            # v-pro reasoning keeps full 100s timeout
            self.assertEqual(create_mock.call_args_list[0].kwargs["timeout"], 100.0)
            # Steps down one notch: medium -> low (NOT straight to off)
            self.assertEqual(create_mock.call_args_list[1].kwargs["reasoning_effort"], "low")
            traj = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertTrue(any(s.get("error_type") == "APITimeoutError:step_down_reasoning" for s in traj["steps"]))

        # Non-reasoning v-swift gets tighter 80.0s timeout even if request_timeout_sec=100
        cm_sw = AsyncMock(return_value=ok)
        fc_sw = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_sw)))
        with tempfile.TemporaryDirectory() as tmp:
            traj_sw = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_sw = build_agent_graph(
                client=fc_sw,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj_sw,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=4096,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
            )
            await g_sw.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-swift", short_name="v-swift"))
            self.assertEqual(cm_sw.call_args_list[0].kwargs["timeout"], 80.0)

    async def test_length_with_truncated_tool_call_json_dropped_and_retried(self) -> None:
        bad_tc = SimpleNamespace(
            id="c_trunc",
            function=SimpleNamespace(name="write_file", arguments='{"path":"/tmp/a.py","content":"trunc'),
        )
        trunc = _make_response(content="", tool_calls=[bad_tc], finish_reason="length")
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        create_mock = AsyncMock(side_effect=[trunc, ok])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        exec_calls: list[str] = []

        class _TrackExec:
            async def execute(self, name: str, raw_args: str, *, max_timeout_sec: int | None = None) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                exec_calls.append(name)
                return ToolResult(text="done", is_finish=(name == "finish"))

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-pro"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_TrackExec(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="medium",
                max_tokens=12288,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
            self.assertEqual(final["stop_reason"], "finish_tool")
            # Truncated write_file was NEVER executed.
            self.assertEqual(exec_calls, ["finish"])
            traj = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertTrue(any(s.get("error_type") == "length_truncated_tool_args" for s in traj["steps"]))

    async def test_notices_recorded_in_trajectory_and_wait_events_logged(self) -> None:
        shell_tc = SimpleNamespace(
            id="c_s",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo hi"}'),
        )
        r1 = _make_response(tool_calls=[shell_tc], finish_reason="tool_calls")
        r2 = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        create_mock = AsyncMock(side_effect=[r1, r2])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-pro"})
            trajectory.record_wait(step=0, model="vnptai-hackathon-2026/v-pro", reason="rate_limit_pace", wait_sec=2.3)
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=None,
                time_budget_sec=100,
                started_at=time.monotonic() - 50,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            await loop.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
            traj = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(len(traj["waits"]), 1)
            self.assertEqual(traj["waits"][0]["reason"], "rate_limit_pace")
            step0 = next(s for s in traj["steps"] if "tool_results" in s)
            self.assertIn("[System notice:", step0["tool_results"][0]["output"])

    async def test_post_write_verification_gate_nudges_once_and_clears_on_read(self) -> None:
        post_tc = SimpleNamespace(
            id="c_post",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"curl -X POST http://erp/save -d x=1"}'),
        )
        get_tc = SimpleNamespace(
            id="c_get",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"curl http://erp/list"}'),
        )
        # 1) POST then finish -> nudged once, second finish allowed.
        cm1 = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[post_tc], finish_reason="tool_calls"),
                _make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls"),
                _make_response(tool_calls=[_make_finish_tc("f2")], finish_reason="tool_calls"),
            ]
        )
        fc1 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm1)))
        with tempfile.TemporaryDirectory() as tmp:
            traj1 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g1 = build_agent_graph(
                client=fc1,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj1,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final1 = await g1.ainvoke(_initial_state())
            self.assertEqual(final1["stop_reason"], "finish_tool")
            self.assertEqual(cm1.call_count, 3)

        # 2) POST then GET then finish -> NOT nudged.
        cm2 = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[post_tc], finish_reason="tool_calls"),
                _make_response(tool_calls=[get_tc], finish_reason="tool_calls"),
                _make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls"),
            ]
        )
        fc2 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm2)))
        with tempfile.TemporaryDirectory() as tmp:
            traj2 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g2 = build_agent_graph(
                client=fc2,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj2,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final2 = await g2.ainvoke(_initial_state())
            self.assertEqual(final2["stop_reason"], "finish_tool")
            self.assertEqual(cm2.call_count, 3)

    async def test_gui_screen_changed_progress_and_unchanged_escalation(self) -> None:
        click_tc = SimpleNamespace(
            id="c_click",
            function=SimpleNamespace(name="gui_act", arguments='{"actions":[{"type":"click","x":10,"y":10}]}'),
        )
        # 1) 4 identical gui_act calls with screen_changed=True -> NO repeat_loop!
        class _ChangedGuiExec:
            async def execute(self, name: str, raw_args: str, *, max_timeout_sec: int | None = None) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                if name == "finish":
                    return ToolResult(text="done", is_finish=True)
                return ToolResult(text="ok", screen_changed=True)

        shot_tc = SimpleNamespace(id="c_shot", function=SimpleNamespace(name="gui_screenshot", arguments="{}"))
        cm1 = AsyncMock(
            side_effect=[_make_response(tool_calls=[click_tc], finish_reason="tool_calls") for _ in range(4)]
            + [
                _make_response(tool_calls=[shot_tc], finish_reason="tool_calls"),
                _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls"),
            ]
        )
        fc1 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm1)))
        with tempfile.TemporaryDirectory() as tmp:
            traj1 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
            g1 = build_agent_graph(
                client=fc1,  # type: ignore[arg-type]
                executor=_ChangedGuiExec(),  # type: ignore[arg-type]
                trajectory=traj1,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=12288,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final1 = await g1.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
            self.assertEqual(final1["stop_reason"], "finish_tool")

        # 2) 2 consecutive gui_act calls (different coords) with screen_changed=False -> escalate v-pro low -> medium!
        class _UnchangedGuiExec:
            async def execute(self, name: str, raw_args: str, *, max_timeout_sec: int | None = None) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                if name == "finish":
                    return ToolResult(text="done", is_finish=True)
                return ToolResult(text="no diff", screen_changed=False)

        c1 = SimpleNamespace(id="g1", function=SimpleNamespace(name="gui_act", arguments='{"actions":[{"type":"click","x":10,"y":10}]}'))
        c2 = SimpleNamespace(id="g2", function=SimpleNamespace(name="gui_act", arguments='{"actions":[{"type":"click","x":20,"y":20}]}'))
        cm2 = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[c1], finish_reason="tool_calls"),
                _make_response(tool_calls=[c2], finish_reason="tool_calls"),
                _make_response(tool_calls=[shot_tc], finish_reason="tool_calls"),
                _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls"),
                _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls"),
            ]
        )
        fc2 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm2)))
        with tempfile.TemporaryDirectory() as tmp:
            traj2 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
            g2 = build_agent_graph(
                client=fc2,  # type: ignore[arg-type]
                executor=_UnchangedGuiExec(),  # type: ignore[arg-type]
                trajectory=traj2,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=12288,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="medium",
            )
            final2 = await g2.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
            self.assertEqual(final2["stop_reason"], "finish_tool")
            self.assertEqual(cm2.call_args_list[2].kwargs["reasoning_effort"], "medium")

    async def test_duplicate_tool_call_warns_then_stops_repeat_loop(self) -> None:
        dup_tc = SimpleNamespace(
            id="c_dup",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"python3 solve.py"}'),
        )
        r1 = _make_response(tool_calls=[dup_tc], finish_reason="tool_calls")
        r2 = _make_response(tool_calls=[dup_tc], finish_reason="tool_calls")
        r3 = _make_response(tool_calls=[dup_tc], finish_reason="tool_calls")
        create_mock = AsyncMock(side_effect=[r1, r2, r3])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            trajectory = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-pro"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=trajectory,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=None,
                time_budget_sec=520,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final = await loop.ainvoke(
                _initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro")
            )
            self.assertEqual(final["stop_reason"], "repeat_loop")
            self.assertEqual(create_mock.call_count, 3)
            third_call_msgs = create_mock.call_args_list[2].kwargs["messages"]
            last_tool = [m for m in third_call_msgs if m.get("role") == "tool"][-1]
            self.assertIn("already ran this exact tool call", last_tool["content"])

    async def test_repeat_loop_resets_on_escalation(self) -> None:
        dup_tc = SimpleNamespace(
            id="c_dup",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"python3 solve.py"}'),
        )
        r1 = _make_response(tool_calls=[dup_tc], finish_reason="tool_calls")
        r2 = _make_response(tool_calls=[dup_tc], finish_reason="tool_calls")
        r3 = _make_response(tool_calls=[dup_tc], finish_reason="tool_calls")
        r4 = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        create_mock = AsyncMock(side_effect=[r1, r2, r3, r4])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=None,
                tool_choice="auto",
                max_steps=None,
                time_budget_sec=520,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="medium",
            )
            final = await loop.ainvoke(_initial_state())
            # 2nd call escalates to v-pro and resets repeat counter, so 3rd call does NOT repeat_loop stop!
            self.assertEqual(final["stop_reason"], "finish_tool")
            self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-pro")

    async def test_vision_boost_one_step_for_non_tmp_image_only(self) -> None:
        view_app_tc = SimpleNamespace(
            id="v_app",
            function=SimpleNamespace(name="view_image", arguments='{"path":"/app/receipt.png"}'),
        )
        shell_tc = SimpleNamespace(
            id="s_after",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo calc"}'),
        )
        view_tmp_tc = SimpleNamespace(
            id="v_tmp",
            function=SimpleNamespace(name="view_image", arguments='{"path":"/tmp/page1.png"}'),
        )
        view_grid_tc = SimpleNamespace(
            id="v_grid",
            function=SimpleNamespace(name="view_image", arguments='{"paths":["/app/a.png","/app/b.png"]}'),
        )

        class _ImgExec:
            async def execute(self, name: str, raw_args: str, *, max_timeout_sec: int | None = None) -> ToolResult:
                _ = max_timeout_sec
                if name == "finish":
                    return ToolResult(text="done", is_finish=True)
                if name == "view_image":
                    parsed = json.loads(raw_args)
                    if "paths" in parsed:
                        return ToolResult(text="grid", image_path="grid:/app/a.png,/app/b.png")
                    return ToolResult(text="img", image_path=parsed["path"])
                return ToolResult(text="ok")

        create_mock = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[view_app_tc], finish_reason="tool_calls"),   # call 0: v-swift off
                _make_response(tool_calls=[shell_tc], finish_reason="tool_calls"),      # call 1: BOOSTED v-pro low 12288
                _make_response(tool_calls=[view_tmp_tc], finish_reason="tool_calls"),   # call 2: back to v-swift off
                _make_response(tool_calls=[view_grid_tc], finish_reason="tool_calls"),  # call 3: v-swift off (/tmp no boost)
                _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls"),  # call 4: v-swift off (grid no boost)
                _make_response(content="VERDICT: PASS\nVerified.", finish_reason="stop"),  # call 5: Layer-2 Critic PASS
            ]
        )
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_ImgExec(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=520,
                started_at=time.monotonic() - 200,  # ~320s left (early-budget full 100s timeout check)
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
            )
            final = await loop.ainvoke(_initial_state())
            self.assertEqual(final["stop_reason"], "finish_tool")
            # Call 0: v-swift off
            self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
            self.assertNotIn("reasoning_effort", create_mock.call_args_list[0].kwargs)
            # Call 1: boosted to v-pro low, max_tokens=12288, full 100s timeout
            self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[1].kwargs["reasoning_effort"], "low")
            self.assertEqual(create_mock.call_args_list[1].kwargs["max_tokens"], 12288)
            self.assertGreater(create_mock.call_args_list[1].kwargs["timeout"], 80.0)
            # Call 2, 3: back on v-swift off, max_tokens=8192
            for idx in (2, 3):
                self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-swift")
                self.assertNotIn("reasoning_effort", create_mock.call_args_list[idx].kwargs)
                self.assertEqual(create_mock.call_args_list[idx].kwargs["max_tokens"], 8192)
            # Call 4: source montage (/app/a.png, /app/b.png) now boosts to v-pro(low) per D14a
            self.assertEqual(create_mock.call_args_list[4].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[4].kwargs["reasoning_effort"], "low")
            self.assertEqual(create_mock.call_args_list[4].kwargs["max_tokens"], 12288)
            # Logged two vision_boost events (single /app image + /app source montage)
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            boost_events = [s for s in traj_data["steps"] if s.get("error_type") == "vision_boost"]
            self.assertEqual(len(boost_events), 2)
            step0_out = traj_data["steps"][0]["tool_results"][0]["output"]
            self.assertIn("Image loaded — transcribe ALL", step0_out)

    async def test_two_tier_escalation_swift_off_to_pro_low_to_pro_medium(self) -> None:
        dup_a = SimpleNamespace(
            id="c_a",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo a"}'),
        )
        dup_b = SimpleNamespace(
            id="c_b",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo b"}'),
        )
        create_mock = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[dup_a], finish_reason="tool_calls"),  # call 0: v-swift off
                _make_response(tool_calls=[dup_a], finish_reason="tool_calls"),  # call 1: v-swift off -> dup triggers v-pro low
                _make_response(tool_calls=[dup_b], finish_reason="tool_calls"),  # call 2: v-pro low
                _make_response(tool_calls=[dup_b], finish_reason="tool_calls"),  # call 3: v-pro low -> dup triggers v-pro medium
                _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls"),  # call 4: v-pro medium
            ]
        )
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=520,
                started_at=time.monotonic() - 480,  # <50s remaining so Layer-2 Critic does not mask boost check
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
            )
            final = await loop.ainvoke(_initial_state())
            self.assertEqual(final["stop_reason"], "finish_tool")
            self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
            self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")
            self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[2].kwargs["reasoning_effort"], "low")
            self.assertEqual(create_mock.call_args_list[3].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[3].kwargs["reasoning_effort"], "low")
            self.assertEqual(create_mock.call_args_list[4].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[4].kwargs["reasoning_effort"], "medium")

    async def test_pre_finish_critic_gate_fires_on_all_models_and_skips_low_budget(self) -> None:
        # 1) On v-swift with >= 50s left -> Layer-2 fresh-context Critic fires (v-pro low, 2 msgs),
        #    FAIL injects defects & switches worker to v-pro(low), then PASS accepts finish!
        cm1 = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls"),
                _make_response(content="VERDICT: FAIL\n1. Missing policy clause 3 deduction.", finish_reason="stop", response_id="resp-critic-1"),
                _make_response(tool_calls=[_make_finish_tc("f2")], finish_reason="tool_calls"),
                _make_response(content="VERDICT: PASS\nAll clauses verified.", finish_reason="stop", response_id="resp-critic-2"),
            ]
        )
        fc1 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm1)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj1 = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            g1 = build_agent_graph(
                client=fc1,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj1,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                instruction="Verify policy clause 3 and write /app/output/answer.json.",
            )
            final1 = await g1.ainvoke(_initial_state())
            self.assertEqual(final1["stop_reason"], "finish_tool")
            self.assertEqual(cm1.call_count, 4)
            # Call 0: worker v-swift
            self.assertEqual(cm1.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
            # Call 1: fresh-context Critic on v-pro(low) with clean 2-message prompt (NO tools!)
            self.assertEqual(cm1.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(cm1.call_args_list[1].kwargs["reasoning_effort"], "low")
            self.assertEqual(len(cm1.call_args_list[1].kwargs["messages"]), 2)
            self.assertNotIn("tools", cm1.call_args_list[1].kwargs)
            # Call 2: worker switched to v-pro(low) for surgical patching
            self.assertEqual(cm1.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(cm1.call_args_list[2].kwargs["reasoning_effort"], "low")
            # Call 3: Critic PASS -> finishes!
            self.assertEqual(cm1.call_args_list[3].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            resp_ids = [s.get("response_id") for s in traj_data["steps"]]
            self.assertIn("resp-critic-1", resp_ids)
            self.assertIn("resp-critic-2", resp_ids)

        # 2) With < 50s remaining -> Critic skipped (accepts 1st finish immediately).
        cm2 = AsyncMock(side_effect=[_make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls")])
        fc2 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm2)))
        with tempfile.TemporaryDirectory() as tmp:
            traj2 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g2 = build_agent_graph(
                client=fc2,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj2,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # ~40s left (< 50s threshold)
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
            )
            final2 = await g2.ainvoke(_initial_state())
            self.assertEqual(final2["stop_reason"], "finish_tool")
            self.assertEqual(cm2.call_count, 1)

        # 3) Already on v-pro -> Critic STILL fires (old skip removed!) and accepts on PASS.
        cm3 = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls"),
                _make_response(content="VERDICT: PASS\nExact match.", finish_reason="stop", response_id="resp-critic-pro"),
            ]
        )
        fc3 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm3)))
        with tempfile.TemporaryDirectory() as tmp:
            traj3 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
            g3 = build_agent_graph(
                client=fc3,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj3,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
            )
            final3 = await g3.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
            self.assertEqual(final3["stop_reason"], "finish_tool")
            self.assertEqual(cm3.call_count, 2)


if __name__ == "__main__":
    unittest.main()
