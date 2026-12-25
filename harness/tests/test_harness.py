"""Unit tests for the minimal VNPT Track 2 LangGraph baseline harness."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
        final, _, create_mock = await self._run_graph(
            [err, err, err, err, err, ok],
            fallback_models=[("vnptai-hackathon-2026/v-flash", "v-flash")],
        )
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_count, 6)
        # Every attempt must stay on the same model because all 3 models share the bucket.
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
        # Empty assistant message must not have been appended.
        sent_msgs = create_mock.call_args_list[1].kwargs["messages"]
        self.assertFalse(any(m.get("role") == "assistant" and not m.get("content") and not m.get("tool_calls") for m in sent_msgs))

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
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8").lower()
        self.assertNotIn("langgraph", text)
        self.assertNotIn("langsmith", text)
        for mod in ("langgraph", "langsmith"):
            self.assertFalse(
                any(k == mod or k.startswith(f"{mod}.") for k in sys.modules),
                f"{mod} should not be imported by harness",
            )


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
        # Build 6 groups: group 0 has an old image + huge HTML dump (>4000 chars);
        # group 1 has a full Vietnamese policy PDF (~2500 chars, must stay intact!).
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
                    {"type": "text", "text": "H" * 5_000},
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
        policy_text = "POLICY_RULE:" + ("R" * 2_500)
        msgs.append({"role": "tool", "tool_call_id": "c1", "content": policy_text})
        for i in (2, 3, 4, 5):
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}],
                }
            )
            content: object = "ok"
            if i == 5:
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
        # Full policy PDF (~2500 chars <= 4000 threshold) stays intact.
        self.assertIn(policy_text, dumped)
        # Huge HTML dump (>4000 chars) in group 0 trimmed.
        self.assertIn("compacted", dumped)

        # Soft prompt token ceiling (32,000) triggers Tier 2 well before 64K.
        compacted_soft, did_soft = compact_messages(
            msgs,
            context_limit=64_000,
            last_prompt_tokens=34_000,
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
            self.assertEqual(agent._soft_prompt_token_limit, 32_000)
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
        self.assertEqual(SAFE_MAX_RPM, 22)
        self.assertEqual(SAFE_MAX_TPM, 240_000)
        self.assertEqual(SAFE_WINDOW_SEC, 61.0)
        self.assertEqual(SAFE_MIN_INTERVAL_SEC, 0.8)
        s1, w1 = await limiter.acquire(100)
        self.assertEqual(w1, 0.0)
        await limiter.release(s1)
        s2, w2 = await limiter.acquire(100)
        self.assertGreater(w2, 0.01)
        await limiter.release(s2)
        await limiter.on_rate_limit(0.05)
        await limiter.on_success()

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
                started_at=time.monotonic() - 430,  # <100s remaining so pre_finish_audit does not mask boost check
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
            # Call 2, 3, 4: back on v-swift off, max_tokens=8192
            for idx in (2, 3, 4):
                self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-swift")
                self.assertNotIn("reasoning_effort", create_mock.call_args_list[idx].kwargs)
                self.assertEqual(create_mock.call_args_list[idx].kwargs["max_tokens"], 8192)
            # Logged exactly one vision_boost event AND injected transcribe-all notice
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            boost_events = [s for s in traj_data["steps"] if s.get("error_type") == "vision_boost"]
            self.assertEqual(len(boost_events), 1)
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
                started_at=time.monotonic() - 430,  # <100s remaining so pre_finish_audit does not mask boost check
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

    async def test_pre_finish_audit_gate_fires_once_and_skips_low_budget_or_pro(self) -> None:
        # 1) On v-swift with >= 100s left -> fires ONCE, escalates to v-pro low, accepts 2nd finish.
        cm1 = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls"),
                _make_response(tool_calls=[_make_finish_tc("f2")], finish_reason="tool_calls"),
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
            )
            final1 = await g1.ainvoke(_initial_state())
            self.assertEqual(final1["stop_reason"], "finish_tool")
            self.assertEqual(cm1.call_count, 2)
            self.assertEqual(cm1.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
            self.assertEqual(cm1.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(cm1.call_args_list[1].kwargs["reasoning_effort"], "low")
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertTrue(any(s.get("error_type") == "escalate:pre_finish_audit" for s in traj_data["steps"]))
            first_tool_out = next(s for s in traj_data["steps"] if s.get("tool_results"))["tool_results"][0]
            self.assertFalse(first_tool_out["is_error"])
            self.assertIn("Pre-finish audit checkpoint", first_tool_out["output"])

        # 2) On v-swift with < 100s remaining -> skipped (accepts 1st finish immediately).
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
                started_at=time.monotonic() - 220,  # ~80s left
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
            )
            final2 = await g2.ainvoke(_initial_state())
            self.assertEqual(final2["stop_reason"], "finish_tool")
            self.assertEqual(cm2.call_count, 1)

        # 3) Already on v-pro -> skipped (accepts 1st finish immediately).
        cm3 = AsyncMock(side_effect=[_make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls")])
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
            self.assertEqual(cm3.call_count, 1)

    async def test_non_sticky_pro_boost_returns_to_swift_after_2_turns(self) -> None:
        from harness.graph import make_ocr_consensus_fn

        _ = make_ocr_consensus_fn
        dup_a = SimpleNamespace(
            id="c_a",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo a"}'),
        )
        ok_x = SimpleNamespace(
            id="c_x",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo x"}'),
        )
        ok_y = SimpleNamespace(
            id="c_y",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo y"}'),
        )
        ok_z = SimpleNamespace(
            id="c_z",
            function=SimpleNamespace(name="run_shell", arguments='{"command":"echo z"}'),
        )
        cls_resp = _make_response(content='{"complexity":"simple","task_type":"general","has_irreversible_writes":false,"has_images_or_scans":false,"key_constraints":[]}')
        calls_seen: list[str] = []

        step_responses = [
            _make_response(tool_calls=[dup_a], finish_reason="tool_calls"),  # 0: v-swift
            _make_response(tool_calls=[dup_a], finish_reason="tool_calls"),  # 1: v-swift -> dup sets pro_boost_remaining=2
            _make_response(tool_calls=[ok_x], finish_reason="tool_calls"),   # 2: v-pro (low, rem->1)
            _make_response(tool_calls=[ok_y], finish_reason="tool_calls"),   # 3: v-pro (low, rem->0)
            _make_response(tool_calls=[ok_z], finish_reason="tool_calls"),   # 4: BACK to v-swift!
            _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls"),
        ]
        idx = [0]

        async def _fake_create(**kwargs):
            if "tools" not in kwargs:
                return cls_resp
            calls_seen.append(kwargs["model"])
            r = step_responses[idx[0]]
            idx[0] += 1
            return r

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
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
                started_at=time.monotonic() - 450,  # skip pre_finish_audit
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_map={
                    "v-flash": "vnptai-hackathon-2026/v-flash",
                    "v-swift": "vnptai-hackathon-2026/v-swift",
                    "v-pro": "vnptai-hackathon-2026/v-pro",
                },
                enable_orchestration=True,
            )
            final = await loop.ainvoke(_initial_state())
            self.assertEqual(final["stop_reason"], "finish_tool")
            self.assertEqual(
                calls_seen[:5],
                [
                    "vnptai-hackathon-2026/v-swift",
                    "vnptai-hackathon-2026/v-swift",
                    "vnptai-hackathon-2026/v-pro",
                    "vnptai-hackathon-2026/v-pro",
                    "vnptai-hackathon-2026/v-swift",
                ],
            )

    async def test_fast_coder_routes_to_flash_and_never_gui(self) -> None:
        cls_resp = _make_response(content='{"complexity":"simple","task_type":"general","has_irreversible_writes":false,"has_images_or_scans":false,"key_constraints":[]}')
        write_tc = SimpleNamespace(id="w1", function=SimpleNamespace(name="write_file", arguments='{"path":"/tmp/s.py","content":"x=1"}'))
        gui_tc = SimpleNamespace(id="g1", function=SimpleNamespace(name="gui_act", arguments='{"actions":[{"type":"click","x":10,"y":10}]}'))
        shot_tc = SimpleNamespace(id="gs", function=SimpleNamespace(name="gui_screenshot", arguments="{}"))
        seen_models: list[str] = []
        step_responses = [
            _make_response(tool_calls=[write_tc], finish_reason="tool_calls"),  # 0: v-swift
            _make_response(tool_calls=[gui_tc], finish_reason="tool_calls"),    # 1: v-flash (after write_file)
            _make_response(tool_calls=[shot_tc], finish_reason="tool_calls"),   # 2: v-swift (NEVER v-flash after gui_act!)
            _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls"),
        ]
        idx = [0]

        async def _fake_create(**kwargs):
            if "tools" not in kwargs:
                return cls_resp
            seen_models.append(kwargs["model"])
            r = step_responses[idx[0]]
            idx[0] += 1
            return r

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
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
                started_at=time.monotonic() - 450,
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_map={
                    "v-flash": "vnptai-hackathon-2026/v-flash",
                    "v-swift": "vnptai-hackathon-2026/v-swift",
                    "v-pro": "vnptai-hackathon-2026/v-pro",
                },
                enable_orchestration=True,
            )
            await loop.ainvoke(_initial_state())
            self.assertEqual(
                seen_models[:3],
                [
                    "vnptai-hackathon-2026/v-swift",
                    "vnptai-hackathon-2026/v-flash",
                    "vnptai-hackathon-2026/v-swift",
                ],
            )

    async def test_ocr_consensus_3_models_flags_disagreement(self) -> None:
        from harness.graph import make_ocr_consensus_fn

        async def _fake_create(**kwargs):
            m = kwargs["model"]
            if "v-flash" in m:
                return _make_response(content='{"nguoi_nop":"Lê Thị Ngọc Anh","so_tien":23450000}')
            if "v-swift" in m:
                return _make_response(content='{"nguoi_nop":"Lê Thị Ngọc Anh","so_tien":23450000}')
            return _make_response(content='```json\n{"nguoi_nop":"Lê Thị Nga Anh","so_tien":23450000}\n```')

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            fn = make_ocr_consensus_fn(
                client=fake_client,  # type: ignore[arg-type]
                model_map={
                    "v-flash": "vnptai-hackathon-2026/v-flash",
                    "v-swift": "vnptai-hackathon-2026/v-swift",
                    "v-pro": "vnptai-hackathon-2026/v-pro",
                },
                rate_limiter=None,
                trajectory=traj,
                step_ref=[2],
                time_budget_sec=500,
                started_at=time.monotonic(),
            )
            out = await fn(data_uri="data:image/png;base64,AAA", question="Extract JSON", path="/app/inv.png", crop=[0, 0, 100, 100])
            self.assertIn("DISAGREE", out)
            self.assertIn("v-flash & v-swift AGREE against v-pro", out)
            self.assertIn("Ngọc", out)
            self.assertIn("Nga", out)
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(traj_data["orchestration"][0]["role"], "ocr_consensus")
            self.assertEqual(traj_data["orchestration"][0]["decision"], "disagree")

    async def test_pre_write_gate_allows_ok_and_blocks_bad_post(self) -> None:
        post_tc = SimpleNamespace(id="p1", function=SimpleNamespace(name="run_shell", arguments='{"command":"curl -X POST http://erp/send -d body=a\\\\nb"}'))
        post_ok_tc = SimpleNamespace(id="p2", function=SimpleNamespace(name="run_shell", arguments='{"command":"curl -X POST http://erp/send -d body=ok"}'))
        get_tc = SimpleNamespace(id="g1", function=SimpleNamespace(name="run_shell", arguments='{"command":"curl http://erp/outbox"}'))
        executed: list[str] = []

        class _TrackExec:
            async def execute(self, name: str, raw_args: str, *, max_timeout_sec: int | None = None) -> ToolResult:
                _ = max_timeout_sec
                if name == "finish":
                    return ToolResult(text="done", is_finish=True)
                executed.append(raw_args)
                return ToolResult(text="ok")

        gate_calls = [0]
        agent_calls = [0]
        agent_resps = [
            _make_response(tool_calls=[post_tc], finish_reason="tool_calls"),
            _make_response(tool_calls=[post_ok_tc], finish_reason="tool_calls"),
            _make_response(tool_calls=[get_tc], finish_reason="tool_calls"),
            _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls"),
        ]

        async def _fake_create(**kwargs):
            if "tools" not in kwargs:
                if "Classify" in kwargs["messages"][0]["content"]:
                    return _make_response(content='{"complexity":"simple","task_type":"web_api","has_irreversible_writes":false,"has_images_or_scans":false,"key_constraints":[]}')
                gate_calls[0] += 1
                if gate_calls[0] == 1:
                    return _make_response(content='{"verdict":"BLOCK","issues":["Literal \\\\\\\\n in email body"]}')
                return _make_response(content='{"verdict":"OK","issues":[]}')
            r = agent_resps[agent_calls[0]]
            agent_calls[0] += 1
            return r

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_TrackExec(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=520,
                started_at=time.monotonic() - 450,  # skip pre_finish_audit, still >=60s for gate
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_map={
                    "v-flash": "vnptai-hackathon-2026/v-flash",
                    "v-swift": "vnptai-hackathon-2026/v-swift",
                    "v-pro": "vnptai-hackathon-2026/v-pro",
                },
                enable_orchestration=True,
                instruction_text="Send one email to supplier.",
            )
            final = await loop.ainvoke(_initial_state())
            self.assertEqual(final["stop_reason"], "finish_tool")
            # First bad POST was BLOCKED and never executed; second fixed POST executed!
            self.assertEqual(len(executed), 2)
            self.assertNotIn("a\\\\\\\\nb", executed[0])
            self.assertIn("body=ok", executed[0])
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            gates = [o for o in traj_data["orchestration"] if o["role"] == "pre_write_gate"]
            self.assertEqual([g["decision"] for g in gates], ["BLOCK", "OK"])

    async def test_v_pro_timeout_fails_over_immediately_to_swift(self) -> None:
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        to_err = APITimeoutError(request=req)
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        seen: list[tuple[str, float]] = []

        async def _fake_create(**kwargs):
            seen.append((kwargs["model"], kwargs["timeout"]))
            if len(seen) == 1:
                raise to_err
            return ok

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-pro"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=520,
                started_at=time.monotonic() - 450,  # ~70s left -> fail-fast <=60s
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_map={
                    "v-flash": "vnptai-hackathon-2026/v-flash",
                    "v-swift": "vnptai-hackathon-2026/v-swift",
                    "v-pro": "vnptai-hackathon-2026/v-pro",
                },
                enable_orchestration=True,
            )
            final = await loop.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
            self.assertEqual(final["stop_reason"], "finish_tool")
            # Call 0: v-pro (capped <= 60s), timed out; Call 1: IMMEDIATELY failed over to v-swift (capped <= 45s)!
            self.assertEqual(seen[0][0], "vnptai-hackathon-2026/v-pro")
            self.assertLessEqual(seen[0][1], 60.0)
            self.assertEqual(seen[1][0], "vnptai-hackathon-2026/v-swift")
            self.assertLessEqual(seen[1][1], 45.0)
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertTrue(any(s.get("error_type") == "APITimeoutError:failover_fast" for s in traj_data["steps"]))

    async def test_step28_checkpoint_and_ocr_numeric_normalization(self) -> None:
        from harness.graph import _compare_ocr_readings

        # 1) Formatting-only numeric diffs normalize to AGREE
        dec_ok, _ = _compare_ocr_readings(
            {
                "v-flash": '{"so_tien": "23.450.000 đ", "nguoi_nop": "Lê Thị Ngọc Anh"}',
                "v-swift": '{"so_tien": "23,450,000 VND", "nguoi_nop": "Lê Thị Ngọc Anh"}',
                "v-pro": '{"so_tien": 23450000, "nguoi_nop": "Lê Thị Ngọc Anh"}',
            }
        )
        self.assertEqual(dec_ok, "agree")
        # Real digit diff still flags DISAGREE
        dec_bad, _ = _compare_ocr_readings(
            {
                "v-flash": '{"so_tien": "23.450.000 đ"}',
                "v-swift": '{"so_tien": "23,450,000 VND"}',
                "v-pro": '{"so_tien": "32.450.000 đ"}',
            }
        )
        self.assertEqual(dec_bad, "disagree")

        # 2) Step 28 checkpoint fires ONCE with 1-turn non-sticky v-pro low boost + logged notice
        cls_resp = _make_response(content='{"complexity":"simple","task_type":"general","has_irreversible_writes":false,"has_images_or_scans":false,"key_constraints":[]}')
        seen_models: list[str] = []
        step_idx = [0]

        async def _fake_create(**kwargs):
            if "tools" not in kwargs:
                return cls_resp
            seen_models.append(kwargs["model"])
            i = step_idx[0]
            step_idx[0] += 1
            if i >= 29:
                return _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
            tc = SimpleNamespace(id=f"c_{i}", function=SimpleNamespace(name="run_shell", arguments=f'{{"command":"echo {i}"}}'))
            return _make_response(tool_calls=[tc], finish_reason="tool_calls")

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            loop = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=40,
                time_budget_sec=520,
                started_at=time.monotonic(),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_map={
                    "v-flash": "vnptai-hackathon-2026/v-flash",
                    "v-swift": "vnptai-hackathon-2026/v-swift",
                    "v-pro": "vnptai-hackathon-2026/v-pro",
                },
                enable_orchestration=True,
            )
            final = await loop.ainvoke(_initial_state())
            self.assertEqual(final["stop_reason"], "finish_tool")
            # Call 27 is on v-swift -> finishes step 27 (next_step == 28) -> triggers checkpoint
            # Call 28 runs on v-pro (1-turn boost) -> Call 29 returns to v-swift!
            self.assertEqual(seen_models[27], "vnptai-hackathon-2026/v-swift")
            self.assertEqual(seen_models[28], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(seen_models[29], "vnptai-hackathon-2026/v-swift")
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            cp = [o for o in traj_data["orchestration"] if o["role"] == "step28_checkpoint"]
            self.assertEqual(len(cp), 1)
            self.assertEqual(cp[0]["decision"], "lowx1")
            step27_out = next(s for s in traj_data["steps"] if s.get("step") == 27 and s.get("tool_results"))["tool_results"][0]["output"]
            self.assertIn("Step 28 checkpoint", step27_out)


if __name__ == "__main__":
    unittest.main()
