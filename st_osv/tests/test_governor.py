"""Unit tests for st_osv.types, st_osv.governor, and STOSVAgent metadata."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.models.agent.context import AgentContext
from openai import APITimeoutError, BadRequestError, InternalServerError, RateLimitError

from st_osv.agent import STOSVAgent, _is_better_candidate, _should_skip_ingestion_passthrough
from st_osv.helpers_bundle import KIT_HELPERS_SOURCE
from st_osv.governor import (
    DEFAULT_RPM_LIMIT,
    DEFAULT_TIER_TPM_LIMITS,
    DEFAULT_TOTAL_TPM_LIMIT,
    LLMGateway,
    _GovernorBucket,
    _get_bucket_and_lock,
    estimate_messages_tokens,
    extract_json_object,
    parse_models_env,
    reset_governor_state,
    resolve_model_id,
    sanitize_messages,
    validate_reasoning_params,
)
from st_osv.types import (
    CaseDossier,
    CriticVerdict,
    DecisionContract,
    ExecutionResult,
    LLMResponse,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)


def _fake_completion(
    content: str = "ok",
    *,
    model: str = "vnptai-hackathon-2026/v-swift",
    response_id: str = "resp_123",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    reasoning_content: str | None = None,
    tool_calls: list | None = None,
) -> SimpleNamespace:
    msg = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls or [],
    )
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(id=response_id, model=model, choices=[choice], usage=usage)


def _make_api_error(cls, status_code: int, message: str, headers: dict[str, str] | None = None):
    req = httpx.Request("POST", "https://example.test/v1/chat/completions")
    resp = httpx.Response(status_code=status_code, request=req, headers=headers or {})
    return cls(message, response=resp, body={"error": {"message": message}})


class TestTypesRoundTrip(unittest.TestCase):
    def test_dataclasses_round_trip(self) -> None:
        lr = LLMResponse("m", "id1", "hi", "think", [], "stop", 1, 2, 3)
        self.assertEqual(LLMResponse.from_dict(lr.to_dict()), lr)

        pr = ProbeReport(
            surface=SurfaceMode.GUI_HTTP,
            has_gui_token=True,
            gui_url="http://gui.local:8000",
            readonly_hashes={"/app/files": {"a.txt": "abc"}},
            files_tree=[{"path": "/app/files/a.txt", "size": 10, "ext": ".txt"}],
        )
        self.assertEqual(ProbeReport.from_dict(pr.to_dict()), pr)
        self.assertEqual(pr.to_dict()["surface"], "gui_http")

        cd = CaseDossier(task_summary="s", rules=["r1"], is_read_only_app=True, high_complexity=True)
        self.assertEqual(CaseDossier.from_dict(cd.to_dict()), cd)

        dc = DecisionContract(scope_filter="2026", rules_ordered=["r1"], mutation_policy="staged")
        self.assertEqual(DecisionContract.from_dict(dc.to_dict()), dc)

        er = ExecutionResult(True, "/tmp/work/candidate_output", "/tmp/work/staged.json", False, "ok")
        self.assertEqual(ExecutionResult.from_dict(er.to_dict()), er)

        cv = CriticVerdict("PASS", [], "", [])
        self.assertEqual(CriticVerdict.from_dict(cv.to_dict()), cv)


class TestModelResolutionAndReasoning(unittest.TestCase):
    def test_suffix_resolution_phase1_and_phase2_orderings(self) -> None:
        phase1 = "vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-pro"
        phase2 = "alt-org/v-flash,alt-org/v-pro,alt-org/v-swift"

        m1 = parse_models_env(phase1)
        self.assertEqual(resolve_model_id(ModelTier.SWIFT, m1), "vnptai-hackathon-2026/v-swift")
        self.assertEqual(resolve_model_id(ModelTier.FLASH, m1), "vnptai-hackathon-2026/v-flash")
        self.assertEqual(resolve_model_id(ModelTier.PRO, m1), "vnptai-hackathon-2026/v-pro")

        m2 = parse_models_env(phase2)
        self.assertEqual(resolve_model_id(ModelTier.SWIFT, m2), "alt-org/v-swift")
        self.assertEqual(resolve_model_id(ModelTier.FLASH, m2), "alt-org/v-flash")
        self.assertEqual(resolve_model_id(ModelTier.PRO, m2), "alt-org/v-pro")

    def test_reasoning_params_validation_and_floor(self) -> None:
        extra, eff, mt = validate_reasoning_params(ModelTier.FLASH, True, None, 1024)
        self.assertEqual(extra, {"chat_template_kwargs": {"enable_thinking": True}})
        self.assertIsNone(eff)
        self.assertEqual(mt, 8192)

        extra, eff, mt = validate_reasoning_params(ModelTier.SWIFT, False, None, 512)
        self.assertEqual(extra, {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertIsNone(eff)
        self.assertEqual(mt, 512)

        extra, eff, mt = validate_reasoning_params(ModelTier.PRO, False, "xhigh", 2048)
        self.assertIsNone(extra)
        self.assertEqual(eff, "xhigh")
        self.assertEqual(mt, 8192)

        extra, eff, mt = validate_reasoning_params(ModelTier.PRO, False, None, 1000)
        self.assertIsNone(extra)
        self.assertIsNone(eff)
        self.assertEqual(mt, 1000)

        for bad in ("minimal", "high", "max"):
            with self.assertRaises(ValueError):
                validate_reasoning_params(ModelTier.PRO, False, bad, 8192)

        with self.assertRaises(ValueError):
            validate_reasoning_params(ModelTier.FLASH, False, "low", 8192)

    def test_sanitize_messages_strips_system_images(self) -> None:
        msgs = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "rules"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
                ],
            },
        ]
        cleaned = sanitize_messages(msgs)
        self.assertEqual(cleaned[0]["content"], "rules")
        self.assertIsInstance(cleaned[1]["content"], list)
        self.assertEqual(cleaned[1]["content"][0]["type"], "image_url")


class TestGatewayAsync(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        reset_governor_state()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.logs_dir = Path(self.tmpdir.name)
        self.models = "p/v-flash,p/v-pro,p/v-swift"
        self.secret_key = "sk-super-secret-test-key-9876"

    async def asyncTearDown(self) -> None:
        self.tmpdir.cleanup()
        reset_governor_state()

    def _make_gateway(self, create_mock: AsyncMock, deadline: float | None = None) -> LLMGateway:
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        return LLMGateway(
            base_url="https://example.test/v1",
            api_key=self.secret_key,
            logs_dir=self.logs_dir,
            models_env=self.models,
            deadline_monotonic=deadline,
            client=client,
        )

    async def test_trajectory_image_stripping_redaction_and_context(self) -> None:
        create = AsyncMock(
            return_value=_fake_completion(
                f"echo {self.secret_key}",
                model="p/v-swift",
                prompt_tokens=100,
                completion_tokens=20,
            )
        )
        gw = self._make_gateway(create)
        img_uri = "data:image/png;base64," + ("A" * 200)
        resp = await gw.complete(
            ModelTier.SWIFT,
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_uri}}]},
            ],
            stage="ingest_vision",
            thinking=False,
        )
        self.assertEqual(resp.total_tokens, 120)
        traj_text = (self.logs_dir / "trajectory.json").read_text(encoding="utf-8")
        self.assertNotIn(self.secret_key, traj_text)
        self.assertNotIn("A" * 50, traj_text)
        self.assertIn("[REDACTED]", traj_text)
        data = json.loads(traj_text)
        self.assertEqual(len(data["steps"]), 1)
        self.assertEqual(data["steps"][0]["stage"], "ingest_vision")
        self.assertEqual(data["steps"][0]["response_id"], "resp_123")
        img_meta = data["steps"][0]["request_meta"]["messages_preview"][-1]["content"][0]["image_url"]["url"]
        self.assertEqual(img_meta["type"], "image_ref")
        self.assertEqual(img_meta["len"], 200)
        self.assertTrue(len(img_meta["sha256"]) == 16)

        ctx = AgentContext()
        gw.update_context(ctx)
        self.assertEqual(ctx.n_input_tokens, 100)
        self.assertEqual(ctx.n_output_tokens, 20)
        self.assertIn("p/v-swift", ctx.model_usage)

    async def test_complete_json_fence_stripping_and_repair(self) -> None:
        # First call returns fenced valid JSON
        create1 = AsyncMock(return_value=_fake_completion("```json\n{\"ok\": true}\n```"))
        gw1 = self._make_gateway(create1)
        obj1, _ = await gw1.complete_json(ModelTier.FLASH, [{"role": "user", "content": "x"}], stage="s1")
        self.assertEqual(obj1, {"ok": True})
        self.assertEqual(create1.await_count, 1)

        # Second scenario: malformed JSON triggers one repair retry
        create2 = AsyncMock(
            side_effect=[
                _fake_completion("{not valid json"),
                _fake_completion('{"repaired": 42}'),
            ]
        )
        gw2 = self._make_gateway(create2)
        obj2, _ = await gw2.complete_json(ModelTier.PRO, [{"role": "user", "content": "x"}], stage="s2")
        self.assertEqual(obj2, {"repaired": 42})
        self.assertEqual(create2.await_count, 2)

    async def test_rate_limit_429_retry_sleep(self) -> None:
        rl_err = _make_api_error(RateLimitError, 429, "rate limit exceeded", {"Retry-After": "1"})
        create = AsyncMock(side_effect=[rl_err, _fake_completion("recovered")])
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)

        with patch("st_osv.governor.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            resp = await gw.complete(
                ModelTier.FLASH,
                [{"role": "user", "content": "hi"}],
                stage="rl_test",
            )
        self.assertEqual(resp.content, "recovered")
        self.assertEqual(create.await_count, 2)
        mock_sleep.assert_awaited()
        slept = mock_sleep.await_args_list[0].args[0]
        self.assertGreaterEqual(slept, 1.0)

    async def test_rolling_window_rpm_pacing(self) -> None:
        bucket, _ = _get_bucket_and_lock(self.secret_key)
        now = time.monotonic()
        for _ in range(DEFAULT_RPM_LIMIT):
            bucket.reserve(now - 58.0, ModelTier.FLASH, 100)
        wait = bucket.required_wait(now, ModelTier.FLASH, 100)
        self.assertGreater(wait, 1.0)
        self.assertLessEqual(wait, 2.5)

    async def test_500_format_error_not_retried(self) -> None:
        err = _make_api_error(InternalServerError, 500, "Invalid parameter: reasoning_effort")
        create = AsyncMock(side_effect=err)
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)
        with self.assertRaises(InternalServerError):
            await gw.complete(ModelTier.PRO, [{"role": "user", "content": "hi"}], stage="bad500")
        self.assertEqual(create.await_count, 1)

    async def test_502_bad_gateway_retried_as_transient(self) -> None:
        err = _make_api_error(
            InternalServerError,
            502,
            "An invalid response was received from the upstream server",
        )
        create = AsyncMock(side_effect=[err, _fake_completion("recovered after 502")])
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)
        with patch("st_osv.governor.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            resp = await gw.complete(
                ModelTier.PRO,
                [{"role": "user", "content": "hi"}],
                stage="gw502",
            )
        self.assertEqual(resp.content, "recovered after 502")
        self.assertEqual(create.await_count, 2)
        mock_sleep.assert_awaited()

        # Even if status_code == 500, upstream/bad-gateway phrasing is transient.
        err_500_upstream = _make_api_error(
            InternalServerError,
            500,
            "Invalid response from bad gateway / upstream server",
        )
        from st_osv.governor import is_format_error_500

        self.assertFalse(is_format_error_500(err))
        self.assertFalse(is_format_error_500(err_500_upstream))

    async def test_bad_request_context_overflow_compacts_once(self) -> None:
        err = _make_api_error(BadRequestError, 400, "maximum context length exceeded")
        create = AsyncMock(side_effect=[err, _fake_completion("compacted ok")])
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)
        long_msg = "x" * 30000
        resp = await gw.complete(
            ModelTier.SWIFT,
            [{"role": "system", "content": "s"}, {"role": "user", "content": long_msg}],
            stage="overflow",
        )
        self.assertEqual(resp.content, "compacted ok")
        self.assertEqual(create.await_count, 2)
        sent_user = create.await_args_list[1].kwargs["messages"][1]["content"]
        self.assertIn("COMPACTED FOR CONTEXT LIMIT", sent_user)

    async def test_pro_timeout_steps_down_reasoning_effort(self) -> None:
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        timeout_err = APITimeoutError(request=req)
        create = AsyncMock(
            side_effect=[
                timeout_err,
                timeout_err,
                _fake_completion("low succeeded", model="p/v-pro"),
            ]
        )
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)
        with patch("st_osv.governor.asyncio.sleep", new_callable=AsyncMock):
            resp = await gw.complete(
                ModelTier.PRO,
                [{"role": "user", "content": "plan"}],
                stage="planner",
                reasoning_effort="xhigh",
                max_tokens=16384,
            )
        self.assertEqual(resp.content, "low succeeded")
        self.assertEqual(create.await_count, 3)
        efforts = [call.kwargs.get("reasoning_effort") for call in create.await_args_list]
        self.assertEqual(efforts, ["xhigh", "medium", "low"])

    async def test_pro_low_timeout_steps_down_to_none(self) -> None:
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        timeout_err = APITimeoutError(request=req)
        create = AsyncMock(
            side_effect=[
                timeout_err,
                _fake_completion("no-reasoning succeeded", model="p/v-pro"),
            ]
        )
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)
        with patch("st_osv.governor.asyncio.sleep", new_callable=AsyncMock):
            resp = await gw.complete(
                ModelTier.PRO,
                [{"role": "user", "content": "plan"}],
                stage="planner",
                reasoning_effort="low",
                max_tokens=8192,
            )
        self.assertEqual(resp.content, "no-reasoning succeeded")
        self.assertEqual(create.await_count, 2)
        self.assertEqual(create.await_args_list[0].kwargs.get("reasoning_effort"), "low")
        self.assertNotIn("reasoning_effort", create.await_args_list[1].kwargs)

    async def test_empty_content_length_retry_expands_tokens(self) -> None:
        create = AsyncMock(
            side_effect=[
                _fake_completion("", finish_reason="length", reasoning_content="thinking..."),
                _fake_completion("final answer", finish_reason="stop"),
            ]
        )
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)
        resp = await gw.complete(
            ModelTier.FLASH,
            [{"role": "user", "content": "solve"}],
            stage="reason",
            thinking=True,
            max_tokens=8192,
        )
        self.assertEqual(resp.content, "final answer")
        self.assertEqual(create.await_args_list[0].kwargs["max_tokens"], 8192)
        self.assertEqual(create.await_args_list[1].kwargs["max_tokens"], 16384)


    async def test_timeout_override_passed_to_sdk(self) -> None:
        create = AsyncMock(return_value=_fake_completion("fast ok", model="p/v-swift"))
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)
        resp = await gw.complete(
            ModelTier.SWIFT,
            [{"role": "user", "content": "click"}],
            stage="gui_step",
            timeout_override=45.0,
        )
        self.assertEqual(resp.content, "fast ok")
        self.assertEqual(create.await_args.kwargs["timeout"], 45.0)

        # Also verify complete_json forwards timeout_override
        create_json = AsyncMock(return_value=_fake_completion('{"a": 1}', model="p/v-swift"))
        gw2 = self._make_gateway(create_json, deadline=time.monotonic() + 300)
        obj, _ = await gw2.complete_json(
            ModelTier.SWIFT,
            [{"role": "user", "content": "json"}],
            stage="gui_json",
            timeout_override=30.0,
        )
        self.assertEqual(obj, {"a": 1})
        self.assertEqual(create_json.await_args.kwargs["timeout"], 30.0)

    async def test_tool_calls_preserved_and_logged(self) -> None:
        raw_tc = SimpleNamespace(
            id="call_abc123",
            type="function",
            function=SimpleNamespace(name="run_python", arguments='{"code": "print(1)", "purpose": "test"}'),
        )
        create = AsyncMock(
            return_value=_fake_completion(
                "",
                model="p/v-pro",
                finish_reason="tool_calls",
                tool_calls=[raw_tc],
            )
        )
        gw = self._make_gateway(create, deadline=time.monotonic() + 300)
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_prev",
                        "type": "function",
                        "function": {"name": "run_python", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_prev", "content": "prev_out"},
        ]
        resp = await gw.complete(
            ModelTier.PRO,
            msgs,
            stage="code_tool_loop",
            tools=[{"type": "function", "function": {"name": "run_python", "parameters": {"type": "object"}}}],
            tool_choice="auto",
            parallel_tool_calls=False,
        )
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0]["id"], "call_abc123")
        self.assertEqual(resp.tool_calls[0]["function"]["name"], "run_python")
        self.assertEqual(resp.tool_calls[0]["function"]["arguments"], '{"code": "print(1)", "purpose": "test"}')

        traj = json.loads((self.logs_dir / "trajectory.json").read_text(encoding="utf-8"))
        step = traj["steps"][0]
        self.assertEqual(step["tool_calls"][0]["id"], "call_abc123")
        # Request preview preserves tool_call_id on tool role message
        self.assertEqual(step["request_meta"]["messages_preview"][-1]["tool_call_id"], "call_prev")
        self.assertEqual(step["request_meta"]["governor_wait_s"], 0.0)

    async def test_governor_wait_s_accumulates_in_req_meta_and_context(self) -> None:
        bucket, _ = _get_bucket_and_lock(self.secret_key)
        clock = [1000.0]

        def fake_monotonic() -> float:
            return clock[0]

        async def fake_sleep(seconds: float) -> None:
            clock[0] += seconds

        # Saturate FLASH tier so the first call must wait ~2.0s (+ jitter).
        bucket.reserve(clock[0] - 58.0, ModelTier.FLASH, 76_000)

        create = AsyncMock(
            side_effect=[
                _fake_completion("paced", model="p/v-flash"),
                _fake_completion("unpaced", model="p/v-swift"),
            ]
        )
        gw = self._make_gateway(create, deadline=clock[0] + 300.0)
        with (
            patch("st_osv.governor.time.monotonic", side_effect=fake_monotonic),
            patch("st_osv.governor.asyncio.sleep", side_effect=fake_sleep) as mock_sleep,
        ):
            await gw.complete(
                ModelTier.FLASH,
                [{"role": "user", "content": "x" * 4000}],
                stage="paced_stage",
            )
            await gw.complete(
                ModelTier.SWIFT,
                [{"role": "user", "content": "short"}],
                stage="unpaced_stage",
            )

        self.assertGreaterEqual(mock_sleep.await_count, 1)
        total_slept = sum(call.args[0] for call in mock_sleep.await_args_list)
        self.assertGreater(total_slept, 2.0)
        self.assertAlmostEqual(gw.governor_wait_s, total_slept, places=6)

        traj = json.loads((self.logs_dir / "trajectory.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            traj["steps"][0]["request_meta"]["governor_wait_s"], round(total_slept, 3), places=3
        )
        self.assertEqual(traj["steps"][1]["request_meta"]["governor_wait_s"], 0.0)

        ctx = AgentContext()
        gw.update_context(ctx)
        self.assertAlmostEqual(ctx.metadata["governor_wait_s"], round(total_slept, 3), places=3)

    def test_extract_json_object_repairs_truncated_and_unterminated_strings(self) -> None:
        # 1. Truncated string inside array (like d6.cong-tac-phi.s0100)
        truncated_dossier = (
            '{\n  "task_summary": "Process pending requests",\n'
            '  "rules": ["Rule 1", "Rule 2"],\n'
            '  "exceptions": ["Rambling text that got cut off mid-sentence'
        )
        repaired = extract_json_object(truncated_dossier)
        self.assertEqual(repaired["task_summary"], "Process pending requests")
        self.assertEqual(repaired["rules"], ["Rule 1", "Rule 2"])
        self.assertEqual(len(repaired["exceptions"]), 1)
        self.assertTrue(repaired["exceptions"][0].startswith("Rambling text"))

        # 2. Truncated mid-escape (lone backslash and incomplete \uXXXX)
        self.assertEqual(
            extract_json_object('{"a": 1, "b": "hello\\'),
            {"a": 1, "b": "hello"},
        )
        self.assertEqual(
            extract_json_object('{"a": 1, "b": "hello\\u00'),
            {"a": 1, "b": "hello"},
        )

        # 3. Truncated mid-key rewinds to last comma
        self.assertEqual(
            extract_json_object('{"a": 1, "dangling_ke'),
            {"a": 1},
        )

        # 4. Truncated after colon or mid-literal
        self.assertEqual(
            extract_json_object('{"a": 1, "b":'),
            {"a": 1, "b": None},
        )
        self.assertEqual(
            extract_json_object('{"a": 1, "b": tru'),
            {"a": 1, "b": None},
        )

        # 5. Unclosed markdown fence + trailing comma + literal newline in string
        fenced = '```json\n{"a": "line1\nline2", "items": [1, 2,], "cut": "val'
        repaired_fenced = extract_json_object(fenced)
        self.assertEqual(repaired_fenced["items"], [1, 2])
        self.assertEqual(repaired_fenced["cut"], "val")

        # 6. Completely invalid non-JSON still raises ValueError
        for bad in ("", "   ", "{not valid json", "just prose without json"):
            with self.assertRaises(ValueError):
                extract_json_object(bad)

    async def test_complete_json_truncated_degeneration_switches_fast_tier_and_salvages(self) -> None:
        long_truncated = (
            '{"task_summary": "Reimburse travel", "rules": ["R1"], "exceptions": ["'
            + ("repeat " * 700)
        )
        # Case A: FLASH hits length degeneration -> repair switches to SWIFT with short preview & succeeds
        create_a = AsyncMock(
            side_effect=[
                _fake_completion(long_truncated, model="p/v-flash", finish_reason="length"),
                _fake_completion(
                    '{"task_summary": "Reimburse travel", "rules": ["R1"], "exceptions": []}',
                    model="p/v-swift",
                    finish_reason="stop",
                ),
            ]
        )
        gw_a = self._make_gateway(create_a, deadline=time.monotonic() + 300)
        obj_a, _ = await gw_a.complete_json(
            ModelTier.FLASH,
            [{"role": "user", "content": "summarize"}],
            stage="ingestion_dossier_flash",
            max_tokens=4096,
        )
        self.assertEqual(obj_a["task_summary"], "Reimburse travel")
        self.assertEqual(create_a.await_count, 2)
        repair_kwargs = create_a.await_args_list[1].kwargs
        self.assertEqual(repair_kwargs["model"], "p/v-swift")
        self.assertNotIn("reasoning_effort", repair_kwargs)
        # Ensure we did NOT echo the entire 5000+ char loop back to the repair call
        repair_assistant_msg = repair_kwargs["messages"][-2]["content"]
        self.assertLess(len(repair_assistant_msg), 1400)

        # Case B: Both initial AND repair truncate -> salvages richest JSON without raising ValueError
        create_b = AsyncMock(
            side_effect=[
                _fake_completion(long_truncated, model="p/v-flash", finish_reason="length"),
                _fake_completion(
                    '{"task_summary": "Reimburse travel", "rules": ["R1", "R2"], "notes": "cut off',
                    model="p/v-swift",
                    finish_reason="length",
                ),
            ]
        )
        gw_b = self._make_gateway(create_b, deadline=time.monotonic() + 300)
        obj_b, _ = await gw_b.complete_json(
            ModelTier.FLASH,
            [{"role": "user", "content": "summarize"}],
            stage="ingestion_dossier_flash",
            max_tokens=4096,
        )
        self.assertEqual(obj_b["task_summary"], "Reimburse travel")
        self.assertEqual(obj_b["rules"], ["R1", "R2"])

        # Case C: Low time budget (<= 30s) skips LLM repair retry and salvages directly
        create_c = AsyncMock(
            return_value=_fake_completion(
                '{"verdict": "PASS", "defects": ["cut off',
                model="p/v-pro",
                finish_reason="length",
            )
        )
        gw_c = self._make_gateway(create_c, deadline=time.monotonic() + 25.0)
        obj_c, _ = await gw_c.complete_json(
            ModelTier.PRO,
            [{"role": "user", "content": "verify"}],
            stage="verifier_critic",
            reasoning_effort="low",
            max_tokens=8192,
        )
        self.assertEqual(create_c.await_count, 1)
        self.assertEqual(obj_c["verdict"], "PASS")

    async def test_pro_empty_length_steps_down_effort_and_repair_disables_reasoning(self) -> None:
        # 1. PRO with reasoning_effort="low" hits length with empty content -> steps down to None
        create = AsyncMock(
            side_effect=[
                _fake_completion("", model="p/v-pro", finish_reason="length", reasoning_content="think..."),
                _fake_completion('{"verdict": "PASS", "defects": []}', model="p/v-pro", finish_reason="stop"),
            ]
        )
        gw = self._make_gateway(create, deadline=time.monotonic() + 200.0)
        obj, _ = await gw.complete_json(
            ModelTier.PRO,
            [{"role": "user", "content": "audit"}],
            stage="verifier_critic",
            reasoning_effort="low",
            max_tokens=8192,
        )
        self.assertEqual(obj["verdict"], "PASS")
        self.assertEqual(create.await_count, 2)
        self.assertEqual(create.await_args_list[0].kwargs.get("reasoning_effort"), "low")
        self.assertNotIn("reasoning_effort", create.await_args_list[1].kwargs)

        # 2. If PRO returns malformed JSON, complete_json repair call NEVER sets reasoning_effort
        create2 = AsyncMock(
            side_effect=[
                _fake_completion("not json at all", model="p/v-pro", finish_reason="stop"),
                _fake_completion('{"verdict": "FAIL"}', model="p/v-pro", finish_reason="stop"),
            ]
        )
        gw2 = self._make_gateway(create2, deadline=time.monotonic() + 200.0)
        obj2, _ = await gw2.complete_json(
            ModelTier.PRO,
            [{"role": "user", "content": "audit"}],
            stage="verifier_critic",
            reasoning_effort="medium",
            max_tokens=8192,
        )
        self.assertEqual(obj2, {"verdict": "FAIL"})
        self.assertNotIn("reasoning_effort", create2.await_args_list[1].kwargs)

    async def test_timeout_tier_fallback_clamping_and_complete_json_recovery(self) -> None:
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        timeout_err = APITimeoutError(request=req)

        # 1. SWIFT times out with 60s left (<95s) -> falls back to FLASH with clamped timeout
        create_fb = AsyncMock(
            side_effect=[
                timeout_err,
                _fake_completion("flash saved the day", model="p/v-flash"),
            ]
        )
        gw_fb = self._make_gateway(create_fb, deadline=time.monotonic() + 60.0)
        with patch("st_osv.governor.asyncio.sleep", new_callable=AsyncMock):
            resp = await gw_fb.complete(
                ModelTier.SWIFT,
                [{"role": "user", "content": "go"}],
                stage="code_turn",
            )
        self.assertEqual(resp.content, "flash saved the day")
        self.assertEqual(create_fb.await_count, 2)
        self.assertEqual(create_fb.await_args_list[0].kwargs["model"], "p/v-swift")
        # Initial call clamped timeout below 90s when only 60s left
        self.assertLessEqual(create_fb.await_args_list[0].kwargs["timeout"], 41.0)
        self.assertEqual(create_fb.await_args_list[1].kwargs["model"], "p/v-flash")

        # 2. PRO low -> steps down to None -> times out -> falls back to SWIFT
        create_pro = AsyncMock(
            side_effect=[
                timeout_err,
                timeout_err,
                _fake_completion('{"ok": true}', model="p/v-swift"),
            ]
        )
        gw_pro = self._make_gateway(create_pro, deadline=time.monotonic() + 200.0)
        with patch("st_osv.governor.asyncio.sleep", new_callable=AsyncMock):
            obj, _ = await gw_pro.complete_json(
                ModelTier.PRO,
                [{"role": "user", "content": "plan"}],
                stage="planner",
                reasoning_effort="low",
                max_tokens=8192,
            )
        self.assertEqual(obj, {"ok": True})
        self.assertEqual(create_pro.await_args_list[0].kwargs["model"], "p/v-pro")
        self.assertEqual(create_pro.await_args_list[0].kwargs.get("reasoning_effort"), "low")
        self.assertEqual(create_pro.await_args_list[1].kwargs["model"], "p/v-pro")
        self.assertNotIn("reasoning_effort", create_pro.await_args_list[1].kwargs)
        self.assertEqual(create_pro.await_args_list[2].kwargs["model"], "p/v-swift")

        # 3. Unrecoverable APITimeoutError in complete_json returns recoverable ({}, timeout resp)
        create_dead = AsyncMock(side_effect=timeout_err)
        gw_dead = self._make_gateway(create_dead, deadline=time.monotonic() + 15.0)
        obj_dead, resp_dead = await gw_dead.complete_json(
            ModelTier.PRO,
            [{"role": "user", "content": "verify"}],
            stage="verifier_critic",
            reasoning_effort="low",
            max_tokens=8192,
        )
        self.assertEqual(obj_dead, {})
        self.assertEqual(resp_dead.finish_reason, "timeout")

    async def test_rate_limit_429_releases_reserved_tokens_and_caps_rollover_sleep(self) -> None:
        bucket, _ = _get_bucket_and_lock(self.secret_key)
        # Seed bucket with a very recent entry so full rollover would be ~59s.
        bucket.reserve(time.monotonic() - 1.0, ModelTier.FLASH, 10_000)

        rl_err = _make_api_error(RateLimitError, 429, "rate limit exceeded")
        create = AsyncMock(side_effect=[rl_err, _fake_completion("ok", prompt_tokens=10, completion_tokens=5)])
        gw = self._make_gateway(create, deadline=time.monotonic() + 300.0)

        with patch("st_osv.governor.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            resp = await gw.complete(
                ModelTier.FLASH,
                [{"role": "user", "content": "hi"}],
                stage="rl_cap_test",
            )
        self.assertEqual(resp.content, "ok")
        # First 429 rollover sleep without Retry-After must be capped at ~15s + jitter (< 17s), not ~59s!
        slept = mock_sleep.await_args_list[0].args[0]
        self.assertLessEqual(slept, 16.5)
        # The rejected 429 reservation entry must have had its tokens zeroed out.
        zero_entries = [e for e in bucket.entries if e.tokens == 0]
        self.assertGreaterEqual(len(zero_entries), 1)


class TestGovernorTuningAndRouting(unittest.TestCase):
    def setUp(self) -> None:
        reset_governor_state()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.logs_dir = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()
        reset_governor_state()

    def _make_sync_gateway(self, models_env: str = "p/v-flash,p/v-swift,p/v-pro") -> LLMGateway:
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())))
        return LLMGateway(
            base_url="https://example.test/v1",
            api_key="sk-routing-test-key",
            logs_dir=self.logs_dir,
            models_env=models_env,
            client=client,
        )

    def test_tuned_defaults_within_btc_ceilings(self) -> None:
        self.assertEqual(DEFAULT_RPM_LIMIT, 19)
        self.assertLessEqual(DEFAULT_RPM_LIMIT, 20)
        self.assertEqual(DEFAULT_TOTAL_TPM_LIMIT, 192_000)
        self.assertLessEqual(DEFAULT_TOTAL_TPM_LIMIT, 200_000)
        self.assertEqual(DEFAULT_TIER_TPM_LIMITS[ModelTier.FLASH], 77_000)
        self.assertLessEqual(DEFAULT_TIER_TPM_LIMITS[ModelTier.FLASH], 80_000)
        self.assertEqual(DEFAULT_TIER_TPM_LIMITS[ModelTier.SWIFT], 64_000)
        self.assertLessEqual(DEFAULT_TIER_TPM_LIMITS[ModelTier.SWIFT], 66_700)
        self.assertEqual(DEFAULT_TIER_TPM_LIMITS[ModelTier.PRO], 51_000)
        self.assertLessEqual(DEFAULT_TIER_TPM_LIMITS[ModelTier.PRO], 53_300)

    def test_env_overrides_valid_and_invalid(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "ST_OSV_RPM_LIMIT": "12",
                "ST_OSV_TOTAL_TPM_LIMIT": "150000",
                "ST_OSV_FLASH_TPM_LIMIT": "60000",
                "ST_OSV_SWIFT_TPM_LIMIT": "50000",
                "ST_OSV_PRO_TPM_LIMIT": "40000",
            },
            clear=False,
        ):
            bucket = _GovernorBucket()
            self.assertEqual(bucket.rpm_limit, 12)
            self.assertEqual(bucket.total_tpm_limit, 150_000)
            self.assertEqual(bucket.tier_tpm_limits[ModelTier.FLASH], 60_000)
            self.assertEqual(bucket.tier_tpm_limits[ModelTier.SWIFT], 50_000)
            self.assertEqual(bucket.tier_tpm_limits[ModelTier.PRO], 40_000)

            # Explicit constructor arg takes precedence over env override
            custom = _GovernorBucket(rpm_limit=7)
            self.assertEqual(custom.rpm_limit, 7)

        with (
            patch.dict(
                "os.environ",
                {
                    "ST_OSV_RPM_LIMIT": "not-an-int",
                    "ST_OSV_TOTAL_TPM_LIMIT": "0",
                    "ST_OSV_FLASH_TPM_LIMIT": "-100",
                    "ST_OSV_SWIFT_TPM_LIMIT": "12.5",
                    "ST_OSV_PRO_TPM_LIMIT": "",
                },
                clear=False,
            ),
            self.assertLogs("st_osv.governor", level="WARNING") as logs,
        ):
            bucket = _GovernorBucket()
            self.assertEqual(bucket.rpm_limit, DEFAULT_RPM_LIMIT)
            self.assertEqual(bucket.total_tpm_limit, DEFAULT_TOTAL_TPM_LIMIT)
            self.assertEqual(bucket.tier_tpm_limits, DEFAULT_TIER_TPM_LIMITS)
        self.assertEqual(len(logs.output), 4)

    def test_estimate_messages_tokens_formula(self) -> None:
        self.assertEqual(estimate_messages_tokens([{"role": "user", "content": "hi"}], None), 64 + 1024)
        self.assertEqual(
            estimate_messages_tokens([{"role": "user", "content": "a" * 4000}], 8192),
            1000 + 1536,
        )
        img_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "b" * 400},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                ],
            }
        ]
        self.assertEqual(estimate_messages_tokens(img_msgs, 500), (100 + 1024) + 500)

    def test_estimated_wait_is_non_blocking_and_non_mutating(self) -> None:
        gw = self._make_sync_gateway()
        from st_osv.governor import _get_bucket

        bucket = _get_bucket(gw.api_key)
        now = 2000.0
        # Insert one expired entry and one recent entry saturating FLASH
        bucket.reserve(now - 65.0, ModelTier.FLASH, 50_000)
        bucket.reserve(now - 50.0, ModelTier.FLASH, 76_000)

        with patch("st_osv.governor.time.monotonic", return_value=now):
            w_flash = gw.estimated_wait(ModelTier.FLASH, [{"role": "user", "content": "a" * 4000}])
            w_swift = gw.estimated_wait(ModelTier.SWIFT, [{"role": "user", "content": "a" * 4000}])

        self.assertAlmostEqual(w_flash, 10.0, places=3)
        self.assertEqual(w_swift, 0.0)
        # Non-mutating: both original entries remain untouched (no prune, no reserve)
        self.assertEqual(len(bucket.entries), 2)

    def test_pick_available_tier_behavior(self) -> None:
        gw = self._make_sync_gateway()
        from st_osv.governor import _get_bucket

        bucket = _get_bucket(gw.api_key)
        now = 3000.0
        msgs = [{"role": "user", "content": "a" * 4000}]

        with self.assertRaises(ValueError):
            gw.pick_available_tier([], msgs)

        # FLASH waits ~10s, SWIFT waits 0s -> picks SWIFT
        bucket.reserve(now - 50.0, ModelTier.FLASH, 76_000)
        with patch("st_osv.governor.time.monotonic", return_value=now):
            picked = gw.pick_available_tier([ModelTier.FLASH, ModelTier.SWIFT], msgs)
        self.assertEqual(picked, ModelTier.SWIFT)

        # FLASH waits ~2s (<= max_acceptable_wait=3.0), SWIFT waits 0s -> picks FIRST acceptable (FLASH)
        reset_governor_state()
        bucket = _get_bucket(gw.api_key)
        bucket.reserve(now - 58.0, ModelTier.FLASH, 76_000)
        with patch("st_osv.governor.time.monotonic", return_value=now):
            picked = gw.pick_available_tier(
                [ModelTier.FLASH, ModelTier.SWIFT], msgs, max_acceptable_wait=3.0
            )
        self.assertEqual(picked, ModelTier.FLASH)

        # Both exceed max_acceptable_wait: FLASH waits 15s, SWIFT waits 5s -> picks smallest wait (SWIFT)
        reset_governor_state()
        bucket = _get_bucket(gw.api_key)
        bucket.reserve(now - 45.0, ModelTier.FLASH, 76_000)
        bucket.reserve(now - 55.0, ModelTier.SWIFT, 63_000)
        with patch("st_osv.governor.time.monotonic", return_value=now):
            picked = gw.pick_available_tier(
                [ModelTier.FLASH, ModelTier.SWIFT], msgs, max_acceptable_wait=3.0
            )
        self.assertEqual(picked, ModelTier.SWIFT)

        # Skips tiers absent from model_map unless fallback is needed
        gw_swift_only = self._make_sync_gateway(models_env="p/v-swift")
        with patch("st_osv.governor.time.monotonic", return_value=now):
            picked = gw_swift_only.pick_available_tier([ModelTier.FLASH, ModelTier.SWIFT], msgs)
        self.assertEqual(picked, ModelTier.SWIFT)

        gw_pro_only = self._make_sync_gateway(models_env="p/v-pro")
        with patch("st_osv.governor.time.monotonic", return_value=now):
            picked = gw_pro_only.pick_available_tier([ModelTier.FLASH, ModelTier.SWIFT], msgs)
        self.assertIn(picked, (ModelTier.FLASH, ModelTier.SWIFT))


class TestKitHelpersBundle(unittest.TestCase):
    def _load_helpers(self) -> dict:
        ns: dict = {}
        exec(compile(KIT_HELPERS_SOURCE, "kit_helpers.py", "exec"), ns)
        return ns

    def test_helpers_stdlib_only_ast(self) -> None:
        import ast
        import sys

        tree = ast.parse(KIT_HELPERS_SOURCE)
        stdlib = sys.stdlib_module_names
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import: {top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib, f"Non-stdlib import from: {top}")

    def test_read_and_write_sparse_xlsx(self) -> None:
        import zipfile

        kh = self._load_helpers()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "sample.xlsx"
            dst = Path(tmp) / "out.xlsx"
            with zipfile.ZipFile(src, "w") as zf:
                zf.writestr("[Content_Types].xml", "<Types/>")
                zf.writestr(
                    "xl/workbook.xml",
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    '<sheets><sheet name="Data" sheetId="1" r:id="rId1"/>'
                    '<sheet name="Other" sheetId="2" r:id="rId2"/></sheets></workbook>',
                )
                zf.writestr(
                    "xl/_rels/workbook.xml.rels",
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                    '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>',
                )
                zf.writestr(
                    "xl/sharedStrings.xml",
                    '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<si><t>Tên</t></si><si><r><t>Nguyễn </t></r><r><t>An</t></r></si></sst>',
                )
                # Sparse row 1 (A1 and D1 only) and skipped row 2 -> row 3 (B3, C3)
                zf.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData>'
                    '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="D1" s="5"><v>100</v></c></row>'
                    '<row r="3"><c r="B3" t="s"><v>1</v></c><c r="C3"><f>D1*2</f><v>200</v></c></row>'
                    '</sheetData></worksheet>',
                )
                zf.writestr(
                    "xl/worksheets/sheet2.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Untouched</t></is></c></row></sheetData>'
                    '</worksheet>',
                )

            all_sheets = kh["read_xlsx"](src)
            self.assertEqual(set(all_sheets.keys()), {"Data", "Other"})
            data_rows = all_sheets["Data"]
            self.assertEqual(len(data_rows), 3)
            self.assertEqual(data_rows[0], ["Tên", None, None, 100])
            self.assertEqual(data_rows[1], [None, None, None, None])
            self.assertEqual(data_rows[2], [None, "Nguyễn An", 200, None])

            # Write updates preserving Other sheet verbatim and clearing <v> for formula
            res = kh["write_xlsx_cells"](
                src,
                dst,
                "Data",
                {"D1": 250, "E1": "Ghi chú", "C3": "=D1*3"},
                recalc=False,
            )
            self.assertEqual(res["updated"], 3)
            updated = kh["read_xlsx"](dst, "Data")
            self.assertEqual(updated[0][3], 250)
            self.assertEqual(updated[0][4], "Ghi chú")
            self.assertEqual(updated[2][2], "=D1*3")
            # Untouched sheet preserved byte-for-byte
            with zipfile.ZipFile(src, "r") as z1, zipfile.ZipFile(dst, "r") as z2:
                self.assertEqual(z1.read("xl/worksheets/sheet2.xml"), z2.read("xl/worksheets/sheet2.xml"))

    def test_parse_html_preserves_case_forms_and_tables(self) -> None:
        kh = self._load_helpers()
        html_doc = """
        <html><body>
          <script>var ignored = 1;</script>
          <a href="/mail/M-302">Mail M-302</a>
          <a href="/files/BaoCao.PDF">Download PDF</a>
          <table>
            <tr><th>ID</th><th>Total</th></tr>
            <tr><td>DH-1</td><td>1.500.000</td></tr>
          </table>
          <form action="/admin/Tickets/YC-812" method="post">
            <input type="text" name="note" value="ok"/>
            <select name="status">
              <option value="DONE" selected>Hoàn thành</option>
              <option value="REFUSED">Từ chối</option>
            </select>
            <textarea name="reason">Lý do</textarea>
          </form>
        </body></html>
        """
        parsed = kh["parse_html"](html_doc, base_url="http://biz.local:8080/admin/")
        self.assertNotIn("ignored", parsed["text"])
        self.assertEqual(parsed["links"][0]["url"], "http://biz.local:8080/mail/M-302")
        self.assertEqual(parsed["attachments"][0]["url"], "http://biz.local:8080/files/BaoCao.PDF")
        self.assertEqual(parsed["tables"][0]["headers"], ["ID", "Total"])
        self.assertEqual(parsed["tables"][0]["rows"], [["DH-1", "1.500.000"]])
        form = parsed["forms"][0]
        self.assertEqual(form["resolved_action"], "http://biz.local:8080/admin/Tickets/YC-812")
        self.assertEqual(form["method"], "POST")
        sel = [f for f in form["fields"] if f["name"] == "status"][0]
        self.assertEqual(sel["options"][0]["value"], "DONE")
        self.assertTrue(sel["options"][0]["selected"])
        ta = [f for f in form["fields"] if f["name"] == "reason"][0]
        self.assertEqual(ta["value"], "Lý do")

    def test_phone_vnd_mojibake_and_save_helpers(self) -> None:
        kh = self._load_helpers()
        self.assertEqual(kh["norm_phone"]("+84 912.345.678"), "0912345678")
        self.assertEqual(kh["norm_phone"]("0084-903-111-222"), "0903111222")
        self.assertEqual(kh["norm_phone"]("0987 654 321"), "0987654321")

        self.assertEqual(kh["parse_vnd"]("1.234.567 VND"), 1234567)
        self.assertEqual(kh["parse_vnd"]("1,234,567.00 đ"), 1234567)
        self.assertEqual(kh["parse_vnd"]("2.5 triệu"), 2500000)
        self.assertEqual(kh["parse_vnd"]("(500.000)"), -500000)
        self.assertEqual(kh["parse_vnd"]("125k"), 125000)

        self.assertTrue(kh["check_mojibake"]("Nguyễn Văn An")["ok"])
        self.assertFalse(kh["check_mojibake"]("Nguy\ufffdn")["ok"])
        self.assertFalse(kh["check_mojibake"]("NguyÃªn")["ok"])

        with tempfile.TemporaryDirectory() as tmp:
            jp = kh["save_json"](Path(tmp) / "sub" / "a.json", {"ten": "Việt"})
            self.assertEqual(json.loads(jp.read_text(encoding="utf-8")), {"ten": "Việt"})
            cp = kh["save_csv"](Path(tmp) / "sub" / "a.csv", ["id", "ten"], [["1", "An"]])
            self.assertIn("id,ten\n1,An\n", cp.read_text(encoding="utf-8"))


class TestAgentMetadata(unittest.TestCase):
    def test_agent_contract_metadata(self) -> None:
        self.assertEqual(STOSVAgent.MODEL_CONNECTION, Terminus2.MODEL_CONNECTION)
        self.assertTrue(STOSVAgent.capabilities.base_url)
        self.assertEqual(STOSVAgent.name(), "st-osv")
        with tempfile.TemporaryDirectory() as tmp:
            agent = STOSVAgent(logs_dir=Path(tmp))
            self.assertEqual(agent.version(), "0.1.0")


    def test_is_better_candidate_prefers_newer_on_tie(self) -> None:
        attempt1 = ExecutionResult(
            success=True,
            candidate_output_dir="/tmp/work/candidate_output",
            staged_mutations_path=None,
            gui_applied=False,
            stdout_summary="v1",
            errors=[],
        )
        attempt2 = ExecutionResult(
            success=True,
            candidate_output_dir="/tmp/work/candidate_output",
            staged_mutations_path="/tmp/work/staged_mutations.json",
            gui_applied=False,
            stdout_summary="v2",
            errors=[],
        )
        self.assertTrue(_is_better_candidate(attempt2, attempt1))

        # A failing attempt must not replace a succeeding one.
        attempt3_fail = ExecutionResult(
            success=False,
            candidate_output_dir="/tmp/work/candidate_output",
            staged_mutations_path=None,
            gui_applied=False,
            stdout_summary="v3 fail",
            errors=["err"],
        )
        self.assertFalse(_is_better_candidate(attempt3_fail, attempt2))

    def test_agent_passthrough_and_helpers_upload_gating(self) -> None:
        cli_pure = ProbeReport(
            surface=SurfaceMode.CLI_FILES,
            extracted_texts={"/app/files/rule.txt": "short rule"},
        )
        self.assertTrue(_should_skip_ingestion_passthrough(cli_pure))
        cli_img = ProbeReport(
            surface=SurfaceMode.CLI_FILES,
            extracted_texts={"/app/files/rule.txt": "short rule"},
            image_files=["/app/files/inv.png"],
        )
        self.assertFalse(_should_skip_ingestion_passthrough(cli_img))
        cli_big = ProbeReport(
            surface=SurfaceMode.CLI_FILES,
            extracted_texts={"/app/files/big.txt": "x" * 41_000},
        )
        self.assertFalse(_should_skip_ingestion_passthrough(cli_big))
        http_probe = ProbeReport(surface=SurfaceMode.HTTP_WEB, extracted_texts={})
        self.assertFalse(_should_skip_ingestion_passthrough(http_probe))

        # Verify pure CLI_FILES uploads kit_helpers.py and skips run_ingestion
        # while GUI_HTTP NEVER uploads kit_helpers.py!
        async def _run_surface(probe: ProbeReport) -> tuple[AsyncMock, AsyncMock]:
            with tempfile.TemporaryDirectory() as tmp:
                agent = STOSVAgent(logs_dir=Path(tmp))
                upload_mock = AsyncMock()
                env = SimpleNamespace(upload_file=upload_mock, exec=AsyncMock())
                ctx = AgentContext()
                ingest_mock = AsyncMock(return_value=CaseDossier(task_summary="ingested"))
                exec_res = ExecutionResult(True, "/tmp/work/candidate_output", None, True, "ok", [], {})
                with (
                    patch("st_osv.agent.run_probe", AsyncMock(return_value=probe)),
                    patch("st_osv.agent.run_ingestion", ingest_mock),
                    patch("st_osv.agent.build_contract", AsyncMock(return_value=DecisionContract())),
                    patch("st_osv.agent.run_code_stage", AsyncMock(return_value=exec_res)),
                    patch("st_osv.agent.run_gui_stage", AsyncMock(return_value=exec_res)),
                    patch("st_osv.agent.verify_candidate", AsyncMock(return_value=CriticVerdict("PASS", [], "", []))),
                    patch("st_osv.agent.atomic_commit", AsyncMock(return_value=(True, "ok"))),
                    patch.dict(
                        "os.environ",
                        {
                            "VNPTAI_BASE_URL": "https://example.test/v1",
                            "VNPTAI_API_KEY": "sk-test",
                            "VNPTAI_MODELS": "p/v-flash,p/v-swift,p/v-pro",
                        },
                    ),
                ):
                    await agent.run("task", env, ctx)
                return upload_mock, ingest_mock

        cli_upload, cli_ingest = asyncio.run(_run_surface(cli_pure))
        self.assertEqual(cli_upload.await_count, 1)
        self.assertEqual(cli_upload.await_args.args[1], "/tmp/work/kit_helpers.py")
        self.assertEqual(cli_ingest.await_count, 0)

        gui_empty_upload, gui_empty_ingest = asyncio.run(_run_surface(ProbeReport(surface=SurfaceMode.GUI_HTTP)))
        self.assertEqual(gui_empty_upload.await_count, 0)
        self.assertEqual(gui_empty_ingest.await_count, 0)

        gui_x11_empty_upload, gui_x11_empty_ingest = asyncio.run(_run_surface(ProbeReport(surface=SurfaceMode.GUI_X11)))
        self.assertEqual(gui_x11_empty_upload.await_count, 0)
        self.assertEqual(gui_x11_empty_ingest.await_count, 0)

        gui_with_files = ProbeReport(
            surface=SurfaceMode.GUI_HTTP,
            extracted_texts={"/app/files/policy.txt": "voucher limit"},
        )
        self.assertFalse(_should_skip_ingestion_passthrough(gui_with_files))
        gui_files_upload, gui_files_ingest = asyncio.run(_run_surface(gui_with_files))
        self.assertEqual(gui_files_upload.await_count, 0)
        self.assertEqual(gui_files_ingest.await_count, 1)

    def test_agent_patch_attempt_wins_staged_mutations_on_pass(self) -> None:
        attempt1 = ExecutionResult(
            success=True,
            candidate_output_dir="/tmp/work/candidate_output",
            staged_mutations_path=None,
            gui_applied=False,
            stdout_summary="v1",
            errors=[],
        )
        attempt2 = ExecutionResult(
            success=True,
            candidate_output_dir="/tmp/work/candidate_output",
            staged_mutations_path="/tmp/work/staged_mutations.json",
            gui_applied=False,
            stdout_summary="v2",
            errors=[],
        )
        fake_probe = ProbeReport(surface=SurfaceMode.HTTP_WEB)
        fake_dossier = CaseDossier(task_summary="t")
        fake_contract = DecisionContract(scope_filter="all")
        commit_mock = AsyncMock(return_value=(True, "committed"))

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                agent = STOSVAgent(logs_dir=Path(tmp))
                env = SimpleNamespace()
                ctx = AgentContext()
                with (
                    patch("st_osv.agent.run_probe", AsyncMock(return_value=fake_probe)),
                    patch("st_osv.agent.run_ingestion", AsyncMock(return_value=fake_dossier)),
                    patch("st_osv.agent.build_contract", AsyncMock(return_value=fake_contract)),
                    patch("st_osv.agent.run_code_stage", AsyncMock(side_effect=[attempt1, attempt2])),
                    patch(
                        "st_osv.agent.verify_candidate",
                        AsyncMock(
                            side_effect=[
                                CriticVerdict("FAIL", ["missing staged mutation"], "stage it", []),
                                CriticVerdict("PASS", [], "", []),
                            ]
                        ),
                    ),
                    patch("st_osv.agent.atomic_commit", commit_mock),
                    patch.dict(
                        "os.environ",
                        {
                            "VNPTAI_BASE_URL": "https://example.test/v1",
                            "VNPTAI_API_KEY": "sk-test",
                            "VNPTAI_MODELS": "p/v-flash,p/v-swift,p/v-pro",
                        },
                    ),
                ):
                    await agent.run("do task", env, ctx)

        asyncio.run(_run())
        self.assertEqual(commit_mock.await_count, 1)
        committed_exec = commit_mock.await_args.args[2]
        self.assertEqual(committed_exec.staged_mutations_path, "/tmp/work/staged_mutations.json")


if __name__ == "__main__":
    unittest.main()
