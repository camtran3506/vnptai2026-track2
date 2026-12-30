"""Offline compliance tests for VNPT Track 2 Round 2 (Private Test) submission rules."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
from harbor.models.agent.context import AgentContext
from openai import APIConnectionError, InternalServerError, RateLimitError

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_SRC = REPO_ROOT / "harness" / "src"
if str(HARNESS_SRC) not in sys.path:
    sys.path.insert(0, str(HARNESS_SRC))

from harness.agent import VnptAgent
from harness.graph import build_agent_graph
from harness.models import build_model_roster
from harness.probe import EnvProbe
from harness.ratelimit import RateLimiter
from harness.tools import ToolExecutor, get_tool_schemas
from harness.trajectory import TrajectoryLogger

_PACK_SCRIPT = REPO_ROOT / "harness" / "scripts" / "pack_submission.py"
_SPEC = importlib.util.spec_from_file_location("pack_submission", _PACK_SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_PACK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PACK)


def _make_finish_response(model_id: str = "vnptai-hackathon-2026/v-swift") -> SimpleNamespace:
    return SimpleNamespace(
        id="chatcmpl-round2-ok",
        model=model_id,
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_fin",
                            type="function",
                            function=SimpleNamespace(name="finish", arguments='{"summary":"done"}'),
                        )
                    ],
                ),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=12, total_tokens=132),
    )


def _make_http_err(cls: type[Exception], status: int, message: str) -> Exception:
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    if cls is APIConnectionError:
        return APIConnectionError(message=message, request=req)
    resp = httpx.Response(status, request=req, json={"error": {"message": message}})
    return cls(message, response=resp, body={"error": {"message": message}})


class _FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class TestRound2SubmissionCompliance(unittest.IsolatedAsyncioTestCase):
    async def test_round2_model_order_flash_first_routes_to_swift_primary(self) -> None:
        round2_models = (
            "vnptai-hackathon-2026/v-flash,"
            "vnptai-hackathon-2026/v-swift,"
            "vnptai-hackathon-2026/v-pro"
        )
        models_called: list[str] = []

        async def _create(**kwargs):
            models_called.append(kwargs["model"])
            return _make_finish_response(kwargs["model"])

        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock(side_effect=_create)
        fake_client.close = AsyncMock()

        fake_env = MagicMock()
        fake_env.exec = AsyncMock(
            return_value=SimpleNamespace(return_code=0, stdout="", stderr="")
        )

        fake_probe = EnvProbe(
            gui_mode="none",
            has_session_cookie=False,
            has_gui_token=False,
            app_tree="",
            available_tools=["python3"],
            summary_text="[Environment Probe]\ngui_mode: none",
        )

        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            env_patch = {
                "VNPTAI_MODELS": round2_models,
                "VNPT_RATE_LIMIT_MODE": "shared",
            }
            with patch.dict(os.environ, env_patch, clear=False):
                agent = VnptAgent(logs_dir=logs_dir)
                fake_conn = SimpleNamespace(
                    resolved_base_url="https://example.invalid/v1",
                    api_key="dummy-round2-test-key",
                    model_id="vnptai-hackathon-2026/v-flash",
                )
                with (
                    patch.object(VnptAgent, "model_connection", new_callable=PropertyMock, return_value=fake_conn),
                    patch("harness.agent.AsyncOpenAI", return_value=fake_client),
                    patch("harness.agent.probe_environment", new=AsyncMock(return_value=fake_probe)),
                    patch("harness.agent.verify_expected_outputs", new=AsyncMock(return_value=(True, ""))),
                ):
                    ctx = AgentContext()
                    await agent.run("Do a simple CLI task", fake_env, ctx)

            self.assertGreaterEqual(len(models_called), 1)
            self.assertEqual(models_called[0], "vnptai-hackathon-2026/v-swift")
            traj_path = logs_dir / "trajectory.json"
            self.assertTrue(traj_path.is_file())
            traj = json.loads(traj_path.read_text(encoding="utf-8"))
            self.assertEqual(traj["stop_reason"], "finish_tool")
            self.assertEqual(traj["metadata"]["rate_limit_mode"], "shared")
            self.assertEqual(traj["metadata"]["max_rpm"], 27)
            self.assertEqual(traj["metadata"]["max_tpm"], 275_000)

    async def test_round2_shared_mode_retries_step0_5xx_and_connection_errors_without_crashing(self) -> None:
        errs = [
            _make_http_err(InternalServerError, 500, "gateway 500"),
            _make_http_err(APIConnectionError, 502, "connection reset"),
            _make_http_err(InternalServerError, 503, "service unavailable"),
            _make_http_err(APIConnectionError, 502, "connection drop"),
            _make_http_err(InternalServerError, 500, "gateway 500 again"),
        ]
        # Part A: 5 consecutive transient errors on step 0 then success -> finish_tool
        seq = [*errs, _make_finish_response()]
        create_mock = AsyncMock(side_effect=seq)
        fake_client = SimpleNamespace(
            base_url="https://example.invalid/v1",
            chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)),
        )
        fake_executor = SimpleNamespace(
            execute=AsyncMock(
                return_value=SimpleNamespace(
                    text="finished",
                    image_data_uri=None,
                    image_path=None,
                    is_error=False,
                    is_finish=True,
                    needs_transcribe=False,
                )
            ),
            inspected_files=set(),
        )
        roster = build_model_roster(
            "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"
        )
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            limiter = RateLimiter(
                max_rpm=27, max_tpm=275_000, window_sec=61.0, min_interval_sec=0.0,
                shared_bucket=True, clock=_FakeClock(100.0),
            )
            traj = TrajectoryLogger(logs_dir, metadata={})
            graph = build_agent_graph(
                client=fake_client,
                executor=fake_executor,
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=4096,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=300,
                started_at=time.monotonic(),
                fallback_models=[("vnptai-hackathon-2026/v-pro", "v-pro")],
                request_timeout_sec=30,
                rate_limiter=limiter,
                model_roster=roster,
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "task"},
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
                    "max_tokens_override": 4096,
                    "text_only_retries": 0,
                    "length_retries": 0,
                }
            )
            self.assertEqual(final["stop_reason"], "finish_tool")
            worker_calls = [c for c in create_mock.call_args_list if "tools" in c.kwargs]
            self.assertEqual(len(worker_calls), 6)

        # Part B: persistent outage on step 0 in shared mode returns cleanly (no uncaught exception)
        outage_mock = AsyncMock(side_effect=_make_http_err(APIConnectionError, 502, "gateway down"))
        outage_client = SimpleNamespace(
            base_url="https://example.invalid/v1",
            chat=SimpleNamespace(completions=SimpleNamespace(create=outage_mock)),
        )
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            limiter = RateLimiter(
                max_rpm=27, max_tpm=275_000, window_sec=61.0, min_interval_sec=0.0,
                shared_bucket=True, clock=_FakeClock(100.0),
            )
            traj = TrajectoryLogger(logs_dir, metadata={})
            graph = build_agent_graph(
                client=outage_client,
                executor=fake_executor,
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=4096,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=300,
                started_at=time.monotonic(),
                fallback_models=[("vnptai-hackathon-2026/v-pro", "v-pro")],
                request_timeout_sec=30,
                rate_limiter=limiter,
                model_roster=roster,
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "task"},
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
                    "max_tokens_override": 4096,
                    "text_only_retries": 0,
                    "length_retries": 0,
                }
            )
            self.assertEqual(final["stop_reason"], "api_error")
            saved_traj = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_traj["stop_reason"], "api_error")

    async def test_round2_shared_mode_retries_over_6_429s_on_step0(self) -> None:
        errs = [_make_http_err(RateLimitError, 429, "rate limit")] * 8
        create_mock = AsyncMock(side_effect=[*errs, _make_finish_response()])
        fake_client = SimpleNamespace(
            base_url="https://example.invalid/v1",
            chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)),
        )
        fake_executor = SimpleNamespace(
            execute=AsyncMock(
                return_value=SimpleNamespace(
                    text="finished",
                    image_data_uri=None,
                    image_path=None,
                    is_error=False,
                    is_finish=True,
                    needs_transcribe=False,
                )
            ),
            inspected_files=set(),
        )
        roster = build_model_roster(
            "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"
        )
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            clk = _FakeClock(100.0)
            limiter = RateLimiter(
                max_rpm=27, max_tpm=275_000, window_sec=61.0, min_interval_sec=0.0,
                shared_bucket=True, clock=clk,
            )
            traj = TrajectoryLogger(logs_dir, metadata={})
            graph = build_agent_graph(
                client=fake_client,
                executor=fake_executor,
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=4096,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=300,
                started_at=time.monotonic(),
                fallback_models=[("vnptai-hackathon-2026/v-pro", "v-pro")],
                request_timeout_sec=30,
                rate_limiter=limiter,
                model_roster=roster,
                backoff_base_sec=0.0,
            )

            async def _adv_sleep(sec: float) -> None:
                clk.now += max(0.0, float(sec))

            with (
                patch("harness.graph.asyncio.sleep", new=AsyncMock()),
                patch("harness.ratelimit.asyncio.sleep", side_effect=_adv_sleep),
            ):
                final = await graph.ainvoke(
                    {
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "task"},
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
                        "max_tokens_override": 4096,
                        "text_only_retries": 0,
                        "length_retries": 0,
                    }
                )
            self.assertEqual(final["stop_reason"], "finish_tool")
            worker_calls = [c for c in create_mock.call_args_list if "tools" in c.kwargs]
            self.assertEqual(len(worker_calls), 9)

    async def test_gui_screen_only_db_guard_blocks_app_db_and_allows_app_files_and_tmp(self) -> None:
        schemas = get_tool_schemas("gui_desktop")
        shell_schema = next(s for s in schemas if s["function"]["name"] == "run_shell")
        self.assertNotIn("GUI API", shell_schema["function"]["description"])

        fake_env = MagicMock()
        fake_env.exec = AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="ok\n", stderr=""))
        fake_env.download_file = AsyncMock()

        blocked_cmds = [
            'sqlite3 /app/app.db "SELECT * FROM items;"',
            'sqlite3 /opt/app/data.sqlite3 ".tables"',
            'python3 -c "import sqlite3; sqlite3.connect(\'/var/lib/app/state.sqlite3\')"',
            'sqlite3 data.db "SELECT 1"',
            "cat /app/app.db",
            'sqlite3 /app/files/../app.db "SELECT 1"',
        ]
        allowed_cmds = [
            'python3 -c "print(1 + 2)"',
            "cat /app/output/answer.json",
            'sqlite3 /app/files/ref.db "SELECT 1"',
            'python3 -c "import sqlite3; sqlite3.connect(\'/tmp/scratch.db\')"',
        ]

        for mode in ("gui_x11", "gui_desktop"):
            executor = ToolExecutor(fake_env, gui_mode=mode)
            for cmd in blocked_cmds:
                with self.subTest(mode=mode, blocked=cmd):
                    res = await executor._run_shell(cmd)
                    self.assertTrue(res.is_error)
                    self.assertIn("BLOCKED", res.text)
            for cmd in allowed_cmds:
                with self.subTest(mode=mode, allowed=cmd):
                    res = await executor._run_shell(cmd)
                    self.assertFalse(res.is_error, f"Unexpectedly blocked: {cmd} -> {res.text}")

            read_blocked = await executor._read_file("/app/app.db")
            self.assertTrue(read_blocked.is_error)
            self.assertIn("BLOCKED", read_blocked.text)
            fake_env.download_file.assert_not_called()

    def test_repo_compliance_and_pack_code_zip_matches_package_byte_for_byte(self) -> None:
        errors = _PACK.validate_repo_compliance(REPO_ROOT, require_pdf=False)
        self.assertEqual(errors, [], f"Repo compliance errors: {errors}")

        with tempfile.TemporaryDirectory() as td:
            out_zip = Path(td) / "code.zip"
            summary = _PACK.pack_code_zip(REPO_ROOT, out_zip, allow_missing_pdf=True)
            self.assertTrue(out_zip.is_file())
            self.assertEqual(summary["package_name"], "harness")

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = zf.namelist()
                for required in (
                    "submission.json",
                    "Dockerfile",
                    ".dockerignore",
                    "requirements.txt",
                    "README.md",
                ):
                    self.assertIn(required, names)
                for forbidden_sub in ("__pycache__", ".pyc", ".env", "kit/"):
                    self.assertFalse(
                        any(forbidden_sub in n for n in names),
                        f"Forbidden entry pattern {forbidden_sub!r} found in {names}",
                    )

                zip_pkg_files = sorted(n for n in names if n.startswith("harness/"))
                src_pkg_dir = REPO_ROOT / "harness" / "src" / "harness"
                disk_pkg_files = sorted(
                    p.relative_to(REPO_ROOT / "harness" / "src").as_posix()
                    for p in _PACK._iter_package_files(src_pkg_dir)
                )
                self.assertEqual(zip_pkg_files, disk_pkg_files)

                for arcname in zip_pkg_files:
                    disk_bytes = (REPO_ROOT / "harness" / "src" / arcname).read_bytes()
                    zip_bytes = zf.read(arcname)
                    self.assertEqual(
                        hashlib.sha256(zip_bytes).hexdigest(),
                        hashlib.sha256(disk_bytes).hexdigest(),
                        f"Byte mismatch for {arcname}",
                    )


if __name__ == "__main__":
    unittest.main()
