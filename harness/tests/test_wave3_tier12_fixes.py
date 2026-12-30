"""Pure unittest suite covering Tier 1 (#1-#3) + Tier 2 (#4-#6) smoke-driven fixes."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw

from harness.graph import GUI_SYSTEM_ADDENDUM, build_agent_graph
from harness.gui import _DESKTOP_ACTION_RUNNER, _X11_ACTION_RUNNER
from harness.helpers_bundle import KIT_HELPERS_SOURCE
from harness.models import build_model_roster
from harness.ratelimit import RateLimiter
from harness.tools import GUI_TOOL_SCHEMAS, ToolExecutor, ToolResult, _html_2step_confirm_warning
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
            {"role": "user", "content": "Do task."},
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


def _run_x11_runner_in_process(payload: dict) -> tuple[int, dict, list[list[str]]]:
    calls: list[list[str]] = []

    def fake_run(cmd, env=None, input=None, capture_output=True, timeout=15, **_kw):
        _ = (env, input, capture_output, timeout)
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    encoded = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
    out_buf = io.StringIO()
    exit_code = 0
    ns: dict = {"__name__": "__main__"}
    with (
        patch.dict(os.environ, {"ACTIONS_B64": encoded}),
        patch.object(subprocess, "run", side_effect=fake_run),
        patch("time.sleep", return_value=None),
        contextlib.redirect_stdout(out_buf),
    ):
        try:
            exec(compile(_X11_ACTION_RUNNER, "<x11_runner>", "exec"), ns)
        except SystemExit as exc:
            exit_code = int(exc.code or 0)
    return exit_code, json.loads(out_buf.getvalue().strip().splitlines()[-1]), calls


def _make_png_bytes_for_bands(*, multi: bool) -> bytes:
    img = Image.new("RGB", (1000, 700), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    if multi:
        draw.rectangle([100, 80, 900, 120], fill=(20, 20, 20))
        draw.rectangle([100, 320, 900, 360], fill=(20, 20, 20))
        draw.rectangle([100, 560, 900, 600], fill=(20, 20, 20))
    else:
        # Uniform dense strokes covering whole image -> 1 full-page band
        for y in range(20, 680, 12):
            draw.rectangle([40, y, 960, y + 6], fill=(40, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestFix1TkinterClearField(unittest.TestCase):
    def test_x11_clear_field_preserves_prefix_and_appends_shift_home_end(self) -> None:
        rc, out, calls = _run_x11_runner_in_process(
            {"actions": [{"type": "clear_field", "x": 1117, "y": 623, "text": "43,41"}], "wait_after_ms": 0}
        )
        self.assertEqual(rc, 0)
        self.assertTrue(out["ok"])
        expected_prefix = [
            ["xdotool", "mousemove", "1117", "623"],
            ["xdotool", "click", "1"],
            ["xdotool", "key", "--clearmodifiers", "Home"],
            ["xdotool", "key", "--clearmodifiers", "ctrl+k"],
            ["xdotool", "key", "--clearmodifiers", "End"],
            ["xdotool", "key", "--clearmodifiers", "ctrl+u"],
            ["xdotool", "key", "--clearmodifiers", "ctrl+slash"],
            ["xdotool", "key", "--clearmodifiers", "BackSpace"],
            ["xdotool", "key", "--clearmodifiers", "ctrl+a"],
            ["xdotool", "key", "--clearmodifiers", "BackSpace"],
        ]
        expected_suffix = [
            ["xdotool", "key", "--clearmodifiers", "End"],
            ["xdotool", "key", "--clearmodifiers", "shift+Home"],
            ["xdotool", "key", "--clearmodifiers", "BackSpace"],
            ["xdotool", "key", "--clearmodifiers", "Home"],
            ["xdotool", "key", "--clearmodifiers", "shift+End"],
            ["xdotool", "key", "--clearmodifiers", "BackSpace"],
        ]
        self.assertEqual(calls[:10], expected_prefix)
        self.assertEqual(calls[10:16], expected_suffix)

    def test_gui_addendum_prefers_clear_field_over_triple_click(self) -> None:
        self.assertIn("always prefer `clear_field`", GUI_SYSTEM_ADDENDUM)
        self.assertIn("over `triple_click` or `ctrl+a`", GUI_SYSTEM_ADDENDUM)
        self.assertIn("Tkinter/X11", GUI_SYSTEM_ADDENDUM)


class TestFix2DesktopPlusKeyFallback(unittest.TestCase):
    def test_send_key_falls_back_to_equal_without_corrupting_active_key_mode(self) -> None:
        sent_bodies: list[dict] = []

        class _FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=15):
            _ = timeout
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            payload_vals = body.get("keys") or body.get("key") or body.get("combo")
            if isinstance(payload_vals, list):
                has_plus = any(v in ("+", "plus") for v in payload_vals)
                has_eq = any(v == "equal" for v in payload_vals)
            else:
                has_plus = ("plus" in str(payload_vals)) or str(payload_vals).endswith("+")
                has_eq = "equal" in str(payload_vals)
            if has_plus:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},  # type: ignore[arg-type]
                    io.BytesIO(b'{"error":{"code":"invalid_action"}}'),
                )
            if has_eq:
                return _FakeResp()
            return _FakeResp()

        payload = {"actions": [{"type": "key", "keys": ["ctrl", "+"]}], "wait_after_ms": 0, "preferred_key_mode": "keys_list"}
        encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        out_buf = io.StringIO()
        ns: dict = {"__name__": "__main__"}
        with (
            patch.dict(os.environ, {"ACTIONS_B64": encoded}),
            patch("builtins.open", return_value=io.StringIO("tok123")),
            patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
            patch("time.sleep", return_value=None),
            contextlib.redirect_stdout(out_buf),
        ):
            exec(compile(_DESKTOP_ACTION_RUNNER, "<desktop_runner>", "exec"), ns)

        res = json.loads(out_buf.getvalue().strip().splitlines()[-1])
        self.assertTrue(res["ok"])
        self.assertEqual(res["key_mode"], "keys_list")
        self.assertTrue(any(b.get("keys") == ["ctrl", "equal"] for b in sent_bodies))


class TestFix3TwoStepConfirmDetection(unittest.IsolatedAsyncioTestCase):
    def _load_kit_helpers_module(self):
        mod = types.ModuleType("kit_helpers_test")
        exec(compile(KIT_HELPERS_SOURCE, "<kit_helpers>", "exec"), mod.__dict__)
        return mod

    def test_kit_helpers_http_post_warns_on_confirm_form_only(self) -> None:
        kh = self._load_kit_helpers_module()
        confirm_html = (
            "<!doctype html><html><head><title>Xác nhận thao tác</title></head>"
            "<body><form method='post' action='/confirm'>"
            "<input type='hidden' name='confirm' value='1'>"
            "<button type='submit'>Xác nhận</button></form></body></html>"
        ).encode("utf-8")
        normal_html = b"<!doctype html><html><head><title>Done</title></head><body>OK</body></html>"

        def _mk_resp(raw: bytes, url: str):
            class _R:
                status = 200
                headers = {"Content-Type": "text/html; charset=utf-8"}

                def read(self):
                    return raw

                def geturl(self):
                    return url

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            return _R()

        err_buf = io.StringIO()
        with (
            patch.object(urllib.request, "urlopen", return_value=_mk_resp(confirm_html, "http://shop.local/x")),
            contextlib.redirect_stderr(err_buf),
        ):
            resp = kh.http_post("http://shop.local/x", {"a": "1"})
        self.assertEqual(resp["status"], 200)
        self.assertIn("[kit_helpers WARNING]", err_buf.getvalue())
        self.assertIn("2-step confirmation form", err_buf.getvalue())

        err_buf2 = io.StringIO()
        with (
            patch.object(urllib.request, "urlopen", return_value=_mk_resp(normal_html, "http://shop.local/y")),
            contextlib.redirect_stderr(err_buf2),
        ):
            kh.http_post("http://shop.local/y", {"a": "1"})
        self.assertEqual(err_buf2.getvalue(), "")

        err_buf3 = io.StringIO()
        with (
            patch.object(urllib.request, "urlopen", return_value=_mk_resp(confirm_html, "http://shop.local/z")),
            contextlib.redirect_stderr(err_buf3),
        ):
            kh.http_get("http://shop.local/z")
        self.assertEqual(err_buf3.getvalue(), "")

    async def test_run_shell_warns_on_post_2step_confirm_html_only(self) -> None:
        confirm_html = (
            "<html><head><title>Xác nhận thao tác</title></head>"
            "<body><form method='POST' action='/ok'><input type='hidden' name='tok' value='x'></form></body></html>"
        )
        self.assertIsNotNone(_html_2step_confirm_warning("curl -X POST http://shop.local/a", confirm_html))
        self.assertIsNone(_html_2step_confirm_warning("curl http://shop.local/a", confirm_html))
        self.assertIsNone(_html_2step_confirm_warning("curl -X POST http://shop.local/a", "<html><body>OK</body></html>"))

        class _Env:
            async def exec(self, command: str, timeout_sec: int = 60, **_kw):
                _ = (command, timeout_sec)
                return SimpleNamespace(stdout=confirm_html, stderr="", return_code=0)

        ex = ToolExecutor(_Env())  # type: ignore[arg-type]
        res = await ex.execute("run_shell", json.dumps({"command": "python3 -c \"import kit_helpers as kh; print(kh.http_post('http://s/a', {})['body'])\""}))
        self.assertIn("WARNING: POST response contains a 2-step confirmation HTML form", res.text)


class TestFix4BlockFlashInMutationOrLatePhase(unittest.IsolatedAsyncioTestCase):
    async def test_no_flash_offload_after_solve_py_or_low_remaining(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        now = [1000.0]
        limiter = RateLimiter(max_rpm=18, max_tpm=185_000, window_sec=61.0, min_interval_sec=0.0, clock=lambda: now[0])
        # Saturate v-swift so acquire wants to switch to alternate tier
        limiter._records[1] = [now[0], 56_000, "swift", True]

        write_solve_tc = _make_tc("w0", "write_file", {"path": "/tmp/solve.py", "content": "print(1)"})
        fin_tc = _make_finish_tc("f1")
        cm = AsyncMock(side_effect=[_make_response(tool_calls=[write_solve_tc]), _make_response(tool_calls=[fin_tc])])
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

        class _Exec:
            _env = None
            inspected_files: set[str] = set()
            inspected_patterns: set[str] = set()

            async def execute(self, name: str, raw_args: str, *, max_timeout_sec=None) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                return ToolResult(text="done", is_finish=(name == "finish"))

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
                started_at=time.monotonic() - 10,  # ~290s remaining (high!), ONLY mutation phase blocks flash
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=limiter,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
            )
            # First step writes /tmp/solve.py; allow step 0 to run on v-flash or v-swift,
            # then step 1 (after /tmp/solve.py) MUST NOT offload to v-flash!
            await g.ainvoke(_initial_state())
        self.assertNotEqual(cm.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-flash")

        # Also verify low remaining (<=150s) blocks flash offload on rate_limit_wait_switch / 429 failover
        # even before entering mutation phase (while keeping Priority 5 step-0 routine tests compatible).
        import httpx
        from openai import RateLimitError

        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err_429 = RateLimitError(
            "429 swift",
            response=httpx.Response(429, request=req),
            body={"error": {"message": "429 swift"}},
        )
        cm2 = AsyncMock(side_effect=[err_429, err_429, _make_response(tool_calls=[fin_tc])])
        fc2 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm2)))
        with tempfile.TemporaryDirectory() as tmp:
            traj2 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g2 = build_agent_graph(
                client=fc2,  # type: ignore[arg-type]
                executor=_Exec(),  # type: ignore[arg-type]
                trajectory=traj2,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=4,
                time_budget_sec=300,
                started_at=time.monotonic() - 180,  # ~120s remaining (<=150s)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
            )
            await g2.ainvoke(_initial_state())
        self.assertFalse(any(c.kwargs["model"] == "vnptai-hackathon-2026/v-flash" for c in cm2.call_args_list))


class TestFix5StopRecheckingCountdown(unittest.TestCase):
    def test_warned_90_and_45_include_stop_rechecking_nudge(self) -> None:
        src = Path(__file__).resolve().parents[1].joinpath("src", "harness", "graph.py").read_text(encoding="utf-8")
        m45 = re.search(r"if remaining <= 45 and not warned_45:(.*?)elif remaining <= 90", src, re.S)
        m90 = re.search(r"elif remaining <= 90 and not warned_90:(.*?)elif remaining <= 180", src, re.S)
        self.assertIsNotNone(m45)
        self.assertIsNotNone(m90)
        assert m45 is not None and m90 is not None
        for block in (m45.group(1), m90.group(1)):
            self.assertIn("stop re-checking and call finish(summary) immediately", block)
            self.assertIn("NEVER perform irreversible Approve/Reject/POST/email", block)


class TestFix6WaitAfterMsSchemaAndAutoBands1Note(unittest.IsolatedAsyncioTestCase):
    def test_gui_act_wait_after_ms_schema_mentions_omit_when_batch_ends_with_wait(self) -> None:
        schema = next(s for s in GUI_TOOL_SCHEMAS if s["function"]["name"] == "gui_act")
        desc = schema["function"]["parameters"]["properties"]["wait_after_ms"]["description"]
        self.assertIn("Omit when your batch already ends with a 'wait'", desc)
        self.assertIn("double sleeping", desc)

    async def test_view_image_auto_bands_1_emits_crop_note_and_multi_band_does_not(self) -> None:
        single_png = _make_png_bytes_for_bands(multi=False)
        multi_png = _make_png_bytes_for_bands(multi=True)

        class _Env:
            def __init__(self, data: dict[str, bytes]):
                self.data = data

            async def download_file(self, source_path: str, target_path: Path):
                Path(target_path).write_bytes(self.data[source_path])

        ex = ToolExecutor(_Env({"/app/files/single.png": single_png, "/app/files/multi.png": multi_png}))  # type: ignore[arg-type]
        res1 = await ex.execute("view_image", json.dumps({"path": "/app/files/single.png", "auto_bands": True}))
        self.assertFalse(res1.is_error)
        self.assertIn("auto_bands=1", res1.text)
        self.assertIn("auto_bands detected 1 full-page band", res1.text)

        res2 = await ex.execute("view_image", json.dumps({"path": "/app/files/multi.png", "auto_bands": True}))
        self.assertFalse(res2.is_error)
        self.assertNotIn("auto_bands detected 1 full-page band", res2.text)


if __name__ == "__main__":
    unittest.main()
