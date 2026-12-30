"""Unit and integration tests for takryudor/wave2-safe-fixes."""
from __future__ import annotations

import base64
import io
import json
import re
import shlex
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageDraw

from harness.graph import GUI_SYSTEM_ADDENDUM, SYSTEM_PROMPT, build_system_prompt
from harness.gui import _DESKTOP_ACTION_RUNNER, _X11_ACTION_RUNNER, GuiController
from harness.ocr import OCRResult, is_ocr_available
from harness.tools import (
    MAX_OCR_PAGE_CACHE_ENTRIES,
    ToolExecutor,
    _is_clear_mail_send_error,
    _is_mail_send_timeout_outcome,
    _ocr_cache_put,
    _ocr_engine_params_signature,
)


def _make_png_bytes(color: tuple[int, int, int] = (240, 240, 240), size: tuple[int, int] = (1280, 720)) -> bytes:
    img = Image.new("RGB", size, color)
    ImageDraw.Draw(img).rectangle([10, 10, 50, 50], fill=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def _exec(ex: ToolExecutor, tool_name: str, args: dict):
    return await ex.execute(tool_name, json.dumps(args))


def _extract_runner_payload(cmd: str) -> dict:
    m = re.search(r"ACTIONS_B64=(\S+)", cmd)
    assert m is not None, f"ACTIONS_B64 missing in cmd: {cmd[:120]}"
    raw = shlex.split(m.group(1))[0]
    return json.loads(base64.b64decode(raw).decode("utf-8"))


class _FakeExecEnv:
    def __init__(
        self,
        *,
        stdout: str = "",
        stderr: str = "",
        return_code: int = 0,
        raise_exc: Exception | None = None,
        png_bytes: bytes | None = None,
        files: dict[str, bytes] | None = None,
    ) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.return_code = return_code
        self.raise_exc = raise_exc
        self.png_bytes = png_bytes or _make_png_bytes()
        self.files = dict(files or {})
        self.commands: list[tuple[str, int]] = []
        self.uploaded: dict[str, bytes] = {}

    async def exec(self, command: str, timeout_sec: int = 60, **_kwargs):
        self.commands.append((command, timeout_sec))
        if self.raise_exc is not None:
            raise self.raise_exc
        return SimpleNamespace(stdout=self.stdout, stderr=self.stderr, return_code=self.return_code)

    async def download_file(self, source_path: str, target_path: Path) -> None:
        if source_path in self.files:
            Path(target_path).write_bytes(self.files[source_path])
            return
        if source_path == "/tmp/_harness_gui.png":
            Path(target_path).write_bytes(self.png_bytes)
            return
        raise FileNotFoundError(source_path)

    async def upload_file(self, source_path: Path, target_path: str) -> None:
        self.uploaded[target_path] = Path(source_path).read_bytes()


class TestGuiActTrailingWaitDedupe(unittest.IsolatedAsyncioTestCase):
    async def test_desktop_and_x11_dedupe_trailing_wait_only_when_default(self) -> None:
        for mode in ("gui_desktop", "gui_x11"):
            env = _FakeExecEnv(stdout=json.dumps({"ok": True, "results": ["ok"], "warnings": []}))
            ctrl = GuiController(env, mode)  # type: ignore[arg-type]

            # 1) Ends with explicit wait & omitted wait_after_ms -> dedupe to 0
            res = await ctrl.act(actions=[{"type": "click", "x": 100, "y": 100}, {"type": "wait", "ms": 1500}])
            self.assertFalse(res.is_error)
            payload = _extract_runner_payload(env.commands[0][0])
            self.assertEqual(payload["wait_after_ms"], 0)
            self.assertTrue(getattr(res, "gui_metadata")["trailing_wait_deduped"])

            # 2) Ends with explicit wait & explicit wait_after_ms override -> keep caller value
            env.commands.clear()
            res2 = await ctrl.act(
                actions=[{"type": "click", "x": 100, "y": 100}, {"type": "wait", "ms": 1500}],
                wait_after_ms=1200,
            )
            payload2 = _extract_runner_payload(env.commands[0][0])
            self.assertEqual(payload2["wait_after_ms"], 1200)
            self.assertFalse(getattr(res2, "gui_metadata")["trailing_wait_deduped"])

            # 3) Explicit wait_after_ms=0 is preserved as explicit override (clamped to 100, not 700)
            env.commands.clear()
            res_zero = await ctrl.act(
                actions=[{"type": "click", "x": 100, "y": 100}, {"type": "wait", "ms": 1500}],
                wait_after_ms=0,
            )
            payload_zero = _extract_runner_payload(env.commands[0][0])
            self.assertEqual(payload_zero["wait_after_ms"], 100)
            self.assertFalse(getattr(res_zero, "gui_metadata")["trailing_wait_deduped"])

            # 4) Wait in the middle followed by click -> preserve default 700ms
            env.commands.clear()
            res3 = await ctrl.act(actions=[{"type": "wait", "ms": 800}, {"type": "click", "x": 100, "y": 100}])
            payload3 = _extract_runner_payload(env.commands[0][0])
            self.assertEqual(payload3["wait_after_ms"], 700)
            self.assertFalse(getattr(res3, "gui_metadata")["trailing_wait_deduped"])

            # 5) Plain click without wait -> preserve default 700ms
            env.commands.clear()
            res4 = await ctrl.act(actions=[{"type": "click", "x": 100, "y": 100}])
            payload4 = _extract_runner_payload(env.commands[0][0])
            self.assertEqual(payload4["wait_after_ms"], 700)
            self.assertFalse(getattr(res4, "gui_metadata")["trailing_wait_deduped"])

    async def test_explicit_waits_not_capped_and_timeout_accounts_for_sum(self) -> None:
        env = _FakeExecEnv(stdout=json.dumps({"ok": True, "results": ["ok"], "warnings": []}))
        ctrl = GuiController(env, "gui_desktop")  # type: ignore[arg-type]
        res = await ctrl.act(
            actions=[
                {"type": "click", "x": 50, "y": 50},
                {"type": "wait", "seconds": 4.2},
                {"type": "wait", "seconds": 4.2},
            ]
        )
        self.assertFalse(res.is_error)
        cmd, timeout_sec = env.commands[0]
        payload = _extract_runner_payload(cmd)
        self.assertEqual(payload["wait_after_ms"], 0)
        waits = [a["seconds"] for a in payload["actions"] if a["type"] == "wait"]
        self.assertEqual(waits, [4.2, 4.2])
        # 15 + 3*3 + ceil(8.4)=9 + 0 = 33
        self.assertEqual(timeout_sec, 33)

    def test_both_runners_guard_zero_wait_after_ms(self) -> None:
        self.assertIn("if wait_after_ms > 0:", _DESKTOP_ACTION_RUNNER)
        self.assertIn("if wait_after_ms > 0:", _X11_ACTION_RUNNER)

    async def test_tool_executor_forwards_none_and_zero_wait_after_ms(self) -> None:
        env = _FakeExecEnv(stdout=json.dumps({"ok": True, "results": ["ok"], "warnings": []}))
        ex = ToolExecutor(env, gui_mode="gui_desktop")  # type: ignore[arg-type]
        res1 = await _exec(
            ex,
            "gui_act",
            {"actions": [{"type": "click", "x": 10, "y": 10}, {"type": "wait", "ms": 500}]},
        )
        self.assertFalse(res1.is_error)
        self.assertEqual(_extract_runner_payload(env.commands[0][0])["wait_after_ms"], 0)

        env.commands.clear()
        res2 = await _exec(
            ex,
            "gui_act",
            {"actions": [{"type": "click", "x": 10, "y": 10}, {"type": "wait", "ms": 500}], "wait_after_ms": 0},
        )
        self.assertFalse(res2.is_error)
        self.assertEqual(_extract_runner_payload(env.commands[0][0])["wait_after_ms"], 100)


class TestDuplicateEmailGuardFailSafe(unittest.IsolatedAsyncioTestCase):
    SEND_CMD = (
        'curl -s -X POST http://mail.local:8080/api/v1/mails/send '
        '-H "Content-Type: application/json" '
        '-d \'{"to":"ketoan@namson.vn","subject":"Thong bao"}\''
    )

    async def test_clear_errors_do_not_record_sent_target(self) -> None:
        cases = [
            (0, '{"error": "Khong co thao tac nay."}', ""),
            (0, '{"ok": false, "message": "bad endpoint"}', ""),
            (0, '{"success": false}', ""),
            (0, '{"status": 404, "detail": "not found"}', ""),
            (0, '{"status_code": 500}', ""),
            (0, "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n", ""),
            (0, "{'status': 404, 'body': 'Not Found'}", ""),
            (0, "requests.exceptions.HTTPError: 400 Client Error: Bad Request", ""),
            (0, "httpx.HTTPStatusError: Client error '404 Not Found'", ""),
            (1, "urllib.error.HTTPError: HTTP Error 404: Not Found", ""),
            (7, "curl: (7) Failed to connect to mail.local port 8080", ""),
            (1, "SyntaxError: invalid syntax", ""),
            (1, "ModuleNotFoundError: No module named 'foo'", ""),
            (127, "bash: foo: command not found", ""),
        ]
        for rc, out, err in cases:
            with self.subTest(rc=rc, out=out[:40]):
                env = _FakeExecEnv(stdout=out, stderr=err, return_code=rc)
                ex = ToolExecutor(env)  # type: ignore[arg-type]
                await _exec(ex, "run_shell", {"command": self.SEND_CMD})
                self.assertEqual(ex.sent_email_targets, set())
                # Second call must NOT be blocked
                res2 = await _exec(ex, "run_shell", {"command": self.SEND_CMD})
                self.assertNotIn("BLOCKED (duplicate-email guard)", res2.text)

    async def test_success_ambiguous_redirect_and_timeout_still_block(self) -> None:
        cases = [
            (0, '{"id": "M-501", "error": null}', ""),
            (0, '{"id": "M-501", "error": ""}', ""),
            (0, '{"id": "M-501", "status": true}', ""),
            (0, "HTTP/1.1 200 OK\r\n", ""),
            (0, "", ""),  # empty ambiguous stdout
            (0, "HTTP/1.1 302 Found\r\nHTTP/1.1 405 Method Not Allowed\r\n", ""),  # PRG redirect
            (0, '{"to": "a@co.vn", "ok": true}\n{"to": "b@co.vn", "ok": false}', ""),  # partial batch
            (0, "HTTP/1.1 200 OK\nHTTP/1.1 400 Bad Request\n", ""),  # mixed partial batch
            (1, "ValueError: too many values to unpack (expected 2)", ""),  # crash after kh.http_post!
            (1, "KeyError: 'id'", ""),
            (137, "", ""),  # SIGKILL
            (52, "curl: (52) Empty reply from server", ""),
            (124, "", ""),  # GNU timeout
            (28, "curl: (28) Operation timed out after 10000 milliseconds", ""),
            (1, "TimeoutExpired: timed out", ""),
            (0, "HTTP/1.1 504 Gateway Timeout\r\n", ""),  # 504 ambiguous
            (0, "HTTP/1.1 502 Bad Gateway\r\n", ""),  # 502 ambiguous
            (0, "HTTP/1.1 503 Service Unavailable\r\n", ""),  # 503 ambiguous
            (22, "curl: (22) The requested URL returned error: 504", ""),  # curl wrapping 504
            (28, "", ""),  # bare curl timeout rc=28
            (0, '{"id": "M-501", "sent": true, "error": "cc failed"}', ""),  # sent + partial error
            (127, '{"id": "M-501"}\nbash: missing_cmd: command not found', ""),  # compound cmd after send
            (0, '{"to": "a@co.vn", "id": "M-1"}\n{"to": "b@co.vn", "error": "bad"}', ""),  # partial batch with id
        ]
        for rc, out, err in cases:
            with self.subTest(rc=rc, out=out[:40]):
                env = _FakeExecEnv(stdout=out, stderr=err, return_code=rc)
                ex = ToolExecutor(env)  # type: ignore[arg-type]
                await _exec(ex, "run_shell", {"command": self.SEND_CMD})
                self.assertTrue(ex.sent_email_targets)
                res2 = await _exec(ex, "run_shell", {"command": self.SEND_CMD})
                self.assertTrue(res2.is_error)
                self.assertIn("BLOCKED (duplicate-email guard)", res2.text)

    async def test_curl_follow_redirect_post_is_fail_safe(self) -> None:
        cmd = (
            'curl -L -f -X POST http://mail.local:8080/send '
            '-d \'{"to":"ketoan@namson.vn","subject":"Hi"}\''
        )
        env = _FakeExecEnv(stdout="curl: (22) The requested URL returned error: 405", return_code=22)
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        await _exec(ex, "run_shell", {"command": cmd})
        self.assertTrue(ex.sent_email_targets)

    async def test_harbor_runtime_error_timeout_records_target(self) -> None:
        env = _FakeExecEnv(raise_exc=RuntimeError("Command timed out after 60 seconds"))
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        res = await _exec(ex, "run_shell", {"command": self.SEND_CMD})
        self.assertTrue(res.is_error)
        self.assertTrue(ex.sent_email_targets)
        self.assertTrue(_is_mail_send_timeout_outcome(124, "", ""))
        self.assertFalse(_is_clear_mail_send_error("{'status': 200}", ""))


class TestPromptAndCountdownSafeguards(unittest.TestCase):
    def test_system_prompt_and_gui_addendum_safeguards(self) -> None:
        self.assertIn("NEVER guess or back-calculate", SYSTEM_PROMPT)
        self.assertIn("derived programmatically from live ID mappings", SYSTEM_PROMPT)
        self.assertIn("ALL processed files/batches", SYSTEM_PROMPT)
        # Existing key substrings preserved
        self.assertIn("Bằng chữ", SYSTEM_PROMPT)
        self.assertIn("handwritten IDs/dates/prefixes", SYSTEM_PROMPT)
        self.assertIn("zero-side-effect gate", SYSTEM_PROMPT)
        self.assertIn("rely on `ocr_files` / auto-OCR `inspect_pdf`", SYSTEM_PROMPT)
        no_ocr = build_system_prompt(gui_mode="none", include_ocr=False)
        self.assertNotIn("- ocr_files(", no_ocr)

        self.assertIn("remaining ~240s", GUI_SYSTEM_ADDENDUM)
        self.assertIn("selected dropdown/reason value", GUI_SYSTEM_ADDENDUM)
        self.assertIn("NEVER blindly approve/reject unverified items", GUI_SYSTEM_ADDENDUM)
        self.assertIn("active status filters", GUI_SYSTEM_ADDENDUM)
        self.assertIn("secondary tabs", GUI_SYSTEM_ADDENDUM)

    def test_runtime_countdown_notices_forbid_unverified_irreversible_actions(self) -> None:
        src = Path(__file__).resolve().parents[1].joinpath("src", "harness", "graph.py").read_text(encoding="utf-8")
        m45 = re.search(r"if remaining <= 45 and not warned_45:(.*?)elif remaining <= 90", src, re.S)
        m90 = re.search(r"elif remaining <= 90 and not warned_90:(.*?)elif remaining <= 180", src, re.S)
        self.assertIsNotNone(m45)
        self.assertIsNotNone(m90)
        block45 = m45.group(1)  # type: ignore[union-attr]
        block90 = m90.group(1)  # type: ignore[union-attr]
        self.assertIn("URGENT", block45)
        self.assertIn("NEVER perform irreversible Approve/Reject/POST/email", block45)
        self.assertIn("dropdown/reason value", block45)
        self.assertIn("Stop exploring", block90)
        self.assertIn("NEVER perform irreversible Approve/Reject/POST/email", block90)
        self.assertIn("dropdown/reason value", block90)


def _make_ocr_result(text: str, recs: list[str], *, is_fallback: bool = False) -> OCRResult:
    res = OCRResult(
        lines=[],
        rows=[text] if text else [],
        full_text=text,
        box_count=1 if text else 0,
        det_s=0.01,
        rec_s=0.02,
        has_checkbox_hint=False,
        is_handwritten_hint=False,
        image_size=(100, 100),
        recognizers_used=recs,
    )
    if is_fallback:
        setattr(res, "is_fallback", True)
    return res


class _StubOCREngine:
    def __init__(self, *, rec_mode: str = "hybrid", recs: list[str] | None = None, doc_ori: bool = False) -> None:
        self.pipeline_summary = "PP-OCRv5_det + VietOCR-INT8"
        self.rec_mode = rec_mode
        self.models_dir = Path("/models")
        self.has_vietocr_model = True
        self.has_htr_model = True
        self._latin_rec = None
        self._doc_ori = object() if doc_ori else None
        self._textline_ori = None
        self._doc_layout = None
        self._slanet = None
        self.recs = recs if recs is not None else ["vietocr_int8"]
        self.is_fallback = False
        self.raise_on_call = False
        self.image_calls = 0
        self.bgr_calls: list[str] = []

    def ocr_image(self, _path: Path, source_label: str = "") -> OCRResult:
        self.image_calls += 1
        if self.raise_on_call:
            raise RuntimeError("boom")
        return _make_ocr_result(f"IMG:{source_label}#{self.image_calls}", list(self.recs), is_fallback=self.is_fallback)

    def ocr_bgr(self, _img, source_label: str = "") -> OCRResult:
        self.bgr_calls.append(source_label)
        if self.raise_on_call:
            raise RuntimeError("boom")
        return _make_ocr_result(f"PDF:{source_label}#{len(self.bgr_calls)}", list(self.recs), is_fallback=self.is_fallback)


class TestOcrFilesPerTrialCache(unittest.IsolatedAsyncioTestCase):
    async def test_image_cache_hit_miss_dedup_and_param_signature(self) -> None:
        img_a = _make_png_bytes((220, 220, 220), (80, 80))
        img_b = _make_png_bytes((180, 180, 180), (80, 80))
        env = _FakeExecEnv(files={"/app/a.png": img_a})
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        engine = _StubOCREngine()

        with patch("harness.tools.get_ocr_engine", return_value=engine):
            r1 = await _exec(ex, "ocr_files", {"paths": ["/app/a.png"]})
            self.assertFalse(r1.is_error)
            self.assertEqual(engine.image_calls, 1)
            self.assertEqual(ex.ocr_cache_hits, 0)
            self.assertEqual(ex.ocr_cache_misses, 1)
            self.assertNotIn("cache_hits=", r1.text)

            # Second identical call -> cache hit
            r2 = await _exec(ex, "ocr_files", {"paths": ["/app/a.png"]})
            self.assertFalse(r2.is_error)
            self.assertEqual(engine.image_calls, 1)
            self.assertEqual(ex.ocr_cache_hits, 1)
            self.assertIn("cache_hits=1", r2.text)

            # Same bytes at different container path (source_label changes) -> cache miss
            env.files["/app/viet_tay_a.png"] = img_a
            r3 = await _exec(ex, "ocr_files", {"paths": ["/app/viet_tay_a.png"]})
            self.assertFalse(r3.is_error)
            self.assertEqual(engine.image_calls, 2)

            # Modified bytes at same path -> cache miss
            env.files["/app/a.png"] = img_b
            r4 = await _exec(ex, "ocr_files", {"paths": ["/app/a.png"]})
            self.assertFalse(r4.is_error)
            self.assertEqual(engine.image_calls, 3)

            # Engine parameter change (rec_mode) -> cache miss
            engine.rec_mode = "printed"
            await _exec(ex, "ocr_files", {"paths": ["/app/a.png"]})
            self.assertEqual(engine.image_calls, 4)

            # Engine parameter change (_doc_ori) -> cache miss
            engine._doc_ori = object()
            await _exec(ex, "ocr_files", {"paths": ["/app/a.png"]})
            self.assertEqual(engine.image_calls, 5)

            # Engine parameter change (models_dir) -> cache miss
            engine.models_dir = Path("/other_models")
            await _exec(ex, "ocr_files", {"paths": ["/app/a.png"]})
            self.assertEqual(engine.image_calls, 6)

    async def test_same_batch_duplicate_path_deduped_inflight(self) -> None:
        env = _FakeExecEnv(files={"/app/dup.png": _make_png_bytes((210, 210, 210), (64, 64))})
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        engine = _StubOCREngine()
        with patch("harness.tools.get_ocr_engine", return_value=engine):
            res = await _exec(ex, "ocr_files", {"paths": ["/app/dup.png", "/app/dup.png"]})
        self.assertFalse(res.is_error)
        self.assertEqual(engine.image_calls, 1)
        self.assertEqual(ex.ocr_cache_hits, 1)
        self.assertIn("cache_hits=1", res.text)

    async def test_errors_empty_and_fallbacks_are_never_cached(self) -> None:
        env = _FakeExecEnv(files={"/app/f.png": _make_png_bytes((200, 200, 200), (64, 64))})
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        bad_configs = [
            (["latin_ppocrv5"], False, False),
            (["vietocr_fallback"], False, False),
            (["error"], False, False),
            (["timeout"], False, False),
            ([], False, False),
            (["vietocr_int8"], True, False),  # is_fallback=True
            (["vietocr_int8"], False, True),  # exception
        ]
        for recs, is_fb, raises in bad_configs:
            with self.subTest(recs=recs, is_fb=is_fb, raises=raises):
                engine = _StubOCREngine(recs=recs)
                engine.is_fallback = is_fb
                engine.raise_on_call = raises
                with patch("harness.tools.get_ocr_engine", return_value=engine):
                    await _exec(ex, "ocr_files", {"paths": ["/app/f.png"]})
                    await _exec(ex, "ocr_files", {"paths": ["/app/f.png"]})
                self.assertEqual(engine.image_calls, 2)
        self.assertEqual(ex.ocr_cache_hits, 0)
        self.assertEqual(len(ex._ocr_page_cache), 0)

    async def test_pdf_partial_expansion_uses_cache_without_zero_pages_error(self) -> None:
        # Build a tiny 2-page blank PDF via Pillow
        buf = io.BytesIO()
        p1 = Image.new("RGB", (200, 200), (255, 255, 255))
        p2 = Image.new("RGB", (200, 200), (250, 250, 250))
        p1.save(buf, format="PDF", save_all=True, append_images=[p2])
        pdf_bytes = buf.getvalue()

        env = _FakeExecEnv(files={"/app/scan.pdf": pdf_bytes})
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        engine = _StubOCREngine(recs=["vietocr_int8"])

        rendered_calls: list[list[int]] = []

        def fake_render(local_path: Path, dpi: int = 150, pages: list[int] | None = None):
            rendered_calls.append(list(pages or []))
            return len(pages or []), [(p, Image.new("RGB", (10, 10))) for p in (pages or [])]

        with (
            patch("harness.tools.get_ocr_engine", return_value=engine),
            patch("harness.tools.render_pdf_pages_bgr", side_effect=fake_render),
        ):
            r1 = await _exec(ex, "ocr_files", {"paths": ["/app/scan.pdf"], "max_pages_per_pdf": 1})
            self.assertFalse(r1.is_error)
            self.assertEqual(rendered_calls, [[1]])

            # Re-call with exact same 1-page range: 100% served from cache, NO "0 renderable pages" error!
            r2 = await _exec(ex, "ocr_files", {"paths": ["/app/scan.pdf"], "max_pages_per_pdf": 1})
            self.assertFalse(r2.is_error)
            self.assertNotIn("0 renderable pages", r2.text)
            self.assertEqual(rendered_calls, [[1]])
            self.assertIn("cache_hits=1", r2.text)

            # Expand to 2 pages: only page 2 rendered & OCR'd
            r3 = await _exec(ex, "ocr_files", {"paths": ["/app/scan.pdf"], "max_pages_per_pdf": 2})
            self.assertFalse(r3.is_error)
            self.assertEqual(rendered_calls, [[1], [2]])
            self.assertEqual(engine.bgr_calls, ["/app/scan.pdf#page=1", "/app/scan.pdf#page=2"])
            self.assertIn("cache_hits=1", r3.text)

    async def test_signature_safe_on_minimal_fake_engine_and_fifo_eviction(self) -> None:
        minimal = SimpleNamespace(ocr_bgr=lambda *_a, **_k: None)
        sig = _ocr_engine_params_signature(minimal)
        self.assertIsInstance(sig, tuple)
        self.assertEqual(len(sig), 10)

        env = _FakeExecEnv()
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        for i in range(MAX_OCR_PAGE_CACHE_ENTRIES):
            _ocr_cache_put(ex._ocr_page_cache, (f"k{i}",), _make_ocr_result(f"v{i}", ["vietocr_int8"]))
        # Overwriting an existing non-oldest key must NOT evict the oldest key ("k0")
        _ocr_cache_put(ex._ocr_page_cache, ("k1",), _make_ocr_result("v1_new", ["vietocr_int8"]))
        self.assertEqual(len(ex._ocr_page_cache), MAX_OCR_PAGE_CACHE_ENTRIES)
        self.assertEqual(ex._ocr_page_cache[("k1",)].full_text, "v1_new")
        self.assertIn(("k0",), ex._ocr_page_cache)
        # Inserting a brand-new key evicts the oldest key ("k0")
        _ocr_cache_put(ex._ocr_page_cache, ("k_new",), _make_ocr_result("v_new", ["vietocr_int8"]))
        self.assertEqual(len(ex._ocr_page_cache), MAX_OCR_PAGE_CACHE_ENTRIES)
        self.assertNotIn(("k0",), ex._ocr_page_cache)
        self.assertIn(("k_new",), ex._ocr_page_cache)

    async def test_real_hybrid_ocr_integration_cache_hit(self) -> None:
        if not is_ocr_available():
            self.skipTest("Offline OCR models not available")
        sample = (
            Path(__file__).resolve().parents[3]
            / "kit"
            / "tasks"
            / "public"
            / "d4.hoa-don-viet-tay.s0102"
            / "environment"
            / "files"
            / "phieu_thu"
            / "IMG_20260210_1977.png"
        )
        if not sample.is_file():
            self.skipTest("Sample public PNG not present")
        env = _FakeExecEnv(files={"/app/sample.png": sample.read_bytes()})
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        r1 = await _exec(ex, "ocr_files", {"paths": ["/app/sample.png"]})
        r2 = await _exec(ex, "ocr_files", {"paths": ["/app/sample.png"]})
        self.assertFalse(r1.is_error)
        self.assertFalse(r2.is_error)
        self.assertEqual(ex.ocr_cache_hits, 1)
        self.assertIn("cache_hits=1", r2.text)
        body1 = "\n".join(r1.text.splitlines()[1:])
        body2 = "\n".join(r2.text.splitlines()[1:])
        self.assertEqual(body1, body2)


if __name__ == "__main__":
    unittest.main()
