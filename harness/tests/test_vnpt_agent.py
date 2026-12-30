"""Unit tests for VnptAgent, EnvProbe, GuiController, and extended harness contracts."""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
from openai import AuthenticationError, BadRequestError, InternalServerError, RateLimitError
from PIL import Image

from harness import VnptAgent
from harness.agent import BaselineAgent
from harness.graph import (
    GUI_SYSTEM_ADDENDUM,
    SYSTEM_PROMPT,
    build_agent_graph,
    build_system_prompt,
)
from harness.models import build_model_roster
from harness.ratelimit import RateLimiter, RateLimitWaitExceeded
from harness.gui import GuiController, draw_coordinate_grid
from harness.models import resolve_model_map
from harness.probe import EnvProbe, probe_environment
from harness.ratelimit import (
    DEFAULT_MAX_RPM,
    DEFAULT_MAX_TPM,
    DEFAULT_WINDOW_SEC,
    SAFE_MAX_RPM,
    SAFE_MAX_TPM,
    SAFE_MIN_INTERVAL_SEC,
    SAFE_WINDOW_SEC,
    clear_rate_limiters,
    get_rate_limiter,
)
from harness.tools import (
    TOOL_SCHEMAS,
    ToolExecutor,
    ToolResult,
    _encode_image,
    _parse_and_validate_args,
    get_tool_schemas,
    verify_expected_outputs,
)
from harness.trajectory import TrajectoryLogger, compact_messages

ENV_MODELS = (
    "vnptai-hackathon-2026/v-swift,"
    "vnptai-hackathon-2026/v-flash,"
    "vnptai-hackathon-2026/v-pro"
)


def _make_png_bytes(width: int = 200, height: int = 120, color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_exif_rotated_jpeg(width: int = 160, height: int = 80, orientation: int = 6) -> bytes:
    """Create a JPEG with EXIF Orientation tag (6 = 90 deg CW -> transposed dims 80x160)."""
    img = Image.new("RGB", (width, height), (30, 120, 210))
    exif = img.getexif()
    exif[274] = orientation  # 0x0112 Orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _decode_data_uri(uri: str) -> Image.Image:
    _, b64 = uri.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def _make_response(
    content: str | None = None,
    tool_calls: list[object] | None = None,
    finish_reason: str = "tool_calls",
    prompt_tokens: int = 200,
    completion_tokens: int = 50,
    response_id: str = "chatcmpl-vnpt-test",
) -> SimpleNamespace:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(id=response_id, choices=[choice], usage=usage)


def _make_tc(tc_id: str, name: str, arguments: dict | str) -> SimpleNamespace:
    args_str = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(id=tc_id, function=SimpleNamespace(name=name, arguments=args_str))


def _make_finish_tc(tc_id: str = "call_finish", summary: str = "done") -> SimpleNamespace:
    return _make_tc(tc_id, "finish", {"summary": summary})


def _initial_state(
    *,
    model_id: str = "vnptai-hackathon-2026/v-swift",
    short_name: str = "v-swift",
    tool_choice: str = "auto",
    system_prompt: str = SYSTEM_PROMPT,
    user_content: str = "Complete the task.",
) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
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


class _FakeEnv:
    """In-memory fake BaseEnvironment recording executed commands."""

    def __init__(
        self,
        *,
        exec_handler=None,
        stdout: str = "",
        stderr: str = "",
        return_code: int = 0,
        files: dict[str, bytes] | None = None,
    ) -> None:
        self.commands: list[tuple[str, int]] = []
        self.files: dict[str, bytes] = dict(files or {})
        self._exec_handler = exec_handler
        self._stdout = stdout
        self._stderr = stderr
        self._return_code = return_code

    async def exec(self, command: str, timeout_sec: int = 60) -> SimpleNamespace:
        self.commands.append((command, timeout_sec))
        if self._exec_handler is not None:
            return self._exec_handler(command, timeout_sec)
        return SimpleNamespace(
            return_code=self._return_code,
            stdout=self._stdout,
            stderr=self._stderr,
        )

    async def download_file(self, source_path: str, target_path: Path) -> None:
        if source_path not in self.files:
            raise FileNotFoundError(source_path)
        target_path.write_bytes(self.files[source_path])

    async def upload_file(self, source_path: Path, target_path: str) -> None:
        self.files[target_path] = source_path.read_bytes()


class _FakeExecutor:
    def __init__(self, result_fn=None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._result_fn = result_fn

    async def execute(self, name: str, arguments_json: str, max_timeout_sec: int | None = None) -> ToolResult:
        _ = max_timeout_sec
        self.calls.append((name, arguments_json))
        if self._result_fn is not None:
            return self._result_fn(name, arguments_json)
        if name == "finish":
            return ToolResult(text="Finished.", is_finish=True)
        return ToolResult(text="ok")


class TestProbeEnvironment(unittest.IsolatedAsyncioTestCase):
    async def test_detects_gui_desktop(self) -> None:
        payload = json.dumps(
            {
                "gui_mode": "gui_desktop",
                "has_session_cookie": False,
                "has_gui_token": True,
                "app_tree": "\n".join(f"/app/file_{i}.txt (123B)" for i in range(60)),
                "available_tools": ["python3", "curl", "openpyxl"],
            }
        )
        env = _FakeEnv(stdout=payload)
        probe = await probe_environment(env)  # type: ignore[arg-type]
        self.assertIsInstance(probe, EnvProbe)
        self.assertEqual(probe.gui_mode, "gui_desktop")
        self.assertTrue(probe.has_gui_token)
        self.assertFalse(probe.has_session_cookie)
        self.assertIn("python3", probe.available_tools)
        self.assertLessEqual(len(probe.summary_text), 2800)
        self.assertEqual(len(env.commands), 1)
        self.assertLessEqual(env.commands[0][1], 20)

    async def test_detects_gui_x11(self) -> None:
        payload = json.dumps(
            {
                "gui_mode": "gui_x11",
                "has_session_cookie": True,
                "has_gui_token": False,
                "app_tree": "/app/index.html (450B)",
                "available_tools": ["python3", "xdotool", "import"],
            }
        )
        env = _FakeEnv(stdout=payload)
        probe = await probe_environment(env)  # type: ignore[arg-type]
        self.assertEqual(probe.gui_mode, "gui_x11")
        self.assertTrue(probe.has_session_cookie)
        self.assertFalse(probe.has_gui_token)
        self.assertLessEqual(len(probe.summary_text), 2000)

    async def test_detects_none(self) -> None:
        payload = json.dumps(
            {
                "gui_mode": "none",
                "has_session_cookie": False,
                "has_gui_token": False,
                "app_tree": "/app/input/data.csv (1024B)",
                "available_tools": ["python3", "pdftotext"],
            }
        )
        env = _FakeEnv(stdout=payload)
        probe = await probe_environment(env)  # type: ignore[arg-type]
        self.assertEqual(probe.gui_mode, "none")
        self.assertFalse(probe.has_session_cookie)
        self.assertFalse(probe.has_gui_token)
        self.assertLessEqual(len(probe.summary_text), 2000)

    async def test_summary_capped_at_2800_chars(self) -> None:
        payload = json.dumps(
            {
                "gui_mode": "gui_desktop",
                "has_session_cookie": True,
                "has_gui_token": True,
                "app_tree": "\n".join(f"/app/very_long_directory_name_{i}/file_{i}.xlsx (99999B)" for i in range(60)),
                "available_tools": [f"tool_{i}" for i in range(25)],
            }
        )
        env = _FakeEnv(stdout=payload)
        probe = await probe_environment(env)  # type: ignore[arg-type]
        self.assertLessEqual(len(probe.summary_text), 2800)
        self.assertIn("missing_cli:", probe.summary_text)
        self.assertIn("missing_py:", probe.summary_text)

    async def test_exception_and_bad_output_fallback(self) -> None:
        def boom(cmd: str, timeout: int):
            raise RuntimeError("docker exec failed")

        env_exc = _FakeEnv(exec_handler=boom)
        probe_exc = await probe_environment(env_exc)  # type: ignore[arg-type]
        self.assertEqual(probe_exc, EnvProbe("none", False, False, "", [], ""))

        env_bad = _FakeEnv(stdout="not valid json {{{", return_code=0)
        probe_bad = await probe_environment(env_bad)  # type: ignore[arg-type]
        self.assertEqual(probe_bad, EnvProbe("none", False, False, "", [], ""))

        env_rc = _FakeEnv(stdout="", return_code=1)
        probe_rc = await probe_environment(env_rc)  # type: ignore[arg-type]
        self.assertEqual(probe_rc, EnvProbe("none", False, False, "", [], ""))


class TestGuiHelpersAndController(unittest.IsolatedAsyncioTestCase):
    def test_draw_coordinate_grid_full_and_cropped(self) -> None:
        blank_full = Image.new("RGB", (800, 600), (255, 255, 255))
        gridded_full = draw_coordinate_grid(blank_full, orig_size=(800, 600))
        self.assertEqual(gridded_full.size, (800, 600))
        self.assertNotEqual(gridded_full.tobytes(), blank_full.tobytes())
        # Verify grid did not mutate the original image in place.
        self.assertEqual(blank_full.getpixel((100, 300)), (255, 255, 255))

        blank_crop = Image.new("RGB", (300, 200), (255, 255, 255))
        gridded_crop = draw_coordinate_grid(
            blank_crop,
            orig_size=(1280, 800),
            crop_origin=(400, 250),
            crop_size=(300, 200),
        )
        self.assertEqual(gridded_crop.size, (300, 200))
        self.assertNotEqual(gridded_crop.tobytes(), blank_crop.tobytes())

    async def test_gui_desktop_screenshot_and_act(self) -> None:
        png = _make_png_bytes(1280, 800)
        env = _FakeEnv(files={"/tmp/_harness_gui.png": png}, stdout='{"ok": true}')
        ctrl = GuiController(env, "gui_desktop")  # type: ignore[arg-type]

        shot = await ctrl.screenshot(crop=[100, 100, 500, 400], grid=True, max_side=640)
        self.assertFalse(shot.is_error)
        self.assertIsNotNone(shot.image_data_uri)
        self.assertIn("1280x800", shot.text)
        self.assertIn("gui.local:8000/v1/screenshot", env.commands[0][0])

        act_res = await ctrl.act(
            actions=[
                {"type": "click", "x": 200, "y": 150},
                {"type": "type", "text": "Xin chào Việt Nam"},
                {"type": "key", "key": "Return"},
                {"type": "scroll", "x": 200, "y": 150, "delta_y": -3},
                {"type": "wait", "ms": 100},
            ],
            wait_after_ms=100,
            grid=True,
        )
        self.assertFalse(act_res.is_error)
        self.assertIsNotNone(act_res.image_data_uri)
        # First act command should hit /v1/action with bearer token logic
        act_cmd = env.commands[1][0]
        self.assertIn("gui.local:8000/v1/action", act_cmd)
        self.assertIn(".gui_token", act_cmd)

    async def test_gui_x11_screenshot_and_vietnamese_clipboard_type(self) -> None:
        png = _make_png_bytes(1280, 800)
        env = _FakeEnv(files={"/tmp/_harness_gui.png": png}, stdout="ok")
        ctrl = GuiController(env, "gui_x11")  # type: ignore[arg-type]

        shot = await ctrl.screenshot(grid=True, max_side=1280)
        self.assertFalse(shot.is_error)
        self.assertIsNotNone(shot.image_data_uri)
        self.assertIn("DISPLAY=:99", env.commands[0][0])

        act_res = await ctrl.act(
            actions=[
                {"type": "click", "x": 320, "y": 240, "button": "left"},
                {"type": "type", "text": "Nguyễn Văn A - 1.250.000₫"},
                {"type": "double_click", "x": 400, "y": 300},
                {"type": "drag", "x1": 100, "y1": 100, "x2": 300, "y2": 200},
                {"type": "key", "key": "Return"},
            ],
            wait_after_ms=150,
            grid=False,
        )
        self.assertFalse(act_res.is_error)
        self.assertIsNotNone(act_res.image_data_uri)
        act_cmd = env.commands[1][0]
        self.assertTrue("DISPLAY=:99" in act_cmd or "env['DISPLAY'] = ':99'" in act_cmd)
        self.assertIn("xdotool", act_cmd)
        # Regression: --sync on xdotool mousemove hangs in Xvfb when cursor is already at target.
        self.assertNotIn("--sync", act_cmd)
        # Non-ASCII Vietnamese text must take the clipboard path (xclip/xsel + ctrl+v).
        self.assertTrue("xclip" in act_cmd or "xsel" in act_cmd)
        self.assertIn("ctrl+v", act_cmd.lower())

    async def test_gui_error_handling(self) -> None:
        env_fail = _FakeEnv(return_code=1, stderr="connection refused")
        ctrl_none = GuiController(env_fail, "none")  # type: ignore[arg-type]
        r_none = await ctrl_none.screenshot()
        self.assertTrue(r_none.is_error)

        ctrl_desk = GuiController(env_fail, "gui_desktop")  # type: ignore[arg-type]
        r_shot_err = await ctrl_desk.screenshot()
        self.assertTrue(r_shot_err.is_error)

        r_empty = await ctrl_desk.act(actions=[])
        self.assertTrue(r_empty.is_error)

        r_too_many = await ctrl_desk.act(actions=[{"type": "wait", "ms": 50}] * 61)
        self.assertTrue(r_too_many.is_error)

        r_act_err = await ctrl_desk.act(actions=[{"type": "click", "x": 10, "y": 10}])
        self.assertTrue(r_act_err.is_error)

    async def test_gui_coord_pair_normalization_and_batch_cap_30(self) -> None:
        png = _make_png_bytes(1280, 720)
        env = _FakeEnv(files={"/tmp/_harness_gui.png": png}, stdout='{"ok": true}')
        ctrl = GuiController(env, "gui_desktop")  # type: ignore[arg-type]

        res = await ctrl.act(
            actions=[
                {"type": "click", "x": [540, 114]},
                {"type": "click", "point": [100, 200]},
                {"type": "click", "coords": [150, 250]},
                {"type": "click", "pos": [200, 300]},
                {"type": "drag", "x": 10, "y": 20, "to_x": [300, 400]},
                {"type": "scroll", "x": [700, 400], "direction": "up", "amount": 3},
            ],
            wait_after_ms=100,
        )
        self.assertFalse(res.is_error, f"Unexpected error: {res.text}")
        self.assertIsNotNone(res.image_data_uri)

        # 25-action batch succeeds (under new cap of 30)
        res_25 = await ctrl.act(actions=[{"type": "wait", "ms": 50}] * 25, wait_after_ms=100)
        self.assertFalse(res_25.is_error, f"Unexpected error on 25-action batch: {res_25.text}")

        # Bad coordinates return clean validation error (never raw TypeError float()).
        for bad_act in (
            {"type": "click", "x": "oops", "y": 10},
            {"type": "click", "x": [1, 2, 3]},
        ):
            r_bad = await ctrl.act(actions=[bad_act])
            self.assertTrue(r_bad.is_error)
            self.assertNotIn("float() argument", r_bad.text)


class TestToolsExtensions(unittest.IsolatedAsyncioTestCase):
    def test_get_tool_schemas_by_gui_mode(self) -> None:
        core_count = len(TOOL_SCHEMAS)
        self.assertGreaterEqual(core_count, 7)
        none_schemas = get_tool_schemas("none")
        self.assertEqual(len(none_schemas), core_count)
        none_names = {s["function"]["name"] for s in none_schemas}
        self.assertIn("inspect_pdf", none_names)
        self.assertNotIn("gui_screenshot", none_names)
        self.assertNotIn("gui_act", none_names)

        for mode in ("gui_desktop", "gui_x11"):
            gui_schemas = get_tool_schemas(mode)
            self.assertEqual(len(gui_schemas), core_count + 2)
            gui_names = {s["function"]["name"] for s in gui_schemas}
            self.assertIn("inspect_pdf", gui_names)
            self.assertIn("gui_screenshot", gui_names)
            self.assertIn("gui_act", gui_names)

    def test_inspect_pdf_and_view_image_paths_validation(self) -> None:
        args, err = _parse_and_validate_args("inspect_pdf", '{"path": "/app/doc.pdf", "pages": "1-4", "dpi": 150, "force_render": true}')
        self.assertIsNone(err)
        self.assertEqual(args["pages"], "1-4")
        _, err_bad = _parse_and_validate_args("inspect_pdf", '{}')
        self.assertIsNotNone(err_bad)

        args_vp, err_vp = _parse_and_validate_args("view_image", '{"paths": ["/tmp/a.png", "/tmp/b.png"]}')
        self.assertIsNone(err_vp)
        self.assertEqual(len(args_vp["paths"]), 2)
        _, err_both = _parse_and_validate_args("view_image", '{"path": "/tmp/a.png", "paths": ["/tmp/b.png"]}')
        self.assertIsNotNone(err_both)
        _, err_too_many = _parse_and_validate_args("view_image", json.dumps({"paths": [f"/tmp/{i}.png" for i in range(7)]}))
        self.assertIsNotNone(err_too_many)

    async def test_view_image_paths_montage_execution(self) -> None:
        img1 = _make_png_bytes(120, 80, (255, 0, 0))
        img2 = _make_png_bytes(120, 80, (0, 0, 255))
        env = _FakeEnv(files={"/tmp/p1.png": img1, "/tmp/p2.png": img2})
        executor = ToolExecutor(env)  # type: ignore[arg-type]
        res = await executor.execute("view_image", json.dumps({"paths": ["/tmp/p1.png", "/tmp/p2.png"]}))
        self.assertFalse(res.is_error, f"Unexpected error: {res.text}")
        self.assertIsNotNone(res.image_data_uri)
        decoded = _decode_data_uri(res.image_data_uri or "")
        self.assertGreater(decoded.width, 120)

    async def test_gui_pixel_diff_and_unified_action_normalization(self) -> None:
        png_a = _make_png_bytes(800, 600, (240, 240, 240))
        png_b = _make_png_bytes(800, 600, (20, 40, 200))
        state = {"img": png_a}

        class _ChangingEnv(_FakeEnv):
            async def download_file(self, source_path: str, target_path: Path) -> None:
                _ = source_path
                target_path.write_bytes(state["img"])

        env = _ChangingEnv(stdout='{"ok": true}')
        ctrl = GuiController(env, "gui_desktop")  # type: ignore[arg-type]

        shot = await ctrl.screenshot()
        self.assertFalse(shot.is_error)

        # Same image -> screen_changed=False + warning
        r_same = await ctrl.act(actions=[{"type": "click", "x": 100, "y": 100}])
        self.assertFalse(r_same.is_error)
        self.assertIs(r_same.screen_changed, False)
        self.assertIn("unchanged", r_same.text.lower())

        # Changed image + inferred key / dy / seconds / screenshot-only batch
        state["img"] = png_b
        r_diff = await ctrl.act(actions=[{"keys": "Ctrl+a"}, {"type": "scroll", "x": 100, "y": 100, "dy": -2}, {"type": "wait", "seconds": 0.1}])
        self.assertFalse(r_diff.is_error, f"Unexpected error: {r_diff.text}")
        self.assertIs(r_diff.screen_changed, True)

        r_shot_only = await ctrl.act(actions=[{"type": "screenshot"}])
        self.assertFalse(r_shot_only.is_error)
        self.assertIsNotNone(r_shot_only.image_data_uri)

    async def test_gui_click_aliases_and_triple_click_expansion(self) -> None:
        from harness.gui import DEFAULT_GUI_MAX_SIDE, MAX_ACTIONS_PER_CALL

        self.assertEqual(MAX_ACTIONS_PER_CALL, 60)
        self.assertEqual(DEFAULT_GUI_MAX_SIDE, 1280)

        png = _make_png_bytes(1280, 720)
        env = _FakeEnv(files={"/tmp/_harness_gui.png": png}, stdout='{"ok": true}')
        ctrl = GuiController(env, "gui_desktop")  # type: ignore[arg-type]

        res = await ctrl.act(
            actions=[
                {"type": "left_click", "x": 100, "y": 120},
                {"type": "right_click", "x": 150, "y": 160},
                {"type": "middle_click", "x": 200, "y": 210},
                {"type": "triple_click", "x": 300, "y": 310},
            ],
            wait_after_ms=50,
        )
        self.assertFalse(res.is_error, f"Unexpected error: {res.text}")
        self.assertIsNotNone(res.image_data_uri)
        # Validate expanded actions count (3 clicks + triple_click->[click, ctrl+a] = 5 actions)
        act_cmd = env.commands[0][0]
        self.assertIn("gui.local:8000/v1/action", act_cmd)

        # Validation accepts aliases & 60 actions, rejects 61.
        _, err_alias = _parse_and_validate_args(
            "gui_act",
            json.dumps({"actions": [{"type": "left_click", "x": 10, "y": 20}, {"type": "triple_click", "x": 30, "y": 40}]}),
        )
        self.assertIsNone(err_alias)
        _, err_60 = _parse_and_validate_args("gui_act", json.dumps({"actions": [{"type": "wait", "ms": 10}] * 60}))
        self.assertIsNone(err_60)
        _, err_61 = _parse_and_validate_args("gui_act", json.dumps({"actions": [{"type": "wait", "ms": 10}] * 61}))
        self.assertIsNotNone(err_61)

    async def test_read_file_xlsx_all_sheets_and_docx(self) -> None:
        import zipfile

        # 1) Build minimal valid 2-sheet .xlsx with shared strings, numeric cell, and formula
        with tempfile.TemporaryDirectory() as tmp:
            xlsx_path = Path(tmp) / "book.xlsx"
            with zipfile.ZipFile(xlsx_path, "w") as zf:
                zf.writestr(
                    "xl/workbook.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    '<sheets>'
                    '<sheet name="DoanhThu" sheetId="1" r:id="rId1"/>'
                    '<sheet name="ChiPhi" sheetId="2" r:id="rId2"/>'
                    '</sheets></workbook>',
                )
                zf.writestr(
                    "xl/_rels/workbook.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
                    '</Relationships>',
                )
                zf.writestr(
                    "xl/sharedStrings.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<si><t>Thang 1</t></si>'
                    '<si><t>Tien dien</t></si>'
                    '</sst>',
                )
                zf.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1">'
                    '<c r="A1" t="s"><v>0</v></c>'
                    '<c r="B1"><v>500000</v></c>'
                    '</row></sheetData></worksheet>',
                )
                zf.writestr(
                    "xl/worksheets/sheet2.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1">'
                    '<c r="A1" t="s"><v>1</v></c>'
                    '<c r="B1"><f>SUM(C1:C2)</f><v>250000</v></c>'
                    '</row></sheetData></worksheet>',
                )

            docx_path = Path(tmp) / "policy.docx"
            with zipfile.ZipFile(docx_path, "w") as zf:
                zf.writestr(
                    "word/document.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    '<w:body>'
                    '<w:p><w:r><w:t>Quy che cong tac phi 2026</w:t></w:r></w:p>'
                    '<w:tbl><w:tr>'
                    '<w:tc><w:p><w:r><w:t>Vung A</w:t></w:r></w:p></w:tc>'
                    '<w:tc><w:p><w:r><w:t>300000</w:t></w:r></w:p></w:tc>'
                    '</w:tr></w:tbl>'
                    '</w:body></w:document>',
                )

            env = _FakeEnv(
                files={
                    "/app/book.xlsx": xlsx_path.read_bytes(),
                    "/app/policy.docx": docx_path.read_bytes(),
                }
            )
            executor = ToolExecutor(env)  # type: ignore[arg-type]

            rx = await executor.execute("read_file", json.dumps({"path": "/app/book.xlsx"}))
            self.assertFalse(rx.is_error, f"Unexpected xlsx error: {rx.text}")
            self.assertIn("DoanhThu", rx.text)
            self.assertIn("ChiPhi", rx.text)
            self.assertIn("Thang 1", rx.text)
            self.assertIn("500000", rx.text)
            self.assertIn("Tien dien", rx.text)
            self.assertIn("250000", rx.text)
            self.assertIn("SUM(C1:C2)", rx.text)

            rd = await executor.execute("read_file", json.dumps({"path": "/app/policy.docx"}))
            self.assertFalse(rd.is_error, f"Unexpected docx error: {rd.text}")
            self.assertIn("Quy che cong tac phi 2026", rd.text)
            self.assertIn("Vung A", rd.text)
            self.assertIn("300000", rd.text)

    async def test_inspect_pdf_batch_paths_validation_and_execution(self) -> None:
        args, err = _parse_and_validate_args(
            "inspect_pdf",
            json.dumps({"paths": ["/app/a.pdf", "/app/b.pdf"], "pages": "1-2"}),
        )
        self.assertIsNone(err)
        self.assertEqual(len(args["paths"]), 2)
        _, err_both = _parse_and_validate_args(
            "inspect_pdf",
            json.dumps({"path": "/app/a.pdf", "paths": ["/app/b.pdf"]}),
        )
        self.assertIsNotNone(err_both)
        _, err_17 = _parse_and_validate_args(
            "inspect_pdf",
            json.dumps({"paths": [f"/app/{i}.pdf" for i in range(17)]}),
        )
        self.assertIsNotNone(err_17)

        batch_out = json.dumps(
            {
                "ok": True,
                "docs": [
                    {
                        "path": "/app/a.pdf",
                        "ok": True,
                        "size": 1000,
                        "total_pages": 1,
                        "requested_pages": [1],
                        "page_texts": {"1": "Alpha PDF content 111"},
                        "page_chars": {"1": 18},
                        "scanned_pages": [],
                        "extractor": "pdftotext",
                    },
                    {
                        "path": "/app/b.pdf",
                        "ok": True,
                        "size": 1200,
                        "total_pages": 1,
                        "requested_pages": [1],
                        "page_texts": {"1": "Beta PDF content 222"},
                        "page_chars": {"1": 17},
                        "scanned_pages": [],
                        "extractor": "pdftotext",
                    },
                ],
                "render_queue": [],
                "omitted_render": [],
                "has_pdftoppm": False,
                "has_fitz": False,
            }
        )
        env = _FakeEnv(stdout=batch_out)
        executor = ToolExecutor(env)  # type: ignore[arg-type]
        res = await executor.execute(
            "inspect_pdf",
            json.dumps({"paths": ["/app/a.pdf", "/app/b.pdf"], "pages": "1"}),
        )
        self.assertFalse(res.is_error, f"Unexpected batch error: {res.text}")
        self.assertIn("Alpha PDF content 111", res.text)
        self.assertIn("Beta PDF content 222", res.text)

    def test_gui_py_has_no_macos_font_paths(self) -> None:
        gui_src = (Path(__file__).resolve().parents[1] / "src" / "harness" / "gui.py").read_text(encoding="utf-8")
        self.assertNotIn("/System/Library/Fonts", gui_src)

    def test_view_image_grid_validation(self) -> None:
        args, err = _parse_and_validate_args("view_image", '{"path": "/tmp/a.png", "grid": true}')
        self.assertIsNone(err)
        self.assertTrue(args["grid"])

        args_f, err_f = _parse_and_validate_args("view_image", '{"path": "/tmp/a.png", "grid": false}')
        self.assertIsNone(err_f)
        self.assertFalse(args_f["grid"])

        _, err_bad = _parse_and_validate_args("view_image", '{"path": "/tmp/a.png", "grid": "yes"}')
        self.assertIsNotNone(err_bad)

    def test_encode_image_applies_exif_rotation(self) -> None:
        raw_jpeg = _make_exif_rotated_jpeg(width=160, height=80, orientation=6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rotated.jpg"
            path.write_bytes(raw_jpeg)
            uri_plain, _ = _encode_image(path, max_side=512, crop=None, grid=False)
            img_plain = _decode_data_uri(uri_plain)
            # EXIF Orientation=6 rotates 160x80 -> 80x160.
            self.assertEqual(img_plain.size, (80, 160))

            uri_grid, _ = _encode_image(path, max_side=512, crop=None, grid=True)
            img_grid = _decode_data_uri(uri_grid)
            self.assertEqual(img_grid.size, (80, 160))
            self.assertNotEqual(img_grid.tobytes(), img_plain.tobytes())

    async def test_verify_expected_outputs_no_paths(self) -> None:
        env = _FakeEnv()
        ok, msg = await verify_expected_outputs(env, "Update the database record and finish.")  # type: ignore[arg-type]
        self.assertTrue(ok)
        self.assertEqual(len(env.commands), 0)
        self.assertIsInstance(msg, str)

    async def test_verify_expected_outputs_cases(self) -> None:
        cases = [
            (
                "missing file",
                "Write result to /app/output/answer.json.",
                json.dumps({"ok": False, "errors": ["Missing: /app/output/answer.json"], "files": []}),
                False,
            ),
            (
                "invalid json",
                "Save /app/output/report.json.",
                json.dumps({"ok": False, "errors": ["Invalid JSON in /app/output/report.json"], "files": ["/app/output/report.json (10B)"]}),
                False,
            ),
            (
                "empty csv",
                "Export /app/output/items.csv.",
                json.dumps({"ok": False, "errors": ["Empty CSV: /app/output/items.csv"], "files": ["/app/output/items.csv (0B)"]}),
                False,
            ),
            (
                "valid json csv xlsx",
                "Create /app/output/answer.json, /app/output/items.csv and /app/output/summary.xlsx.",
                json.dumps(
                    {
                        "ok": True,
                        "errors": [],
                        "files": [
                            "/app/output/answer.json (120B)",
                            "/app/output/items.csv (450B)",
                            "/app/output/summary.xlsx (5120B)",
                        ],
                    }
                ),
                True,
            ),
        ]
        for label, instruction, stdout, expected_ok in cases:
            with self.subTest(label=label):
                env = _FakeEnv(stdout=stdout)
                ok, msg = await verify_expected_outputs(env, instruction)  # type: ignore[arg-type]
                self.assertEqual(ok, expected_ok)
                self.assertEqual(len(env.commands), 1)
                self.assertTrue(msg)

    async def test_verify_expected_outputs_executes_real_python_snippet(self) -> None:
        """Smoke-test the actual embedded python script generated by verify_expected_outputs."""
        import re
        import subprocess
        import zipfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "app" / "output"
            out_dir.mkdir(parents=True)
            json_path = out_dir / "ok.json"
            json_path.write_text('{"answer": 42}', encoding="utf-8")
            bad_json = out_dir / "bad.json"
            bad_json.write_text("{broken", encoding="utf-8")
            empty_csv = out_dir / "empty.csv"
            empty_csv.write_text(" , \n\n", encoding="utf-8")
            good_csv = out_dir / "good.csv"
            good_csv.write_text("col1,col2\n1,2\n", encoding="utf-8")
            good_xlsx = out_dir / "good.xlsx"
            with zipfile.ZipFile(good_xlsx, "w") as zf:
                zf.writestr(
                    "xl/workbook.xml",
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheets><sheet name="Sheet1" sheetId="1"/></sheets></workbook>',
                )
                zf.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData></worksheet>',
                )

            def run_real(command: str, timeout_sec: int) -> SimpleNamespace:
                # Re-map /app/output inside VERIFY_CFG_B64 and listing dir to temp dir.
                def _remap_b64(match: re.Match[str]) -> str:
                    cfg = json.loads(base64.b64decode(match.group(1)).decode("utf-8"))
                    cfg["expected"] = [p.replace("/app/output", str(out_dir)) for p in cfg.get("expected") or []]
                    cfg["expected_dirs"] = [p.replace("/app/output", str(out_dir)) for p in cfg.get("expected_dirs") or []]
                    b64 = base64.b64encode(json.dumps(cfg).encode("utf-8")).decode("ascii")
                    return f"VERIFY_CFG_B64={b64}"

                patched = re.sub(r"VERIFY_CFG_B64='?([A-Za-z0-9+/=]+)'?", _remap_b64, command)
                patched = patched.replace("out_dir = '/app/output'", f"out_dir = {str(out_dir)!r}")
                proc = subprocess.run(
                    ["bash", "-lc", patched],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                return SimpleNamespace(return_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

            env_missing = _FakeEnv(exec_handler=run_real)
            ok_m, msg_m = await verify_expected_outputs(
                env_missing, "Save /app/output/missing.json."  # type: ignore[arg-type]
            )
            self.assertFalse(ok_m)
            self.assertIn("missing.json", msg_m)

            env_bad_json = _FakeEnv(exec_handler=run_real)
            ok_bj, _ = await verify_expected_outputs(
                env_bad_json, "Save /app/output/bad.json."  # type: ignore[arg-type]
            )
            self.assertFalse(ok_bj)

            env_empty_csv = _FakeEnv(exec_handler=run_real)
            ok_ec, _ = await verify_expected_outputs(
                env_empty_csv, "Save /app/output/empty.csv."  # type: ignore[arg-type]
            )
            self.assertFalse(ok_ec)

            env_good = _FakeEnv(exec_handler=run_real)
            ok_g, _ = await verify_expected_outputs(
                env_good,
                "Save /app/output/ok.json, /app/output/good.csv, and /app/output/good.xlsx.",  # type: ignore[arg-type]
            )
            self.assertTrue(ok_g)

    async def test_executor_dispatches_gui_tools_only_when_enabled(self) -> None:
        env = _FakeEnv(files={"/tmp/_harness_gui.png": _make_png_bytes(400, 300)}, stdout="ok")
        exec_none = ToolExecutor(env, gui_mode="none")  # type: ignore[arg-type]
        res_err = await exec_none.execute("gui_screenshot", "{}")
        self.assertTrue(res_err.is_error)

        exec_gui = ToolExecutor(env, gui_mode="gui_x11")  # type: ignore[arg-type]
        res_ok = await exec_gui.execute("gui_screenshot", '{"grid": true}')
        self.assertFalse(res_ok.is_error)
        self.assertIsNotNone(res_ok.image_data_uri)

    async def test_inspect_pdf_preserves_full_text_under_budget(self) -> None:
        # 2-page 2,500-char PDF (page 1 = 1,900 chars with tail clause, page 2 = 600 chars)
        # MUST NOT be truncated (v2.0.1 bug truncated page 1 at ~1,400 chars right through Điều 3!).
        page1 = ("A" * 1850) + " DIEU_3_TAIL_CLAUSE_INTACT"
        page2 = ("B" * 570) + " PAGE_2_END"
        payload = json.dumps(
            {
                "ok": True,
                "size": 4096,
                "total_pages": 2,
                "requested_pages": [1, 2],
                "truncated_text_pages": False,
                "page_texts": {"1": page1, "2": page2},
                "page_chars": {
                    "1": len(page1.replace(" ", "")),
                    "2": len(page2.replace(" ", "")),
                },
                "scanned_pages": [],
                "render_pages": [],
                "omitted_render_pages": [],
                "extractor": "pdftotext",
                "has_pdftoppm": False,
                "has_fitz": False,
            }
        )
        env = _FakeEnv(stdout=payload)
        executor = ToolExecutor(env)  # type: ignore[arg-type]
        res = await executor.execute("inspect_pdf", json.dumps({"path": "/app/policy.pdf", "pages": "1-2"}))
        self.assertFalse(res.is_error, f"Unexpected error: {res.text}")
        self.assertIn("DIEU_3_TAIL_CLAUSE_INTACT", res.text)
        self.assertIn("PAGE_2_END", res.text)
        self.assertNotIn("WARNING: PDF text truncated", res.text)

    async def test_verify_expected_outputs_catches_missing_reason_code(self) -> None:
        import re
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "app" / "output"
            out_dir.mkdir(parents=True)
            (out_dir / "bad_refusal.json").write_text(
                json.dumps({"YC-815": {"status": "REFUSED", "reason_code": None}}),
                encoding="utf-8",
            )
            (out_dir / "good_refusal.json").write_text(
                json.dumps({"YC-815": {"status": "REFUSED", "reason_code": "THIEU_TINH_THANH"}}),
                encoding="utf-8",
            )
            (out_dir / "good_approved.json").write_text(
                json.dumps({"YC-812": {"status": "APPROVED", "reason_code": None}}),
                encoding="utf-8",
            )

            def run_real(command: str, timeout_sec: int) -> SimpleNamespace:
                def _remap_b64(match: re.Match[str]) -> str:
                    cfg = json.loads(base64.b64decode(match.group(1)).decode("utf-8"))
                    cfg["expected"] = [p.replace("/app/output", str(out_dir)) for p in cfg.get("expected") or []]
                    b64 = base64.b64encode(json.dumps(cfg).encode("utf-8")).decode("ascii")
                    return f"VERIFY_CFG_B64={b64}"

                patched = re.sub(r"VERIFY_CFG_B64='?([A-Za-z0-9+/=]+)'?", _remap_b64, command)
                patched = patched.replace("out_dir = '/app/output'", f"out_dir = {str(out_dir)!r}")
                proc = subprocess.run(
                    ["bash", "-lc", patched],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                return SimpleNamespace(return_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

            ok_bad, msg_bad = await verify_expected_outputs(
                _FakeEnv(exec_handler=run_real), "Save /app/output/bad_refusal.json."  # type: ignore[arg-type]
            )
            self.assertFalse(ok_bad)
            self.assertIn("MISSING_REASON_CODE", msg_bad)

            ok_good, _ = await verify_expected_outputs(
                _FakeEnv(exec_handler=run_real), "Save /app/output/good_refusal.json."  # type: ignore[arg-type]
            )
            self.assertTrue(ok_good)

            ok_app, _ = await verify_expected_outputs(
                _FakeEnv(exec_handler=run_real), "Save /app/output/good_approved.json."  # type: ignore[arg-type]
            )
            self.assertTrue(ok_app)


class TestModelsAndRateLimitExtensions(unittest.TestCase):
    def tearDown(self) -> None:
        clear_rate_limiters()

    def test_resolve_model_map(self) -> None:
        m = resolve_model_map(ENV_MODELS)
        self.assertEqual(
            m,
            {
                "v-swift": "vnptai-hackathon-2026/v-swift",
                "v-flash": "vnptai-hackathon-2026/v-flash",
                "v-pro": "vnptai-hackathon-2026/v-pro",
            },
        )
        m_fb = resolve_model_map("", "openai/vnptai-hackathon-2026/v-flash")
        self.assertEqual(m_fb, {"v-flash": "vnptai-hackathon-2026/v-flash"})
        self.assertEqual(resolve_model_map(None, None), {})

    def test_safe_rate_limit_constants_and_window_sec_isolation(self) -> None:
        self.assertEqual(DEFAULT_MAX_RPM, 20)
        self.assertEqual(DEFAULT_MAX_TPM, 200_000)
        self.assertEqual(DEFAULT_WINDOW_SEC, 60.0)
        self.assertEqual(SAFE_MAX_RPM, 18)
        self.assertEqual(SAFE_MAX_TPM, 185_000)
        self.assertEqual(SAFE_WINDOW_SEC, 61.0)
        self.assertEqual(SAFE_MIN_INTERVAL_SEC, 0.4)

        l1 = get_rate_limiter("https://api.genai.vnpt.vn/llm/v1", "k1", max_rpm=16, max_tpm=185_000, window_sec=60.0)
        l2 = get_rate_limiter("https://api.genai.vnpt.vn/llm/v1", "k1", max_rpm=16, max_tpm=185_000, window_sec=61.0)
        l3 = get_rate_limiter("https://api.genai.vnpt.vn/llm/v1", "k1", max_rpm=16, max_tpm=185_000, window_sec=61.0)
        l4 = get_rate_limiter("https://api.genai.vnpt.vn/llm/v1", "k1", max_rpm=16, max_tpm=185_000, window_sec=61.0, min_interval_sec=1.2)
        self.assertIsNot(l1, l2)
        self.assertIs(l2, l3)
        self.assertIsNot(l3, l4)
        self.assertEqual(l2.window_sec, 61.0)
        self.assertEqual(l4.min_interval_sec, 1.2)


class TestGraphExtensions(unittest.IsolatedAsyncioTestCase):
    async def test_pre_finish_check_rejects_max_2_times_and_escalates(self) -> None:
        responses = [
            _make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls"),
            _make_response(tool_calls=[_make_finish_tc("f2")], finish_reason="tool_calls"),
            _make_response(tool_calls=[_make_finish_tc("f3")], finish_reason="tool_calls"),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        check_calls = 0

        async def pre_check() -> tuple[bool, str]:
            nonlocal check_calls
            check_calls += 1
            return False, f"Missing /app/output/answer.json (attempt {check_calls})"

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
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
                pre_finish_check=pre_check,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="medium",
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(check_calls, 2)
        self.assertEqual(create_mock.call_count, 3)
        # After first rejection, active model must escalate to v-pro medium.
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[1].kwargs["reasoning_effort"], "medium")

    async def test_consecutive_tool_errors_escalate_to_v_pro_medium(self) -> None:
        responses = [
            _make_response(tool_calls=[_make_tc("c1", "run_shell", {"command": "bad1"})]),
            _make_response(tool_calls=[_make_tc("c2", "run_shell", {"command": "bad2"})]),
            _make_response(tool_calls=[_make_tc("c3", "run_shell", {"command": "bad3"})]),
            _make_response(tool_calls=[_make_tc("c4", "run_shell", {"command": "ok1"})]),
            _make_response(tool_calls=[_make_tc("c5", "run_shell", {"command": "ok2"})]),
            _make_response(tool_calls=[_make_finish_tc("c6")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        def fail_first_three(name: str, args_json: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if "bad" in args_json:
                return ToolResult(text="exit code 1", is_error=True)
            return ToolResult(text="exit code 0: ok", is_error=False)

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=fail_first_three),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # <50s left so Layer-2 Critic does not mask step-back check
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="medium",
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Calls 0, 1, 2 stay on v-swift until 3 consecutive errors trigger escalation.
        for idx in (0, 1, 2):
            self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        # Calls 3, 4, 5 stay persistently on v-pro medium on non-GUI tasks (temporary=False).
        for idx in (3, 4, 5):
            self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[idx].kwargs["reasoning_effort"], "medium")

    async def test_repeated_soft_http_errors_escalate_and_persist_non_gui(self) -> None:
        responses = [
            _make_response(tool_calls=[_make_tc("s0", "run_shell", {"command": "curl -s -X POST http://shop/erp -d a=1"})]),
            _make_response(tool_calls=[_make_tc("s1", "run_shell", {"command": "curl -s http://shop/erp"})]),
            _make_response(tool_calls=[_make_tc("s2", "run_shell", {"command": "curl -s -X POST http://shop/erp -d a=2"})]),
            _make_response(tool_calls=[_make_tc("s3", "run_shell", {"command": "curl -s -X POST http://shop/erp -d a=3"})]),
            _make_response(tool_calls=[_make_tc("s4", "run_shell", {"command": "python3 /tmp/submit.py"})]),
            _make_response(tool_calls=[_make_tc("s5", "run_shell", {"command": "curl -s http://shop/erp/verify"})]),
            _make_response(tool_calls=[_make_finish_tc("s6")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        def soft_html_404(name: str, args_json: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if "-X POST" in args_json:
                return ToolResult(
                    text="exit_code: 0\nstdout:\n<!doctype html><html><head><title>Không tìm thấy</title></head></html>",
                    is_error=False,
                )
            return ToolResult(text="exit_code: 0\nstdout:\n<html><title>Tồn kho</title></html>", is_error=False)

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=soft_html_404),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=12,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        # 3 soft 404s within last 6 steps (even with a GET in between) escalate on call 4 to v-pro low
        # and stay on v-pro low for non-GUI tasks (temporary=False).
        for idx in (0, 1, 2, 3):
            self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        for idx in (4, 5, 6):
            self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[idx].kwargs["reasoning_effort"], "low")

    async def test_duplicate_call_persists_on_non_gui_and_deescalates_on_gui_x11_after_4_steps(self) -> None:
        # 1) Non-GUI (gui_mode="none"): duplicate_call escalates to v-pro (low) with temporary=True
        #    and de-escalates back to v-swift after 3 clean progress steps (no permanent v-pro trap!).
        dup_tc = _make_tc("d1", "run_shell", {"command": "curl -s http://shop/erp"})
        responses = [
            _make_response(tool_calls=[dup_tc]),  # call 0: v-swift
            _make_response(tool_calls=[dup_tc]),  # call 1: v-swift -> duplicate escalates to v-pro low
            _make_response(tool_calls=[_make_tc("d2", "run_shell", {"command": "python3 /tmp/fix1.py"})]),  # call 2: v-pro (progress 1/3)
            _make_response(tool_calls=[_make_tc("d3", "run_shell", {"command": "python3 /tmp/fix2.py"})]),  # call 3: v-pro (progress 2/3)
            _make_response(tool_calls=[_make_tc("d4", "run_shell", {"command": "python3 /tmp/fix3.py"})]),  # call 4: v-pro (progress 3/3 -> de-escalate!)
            _make_response(tool_calls=[_make_finish_tc("d5")]),  # call 5: back on v-swift!
        ]
        create_mock = AsyncMock(side_effect=responses)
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
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                gui_mode="none",
            )
            final = await graph.ainvoke(_initial_state())
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        for idx in (2, 3, 4):
            self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[idx].kwargs["reasoning_effort"], "low")
        self.assertEqual(create_mock.call_args_list[5].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertTrue(any(s.get("error_type") == "deescalate:pro_unstuck" for s in traj_data["steps"]))

        # 2) GUI X11 (gui_mode="gui_x11"): duplicate_call escalates to v-pro(low), gui_screenshot NEVER
        #    counts as progress, and requires >=4 consecutive interactive gui_act progress steps to de-escalate!
        gui_dup = _make_tc("gd1", "gui_screenshot", {"grid": True})
        gui_resps = [
            _make_response(tool_calls=[gui_dup]),  # call 0: v-swift
            _make_response(tool_calls=[gui_dup]),  # call 1: v-swift -> dup escalates to v-pro low
            _make_response(tool_calls=[_make_tc("gs_mid", "gui_screenshot", {"grid": False})]),  # call 2: v-pro (screenshot does NOT count)
            _make_response(tool_calls=[_make_tc("gd2", "gui_act", {"actions": [{"type": "click", "x": 50, "y": 50}]})]),  # call 3: v-pro (progress 1/4)
            _make_response(tool_calls=[_make_tc("gd3", "gui_act", {"actions": [{"type": "click", "x": 60, "y": 60}]})]),  # call 4: v-pro (progress 2/4)
            _make_response(tool_calls=[_make_tc("gd4", "gui_act", {"actions": [{"type": "click", "x": 70, "y": 70}]})]),  # call 5: v-pro (progress 3/4)
            _make_response(tool_calls=[_make_tc("gd5", "gui_act", {"actions": [{"type": "click", "x": 80, "y": 80}]})]),  # call 6: v-pro (progress 4/4 -> de-escalate!)
            _make_response(tool_calls=[_make_tc("gd6", "gui_screenshot", {"grid": False})]),  # call 7: back on v-swift!
            _make_response(tool_calls=[_make_finish_tc("gd7")]),  # call 8: v-swift
        ]
        cm_gui = AsyncMock(side_effect=gui_resps)
        fc_gui = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_gui)))

        def _gui_progress_exec(name: str, args_json: str) -> ToolResult:
            _ = args_json
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if name == "gui_act":
                res = ToolResult(text="screen_changed=True", screen_changed=True)
                res.state_changing = True  # type: ignore[attr-defined]
                return res
            return ToolResult(text="shot ok")

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph_gui = build_agent_graph(
                client=fc_gui,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=_gui_progress_exec),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=15,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                gui_mode="gui_x11",
            )
            final_gui = await graph_gui.ainvoke(_initial_state())
            traj_gui = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final_gui["stop_reason"], "finish_tool")
        for idx in (2, 3, 4, 5, 6):
            self.assertEqual(cm_gui.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(cm_gui.call_args_list[idx].kwargs["reasoning_effort"], "low")
        self.assertEqual(cm_gui.call_args_list[7].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertTrue(any(s.get("error_type") == "deescalate:gui_unstuck" for s in traj_gui["steps"]))

    async def test_gui_desktop_routes_proactively_to_pro_low_from_step_0_no_churn(self) -> None:
        responses = [
            _make_response(tool_calls=[_make_tc("g0", "gui_act", {"actions": [{"type": "click", "x": 100, "y": 100}]})]),
            _make_response(tool_calls=[_make_tc("g1", "gui_act", {"actions": [{"type": "click", "x": 200, "y": 200}]})]),
            _make_response(tool_calls=[_make_tc("g2", "gui_screenshot", {"grid": False})]),
            _make_response(tool_calls=[_make_finish_tc("g3")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        def gui_exec(name: str, args_json: str) -> ToolResult:
            _ = args_json
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if name == "gui_screenshot":
                return ToolResult(text="shot ok")
            res = ToolResult(text="screen_changed=True, pixel_diff_ratio=0.1200", screen_changed=True)
            res.state_changing = True  # type: ignore[attr-defined]
            return res

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=gui_exec),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                gui_mode="gui_desktop",
            )
            final = await graph.ainvoke(_initial_state())
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Every single turn on gui_desktop runs on v-pro(low) from step 0 with zero de-escalation churn!
        for idx in range(4):
            self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[idx].kwargs["reasoning_effort"], "low")
        self.assertFalse(any(str(s.get("error_type") or "").startswith("deescalate:") for s in traj_data["steps"]))

    async def test_gui_abab_loop_escalates_pro_low_never_medium_and_respects_hysteresis(self) -> None:
        click_a = _make_tc("ga1", "gui_act", {"actions": [{"type": "click", "x": 100, "y": 100}]})
        click_b = _make_tc("gb1", "gui_act", {"actions": [{"type": "click", "x": 400, "y": 400}]})
        click_fix1 = _make_tc("gf1", "gui_act", {"actions": [{"type": "click", "x": 600, "y": 250}]})
        click_fix2 = _make_tc("gf2", "gui_act", {"actions": [{"type": "click", "x": 610, "y": 250}]})
        click_fix3 = _make_tc("gf3", "gui_act", {"actions": [{"type": "click", "x": 620, "y": 250}]})
        click_fix4 = _make_tc("gf4", "gui_act", {"actions": [{"type": "click", "x": 630, "y": 250}]})
        responses = [
            _make_response(tool_calls=[click_a]),  # call 0: v-swift
            _make_response(tool_calls=[click_b]),  # call 1: v-swift
            _make_response(tool_calls=[click_a]),  # call 2: v-swift -> dup/loop escalates to v-pro low
            _make_response(tool_calls=[click_b]),  # call 3: v-pro low -> unchanged must NOT escalate to medium!
            _make_response(tool_calls=[click_fix1]),  # call 4: v-pro low (progress 1/4)
            _make_response(tool_calls=[click_fix2]),  # call 5: v-pro low (progress 2/4)
            _make_response(tool_calls=[click_fix3]),  # call 6: v-pro low (progress 3/4)
            _make_response(tool_calls=[click_fix4]),  # call 7: v-pro low (progress 4/4 -> returns to v-swift)
            _make_response(tool_calls=[_make_tc("gs", "gui_screenshot", {"grid": False})]),  # call 8: v-swift
            _make_response(tool_calls=[_make_finish_tc("gfin")]),  # call 9: v-swift
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        def gui_abab_exec(name: str, args_json: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if name == "gui_screenshot":
                return ToolResult(text="shot ok")
            if "60" in args_json or "61" in args_json or "62" in args_json or "63" in args_json:
                res = ToolResult(text="screen_changed=True, pixel_diff_ratio=0.2500", screen_changed=True)
                res.state_changing = True  # type: ignore[attr-defined]
                return res
            return ToolResult(text="screen_changed=False, pixel_diff_ratio=0.0000", screen_changed=False)

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=gui_abab_exec),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=14,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                gui_mode="gui_x11",
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Never escalated to medium on GUI stuck steps!
        self.assertFalse(any(c.kwargs.get("reasoning_effort") == "medium" for c in create_mock.call_args_list))
        # Stayed on v-pro(low) through 4 consecutive interactive progress steps, then returned to v-swift!
        self.assertEqual(create_mock.call_args_list[7].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[8].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(create_mock.call_args_list[9].kwargs["model"], "vnptai-hackathon-2026/v-swift")

    async def test_time_budget_urgency_nudges_at_180_90_and_45s(self) -> None:
        for rem_sec, expected_phrase in ((170, "remaining"), (80, "Stop exploring"), (35, "URGENT")):
            with self.subTest(rem_sec=rem_sec):
                r1 = _make_response(tool_calls=[_make_tc("t1", "run_shell", {"command": "echo hi"})])
                r2 = _make_response(tool_calls=[_make_finish_tc("t2")])
                cm = AsyncMock(side_effect=[r1, r2])
                fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))
                with tempfile.TemporaryDirectory() as tmp:
                    traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
                    g = build_agent_graph(
                        client=fc,  # type: ignore[arg-type]
                        executor=_FakeExecutor(),  # type: ignore[arg-type]
                        trajectory=traj,
                        full_model_id="vnptai-hackathon-2026/v-swift",
                        short_name="v-swift",
                        reasoning="off",
                        max_tokens=8192,
                        tool_choice="auto",
                        max_steps=10,
                        time_budget_sec=540,
                        started_at=time.monotonic() - (540 - rem_sec),
                        request_timeout_sec=30,
                        backoff_base_sec=0.0,
                    )
                    final = await g.ainvoke(_initial_state())
                self.assertEqual(final["stop_reason"], "finish_tool")
                tool_msg = next(m for m in cm.call_args_list[1].kwargs["messages"] if m.get("role") == "tool")
                self.assertIn("System notice:", tool_msg["content"])
                self.assertIn(expected_phrase, tool_msg["content"])

    async def test_long_context_model_switch(self) -> None:
        responses = [
            _make_response(
                tool_calls=[_make_tc("c1", "run_shell", {"command": "echo big"})],
                prompt_tokens=56_000,  # > 80% of 64,000
                completion_tokens=40,
            ),
            _make_response(
                tool_calls=[_make_finish_tc("c2")],
                prompt_tokens=12_000,
                completion_tokens=20,
            ),
        ]
        create_mock = AsyncMock(side_effect=responses)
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
                max_tokens=None,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                long_context_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
            )
            final = await graph.ainvoke(
                _initial_state(
                    model_id="vnptai-hackathon-2026/v-pro",
                    short_name="v-pro",
                )
            )

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-flash")

    async def test_escalate_after_steps_switches_to_v_pro_low(self) -> None:
        responses = [
            _make_response(tool_calls=[_make_tc("c1", "run_shell", {"command": "echo 1"})]),
            _make_response(tool_calls=[_make_tc("c2", "run_shell", {"command": "echo 2"})]),
            _make_response(tool_calls=[_make_finish_tc("c3")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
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
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="medium",
                escalate_after_steps=2,
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        # Step 2 reaches escalate_after_steps=2 -> escalate to v-pro reasoning=low.
        self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[2].kwargs["reasoning_effort"], "low")
        self.assertGreaterEqual(create_mock.call_args_list[2].kwargs["max_tokens"], 8192)

    async def test_escalate_after_sec_switches_to_v_pro_low(self) -> None:
        responses = [
            _make_response(tool_calls=[_make_tc("c1", "run_shell", {"command": "echo 1"})]),
            _make_response(tool_calls=[_make_finish_tc("c2")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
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
                started_at=time.monotonic() - 170.0,  # already past 160s threshold
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="medium",
                escalate_after_sec=160.0,
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Step 0 should already escalate because elapsed >= 160s.
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[0].kwargs["reasoning_effort"], "low")

    def test_compact_messages_preserves_group_zero_before_dropping_group_one(self) -> None:
        msgs: list[dict] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        labels = ["GROUP0_POLICY_PDF", "GROUP1_OLD_DUMP", "GROUP2_OLD_DUMP", "GROUP3_MID", "GROUP4_RECENT", "GROUP5_LAST"]
        for i, label in enumerate(labels):
            tc_id = f"c{i}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": tc_id, "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}
                    ],
                }
            )
            # Keep recent groups large enough so Pass 1 alone stays over target_chars and Pass 2 fires.
            size = 9000 if i >= 4 else 3500
            payload = f"{label}:" + ("X" * size)
            msgs.append({"role": "tool", "tool_call_id": tc_id, "content": payload})

        compacted, did_compact = compact_messages(
            msgs,
            context_limit=64_000,
            last_prompt_tokens=40_000,
            soft_token_limit=26_000,
            force=True,
        )
        self.assertTrue(did_compact)
        dumped = json.dumps(compacted)
        # Group 0 (policy PDF / initial recon) stays pinned while Group 1 (oldest non-pinned) is dropped first.
        self.assertIn("GROUP0_POLICY_PDF", dumped)
        self.assertNotIn("GROUP1_OLD_DUMP", dumped)
        self.assertIn("GROUP5_LAST", dumped)

    def test_v20_prompt_rules_present(self) -> None:
        self.assertIn("[Environment]", SYSTEM_PROMPT)
        self.assertIn("ocr_files", SYSTEM_PROMPT)
        self.assertIn("☑", SYSTEM_PROMPT)
        self.assertIn("HANDWRITTEN", SYSTEM_PROMPT)
        self.assertIn("SL", SYSTEM_PROMPT)
        self.assertIn("curl -L", SYSTEM_PROMPT)
        self.assertIn("inspect_pdf(paths=[...])", SYSTEM_PROMPT)
        self.assertIn(".xlsx", SYSTEM_PROMPT)
        self.assertIn(".docx", SYSTEM_PROMPT)
        self.assertIn("/tmp/facts.md", SYSTEM_PROMPT)
        self.assertIn("openpyxl", SYSTEM_PROMPT)
        self.assertIn("Bằng chữ", SYSTEM_PROMPT)
        self.assertIn("outbox/DB/list page", SYSTEM_PROMPT)
        self.assertIn("lich_ban_dot_xuat_", SYSTEM_PROMPT)
        self.assertIn("NEVER send a 2nd/duplicate/correction email", SYSTEM_PROMPT)
        self.assertIn("/tmp/ocr_batch_*.json", SYSTEM_PROMPT)
        self.assertIn("/admin", SYSTEM_PROMPT)
        self.assertIn("/reset", SYSTEM_PROMPT)
        self.assertIn("/delete", SYSTEM_PROMPT)
        self.assertIn("separate container", GUI_SYSTEM_ADDENDUM.lower())
        self.assertIn("gui.local", GUI_SYSTEM_ADDENDUM.lower())
        self.assertIn("screen_changed", GUI_SYSTEM_ADDENDUM)
        self.assertIn("pixel_diff_ratio", GUI_SYSTEM_ADDENDUM)
        self.assertIn("clear_field", GUI_SYSTEM_ADDENDUM)
        self.assertIn("ALWAYS batch 2–5 deterministic actions", GUI_SYSTEM_ADDENDUM)
        self.assertIn("triple_click", GUI_SYSTEM_ADDENDUM)
        self.assertIn("POSITIVE `dy` scrolls DOWN", GUI_SYSTEM_ADDENDUM)
        self.assertIn("xdotool", GUI_SYSTEM_ADDENDUM)
        self.assertIn("pagedown", GUI_SYSTEM_ADDENDUM)
        self.assertIn("grid=false", GUI_SYSTEM_ADDENDUM)

    async def test_image_loop_guard_distinct_app_vs_repeated_and_tmp_crops(self) -> None:
        # 1) 5 distinct /app/files/hoa_don/*.png images -> MUST NOT trigger any loop notice.
        responses_distinct = [
            _make_response(
                tool_calls=[_make_tc(f"v{i}", "view_image", {"path": f"/app/files/hoa_don/hd_{i}.png"})]
            )
            for i in range(5)
        ] + [_make_response(tool_calls=[_make_finish_tc("fin1")])]
        cm1 = AsyncMock(side_effect=responses_distinct)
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
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final1 = await g1.ainvoke(_initial_state())
        self.assertEqual(final1["stop_reason"], "finish_tool")
        all_msgs_1 = json.dumps(cm1.call_args_list[-1].kwargs["messages"])
        self.assertNotIn("already viewed this same image", all_msgs_1)
        self.assertNotIn("distinct /tmp/ images", all_msgs_1)

        # 2) Same path viewed 3 times (distinct crops) -> MUST trigger same-image warning.
        responses_same = [
            _make_response(
                tool_calls=[
                    _make_tc(
                        f"s{i}",
                        "view_image",
                        {"path": "/app/files/inv.png", "crop": [i * 10, 0, 200 + i * 10, 200]},
                    )
                ]
            )
            for i in range(3)
        ] + [_make_response(tool_calls=[_make_finish_tc("fin2")])]
        cm2 = AsyncMock(side_effect=responses_same)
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
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            await g2.ainvoke(_initial_state())
        all_msgs_2 = json.dumps(cm2.call_args_list[-1].kwargs["messages"])
        self.assertIn("already viewed this same image 3+ times", all_msgs_2)

        # 3) 4 distinct /tmp/ images -> MUST NOT warn yet; 7 distinct /tmp/ images -> suggest inspect_pdf/montage.
        responses_tmp_4 = [
            _make_response(tool_calls=[_make_tc(f"t{i}", "view_image", {"path": f"/tmp/crop_{i}.png"})])
            for i in range(4)
        ] + [_make_response(tool_calls=[_make_finish_tc("fin3a")])]
        cm3a = AsyncMock(side_effect=responses_tmp_4)
        fc3a = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm3a)))
        with tempfile.TemporaryDirectory() as tmp:
            traj3a = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g3a = build_agent_graph(
                client=fc3a,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj3a,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            await g3a.ainvoke(_initial_state())
        self.assertNotIn("distinct /tmp/ images", json.dumps(cm3a.call_args_list[-1].kwargs["messages"]))

        responses_tmp_7 = [
            _make_response(tool_calls=[_make_tc(f"t{i}", "view_image", {"path": f"/tmp/page_{i}.png"})])
            for i in range(7)
        ] + [_make_response(tool_calls=[_make_finish_tc("fin3b")])]
        cm3 = AsyncMock(side_effect=responses_tmp_7)
        fc3 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm3)))
        with tempfile.TemporaryDirectory() as tmp:
            traj3 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g3 = build_agent_graph(
                client=fc3,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj3,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=12,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            await g3.ainvoke(_initial_state())
        all_msgs_3 = json.dumps(cm3.call_args_list[-1].kwargs["messages"])
        self.assertIn("inspect_pdf", all_msgs_3)
        self.assertIn("/tmp/facts.md", all_msgs_3)
        self.assertNotIn("Stop cropping/re-viewing images", all_msgs_3)

    async def test_policy_service_error_500_502_transient_vs_400_auth_error(self) -> None:
        def _http_err(cls, status: int, msg: str, code: str = "policy_service_error"):
            req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
            resp = httpx.Response(status, request=req)
            return cls(msg, response=resp, body={"error": {"message": msg, "code": code}})

        # HTTP 500 & 502 policy_service_error must retry transiently and succeed (NOT auth_error).
        for status in (500, 502):
            with self.subTest(status=status):
                err = _http_err(InternalServerError, status, "Upstream policy_service_error outage")
                ok = _make_response(tool_calls=[_make_finish_tc(f"fin_{status}")])
                cm = AsyncMock(side_effect=[err, ok])
                fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))
                with tempfile.TemporaryDirectory() as tmp:
                    traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
                    g = build_agent_graph(
                        client=fc,  # type: ignore[arg-type]
                        executor=_FakeExecutor(),  # type: ignore[arg-type]
                        trajectory=traj,
                        full_model_id="vnptai-hackathon-2026/v-swift",
                        short_name="v-swift",
                        reasoning="off",
                        max_tokens=8192,
                        tool_choice="auto",
                        max_steps=10,
                        time_budget_sec=300,
                        started_at=time.monotonic(),
                        request_timeout_sec=30,
                        backoff_base_sec=0.0,
                    )
                    final = await g.ainvoke(_initial_state())
                self.assertEqual(final["stop_reason"], "finish_tool")
                self.assertEqual(cm.call_count, 2)

        # HTTP 400 policy_service_error must still stop cleanly as auth_error (1 call, no retry).
        err_400 = _http_err(BadRequestError, 400, "policy_service_error: invalid key")
        ok_unused = _make_response(tool_calls=[_make_finish_tc("fin_400")])
        cm_400 = AsyncMock(side_effect=[err_400, ok_unused])
        fc_400 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_400)))
        with tempfile.TemporaryDirectory() as tmp:
            traj_400 = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_400 = build_agent_graph(
                client=fc_400,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj_400,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_400 = await g_400.ainvoke(_initial_state())
        self.assertEqual(final_400["stop_reason"], "auth_error")
        self.assertEqual(cm_400.call_count, 1)


class TestVnptAgentContract(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        clear_rate_limiters()

    def test_metadata_and_defaults(self) -> None:
        self.assertTrue(issubclass(VnptAgent, BaselineAgent))
        self.assertEqual(VnptAgent.name(), "vnpt-agent")
        self.assertIsNotNone(VnptAgent.MODEL_CONNECTION)
        self.assertTrue(VnptAgent.capabilities.base_url)

        with tempfile.TemporaryDirectory() as tmp:
            agent = VnptAgent(logs_dir=Path(tmp))
            self.assertEqual(agent.version(), "5.0.0")
            self.assertEqual(agent._max_tokens, 8192)
            self.assertEqual(agent._max_rpm, SAFE_MAX_RPM)
            self.assertEqual(agent._max_tpm, SAFE_MAX_TPM)
            self.assertTrue(agent._allow_fallback)
            self.assertEqual(agent._soft_prompt_token_limit, 28_000)
            self.assertIsNone(agent._escalate_after_steps)
            self.assertIsNone(agent._escalate_after_sec)
            self.assertEqual(agent._time_budget_sec, 560)
            self.assertEqual(agent._request_timeout_sec, 100)

    async def test_run_wires_gui_addendum_dynamic_models_and_lean_secret_free_trajectory(self) -> None:
        secret = "sk-SUPER-SECRET-NEVER-LOG-987654"
        finish_resp = _make_response(tool_calls=[_make_finish_tc("f1")], response_id="resp-gui-1")
        create_mock = AsyncMock(return_value=finish_resp)
        fake_client = MagicMock()
        fake_client.chat.completions.create = create_mock
        fake_client.close = AsyncMock()

        env = _FakeEnv(
            stdout=json.dumps(
                {
                    "gui_mode": "gui_desktop",
                    "has_session_cookie": False,
                    "has_gui_token": True,
                    "app_tree": "/app/input/invoice.png (5000B)",
                    "available_tools": ["python3", "curl"],
                }
            )
        )
        ctx = SimpleNamespace(n_input_tokens=0, n_output_tokens=0, metadata={})

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            agent = VnptAgent(logs_dir=logs_dir)
            fake_conn = SimpleNamespace(
                resolved_base_url="https://api.genai.vnpt.vn/llm/v1",
                api_key=secret,
                model_id="openai/vnptai-hackathon-2026/v-swift",
            )
            with (
                patch.dict(os.environ, {"VNPTAI_MODELS": ENV_MODELS}, clear=False),
                patch.object(VnptAgent, "model_connection", new_callable=PropertyMock, return_value=fake_conn),
                patch("harness.agent.AsyncOpenAI", return_value=fake_client),
            ):
                await agent.run("Do the GUI task.", env, ctx)  # type: ignore[arg-type]

            call_kwargs = create_mock.call_args_list[0].kwargs
            # v5.0.0: gui_desktop routes proactively to v-pro(low, max_tokens>=12288) from step 0!
            self.assertEqual(call_kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(call_kwargs["reasoning_effort"], "low")
            self.assertGreaterEqual(call_kwargs["max_tokens"], 12288)
            # 9 tools (7 core incl. inspect_pdf + 2 GUI)
            tool_names = {t["function"]["name"] for t in call_kwargs["tools"]}
            self.assertIn("gui_screenshot", tool_names)
            self.assertIn("gui_act", tool_names)
            self.assertIn("inspect_pdf", tool_names)
            # System prompt includes GUI_SYSTEM_ADDENDUM
            sys_msg = call_kwargs["messages"][0]["content"]
            self.assertIn(GUI_SYSTEM_ADDENDUM.strip()[:30], sys_msg)
            # User prompt includes probe summary
            user_msg = call_kwargs["messages"][1]["content"]
            self.assertIn("gui_desktop", user_msg)
            self.assertIn("Do the GUI task.", user_msg)

            # trajectory.json checks: valid, lean, metadata present, zero secret leak
            traj_raw = (logs_dir / "trajectory.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, traj_raw)
            traj = json.loads(traj_raw)
            self.assertEqual(traj["metadata"]["gui_mode"], "gui_desktop")
            self.assertEqual(traj["metadata"]["min_interval_sec"], SAFE_MIN_INTERVAL_SEC)
            self.assertIn("escalation_model", traj["metadata"])
            self.assertIn("long_context_model", traj["metadata"])
            self.assertEqual(traj["steps"][0]["response_id"], "resp-gui-1")

    async def test_run_non_gui_and_override_model(self) -> None:
        finish_resp = _make_response(tool_calls=[_make_finish_tc("f1")], response_id="resp-cli-1")
        create_mock = AsyncMock(return_value=finish_resp)
        fake_client = MagicMock()
        fake_client.chat.completions.create = create_mock
        fake_client.close = AsyncMock()

        env = _FakeEnv(
            stdout=json.dumps(
                {
                    "gui_mode": "none",
                    "has_session_cookie": False,
                    "has_gui_token": False,
                    "app_tree": "/app/data.csv (100B)",
                    "available_tools": ["python3"],
                }
            )
        )
        ctx = SimpleNamespace(n_input_tokens=0, n_output_tokens=0, metadata={})

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            agent = VnptAgent(logs_dir=logs_dir, model="v-swift", reasoning="off")
            fake_conn = SimpleNamespace(
                resolved_base_url="https://api.genai.vnpt.vn/llm/v1",
                api_key="sk-test-override",
                model_id="openai/vnptai-hackathon-2026/v-swift",
            )
            with (
                patch.dict(os.environ, {"VNPTAI_MODELS": ENV_MODELS}, clear=False),
                patch.object(VnptAgent, "model_connection", new_callable=PropertyMock, return_value=fake_conn),
                patch("harness.agent.AsyncOpenAI", return_value=fake_client),
            ):
                await agent.run("Analyze CSV.", env, ctx)  # type: ignore[arg-type]

            call_kwargs = create_mock.call_args_list[0].kwargs
            self.assertEqual(call_kwargs["model"], "vnptai-hackathon-2026/v-swift")
            self.assertNotIn("reasoning_effort", call_kwargs)
            self.assertEqual(len(call_kwargs["tools"]), len(TOOL_SCHEMAS))
            sys_msg = call_kwargs["messages"][0]["content"]
            self.assertNotIn("gui_screenshot", sys_msg)

    async def test_vnpt_agent_never_falls_back_to_v_flash_on_transient_errors(self) -> None:
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err_500 = InternalServerError(
            "Transient 500",
            response=httpx.Response(500, request=req),
            body={"error": {"message": "Transient 500"}},
        )
        finish_resp = _make_response(tool_calls=[_make_finish_tc("f1")], response_id="resp-fb-1")
        create_mock = AsyncMock(side_effect=[err_500, err_500, err_500, finish_resp])
        fake_client = MagicMock()
        fake_client.chat.completions.create = create_mock
        fake_client.close = AsyncMock()

        env = _FakeEnv(
            stdout=json.dumps(
                {
                    "gui_mode": "none",
                    "has_session_cookie": False,
                    "has_gui_token": False,
                    "app_tree": "",
                    "available_tools": ["python3"],
                }
            )
        )
        ctx = SimpleNamespace(n_input_tokens=0, n_output_tokens=0, metadata={})

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            agent = VnptAgent(logs_dir=logs_dir)
            fake_conn = SimpleNamespace(
                resolved_base_url="https://api.genai.vnpt.vn/llm/v1",
                api_key="sk-test-no-flash",
                model_id="openai/vnptai-hackathon-2026/v-swift",
            )
            with (
                patch.dict(os.environ, {"VNPTAI_MODELS": ENV_MODELS}, clear=False),
                patch.object(VnptAgent, "model_connection", new_callable=PropertyMock, return_value=fake_conn),
                patch("harness.agent.AsyncOpenAI", return_value=fake_client),
                patch("harness.graph.asyncio.sleep", new_callable=AsyncMock),
            ):
                await agent.run("Do CLI task.", env, ctx)  # type: ignore[arg-type]

            models_used = [c.kwargs["model"] for c in create_mock.call_args_list]
            self.assertEqual(models_used[-1], "vnptai-hackathon-2026/v-pro")
            self.assertFalse(any("v-flash" in m for m in models_used))

    async def test_run_without_v_pro_defaults_to_first_model_off(self) -> None:
        finish_resp = _make_response(tool_calls=[_make_finish_tc("f1")], response_id="resp-nopro-1")
        create_mock = AsyncMock(return_value=finish_resp)
        fake_client = MagicMock()
        fake_client.chat.completions.create = create_mock
        fake_client.close = AsyncMock()

        env = _FakeEnv(stdout=json.dumps({"gui_mode": "none", "has_session_cookie": False, "has_gui_token": False, "app_tree": "", "available_tools": []}))
        ctx = SimpleNamespace(n_input_tokens=0, n_output_tokens=0, metadata={})

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            agent = VnptAgent(logs_dir=logs_dir)
            fake_conn = SimpleNamespace(
                resolved_base_url="https://api.genai.vnpt.vn/llm/v1",
                api_key="sk-test-nopro",
                model_id="openai/vnptai-hackathon-2026/v-swift",
            )
            with (
                patch.dict(os.environ, {"VNPTAI_MODELS": "vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-flash"}, clear=False),
                patch.object(VnptAgent, "model_connection", new_callable=PropertyMock, return_value=fake_conn),
                patch("harness.agent.AsyncOpenAI", return_value=fake_client),
            ):
                await agent.run("Do CLI task.", env, ctx)  # type: ignore[arg-type]

            call_kwargs = create_mock.call_args_list[0].kwargs
            self.assertEqual(call_kwargs["model"], "vnptai-hackathon-2026/v-swift")
            self.assertNotIn("reasoning_effort", call_kwargs)


class TestPhase2BRoleRoutingCriticAndHygiene(unittest.IsolatedAsyncioTestCase):
    """Comprehensive v5.0.0 tests for Role-Routed ReAct, Per-Model Governor, Critic & Mutation Gate."""

    def tearDown(self) -> None:
        clear_rate_limiters()

    async def test_role_routing_bulk_ingest_and_swift_offload_to_flash_required(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        now = [1000.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=190_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        # Step 0: v-swift routine shell call returns a huge >6,000-char raw HTML dump
        # Step 1: bulk_ingest routes to v-flash with tool_choice="required"
        # Step 2: v-swift TPM saturated -> cli_routine offloads to v-flash with tool_choice="required"
        responses = [
            _make_response(tool_calls=[_make_tc("r0", "run_shell", {"command": "cat /tmp/dump.html"})]),
            _make_response(tool_calls=[_make_tc("r1", "run_shell", {"command": "echo parse"})]),
            _make_response(tool_calls=[_make_finish_tc("r2")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        def exec_fn(name: str, args_json: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if "dump.html" in args_json:
                return ToolResult(text="<html>" + ("X" * 7000) + "</html>")
            # Saturate v-swift TPM after step 1 so step 2 offloads to v-flash
            limiter._records[999] = [now[0], 61_500, "swift", True]
            return ToolResult(text="parsed ok")

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_fn),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=limiter,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Call 0: cli_routine -> v-swift
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        # Call 1: >6,000-char read-only ingest -> bulk_ingest -> v-flash with tool_choice="required"
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-flash")
        self.assertEqual(create_mock.call_args_list[1].kwargs["tool_choice"], "required")
        # Call 2: v-swift tight TPM -> cli_routine offloads to v-flash with tool_choice="required"
        self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-flash")
        self.assertEqual(create_mock.call_args_list[2].kwargs["tool_choice"], "required")

    async def test_role_routing_pre_mutation_check_routes_proactively_to_pro_low(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        responses = [
            _make_response(tool_calls=[_make_tc("p0", "read_file", {"path": "/app/files/quy_che.txt"})]),
            _make_response(tool_calls=[_make_tc("p1", "write_file", {"path": "/tmp/solve.py", "content": "print(1)"})]),
            _make_response(tool_calls=[_make_tc("p2", "run_shell", {"command": "python3 /tmp/solve.py"})]),
            _make_response(tool_calls=[_make_finish_tc("p3")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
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
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Writing /tmp/solve.py triggers pre_mutation_check -> next turn routes proactively to v-pro(low)!
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[2].kwargs["reasoning_effort"], "low")

    async def test_no_429_context_compaction_and_isolated_tier_cooldown(self) -> None:
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err_429 = RateLimitError(
            "429 TPM exceeded",
            response=httpx.Response(429, request=req),
            body={"error": {"message": "429 TPM exceeded", "code": "IDG_00000429"}},
        )
        ok_fin = _make_response(tool_calls=[_make_finish_tc("f1")])
        create_mock = AsyncMock(side_effect=[err_429, ok_fin])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        # Build a large history (> 6,000 tokens) to verify 429 NEVER triggers compact_messages(force=True)
        init_state = _initial_state()
        init_state["last_prompt_tokens"] = 12_000
        big_payload = "POLICY_CLAUSE_MUST_STAY_INTACT " + ("A" * 18_000)
        init_state["messages"].extend(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "t0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"/app/a.txt"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "t0", "content": big_payload},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            with patch("harness.graph.compact_messages", wraps=__import__("harness.trajectory", fromlist=["compact_messages"]).compact_messages) as compact_spy:
                graph = build_agent_graph(
                    client=fake_client,  # type: ignore[arg-type]
                    executor=_FakeExecutor(),  # type: ignore[arg-type]
                    trajectory=traj,
                    full_model_id="vnptai-hackathon-2026/v-swift",
                    short_name="v-swift",
                    reasoning="off",
                    max_tokens=8192,
                    tool_choice="auto",
                    max_steps=5,
                    time_budget_sec=300,
                    started_at=time.monotonic() - 260,
                    fallback_models=[],
                    request_timeout_sec=30,
                    backoff_base_sec=0.0,
                )
                final = await graph.ainvoke(init_state)

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Verify compact_messages was NEVER called with force=True during 429 handling!
        self.assertFalse(any(call.kwargs.get("force") is True for call in compact_spy.call_args_list))
        self.assertIn("POLICY_CLAUSE_MUST_STAY_INTACT", json.dumps(create_mock.call_args_list[1].kwargs["messages"]))

    async def test_gui_x11_pins_to_pro_low_after_second_escalation(self) -> None:
        # 1st escalation -> 4 interactive progress steps -> de-escalates to v-swift
        # 2nd escalation -> stays PINNED on v-pro(low) even after 5+ interactive progress steps!
        def _mk_click(cid: str, x: int) -> Any:
            return _make_tc(cid, "gui_act", {"actions": [{"type": "click", "x": x, "y": 100}]})

        responses = [
            _make_response(tool_calls=[_mk_click("c0", 10)]),  # v-swift (unchanged 1)
            _make_response(tool_calls=[_mk_click("c1", 20)]),  # v-swift (unchanged 2 -> 1st escalation!)
            _make_response(tool_calls=[_mk_click("c2", 500)]),  # v-pro (progress 1)
            _make_response(tool_calls=[_mk_click("c3", 510)]),  # v-pro (progress 2)
            _make_response(tool_calls=[_mk_click("c4", 520)]),  # v-pro (progress 3)
            _make_response(tool_calls=[_mk_click("c5", 530)]),  # v-pro (progress 4 -> de-escalate!)
            _make_response(tool_calls=[_mk_click("c6", 30)]),  # v-swift (unchanged 1)
            _make_response(tool_calls=[_mk_click("c7", 40)]),  # v-swift (unchanged 2 -> 2nd escalation -> PINNED!)
            _make_response(tool_calls=[_mk_click("c8", 540)]),  # v-pro (progress 1)
            _make_response(tool_calls=[_mk_click("c9", 550)]),  # v-pro (progress 2)
            _make_response(tool_calls=[_mk_click("c10", 560)]),  # v-pro (progress 3)
            _make_response(tool_calls=[_mk_click("c11", 570)]),  # v-pro (progress 4)
            _make_response(tool_calls=[_mk_click("c12", 580)]),  # STILL v-pro (pinned!)
            _make_response(tool_calls=[_make_tc("gs_end", "gui_screenshot", {"grid": False})]),  # clear unverified_mutation
            _make_response(tool_calls=[_make_finish_tc("fin")]),  # STILL v-pro (pinned!)
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        def exec_fn(name: str, args_json: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if "5" in args_json:
                res = ToolResult(text="screen_changed=True", screen_changed=True)
                res.state_changing = True  # type: ignore[attr-defined]
                return res
            res = ToolResult(text="screen_changed=False", screen_changed=False)
            res.state_changing = True  # type: ignore[attr-defined]
            return res

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_fn),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=20,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                gui_mode="gui_x11",
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Returned to v-swift at call 6 after 1st escalation's 4 progress steps
        self.assertEqual(create_mock.call_args_list[6].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        # After 2nd escalation (call 8..14), stayed PINNED on v-pro(low)
        for idx in range(8, 15):
            self.assertEqual(create_mock.call_args_list[idx].kwargs["model"], "vnptai-hackathon-2026/v-pro")
            self.assertEqual(create_mock.call_args_list[idx].kwargs["reasoning_effort"], "low")

    async def test_layer1_bounces_with_zero_critic_tokens_and_layer2_critic_never_fails_over_to_swift(self) -> None:
        # 1) Layer-1 fails on 1st finish -> bounces immediately WITHOUT calling Critic (0 Critic tokens!)
        # 2) Worker fixes, calls finish -> Layer-1 passes -> Layer-2 Critic runs (2 msgs, v-pro low, no tools),
        #    returns FAIL -> worker patches (on v-pro low, vision re-crops capped at 4) -> Critic PASS!
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err_429 = RateLimitError(
            "429 on pro",
            response=httpx.Response(429, request=req),
            body={"error": {"message": "429 on pro"}},
        )
        check_count = 0

        async def layer1_check() -> tuple[bool, str]:
            nonlocal check_count
            check_count += 1
            if check_count == 1:
                return False, "MISSING: /app/output/answer.json"
            return True, "All expected outputs verified: /app/output/answer.json (100B)."

        responses = [
            _make_response(tool_calls=[_make_finish_tc("f1")], response_id="w-1"),  # Layer-1 fails (0 Critic calls!)
            _make_response(tool_calls=[_make_finish_tc("f2")], response_id="w-2"),  # Layer-1 passes -> Critic called
            err_429,  # Critic 1st attempt hits 429 -> MUST retry v-pro, NEVER fail over to v-swift!
            _make_response(content="VERDICT: FAIL\n1. Use entity code NV01 not filename.", finish_reason="stop", response_id="critic-fail-1"),
            _make_response(tool_calls=[_make_tc("wfix", "write_file", {"path": "/app/output/answer.json", "content": '{"code":"NV01"}'})], response_id="w-3"),
            _make_response(tool_calls=[_make_finish_tc("f3")], response_id="w-4"),
            _make_response(content="VERDICT: PASS\nVerified exact.", finish_reason="stop", response_id="critic-pass-2"),
        ]
        create_mock = AsyncMock(side_effect=responses)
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
                max_steps=12,
                time_budget_sec=300,
                started_at=time.monotonic(),
                fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift"), ("vnptai-hackathon-2026/v-pro", "v-pro")],
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                pre_finish_check=layer1_check,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_roster=build_model_roster(ENV_MODELS),
                instruction="Write /app/output/answer.json with <mã> entity code.",
            )
            final = await graph.ainvoke(_initial_state())
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_count, 7)
        # Calls 2 & 3 (Critic retry after 429) BOTH stayed strictly on v-pro (NEVER v-swift)!
        self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(create_mock.call_args_list[3].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(len(create_mock.call_args_list[3].kwargs["messages"]), 2)
        # Critic response IDs recorded in trajectory.json
        logged_ids = [s.get("response_id") for s in traj_data["steps"]]
        self.assertIn("critic-fail-1", logged_ids)
        self.assertIn("critic-pass-2", logged_ids)

    async def test_calibrated_unverified_mutation_gate_and_needs_transcribe_and_ocr_prompt_gating(self) -> None:
        # 1) read_file("/tmp/...") and `cat /app/output/...` must NOT clear ERP/DB unverified_mutation,
        #    while live query (`curl http://erp/orders`) DOES clear it, and remaining < 25s never rejects finish().
        post_tc = _make_tc("m1", "run_shell", {"command": "curl -X POST http://erp/orders -d id=1"})
        cat_tc = _make_tc("m2", "run_shell", {"command": "cat /app/output/answer.json"})
        read_tc = _make_tc("m3", "read_file", {"path": "/tmp/facts.md"})
        verify_tc = _make_tc("m4", "run_shell", {"command": "curl -s http://erp/orders"})
        cm = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[post_tc]),
                _make_response(tool_calls=[cat_tc]),
                _make_response(tool_calls=[read_tc]),
                _make_response(tool_calls=[_make_finish_tc("f1")]),  # MUST still reject!
                _make_response(tool_calls=[verify_tc]),  # live GET clears unverified_mutation
                _make_response(tool_calls=[_make_finish_tc("f2")]),  # passes!
            ]
        )
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # ~40s remaining (>25s, <50s)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final = await g.ainvoke(_initial_state())
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(cm.call_count, 6)

        # 2) remaining < 25s NEVER rejects finish() on unverified_mutation
        cm_low = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[post_tc]),
                _make_response(tool_calls=[_make_finish_tc("f_low")]),
            ]
        )
        fc_low = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_low)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_low = build_agent_graph(
                client=fc_low,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 282,  # ~18s remaining (<25s!)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_low = await g_low.ainvoke(_initial_state())
        self.assertEqual(final_low["stop_reason"], "finish_tool")
        self.assertEqual(cm_low.call_count, 2)

        # 3) Non-state-changing gui_act (scroll/wait) does NOT set unverified_mutation
        scroll_tc = _make_tc("sc1", "gui_act", {"actions": [{"type": "scroll", "x": 400, "y": 400, "dy": 5}]})

        def _non_sc_exec(name: str, args_json: str) -> ToolResult:
            _ = args_json
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            res = ToolResult(text="scrolled", screen_changed=True, needs_transcribe=True)
            res.state_changing = False  # type: ignore[attr-defined]
            return res

        cm_sc = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[scroll_tc]),
                _make_response(tool_calls=[_make_finish_tc("f_sc")]),
            ]
        )
        fc_sc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_sc)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            g_sc = build_agent_graph(
                client=fc_sc,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=_non_sc_exec),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                gui_mode="gui_x11",
            )
            final_sc = await g_sc.ainvoke(_initial_state())
            traj_sc = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
        self.assertEqual(final_sc["stop_reason"], "finish_tool")
        self.assertEqual(cm_sc.call_count, 2)
        # Also verifies needs_transcribe=True emits the image-transcribe reminder on ANY multimodal result!
        self.assertIn("Image loaded — transcribe ALL", traj_sc["steps"][0]["tool_results"][0]["output"])

        # 4) build_system_prompt dynamically omits ocr_files when include_ocr=False
        prompt_no_ocr = build_system_prompt("none", include_ocr=False)
        self.assertNotIn("ocr_files", prompt_no_ocr)
        self.assertIn("/tmp/work/kit_helpers.py", prompt_no_ocr)
        prompt_gui_ocr = build_system_prompt("gui_desktop", include_ocr=True)
        self.assertIn("ocr_files", prompt_gui_ocr)
        self.assertIn("navigate", prompt_gui_ocr)
        self.assertIn("Alt+Left", prompt_gui_ocr)
        self.assertIn("Soạn thư", prompt_gui_ocr)

    async def test_phase3a_regressions_empty_choices_429_token_limit_critic_warnings_and_pass2_tail(self) -> None:
        # 1) Empty choices in call_llm raises real InternalServerError (caught & retried, NEVER AttributeError)
        empty_resp = SimpleNamespace(id="resp-empty", choices=[], usage=None)
        ok_fin = _make_response(tool_calls=[_make_finish_tc("f_empty")], response_id="resp-ok-after-empty")
        cm_empty = AsyncMock(side_effect=[empty_resp, ok_fin])
        fc_empty = SimpleNamespace(
            base_url="https://api.genai.vnpt.vn/llm/v1",
            chat=SimpleNamespace(completions=SimpleNamespace(create=cm_empty)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_empty = build_agent_graph(
                client=fc_empty,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_empty = await g_empty.ainvoke(_initial_state())
        self.assertEqual(final_empty["stop_reason"], "finish_tool")
        self.assertEqual(cm_empty.call_count, 2)

        # 2) HTTP 429 mentioning "token limit" MUST hit the 429 branch (NOT context overflow),
        #    MUST call limiter.on_rate_limit (no slot leak), and MUST NOT compact history.
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err_429_tok = RateLimitError(
            "Rate limit reached: token limit exceeded per minute",
            response=httpx.Response(429, request=req),
            body={"error": {"message": "Rate limit reached: token limit exceeded per minute", "code": "rate_limit_exceeded"}},
        )
        now = [2000.0]
        limiter = RateLimiter(max_rpm=18, max_tpm=190_000, window_sec=61.0, min_interval_sec=0.0, clock=lambda: now[0])
        cm_429 = AsyncMock(side_effect=[err_429_tok, _make_response(tool_calls=[_make_finish_tc("f_429")])])
        fc_429 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_429)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            with patch("harness.graph.compact_messages", wraps=compact_messages) as compact_spy:
                g_429 = build_agent_graph(
                    client=fc_429,  # type: ignore[arg-type]
                    executor=_FakeExecutor(),  # type: ignore[arg-type]
                    trajectory=traj,
                    full_model_id="vnptai-hackathon-2026/v-swift",
                    short_name="v-swift",
                    reasoning="off",
                    max_tokens=8192,
                    tool_choice="auto",
                    max_steps=5,
                    time_budget_sec=300,
                    started_at=time.monotonic() - 260,
                    fallback_models=[],
                    rate_limiter=limiter,
                    request_timeout_sec=30,
                    backoff_base_sec=0.0,
                )
                # Advance fake clock past the per-tier cooldown applied by on_rate_limit during retry
                orig_on_rl = limiter.on_rate_limit
                rl_called = []

                async def _wrap_on_rl(*a, **kw):
                    cd = await orig_on_rl(*a, **kw)
                    rl_called.append(cd)
                    now[0] += float(cd or 0.0) + 1.0
                    return cd

                limiter.on_rate_limit = _wrap_on_rl  # type: ignore[method-assign]
                final_429 = await g_429.ainvoke(_initial_state())

        self.assertEqual(final_429["stop_reason"], "finish_tool")
        self.assertEqual(len(rl_called), 1)
        self.assertFalse(any(c.kwargs.get("force") is True for c in compact_spy.call_args_list))

        # 3) Layer-1 deterministic warnings are forwarded into Layer-2 Critic evidence & instruction falls back to user msg
        async def _layer1_with_warn() -> tuple[bool, str]:
            return True, "Deterministic checks passed. Warnings: SENTINEL_OUTPUT: /app/output/answer.json all null."

        cm_crit = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[_make_finish_tc("fc1")]),
                _make_response(content="VERDICT: PASS\nChecked.", finish_reason="stop", response_id="c-warn-1"),
            ]
        )
        fc_crit = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_crit)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_crit = build_agent_graph(
                client=fc_crit,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=300,
                started_at=time.monotonic(),
                pre_finish_check=_layer1_with_warn,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            init_crit = _initial_state()
            init_crit["messages"][1]["content"] = "FALLBACK_USER_INSTRUCTION_CHECK"
            final_crit = await g_crit.ainvoke(init_crit)
        self.assertEqual(final_crit["stop_reason"], "finish_tool")
        critic_user_msg = cm_crit.call_args_list[1].kwargs["messages"][1]["content"]
        self.assertIn("SENTINEL_OUTPUT", critic_user_msg)
        self.assertIn("FALLBACK_USER_INSTRUCTION_CHECK", critic_user_msg)

        # 4) compact_messages Pass 2 NEVER drops the protected latest turn `groups[-min_keep:]`
        msgs_tail: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "p0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"/app/files/quy_che.txt"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "p0", "content": "POLICY_GROUP_0 " + ("P" * 5000)},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "p1", "type": "function", "function": {"name": "run_shell", "arguments": '{"command":"echo latest"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "p1", "content": "LATEST_PROTECTED_TURN " + ("L" * 5000)},
        ]
        comp_tail, did_c = compact_messages(
            msgs_tail,
            context_limit=64_000,
            last_prompt_tokens=60_000,
            force=True,
        )
        self.assertTrue(did_c)
        dumped_tail = json.dumps(comp_tail)
        self.assertIn("LATEST_PROTECTED_TURN", dumped_tail)
        self.assertNotIn("POLICY_GROUP_0", dumped_tail)

    async def test_phase3b_live_fixes_session_cookie_probe_guard_wait_switch_rpm_and_escalated_pro(self) -> None:
        from harness.helpers_bundle import KIT_HELPERS_SOURCE
        from harness.tools import _check_dummy_probe_mutation

        # 1a) helpers_bundle auto-loads /app/.session when cookie=None (and allows opt-out via cookie="")
        ns: dict[str, Any] = {}
        exec(KIT_HELPERS_SOURCE, ns)
        with tempfile.TemporaryDirectory() as tmp:
            sess_file = Path(tmp) / ".session"
            sess_file.write_text("Cookie: sid=abc123\n", encoding="utf-8")
            orig_path_cls = ns["Path"]

            class _PatchedPath(type(Path())):
                def __new__(cls, *args, **kwargs):
                    if args and str(args[0]) == "/app/.session":
                        return orig_path_cls(sess_file)
                    return orig_path_cls(*args, **kwargs)

            ns["Path"] = _PatchedPath
            self.assertEqual(ns["_resolve_default_cookie"](None, None), "sid=abc123")
            self.assertIsNone(ns["_resolve_default_cookie"]("", None))
            self.assertEqual(ns["_resolve_default_cookie"]("sid=custom", None), "sid=custom")
            self.assertIsNone(ns["_resolve_default_cookie"](None, {"Cookie": "sid=hdr"}))

        # 1b) Dummy probe guard blocks test@test.com and note=Test POSTs, allows real emails/POSTs
        self.assertIsNotNone(_check_dummy_probe_mutation("curl -X POST http://mail.local/send -d 'to=test@test.com&subject=test'"))
        self.assertIsNotNone(_check_dummy_probe_mutation("python3 -c \"kh.http_post('http://erp/order', {'note': 'Test'})\""))
        self.assertIsNone(_check_dummy_probe_mutation("curl -X POST http://mail.local/send -d 'to=hr@company.vn&subject=Lich'"))
        self.assertIsNone(_check_dummy_probe_mutation("curl -s http://mail.local/inbox"))

        # 2) Per-tier RPM cap (pro: 8 RPM, swift: 7 RPM) allows fast GUI progress without 4-RPM starvation
        now = [5000.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        for i in range(8):
            await limiter.acquire("vnptai-hackathon-2026/v-pro", 3_000)
            now[0] += 1.0
            await limiter.record_usage("vnptai-hackathon-2026/v-pro", 3_000, reserved_tokens=3_000)
        # 9th v-pro call within 60s MUST wait (8 RPM cap for pro!) while v-flash has 0s wait!
        self.assertGreater(limiter.wait_needed("vnptai-hackathon-2026/v-pro", 3_000), 40.0)
        self.assertEqual(limiter.wait_needed("vnptai-hackathon-2026/v-flash", 3_000), 0.0)

        # 3) Bounded max_wait_sec=12.0 switches cli_routine off saturated v-swift to v-flash instead of 50s sleep!
        now2 = [6000.0]
        lim_sw = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now2[0],
        )
        # Saturate v-swift (7 calls -> ~60s wait) while v-flash is idle (0s wait)
        for _ in range(7):
            await lim_sw.acquire("vnptai-hackathon-2026/v-swift", 2_000)
        cm_sw = AsyncMock(side_effect=[_make_response(tool_calls=[_make_finish_tc("f_sw")])])
        fc_sw = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_sw)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_sw = build_agent_graph(
                client=fc_sw,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=4096,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift"), ("vnptai-hackathon-2026/v-pro", "v-pro")],
                rate_limiter=lim_sw,
                model_roster=build_model_roster(ENV_MODELS),
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_sw = await g_sw.ainvoke(_initial_state())
        self.assertEqual(final_sw["stop_reason"], "finish_tool")
        self.assertEqual(cm_sw.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-flash")
        self.assertEqual(cm_sw.call_args_list[0].kwargs["tool_choice"], "required")

        # 4) Escalated v-pro retries v-pro on 1st 429, then relieves to v-swift (NEVER v-flash!) on 2nd 429
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        err_429 = RateLimitError(
            "429 pro",
            response=httpx.Response(429, request=req),
            body={"error": {"message": "429 pro"}},
        )
        dup_tc = _make_tc("ed1", "run_shell", {"command": "echo same"})
        cm_esc = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[dup_tc]),  # call 0: v-swift
                _make_response(tool_calls=[dup_tc]),  # call 1: v-swift -> escalates to v-pro(low)
                err_429,  # call 2: escalated v-pro 429 #1 -> retries v-pro
                err_429,  # call 3: escalated v-pro 429 #2 -> relieves to v-swift (never v-flash!)
                _make_response(tool_calls=[_make_finish_tc("efin")]),  # call 4: relieved to v-swift!
            ]
        )
        fc_esc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_esc)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_esc = build_agent_graph(
                client=fc_esc,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=4096,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift"), ("vnptai-hackathon-2026/v-pro", "v-pro")],
                model_roster=build_model_roster(ENV_MODELS),
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_esc = await g_esc.ainvoke(_initial_state())
        self.assertEqual(final_esc["stop_reason"], "finish_tool")
        self.assertEqual(cm_esc.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(cm_esc.call_args_list[3].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(cm_esc.call_args_list[4].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertNotIn("v-flash", [c.kwargs["model"].split("/")[-1] for c in cm_esc.call_args_list])

        # 5) finish_reason=="length" with valid JSON missing required write_file 'content' is treated as truncated,
        #    NOT executed and NOT triggering duplicate_call; bumps max_tokens to 16384 and retries cleanly!
        trunc_wf = _make_tc("wf_trunc", "write_file", {"path": "/tmp/solve.py"})  # missing 'content'!
        ok_wf = _make_tc("wf_ok", "write_file", {"path": "/tmp/solve.py", "content": "print(1)"})
        cm_tr = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[trunc_wf], finish_reason="length"),
                _make_response(tool_calls=[ok_wf], finish_reason="tool_calls"),
                _make_response(tool_calls=[_make_finish_tc("fin_tr")], finish_reason="tool_calls"),
            ]
        )
        fc_tr = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_tr)))
        exec_tr = _FakeExecutor()
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_tr = build_agent_graph(
                client=fc_tr,  # type: ignore[arg-type]
                executor=exec_tr,  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=8,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_tr = await g_tr.ainvoke(_initial_state())
        self.assertEqual(final_tr["stop_reason"], "finish_tool")
        # Truncated write_file was NEVER executed, and retry bumped max_tokens to 16384!
        self.assertEqual([name for name, _ in exec_tr.calls], ["write_file", "finish"])
        self.assertEqual(cm_tr.call_args_list[1].kwargs["max_tokens"], 16384)

        # 6) extract_pagination_links accepts backward-compatible base= alias & SYSTEM_PROMPT documents dict return
        links_alias = ns["extract_pagination_links"]('<a href="/list?page=2">2</a>', base="http://erp.local:8080")
        self.assertEqual(links_alias, ["http://erp.local:8080/list?page=2"])
        self.assertIn("dict['status','url','headers','body']", SYSTEM_PROMPT)
        self.assertIn("crashes mid-loop", SYSTEM_PROMPT)

        # 7) Transient upstream LiteLLM 401 ("Incorrect API key provided: none") retries & recovers (NEVER auth_error!)
        req_401 = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        litellm_401 = AuthenticationError(
            "litellm.AuthenticationError: AuthenticationError: OpenAIException - Incorrect API key provided: none.",
            response=httpx.Response(401, request=req_401),
            body={
                "error": {
                    "code": "authentication_error",
                    "message": "litellm.AuthenticationError: AuthenticationError: OpenAIException - Incorrect API key provided: none.",
                }
            },
        )
        cm_401 = AsyncMock(
            side_effect=[
                litellm_401,
                _make_response(tool_calls=[_make_finish_tc("f_401_ok")]),
            ]
        )
        fc_401 = SimpleNamespace(
            base_url="https://api.genai.vnpt.vn/llm/v1",
            chat=SimpleNamespace(completions=SimpleNamespace(create=cm_401)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_401 = build_agent_graph(
                client=fc_401,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_401 = await g_401.ainvoke(_initial_state())
        self.assertEqual(final_401["stop_reason"], "finish_tool")
        self.assertEqual(cm_401.call_count, 2)

        # 8) Inline heredoc calc script is captured as fallback evidence["solve_py"] for Layer-2 Critic
        heredoc_cmd = (
            "python3 <<'PY'\n"
            "import json\n"
            "# INLINE_CALC_MARKER_999\n"
            "total = 512333000 - 1325000\n"
            "with open('/app/output/answer.json', 'w') as f:\n"
            "    json.dump({'total': total}, f)\n"
            "print('wrote /app/output/answer.json', total)\n"
            "PY"
        )
        cm_hd = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[_make_tc("hd1", "run_shell", {"command": heredoc_cmd})]),
                _make_response(tool_calls=[_make_finish_tc("hd_fin")]),
                _make_response(content="VERDICT: PASS\nCode audited.", finish_reason="stop", response_id="c-hd-1"),
            ]
        )
        fc_hd = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_hd)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_hd = build_agent_graph(
                client=fc_hd,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic(),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_hd = await g_hd.ainvoke(_initial_state())
        self.assertEqual(final_hd["stop_reason"], "finish_tool")
        critic_prompt_hd = cm_hd.call_args_list[2].kwargs["messages"][1]["content"]
        self.assertIn("INLINE_CALC_MARKER_999", critic_prompt_hd)

    async def test_gui_prompt_compaction_cap_and_gui_desktop_local_file_offload(self) -> None:
        from harness.trajectory import GUI_SOFT_PROMPT_TOKEN_LIMIT

        # 1) GUI compaction keeps <=1 recent screenshot, summarizes older gui_act outputs,
        #    triggers Tier 2 at ~9.5K tokens (while CLI stays untouched at 28K!), and preserves pinned policies.
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "GUI task instruction"},
            # Group 0: pinned /app/files/quy_che.txt policy read (MUST survive!)
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "g0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"/app/files/quy_che.txt"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "g0", "content": "PINNED_GUI_POLICY_CLAUSE_1 " + ("P" * 1200)},
        ]
        # Add 7 GUI turns with verbose tool outputs + screenshots
        for i in range(1, 8):
            tc_id = f"gui_{i}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"Step {i} checking leave form and updating table row {i}. " + ("reasoning " * 30),
                    "tool_calls": [
                        {"id": tc_id, "type": "function", "function": {"name": "gui_act", "arguments": json.dumps({"actions": [{"type": "click", "x": 100 + i, "y": 200}]})}}
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": [
                        {"type": "text", "text": f"gui_act step {i}: screen_changed=True, pixel_diff_ratio=0.04\n" + ("detail line " * 40)},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,IMG_{i}_DATA"}},
                    ],
                }
            )

        def _count_images(msg_list: list[dict[str, Any]]) -> int:
            return sum(
                1
                for m in msg_list
                if isinstance(m.get("content"), list)
                and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
            )

        # CLI mode at 14K prompt tokens does NOT trigger Tier 2 (28K cap untouched)
        cli_comp, _ = compact_messages(msgs, context_limit=64_000, last_prompt_tokens=14_000, gui_mode=False)
        self.assertEqual(_count_images(cli_comp), 2)  # CLI keeps latest 2 images

        # GUI mode at 14K prompt tokens (> GUI_SOFT_PROMPT_TOKEN_LIMIT=13_000) compacts tightly:
        gui_comp, did_gui_compact = compact_messages(msgs, context_limit=64_000, last_prompt_tokens=14_000, gui_mode=True)
        self.assertTrue(did_gui_compact)
        self.assertEqual(GUI_SOFT_PROMPT_TOKEN_LIMIT, 13_000)
        # Keeps at most 1 screenshot image
        self.assertLessEqual(_count_images(gui_comp), 1)
        # Pinned policy read survives GUI compaction!
        gui_dumped = json.dumps(gui_comp)
        self.assertIn("PINNED_GUI_POLICY_CLAUSE_1", gui_dumped)
        # Compacted GUI message size is significantly smaller than raw messages
        self.assertLess(len(gui_dumped), len(json.dumps(msgs)) * 0.75)

        # 2) On gui_desktop, ALL turns stay 100% on v-pro(low) (never offloading to v-swift mid-task!)
        roster = build_model_roster(ENV_MODELS)
        responses = [
            _make_response(tool_calls=[_make_tc("gd0", "read_file", {"path": "/app/files/policy.txt"})]),
            _make_response(tool_calls=[_make_tc("gd1", "gui_screenshot", {"grid": True})]),
            _make_response(tool_calls=[_make_tc("gd2", "gui_act", {"actions": [{"type": "click", "x": 200, "y": 200}]})]),
            _make_response(tool_calls=[_make_tc("gd3", "gui_screenshot", {"grid": False})]),
            _make_response(tool_calls=[_make_tc("gd4", "write_file", {"path": "/app/output/answer.json", "content": '{"ok":true}'})]),
            _make_response(tool_calls=[_make_finish_tc("gd5")]),
        ]
        cm_gd = AsyncMock(side_effect=responses)
        fc_gd = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_gd)))

        def _gd_exec(name: str, args_json: str) -> ToolResult:
            _ = args_json
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if name == "gui_screenshot":
                return ToolResult(text="shot", image_data_uri="data:image/png;base64,AAAA")
            if name == "gui_act":
                res = ToolResult(text="clicked", image_data_uri="data:image/png;base64,BBBB", screen_changed=True)
                res.state_changing = True  # type: ignore[attr-defined]
                return res
            return ToolResult(text="local file ok")

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_gd = build_agent_graph(
                client=fc_gd,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=_gd_exec),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # <50s so Critic doesn't mask routing checks
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                gui_mode="gui_desktop",
                request_timeout_sec=30,
                backoff_base_sec=0.0,
            )
            final_gd = await g_gd.ainvoke(_initial_state())

        self.assertEqual(final_gd["stop_reason"], "finish_tool")
        models = [c.kwargs["model"] for c in cm_gd.call_args_list]
        self.assertTrue(all(m == "vnptai-hackathon-2026/v-pro" for m in models))

    async def test_vision_boost_never_downgrades_to_flash_on_pro_congestion(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        now = [1000.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )

        view_app_tc = _make_tc("va1", "view_image", {"path": "/app/hoa_don.png"})
        responses = [
            _make_response(tool_calls=[view_app_tc]),
            _make_response(tool_calls=[_make_finish_tc("vf1")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        def _exec_fn(name: str, args_json: str) -> ToolResult:
            _ = args_json
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            # Congest v-pro so wait is >18s (>25s) right before the vision_boost turn.
            limiter._records[777] = [now[0], 50_000, "pro", True]
            return ToolResult(text="receipt loaded", image_path="/app/hoa_don.png")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("harness.graph.asyncio.sleep", new_callable=AsyncMock),
        ):
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=_exec_fn),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=limiter,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
            )
            final = await graph.ainvoke(_initial_state())
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Vision boost turn switched from congested v-pro to v-swift, NEVER v-flash!
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertNotIn("v-flash", [c.kwargs["model"].split("/")[-1] for c in create_mock.call_args_list])
        switch_events = [s for s in traj_data["steps"] if s.get("error_type") == "rate_limit_wait_switch"]
        self.assertEqual(len(switch_events), 1)
        self.assertIn("v-swift", switch_events[0]["error_message"])
        self.assertNotIn("v-flash", switch_events[0]["error_message"])

    async def test_flash_duplicate_call_returns_to_swift_instead_of_locking_pro(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        now = [2000.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        # Saturate v-swift temporarily at step 0 so step 0 offloads to v-flash.
        limiter._records[555] = [now[0], 56_000, "swift", True]
        dup_tc = _make_tc("fd1", "run_shell", {"command": "echo repeat"})
        responses = [
            _make_response(tool_calls=[dup_tc]),  # call 0: v-flash
            _make_response(tool_calls=[dup_tc]),  # call 1: v-flash -> duplicate returns to v-swift (NOT v-pro!)
            _make_response(tool_calls=[_make_finish_tc("ff1")]),  # call 2: v-swift
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        run_cnt = [0]

        def _exec_fn(name: str, args_json: str) -> ToolResult:
            _ = args_json
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            run_cnt[0] += 1
            # Clear v-swift congestion only after the 2nd (duplicate) v-flash call.
            if run_cnt[0] >= 2:
                limiter._records.pop(555, None)
            return ToolResult(text="ok")

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=_exec_fn),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=limiter,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
            )
            final = await graph.ainvoke(_initial_state())
            traj_data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-flash")
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-flash")
        self.assertEqual(create_mock.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertTrue(
            any(s.get("error_type") == "deescalate:flash_duplicate_call" for s in traj_data["steps"])
        )
        self.assertFalse(any(str(s.get("error_type") or "").startswith("escalate:") for s in traj_data["steps"]))

    async def test_gui_desktop_relieves_to_swift_when_pro_congested(self) -> None:
        roster = build_model_roster(ENV_MODELS)
        now = [3000.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        # Congest v-pro (>10s wait) while v-swift is completely free.
        limiter._records[888] = [now[0], 50_000, "pro", True]

        responses = [
            _make_response(tool_calls=[_make_tc("g0", "gui_screenshot", {"grid": True})]),
            _make_response(tool_calls=[_make_finish_tc("g1")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                rate_limiter=limiter,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
                gui_mode="gui_desktop",
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(create_mock.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")

    async def test_read_file_delegates_pdf_to_inspect_pdf(self) -> None:
        env = _FakeEnv()
        executor = ToolExecutor(env)  # type: ignore[arg-type]
        inspect_mock = AsyncMock(return_value=ToolResult(text="inspect_pdf(/app/files/policy.pdf): OK"))
        with patch.object(executor, "_inspect_pdf", inspect_mock):
            res = await executor.execute("read_file", json.dumps({"path": "/app/files/policy.pdf"}))
        self.assertFalse(res.is_error)
        self.assertIn("inspect_pdf(/app/files/policy.pdf): OK", res.text)
        inspect_mock.assert_awaited_once_with(path="/app/files/policy.pdf", pages="1-6")

    def test_gui_soft_compaction_preserves_latest_screenshot_and_recent_turns(self) -> None:
        def _count_images(msg_list: list[dict[str, Any]]) -> int:
            return sum(
                1
                for m in msg_list
                if isinstance(m.get("content"), list)
                and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
            )

        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "S" * 12_500},
            {"role": "user", "content": "U" * 2_000},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "fact0",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "/tmp/facts.md", "content": "FACT_PIN_123"}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "fact0", "content": "Wrote /tmp/facts.md: FACT_PIN_123 " + ("F" * 400)},
        ]
        for i in range(1, 16):
            tc_id = f"g_{i}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"Step {i} checking voucher. " + ("analysis " * 25),
                    "tool_calls": [
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": "gui_act",
                                "arguments": json.dumps({"actions": [{"type": "click", "x": 100 + i, "y": 200}]}),
                            },
                        }
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": [
                        {"type": "text", "text": f"gui_act step {i}: screen_changed=True\n" + ("row " * 60)},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,IMG_{i}_DATA"}},
                    ],
                }
            )

        comp, did_compact = compact_messages(
            msgs,
            context_limit=64_000,
            last_prompt_tokens=13_500,
            gui_mode=True,
            force=False,
        )
        self.assertTrue(did_compact)
        self.assertEqual(_count_images(comp), 1)
        dumped = json.dumps(comp)
        self.assertIn("IMG_15_DATA", dumped)
        self.assertNotIn("IMG_14_DATA", dumped)
        self.assertIn("FACT_PIN_123", dumped)
        assistant_turns = [m for m in comp if m.get("role") == "assistant"]
        self.assertGreaterEqual(len(assistant_turns), 4)
        self.assertLess(len(assistant_turns), 16)

        forced, did_force = compact_messages(
            msgs,
            context_limit=16_000,
            last_prompt_tokens=15_500,
            gui_mode=True,
            force=True,
        )
        self.assertTrue(did_force)
        self.assertEqual(_count_images(forced), 0)

    async def test_compact_context_keeps_28k_cap_before_long_context_switch(self) -> None:
        # Build history with last_prompt_tokens=36_000 (>32K BULK_PROMPT_TOKEN_THRESHOLD).
        # Must STILL compact at 28K instead of lifting eff_soft_limit to 90K and sending ~36K+ to v-pro/v-swift!
        big_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "instruction"},
        ]
        for i in range(1, 10):
            tid = f"b_{i}"
            big_msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tid,
                            "type": "function",
                            "function": {"name": "run_shell", "arguments": json.dumps({"command": f"echo {i}"})},
                        }
                    ],
                }
            )
            big_msgs.append({"role": "tool", "tool_call_id": tid, "content": f"OUT_{i} " + ("X" * 3_500)})

        create_mock = AsyncMock(return_value=_make_response(tool_calls=[_make_finish_tc("bfin")]))
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        roster = build_model_roster(ENV_MODELS)
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=4,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                long_context_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
            )
            st = _initial_state()
            st["messages"] = big_msgs
            st["last_prompt_tokens"] = 36_000
            final = await graph.ainvoke(st)

        self.assertEqual(final["stop_reason"], "finish_tool")
        sent_msgs = create_mock.call_args_list[0].kwargs["messages"]
        self.assertLess(len(json.dumps(sent_msgs)), len(json.dumps(big_msgs)) * 0.7)

    async def test_try_escalate_pro_medium_deescalates_and_post_429_downgrade_reescalates(self) -> None:
        # Part 1: v-pro(low) -> v-pro(medium) on duplicate_call MUST de-escalate back to base after 3 clean progress steps!
        dup_tc = _make_tc("d1", "run_shell", {"command": "echo same"})
        dup_tc2 = _make_tc("d2", "run_shell", {"command": "echo same"})
        responses = [
            _make_response(tool_calls=[dup_tc]),
            _make_response(tool_calls=[dup_tc2]),
            _make_response(tool_calls=[_make_tc("p1", "run_shell", {"command": "echo step1"})]),
            _make_response(tool_calls=[_make_tc("p2", "run_shell", {"command": "echo step2"})]),
            _make_response(tool_calls=[_make_tc("p3", "run_shell", {"command": "echo step3"})]),
            _make_response(tool_calls=[_make_finish_tc("pf")]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
        roster = build_model_roster(ENV_MODELS)
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=12288,
                tool_choice="auto",
                max_steps=12,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
            )
            st = _initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro")
            st["reasoning_override"] = "low"
            final = await graph.ainvoke(st)
            traj_data = json.loads((Path(tmp) / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        err_types = [s.get("error_type") for s in traj_data["steps"] if s.get("error_type")]
        self.assertIn("escalate:duplicate_call", err_types)
        self.assertIn("deescalate:pro_unstuck", err_types)
        self.assertEqual(create_mock.call_args_list[2].kwargs.get("reasoning_effort"), "medium")

        # Part 2: After a 429 failover downgrades v-pro -> v-swift while escalated=True,
        # a stuck gui_no_screen_change on v-swift MUST re-escalate back to v-pro instead of staying trapped!
        rate_err = RateLimitError(
            "Rate limit exceeded",
            response=httpx.Response(429, request=httpx.Request("POST", "https://api.example.com/v1/chat/completions")),
            body={"error": {"message": "Rate limit exceeded"}},
        )
        click_args = {"actions": [{"type": "click", "x": 100, "y": 200}]}
        gui_responses = [
            _make_response(tool_calls=[_make_tc("g1", "gui_act", click_args)]),
            _make_response(tool_calls=[_make_tc("g2", "gui_act", click_args)]),
            rate_err,  # 429 retry 1 on v-pro
            rate_err,  # 429 retry -> failover to v-swift
            _make_response(tool_calls=[_make_tc("g3", "gui_act", click_args)]),
            _make_response(tool_calls=[_make_tc("g4", "gui_act", click_args)]),
            _make_response(tool_calls=[_make_tc("gs", "gui_screenshot", {"grid": False})]),
            _make_response(tool_calls=[_make_finish_tc("gf")]),
            _make_response(tool_calls=[_make_finish_tc("gf2")]),
            _make_response(content="VERDICT: PASS"),
        ]
        create_mock_2 = AsyncMock(side_effect=gui_responses)
        fake_client_2 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock_2)))

        class _UnchangedGuiExec:
            def __init__(self) -> None:
                self._env = None

            async def execute(self, name: str, raw_args: str, max_timeout_sec: int = 120) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                if name == "finish":
                    return ToolResult(text="done", is_finish=True)
                return ToolResult(
                    text="gui_act unchanged",
                    image_data_uri="data:image/png;base64,AAAA",
                    screen_changed=False,
                )

        with tempfile.TemporaryDirectory() as tmp2:
            traj2 = TrajectoryLogger(Path(tmp2), {"model": "vnptai-hackathon-2026/v-swift"})
            graph2 = build_agent_graph(
                client=fake_client_2,  # type: ignore[arg-type]
                executor=_UnchangedGuiExec(),  # type: ignore[arg-type]
                trajectory=traj2,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=12,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                fallback_models=roster.non_flash_pairs(),
                gui_mode="gui_x11",
            )
            final2 = await graph2.ainvoke(_initial_state())
            traj2_data = json.loads((Path(tmp2) / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final2["stop_reason"], "finish_tool")
        err2_types = [s.get("error_type") for s in traj2_data["steps"] if s.get("error_type")]
        self.assertIn("rate_limit_failover", err2_types)
        self.assertGreaterEqual(err2_types.count("escalate:gui_no_screen_change"), 2)
        self.assertEqual(create_mock_2.call_args_list[-1].kwargs["model"], "vnptai-hackathon-2026/v-pro")


if __name__ == "__main__":
    unittest.main()
