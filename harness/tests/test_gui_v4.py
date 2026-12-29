"""Comprehensive unit tests for harness v4 GUI controller and environment probe."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import re
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from PIL import Image, ImageDraw

from harness.gui import (
    ACTION_ALIASES,
    DEFAULT_GUI_MAX_SIDE,
    GLOBAL_CHANGED_FRAC_THRESHOLD,
    GUI_DESKTOP_MAX_SCROLL_DELTA,
    MAX_ACTIONS_PER_CALL,
    PIXEL_CHANGE_CHANNEL_THRESHOLD,
    RECOMMENDED_MAX_BATCH_ACTIONS,
    ROI_CHANGED_FRAC_THRESHOLD,
    VALID_ACTION_TYPES,
    GuiController,
    _DESKTOP_ACTION_RUNNER,
    _X11_ACTION_RUNNER,
    _apply_ctrl_w_guard,
    _normalize_action_list,
    _unpack_xy_pairs,
    compute_dual_pixel_diff,
    compute_pixel_diff_ratio,
    draw_coordinate_grid,
    is_state_changing_action_batch,
)
from harness.probe import (
    MAX_SUMMARY_CHARS,
    PROBE_TIMEOUT_SEC,
    EnvProbe,
    _PROBE_SCRIPT,
    probe_environment,
)


def _make_png(w: int = 800, h: int = 600, color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _decode_data_uri(uri: str) -> Image.Image:
    _, b64 = uri.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def _extract_runner_payload(cmd: str) -> dict[str, Any]:
    match = re.search(r"ACTIONS_B64=(?:'([^']+)'|([A-Za-z0-9+/=]+))", cmd)
    assert match is not None, f"Could not find ACTIONS_B64 in command: {cmd[:200]}"
    b64_val = match.group(1) or match.group(2)
    return json.loads(base64.b64decode(b64_val).decode("utf-8"))


class _FakeEnv:
    def __init__(
        self,
        *,
        stdout: str = "",
        stderr: str = "",
        return_code: int = 0,
        png_bytes: bytes | None = None,
        exec_handler: Any = None,
    ) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.return_code = return_code
        self.png_bytes = png_bytes or _make_png(1280, 720)
        self.exec_handler = exec_handler
        self.commands: list[tuple[str, int]] = []

    async def exec(self, command: str, timeout_sec: int = 60) -> SimpleNamespace:
        self.commands.append((command, timeout_sec))
        if self.exec_handler is not None:
            return self.exec_handler(command, timeout_sec)
        return SimpleNamespace(
            return_code=self.return_code,
            stdout=self.stdout,
            stderr=self.stderr,
        )

    async def download_file(self, source_path: str, target_path: Path) -> None:
        _ = source_path
        target_path.write_bytes(self.png_bytes)


def _run_desktop_runner_in_process(
    payload: dict[str, Any],
    handler: Any,
) -> tuple[int, dict[str, Any]]:
    """Execute _DESKTOP_ACTION_RUNNER with mocked /app/.gui_token and urllib.request.urlopen."""
    orig_open = open

    def _fake_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if str(path) == "/app/.gui_token":
            return io.StringIO("fake-gui-token\n")
        return orig_open(path, *args, **kwargs)

    class _FakeResp:
        def __init__(self, status: int = 200) -> None:
            self.status = status

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: int = 15) -> _FakeResp:
        _ = timeout
        body = json.loads(req.data.decode("utf-8"))
        status, err_msg = handler(req.full_url, req.headers, body)
        if 200 <= status < 300:
            return _FakeResp(status)
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=status,
            msg="Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(err_msg.encode("utf-8")),
        )

    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    out_buf = io.StringIO()
    exit_code = 0
    ns: dict[str, Any] = {"__name__": "__main__"}
    with (
        patch.dict(os.environ, {"ACTIONS_B64": encoded}),
        patch("builtins.open", side_effect=_fake_open),
        patch("urllib.request.urlopen", side_effect=_fake_urlopen),
        patch("time.sleep", return_value=None),
        contextlib.redirect_stdout(out_buf),
    ):
        try:
            exec(compile(_DESKTOP_ACTION_RUNNER, "<desktop_runner>", "exec"), ns)
        except SystemExit as exc:
            exit_code = int(exc.code) if isinstance(exc.code, int) else 1
    parsed = json.loads(out_buf.getvalue().strip().splitlines()[-1])
    return exit_code, parsed


def _run_x11_runner_in_process(
    payload: dict[str, Any],
    *,
    has_xsel: bool = True,
    has_xclip: bool = False,
) -> tuple[int, dict[str, Any], list[tuple[list[str], bytes | None]]]:
    """Execute _X11_ACTION_RUNNER with mocked subprocess.run and shutil.which."""
    calls: list[tuple[list[str], bytes | None]] = []

    def _fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> SimpleNamespace:
        _ = args
        calls.append((list(cmd), kwargs.get("input")))
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    def _fake_which(name: str) -> str | None:
        if name == "xsel" and has_xsel:
            return "/usr/bin/xsel"
        if name == "xclip" and has_xclip:
            return "/usr/bin/xclip"
        return None

    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    out_buf = io.StringIO()
    exit_code = 0
    ns: dict[str, Any] = {"__name__": "__main__"}
    with (
        patch.dict(os.environ, {"ACTIONS_B64": encoded}),
        patch("subprocess.run", side_effect=_fake_run),
        patch("shutil.which", side_effect=_fake_which),
        patch("time.sleep", return_value=None),
        contextlib.redirect_stdout(out_buf),
    ):
        try:
            exec(compile(_X11_ACTION_RUNNER, "<x11_runner>", "exec"), ns)
        except SystemExit as exc:
            exit_code = int(exc.code) if isinstance(exc.code, int) else 1
    parsed = json.loads(out_buf.getvalue().strip().splitlines()[-1])
    return exit_code, parsed, calls


class TestGuiNormalizationAndActions(unittest.TestCase):
    def test_constants_and_action_types(self) -> None:
        self.assertEqual(MAX_ACTIONS_PER_CALL, 60)
        self.assertEqual(RECOMMENDED_MAX_BATCH_ACTIONS, 5)
        self.assertEqual(DEFAULT_GUI_MAX_SIDE, 1280)
        self.assertEqual(GUI_DESKTOP_MAX_SCROLL_DELTA, 10)
        self.assertEqual(PIXEL_CHANGE_CHANNEL_THRESHOLD, 12)
        self.assertAlmostEqual(GLOBAL_CHANGED_FRAC_THRESHOLD, 0.0002)
        self.assertAlmostEqual(ROI_CHANGED_FRAC_THRESHOLD, 0.002)
        for required in (
            "click",
            "double_click",
            "triple_click",
            "clear_field",
            "drag",
            "type",
            "key",
            "scroll",
            "wait",
            "navigate",
        ):
            self.assertIn(required, VALID_ACTION_TYPES)
        for alias in (
            "left_click",
            "right_click",
            "middle_click",
            "clear",
            "clear_input",
            "clear_text",
            "goto",
        ):
            self.assertIn(alias, ACTION_ALIASES)

    def test_type_with_xy_auto_expands_to_click_and_type(self) -> None:
        expanded = _normalize_action_list(
            _unpack_xy_pairs({"type": "type", "x": 1100, "y": 615, "text": "51,52"}),
            orig_size=(1280, 800),
        )
        self.assertEqual(
            expanded,
            [
                {"type": "click", "x": 1100, "y": 615},
                {"type": "type", "text": "51,52"},
            ],
        )
        # Coordinate shorthand + clamping
        expanded_coord = _normalize_action_list(
            _unpack_xy_pairs({"type": "type", "coordinate": [2000, -5], "text": "abc"}),
            orig_size=(1280, 720),
        )
        self.assertEqual(
            expanded_coord,
            [
                {"type": "click", "x": 1279, "y": 0},
                {"type": "type", "text": "abc"},
            ],
        )
        # Type without coordinates stays single action
        self.assertEqual(
            _normalize_action_list({"type": "type", "text": "hello"}),
            [{"type": "type", "text": "hello"}],
        )
        # Partial coordinate fails cleanly
        with self.assertRaises(ValueError):
            _normalize_action_list({"type": "type", "x": 100, "text": "bad"})

    def test_navigate_and_goto_normalization(self) -> None:
        self.assertEqual(
            _normalize_action_list({"type": "navigate", "url": "http://erp.local:8080/admin"}),
            [{"type": "navigate", "url": "http://erp.local:8080/admin"}],
        )
        self.assertEqual(
            _normalize_action_list({"type": "goto", "url": "biz.local:8080/mail"}),
            [{"type": "navigate", "url": "http://biz.local:8080/mail"}],
        )
        with self.assertRaises(ValueError):
            _normalize_action_list({"type": "navigate", "url": ""})
        with self.assertRaises(ValueError):
            _normalize_action_list({"type": "navigate", "url": "javascript:alert(1)"})

    def test_ctrl_w_guard_caps_batch_and_warns_on_repeat(self) -> None:
        batch = [
            {"type": "key", "keys": ["ctrl", "w"]},
            {"type": "key", "keys": ["ctrl", "w"]},
            {"type": "key", "keys": ["ctrl", "w"]},
            {"type": "wait", "seconds": 0.2},
        ]
        guarded, warns, count, capped = _apply_ctrl_w_guard(batch, prior_ctrl_w_count=0)
        self.assertTrue(capped)
        self.assertEqual(count, 1)
        self.assertEqual(len(guarded), 2)
        self.assertEqual(guarded[0], {"type": "key", "keys": ["ctrl", "w"]})
        self.assertTrue(any("Capped ctrl+w" in w for w in warns))

        # Repeated ctrl+w on next turn emits repeat warning
        guarded2, warns2, count2, capped2 = _apply_ctrl_w_guard(
            [{"type": "key", "keys": ["ctrl", "w"]}],
            prior_ctrl_w_count=1,
        )
        self.assertFalse(capped2)
        self.assertEqual(count2, 1)
        self.assertEqual(len(guarded2), 1)
        self.assertTrue(any("Repeated ctrl+w" in w for w in warns2))

    def test_is_state_changing_action_batch(self) -> None:
        # Pure viewing / navigation batches -> False
        self.assertFalse(is_state_changing_action_batch([]))
        self.assertFalse(is_state_changing_action_batch([{"type": "scroll", "x": 640, "y": 360, "dy": 5}]))
        self.assertFalse(is_state_changing_action_batch([{"type": "wait", "seconds": 0.5}]))
        self.assertFalse(is_state_changing_action_batch([{"type": "move", "x": 100, "y": 100}]))
        self.assertFalse(is_state_changing_action_batch([{"type": "hover", "x": 100, "y": 100}]))
        self.assertFalse(is_state_changing_action_batch([{"type": "screenshot"}]))
        self.assertFalse(is_state_changing_action_batch([{"type": "navigate", "url": "http://erp.local:8080/"}]))
        self.assertFalse(is_state_changing_action_batch([{"type": "goto", "url": "http://mail.local:8080/mail"}]))
        self.assertFalse(is_state_changing_action_batch([{"type": "key", "key": "Alt+Left"}]))
        self.assertFalse(is_state_changing_action_batch([{"type": "key", "keys": ["pagedown"]}, {"type": "wait", "seconds": 0.2}]))
        self.assertFalse(
            is_state_changing_action_batch(
                [
                    {"type": "key", "keys": ["ctrl", "l"]},
                    {"type": "type", "text": "http://biz.local:8080/mail"},
                    {"type": "key", "keys": ["enter"]},
                ]
            )
        )
        self.assertFalse(
            is_state_changing_action_batch(
                [
                    {"type": "click", "x": 400, "y": 62},
                    {"type": "key", "keys": ["ctrl", "a"]},
                    {"type": "type", "text": "http://erp.local:8080/admin/phieu-chi"},
                    {"type": "key", "keys": ["enter"]},
                ]
            )
        )

        # Interactive / mutating batches -> True
        self.assertTrue(is_state_changing_action_batch([{"type": "click", "x": 300, "y": 400}]))
        self.assertTrue(is_state_changing_action_batch([{"type": "double_click", "x": 300, "y": 400}]))
        self.assertTrue(is_state_changing_action_batch([{"type": "clear_field", "x": 1100, "y": 650, "text": "9.985.000"}]))
        self.assertTrue(is_state_changing_action_batch([{"type": "type", "text": "VUOT_HAN_MUC"}]))
        self.assertTrue(is_state_changing_action_batch([{"type": "key", "key": "Return"}]))
        self.assertTrue(
            is_state_changing_action_batch(
                [{"type": "scroll", "x": 500, "y": 300, "dy": 4}, {"type": "click", "x": 500, "y": 300}]
            )
        )

    def test_clear_field_normalization_and_aliases(self) -> None:
        out = _normalize_action_list(
            _unpack_xy_pairs({"type": "clear_field", "x": 1500, "y": -10, "text": "Nguyễn Văn Á"}),
            orig_size=(1280, 800),
        )
        self.assertEqual(
            out,
            [{"type": "clear_field", "x": 1279, "y": 0, "text": "Nguyễn Văn Á"}],
        )
        # Focused field clear without coordinates or replacement text
        out_focus = _normalize_action_list({"type": "clear_input"})
        self.assertEqual(out_focus, [{"type": "clear_field"}])
        # Coordinate dict shorthand
        out_coord = _normalize_action_list(
            _unpack_xy_pairs({"type": "clear", "coordinate": [250, 310], "text": "12345"})
        )
        self.assertEqual(out_coord, [{"type": "clear_field", "x": 250, "y": 310, "text": "12345"}])
        # Partial coordinate fails cleanly
        with self.assertRaises(ValueError):
            _normalize_action_list({"type": "clear_field", "x": 100})

    def test_scroll_clamping_and_directions(self) -> None:
        # Large positive/negative dy clamped strictly to [-10, 10]
        self.assertEqual(
            _normalize_action_list({"type": "scroll", "x": 400, "y": 300, "dy": 25})[0]["dy"],
            10,
        )
        self.assertEqual(
            _normalize_action_list({"type": "scroll", "x": 400, "y": 300, "dy": -25})[0]["dy"],
            -10,
        )
        # Wheel pixel deltas (>= 50) scale cleanly by /100 and clamp to [-10, 10]
        self.assertEqual(
            _normalize_action_list({"type": "scroll", "x": 400, "y": 300, "delta_y": 300})[0]["dy"],
            3,
        )
        self.assertEqual(
            _normalize_action_list({"type": "scroll", "x": 400, "y": 300, "delta_y": -2500})[0]["dy"],
            -10,
        )
        # Horizontal dx clamped to [-10, 10]
        horiz = _normalize_action_list({"type": "scroll", "x": 400, "y": 300, "dx": -18})[0]
        self.assertEqual(horiz["dx"], -10)
        self.assertNotIn("dy", horiz)
        # Direction words: down -> positive dy, up -> negative dy
        self.assertEqual(
            _normalize_action_list({"type": "scroll", "direction": "down", "amount": 5})[0]["dy"],
            5,
        )
        self.assertEqual(
            _normalize_action_list({"type": "scroll", "direction": "up", "amount": 4})[0]["dy"],
            -4,
        )

    def test_key_normalization_strips_prefix_and_aliases(self) -> None:
        # Exact b0004 d1 step-7 bug: "key end" -> ["end"]
        self.assertEqual(_normalize_action_list({"type": "key", "key": "key end"}), [{"type": "key", "keys": ["end"]}])
        self.assertEqual(_normalize_action_list({"type": "key", "key": "press Return"}), [{"type": "key", "keys": ["enter"]}])
        self.assertEqual(
            _normalize_action_list({"type": "key", "key": "Shift+Control+Page_Down"}),
            [{"type": "key", "keys": ["shift", "ctrl", "pagedown"]}],
        )
        self.assertEqual(
            _normalize_action_list({"type": "key", "key": "ctrl a"}),
            [{"type": "key", "keys": ["ctrl", "a"]}],
        )
        self.assertEqual(
            _normalize_action_list({"type": "key", "key": "ArrowDown"}),
            [{"type": "key", "keys": ["down"]}],
        )

    def test_pixel_diff_ratio_and_four_edge_grid_with_intersection_ticks(self) -> None:
        img_a = Image.new("RGB", (1280, 800), (240, 240, 240))
        img_b = Image.new("RGB", (1280, 800), (240, 240, 240))
        img_c = Image.new("RGB", (1280, 800), (20, 40, 180))
        self.assertEqual(compute_pixel_diff_ratio(img_a, img_b), 0.0)
        diff_ac = compute_pixel_diff_ratio(img_a, img_c)
        self.assertGreater(diff_ac, 0.5)
        self.assertLessEqual(diff_ac, 1.0)

        # Draw 4-edge grid with red crosshair at (250, 180)
        gridded = draw_coordinate_grid(img_a, orig_size=(1280, 800), last_click_xy=(250, 180))
        r, g, b = gridded.getpixel((250, 180))
        self.assertGreater(r, 200)
        self.assertLess(g, 80)
        self.assertLess(b, 80)

        # Verify labels exist on ALL 4 edges: top, bottom, left, right
        def _has_dark_badge(box: tuple[int, int, int, int], max_rgb: int = 120) -> bool:
            patch_img = gridded.crop(box)
            raw = patch_img.tobytes()
            for idx in range(0, len(raw), 3):
                if raw[idx] < max_rgb and raw[idx + 1] < max_rgb and raw[idx + 2] < max_rgb:
                    return True
            return False

        self.assertTrue(_has_dark_badge((980, 0, 1030, 20)), "Missing top X label near x=1000")
        self.assertTrue(_has_dark_badge((980, 775, 1030, 800)), "Missing bottom X label near x=1000")
        self.assertTrue(_has_dark_badge((0, 595, 35, 625)), "Missing left Y label near y=600")
        self.assertTrue(_has_dark_badge((1235, 595, 1280, 625)), "Missing right Y label near y=600")
        # Verify 200px interior intersection marker near (1000, 600)
        self.assertTrue(_has_dark_badge((1000, 600, 1065, 625)), "Missing 200px intersection badge at (1000,600)")

        # Cropped & scaled view maps original click (450, 300) into cropped space
        cropped = Image.new("RGB", (200, 200), (240, 240, 240))
        gridded_crop = draw_coordinate_grid(
            cropped,
            orig_size=(1280, 800),
            crop_origin=(400, 250),
            crop_size=(100, 100),  # 2x upscaled into 200x200
            last_click_xy=(450, 300),  # maps to (100, 100) in cropped image
        )
        rc, gc, bc = gridded_crop.getpixel((100, 100))
        self.assertGreater(rc, 200)
        self.assertLess(gc, 80)
        self.assertLess(bc, 80)

    def test_dual_pixel_diff_detects_small_tkinter_typing_and_ignores_noise(self) -> None:
        base = Image.new("RGB", (1280, 800), (245, 245, 245))
        # Simulate tiny Tkinter typing edit at (1100, 650): 11x10 = 110 dark pixels
        # Global fraction = 110 / 1,024,000 = 0.000107 < 0.0002,
        # but local ROI (321x121 = 38,841 px) fraction = 110 / 38,841 = 0.00283 >= 0.002!
        typed = base.copy()
        ImageDraw.Draw(typed).rectangle([1095, 645, 1105, 654], fill=(10, 10, 10))
        dual_roi = compute_dual_pixel_diff(
            base,
            typed,
            action_points=[(1100, 650)],
            orig_size=(1280, 800),
        )
        self.assertTrue(dual_roi["screen_changed"])
        self.assertLess(dual_roi["pixel_diff_ratio"], GLOBAL_CHANGED_FRAC_THRESHOLD)
        self.assertIsNotNone(dual_roi["roi_diff_ratio"])
        self.assertGreaterEqual(dual_roi["roi_diff_ratio"], ROI_CHANGED_FRAC_THRESHOLD)

        # Simulate moderate global edit (20x15 = 300 pixels anywhere -> global >= 0.0002)
        saved_banner = base.copy()
        ImageDraw.Draw(saved_banner).rectangle([820, 740, 839, 754], fill=(0, 140, 0))
        dual_global = compute_dual_pixel_diff(
            base,
            saved_banner,
            action_points=[(100, 100)],  # far away from banner
            orig_size=(1280, 800),
        )
        self.assertTrue(dual_global["screen_changed"])
        self.assertGreaterEqual(dual_global["pixel_diff_ratio"], GLOBAL_CHANGED_FRAC_THRESHOLD)
        self.assertEqual(dual_global["roi_diff_ratio"], 0.0)

        # Simulate sub-threshold JPEG compression noise (channel diff = 5 < 12)
        noisy = Image.new("RGB", (1280, 800), (240, 240, 240))
        dual_noise = compute_dual_pixel_diff(
            base,
            noisy,
            action_points=[(640, 400)],
            orig_size=(1280, 800),
        )
        self.assertFalse(dual_noise["screen_changed"])
        self.assertEqual(dual_noise["pixel_diff_ratio"], 0.0)
        self.assertEqual(dual_noise["roi_diff_ratio"], 0.0)

    def test_gui_desktop_cursor_only_diff_reports_screen_unchanged(self) -> None:
        base = Image.new("RGB", (1280, 720), (245, 245, 245))
        moved = base.copy()
        draw = ImageDraw.Draw(moved)
        # Cursor disappears at (100, 100) and appears at (500, 200): ~2 * 16 * 20 = 640 px (~0.07% > 0.02%).
        draw.rectangle([94, 94, 110, 114], fill=(20, 20, 20))
        draw.rectangle([494, 194, 510, 214], fill=(20, 20, 20))
        dual_unmasked = compute_dual_pixel_diff(base, moved, action_points=[(500, 200)], orig_size=(1280, 720))
        self.assertTrue(dual_unmasked["screen_changed"])

        dual_masked = compute_dual_pixel_diff(
            base,
            moved,
            action_points=[(500, 200)],
            orig_size=(1280, 720),
            ignore_cursor_points=[(100, 100), (500, 200)],
        )
        self.assertFalse(dual_masked["screen_changed"])
        self.assertEqual(dual_masked["pixel_diff_ratio"], 0.0)
        self.assertEqual(dual_masked["roi_diff_ratio"], 0.0)

        # Real UI change outside cursor mask MUST still report screen_changed=True.
        opened_modal = moved.copy()
        ImageDraw.Draw(opened_modal).rectangle([700, 260, 760, 320], fill=(30, 90, 200))
        dual_real = compute_dual_pixel_diff(
            base,
            opened_modal,
            action_points=[(500, 200)],
            orig_size=(1280, 720),
            ignore_cursor_points=[(100, 100), (500, 200)],
        )
        self.assertTrue(dual_real["screen_changed"])
        self.assertGreater(dual_real["pixel_diff_ratio"], GLOBAL_CHANGED_FRAC_THRESHOLD)

    def test_no_macos_fonts_or_xdotool_sync(self) -> None:
        gui_src = (Path(__file__).resolve().parents[1] / "src" / "harness" / "gui.py").read_text(encoding="utf-8")
        self.assertNotIn("/System/Library/Fonts", gui_src)
        self.assertNotIn("--sync", _X11_ACTION_RUNNER)


class TestDesktopAndX11Runners(unittest.TestCase):
    def test_desktop_runner_key_schema_fallback_and_caching(self) -> None:
        seen_bodies: list[dict[str, Any]] = []

        def _handler(url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str]:
            assert url == "http://gui.local:8000/v1/action"
            assert headers.get("Authorization") == "Bearer fake-gui-token"
            seen_bodies.append(body)
            # Reject keys list and lowercase key string, accept X11 key string!
            if body.get("type") == "key" and body.get("key") == "Return":
                return 200, '{"ok": true}'
            if body.get("type") == "key":
                return 400, '{"error": "unsupported key format"}'
            return 200, '{"ok": true}'

        rc, out = _run_desktop_runner_in_process(
            {
                "actions": [
                    {"type": "key", "keys": ["enter"]},
                    {"type": "key", "keys": ["enter"]},
                ],
                "wait_after_ms": 100,
            },
            _handler,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(out["ok"])
        self.assertEqual(out["key_mode"], "key_str_x11")
        # First key tries 3 schemas (keys_list, key_str_lower, key_str_x11);
        # second key hits cached key_str_x11 on first try -> 4 total POSTs!
        self.assertEqual(len(seen_bodies), 4)
        self.assertEqual(seen_bodies[-1], {"type": "key", "key": "Return"})

    def test_desktop_runner_clear_field_and_scroll_clamp_strictly_v1_action(self) -> None:
        seen_urls: list[str] = []
        seen_bodies: list[dict[str, Any]] = []

        def _handler(url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str]:
            _ = headers
            seen_urls.append(url)
            seen_bodies.append(body)
            # Reject dy scroll to test direction/amount fallback
            if body.get("type") == "scroll" and "dy" in body:
                return 400, '{"error": "use direction/amount"}'
            return 200, '{"ok": true}'

        rc, out = _run_desktop_runner_in_process(
            {
                "actions": [
                    {"type": "clear_field", "x": 320, "y": 240, "text": "Cập nhật 500.000"},
                    {"type": "scroll", "x": 640, "y": 360, "dy": 42},
                ],
                "wait_after_ms": 100,
            },
            _handler,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(out["ok"])
        self.assertTrue(all(u == "http://gui.local:8000/v1/action" for u in seen_urls))
        # Verify clean desktop clear_field: click -> ctrl+a -> backspace -> type (NO double_click / home / shift+end)
        clear_bodies = seen_bodies[:4]
        self.assertEqual(
            clear_bodies,
            [
                {"type": "click", "x": 320, "y": 240},
                {"type": "key", "keys": ["ctrl", "a"]},
                {"type": "key", "keys": ["backspace"]},
                {"type": "type", "text": "Cập nhật 500.000"},
            ],
        )
        # Verify scroll clamped dy=42 -> 10 before POSTing and fell back to direction/amount
        scroll_posts = [b for b in seen_bodies if b.get("type") == "scroll"]
        self.assertEqual(scroll_posts[0]["dy"], 10)
        self.assertEqual(scroll_posts[1]["direction"], "down")
        self.assertEqual(scroll_posts[1]["amount"], 10)
        self.assertTrue(any("dy=+10 DOWN" in r for r in out["results"]))

    def test_desktop_runner_navigate_executes_ctrl_l_type_enter(self) -> None:
        seen_bodies: list[dict[str, Any]] = []

        def _handler(url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str]:
            _ = (url, headers)
            seen_bodies.append(body)
            return 200, '{"ok": true}'

        rc, out = _run_desktop_runner_in_process(
            {
                "actions": [
                    {"type": "navigate", "url": "http://erp.local:8080/admin/phieu-chi/PC-4509"},
                ],
                "wait_after_ms": 100,
            },
            _handler,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(out["ok"])
        self.assertEqual(
            seen_bodies,
            [
                {"type": "key", "keys": ["ctrl", "l"]},
                {"type": "type", "text": "http://erp.local:8080/admin/phieu-chi/PC-4509"},
                {"type": "key", "keys": ["enter"]},
            ],
        )

    def test_x11_runner_reliable_separate_clear_field_with_vietnamese_clipboard(self) -> None:
        rc, out, calls = _run_x11_runner_in_process(
            {
                "actions": [
                    {"type": "clear_field", "x": 420, "y": 280, "text": "Phạm Thị Hương"},
                    {"type": "triple_click", "x": 100, "y": 200, "button": "left"},
                    {"type": "scroll", "x": 500, "y": 400, "dy": -4},
                ],
                "wait_after_ms": 100,
            },
            has_xsel=True,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(out["ok"])
        cmds = [c[0] for c in calls]
        # Reliable separate xdotool calls: mousemove -> click 1 -> End -> shift+Home -> BackSpace -> ctrl+slash -> BackSpace -> xsel + ctrl+v
        expected_clear_seq = [
            ["xdotool", "mousemove", "420", "280"],
            ["xdotool", "click", "1"],
            ["xdotool", "key", "--clearmodifiers", "End"],
            ["xdotool", "key", "--clearmodifiers", "shift+Home"],
            ["xdotool", "key", "--clearmodifiers", "BackSpace"],
            ["xdotool", "key", "--clearmodifiers", "ctrl+slash"],
            ["xdotool", "key", "--clearmodifiers", "BackSpace"],
        ]
        self.assertEqual(cmds[: len(expected_clear_seq)], expected_clear_seq)
        # Ensure no flaky multi-key chained xdotool invocation exists
        self.assertFalse(any(c.count("key") > 1 for c in cmds))
        # Vietnamese text pasted via xsel + ctrl+v
        xsel_calls = [c for c in calls if c[0] == ["xsel", "-b", "-i"]]
        self.assertEqual(len(xsel_calls), 1)
        self.assertEqual(xsel_calls[0][1], "Phạm Thị Hương".encode("utf-8"))
        self.assertIn(["xdotool", "key", "--clearmodifiers", "ctrl+v"], cmds)
        # Scroll up (dy=-4) -> button 4, 4 ticks, labeled UP
        self.assertIn(["xdotool", "click", "--repeat", "4", "--delay", "40", "4"], cmds)
        self.assertTrue(any("dy=-4 UP" in r for r in out["results"]))


class TestGuiControllerAsync(unittest.IsolatedAsyncioTestCase):
    async def test_multi_action_batch_single_screenshot_and_single_action_compat(self) -> None:
        png_a = _make_png(1280, 720, (240, 240, 240))
        png_b = _make_png(1280, 720, (30, 80, 160))
        env = _FakeEnv(
            png_bytes=png_a,
            stdout=json.dumps({"ok": True, "results": ["#0:click->200", "#1:clear_field+type->200"], "key_mode": "keys_list"}),
        )
        ctrl = GuiController(env, "gui_desktop")  # type: ignore[arg-type]

        shot0 = await ctrl.screenshot()
        self.assertFalse(shot0.is_error)
        self.assertIn("POSITIVE dy = DOWN", shot0.text)
        # Native 1:1 resolution (1280x720 sent as 1280x720 with DEFAULT_GUI_MAX_SIDE=1280)
        self.assertIn("orig=1280x720, sent=1280x720", shot0.text)

        # Multi-action batch (5 primitive actions -> 1 action exec + 1 screenshot exec!)
        env.commands.clear()
        env.png_bytes = png_b
        res_batch = await ctrl.act(
            actions=[
                {"type": "click", "x": 200, "y": 150},
                {"type": "clear_field", "x": 300, "y": 200, "text": "1500000"},
                {"type": "click", "x": 400, "y": 250},
                {"type": "type", "text": "Đã duyệt"},
                {"type": "click", "x": 500, "y": 300},
            ],
            wait_after_ms=300,
        )
        self.assertFalse(res_batch.is_error, res_batch.text)
        self.assertEqual(len(env.commands), 2)  # 1 runner + 1 post-batch screenshot
        self.assertIs(res_batch.screen_changed, True)
        self.assertIn("pixel_diff_ratio=", res_batch.text)
        self.assertIn("roi_diff_ratio=", res_batch.text)
        self.assertIn("state_changing=True", res_batch.text)
        self.assertIn("last_click=(500,300)", res_batch.text)
        self.assertEqual(ctrl.last_click_xy, (500, 300))
        self.assertIsNotNone(ctrl.last_pixel_diff_ratio)
        self.assertGreater(ctrl.last_pixel_diff_ratio or 0.0, 0.2)
        self.assertIs(getattr(res_batch, "state_changing", None), True)
        self.assertIs(ctrl.last_action_metadata.get("state_changing"), True)

        # Verify preferred_key_mode was persisted from runner output to next call
        payload_next_check = _extract_runner_payload(env.commands[0][0])
        self.assertEqual(len(payload_next_check["actions"]), 5)

        # Backward-compatible single-action call via `action={...}` and unchanged screen warning
        env.commands.clear()
        res_single = await ctrl.act(action={"type": "click", "x": 510, "y": 310}, wait_after_ms=200)
        self.assertFalse(res_single.is_error)
        self.assertIs(res_single.screen_changed, False)
        self.assertIn("pixel_diff_ratio=0.0000", res_single.text)
        self.assertIn("roi_diff_ratio=0.0000", res_single.text)
        self.assertIn("red crosshair at (510,310)", res_single.text)
        payload2 = _extract_runner_payload(env.commands[0][0])
        self.assertEqual(payload2.get("preferred_key_mode"), "keys_list")

        # Backward-compatible single dict passed as `actions={...}` -> non-state-changing wait
        res_dict = await ctrl.act(actions={"type": "wait", "seconds": 0.1})
        self.assertFalse(res_dict.is_error)
        self.assertIs(getattr(res_dict, "state_changing", None), False)
        self.assertIn("state_changing=False", res_dict.text)

        # Red crosshair is visually drawn at exact native 1:1 coordinates (510, 310) on 1280x720
        returned_img = _decode_data_uri(res_single.image_data_uri or "")
        self.assertEqual(returned_img.size, (1280, 720))
        r, g, b = returned_img.getpixel((510, 310))
        self.assertGreater(r, 200)
        self.assertLess(g, 80)
        self.assertLess(b, 80)

    async def test_x11_native_1280x800_and_roi_detects_small_typing_edit(self) -> None:
        base_img = Image.new("RGB", (1280, 800), (245, 245, 245))
        buf0 = io.BytesIO()
        base_img.save(buf0, format="PNG")
        typed_img = base_img.copy()
        # Small 12x10 = 120px typing change inside field at (1100, 650)
        ImageDraw.Draw(typed_img).rectangle([1094, 645, 1105, 654], fill=(15, 15, 15))
        buf1 = io.BytesIO()
        typed_img.save(buf1, format="PNG")

        env = _FakeEnv(
            png_bytes=buf0.getvalue(),
            stdout=json.dumps({"ok": True, "results": ["#0:click->ok", "#1:type->ok"], "warnings": []}),
        )
        ctrl = GuiController(env, "gui_x11")  # type: ignore[arg-type]
        shot0 = await ctrl.screenshot()
        self.assertIn("orig=1280x800, sent=1280x800", shot0.text)

        env.commands.clear()
        env.png_bytes = buf1.getvalue()
        res = await ctrl.act(
            actions=[{"type": "type", "x": 1100, "y": 650, "text": "51,52"}],
            wait_after_ms=200,
        )
        self.assertFalse(res.is_error, res.text)
        # type(x, y, text) auto-expanded into [click, type]
        payload = _extract_runner_payload(env.commands[0][0])
        self.assertEqual(
            payload["actions"],
            [{"type": "click", "x": 1100, "y": 650}, {"type": "type", "text": "51,52"}],
        )
        # Dual-metric ROI catches small 120px edit even though global diff < 0.0002
        self.assertIs(res.screen_changed, True)
        self.assertIsNotNone(ctrl.last_roi_diff_ratio)
        self.assertGreaterEqual(ctrl.last_roi_diff_ratio or 0.0, ROI_CHANGED_FRAC_THRESHOLD)
        self.assertNotIn("WARNING: Screen unchanged", res.text)

        # Navigate is rejected cleanly on gui_x11
        res_nav = await ctrl.act(actions=[{"type": "navigate", "url": "http://erp.local:8080"}])
        self.assertTrue(res_nav.is_error)
        self.assertIn("gui_desktop", res_nav.text)

    async def test_gui_desktop_refuses_navigate_to_gui_api_server(self) -> None:
        png_a = _make_png(1280, 720, (240, 240, 240))
        env = _FakeEnv(
            png_bytes=png_a,
            stdout=json.dumps({"ok": True, "results": ["#0:navigate->200"], "key_mode": "keys_list"}),
        )
        ctrl = GuiController(env, "gui_desktop")  # type: ignore[arg-type]
        await ctrl.screenshot()
        env.commands.clear()

        for bad_url in ("http://gui.local:8000", "http://localhost:8000/"):
            res = await ctrl.act(actions=[{"type": "navigate", "url": bad_url}], wait_after_ms=100)
            self.assertTrue(res.is_error, bad_url)
            self.assertIn("desktop screenshot/action API server", res.text)
            self.assertEqual(env.commands, [], f"env.exec must not run for {bad_url}")

        res_ok = await ctrl.act(actions=[{"type": "navigate", "url": "http://erp.local:8080/erp?m=chi"}], wait_after_ms=100)
        self.assertFalse(res_ok.is_error, res_ok.text)
        self.assertEqual(len(env.commands), 2)

    async def test_desktop_navigate_and_ctrl_w_guard_metadata(self) -> None:
        png_a = _make_png(1280, 720, (240, 240, 240))
        png_b = _make_png(1280, 720, (200, 220, 240))
        env = _FakeEnv(
            png_bytes=png_a,
            stdout=json.dumps({"ok": True, "results": ["#0:navigate->200"], "key_mode": "keys_list"}),
        )
        ctrl = GuiController(env, "gui_desktop")  # type: ignore[arg-type]
        await ctrl.screenshot()

        env.commands.clear()
        env.png_bytes = png_b
        res_nav = await ctrl.act(
            actions=[{"type": "goto", "url": "erp.local:8080/admin/phieu-chi"}],
            wait_after_ms=200,
        )
        self.assertFalse(res_nav.is_error, res_nav.text)
        self.assertIs(getattr(res_nav, "state_changing", None), False)
        self.assertIn("state_changing=False", res_nav.text)
        payload = _extract_runner_payload(env.commands[0][0])
        self.assertEqual(
            payload["actions"],
            [{"type": "navigate", "url": "http://erp.local:8080/admin/phieu-chi"}],
        )

        # ctrl+w spam capped to 1 in batch + warning emitted + metadata updated
        env.commands.clear()
        env.stdout = json.dumps({"ok": True, "results": ["#0:key->200"], "key_mode": "keys_list"})
        res_cw = await ctrl.act(
            actions=[
                {"type": "key", "key": "ctrl+w"},
                {"type": "key", "key": "ctrl+w"},
                {"type": "key", "key": "ctrl+w"},
            ],
            wait_after_ms=100,
        )
        payload_cw = _extract_runner_payload(env.commands[0][0])
        self.assertEqual(payload_cw["actions"], [{"type": "key", "keys": ["ctrl", "w"]}])
        self.assertIn("Capped ctrl+w", res_cw.text)
        self.assertTrue(getattr(res_cw, "gui_metadata", {}).get("ctrl_w_capped"))
        self.assertEqual(getattr(res_cw, "gui_metadata", {}).get("ctrl_w_count"), 1)

        # Second turn with ctrl+w triggers repeated ctrl+w warning
        res_cw2 = await ctrl.act(actions=[{"type": "key", "key": "ctrl+w"}], wait_after_ms=100)
        self.assertIn("Repeated ctrl+w", res_cw2.text)
        self.assertEqual(getattr(res_cw2, "gui_metadata", {}).get("ctrl_w_count"), 2)


class TestProbeScreenOnlyAndModes(unittest.IsolatedAsyncioTestCase):
    def test_probe_script_never_touches_backend_endpoints(self) -> None:
        self.assertNotIn("http://", _PROBE_SCRIPT)
        self.assertNotIn("https://", _PROBE_SCRIPT)
        self.assertNotIn("urllib", _PROBE_SCRIPT)
        self.assertNotIn("gui.local", _PROBE_SCRIPT)
        self.assertNotIn("erp.local", _PROBE_SCRIPT)
        self.assertNotIn("mail.local", _PROBE_SCRIPT)
        self.assertLessEqual(PROBE_TIMEOUT_SEC, 20)

    async def test_probe_gui_modes_and_screen_only_summary(self) -> None:
        for mode, token, expect_policy in (
            ("gui_desktop", True, True),
            ("gui_x11", False, True),
            ("none", False, False),
        ):
            payload = json.dumps(
                {
                    "gui_mode": mode,
                    "has_session_cookie": False,
                    "has_gui_token": token,
                    "entries": ["/app/files/ (2 files: 2 .pdf)"],
                    "available_tools": ["python3", "xdotool", "import", "py:PIL"],
                }
            )
            env = _FakeEnv(stdout=payload)
            probe = await probe_environment(env)  # type: ignore[arg-type]
            self.assertEqual(probe.gui_mode, mode)
            self.assertLessEqual(len(probe.summary_text), MAX_SUMMARY_CHARS)
            self.assertIn("/app/files/", probe.summary_text)
            if expect_policy:
                self.assertIn("SCREEN-ONLY", probe.summary_text)
            else:
                self.assertNotIn("SCREEN-ONLY", probe.summary_text)

    async def test_probe_accepts_legacy_app_tree_field(self) -> None:
        payload = json.dumps(
            {
                "gui_mode": "gui_x11",
                "has_session_cookie": True,
                "has_gui_token": False,
                "app_tree": "/app/notes.txt (120B)",
                "available_tools": ["python3"],
            }
        )
        env = _FakeEnv(stdout=payload)
        probe = await probe_environment(env)  # type: ignore[arg-type]
        self.assertEqual(probe.app_tree, "/app/notes.txt (120B)")
        self.assertIn("/app/notes.txt (120B)", probe.summary_text)


if __name__ == "__main__":
    unittest.main()
