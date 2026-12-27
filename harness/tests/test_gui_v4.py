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

from PIL import Image

from harness.gui import (
    ACTION_ALIASES,
    DEFAULT_GUI_MAX_SIDE,
    GUI_DESKTOP_MAX_SCROLL_DELTA,
    MAX_ACTIONS_PER_CALL,
    RECOMMENDED_MAX_BATCH_ACTIONS,
    VALID_ACTION_TYPES,
    GuiController,
    _DESKTOP_ACTION_RUNNER,
    _X11_ACTION_RUNNER,
    _normalize_action_list,
    _unpack_xy_pairs,
    compute_pixel_diff_ratio,
    draw_coordinate_grid,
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
        self.assertEqual(DEFAULT_GUI_MAX_SIDE, 1024)
        self.assertEqual(GUI_DESKTOP_MAX_SCROLL_DELTA, 10)
        for required in ("click", "double_click", "triple_click", "clear_field", "drag", "type", "key", "scroll", "wait"):
            self.assertIn(required, VALID_ACTION_TYPES)
        for alias in ("left_click", "right_click", "middle_click", "clear", "clear_input", "clear_text"):
            self.assertIn(alias, ACTION_ALIASES)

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

    def test_pixel_diff_ratio_and_red_crosshair_grid(self) -> None:
        img_a = Image.new("RGB", (600, 400), (240, 240, 240))
        img_b = Image.new("RGB", (600, 400), (240, 240, 240))
        img_c = Image.new("RGB", (600, 400), (20, 40, 180))
        self.assertEqual(compute_pixel_diff_ratio(img_a, img_b), 0.0)
        diff_ac = compute_pixel_diff_ratio(img_a, img_c)
        self.assertGreater(diff_ac, 0.5)
        self.assertLessEqual(diff_ac, 1.0)

        # Draw grid with red crosshair at (250, 180)
        gridded = draw_coordinate_grid(img_a, orig_size=(600, 400), last_click_xy=(250, 180))
        r, g, b = gridded.getpixel((250, 180))
        self.assertGreater(r, 200)
        self.assertLess(g, 80)
        self.assertLess(b, 80)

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
        # Verify clear_field sent double_click -> click -> keys -> type
        types = [b["type"] for b in seen_bodies]
        self.assertIn("double_click", types)
        self.assertIn("click", types)
        self.assertIn("key", types)
        self.assertIn("type", types)
        self.assertTrue(any(b.get("text") == "Cập nhật 500.000" for b in seen_bodies))
        # Verify scroll clamped dy=42 -> 10 before POSTing and fell back to direction/amount
        scroll_posts = [b for b in seen_bodies if b.get("type") == "scroll"]
        self.assertEqual(scroll_posts[0]["dy"], 10)
        self.assertEqual(scroll_posts[1]["direction"], "down")
        self.assertEqual(scroll_posts[1]["amount"], 10)
        self.assertTrue(any("dy=+10 DOWN" in r for r in out["results"]))

    def test_x11_runner_atomic_clear_field_with_vietnamese_clipboard(self) -> None:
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
        # Atomic clear_field sequence: mousemove -> click --repeat 3 -> BackSpace/Home/shift+End/BackSpace/ctrl+slash/BackSpace -> xsel + ctrl+v
        self.assertIn(["xdotool", "mousemove", "420", "280"], cmds)
        self.assertIn(["xdotool", "click", "--repeat", "3", "--delay", "60", "1"], cmds)
        clear_key_cmd = [
            "xdotool",
            "key", "--clearmodifiers", "BackSpace",
            "key", "--clearmodifiers", "Home",
            "key", "--clearmodifiers", "shift+End",
            "key", "--clearmodifiers", "BackSpace",
            "key", "--clearmodifiers", "ctrl+slash",
            "key", "--clearmodifiers", "BackSpace",
        ]
        self.assertIn(clear_key_cmd, cmds)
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
        self.assertIn("last_click=(500,300)", res_batch.text)
        self.assertEqual(ctrl.last_click_xy, (500, 300))
        self.assertIsNotNone(ctrl.last_pixel_diff_ratio)
        self.assertGreater(ctrl.last_pixel_diff_ratio or 0.0, 0.2)

        # Verify preferred_key_mode was persisted from runner output to next call
        payload_next_check = _extract_runner_payload(env.commands[0][0])
        self.assertEqual(len(payload_next_check["actions"]), 5)

        # Backward-compatible single-action call via `action={...}` and unchanged screen warning
        env.commands.clear()
        res_single = await ctrl.act(action={"type": "click", "x": 510, "y": 310}, wait_after_ms=200)
        self.assertFalse(res_single.is_error)
        self.assertIs(res_single.screen_changed, False)
        self.assertIn("pixel_diff_ratio=0.0000", res_single.text)
        self.assertIn("red crosshair at (510,310)", res_single.text)
        payload2 = _extract_runner_payload(env.commands[0][0])
        self.assertEqual(payload2.get("preferred_key_mode"), "keys_list")

        # Backward-compatible single dict passed as `actions={...}`
        res_dict = await ctrl.act(actions={"type": "wait", "seconds": 0.1})
        self.assertFalse(res_dict.is_error)

        # Red crosshair is visually drawn on returned screenshot
        returned_img = _decode_data_uri(res_single.image_data_uri or "")
        # Original 1280x720 scaled to max_side=1024 -> 1024x576; (510,310) -> (408, 248)
        px = int(round(510 * (returned_img.width / 1280.0)))
        py = int(round(310 * (returned_img.height / 720.0)))
        r, g, b = returned_img.getpixel((px, py))
        self.assertGreater(r, 200)
        self.assertLess(g, 80)
        self.assertLess(b, 80)


class TestProbeScreenOnlyAndModes(unittest.IsolatedAsyncioTestCase):
    def test_probe_script_never_touches_backend_endpoints(self) -> None:
        self.assertNotIn("http://", _PROBE_SCRIPT)
        self.assertNotIn("https://", _PROBE_SCRIPT)
        self.assertNotIn("urllib", _PROBE_SCRIPT)
        self.assertNotIn("gui.local", _PROBE_SCRIPT)
        self.assertNotIn("erp.local", _PROBE_SCRIPT)
        self.assertNotIn("mail.local", _PROBE_SCRIPT)
        self.assertLessEqual(PROBE_TIMEOUT_SEC, 15)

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
