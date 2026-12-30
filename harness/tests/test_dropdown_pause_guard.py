"""Pure unittest suite for the general GUI dropdown auto-pause guard."""
from __future__ import annotations

import base64
import io
import json
import re
import shlex
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

from harness.graph import GUI_SYSTEM_ADDENDUM
from harness.gui import _DROPDOWN_PAUSE_NOTICE, GuiController, _apply_dropdown_pause_guard


def _make_png_bytes(color: tuple[int, int, int] = (240, 240, 240), size: tuple[int, int] = (1280, 720)) -> bytes:
    img = Image.new("RGB", size, color)
    ImageDraw.Draw(img).rectangle([10, 10, 50, 50], fill=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _extract_runner_payload(cmd: str) -> dict:
    m = re.search(r"ACTIONS_B64=(\S+)", cmd)
    assert m is not None, f"ACTIONS_B64 missing in cmd: {cmd[:120]}"
    raw = shlex.split(m.group(1))[0]
    return json.loads(base64.b64decode(raw).decode("utf-8"))


class _FakeExecEnv:
    def __init__(self, stdout: str = "") -> None:
        self.stdout = stdout or json.dumps({"ok": True, "results": ["ok"], "warnings": []})
        self.png_bytes = _make_png_bytes()
        self.commands: list[tuple[str, int]] = []

    async def exec(self, command: str, timeout_sec: int = 60, **_kwargs):
        self.commands.append((command, timeout_sec))
        return SimpleNamespace(stdout=self.stdout, stderr="", return_code=0)

    async def download_file(self, source_path: str, target_path: Path) -> None:
        if source_path == "/tmp/_harness_gui.png":
            Path(target_path).write_bytes(self.png_bytes)
            return
        raise FileNotFoundError(source_path)


class TestDropdownPauseGuardUnit(unittest.TestCase):
    def test_pauses_after_down_return_before_trailing_click(self) -> None:
        actions = [
            {"type": "click", "x": 1075, "y": 150},
            {"type": "key", "keys": ["down"]},
            {"type": "key", "keys": ["enter"]},
            {"type": "click", "x": 1075, "y": 182},
        ]
        guarded, warnings, paused = _apply_dropdown_pause_guard(actions)
        self.assertTrue(paused)
        self.assertEqual(guarded, actions[:3])
        self.assertEqual(warnings, [_DROPDOWN_PAUSE_NOTICE])

    def test_pauses_multi_key_nav_with_waits_and_click_variants(self) -> None:
        actions = [
            {"type": "click", "x": 500, "y": 200},
            {"type": "key", "keys": ["down"]},
            {"type": "key", "keys": ["down"]},
            {"type": "key", "keys": ["up"]},
            {"type": "wait", "seconds": 0.2},
            {"type": "key", "keys": ["enter"]},
            {"type": "wait", "seconds": 0.2},
            {"type": "click", "x": 600, "y": 300},
        ]
        guarded, warnings, paused = _apply_dropdown_pause_guard(actions)
        self.assertTrue(paused)
        self.assertEqual(guarded, actions[:6])
        self.assertEqual(warnings, [_DROPDOWN_PAUSE_NOTICE])

        for trailing_type in ("double_click", "triple_click"):
            acts = [
                {"type": "key", "keys": ["up"]},
                {"type": "key", "keys": ["enter"]},
                {"type": trailing_type, "x": 100, "y": 200},
            ]
            g, w, p = _apply_dropdown_pause_guard(acts)
            self.assertTrue(p, trailing_type)
            self.assertEqual(g, acts[:2])
            self.assertEqual(w, [_DROPDOWN_PAUSE_NOTICE])

    def test_pauses_when_home_or_end_follows_down_nav(self) -> None:
        actions = [
            {"type": "key", "keys": ["down"]},
            {"type": "key", "keys": ["end"]},
            {"type": "key", "keys": ["enter"]},
            {"type": "click", "x": 200, "y": 200},
        ]
        guarded, warnings, paused = _apply_dropdown_pause_guard(actions)
        self.assertTrue(paused)
        self.assertEqual(guarded, actions[:3])
        self.assertEqual(warnings, [_DROPDOWN_PAUSE_NOTICE])

    def test_leaves_non_matching_batches_untouched(self) -> None:
        cases = [
            # No trailing click
            [
                {"type": "clear_field", "x": 10, "y": 20, "text": "x"},
                {"type": "click", "x": 100, "y": 150},
                {"type": "key", "keys": ["down"]},
                {"type": "key", "keys": ["enter"]},
            ],
            # Only wait after enter
            [
                {"type": "click", "x": 100, "y": 150},
                {"type": "key", "keys": ["down"]},
                {"type": "key", "keys": ["enter"]},
                {"type": "wait", "seconds": 0.5},
            ],
            # Typing + enter + next click (not dropdown nav)
            [
                {"type": "click", "x": 100, "y": 150},
                {"type": "type", "text": "abc"},
                {"type": "key", "keys": ["enter"]},
                {"type": "click", "x": 200, "y": 200},
            ],
            # Click breaks down -> enter sequence
            [
                {"type": "key", "keys": ["down"]},
                {"type": "click", "x": 50, "y": 50},
                {"type": "key", "keys": ["enter"]},
                {"type": "click", "x": 200, "y": 200},
            ],
            # Modifier combo ctrl+down
            [
                {"type": "key", "keys": ["ctrl", "down"]},
                {"type": "key", "keys": ["enter"]},
                {"type": "click", "x": 200, "y": 200},
            ],
        ]
        for acts in cases:
            guarded, warnings, paused = _apply_dropdown_pause_guard(acts)
            self.assertFalse(paused, f"Unexpected pause for {acts}")
            self.assertEqual(guarded, acts)
            self.assertEqual(warnings, [])

    def test_gui_system_addendum_forbids_combining_dropdown_and_submit(self) -> None:
        self.assertIn(
            "NEVER combine `Down`/`Up` + `Return` with a trailing `click(Submit/Approve/Reject)`",
            GUI_SYSTEM_ADDENDUM,
        )


class TestDropdownPauseGuardController(unittest.IsolatedAsyncioTestCase):
    async def test_x11_and_desktop_pause_drop_trailing_click_and_preserve_last_click_xy(self) -> None:
        for mode in ("gui_x11", "gui_desktop"):
            env = _FakeExecEnv()
            ctrl = GuiController(env, mode)  # type: ignore[arg-type]

            res = await ctrl.act(
                actions=[
                    {"type": "click", "x": 1075, "y": 150},
                    {"type": "key", "key": "Down"},
                    {"type": "key", "key": "Return"},
                    {"type": "click", "x": 1075, "y": 182},
                ]
            )
            self.assertFalse(res.is_error)
            payload = _extract_runner_payload(env.commands[0][0])
            self.assertEqual(len(payload["actions"]), 3)
            self.assertEqual(payload["actions"][0]["type"], "click")
            self.assertEqual((payload["actions"][0]["x"], payload["actions"][0]["y"]), (1075, 150))
            self.assertEqual(payload["actions"][1], {"type": "key", "keys": ["down"]})
            self.assertEqual(payload["actions"][2], {"type": "key", "keys": ["enter"]})
            self.assertIn(_DROPDOWN_PAUSE_NOTICE, res.text)
            self.assertTrue(getattr(res, "gui_metadata")["dropdown_paused"])
            self.assertEqual(ctrl._last_click_xy, (1075, 150))

            # Normal batch without trailing click after Return -> not paused
            env.commands.clear()
            res_ok = await ctrl.act(
                actions=[
                    {"type": "click", "x": 1075, "y": 150},
                    {"type": "key", "key": "Down"},
                    {"type": "key", "key": "Return"},
                ]
            )
            self.assertFalse(res_ok.is_error)
            self.assertNotIn(_DROPDOWN_PAUSE_NOTICE, res_ok.text)
            self.assertFalse(getattr(res_ok, "gui_metadata")["dropdown_paused"])


if __name__ == "__main__":
    unittest.main()
