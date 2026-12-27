"""Unit tests for st_osv.gui_executor (ST-OSV v2)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from harbor.environments.base import ExecResult
from PIL import Image, ImageDraw

from st_osv.gui_executor import (
    ALLOWED_GUI_HTTP_PATHS,
    GUI_HTTP_MAX_SCROLL_DELTA,
    GUI_HTTP_TOKEN_PATH,
    OCR_MIN_REMAINING_SECONDS,
    PRO_IMAGE_MAX_DIM,
    SWIFT_IMAGE_MAX_DIM,
    SWIFT_PREV_IMAGE_MAX_DIM,
    SWIFT_TIMEOUT_SECONDS,
    ScreenDriver,
    _PRO_CHECKPOINT_SYSTEM_PROMPT,
    _REACT_SYSTEM_PROMPT,
    _extract_required_output_files,
    _maybe_ocr_screenshot,
    crop_zoom,
    draw_coordinate_grid,
    enforce_image_window,
    pixel_diff_ratio,
    run_gui_stage,
    safe_eval_math,
    to_data_uri,
    validate_gui_http_url,
)
from st_osv.types import (
    CaseDossier,
    DecisionContract,
    LLMResponse,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)


def _make_png(
    path: Path,
    size: tuple[int, int] = (320, 200),
    color: tuple[int, int, int] = (240, 240, 240),
    rect: tuple[int, int, int, int] | None = None,
    rect_color: tuple[int, int, int] = (20, 90, 200),
) -> Path:
    img = Image.new("RGB", size, color)
    if rect is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle(rect, fill=rect_color)
    img.save(path, format="PNG")
    return path


def _make_probe(surface: SurfaceMode) -> ProbeReport:
    return ProbeReport(
        surface=surface,
        has_gui_token=(surface == SurfaceMode.GUI_HTTP),
        gui_url="http://gui.local:8000" if surface == SurfaceMode.GUI_HTTP else None,
        display=":99" if surface == SurfaceMode.GUI_X11 else None,
        has_session=False,
        service_urls=[],
        readonly_hashes={},
        files_tree=[],
        extracted_texts={},
        scanned_pdfs=[],
        image_files=[],
        xlsx_previews={},
        available_tools=["curl", "xdotool", "import"],
        raw_summary="test",
    )


def _make_dossier() -> CaseDossier:
    return CaseDossier(
        task_summary="Review pending orders via GUI",
        rules=["Approve valid orders", "Reject expired orders"],
        exceptions=[],
        reason_code_priority=["EXPIRED", "INVALID"],
        scope_constraints=["status == pending"],
        output_requirements=[],
        visual_findings=[],
        web_findings={},
        ambiguities=[],
        is_read_only_app=False,
        high_complexity=False,
    )


def _make_contract() -> DecisionContract:
    return DecisionContract(
        scope_filter="status == pending",
        rules_ordered=["Check expiry", "Approve valid"],
        reason_code_priority=["EXPIRED"],
        output_specs=[],
        assertions=["all pending reviewed"],
        execution_steps=["Inspect", "Compute", "Apply"],
        is_read_only_app=False,
        mutation_policy="Approve/Reject via UI buttons only",
    )


def _dummy_llm_response(tier: ModelTier) -> LLMResponse:
    return LLMResponse(
        model=f"mock/{tier.value}",
        response_id="resp_1",
        content="{}",
        reasoning_content=None,
        tool_calls=[],
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
    )


def _count_images(messages: list[dict[str, Any]]) -> tuple[int, int]:
    total = 0
    in_system = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    total += 1
                    if msg.get("role") == "system":
                        in_system += 1
    return total, in_system


def _user_text(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    chunks.append(str(part.get("text", "")))
    return "\n".join(chunks)


def _user_image_sizes(messages: list[dict[str, Any]]) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                url = str(part.get("image_url", {}).get("url", ""))
                prefix = "data:image/png;base64,"
                if url.startswith(prefix):
                    raw = base64.b64decode(url[len(prefix):])
                    with Image.open(io.BytesIO(raw)) as im:
                        sizes.append(im.size)
    return sizes


class FakeEnvironment:
    def __init__(self, screens: list[Path], fail_first_import: bool = False) -> None:
        self.screens = list(screens)
        self.screen_idx = 0
        self.fail_first_import = fail_first_import
        self.commands: list[str] = []
        self.uploaded: list[tuple[Path, str]] = []
        self.downloaded: list[tuple[str, Path]] = []

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        self.commands.append(command)
        if self.fail_first_import and "import -window root" in command:
            self.fail_first_import = False
            return ExecResult(stdout="", stderr="unable to open X server `:99'", return_code=1)
        return ExecResult(stdout='{"ok": true}', stderr="", return_code=0)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        src = self.screens[min(self.screen_idx, len(self.screens) - 1)]
        self.screen_idx += 1
        target.write_bytes(src.read_bytes())
        self.downloaded.append((source_path, target))

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploaded.append((Path(source_path), target_path))


class FakeGateway:
    def __init__(self, script: list[dict[str, Any]], remaining: float = 400.0) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.remaining = remaining

    def seconds_remaining(self) -> float:
        return self.remaining

    async def complete_json(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout_override: float | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        total_imgs, sys_imgs = _count_images(messages)
        self.calls.append(
            {
                "tier": tier,
                "stage": stage,
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "timeout_override": timeout_override,
                "total_images": total_imgs,
                "system_images": sys_imgs,
                "messages": messages,
            }
        )
        if not self.script:
            raise AssertionError(f"Unexpected extra LLM call: stage={stage}, tier={tier}")
        return self.script.pop(0), _dummy_llm_response(tier)


class TestPillowAndMathHelpers(unittest.TestCase):
    def test_draw_coordinate_grid_preserves_size_and_draws_crosshair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = _make_png(Path(tmp) / "src.png", size=(300, 200), color=(255, 255, 255))
            plain_grid = Path(tmp) / "grid.png"
            crosshair_grid = Path(tmp) / "grid_cross.png"
            draw_coordinate_grid(src, plain_grid, step=100, minor_step=50)
            draw_coordinate_grid(
                src, crosshair_grid, step=100, minor_step=50, last_click_xy=(150, 100)
            )
            with Image.open(plain_grid) as im1, Image.open(crosshair_grid) as im2:
                self.assertEqual(im1.size, (300, 200))
                self.assertEqual(im2.size, (300, 200))
            self.assertGreater(pixel_diff_ratio(src, plain_grid), 0.0)
            self.assertGreater(pixel_diff_ratio(plain_grid, crosshair_grid), 0.0)
            # Edge coordinate should not crash or resize
            edge_grid = Path(tmp) / "grid_edge.png"
            draw_coordinate_grid(src, edge_grid, last_click_xy=(299, 199))
            with Image.open(edge_grid) as im3:
                self.assertEqual(im3.size, (300, 200))

    def test_crop_zoom_clamps_and_scales(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = _make_png(Path(tmp) / "src.png", size=(200, 120), color=(50, 100, 150))
            out = Path(tmp) / "zoom.png"
            crop_zoom(src, out, (-10, 20, 90, 70), scale=2.0)
            with Image.open(out) as im:
                self.assertEqual(im.size, (180, 100))

    def test_pixel_diff_ratio_exact_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = _make_png(Path(tmp) / "a.png", size=(100, 100), color=(0, 0, 0))
            b = _make_png(Path(tmp) / "b.png", size=(100, 100), color=(0, 0, 0))
            c = _make_png(Path(tmp) / "c.png", size=(100, 100), color=(255, 255, 255))
            d = _make_png(
                Path(tmp) / "d.png",
                size=(100, 100),
                color=(0, 0, 0),
                rect=(0, 0, 49, 99),
                rect_color=(255, 255, 255),
            )
            self.assertAlmostEqual(pixel_diff_ratio(a, b), 0.0, places=6)
            self.assertAlmostEqual(pixel_diff_ratio(a, c), 1.0, places=6)
            self.assertAlmostEqual(pixel_diff_ratio(a, d), 0.5, places=6)

    def test_to_data_uri_downscales(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = _make_png(Path(tmp) / "big.png", size=(1600, 800))
            uri = to_data_uri(src, max_dim=800)
            self.assertTrue(uri.startswith("data:image/png;base64,"))

    def test_safe_eval_math_allows_arithmetic_and_blocks_unsafe(self) -> None:
        self.assertEqual(safe_eval_math("125000 + 340000"), 465000)
        self.assertAlmostEqual(safe_eval_math("round(sum([10, 20, 35]) / 3, 2)"), 21.67)
        self.assertEqual(safe_eval_math("max(4, 19, -2) - min(3, 8)"), 16)
        self.assertEqual(safe_eval_math("abs(-42) // 5 + int(2.9)"), 10)
        self.assertEqual(safe_eval_math("float(3) ** 2"), 9.0)

        for unsafe in (
            "__import__('os').system('id')",
            "open('/etc/passwd').read()",
            "(1).__class__.__base__",
            "eval('1+1')",
            "lambda x: x + 1",
            "9 ** 999",
            "round(1.234, ndigits=2)",
            "True + 1",
            "'abc' * 3",
            "",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject: {unsafe}"):
                safe_eval_math(unsafe)


class TestScreenDriver(unittest.IsolatedAsyncioTestCase):
    def test_rejects_non_gui_surfaces(self) -> None:
        env = FakeEnvironment([])
        for surface in (SurfaceMode.CLI_FILES, SurfaceMode.HTTP_WEB):
            with self.assertRaises(ValueError):
                ScreenDriver(env, surface)

    def test_http_endpoint_allowlist(self) -> None:
        self.assertEqual(ALLOWED_GUI_HTTP_PATHS, frozenset({"/v1/screenshot", "/v1/action"}))
        self.assertEqual(
            validate_gui_http_url("http://gui.local:8000", "/v1/screenshot"),
            "http://gui.local:8000/v1/screenshot",
        )
        self.assertEqual(
            validate_gui_http_url("http://gui.local:8000/", "/v1/action"),
            "http://gui.local:8000/v1/action",
        )
        for bad in ("/api/orders", "/admin", "/v1/state", "/v1/orders/1"):
            with self.assertRaises(ValueError):
                validate_gui_http_url("http://gui.local:8000", bad)

    def test_gui_http_curl_commands(self) -> None:
        env = FakeEnvironment([])
        drv = ScreenDriver(env, SurfaceMode.GUI_HTTP, gui_url="http://gui.local:8000")
        sc_cmd = drv.build_http_screenshot_command("/tmp/work/screen.png")
        self.assertIn(GUI_HTTP_TOKEN_PATH, sc_cmd)
        self.assertIn("http://gui.local:8000/v1/screenshot", sc_cmd)
        self.assertNotIn("/api/", sc_cmd)

        act_cmd = drv.build_http_action_command({"type": "click", "x": 5000, "y": -10})
        self.assertIn(GUI_HTTP_TOKEN_PATH, act_cmd)
        self.assertIn("http://gui.local:8000/v1/action", act_cmd)
        self.assertIn('"x": 1279', act_cmd)
        self.assertIn('"y": 0', act_cmd)

    def test_normalize_action_supports_coordinate_aliases(self) -> None:
        env = FakeEnvironment([])
        drv = ScreenDriver(env, SurfaceMode.GUI_HTTP, gui_url="http://gui.local:8000")

        norm_click = drv.normalize_action({"type": "click", "coordinate": [270, 283]})
        self.assertEqual(norm_click, {"type": "click", "x": 270, "y": 283, "button": "left"})
        http_cmd = drv.build_http_action_command({"type": "click", "coordinate": [270, 283]})
        self.assertIn('"x": 270', http_cmd)
        self.assertIn('"y": 283', http_cmd)

        self.assertEqual(
            drv.normalize_action({"type": "double_click", "coordinates": [1500, -4]}),
            {"type": "double_click", "x": 1279, "y": 0, "button": "left"},
        )
        self.assertEqual(
            drv.normalize_action({"type": "click", "point": [120, 340]}),
            {"type": "click", "x": 120, "y": 340, "button": "left"},
        )
        self.assertEqual(
            drv.normalize_action({"type": "click", "pos": {"x": 88, "y": 99}}),
            {"type": "click", "x": 88, "y": 99, "button": "left"},
        )
        self.assertEqual(
            drv.normalize_action(
                {"type": "drag", "start_coordinate": [10, 20], "end_coordinate": [300, 400]}
            ),
            {"type": "drag", "x": 10, "y": 20, "to_x": 300, "to_y": 400},
        )
        self.assertEqual(
            drv.normalize_action({"type": "scroll", "coordinate": [500, 300], "dy": 5}),
            {"type": "scroll", "x": 500, "y": 300, "dy": 5},
        )
        # Vertical scroll must NOT emit "dx": 0; horizontal scroll omits "dy": 0
        self.assertNotIn("dx", drv.normalize_action({"type": "scroll", "x": 100, "y": 200, "dy": 4}))
        self.assertEqual(
            drv.normalize_action({"type": "scroll", "x": 100, "y": 200, "dx": -3, "dy": 0}),
            {"type": "scroll", "x": 100, "y": 200, "dx": -3},
        )
        scroll_cmd = drv.build_http_action_command({"type": "scroll", "x": 500, "y": 300, "dy": 4})
        self.assertIn('"dy": 4', scroll_cmd)
        self.assertNotIn('"dx"', scroll_cmd)

    async def test_gui_http_scroll_direction_and_key_fallbacks(self) -> None:
        class ScrollFallbackEnv(FakeEnvironment):
            def __init__(self, fail_direction: bool = False) -> None:
                super().__init__([])
                self.fail_direction = fail_direction

            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
                user: str | int | None = None,
            ) -> ExecResult:
                self.commands.append(command)
                if '"dy":' in command:
                    return ExecResult(stdout="", stderr="HTTP 400", return_code=22)
                if self.fail_direction and '"direction":' in command:
                    return ExecResult(stdout="", stderr="HTTP 400", return_code=22)
                return ExecResult(stdout='{"ok": true}', stderr="", return_code=0)

        env1 = ScrollFallbackEnv(fail_direction=False)
        drv1 = ScreenDriver(env1, SurfaceMode.GUI_HTTP, gui_url="http://gui.local:8000")
        res1 = await drv1.act({"type": "scroll", "x": 500, "y": 300, "dy": 4})
        self.assertIn("direction_fallback", res1)
        self.assertIn('"direction": "down"', env1.commands[1])
        self.assertIn('"amount": 4', env1.commands[1])
        self.assertNotIn('"dx"', env1.commands[0])

        env2 = ScrollFallbackEnv(fail_direction=True)
        drv2 = ScreenDriver(env2, SurfaceMode.GUI_HTTP, gui_url="http://gui.local:8000")
        res2 = await drv2.act({"type": "scroll", "x": 500, "y": 300, "dy": -3})
        self.assertIn("key_fallback:Page_Up", res2)
        self.assertIn('"key": "Page_Up"', env2.commands[2])

    def test_gui_x11_xdotool_translations_and_clamping(self) -> None:
        env = FakeEnvironment([])
        drv = ScreenDriver(env, SurfaceMode.GUI_X11, display=":99")

        self.assertEqual(
            drv.build_xdotool_command({"type": "click", "x": 2000, "y": -5}),
            "DISPLAY=:99 xdotool mousemove --sync 1279 0 click 1",
        )
        self.assertEqual(
            drv.build_xdotool_command({"type": "double_click", "x": 100, "y": 200}),
            "DISPLAY=:99 xdotool mousemove --sync 100 200 click --repeat 2 --delay 80 1",
        )
        self.assertEqual(
            drv.build_xdotool_command(
                {"type": "drag", "x": 10, "y": 20, "to_x": 9999, "to_y": 9999}
            ),
            "DISPLAY=:99 xdotool mousemove --sync 10 20 mousedown 1 mousemove --sync 1279 799 mouseup 1",
        )
        self.assertEqual(
            drv.build_xdotool_command({"type": "key", "key": "enter"}),
            "DISPLAY=:99 xdotool key --clearmodifiers Return",
        )
        self.assertEqual(
            drv.build_xdotool_command({"type": "key", "key": "esc"}),
            "DISPLAY=:99 xdotool key --clearmodifiers Escape",
        )
        self.assertEqual(
            drv.build_xdotool_command({"type": "key", "key": "ctrl+a"}),
            "DISPLAY=:99 xdotool key --clearmodifiers ctrl+a",
        )
        self.assertIn(
            "click --repeat 4 --delay 30 5",
            drv.build_xdotool_command({"type": "scroll", "x": 500, "y": 400, "dy": 4}),
        )
        self.assertEqual(
            drv.build_xdotool_command({"type": "wait", "seconds": 1.5}),
            "sleep 1.50",
        )
        tricky = "Nguyễn Văn A; rm -rf / --flag"
        type_cmd = drv.build_xdotool_command({"type": "type", "text": tricky})
        self.assertIn("xdotool type --clearmodifiers --delay 20 -- '", type_cmd)
        self.assertIn(tricky, type_cmd)

    async def test_x11_screenshot_auto_recovers_xvfb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            png = _make_png(Path(tmp) / "screen.png", size=(1280, 800))
            env = FakeEnvironment([png], fail_first_import=True)
            drv = ScreenDriver(env, SurfaceMode.GUI_X11, display=":99")
            out = Path(tmp) / "captured.png"
            await drv.screenshot(out)
            self.assertTrue(out.exists())
            self.assertTrue(any("Xvfb :99 -screen 0 1280x800x24" in c for c in env.commands))

    async def test_x11_vietnamese_clipboard_fallback(self) -> None:
        class FailTypeEnv(FakeEnvironment):
            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
                user: str | int | None = None,
            ) -> ExecResult:
                self.commands.append(command)
                if "xdotool type" in command:
                    return ExecResult(stdout="", stderr="keysym error", return_code=1)
                return ExecResult(stdout="", stderr="", return_code=0)

        env = FailTypeEnv([])
        drv = ScreenDriver(env, SurfaceMode.GUI_X11, display=":99")
        res = await drv.act({"type": "type", "text": "Hồ sơ hợp lệ"})
        self.assertIn("clipboard_fallback", res)
        self.assertTrue(any("xclip -selection clipboard" in c for c in env.commands))


class TestRunGuiStageV2(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_cli_and_http_web_surfaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeEnvironment([])
            gw = FakeGateway([])
            for surface in (SurfaceMode.CLI_FILES, SurfaceMode.HTTP_WEB):
                with self.assertRaises(ValueError):
                    await run_gui_stage(
                        env,
                        "test",
                        _make_probe(surface),
                        _make_dossier(),
                        _make_contract(),
                        gw,
                        Path(tmp),
                    )

    async def test_enforce_image_window(self) -> None:
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "sys"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BAD"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,1"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,2"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,3"}},
                ],
            },
        ]
        cleaned = enforce_image_window(messages, max_images=2)
        total, in_sys = _count_images(cleaned)
        self.assertEqual(in_sys, 0)
        self.assertEqual(total, 2)
        urls = [p["image_url"]["url"] for p in cleaned[1]["content"] if p.get("type") == "image_url"]
        self.assertEqual(urls, ["data:image/png;base64,2", "data:image/png;base64,3"])

    async def test_adaptive_batching_compute_pro_checkpoint_and_stuck_zoom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(
                tmp_path / "s1.png",
                size=(1280, 720),
                color=(240, 240, 240),
                rect=(100, 100, 250, 160),
            )
            s_stuck = _make_png(tmp_path / "s_stuck.png", size=(1280, 720), color=(230, 230, 230))
            s_fixed = _make_png(
                tmp_path / "s_fixed.png",
                size=(1280, 720),
                color=(230, 230, 230),
                rect=(400, 200, 900, 520),
                rect_color=(20, 180, 80),
            )

            # step 1 before=s1, after=s_stuck (diff>0, stuck=0)
            # step 2 after=s_stuck (diff=0, stuck=1)
            # step 3 after=s_stuck (diff=0, stuck=2 -> triggers PRO stuck zoom at step 4!)
            # step 4 (PRO stuck) after=s_fixed (diff>0, stuck=0)
            # step 5 checkpoint -> approves save + completes
            # confirm -> s_fixed
            env = FakeEnvironment([s1, s_stuck, s_stuck, s_stuck, s_fixed, s_fixed])

            script = [
                # Step 1 (SWIFT): multi-action batch (4 actions) + compute expression
                {
                    "observation": "Filling amount field with batch",
                    "notes_update": {"items": [{"item_id": "PC-1", "data": {"a": 100, "b": 250}}]},
                    "compute": "100000 + 250000",
                    "request_pro_check": False,
                    "is_irreversible": False,
                    "applied_mutation": False,
                    "actions": [
                        {"type": "click", "coordinate": [500, 300]},
                        {"type": "key", "key": "ctrl+a"},
                        {"type": "type", "text": "350000"},
                        {"type": "wait", "seconds": 0.1},
                        # 5th action must be truncated (cap=4)!
                        {"type": "click", "x": 999, "y": 999},
                    ],
                    "all_done": False,
                },
                # Step 2 (SWIFT): stuck #1
                {
                    "observation": "Clicking submit",
                    "notes_update": {},
                    "compute": "__import__('os').system('id')",
                    "request_pro_check": False,
                    "is_irreversible": False,
                    "applied_mutation": False,
                    "action": {"type": "click", "x": 510, "y": 310},
                    "all_done": False,
                },
                # Step 3 (SWIFT): stuck #2
                {
                    "observation": "Retrying submit",
                    "notes_update": {},
                    "request_pro_check": False,
                    "is_irreversible": False,
                    "applied_mutation": False,
                    "action": {"type": "click", "x": 512, "y": 312},
                    "all_done": False,
                },
                # Step 4 (PRO automatic 2x zoom stuck escalation!)
                {
                    "observation": "Zoom reveals Save button at (520, 325)",
                    "decisions": [{"item_id": "PC-1", "decision": "APPROVE", "reason_code": "OK", "fields": {}, "note": ""}],
                    "next_plan": "Click Save at (520, 325)",
                    "agent_outputs": {
                        "../../etc/passwd": "nope",
                        "/app/output/sub/result.json": {"total": 350000},
                    },
                    "applied_mutation": True,
                    "actions": [{"type": "click", "x": 520, "y": 325}],
                    "all_done": False,
                },
                # Step 5 (SWIFT): requests irreversible commit check -> triggers PRO checkpoint immediately
                {
                    "observation": "Ready to confirm",
                    "request_pro_check": True,
                    "is_irreversible": True,
                    "applied_mutation": False,
                    "actions": [{"type": "click", "x": 600, "y": 400}],
                    "all_done": False,
                },
                # Step 5 (PRO checkpoint): verifies & finishes
                {
                    "observation": "Verified saved on screen",
                    "decisions": [{"item_id": "PC-1", "decision": "APPROVE", "reason_code": "OK", "fields": {}, "note": ""}],
                    "next_plan": "Done",
                    "notes_update": {"completed_items": ["PC-1"]},
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                },
            ]
            gw = FakeGateway(script)
            work_dir = tmp_path / "work"

            result = await run_gui_stage(
                env,
                "Approve PC-1 and save /app/output/sub/result.json",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                work_dir,
            )

            self.assertTrue(result.success)
            self.assertTrue(result.gui_applied)
            self.assertEqual(result.artifacts_notes["escalations"], 1)
            self.assertEqual(result.artifacts_notes["pro_checkpoints"], 2)
            self.assertEqual(result.artifacts_notes["completed_items"], ["PC-1"])
            self.assertEqual(result.artifacts_notes["computed_count"], 2)
            self.assertTrue((work_dir / "gui_notes.json").exists())
            self.assertTrue((work_dir / "gui_harvest.json").exists())
            self.assertTrue((work_dir / "gui_decisions.json").exists())
            self.assertTrue((work_dir / "gui_confirm.png").exists())

            # Safe AST math computed 350000 and rejected __import__ safely
            notes_data = json.loads((work_dir / "gui_notes.json").read_text(encoding="utf-8"))
            self.assertEqual(notes_data["computed"][0]["result"], 350000)
            self.assertIn("error", notes_data["computed"][1])
            # Step 2 received COMPUTE 100000 + 250000 = 350000 in prompt
            self.assertIn("COMPUTE 100000 + 250000 = 350000", _user_text(gw.calls[1]["messages"]))

            # Batch cap: 4 actions from step 1 (3 HTTP + 1 wait, 5th dropped!) + 1 + 1 + 1 = 7 executed
            self.assertEqual(result.artifacts_notes["actions_executed"], 7)
            self.assertFalse(any('"x": 999' in c for c in env.commands))
            # Coordinate alias [500, 300] sent accurately
            self.assertTrue(any('"x": 500' in c and '"y": 300' in c for c in env.commands))

            # Path traversal rejected, valid nested file uploaded
            self.assertEqual(result.artifacts_notes["staged_outputs"], ["sub/result.json"])
            self.assertEqual(
                [tgt for _, tgt in env.uploaded],
                ["/tmp/work/candidate_output/sub/result.json"],
            )

            # Verify API v1.2, sliding 2-screenshot window, timeout_override=55.0 on SWIFT
            self.assertEqual(SWIFT_TIMEOUT_SECONDS, 55.0)
            for call in gw.calls:
                self.assertEqual(call["system_images"], 0)
                self.assertLessEqual(call["total_images"], 2)
                if call["tier"] == ModelTier.SWIFT:
                    self.assertFalse(call["thinking"])
                    self.assertEqual(call["timeout_override"], 55.0)
                    sys_prompt = call["messages"][0]["content"]
                    self.assertIn("Multi-item throughput", sys_prompt)
                    self.assertIn("do NOT waste turns re-checking already-processed items", sys_prompt)
                if call["tier"] == ModelTier.PRO:
                    self.assertEqual(call["reasoning_effort"], "low")
                    self.assertGreaterEqual(call["max_tokens"], 8192)

            # Verify stuck escalation received exact 2 images (full grid + 2x zoom crop)
            stuck_calls = [c for c in gw.calls if c["stage"] == "gui_pro_stuck"]
            self.assertEqual(len(stuck_calls), 1)
            self.assertEqual(stuck_calls[0]["total_images"], 2)

            # Verify checkpoint ran on request_pro_check / is_irreversible
            ckpt_calls = [c for c in gw.calls if c["stage"] == "gui_pro_checkpoint"]
            self.assertEqual(len(ckpt_calls), 1)

            # Verify strictly only /v1/screenshot and /v1/action curl commands
            curl_cmds = [c for c in env.commands if "curl " in c]
            self.assertGreater(len(curl_cmds), 0)
            for cmd in curl_cmds:
                self.assertTrue(
                    "/v1/screenshot" in cmd or "/v1/action" in cmd,
                    f"Unexpected curl command: {cmd}",
                )

    async def test_urgency_reminder_below_210s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(tmp_path / "s1.png", size=(640, 480))
            env = FakeEnvironment([s1])
            script = [
                {
                    "observation": "Saving now",
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                }
            ]
            gw = FakeGateway(script, remaining=180.0)
            await run_gui_stage(
                env,
                "Fill form",
                _make_probe(SurfaceMode.GUI_X11),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )
            self.assertEqual(len(gw.calls), 1)
            self.assertIn("URGENT TIME CHECK", _user_text(gw.calls[0]["messages"]))

    async def test_graceful_early_stop_below_75s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(tmp_path / "s1.png", size=(640, 480))
            env = FakeEnvironment([s1])
            gw = FakeGateway([], remaining=60.0)
            result = await run_gui_stage(
                env,
                "Low time test",
                _make_probe(SurfaceMode.GUI_X11),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )
            self.assertEqual(len(gw.calls), 0)
            self.assertTrue((tmp_path / "work" / "gui_confirm.png").exists())
            self.assertTrue(len(result.errors) >= 1)

    async def test_stuck_escalation_resets_counter_no_alternating_and_capped_at_3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stuck = _make_png(tmp_path / "stuck.png", size=(640, 480), color=(220, 220, 220))
            env = FakeEnvironment([stuck])

            # 12 steps where every single non-wait action produces pixel_diff_ratio == 0.0:
            # Expected stages:
            #  1: SWIFT (stuck=1)
            #  2: SWIFT (stuck=2)
            #  3: PRO_STUCK #1 (reset stuck=0, stays 0 after step 3!)
            #  4: SWIFT (stuck=1)
            #  5: SWIFT (stuck=2)
            #  6: PRO_STUCK #2 (reset stuck=0)
            #  7: SWIFT (stuck=1)
            #  8: SWIFT (stuck=2)
            #  9: PRO_STUCK #3 (reset stuck=0, hits MAX_STUCK_ESCALATIONS=3)
            # 10: SWIFT (stuck=1)
            # 11: SWIFT (stuck=2)
            # 12: SWIFT (NOT PRO_STUCK because capped at 3!) -> all_done
            script: list[dict[str, Any]] = []
            for idx in range(1, 13):
                is_last = idx == 12
                script.append(
                    {
                        "observation": f"step {idx}",
                        "next_plan": "retry" if idx in (3, 6, 9) else "",
                        "applied_mutation": False,
                        "actions": [{"type": "done"}] if is_last else [{"type": "click", "x": 100 + idx, "y": 120}],
                        "all_done": is_last,
                    }
                )
            # Also verify a decision checkpoint still works independently even after 3 stuck escalations!
            script[-1] = {
                "observation": "requesting decision check after stuck cap",
                "request_pro_check": True,
                "is_irreversible": False,
                "applied_mutation": False,
                "actions": [{"type": "click", "x": 200, "y": 200}],
                "all_done": False,
            }
            script.append(
                {
                    "observation": "decision checkpoint approved",
                    "next_plan": "done",
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                }
            )

            gw = FakeGateway(script)
            result = await run_gui_stage(
                env,
                "Click unresponsive button",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )

            stuck_indices = [
                i + 1 for i, c in enumerate(gw.calls) if c["stage"] == "gui_pro_stuck"
            ]
            # Must fire at 3, 6, 9 — NEVER alternating (e.g. 3, 5, 7) and capped at 3!
            self.assertEqual(stuck_indices, [3, 6, 9])
            self.assertEqual(result.artifacts_notes["escalations"], 3)
            self.assertEqual(result.artifacts_notes["decision_checkpoints"], 1)
            self.assertEqual(result.artifacts_notes["pro_checkpoints"], 4)

            # Verify concise prompt rule on PRO checkpoint/stuck system prompt
            stuck_call = gw.calls[2]
            self.assertIn("under 80 words", stuck_call["messages"][0]["content"])
            self.assertEqual(stuck_call["max_tokens"], 8192)
            self.assertEqual(stuck_call["reasoning_effort"], "low")

    async def test_wait_only_turn_captures_fresh_screenshot(self) -> None:
        """Regression test for s0104: wait-only turns MUST capture a fresh screenshot."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            loading = _make_png(tmp_path / "loading.png", size=(640, 480), color=(240, 240, 240))
            loaded = _make_png(
                tmp_path / "loaded.png",
                size=(640, 480),
                color=(20, 120, 220),
                rect=(50, 50, 580, 400),
                rect_color=(255, 255, 255),
            )
            env = FakeEnvironment([loading, loaded, loaded])
            script = [
                {
                    "observation": "PDF loading...",
                    "actions": [{"type": "wait", "seconds": 0.1}],
                    "all_done": False,
                },
                {
                    "observation": "PDF finished loading",
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                },
            ]
            gw = FakeGateway(script)
            work_dir = tmp_path / "work"
            result = await run_gui_stage(
                env,
                "Wait for PDF and read it",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                work_dir,
            )

            self.assertTrue(result.success)
            # step_01_after.png MUST exist and reflect loaded.png (NOT stale loading.png)
            after_1 = work_dir / "gui_steps" / "step_01_after.png"
            self.assertTrue(after_1.exists())
            self.assertGreater(pixel_diff_ratio(loading, after_1), 0.1)
            self.assertAlmostEqual(pixel_diff_ratio(loaded, after_1), 0.0, places=5)
            # Step 2 grid MUST differ substantially from step 1 grid
            grid_1 = work_dir / "gui_steps" / "step_01_grid.png"
            grid_2 = work_dir / "gui_steps" / "step_02_grid.png"
            self.assertGreater(pixel_diff_ratio(grid_1, grid_2), 0.1)
            # Diff > STUCK_DIFF_THRESHOLD resets waits=0 (no recovery warning on step 2)
            self.assertNotIn("WAIT LOOP RECOVERY", _user_text(gw.calls[1]["messages"]))
            self.assertIn("waits=0", _user_text(gw.calls[1]["messages"]))

    async def test_wait_only_turn_capture_error_clears_last_raw_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(tmp_path / "s1.png", size=(640, 480), color=(200, 200, 200))
            s2 = _make_png(tmp_path / "s2.png", size=(640, 480), color=(20, 180, 90))

            class FailSecondDownloadEnv(FakeEnvironment):
                def __init__(self, screens: list[Path]) -> None:
                    super().__init__(screens)
                    self.dl_count = 0

                async def download_file(self, source_path: str, target_path: Path | str) -> None:
                    self.dl_count += 1
                    if self.dl_count == 2:
                        raise RuntimeError("transient screenshot error")
                    await super().download_file(source_path, target_path)

            env = FailSecondDownloadEnv([s1, s2, s2])
            script = [
                {"observation": "wait", "actions": [{"type": "wait", "seconds": 0.1}], "all_done": False},
                {"observation": "recovered", "applied_mutation": True, "actions": [{"type": "done"}], "all_done": True},
            ]
            gw = FakeGateway(script)
            work_dir = tmp_path / "work"
            await run_gui_stage(
                env,
                "Wait with capture error",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                work_dir,
            )
            # Because last_raw_path was cleared on error, step 2 MUST take a fresh before screenshot!
            self.assertTrue((work_dir / "gui_steps" / "step_02_before.png").exists())

    async def test_consecutive_wait_cap_warns_reloads_f5_escalates_and_aborts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frozen = _make_png(tmp_path / "frozen.png", size=(640, 480), color=(215, 215, 215))
            env = FakeEnvironment([frozen])
            # All turns stubbornly emit pure wait on an unchanging screen:
            #  Step 1: pure wait -> waits=1, stuck=0
            #  Step 2: pure wait -> waits=2, stuck=0
            #  Step 3: sees WAIT LOOP RECOVERY -> still waits -> auto F5 #1 -> waits=3, stuck=1
            #  Step 4: sees WAIT LOOP RECOVERY -> still waits -> auto F5 #2 -> waits=4, stuck=2
            #  Step 5 (PRO stuck): sees WAIT LOOP RECOVERY -> still waits -> aborts cleanly!
            script = [
                {"observation": f"still loading {i}", "actions": [{"type": "wait", "seconds": 0.1}], "all_done": False}
                for i in range(1, 6)
            ]
            gw = FakeGateway(script)
            result = await run_gui_stage(
                env,
                "Read frozen PDF",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )

            self.assertEqual(len(gw.calls), 5)
            self.assertNotIn("WAIT LOOP RECOVERY", _user_text(gw.calls[0]["messages"]))
            self.assertNotIn("WAIT LOOP RECOVERY", _user_text(gw.calls[1]["messages"]))
            self.assertIn("WAIT LOOP RECOVERY", _user_text(gw.calls[2]["messages"]))
            self.assertIn("WAIT LOOP RECOVERY", _user_text(gw.calls[3]["messages"]))
            self.assertIn("WAIT LOOP RECOVERY", _user_text(gw.calls[4]["messages"]))
            self.assertEqual(gw.calls[4]["stage"], "gui_pro_stuck")

            f5_cmds = [c for c in env.commands if '"key": "F5"' in c]
            self.assertEqual(len(f5_cmds), 2)
            self.assertTrue(any("Wait loop aborted" in e for e in result.errors))

    async def test_wait_recovery_resets_when_f5_changes_screen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frozen = _make_png(tmp_path / "frozen.png", size=(640, 480), color=(215, 215, 215))
            reloaded = _make_png(
                tmp_path / "reloaded.png",
                size=(640, 480),
                color=(20, 140, 60),
                rect=(80, 80, 560, 400),
                rect_color=(255, 255, 255),
            )
            # step1 before=frozen, after=frozen (waits=1)
            # step2 after=frozen (waits=2)
            # step3 auto F5 -> after=reloaded (diff>0 -> waits=0, stuck=0!)
            # confirm=reloaded
            env = FakeEnvironment([frozen, frozen, frozen, reloaded, reloaded])
            script = [
                {"observation": "w1", "actions": [{"type": "wait", "seconds": 0.1}], "all_done": False},
                {"observation": "w2", "actions": [{"type": "wait", "seconds": 0.1}], "all_done": False},
                {"observation": "w3", "actions": [{"type": "wait", "seconds": 0.1}], "all_done": False},
                {"observation": "loaded after F5", "applied_mutation": True, "actions": [{"type": "done"}], "all_done": True},
            ]
            gw = FakeGateway(script)
            result = await run_gui_stage(
                env,
                "Reload stuck PDF",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )
            self.assertTrue(result.success)
            self.assertEqual(len([c for c in env.commands if '"key": "F5"' in c]), 1)
            self.assertNotIn("WAIT LOOP RECOVERY", _user_text(gw.calls[3]["messages"]))
            self.assertIn("waits=0", _user_text(gw.calls[3]["messages"]))

    async def test_wait_recovery_survives_driver_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frozen = _make_png(tmp_path / "frozen.png", size=(640, 480), color=(215, 215, 215))

            class RaiseOnF5Env(FakeEnvironment):
                async def exec(
                    self,
                    command: str,
                    cwd: str | None = None,
                    env: dict[str, str] | None = None,
                    timeout_sec: int | None = None,
                    user: str | int | None = None,
                ) -> ExecResult:
                    if '"key": "F5"' in command:
                        raise RuntimeError("mock driver boom")
                    return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

            env = RaiseOnF5Env([frozen])
            script = [
                {"observation": "w1", "actions": [{"type": "wait", "seconds": 0.1}], "all_done": False},
                {"observation": "w2", "actions": [{"type": "wait", "seconds": 0.1}], "all_done": False},
                {"observation": "w3", "actions": [{"type": "wait", "seconds": 0.1}], "all_done": False},
                {"observation": "done", "applied_mutation": True, "actions": [{"type": "done"}], "all_done": True},
            ]
            gw = FakeGateway(script)
            result = await run_gui_stage(
                env,
                "Mock failure safety",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )
            self.assertTrue(result.success)
            self.assertTrue(any("mock driver boom" in e for e in result.errors))

    def test_policy_first_scope_prompts_and_timeout_constant(self) -> None:
        self.assertEqual(SWIFT_TIMEOUT_SECONDS, 55.0)
        for prompt in (_REACT_SYSTEM_PROMPT, _PRO_CHECKPOINT_SYSTEM_PROMPT):
            self.assertIn("POLICY-FIRST", prompt)
            self.assertIn("THIET_CON_DAU", prompt)
            self.assertIn('notes["policies"]', prompt)
            self.assertIn("STRICT SCOPE FILTERING", prompt)
            self.assertIn("out-of-scope", prompt)

    async def test_vision_resolution_downscaling_for_swift_vs_pro(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hi1 = _make_png(tmp_path / "hi1.png", size=(1600, 900), color=(230, 230, 230))
            hi2 = _make_png(
                tmp_path / "hi2.png",
                size=(1600, 900),
                color=(220, 220, 220),
                rect=(100, 100, 400, 300),
            )
            env = FakeEnvironment([hi1, hi2, hi2])
            script = [
                {
                    "observation": "step 1",
                    "actions": [{"type": "click", "x": 100, "y": 100}],
                    "all_done": False,
                },
                {
                    "observation": "step 2 requesting pro check",
                    "request_pro_check": True,
                    "actions": [{"type": "click", "x": 200, "y": 200}],
                    "all_done": False,
                },
                {
                    "observation": "pro verified",
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                },
            ]
            gw = FakeGateway(script)
            await run_gui_stage(
                env,
                "Check screenshot scaling",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )

            # Call 0 (step 1 SWIFT): 1 image, max dim == 1024
            s1_sizes = _user_image_sizes(gw.calls[0]["messages"])
            self.assertEqual(len(s1_sizes), 1)
            self.assertEqual(max(s1_sizes[0]), SWIFT_IMAGE_MAX_DIM)

            # Call 1 (step 2 SWIFT): 2 images, older max dim == 768, latest max dim == 1024
            s2_sizes = _user_image_sizes(gw.calls[1]["messages"])
            self.assertEqual(len(s2_sizes), 2)
            self.assertEqual(max(s2_sizes[0]), SWIFT_PREV_IMAGE_MAX_DIM)
            self.assertEqual(max(s2_sizes[1]), SWIFT_IMAGE_MAX_DIM)

            # Call 2 (step 2 PRO checkpoint): 2 images, both max dim == 1280
            p_sizes = _user_image_sizes(gw.calls[2]["messages"])
            self.assertEqual(len(p_sizes), 2)
            self.assertEqual(max(p_sizes[0]), PRO_IMAGE_MAX_DIM)
            self.assertEqual(max(p_sizes[1]), PRO_IMAGE_MAX_DIM)


class TestGuiB0009Fixes(unittest.IsolatedAsyncioTestCase):
    async def test_ocr_skipped_on_routine_steps_and_bounded_on_stuck_escalation(self) -> None:
        """OCR must NOT run on routine steps, must time out cleanly, and must not stack threads."""
        with tempfile.TemporaryDirectory() as tmp:
            img = _make_png(Path(tmp) / "screen.png", size=(640, 480))
            mock_ocr = AsyncMock(return_value=None)
            with patch("st_osv.gui_executor.ocr_image_async", mock_ocr):
                # Routine step 1 / high pixel_diff / stuck=1 should NOT invoke OCR at all
                self.assertEqual(
                    await _maybe_ocr_screenshot(
                        img, step_idx=1, pixel_diff=0.8, stuck_count=0, is_stuck_escalation=False
                    ),
                    "",
                )
                self.assertEqual(
                    await _maybe_ocr_screenshot(
                        img, step_idx=2, pixel_diff=0.5, stuck_count=1, is_stuck_escalation=False
                    ),
                    "",
                )
                # Low remaining time must also skip OCR even on stuck escalation
                self.assertEqual(
                    await _maybe_ocr_screenshot(
                        img,
                        step_idx=3,
                        pixel_diff=0.0,
                        stuck_count=2,
                        is_stuck_escalation=True,
                        seconds_remaining=OCR_MIN_REMAINING_SECONDS - 10.0,
                    ),
                    "",
                )
                self.assertEqual(mock_ocr.await_count, 0)

            # Simulate lock-contended hanging OCR: must return "" quickly and NOT stack a 2nd call
            release_evt = asyncio.Event()
            call_count = 0

            async def _hanging_ocr(*_args: Any, **_kwargs: Any) -> Any:
                nonlocal call_count
                call_count += 1
                await release_evt.wait()
                return None

            with patch("st_osv.gui_executor.ocr_image_async", side_effect=_hanging_ocr):
                out1 = await _maybe_ocr_screenshot(
                    img,
                    step_idx=4,
                    pixel_diff=0.0,
                    stuck_count=2,
                    is_stuck_escalation=True,
                    seconds_remaining=400.0,
                    timeout_s=0.1,
                )
                self.assertEqual(out1, "")
                # Second call while first is still blocked on lock must skip immediately (no stacking)
                out2 = await _maybe_ocr_screenshot(
                    img,
                    step_idx=5,
                    pixel_diff=0.0,
                    stuck_count=2,
                    is_stuck_escalation=True,
                    seconds_remaining=390.0,
                    timeout_s=0.1,
                )
                self.assertEqual(out2, "")
                self.assertEqual(call_count, 1)
                release_evt.set()
                await asyncio.sleep(0.02)

    async def test_run_gui_stage_never_calls_ocr_on_normal_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(tmp_path / "s1.png", size=(640, 480), color=(240, 240, 240))
            s2 = _make_png(tmp_path / "s2.png", size=(640, 480), color=(20, 120, 220))
            env = FakeEnvironment([s1, s2, s2])
            script = [
                {"observation": "step 1", "actions": [{"type": "click", "x": 100, "y": 100}], "all_done": False},
                {"observation": "done", "applied_mutation": True, "actions": [{"type": "done"}], "all_done": True},
            ]
            gw = FakeGateway(script)
            mock_ocr = AsyncMock(return_value=None)
            with patch("st_osv.gui_executor.ocr_image_async", mock_ocr):
                res = await run_gui_stage(
                    env,
                    "Read report",
                    _make_probe(SurfaceMode.GUI_X11),
                    _make_dossier(),
                    _make_contract(),
                    gw,
                    tmp_path / "work",
                )
            self.assertTrue(res.success)
            self.assertEqual(mock_ocr.await_count, 0)
            self.assertIn("X11/Tkinter TIP", _user_text(gw.calls[0]["messages"]))

    async def test_triple_click_and_clear_field_x11_and_http(self) -> None:
        # X11 triple_click + clear_field (with Vietnamese replacement text)
        env_x11 = FakeEnvironment([])
        drv_x11 = ScreenDriver(env_x11, SurfaceMode.GUI_X11, display=":99")
        self.assertEqual(
            drv_x11.normalize_action({"type": "tripleclick", "coordinate": [1050, 663]}),
            {"type": "triple_click", "x": 1050, "y": 663, "button": "left"},
        )
        self.assertIn(
            "click --repeat 3 --delay 60 1",
            drv_x11.build_xdotool_command({"type": "triple_click", "x": 1050, "y": 663}),
        )
        cf_cmd = drv_x11.build_xdotool_command(
            {"type": "clear_field", "x": 1050, "y": 663, "text": "Đà Nẵng"}
        )
        self.assertIn("click --repeat 3 --delay 60 1", cf_cmd)
        self.assertIn("shift+End", cf_cmd)
        self.assertIn("ctrl+slash", cf_cmd)

        res_x11 = await drv_x11.act({"type": "clear_field", "x": 1050, "y": 663, "text": "Đà Nẵng"})
        self.assertIn("x11_ok clear_field+x11_ok type", res_x11)
        self.assertTrue(any("xdotool type" in c and "Đà Nẵng" in c for c in env_x11.commands))

        # GUI_HTTP triple_click + clear_field (strictly via /v1/action)
        env_http = FakeEnvironment([])
        drv_http = ScreenDriver(env_http, SurfaceMode.GUI_HTTP, gui_url="http://gui.local:8000")
        res_tc = await drv_http.act({"type": "triple_click", "x": 500, "y": 300})
        self.assertIn("http_ok triple_click", res_tc)
        self.assertTrue(any('"double_click"' in c for c in env_http.commands))
        res_cf = await drv_http.act({"type": "clear_field", "x": 500, "y": 300, "text": "43.41"})
        self.assertIn("http_ok clear_field+type", res_cf)
        self.assertTrue(any('"text": "43.41"' in c for c in env_http.commands))
        for cmd in env_http.commands:
            self.assertIn("/v1/action", cmd)

    async def test_gui_http_scroll_clamping_and_key_schema_fallback_caching(self) -> None:
        env = FakeEnvironment([])
        drv = ScreenDriver(env, SurfaceMode.GUI_HTTP, gui_url="http://gui.local:8000")
        cmd_pos = drv.build_http_action_command({"type": "scroll", "x": 640, "y": 360, "dy": 20})
        cmd_neg = drv.build_http_action_command({"type": "scroll", "x": 640, "y": 360, "dy": -15})
        self.assertIn(f'"dy": {GUI_HTTP_MAX_SCROLL_DELTA}', cmd_pos)
        self.assertIn(f'"dy": {-GUI_HTTP_MAX_SCROLL_DELTA}', cmd_neg)

        # Simulate GUI_HTTP server rejecting {"key": ...} with HTTP 400 and accepting {"keys": [...]}
        class KeysListOnlyEnv(FakeEnvironment):
            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
                user: str | int | None = None,
            ) -> ExecResult:
                self.commands.append(command)
                if '"keys": [' in command:
                    return ExecResult(stdout='{"ok": true}', stderr="", return_code=0)
                return ExecResult(stdout="", stderr="HTTP 400", return_code=22)

        env_k = KeysListOnlyEnv([])
        drv_k = ScreenDriver(env_k, SurfaceMode.GUI_HTTP, gui_url="http://gui.local:8000")
        r1 = await drv_k.act({"type": "key", "key": "Enter"})
        self.assertIn("http_ok key", r1)
        self.assertEqual(drv_k._http_key_mode, "keys_list")
        cmds_before = len(env_k.commands)
        # Second key call must immediately hit cached keys_list mode in 1 exec call!
        r2 = await drv_k.act({"type": "key", "key": "End"})
        self.assertIn("http_ok key", r2)
        self.assertEqual(len(env_k.commands) - cmds_before, 1)
        self.assertIn('"keys": ["End"]', env_k.commands[-1])

    async def test_abab_oscillation_triggers_pro_stuck_even_when_diff_exceeds_0002(self) -> None:
        """Regression for d6.han-muc-cong-no.s0100: dropdown open/close ABAB loop (diff~0.005)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            closed = _make_png(tmp_path / "closed.png", size=(640, 480), color=(240, 240, 240))
            # Draw small dropdown menu so diff vs closed is ~0.006 (> 0.002, < 0.015)
            opened = _make_png(
                tmp_path / "opened.png",
                size=(640, 480),
                color=(240, 240, 240),
                rect=(300, 280, 420, 340),
                rect_color=(200, 200, 200),
            )
            diff_val = pixel_diff_ratio(closed, opened)
            self.assertGreater(diff_val, 0.002)
            self.assertLess(diff_val, 0.015)

            # Sequence of screenshots:
            # step1 before=closed, step1 after=opened (A)
            # step2 after=closed (B) -> diff_vs_2_ago == 0
            # step3 after=opened (A) -> diff_vs_2_ago == 0
            # step4 after=closed (B) -> ABAB detected! -> step5 escalates to gui_pro_stuck!
            env = FakeEnvironment([closed, opened, closed, opened, closed, closed])
            script = [
                {"observation": "open dd", "actions": [{"type": "click", "x": 363, "y": 278}], "all_done": False},
                {"observation": "close dd", "actions": [{"type": "click", "x": 363, "y": 460}], "all_done": False},
                {"observation": "open dd 2", "actions": [{"type": "click", "x": 363, "y": 278}], "all_done": False},
                {"observation": "close dd 2", "actions": [{"type": "click", "x": 363, "y": 460}], "all_done": False},
                {
                    "observation": "PRO broke ABAB oscillation",
                    "next_plan": "Done",
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                },
            ]
            gw = FakeGateway(script)
            res = await run_gui_stage(
                env,
                "Filter pending orders",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )
            self.assertTrue(res.success)
            self.assertEqual(gw.calls[4]["stage"], "gui_pro_stuck")
            self.assertIn("LOOP / OSCILLATION WARNING", _user_text(gw.calls[4]["messages"]))
            self.assertIn("ABAB_LOOP", _user_text(gw.calls[4]["messages"]))

    async def test_required_output_extraction_and_swift_output_finalization_gate(self) -> None:
        # Must ignore "không cần ghi file nào vào `/app/output/`" and "N/A" sentinels
        no_file_contract = _make_contract()
        no_file_contract.output_specs = [
            {"path": "N/A — GUI form submission only", "format": "other"}
        ]
        self.assertEqual(
            _extract_required_output_files(
                "Điền form rồi bấm Lưu đáp án; không cần ghi file nào vào `/app/output/`.",
                no_file_contract,
            ),
            [],
        )

        # Must extract real /app/output/answer.json
        req_contract = _make_contract()
        req_contract.output_specs = [{"path": "/app/output/answer.json", "format": "json"}]
        self.assertEqual(
            _extract_required_output_files(
                "Cuối cùng, ghi báo cáo vào `/app/output/answer.json`.",
                req_contract,
            ),
            ["answer.json"],
        )

        # Test 1: v-swift directly emitting agent_outputs stages answer.json without needing PRO
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(tmp_path / "s1.png", size=(640, 480))
            env1 = FakeEnvironment([s1])
            script1 = [
                {
                    "observation": "All approved and report ready",
                    "agent_outputs": {"/app/output/answer.json": {"da_duyet": ["PC-1"], "tu_choi": {}}},
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                }
            ]
            gw1 = FakeGateway(script1)
            res1 = await run_gui_stage(
                env1,
                "Duyệt phiếu rồi ghi vào /app/output/answer.json",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                req_contract,
                gw1,
                tmp_path / "w1",
            )
            self.assertTrue(res1.success)
            self.assertEqual(res1.artifacts_notes["staged_outputs"], ["answer.json"])
            self.assertEqual(len(gw1.calls), 1)

        # Test 2: v-swift finishes without agent_outputs -> output finalization gate synthesizes answer.json!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(tmp_path / "s1.png", size=(640, 480))
            s2 = _make_png(tmp_path / "s2.png", size=(640, 480), color=(20, 150, 80))
            env2 = FakeEnvironment([s1, s2, s2])
            script2 = [
                {
                    "observation": "Approved PC-1",
                    "notes_update": {"completed_items": ["PC-1"]},
                    "applied_mutation": True,
                    "actions": [{"type": "click", "x": 200, "y": 200}],
                    "all_done": False,
                },
                {
                    "observation": "All done on GUI",
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                },
                # Finalization gate call (gui_output_finalize)
                {
                    "observation": "Synthesized answer.json",
                    "agent_outputs": {"/app/output/answer.json": {"da_duyet": ["PC-1"], "tu_choi": {}}},
                },
            ]
            gw2 = FakeGateway(script2)
            res2 = await run_gui_stage(
                env2,
                "Duyệt phiếu rồi ghi vào /app/output/answer.json",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                req_contract,
                gw2,
                tmp_path / "w2",
            )
            self.assertTrue(res2.success)
            self.assertEqual(res2.artifacts_notes["staged_outputs"], ["answer.json"])
            self.assertEqual(gw2.calls[-1]["stage"], "gui_output_finalize")
            self.assertEqual(gw2.calls[-1]["total_images"], 0)

    async def test_transient_swift_llm_error_recovers_instead_of_aborting_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(tmp_path / "s1.png", size=(640, 480))
            env = FakeEnvironment([s1])

            class FlakyGateway(FakeGateway):
                def __init__(self, script: list[dict[str, Any]]) -> None:
                    super().__init__(script)
                    self.failed_once = False

                async def complete_json(self, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], LLMResponse]:
                    if not self.failed_once:
                        self.failed_once = True
                        raise TimeoutError("transient timeout on step 1")
                    return await super().complete_json(*args, **kwargs)

            gw = FlakyGateway(
                [
                    {
                        "observation": "Recovered on step 2",
                        "applied_mutation": True,
                        "actions": [{"type": "done"}],
                        "all_done": True,
                    }
                ]
            )
            res = await run_gui_stage(
                env,
                "Recover from transient timeout",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )
            self.assertTrue(res.success)
            self.assertTrue(res.gui_applied)
            self.assertEqual(len(gw.calls), 1)
            self.assertTrue(any("transient timeout on step 1" in e for e in res.errors))

    async def test_same_click_toggle_repeat_and_negative_scroll_hint(self) -> None:
        """Regression for d2.duyet-chi-quy.s0101 (dropdown toggle loop) & negative dy scroll confusion."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            closed = _make_png(tmp_path / "c.png", size=(640, 480), color=(240, 240, 240))
            opened = _make_png(
                tmp_path / "o.png",
                size=(640, 480),
                color=(240, 240, 240),
                rect=(300, 280, 420, 340),
                rect_color=(200, 200, 200),
            )
            # step 1: negative scroll on unchanged screen -> hint appears in step 2 prompt
            # step 2: click(1085,145) -> opened
            # step 3: click(1085,145) -> closed (diff_vs_2_ago==0 + identical sig -> REPEAT_LOOP -> step 4 PRO stuck!)
            env = FakeEnvironment([closed, closed, opened, closed, closed])
            script = [
                {"observation": "scroll down?", "actions": [{"type": "scroll", "x": 320, "y": 240, "dy": -5}], "all_done": False},
                {"observation": "open dd", "actions": [{"type": "click", "x": 500, "y": 145}], "all_done": False},
                {"observation": "click dd again", "actions": [{"type": "click", "x": 500, "y": 145}], "all_done": False},
                {
                    "observation": "PRO fixed dropdown",
                    "next_plan": "Done",
                    "applied_mutation": True,
                    "actions": [{"type": "done"}],
                    "all_done": True,
                },
            ]
            gw = FakeGateway(script)
            res = await run_gui_stage(
                env,
                "Select reason code",
                _make_probe(SurfaceMode.GUI_X11),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )
            self.assertTrue(res.success)
            self.assertIn("negative dy scrolls UP", _user_text(gw.calls[1]["messages"]))
            self.assertEqual(gw.calls[3]["stage"], "gui_pro_stuck")
            self.assertIn("REPEAT_LOOP", _user_text(gw.calls[3]["messages"]))

    async def test_completed_items_marks_gui_applied_on_graceful_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1 = _make_png(tmp_path / "s1.png", size=(640, 480), color=(240, 240, 240))
            s2 = _make_png(tmp_path / "s2.png", size=(640, 480), color=(20, 120, 200))
            env = FakeEnvironment([s1, s2, s2])

            class DroppingTimeGateway(FakeGateway):
                def __init__(self, script: list[dict[str, Any]]) -> None:
                    super().__init__(script, remaining=300.0)
                    self.checks = 0

                def seconds_remaining(self) -> float:
                    self.checks += 1
                    # Step 1 has plenty of time, step 2 drops below 75s
                    return 300.0 if self.checks == 1 else 60.0

            gw = DroppingTimeGateway(
                [
                    {
                        "observation": "Processed item PC-1",
                        "notes_update": {"completed_items": ["PC-1"]},
                        "applied_mutation": False,
                        "actions": [{"type": "click", "x": 150, "y": 150}],
                        "all_done": False,
                    }
                ]
            )
            res = await run_gui_stage(
                env,
                "Approve items",
                _make_probe(SurfaceMode.GUI_HTTP),
                _make_dossier(),
                _make_contract(),
                gw,
                tmp_path / "work",
            )
            self.assertTrue(res.gui_applied)
            self.assertTrue(res.success)


if __name__ == "__main__":
    unittest.main()
