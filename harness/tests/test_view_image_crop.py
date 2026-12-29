"""Unit tests for PR 1: view_image crop safety, original coordinates, and HTTP 500 image recovery."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from openai import InternalServerError
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.graph import MAX_IMAGE_ERROR_RECOVERIES_PER_TASK, build_agent_graph
from harness.gui import (
    MAX_IMAGE_ASPECT_RATIO,
    MIN_CROP_SIDE_PX,
    InvalidCropError,
    apply_safe_crop,
    ensure_safe_image_geometry,
)
from harness.tools import ToolExecutor, _encode_image, get_tool_schemas
from harness.trajectory import TrajectoryLogger


def _make_qwen_500_error(msg: str = "Failed to apply Qwen3VLProcessor on data={'images': [<PIL.Image.Image image mode=RGB size=1000x1>]}") -> InternalServerError:
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    resp = httpx.Response(500, request=req, json={"error": {"message": msg}})
    return InternalServerError(msg, response=resp, body={"error": {"message": msg}})


def _make_text_response(text: str, *, resp_id: str = "chatcmpl-test") -> SimpleNamespace:
    return SimpleNamespace(
        id=resp_id,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=text, tool_calls=None),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120),
    )


def _make_finish_response(summary: str = "done") -> SimpleNamespace:
    tc = SimpleNamespace(
        id="call_finish_1",
        type="function",
        function=SimpleNamespace(
            name="finish",
            arguments=json.dumps({"summary": summary}),
        ),
    )
    return SimpleNamespace(
        id="chatcmpl-finish",
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content="", tool_calls=[tc]),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=15, total_tokens=135),
    )


class TestViewImageCropSafety(unittest.IsolatedAsyncioTestCase):
    def test_s0100_exact_out_of_bounds_crop_raises_with_orig_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "IMG_20260120_3774.png"
            Image.new("RGB", (1000, 700), color="white").save(img_path)

            with self.assertRaises(InvalidCropError) as ctx:
                _encode_image(img_path, max_side=1600, crop=[0, 700, 1200, 1000])
            self.assertIn("1000x700", str(ctx.exception))

            class _FakeEnv:
                async def download_file(self, source_path: str, target_path: Path) -> None:
                    target_path.write_bytes(img_path.read_bytes())

            executor = ToolExecutor(_FakeEnv(), gui_mode="none")
            import asyncio

            res = asyncio.run(
                executor.execute(
                    "view_image",
                    json.dumps({"path": "/app/files/IMG_20260120_3774.png", "max_side": 1600, "crop": [0, 700, 1200, 1000]}),
                )
            )
            self.assertTrue(res.is_error)
            self.assertIn("InvalidCropError", res.text)
            self.assertIn("1000x700", res.text)

    def test_in_bounds_thin_crop_expands_around_center_without_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "receipt.png"
            Image.new("RGB", (1000, 700), color="white").save(img_path)

            uri, desc = _encode_image(img_path, max_side=1600, crop=[100, 300, 900, 305])
            self.assertTrue(uri.startswith("data:image/"))
            self.assertIn("orig=1000x700", desc)
            self.assertIn("crop_adjusted", desc)
            with Image.open(img_path) as im:
                cropped, origin, size, adjusted = apply_safe_crop(im, [100, 300, 900, 305])
                self.assertTrue(adjusted)
                self.assertGreaterEqual(cropped.height, MIN_CROP_SIDE_PX)
                self.assertGreaterEqual(cropped.width, MIN_CROP_SIDE_PX)
                self.assertLessEqual(
                    max(size[0], size[1]) / min(size[0], size[1]),
                    MAX_IMAGE_ASPECT_RATIO,
                )
                # Centered roughly around y=302.5.
                cy = origin[1] + size[1] / 2.0
                self.assertAlmostEqual(cy, 302.5, delta=1.5)

    def test_extreme_aspect_ratio_expands_or_pads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "wide.png"
            Image.new("RGB", (4000, 500), color="white").save(img_path)

            with Image.open(img_path) as im:
                cropped, _, _, adjusted = apply_safe_crop(im, [0, 100, 4000, 116])
                guarded, padded = ensure_safe_image_geometry(cropped)
                self.assertTrue(adjusted or padded)
                self.assertGreaterEqual(guarded.width, MIN_CROP_SIDE_PX)
                self.assertGreaterEqual(guarded.height, MIN_CROP_SIDE_PX)
                self.assertLessEqual(
                    max(guarded.width, guarded.height) / min(guarded.width, guarded.height),
                    MAX_IMAGE_ASPECT_RATIO,
                )

    def test_tiny_source_image_pads_to_min_side(self) -> None:
        tiny = Image.new("RGB", (20, 10), color=(200, 200, 200))
        guarded, padded = ensure_safe_image_geometry(tiny)
        self.assertTrue(padded)
        self.assertGreaterEqual(guarded.width, MIN_CROP_SIDE_PX)
        self.assertGreaterEqual(guarded.height, MIN_CROP_SIDE_PX)

    async def test_view_images_includes_original_sizes_and_schema_clarified(self) -> None:
        schemas = get_tool_schemas("none")
        vi = next(s for s in schemas if s["function"]["name"] == "view_image")
        crop_desc = vi["function"]["parameters"]["properties"]["crop"]["description"]
        self.assertIn("ORIGINAL", crop_desc)

        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.png"
            p2 = Path(td) / "b.png"
            Image.new("RGB", (800, 600), color="white").save(p1)
            Image.new("RGB", (1200, 900), color="white").save(p2)

            class _FakeEnv:
                async def download_file(self, source_path: str, target_path: Path) -> None:
                    if source_path.endswith("a.png"):
                        target_path.write_bytes(p1.read_bytes())
                    else:
                        target_path.write_bytes(p2.read_bytes())

            executor = ToolExecutor(_FakeEnv(), gui_mode="none")
            res = await executor.execute(
                "view_image",
                json.dumps({"paths": ["/app/a.png", "/app/b.png"]}),
            )
            self.assertFalse(res.is_error)
            self.assertIn("a.png(orig=800x600)", res.text)
            self.assertIn("b.png(orig=1200x900)", res.text)

    def test_normalized_float_and_malformed_crop_raise_invalid_crop_error(self) -> None:
        im = Image.new("RGB", (1000, 700), color="white")
        with self.assertRaises(InvalidCropError) as ctx:
            apply_safe_crop(im, [0.1, 0.2, 0.9, 0.8])
        self.assertIn("normalized", str(ctx.exception).lower())

        for bad_crop in ([10, 20, 30], [10, 20, float("nan"), 100], [True, 0, 100, 100]):
            with self.assertRaises(InvalidCropError):
                apply_safe_crop(im, bad_crop)  # type: ignore[arg-type]

        # Partial clamping must also set was_adjusted=True.
        _, origin, size, adjusted = apply_safe_crop(im, [-20, 100, 200, 300])
        self.assertTrue(adjusted)
        self.assertEqual(origin, (0, 100))
        self.assertEqual(size, (200, 200))

    async def test_gui_screenshot_draws_grid_before_padding_tiny_image(self) -> None:
        from unittest.mock import patch

        from harness.gui import GuiController

        tiny_img = Image.new("RGB", (20, 10), color=(240, 240, 240))
        call_order: list[str] = []

        import harness.gui as gui_mod

        orig_draw = gui_mod.draw_coordinate_grid
        orig_pad = gui_mod.ensure_safe_image_geometry

        def _spy_draw(img, *args, **kwargs):
            call_order.append(f"draw:{img.size[0]}x{img.size[1]}")
            return orig_draw(img, *args, **kwargs)

        def _spy_pad(img, *args, **kwargs):
            call_order.append(f"pad:{img.size[0]}x{img.size[1]}")
            return orig_pad(img, *args, **kwargs)

        async def _fake_download(source_path: str, target_path: Path) -> None:
            tiny_img.save(target_path, format="PNG")

        fake_env = SimpleNamespace(
            exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="", stderr="")),
            download_file=AsyncMock(side_effect=_fake_download),
        )
        ctrl = GuiController(environment=fake_env, gui_mode="gui_x11")
        with (
            patch.object(gui_mod, "draw_coordinate_grid", side_effect=_spy_draw),
            patch.object(gui_mod, "ensure_safe_image_geometry", side_effect=_spy_pad),
        ):
            res = await ctrl.screenshot(grid=True, max_side=1280)
        self.assertFalse(res.is_error)
        self.assertEqual(call_order, ["draw:20x10", "pad:20x10"])
        self.assertIn("padded_to=", res.text)


class TestImageErrorRecoveryInGraph(unittest.IsolatedAsyncioTestCase):
    async def test_qwen_500_strips_image_preserves_structure_and_uses_rate_limiter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            calls = {"llm": 0, "acquire": 0, "release": 0}

            async def _create(**kwargs):
                calls["llm"] += 1
                msgs = kwargs["messages"]
                # Verify assistant tool_calls + tool role pairing stays valid on every call.
                for i, m in enumerate(msgs):
                    if m.get("role") == "tool":
                        self.assertIn("tool_call_id", m)
                        self.assertGreater(i, 0)
                if calls["llm"] == 1:
                    raise _make_qwen_500_error()
                # After recovery, no image_url remains.
                for m in msgs:
                    if isinstance(m.get("content"), list):
                        self.assertFalse(any(p.get("type") == "image_url" for p in m["content"]))
                return _make_finish_response("recovered ok")

            class _FakeLimiter:
                shared_bucket = False

                async def acquire(self, *args, **kwargs):
                    calls["acquire"] += 1
                    return 0.0

                async def release(self, *args, **kwargs):
                    calls["release"] += 1

                async def record_usage(self, *args, **kwargs):
                    return None

                async def on_success(self, *args, **kwargs):
                    return None

                async def on_rate_limit(self, *args, **kwargs):
                    return 0.0

                def wait_needed(self, *args, **kwargs):
                    return 0.0

                def available_headroom(self, *args, **kwargs):
                    return 100_000

            fake_client = SimpleNamespace(
                base_url="https://example.invalid/v1",
                chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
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
            traj = TrajectoryLogger(Path(td), metadata={})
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
                time_budget_sec=120,
                started_at=0.0,
                fallback_models=[],
                request_timeout_sec=30,
                rate_limiter=_FakeLimiter(),
                soft_prompt_token_limit=22_000,
                system_prompt="sys",
                tool_schemas=get_tool_schemas("none"),
                backoff_base_sec=0.0,
            )
            state = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "read image"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "tc1", "type": "function", "function": {"name": "view_image", "arguments": "{}"}}
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "tc1",
                        "content": [
                            {"type": "text", "text": "view_image(/app/x.png)"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        ],
                    },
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
            import time

            # Use live monotonic so remaining budget stays positive.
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
                time_budget_sec=120,
                started_at=time.monotonic(),
                fallback_models=[],
                request_timeout_sec=30,
                rate_limiter=_FakeLimiter(),
                soft_prompt_token_limit=22_000,
                system_prompt="sys",
                tool_schemas=get_tool_schemas("none"),
                backoff_base_sec=0.0,
            )
            final = await graph.ainvoke(state)
            self.assertEqual(final["stop_reason"], "finish_tool")
            self.assertEqual(calls["llm"], 2)
            # Both initial attempt and post-recovery retry went through rate_limiter.acquire.
            self.assertEqual(calls["acquire"], 2)
            self.assertEqual(calls["release"], 1)

    async def test_image_error_recovery_respects_per_task_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            calls = {"llm": 0}

            async def _create(**kwargs):
                calls["llm"] += 1
                raise _make_qwen_500_error()

            fake_client = SimpleNamespace(
                base_url="https://example.invalid/v1",
                chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
            )
            fake_executor = SimpleNamespace(execute=AsyncMock(), inspected_files=set())
            traj = TrajectoryLogger(Path(td), metadata={})
            import time

            graph = build_agent_graph(
                client=fake_client,
                executor=fake_executor,
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=4096,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=120,
                started_at=time.monotonic(),
                fallback_models=[],
                request_timeout_sec=30,
                rate_limiter=None,
                soft_prompt_token_limit=22_000,
                system_prompt="sys",
                tool_schemas=get_tool_schemas("none"),
                backoff_base_sec=0.0,
            )
            msgs = [{"role": "system", "content": "sys"}]
            for i in range(MAX_IMAGE_ERROR_RECOVERIES_PER_TASK + 2):
                msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"img {i}"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        ],
                    }
                )
            state = {
                "messages": msgs,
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
            with self.assertRaises(InternalServerError):
                await graph.ainvoke(state)
            traj_data = json.loads((Path(td) / "trajectory.json").read_text())
            recovered_events = [
                st
                for st in traj_data.get("steps", [])
                if "image_error_recovered" in str(st.get("error_type", ""))
            ]
            self.assertEqual(len(recovered_events), MAX_IMAGE_ERROR_RECOVERIES_PER_TASK)


if __name__ == "__main__":
    unittest.main()
