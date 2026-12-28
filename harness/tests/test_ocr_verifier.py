"""Unit tests for simplified blind-read ocr_verify."""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import APITimeoutError, RateLimitError
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.models import resolve_model_map
from harness.ocr_verifier import (
    OCR_VERIFY_ADDENDUM,
    OCR_VERIFY_SYSTEM_PROMPT,
    OCRVerifier,
    _enhance_for_ocr,
    _to_white_rgb,
    crop_normalized_regions,
    resolve_verifier_model,
    trim_uniform_margins,
)
from harness.ratelimit import RateLimiter
from harness.tools import (
    ToolExecutor,
    _parse_and_validate_args,
    get_tool_schemas,
)
from harness.trajectory import TrajectoryLogger


def _make_fake_response(content: str, *, prompt_tokens: int = 120, completion_tokens: int = 24) -> SimpleNamespace:
    return SimpleNamespace(
        id="chatcmpl-ocr-verify-test",
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _make_rate_limit_error() -> RateLimitError:
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    resp = httpx.Response(429, request=req, json={"error": {"message": "Rate limit exceeded"}})
    return RateLimitError("Rate limit exceeded", response=resp, body=None)


class TestRateLimiterTryAcquire(unittest.IsolatedAsyncioTestCase):
    async def test_try_acquire_respects_busy_tpm_spacing_and_cooldown(self) -> None:
        now = [100.0]
        limiter = RateLimiter(max_rpm=2, max_tpm=1_000, window_sec=60.0, min_interval_sec=1.5, clock=lambda: now[0])

        sid1 = await limiter.try_acquire(600)
        self.assertIsNotNone(sid1)
        self.assertIsNone(await limiter.try_acquire(100))

        now[0] += 2.0
        self.assertIsNone(await limiter.try_acquire(600))

        sid2 = await limiter.try_acquire(300)
        self.assertIsNotNone(sid2)

        now[0] += 2.0
        self.assertIsNone(await limiter.try_acquire(10))

        await limiter.release(sid1)
        await limiter.release(sid2)
        await limiter.on_rate_limit(5.0)
        self.assertIsNone(await limiter.try_acquire(10))

        now[0] += 6.0
        self.assertIsNotNone(await limiter.try_acquire(10))


class TestImagePreprocessing(unittest.TestCase):
    def test_crop_normalized_regions_caps_pads_and_upscales_short_crop(self) -> None:
        img = Image.new("RGB", (1000, 1000), color="white")
        regions = [
            [100, 100, 500, 120],
            [0, 200, 200, 400],
            [200, 200, 400, 400],
            [400, 200, 600, 400],
            [600, 200, 800, 400],
        ]
        crops = crop_normalized_regions(img, regions)
        self.assertEqual(len(crops), 4)
        _, first_crop = crops[0]
        self.assertGreaterEqual(first_crop.height, 48)
        self.assertGreater(first_crop.width, 800)

    def test_trim_uniform_margins_applies_only_to_full_page_not_regions(self) -> None:
        img = Image.new("RGB", (400, 400), color="white")
        draw = ImageDraw.Draw(img)
        # Inner black square centered from (100,100) to (300,300).
        draw.rectangle([100, 100, 300, 300], fill="black")

        full_crops = crop_normalized_regions(img, None)
        self.assertEqual(full_crops[0][0], "full_page")
        # Full page trimmed to ~232x232 (content + 16px padding).
        self.assertLess(full_crops[0][1].width, 320)

        # With explicit normalized region [250, 250, 750, 750], MUST crop from untrimmed 400x400 image.
        reg_crops = crop_normalized_regions(img, [[250, 250, 750, 750]])
        self.assertEqual(len(reg_crops), 1)
        # Center of cropped region must be black (100..300 in 400px image).
        rc = reg_crops[0][1]
        self.assertEqual(rc.getpixel((rc.width // 2, rc.height // 2)), (0, 0, 0))

    def test_enhance_for_ocr_preserves_dimensions_and_mode(self) -> None:
        img = Image.new("RGB", (120, 80), color=(200, 200, 200))
        enhanced = _enhance_for_ocr(img)
        self.assertEqual(enhanced.size, img.size)
        self.assertEqual(enhanced.mode, "RGB")

    def test_to_white_rgb_composites_transparent_rgba_and_pa(self) -> None:
        rgba = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
        rgba.putpixel((10, 10), (0, 0, 0, 255))
        rgb = _to_white_rgb(rgba)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(rgb.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(rgb.getpixel((10, 10)), (0, 0, 0))

        pa = Image.new("PA", (10, 10), (0, 0))
        pa.putpixel((5, 5), (255, 255))
        rgb_pa = _to_white_rgb(pa)
        self.assertEqual(rgb_pa.getpixel((0, 0)), (255, 255, 255))


class TestModelOrderResolution(unittest.TestCase):
    def test_round2_model_order_safety(self) -> None:
        raw = "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"
        mmap = resolve_model_map(raw, fallback_model_id="vnptai-hackathon-2026/v-flash")
        self.assertEqual(resolve_verifier_model(mmap), ("vnptai-hackathon-2026/v-swift", "v-swift"))
        self.assertEqual(
            resolve_verifier_model(mmap, preferred_model="v-flash"),
            ("vnptai-hackathon-2026/v-flash", "v-flash"),
        )


class TestOCRVerifierGuardrails(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.img_path = self.tmp_dir / "receipt.png"
        Image.new("RGBA", (500, 400), color=(255, 255, 255, 0)).save(self.img_path)
        self.model_map = {
            "v-flash": "vnptai-hackathon-2026/v-flash",
            "v-swift": "vnptai-hackathon-2026/v-swift",
            "v-pro": "vnptai-hackathon-2026/v-pro",
        }
        self.trajectory = TrajectoryLogger(self.tmp_dir, metadata={"agent": "test"}, secrets=[])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_blind_read_payload_temp_zero_with_options_and_aux_tokens(self) -> None:
        mock_create = AsyncMock(return_value=_make_fake_response("1.250.000", prompt_tokens=150, completion_tokens=10))
        scoped_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))
        mock_with_options = MagicMock(return_value=scoped_client)
        client = SimpleNamespace(with_options=mock_with_options)
        limiter = RateLimiter(max_rpm=10, max_tpm=100_000, window_sec=60.0, min_interval_sec=0.0)
        verifier = OCRVerifier(
            client=client,
            model_map=self.model_map,
            rate_limiter=limiter,
            trajectory=self.trajectory,
            started_at=time.monotonic(),
            time_budget_sec=600.0,
        )

        res = await verifier.verify(
            local_image_path=self.img_path,
            display_path="/app/files/receipt.png",
            page=1,
            question="Read the total amount",
            regions=[[100, 100, 800, 250]],
        )

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["vlm"], "1.250.000")
        self.assertNotIn("agree", res)
        self.assertNotIn("ocr_local", res)
        self.assertNotIn("agree", OCR_VERIFY_ADDENDUM.lower())
        self.assertEqual(res["calls_used"], 1)
        mock_with_options.assert_called_once_with(max_retries=0)

        call_kwargs = mock_create.call_args.kwargs
        self.assertEqual(call_kwargs["temperature"], 0.0)
        self.assertNotIn("tool_choice", call_kwargs)
        self.assertIn("[UNREADABLE]", call_kwargs["messages"][0]["content"])
        self.assertIn("NEVER guess or alter numbers", call_kwargs["messages"][0]["content"])

        traj_data = json.loads((self.tmp_dir / "trajectory.json").read_text(encoding="utf-8"))
        self.assertEqual(traj_data["totals"]["steps"], 0)
        self.assertEqual(traj_data["totals"]["prompt_tokens"], 150)
        self.assertEqual(traj_data["totals"]["completion_tokens"], 10)
        self.assertEqual(traj_data["totals"]["total_tokens"], 160)
        self.assertEqual(traj_data["aux_calls"][0]["response_id"], "chatcmpl-ocr-verify-test")

    async def test_429_and_cancelled_error_release_slot_and_isolate_cooldown(self) -> None:
        mock_create = AsyncMock(side_effect=_make_rate_limit_error())
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))
        limiter = RateLimiter(max_rpm=10, max_tpm=100_000, window_sec=60.0, min_interval_sec=0.5)
        verifier = OCRVerifier(
            client=client,
            model_map=self.model_map,
            rate_limiter=limiter,
            trajectory=self.trajectory,
            started_at=time.monotonic(),
            time_budget_sec=600.0,
            max_calls=1,
        )

        res = await verifier.verify(
            local_image_path=self.img_path,
            display_path="/app/files/receipt.png",
            page=1,
            question="Total?",
        )
        self.assertEqual(res["status"], "fallback_error")
        self.assertEqual(res["error"], "RateLimitError")
        self.assertEqual(res["calls_used"], 1)
        self.assertEqual(limiter._cooldown_until, 0.0)
        self.assertEqual(limiter._adaptive_interval, 0.5)
        self.assertEqual(len(limiter._records), 0)

        res2 = await verifier.verify(
            local_image_path=self.img_path,
            display_path="/app/files/receipt.png",
            page=1,
            question="Total?",
        )
        self.assertEqual(res2["status"], "skipped_call_cap")

        # CancelledError releases slot and re-raises.
        mock_cancel = AsyncMock(side_effect=asyncio.CancelledError())
        c_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_cancel)))
        limiter2 = RateLimiter(max_rpm=10, max_tpm=100_000, window_sec=60.0, min_interval_sec=0.0)
        v_cancel = OCRVerifier(
            client=c_client,
            model_map=self.model_map,
            rate_limiter=limiter2,
            trajectory=None,
            started_at=time.monotonic(),
            time_budget_sec=600.0,
        )
        with self.assertRaises(asyncio.CancelledError):
            await v_cancel.verify(
                local_image_path=self.img_path,
                display_path="/app/files/receipt.png",
                page=1,
                question="Total?",
            )
        self.assertEqual(len(limiter2._records), 0)

    async def test_encoding_error_does_not_leak_rate_limiter_slot(self) -> None:
        mock_create = AsyncMock(return_value=_make_fake_response("ok"))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))
        limiter = RateLimiter(max_rpm=10, max_tpm=100_000, window_sec=60.0, min_interval_sec=0.0)
        verifier = OCRVerifier(
            client=client,
            model_map=self.model_map,
            rate_limiter=limiter,
            trajectory=None,
            started_at=time.monotonic(),
            time_budget_sec=600.0,
        )
        with patch("harness.ocr_verifier.encode_pil_image_data_uri", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                await verifier.verify(
                    local_image_path=self.img_path,
                    display_path="/app/files/receipt.png",
                    page=1,
                    question="Total?",
                )
        self.assertEqual(len(limiter._records), 0)

    async def test_busy_skip_cap_prevents_retry_loop(self) -> None:
        mock_create = AsyncMock(return_value=_make_fake_response("ok"))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))
        limiter = RateLimiter(max_rpm=1, max_tpm=100_000, window_sec=60.0, min_interval_sec=0.0)
        await limiter.try_acquire(100)
        verifier = OCRVerifier(
            client=client,
            model_map=self.model_map,
            rate_limiter=limiter,
            trajectory=None,
            started_at=time.monotonic(),
            time_budget_sec=600.0,
            max_busy_skips=2,
        )
        r1 = await verifier.verify(local_image_path=self.img_path, display_path="/app/r.png", page=1, question="Q?")
        r2 = await verifier.verify(local_image_path=self.img_path, display_path="/app/r.png", page=1, question="Q?")
        r3 = await verifier.verify(local_image_path=self.img_path, display_path="/app/r.png", page=1, question="Q?")
        self.assertEqual(r1["status"], "skipped_rate_limit_busy")
        self.assertEqual(r2["status"], "skipped_busy_cap")
        self.assertEqual(r3["status"], "skipped_busy_cap")
        self.assertEqual(r1["calls_used"], 0)
        mock_create.assert_not_called()

    async def test_timeout_and_time_budget_guards(self) -> None:
        req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
        mock_create = AsyncMock(side_effect=APITimeoutError(request=req))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))
        verifier = OCRVerifier(
            client=client,
            model_map=self.model_map,
            rate_limiter=None,
            trajectory=None,
            started_at=time.monotonic(),
            time_budget_sec=600.0,
            max_calls=1,
            min_remaining_sec=180.0,
        )
        res_timeout = await verifier.verify(
            local_image_path=self.img_path,
            display_path="/app/files/receipt.png",
            page=1,
            question="Total?",
        )
        self.assertEqual(res_timeout["status"], "fallback_error")
        self.assertEqual(res_timeout["error"], "APITimeoutError")
        self.assertEqual(res_timeout["calls_used"], 1)

        verifier_low_time = OCRVerifier(
            client=client,
            model_map=self.model_map,
            rate_limiter=None,
            trajectory=None,
            started_at=time.monotonic() - 450.0,
            time_budget_sec=600.0,
            min_remaining_sec=180.0,
        )
        res_time = await verifier_low_time.verify(
            local_image_path=self.img_path,
            display_path="/app/files/receipt.png",
            page=1,
            question="Total?",
        )
        self.assertEqual(res_time["status"], "skipped_time_budget")


class TestToolSchemaAndExecutor(unittest.IsolatedAsyncioTestCase):
    def test_schema_gating_and_arg_validation(self) -> None:
        off_names = [s["function"]["name"] for s in get_tool_schemas("none", enable_ocr_verify=False)]
        on_schemas = get_tool_schemas("none", enable_ocr_verify=True)
        on_names = [s["function"]["name"] for s in on_schemas]
        self.assertNotIn("ocr_verify", off_names)
        self.assertIn("ocr_verify", on_names)
        verify_schema = next(s for s in on_schemas if s["function"]["name"] == "ocr_verify")
        self.assertNotIn("ocr_local", verify_schema["function"]["description"])
        self.assertNotIn("agree", verify_schema["function"]["description"])
        self.assertIn("Do not include guessed", verify_schema["function"]["parameters"]["properties"]["question"]["description"])

        args, err = _parse_and_validate_args(
            "ocr_verify",
            json.dumps({"path": "/app/a.png", "question": "Read total", "page": 2, "regions": [[0, 0, 500, 500]]}),
        )
        self.assertIsNone(err)
        self.assertEqual(args["page"], 2)

        _, bad_box_err = _parse_and_validate_args(
            "ocr_verify",
            json.dumps({"path": "/app/a.png", "question": "Read", "regions": [[500, 0, 200, 500]]}),
        )
        self.assertIsNotNone(bad_box_err)

    async def test_executor_disabled_returns_error(self) -> None:
        executor = ToolExecutor(SimpleNamespace(), gui_mode="none", ocr_verifier=None)
        result = await executor.execute(
            "ocr_verify",
            json.dumps({"path": "/app/sample.png", "question": "Read total"}),
        )
        self.assertTrue(result.is_error)
        parsed = json.loads(result.text)
        self.assertEqual(parsed["status"], "disabled")
        self.assertNotIn("agree", parsed)
        self.assertNotIn("ocr_local", parsed)

    async def test_executor_pdf_pdftoppm_fallback_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rendered_png = Path(td) / "page-1.png"
            Image.new("RGB", (300, 200), color="white").save(rendered_png)
            fake_pdf = Path(td) / "doc.pdf"
            fake_pdf.write_bytes(b"%PDF-1.4 dummy")
            exec_cmds: list[str] = []

            class _FakeEnv:
                async def download_file(self, source_path: str, target_path: Path) -> None:
                    if source_path.endswith(".pdf"):
                        shutil.copy(fake_pdf, target_path)
                    else:
                        shutil.copy(rendered_png, target_path)

                async def exec(self, command: str, timeout_sec: int = 30) -> SimpleNamespace:
                    exec_cmds.append(command)
                    if "pdftoppm" in command:
                        return SimpleNamespace(stdout="", stderr="", return_code=1)
                    return SimpleNamespace(stdout="", stderr="", return_code=0)

            fake_verifier = SimpleNamespace(verify=AsyncMock(return_value={"status": "ok", "vlm": "123"}))
            executor = ToolExecutor(_FakeEnv(), gui_mode="none", ocr_verifier=fake_verifier)
            with patch("harness.tools.render_pdf_pages_local", side_effect=ModuleNotFoundError("pypdfium2")):
                result = await executor.execute(
                    "ocr_verify",
                    json.dumps({"path": "/app/doc.pdf", "question": "Read total", "page": 2}),
                )

            self.assertTrue(result.is_error)
            # Cleanup rm -f runs even when pdftoppm fails with empty stdout.
            self.assertTrue(any("pdftoppm" in c for c in exec_cmds))
            self.assertTrue(any("rm -f" in c for c in exec_cmds))

    def test_system_prompt_distinguishes_empty_and_unreadable(self) -> None:
        self.assertIn("[EMPTY]", OCR_VERIFY_SYSTEM_PROMPT)
        self.assertIn("[UNREADABLE]", OCR_VERIFY_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
