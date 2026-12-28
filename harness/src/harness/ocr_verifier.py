"""Opt-in, isolated blind-read multimodal OCR verifier for Track 2.

Designed to double-check high-risk handwritten fields, tilted receipt digits,
and flagged arithmetic mismatches without polluting the main agent context or
triggering shared rate-limit cooldowns/retries.
"""
from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path
from typing import Any

from openai import APITimeoutError, AsyncOpenAI, RateLimitError
from PIL import Image, ImageChops, ImageEnhance, ImageOps

from .models import build_completion_kwargs
from .ratelimit import RateLimiter
from .trajectory import TrajectoryLogger

DEFAULT_OCR_VERIFY_MAX_CALLS = 3
DEFAULT_OCR_VERIFY_MAX_BUSY_SKIPS = 3
DEFAULT_OCR_VERIFY_MIN_REMAINING_SEC = 180.0
DEFAULT_OCR_VERIFY_TIMEOUT_SEC = 30.0
MAX_OCR_VERIFY_REGIONS = 4
OCR_VERIFY_MAX_SIDE = 1600
OCR_VERIFY_REGION_PAD_RATIO = 0.04
OCR_VERIFY_MIN_CROP_HEIGHT = 64
OCR_VERIFY_MAX_TOKENS = 1024

_EST_BASE_TOKENS = 1200
_EST_TOKENS_PER_IMAGE = 1800

OCR_VERIFY_SYSTEM_PROMPT = (
    "You are a strict visual OCR transcription assistant. "
    "Read ONLY what is visibly printed or handwritten in the attached image(s), "
    "preserving exact Vietnamese diacritics, names, codes, dates, and digits. "
    "NEVER guess or alter numbers to make arithmetic totals match — discrepancies "
    "in source documents may be intentional. "
    "If a requested field or box is intentionally blank, unfilled, or unsigned "
    "(e.g., an empty signature box or blank cell), output [EMPTY]. "
    "If requested text or digits are visibly present but blurred, smudged, crossed out, "
    "or illegible, output [UNREADABLE] for that part instead of guessing. "
    "Be concise and answer the question directly."
)

OCR_VERIFY_ADDENDUM = (
    "\nOptional OCR verification tool:\n"
    "- ocr_verify(path, question, page, regions): blind-reads cropped high-risk regions "
    "(handwritten fields, tilted receipt digits, or arithmetic mismatches) in an isolated "
    "VLM call and returns {status, vlm} text without adding images to chat history. "
    "Use it ONLY on uncertain/high-stakes fields (never on clean printed PDFs)."
)


def _to_white_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image to RGB, compositing transparency onto a white background."""
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


def trim_uniform_margins(
    img: Image.Image,
    *,
    tolerance: int = 12,
    padding: int = 16,
) -> Image.Image:
    """Auto-trim excessive uniform margins while keeping content safe (ported from st_osv)."""
    rgb = _to_white_rgb(img)
    w, h = rgb.size
    if w < 64 or h < 64:
        return rgb
    bg_color = rgb.getpixel((0, 0))
    bg = Image.new("RGB", rgb.size, bg_color)
    diff = ImageChops.difference(rgb, bg).convert("L")
    mask = diff.point(lambda p: 255 if p > tolerance else 0)
    bbox = mask.getbbox()
    if not bbox:
        return rgb
    x0 = max(0, bbox[0] - padding)
    y0 = max(0, bbox[1] - padding)
    x1 = min(w, bbox[2] + padding)
    y1 = min(h, bbox[3] + padding)
    crop_w, crop_h = x1 - x0, y1 - y0
    if crop_w < w * 0.25 or crop_h < h * 0.25:
        return rgb
    if crop_w >= w - 8 and crop_h >= h - 8:
        return rgb
    return rgb.crop((x0, y0, x1, y1))


def _enhance_for_ocr(img: Image.Image) -> Image.Image:
    """Apply light contrast and sharpness enhancement for faint/handwritten text."""
    out = ImageOps.autocontrast(img, cutoff=1)
    out = ImageEnhance.Contrast(out).enhance(1.2)
    out = ImageEnhance.Sharpness(out).enhance(1.3)
    return out


def crop_normalized_regions(
    img: Image.Image,
    regions: list[list[float | int]] | None,
    *,
    max_regions: int = MAX_OCR_VERIFY_REGIONS,
    pad_ratio: float = OCR_VERIFY_REGION_PAD_RATIO,
    min_crop_height: int = OCR_VERIFY_MIN_CROP_HEIGHT,
) -> list[tuple[str, Image.Image]]:
    """Crop normalized [x0, y0, x1, y1] (0..1000) regions with padding and small-crop upscale.

    When no regions are provided, trims uniform outer margins on the full page.
    Never trims before cropping normalized regions so coordinates stay exact.
    """
    if not regions:
        return [("full_page", trim_uniform_margins(img))]

    w, h = img.size
    crops: list[tuple[str, Image.Image]] = []
    for idx, box in enumerate(regions[:max_regions], start=1):
        x0_n, y0_n, x1_n, y1_n = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        x0 = x0_n / 1000.0 * w
        y0 = y0_n / 1000.0 * h
        x1 = x1_n / 1000.0 * w
        y1 = y1_n / 1000.0 * h
        pad_x = max(2.0, (x1 - x0) * pad_ratio)
        pad_y = max(2.0, (y1 - y0) * pad_ratio)
        left = max(0, int(round(x0 - pad_x)))
        top = max(0, int(round(y0 - pad_y)))
        right = min(w, int(round(x1 + pad_x)))
        bottom = min(h, int(round(y1 + pad_y)))
        if right <= left or bottom <= top:
            continue
        crop_img = img.crop((left, top, right, bottom))
        if crop_img.height < min_crop_height:
            scale = 2
            crop_img = crop_img.resize(
                (max(1, crop_img.width * scale), max(1, crop_img.height * scale)),
                Image.Resampling.LANCZOS,
            )
        label = f"region_{idx} [{int(x0_n)},{int(y0_n)},{int(x1_n)},{int(y1_n)}]"
        crops.append((label, crop_img))

    return crops if crops else [("full_page", trim_uniform_margins(img))]


def encode_pil_image_data_uri(
    img: Image.Image,
    *,
    max_side: int = OCR_VERIFY_MAX_SIDE,
    enhance: bool = True,
) -> str:
    """Resize preserving aspect ratio, optionally enhance contrast, and base64-encode."""
    work = _to_white_rgb(img) if img.mode != "L" else img
    if max(work.size) > max_side:
        scale = max_side / float(max(work.size))
        new_size = (max(1, int(round(work.width * scale))), max(1, int(round(work.height * scale))))
        work = work.resize(new_size, Image.Resampling.LANCZOS)
    if enhance:
        work = _enhance_for_ocr(work)

    buf = io.BytesIO()
    if work.mode == "L":
        work.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        work.save(buf, format="JPEG", quality=88, optimize=True)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def resolve_verifier_model(
    model_map: dict[str, str],
    preferred_model: str | None = None,
) -> tuple[str, str] | None:
    """Resolve the verifier model dynamically from VNPTAI_MODELS mapping (Round 2 order-safe)."""
    if not model_map:
        return None
    pref = (preferred_model or "").strip().lower()
    if pref:
        for short_name, full_id in model_map.items():
            if short_name.lower() == pref or full_id.lower() == pref:
                return full_id, short_name
    for fallback_short in ("v-swift", "v-pro", "v-flash"):
        if fallback_short in model_map:
            return model_map[fallback_short], fallback_short
    short_name, full_id = next(iter(model_map.items()))
    return full_id, short_name


class OCRVerifier:
    """Isolated, fail-open blind-read VLM verifier for high-risk OCR regions."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model_map: dict[str, str],
        rate_limiter: RateLimiter | None,
        trajectory: TrajectoryLogger | None,
        started_at: float,
        time_budget_sec: float,
        preferred_model: str | None = None,
        max_calls: int = DEFAULT_OCR_VERIFY_MAX_CALLS,
        max_busy_skips: int = DEFAULT_OCR_VERIFY_MAX_BUSY_SKIPS,
        min_remaining_sec: float = DEFAULT_OCR_VERIFY_MIN_REMAINING_SEC,
        timeout_sec: float = DEFAULT_OCR_VERIFY_TIMEOUT_SEC,
    ) -> None:
        self._client = client
        self._resolved = resolve_verifier_model(model_map, preferred_model=preferred_model)
        self._rate_limiter = rate_limiter
        self._trajectory = trajectory
        self._started_at = float(started_at)
        self._time_budget_sec = float(time_budget_sec)
        self._max_calls = max(0, int(max_calls))
        self._max_busy_skips = max(0, int(max_busy_skips))
        self._min_remaining_sec = max(0.0, float(min_remaining_sec))
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._calls_used = 0
        self._busy_skips = 0

    @property
    def calls_used(self) -> int:
        return self._calls_used

    @property
    def busy_skips(self) -> int:
        return self._busy_skips

    @property
    def model_info(self) -> tuple[str, str] | None:
        return self._resolved

    def _base_result(
        self,
        *,
        status: str,
        display_path: str,
        page: int,
        question: str,
        error: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": status,
            "model": self._resolved[1] if self._resolved else None,
            "path": display_path,
            "page": page,
            "question": question,
            "vlm": None,
            "calls_used": self._calls_used,
            "max_calls": self._max_calls,
        }
        if error is not None:
            out["error"] = error
        if note is not None:
            out["note"] = note
        return out

    async def verify(
        self,
        *,
        local_image_path: Path,
        display_path: str,
        page: int,
        question: str,
        regions: list[list[float | int]] | None = None,
    ) -> dict[str, Any]:
        """Run a single blind-read verification call against cropped image regions."""
        if self._resolved is None:
            return self._base_result(
                status="skipped_no_model",
                display_path=display_path,
                page=page,
                question=question,
            )

        if self._calls_used >= self._max_calls:
            return self._base_result(
                status="skipped_call_cap",
                display_path=display_path,
                page=page,
                question=question,
                note="OCR verification call cap reached; do not retry ocr_verify.",
            )

        if self._busy_skips >= self._max_busy_skips:
            return self._base_result(
                status="skipped_busy_cap",
                display_path=display_path,
                page=page,
                question=question,
                note="Rate limiter stayed busy repeatedly; stop calling ocr_verify and use existing OCR/tools.",
            )

        remaining = self._time_budget_sec - (time.monotonic() - self._started_at)
        if remaining < self._min_remaining_sec:
            return self._base_result(
                status="skipped_time_budget",
                display_path=display_path,
                page=page,
                question=question,
            )

        # Prepare image crops, prompt payload, and completion kwargs BEFORE reserving a
        # RateLimiter slot so encoding/validation errors can never leak a slot.
        with Image.open(local_image_path) as raw_img:
            img = _to_white_rgb(ImageOps.exif_transpose(raw_img)).copy()
        crops = crop_normalized_regions(img, regions)

        full_model_id, short_name = self._resolved
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Document: {display_path} (page {page})\n"
                    f"Question: {question}\n"
                    f"Read only the attached image crop(s) carefully. "
                    f"Return exact text/numbers visible; mark unclear text as [UNREADABLE]."
                ),
            }
        ]
        for label, crop_img in crops:
            user_content.append({"type": "text", "text": f"Image: {label}"})
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encode_pil_image_data_uri(crop_img)},
                }
            )

        completion_kwargs = build_completion_kwargs(
            short_name=short_name,
            reasoning="off",
            max_tokens=OCR_VERIFY_MAX_TOKENS,
        )
        completion_kwargs.pop("tool_choice", None)
        completion_kwargs["temperature"] = 0.0

        est_tokens = _EST_BASE_TOKENS + _EST_TOKENS_PER_IMAGE * len(crops)
        slot_id: int | None = None
        if self._rate_limiter is not None:
            slot_id = await self._rate_limiter.try_acquire(est_tokens)
            if slot_id is None:
                self._busy_skips += 1
                if self._busy_skips >= self._max_busy_skips:
                    return self._base_result(
                        status="skipped_busy_cap",
                        display_path=display_path,
                        page=page,
                        question=question,
                        note="Rate limiter stayed busy repeatedly; stop calling ocr_verify and use existing OCR/tools.",
                    )
                return self._base_result(
                    status="skipped_rate_limit_busy",
                    display_path=display_path,
                    page=page,
                    question=question,
                )

        # Count every dispatched attempt against max_calls so repeated timeouts/429s stay bounded.
        self._calls_used += 1
        try:
            call_client = (
                self._client.with_options(max_retries=0)
                if hasattr(self._client, "with_options")
                else self._client
            )
            response = await asyncio.wait_for(
                call_client.chat.completions.create(
                    model=full_model_id,
                    messages=[
                        {"role": "system", "content": OCR_VERIFY_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    timeout=self._timeout_sec,
                    **completion_kwargs,
                ),
                timeout=self._timeout_sec + 1.0,
            )
        except asyncio.CancelledError:
            if self._rate_limiter is not None and slot_id is not None:
                await self._rate_limiter.release(slot_id)
            raise
        except (RateLimitError, APITimeoutError, asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
            # Strictly isolated: release slot and fail open without calling on_rate_limit().
            if self._rate_limiter is not None and slot_id is not None:
                await self._rate_limiter.release(slot_id)
            return self._base_result(
                status="fallback_error",
                display_path=display_path,
                page=page,
                question=question,
                error=type(exc).__name__,
            )

        choice = response.choices[0] if getattr(response, "choices", None) else None
        msg = getattr(choice, "message", None) if choice is not None else None
        vlm_text = (getattr(msg, "content", None) or "").strip()

        usage_obj = getattr(response, "usage", None)
        prompt_t = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        comp_t = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        total_t = int(getattr(usage_obj, "total_tokens", 0) or (prompt_t + comp_t))
        if self._rate_limiter is not None and slot_id is not None:
            await self._rate_limiter.record_usage(slot_id, total_t)
        if self._trajectory is not None:
            self._trajectory.record_aux_call(
                kind="ocr_verify",
                model=full_model_id,
                response_id=getattr(response, "id", None),
                usage={
                    "prompt_tokens": prompt_t,
                    "completion_tokens": comp_t,
                    "total_tokens": total_t,
                },
                detail=f"{display_path}#page={page} regions={len(crops)}",
            )

        return {
            "status": "ok",
            "model": short_name,
            "path": display_path,
            "page": page,
            "question": question,
            "vlm": vlm_text,
            "calls_used": self._calls_used,
            "max_calls": self._max_calls,
        }


__all__ = [
    "DEFAULT_OCR_VERIFY_MAX_BUSY_SKIPS",
    "DEFAULT_OCR_VERIFY_MAX_CALLS",
    "DEFAULT_OCR_VERIFY_MIN_REMAINING_SEC",
    "DEFAULT_OCR_VERIFY_TIMEOUT_SEC",
    "MAX_OCR_VERIFY_REGIONS",
    "OCR_VERIFY_ADDENDUM",
    "OCR_VERIFY_SYSTEM_PROMPT",
    "OCRVerifier",
    "_enhance_for_ocr",
    "_to_white_rgb",
    "crop_normalized_regions",
    "encode_pil_image_data_uri",
    "resolve_verifier_model",
    "trim_uniform_margins",
]
