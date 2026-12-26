"""Offline CPU-only Vietnamese OCR module for st_osv.

Uses a single ONNX Runtime stack (no PyTorch, no PaddlePaddle, no network calls):
- Text detector: PaddlePaddle/PP-OCRv5_mobile_det_onnx (4.6 MB, Apache 2.0)
- Text recognizer: KV-cached INT8-weight VietOCR vgg_transformer
  (encoder_w8.onnx + decoder_init_w8.onnx + decoder_step_w8.onnx + vocab.txt, 37.9 MB)
- PDF rasterizer: pypdfium2 (pure CPU, Apache 2.0)

Key benchmarked behaviors:
- Perspective-warped quad cropping with vertical padding to preserve Vietnamese diacritics.
- Vertical ink-projection whitespace-gap splitting for wide lines (>640 scaled px)
  so VietOCR's 512 px max-width window never truncates long text lines.
- Row grouping and coordinate grounding for both scanned documents and GUI screenshots.
- Lightweight checkbox & handwriting hints so high-risk pages (checkboxes/strikethrough,
  handwriting, stamps/signatures) can still be escalated to VLM verification.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "ppocrv5_mobile_det.onnx",
    "encoder_w8.onnx",
    "decoder_init_w8.onnx",
    "decoder_step_w8.onnx",
    "vocab.txt",
)

_CHECKBOX_PHRASES: tuple[str, ...] = (
    "dấu tích",
    "dau tich",
    "dấu chéo",
    "dau cheo",
    "chỉ lấy dòng",
    "chi lay dong",
    "chỉ áp dụng dòng",
    "chi ap dung dong",
    "chỉ dùng dòng",
    "chi dung dong",
    "dấu kiểm soát",
    "dau kiem soat",
    "✓",
    "✔",
    "✗",
    "✘",
    "☑",
    "☒",
)

_HANDWRITTEN_KEYWORDS: tuple[str, ...] = (
    "viet_tay",
    "viết tay",
    "viet tay",
    "handwrit",
    "phieu_thu",
    "phiếu thu",
    "phieuthu",
    "viết bằng chữ",
    "mẫu số 01-tt",
)


@dataclass
class OCRLine:
    """Single detected & recognized text box in original image pixel coordinates."""

    text: str
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    center: tuple[int, int]  # (cx, cy)
    quad: list[list[float]] = field(default_factory=list)


@dataclass
class OCRResult:
    """Structured OCR output for one image."""

    lines: list[OCRLine]
    rows: list[str]
    full_text: str
    box_count: int
    det_s: float
    rec_s: float
    has_checkbox_hint: bool
    is_handwritten_hint: bool
    image_size: tuple[int, int]  # (width, height)

    def format_grounded_index(self, max_chars: int = 2400) -> str:
        """Format OCR text with original-pixel center coordinates, grouped by row."""
        if not self.lines:
            return ""
        # Group OCRLine objects into rows matching sort_and_group_boxes tolerance
        items = sorted(self.lines, key=lambda ln: (ln.center[1], ln.bbox[0]))
        grouped: list[list[OCRLine]] = []
        for ln in items:
            h = max(1, ln.bbox[3] - ln.bbox[1])
            placed = False
            for row in grouped:
                ry = sum(x.center[1] for x in row) / len(row)
                rh = sum(max(1, x.bbox[3] - x.bbox[1]) for x in row) / len(row)
                if abs(ln.center[1] - ry) < 0.5 * max(h, rh, 10.0):
                    row.append(ln)
                    placed = True
                    break
            if not placed:
                grouped.append([ln])

        out_lines: list[str] = []
        used = 0
        for row in grouped:
            row.sort(key=lambda ln: ln.bbox[0])
            row_str = " | ".join(
                f"({ln.center[0]},{ln.center[1]}) {ln.text}"
                for ln in row
                if ln.text.strip()
            )
            if not row_str:
                continue
            if used + len(row_str) + 1 > max_chars:
                out_lines.append("... (OCR index truncated)")
                break
            out_lines.append(row_str)
            used += len(row_str) + 1
        return "\n".join(out_lines)


def _normalize_match_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "").lower()).strip()


def _dir_has_all_models(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return all((directory / name).is_file() for name in REQUIRED_MODEL_FILES)


def resolve_ocr_models_dir() -> Path | None:
    """Locate the offline OCR model directory containing all 5 required files."""
    candidates: list[Path] = []
    env_dir = os.environ.get("ST_OSV_OCR_MODELS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path("/harness/ocr_models"),
        Path(__file__).resolve().parent.parent / "ocr_models",
        Path(__file__).resolve().parent / "models",
    ])
    for cand in candidates:
        if _dir_has_all_models(cand):
            return cand
    return None


def _resolve_num_threads() -> int:
    raw = os.environ.get("ST_OSV_OCR_THREADS", "2").strip()
    try:
        return max(1, min(8, int(raw)))
    except ValueError:
        return 2


def get_rotate_crop_image(
    img_bgr: Any,
    points: Any,
    *,
    pad_v_ratio: float = 0.08,
    pad_h_ratio: float = 0.02,
) -> Any:
    """Perspective-warp a 4-point quad into an axis-aligned deskewed line crop.

    Applies small vertical padding so top/bottom Vietnamese diacritics are not clipped.
    """
    import cv2
    import numpy as np

    pts = np.array(points, dtype=np.float32)
    w1 = float(np.linalg.norm(pts[0] - pts[1]))
    w2 = float(np.linalg.norm(pts[2] - pts[3]))
    h1 = float(np.linalg.norm(pts[0] - pts[3]))
    h2 = float(np.linalg.norm(pts[1] - pts[2]))
    crop_w = max(1, int(max(w1, w2)))
    crop_h = max(1, int(max(h1, h2)))

    v_left = pts[3] - pts[0]
    v_right = pts[2] - pts[1]
    pad_l = v_left * pad_v_ratio
    pad_r = v_right * pad_v_ratio
    pts_padded = np.array(
        [
            pts[0] - pad_l,
            pts[1] - pad_r,
            pts[2] + pad_r,
            pts[3] + pad_l,
        ],
        dtype=np.float32,
    )
    crop_h = max(1, int(round(crop_h * (1.0 + 2.0 * pad_v_ratio))))

    h_top = pts[1] - pts[0]
    h_bot = pts[2] - pts[3]
    pts_padded = np.array(
        [
            pts_padded[0] - h_top * pad_h_ratio,
            pts_padded[1] + h_top * pad_h_ratio,
            pts_padded[2] + h_bot * pad_h_ratio,
            pts_padded[3] - h_bot * pad_h_ratio,
        ],
        dtype=np.float32,
    )
    crop_w = max(1, int(round(crop_w * (1.0 + 2.0 * pad_h_ratio))))

    pts_std = np.float32(
        [
            [0, 0],
            [crop_w, 0],
            [crop_w, crop_h],
            [0, crop_h],
        ]
    )
    mat = cv2.getPerspectiveTransform(pts_padded, pts_std)
    dst = cv2.warpPerspective(
        img_bgr,
        mat,
        (crop_w, crop_h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    if dst.shape[0] * 1.0 / max(1, dst.shape[1]) >= 1.5:
        dst = np.rot90(dst)
    return dst


def sort_and_group_boxes(boxes: Any) -> list[list[Any]]:
    """Sort detected quads top-to-bottom and group into left-to-right horizontal rows."""
    import numpy as np

    if boxes is None or len(boxes) == 0:
        return []
    items = []
    for b in boxes:
        arr = np.asarray(b, dtype=np.float32)
        ys = arr[:, 1]
        xs = arr[:, 0]
        yc = float(np.mean(ys))
        xl = float(np.min(xs))
        h = float(np.max(ys) - np.min(ys))
        items.append((yc, xl, h, arr))
    items.sort(key=lambda t: (t[0], t[1]))

    rows: list[list[tuple[float, float, float, Any]]] = []
    for item in items:
        yc, _, h, _ = item
        placed = False
        for row in rows:
            ryc = sum(x[0] for x in row) / len(row)
            rh = sum(x[2] for x in row) / len(row)
            if abs(yc - ryc) < 0.5 * max(h, rh, 10.0):
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    grouped: list[list[Any]] = []
    for row in rows:
        row.sort(key=lambda t: t[1])
        grouped.append([t[3] for t in row])
    return grouped


def split_wide_crop(
    crop_bgr: Any,
    *,
    max_scaled_w: int = 512,
    split_thresh_w: int = 640,
) -> list[Any]:
    """Split ultra-wide line crops at quiet whitespace gaps so width stays within VietOCR limits."""
    import cv2
    import numpy as np

    h, w = crop_bgr.shape[:2]
    scaled_w = 32.0 * w / max(1, h)
    if scaled_w <= split_thresh_w:
        return [crop_bgr]

    n_chunks = int(math.ceil(scaled_w / float(max_scaled_w)))
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    thresh = float(np.percentile(gray, 85)) - 25.0
    ink = (gray < thresh).astype(np.float32)
    col_ink = ink.sum(axis=0)
    k_size = max(3, int(round(h * 0.15)))
    smooth = np.convolve(col_ink, np.ones(k_size, dtype=np.float32), mode="same")

    cuts = [0]
    for i in range(1, n_chunks):
        ideal = int(round(w * i / n_chunks))
        win = max(20, int(round(w * 0.10)))
        lo = max(cuts[-1] + 20, ideal - win)
        hi = min(w - 20, ideal + win)
        if lo >= hi:
            cuts.append(ideal)
        else:
            cuts.append(lo + int(np.argmin(smooth[lo:hi])))
    cuts.append(w)

    parts = [crop_bgr[:, a:b] for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 4]
    return parts or [crop_bgr]


def preprocess_vietocr_crop(crop_bgr: Any, *, max_width: int = 512) -> Any:
    """Convert a BGR line crop to float32 NCHW [1, 3, 32, W] in [0, 1] for VietOCR ONNX."""
    import cv2
    import numpy as np

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    new_w = max(32, min(max_width, int(round(32 * w / max(1, h)))))
    interp = cv2.INTER_AREA if h > 32 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (new_w, 32), interpolation=interp)
    return (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def detect_checkbox_hint(img_bgr: Any, full_text: str) -> bool:
    """Return True when image/text likely contains checkbox icons (☑/☒) needing VLM check."""
    text_norm = _normalize_match_text(full_text)
    if any(phrase in text_norm for phrase in _CHECKBOX_PHRASES):
        return True

    if img_bgr is None:
        return False

    try:
        import cv2
        import numpy as np

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
        edges = cv2.Canny(gray, 60, 180)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            if peri < 48 or peri > 180:
                continue
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            x, y, w, h = cv2.boundingRect(approx)
            if not (13 <= w <= 38 and 13 <= h <= 38):
                continue
            aspect = w / float(h)
            if not (0.85 <= aspect <= 1.18):
                continue
            border = gray[y : y + h, x : x + w]
            edge_dark = float(
                np.mean(
                    np.concatenate([border[0, :], border[-1, :], border[:, 0], border[:, -1]]) < 140
                )
            )
            inner = border[3 : h - 3, 3 : w - 3]
            inner_light = float(np.mean(inner > 160)) if inner.size else 0.0
            if edge_dark >= 0.45 and inner_light >= 0.40:
                boxes.append((x, y, w, h))

        # Deduplicate near-identical contours (inner & outer borders of the same checkbox)
        dedup: list[tuple[int, int, int, int]] = []
        for bx in boxes:
            cx, cy = bx[0] + bx[2] * 0.5, bx[1] + bx[3] * 0.5
            if all(abs(cx - (dx + dw * 0.5)) > 12 or abs(cy - (dy + dh * 0.5)) > 12 for dx, dy, dw, dh in dedup):
                dedup.append(bx)

        # Look for >=2 square checkbox-sized boxes aligned vertically in a column
        for i in range(len(dedup)):
            cx_i = dedup[i][0] + dedup[i][2] * 0.5
            aligned = 1
            for j in range(i + 1, len(dedup)):
                cx_j = dedup[j][0] + dedup[j][2] * 0.5
                if abs(cx_i - cx_j) <= 18:
                    aligned += 1
                    if aligned >= 2:
                        return True
    except Exception:  # noqa: BLE001
        return False
    return False


def detect_handwritten_hint(img_bgr: Any, source_label: str, full_text: str) -> bool:
    """Return True when document likely contains cursive handwriting needing VLM check.

    Uses explicit Vietnamese handwriting/receipt keywords rather than raw blue-pixel ratios,
    since subpixel anti-aliased printed PDFs carry blue fringes on neutral black text.
    """
    del img_bgr
    combined = _normalize_match_text(f"{source_label} {full_text}")
    return any(kw in combined for kw in _HANDWRITTEN_KEYWORDS)


class LocalOCREngine:
    """Thread-safe offline ONNX Runtime OCR engine (PP-OCRv5_mobile_det + KV-cached vietocr_w8)."""

    def __init__(self, models_dir: Path, *, num_threads: int | None = None) -> None:
        import onnxruntime as ort
        from rapidocr_onnxruntime.ch_ppocr_det import TextDetector

        self.models_dir = Path(models_dir)
        self.num_threads = num_threads if num_threads is not None else _resolve_num_threads()
        self._lock = threading.Lock()

        det_path = self.models_dir / "ppocrv5_mobile_det.onnx"
        enc_path = self.models_dir / "encoder_w8.onnx"
        init_path = self.models_dir / "decoder_init_w8.onnx"
        step_path = self.models_dir / "decoder_step_w8.onnx"
        vocab_path = self.models_dir / "vocab.txt"

        det_cfg = {
            "model_path": str(det_path),
            "use_cuda": False,
            "use_dml": False,
            "intra_op_num_threads": self.num_threads,
            "inter_op_num_threads": 1,
            "limit_side_len": 1280,
            "limit_type": "max",
            "thresh": 0.3,
            "box_thresh": 0.55,
            "max_candidates": 1000,
            "unclip_ratio": 1.6,
            "use_dilation": False,
            "score_mode": "fast",
        }
        self._det = TextDetector(det_cfg)

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._enc = ort.InferenceSession(str(enc_path), so, providers=["CPUExecutionProvider"])
        self._dec_init = ort.InferenceSession(str(init_path), so, providers=["CPUExecutionProvider"])
        self._dec_step = ort.InferenceSession(str(step_path), so, providers=["CPUExecutionProvider"])
        self._enc_input_name = self._enc.get_inputs()[0].name
        self._vocab = vocab_path.read_text(encoding="utf-8").splitlines()

    def _decode_crop(self, crop_bgr: Any, max_steps: int = 128) -> str:
        import numpy as np

        parts = split_wide_crop(crop_bgr, max_scaled_w=512, split_thresh_w=640)
        out_parts: list[str] = []
        for part in parts:
            if part.shape[0] < 2 or part.shape[1] < 2:
                continue
            x = preprocess_vietocr_crop(part, max_width=512)
            mem = self._enc.run(None, {self._enc_input_name: x})[0]
            cross_k, cross_v = self._dec_init.run(None, {"memory": mem})
            past_k = np.zeros((6, 8, 0, 32), dtype=np.float32)
            past_v = np.zeros((6, 8, 0, 32), dtype=np.float32)
            tok = 1  # <sos>
            ids: list[int] = []
            for pos in range(max_steps):
                logits, past_k, past_v = self._dec_step.run(
                    None,
                    {
                        "token": np.array([tok], dtype=np.int64),
                        "pos": np.array([pos], dtype=np.int64),
                        "past_k": past_k,
                        "past_v": past_v,
                        "cross_k": cross_k,
                        "cross_v": cross_v,
                    },
                )
                tok = int(logits.argmax())
                if tok == 2:  # <eos>
                    break
                if 4 <= tok < len(self._vocab):
                    ids.append(tok)
            text = "".join(self._vocab[i] for i in ids).strip()
            if text:
                out_parts.append(text)
        return " ".join(out_parts)

    def ocr_bgr(
        self,
        img_bgr: Any,
        *,
        source_label: str = "",
        max_boxes: int | None = None,
    ) -> OCRResult:
        """Run detection + recognition on an OpenCV BGR image."""
        import numpy as np

        h, w = img_bgr.shape[:2]
        with self._lock:
            t_det0 = time.perf_counter()
            dt_boxes, _ = self._det(img_bgr)
            det_s = time.perf_counter() - t_det0

            grouped_rows = sort_and_group_boxes(dt_boxes)
            lines: list[OCRLine] = []
            row_texts: list[str] = []

            t_rec0 = time.perf_counter()
            processed = 0
            stop = False
            for row in grouped_rows:
                parts: list[str] = []
                for quad in row:
                    if max_boxes is not None and processed >= max_boxes:
                        stop = True
                        break
                    crop = get_rotate_crop_image(img_bgr, quad)
                    txt = self._decode_crop(crop)
                    processed += 1
                    if not txt:
                        continue
                    xs = quad[:, 0]
                    ys = quad[:, 1]
                    x0 = max(0, int(round(float(np.min(xs)))))
                    y0 = max(0, int(round(float(np.min(ys)))))
                    x1 = min(w, int(round(float(np.max(xs)))))
                    y1 = min(h, int(round(float(np.max(ys)))))
                    cx = (x0 + x1) // 2
                    cy = (y0 + y1) // 2
                    lines.append(
                        OCRLine(
                            text=txt,
                            bbox=(x0, y0, x1, y1),
                            center=(cx, cy),
                            quad=[[float(px), float(py)] for px, py in quad.tolist()],
                        )
                    )
                    parts.append(txt)
                if parts:
                    row_texts.append(" | ".join(parts))
                if stop:
                    break
            rec_s = time.perf_counter() - t_rec0

        full_text = "\n".join(row_texts)
        has_cb = detect_checkbox_hint(img_bgr, full_text)
        is_hw = detect_handwritten_hint(img_bgr, source_label, full_text)
        return OCRResult(
            lines=lines,
            rows=row_texts,
            full_text=full_text,
            box_count=len(lines),
            det_s=round(det_s, 3),
            rec_s=round(rec_s, 3),
            has_checkbox_hint=has_cb,
            is_handwritten_hint=is_hw,
            image_size=(w, h),
        )

    def ocr_image(
        self,
        image_path: Path,
        *,
        source_label: str = "",
        max_boxes: int | None = None,
    ) -> OCRResult:
        """Load an image file (handling EXIF/alpha cleanly) and run offline OCR."""
        import cv2
        import numpy as np
        from PIL import Image, ImageOps

        with Image.open(image_path) as raw:
            pil_img = ImageOps.exif_transpose(raw)
            if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
                rgba = pil_img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                pil_img = bg
            elif pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            rgb = np.asarray(pil_img)
        img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return self.ocr_bgr(img_bgr, source_label=source_label or str(image_path), max_boxes=max_boxes)


_ENGINE_LOCK = threading.Lock()
_ENGINE_INSTANCE: LocalOCREngine | None = None
_ENGINE_INIT_FAILED = False


def get_ocr_engine() -> LocalOCREngine | None:
    """Return the lazy-initialized process-wide LocalOCREngine, or None if unavailable/disabled."""
    global _ENGINE_INSTANCE, _ENGINE_INIT_FAILED

    if os.environ.get("ST_OSV_DISABLE_LOCAL_OCR", "").strip().lower() in ("1", "true", "yes"):
        return None
    if _ENGINE_INSTANCE is not None:
        return _ENGINE_INSTANCE
    if _ENGINE_INIT_FAILED:
        return None

    with _ENGINE_LOCK:
        if _ENGINE_INSTANCE is not None:
            return _ENGINE_INSTANCE
        if _ENGINE_INIT_FAILED:
            return None
        models_dir = resolve_ocr_models_dir()
        if models_dir is None:
            logger.info("Local OCR models not found; offline OCR disabled.")
            _ENGINE_INIT_FAILED = True
            return None
        try:
            _ENGINE_INSTANCE = LocalOCREngine(models_dir)
            logger.info(
                "Initialized offline LocalOCREngine from %s (threads=%d)",
                models_dir,
                _ENGINE_INSTANCE.num_threads,
            )
            return _ENGINE_INSTANCE
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialize LocalOCREngine: %s: %s", type(exc).__name__, exc)
            _ENGINE_INIT_FAILED = True
            return None


def reset_ocr_engine_cache() -> None:
    """Clear the cached engine singleton (used by unit tests)."""
    global _ENGINE_INSTANCE, _ENGINE_INIT_FAILED
    with _ENGINE_LOCK:
        _ENGINE_INSTANCE = None
        _ENGINE_INIT_FAILED = False


async def ocr_image_async(
    image_path: Path,
    *,
    source_label: str = "",
    max_boxes: int | None = None,
) -> OCRResult | None:
    """Run offline CPU OCR on an image file without blocking the asyncio event loop."""
    engine = get_ocr_engine()
    if engine is None:
        return None
    try:
        return await asyncio.to_thread(
            engine.ocr_image,
            Path(image_path),
            source_label=source_label,
            max_boxes=max_boxes,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Local OCR failed for %s: %s: %s", source_label or image_path, type(exc).__name__, exc)
        return None


def render_pdf_pages_local(
    pdf_path: Path,
    out_dir: Path,
    *,
    dpi: int = 150,
    max_pages: int | None = None,
    pages: list[int] | None = None,
) -> list[tuple[int, Path]]:
    """Render PDF pages (1-indexed page numbers) to PNG files locally via pypdfium2."""
    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    scale = dpi / 72.0
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", pdf_path.stem)[:40] or "doc"
    rendered: list[tuple[int, Path]] = []

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total = len(doc)
        if pages is not None:
            indices = [p - 1 for p in pages if 1 <= p <= total]
        else:
            limit = total if max_pages is None else min(total, max(0, max_pages))
            indices = list(range(limit))

        for idx in indices:
            page = doc[idx]
            try:
                bmp = page.render(scale=scale)
                pil = bmp.to_pil()
                out_path = out_dir / f"{stem}_p{idx + 1:03d}.png"
                pil.save(out_path, format="PNG")
                rendered.append((idx + 1, out_path))
            finally:
                page.close()
    finally:
        doc.close()
    return rendered


async def render_pdf_pages_async(
    pdf_path: Path,
    out_dir: Path,
    *,
    dpi: int = 150,
    max_pages: int | None = None,
    pages: list[int] | None = None,
) -> list[tuple[int, Path]]:
    """Async wrapper around render_pdf_pages_local using asyncio.to_thread."""
    return await asyncio.to_thread(
        render_pdf_pages_local,
        Path(pdf_path),
        Path(out_dir),
        dpi=dpi,
        max_pages=max_pages,
        pages=pages,
    )


__all__ = [
    "REQUIRED_MODEL_FILES",
    "OCRLine",
    "OCRResult",
    "LocalOCREngine",
    "resolve_ocr_models_dir",
    "get_rotate_crop_image",
    "sort_and_group_boxes",
    "split_wide_crop",
    "preprocess_vietocr_crop",
    "detect_checkbox_hint",
    "detect_handwritten_hint",
    "get_ocr_engine",
    "reset_ocr_engine_cache",
    "ocr_image_async",
    "render_pdf_pages_local",
    "render_pdf_pages_async",
]
