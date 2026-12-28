"""Offline CPU-only Vietnamese OCR module for harness.

Uses a single ONNX Runtime stack (no PyTorch, no PaddlePaddle, no network calls):
- Text detector: PaddlePaddle/PP-OCRv5_mobile_det_onnx (4.6 MB, Apache 2.0)
- Text recognizer: KV-cached INT8-weight VietOCR vgg_transformer
  (encoder_w8.onnx + decoder_init_w8.onnx + decoder_step_w8.onnx + vocab.txt, 37.9 MB)
- PDF rasterizer: pypdfium2 (pure CPU, Apache 2.0, serialized via module lock for C-library safety)

Key benchmarked behaviors:
- Perspective-warped quad cropping with vertical padding to preserve Vietnamese diacritics.
- Vertical ink-projection whitespace-gap splitting for wide lines (>640 scaled px)
  so VietOCR's 512 px max-width window never truncates long text lines.
- Row grouping and coordinate grounding for both scanned documents and GUI screenshots.
- OpenCV ☑/☒ square checkbox classifier and crimson red-stamp detector.
- Lightweight checkbox & handwriting hints so high-risk pages (handwriting, narrow receipt
  quantities, stamps/signatures) can be selectively verified with view_image / VLM.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.util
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

_REQUIRED_OCR_MODULES: tuple[str, ...] = (
    "onnxruntime",
    "rapidocr_onnxruntime",
    "cv2",
    "numpy",
    "pypdfium2",
)

REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "ppocrv5_mobile_det.onnx",
    "encoder_w8.onnx",
    "decoder_init_w8.onnx",
    "decoder_step_w8.onnx",
    "vocab.txt",
)

_CHECKBOX_SYMBOLS: tuple[str, ...] = (
    "✓",
    "✔",
    "✗",
    "✘",
    "☑",
    "☒",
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
) + _CHECKBOX_SYMBOLS

_CHECKBOX_BOILERPLATE_MARKERS: tuple[str, ...] = (
    "đọc đủ cả",
    "doc du ca",
    "nằm ở một trong các trang",
    "nam o mot trong cac trang",
    "xem ở trang",
    "xem o trang",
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

# PDFium's underlying C library is not guaranteed thread-safe across concurrent document loads.
_PDFIUM_LOCK = threading.Lock()


@dataclass
class CheckboxMark:
    """Visually detected square checkbox icon classified locally via OpenCV."""

    symbol: str  # "☑" or "☒"
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    center: tuple[int, int]  # (cx, cy)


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
    checkbox_count: int = 0
    has_red_stamp_hint: bool = False

    def format_grounded_index(self, max_chars: int = 2400) -> str:
        """Format OCR text with original-pixel center coordinates, grouped by row."""
        if not self.lines:
            return ""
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
    """Locate the offline OCR model directory containing all 5 required files.

    Search order:
    1. VNPT_OCR_MODELS_DIR env var
    2. ST_OSV_OCR_MODELS_DIR env var
    3. /harness/ocr_models
    4. harness/ocr_models (package root)
    5. <repo>/st_osv/ocr_models
    6. package-relative ocr_models/ (harness/src/harness/ocr_models, harness/src/ocr_models)
    7. <module_dir>/models
    """
    candidates: list[Path] = []
    for env_key in ("VNPT_OCR_MODELS_DIR", "ST_OSV_OCR_MODELS_DIR"):
        env_dir = os.environ.get(env_key, "").strip()
        if env_dir:
            candidates.append(Path(env_dir))

    here = Path(__file__).resolve()
    # harness/src/harness/ocr.py -> harness_root = harness/, repo_root = <repo>/
    harness_root = here.parent.parent.parent
    repo_root = harness_root.parent
    candidates.extend([
        Path("/harness/ocr_models"),
        harness_root / "ocr_models",
        repo_root / "st_osv" / "ocr_models",
        here.parent / "ocr_models",
        here.parent.parent / "ocr_models",
        here.parent / "models",
    ])
    for cand in candidates:
        if _dir_has_all_models(cand):
            return cand
    return None


def _is_ocr_disabled_by_env() -> bool:
    for env_key in ("VNPT_DISABLE_LOCAL_OCR", "ST_OSV_DISABLE_LOCAL_OCR"):
        if os.environ.get(env_key, "").strip().lower() in ("1", "true", "yes"):
            return True
    return False


def is_ocr_available() -> bool:
    """Return True iff offline CPU OCR is enabled, runtime deps are installed, and models exist.

    Fast and side-effect-free (does not load ONNX sessions).
    """
    if _is_ocr_disabled_by_env():
        return False
    if _ENGINE_INSTANCE is not None:
        return True
    if _ENGINE_INIT_FAILED:
        return False
    if resolve_ocr_models_dir() is None:
        return False
    for mod_name in _REQUIRED_OCR_MODULES:
        try:
            if importlib.util.find_spec(mod_name) is None:
                return False
        except Exception:  # noqa: BLE001
            return False
    return True


def _resolve_num_threads() -> int:
    raw = (
        os.environ.get("VNPT_OCR_THREADS", "").strip()
        or os.environ.get("ST_OSV_OCR_THREADS", "").strip()
        or "2"
    )
    try:
        return max(1, min(8, int(raw)))
    except ValueError:
        return 2


def resolve_ocr_workers() -> int:
    """Resolve worker thread count for parallel batch OCR execution."""
    raw = (
        os.environ.get("VNPT_OCR_WORKERS", "").strip()
        or os.environ.get("ST_OSV_OCR_WORKERS", "").strip()
        or "4"
    )
    try:
        return max(1, min(6, int(raw)))
    except ValueError:
        return 4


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


def detect_checkbox_marks(img_bgr: Any) -> list[CheckboxMark]:
    """Detect drawn square checkbox icons and classify each as ☑ (checked) or ☒ (crossed).

    Uses binary outer contours with strict 4-side frame darkness, light outer halo,
    and interior symmetry/corner ink classification so single-checkbox tables are
    captured reliably while inline font glyphs and prose text produce zero false positives.
    """
    if img_bgr is None:
        return []
    try:
        import cv2
        import numpy as np

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
        h_img, w_img = gray.shape[:2]
        if h_img < 20 or w_img < 20:
            return []

        bw = (gray < 170).astype(np.uint8) * 255
        contours, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return []

        cands: list[tuple[int, int, int, int, str]] = []
        for idx, cnt in enumerate(contours):
            if hier[0][idx][3] != -1:  # outer contours only
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if not (15 <= w <= 44 and 15 <= h <= 44):
                continue
            aspect = w / float(h)
            if not (0.85 <= aspect <= 1.18):
                continue
            if cv2.contourArea(cnt) / float(w * h) < 0.75:
                continue

            patch = gray[y : y + h, x : x + w]
            corner = max(2, int(round(min(w, h) * 0.16)))
            if corner * 2 >= min(w, h):
                continue
            side_scores = (
                float(np.mean(patch[:2, corner:-corner].min(axis=0) < 165)),
                float(np.mean(patch[-2:, corner:-corner].min(axis=0) < 165)),
                float(np.mean(patch[corner:-corner, :2].min(axis=1) < 165)),
                float(np.mean(patch[corner:-corner, -2:].min(axis=1) < 165)),
            )
            if min(side_scores) < 0.85:
                continue

            # Surrounding 3px halo must be mostly light (excludes solid blocks / letters in words)
            pad_out = 3
            y0o, y1o = max(0, y - pad_out), min(h_img, y + h + pad_out)
            x0o, x1o = max(0, x - pad_out), min(w_img, x + w + pad_out)
            halo_mask = np.ones((y1o - y0o, x1o - x0o), dtype=bool)
            halo_mask[y - y0o : y + h - y0o, x - x0o : x + w - x0o] = False
            halo_vals = gray[y0o:y1o, x0o:x1o][halo_mask]
            if halo_vals.size and float(np.mean(halo_vals > 170)) < 0.80:
                continue

            pad = max(3, int(round(min(w, h) * 0.18)))
            inner = patch[pad : h - pad, pad : w - pad]
            if inner.size < 25:
                continue
            if float(np.mean(inner > 170)) < 0.45:
                continue
            if float(np.mean(inner < 155)) < 0.06:
                continue

            mask = (cv2.resize(inner, (20, 20), interpolation=cv2.INTER_AREA) < 160).astype(np.float32)
            total_ink = float(np.sum(mask))
            flip_h = float(np.sum(mask * mask[:, ::-1]) / max(1e-5, total_ink))
            tl = float(mask[:7, :7].mean())
            br = float(mask[13:, 13:].mean())
            sym = "☒" if (flip_h >= 0.60 and min(tl, br) >= 0.08) else "☑"
            cands.append((x, y, w, h, sym))

        dedup: list[tuple[int, int, int, int, str]] = []
        for cand in sorted(cands, key=lambda t: -(t[2] * t[3])):
            cx = cand[0] + cand[2] * 0.5
            cy = cand[1] + cand[3] * 0.5
            if all(
                abs(cx - (d[0] + d[2] * 0.5)) > 10 or abs(cy - (d[1] + d[3] * 0.5)) > 10
                for d in dedup
            ):
                dedup.append(cand)
        dedup.sort(key=lambda t: (t[1], t[0]))
        return [
            CheckboxMark(
                symbol=sym,
                bbox=(x, y, x + w, y + h),
                center=(x + w // 2, y + h // 2),
            )
            for x, y, w, h, sym in dedup
        ]
    except Exception:  # noqa: BLE001
        return []


def detect_red_stamp_hint(img_bgr: Any) -> bool:
    """Return True when image contains saturated crimson/red ink (stamps/seals).

    Requires G and B to stay close (|G - B| <= 45) so warm orange/sepia subpixel
    anti-aliasing fringes on printed PDF text never trigger false positives.
    """
    if img_bgr is None or getattr(img_bgr, "ndim", 0) != 3 or img_bgr.shape[2] < 3:
        return False
    try:
        import numpy as np

        b = img_bgr[:, :, 0].astype(np.int16)
        g = img_bgr[:, :, 1].astype(np.int16)
        r = img_bgr[:, :, 2].astype(np.int16)
        red_mask = (r >= 150) & ((r - g) >= 80) & ((r - b) >= 80) & (np.abs(g - b) <= 45)
        return float(np.mean(red_mask)) >= 0.0003
    except Exception:  # noqa: BLE001
        return False


def _has_aligned_hollow_checkbox_column(img_bgr: Any) -> bool:
    """Fallback visual check for >=2 vertically aligned empty/hollow square checkboxes."""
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
            if not (15 <= w <= 38 and 15 <= h <= 38):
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

        dedup: list[tuple[int, int, int, int]] = []
        for bx in boxes:
            cx, cy = bx[0] + bx[2] * 0.5, bx[1] + bx[3] * 0.5
            if all(abs(cx - (dx + dw * 0.5)) > 12 or abs(cy - (dy + dh * 0.5)) > 12 for dx, dy, dw, dh in dedup):
                dedup.append(bx)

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


def detect_checkbox_hint(
    img_bgr: Any,
    full_text: str,
    *,
    precomputed_marks: list[CheckboxMark] | None = None,
) -> bool:
    """Return True when image/text likely contains checkbox icons (☑/☒)."""
    marks = precomputed_marks if precomputed_marks is not None else detect_checkbox_marks(img_bgr)
    if marks:
        return True
    if _has_aligned_hollow_checkbox_column(img_bgr):
        return True

    if any(sym in (full_text or "") for sym in _CHECKBOX_SYMBOLS):
        return True

    text_norm = _normalize_match_text(full_text)
    if not any(phrase in text_norm for phrase in _CHECKBOX_PHRASES):
        return False

    # Avoid false positives on prose policies or boilerplate instruction pages that merely
    # reference "dấu tích" / "dấu chéo" while containing zero visual checkbox icons.
    if img_bgr is not None:
        if len(text_norm) >= 350:
            return False
        if any(marker in text_norm for marker in _CHECKBOX_BOILERPLATE_MARKERS):
            return False
    return True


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
        """Run detection + recognition on an OpenCV BGR image (thread-safe, lock-free)."""
        import numpy as np

        h, w = img_bgr.shape[:2]
        cb_marks = detect_checkbox_marks(img_bgr)
        used_cb: set[int] = set()

        t_det0 = time.perf_counter()
        dt_boxes, _ = self._det(img_bgr)
        det_s = time.perf_counter() - t_det0

        grouped_rows = sort_and_group_boxes(dt_boxes)
        lines: list[OCRLine] = []

        t_rec0 = time.perf_counter()
        processed = 0
        stop = False
        for row in grouped_rows:
            for quad in row:
                if max_boxes is not None and processed >= max_boxes:
                    stop = True
                    break
                xs = quad[:, 0]
                ys = quad[:, 1]
                x0 = max(0, int(round(float(np.min(xs)))))
                y0 = max(0, int(round(float(np.min(ys)))))
                x1 = min(w, int(round(float(np.max(xs)))))
                y1 = min(h, int(round(float(np.max(ys)))))
                cx = (x0 + x1) // 2
                cy = (y0 + y1) // 2
                qw = max(1, x1 - x0)
                qh = max(1, y1 - y0)

                matched_cb_idx: int | None = None
                for cb_idx, cb in enumerate(cb_marks):
                    if cb_idx in used_cb:
                        continue
                    cb_x0, cb_y0, cb_x1, cb_y1 = cb.bbox
                    cb_w = max(1, cb_x1 - cb_x0)
                    cb_h = max(1, cb_y1 - cb_y0)
                    if qw > max(48, int(cb_w * 2.5)) or qh > max(48, int(cb_h * 2.5)):
                        continue
                    in_quad = (x0 - 6 <= cb.center[0] <= x1 + 6) and (y0 - 6 <= cb.center[1] <= y1 + 6)
                    in_cb = (cb_x0 - 6 <= cx <= cb_x1 + 6) and (cb_y0 - 6 <= cy <= cb_y1 + 6)
                    if in_quad or in_cb:
                        matched_cb_idx = cb_idx
                        break

                if matched_cb_idx is not None:
                    used_cb.add(matched_cb_idx)
                    cb = cb_marks[matched_cb_idx]
                    lines.append(
                        OCRLine(
                            text=cb.symbol,
                            bbox=cb.bbox,
                            center=cb.center,
                            quad=[[float(px), float(py)] for px, py in quad.tolist()],
                        )
                    )
                    processed += 1
                    continue

                crop = get_rotate_crop_image(img_bgr, quad)
                txt = self._decode_crop(crop)
                processed += 1
                if not txt:
                    continue
                lines.append(
                    OCRLine(
                        text=txt,
                        bbox=(x0, y0, x1, y1),
                        center=(cx, cy),
                        quad=[[float(px), float(py)] for px, py in quad.tolist()],
                    )
                )
            if stop:
                break
        rec_s = time.perf_counter() - t_rec0

        # Inject any visually detected checkboxes missed by the text detector
        for cb_idx, cb in enumerate(cb_marks):
            if cb_idx not in used_cb:
                lines.append(OCRLine(text=cb.symbol, bbox=cb.bbox, center=cb.center))

        # Group lines into horizontal rows sorted top-to-bottom, left-to-right
        lines_sorted = sorted(lines, key=lambda ln: (ln.center[1], ln.bbox[0]))
        grouped_lines: list[list[OCRLine]] = []
        for ln in lines_sorted:
            lh = max(1, ln.bbox[3] - ln.bbox[1])
            placed = False
            for grow in grouped_lines:
                ry = sum(x.center[1] for x in grow) / len(grow)
                rh = sum(max(1, x.bbox[3] - x.bbox[1]) for x in grow) / len(grow)
                if abs(ln.center[1] - ry) < 0.5 * max(lh, rh, 10.0):
                    grow.append(ln)
                    placed = True
                    break
            if not placed:
                grouped_lines.append([ln])

        ordered_lines: list[OCRLine] = []
        row_texts: list[str] = []
        for grow in grouped_lines:
            grow.sort(key=lambda ln: ln.bbox[0])
            ordered_lines.extend(grow)
            parts = [ln.text for ln in grow if ln.text.strip()]
            if parts:
                row_texts.append(" | ".join(parts))

        full_text = "\n".join(row_texts)
        has_cb = detect_checkbox_hint(img_bgr, full_text, precomputed_marks=cb_marks)
        is_hw = detect_handwritten_hint(img_bgr, source_label, full_text)
        has_red = detect_red_stamp_hint(img_bgr)
        return OCRResult(
            lines=ordered_lines,
            rows=row_texts,
            full_text=full_text,
            box_count=len(ordered_lines),
            det_s=round(det_s, 3),
            rec_s=round(rec_s, 3),
            has_checkbox_hint=has_cb,
            is_handwritten_hint=is_hw,
            image_size=(w, h),
            checkbox_count=len(cb_marks),
            has_red_stamp_hint=has_red,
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

    for env_key in ("VNPT_DISABLE_LOCAL_OCR", "ST_OSV_DISABLE_LOCAL_OCR"):
        if os.environ.get(env_key, "").strip().lower() in ("1", "true", "yes"):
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

    with _PDFIUM_LOCK:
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


def render_pdf_pages_bgr(
    pdf_path: Path,
    *,
    dpi: int = 150,
    max_pages: int | None = None,
    pages: list[int] | None = None,
) -> tuple[int, list[tuple[int, Any]]]:
    """Render PDF pages directly to OpenCV BGR arrays in memory via pypdfium2.

    Returns (total_pages, [(1_indexed_page_num, img_bgr), ...]).
    """
    import cv2
    import numpy as np
    import pypdfium2 as pdfium

    scale = dpi / 72.0
    rendered: list[tuple[int, Any]] = []

    with _PDFIUM_LOCK:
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
                    if pil.mode != "RGB":
                        pil = pil.convert("RGB")
                    img_bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
                    rendered.append((idx + 1, img_bgr))
                finally:
                    page.close()
        finally:
            doc.close()
    return total, rendered


def ocr_pdf_local(
    pdf_path: Path,
    *,
    source_label: str = "",
    dpi: int = 150,
    max_pages: int | None = None,
    pages: list[int] | None = None,
    max_workers: int | None = None,
    engine: LocalOCREngine | None = None,
) -> tuple[int, list[tuple[int, OCRResult]]]:
    """Render PDF pages via pypdfium2 and run lock-free offline OCR (parallelized across pages)."""
    eng = engine if engine is not None else get_ocr_engine()
    if eng is None:
        return 0, []

    total, rendered = render_pdf_pages_bgr(
        Path(pdf_path),
        dpi=dpi,
        max_pages=max_pages,
        pages=pages,
    )
    if not rendered:
        return total, []

    label_base = source_label or str(pdf_path)
    workers = max(1, max_workers if max_workers is not None else resolve_ocr_workers())

    if len(rendered) == 1 or workers == 1:
        results = [
            (pnum, eng.ocr_bgr(img_bgr, source_label=f"{label_base}#page={pnum}"))
            for pnum, img_bgr in rendered
        ]
        return total, results

    def _run_page(item: tuple[int, Any]) -> tuple[int, OCRResult]:
        pnum, img_bgr = item
        return pnum, eng.ocr_bgr(img_bgr, source_label=f"{label_base}#page={pnum}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(rendered))) as pool:
        results = list(pool.map(_run_page, rendered))
    return total, results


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


async def ocr_pdf_async(
    pdf_path: Path,
    *,
    source_label: str = "",
    dpi: int = 150,
    max_pages: int | None = None,
    pages: list[int] | None = None,
    max_workers: int | None = None,
) -> tuple[int, list[tuple[int, OCRResult]]] | None:
    """Async wrapper around ocr_pdf_local using asyncio.to_thread."""
    engine = get_ocr_engine()
    if engine is None:
        return None
    try:
        return await asyncio.to_thread(
            ocr_pdf_local,
            Path(pdf_path),
            source_label=source_label,
            dpi=dpi,
            max_pages=max_pages,
            pages=pages,
            max_workers=max_workers,
            engine=engine,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Local PDF OCR failed for %s: %s: %s", source_label or pdf_path, type(exc).__name__, exc)
        return None


__all__ = [
    "REQUIRED_MODEL_FILES",
    "CheckboxMark",
    "OCRLine",
    "OCRResult",
    "LocalOCREngine",
    "resolve_ocr_models_dir",
    "is_ocr_available",
    "resolve_ocr_workers",
    "get_rotate_crop_image",
    "sort_and_group_boxes",
    "split_wide_crop",
    "preprocess_vietocr_crop",
    "detect_checkbox_marks",
    "detect_red_stamp_hint",
    "detect_checkbox_hint",
    "detect_handwritten_hint",
    "get_ocr_engine",
    "reset_ocr_engine_cache",
    "ocr_image_async",
    "render_pdf_pages_local",
    "render_pdf_pages_bgr",
    "render_pdf_pages_async",
    "ocr_pdf_local",
    "ocr_pdf_async",
]
