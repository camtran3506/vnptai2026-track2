"""Offline CPU Hybrid OCR module (Pipeline 1 — Option 1) for harness.

Pipeline 1 — Hybrid OCR (no VLM / no semantic LM during inference):
1. Optional document orientation: ``PP-LCNet_x1_0_doc_ori`` (ONNX, 0/90/180/270 deg)
2. Optional layout detection: ``PP-DocLayout-S`` (ONNX, 23 structural classes)
3. Text detection (printed + handwritten): ``PaddlePaddle/PP-OCRv5_mobile_det`` (ONNX)
4. Line grouping, reading order & coordinate/visual script router (no semantic LM)
5. Optional textline orientation: ``PP-LCNet_x0_25_textline_ori`` (ONNX, 0/180 deg)
6. Dual recognition:
   - Printed Vietnamese (primary): **VietOCR ``vgg_transformer`` INT8 KV-cached**
     (``encoder_w8.onnx`` + ``decoder_init_w8.onnx`` + ``decoder_step_w8.onnx`` +
     ``vocab.txt``, ``[1, 3, 32, W]``, 233 chars with full Vietnamese diacritics)
   - Handwritten Vietnamese: ``DAIR-Group/HTR-ConvText`` (``hands-vnondb.pth`` or
     TCM-stripped ``htr_convtext_vnondb[_int8].onnx``, ``[1, 1, 64, 512]``, CTC only)
   - Optional printed fallback: ``PaddlePaddle/latin_PP-OCRv5_mobile_rec`` (ONNX, ``[1, 3, 48, W]``)
7. Optional table structure parsing: ``SLANet_plus`` (ONNX, ``[1, 3, 488, 488]``)
8. Structured JSON + rule/regex/coordinate-based parsing (``OCRResult.to_structured_dict``)

Also preserves OpenCV ☑/☒ checkbox classification, crimson red-stamp detection,
and non-blocking asyncio wrappers used by ``harness.tools``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import html as html_lib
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

from .htr_convtext import (
    HTR_IMG_HEIGHT,
    HTR_IMG_WIDTH,
    VNOND_ALPHABET,
    is_torch_available,
    load_htr_convtext_checkpoint,
)

logger = logging.getLogger(__name__)

_REQUIRED_OCR_MODULES: tuple[str, ...] = (
    "onnxruntime",
    "rapidocr_onnxruntime",
    "cv2",
    "numpy",
    "pypdfium2",
)

# Core filenames inside models_dir.
DET_MODEL_FILE = "ppocrv5_mobile_det.onnx"
VIETOCR_ENC_FILE = "encoder_w8.onnx"
VIETOCR_DEC_INIT_FILE = "decoder_init_w8.onnx"
VIETOCR_DEC_STEP_FILE = "decoder_step_w8.onnx"
VIETOCR_VOCAB_FILE = "vocab.txt"
LATIN_REC_MODEL_FILE = "latin_ppocrv5_mobile_rec.onnx"
LATIN_REC_DICT_FILE = "latin_ppocrv5_dict.txt"
LATIN_REC_YML_FILE = "latin_ppocrv5_inference.yml"
HTR_ONNX_INT8_FILE = "htr_convtext_vnondb_int8.onnx"
HTR_ONNX_FILE = "htr_convtext_vnondb.onnx"
HTR_PTH_FILE = "hands-vnondb.pth"
HTR_VOCAB_FILE = "htr_convtext_vocab.txt"

# Optional structural/orientation filenames inside models_dir.
DOC_ORI_MODEL_FILE = "pp_lcnet_x1_0_doc_ori.onnx"
TEXTLINE_ORI_MODEL_FILE = "pp_lcnet_x0_25_textline_ori.onnx"
DOC_LAYOUT_MODEL_FILE = "pp_doclayout_s.onnx"
DOC_LAYOUT_LABELS_FILE = "pp_doclayout_s_labels.txt"
DOC_LAYOUT_YML_FILE = "pp_doclayout_s_inference.yml"
SLANET_MODEL_FILE = "slanet_plus.onnx"
SLANET_DICT_FILE = "slanet_plus_dict.txt"
SLANET_YML_FILE = "slanet_plus_inference.yml"

REQUIRED_MODEL_FILES: tuple[str, ...] = (
    DET_MODEL_FILE,
    VIETOCR_ENC_FILE,
    VIETOCR_DEC_INIT_FILE,
    VIETOCR_DEC_STEP_FILE,
    VIETOCR_VOCAB_FILE,
)

OPTIONAL_MODEL_FILES: tuple[str, ...] = (
    HTR_ONNX_INT8_FILE,
    HTR_ONNX_FILE,
    HTR_PTH_FILE,
    HTR_VOCAB_FILE,
    LATIN_REC_MODEL_FILE,
    LATIN_REC_DICT_FILE,
    DOC_ORI_MODEL_FILE,
    TEXTLINE_ORI_MODEL_FILE,
    DOC_LAYOUT_MODEL_FILE,
    SLANET_MODEL_FILE,
)

# Built-in 23 PaddleX PP-DocLayout-S classes (fallback when labels file is absent).
DEFAULT_DOC_LAYOUT_LABELS: tuple[str, ...] = (
    "paragraph_title",
    "image",
    "text",
    "number",
    "abstract",
    "content",
    "figure_title",
    "formula",
    "table",
    "table_title",
    "reference",
    "doc_title",
    "footnote",
    "header",
    "algorithm",
    "footer",
    "seal",
    "chart_title",
    "chart",
    "formula_number",
    "header_image",
    "footer_image",
    "aside_text",
)

# Built-in 48 SLANet_plus HTML structure tokens from official inference.yml.
DEFAULT_SLANET_DICT: tuple[str, ...] = (
    "<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>", "<td>", "<td", ">", "</td>",
    *(f' colspan="{i}"' for i in range(2, 21)),
    *(f' rowspan="{i}"' for i in range(2, 21)),
)

DOC_ORI_LABELS: tuple[int, ...] = (0, 90, 180, 270)
TEXTLINE_ORI_LABELS: tuple[int, ...] = (0, 180)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_CHECKBOX_SYMBOLS: tuple[str, ...] = ("✓", "✔", "✗", "✘", "☑", "☒")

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
class LayoutBlock:
    """Detected document layout region from PP-DocLayout-S."""

    label: str
    score: float
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)


@dataclass
class TableRegion:
    """Parsed table structure from SLANet_plus with OCR text mapped into cells."""

    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    html: str
    rows: list[list[str]]


@dataclass
class OCRLine:
    """Single detected & recognized text box in original image pixel coordinates."""

    text: str
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    center: tuple[int, int]  # (cx, cy)
    quad: list[list[float]] = field(default_factory=list)
    confidence: float = 1.0
    recognizer: str = ""  # "vietocr_int8" | "htr_convtext" | "latin_ppocrv5" | "checkbox"


@dataclass
class OCRResult:
    """Structured Hybrid OCR output for one image/page."""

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
    orientation_deg: int = 0
    layout_blocks: list[LayoutBlock] = field(default_factory=list)
    tables: list[TableRegion] = field(default_factory=list)
    recognizers_used: list[str] = field(default_factory=list)
    handwritten_line_count: int = 0
    printed_line_count: int = 0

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

    def to_structured_dict(self) -> dict[str, Any]:
        """Serialize OCR text, coordinates, layout blocks, tables, and rule-based KV pairs."""
        return {
            "image_size": list(self.image_size),
            "orientation_deg": self.orientation_deg,
            "recognizers_used": list(self.recognizers_used),
            "flags": {
                "checkbox_count": self.checkbox_count,
                "has_checkbox_hint": bool(self.has_checkbox_hint),
                "has_red_stamp_hint": bool(self.has_red_stamp_hint),
                "is_handwritten_hint": bool(self.is_handwritten_hint),
                "handwritten_lines": self.handwritten_line_count,
                "printed_lines": self.printed_line_count,
            },
            "layout_blocks": [
                {"label": b.label, "score": round(float(b.score), 3), "bbox": list(b.bbox)}
                for b in self.layout_blocks
            ],
            "tables": [
                {"bbox": list(t.bbox), "html": t.html, "rows": t.rows}
                for t in self.tables
            ],
            "key_values": extract_key_values_from_rows(self.rows),
            "rows": list(self.rows),
            "lines": [
                {
                    "text": ln.text,
                    "bbox": list(ln.bbox),
                    "confidence": round(float(ln.confidence), 3),
                    "recognizer": ln.recognizer,
                }
                for ln in self.lines
            ],
        }


def _normalize_match_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "").lower()).strip()


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _has_vietocr_recognizer(directory: Path) -> bool:
    return all(
        (directory / fname).is_file()
        for fname in (
            VIETOCR_ENC_FILE,
            VIETOCR_DEC_INIT_FILE,
            VIETOCR_DEC_STEP_FILE,
            VIETOCR_VOCAB_FILE,
        )
    )


def _has_latin_recognizer(directory: Path) -> bool:
    if not (directory / LATIN_REC_MODEL_FILE).is_file():
        return False
    return (directory / LATIN_REC_DICT_FILE).is_file() or (directory / LATIN_REC_YML_FILE).is_file()


def _has_htr_recognizer(directory: Path) -> bool:
    return (
        (directory / HTR_ONNX_INT8_FILE).is_file()
        or (directory / HTR_ONNX_FILE).is_file()
        or (directory / HTR_PTH_FILE).is_file()
    )


def _dir_has_all_models(directory: Path) -> bool:
    """Return True when PP-OCRv5_mobile_det and at least one Pipeline 1 recognizer exist."""
    if not directory.is_dir():
        return False
    if not (directory / DET_MODEL_FILE).is_file():
        return False
    return (
        _has_vietocr_recognizer(directory)
        or _has_htr_recognizer(directory)
        or _has_latin_recognizer(directory)
    )


def resolve_ocr_models_dir() -> Path | None:
    """Locate the offline Hybrid OCR model directory.

    Search order:
    1. VNPT_OCR_MODELS_DIR env var
    2. ST_OSV_OCR_MODELS_DIR env var
    3. /harness/ocr_models
    4. harness/ocr_models (package root)
    5. <repo>/st_osv/ocr_models
    6. <module_dir>/models
    """
    candidates: list[Path] = []
    for env_key in ("VNPT_OCR_MODELS_DIR", "ST_OSV_OCR_MODELS_DIR"):
        env_dir = os.environ.get(env_key, "").strip()
        if env_dir:
            candidates.append(Path(env_dir))

    here = Path(__file__).resolve()
    harness_root = here.parent.parent.parent
    repo_root = harness_root.parent
    candidates.extend(
        [
            Path("/harness/ocr_models"),
            harness_root / "ocr_models",
            repo_root / "st_osv" / "ocr_models",
            here.parent / "ocr_models",
            here.parent.parent / "ocr_models",
            here.parent / "models",
        ]
    )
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
    """Return True iff offline CPU Hybrid OCR is enabled, runtime deps are installed, and models exist.

    Fast and side-effect-free (does not load ONNX/PyTorch sessions).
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


def _read_cgroup_v2_cpu_max(path: Path) -> int | None:
    """Parse a cgroup v2 cpu.max file and return conservative floored CPU count."""
    try:
        if not path.is_file():
            return None
        parts = path.read_text(encoding="utf-8").strip().split()
        if len(parts) >= 2 and parts[0] != "max":
            quota = int(parts[0])
            period = int(parts[1])
            if quota > 0 and period > 0:
                # Floor fractional quotas (e.g. 1.5 vCPU -> 1) to avoid CFS throttling.
                return max(1, quota // period)
    except (OSError, ValueError):
        return None
    return None


def _read_cgroup_v1_cfs(quota_path: Path, period_path: Path) -> int | None:
    """Parse cgroup v1 cfs_quota_us/cfs_period_us and return conservative floored CPU count."""
    try:
        if not (quota_path.is_file() and period_path.is_file()):
            return None
        quota = int(quota_path.read_text(encoding="utf-8").strip())
        period = int(period_path.read_text(encoding="utf-8").strip())
        if quota > 0 and period > 0:
            # Floor fractional quotas (e.g. 1.5 vCPU -> 1) to avoid CFS throttling.
            return max(1, quota // period)
    except (OSError, ValueError):
        return None
    return None


def _iter_cgroup_dirs(root: Path, rel_path: str) -> list[Path]:
    """Return cgroup directories from leaf up to root, ignoring unsafe path segments."""
    segments = [seg for seg in rel_path.split("/") if seg and seg not in (".", "..")]
    dirs: list[Path] = []
    for end in range(len(segments), -1, -1):
        dirs.append(root.joinpath(*segments[:end]) if end else root)
    return dirs


def _parse_proc_self_cgroup(proc_cgroup_path: Path) -> tuple[str | None, str | None]:
    """Return (cgroup_v2_rel, cgroup_v1_cpu_rel) parsed from /proc/self/cgroup."""
    v2_rel: str | None = None
    v1_rel: str | None = None
    try:
        if not proc_cgroup_path.is_file():
            return None, None
        for line in proc_cgroup_path.read_text(encoding="utf-8").splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            hier_id, controllers, rel = parts
            if hier_id == "0" and controllers == "":
                v2_rel = rel
            elif "cpu" in controllers.split(","):
                v1_rel = rel
    except OSError:
        return None, None
    return v2_rel, v1_rel


def _detect_effective_cpus(
    *,
    cgroup_v2_path: Path | None = None,
    cgroup_v1_quota_path: Path | None = None,
    cgroup_v1_period_path: Path | None = None,
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    cgroup_v2_root: Path = Path("/sys/fs/cgroup"),
    cgroup_v1_cpu_root: Path = Path("/sys/fs/cgroup/cpu"),
) -> int:
    """Return effective CPU limit honoring Linux cgroup v2/v1 quotas inside containers."""
    try:
        host_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        host_cpus = os.cpu_count() or 2
    host_cpus = max(1, int(host_cpus or 2))

    limits: list[int] = []
    explicit_flat_override = any(
        p is not None for p in (cgroup_v2_path, cgroup_v1_quota_path, cgroup_v1_period_path)
    )
    if explicit_flat_override:
        if cgroup_v2_path is not None:
            lim = _read_cgroup_v2_cpu_max(cgroup_v2_path)
            if lim is not None:
                limits.append(lim)
        if cgroup_v1_quota_path is not None and cgroup_v1_period_path is not None:
            lim = _read_cgroup_v1_cfs(cgroup_v1_quota_path, cgroup_v1_period_path)
            if lim is not None:
                limits.append(lim)
    else:
        v2_rel, v1_rel = _parse_proc_self_cgroup(proc_cgroup_path)
        for d in _iter_cgroup_dirs(cgroup_v2_root, v2_rel or ""):
            lim = _read_cgroup_v2_cpu_max(d / "cpu.max")
            if lim is not None:
                limits.append(lim)

        v1_roots: list[Path] = [cgroup_v1_cpu_root]
        if (
            cgroup_v1_cpu_root == Path("/sys/fs/cgroup/cpu")
            and Path("/sys/fs/cgroup/cpu,cpuacct").is_dir()
        ):
            v1_roots.append(Path("/sys/fs/cgroup/cpu,cpuacct"))
        for v1_root in v1_roots:
            for d in _iter_cgroup_dirs(v1_root, v1_rel or ""):
                lim = _read_cgroup_v1_cfs(d / "cpu.cfs_quota_us", d / "cpu.cfs_period_us")
                if lim is not None:
                    limits.append(lim)

    if limits:
        return max(1, min(host_cpus, *limits))
    return host_cpus


def _default_ocr_parallelism(eff_cpus: int | None = None) -> tuple[int, int]:
    """Choose (workers, intra_op_threads) such that workers * intra_op_threads <= eff_cpus."""
    cpus = max(1, int(eff_cpus if eff_cpus is not None else _detect_effective_cpus()))
    if cpus <= 1:
        return 1, 1
    if cpus == 2:
        return 2, 1
    if cpus == 3:
        return 3, 1
    return min(4, max(1, cpus // 2)), 2


def _parse_env_int_clamped(primary_key: str, fallback_key: str, lo: int, hi: int) -> int | None:
    raw = os.environ.get(primary_key, "").strip() or os.environ.get(fallback_key, "").strip()
    if not raw:
        return None
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return None


def _resolve_ocr_parallelism(eff_cpus: int | None = None) -> tuple[int, int]:
    """Resolve (workers, intra_op_threads), keeping auto dimension within eff_cpus."""
    cpus = max(1, int(eff_cpus if eff_cpus is not None else _detect_effective_cpus()))
    default_workers, default_threads = _default_ocr_parallelism(cpus)
    explicit_workers = _parse_env_int_clamped("VNPT_OCR_WORKERS", "ST_OSV_OCR_WORKERS", 1, 6)
    explicit_threads = _parse_env_int_clamped("VNPT_OCR_THREADS", "ST_OSV_OCR_THREADS", 1, 8)
    if explicit_workers is not None and explicit_threads is not None:
        return explicit_workers, explicit_threads
    if explicit_workers is not None:
        return explicit_workers, max(1, min(default_threads, cpus // explicit_workers))
    if explicit_threads is not None:
        return max(1, min(default_workers, cpus // explicit_threads)), explicit_threads
    return default_workers, default_threads


def _resolve_num_threads() -> int:
    return _resolve_ocr_parallelism()[1]


def resolve_ocr_workers() -> int:
    """Resolve worker thread count for parallel batch OCR execution."""
    return _resolve_ocr_parallelism()[0]


def _resolve_rec_mode() -> str:
    raw = os.environ.get("VNPT_OCR_REC_MODE", "hybrid").strip().lower()
    if raw in ("hybrid", "printed", "handwritten"):
        return raw
    return "hybrid"


# ---------------------------------------------------------------------------
# Dictionary loading, CTC decoding & preprocessing helpers
# ---------------------------------------------------------------------------


def load_paddle_character_dict(
    models_dir: Path,
    dict_filename: str,
    yml_filename: str | None = None,
    *,
    use_space_char: bool = True,
) -> list[str]:
    """Load a PaddleOCR character dictionary from ``.txt`` or ``inference.yml``.

    Returns ``['[blank]', *chars]`` ready for CTC index decoding.
    """
    chars: list[str] = []
    dict_path = Path(models_dir) / dict_filename
    yml_path = (Path(models_dir) / yml_filename) if yml_filename else None

    if dict_path.is_file():
        chars = dict_path.read_text(encoding="utf-8").splitlines()
    elif yml_path is not None and yml_path.is_file():
        import yaml

        data = yaml.safe_load(yml_path.read_text(encoding="utf-8")) or {}
        raw_chars = (data.get("PostProcess") or {}).get("character_dict") or []
        chars = [str(c) for c in raw_chars]
    else:
        raise FileNotFoundError(
            f"Missing character dictionary: neither {dict_path} nor {yml_path} exists"
        )

    if use_space_char and " " not in chars:
        chars.append(" ")
    return ["[blank]"] + chars


def _load_list_or_yml(
    models_dir: Path,
    txt_filename: str,
    yml_filename: str,
    yml_key: str,
    fallback: tuple[str, ...],
) -> list[str]:
    txt_path = Path(models_dir) / txt_filename
    if txt_path.is_file():
        items = [ln for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln]
        if items:
            return items
    yml_path = Path(models_dir) / yml_filename
    if yml_path.is_file():
        try:
            import yaml

            data = yaml.safe_load(yml_path.read_text(encoding="utf-8")) or {}
            raw = (
                data.get(yml_key)
                if yml_key == "label_list"
                else (data.get("PostProcess") or {}).get(yml_key)
            )
            if raw:
                return [str(x) for x in raw]
        except Exception:  # noqa: BLE001
            pass
    return list(fallback)


def _softmax_2d(arr: Any) -> Any:
    import numpy as np

    x = np.asarray(arr, dtype=np.float32)
    # Skip softmax if the model already outputs calibrated probabilities.
    if x.size > 0 and float(np.min(x)) >= 0.0 and float(np.max(x)) <= 1.0:
        row_sums = x.sum(axis=-1)
        if np.allclose(row_sums, 1.0, atol=1e-2):
            return x
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)


def decode_ctc_greedy(
    logits_or_probs: Any,
    vocab_with_blank: list[str],
) -> tuple[str, float]:
    """Greedy CTC decode for ``[1, T, C]`` or ``[T, C]`` output arrays.

    Returns ``(decoded_text, mean_token_confidence)``.
    """
    import numpy as np

    arr = np.asarray(logits_or_probs, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return "", 0.0

    probs = _softmax_2d(arr)
    pred_ids = np.argmax(probs, axis=-1)
    pred_scores = np.max(probs, axis=-1)

    chars: list[str] = []
    scores: list[float] = []
    prev_id = -1
    vocab_len = len(vocab_with_blank)
    for idx_val, score_val in zip(pred_ids.tolist(), pred_scores.tolist()):
        if idx_val != 0 and idx_val != prev_id and idx_val < vocab_len:
            chars.append(vocab_with_blank[idx_val])
            scores.append(float(score_val))
        prev_id = idx_val

    text = "".join(chars).strip()
    conf = (sum(scores) / len(scores)) if scores else 0.0
    return text, conf


def decode_htr_convtext_ctc(
    logits: Any,
    alphabet: str = VNOND_ALPHABET,
) -> tuple[str, float]:
    """Greedy CTC decode for HTR-ConvText ``[B, 128, 162]`` HANDS-VNOnDB logits."""
    vocab = ["[blank]"] + list(alphabet)
    return decode_ctc_greedy(logits, vocab)


def preprocess_vietocr_crop(crop_bgr: Any, *, max_width: int = 512) -> Any:
    """Convert a BGR line crop to float32 NCHW ``[1, 3, 32, W]`` in ``[0, 1]`` for VietOCR ONNX."""
    import cv2
    import numpy as np

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    new_w = max(32, min(max_width, int(round(32 * w / max(1, h)))))
    interp = cv2.INTER_AREA if h > 32 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (new_w, 32), interpolation=interp)
    return (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def preprocess_latin_rec_crop(
    crop_bgr: Any,
    *,
    img_h: int = 48,
    max_w: int = 3200,
) -> Any:
    """Preprocess BGR crop for ``latin_PP-OCRv5_mobile_rec`` ONNX -> ``[1, 3, 48, W]``.

    Matches PaddleOCR ``RecResizeImg``: BGR order, aspect-preserving resize to height 48,
    normalize ``(x / 255.0 - 0.5) / 0.5`` to ``[-1, 1]``, right-pad with ``0.0``.
    """
    import cv2
    import numpy as np

    h, w = crop_bgr.shape[:2]
    ratio = w / float(max(1, h))
    resized_w = max(1, min(max_w, int(math.ceil(img_h * ratio))))
    # Align width to a multiple of 32 for consistent dynamic-shape ONNX execution.
    padded_w = max(32, min(max_w, int(math.ceil(resized_w / 32.0) * 32)))
    interp = cv2.INTER_AREA if h > img_h else cv2.INTER_CUBIC
    resized = cv2.resize(crop_bgr, (resized_w, img_h), interpolation=interp)

    norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    norm = norm.transpose(2, 0, 1)  # CHW (BGR)
    out = np.zeros((1, 3, img_h, padded_w), dtype=np.float32)
    out[0, :, :, :resized_w] = norm[:, :, :resized_w]
    return out


def preprocess_htr_convtext_crop(
    crop_bgr: Any,
    *,
    max_w: int = HTR_IMG_WIDTH,
    max_h: int = HTR_IMG_HEIGHT,
) -> Any:
    """Preprocess BGR crop for ``HTR-ConvText`` -> ``[1, 1, 64, 512]``.

    Matches ``DAIR-Group/HTR-ConvText/data/dataset.py:get_images``:
    grayscale ``'L'``, resize height to 64 keeping aspect ratio (width capped at 512),
    scale to ``[0, 1]`` float32, right-pad with ``1.0`` (white).
    """
    import cv2
    import numpy as np
    from PIL import Image

    if crop_bgr.ndim == 3:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop_bgr
    h, w = gray.shape[:2]
    new_w = max(1, min(int(w * max_h / float(max(1, h))), max_w))
    resized = np.asarray(Image.fromarray(gray).resize((new_w, max_h)), dtype=np.float32) / 255.0
    out = np.ones((1, 1, max_h, max_w), dtype=np.float32)
    out[0, 0, :, :new_w] = resized[:, :new_w]
    return out


def _imagenet_normalize_chw(img_rgb: Any) -> Any:
    import numpy as np

    mean = np.asarray(_IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(_IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (img_rgb.astype(np.float32) / 255.0 - mean) / std
    return norm.transpose(2, 0, 1)[None].astype(np.float32)


def preprocess_doc_ori(img_bgr: Any) -> Any:
    """Preprocess full page for ``PP-LCNet_x1_0_doc_ori`` -> ``[1, 3, 224, 224]``."""
    import cv2

    h, w = img_bgr.shape[:2]
    short = max(1, min(h, w))
    scale = 256.0 / float(short)
    nh = max(224, int(round(h * scale)))
    nw = max(224, int(round(w * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    y0 = max(0, (nh - 224) // 2)
    x0 = max(0, (nw - 224) // 2)
    crop = resized[y0 : y0 + 224, x0 : x0 + 224]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return _imagenet_normalize_chw(rgb)


def rotate_image_clockwise(img_bgr: Any, angle_deg: int) -> Any:
    """Rotate image clockwise by 0/90/180/270 degrees."""
    import cv2

    angle = angle_deg % 360
    if angle == 90:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img_bgr, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img_bgr


def preprocess_textline_ori(crop_bgr: Any) -> Any:
    """Preprocess line crop for ``PP-LCNet_x0_25_textline_ori`` -> ``[1, 3, 80, 160]``."""
    import cv2

    resized = cv2.resize(crop_bgr, (160, 80), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return _imagenet_normalize_chw(rgb)


def preprocess_doc_layout(img_bgr: Any) -> tuple[Any, Any]:
    """Preprocess page for ``PP-DocLayout-S`` -> ``(image [1,3,480,480], scale_factor [1,2])``."""
    import cv2
    import numpy as np

    orig_h, orig_w = img_bgr.shape[:2]
    resized = cv2.resize(img_bgr, (480, 480), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = _imagenet_normalize_chw(rgb)
    scale_factor = np.array(
        [[480.0 / float(max(1, orig_h)), 480.0 / float(max(1, orig_w))]],
        dtype=np.float32,
    )
    return tensor, scale_factor


def preprocess_slanet(table_bgr: Any, *, max_len: int = 488) -> tuple[Any, tuple[int, int]]:
    """Preprocess table crop for ``SLANet_plus`` -> ``(tensor [1,3,488,488], (orig_h, orig_w))``."""
    import cv2
    import numpy as np

    orig_h, orig_w = table_bgr.shape[:2]
    ratio = float(max_len) / float(max(orig_h, orig_w, 1))
    nh = max(1, min(max_len, int(round(orig_h * ratio))))
    nw = max(1, min(max_len, int(round(orig_w * ratio))))
    resized = cv2.resize(table_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    norm = _imagenet_normalize_chw(rgb)
    padded = np.zeros((1, 3, max_len, max_len), dtype=np.float32)
    padded[0, :, :nh, :nw] = norm[0, :, :nh, :nw]
    return padded, (orig_h, orig_w)


# ---------------------------------------------------------------------------
# Pure visual/coordinate script router & rule-based JSON parsing
# ---------------------------------------------------------------------------


def classify_crop_handwriting(
    crop_bgr: Any,
    *,
    doc_handwritten_hint: bool = False,
) -> tuple[bool, float]:
    """Classify a single line crop as handwritten vs printed using pure image features.

    Zero semantic / language model is used — only ink chromaticity, stroke-width
    coefficient of variation, and connected-component baseline/height irregularity.
    """
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        return False, 0.0
    try:
        import cv2
        import numpy as np

        h, w = crop_bgr.shape[:2]
        if h < 10 or w < 12:
            return bool(doc_handwritten_hint), (0.55 if doc_handwritten_hint else 0.0)

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
        bg_level = float(np.percentile(gray, 85))
        thresh = max(40.0, min(215.0, bg_level - 28.0))
        ink_mask = (gray < thresh).astype(np.uint8)
        ink_pixels = int(np.sum(ink_mask))
        if ink_pixels < 18:
            return bool(doc_handwritten_hint), (0.55 if doc_handwritten_hint else 0.0)

        score = 0.0

        # 1. Blue/ballpoint ink chromaticity (strong fill-in handwriting cue on scanned forms).
        if crop_bgr.ndim == 3 and crop_bgr.shape[2] >= 3:
            ink_bool = ink_mask > 0
            b = crop_bgr[:, :, 0].astype(np.int16)
            g = crop_bgr[:, :, 1].astype(np.int16)
            r = crop_bgr[:, :, 2].astype(np.int16)
            mean_b_minus_r = float(np.mean(b[ink_bool] - r[ink_bool]))
            mean_b_minus_g = float(np.mean(b[ink_bool] - g[ink_bool]))
            blue_ink_mask = ink_bool & (b >= 75) & ((b - r) >= 25) & ((b - g) >= 10)
            red_ink_mask = ink_bool & ((r - b) >= 25)
            blue_ratio = float(np.sum(blue_ink_mask)) / float(max(1, ink_pixels))
            red_ratio = float(np.sum(red_ink_mask)) / float(max(1, ink_pixels))
            # Require genuine net blue ballpoint ink (reject balanced RGB subpixel anti-aliasing on black print).
            if mean_b_minus_r >= 12.0 and mean_b_minus_g >= 8.0 and blue_ratio > red_ratio * 2.0:
                if blue_ratio >= 0.25:
                    score += 0.65
                elif blue_ratio >= 0.12:
                    score += 0.40

        # 2. Stroke-width coefficient of variation via distance transform.
        dist = cv2.distanceTransform(ink_mask, cv2.DIST_L2, 3)
        stroke_vals = dist[ink_mask > 0]
        if stroke_vals.size >= 20:
            mean_sw = float(np.mean(stroke_vals))
            if mean_sw > 0.5:
                cv_sw = float(np.std(stroke_vals)) / mean_sw
                if cv_sw >= 0.52:
                    score += 0.30
                elif cv_sw >= 0.42:
                    score += 0.15

        # 3. Connected-component height & vertical baseline jitter.
        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
        comp_heights: list[float] = []
        comp_cys: list[float] = []
        for idx in range(1, n_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if area >= 10 and ch >= 4:
                comp_heights.append(float(ch))
                comp_cys.append(float(centroids[idx, 1]))
        if len(comp_heights) >= 4:
            ch_arr = np.asarray(comp_heights, dtype=np.float32)
            cy_arr = np.asarray(comp_cys, dtype=np.float32)
            h_cv = float(np.std(ch_arr)) / max(1.0, float(np.mean(ch_arr)))
            cy_jit = float(np.std(cy_arr)) / float(max(1, h))
            if h_cv >= 0.48:
                score += 0.20
            if cy_jit >= 0.13:
                score += 0.18

        # 4. Document-level context prior (never overrides clean black printed lines by itself).
        if doc_handwritten_hint:
            score += 0.20

        score = min(1.0, score)
        return score >= 0.50, score
    except Exception:  # noqa: BLE001
        return bool(doc_handwritten_hint), (0.55 if doc_handwritten_hint else 0.0)


def extract_key_values_from_rows(rows: list[str]) -> dict[str, str]:
    """Extract clean ``Key: Value`` pairs using deterministic regex/rules."""
    kvs: dict[str, str] = {}
    for row in rows:
        for seg in re.split(r"\s*\|\s*", row):
            m = re.match(r"^\s*([^:]{2,48}?)\s*:\s*(.+?)\s*$", seg)
            if not m:
                continue
            key = " ".join(m.group(1).split())
            val = " ".join(m.group(2).split())
            if not key or not val:
                continue
            # Skip timestamps like "12:30" or bare numeric keys.
            if key.replace(".", "").replace(",", "").isdigit():
                continue
            if re.match(r"^\d{1,2}$", key) and re.match(r"^\d{2}", val):
                continue
            if key not in kvs:
                kvs[key] = val
    return kvs


def _parse_doc_layout_outputs(
    outputs: list[Any],
    orig_size: tuple[int, int],
    labels: list[str],
    *,
    score_thresh: float = 0.45,
) -> list[LayoutBlock]:
    """Parse PaddleX PP-DocLayout-S ONNX detections into ``LayoutBlock`` items."""
    import numpy as np

    if not outputs:
        return []
    orig_w, orig_h = orig_size
    det = np.asarray(outputs[0], dtype=np.float32)
    if det.ndim == 3:
        det = det[0]
    if det.ndim != 2 or det.shape[1] < 6:
        return []

    blocks: list[LayoutBlock] = []
    for row in det:
        cls_id = int(round(float(row[0])))
        score = float(row[1])
        if score < score_thresh:
            continue
        x0 = max(0, min(orig_w, int(round(float(row[2])))))
        y0 = max(0, min(orig_h, int(round(float(row[3])))))
        x1 = max(0, min(orig_w, int(round(float(row[4])))))
        y1 = max(0, min(orig_h, int(round(float(row[5])))))
        if x1 <= x0 or y1 <= y0:
            continue
        label = labels[cls_id] if 0 <= cls_id < len(labels) else f"class_{cls_id}"
        blocks.append(LayoutBlock(label=label, score=score, bbox=(x0, y0, x1, y1)))
    blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return blocks


def _build_table_from_cells(
    structure_tokens: list[str],
    cell_bboxes: list[tuple[int, int, int, int]],
    table_bbox: tuple[int, int, int, int],
    ocr_lines: list[OCRLine],
) -> TableRegion:
    """Assemble HTML + 2D row matrix by mapping OCR lines into SLANet_plus cell boxes."""
    cell_texts: list[str] = []
    for cb in cell_bboxes:
        cx0, cy0, cx1, cy1 = cb
        matched = [
            ln
            for ln in ocr_lines
            if (cx0 - 4 <= ln.center[0] <= cx1 + 4) and (cy0 - 4 <= ln.center[1] <= cy1 + 4)
        ]
        matched.sort(key=lambda ln: (ln.center[1], ln.bbox[0]))
        cell_texts.append(" ".join(ln.text for ln in matched if ln.text.strip()).strip())

    html_parts: list[str] = ["<table>"]
    rows: list[list[str]] = []
    current_row: list[str] | None = None
    cell_idx = 0
    for tok in structure_tokens:
        if tok == "<tr>":
            current_row = []
            html_parts.append("<tr>")
        elif tok == "</tr>":
            if current_row is not None:
                rows.append(current_row)
                current_row = None
            html_parts.append("</tr>")
        elif tok in ("<td></td>", "<td>"):
            txt = cell_texts[cell_idx] if cell_idx < len(cell_texts) else ""
            cell_idx += 1
            if current_row is not None:
                current_row.append(txt)
            html_parts.append(f"<td>{html_lib.escape(txt)}</td>")
        elif tok == "</td>":
            txt = cell_texts[cell_idx] if cell_idx < len(cell_texts) else ""
            cell_idx += 1
            if current_row is not None:
                current_row.append(txt)
            html_parts.append(f"{html_lib.escape(txt)}</td>")
        else:
            html_parts.append(tok)
    if current_row:
        rows.append(current_row)
    html_parts.append("</table>")
    return TableRegion(bbox=table_bbox, html="".join(html_parts), rows=rows)


def _parse_slanet_outputs(
    outputs: list[Any],
    dict_tokens: list[str],
    table_bbox: tuple[int, int, int, int],
    ocr_lines: list[OCRLine],
    *,
    pad_size: int = 488,
) -> TableRegion | None:
    """Parse SLANet_plus ONNX outputs ``(loc_preds, structure_probs)`` into ``TableRegion``."""
    import numpy as np

    if len(outputs) < 2:
        return None
    # PaddleX exports either (bbox_preds, structure_probs) or (structure_probs, bbox_preds).
    a0 = np.asarray(outputs[0], dtype=np.float32)
    a1 = np.asarray(outputs[1], dtype=np.float32)
    if a0.ndim == 3 and a0.shape[-1] in (4, 8):
        loc_preds, struct_probs = a0[0], a1[0]
    elif a1.ndim == 3 and a1.shape[-1] in (4, 8):
        struct_probs, loc_preds = a0[0], a1[0]
    else:
        return None

    vocab = ["sos"] + list(dict_tokens) + ["eos"]
    eos_id = len(vocab) - 1
    tx0, ty0, tx1, ty1 = table_bbox
    tw = max(1, tx1 - tx0)
    th = max(1, ty1 - ty0)
    scale = float(max(tw, th)) / float(pad_size)

    tokens: list[str] = []
    cell_bboxes: list[tuple[int, int, int, int]] = []
    for step_idx in range(struct_probs.shape[0]):
        tid = int(np.argmax(struct_probs[step_idx]))
        if tid == eos_id:
            break
        if tid <= 0 or tid >= len(vocab):
            continue
        tok = vocab[tid]
        tokens.append(tok)
        if tok in ("<td></td>", "<td>", "</td>") and step_idx < loc_preds.shape[0]:
            coords = loc_preds[step_idx]
            if coords.size >= 8:
                xs = coords[0::2][:4] * float(pad_size) * scale + tx0
                ys = coords[1::2][:4] * float(pad_size) * scale + ty0
                cell_bboxes.append(
                    (int(round(float(xs.min()))), int(round(float(ys.min()))),
                     int(round(float(xs.max()))), int(round(float(ys.max()))))
                )
            else:
                x0 = int(round(float(coords[0]) * float(pad_size) * scale + tx0))
                y0 = int(round(float(coords[1]) * float(pad_size) * scale + ty0))
                x1 = int(round(float(coords[2]) * float(pad_size) * scale + tx0))
                y1 = int(round(float(coords[3]) * float(pad_size) * scale + ty0))
                cell_bboxes.append((x0, y0, x1, y1))

    if not tokens:
        return None
    return _build_table_from_cells(tokens, cell_bboxes, table_bbox, ocr_lines)


# ---------------------------------------------------------------------------
# Geometry, line grouping & visual detectors
# ---------------------------------------------------------------------------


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
    target_h: int = 32,
) -> list[Any]:
    """Split ultra-wide line crops at quiet whitespace gaps so width stays within recognizer limits."""
    import cv2
    import numpy as np

    h, w = crop_bgr.shape[:2]
    scaled_w = float(target_h) * w / max(1, h)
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


def detect_checkbox_marks(img_bgr: Any) -> list[CheckboxMark]:
    """Detect drawn square checkbox icons and classify each as ☑ (checked) or ☒ (crossed)."""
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
            if hier[0][idx][3] != -1:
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
    """Return True when image contains saturated crimson/red ink (stamps/seals)."""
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

    if img_bgr is not None:
        if len(text_norm) >= 350:
            return False
        if any(marker in text_norm for marker in _CHECKBOX_BOILERPLATE_MARKERS):
            return False
    return True


def detect_handwritten_hint(img_bgr: Any, source_label: str, full_text: str) -> bool:
    """Return True when document likely contains cursive handwriting."""
    del img_bgr
    combined = _normalize_match_text(f"{source_label} {full_text}")
    return any(kw in combined for kw in _HANDWRITTEN_KEYWORDS)


# ---------------------------------------------------------------------------
# Pipeline 1 — Hybrid Local OCR Engine
# ---------------------------------------------------------------------------


class LocalOCREngine:
    """Thread-safe offline CPU Hybrid OCR engine (Option 1).

    Combines ``PP-OCRv5_mobile_det`` with:
    - **VietOCR ``vgg_transformer`` INT8 KV-cached** (primary) for printed Vietnamese lines
    - ``HTR-ConvText`` (TCM-stripped ONNX or ``hands-vnondb.pth`` CTC) for handwritten lines
    - Optional ``latin_PP-OCRv5_mobile_rec`` (ONNX CTC) fallback when VietOCR is not staged
    - Optional ``PP-LCNet_x1_0_doc_ori``, ``PP-LCNet_x0_25_textline_ori``,
      ``PP-DocLayout-S``, and ``SLANet_plus`` when staged in ``models_dir``.
    """

    def __init__(
        self,
        models_dir: Path | None = None,
        *,
        num_threads: int | None = None,
        rec_mode: str | None = None,
        _skip_load: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else Path(".")
        self.num_threads = num_threads if num_threads is not None else _resolve_num_threads()
        self.rec_mode = (rec_mode or _resolve_rec_mode()).strip().lower()
        if self.rec_mode not in ("hybrid", "printed", "handwritten"):
            self.rec_mode = "hybrid"

        self._det: Any = None
        self._vietocr_enc: Any = None
        self._vietocr_dec_init: Any = None
        self._vietocr_dec_step: Any = None
        self._vietocr_enc_input_name: str = ""
        self._vietocr_vocab: list[str] = []

        self._latin_rec: Any = None
        self._latin_input_name: str = ""
        self._latin_vocab: list[str] = []

        self._htr_onnx: Any = None
        self._htr_onnx_input_name: str = ""
        self._htr_onnx_label: str = ""
        self._htr_torch: Any = None
        self._htr_alphabet: str = VNOND_ALPHABET

        self._doc_ori: Any = None
        self._doc_ori_input_name: str = ""
        self._textline_ori: Any = None
        self._textline_ori_input_name: str = ""
        self._doc_layout: Any = None
        self._doc_layout_labels: list[str] = list(DEFAULT_DOC_LAYOUT_LABELS)
        self._slanet: Any = None
        self._slanet_input_name: str = ""
        self._slanet_dict: list[str] = list(DEFAULT_SLANET_DICT)

        if not _skip_load:
            self._load_models()

    def _load_models(self) -> None:
        try:
            import cv2

            cv2.setNumThreads(1)
        except Exception:  # noqa: BLE001
            pass

        import onnxruntime as ort
        from rapidocr_onnxruntime.ch_ppocr_det import TextDetector

        # Silence harmless Paddle2ONNX CleanUnusedInitializersAndNodeArgs warnings (level 2).
        ort.set_default_logger_severity(3)

        det_path = self.models_dir / DET_MODEL_FILE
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
        so.log_severity_level = 3
        so.intra_op_num_threads = self.num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Printed Vietnamese recognizer (primary): VietOCR vgg_transformer INT8 KV-cached
        if _has_vietocr_recognizer(self.models_dir):
            self._vietocr_enc = ort.InferenceSession(
                str(self.models_dir / VIETOCR_ENC_FILE),
                so,
                providers=["CPUExecutionProvider"],
            )
            self._vietocr_dec_init = ort.InferenceSession(
                str(self.models_dir / VIETOCR_DEC_INIT_FILE),
                so,
                providers=["CPUExecutionProvider"],
            )
            self._vietocr_dec_step = ort.InferenceSession(
                str(self.models_dir / VIETOCR_DEC_STEP_FILE),
                so,
                providers=["CPUExecutionProvider"],
            )
            self._vietocr_enc_input_name = self._vietocr_enc.get_inputs()[0].name
            self._vietocr_vocab = (self.models_dir / VIETOCR_VOCAB_FILE).read_text(
                encoding="utf-8"
            ).splitlines()

        # Optional printed fallback: PaddlePaddle/latin_PP-OCRv5_mobile_rec (ONNX)
        if _has_latin_recognizer(self.models_dir):
            self._latin_rec = ort.InferenceSession(
                str(self.models_dir / LATIN_REC_MODEL_FILE),
                so,
                providers=["CPUExecutionProvider"],
            )
            self._latin_input_name = self._latin_rec.get_inputs()[0].name
            self._latin_vocab = load_paddle_character_dict(
                self.models_dir,
                LATIN_REC_DICT_FILE,
                LATIN_REC_YML_FILE,
                use_space_char=True,
            )

        # Handwritten Vietnamese recognizer: HTR-ConvText (prefer INT8 ONNX -> FP32 ONNX -> .pth)
        htr_vocab_path = self.models_dir / HTR_VOCAB_FILE
        if htr_vocab_path.is_file():
            chars = htr_vocab_path.read_text(encoding="utf-8").splitlines()
            if chars:
                self._htr_alphabet = "".join(chars)

        htr_int8 = self.models_dir / HTR_ONNX_INT8_FILE
        htr_fp32 = self.models_dir / HTR_ONNX_FILE
        htr_pth = self.models_dir / HTR_PTH_FILE
        if htr_int8.is_file():
            self._htr_onnx = ort.InferenceSession(str(htr_int8), so, providers=["CPUExecutionProvider"])
            self._htr_onnx_input_name = self._htr_onnx.get_inputs()[0].name
            self._htr_onnx_label = "HTR-ConvText-ONNX(INT8)"
        elif htr_fp32.is_file():
            self._htr_onnx = ort.InferenceSession(str(htr_fp32), so, providers=["CPUExecutionProvider"])
            self._htr_onnx_input_name = self._htr_onnx.get_inputs()[0].name
            self._htr_onnx_label = "HTR-ConvText-ONNX"
        elif htr_pth.is_file():
            if is_torch_available():
                self._htr_torch = load_htr_convtext_checkpoint(
                    htr_pth,
                    nb_cls=1 + len(self._htr_alphabet),
                    num_threads=self.num_threads,
                )
            else:
                logger.warning(
                    "Found %s but PyTorch is not installed; handwritten HTR-ConvText disabled "
                    "(export to %s or install torch).",
                    htr_pth,
                    HTR_ONNX_INT8_FILE,
                )

        # Optional orientation, layout, and table models (all opt-in to match measured batch
        # environments and keep container image size and CPU/RAM footprint lean).
        if _env_flag("VNPT_OCR_ENABLE_ORI", False):
            doc_ori_p = self.models_dir / DOC_ORI_MODEL_FILE
            if doc_ori_p.is_file():
                self._doc_ori = ort.InferenceSession(str(doc_ori_p), so, providers=["CPUExecutionProvider"])
                self._doc_ori_input_name = self._doc_ori.get_inputs()[0].name
        if _env_flag("VNPT_OCR_ENABLE_LINE_ORI", False):
            line_ori_p = self.models_dir / TEXTLINE_ORI_MODEL_FILE
            if line_ori_p.is_file():
                self._textline_ori = ort.InferenceSession(str(line_ori_p), so, providers=["CPUExecutionProvider"])
                self._textline_ori_input_name = self._textline_ori.get_inputs()[0].name

        if _env_flag("VNPT_OCR_ENABLE_LAYOUT", False):
            layout_p = self.models_dir / DOC_LAYOUT_MODEL_FILE
            if layout_p.is_file():
                self._doc_layout = ort.InferenceSession(str(layout_p), so, providers=["CPUExecutionProvider"])
                self._doc_layout_labels = _load_list_or_yml(
                    self.models_dir,
                    DOC_LAYOUT_LABELS_FILE,
                    DOC_LAYOUT_YML_FILE,
                    "label_list",
                    DEFAULT_DOC_LAYOUT_LABELS,
                )

        if _env_flag("VNPT_OCR_ENABLE_TABLE", False):
            slanet_p = self.models_dir / SLANET_MODEL_FILE
            if slanet_p.is_file():
                self._slanet = ort.InferenceSession(str(slanet_p), so, providers=["CPUExecutionProvider"])
                self._slanet_input_name = self._slanet.get_inputs()[0].name
                self._slanet_dict = _load_list_or_yml(
                    self.models_dir,
                    SLANET_DICT_FILE,
                    SLANET_YML_FILE,
                    "character_dict",
                    DEFAULT_SLANET_DICT,
                )

        if not self.has_printed_model and not self.has_htr_model:
            raise RuntimeError(
                f"No usable recognizer loaded from {self.models_dir} "
                f"(need {VIETOCR_ENC_FILE}+{VIETOCR_DEC_INIT_FILE}+{VIETOCR_DEC_STEP_FILE}+{VIETOCR_VOCAB_FILE}, "
                f"{HTR_ONNX_INT8_FILE}/{HTR_ONNX_FILE}/{HTR_PTH_FILE}, or {LATIN_REC_MODEL_FILE})."
            )

    @property
    def has_vietocr_model(self) -> bool:
        return (
            self._vietocr_enc is not None
            and self._vietocr_dec_init is not None
            and self._vietocr_dec_step is not None
            and bool(self._vietocr_vocab)
        )

    @property
    def has_printed_model(self) -> bool:
        return self.has_vietocr_model or self._latin_rec is not None

    @property
    def has_htr_model(self) -> bool:
        return self._htr_onnx is not None or self._htr_torch is not None

    @property
    def pipeline_summary(self) -> str:
        parts = ["PP-OCRv5_det"]
        if self.has_vietocr_model:
            parts.append("VietOCR-INT8")
        if self._latin_rec is not None:
            parts.append("latin_PP-OCRv5")
        if self._htr_onnx is not None:
            parts.append(self._htr_onnx_label or "HTR-ConvText-ONNX")
        elif self._htr_torch is not None:
            parts.append("HTR-ConvText-CTC(pth)")
        summary = " + ".join(parts) + f" ({self.rec_mode})"
        opts: list[str] = []
        if self._doc_ori is not None:
            opts.append("doc_ori")
        if self._textline_ori is not None:
            opts.append("line_ori")
        if self._doc_layout is not None:
            opts.append("PP-DocLayout-S")
        if self._slanet is not None:
            opts.append("SLANet_plus")
        if opts:
            summary += f" [{', '.join(opts)}]"
        return summary

    def _run_doc_orientation(self, img_bgr: Any) -> tuple[Any, int]:
        if self._doc_ori is None:
            return img_bgr, 0
        try:
            import numpy as np

            x = preprocess_doc_ori(img_bgr)
            logits = self._doc_ori.run(None, {self._doc_ori_input_name: x})[0]
            probs = _softmax_2d(np.asarray(logits, dtype=np.float32).reshape(1, -1))[0]
            cls_idx = int(np.argmax(probs))
            conf = float(probs[cls_idx])
            if 0 <= cls_idx < len(DOC_ORI_LABELS) and conf >= 0.85:
                angle = DOC_ORI_LABELS[cls_idx]
                if angle != 0:
                    return rotate_image_clockwise(img_bgr, angle), angle
        except Exception as exc:  # noqa: BLE001
            logger.debug("doc_ori skipped: %s", exc)
        return img_bgr, 0

    def _run_textline_orientation(self, crop_bgr: Any) -> Any:
        if self._textline_ori is None:
            return crop_bgr
        try:
            import numpy as np

            x = preprocess_textline_ori(crop_bgr)
            logits = self._textline_ori.run(None, {self._textline_ori_input_name: x})[0]
            probs = _softmax_2d(np.asarray(logits, dtype=np.float32).reshape(1, -1))[0]
            cls_idx = int(np.argmax(probs))
            conf = float(probs[cls_idx])
            if cls_idx == 1 and conf >= 0.85:
                return rotate_image_clockwise(crop_bgr, 180)
        except Exception as exc:  # noqa: BLE001
            logger.debug("textline_ori skipped: %s", exc)
        return crop_bgr

    def _run_doc_layout(self, img_bgr: Any) -> list[LayoutBlock]:
        if self._doc_layout is None:
            return []
        try:
            tensor, scale_factor = preprocess_doc_layout(img_bgr)
            input_names = [inp.name for inp in self._doc_layout.get_inputs()]
            feed: dict[str, Any] = {}
            for name in input_names:
                if "scale" in name.lower():
                    feed[name] = scale_factor
                else:
                    feed[name] = tensor
            outputs = self._doc_layout.run(None, feed)
            h, w = img_bgr.shape[:2]
            return _parse_doc_layout_outputs(outputs, (w, h), self._doc_layout_labels)
        except Exception as exc:  # noqa: BLE001
            logger.debug("doc_layout skipped: %s", exc)
            return []

    def _decode_vietocr_crop(self, crop_bgr: Any, max_steps: int = 128) -> tuple[str, float]:
        import numpy as np

        parts = split_wide_crop(crop_bgr, max_scaled_w=512, split_thresh_w=640, target_h=32)
        out_parts: list[str] = []
        all_scores: list[float] = []
        vocab = self._vietocr_vocab
        vocab_len = len(vocab)
        for part in parts:
            if part.shape[0] < 2 or part.shape[1] < 2:
                continue
            x = preprocess_vietocr_crop(part, max_width=512)
            mem = self._vietocr_enc.run(None, {self._vietocr_enc_input_name: x})[0]
            cross_k, cross_v = self._vietocr_dec_init.run(None, {"memory": mem})
            past_k = np.zeros((6, 8, 0, 32), dtype=np.float32)
            past_v = np.zeros((6, 8, 0, 32), dtype=np.float32)
            tok = 1  # <sos>
            ids: list[int] = []
            for pos in range(max_steps):
                logits, past_k, past_v = self._vietocr_dec_step.run(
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
                flat = np.asarray(logits, dtype=np.float32).reshape(-1)
                tok = int(np.argmax(flat))
                if tok == 2:  # <eos>
                    break
                if 4 <= tok < vocab_len:
                    ids.append(tok)
                    probs = _softmax_2d(flat.reshape(1, -1))[0]
                    all_scores.append(float(probs[tok]))
            text = "".join(vocab[i] for i in ids).strip()
            if text:
                out_parts.append(text)
        if not out_parts:
            return "", 0.0
        conf = (sum(all_scores) / len(all_scores)) if all_scores else 0.0
        return " ".join(out_parts), conf

    def _decode_latin_crop(self, crop_bgr: Any) -> tuple[str, float]:
        parts = split_wide_crop(crop_bgr, max_scaled_w=1600, split_thresh_w=2400, target_h=48)
        texts: list[str] = []
        confs: list[float] = []
        for part in parts:
            if part.shape[0] < 2 or part.shape[1] < 2:
                continue
            x = preprocess_latin_rec_crop(part, img_h=48, max_w=3200)
            out = self._latin_rec.run(None, {self._latin_input_name: x})[0]
            t, c = decode_ctc_greedy(out, self._latin_vocab)
            if t:
                texts.append(t)
                confs.append(c)
        if not texts:
            return "", 0.0
        return " ".join(texts), sum(confs) / len(confs)

    def _decode_htr_crop(self, crop_bgr: Any) -> tuple[str, float]:
        parts = split_wide_crop(
            crop_bgr,
            max_scaled_w=HTR_IMG_WIDTH,
            split_thresh_w=560,
            target_h=HTR_IMG_HEIGHT,
        )
        texts: list[str] = []
        confs: list[float] = []
        for part in parts:
            if part.shape[0] < 2 or part.shape[1] < 2:
                continue
            x = preprocess_htr_convtext_crop(part, max_w=HTR_IMG_WIDTH, max_h=HTR_IMG_HEIGHT)
            if self._htr_onnx is not None:
                logits = self._htr_onnx.run(None, {self._htr_onnx_input_name: x})[0]
            else:
                import torch

                with torch.no_grad():
                    logits = self._htr_torch(torch.from_numpy(x)).cpu().numpy()
            t, c = decode_htr_convtext_ctc(logits, self._htr_alphabet)
            if t:
                texts.append(t)
                confs.append(c)
        if not texts:
            return "", 0.0
        return " ".join(texts), sum(confs) / len(confs)

    def _recognize_printed(self, crop_bgr: Any) -> tuple[str, float, str]:
        if self.has_vietocr_model:
            txt, conf = self._decode_vietocr_crop(crop_bgr)
            return txt, conf, "vietocr_int8"
        if self._latin_rec is not None:
            txt, conf = self._decode_latin_crop(crop_bgr)
            return txt, conf, "latin_ppocrv5"
        txt, conf = self._decode_htr_crop(crop_bgr)
        return txt, conf, "htr_convtext"

    def _recognize_handwritten(self, crop_bgr: Any) -> tuple[str, float, str]:
        if self.has_htr_model:
            txt, conf = self._decode_htr_crop(crop_bgr)
            return txt, conf, "htr_convtext"
        if self.has_vietocr_model:
            txt, conf = self._decode_vietocr_crop(crop_bgr)
            return txt, conf, "vietocr_int8"
        txt, conf = self._decode_latin_crop(crop_bgr)
        return txt, conf, "latin_ppocrv5"

    def _recognize_crop(
        self,
        crop_bgr: Any,
        *,
        doc_handwritten_hint: bool = False,
    ) -> tuple[str, float, str]:
        """Route one line crop between VietOCR INT8 (printed), HTR-ConvText (handwritten), and latin fallback."""
        if self.rec_mode == "handwritten":
            return self._recognize_handwritten(crop_bgr)
        if self.rec_mode == "printed":
            return self._recognize_printed(crop_bgr)

        # hybrid mode: pure visual routing when both handwritten and printed models are loaded
        if self.has_htr_model and self.has_printed_model:
            is_hw, _ = classify_crop_handwriting(
                crop_bgr,
                doc_handwritten_hint=doc_handwritten_hint,
            )
            return self._recognize_handwritten(crop_bgr) if is_hw else self._recognize_printed(crop_bgr)
        if self.has_htr_model:
            return self._recognize_handwritten(crop_bgr)
        return self._recognize_printed(crop_bgr)

    def _run_tables(
        self,
        img_bgr: Any,
        layout_blocks: list[LayoutBlock],
        ocr_lines: list[OCRLine],
    ) -> list[TableRegion]:
        if self._slanet is None or not layout_blocks:
            return []
        tables: list[TableRegion] = []
        for blk in layout_blocks:
            if blk.label != "table":
                continue
            x0, y0, x1, y1 = blk.bbox
            crop = img_bgr[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            try:
                tensor, _ = preprocess_slanet(crop)
                outputs = self._slanet.run(None, {self._slanet_input_name: tensor})
                region = _parse_slanet_outputs(outputs, self._slanet_dict, blk.bbox, ocr_lines)
                if region is not None:
                    tables.append(region)
            except Exception as exc:  # noqa: BLE001
                logger.debug("SLANet_plus table parse skipped: %s", exc)
        return tables

    def ocr_bgr(
        self,
        img_bgr: Any,
        *,
        source_label: str = "",
        max_boxes: int | None = None,
    ) -> OCRResult:
        """Run full Pipeline 1 Hybrid OCR on an OpenCV BGR image (thread-safe)."""
        import numpy as np

        img_bgr, orientation_deg = self._run_doc_orientation(img_bgr)
        h, w = img_bgr.shape[:2]

        cb_marks = detect_checkbox_marks(img_bgr)
        used_cb: set[int] = set()
        layout_blocks = self._run_doc_layout(img_bgr)
        source_hw_hint = detect_handwritten_hint(img_bgr, source_label, "")

        t_det0 = time.perf_counter()
        dt_boxes, _ = self._det(img_bgr)
        det_s = time.perf_counter() - t_det0

        grouped_rows = sort_and_group_boxes(dt_boxes)
        lines: list[OCRLine] = []
        used_recs: set[str] = set()
        hw_lines = 0
        pr_lines = 0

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
                            confidence=1.0,
                            recognizer="checkbox",
                        )
                    )
                    used_recs.add("checkbox")
                    processed += 1
                    continue

                crop = get_rotate_crop_image(img_bgr, quad)
                crop = self._run_textline_orientation(crop)
                txt, conf, rec_name = self._recognize_crop(
                    crop,
                    doc_handwritten_hint=source_hw_hint,
                )
                processed += 1
                if not txt:
                    continue
                used_recs.add(rec_name)
                if rec_name == "htr_convtext":
                    hw_lines += 1
                else:
                    pr_lines += 1
                lines.append(
                    OCRLine(
                        text=txt,
                        bbox=(x0, y0, x1, y1),
                        center=(cx, cy),
                        quad=[[float(px), float(py)] for px, py in quad.tolist()],
                        confidence=conf,
                        recognizer=rec_name,
                    )
                )
            if stop:
                break
        rec_s = time.perf_counter() - t_rec0

        # Inject any visually detected checkboxes missed by the text detector.
        for cb_idx, cb in enumerate(cb_marks):
            if cb_idx not in used_cb:
                lines.append(
                    OCRLine(
                        text=cb.symbol,
                        bbox=cb.bbox,
                        center=cb.center,
                        confidence=1.0,
                        recognizer="checkbox",
                    )
                )
                used_recs.add("checkbox")

        # Group lines into horizontal rows sorted top-to-bottom, left-to-right.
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

        tables = self._run_tables(img_bgr, layout_blocks, ordered_lines)
        full_text = "\n".join(row_texts)
        has_cb = detect_checkbox_hint(img_bgr, full_text, precomputed_marks=cb_marks)
        is_hw = detect_handwritten_hint(img_bgr, source_label, full_text) or (hw_lines > 0)
        has_red = detect_red_stamp_hint(img_bgr) or any(
            b.label == "seal" and b.score >= 0.45 for b in layout_blocks
        )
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
            orientation_deg=orientation_deg,
            layout_blocks=layout_blocks,
            tables=tables,
            recognizers_used=sorted(used_recs),
            handwritten_line_count=hw_lines,
            printed_line_count=pr_lines,
        )

    def ocr_image(
        self,
        image_path: Path,
        *,
        source_label: str = "",
        max_boxes: int | None = None,
    ) -> OCRResult:
        """Load an image file (handling EXIF/alpha cleanly) and run Hybrid OCR."""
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


# ---------------------------------------------------------------------------
# Process-wide singleton & async / PDF helpers
# ---------------------------------------------------------------------------

_ENGINE_LOCK = threading.Lock()
_ENGINE_INSTANCE: LocalOCREngine | None = None
_ENGINE_INIT_FAILED = False


def get_ocr_engine() -> LocalOCREngine | None:
    """Return the lazy-initialized process-wide LocalOCREngine, or None if unavailable/disabled."""
    global _ENGINE_INSTANCE, _ENGINE_INIT_FAILED

    if _is_ocr_disabled_by_env():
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
            logger.info("Hybrid OCR models not found; offline OCR disabled.")
            _ENGINE_INIT_FAILED = True
            return None
        try:
            _ENGINE_INSTANCE = LocalOCREngine(models_dir)
            logger.info(
                "Initialized offline Hybrid OCR from %s: %s (threads=%d)",
                models_dir,
                _ENGINE_INSTANCE.pipeline_summary,
                _ENGINE_INSTANCE.num_threads,
            )
            return _ENGINE_INSTANCE
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialize Hybrid OCR engine: %s: %s", type(exc).__name__, exc)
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
    """Run offline Hybrid OCR on an image file without blocking the asyncio event loop."""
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
    """Render PDF pages directly to OpenCV BGR arrays in memory via pypdfium2."""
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
    """Render PDF pages via pypdfium2 and run lock-free offline Hybrid OCR."""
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
    "OPTIONAL_MODEL_FILES",
    "DET_MODEL_FILE",
    "VIETOCR_ENC_FILE",
    "VIETOCR_DEC_INIT_FILE",
    "VIETOCR_DEC_STEP_FILE",
    "VIETOCR_VOCAB_FILE",
    "LATIN_REC_MODEL_FILE",
    "LATIN_REC_DICT_FILE",
    "HTR_ONNX_INT8_FILE",
    "HTR_ONNX_FILE",
    "HTR_PTH_FILE",
    "DOC_ORI_MODEL_FILE",
    "TEXTLINE_ORI_MODEL_FILE",
    "DOC_LAYOUT_MODEL_FILE",
    "SLANET_MODEL_FILE",
    "CheckboxMark",
    "LayoutBlock",
    "TableRegion",
    "OCRLine",
    "OCRResult",
    "LocalOCREngine",
    "resolve_ocr_models_dir",
    "is_ocr_available",
    "resolve_ocr_workers",
    "load_paddle_character_dict",
    "decode_ctc_greedy",
    "decode_htr_convtext_ctc",
    "preprocess_vietocr_crop",
    "preprocess_latin_rec_crop",
    "preprocess_htr_convtext_crop",
    "preprocess_doc_ori",
    "rotate_image_clockwise",
    "preprocess_textline_ori",
    "preprocess_doc_layout",
    "preprocess_slanet",
    "classify_crop_handwriting",
    "extract_key_values_from_rows",
    "get_rotate_crop_image",
    "sort_and_group_boxes",
    "split_wide_crop",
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
