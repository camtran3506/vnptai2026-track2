"""Stage 3B GUI Executor for ST-OSV (Screen-Only, Unified Adaptive Visual-ReAct).

Implements a unified screen driver for both GUI surfaces:
- ``SurfaceMode.GUI_HTTP``: ``GET <gui_url>/v1/screenshot`` and
  ``POST <gui_url>/v1/action`` with Bearer token read from ``/app/.gui_token``.
- ``SurfaceMode.GUI_X11``: ``import -window root`` and ``xdotool`` on ``DISPLAY=:99``,
  with automatic Xvfb recovery.

CRITICAL: GUI tasks are solved exclusively through the visual screen (screenshots +
mouse/keyboard actions). No backend databases or backend API endpoints are ever queried.

ST-OSV v2 Workflow (Unified Adaptive Visual-ReAct Loop):
- Fast ``ModelTier.SWIFT`` (``thinking=False``, ``timeout_override=55.0``) drives
  navigation, reading, and multi-action form batches (up to 4 primitive actions/turn).
- Coordinate grid overlay marks the previous click with a bright red crosshair + ``(x,y)``
  label so click offsets are immediately visible.
- Host-side safe AST math calculator (``compute``) eliminates arithmetic errors.
- On-demand ``ModelTier.PRO`` (``reasoning_effort="low"``, ``max_tokens=8192``) Decision
  Checkpoint triggers on ``request_pro_check=true``, before the first irreversible
  Approve/Reject/Save/Submit action, or automatically when 2 consecutive non-``wait``
  turns produce ``pixel_diff_ratio < 0.002`` (sending a 2x zoomed crop near last click).
- Time-aware urgency pressure kicks in when ``seconds_remaining() < 210`` and stops
  gracefully at ``seconds_remaining() < 75``, always saving ``gui_confirm.png``.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import csv
import io
import json
import math
import operator
import re
import shlex
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from harbor.environments.base import BaseEnvironment
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

from st_osv.governor import LLMGateway
from st_osv.ocr import ocr_image_async
from st_osv.types import (
    CaseDossier,
    DecisionContract,
    ExecutionResult,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)

GUI_HTTP_DEFAULT_URL = "http://gui.local:8000"
GUI_HTTP_TOKEN_PATH = "/app/.gui_token"
GUI_HTTP_DEFAULT_SIZE = (1280, 720)
GUI_X11_DEFAULT_DISPLAY = ":99"
GUI_X11_DEFAULT_SIZE = (1280, 800)

ALLOWED_GUI_HTTP_PATHS = frozenset({"/v1/screenshot", "/v1/action"})
GUI_SURFACES = frozenset({SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11})

REMOTE_WORK_DIR = "/tmp/work"
REMOTE_SCREEN_PATH = f"{REMOTE_WORK_DIR}/screen.png"
CANDIDATE_OUTPUT_DIR = f"{REMOTE_WORK_DIR}/candidate_output"

MAX_STEPS = 35
MAX_ACTIONS_PER_TURN = 4
MAX_SCREENSHOT_WINDOW = 2
MIN_REMAINING_SECONDS = 75.0
URGENCY_REMAINING_SECONDS = 210.0
SWIFT_TIMEOUT_SECONDS = 55.0
SWIFT_MAX_TOKENS = 3072
SWIFT_IMAGE_MAX_DIM = 1024
SWIFT_PREV_IMAGE_MAX_DIM = 768
PRO_IMAGE_MAX_DIM = 1280
STUCK_DIFF_THRESHOLD = 0.002
LOOP_VISUAL_DIFF_THRESHOLD = 0.015
STUCK_TRIGGER_COUNT = 2
MAX_STUCK_ESCALATIONS = 3
WAIT_TRIGGER_COUNT = 2
MAX_WAIT_RECOVERIES = 2
MAX_PRO_CHECKPOINTS = 6
MAX_CONSECUTIVE_LLM_ERRORS = 2
MAX_NOTES_JSON_CHARS = 18_000
MAX_HISTORY_LINES = 14
ZOOM_BOX_WIDTH = 360
ZOOM_BOX_HEIGHT = 240
GUI_HTTP_MAX_SCROLL_DELTA = 10
OCR_TIMEOUT_SECONDS = 5.0
OCR_MAX_BOXES = 40
OCR_MIN_REMAINING_SECONDS = MIN_REMAINING_SECONDS + 45.0

_OCR_INFLIGHT_BY_LOOP: dict[int, asyncio.Task[Any]] = {}

_KEY_ALIASES: dict[str, str] = {
    "enter": "Return",
    "return": "Return",
    "ret": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "space",
    "spacebar": "space",
    "backspace": "BackSpace",
    "bksp": "BackSpace",
    "delete": "Delete",
    "del": "Delete",
    "insert": "Insert",
    "ins": "Insert",
    "up": "Up",
    "arrowup": "Up",
    "down": "Down",
    "arrowdown": "Down",
    "left": "Left",
    "arrowleft": "Left",
    "right": "Right",
    "arrowright": "Right",
    "home": "Home",
    "end": "End",
    "pageup": "Page_Up",
    "page_up": "Page_Up",
    "pgup": "Page_Up",
    "pagedown": "Page_Down",
    "page_down": "Page_Down",
    "pgdn": "Page_Down",
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "shift": "shift",
    "super": "super",
    "meta": "super",
    "cmd": "super",
    "command": "super",
    "win": "super",
    **{f"f{i}": f"F{i}" for i in range(1, 13)},
}

_BUTTON_MAP: dict[str, str] = {
    "left": "1",
    "l": "1",
    "1": "1",
    "middle": "2",
    "m": "2",
    "2": "2",
    "right": "3",
    "r": "3",
    "3": "3",
}

_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Any] = {
    "round": round,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "int": int,
    "float": float,
}


def _load_font(size: int = 12) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _extract_point(val: Any) -> tuple[Any, Any] | None:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return (val[0], val[1])
    if isinstance(val, dict) and val.get("x") is not None and val.get("y") is not None:
        return (val["x"], val["y"])
    return None


def _extract_xy_from_action(
    action: dict[str, Any],
    *,
    keys: tuple[str, ...] = ("coordinate", "coordinates", "point", "pos"),
) -> tuple[Any, Any] | None:
    if not isinstance(action, dict):
        return None
    if action.get("x") is not None and action.get("y") is not None:
        return (action["x"], action["y"])
    for key in keys:
        pt = _extract_point(action.get(key))
        if pt is not None:
            return pt
    return None


def _clamp_int(val: Any, lo: int, hi: int, default: int = 0) -> int:
    try:
        num = int(round(float(val)))
    except (TypeError, ValueError):
        num = default
    return max(lo, min(hi, num))


def _clamp_float(val: Any, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        num = default
    return max(lo, min(hi, num))


# ---------------------------------------------------------------------------
# Host-side safe AST math evaluator
# ---------------------------------------------------------------------------


def _eval_ast_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal type: {type(node.value).__name__}")
        return node.value
    if isinstance(node, ast.BinOp):
        op_fn = _SAFE_BINOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(float(right)) > 100:
            raise ValueError("Exponent magnitude exceeds safe limit (100)")
        return op_fn(left, right)
    if isinstance(node, ast.UnaryOp):
        op_fn = _SAFE_UNARYOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_node(elt) for elt in node.elts]
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("Disallowed function call in math expression")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in math expression")
        args = [_eval_ast_node(a) for a in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def safe_eval_math(expr: str) -> int | float:
    """Safely evaluate a pure arithmetic expression via Python AST."""
    if not isinstance(expr, str):
        raise ValueError("Math expression must be a string")
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Empty math expression")
    if len(cleaned) > 500:
        raise ValueError("Math expression too long (>500 chars)")

    tree = ast.parse(cleaned, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("Math expression too complex (>128 AST nodes)")

    result = _eval_ast_node(tree)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise ValueError("Math expression did not evaluate to a number")
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ValueError("Math expression evaluated to NaN/Inf")
    return result


# ---------------------------------------------------------------------------
# Key / URL helpers
# ---------------------------------------------------------------------------


def normalize_x11_key(key: str) -> str:
    """Map common key names and combos (e.g. ``ctrl+a``, ``enter``) to X11 keysyms."""
    raw = (key or "").strip()
    if not raw:
        return "Return"
    parts = [p.strip() for p in raw.split("+") if p.strip()]
    mapped: list[str] = []
    for part in parts:
        low = part.lower()
        if low in _KEY_ALIASES:
            mapped.append(_KEY_ALIASES[low])
        else:
            mapped.append(part)
    return "+".join(mapped) if mapped else "Return"


def validate_gui_http_url(base_url: str, path: str) -> str:
    """Ensure GUI_HTTP only ever targets ``/v1/screenshot`` or ``/v1/action``."""
    if path not in ALLOWED_GUI_HTTP_PATHS:
        raise ValueError(
            f"Disallowed GUI HTTP path {path!r}; only {sorted(ALLOWED_GUI_HTTP_PATHS)} permitted."
        )
    cleaned_base = (base_url or GUI_HTTP_DEFAULT_URL).rstrip("/")
    parsed_base = urlsplit(cleaned_base)
    if parsed_base.scheme not in {"http", "https"} or not parsed_base.netloc:
        raise ValueError(f"Invalid GUI HTTP base URL: {base_url!r}")
    if parsed_base.path not in {"", "/"} or parsed_base.query or parsed_base.fragment:
        raise ValueError(
            f"GUI HTTP base URL must be an origin without path/query: {base_url!r}"
        )
    return f"{cleaned_base}{path}"


# ---------------------------------------------------------------------------
# Pillow visual helpers
# ---------------------------------------------------------------------------


def draw_coordinate_grid(
    img_path: Path,
    out_path: Path,
    step: int = 100,
    minor_step: int = 50,
    last_click_xy: tuple[int, int] | None = None,
) -> Path:
    """Overlay a subtle labeled coordinate grid and optional last-click red crosshair."""
    step = max(10, int(step))
    minor_step = int(minor_step)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(img_path) as src:
        base = src.convert("RGBA")

    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(11)

    minor_color = (0, 175, 220, 48)
    major_color = (220, 40, 40, 105)
    label_bg = (15, 23, 42, 190)
    label_fg = (255, 255, 255, 255)

    # Minor grid lines
    if 0 < minor_step < step:
        for x in range(minor_step, w, minor_step):
            if x % step != 0:
                draw.line([(x, 0), (x, h)], fill=minor_color, width=1)
        for y in range(minor_step, h, minor_step):
            if y % step != 0:
                draw.line([(0, y), (w, y)], fill=minor_color, width=1)

    # Major grid lines
    for x in range(0, w, step):
        draw.line([(x, 0), (x, h)], fill=major_color, width=1)
    for y in range(0, h, step):
        draw.line([(0, y), (w, y)], fill=major_color, width=1)

    # Crisp edge pixel labels
    for x in range(0, w, step):
        text = str(x)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        lx = min(max(1, x + 2), max(1, w - tw - 4))
        draw.rectangle([(lx - 1, 1), (lx + tw + 2, th + 4)], fill=label_bg)
        draw.text((lx + 1, 2), text, fill=label_fg, font=font)

    for y in range(step, h, step):
        text = str(y)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ly = min(max(1, y + 2), max(1, h - th - 4))
        draw.rectangle([(1, ly - 1), (tw + 4, ly + th + 2)], fill=label_bg)
        draw.text((2, ly), text, fill=label_fg, font=font)

    # Optional bright red crosshair marking the previous click location
    if last_click_xy is not None:
        cx = _clamp_int(last_click_xy[0], 0, max(0, w - 1))
        cy = _clamp_int(last_click_xy[1], 0, max(0, h - 1))
        red = (255, 20, 20, 245)
        white = (255, 255, 255, 220)
        # Contrasting halo + crisp red crosshair lines & circle
        draw.line([(max(0, cx - 18), cy), (min(w - 1, cx + 18), cy)], fill=white, width=4)
        draw.line([(cx, max(0, cy - 18)), (cx, min(h - 1, cy + 18))], fill=white, width=4)
        draw.ellipse([(cx - 12, cy - 12), (cx + 12, cy + 12)], outline=white, width=4)
        draw.line([(max(0, cx - 18), cy), (min(w - 1, cx + 18), cy)], fill=red, width=2)
        draw.line([(cx, max(0, cy - 18)), (cx, min(h - 1, cy + 18))], fill=red, width=2)
        draw.ellipse([(cx - 12, cy - 12), (cx + 12, cy + 12)], outline=red, width=2)
        draw.ellipse([(cx - 2, cy - 2), (cx + 2, cy + 2)], fill=red)

        tag = f"({cx},{cy})"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = cx + 15 if cx + 15 + tw + 6 < w else max(1, cx - tw - 19)
        ty = cy + 12 if cy + 12 + th + 5 < h else max(1, cy - th - 16)
        draw.rectangle([(tx - 1, ty - 1), (tx + tw + 3, ty + th + 3)], fill=(185, 20, 20, 230))
        draw.text((tx + 1, ty), tag, fill=label_fg, font=font)

    # Corner resolution badge at bottom-right
    size_label = f"{w}x{h}"
    sb = draw.textbbox((0, 0), size_label, font=font)
    sw, sh = sb[2] - sb[0], sb[3] - sb[1]
    if w > sw + 8 and h > sh + 8:
        draw.rectangle([(w - sw - 6, h - sh - 6), (w - 1, h - 1)], fill=label_bg)
        draw.text((w - sw - 3, h - sh - 4), size_label, fill=label_fg, font=font)

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    combined.save(out_path, format="PNG")
    return out_path


def crop_zoom(
    img_path: Path,
    out_path: Path,
    box: tuple[int, int, int, int],
    scale: float = 2.0,
    *,
    annotate: bool = False,
) -> Path:
    """Crop ``box=(x1, y1, x2, y2)`` clamped to image bounds and upscale by ``scale``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eff_scale = max(1.0, float(scale))

    with Image.open(img_path) as src:
        rgb = src.convert("RGB")

    w, h = rgb.size
    rx1, ry1, rx2, ry2 = box
    x1 = _clamp_int(min(rx1, rx2), 0, max(0, w - 1))
    y1 = _clamp_int(min(ry1, ry2), 0, max(0, h - 1))
    x2 = _clamp_int(max(rx1, rx2), x1 + 1, w)
    y2 = _clamp_int(max(ry1, ry2), y1 + 1, h)

    cropped = rgb.crop((x1, y1, x2, y2))
    new_w = max(1, int(round((x2 - x1) * eff_scale)))
    new_h = max(1, int(round((y2 - y1) * eff_scale)))
    zoomed = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    if annotate:
        draw = ImageDraw.Draw(zoomed)
        font = _load_font(12)
        tag = f"origin=({x1},{y1})..({x2},{y2}) {eff_scale:.1f}x"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle(
            [(0, 0), (min(new_w - 1, tw + 8), min(new_h - 1, th + 6))],
            fill=(15, 23, 42),
        )
        draw.text((4, 2), tag, fill=(255, 255, 255), font=font)

    zoomed.save(out_path, format="PNG")
    return out_path


def pixel_diff_ratio(before_path: Path, after_path: Path) -> float:
    """Return mean normalized RGB pixel difference in ``[0.0, 1.0]`` (0 LLM tokens)."""
    with Image.open(before_path) as b_img:
        before = b_img.convert("RGB")
    with Image.open(after_path) as a_img:
        after = a_img.convert("RGB")

    if after.size != before.size:
        after = after.resize(before.size, Image.Resampling.BILINEAR)

    diff = ImageChops.difference(before, after)
    stat = ImageStat.Stat(diff)
    if not stat.mean:
        return 0.0
    ratio = sum(stat.mean) / (len(stat.mean) * 255.0)
    return max(0.0, min(1.0, ratio))


def to_data_uri(img_path: Path, max_dim: int = 1280) -> str:
    """Encode an image as a base64 PNG data URI, downscaling proportionally if needed."""
    max_dim = max(64, int(max_dim))
    with Image.open(img_path) as src:
        img = src.convert("RGB")

    w, h = img.size
    longest = max(w, h)
    if longest > max_dim:
        factor = max_dim / float(longest)
        img = img.resize(
            (max(1, int(round(w * factor))), max(1, int(round(h * factor)))),
            Image.Resampling.LANCZOS,
        )

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _zoom_box_around(
    xy: tuple[int, int] | None,
    width: int,
    height: int,
    box_w: int = ZOOM_BOX_WIDTH,
    box_h: int = ZOOM_BOX_HEIGHT,
) -> tuple[int, int, int, int]:
    cx, cy = xy if xy is not None else (width // 2, height // 2)
    half_w = min(box_w, width) // 2
    half_h = min(box_h, height) // 2
    x1 = max(0, min(width - 2 * half_w, cx - half_w))
    y1 = max(0, min(height - 2 * half_h, cy - half_h))
    x2 = min(width, x1 + max(20, 2 * half_w))
    y2 = min(height, y1 + max(20, 2 * half_h))
    return (x1, y1, x2, y2)


# ---------------------------------------------------------------------------
# Unified ScreenDriver (GUI_HTTP & GUI_X11)
# ---------------------------------------------------------------------------


class ScreenDriver:
    """Unified screen driver for ``GUI_HTTP`` and ``GUI_X11`` containers."""

    def __init__(
        self,
        environment: BaseEnvironment,
        surface: SurfaceMode,
        *,
        gui_url: str | None = None,
        display: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        if surface not in GUI_SURFACES:
            raise ValueError(
                f"ScreenDriver requires GUI_HTTP or GUI_X11 surface, got {surface!r}"
            )
        self.environment = environment
        self.surface = surface
        self.gui_url = (gui_url or GUI_HTTP_DEFAULT_URL).rstrip("/")
        if self.surface == SurfaceMode.GUI_HTTP:
            validate_gui_http_url(self.gui_url, "/v1/screenshot")
        self.display = (display or GUI_X11_DEFAULT_DISPLAY).strip() or GUI_X11_DEFAULT_DISPLAY

        default_w, default_h = (
            GUI_HTTP_DEFAULT_SIZE
            if surface == SurfaceMode.GUI_HTTP
            else GUI_X11_DEFAULT_SIZE
        )
        self.width = int(width) if width else default_w
        self.height = int(height) if height else default_h
        self._explicit_size = bool(width and height)
        self._http_key_mode: str | None = None

    def clamp_xy(self, x: Any, y: Any) -> tuple[int, int]:
        return (
            _clamp_int(x, 0, max(0, self.width - 1)),
            _clamp_int(y, 0, max(0, self.height - 1)),
        )

    def normalize_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Normalize and coordinate-clamp an action dict from the LLM."""
        if not isinstance(action, dict):
            raise ValueError(f"Action must be a dict, got {type(action).__name__}")
        raw_type = str(action.get("type") or action.get("action") or "").strip().lower()
        aliases = {
            "left_click": "click",
            "right_click": "click",
            "middle_click": "click",
            "dblclick": "double_click",
            "doubleclick": "double_click",
            "tripleclick": "triple_click",
            "clear": "clear_field",
            "clear_input": "clear_field",
            "clear_text": "clear_field",
            "input": "type",
            "type_text": "type",
            "keypress": "key",
            "hotkey": "key",
            "press": "key",
            "sleep": "wait",
        }
        atype = aliases.get(raw_type, raw_type)

        if atype == "click":
            pt = _extract_xy_from_action(action)
            x, y = self.clamp_xy(pt[0], pt[1]) if pt is not None else self.clamp_xy(0, 0)
            btn = str(action.get("button") or "").strip().lower()
            if not btn:
                btn = (
                    "right"
                    if raw_type == "right_click"
                    else ("middle" if raw_type == "middle_click" else "left")
                )
            if btn not in _BUTTON_MAP:
                btn = "left"
            return {"type": "click", "x": x, "y": y, "button": btn}

        if atype == "double_click":
            pt = _extract_xy_from_action(action)
            x, y = self.clamp_xy(pt[0], pt[1]) if pt is not None else self.clamp_xy(0, 0)
            btn = str(action.get("button") or "left").strip().lower()
            if btn not in _BUTTON_MAP:
                btn = "left"
            return {"type": "double_click", "x": x, "y": y, "button": btn}

        if atype == "triple_click":
            pt = _extract_xy_from_action(action)
            x, y = self.clamp_xy(pt[0], pt[1]) if pt is not None else self.clamp_xy(0, 0)
            btn = str(action.get("button") or "left").strip().lower()
            if btn not in _BUTTON_MAP:
                btn = "left"
            return {"type": "triple_click", "x": x, "y": y, "button": btn}

        if atype == "clear_field":
            out_cf: dict[str, Any] = {"type": "clear_field"}
            pt = _extract_xy_from_action(action)
            if pt is not None:
                cx, cy = self.clamp_xy(pt[0], pt[1])
                out_cf["x"] = cx
                out_cf["y"] = cy
            if action.get("text") is not None:
                out_cf["text"] = str(action.get("text"))
            return out_cf

        if atype == "drag":
            start_pt = _extract_xy_from_action(
                action,
                keys=(
                    "start_coordinate",
                    "start_coordinates",
                    "from_coordinate",
                    "from",
                    "start",
                    "coordinate",
                    "coordinates",
                    "point",
                    "pos",
                ),
            )
            if start_pt is not None:
                sx, sy = start_pt
            else:
                sx = action.get("x", action.get("start_x", action.get("x1", 0)))
                sy = action.get("y", action.get("start_y", action.get("y1", 0)))

            end_pt = None
            for key in (
                "end_coordinate",
                "end_coordinates",
                "to_coordinate",
                "to",
                "end",
                "destination",
            ):
                end_pt = _extract_point(action.get(key))
                if end_pt is not None:
                    break
            if end_pt is not None:
                tx, ty = end_pt
            else:
                tx = action.get("to_x", action.get("end_x", action.get("x2", sx)))
                ty = action.get("to_y", action.get("end_y", action.get("y2", sy)))

            x1, y1 = self.clamp_xy(sx, sy)
            x2, y2 = self.clamp_xy(tx, ty)
            return {"type": "drag", "x": x1, "y": y1, "to_x": x2, "to_y": y2}

        if atype == "type":
            text = str(action.get("text") if action.get("text") is not None else "")
            return {"type": "type", "text": text}

        if atype == "key":
            raw_key = action.get("key") or action.get("keys") or action.get("combo") or ""
            if isinstance(raw_key, list):
                raw_key = "+".join(str(k) for k in raw_key if k)
            return {"type": "key", "key": str(raw_key).strip()}

        if atype == "scroll":
            pt = _extract_xy_from_action(action)
            x, y = (
                self.clamp_xy(pt[0], pt[1])
                if pt is not None
                else self.clamp_xy(self.width // 2, self.height // 2)
            )
            direction = str(action.get("direction") or "").strip().lower()
            raw_dy = action.get("dy", action.get("delta_y"))
            raw_dx = action.get("dx", action.get("delta_x", 0))
            amount = action.get("amount")
            if raw_dy is None:
                if direction == "up":
                    raw_dy = -abs(_clamp_int(amount, 1, 1000, 3))
                elif direction == "down":
                    raw_dy = abs(_clamp_int(amount, 1, 1000, 3))
                elif direction in {"left", "right"}:
                    raw_dy = 0
                    raw_dx = (
                        -abs(_clamp_int(amount, 1, 1000, 3))
                        if direction == "left"
                        else abs(_clamp_int(amount, 1, 1000, 3))
                    )
                else:
                    raw_dy = 3
            norm_dx = _clamp_int(raw_dx, -2000, 2000, 0)
            norm_dy = _clamp_int(raw_dy, -2000, 2000, 0)
            scroll_out: dict[str, Any] = {"type": "scroll", "x": x, "y": y}
            if norm_dx != 0:
                scroll_out["dx"] = norm_dx
            if norm_dy != 0 or norm_dx == 0:
                scroll_out["dy"] = norm_dy
            return scroll_out

        if atype == "wait":
            secs = _clamp_float(
                action.get("seconds", action.get("duration", 1.0)), 0.1, 5.0, 1.0
            )
            return {"type": "wait", "seconds": secs}

        if atype == "done":
            return {"type": "done"}

        raise ValueError(f"Unsupported GUI action type: {raw_type!r}")

    def build_http_screenshot_command(self, remote_path: str = REMOTE_SCREEN_PATH) -> str:
        """Build the strict curl command for ``GET /v1/screenshot``."""
        url = validate_gui_http_url(self.gui_url, "/v1/screenshot")
        token_expr = f"$(tr -d '\\r\\n' < {shlex.quote(GUI_HTTP_TOKEN_PATH)})"
        return (
            f"mkdir -p {shlex.quote(REMOTE_WORK_DIR)} && "
            f'curl -sfS -H "Authorization: Bearer {token_expr}" '
            f"{shlex.quote(url)} -o {shlex.quote(remote_path)}"
        )

    def _build_raw_http_action_command(self, payload: dict[str, Any]) -> str:
        url = validate_gui_http_url(self.gui_url, "/v1/action")
        body = json.dumps(payload, ensure_ascii=False)
        token_expr = f"$(tr -d '\\r\\n' < {shlex.quote(GUI_HTTP_TOKEN_PATH)})"
        return (
            f'curl -sfS -X POST -H "Authorization: Bearer {token_expr}" '
            f'-H "Content-Type: application/json" '
            f"--data-binary {shlex.quote(body)} {shlex.quote(url)}"
        )

    def build_http_action_command(self, action: dict[str, Any]) -> str:
        """Build the strict curl command for ``POST /v1/action``."""
        norm = dict(self.normalize_action(action))
        if norm.get("type") == "scroll":
            if "dx" in norm:
                norm["dx"] = _clamp_int(
                    norm["dx"], -GUI_HTTP_MAX_SCROLL_DELTA, GUI_HTTP_MAX_SCROLL_DELTA, 0
                )
            if "dy" in norm:
                norm["dy"] = _clamp_int(
                    norm["dy"], -GUI_HTTP_MAX_SCROLL_DELTA, GUI_HTTP_MAX_SCROLL_DELTA, 0
                )
            if norm.get("dx") == 0:
                norm.pop("dx", None)
            if norm.get("dy") == 0 and "dx" in norm:
                norm.pop("dy", None)
        return self._build_raw_http_action_command(norm)

    async def _exec_http_key(self, raw_key: str) -> tuple[bool, str, int]:
        """Send a GUI_HTTP key action with automatic schema fallback and mode caching."""
        cleaned = (raw_key or "").strip()
        x11_key = normalize_x11_key(cleaned)
        candidates: list[tuple[str, dict[str, Any]]] = [
            ("raw_key", {"type": "key", "key": cleaned}),
        ]
        if x11_key != cleaned:
            candidates.append(("x11_key", {"type": "key", "key": x11_key}))
        parts = [p for p in x11_key.split("+") if p]
        candidates.append(("keys_list", {"type": "key", "keys": parts}))
        candidates.append(("keys_str", {"type": "key", "keys": x11_key}))
        candidates.append(("combo", {"type": "key", "combo": x11_key}))

        if self._http_key_mode:
            candidates.sort(key=lambda pair: 0 if pair[0] == self._http_key_mode else 1)

        last_err = ""
        last_rc = 1
        for mode, payload in candidates:
            res = await self.environment.exec(
                self._build_raw_http_action_command(payload), timeout_sec=30
            )
            if res.return_code == 0:
                self._http_key_mode = mode
                return True, (res.stdout or "").strip()[:160], 0
            last_rc = res.return_code
            last_err = (res.stderr or res.stdout or "").strip()[:300]
        return False, last_err, last_rc

    def build_xdotool_command(self, action: dict[str, Any]) -> str:
        """Translate a normalized GUI action into a shell-safe ``xdotool`` command."""
        norm = self.normalize_action(action)
        atype = norm["type"]
        disp = shlex.quote(self.display)

        if atype == "wait":
            return f"sleep {norm['seconds']:.2f}"

        if atype == "done":
            return "true"

        if atype == "click":
            btn = _BUTTON_MAP.get(norm.get("button", "left"), "1")
            return f"DISPLAY={disp} xdotool mousemove --sync {norm['x']} {norm['y']} click {btn}"

        if atype == "double_click":
            btn = _BUTTON_MAP.get(norm.get("button", "left"), "1")
            return (
                f"DISPLAY={disp} xdotool mousemove --sync {norm['x']} {norm['y']} "
                f"click --repeat 2 --delay 80 {btn}"
            )

        if atype == "triple_click":
            btn = _BUTTON_MAP.get(norm.get("button", "left"), "1")
            return (
                f"DISPLAY={disp} xdotool mousemove --sync {norm['x']} {norm['y']} "
                f"click --repeat 3 --delay 60 {btn}"
            )

        if atype == "clear_field":
            # Works reliably across Tkinter Entry/Text (where ctrl+a moves cursor to
            # start-of-line instead of selecting all), GTK, Qt, and browsers.
            prefix = ""
            if "x" in norm and "y" in norm:
                prefix = f"mousemove --sync {norm['x']} {norm['y']} click --repeat 3 --delay 60 1 "
            return (
                f"DISPLAY={disp} xdotool {prefix}"
                "key --clearmodifiers BackSpace "
                "key --clearmodifiers Home "
                "key --clearmodifiers shift+End "
                "key --clearmodifiers BackSpace "
                "key --clearmodifiers ctrl+slash "
                "key --clearmodifiers BackSpace"
            )

        if atype == "drag":
            return (
                f"DISPLAY={disp} xdotool mousemove --sync {norm['x']} {norm['y']} "
                f"mousedown 1 mousemove --sync {norm['to_x']} {norm['to_y']} mouseup 1"
            )

        if atype == "type":
            quoted_text = shlex.quote(norm["text"])
            return f"DISPLAY={disp} xdotool type --clearmodifiers --delay 20 -- {quoted_text}"

        if atype == "key":
            keysym = normalize_x11_key(norm["key"])
            return f"DISPLAY={disp} xdotool key --clearmodifiers {shlex.quote(keysym)}"

        if atype == "scroll":
            dx = norm.get("dx", 0)
            dy = norm.get("dy", 0)
            if abs(dy) >= abs(dx):
                btn = "4" if dy < 0 else "5"
                mag = abs(dy)
            else:
                btn = "6" if dx < 0 else "7"
                mag = abs(dx)
            if mag >= 20:
                ticks = max(1, min(10, int(round(mag / 100.0)) or 1))
            else:
                ticks = max(1, min(10, mag or 3))
            return (
                f"DISPLAY={disp} xdotool mousemove --sync {norm['x']} {norm['y']} "
                f"click --repeat {ticks} --delay 30 {btn}"
            )

        raise ValueError(f"Unsupported GUI action type: {atype!r}")

    def _build_x11_screenshot_command(self, remote_path: str = REMOTE_SCREEN_PATH) -> str:
        disp = shlex.quote(self.display)
        return (
            f"mkdir -p {shlex.quote(REMOTE_WORK_DIR)} && "
            f"DISPLAY={disp} import -window root {shlex.quote(remote_path)}"
        )

    def _build_xvfb_recover_command(self) -> str:
        disp = shlex.quote(self.display)
        return (
            f"Xvfb {disp} -screen 0 {self.width}x{self.height}x24 "
            f"-nolisten tcp >/tmp/xvfb.log 2>&1 & sleep 2"
        )

    async def screenshot(self, dest_path: Path) -> Path:
        """Capture the current screen into ``dest_path`` on the host."""
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        if self.surface == SurfaceMode.GUI_HTTP:
            cmd = self.build_http_screenshot_command(REMOTE_SCREEN_PATH)
            res = await self.environment.exec(cmd, timeout_sec=30)
            if res.return_code != 0:
                err = (res.stderr or res.stdout or "").strip()[:300]
                raise RuntimeError(f"GUI_HTTP screenshot failed (rc={res.return_code}): {err}")
        else:
            cmd = self._build_x11_screenshot_command(REMOTE_SCREEN_PATH)
            res = await self.environment.exec(cmd, timeout_sec=30)
            if res.return_code != 0:
                await self.environment.exec(self._build_xvfb_recover_command(), timeout_sec=15)
                res = await self.environment.exec(cmd, timeout_sec=30)
                if res.return_code != 0:
                    err = (res.stderr or res.stdout or "").strip()[:300]
                    raise RuntimeError(
                        f"GUI_X11 screenshot failed after Xvfb recovery (rc={res.return_code}): {err}"
                    )

        await self.environment.download_file(REMOTE_SCREEN_PATH, dest_path)

        if not self._explicit_size:
            try:
                with Image.open(dest_path) as im:
                    w, h = im.size
                if w >= 640 and h >= 480:
                    self.width, self.height = w, h
            except Exception:
                pass

        return dest_path

    async def act(self, action: dict[str, Any]) -> str:
        """Execute a single normalized mouse/keyboard/wait action on the screen."""
        norm = self.normalize_action(action)
        atype = norm["type"]

        if atype == "wait":
            secs = norm["seconds"]
            await asyncio.sleep(secs)
            return f"wait {secs:.1f}s"

        if atype == "done":
            return "done"

        if self.surface == SurfaceMode.GUI_HTTP:
            if atype == "triple_click":
                r1 = await self.environment.exec(
                    self._build_raw_http_action_command(
                        {"type": "double_click", "x": norm["x"], "y": norm["y"], "button": norm.get("button", "left")}
                    ),
                    timeout_sec=30,
                )
                r2 = await self.environment.exec(
                    self._build_raw_http_action_command(
                        {"type": "click", "x": norm["x"], "y": norm["y"], "button": norm.get("button", "left")}
                    ),
                    timeout_sec=30,
                )
                if r1.return_code != 0 and r2.return_code != 0:
                    err = (r2.stderr or r1.stderr or "").strip()[:300]
                    return f"error(rc={r2.return_code}): {err}"
                out = (r2.stdout or r1.stdout or "").strip()[:160]
                return f"http_ok triple_click {out}".strip()

            if atype == "clear_field":
                if "x" in norm and "y" in norm:
                    await self.environment.exec(
                        self._build_raw_http_action_command(
                            {"type": "double_click", "x": norm["x"], "y": norm["y"], "button": "left"}
                        ),
                        timeout_sec=30,
                    )
                    await self.environment.exec(
                        self._build_raw_http_action_command(
                            {"type": "click", "x": norm["x"], "y": norm["y"], "button": "left"}
                        ),
                        timeout_sec=30,
                    )
                await self._exec_http_key("ctrl+a")
                await self._exec_http_key("BackSpace")
                text_val = norm.get("text")
                if text_val:
                    type_res = await self.environment.exec(
                        self._build_raw_http_action_command({"type": "type", "text": text_val}),
                        timeout_sec=30,
                    )
                    if type_res.return_code != 0:
                        err = (type_res.stderr or type_res.stdout or "").strip()[:300]
                        return f"error(rc={type_res.return_code}): {err}"
                    out = (type_res.stdout or "").strip()[:160]
                    return f"http_ok clear_field+type {out}".strip()
                return "http_ok clear_field"

            if atype == "key":
                ok, out_or_err, rc = await self._exec_http_key(norm["key"])
                if ok:
                    return f"http_ok key {out_or_err}".strip()
                return (
                    f"error(rc={rc}): {out_or_err} "
                    "(key rejected by GUI_HTTP server; prefer click/scroll/type)"
                ).strip()

            cmd = self.build_http_action_command(norm)
            res = await self.environment.exec(cmd, timeout_sec=30)
            if res.return_code != 0 and atype == "scroll":
                dx = int(norm.get("dx", 0))
                dy = int(norm.get("dy", 0))
                if abs(dy) >= abs(dx):
                    direction = "down" if dy >= 0 else "up"
                    amount = max(1, min(GUI_HTTP_MAX_SCROLL_DELTA, abs(dy) or 3))
                    key_fallback = "Page_Down" if dy >= 0 else "Page_Up"
                else:
                    direction = "right" if dx > 0 else "left"
                    amount = max(1, min(GUI_HTTP_MAX_SCROLL_DELTA, abs(dx) or 3))
                    key_fallback = "Right" if dx > 0 else "Left"
                dir_payload = {
                    "type": "scroll",
                    "x": norm["x"],
                    "y": norm["y"],
                    "direction": direction,
                    "amount": amount,
                }
                dir_res = await self.environment.exec(
                    self._build_raw_http_action_command(dir_payload), timeout_sec=30
                )
                if dir_res.return_code == 0:
                    out = (dir_res.stdout or "").strip()[:160]
                    return f"http_ok scroll(direction_fallback) {out}".strip()
                key_ok, key_out, _ = await self._exec_http_key(key_fallback)
                if key_ok:
                    return f"http_ok scroll(key_fallback:{key_fallback}) {key_out}".strip()
                err = (key_out or dir_res.stderr or res.stderr or "").strip()[:300]
                return f"error(rc={res.return_code}): {err}"
            if res.return_code != 0:
                err = (res.stderr or res.stdout or "").strip()[:300]
                return f"error(rc={res.return_code}): {err}"
            out = (res.stdout or "").strip()[:160]
            return f"http_ok {atype} {out}".strip()

        cmd = self.build_xdotool_command(norm)
        res = await self.environment.exec(cmd, timeout_sec=30)
        if atype == "clear_field":
            if res.return_code != 0:
                err = (res.stderr or res.stdout or "").strip()[:300]
                return f"error(rc={res.return_code}): {err}"
            text_val = norm.get("text")
            if text_val:
                type_res_str = await self.act({"type": "type", "text": text_val})
                if type_res_str.startswith("error("):
                    return type_res_str
                return f"x11_ok clear_field+{type_res_str}"
            return "x11_ok clear_field"

        if res.return_code != 0 and atype == "type" and any(ord(ch) > 127 for ch in norm["text"]):
            disp = shlex.quote(self.display)
            qtext = shlex.quote(norm["text"])
            clip_cmd = (
                f"(printf %s {qtext} | DISPLAY={disp} xclip -selection clipboard 2>/dev/null || "
                f"printf %s {qtext} | DISPLAY={disp} xsel --clipboard --input 2>/dev/null) && "
                f"DISPLAY={disp} xdotool key --clearmodifiers ctrl+v"
            )
            clip_res = await self.environment.exec(clip_cmd, timeout_sec=20)
            if clip_res.return_code == 0:
                return f"x11_ok type(clipboard_fallback) len={len(norm['text'])}"
            err = (clip_res.stderr or res.stderr or "").strip()[:300]
            return f"error(rc={clip_res.return_code}): {err}"

        if res.return_code != 0:
            err = (res.stderr or res.stdout or "").strip()[:300]
            return f"error(rc={res.return_code}): {err}"
        return f"x11_ok {atype}"


# ---------------------------------------------------------------------------
# Message & context window helpers (API v1.2 safe)
# ---------------------------------------------------------------------------


def enforce_image_window(
    messages: list[dict[str, Any]],
    max_images: int = MAX_SCREENSHOT_WINDOW,
) -> list[dict[str, Any]]:
    """Strip images from ``system`` messages and keep at most ``max_images`` newest images."""
    max_images = max(0, int(max_images))
    cleaned: list[dict[str, Any]] = []
    image_positions: list[tuple[int, int]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    if role == "system":
                        continue
                    image_positions.append((len(cleaned), len(new_parts)))
                    new_parts.append(dict(part))
                else:
                    new_parts.append(dict(part) if isinstance(part, dict) else part)
            cleaned.append({**msg, "content": new_parts})
        else:
            cleaned.append(dict(msg))

    if len(image_positions) > max_images:
        drop_count = len(image_positions) - max_images
        for msg_idx, part_idx in image_positions[:drop_count]:
            cleaned[msg_idx]["content"][part_idx] = {
                "type": "text",
                "text": "[earlier screenshot omitted]",
            }

    return cleaned


def _render_screen_window(
    window_paths: list[tuple[str, Path]],
    *,
    latest_max_dim: int,
    older_max_dim: int,
) -> list[tuple[str, str]]:
    """Encode screenshot window paths with smaller max_dim on older frames."""
    trimmed = window_paths[-MAX_SCREENSHOT_WINDOW:]
    rendered: list[tuple[str, str]] = []
    last_idx = len(trimmed) - 1
    for idx, (label, path) in enumerate(trimmed):
        dim = latest_max_dim if idx == last_idx else older_max_dim
        rendered.append((label, to_data_uri(path, max_dim=dim)))
    return rendered


def _is_pure_wait_batch(driver: ScreenDriver, batch: list[dict[str, Any]]) -> bool:
    """Return True if ``batch`` is non-empty and every action normalizes to ``wait``."""
    if not batch:
        return False
    for item in batch:
        try:
            if driver.normalize_action(item)["type"] != "wait":
                return False
        except Exception:
            return False
    return True


def _build_vision_messages(
    system_prompt: str,
    context_text: str,
    history_lines: list[str],
    screenshot_window: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Build API v1.2-compliant vision messages with <=2 screenshots in user role only."""
    user_parts: list[dict[str, Any]] = [{"type": "text", "text": context_text}]
    if history_lines:
        trimmed = history_lines[-MAX_HISTORY_LINES:]
        user_parts.append(
            {
                "type": "text",
                "text": "Recent step history (oldest folded):\n" + "\n".join(trimmed),
            }
        )
    for label, data_uri in screenshot_window[-MAX_SCREENSHOT_WINDOW:]:
        user_parts.append({"type": "text", "text": label})
        user_parts.append({"type": "image_url", "image_url": {"url": data_uri}})

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_parts},
    ]
    return enforce_image_window(messages, max_images=MAX_SCREENSHOT_WINDOW)


def _extract_xy(action: dict[str, Any]) -> tuple[int, int] | None:
    pt = _extract_xy_from_action(action)
    if pt is None:
        return None
    try:
        return (int(round(float(pt[0]))), int(round(float(pt[1]))))
    except (TypeError, ValueError):
        return None


def _extract_action_batch(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return up to ``MAX_ACTIONS_PER_TURN`` action dicts from ``actions`` or ``action``."""
    raw_batch = payload.get("actions")
    if isinstance(raw_batch, list) and raw_batch:
        return [a for a in raw_batch if isinstance(a, dict)][:MAX_ACTIONS_PER_TURN]
    single = payload.get("action")
    if isinstance(single, dict):
        return [single]
    return []


def _format_notes(notes: dict[str, Any], limit: int = MAX_NOTES_JSON_CHARS) -> str:
    raw = json.dumps(notes, ensure_ascii=False, indent=2)
    if len(raw) <= limit:
        return raw
    return raw[:limit] + "\n... [truncated]"


def _merge_notes(notes: dict[str, Any], payload: dict[str, Any]) -> None:
    """Merge structured scratchpad updates from either ``v-swift`` or ``v-pro``."""
    notes_update = payload.get("notes_update")
    src = notes_update if isinstance(notes_update, dict) else {}

    new_items = (
        src.get("items")
        or payload.get("harvested_items")
        or payload.get("items")
        or []
    )
    if isinstance(new_items, list):
        existing_by_id: dict[str, dict[str, Any]] = {}
        for item in notes["items"]:
            if isinstance(item, dict) and item.get("item_id") is not None:
                existing_by_id[str(item["item_id"])] = item
        for item in new_items:
            if not isinstance(item, dict):
                continue
            item_id = item.get("item_id") or item.get("id")
            if item_id is not None:
                key = str(item_id)
                if key in existing_by_id:
                    existing_by_id[key].update(item)
                else:
                    entry = dict(item)
                    entry.setdefault("item_id", key)
                    notes["items"].append(entry)
                    existing_by_id[key] = entry
            elif item not in notes["items"]:
                notes["items"].append(item)

    new_policies = (
        src.get("policies")
        or payload.get("harvested_policies")
        or payload.get("policies")
        or []
    )
    if isinstance(new_policies, list):
        for pol in new_policies:
            pol_s = str(pol).strip()
            if pol_s and pol_s not in notes["policies"]:
                notes["policies"].append(pol_s)

    new_completed = src.get("completed_items") or payload.get("completed_items") or []
    if isinstance(new_completed, list):
        for cid in new_completed:
            cid_s = str(cid).strip()
            if cid_s and cid_s not in notes["completed_items"]:
                notes["completed_items"].append(cid_s)

    progress = payload.get("decision_progress")
    if isinstance(progress, dict) and isinstance(progress.get("completed"), list):
        for cid in progress["completed"]:
            cid_s = str(cid).strip()
            if cid_s and cid_s not in notes["completed_items"]:
                notes["completed_items"].append(cid_s)

    if src.get("facts") and isinstance(src["facts"], dict):
        notes["facts"].update(src["facts"])

    obs = str(payload.get("observation") or "").strip()
    if obs:
        notes["observations"].append(obs[:360])
        if len(notes["observations"]) > 30:
            notes["observations"] = notes["observations"][-30:]


def _run_computations(notes: dict[str, Any], raw_compute: Any) -> list[str]:
    """Evaluate optional ``compute`` expression(s) via safe AST evaluator."""
    exprs: list[str] = []
    if isinstance(raw_compute, str) and raw_compute.strip():
        exprs = [raw_compute.strip()]
    elif isinstance(raw_compute, list):
        exprs = [str(e).strip() for e in raw_compute if isinstance(e, (str, int, float)) and str(e).strip()][:8]

    feedback: list[str] = []
    for expr in exprs:
        try:
            res = safe_eval_math(expr)
            notes["computed"].append({"expr": expr, "result": res})
            feedback.append(f"COMPUTE {expr} = {res}")
        except Exception as exc:
            notes["computed"].append({"expr": expr, "error": str(exc)})
            feedback.append(f"COMPUTE_ERROR {expr}: {exc}")

    if len(notes["computed"]) > 30:
        notes["computed"] = notes["computed"][-30:]
    return feedback


def _sanitize_rel_output_path(raw_path: str) -> str | None:
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    if not cleaned:
        return None
    for prefix in ("/app/output/", "app/output/", "/tmp/work/candidate_output/", "./"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    cleaned = cleaned.lstrip("/")
    p = PurePosixPath(cleaned)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        return None
    return str(p)


async def _stage_agent_outputs(
    environment: BaseEnvironment,
    work_dir: Path,
    agent_outputs: dict[str, Any],
) -> list[str]:
    """Write model-synthesized output files safely into ``/tmp/work/candidate_output/``."""
    if not isinstance(agent_outputs, dict) or not agent_outputs:
        return []

    local_out_dir = work_dir / "candidate_output"
    local_out_dir.mkdir(parents=True, exist_ok=True)
    await environment.exec(f"mkdir -p {shlex.quote(CANDIDATE_OUTPUT_DIR)}", timeout_sec=15)

    staged: list[str] = []
    for raw_name, content in agent_outputs.items():
        rel = _sanitize_rel_output_path(raw_name)
        if not rel:
            continue
        local_path = local_out_dir / rel
        local_path.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(content, (dict, list)):
            if (
                rel.lower().endswith(".csv")
                and isinstance(content, list)
                and content
                and isinstance(content[0], dict)
            ):
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=list(content[0].keys()))
                writer.writeheader()
                for row in content:
                    if isinstance(row, dict):
                        writer.writerow(row)
                text = buf.getvalue()
            else:
                text = json.dumps(content, ensure_ascii=False, indent=2)
        else:
            text = str(content)

        local_path.write_text(text, encoding="utf-8")
        remote_target = f"{CANDIDATE_OUTPUT_DIR}/{rel}"
        parent_dir = str(PurePosixPath(remote_target).parent)
        if parent_dir != CANDIDATE_OUTPUT_DIR:
            await environment.exec(f"mkdir -p {shlex.quote(parent_dir)}", timeout_sec=15)
        await environment.upload_file(local_path, remote_target)
        staged.append(rel)

    return staged


# ---------------------------------------------------------------------------
# Stage 3B entry point (Unified Adaptive Visual-ReAct Loop)
# ---------------------------------------------------------------------------


_ACTION_SCHEMA_HELP = (
    'Action shapes (ALWAYS use integer "x" and "y" keys, NOT a "coordinate" array):\n'
    '- {"type": "click", "x": 270, "y": 283}\n'
    '- {"type": "double_click", "x": 270, "y": 283}\n'
    '- {"type": "triple_click", "x": 270, "y": 283}\n'
    '- {"type": "clear_field", "x": 1050, "y": 663, "text": "optional new value"}\n'
    '- {"type": "drag", "x": 100, "y": 200, "to_x": 400, "to_y": 200}\n'
    '- {"type": "type", "text": "..."}\n'
    '- {"type": "key", "key": "ctrl+a"}\n'
    '- {"type": "scroll", "x": 640, "y": 360, "dy": 5}  (POSITIVE dy = DOWN, NEGATIVE dy = UP; |dy| <= 10)\n'
    '- {"type": "wait", "seconds": 0.5}\n'
    '- {"type": "done"}\n'
)

_REACT_SYSTEM_PROMPT = (
    "You are an adaptive, strictly screen-only GUI agent.\n"
    "RULES:\n"
    "- Read the gridded screenshot carefully. A red crosshair marks your previous click (x,y).\n"
    "- POLICY-FIRST (MANDATORY): NEVER click Approve/Reject/Save/Submit or invent/guess reason codes "
    '(e.g. "THIET_CON_DAU") before reading the policy document and recording its exact rules and exact '
    'reason codes in `notes["policies"]`.\n'
    "- STRICT SCOPE FILTERING: Verify the exact target department/entity from `TASK INSTRUCTION` and "
    "`Scope filter` on BOTH the list view AND the detail view before editing or deciding; immediately "
    "skip/back out of any out-of-scope row without mutating it.\n"
    "- NO WAIT LOOPS: Never repeat `wait` more than twice in a row on an unchanged screen; reload "
    "via `F5` / `ctrl+r`, click reload, scroll, or go back and re-open the link/PDF.\n"
    "- SCROLL & CONTROLS: POSITIVE `dy` scrolls DOWN, NEGATIVE `dy` scrolls UP (keep `|dy| <= 10`). "
    "To replace text in an input box (especially X11/Tkinter where `ctrl+a` moves cursor to start), "
    "use `clear_field` with `x`,`y` and optional `text` instead of `ctrl+a`. "
    "For HTML `<select>` dropdowns, click once to open, then click the desired option row directly "
    "(do NOT type+Enter on native `<select>` or re-click the trigger while open). "
    "To leave a PDF browser tab, click the original app tab at the top bar (y~15..25).\n"
    "- Work adaptively: read pages/policies/items AND fill/save forms efficiently in parallel where visible.\n"
    "- Use `actions` (batch of up to 4 primitive actions, e.g. clear_field -> click next -> type -> wait) "
    "to cut turns sharply!\n"
    "- Multi-item throughput: when multiple in-scope items remain, batch related clicks/navigations/form fills "
    "cleanly (up to 4 actions/turn) and move straight to the next pending item right after confirming a "
    "completed action — do NOT waste turns re-checking already-processed items.\n"
    "- Keep `observation` concise (under 60 words); never echo long corrupted strings.\n"
    "- Store discovered facts in `notes_update` (`items`, `policies`, `facts`, `completed_items`).\n"
    "- Use `compute` (pure Python arithmetic like \"125000 + 340000\" or \"round(sum([1,2,3])/3, 2)\") "
    "for ANY calculation — never do mental arithmetic!\n"
    "- Set `request_pro_check=true` if you need a senior check on complex policy rules/decisions/totals.\n"
    "- Set `is_irreversible=true` before your first irreversible Approve/Reject/Save/Submit/Delete click "
    "(a senior checkpoint will verify it immediately).\n"
    "- If the task requires files under `/app/output/` (e.g. `/app/output/answer.json`), include them in "
    "`agent_outputs` before setting `all_done=true`.\n"
    "- Set `applied_mutation=true` once you save/approve/reject/submit on screen.\n"
    "- Set `all_done=true` ONLY after ALL required changes are saved and visually confirmed.\n"
    + _ACTION_SCHEMA_HELP
    + "Return STRICT JSON ONLY:\n"
    '{"observation": str, '
    '"notes_update": {"items": [{"item_id": str, "data": obj}], "policies": [str], "facts": obj, "completed_items": [str]}, '
    '"compute": str | [str] | null, '
    '"request_pro_check": bool, '
    '"is_irreversible": bool, '
    '"agent_outputs": obj | null, '
    '"applied_mutation": bool, '
    '"actions": [action_obj, ...], '
    '"all_done": bool}'
)

_PRO_CHECKPOINT_SYSTEM_PROMPT = (
    "You are the senior Decision Checkpoint verifier for a screen-only GUI agent.\n"
    "Verify the exact policy rules, calculations, target items, form field values, and click coordinates "
    "using the screenshot, verbatim task instruction, DecisionContract, CaseDossier, and working notes.\n"
    "POLICY-FIRST (MANDATORY): NEVER approve, reject, save, submit, or invent/guess any reason code "
    '(e.g. "THIET_CON_DAU") unless the policy document has been read and its exact rules and exact reason '
    'codes are recorded in `notes["policies"]`. If policies are missing, direct reading the policy '
    "document first.\n"
    "STRICT SCOPE FILTERING: Verify the exact target department/entity from `TASK INSTRUCTION` and "
    "`Scope filter` on BOTH list and detail views; skip/back out of any out-of-scope row without mutating it.\n"
    "SCROLL & TEXT FIELDS: POSITIVE `dy` scrolls DOWN, NEGATIVE `dy` scrolls UP (|dy| <= 10). "
    "For replacing text in X11/Tkinter inputs, use `clear_field` with `x`,`y` and `text` (NOT `ctrl+a`).\n"
    "If a red crosshair or 2x zoomed crop is shown, inspect the exact pixel offset and return corrected "
    "ORIGINAL screen coordinates.\n"
    "If ready to act, return up to 4 exact `actions` to execute immediately; otherwise explain exact values "
    "and steps in `next_plan`.\n"
    "Keep `observation`, `next_plan`, and each `note` concise (under 80 words total, no essays).\n"
    "If the DecisionContract requires files under /app/output/, include them in `agent_outputs`.\n"
    + _ACTION_SCHEMA_HELP
    + "Return STRICT JSON ONLY:\n"
    '{"observation": str, '
    '"decisions": [{"item_id": str, "decision": str, "reason_code": str, "fields": obj, "note": str}], '
    '"next_plan": str, '
    '"compute": str | [str] | null, '
    '"notes_update": {"items": [obj], "policies": [str], "facts": obj, "completed_items": [str]}, '
    '"agent_outputs": obj, '
    '"applied_mutation": bool, '
    '"actions": [action_obj, ...], '
    '"all_done": bool}'
)

_OUTPUT_FINALIZE_SYSTEM_PROMPT = (
    "You synthesize required `/app/output/...` JSON/CSV/text report files strictly from the "
    "screen-only GUI agent's harvested notes, decisions, and step history.\n"
    "Follow the exact schema, keys, rounding, and Vietnamese diacritics required by TASK INSTRUCTION.\n"
    "Return STRICT JSON ONLY:\n"
    '{"observation": str, "agent_outputs": {"/app/output/...": obj_or_str}}'
)

_NO_OUTPUT_FILE_RE = re.compile(
    r"kh[oô]ng\s+(?:c[aầ]n\s+)?ghi\s+file(?:\s+n[aà]o)?\s+v[aà]o\s+`?/app/output"
    r"|no\s+file\s+output"
    r"|no\s+file\s+written\s+to\s+/app/output"
    r"|gui\s+form\s+submission\s+only",
    re.IGNORECASE,
)
_APP_OUTPUT_PATH_RE = re.compile(r"/app/output/([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8})")
_VALID_REL_OUTPUT_RE = re.compile(r"^[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}$")


def _extract_required_output_files(instruction: str, contract: DecisionContract) -> list[str]:
    """Return deduplicated real relative filenames required under ``/app/output/``."""
    instr = instruction or ""
    if _NO_OUTPUT_FILE_RE.search(instr):
        return []

    found: list[str] = []
    seen: set[str] = set()

    def _add(raw_path: str) -> None:
        raw_s = str(raw_path or "").strip()
        if not raw_s:
            return
        low = raw_s.lower()
        if any(tok in low for tok in ("n/a", "(none", "no file", "gui form", "—", "–")):
            return
        if " " in raw_s:
            return
        rel = _sanitize_rel_output_path(raw_s)
        if not rel or not _VALID_REL_OUTPUT_RE.match(rel):
            return
        if rel not in seen:
            seen.add(rel)
            found.append(rel)

    for spec in contract.output_specs or []:
        if isinstance(spec, dict):
            _add(str(spec.get("path") or ""))
        elif isinstance(spec, str):
            _add(spec)

    for match in _APP_OUTPUT_PATH_RE.finditer(instr):
        _add(match.group(1))

    return found


def _canonical_batch_signature(actions: list[dict[str, Any]]) -> str:
    """Return a canonical signature of non-wait normalized actions for loop detection."""
    non_wait = [a for a in actions if isinstance(a, dict) and a.get("type") not in {"wait", "done"}]
    if not non_wait:
        return ""
    return json.dumps(non_wait, ensure_ascii=False, sort_keys=True)


def _persist_state_files(
    notes_path: Path,
    harvest_path: Path,
    decisions_path: Path,
    notes: dict[str, Any],
    decisions_payload: dict[str, Any],
) -> None:
    notes_path.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    harvest_path.write_text(
        json.dumps(
            {
                "surface": notes.get("surface", ""),
                "items": notes.get("items", []),
                "policies": notes.get("policies", []),
                "observations": notes.get("observations", []),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    decisions_path.write_text(
        json.dumps(decisions_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


async def _maybe_ocr_screenshot(
    screen_path: Path,
    *,
    step_idx: int,
    pixel_diff: float,
    stuck_count: int,
    is_stuck_escalation: bool = False,
    seconds_remaining: float = float("inf"),
    timeout_s: float = OCR_TIMEOUT_SECONDS,
) -> str:
    """Return a bounded-latency OCR coordinate index ONLY on stuck escalations.

    Routine GUI turns rely directly on the gridded screenshot so CPU OCR lock
    contention from concurrent PDF tasks can never starve the GUI loop.
    """
    del step_idx, pixel_diff
    if not (is_stuck_escalation or stuck_count >= STUCK_TRIGGER_COUNT):
        return ""
    if seconds_remaining < OCR_MIN_REMAINING_SECONDS:
        return ""

    loop_id = id(asyncio.get_running_loop())
    inflight = _OCR_INFLIGHT_BY_LOOP.get(loop_id)
    if inflight is not None and not inflight.done():
        return ""

    task: asyncio.Task[Any] = asyncio.create_task(
        ocr_image_async(screen_path, source_label="gui_screen", max_boxes=OCR_MAX_BOXES)
    )
    _OCR_INFLIGHT_BY_LOOP[loop_id] = task

    def _on_ocr_done(done_task: asyncio.Task[Any]) -> None:
        if _OCR_INFLIGHT_BY_LOOP.get(loop_id) is done_task:
            _OCR_INFLIGHT_BY_LOOP.pop(loop_id, None)
        if not done_task.cancelled():
            try:
                done_task.exception()
            except Exception:
                pass

    task.add_done_callback(_on_ocr_done)
    try:
        ocr_res = await asyncio.wait_for(asyncio.shield(task), timeout=max(0.1, float(timeout_s)))
    except (asyncio.TimeoutError, TimeoutError, Exception):
        return ""

    if ocr_res is None or ocr_res.box_count == 0:
        return ""
    grounded = ocr_res.format_grounded_index(max_chars=2000)
    if not grounded:
        return ""
    return f"\n## On-Screen OCR Coordinates (px)\n{grounded}\n"


async def run_gui_stage(
    environment: BaseEnvironment,
    instruction: str,
    probe: ProbeReport,
    dossier: CaseDossier,
    contract: DecisionContract,
    gateway: LLMGateway,
    work_dir: Path,
    prior_defects: list[str] | None = None,
) -> ExecutionResult:
    """Execute the ST-OSV v2 Unified Adaptive Visual-ReAct screen-only GUI workflow."""
    if probe.surface not in GUI_SURFACES:
        raise ValueError(
            f"run_gui_stage only supports GUI_HTTP/GUI_X11 surfaces, got {probe.surface!r}"
        )

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    steps_dir = work_dir / "gui_steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    notes_path = work_dir / "gui_notes.json"
    harvest_path = work_dir / "gui_harvest.json"
    decisions_path = work_dir / "gui_decisions.json"
    confirm_path = work_dir / "gui_confirm.png"

    driver = ScreenDriver(
        environment,
        probe.surface,
        gui_url=probe.gui_url,
        display=probe.display,
    )

    notes: dict[str, Any] = {
        "surface": probe.surface.value,
        "items": [],
        "policies": [],
        "facts": {},
        "computed": [],
        "completed_items": [],
        "observations": [],
        "last_pro_check": "",
    }
    decisions_payload: dict[str, Any] = {
        "summary": "",
        "decisions": [],
        "action_plan": [],
        "agent_outputs": {},
    }

    errors: list[str] = []
    history_lines: list[str] = []
    screen_window_paths: list[tuple[str, Path]] = []
    staged_outputs: list[str] = []
    required_outputs = _extract_required_output_files(instruction, contract)

    steps_taken = 0
    actions_executed = 0
    escalation_count = 0
    decision_checkpoints = 0
    pro_checked_before_commit = False
    consecutive_stuck = 0
    consecutive_waits = 0
    consecutive_action_errors = 0
    consecutive_llm_errors = 0
    wait_recovery_count = 0
    last_click_xy: tuple[int, int] | None = None
    last_raw_path: Path | None = None
    last_pixel_diff: float = 1.0
    recent_action_sigs: list[str] = []
    recent_raw_paths: list[Path] = []
    loop_warning_msg = ""
    tried_output_synthesis = False
    gui_applied = False
    all_done = False

    defects_block = ""
    if prior_defects:
        defects_block = (
            "\nPrior Critic defects to fix carefully "
            "(do NOT return all_done=true with 0 actions unless every defect below is already visibly fixed on screen!):\n- "
            + "\n- ".join(str(d) for d in prior_defects)
        )

    x11_tip_block = ""
    if probe.surface == SurfaceMode.GUI_X11:
        x11_tip_block = (
            "X11/Tkinter TIP: `ctrl+a` moves cursor to start (does NOT select all) in Tkinter fields. "
            'Always use `{"type": "clear_field", "x": ..., "y": ..., "text": "..."}` to replace text.\n'
        )

    async def _try_stage_payload_outputs(payload_obj: dict[str, Any]) -> None:
        agent_outputs = payload_obj.get("agent_outputs")
        if isinstance(agent_outputs, dict) and agent_outputs:
            decisions_payload["agent_outputs"] = {
                **(decisions_payload.get("agent_outputs") or {}),
                **agent_outputs,
            }
            try:
                new_staged = await _stage_agent_outputs(environment, work_dir, agent_outputs)
                for rel in new_staged:
                    if rel not in staged_outputs:
                        staged_outputs.append(rel)
            except Exception as exc:
                errors.append(f"Staging agent_outputs failed: {exc}")

    def _missing_required_outputs() -> list[str]:
        return [rel for rel in required_outputs if rel not in staged_outputs]

    for step_idx in range(1, MAX_STEPS + 1):
        rem = gateway.seconds_remaining()
        if rem < MIN_REMAINING_SECONDS:
            errors.append(
                f"GUI loop stopped gracefully at step {step_idx} (remaining={rem:.1f}s < {MIN_REMAINING_SECONDS}s)"
            )
            break

        before_path = last_raw_path
        if before_path is None or not before_path.exists():
            before_path = steps_dir / f"step_{step_idx:02d}_before.png"
            try:
                await driver.screenshot(before_path)
                last_raw_path = before_path
            except Exception as exc:
                errors.append(f"Screenshot failed at step {step_idx}: {exc}")
                break

        if not recent_raw_paths or recent_raw_paths[-1] != before_path:
            recent_raw_paths.append(before_path)
            if len(recent_raw_paths) > 4:
                recent_raw_paths = recent_raw_paths[-4:]

        grid_path = steps_dir / f"step_{step_idx:02d}_grid.png"
        draw_coordinate_grid(before_path, grid_path, last_click_xy=last_click_xy)

        # Case A: Automatic stuck escalation (2 consecutive non-wait stuck/looping turns)
        auto_stuck_esc = (
            consecutive_stuck >= STUCK_TRIGGER_COUNT
            and escalation_count < MAX_STUCK_ESCALATIONS
        )

        # Run local OCR ONLY on stuck escalations (bounded timeout) so routine steps stay fast.
        ocr_grounding_block = ""
        if auto_stuck_esc:
            ocr_grounding_block = await _maybe_ocr_screenshot(
                before_path,
                step_idx=step_idx,
                pixel_diff=last_pixel_diff,
                stuck_count=consecutive_stuck,
                is_stuck_escalation=True,
                seconds_remaining=rem,
            )

        urgency_block = ""
        if rem < URGENCY_REMAINING_SECONDS and not gui_applied:
            urgency_block = (
                f"\nURGENT TIME CHECK: Only {rem:.0f}s remaining and NO change/form has been saved yet! "
                "Stop extra browsing, finalize your answers using harvested notes + `compute`, "
                "and apply/save your changes NOW!\n"
            )

        wait_recovery_block = ""
        if consecutive_waits >= WAIT_TRIGGER_COUNT:
            wait_recovery_block = (
                f"\nWAIT LOOP RECOVERY: {consecutive_waits} consecutive wait-only turns produced "
                f"no visual change (pixel_diff_ratio < {STUCK_DIFF_THRESHOLD}). "
                "DO NOT emit another `wait`! Take an active recovery action NOW: "
                "press `F5` or `ctrl+r` to reload, click the reload button, scroll, "
                "or go back and re-open the link/PDF.\n"
            )

        loop_block = ""
        if loop_warning_msg:
            loop_block = f"\nLOOP / OSCILLATION WARNING: {loop_warning_msg}\n"

        missing_now = _missing_required_outputs()
        required_outputs_block = ""
        if required_outputs:
            required_outputs_block = (
                f"Required /app/output/ files: {required_outputs} | Already staged: {staged_outputs}"
                + (
                    f" | STILL MISSING: {missing_now} (emit in `agent_outputs` before `all_done=true`!)"
                    if missing_now
                    else " (all required files staged)"
                )
                + "\n"
            )

        base_context = (
            f"Step {step_idx}/{MAX_STEPS} | Surface: {probe.surface.value} "
            f"| Screen: {driver.width}x{driver.height} | Remaining: {rem:.0f}s\n"
            f"Last click crosshair: {last_click_xy} | Saved/applied yet: {gui_applied}\n"
            f"{x11_tip_block}"
            f"{required_outputs_block}"
            f"{urgency_block}"
            f"{wait_recovery_block}"
            f"{loop_block}"
            f"TASK INSTRUCTION:\n{instruction}\n\n"
            f"Scope filter: {contract.scope_filter}\n"
            f"Mutation policy: {contract.mutation_policy}\n"
            f"Rules: {json.dumps(contract.rules_ordered[:12], ensure_ascii=False)}\n"
            f"Working notes:\n{_format_notes(notes)}\n"
            f"{ocr_grounding_block}"
            f"{defects_block}"
        )

        active_payload: dict[str, Any]
        used_pro = False
        batch_approved = True

        if auto_stuck_esc:
            used_pro = True
            escalation_count += 1
            consecutive_stuck = 0
            box = _zoom_box_around(last_click_xy, driver.width, driver.height)
            zoom_path = steps_dir / f"step_{step_idx:02d}_zoom.png"
            crop_zoom(before_path, zoom_path, box, scale=2.0, annotate=True)
            pro_grid_uri = to_data_uri(grid_path, max_dim=PRO_IMAGE_MAX_DIM)
            zoom_uri = to_data_uri(zoom_path, max_dim=PRO_IMAGE_MAX_DIM)

            esc_context = (
                f"STUCK ESCALATION ({escalation_count}/{MAX_STUCK_ESCALATIONS}): "
                f"{STUCK_TRIGGER_COUNT} consecutive non-wait turns produced no real progress "
                f"(static screen, loop/oscillation, or repeated action error).\n"
                f"Last click coordinate: {last_click_xy}.\n"
                f"Image 1 is the full gridded screen ({driver.width}x{driver.height}) with red crosshair.\n"
                f"Image 2 is a 2x zoomed crop of ORIGINAL box {box}. "
                'Return corrected ORIGINAL screen integer "x","y" coordinates (or `clear_field` / '
                "different control) and keep `observation`/`next_plan`/`note` under 80 words.\n\n"
                + base_context
                + f"\nDECISION CONTRACT:\n{json.dumps(contract.to_dict(), ensure_ascii=False)}\n"
                + f"CASE DOSSIER:\n{json.dumps(dossier.to_dict(), ensure_ascii=False)}\n"
            )
            esc_messages = _build_vision_messages(
                _PRO_CHECKPOINT_SYSTEM_PROMPT,
                esc_context,
                history_lines,
                [
                    (f"Step {step_idx} FULL GRID ({driver.width}x{driver.height})", pro_grid_uri),
                    (f"Step {step_idx} 2x ZOOM box={box}", zoom_uri),
                ],
            )
            try:
                active_payload, _ = await gateway.complete_json(
                    ModelTier.PRO,
                    esc_messages,
                    stage="gui_pro_stuck",
                    reasoning_effort="low",
                    max_tokens=8192,
                    temperature=0.0,
                )
                consecutive_llm_errors = 0
            except AssertionError:
                raise
            except Exception as exc:
                errors.append(f"PRO stuck escalation error at step {step_idx}: {exc}")
                consecutive_llm_errors += 1
                if (
                    consecutive_llm_errors <= MAX_CONSECUTIVE_LLM_ERRORS
                    and gateway.seconds_remaining() >= MIN_REMAINING_SECONDS + 15.0
                ):
                    history_lines.append(f"Step {step_idx}: [PRO_ESC_ERR] {str(exc)[:120]}")
                    continue
                break
        else:
            screen_window_paths.append(
                (f"Step {step_idx} ({driver.width}x{driver.height})", grid_path)
            )
            screen_window_paths = screen_window_paths[-MAX_SCREENSHOT_WINDOW:]
            swift_window = _render_screen_window(
                screen_window_paths,
                latest_max_dim=SWIFT_IMAGE_MAX_DIM,
                older_max_dim=SWIFT_PREV_IMAGE_MAX_DIM,
            )
            messages = _build_vision_messages(
                _REACT_SYSTEM_PROMPT, base_context, history_lines, swift_window
            )
            try:
                swift_payload, _ = await gateway.complete_json(
                    ModelTier.SWIFT,
                    messages,
                    stage="gui_step",
                    thinking=False,
                    max_tokens=SWIFT_MAX_TOKENS,
                    temperature=0.1,
                    timeout_override=SWIFT_TIMEOUT_SECONDS,
                )
                consecutive_llm_errors = 0
            except AssertionError:
                raise
            except Exception as exc:
                errors.append(f"SWIFT step LLM error at step {step_idx}: {exc}")
                consecutive_llm_errors += 1
                if (
                    consecutive_llm_errors <= MAX_CONSECUTIVE_LLM_ERRORS
                    and gateway.seconds_remaining() >= MIN_REMAINING_SECONDS + 15.0
                ):
                    history_lines.append(f"Step {step_idx}: [SWIFT_ERR] {str(exc)[:120]}")
                    continue
                break

            if not isinstance(swift_payload, dict):
                swift_payload = {}

            _merge_notes(notes, swift_payload)
            compute_lines = _run_computations(notes, swift_payload.get("compute"))
            for line in compute_lines:
                history_lines.append(f"Step {step_idx}: {line}")

            # Case B/C: On-demand PRO Decision Checkpoint (explicit request or first irreversible action)
            wants_pro = bool(swift_payload.get("request_pro_check"))
            needs_commit_check = bool(
                swift_payload.get("is_irreversible") and not pro_checked_before_commit
            )

            if (wants_pro or needs_commit_check) and decision_checkpoints < MAX_PRO_CHECKPOINTS:
                used_pro = True
                decision_checkpoints += 1
                proposed_actions = _extract_action_batch(swift_payload)
                reason = (
                    "FIRST IRREVERSIBLE ACTION PRE-COMMIT CHECK"
                    if needs_commit_check
                    else "ON-DEMAND PRO DECISION CHECKPOINT"
                )
                ckpt_context = (
                    f"{reason}\n"
                    f"Proposed actions from fast agent: {json.dumps(proposed_actions, ensure_ascii=False)}\n"
                    f"Fast agent observation: {swift_payload.get('observation', '')}\n\n"
                    + base_context
                    + f"\nUpdated working notes:\n{_format_notes(notes)}\n"
                    + f"\nDECISION CONTRACT:\n{json.dumps(contract.to_dict(), ensure_ascii=False)}\n"
                    + f"CASE DOSSIER:\n{json.dumps(dossier.to_dict(), ensure_ascii=False)}\n"
                )
                pro_window = _render_screen_window(
                    screen_window_paths,
                    latest_max_dim=PRO_IMAGE_MAX_DIM,
                    older_max_dim=PRO_IMAGE_MAX_DIM,
                )
                ckpt_messages = _build_vision_messages(
                    _PRO_CHECKPOINT_SYSTEM_PROMPT,
                    ckpt_context,
                    history_lines,
                    pro_window,
                )
                try:
                    pro_payload, _ = await gateway.complete_json(
                        ModelTier.PRO,
                        ckpt_messages,
                        stage="gui_pro_checkpoint",
                        reasoning_effort="low",
                        max_tokens=8192,
                        temperature=0.0,
                    )
                    if isinstance(pro_payload, dict) and pro_payload:
                        active_payload = pro_payload
                        if needs_commit_check:
                            pro_checked_before_commit = True
                        # If PRO returned no actions, do NOT execute unapproved batch from swift
                        if not _extract_action_batch(pro_payload) and not pro_payload.get("all_done"):
                            batch_approved = False
                    else:
                        active_payload = swift_payload
                        if needs_commit_check:
                            batch_approved = False
                except AssertionError:
                    raise
                except Exception as exc:
                    errors.append(f"PRO checkpoint error at step {step_idx}: {exc}")
                    active_payload = swift_payload
                    if needs_commit_check:
                        batch_approved = False
            else:
                active_payload = swift_payload

        if not isinstance(active_payload, dict):
            active_payload = {}

        if used_pro:
            _merge_notes(notes, active_payload)
            compute_lines = _run_computations(notes, active_payload.get("compute"))
            for line in compute_lines:
                history_lines.append(f"Step {step_idx} [PRO]: {line}")

            if isinstance(active_payload.get("decisions"), list):
                decisions_payload["decisions"] = active_payload["decisions"]
            if active_payload.get("next_plan"):
                notes["last_pro_check"] = str(active_payload["next_plan"])[:1200]
                decisions_payload["summary"] = notes["last_pro_check"]
                history_lines.append(
                    f"Step {step_idx} [PRO_PLAN]: {notes['last_pro_check'][:220]}"
                )
            elif active_payload.get("observation"):
                notes["last_pro_check"] = str(active_payload["observation"])[:600]

        # Stage agent_outputs from BOTH v-swift and v-pro turns!
        await _try_stage_payload_outputs(active_payload)

        _persist_state_files(notes_path, harvest_path, decisions_path, notes, decisions_payload)

        if not batch_approved:
            history_lines.append(
                f"Step {step_idx}: [PRO_CKPT] held irreversible batch pending plan execution"
            )
            continue

        if active_payload.get("all_done"):
            if active_payload.get("applied_mutation"):
                gui_applied = True
            all_done = True
            history_lines.append(f"Step {step_idx}: all_done=true")
            break

        raw_batch = _extract_action_batch(active_payload)
        if not raw_batch:
            history_lines.append(
                f"Step {step_idx}: {'[PRO] ' if used_pro else ''}no actions returned"
            )
            continue

        triggered_wait_recovery = False
        if consecutive_waits >= WAIT_TRIGGER_COUNT and _is_pure_wait_batch(driver, raw_batch):
            if wait_recovery_count < MAX_WAIT_RECOVERIES:
                wait_recovery_count += 1
                triggered_wait_recovery = True
                raw_batch = [{"type": "key", "key": "F5"}]
                history_lines.append(
                    f"Step {step_idx}: [WAIT_RECOVERY {wait_recovery_count}/{MAX_WAIT_RECOVERIES}] "
                    "forced F5 reload after repeated pure wait"
                )
            elif not auto_stuck_esc and escalation_count < MAX_STUCK_ESCALATIONS:
                consecutive_stuck = STUCK_TRIGGER_COUNT
                history_lines.append(
                    f"Step {step_idx}: [WAIT_CAP] repeated wait after {wait_recovery_count} reload "
                    "recoveries -> escalating to PRO stuck check"
                )
                continue
            else:
                errors.append(
                    f"Wait loop aborted at step {step_idx} after {consecutive_waits} consecutive "
                    f"waits and {wait_recovery_count} reload recoveries"
                )
                history_lines.append(
                    f"Step {step_idx}: [WAIT_CAP] aborted persistent wait loop"
                )
                break

        steps_taken += 1
        batch_results: list[str] = []
        norm_batch_executed: list[dict[str, Any]] = []
        had_non_wait = False
        had_action_error = False
        had_negative_scroll = False
        saw_done = False

        for raw_action in raw_batch:
            try:
                norm_action = driver.normalize_action(raw_action)
            except Exception as exc:
                errors.append(f"Invalid action at step {step_idx}: {exc}")
                batch_results.append(f"invalid_action({exc})")
                had_action_error = True
                break

            if norm_action["type"] == "done":
                saw_done = True
                batch_results.append("done")
                break

            try:
                act_res = await driver.act(norm_action)
            except Exception as exc:
                errors.append(f"Action raised at step {step_idx}: {exc}")
                batch_results.append(f"error({exc})")
                had_action_error = True
                break
            actions_executed += 1
            norm_batch_executed.append(norm_action)
            xy = _extract_xy(norm_action)
            if xy is not None:
                last_click_xy = xy
            if norm_action["type"] != "wait":
                had_non_wait = True
            if norm_action["type"] == "scroll" and int(norm_action.get("dy", 0)) < 0:
                had_negative_scroll = True

            batch_results.append(f"{json.dumps(norm_action, ensure_ascii=False)} -> {act_res}")
            if act_res.startswith("error("):
                errors.append(f"Action failed at step {step_idx}: {act_res}")
                had_action_error = True
                break

        if active_payload.get("applied_mutation") and not had_action_error:
            gui_applied = True

        if saw_done:
            all_done = True
            history_lines.append(
                f"Step {step_idx}: {'[PRO] ' if used_pro else ''}{'; '.join(batch_results)}"
            )
            break

        obs = str(active_payload.get("observation") or "")[:120]
        prefix = "[PRO_ESC] " if auto_stuck_esc else ("[PRO_CKPT] " if used_pro else "")
        if triggered_wait_recovery:
            prefix = f"{prefix}[WAIT_RECOVERY_F5] "

        if had_non_wait and not triggered_wait_recovery:
            consecutive_waits = 0

        if had_action_error:
            consecutive_action_errors += 1
        else:
            consecutive_action_errors = 0

        batch_sig = _canonical_batch_signature(norm_batch_executed)
        if had_non_wait and not triggered_wait_recovery and batch_sig:
            recent_action_sigs.append(batch_sig)
            if len(recent_action_sigs) > 8:
                recent_action_sigs = recent_action_sigs[-8:]

        # ALWAYS capture a fresh screenshot after EVERY turn (including wait-only turns)
        # so subsequent steps never re-send a stale frozen screenshot.
        after_path = steps_dir / f"step_{step_idx:02d}_after.png"
        try:
            await driver.screenshot(after_path)
            diff = pixel_diff_ratio(before_path, after_path)
            diff_vs_2_ago = (
                pixel_diff_ratio(recent_raw_paths[-2], after_path)
                if len(recent_raw_paths) >= 2 and recent_raw_paths[-2].exists()
                else 1.0
            )
            last_pixel_diff = diff
            last_raw_path = after_path
            loop_warning_msg = ""
            extra_hint = ""

            if diff >= STUCK_DIFF_THRESHOLD:
                consecutive_waits = 0
                consecutive_stuck = 0
            elif triggered_wait_recovery:
                consecutive_waits += 1
                if not auto_stuck_esc:
                    consecutive_stuck += 1
            elif had_non_wait:
                if auto_stuck_esc:
                    # Keep consecutive_stuck reset to 0 after gui_pro_stuck so it
                    # can never re-fire on alternating steps.
                    consecutive_stuck = 0
                else:
                    consecutive_stuck += 1
                if had_negative_scroll:
                    extra_hint = " (hint: negative dy scrolls UP; use POSITIVE dy e.g. +6 to scroll DOWN)"
            else:
                consecutive_waits += 1

            # Detect visual+action loops / ABAB oscillations / repeated action errors
            # that bypass the static 1-step pixel_diff_ratio < 0.002 check.
            if had_non_wait and not triggered_wait_recovery and not auto_stuck_esc:
                is_abab = (
                    len(recent_action_sigs) >= 4
                    and recent_action_sigs[-1] == recent_action_sigs[-3]
                    and recent_action_sigs[-2] == recent_action_sigs[-4]
                    and diff_vs_2_ago < LOOP_VISUAL_DIFF_THRESHOLD
                )
                is_same_repeat = (
                    len(recent_action_sigs) >= 2
                    and recent_action_sigs[-1] == recent_action_sigs[-2]
                    and (diff < LOOP_VISUAL_DIFF_THRESHOLD or diff_vs_2_ago < LOOP_VISUAL_DIFF_THRESHOLD)
                )
                if is_abab:
                    consecutive_stuck = max(consecutive_stuck, STUCK_TRIGGER_COUNT)
                    loop_warning_msg = (
                        f"ABAB oscillation detected (screen returned to 2-steps-ago state, "
                        f"diff_2={diff_vs_2_ago:.4f}) repeating {recent_action_sigs[-2][:120]} <-> "
                        f"{recent_action_sigs[-1][:120]}. STOP repeating these actions! "
                        "Use a DIFFERENT coordinate/option/control (for dropdowns click the option row "
                        "directly; for X11 inputs use `clear_field`)."
                    )
                    extra_hint += " [ABAB_LOOP]"
                elif is_same_repeat:
                    if diff >= STUCK_DIFF_THRESHOLD:
                        # Count repeated identical low-progress/toggling turns toward stuck trigger
                        consecutive_stuck = max(consecutive_stuck + 1, STUCK_TRIGGER_COUNT)
                    loop_warning_msg = (
                        f"Identical action repeated without lasting progress: {recent_action_sigs[-1][:160]} "
                        f"(diff={diff:.4f}, diff_2={diff_vs_2_ago:.4f}). "
                        "STOP repeating the same click/key! Choose a DIFFERENT target, `clear_field`, "
                        "`Escape`, or scroll direction."
                    )
                    extra_hint += " [REPEAT_LOOP]"
                elif consecutive_action_errors >= 2:
                    consecutive_stuck = max(consecutive_stuck, STUCK_TRIGGER_COUNT)
                    loop_warning_msg = (
                        f"Action returned error {consecutive_action_errors} turns in a row. "
                        "STOP repeating failing `key`/`scroll` calls; use `click`, `type`, `clear_field`, "
                        "or bounded `scroll` (|dy| <= 10)."
                    )
                    extra_hint += " [REPEATED_ERR]"

            wait_tag = "wait, " if not had_non_wait else ""
            history_lines.append(
                f"Step {step_idx}: {prefix}obs={obs!r} [{'; '.join(batch_results)}] "
                f"({wait_tag}diff={diff:.4f}, stuck={consecutive_stuck}, waits={consecutive_waits}){extra_hint}"
            )
        except Exception as exc:
            errors.append(f"Post-action screenshot failed at step {step_idx}: {exc}")
            if not had_non_wait or triggered_wait_recovery:
                consecutive_waits += 1
            history_lines.append(
                f"Step {step_idx}: {prefix}obs={obs!r} [{'; '.join(batch_results)}] "
                f"(after_capture_err, waits={consecutive_waits})"
            )
            last_raw_path = None

    # Output finalization gate: if required /app/output/... files were NOT yet staged
    # despite making GUI progress, run one fast text-only synthesis call so atomic_commit
    # never loses the report file.
    missing_after_loop = _missing_required_outputs()
    has_gathered_progress = bool(
        gui_applied
        or all_done
        or notes.get("completed_items")
        or notes.get("items")
        or decisions_payload.get("decisions")
    )
    if (
        missing_after_loop
        and not tried_output_synthesis
        and (steps_taken > 0 or all_done)
        and has_gathered_progress
        and gateway.seconds_remaining() >= 20.0
    ):
        tried_output_synthesis = True
        synth_user = (
            f"TASK INSTRUCTION:\n{instruction}\n\n"
            f"Missing required /app/output/ files: {missing_after_loop}\n"
            f"DecisionContract output_specs: {json.dumps(contract.output_specs, ensure_ascii=False)}\n"
            f"Working notes:\n{_format_notes(notes)}\n"
            f"Decisions:\n{json.dumps(decisions_payload.get('decisions') or [], ensure_ascii=False)}\n"
            f"Recent history:\n" + "\n".join(history_lines[-MAX_HISTORY_LINES:])
        )
        synth_messages = [
            {"role": "system", "content": _OUTPUT_FINALIZE_SYSTEM_PROMPT},
            {"role": "user", "content": synth_user},
        ]
        try:
            synth_payload, _ = await gateway.complete_json(
                ModelTier.SWIFT,
                synth_messages,
                stage="gui_output_finalize",
                thinking=False,
                max_tokens=2048,
                temperature=0.0,
                timeout_override=25.0,
            )
            if isinstance(synth_payload, dict):
                await _try_stage_payload_outputs(synth_payload)
        except Exception as exc:
            errors.append(f"Output finalization synthesis error: {exc}")

    _persist_state_files(notes_path, harvest_path, decisions_path, notes, decisions_payload)

    # Final confirmation screenshot for Stage 4 Critic
    confirm_ok = False
    try:
        await driver.screenshot(confirm_path)
        confirm_ok = confirm_path.exists()
    except Exception as exc:
        errors.append(f"Final confirmation screenshot failed: {exc}")
        if last_raw_path is not None and last_raw_path.exists():
            confirm_path.write_bytes(last_raw_path.read_bytes())
            confirm_ok = True

    if actions_executed > 0 and not gui_applied and (all_done or bool(notes.get("completed_items"))):
        gui_applied = True

    decisions_count = len(decisions_payload.get("decisions") or [])
    completed_items = list(notes.get("completed_items") or [])
    pro_checkpoints = escalation_count + decision_checkpoints
    success = bool(confirm_ok and (all_done or gui_applied or bool(staged_outputs)))
    summary = (
        f"GUI stage ({probe.surface.value}) finished: "
        f"steps={steps_taken}, actions={actions_executed}, "
        f"pro_checkpoints={pro_checkpoints}, escalations={escalation_count}, "
        f"decision_checkpoints={decision_checkpoints}, "
        f"computed={len(notes.get('computed') or [])}, "
        f"gui_applied={gui_applied}, all_done={all_done}, "
        f"completed={len(completed_items)}, staged_outputs={len(staged_outputs)}"
    )

    return ExecutionResult(
        success=success,
        candidate_output_dir=CANDIDATE_OUTPUT_DIR,
        staged_mutations_path=None,
        gui_applied=gui_applied,
        stdout_summary=summary,
        errors=errors,
        artifacts_notes={
            "gui_confirm_path": str(confirm_path) if confirm_ok else "",
            "gui_harvest_path": str(harvest_path),
            "gui_decisions_path": str(decisions_path),
            "gui_notes_path": str(notes_path),
            "steps_taken": steps_taken,
            "actions_executed": actions_executed,
            "escalations": escalation_count,
            "decision_checkpoints": decision_checkpoints,
            "pro_checkpoints": pro_checkpoints,
            "decisions_count": decisions_count,
            "completed_items": completed_items,
            "computed_count": len(notes.get("computed") or []),
            "surface": probe.surface.value,
            "staged_outputs": staged_outputs,
        },
    )
