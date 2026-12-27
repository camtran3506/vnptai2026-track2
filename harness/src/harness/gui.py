"""Coordinate-grid GUI controller for gui-desktop HTTP API and X11 DISPLAY=:99."""
from __future__ import annotations

import base64
import io
import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.environments.base import BaseEnvironment
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps, ImageStat

if TYPE_CHECKING:
    from .tools import ToolResult

GUI_SCREENSHOT_PATH = "/tmp/_harness_gui.png"
GUI_DESKTOP_BASE_URL = "http://gui.local:8000"
GUI_TOKEN_PATH = "/app/.gui_token"
MAX_PNG_BYTES = 300_000
DEFAULT_GUI_MAX_SIDE = 1024
MAX_ACTIONS_PER_CALL = 60
RECOMMENDED_MAX_BATCH_ACTIONS = 5
GUI_DESKTOP_MAX_SCROLL_DELTA = 10

VALID_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "clear_field",
        "drag",
        "type",
        "key",
        "scroll",
        "wait",
    }
)
ACTION_ALIASES: frozenset[str] = frozenset(
    {
        "left_click",
        "right_click",
        "middle_click",
        "dblclick",
        "doubleclick",
        "tripleclick",
        "clear",
        "clear_input",
        "clear_text",
    }
)
INTERACTIVE_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "clear_field",
        "drag",
        "type",
        "key",
        "scroll",
    }
)
_THUMB_SIZE: tuple[int, int] = (160, 100)
_SCREEN_CHANGED_DIFF_RATIO = 0.0015
_SCREEN_CHANGED_DIFF_PCT = 0.15


def _load_label_font(size: int = 12) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp Linux TrueType font if present, else fall back to Pillow default."""
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _make_thumb(img: Image.Image) -> Image.Image:
    """Create a fast downscaled RGB thumbnail for visual change detection."""
    return img.convert("RGB").resize(_THUMB_SIZE, Image.Resampling.BILINEAR)


def compute_pixel_diff_ratio(prev: Image.Image, curr: Image.Image) -> float:
    """Return mean normalized RGB pixel difference in [0.0, 1.0] between two images."""
    prev_rgb = prev.convert("RGB")
    curr_rgb = curr.convert("RGB")
    if prev_rgb.size != curr_rgb.size:
        prev_rgb = prev_rgb.resize(curr_rgb.size, Image.Resampling.BILINEAR)
    diff = ImageChops.difference(prev_rgb, curr_rgb)
    stat = ImageStat.Stat(diff)
    if not stat.mean:
        return 0.0
    mean_abs = sum(stat.mean) / float(len(stat.mean))
    return max(0.0, min(1.0, mean_abs / 255.0))


def _compute_diff_pct(prev: Image.Image, curr: Image.Image) -> float:
    """Return mean absolute RGB pixel difference percentage (0..100) between thumbnails."""
    return compute_pixel_diff_ratio(prev, curr) * 100.0


def draw_coordinate_grid(
    img: Image.Image,
    *,
    orig_size: tuple[int, int],
    crop_origin: tuple[int, int] = (0, 0),
    crop_size: tuple[int, int] | None = None,
    last_click_xy: tuple[int, int] | None = None,
) -> Image.Image:
    """Overlay semi-transparent grid lines, labels, and optional last-click crosshair.

    Args:
        img: Image to annotate (may be cropped and/or resized).
        orig_size: (width, height) of the original full image before cropping/resizing.
        crop_origin: (x1, y1) top-left coordinate of the crop in original pixels.
        crop_size: (crop_w, crop_h) size of the crop in original pixels; defaults to img.size.
        last_click_xy: Optional (x, y) in original screen pixel coordinates to mark with a
            high-visibility red crosshair + coordinate badge.
    """
    _orig_w, _orig_h = orig_size
    ox, oy = int(crop_origin[0]), int(crop_origin[1])
    cw, ch = (int(crop_size[0]), int(crop_size[1])) if crop_size is not None else img.size
    cw = max(1, cw)
    ch = max(1, ch)

    dw, dh = img.size
    if dw <= 1 or dh <= 1:
        return img.copy()

    sx = dw / float(cw)
    sy = dh / float(ch)
    step_x = 100 if cw >= 600 else 50
    step_y = 100 if ch >= 600 else 50
    minor_x = step_x // 2 if step_x >= 100 else 0
    minor_y = step_y // 2 if step_y >= 100 else 0

    in_mode = img.mode
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_label_font(11 if min(dw, dh) >= 400 else 10)

    minor_color = (0, 175, 220, 48)
    line_color = (255, 64, 64, 105)
    tick_color = (0, 0, 0, 195)
    text_color = (255, 255, 160, 255)

    def _draw_label(
        x: int,
        y: int,
        label: str,
        *,
        bg: tuple[int, int, int, int] = tick_color,
        fg: tuple[int, int, int, int] = text_color,
    ) -> None:
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 2, 1
        bx1 = max(0, min(x, dw - tw - pad_x * 2 - 1))
        by1 = max(0, min(y, dh - th - pad_y * 2 - 1))
        bx2 = bx1 + tw + pad_x * 2
        by2 = by1 + th + pad_y * 2
        draw.rectangle([bx1, by1, bx2, by2], fill=bg)
        draw.text((bx1 + pad_x - bbox[0], by1 + pad_y - bbox[1]), label, fill=fg, font=font)

    # Subtle minor 50px grid lines when major step is 100px
    if minor_x > 0:
        first_mx = ((ox + minor_x - 1) // minor_x) * minor_x
        gx = first_mx
        while gx <= ox + cw:
            if gx % step_x != 0:
                px = int(round((gx - ox) * sx))
                if 0 <= px < dw:
                    draw.line([(px, 0), (px, dh)], fill=minor_color, width=1)
            gx += minor_x

    if minor_y > 0:
        first_my = ((oy + minor_y - 1) // minor_y) * minor_y
        gy = first_my
        while gy <= oy + ch:
            if gy % step_y != 0:
                py = int(round((gy - oy) * sy))
                if 0 <= py < dh:
                    draw.line([(0, py), (dw, py)], fill=minor_color, width=1)
            gy += minor_y

    first_x = ((ox + step_x - 1) // step_x) * step_x
    gx = first_x
    while gx <= ox + cw:
        px = int(round((gx - ox) * sx))
        if 0 <= px < dw:
            draw.line([(px, 0), (px, dh)], fill=line_color, width=1)
            if px >= 34 or gx == 0:
                label_x = max(2, px + 2) if px < 34 else px - 10
                if px >= 34:
                    _draw_label(label_x, 2, str(gx))
        gx += step_x

    first_y = ((oy + step_y - 1) // step_y) * step_y
    gy = first_y
    while gy <= oy + ch:
        py = int(round((gy - oy) * sy))
        if 0 <= py < dh:
            draw.line([(0, py), (dw, py)], fill=line_color, width=1)
            label_y = 18 if py < 18 else py + 2
            _draw_label(2, label_y, str(gy))
        gy += step_y

    # Top-left origin label if cropped or starting at 0.
    _draw_label(2, 2, f"{ox},{oy}")

    # Optional bright red crosshair marking the previous click location.
    if last_click_xy is not None:
        cx, cy = int(round(last_click_xy[0])), int(round(last_click_xy[1]))
        if ox <= cx <= ox + cw and oy <= cy <= oy + ch:
            px = max(0, min(dw - 1, int(round((cx - ox) * sx))))
            py = max(0, min(dh - 1, int(round((cy - oy) * sy))))
            red = (255, 20, 20, 245)
            white = (255, 255, 255, 225)
            arm = 18
            rad = 12
            draw.line([(max(0, px - arm), py), (min(dw - 1, px + arm), py)], fill=white, width=4)
            draw.line([(px, max(0, py - arm)), (px, min(dh - 1, py + arm))], fill=white, width=4)
            draw.ellipse([(px - rad, py - rad), (px + rad, py + rad)], outline=white, width=4)
            draw.line([(max(0, px - arm), py), (min(dw - 1, px + arm), py)], fill=red, width=2)
            draw.line([(px, max(0, py - arm)), (px, min(dh - 1, py + arm))], fill=red, width=2)
            draw.ellipse([(px - rad, py - rad), (px + rad, py + rad)], outline=red, width=2)
            draw.ellipse([(px - 2, py - 2), (px + 2, py + 2)], fill=red)

            tag = f"({cx},{cy})"
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tx = px + 15 if px + 15 + tw + 6 < dw else max(2, px - tw - 19)
            ty = py + 12 if py + 12 + th + 5 < dh else max(2, py - th - 16)
            _draw_label(tx, ty, tag, bg=(185, 20, 20, 235), fg=(255, 255, 255, 255))

    composited = Image.alpha_composite(base, overlay)
    if in_mode in ("RGBA", "LA"):
        return composited
    return composited.convert("RGB")


def _encode_pil_image(img: Image.Image) -> tuple[str, str, int]:
    """Encode a PIL image to PNG (falling back to JPEG if > MAX_PNG_BYTES)."""
    buf = io.BytesIO()
    if img.mode in ("RGBA", "LA", "P"):
        img_png = img
    else:
        img_png = img.convert("RGB")
    img_png.save(buf, format="PNG", optimize=True)
    raw = buf.getvalue()
    mime = "image/png"

    if len(raw) > MAX_PNG_BYTES:
        buf = io.BytesIO()
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb = bg
        elif img.mode != "RGB":
            rgb = img.convert("RGB")
        else:
            rgb = img
        rgb.save(buf, format="JPEG", quality=85, optimize=True)
        raw = buf.getvalue()
        mime = "image/jpeg"

    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}", mime, len(raw)


_DESKTOP_KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "ret": "enter",
    "kp_enter": "enter",
    "escape": "esc",
    "control": "ctrl",
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "alt_l": "alt",
    "alt_r": "alt",
    "shift_l": "shift",
    "shift_r": "shift",
    "cmd": "super",
    "command": "super",
    "win": "super",
    "meta": "super",
    "del": "delete",
    "bksp": "backspace",
    "bs": "backspace",
    "spacebar": "space",
    "page_up": "pageup",
    "pgup": "pageup",
    "prior": "pageup",
    "page_down": "pagedown",
    "pgdn": "pagedown",
    "next": "pagedown",
    "arrowup": "up",
    "arrow_up": "up",
    "arrowdown": "down",
    "arrow_down": "down",
    "arrowleft": "left",
    "arrow_left": "left",
    "arrowright": "right",
    "arrow_right": "right",
    "slash": "/",
    "backslash": "\\",
    "minus": "-",
    "equal": "=",
    "plus": "+",
    "period": ".",
    "comma": ",",
    "semicolon": ";",
    "colon": ":",
    "ins": "insert",
}
_DESKTOP_MODIFIERS: frozenset[str] = frozenset({"ctrl", "alt", "shift", "super"})


def _clamp_int(val: Any, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ValueError(f"Coordinate must be a number, got {type(val).__name__}: {val!r}")
    return max(lo, min(int(round(float(val))), hi))


def _clamp_scroll_delta(raw_val: Any) -> int:
    """Scale pixel-like scroll deltas (>=50) to tick units and clamp strictly to [-10, 10]."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float, str)):
        raise ValueError(f"Scroll delta must be a number, got {type(raw_val).__name__}: {raw_val!r}")
    val = float(raw_val)
    if val == 0:
        return 0
    if abs(val) >= 50:
        scaled = int(round(val / 100.0))
        if scaled == 0:
            scaled = 1 if val > 0 else -1
    else:
        scaled = int(round(val))
        if scaled == 0:
            scaled = 1 if val > 0 else -1
    return max(-GUI_DESKTOP_MAX_SCROLL_DELTA, min(scaled, GUI_DESKTOP_MAX_SCROLL_DELTA))


def _unpack_xy_pairs(action: dict[str, Any]) -> dict[str, Any]:
    """Coerce shorthand '[px, py]' or '{x, y}' coordinate aliases into scalar pairs."""
    out = dict(action)
    if out.get("x") is None and out.get("y") is None:
        for alias in ("coordinate", "coordinates", "point", "coords", "pos"):
            val = out.get(alias)
            if isinstance(val, (list, tuple)) and len(val) == 2:
                out["x"], out["y"] = val[0], val[1]
                break
            if isinstance(val, dict) and val.get("x") is not None and val.get("y") is not None:
                out["x"], out["y"] = val["x"], val["y"]
                break
    for x_key, y_key in (("x", "y"), ("to_x", "to_y"), ("x1", "y1"), ("x2", "y2")):
        val = out.get(x_key)
        if (
            isinstance(val, (list, tuple))
            and len(val) == 2
            and out.get(y_key) is None
        ):
            out[x_key], out[y_key] = val[0], val[1]
    return out


def _parse_key_tokens(action: dict[str, Any]) -> list[str]:
    """Parse raw key/keys/combo fields into normalized lowercase desktop key tokens."""
    raw_keys = action.get("keys")
    if isinstance(raw_keys, list):
        parts = [str(k).strip() for k in raw_keys if str(k).strip()]
    else:
        raw_str = ""
        if isinstance(raw_keys, str) and raw_keys.strip():
            raw_str = raw_keys.strip()
        elif action.get("key") is not None and str(action.get("key")).strip():
            raw_str = str(action.get("key")).strip()
        elif action.get("combo") is not None and str(action.get("combo")).strip():
            raw_str = str(action.get("combo")).strip()
        # Strip accidental prefixes such as "key end" or "press Return" seen in LLM outputs.
        low_raw = raw_str.lower()
        for prefix in ("key ", "press ", "hotkey "):
            if low_raw.startswith(prefix) and len(raw_str) > len(prefix):
                raw_str = raw_str[len(prefix) :].strip()
                break
        if "+" in raw_str:
            parts = [p.strip() for p in raw_str.split("+") if p.strip()]
        elif " " in raw_str:
            parts = [p.strip() for p in raw_str.split() if p.strip()]
        elif raw_str:
            parts = [raw_str]
        else:
            parts = []

    if not parts:
        raise ValueError("key action requires non-empty 'key' or 'keys'")

    norm = [_DESKTOP_KEY_ALIASES.get(p.lower(), p.lower()) for p in parts]
    # Drop stray leading verbalizer tokens like ["key", "end"].
    while len(norm) > 1 and norm[0] in ("key", "press", "hotkey"):
        norm.pop(0)
    return norm


def _normalize_action_list(
    action: dict[str, Any],
    orig_size: tuple[int, int] = (1280, 720),
) -> list[dict[str, Any]]:
    """Normalize a tool action dict into 0, 1, or more canonical action dicts.

    Returns:
      - [] for 'screenshot' entries (caller strips them).
      - Canonical list of normalized actions for click/double_click/triple_click/
        clear_field/drag/type/key/scroll/wait and their aliases.
    Infers type='key' when 'type' is omitted and 'key'/'keys'/'combo' is present.
    Clamps coordinates dynamically to orig_size = (orig_w, orig_h) and scroll dy/dx to [-10, 10].
    """
    orig_w, orig_h = max(1, int(orig_size[0])), max(1, int(orig_size[1]))
    max_x, max_y = orig_w - 1, orig_h - 1

    raw_type = action.get("type") if action.get("type") is not None else action.get("action")
    atype = str(raw_type).strip().lower() if raw_type is not None else ""
    if not atype and ("key" in action or "keys" in action or "combo" in action):
        atype = "key"
    if atype == "screenshot":
        return []

    if atype in ("dblclick", "doubleclick"):
        atype = "double_click"
    elif atype == "tripleclick":
        atype = "triple_click"
    elif atype in ("clear", "clear_input", "clear_text"):
        atype = "clear_field"

    if atype == "triple_click":
        payload_tc: dict[str, Any] = {
            "type": "triple_click",
            "x": _clamp_int(action["x"], 0, max_x),
            "y": _clamp_int(action["y"], 0, max_y),
        }
        if "button" in action and action["button"] is not None:
            btn = str(action["button"]).strip().lower()
            if btn not in ("left", "middle", "right"):
                raise ValueError(f"Unsupported mouse button: {btn!r}")
            payload_tc["button"] = btn
        return [payload_tc]

    if atype == "clear_field":
        payload_cf: dict[str, Any] = {"type": "clear_field"}
        has_x = action.get("x") is not None
        has_y = action.get("y") is not None
        if has_x != has_y:
            raise ValueError("clear_field requires both 'x' and 'y' when specifying coordinates")
        if has_x and has_y:
            payload_cf["x"] = _clamp_int(action["x"], 0, max_x)
            payload_cf["y"] = _clamp_int(action["y"], 0, max_y)
        if action.get("text") is not None:
            text_val = str(action.get("text", "")).replace("\x00", "")
            if len(text_val) > 2000:
                raise ValueError(f"clear_field text exceeds 2000 chars (got {len(text_val)})")
            if text_val:
                payload_cf["text"] = text_val
        return [payload_cf]

    if atype in ("left_click", "right_click", "middle_click"):
        btn_alias = atype.split("_", 1)[0]
        return [
            {
                "type": "click",
                "x": _clamp_int(action["x"], 0, max_x),
                "y": _clamp_int(action["y"], 0, max_y),
                "button": btn_alias,
            }
        ]

    if atype == "click":
        payload: dict[str, Any] = {
            "type": "click",
            "x": _clamp_int(action["x"], 0, max_x),
            "y": _clamp_int(action["y"], 0, max_y),
        }
        if "button" in action and action["button"] is not None:
            btn = str(action["button"]).strip().lower()
            if btn not in ("left", "middle", "right"):
                raise ValueError(f"Unsupported mouse button: {btn!r}")
            payload["button"] = btn
        return [payload]

    if atype == "double_click":
        payload_dc: dict[str, Any] = {
            "type": "double_click",
            "x": _clamp_int(action["x"], 0, max_x),
            "y": _clamp_int(action["y"], 0, max_y),
        }
        if "button" in action and action["button"] is not None:
            btn = str(action["button"]).strip().lower()
            if btn not in ("left", "middle", "right"):
                raise ValueError(f"Unsupported mouse button: {btn!r}")
            payload_dc["button"] = btn
        return [payload_dc]

    if atype == "drag":
        x1 = action["x1"] if "x1" in action else action["x"]
        y1 = action["y1"] if "y1" in action else action["y"]
        x2 = action["x2"] if "x2" in action else action["to_x"]
        y2 = action["y2"] if "y2" in action else action["to_y"]
        payload = {
            "type": "drag",
            "x": _clamp_int(x1, 0, max_x),
            "y": _clamp_int(y1, 0, max_y),
            "to_x": _clamp_int(x2, 0, max_x),
            "to_y": _clamp_int(y2, 0, max_y),
        }
        if "button" in action and action["button"] is not None:
            btn = str(action["button"]).strip().lower()
            if btn not in ("left", "middle", "right"):
                raise ValueError(f"Unsupported mouse button: {btn!r}")
            payload["button"] = btn
        return [payload]

    if atype == "type":
        text = str(action.get("text", "")).replace("\x00", "")
        if not text:
            raise ValueError("type action requires non-empty 'text'")
        if len(text) > 2000:
            raise ValueError(f"type action text exceeds 2000 chars (got {len(text)})")
        return [{"type": "type", "text": text}]

    if atype == "key":
        norm = _parse_key_tokens(action)
        mods: list[str] = []
        non_mods: list[str] = []
        for k in norm:
            if k in _DESKTOP_MODIFIERS:
                if k not in mods:
                    mods.append(k)
            else:
                non_mods.append(k)
        if not non_mods:
            return [{"type": "key", "keys": mods}]
        if len(non_mods) > 1 and not mods and len(non_mods) <= 4:
            return [{"type": "key", "keys": [k]} for k in non_mods]
        return [{"type": "key", "keys": mods + [non_mods[-1]]}]

    if atype == "scroll":
        dx = 0
        dy = 0
        has_explicit_dy = "dy" in action and action["dy"] is not None
        has_explicit_delta_y = "delta_y" in action and action["delta_y"] is not None
        has_explicit_dx = "dx" in action and action["dx"] is not None
        has_explicit_delta_x = "delta_x" in action and action["delta_x"] is not None

        if has_explicit_dy:
            dy = _clamp_scroll_delta(action["dy"])
        elif has_explicit_delta_y:
            dy = _clamp_scroll_delta(action["delta_y"])

        if has_explicit_dx:
            dx = _clamp_scroll_delta(action["dx"])
        elif has_explicit_delta_x:
            dx = _clamp_scroll_delta(action["delta_x"])

        if not (has_explicit_dy or has_explicit_delta_y or has_explicit_dx or has_explicit_delta_x):
            direction = str(action.get("direction", "down")).strip().lower()
            amount = max(1, min(abs(int(round(float(action.get("amount", 3))))), GUI_DESKTOP_MAX_SCROLL_DELTA))
            if direction == "up":
                dy = -amount
            elif direction == "left":
                dx = -amount
            elif direction == "right":
                dx = amount
            else:
                dy = amount

        if dy == 0 and dx == 0:
            dy = 3

        scroll_payload: dict[str, Any] = {
            "type": "scroll",
            "x": _clamp_int(action.get("x", orig_w // 2), 0, max_x),
            "y": _clamp_int(action.get("y", orig_h // 2), 0, max_y),
        }
        if dx != 0:
            scroll_payload["dx"] = dx
        if dy != 0 or dx == 0:
            scroll_payload["dy"] = dy
        return [scroll_payload]

    if atype == "wait":
        if "seconds" in action and action["seconds"] is not None:
            sec = float(action["seconds"])
        else:
            sec = float(action.get("ms", 500)) / 1000.0
        sec = max(0.05, min(sec, 10.0))
        return [{"type": "wait", "seconds": round(sec, 3)}]

    raise ValueError(f"Unsupported GUI action type: {atype!r}")


def _normalize_action(
    action: dict[str, Any],
    orig_size: tuple[int, int] = (1280, 720),
) -> dict[str, Any] | None:
    """Single-action convenience wrapper over _normalize_action_list."""
    items = _normalize_action_list(action, orig_size=orig_size)
    return items[0] if items else None


def _normalize_desktop_action(
    action: dict[str, Any],
    orig_size: tuple[int, int] = (1280, 720),
) -> dict[str, Any] | None:
    """Normalize a tool action dict into the track2-gui-desktop /v1/action schema."""
    return _normalize_action(action, orig_size=orig_size)


def _extract_last_pointer_xy(actions: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Return the last click/drag/clear_field coordinate in a normalized action batch."""
    last_xy: tuple[int, int] | None = None
    for act in actions:
        atype = act.get("type")
        if atype in ("click", "double_click", "triple_click"):
            if "x" in act and "y" in act:
                last_xy = (int(act["x"]), int(act["y"]))
        elif atype == "clear_field":
            if "x" in act and "y" in act:
                last_xy = (int(act["x"]), int(act["y"]))
        elif atype == "drag":
            if "to_x" in act and "to_y" in act:
                last_xy = (int(act["to_x"]), int(act["to_y"]))
    return last_xy


_DESKTOP_ACTION_RUNNER = r"""
import base64, json, os, sys, time, urllib.error, urllib.request

token = open('/app/.gui_token', 'r', encoding='utf-8').read().strip()
payload = json.loads(base64.b64decode(os.environ['ACTIONS_B64']).decode('utf-8'))
actions = payload['actions']
wait_after_ms = payload['wait_after_ms']
preferred_key_mode = payload.get('preferred_key_mode')
url = 'http://gui.local:8000/v1/action'
headers = {
    'Authorization': f'Bearer {token}',
    'Content-Type': 'application/json',
}

X11_KEYSYM = {
    'enter': 'Return',
    'esc': 'Escape',
    'tab': 'Tab',
    'backspace': 'BackSpace',
    'delete': 'Delete',
    'space': 'space',
    'up': 'Up',
    'down': 'Down',
    'left': 'Left',
    'right': 'Right',
    'home': 'Home',
    'end': 'End',
    'pageup': 'Page_Up',
    'pagedown': 'Page_Down',
    'insert': 'Insert',
}
for _i in range(1, 13):
    X11_KEYSYM[f'f{_i}'] = f'F{_i}'

active_key_mode = preferred_key_mode

def post_action(body):
    data = json.dumps(body, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return True, getattr(resp, 'status', 200), False, ''
    except urllib.error.HTTPError as exc:
        err_body = ''
        try:
            err_body = exc.read().decode('utf-8', errors='replace')[:220]
        except Exception:
            pass
        is_4xx = exc.code in (400, 422)
        return False, exc.code, is_4xx, f'ERR {exc.code}: {err_body}'
    except Exception as exc:
        return False, 0, False, f'ERR {type(exc).__name__}: {exc}'

def send_key(keys_list):
    global active_key_mode
    lower_keys = [str(k).strip().lower() for k in keys_list if str(k).strip()]
    if not lower_keys:
        return False, 'ERR invalid empty keys'
    x11_keys = [X11_KEYSYM.get(k, k) for k in lower_keys]
    candidates = [
        ('keys_list', {'type': 'key', 'keys': lower_keys}),
        ('key_str_lower', {'type': 'key', 'key': '+'.join(lower_keys)}),
        ('key_str_x11', {'type': 'key', 'key': '+'.join(x11_keys)}),
        ('keys_list_x11', {'type': 'key', 'keys': x11_keys}),
        ('keys_str', {'type': 'key', 'keys': '+'.join(lower_keys)}),
        ('combo', {'type': 'key', 'combo': '+'.join(lower_keys)}),
    ]
    if active_key_mode:
        candidates.sort(key=lambda pair: 0 if pair[0] == active_key_mode else 1)

    last_err = ''
    for mode, body in candidates:
        ok, status, is_4xx, err = post_action(body)
        if ok:
            active_key_mode = mode
            return True, str(status)
        last_err = err
        if not is_4xx:
            return False, last_err
    return False, last_err

def clamp10(v):
    return max(-10, min(10, int(round(float(v)))))

results = []
failed = False
for idx, act in enumerate(actions):
    if idx > 0 and act.get('type') != 'wait':
        time.sleep(0.05)
    atype = act.get('type')
    if atype == 'wait':
        sec = max(0.05, min(float(act.get('seconds', 0.5)), 10.0))
        time.sleep(sec)
        results.append(f'#{idx}:wait({sec}s)')
        continue

    if atype == 'key':
        keys_list = act.get('keys') or []
        if isinstance(keys_list, str):
            keys_list = [p.strip() for p in keys_list.split('+') if p.strip()]
        ok, info = send_key(keys_list)
        results.append(f'#{idx}:key->' + info)
        if not ok:
            failed = True
            break
        continue

    if atype == 'triple_click':
        btn = act.get('button', 'left')
        dc_body = {'type': 'double_click', 'x': act['x'], 'y': act['y']}
        c_body = {'type': 'click', 'x': act['x'], 'y': act['y']}
        if btn != 'left':
            c_body['button'] = btn
        ok1, st1, _, err1 = post_action(dc_body)
        time.sleep(0.04)
        ok2, st2, _, err2 = post_action(c_body)
        if not ok1 and not ok2:
            results.append(f'#{idx}:triple_click->{err2 or err1}')
            failed = True
            break
        ok3, info3 = send_key(['ctrl', 'a'])
        results.append(f'#{idx}:triple_click->{st2 if ok2 else st1}' + ('' if ok3 else f' (ctrl+a:{info3})'))
        continue

    if atype == 'clear_field':
        if 'x' in act and 'y' in act:
            ok1, _, _, err1 = post_action({'type': 'double_click', 'x': act['x'], 'y': act['y']})
            time.sleep(0.04)
            ok2, _, _, err2 = post_action({'type': 'click', 'x': act['x'], 'y': act['y']})
            if not ok1 and not ok2:
                results.append(f'#{idx}:clear_field->{err2 or err1}')
                failed = True
                break
            time.sleep(0.04)
        send_key(['ctrl', 'a'])
        send_key(['backspace'])
        send_key(['home'])
        send_key(['shift', 'end'])
        send_key(['backspace'])
        txt = act.get('text')
        if txt:
            time.sleep(0.04)
            ok_t, st_t, _, err_t = post_action({'type': 'type', 'text': txt})
            if not ok_t:
                results.append(f'#{idx}:clear_field+type->{err_t}')
                failed = True
                break
            results.append(f'#{idx}:clear_field+type->{st_t}')
        else:
            results.append(f'#{idx}:clear_field->200')
        continue

    if atype == 'scroll':
        body = {'type': 'scroll', 'x': act['x'], 'y': act['y']}
        dy = clamp10(act['dy']) if 'dy' in act and act['dy'] is not None else 0
        dx = clamp10(act['dx']) if 'dx' in act and act['dx'] is not None else 0
        if dy == 0 and dx == 0:
            dy = 3
        if dx != 0:
            body['dx'] = dx
        if dy != 0 or dx == 0:
            body['dy'] = dy
        if abs(dy) >= abs(dx):
            dir_tag = f'dy={dy:+d} ' + ('DOWN' if dy > 0 else 'UP')
        else:
            dir_tag = f'dx={dx:+d} ' + ('RIGHT' if dx > 0 else 'LEFT')

        ok, status, is_4xx, err = post_action(body)
        if ok:
            results.append(f'#{idx}:scroll({dir_tag})->{status}')
            continue
        if is_4xx:
            # Fallback 1: direction/amount schema
            if abs(dy) >= abs(dx):
                direction = 'down' if dy >= 0 else 'up'
                amount = max(1, min(10, abs(dy) or 3))
                key_fb = ['pagedown' if dy >= 0 else 'pageup']
            else:
                direction = 'right' if dx > 0 else 'left'
                amount = max(1, min(10, abs(dx) or 3))
                key_fb = ['right' if dx > 0 else 'left']
            ok_d, st_d, is_4xx_d, err_d = post_action({
                'type': 'scroll',
                'x': act['x'],
                'y': act['y'],
                'direction': direction,
                'amount': amount,
            })
            if ok_d:
                results.append(f'#{idx}:scroll({dir_tag},dir_fb)->{st_d}')
                continue
            # Fallback 2: PageDown/PageUp key
            ok_k, info_k = send_key(key_fb)
            if ok_k:
                results.append(f'#{idx}:scroll({dir_tag},key_fb)->{info_k}')
                continue
            err = err_d or err
        results.append(f'#{idx}:scroll({dir_tag})->{err}')
        failed = True
        break

    ok, status, _, err = post_action(act)
    if ok:
        results.append(f'#{idx}:{atype}->{status}')
    else:
        results.append(f'#{idx}:{atype}->{err}')
        failed = True
        break

time.sleep(wait_after_ms / 1000.0)
print(json.dumps({'ok': not failed, 'results': results, 'key_mode': active_key_mode}))
if failed:
    sys.exit(1)
"""

_X11_ACTION_RUNNER = r"""
import base64, json, os, shutil, subprocess, sys, time

env = dict(os.environ)
env['DISPLAY'] = ':99'
payload = json.loads(base64.b64decode(os.environ['ACTIONS_B64']).decode('utf-8'))
actions = payload['actions']
wait_after_ms = payload['wait_after_ms']

KEY_MAP = {
    'enter': 'Return',
    'return': 'Return',
    'esc': 'Escape',
    'escape': 'Escape',
    'tab': 'Tab',
    'backspace': 'BackSpace',
    'delete': 'Delete',
    'del': 'Delete',
    'space': 'space',
    'up': 'Up',
    'down': 'Down',
    'left': 'Left',
    'right': 'Right',
    'home': 'Home',
    'end': 'End',
    'pageup': 'Page_Up',
    'page_up': 'Page_Up',
    'pagedown': 'Page_Down',
    'page_down': 'Page_Down',
    'insert': 'Insert',
    'ctrl': 'ctrl',
    'control': 'ctrl',
    'alt': 'alt',
    'shift': 'shift',
    'super': 'super',
    'meta': 'super',
    '/': 'slash',
    '\\': 'backslash',
    '-': 'minus',
    '=': 'equal',
    '+': 'plus',
    '.': 'period',
    ',': 'comma',
    ';': 'semicolon',
    ':': 'colon',
}
for _i in range(1, 13):
    KEY_MAP[f'f{_i}'] = f'F{_i}'

def norm_key(act):
    raw_keys = act.get('keys')
    if isinstance(raw_keys, list):
        parts = [str(p).strip() for p in raw_keys if str(p).strip()]
    else:
        k = str(act.get('key', '') or raw_keys or '')
        parts = [p.strip() for p in k.split('+') if p.strip()]
    out = []
    for p in parts:
        out.append(KEY_MAP.get(p.lower(), p))
    return '+'.join(out)

def run(cmd, input_bytes=None, timeout=15):
    return subprocess.run(cmd, env=env, input=input_bytes, capture_output=True, timeout=timeout)

warnings = []

def type_text(text):
    is_ascii = all(ord(c) < 128 for c in text)
    if not is_ascii:
        data = text.encode('utf-8')
        has_xsel = bool(shutil.which('xsel'))
        has_xclip = bool(shutil.which('xclip'))
        copied = False
        if has_xsel:
            try:
                p = subprocess.run(
                    ['xsel', '-b', '-i'],
                    env=env,
                    input=data,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    timeout=5,
                )
                if p.returncode == 0:
                    copied = True
            except Exception:
                copied = False
        if not copied and has_xclip:
            try:
                proc = subprocess.Popen(
                    ['xclip', '-selection', 'clipboard', '-loops', '1'],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
                if proc.stdin is not None:
                    proc.stdin.write(data)
                    proc.stdin.close()
                time.sleep(0.08)
                copied = proc.poll() in (None, 0)
            except Exception:
                copied = False
        if copied:
            time.sleep(0.08)
            return run(['xdotool', 'key', '--clearmodifiers', 'ctrl+v'])
        if not has_xsel and not has_xclip:
            warnings.append('WARNING: neither xsel nor xclip installed; non-ASCII typing via xdotool may drop diacritics.')
        else:
            warnings.append('WARNING: clipboard copy via xsel/xclip failed; falling back to xdotool type (may drop diacritics).')
    return run(['xdotool', 'type', '--clearmodifiers', '--delay', '12', '--', text])

results = []
failed = False
for idx, act in enumerate(actions):
    if idx > 0 and act.get('type') != 'wait':
        time.sleep(0.04)
    atype = str(act.get('type', '')).lower()
    try:
        if atype == 'click':
            btn_name = str(act.get('button', 'left')).lower()
            btn = '3' if btn_name == 'right' else ('2' if btn_name == 'middle' else '1')
            x, y = str(int(round(act['x']))), str(int(round(act['y'])))
            r = run(['xdotool', 'mousemove', x, y])
            if r.returncode == 0:
                time.sleep(0.03)
                r = run(['xdotool', 'click', btn])
        elif atype == 'double_click':
            btn_name = str(act.get('button', 'left')).lower()
            btn = '3' if btn_name == 'right' else ('2' if btn_name == 'middle' else '1')
            x, y = str(int(round(act['x']))), str(int(round(act['y'])))
            r = run(['xdotool', 'mousemove', x, y])
            if r.returncode == 0:
                time.sleep(0.03)
                r = run(['xdotool', 'click', '--repeat', '2', '--delay', '80', btn])
        elif atype == 'triple_click':
            btn_name = str(act.get('button', 'left')).lower()
            btn = '3' if btn_name == 'right' else ('2' if btn_name == 'middle' else '1')
            x, y = str(int(round(act['x']))), str(int(round(act['y'])))
            r = run(['xdotool', 'mousemove', x, y])
            if r.returncode == 0:
                time.sleep(0.03)
                r = run(['xdotool', 'click', '--repeat', '3', '--delay', '60', btn])
        elif atype == 'clear_field':
            # Atomic Tkinter/GTK/Qt/browser-safe clear (fixes Linux Tkinter ctrl+a bug).
            r = None
            if 'x' in act and 'y' in act:
                x, y = str(int(round(act['x']))), str(int(round(act['y'])))
                r = run(['xdotool', 'mousemove', x, y])
                if r.returncode == 0:
                    time.sleep(0.03)
                    r = run(['xdotool', 'click', '--repeat', '3', '--delay', '60', '1'])
                    time.sleep(0.03)
            if r is None or r.returncode == 0:
                r = run([
                    'xdotool',
                    'key', '--clearmodifiers', 'BackSpace',
                    'key', '--clearmodifiers', 'Home',
                    'key', '--clearmodifiers', 'shift+End',
                    'key', '--clearmodifiers', 'BackSpace',
                    'key', '--clearmodifiers', 'ctrl+slash',
                    'key', '--clearmodifiers', 'BackSpace',
                ])
            if r.returncode == 0 and act.get('text'):
                time.sleep(0.03)
                r = type_text(str(act['text']))
                if r.returncode == 0:
                    results.append(f'#{idx}:clear_field+type->ok')
                    continue
        elif atype == 'drag':
            x1 = str(int(round(act['x1'] if 'x1' in act else act['x'])))
            y1 = str(int(round(act['y1'] if 'y1' in act else act['y'])))
            x2 = str(int(round(act['x2'] if 'x2' in act else act['to_x'])))
            y2 = str(int(round(act['y2'] if 'y2' in act else act['to_y'])))
            r = run(['xdotool', 'mousemove', x1, y1])
            if r.returncode == 0:
                time.sleep(0.03)
                r = run(['xdotool', 'mousedown', '1', 'mousemove', x2, y2, 'mouseup', '1'])
        elif atype == 'type':
            r = type_text(str(act.get('text', '')))
        elif atype == 'key':
            r = run(['xdotool', 'key', '--clearmodifiers', norm_key(act)])
        elif atype == 'scroll':
            x, y = str(int(round(act.get('x', 0)))), str(int(round(act.get('y', 0))))
            dy = int(round(float(act['dy']))) if 'dy' in act and act['dy'] is not None else 0
            dx = int(round(float(act['dx']))) if 'dx' in act and act['dx'] is not None else 0
            if dy == 0 and dx == 0:
                dy = 3
            if abs(dy) >= abs(dx):
                btn = '5' if dy > 0 else '4'
                ticks = max(1, min(abs(dy), 10))
                dir_tag = f'dy={dy:+d} ' + ('DOWN' if dy > 0 else 'UP')
            else:
                btn = '7' if dx > 0 else '6'
                ticks = max(1, min(abs(dx), 10))
                dir_tag = f'dx={dx:+d} ' + ('RIGHT' if dx > 0 else 'LEFT')
            r = run(['xdotool', 'mousemove', x, y])
            if r.returncode == 0:
                time.sleep(0.03)
                r = run(['xdotool', 'click', '--repeat', str(ticks), '--delay', '40', btn])
            if r.returncode == 0:
                results.append(f'#{idx}:scroll({dir_tag})->ok')
                continue
        elif atype == 'wait':
            if 'seconds' in act and act['seconds'] is not None:
                sec = max(0.05, min(float(act['seconds']), 10.0))
            else:
                sec = max(0.05, min(float(act.get('ms', 500)) / 1000.0, 10.0))
            time.sleep(sec)
            results.append(f'#{idx}:wait({sec}s)')
            continue
        else:
            results.append(f'#{idx}:{atype}->ERR unsupported')
            failed = True
            break

        if r.returncode != 0:
            err_txt = (r.stderr or r.stdout or b'').decode('utf-8', errors='replace')[:200]
            results.append(f'#{idx}:{atype}->ERR rc={r.returncode}: {err_txt}')
            failed = True
            break
        results.append(f'#{idx}:{atype}->ok')
    except Exception as exc:
        results.append(f'#{idx}:{atype}->ERR {type(exc).__name__}: {exc}')
        failed = True
        break

time.sleep(wait_after_ms / 1000.0)
print(json.dumps({'ok': not failed, 'results': results, 'warnings': warnings}))
if failed:
    sys.exit(1)
"""


def _build_desktop_capture_cmd() -> str:
    return (
        "python3 - <<'PY'\n"
        "import urllib.request\n"
        f"token = open({GUI_TOKEN_PATH!r}, 'r', encoding='utf-8').read().strip()\n"
        f"req = urllib.request.Request('{GUI_DESKTOP_BASE_URL}/v1/screenshot', "
        "headers={'Authorization': f'Bearer {token}'})\n"
        "with urllib.request.urlopen(req, timeout=15) as resp:\n"
        "    data = resp.read()\n"
        f"with open({GUI_SCREENSHOT_PATH!r}, 'wb') as f:\n"
        "    f.write(data)\n"
        "print(len(data))\n"
        "PY"
    )


def _build_x11_capture_cmd() -> str:
    out = shlex.quote(GUI_SCREENSHOT_PATH)
    return (
        "if ! [ -e /tmp/.X11-unix/X99 ] && ! pgrep -f '[X]vfb' >/dev/null 2>&1; then "
        "  nohup Xvfb :99 -screen 0 1280x800x24 -nolisten tcp </dev/null >/tmp/_xvfb.log 2>&1 & "
        "  sleep 2; "
        "fi; "
        f"if command -v import >/dev/null 2>&1; then DISPLAY=:99 import -window root {out}; "
        f"elif command -v scrot >/dev/null 2>&1; then DISPLAY=:99 scrot -o {out}; "
        "else echo 'Neither import nor scrot available' >&2; exit 1; fi; "
        "echo '---WININFO---'; "
        "DISPLAY=:99 xdotool getactivewindow getwindowname getwindowgeometry --shell 2>/dev/null || true"
    )


def _parse_active_window_info(stdout: str) -> str:
    """Parse concise active window summary from _build_x11_capture_cmd stdout."""
    marker = "---WININFO---"
    if not stdout or marker not in stdout:
        return ""
    tail = stdout.split(marker, 1)[1].strip()
    if not tail:
        return ""
    title = ""
    kv: dict[str, str] = {}
    for line in tail.splitlines():
        line = line.strip()
        if not line:
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            k_up = k.strip().upper()
            if k_up in ("WINDOW", "X", "Y", "WIDTH", "HEIGHT"):
                kv[k_up] = v.strip()
        elif not title:
            title = line
    title = title.replace("\n", " ").strip()
    if len(title) > 80:
        title = title[:77] + "..."
    geom = ""
    if "WIDTH" in kv and "HEIGHT" in kv:
        x = kv.get("X", "?")
        y = kv.get("Y", "?")
        geom = f"{kv['WIDTH']}x{kv['HEIGHT']}+{x}+{y}"
    if title and geom:
        return f'active_window="{title}" ({geom})'
    if title:
        return f'active_window="{title}"'
    if geom:
        return f"active_window=({geom})"
    return ""


def _validate_x11_action(
    action: dict[str, Any],
    orig_size: tuple[int, int] = (1280, 800),
) -> dict[str, Any] | None:
    """Validate and normalize an X11 action cleanly before invoking xdotool inside the container."""
    return _normalize_action(action, orig_size=orig_size)


class GuiController:
    """Executes screenshot & batched GUI actions strictly via Harbor BaseEnvironment."""

    def __init__(self, environment: BaseEnvironment, gui_mode: str) -> None:
        self._env = environment
        self._gui_mode = gui_mode
        self._last_orig_size: tuple[int, int] = (
            (1280, 720) if gui_mode == "gui_desktop" else (1280, 800)
        )
        self._last_thumb: Image.Image | None = None
        self._last_click_xy: tuple[int, int] | None = None
        self._last_pixel_diff_ratio: float | None = None
        self._desktop_key_mode: str | None = None

    @property
    def last_click_xy(self) -> tuple[int, int] | None:
        return self._last_click_xy

    @property
    def last_pixel_diff_ratio(self) -> float | None:
        return self._last_pixel_diff_ratio

    async def screenshot(
        self,
        *,
        crop: list[int | float] | None = None,
        grid: bool = True,
        max_side: int = DEFAULT_GUI_MAX_SIDE,
    ) -> ToolResult:
        from .tools import ToolResult

        if self._gui_mode == "gui_desktop":
            cap_cmd = _build_desktop_capture_cmd()
        elif self._gui_mode == "gui_x11":
            cap_cmd = _build_x11_capture_cmd()
        else:
            return ToolResult(
                text=f"Error: GUI mode is '{self._gui_mode}'; screenshot unavailable.",
                is_error=True,
            )

        res = await self._env.exec(command=cap_cmd, timeout_sec=30)
        if res.return_code != 0:
            err = (res.stderr or res.stdout or "capture failed").strip()
            return ToolResult(
                text=f"Error capturing {self._gui_mode} screenshot: {err[:500]}",
                is_error=True,
            )

        win_info = _parse_active_window_info(res.stdout or "") if self._gui_mode == "gui_x11" else ""

        fd, tmp_name = tempfile.mkstemp(prefix="vnpt_gui_", suffix=".png")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            await self._env.download_file(source_path=GUI_SCREENSHOT_PATH, target_path=tmp_path)
            max_side = max(256, min(int(max_side), 2048))
            with Image.open(tmp_path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                orig_w, orig_h = img.size
                self._last_orig_size = (orig_w, orig_h)
                new_thumb = _make_thumb(img)
                if self._last_thumb is not None:
                    self._last_pixel_diff_ratio = compute_pixel_diff_ratio(self._last_thumb, new_thumb)
                self._last_thumb = new_thumb

                crop_origin = (0, 0)
                crop_size = (orig_w, orig_h)
                crop_info = ""

                if crop is not None:
                    x1, y1, x2, y2 = (int(round(v)) for v in crop)
                    x1 = max(0, min(x1, orig_w - 1))
                    y1 = max(0, min(y1, orig_h - 1))
                    x2 = max(x1 + 1, min(x2, orig_w))
                    y2 = max(y1 + 1, min(y2, orig_h))
                    img = img.crop((x1, y1, x2, y2))
                    crop_origin = (x1, y1)
                    crop_size = (x2 - x1, y2 - y1)
                    crop_info = f", cropped=[{x1},{y1},{x2},{y2}]"

                cur_w, cur_h = img.size
                if max(cur_w, cur_h) > max_side:
                    scale = max_side / float(max(cur_w, cur_h))
                    new_w = max(1, int(round(cur_w * scale)))
                    new_h = max(1, int(round(cur_h * scale)))
                    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

                if grid:
                    img = draw_coordinate_grid(
                        img,
                        orig_size=(orig_w, orig_h),
                        crop_origin=crop_origin,
                        crop_size=crop_size,
                        last_click_xy=self._last_click_xy,
                    )

                final_w, final_h = img.size
                data_uri, mime, nbytes = _encode_pil_image(img)

            grid_note = (
                " (grid labels are in ORIGINAL screen pixels — use those coordinates for gui_act; "
                "scroll: POSITIVE dy = DOWN, NEGATIVE dy = UP, |dy|<=10)"
                if grid
                else " (use ORIGINAL screen pixels for gui_act; scroll: POSITIVE dy = DOWN, NEGATIVE dy = UP, |dy|<=10)"
            )
            win_part = f", {win_info}" if win_info else ""
            click_part = (
                f", last_click=({self._last_click_xy[0]},{self._last_click_xy[1]})"
                if self._last_click_xy is not None
                else ""
            )
            text = (
                f"gui_screenshot({self._gui_mode}): orig={orig_w}x{orig_h}{crop_info}, "
                f"sent={final_w}x{final_h}, format={mime}, bytes={nbytes}{click_part}{win_part}{grid_note}"
            )
            return ToolResult(
                text=text,
                image_data_uri=data_uri,
                image_path=GUI_SCREENSHOT_PATH,
            )
        except Exception as exc:
            return ToolResult(
                text=f"Error loading {self._gui_mode} screenshot: {exc}",
                is_error=True,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    async def act(
        self,
        *,
        actions: list[dict[str, Any]] | dict[str, Any] | None = None,
        action: dict[str, Any] | None = None,
        wait_after_ms: int = 700,
        crop: list[int | float] | None = None,
        grid: bool = True,
        max_side: int = DEFAULT_GUI_MAX_SIDE,
    ) -> ToolResult:
        from .tools import ToolResult

        if self._gui_mode not in ("gui_desktop", "gui_x11"):
            return ToolResult(
                text=f"Error: GUI mode is '{self._gui_mode}'; gui_act unavailable.",
                is_error=True,
            )

        # Support both multi-action list and backward-compatible single-action calls.
        raw_actions: list[dict[str, Any]]
        if actions is not None:
            if isinstance(actions, dict):
                raw_actions = [actions]
            elif isinstance(actions, list):
                raw_actions = actions
            else:
                return ToolResult(
                    text="Error: gui_act requires a non-empty 'actions' list.",
                    is_error=True,
                )
        elif action is not None and isinstance(action, dict):
            raw_actions = [action]
        else:
            return ToolResult(
                text="Error: gui_act requires a non-empty 'actions' list.",
                is_error=True,
            )

        if not raw_actions:
            return ToolResult(
                text="Error: gui_act requires a non-empty 'actions' list.",
                is_error=True,
            )
        if len(raw_actions) > MAX_ACTIONS_PER_CALL:
            return ToolResult(
                text=f"Error: gui_act supports at most {MAX_ACTIONS_PER_CALL} actions per call (got {len(raw_actions)}).",
                is_error=True,
            )

        wait_clamped = max(100, min(int(wait_after_ms), 5000))

        try:
            unpacked = [_unpack_xy_pairs(a) for a in raw_actions]
            norm_actions: list[dict[str, Any]] = []
            for a in unpacked:
                norm_actions.extend(_normalize_action_list(a, orig_size=self._last_orig_size))
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(text=f"Error: invalid GUI action: {exc}", is_error=True)

        # If the batch consisted solely of {"type": "screenshot"} entries, just take the screenshot.
        if not norm_actions:
            shot = await self.screenshot(crop=crop, grid=grid, max_side=max_side)
            return ToolResult(
                text=f"gui_act(screenshot-only): captured screenshot\n{shot.text}",
                image_data_uri=shot.image_data_uri,
                image_path=shot.image_path,
                is_error=shot.is_error,
                screen_changed=None,
            )

        has_interactive = any(a.get("type") in INTERACTIVE_ACTION_TYPES for a in norm_actions)
        prev_thumb = self._last_thumb

        batch_click_xy = _extract_last_pointer_xy(norm_actions)
        if batch_click_xy is not None:
            self._last_click_xy = batch_click_xy

        payload_obj: dict[str, Any] = {
            "actions": norm_actions,
            "wait_after_ms": wait_clamped,
        }
        if self._gui_mode == "gui_desktop" and self._desktop_key_mode:
            payload_obj["preferred_key_mode"] = self._desktop_key_mode

        payload_b64 = base64.b64encode(
            json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
        ).decode("ascii")

        runner = _DESKTOP_ACTION_RUNNER if self._gui_mode == "gui_desktop" else _X11_ACTION_RUNNER
        cmd = f"ACTIONS_B64={shlex.quote(payload_b64)} python3 - <<'PY'\n{runner}\nPY"
        exec_timeout = max(30, min(150, 15 + len(norm_actions) * 3 + (wait_clamped // 1000)))
        res = await self._env.exec(command=cmd, timeout_sec=exec_timeout)

        action_ok = res.return_code == 0
        warnings: list[str] = []
        summary = (res.stdout or "").strip()
        if summary:
            try:
                parsed = json.loads(summary.splitlines()[-1])
                if isinstance(parsed, dict):
                    if isinstance(parsed.get("results"), list):
                        summary = ", ".join(str(x) for x in parsed["results"])
                    action_ok = bool(parsed.get("ok", action_ok))
                    if isinstance(parsed.get("warnings"), list):
                        warnings.extend(str(w) for w in parsed["warnings"] if str(w).strip())
                    if self._gui_mode == "gui_desktop" and isinstance(parsed.get("key_mode"), str) and parsed["key_mode"]:
                        self._desktop_key_mode = parsed["key_mode"]
            except json.JSONDecodeError:
                pass
        if not summary:
            summary = (res.stderr or f"exit_code={res.return_code}").strip()[:300]

        shot = await self.screenshot(crop=crop, grid=grid, max_side=max_side)

        screen_changed: bool | None = None
        diff_info = ""
        if prev_thumb is not None and self._last_thumb is not None and not shot.is_error:
            diff_ratio = compute_pixel_diff_ratio(prev_thumb, self._last_thumb)
            diff_pct = diff_ratio * 100.0
            self._last_pixel_diff_ratio = diff_ratio
            screen_changed = diff_ratio >= _SCREEN_CHANGED_DIFF_RATIO
            diff_info = f", screen_changed={screen_changed}, pixel_diff_ratio={diff_ratio:.4f}, diff={diff_pct:.2f}%"
            if not screen_changed and has_interactive:
                crosshair_hint = (
                    f" Check the red crosshair at ({self._last_click_xy[0]},{self._last_click_xy[1]})"
                    if self._last_click_xy is not None
                    else ""
                )
                warnings.append(
                    f"WARNING: Screen unchanged (pixel_diff_ratio={diff_ratio:.4f}, diff={diff_pct:.2f}%) — "
                    f"click likely missed target or wrong tab/focus.{crosshair_hint}; "
                    "crop with grid=true to verify exact coordinates."
                )

        prefix = f"gui_act({len(norm_actions)} action(s), {'ok' if action_ok else 'error'}{diff_info}): {summary}"
        lines = [prefix, shot.text]
        lines.extend(warnings)
        return ToolResult(
            text="\n".join(lines),
            image_data_uri=shot.image_data_uri,
            image_path=shot.image_path,
            is_error=(not action_ok or shot.is_error),
            screen_changed=screen_changed,
        )
