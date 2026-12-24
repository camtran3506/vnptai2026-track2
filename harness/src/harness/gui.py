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

VALID_ACTION_TYPES: frozenset[str] = frozenset(
    {"click", "double_click", "drag", "type", "key", "scroll", "wait"}
)
ACTION_ALIASES: frozenset[str] = frozenset(
    {"left_click", "right_click", "middle_click", "triple_click"}
)
INTERACTIVE_ACTION_TYPES: frozenset[str] = frozenset(
    {"click", "double_click", "drag", "type", "key", "scroll"}
)
_THUMB_SIZE: tuple[int, int] = (160, 100)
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


def _compute_diff_pct(prev: Image.Image, curr: Image.Image) -> float:
    """Return mean absolute RGB pixel difference percentage (0..100) between thumbnails."""
    if prev.size != curr.size:
        prev = prev.resize(curr.size, Image.Resampling.BILINEAR)
    diff = ImageChops.difference(prev, curr)
    stat = ImageStat.Stat(diff)
    mean_abs = sum(stat.mean) / max(1, len(stat.mean))
    return (mean_abs / 255.0) * 100.0


def draw_coordinate_grid(
    img: Image.Image,
    *,
    orig_size: tuple[int, int],
    crop_origin: tuple[int, int] = (0, 0),
    crop_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Overlay semi-transparent grid lines and labels in original screen pixel coordinates.

    Args:
        img: Image to annotate (may be cropped and/or resized).
        orig_size: (width, height) of the original full image before cropping/resizing.
        crop_origin: (x1, y1) top-left coordinate of the crop in original pixels.
        crop_size: (crop_w, crop_h) size of the crop in original pixels; defaults to img.size.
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

    in_mode = img.mode
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_label_font(11 if min(dw, dh) >= 400 else 10)

    line_color = (255, 64, 64, 105)
    tick_color = (0, 0, 0, 195)
    text_color = (255, 255, 160, 255)

    def _draw_label(x: int, y: int, label: str) -> None:
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 2, 1
        bx1 = max(0, min(x, dw - tw - pad_x * 2 - 1))
        by1 = max(0, min(y, dh - th - pad_y * 2 - 1))
        bx2 = bx1 + tw + pad_x * 2
        by2 = by1 + th + pad_y * 2
        draw.rectangle([bx1, by1, bx2, by2], fill=tick_color)
        draw.text((bx1 + pad_x - bbox[0], by1 + pad_y - bbox[1]), label, fill=text_color, font=font)

    first_x = ((ox + step_x - 1) // step_x) * step_x
    gx = first_x
    while gx <= ox + cw:
        px = int(round((gx - ox) * sx))
        if 0 <= px < dw:
            draw.line([(px, 0), (px, dh)], fill=line_color, width=1)
            # Keep top-left corner clean for y-axis label.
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
    "escape": "esc",
    "control": "ctrl",
    "cmd": "super",
    "command": "super",
    "win": "super",
    "meta": "super",
    "del": "delete",
    "page_up": "pageup",
    "page_down": "pagedown",
}
_DESKTOP_MODIFIERS: frozenset[str] = frozenset({"ctrl", "alt", "shift", "super"})


def _clamp_int(val: Any, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ValueError(f"Coordinate must be a number, got {type(val).__name__}: {val!r}")
    return max(lo, min(int(round(float(val))), hi))


def _unpack_xy_pairs(action: dict[str, Any]) -> dict[str, Any]:
    """Coerce shorthand '[px, py]' coordinate lists in x/to_x/x1/x2/point/coords/pos into scalar pairs."""
    out = dict(action)
    if out.get("x") is None and out.get("y") is None:
        for alias in ("point", "coords", "pos"):
            val = out.get(alias)
            if isinstance(val, (list, tuple)) and len(val) == 2:
                out["x"], out["y"] = val[0], val[1]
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


def _normalize_action_list(
    action: dict[str, Any],
    orig_size: tuple[int, int] = (1280, 720),
) -> list[dict[str, Any]]:
    """Normalize a tool action dict into 0, 1, or more canonical action dicts.

    Returns:
      - [] for 'screenshot' entries (caller strips them).
      - [click, key('ctrl+a')] for 'triple_click'.
      - [normalized] for all other valid types and click aliases
        ('left_click', 'right_click', 'middle_click').
    Infers type='key' when 'type' is omitted and 'key' or 'keys' is present.
    Clamps coordinates dynamically to orig_size = (orig_w, orig_h).

    Canonical shapes:
      - click:        {"type": "click", "x": int, "y": int, [opt "button": "left"|"middle"|"right"]}
      - double_click: {"type": "double_click", "x": int, "y": int}
      - drag:         {"type": "drag", "x": int, "y": int, "to_x": int, "to_y": int, [opt "button"]}
      - type:         {"type": "type", "text": str}  (1..2000 chars, no NUL)
      - key:          {"type": "key", "keys": list[str]}  (modifiers first)
      - scroll:       {"type": "scroll", "x": int, "y": int, "dy": int}  (non-zero in [-10, 10])
      - wait:         {"type": "wait", "seconds": float}  (0.05 <= seconds <= 10.0)
    """
    orig_w, orig_h = max(1, int(orig_size[0])), max(1, int(orig_size[1]))
    max_x, max_y = orig_w - 1, orig_h - 1

    raw_type = action.get("type")
    atype = str(raw_type).strip().lower() if raw_type is not None else ""
    if not atype and ("key" in action or "keys" in action):
        atype = "key"
    if atype == "screenshot":
        return []

    if atype == "triple_click":
        cx = _clamp_int(action["x"], 0, max_x)
        cy = _clamp_int(action["y"], 0, max_y)
        return [
            {"type": "click", "x": cx, "y": cy},
            {"type": "key", "keys": ["ctrl", "a"]},
        ]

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
        return [
            {
                "type": "double_click",
                "x": _clamp_int(action["x"], 0, max_x),
                "y": _clamp_int(action["y"], 0, max_y),
            }
        ]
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
        return [
            {
                "type": "type",
                "text": text,
            }
        ]
    if atype == "key":
        raw_keys = action.get("keys")
        if isinstance(raw_keys, list):
            parts = [str(k).strip().lower() for k in raw_keys if str(k).strip()]
        elif isinstance(raw_keys, str) and raw_keys.strip():
            parts = [p.strip().lower() for p in raw_keys.split("+") if p.strip()]
        else:
            key_str = str(action.get("key", "")).strip()
            parts = [p.strip().lower() for p in key_str.split("+") if p.strip()]
        if not parts:
            raise ValueError("key action requires non-empty 'key' or 'keys'")
        norm = [_DESKTOP_KEY_ALIASES.get(p, p) for p in parts]
        mods = [k for k in norm if k in _DESKTOP_MODIFIERS]
        non_mods = [k for k in norm if k not in _DESKTOP_MODIFIERS]
        return [
            {
                "type": "key",
                "keys": mods + non_mods,
            }
        ]
    if atype == "scroll":
        if "dy" in action and action["dy"] is not None:
            raw_dy = float(action["dy"])
            dy = int(round(raw_dy))
        elif "delta_y" in action and action["delta_y"] is not None:
            raw_delta = float(action["delta_y"])
            dy = int(round(raw_delta)) if abs(raw_delta) <= 10 else int(round(raw_delta / 100.0))
        else:
            direction = str(action.get("direction", "down")).strip().lower()
            amount = int(action.get("amount", 3))
            dy = abs(amount) if direction == "down" else -abs(amount)
        if dy == 0:
            dy = 3
        dy = max(-10, min(dy, 10))
        return [
            {
                "type": "scroll",
                "x": _clamp_int(action.get("x", orig_w // 2), 0, max_x),
                "y": _clamp_int(action.get("y", orig_h // 2), 0, max_y),
                "dy": dy,
            }
        ]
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


_DESKTOP_ACTION_RUNNER = r"""
import base64, json, os, sys, time, urllib.error, urllib.request

token = open('/app/.gui_token', 'r', encoding='utf-8').read().strip()
payload = json.loads(base64.b64decode(os.environ['ACTIONS_B64']).decode('utf-8'))
actions = payload['actions']
wait_after_ms = payload['wait_after_ms']
url = 'http://gui.local:8000/v1/action'
headers = {
    'Authorization': f'Bearer {token}',
    'Content-Type': 'application/json',
}

results = []
failed = False
for idx, act in enumerate(actions):
    if act.get('type') == 'wait':
        sec = max(0.05, min(float(act.get('seconds', 0.5)), 10.0))
        time.sleep(sec)
        results.append(f'#{idx}:wait({sec}s)')
        continue
    data = json.dumps(act).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = getattr(resp, 'status', 200)
            results.append(f'#{idx}:{act.get("type")}->{status}')
    except urllib.error.HTTPError as exc:
        body = ''
        try:
            body = exc.read().decode('utf-8', errors='replace')[:200]
        except Exception:
            pass
        results.append(f'#{idx}:{act.get("type")}->ERR {exc.code}: {body}')
        failed = True
        break
    except Exception as exc:
        results.append(f'#{idx}:{act.get("type")}->ERR {type(exc).__name__}: {exc}')
        failed = True
        break

time.sleep(wait_after_ms / 1000.0)
print(json.dumps({'ok': not failed, 'results': results}))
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
    'ctrl': 'ctrl',
    'control': 'ctrl',
    'alt': 'alt',
    'shift': 'shift',
    'super': 'super',
    'meta': 'super',
}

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
            x, y = str(int(round(act['x']))), str(int(round(act['y'])))
            r = run(['xdotool', 'mousemove', x, y])
            if r.returncode == 0:
                time.sleep(0.03)
                r = run(['xdotool', 'click', '--repeat', '2', '--delay', '80', '1'])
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
            if 'dy' in act and act['dy'] is not None:
                dy = int(round(float(act['dy'])))
                btn = '5' if dy > 0 else '4'
                ticks = max(1, min(abs(dy), 15))
            elif 'delta_y' in act and act['delta_y'] is not None:
                dy = float(act['delta_y'])
                btn = '5' if dy > 0 else '4'
                ticks = max(1, min(int(round(abs(dy) / 100.0)) or 1, 15))
            else:
                direction = str(act.get('direction', 'down')).lower()
                btn = '5' if direction == 'down' else '4'
                ticks = max(1, min(int(act.get('amount', 3)), 15))
            r = run(['xdotool', 'mousemove', x, y])
            if r.returncode == 0:
                time.sleep(0.03)
                r = run(['xdotool', 'click', '--repeat', str(ticks), '--delay', '40', btn])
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
                self._last_thumb = _make_thumb(img)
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
                    )

                final_w, final_h = img.size
                data_uri, mime, nbytes = _encode_pil_image(img)

            grid_note = " (grid labels are in ORIGINAL screen pixels — use those coordinates for gui_act)" if grid else " (use ORIGINAL screen pixels for gui_act)"
            win_part = f", {win_info}" if win_info else ""
            text = (
                f"gui_screenshot({self._gui_mode}): orig={orig_w}x{orig_h}{crop_info}, "
                f"sent={final_w}x{final_h}, format={mime}, bytes={nbytes}{win_part}{grid_note}"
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
        actions: list[dict[str, Any]],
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
        if not actions or not isinstance(actions, list):
            return ToolResult(text="Error: gui_act requires a non-empty 'actions' list.", is_error=True)
        if len(actions) > MAX_ACTIONS_PER_CALL:
            return ToolResult(
                text=f"Error: gui_act supports at most {MAX_ACTIONS_PER_CALL} actions per call (got {len(actions)}).",
                is_error=True,
            )

        wait_clamped = max(100, min(int(wait_after_ms), 5000))

        try:
            unpacked = [_unpack_xy_pairs(a) for a in actions]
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

        payload_b64 = base64.b64encode(
            json.dumps({"actions": norm_actions, "wait_after_ms": wait_clamped}).encode("utf-8")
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
            except json.JSONDecodeError:
                pass
        if not summary:
            summary = (res.stderr or f"exit_code={res.return_code}").strip()[:300]

        shot = await self.screenshot(crop=crop, grid=grid, max_side=max_side)

        screen_changed: bool | None = None
        diff_info = ""
        if prev_thumb is not None and self._last_thumb is not None and not shot.is_error:
            diff_pct = _compute_diff_pct(prev_thumb, self._last_thumb)
            screen_changed = diff_pct >= _SCREEN_CHANGED_DIFF_PCT
            diff_info = f", screen_changed={screen_changed}, diff={diff_pct:.2f}%"
            if not screen_changed and has_interactive:
                warnings.append(
                    f"WARNING: Screen unchanged (diff={diff_pct:.2f}%) — click likely missed target or wrong tab/focus; "
                    "crop with grid=true to check exact coordinates."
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
