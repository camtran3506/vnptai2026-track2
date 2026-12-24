"""Minimal general-purpose tools executed strictly through Harbor's BaseEnvironment."""
from __future__ import annotations

import base64
import io
import json
import os
import posixpath
import re
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment
from PIL import Image, ImageOps

from .gui import DEFAULT_GUI_MAX_SIDE, MAX_ACTIONS_PER_CALL, VALID_ACTION_TYPES, GuiController, draw_coordinate_grid

MAX_TEXT_OUTPUT_CHARS = 6_000
MAX_STDERR_CHARS = 2_000
MAX_PNG_BYTES = 300_000
DEFAULT_IMAGE_MAX_SIDE = 1024

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a bash command in the container (Python, curl, PDF/Excel tools, GUI API).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Bash command.",
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Timeout 1-180s (default 60).",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file with 1-indexed line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute container path.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Start line (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "End line inclusive (default start_line+199).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a UTF-8 text file, creating parent directories.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute destination path.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full UTF-8 content.",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one unique text snippet inside an existing UTF-8 file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute container path.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact unique text to replace.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Inspect a PNG/JPEG image; optionally crop before resizing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute image path.",
                    },
                    "max_side": {
                        "type": "integer",
                        "description": "Max width/height px (default 1024).",
                    },
                    "crop": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional [x1, y1, x2, y2] crop box.",
                    },
                    "grid": {
                        "type": "boolean",
                        "description": "Overlay original-pixel coordinate grid (default false).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Stop once all required container outputs and state changes are complete and verified.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Brief summary of completed outputs.",
                    },
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]

GUI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "gui_screenshot",
            "description": "Capture the current GUI screen with an optional coordinate grid in original screen pixels.",
            "parameters": {
                "type": "object",
                "properties": {
                    "crop": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional [x1, y1, x2, y2] crop box in original screen pixels.",
                    },
                    "grid": {
                        "type": "boolean",
                        "description": "Overlay coordinate grid in original screen pixels (default true).",
                    },
                    "max_side": {
                        "type": "integer",
                        "description": "Max width/height px (default 1280).",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gui_act",
            "description": (
                "Execute 1-30 GUI actions in sequence using original screen pixel coordinates, then return an updated screenshot. "
                "Allowed types ONLY: click, double_click, drag, type, key, scroll, wait "
                "(no triple_click — use click + key 'ctrl+a' to select a field)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_ACTIONS_PER_CALL,
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": sorted(VALID_ACTION_TYPES),
                                },
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                                "x1": {"type": "number"},
                                "y1": {"type": "number"},
                                "x2": {"type": "number"},
                                "y2": {"type": "number"},
                                "button": {"type": "string", "enum": ["left", "right"]},
                                "text": {"type": "string"},
                                "key": {"type": "string"},
                                "delta_y": {"type": "number"},
                                "direction": {"type": "string", "enum": ["up", "down"]},
                                "amount": {"type": "integer"},
                                "ms": {"type": "integer"},
                            },
                            "required": ["type"],
                        },
                        "description": "Ordered list of 1-30 GUI actions.",
                    },
                    "wait_after_ms": {
                        "type": "integer",
                        "description": "Wait 100-5000ms after actions before screenshot (default 700).",
                    },
                    "crop": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional [x1, y1, x2, y2] crop box for the returned screenshot.",
                    },
                    "grid": {
                        "type": "boolean",
                        "description": "Overlay coordinate grid on returned screenshot (default true).",
                    },
                    "max_side": {
                        "type": "integer",
                        "description": "Max width/height px for returned screenshot (default 1280).",
                    },
                },
                "required": ["actions"],
                "additionalProperties": False,
            },
        },
    },
]


def get_tool_schemas(gui_mode: str = "none") -> list[dict[str, Any]]:
    """Return core tool schemas, plus GUI tools only when gui_mode != 'none'."""
    if gui_mode and gui_mode != "none":
        return list(TOOL_SCHEMAS) + list(GUI_TOOL_SCHEMAS)
    return list(TOOL_SCHEMAS)


@dataclass
class ToolResult:
    """Result returned by executing a single tool call."""

    text: str
    image_data_uri: str | None = None
    image_path: str | None = None
    is_finish: bool = False
    is_error: bool = False


def truncate_middle(text: str, limit: int = MAX_TEXT_OUTPUT_CHARS) -> str:
    """Truncate long text in the middle, keeping head and tail."""
    if len(text) <= limit:
        return text
    half = max((limit - 80) // 2, 100)
    omitted = len(text) - (half * 2)
    return f"{text[:half]}\n... [truncated {omitted} chars] ...\n{text[-half:]}"


def _looks_binary_text(text: str) -> bool:
    """Detect raw binary or garbled non-text output accidentally dumped to stdout."""
    if not text:
        return False
    sample = text[:4096]
    if "\x00" in sample:
        return True
    if len(sample) >= 200:
        bad = sum(
            1
            for c in sample
            if c == "\ufffd" or (ord(c) < 32 and c not in "\n\r\t")
        )
        if bad / len(sample) > 0.10:
            return True
    return False


_ALLOWED_TOOL_PARAMS: dict[str, set[str]] = {
    "run_shell": {"command", "timeout_sec"},
    "read_file": {"path", "start_line", "end_line"},
    "write_file": {"path", "content"},
    "edit_file": {"path", "old_text", "new_text"},
    "view_image": {"path", "max_side", "crop", "grid"},
    "gui_screenshot": {"crop", "grid", "max_side"},
    "gui_act": {"actions", "wait_after_ms", "crop", "grid", "max_side"},
    "finish": {"summary"},
}


def _validate_crop(crop: Any, tool_name: str) -> str | None:
    if (
        not isinstance(crop, list)
        or len(crop) != 4
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in crop)
    ):
        return f"Error: {tool_name} 'crop' must be a list of 4 numbers [x1, y1, x2, y2]."
    return None


def _parse_and_validate_args(tool_name: str, arguments_json: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse tool JSON arguments and check required keys/parameter names/basic types."""
    if not isinstance(arguments_json, str):
        return None, f"Error: arguments for {tool_name} must be a JSON string."
    raw = arguments_json.strip() or "{}"
    try:
        args = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Error: invalid JSON arguments for {tool_name}: {exc}"
    if not isinstance(args, dict):
        return None, f"Error: arguments for {tool_name} must be a JSON object."

    allowed_keys = _ALLOWED_TOOL_PARAMS.get(tool_name)
    if allowed_keys is None:
        return None, f"Error: unknown tool '{tool_name}'."
    unknown_keys = sorted(set(args.keys()) - allowed_keys)
    if unknown_keys:
        return (
            None,
            f"Error: unexpected parameter(s) {unknown_keys} for {tool_name}. "
            f"Allowed parameters: {sorted(allowed_keys)}.",
        )

    if tool_name == "run_shell":
        if not isinstance(args.get("command"), str) or not args["command"].strip():
            return None, "Error: run_shell requires a non-empty string 'command'."
        if "timeout_sec" in args and args["timeout_sec"] is not None:
            if not isinstance(args["timeout_sec"], (int, float)) or isinstance(args["timeout_sec"], bool):
                return None, "Error: run_shell 'timeout_sec' must be an integer."
    elif tool_name == "read_file":
        if not isinstance(args.get("path"), str) or not args["path"].strip():
            return None, "Error: read_file requires a non-empty string 'path'."
        for k in ("start_line", "end_line"):
            if k in args and args[k] is not None:
                if not isinstance(args[k], int) or isinstance(args[k], bool):
                    return None, f"Error: read_file '{k}' must be an integer."
    elif tool_name == "write_file":
        if not isinstance(args.get("path"), str) or not args["path"].strip():
            return None, "Error: write_file requires a non-empty string 'path'."
        if not isinstance(args.get("content"), str):
            return None, "Error: write_file requires a string 'content'."
    elif tool_name == "edit_file":
        if not isinstance(args.get("path"), str) or not args["path"].strip():
            return None, "Error: edit_file requires a non-empty string 'path'."
        if not isinstance(args.get("old_text"), str) or not args["old_text"]:
            return None, "Error: edit_file requires a non-empty string 'old_text'."
        if not isinstance(args.get("new_text"), str):
            return None, "Error: edit_file requires a string 'new_text'."
    elif tool_name == "view_image":
        if not isinstance(args.get("path"), str) or not args["path"].strip():
            return None, "Error: view_image requires a non-empty string 'path'."
        if "max_side" in args and args["max_side"] is not None:
            if not isinstance(args["max_side"], int) or isinstance(args["max_side"], bool):
                return None, "Error: view_image 'max_side' must be an integer."
        if "crop" in args and args["crop"] is not None:
            crop_err = _validate_crop(args["crop"], "view_image")
            if crop_err is not None:
                return None, crop_err
        if "grid" in args and args["grid"] is not None:
            if not isinstance(args["grid"], bool):
                return None, "Error: view_image 'grid' must be a boolean."
    elif tool_name == "gui_screenshot":
        if "max_side" in args and args["max_side"] is not None:
            if not isinstance(args["max_side"], int) or isinstance(args["max_side"], bool):
                return None, "Error: gui_screenshot 'max_side' must be an integer."
        if "crop" in args and args["crop"] is not None:
            crop_err = _validate_crop(args["crop"], "gui_screenshot")
            if crop_err is not None:
                return None, crop_err
        if "grid" in args and args["grid"] is not None:
            if not isinstance(args["grid"], bool):
                return None, "Error: gui_screenshot 'grid' must be a boolean."
    elif tool_name == "gui_act":
        actions = args.get("actions")
        if not isinstance(actions, list) or not actions:
            return None, "Error: gui_act requires a non-empty list 'actions'."
        if len(actions) > MAX_ACTIONS_PER_CALL:
            return None, f"Error: gui_act allows at most {MAX_ACTIONS_PER_CALL} actions per call."
        for idx, act in enumerate(actions):
            if not isinstance(act, dict):
                return None, f"Error: gui_act actions[{idx}] must be an object."
            atype = str(act.get("type", "")).strip().lower()
            if atype not in VALID_ACTION_TYPES:
                return (
                    None,
                    f"Error: gui_act actions[{idx}] has invalid type {atype!r}. "
                    f"Allowed: {sorted(VALID_ACTION_TYPES)}.",
                )
        if "wait_after_ms" in args and args["wait_after_ms"] is not None:
            if not isinstance(args["wait_after_ms"], int) or isinstance(args["wait_after_ms"], bool):
                return None, "Error: gui_act 'wait_after_ms' must be an integer."
        if "max_side" in args and args["max_side"] is not None:
            if not isinstance(args["max_side"], int) or isinstance(args["max_side"], bool):
                return None, "Error: gui_act 'max_side' must be an integer."
        if "crop" in args and args["crop"] is not None:
            crop_err = _validate_crop(args["crop"], "gui_act")
            if crop_err is not None:
                return None, crop_err
        if "grid" in args and args["grid"] is not None:
            if not isinstance(args["grid"], bool):
                return None, "Error: gui_act 'grid' must be a boolean."
    elif tool_name == "finish":
        if not isinstance(args.get("summary"), str):
            return None, "Error: finish requires a string 'summary'."
    else:
        return None, f"Error: unknown tool '{tool_name}'."

    return args, None


def _encode_image(
    local_path: Path,
    max_side: int = DEFAULT_IMAGE_MAX_SIDE,
    crop: list[int | float] | None = None,
    grid: bool = False,
) -> tuple[str, str]:
    """Open, EXIF-transpose, optionally crop/resize/grid, and base64-encode an image.

    Returns (data_uri, description_text).
    """
    max_side = max(256, min(int(max_side), 2048))
    with Image.open(local_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        orig_w, orig_h = img.size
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
        desc = (
            f"Image loaded: orig={orig_w}x{orig_h}{crop_info}, "
            f"sent={final_w}x{final_h}, format={mime}, bytes={len(raw)}"
        )
        return f"data:{mime};base64,{b64}", desc


_OUTPUT_PATH_RE = re.compile(r"/app/output/[^\s`'\"(),;:\]}]+")


def _extract_expected_output_paths(instruction: str) -> list[str]:
    """Extract unique concrete /app/output/... file paths from task instructions."""
    seen: set[str] = set()
    paths: list[str] = []
    for match in _OUTPUT_PATH_RE.findall(instruction or ""):
        cleaned = match.rstrip(".,:;")
        if not cleaned or cleaned.endswith("/"):
            continue
        if any(ch in cleaned for ch in ("*", "?", "<", ">", "{", "}")):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            paths.append(cleaned)
    return paths


async def verify_expected_outputs(environment: BaseEnvironment, instruction: str) -> tuple[bool, str]:
    """Deterministically verify /app/output/... files named in instruction before finish."""
    expected = _extract_expected_output_paths(instruction)
    if not expected:
        return True, "No concrete /app/output/ file paths named in instruction."

    expected_b64 = base64.b64encode(json.dumps(expected).encode("utf-8")).decode("ascii")
    script = (
        f"EXPECTED_B64={shlex.quote(expected_b64)} python3 - <<'PY'\n"
        "import base64, csv, json, os, zipfile\n"
        "expected = json.loads(base64.b64decode(os.environ['EXPECTED_B64']).decode('utf-8'))\n"
        "errors = []\n"
        "ok_items = []\n"
        "for path in expected:\n"
        "    if not os.path.exists(path):\n"
        "        errors.append(f'MISSING: {path}')\n"
        "        continue\n"
        "    if not os.path.isfile(path):\n"
        "        errors.append(f'NOT_A_FILE: {path}')\n"
        "        continue\n"
        "    size = os.path.getsize(path)\n"
        "    if size == 0:\n"
        "        errors.append(f'EMPTY_FILE: {path} (0 bytes)')\n"
        "        continue\n"
        "    lower = path.lower()\n"
        "    try:\n"
        "        if lower.endswith('.json'):\n"
        "            with open(path, 'r', encoding='utf-8') as f:\n"
        "                json.load(f)\n"
        "        elif lower.endswith('.csv'):\n"
        "            with open(path, 'r', encoding='utf-8', newline='') as f:\n"
        "                rows = [r for r in csv.reader(f) if any(cell.strip() for cell in r)]\n"
        "            if not rows:\n"
        "                errors.append(f'EMPTY_CSV: {path} (0 non-empty rows)')\n"
        "                continue\n"
        "        elif lower.endswith('.xlsx'):\n"
        "            if not zipfile.is_zipfile(path):\n"
        "                errors.append(f'INVALID_XLSX: {path} (not a valid zip/xlsx archive)')\n"
        "                continue\n"
        "            try:\n"
        "                import openpyxl\n"
        "                wb = openpyxl.load_workbook(path, read_only=True, data_only=True)\n"
        "                sheets = list(wb.sheetnames)\n"
        "                wb.close()\n"
        "                if not sheets:\n"
        "                    errors.append(f'EMPTY_XLSX: {path} (0 sheets)')\n"
        "                    continue\n"
        "            except ImportError:\n"
        "                with zipfile.ZipFile(path, 'r') as zf:\n"
        "                    if 'xl/workbook.xml' not in zf.namelist():\n"
        "                        errors.append(f'INVALID_XLSX: {path} (missing xl/workbook.xml)')\n"
        "                        continue\n"
        "    except Exception as exc:\n"
        "        errors.append(f'INVALID_FORMAT: {path} ({type(exc).__name__}: {exc})')\n"
        "        continue\n"
        "    ok_items.append(f'{path} ({size}B)')\n"
        "\n"
        "listing = []\n"
        "out_dir = '/app/output'\n"
        "if os.path.isdir(out_dir):\n"
        "    for root, dirs, files in os.walk(out_dir):\n"
        "        dirs.sort()\n"
        "        for name in sorted(files):\n"
        "            fp = os.path.join(root, name)\n"
        "            try:\n"
        "                listing.append(f'{fp} ({os.path.getsize(fp)}B)')\n"
        "            except OSError:\n"
        "                listing.append(fp)\n"
        "print(json.dumps({'ok': len(errors) == 0, 'errors': errors, 'verified': ok_items, 'listing': listing[:60]}))\n"
        "PY"
    )
    try:
        res = await environment.exec(command=script, timeout_sec=15)
        stdout = (res.stdout or "").strip()
        if not stdout:
            return False, f"Output verification failed (no output, exit_code={res.return_code})."
        data = json.loads(stdout.splitlines()[-1])
        ok = bool(data.get("ok"))
        errors = data.get("errors") or []
        verified = data.get("verified") or []
        listing = data.get("listing") or []
        if ok:
            parts = [f"All expected outputs verified: {', '.join(verified)}."]
            if listing:
                parts.append(f"/app/output files: {', '.join(listing)}")
            return True, " ".join(parts)

        lines = ["Output verification FAILED — fix before calling finish:"]
        for err in errors:
            lines.append(f"- {err}")
        if verified:
            lines.append(f"Valid: {', '.join(verified)}")
        lines.append(
            f"Current /app/output contents: {', '.join(listing) if listing else '(empty or missing)'}"
        )
        return False, "\n".join(lines)
    except Exception as exc:
        return False, f"Output verification error: {type(exc).__name__}: {exc}"


class ToolExecutor:
    """Executes the harness tools (6 core + optional 2 GUI) inside a Harbor Docker container."""

    def __init__(self, environment: BaseEnvironment, gui_mode: str = "none") -> None:
        self._env = environment
        self._gui_mode = gui_mode
        self._gui = GuiController(environment, gui_mode) if gui_mode and gui_mode != "none" else None

    async def execute(
        self,
        tool_name: str,
        arguments_json: str,
        *,
        max_timeout_sec: int | None = None,
    ) -> ToolResult:
        args, err = _parse_and_validate_args(tool_name, arguments_json)
        if err is not None or args is None:
            return ToolResult(text=err or "Error: invalid arguments.", is_error=True)

        try:
            if tool_name == "run_shell":
                timeout_sec = int(args.get("timeout_sec") or 60)
                if max_timeout_sec is not None:
                    timeout_sec = min(timeout_sec, max(1, int(max_timeout_sec)))
                return await self._run_shell(
                    command=args["command"],
                    timeout_sec=timeout_sec,
                )
            if tool_name == "read_file":
                start_line = int(args.get("start_line") or 1)
                end_line = (
                    int(args["end_line"])
                    if args.get("end_line") is not None
                    else start_line + 199
                )
                return await self._read_file(
                    path=args["path"],
                    start_line=start_line,
                    end_line=end_line,
                )
            if tool_name == "write_file":
                return await self._write_file(
                    path=args["path"],
                    content=args["content"],
                )
            if tool_name == "edit_file":
                return await self._edit_file(
                    path=args["path"],
                    old_text=args["old_text"],
                    new_text=args["new_text"],
                )
            if tool_name == "view_image":
                return await self._view_image(
                    path=args["path"],
                    max_side=int(args.get("max_side") or DEFAULT_IMAGE_MAX_SIDE),
                    crop=args.get("crop"),
                    grid=bool(args.get("grid", False)),
                )
            if tool_name == "gui_screenshot":
                if self._gui is None:
                    return ToolResult(
                        text="Error: gui_screenshot is unavailable (gui_mode='none').",
                        is_error=True,
                    )
                return await self._gui.screenshot(
                    crop=args.get("crop"),
                    grid=bool(args.get("grid", True)),
                    max_side=int(args.get("max_side") or DEFAULT_GUI_MAX_SIDE),
                )
            if tool_name == "gui_act":
                if self._gui is None:
                    return ToolResult(
                        text="Error: gui_act is unavailable (gui_mode='none').",
                        is_error=True,
                    )
                return await self._gui.act(
                    actions=args["actions"],
                    wait_after_ms=int(args.get("wait_after_ms") or 700),
                    crop=args.get("crop"),
                    grid=bool(args.get("grid", True)),
                    max_side=int(args.get("max_side") or DEFAULT_GUI_MAX_SIDE),
                )
            if tool_name == "finish":
                return ToolResult(
                    text=f"Task marked finished: {args['summary']}",
                    is_finish=True,
                )
            return ToolResult(text=f"Error: unknown tool '{tool_name}'.", is_error=True)
        except Exception as exc:
            return ToolResult(
                text=f"Error executing {tool_name}: {type(exc).__name__}: {exc}",
                is_error=True,
            )

    async def _run_shell(self, command: str, timeout_sec: int = 60) -> ToolResult:
        clamped = max(1, min(timeout_sec, 180))
        res = await self._env.exec(command=command, timeout_sec=clamped)
        stdout = res.stdout or ""
        stderr = res.stderr or ""
        parts = [f"exit_code: {res.return_code}"]
        if stdout:
            if _looks_binary_text(stdout):
                parts.append(
                    f"stdout:\n[binary/non-text output suppressed ({len(stdout)} chars). "
                    "Do not cat binary files; use pdftotext, python3, file, or view_image.]"
                )
            else:
                parts.append(f"stdout:\n{truncate_middle(stdout)}")
        if stderr:
            if _looks_binary_text(stderr):
                parts.append(f"stderr:\n[binary/non-text stderr suppressed ({len(stderr)} chars)]")
            else:
                parts.append(f"stderr:\n{truncate_middle(stderr, limit=MAX_STDERR_CHARS)}")
        if not stdout and not stderr:
            parts.append("(no output)")
        return ToolResult(text=truncate_middle("\n".join(parts)), is_error=(res.return_code != 0))

    async def _read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolResult:
        start = max(1, start_line)
        end = max(start, min(end_line, start + 499))

        fd, tmp_name = tempfile.mkstemp(prefix="vnpt_read_")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            await self._env.download_file(source_path=path, target_path=tmp_path)
            raw = tmp_path.read_bytes()
        except Exception as exc:
            return ToolResult(text=f"Error reading {path}: {exc}", is_error=True)
        finally:
            tmp_path.unlink(missing_ok=True)

        if b"\x00" in raw[:4096]:
            return ToolResult(
                text=f"Error: {path} appears to be a binary file ({len(raw)} bytes). Use run_shell or view_image instead.",
                is_error=True,
            )

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")

        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return ToolResult(text=f"File {path} is empty (0 lines).")

        selected = lines[start - 1 : end]
        numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=start)]
        header = f"File: {path} (lines {start}-{min(end, total)} of {total})"
        body = truncate_middle("\n".join(numbered))
        return ToolResult(text=f"{header}\n{body}")

    async def _write_file(self, path: str, content: str) -> ToolResult:
        parent = posixpath.dirname(path) or "."
        mkdir_res = await self._env.exec(
            command=f"mkdir -p {shlex.quote(parent)}",
            timeout_sec=30,
        )
        if mkdir_res.return_code != 0:
            return ToolResult(
                text=f"Error creating parent directory {parent}: {mkdir_res.stderr or mkdir_res.stdout}",
                is_error=True,
            )

        data = content.encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix="vnpt_write_")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            await self._env.upload_file(source_path=tmp_path, target_path=path)
        finally:
            tmp_path.unlink(missing_ok=True)

        return ToolResult(text=f"Wrote {len(data)} bytes to {path}.")

    async def _edit_file(self, path: str, old_text: str, new_text: str) -> ToolResult:
        fd, tmp_name = tempfile.mkstemp(prefix="vnpt_edit_")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            try:
                await self._env.download_file(source_path=path, target_path=tmp_path)
                raw = tmp_path.read_bytes()
            except Exception as exc:
                return ToolResult(text=f"Error reading {path}: {exc}", is_error=True)

            if b"\x00" in raw[:4096]:
                return ToolResult(
                    text=f"Error: {path} appears to be a binary file; edit_file only supports UTF-8 text.",
                    is_error=True,
                )

            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                return ToolResult(text=f"Error decoding {path} as UTF-8: {exc}", is_error=True)

            occurrences = text.count(old_text)
            if occurrences == 0:
                return ToolResult(text=f"Error: old_text not found in {path}.", is_error=True)
            if occurrences > 1:
                return ToolResult(
                    text=(
                        f"Error: old_text matched {occurrences} times in {path}; "
                        "include more surrounding context so it is unique."
                    ),
                    is_error=True,
                )

            updated = text.replace(old_text, new_text, 1)
            tmp_path.write_bytes(updated.encode("utf-8"))
            await self._env.upload_file(source_path=tmp_path, target_path=path)
            return ToolResult(text=f"Edited {path} ({len(old_text)} -> {len(new_text)} chars).")
        finally:
            tmp_path.unlink(missing_ok=True)

    async def _view_image(
        self,
        path: str,
        max_side: int = DEFAULT_IMAGE_MAX_SIDE,
        crop: list[int | float] | None = None,
        grid: bool = False,
    ) -> ToolResult:
        fd, tmp_name = tempfile.mkstemp(prefix="vnpt_img_")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            await self._env.download_file(source_path=path, target_path=tmp_path)
            data_uri, desc = _encode_image(tmp_path, max_side=max_side, crop=crop, grid=grid)
            return ToolResult(
                text=f"view_image({path}): {desc}",
                image_data_uri=data_uri,
                image_path=path,
            )
        except Exception as exc:
            return ToolResult(text=f"Error loading image {path}: {exc}", is_error=True)
        finally:
            tmp_path.unlink(missing_ok=True)
