"""Minimal general-purpose tools executed strictly through Harbor's BaseEnvironment."""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import json
import os
import posixpath
import re
import shlex
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment
from PIL import Image, ImageOps

from .gui import (
    ACTION_ALIASES,
    DEFAULT_GUI_MAX_SIDE,
    MAX_ACTIONS_PER_CALL,
    VALID_ACTION_TYPES,
    GuiController,
    _encode_pil_image,
    _load_label_font,
    draw_coordinate_grid,
)
from .ocr import (
    OCRResult,
    get_ocr_engine,
    ocr_image_async,
    ocr_pdf_async,
    render_pdf_pages_bgr,
    render_pdf_pages_local,
    resolve_ocr_workers,
)

MAX_TEXT_OUTPUT_CHARS = 6_000
MAX_PDF_TEXT_OUTPUT_CHARS = 12_000
MAX_OCR_OUTPUT_CHARS = 36_000
OCR_INLINE_MAX_CHARS = 3_500
OCR_COMPACT_INDEX_MAX_CHARS = 2_500
MAX_STDERR_CHARS = 2_000
MAX_PNG_BYTES = 300_000
DEFAULT_IMAGE_MAX_SIDE = 1024
DEFAULT_GRID_MAX_SIDE = 1600
MAX_CONTACT_SHEET_ITEMS = 6
MAX_PDF_BATCH_FILES = 6
MAX_PDF_BATCH_TILES = 9
MAX_PDF_TEXT_PAGES = 20
DEFAULT_PDF_DPI = 130
DEFAULT_OCR_PDF_DPI = 150
SCANNED_PAGE_MIN_CHARS = 40
MAX_OCR_FILES_BATCH = 60
DEFAULT_OCR_MAX_PAGES_PER_PDF = 10
MAX_OCR_MAX_PAGES_PER_PDF = 30
MAX_AUTO_OCR_PDF_PAGES = 30
MAX_AUTO_OCR_BATCH_PDF_PAGES = 15
_OCR_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)

_CURL_CMD_RE = re.compile(r"\bcurl\b")
_CURL_LOC_RE = re.compile(r"(?:^|[\s'\"])(?:-[A-Za-z]*L|--location)(?:$|[\s'\",])")
_CURL_XPOST_RE = re.compile(
    r"(?:^|[\s'\"])(?:-X|--request)(?:['\"]?\s*,\s*['\"]?|\s+|=)POST(?:$|[\s'\",])",
    re.IGNORECASE,
)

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
            "description": (
                "Read a UTF-8 text file, or natively extract ALL sheets of .xlsx/.xlsm and "
                "all paragraphs/tables of .docx (no openpyxl needed), with 1-indexed line numbers."
            ),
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
            "description": (
                "Inspect 1 PNG/JPEG image ('path') or composite 2-6 images ('paths') into one labeled "
                "contact-sheet grid. Provide either 'path' or 'paths'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute image path (single image).",
                    },
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": MAX_CONTACT_SHEET_ITEMS,
                        "description": "1-6 absolute image paths (composited into one labeled grid when >1).",
                    },
                    "max_side": {
                        "type": "integer",
                        "description": "Max width/height px (default 1024 single, 1600 grid).",
                    },
                    "crop": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional [x1, y1, x2, y2] crop box (single image only).",
                    },
                    "grid": {
                        "type": "boolean",
                        "description": "Overlay original-pixel coordinate grid (default false; single image only).",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_pdf",
            "description": (
                "Inspect 1 PDF ('path') or batch-inspect 2-6 PDFs ('paths') in one call: report page counts, "
                "extract per-page text, and for scanned/image-only pages (<40 non-whitespace chars) automatically "
                "run offline CPU Vietnamese OCR (with inline ☑/☒ checkboxes and RED_STAMP/HANDWRITTEN flags) across "
                "all pages at 0 VLM tokens. Set force_render=true only when you need a visual contact sheet (e.g. handwritten forms). "
                "Provide either 'path' or 'paths'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute container path to a single PDF file.",
                    },
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": MAX_PDF_BATCH_FILES,
                        "description": "1-6 absolute PDF paths to inspect in one batch call.",
                    },
                    "pages": {
                        "type": "string",
                        "description": "Page selection such as '1-6' or '2,5' (default '1-6'; auto-expands to all pages for scanned PDFs).",
                    },
                    "dpi": {
                        "type": "integer",
                        "description": "Render DPI for scanned pages, 80-250 (default 130; offline OCR uses >=150).",
                    },
                    "force_render": {
                        "type": "boolean",
                        "description": "Visually render requested pages as a VLM contact sheet instead of offline OCR (default false).",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ocr_files",
            "description": (
                f"Batch-OCR 1-{MAX_OCR_FILES_BATCH} scanned PDFs and/or PNG/JPEG images in ONE tool call "
                "using fast offline CPU Vietnamese OCR (0 VLM tokens). Returns per-file/per-page Vietnamese "
                "text with inline ☑/☒ checkboxes plus RED_STAMP and HANDWRITTEN flags. "
                "Use view_image ONLY on handwritten forms or to double-check narrow SL quantity digits on target receipts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": MAX_OCR_FILES_BATCH,
                        "description": (
                            f"1-{MAX_OCR_FILES_BATCH} absolute container paths to scanned PDFs "
                            "and/or PNG/JPEG/WebP/BMP/TIFF images."
                        ),
                    },
                    "max_pages_per_pdf": {
                        "type": "integer",
                        "description": (
                            f"Maximum pages to OCR per PDF, 1-{MAX_OCR_MAX_PAGES_PER_PDF} "
                            f"(default {DEFAULT_OCR_MAX_PAGES_PER_PDF})."
                        ),
                    },
                },
                "required": ["paths"],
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
                        "description": f"Max width/height px (default {DEFAULT_GUI_MAX_SIDE}).",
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
                f"Execute 1-{MAX_ACTIONS_PER_CALL} GUI actions in sequence (recommend 1-5 per batch) using original "
                "screen pixel coordinates, then return an updated screenshot. Allowed types: click, double_click, "
                "triple_click, clear_field (safe clear + optional type), drag, type, key, scroll (POSITIVE dy = DOWN, "
                "NEGATIVE dy = UP, |dy|<=10), wait."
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
                                    "enum": sorted(VALID_ACTION_TYPES | ACTION_ALIASES),
                                },
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                                "x1": {"type": "number"},
                                "y1": {"type": "number"},
                                "x2": {"type": "number"},
                                "y2": {"type": "number"},
                                "button": {"type": "string", "enum": ["left", "middle", "right"]},
                                "text": {"type": "string"},
                                "key": {"type": "string"},
                                "keys": {"type": "array", "items": {"type": "string"}},
                                "dx": {"type": "number"},
                                "delta_x": {"type": "number"},
                                "dy": {"type": "number"},
                                "delta_y": {"type": "number"},
                                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                                "amount": {"type": "integer"},
                                "seconds": {"type": "number"},
                                "ms": {"type": "integer"},
                            },
                            "required": ["type"],
                        },
                        "description": f"Ordered list of 1-{MAX_ACTIONS_PER_CALL} GUI actions.",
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
                        "description": f"Max width/height px for returned screenshot (default {DEFAULT_GUI_MAX_SIDE}).",
                    },
                },
                "required": ["actions"],
                "additionalProperties": False,
            },
        },
    },
]


OCR_VERIFY_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ocr_verify",
        "description": (
            "Blind-read up to 4 cropped normalized regions [x0, y0, x1, y1] (0-1000 scale) "
            "or an auto-trimmed full page from an image/PDF in an isolated VLM call to verify "
            "handwritten text, tilted receipt digits, or arithmetic mismatches. Returns JSON "
            "{status, model, vlm, calls_used, max_calls} text without adding images to chat history."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute container path to the image or PDF file.",
                },
                "question": {
                    "type": "string",
                    "description": (
                        "Specific field or text to read verbatim from the image. "
                        "Do not include guessed or local-OCR values in question."
                    ),
                },
                "page": {
                    "type": "integer",
                    "description": "1-based PDF page number (default 1; ignored for images).",
                },
                "regions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 4,
                    "items": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number"},
                    },
                    "description": (
                        "Optional 1-4 normalized [x0, y0, x1, y1] boxes in 0-1000 coordinates "
                        "with 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000."
                    ),
                },
            },
            "required": ["path", "question"],
            "additionalProperties": False,
        },
    },
}


def get_tool_schemas(
    gui_mode: str = "none",
    *,
    enable_ocr_verify: bool = False,
) -> list[dict[str, Any]]:
    """Return core tool schemas, plus optional ocr_verify and GUI tools when enabled."""
    schemas = list(TOOL_SCHEMAS)
    if enable_ocr_verify:
        schemas.append(OCR_VERIFY_TOOL_SCHEMA)
    if gui_mode and gui_mode != "none":
        schemas.extend(GUI_TOOL_SCHEMAS)
    return schemas


@dataclass
class ToolResult:
    """Result returned by executing a single tool call."""

    text: str
    image_data_uri: str | None = None
    image_path: str | None = None
    is_finish: bool = False
    is_error: bool = False
    screen_changed: bool | None = None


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
    "view_image": {"path", "paths", "max_side", "crop", "grid"},
    "inspect_pdf": {"path", "paths", "pages", "dpi", "force_render"},
    "ocr_files": {"paths", "max_pages_per_pdf"},
    "ocr_verify": {"path", "question", "page", "regions"},
    "gui_screenshot": {"crop", "grid", "max_side"},
    "gui_act": {"actions", "wait_after_ms", "crop", "grid", "max_side"},
    "finish": {"summary"},
}


def _curl_redirect_post_warning(command: str) -> str | None:
    """Warn when a shell command combines curl -L with -X POST (breaks POST-Redirect-GET forms)."""
    if (
        _CURL_CMD_RE.search(command)
        and _CURL_LOC_RE.search(command)
        and _CURL_XPOST_RE.search(command)
    ):
        return (
            "[HTTP tip: Do NOT combine 'curl -L' with '-X POST' — curl re-sends POST on 302/303 redirects, "
            "causing false 404/405 ('Không tìm thấy') responses even when the form POST succeeded! "
            "Omit '-X POST' when using '-d'/'--data-urlencode' (curl uses POST automatically and follows 302/303 with GET), "
            "or omit '-L' and pass '-i' to inspect the 302/303 status and Location header.]"
        )
    return None


def _format_ocr_flags(res: OCRResult) -> list[str]:
    """Return concise human-readable flags for an OCRResult."""
    flags: list[str] = []
    if res.checkbox_count > 0:
        flags.append(f"checkboxes={res.checkbox_count}")
    elif res.has_checkbox_hint:
        flags.append("checkbox_hint")
    if res.has_red_stamp_hint:
        flags.append("RED_STAMP")
    if res.is_handwritten_hint:
        flags.append("HANDWRITTEN")
    return flags


def _first_snippet(text: str, max_len: int = 72) -> str:
    """Return a clean 1-line title/snippet from OCR text."""
    for raw_line in (text or "").splitlines():
        line = " ".join(raw_line.split()).strip()
        if line:
            if len(line) > max_len:
                return line[: max(8, max_len - 3)].rstrip() + "..."
            return line
    return "(no text)"


def _build_compact_ocr_index(
    header_lines: list[str],
    dump_entries: list[dict[str, Any]],
    json_path: str,
    txt_path: str,
    *,
    max_chars: int = OCR_COMPACT_INDEX_MAX_CHARS,
) -> str:
    """Build a compact <= max_chars OCR index pointing to full /tmp/ocr_batch_<N>.json/.txt."""
    top = list(header_lines)
    top.append(
        f"Full OCR saved in container: {json_path} "
        "(JSON list of {path, pages: [{page, text, checkboxes, red_stamp, handwritten}]}) "
        f"& {txt_path}. Parse with Python in run_shell instead of re-sending text in chat."
    )
    prefix = "\n".join(top)
    if len(prefix) >= max_chars - 40:
        return prefix[: max_chars - 3] + "..."

    item_budget = max_chars - len(prefix) - 1  # newline separator
    n_files = max(1, len(dump_entries))
    # Adapt snippet width so larger batches fit cleanly in the budget.
    if n_files <= 8:
        snip_len = 80
    elif n_files <= 20:
        snip_len = 48
    else:
        snip_len = 24

    index_lines: list[str] = []
    used = 0
    for idx, entry in enumerate(dump_entries):
        cpath = str(entry.get("path") or "")
        base = posixpath.basename(cpath) or cpath
        err = entry.get("error")
        pages: list[dict[str, Any]] = entry.get("pages") or []
        if err and not pages:
            line = f"- {base}: ERROR ({str(err)[:60]})"
        else:
            cb_total = sum(int(p.get("checkboxes") or 0) for p in pages)
            has_red = any(bool(p.get("red_stamp")) for p in pages)
            has_hw = any(bool(p.get("handwritten")) for p in pages)
            flags: list[str] = []
            if cb_total > 0:
                flags.append(f"checkboxes={cb_total}")
            if has_red:
                flags.append("RED_STAMP")
            if has_hw:
                flags.append("HANDWRITTEN")
            meta = f"{len(pages)}p" + (f", {', '.join(flags)}" if flags else "")
            first_txt = next((str(p.get("text") or "") for p in pages if str(p.get("text") or "").strip()), "")
            snippet = _first_snippet(first_txt, max_len=snip_len)
            line = f"- {base} ({meta}): {snippet}"

        remaining_after = len(dump_entries) - idx - 1
        reserve_tail = 52 if remaining_after > 0 else 0
        if used + len(line) + 1 + reserve_tail > item_budget:
            omitted = len(dump_entries) - idx
            tail = f"... (+{omitted} more file(s) in {json_path})"
            if used + len(tail) + 1 <= item_budget:
                index_lines.append(tail)
            break
        index_lines.append(line)
        used += len(line) + 1

    out = prefix + ("\n" + "\n".join(index_lines) if index_lines else "")
    if len(out) > max_chars:
        out = out[: max_chars - 3] + "..."
    return out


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
        has_path = args.get("path") is not None
        has_paths = args.get("paths") is not None
        if not has_path and not has_paths:
            return None, "Error: view_image requires either 'path' or 'paths'."
        if has_path and has_paths:
            return None, "Error: view_image accepts either 'path' or 'paths', not both."
        if has_path and (not isinstance(args.get("path"), str) or not args["path"].strip()):
            return None, "Error: view_image 'path' must be a non-empty string."
        if has_paths:
            paths = args.get("paths")
            if (
                not isinstance(paths, list)
                or not paths
                or len(paths) > MAX_CONTACT_SHEET_ITEMS
                or not all(isinstance(p, str) and p.strip() for p in paths)
            ):
                return (
                    None,
                    f"Error: view_image 'paths' must be a list of 1-{MAX_CONTACT_SHEET_ITEMS} non-empty strings.",
                )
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
    elif tool_name == "inspect_pdf":
        has_path = args.get("path") is not None
        has_paths = args.get("paths") is not None
        if not has_path and not has_paths:
            return None, "Error: inspect_pdf requires either 'path' or 'paths'."
        if has_path and has_paths:
            return None, "Error: inspect_pdf accepts either 'path' or 'paths', not both."
        if has_path and (not isinstance(args.get("path"), str) or not args["path"].strip()):
            return None, "Error: inspect_pdf 'path' must be a non-empty string."
        if has_paths:
            paths = args.get("paths")
            if (
                not isinstance(paths, list)
                or not paths
                or len(paths) > MAX_PDF_BATCH_FILES
                or not all(isinstance(p, str) and p.strip() for p in paths)
            ):
                return (
                    None,
                    f"Error: inspect_pdf 'paths' must be a list of 1-{MAX_PDF_BATCH_FILES} non-empty strings.",
                )
        if "pages" in args and args["pages"] is not None:
            if not isinstance(args["pages"], str) or not args["pages"].strip():
                return None, "Error: inspect_pdf 'pages' must be a non-empty string like '1-6' or '2,5'."
        if "dpi" in args and args["dpi"] is not None:
            if not isinstance(args["dpi"], int) or isinstance(args["dpi"], bool):
                return None, "Error: inspect_pdf 'dpi' must be an integer."
        if "force_render" in args and args["force_render"] is not None:
            if not isinstance(args["force_render"], bool):
                return None, "Error: inspect_pdf 'force_render' must be a boolean."
    elif tool_name == "ocr_files":
        paths = args.get("paths")
        if (
            not isinstance(paths, list)
            or not paths
            or len(paths) > MAX_OCR_FILES_BATCH
            or not all(isinstance(p, str) and p.strip() for p in paths)
        ):
            return (
                None,
                f"Error: ocr_files 'paths' must be a list of 1-{MAX_OCR_FILES_BATCH} non-empty strings.",
            )
        if "max_pages_per_pdf" in args and args["max_pages_per_pdf"] is not None:
            mp = args["max_pages_per_pdf"]
            if not isinstance(mp, int) or isinstance(mp, bool) or mp < 1 or mp > MAX_OCR_MAX_PAGES_PER_PDF:
                return (
                    None,
                    f"Error: ocr_files 'max_pages_per_pdf' must be an integer between 1 and {MAX_OCR_MAX_PAGES_PER_PDF}.",
                )
    elif tool_name == "ocr_verify":
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            return None, "Error: ocr_verify 'path' must be a non-empty string."
        question = args.get("question")
        if not isinstance(question, str) or not question.strip():
            return None, "Error: ocr_verify 'question' must be a non-empty string."
        if "page" in args and args["page"] is not None:
            page = args["page"]
            if not isinstance(page, int) or isinstance(page, bool) or page < 1:
                return None, "Error: ocr_verify 'page' must be an integer >= 1."
        if "regions" in args and args["regions"] is not None:
            regions = args["regions"]
            if not isinstance(regions, list) or not regions or len(regions) > 4:
                return None, "Error: ocr_verify 'regions' must be a list of 1-4 [x0, y0, x1, y1] boxes."
            for idx, box in enumerate(regions, start=1):
                if (
                    not isinstance(box, list)
                    or len(box) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box)
                ):
                    return (
                        None,
                        f"Error: ocr_verify region #{idx} must be a 4-number list [x0, y0, x1, y1].",
                    )
                x0, y0, x1, y1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                if not (0.0 <= x0 < x1 <= 1000.0 and 0.0 <= y0 < y1 <= 1000.0):
                    return (
                        None,
                        f"Error: ocr_verify region #{idx} must satisfy 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000.",
                    )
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
            raw_type = act.get("type")
            atype = str(raw_type).strip().lower() if raw_type is not None else ""
            if not atype and ("key" in act or "keys" in act):
                atype = "key"
            if atype == "screenshot":
                continue
            if atype not in VALID_ACTION_TYPES and atype not in ACTION_ALIASES:
                return (
                    None,
                    f"Error: gui_act actions[{idx}] has invalid type {atype!r}. "
                    f"Allowed: {sorted(VALID_ACTION_TYPES | ACTION_ALIASES)}.",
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


def _parse_page_spec(spec: str, total_pages: int | None = None) -> list[int]:
    """Parse a 1-indexed page selection like '1-6' or '2,5,8-10' into sorted unique page numbers."""
    raw = (spec or "1-6").strip()
    if not raw:
        raise ValueError("Empty page specification.")
    pages: set[int] = set()
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"Invalid page range: {part!r}")
            lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            if lo < 1 or hi < lo:
                raise ValueError(f"Invalid page range bounds: {part!r}")
            if total_pages is not None and total_pages > 0:
                hi = min(hi, total_pages)
            else:
                hi = min(hi, lo + 50)
            for p in range(lo, hi + 1):
                pages.add(p)
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid page number: {part!r}")
            p = int(part)
            if p < 1:
                raise ValueError(f"Page number must be >= 1, got {p}")
            if total_pages is None or total_pages <= 0 or p <= total_pages:
                pages.add(p)
    return sorted(pages)


def _grid_dims(count: int) -> tuple[int, int]:
    """Return (cols, rows) for 1..9 tiles: 1->1x1, 2->2x1, 3-4->2x2, 5-6->3x2, 7-9->3x3."""
    if count <= 1:
        return 1, 1
    if count == 2:
        return 2, 1
    if count <= 4:
        return 2, 2
    if count <= 6:
        return 3, 2
    return 3, 3


def _build_contact_sheet(
    tiles: list[tuple[str, Image.Image]],
    *,
    max_side: int = DEFAULT_GRID_MAX_SIDE,
) -> Image.Image:
    """Composite 1-9 (label, image) tiles into one crisp labeled contact-sheet RGB image."""
    from PIL import ImageDraw

    if not tiles:
        raise ValueError("Cannot build contact sheet with 0 tiles.")
    max_side = max(400, min(int(max_side), 2048))
    cols, rows = _grid_dims(len(tiles))
    outer_pad = 10
    gap = 10
    banner_h = 28
    border = 2

    ratios = sorted(max(0.45, min(img.width / max(1.0, float(img.height)), 2.2)) for _, img in tiles)
    target_ratio = ratios[len(ratios) // 2]

    avail_w = max(100, max_side - 2 * outer_pad - (cols - 1) * gap)
    avail_h = max(100, max_side - 2 * outer_pad - (rows - 1) * gap - rows * banner_h)
    max_cw = avail_w / float(cols)
    max_ch = avail_h / float(rows)

    if max_cw / target_ratio <= max_ch:
        cell_w = int(max_cw)
        cell_h = max(60, int(round(cell_w / target_ratio)))
    else:
        cell_h = int(max_ch)
        cell_w = max(60, int(round(cell_h * target_ratio)))

    canvas_w = 2 * outer_pad + cols * cell_w + (cols - 1) * gap
    canvas_h = 2 * outer_pad + rows * (cell_h + banner_h) + (rows - 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (240, 242, 245))
    draw = ImageDraw.Draw(canvas)
    font = _load_label_font(15 if cell_w >= 320 else 12)

    for idx, (label, raw_tile) in enumerate(tiles[: cols * rows]):
        r = idx // cols
        c = idx % cols
        x0 = outer_pad + c * (cell_w + gap)
        y0 = outer_pad + r * (cell_h + banner_h + gap)
        x1 = x0 + cell_w
        y1 = y0 + banner_h + cell_h

        # Tile frame & white body
        draw.rectangle([x0 - border, y0 - border, x1 + border, y1 + border], fill=(75, 85, 99))
        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255))
        # Dark label banner
        draw.rectangle([x0, y0, x1, y0 + banner_h], fill=(31, 41, 55))

        clean_label = (label or f"Item {idx + 1}").strip()
        max_text_w = max(20, cell_w - 14)
        shown = clean_label
        bbox = draw.textbbox((0, 0), shown, font=font)
        if (bbox[2] - bbox[0]) > max_text_w:
            while len(shown) > 4:
                shown = shown[:-4] + "..."
                bbox = draw.textbbox((0, 0), shown, font=font)
                if (bbox[2] - bbox[0]) <= max_text_w:
                    break
        th = bbox[3] - bbox[1]
        ty = y0 + max(2, (banner_h - th) // 2 - bbox[1])
        draw.text((x0 + 7, ty), shown, fill=(255, 255, 255), font=font)

        # Convert tile to RGB over white background if transparent
        if raw_tile.mode in ("RGBA", "LA", "P"):
            rgba = raw_tile.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.split()[-1])
        elif raw_tile.mode != "RGB":
            rgb = raw_tile.convert("RGB")
        else:
            rgb = raw_tile

        tw, th_img = rgb.size
        if tw > 0 and th_img > 0:
            inner_w = max(1, cell_w - 4)
            inner_h = max(1, cell_h - 4)
            scale = min(inner_w / float(tw), inner_h / float(th_img))
            nw = max(1, int(round(tw * scale)))
            nh = max(1, int(round(th_img * scale)))
            resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            px = x0 + (cell_w - nw) // 2
            py = y0 + banner_h + (cell_h - nh) // 2
            canvas.paste(resized, (px, py))

    return canvas


def _xml_local_tag(tag: str) -> str:
    """Strip XML namespace prefix '{uri}local' -> 'local'."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _extract_xlsx_text(local_path: Path) -> tuple[str, int]:
    """Extract ALL sheets of an .xlsx/.xlsm workbook using stdlib zipfile + ElementTree.

    Returns (formatted_text, sheet_count). Preserves exact cell coordinates (e.g. C5=val)
    and formulas ([=...]) when present so column offsets are never lost.
    """
    with zipfile.ZipFile(local_path, "r") as zf:
        names = set(zf.namelist())
        if "xl/workbook.xml" not in names:
            raise ValueError("Missing xl/workbook.xml in archive")

        # 1. Shared strings table (handles both <t> and rich-text <r><t>)
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for elem in ss_root:
                if _xml_local_tag(elem.tag) == "si":
                    parts = [
                        (node.text or "")
                        for node in elem.iter()
                        if _xml_local_tag(node.tag) == "t"
                    ]
                    shared_strings.append("".join(parts))

        # 2. Relationships mapping rId -> normalized target path inside zip
        rel_targets: dict[str, str] = {}
        rels_path = "xl/_rels/workbook.xml.rels"
        if rels_path in names:
            rels_root = ET.fromstring(zf.read(rels_path))
            for rel in rels_root:
                if _xml_local_tag(rel.tag) != "Relationship":
                    continue
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "").strip()
                if not rid or not target:
                    continue
                if target.startswith("/"):
                    norm_target = posixpath.normpath(target.lstrip("/"))
                else:
                    norm_target = posixpath.normpath(posixpath.join("xl", target))
                rel_targets[rid] = norm_target

        # 3. Workbook sheet list in exact order
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets: list[tuple[str, str, str]] = []  # (name, state, zip_path)
        for elem in wb_root.iter():
            if _xml_local_tag(elem.tag) != "sheet":
                continue
            sname = elem.attrib.get("name") or f"Sheet{len(sheets) + 1}"
            state = elem.attrib.get("state", "visible")
            rid = ""
            for ak, av in elem.attrib.items():
                if _xml_local_tag(ak) == "id":
                    rid = av
                    break
            target_path = rel_targets.get(rid, "")
            if not target_path or target_path not in names:
                # Fallback by sheet index
                guess = f"xl/worksheets/sheet{len(sheets) + 1}.xml"
                if guess in names:
                    target_path = guess
            if target_path in names:
                sheets.append((sname, state, target_path))

        if not sheets:
            raise ValueError("No worksheets found in workbook")

        total_sheets = len(sheets)
        out_lines: list[str] = []
        for idx, (sname, state, spath) in enumerate(sheets, start=1):
            state_note = f" [{state}]" if state and state != "visible" else ""
            out_lines.append(f"=== Sheet {idx}/{total_sheets}: {sname}{state_note} ===")
            sh_root = ET.fromstring(zf.read(spath))
            row_count = 0
            for elem in sh_root.iter():
                if _xml_local_tag(elem.tag) != "row":
                    continue
                rnum = elem.attrib.get("r", "")
                cell_parts: list[str] = []
                for c in elem:
                    if _xml_local_tag(c.tag) != "c":
                        continue
                    ref = c.attrib.get("r", "")
                    ctype = c.attrib.get("t", "")
                    val_text = ""
                    formula_text = ""
                    is_elem = None
                    for child in c:
                        lt = _xml_local_tag(child.tag)
                        if lt == "v" and child.text is not None:
                            val_text = child.text
                        elif lt == "f" and child.text is not None:
                            formula_text = child.text
                        elif lt == "is":
                            is_elem = child

                    if ctype == "s":
                        if val_text.isdigit():
                            s_idx = int(val_text)
                            val_str = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else val_text
                        else:
                            val_str = val_text
                    elif ctype == "inlineStr" and is_elem is not None:
                        val_str = "".join(
                            (n.text or "") for n in is_elem.iter() if _xml_local_tag(n.tag) == "t"
                        )
                    elif ctype == "b":
                        val_str = "TRUE" if val_text == "1" else "FALSE"
                    else:
                        val_str = val_text

                    val_str = val_str.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
                    if not val_str and not formula_text:
                        continue
                    entry = f"{ref}={val_str}" if ref else val_str
                    if formula_text:
                        entry += f" [={formula_text}]"
                    cell_parts.append(entry)
                if cell_parts:
                    row_label = f"Row {rnum}" if rnum else "Row"
                    out_lines.append(f"{row_label}: {' | '.join(cell_parts)}")
                    row_count += 1
            if row_count == 0:
                out_lines.append("(empty sheet)")

        return "\n".join(out_lines), total_sheets


_DOCX_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_paragraph_text(p_elem: ET.Element) -> str:
    """Extract clean text from a WordprocessingML <w:p> element."""
    parts: list[str] = []
    for node in p_elem.iter():
        if node.tag == f"{_DOCX_W_NS}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_DOCX_W_NS}tab":
            parts.append("\t")
        elif node.tag in (f"{_DOCX_W_NS}br", f"{_DOCX_W_NS}cr"):
            parts.append(" ")
    return "".join(parts).strip()


def _extract_docx_text(local_path: Path) -> str:
    """Extract ALL paragraphs and tables from a .docx file in document order via stdlib."""
    with zipfile.ZipFile(local_path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Missing word/document.xml in archive")
        root = ET.fromstring(zf.read("word/document.xml"))

    body = root.find(f"{_DOCX_W_NS}body")
    if body is None:
        return ""

    lines: list[str] = []
    for child in body:
        if child.tag == f"{_DOCX_W_NS}p":
            txt = _docx_paragraph_text(child)
            if txt:
                lines.append(txt)
        elif child.tag == f"{_DOCX_W_NS}tbl":
            lines.append("--- [TABLE] ---")
            for tr in child.findall(f"{_DOCX_W_NS}tr"):
                cells: list[str] = []
                for tc in tr.findall(f"{_DOCX_W_NS}tc"):
                    p_texts = [
                        t
                        for t in (_docx_paragraph_text(p) for p in tc.findall(f"{_DOCX_W_NS}p"))
                        if t
                    ]
                    cells.append(" / ".join(p_texts))
                if any(c.strip() for c in cells):
                    lines.append(" | ".join(cells))
            lines.append("--- [/TABLE] ---")
    return "\n".join(lines)


def _binary_file_hint(path: str, size: int) -> str:
    """Return an actionable extension-tailored error hint when read_file encounters binary data."""
    ext = posixpath.splitext(path)[1].lower()
    if ext == ".pdf":
        return (
            f"Error: {path} appears to be a binary PDF ({size} bytes). "
            f"Use inspect_pdf(path={path!r}) for text + auto offline OCR, or ocr_files(paths=[...]) for batch scanned PDFs."
        )
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"):
        return (
            f"Error: {path} appears to be a binary image ({size} bytes). "
            f"Use ocr_files(paths=[{path!r}, ...]) for fast offline Vietnamese OCR (0 VLM tokens), "
            f"or view_image(path={path!r}) for handwritten forms / visual inspection."
        )
    if ext in (".xlsx", ".xls", ".xlsm"):
        return (
            f"Error: {path} appears to be a binary spreadsheet ({size} bytes). "
            "Parse it via run_shell with Python openpyxl (or zipfile + xml.etree.ElementTree reading cell refs like r='C5' if openpyxl is unavailable)."
        )
    if ext in (".docx", ".pptx", ".odt", ".ods", ".odp"):
        return (
            f"Error: {path} appears to be a binary Office document ({size} bytes). "
            "Parse it via run_shell with Python zipfile + xml.etree.ElementTree (or python-docx/openpyxl if installed)."
        )
    if ext in (".sqlite", ".sqlite3", ".db"):
        return (
            f"Error: {path} appears to be a binary SQLite database ({size} bytes). "
            "Inspect it via run_shell with sqlite3 or Python's sqlite3 module."
        )
    if ext in (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz"):
        return (
            f"Error: {path} appears to be a binary archive ({size} bytes). "
            "List/extract it via run_shell using unzip -l or tar -tf."
        )
    return f"Error: {path} appears to be a binary file ({size} bytes). Use run_shell or view_image instead."


_OUTPUT_PATH_RE = re.compile(r"/app/output/[^\s`'\"(),;:\]}]+")
_OUTPUT_DIR_RE = re.compile(r"/app/output/[^\s`'\"(),;:\]}]+/")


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


def _extract_expected_output_dirs(instruction: str) -> list[str]:
    """Extract unique concrete /app/output/<subdir>/ directory paths from task instructions."""
    seen: set[str] = set()
    dirs: list[str] = []
    for match in _OUTPUT_DIR_RE.findall(instruction or ""):
        cleaned = match.rstrip(".,:;")
        if not cleaned.endswith("/"):
            cleaned += "/"
        if cleaned == "/app/output/":
            continue
        if any(ch in cleaned for ch in ("*", "?", "<", ">", "{", "}")):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            dirs.append(cleaned)
    return dirs


async def verify_expected_outputs(environment: BaseEnvironment, instruction: str) -> tuple[bool, str]:
    """Deterministically verify /app/output/... files and subdirs named in instruction before finish."""
    expected = _extract_expected_output_paths(instruction)
    expected_dirs = _extract_expected_output_dirs(instruction)
    if not expected and not expected_dirs:
        return True, "No concrete /app/output/ file or directory paths named in instruction."

    expected_b64 = base64.b64encode(json.dumps(expected).encode("utf-8")).decode("ascii")
    dirs_b64 = base64.b64encode(json.dumps(expected_dirs).encode("utf-8")).decode("ascii")
    script = (
        f"EXPECTED_B64={shlex.quote(expected_b64)} EXPECTED_DIRS_B64={shlex.quote(dirs_b64)} python3 - <<'PY'\n"
        "import base64, csv, json, os, zipfile\n"
        "expected = json.loads(base64.b64decode(os.environ['EXPECTED_B64']).decode('utf-8'))\n"
        "expected_dirs = json.loads(base64.b64decode(os.environ.get('EXPECTED_DIRS_B64', 'W10=')).decode('utf-8'))\n"
        "errors = []\n"
        "warnings = []\n"
        "ok_items = []\n"
        "\n"
        "def find_literal_newlines(obj, loc='$'):\n"
        "    hits = []\n"
        "    if isinstance(obj, str):\n"
        "        if '\\\\n' in obj:\n"
        "            hits.append(loc)\n"
        "    elif isinstance(obj, dict):\n"
        "        for k, v in obj.items():\n"
        "            hits.extend(find_literal_newlines(v, f'{loc}.{k}'))\n"
        "    elif isinstance(obj, list):\n"
        "        for i, v in enumerate(obj[:50]):\n"
        "            hits.extend(find_literal_newlines(v, f'{loc}[{i}]'))\n"
        "    return hits\n"
        "\n"
        "REFUSED_STATUSES = {'REFUSED', 'REJECTED', 'DENIED', 'TU_CHOI', 'TỪ CHỐI'}\n"
        "REASON_KEYS = ('reason_code', 'ma_ly_do', 'ly_do')\n"
        "\n"
        "def find_missing_reason_codes(obj, loc='$'):\n"
        "    hits = []\n"
        "    if isinstance(obj, dict):\n"
        "        status_val = None\n"
        "        for sk in ('status', 'trang_thai'):\n"
        "            sv = obj.get(sk)\n"
        "            if isinstance(sv, str) and sv.strip().upper() in REFUSED_STATUSES:\n"
        "                status_val = sv.strip()\n"
        "                break\n"
        "        if status_val is not None:\n"
        "            for rk in REASON_KEYS:\n"
        "                if rk in obj:\n"
        "                    rv = obj[rk]\n"
        "                    if rv is None or (isinstance(rv, str) and not rv.strip()):\n"
        "                        hits.append((loc, status_val, rk))\n"
        "        for k, v in obj.items():\n"
        "            hits.extend(find_missing_reason_codes(v, f'{loc}.{k}'))\n"
        "    elif isinstance(obj, list):\n"
        "        for i, v in enumerate(obj[:200]):\n"
        "            hits.extend(find_missing_reason_codes(v, f'{loc}[{i}]'))\n"
        "    return hits\n"
        "\n"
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
        "                obj = json.load(f)\n"
        "            if obj == {} or obj == []:\n"
        "                errors.append(f'EMPTY_JSON: {path} (empty {type(obj).__name__})')\n"
        "                continue\n"
        "            mrc_hits = find_missing_reason_codes(obj)\n"
        "            for loc, status_val, rk in mrc_hits:\n"
        "                errors.append(f'MISSING_REASON_CODE: {path} at {loc} has status={status_val!r} with empty/null {rk}')\n"
        "            nl_hits = find_literal_newlines(obj)\n"
        "            if nl_hits:\n"
        "                sample = ', '.join(nl_hits[:3])\n"
        "                warnings.append(f'LITERAL_BACKSLASH_N: {path} contains literal \\\\n at {sample} (check escaping)')\n"
        "            if mrc_hits:\n"
        "                continue\n"
        "        elif lower.endswith('.csv'):\n"
        "            with open(path, 'r', encoding='utf-8', newline='') as f:\n"
        "                rows = [r for r in csv.reader(f) if any(cell.strip() for cell in r)]\n"
        "            if not rows:\n"
        "                errors.append(f'EMPTY_CSV: {path} (0 non-empty rows)')\n"
        "                continue\n"
        "            if len(rows) == 1:\n"
        "                errors.append(f'EMPTY_CSV: {path} (header only, 0 data rows)')\n"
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
        "for dpath in expected_dirs:\n"
        "    d = dpath.rstrip('/')\n"
        "    if not os.path.exists(d):\n"
        "        errors.append(f'MISSING_DIR: {dpath}')\n"
        "        continue\n"
        "    if not os.path.isdir(d):\n"
        "        errors.append(f'NOT_A_DIR: {dpath}')\n"
        "        continue\n"
        "    non_empty = 0\n"
        "    for root, _, files in os.walk(d):\n"
        "        for name in files:\n"
        "            fp = os.path.join(root, name)\n"
        "            try:\n"
        "                if os.path.isfile(fp) and os.path.getsize(fp) > 0:\n"
        "                    non_empty += 1\n"
        "            except OSError:\n"
        "                pass\n"
        "    if non_empty == 0:\n"
        "        errors.append(f'EMPTY_DIR: {dpath} (0 non-empty files)')\n"
        "        continue\n"
        "    ok_items.append(f'{dpath} ({non_empty} files)')\n"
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
        "extra_count = max(0, len(listing) - 40)\n"
        "print(json.dumps({'ok': len(errors) == 0, 'errors': errors, 'warnings': warnings, 'verified': ok_items, 'listing': listing[:40], 'extra_count': extra_count}))\n"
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
        warnings = data.get("warnings") or []
        verified = data.get("verified") or []
        listing = data.get("listing") or []
        extra_count = int(data.get("extra_count") or 0)
        listing_str = ", ".join(listing)
        if extra_count > 0:
            listing_str += f" (+{extra_count} more)"

        if ok:
            parts = [f"All expected outputs verified: {', '.join(verified)}."]
            if warnings:
                parts.append(f"Warnings: {'; '.join(warnings)}.")
            if listing_str:
                parts.append(f"/app/output files: {listing_str}")
            return True, " ".join(parts)

        lines = ["Output verification FAILED — fix before calling finish:"]
        for err in errors:
            lines.append(f"- {err}")
        for warn in warnings:
            lines.append(f"- WARNING: {warn}")
        if verified:
            lines.append(f"Valid: {', '.join(verified)}")
        lines.append(
            f"Current /app/output contents: {listing_str if listing_str else '(empty or missing)'}"
        )
        return False, "\n".join(lines)
    except Exception as exc:
        return False, f"Output verification error: {type(exc).__name__}: {exc}"


class ToolExecutor:
    """Executes the harness tools (6 core + optional 2 GUI) inside a Harbor Docker container."""

    def __init__(
        self,
        environment: BaseEnvironment,
        gui_mode: str = "none",
        *,
        ocr_verifier: Any | None = None,
    ) -> None:
        self._env = environment
        self._gui_mode = gui_mode
        self._gui = GuiController(environment, gui_mode) if gui_mode and gui_mode != "none" else None
        self._ocr_verifier = ocr_verifier
        self._ocr_batch_seq = 0

    async def _upload_ocr_dump(
        self,
        dump_entries: list[dict[str, Any]],
        txt_content: str,
    ) -> tuple[str, str] | None:
        """Upload structured JSON + plain-text OCR dumps to /tmp/ocr_batch_<N>.{json,txt}."""
        self._ocr_batch_seq += 1
        seq = self._ocr_batch_seq
        json_target = f"/tmp/ocr_batch_{seq}.json"
        txt_target = f"/tmp/ocr_batch_{seq}.txt"
        try:
            with tempfile.TemporaryDirectory(prefix="vnpt_ocr_up_") as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                local_json = tmp_dir / f"ocr_batch_{seq}.json"
                local_txt = tmp_dir / f"ocr_batch_{seq}.txt"
                local_json.write_text(
                    json.dumps(dump_entries, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                local_txt.write_text(txt_content, encoding="utf-8")
                await self._env.upload_file(source_path=local_json, target_path=json_target)
                await self._env.upload_file(source_path=local_txt, target_path=txt_target)
            return json_target, txt_target
        except Exception:
            return None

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
                paths = args.get("paths")
                if paths is not None:
                    default_side = DEFAULT_GRID_MAX_SIDE if len(paths) > 1 else DEFAULT_IMAGE_MAX_SIDE
                    return await self._view_images(
                        paths=paths,
                        max_side=int(args.get("max_side") or default_side),
                        crop=args.get("crop"),
                        grid=bool(args.get("grid", False)),
                    )
                return await self._view_image(
                    path=args["path"],
                    max_side=int(args.get("max_side") or DEFAULT_IMAGE_MAX_SIDE),
                    crop=args.get("crop"),
                    grid=bool(args.get("grid", False)),
                )
            if tool_name == "inspect_pdf":
                paths = args.get("paths")
                pages_arg = args.get("pages")
                pages_explicit = pages_arg is not None
                pages_str = str(pages_arg or "1-6")
                if paths is not None:
                    if len(paths) == 1:
                        return await self._inspect_pdf(
                            path=paths[0],
                            pages=pages_str,
                            dpi=int(args.get("dpi") or DEFAULT_PDF_DPI),
                            force_render=bool(args.get("force_render", False)),
                            pages_explicit=pages_explicit,
                        )
                    return await self._inspect_pdfs(
                        paths=paths,
                        pages=pages_str,
                        dpi=int(args.get("dpi") or DEFAULT_PDF_DPI),
                        force_render=bool(args.get("force_render", False)),
                        pages_explicit=pages_explicit,
                    )
                return await self._inspect_pdf(
                    path=args["path"],
                    pages=pages_str,
                    dpi=int(args.get("dpi") or DEFAULT_PDF_DPI),
                    force_render=bool(args.get("force_render", False)),
                    pages_explicit=pages_explicit,
                )
            if tool_name == "ocr_files":
                return await self._ocr_files(
                    paths=args["paths"],
                    max_pages_per_pdf=int(args.get("max_pages_per_pdf") or DEFAULT_OCR_MAX_PAGES_PER_PDF),
                )
            if tool_name == "ocr_verify":
                return await self._ocr_verify(
                    path=args["path"],
                    question=args["question"],
                    page=int(args.get("page") or 1),
                    regions=args.get("regions"),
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
        http_warn = _curl_redirect_post_warning(command)
        if http_warn:
            parts.append(http_warn)
        return ToolResult(text=truncate_middle("\n".join(parts)), is_error=(res.return_code != 0))

    async def _read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolResult:
        start = max(1, start_line)
        end = max(start, min(end_line, start + 499))

        fd, tmp_name = tempfile.mkstemp(prefix="vnpt_read_")
        os.close(fd)
        tmp_path = Path(tmp_name)
        ext = posixpath.splitext(path)[1].lower()
        header_tag = ""
        extracted_text: str | None = None
        raw: bytes = b""
        try:
            await self._env.download_file(source_path=path, target_path=tmp_path)
            raw = tmp_path.read_bytes()
            if ext in (".xlsx", ".xlsm"):
                try:
                    extracted_text, sheet_count = _extract_xlsx_text(tmp_path)
                    header_tag = f"XLSX, {sheet_count} sheet(s), "
                except Exception:
                    extracted_text = None
            elif ext == ".docx":
                try:
                    extracted_text = _extract_docx_text(tmp_path)
                    header_tag = "DOCX, "
                except Exception:
                    extracted_text = None
        except Exception as exc:
            return ToolResult(text=f"Error reading {path}: {exc}", is_error=True)
        finally:
            tmp_path.unlink(missing_ok=True)

        if extracted_text is not None:
            text = extracted_text
        else:
            if b"\x00" in raw[:4096]:
                return ToolResult(
                    text=_binary_file_hint(path, len(raw)),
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
        header = f"File: {path} ({header_tag}lines {start}-{min(end, total)} of {total})"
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

    async def _view_images(
        self,
        paths: list[str],
        max_side: int = DEFAULT_GRID_MAX_SIDE,
        crop: list[int | float] | None = None,
        grid: bool = False,
    ) -> ToolResult:
        if len(paths) == 1:
            return await self._view_image(path=paths[0], max_side=max_side, crop=crop, grid=grid)

        tmp_paths: list[Path] = []
        tiles: list[tuple[str, Image.Image]] = []
        try:
            for p in paths[:MAX_CONTACT_SHEET_ITEMS]:
                fd, tmp_name = tempfile.mkstemp(prefix="vnpt_imgs_")
                os.close(fd)
                tp = Path(tmp_name)
                tmp_paths.append(tp)
                await self._env.download_file(source_path=p, target_path=tp)
                with Image.open(tp) as raw_img:
                    img = ImageOps.exif_transpose(raw_img).copy()
                tiles.append((posixpath.basename(p) or p, img))

            sheet = _build_contact_sheet(tiles, max_side=max_side)
            data_uri, mime, nbytes = _encode_pil_image(sheet)
            cols, rows = _grid_dims(len(tiles))
            names = ", ".join(posixpath.basename(p) for p in paths[:MAX_CONTACT_SHEET_ITEMS])
            desc = (
                f"view_image(grid {cols}x{rows}, {len(tiles)} images: {names}): "
                f"sent={sheet.width}x{sheet.height}, format={mime}, bytes={nbytes}"
            )
            return ToolResult(
                text=desc,
                image_data_uri=data_uri,
                image_path=f"grid:{','.join(posixpath.basename(p) for p in paths[:MAX_CONTACT_SHEET_ITEMS])}",
            )
        except Exception as exc:
            return ToolResult(text=f"Error loading images {paths}: {exc}", is_error=True)
        finally:
            for tp in tmp_paths:
                tp.unlink(missing_ok=True)

    async def _inspect_pdf(
        self,
        path: str,
        pages: str = "1-6",
        dpi: int = DEFAULT_PDF_DPI,
        force_render: bool = False,
        pages_explicit: bool = True,
    ) -> ToolResult:
        dpi_clamped = max(80, min(int(dpi), 250))
        try:
            # Validate page syntax early before container exec.
            _parse_page_spec(pages, total_pages=None)
        except ValueError as exc:
            return ToolResult(text=f"Error: invalid inspect_pdf 'pages' argument: {exc}", is_error=True)

        # Step 1: single exec call for page count + per-page text extraction + render candidacy.
        params_b64 = base64.b64encode(
            json.dumps(
                {
                    "path": path,
                    "pages": pages,
                    "force_render": bool(force_render),
                    "min_chars": SCANNED_PAGE_MIN_CHARS,
                    "max_text_pages": MAX_PDF_TEXT_PAGES,
                    "max_render_pages": MAX_CONTACT_SHEET_ITEMS,
                }
            ).encode("utf-8")
        ).decode("ascii")
        step1_script = (
            f"PDF_PARAMS_B64={shlex.quote(params_b64)} python3 - <<'PY'\n"
            "import base64, json, os, re, shutil, subprocess, sys\n"
            "cfg = json.loads(base64.b64decode(os.environ['PDF_PARAMS_B64']).decode('utf-8'))\n"
            "path = cfg['path']\n"
            "spec = (cfg['pages'] or '1-6').strip()\n"
            "force_render = bool(cfg['force_render'])\n"
            "min_chars = int(cfg['min_chars'])\n"
            "max_text_pages = int(cfg['max_text_pages'])\n"
            "max_render_pages = int(cfg['max_render_pages'])\n"
            "\n"
            "if not os.path.exists(path):\n"
            "    print(json.dumps({'ok': False, 'error': f'File not found: {path}'}))\n"
            "    sys.exit(0)\n"
            "if not os.path.isfile(path):\n"
            "    print(json.dumps({'ok': False, 'error': f'Not a file: {path}'}))\n"
            "    sys.exit(0)\n"
            "\n"
            "size = os.path.getsize(path)\n"
            "has_pdfinfo = bool(shutil.which('pdfinfo'))\n"
            "has_pdftotext = bool(shutil.which('pdftotext'))\n"
            "has_pdftoppm = bool(shutil.which('pdftoppm'))\n"
            "\n"
            "pypdf_reader = None\n"
            "fitz_doc = None\n"
            "total_pages = None\n"
            "\n"
            "if has_pdfinfo:\n"
            "    r = subprocess.run(['pdfinfo', path], capture_output=True, text=True, timeout=15)\n"
            "    if r.returncode == 0:\n"
            "        m = re.search(r'^Pages:\\s*(\\d+)', r.stdout, re.M)\n"
            "        if m:\n"
            "            total_pages = int(m.group(1))\n"
            "\n"
            "if total_pages is None:\n"
            "    for mod in ('pypdf', 'PyPDF2'):\n"
            "        try:\n"
            "            m = __import__(mod)\n"
            "            pypdf_reader = m.PdfReader(path)\n"
            "            total_pages = len(pypdf_reader.pages)\n"
            "            break\n"
            "        except Exception:\n"
            "            pass\n"
            "\n"
            "if total_pages is None:\n"
            "    try:\n"
            "        import fitz\n"
            "        fitz_doc = fitz.open(path)\n"
            "        total_pages = len(fitz_doc)\n"
            "    except Exception:\n"
            "        pass\n"
            "\n"
            "req = set()\n"
            "for tok in spec.split(','):\n"
            "    part = tok.strip()\n"
            "    if not part:\n"
            "        continue\n"
            "    if '-' in part:\n"
            "        a, b = part.split('-', 1)\n"
            "        lo, hi = int(a.strip()), int(b.strip())\n"
            "        if total_pages is not None and total_pages > 0:\n"
            "            hi = min(hi, total_pages)\n"
            "        for p in range(max(1, lo), hi + 1):\n"
            "            req.add(p)\n"
            "    else:\n"
            "        p = int(part)\n"
            "        if p >= 1 and (total_pages is None or total_pages <= 0 or p <= total_pages):\n"
            "            req.add(p)\n"
            "\n"
            "req_sorted = sorted(req)\n"
            "truncated_text_pages = max(0, len(req_sorted) - max_text_pages)\n"
            "req_sorted = req_sorted[:max_text_pages]\n"
            "\n"
            "pdf_cache = {'reader': pypdf_reader, 'fitz': fitz_doc}\n"
            "def extract_page(p):\n"
            "    if has_pdftotext:\n"
            "        r = subprocess.run(['pdftotext', '-f', str(p), '-l', str(p), '-layout', path, '-'], capture_output=True, text=True, timeout=15)\n"
            "        if r.returncode == 0:\n"
            "            return r.stdout, 'pdftotext'\n"
            "    if pdf_cache['reader'] is None:\n"
            "        for mod in ('pypdf', 'PyPDF2'):\n"
            "            try:\n"
            "                m = __import__(mod)\n"
            "                pdf_cache['reader'] = m.PdfReader(path)\n"
            "                break\n"
            "            except Exception:\n"
            "                pass\n"
            "    if pdf_cache['reader'] is not None:\n"
            "        try:\n"
            "            return (pdf_cache['reader'].pages[p - 1].extract_text() or ''), 'pypdf'\n"
            "        except Exception:\n"
            "            pass\n"
            "    if pdf_cache['fitz'] is None:\n"
            "        try:\n"
            "            import fitz\n"
            "            pdf_cache['fitz'] = fitz.open(path)\n"
            "        except Exception:\n"
            "            pass\n"
            "    if pdf_cache['fitz'] is not None:\n"
            "        try:\n"
            "            return (pdf_cache['fitz'][p - 1].get_text() or ''), 'fitz'\n"
            "        except Exception:\n"
            "            pass\n"
            "    return '', 'none'\n"
            "\n"
            "page_texts = {}\n"
            "page_chars = {}\n"
            "scanned = []\n"
            "extractor = 'none'\n"
            "for p in req_sorted:\n"
            "    txt, ext_used = extract_page(p)\n"
            "    if extractor == 'none' and ext_used != 'none':\n"
            "        extractor = ext_used\n"
            "    non_ws = len(''.join(txt.split()))\n"
            "    page_texts[str(p)] = txt\n"
            "    page_chars[str(p)] = non_ws\n"
            "    if non_ws < min_chars:\n"
            "        scanned.append(p)\n"
            "\n"
            "has_fitz = fitz_doc is not None\n"
            "if not has_fitz:\n"
            "    try:\n"
            "        import fitz  # noqa: F401\n"
            "        has_fitz = True\n"
            "    except Exception:\n"
            "        has_fitz = False\n"
            "\n"
            "candidates = req_sorted if force_render else scanned\n"
            "render_pages = candidates[:max_render_pages]\n"
            "omitted_render = candidates[max_render_pages:]\n"
            "print(json.dumps({\n"
            "    'ok': True,\n"
            "    'size': size,\n"
            "    'total_pages': total_pages,\n"
            "    'requested_pages': req_sorted,\n"
            "    'truncated_text_pages': truncated_text_pages,\n"
            "    'page_texts': page_texts,\n"
            "    'page_chars': page_chars,\n"
            "    'scanned_pages': scanned,\n"
            "    'render_pages': render_pages,\n"
            "    'omitted_render_pages': omitted_render,\n"
            "    'extractor': extractor,\n"
            "    'has_pdftoppm': has_pdftoppm,\n"
            "    'has_fitz': has_fitz,\n"
            "}))\n"
            "PY"
        )
        res1 = await self._env.exec(command=step1_script, timeout_sec=45)
        raw_out = (res1.stdout or "").strip()
        if not raw_out:
            err = (res1.stderr or f"exit_code={res1.return_code}").strip()[:300]
            return ToolResult(text=f"Error inspecting PDF {path}: {err}", is_error=True)
        try:
            info = json.loads(raw_out.splitlines()[-1])
        except json.JSONDecodeError:
            return ToolResult(text=f"Error inspecting PDF {path}: invalid output: {raw_out[:300]}", is_error=True)
        if not info.get("ok"):
            return ToolResult(text=f"Error inspecting PDF {path}: {info.get('error', 'unknown error')}", is_error=True)

        total_pages = info.get("total_pages")
        req_pages: list[int] = info.get("requested_pages") or []
        page_texts: dict[str, str] = info.get("page_texts") or {}
        page_chars: dict[str, int] = info.get("page_chars") or {}
        scanned_pages: list[int] = info.get("scanned_pages") or []
        render_pages: list[int] = (info.get("render_pages") or [])[:MAX_CONTACT_SHEET_ITEMS]
        omitted_render: list[int] = info.get("omitted_render_pages") or []
        extractor = info.get("extractor") or "none"
        has_pdftoppm = bool(info.get("has_pdftoppm"))
        has_fitz = bool(info.get("has_fitz"))

        # Step 1.5: Auto offline CPU OCR for scanned/low-text PDFs at 0 VLM tokens.
        ocr_by_page: dict[int, OCRResult] = {}
        ocr_omitted_pages: int = 0
        if not force_render and scanned_pages and get_ocr_engine() is not None:
            all_requested_scanned = bool(req_pages) and len(scanned_pages) >= len(req_pages)
            ocr_target_pages: list[int] | None
            ocr_max_pages: int | None
            if not pages_explicit and all_requested_scanned:
                ocr_target_pages = None
                ocr_max_pages = MAX_AUTO_OCR_PDF_PAGES
            else:
                ocr_target_pages = list(scanned_pages)
                ocr_max_pages = None

            fd, tmp_pdf_name = tempfile.mkstemp(prefix="vnpt_ocr_pdf_", suffix=".pdf")
            os.close(fd)
            tmp_pdf = Path(tmp_pdf_name)
            try:
                await self._env.download_file(source_path=path, target_path=tmp_pdf)
                ocr_out = await ocr_pdf_async(
                    tmp_pdf,
                    source_label=path,
                    dpi=max(DEFAULT_OCR_PDF_DPI, dpi_clamped),
                    pages=ocr_target_pages,
                    max_pages=ocr_max_pages,
                )
                if ocr_out is not None:
                    pdf_total, ocr_page_list = ocr_out
                    if pdf_total > 0:
                        total_pages = pdf_total
                    if ocr_page_list:
                        ocr_by_page = {p: ores for p, ores in ocr_page_list}
                        req_pages = sorted(set(req_pages) | set(ocr_by_page.keys()))
                        render_pages = []
                        omitted_render = []
                        if ocr_max_pages is not None and total_pages is not None and total_pages > ocr_max_pages:
                            ocr_omitted_pages = total_pages - ocr_max_pages
            except Exception:
                # Fall back cleanly to container-side contact-sheet rendering when download/OCR fails.
                ocr_by_page = {}
            finally:
                tmp_pdf.unlink(missing_ok=True)

        header_lines = [
            f"inspect_pdf({path}): total_pages={total_pages if total_pages is not None else 'unknown'}, "
            f"size={info.get('size', '?')}B, requested={pages!r} -> {req_pages}, extractor={extractor}"
        ]
        if ocr_by_page:
            ocr_pnums = sorted(ocr_by_page.keys())
            header_lines.append(
                f"offline_cpu_ocr: pages={ocr_pnums} (0 VLM tokens; pypdfium2 + PP-OCRv5 + VietOCR)"
            )
            hw_pages = [p for p in ocr_pnums if ocr_by_page[p].is_handwritten_hint]
            red_pages = [p for p in ocr_pnums if ocr_by_page[p].has_red_stamp_hint]
            cb_pages = [
                p for p in ocr_pnums
                if ocr_by_page[p].checkbox_count > 0 or ocr_by_page[p].has_checkbox_hint
            ]
            if cb_pages:
                header_lines.append(
                    f"NOTE: ☑/☒ checkboxes detected on page(s) {cb_pages} (classified inline as ☑=checked, ☒=crossed)."
                )
            if red_pages:
                header_lines.append(f"NOTE: RED_STAMP detected on page(s) {red_pages}.")
            if hw_pages:
                header_lines.append(
                    f"WARNING: HANDWRITTEN content detected on page(s) {hw_pages} — "
                    f"call inspect_pdf(path={path!r}, pages='{','.join(str(p) for p in hw_pages)}', force_render=True) "
                    "to visually verify handwritten fields!"
                )
            if ocr_omitted_pages > 0:
                header_lines.append(
                    f"NOTE: offline OCR auto-capped at {MAX_AUTO_OCR_PDF_PAGES} pages ({ocr_omitted_pages} remaining). "
                    f"Call inspect_pdf(path={path!r}, pages='{MAX_AUTO_OCR_PDF_PAGES + 1}-{total_pages}') for remaining pages."
                )
        elif scanned_pages:
            header_lines.append(
                f"scanned/low-text pages (<{SCANNED_PAGE_MIN_CHARS} non-ws chars): {scanned_pages}"
            )
        if omitted_render:
            header_lines.append(
                f"NOTE: render capped at {MAX_CONTACT_SHEET_ITEMS} pages; omitted={omitted_render}. "
                f"Call inspect_pdf(path={path!r}, pages=...) for remaining pages."
            )
        if total_pages is not None and req_pages and max(req_pages) < total_pages:
            header_lines.append(
                f"NOTE: PDF has {total_pages} pages (last inspected: {max(req_pages)})."
            )
        if info.get("truncated_text_pages") and not ocr_by_page:
            header_lines.append(
                f"NOTE: text extraction capped at {MAX_PDF_TEXT_PAGES} pages per call."
            )

        body_blocks: list[str] = []
        raw_texts: dict[int, str] = {}
        for p in req_pages:
            if p in ocr_by_page:
                raw_texts[p] = (ocr_by_page[p].full_text or "").strip()
            else:
                raw_texts[p] = (page_texts.get(str(p)) or "").strip()
        total_raw_len = sum(len(raw_texts[p]) for p in req_pages)

        # If offline OCR output exceeds inline threshold, spill full JSON + TXT to /tmp/ocr_batch_<N>
        # and return a compact <=2500-char index to prevent TPM 429 storms.
        if ocr_by_page and total_raw_len > OCR_INLINE_MAX_CHARS:
            dump_pages: list[dict[str, Any]] = []
            txt_parts = list(header_lines) + [""]
            for p in req_pages:
                txt = raw_texts[p]
                if p in ocr_by_page:
                    ores = ocr_by_page[p]
                    flags = _format_ocr_flags(ores)
                    flag_note = f", {', '.join(flags)}" if flags else ""
                    dump_pages.append(
                        {
                            "page": p,
                            "text": txt,
                            "checkboxes": ores.checkbox_count,
                            "red_stamp": bool(ores.has_red_stamp_hint),
                            "handwritten": bool(ores.is_handwritten_hint),
                        }
                    )
                    txt_parts.append(f"--- Page {p} [SCANNED -> OFFLINE OCR{flag_note}] ---\n{txt}")
                else:
                    dump_pages.append(
                        {
                            "page": p,
                            "text": txt,
                            "checkboxes": 0,
                            "red_stamp": False,
                            "handwritten": False,
                        }
                    )
                    txt_parts.append(f"--- Page {p} ---\n{txt}")
            dump_entries = [{"path": path, "pages": dump_pages}]
            uploaded = await self._upload_ocr_dump(dump_entries, "\n".join(txt_parts))
            if uploaded is not None:
                json_path, txt_path = uploaded
                compact = _build_compact_ocr_index(header_lines, dump_entries, json_path, txt_path)
                return ToolResult(text=compact, image_data_uri=None)

        max_out_limit = MAX_OCR_OUTPUT_CHARS if ocr_by_page else MAX_PDF_TEXT_OUTPUT_CHARS
        text_budget = max_out_limit - 1200
        truncated_pages: list[int] = []

        if total_raw_len <= text_budget:
            for p in req_pages:
                txt = raw_texts[p]
                if p in ocr_by_page:
                    flags = _format_ocr_flags(ocr_by_page[p])
                    flag_note = f", {', '.join(flags)}" if flags else ""
                    tag = f"[SCANNED -> OFFLINE OCR{flag_note}]"
                    preview = txt if txt else "(no text detected by offline OCR)"
                else:
                    nchars = int(page_chars.get(str(p), 0))
                    if nchars < SCANNED_PAGE_MIN_CHARS:
                        tag = "[SCANNED/LOW-TEXT]"
                        preview = txt if txt else "(no extractable text)"
                    else:
                        tag = f"[{nchars} non-ws chars]"
                        preview = txt
                body_blocks.append(f"--- Page {p} {tag} ---\n{preview}")
        else:
            non_empty_pages = [
                p
                for p in req_pages
                if (p in ocr_by_page and bool(raw_texts[p]))
                or int(page_chars.get(str(p), 0)) >= SCANNED_PAGE_MIN_CHARS
            ]
            non_empty_total = sum(len(raw_texts[p]) for p in non_empty_pages)
            for p in req_pages:
                txt = raw_texts[p]
                if p in ocr_by_page:
                    flags = _format_ocr_flags(ocr_by_page[p])
                    flag_note = f", {', '.join(flags)}" if flags else ""
                    tag = f"[SCANNED -> OFFLINE OCR{flag_note}]"
                    share = int(text_budget * (len(txt) / max(1, non_empty_total)))
                    limit = max(600, share)
                    if not txt:
                        preview = "(no text detected by offline OCR)"
                    elif len(txt) > limit:
                        preview = truncate_middle(txt, limit=limit)
                        truncated_pages.append(p)
                    else:
                        preview = txt
                else:
                    nchars = int(page_chars.get(str(p), 0))
                    if nchars < SCANNED_PAGE_MIN_CHARS:
                        tag = "[SCANNED/LOW-TEXT]"
                        preview = truncate_middle(txt, limit=250) if txt else "(no extractable text)"
                        if len(txt) > 250:
                            truncated_pages.append(p)
                    else:
                        share = int(text_budget * (len(txt) / max(1, non_empty_total)))
                        limit = max(800, share)
                        tag = f"[{nchars} non-ws chars]"
                        if len(txt) > limit:
                            preview = truncate_middle(txt, limit=limit)
                            truncated_pages.append(p)
                        else:
                            preview = txt
                body_blocks.append(f"--- Page {p} {tag} ---\n{preview}")

        if truncated_pages:
            header_lines.append(
                f"WARNING: PDF text truncated on page(s) {truncated_pages} — "
                f"re-call inspect_pdf(path={path!r}, pages=\"<p>\") to read full text without missing clauses!"
            )

        # Step 2: render scanned (or forced) pages up to 6 and build one labeled contact sheet.
        image_data_uri: str | None = None
        if render_pages:
            if not has_pdftoppm and not has_fitz:
                header_lines.append(
                    "WARNING: neither pdftoppm nor PyMuPDF (fitz) available in container; cannot render scanned pages."
                )
            else:
                render_params_b64 = base64.b64encode(
                    json.dumps(
                        {
                            "path": path,
                            "render_pages": render_pages,
                            "dpi": dpi_clamped,
                            "use_pdftoppm": has_pdftoppm,
                        }
                    ).encode("utf-8")
                ).decode("ascii")
                step2_script = (
                    f"PDF_RENDER_B64={shlex.quote(render_params_b64)} python3 - <<'PY'\n"
                    "import base64, json, os, shutil, subprocess, sys, tempfile\n"
                    "cfg = json.loads(base64.b64decode(os.environ['PDF_RENDER_B64']).decode('utf-8'))\n"
                    "path = cfg['path']\n"
                    "pages = [int(p) for p in cfg['render_pages']][:6]\n"
                    "dpi = int(cfg['dpi'])\n"
                    "use_pdftoppm = bool(cfg['use_pdftoppm'])\n"
                    "tmp_dir = tempfile.mkdtemp(prefix='_harness_pdf_')\n"
                    "files = {}\n"
                    "errs = []\n"
                    "if use_pdftoppm:\n"
                    "    for p in pages:\n"
                    "        prefix = os.path.join(tmp_dir, f'page_{p}')\n"
                    "        r = subprocess.run(\n"
                    "            ['pdftoppm', '-png', '-r', str(dpi), '-f', str(p), '-l', str(p), '-singlefile', path, prefix],\n"
                    "            capture_output=True, text=True, timeout=30\n"
                    "        )\n"
                    "        out_png = prefix + '.png'\n"
                    "        if r.returncode == 0 and os.path.isfile(out_png):\n"
                    "            files[str(p)] = out_png\n"
                    "        else:\n"
                    "            errs.append(f'p{p}: {(r.stderr or r.stdout).strip()[:120]}')\n"
                    "else:\n"
                    "    try:\n"
                    "        import fitz\n"
                    "        doc = fitz.open(path)\n"
                    "        zoom = dpi / 72.0\n"
                    "        mat = fitz.Matrix(zoom, zoom)\n"
                    "        for p in pages:\n"
                    "            out_png = os.path.join(tmp_dir, f'page_{p}.png')\n"
                    "            pix = doc[p - 1].get_pixmap(matrix=mat)\n"
                    "            pix.save(out_png)\n"
                    "            files[str(p)] = out_png\n"
                    "    except Exception as exc:\n"
                    "        errs.append(str(exc))\n"
                    "print(json.dumps({'tmp_dir': tmp_dir, 'files': files, 'errors': errs}))\n"
                    "PY"
                )
                res2 = await self._env.exec(command=step2_script, timeout_sec=60)
                remote_tmp_dir = ""
                host_tmps: list[Path] = []
                try:
                    r2_out = (res2.stdout or "").strip()
                    r2_data = json.loads(r2_out.splitlines()[-1]) if r2_out else {}
                    remote_tmp_dir = str(r2_data.get("tmp_dir") or "")
                    rendered_files: dict[str, str] = r2_data.get("files") or {}
                    render_errs: list[str] = r2_data.get("errors") or []
                    if render_errs:
                        header_lines.append(f"render_warnings: {'; '.join(render_errs)}")

                    tiles: list[tuple[str, Image.Image]] = []
                    for p in render_pages:
                        remote_png = rendered_files.get(str(p))
                        if not remote_png:
                            continue
                        fd, tmp_name = tempfile.mkstemp(prefix=f"vnpt_pdf_p{p}_", suffix=".png")
                        os.close(fd)
                        tp = Path(tmp_name)
                        host_tmps.append(tp)
                        await self._env.download_file(source_path=remote_png, target_path=tp)
                        with Image.open(tp) as raw_img:
                            tiles.append((f"Page {p}", ImageOps.exif_transpose(raw_img).copy()))

                    if tiles:
                        sheet_max = DEFAULT_IMAGE_MAX_SIDE if len(tiles) == 1 else DEFAULT_GRID_MAX_SIDE
                        sheet = _build_contact_sheet(tiles, max_side=sheet_max)
                        image_data_uri, mime, nbytes = _encode_pil_image(sheet)
                        cols, rows = _grid_dims(len(tiles))
                        rendered_nums = [int(lbl.split()[-1]) for lbl, _ in tiles]
                        header_lines.append(
                            f"rendered_contact_sheet: pages={rendered_nums}, layout={cols}x{rows}, "
                            f"dpi={dpi_clamped}, sent={sheet.width}x{sheet.height}, format={mime}, bytes={nbytes}"
                        )
                except Exception as exc:
                    header_lines.append(f"render_error: {type(exc).__name__}: {exc}")
                finally:
                    for tp in host_tmps:
                        tp.unlink(missing_ok=True)
                    if remote_tmp_dir:
                        await self._env.exec(
                            command=f"rm -rf {shlex.quote(remote_tmp_dir)}",
                            timeout_sec=10,
                        )

        full_text = truncate_middle(
            "\n".join(header_lines + [""] + body_blocks),
            limit=max_out_limit,
        )
        return ToolResult(
            text=full_text,
            image_data_uri=image_data_uri,
            image_path=path if image_data_uri else None,
        )

    async def _inspect_pdfs(
        self,
        paths: list[str],
        pages: str = "1-6",
        dpi: int = DEFAULT_PDF_DPI,
        force_render: bool = False,
        pages_explicit: bool = True,
    ) -> ToolResult:
        """Batch-inspect 2-6 PDFs in one exec call; auto-OCR scanned PDFs offline or render 3x3 grid."""
        batch_paths = list(paths[:MAX_PDF_BATCH_FILES])
        if len(batch_paths) == 1:
            return await self._inspect_pdf(
                path=batch_paths[0],
                pages=pages,
                dpi=dpi,
                force_render=force_render,
                pages_explicit=pages_explicit,
            )

        dpi_clamped = max(80, min(int(dpi), 250))
        try:
            _parse_page_spec(pages, total_pages=None)
        except ValueError as exc:
            return ToolResult(text=f"Error: invalid inspect_pdf 'pages' argument: {exc}", is_error=True)

        # Step 1: extract page counts & text for ALL PDFs in one container exec call.
        params_b64 = base64.b64encode(
            json.dumps(
                {
                    "paths": batch_paths,
                    "pages": pages,
                    "force_render": bool(force_render),
                    "min_chars": SCANNED_PAGE_MIN_CHARS,
                    "max_text_pages": MAX_PDF_TEXT_PAGES,
                    "max_render_tiles": MAX_PDF_BATCH_TILES,
                }
            ).encode("utf-8")
        ).decode("ascii")
        step1_script = (
            f"PDF_BATCH_B64={shlex.quote(params_b64)} python3 - <<'PY'\n"
            "import base64, json, os, re, shutil, subprocess\n"
            "cfg = json.loads(base64.b64decode(os.environ['PDF_BATCH_B64']).decode('utf-8'))\n"
            "paths = cfg['paths']\n"
            "spec = (cfg['pages'] or '1-6').strip()\n"
            "force_render = bool(cfg['force_render'])\n"
            "min_chars = int(cfg['min_chars'])\n"
            "max_text_pages = int(cfg['max_text_pages'])\n"
            "max_render_tiles = int(cfg['max_render_tiles'])\n"
            "\n"
            "has_pdfinfo = bool(shutil.which('pdfinfo'))\n"
            "has_pdftotext = bool(shutil.which('pdftotext'))\n"
            "has_pdftoppm = bool(shutil.which('pdftoppm'))\n"
            "has_fitz = False\n"
            "try:\n"
            "    import fitz  # noqa: F401\n"
            "    has_fitz = True\n"
            "except Exception:\n"
            "    pass\n"
            "\n"
            "def parse_req(total_pages):\n"
            "    req = set()\n"
            "    for tok in spec.split(','):\n"
            "        part = tok.strip()\n"
            "        if not part:\n"
            "            continue\n"
            "        if '-' in part:\n"
            "            a, b = part.split('-', 1)\n"
            "            lo, hi = int(a.strip()), int(b.strip())\n"
            "            if total_pages is not None and total_pages > 0:\n"
            "                hi = min(hi, total_pages)\n"
            "            for p in range(max(1, lo), hi + 1):\n"
            "                req.add(p)\n"
            "        else:\n"
            "            p = int(part)\n"
            "            if p >= 1 and (total_pages is None or total_pages <= 0 or p <= total_pages):\n"
            "                req.add(p)\n"
            "    return sorted(req)[:max_text_pages]\n"
            "\n"
            "docs = []\n"
            "candidate_lists = []\n"
            "for idx, path in enumerate(paths):\n"
            "    if not os.path.exists(path):\n"
            "        docs.append({'idx': idx, 'path': path, 'ok': False, 'error': f'File not found: {path}'})\n"
            "        candidate_lists.append([])\n"
            "        continue\n"
            "    if not os.path.isfile(path):\n"
            "        docs.append({'idx': idx, 'path': path, 'ok': False, 'error': f'Not a file: {path}'})\n"
            "        candidate_lists.append([])\n"
            "        continue\n"
            "    size = os.path.getsize(path)\n"
            "    total_pages = None\n"
            "    pdf_cache = {'reader': None, 'fitz': None}\n"
            "    if has_pdfinfo:\n"
            "        r = subprocess.run(['pdfinfo', path], capture_output=True, text=True, timeout=15)\n"
            "        if r.returncode == 0:\n"
            "            m = re.search(r'^Pages:\\s*(\\d+)', r.stdout, re.M)\n"
            "            if m:\n"
            "                total_pages = int(m.group(1))\n"
            "    if total_pages is None:\n"
            "        for mod in ('pypdf', 'PyPDF2'):\n"
            "            try:\n"
            "                m = __import__(mod)\n"
            "                pdf_cache['reader'] = m.PdfReader(path)\n"
            "                total_pages = len(pdf_cache['reader'].pages)\n"
            "                break\n"
            "            except Exception:\n"
            "                pass\n"
            "    if total_pages is None and has_fitz:\n"
            "        try:\n"
            "            import fitz\n"
            "            pdf_cache['fitz'] = fitz.open(path)\n"
            "            total_pages = len(pdf_cache['fitz'])\n"
            "        except Exception:\n"
            "            pass\n"
            "    req_sorted = parse_req(total_pages)\n"
            "    page_texts = {}\n"
            "    page_chars = {}\n"
            "    scanned = []\n"
            "    extractor = 'none'\n"
            "    for p in req_sorted:\n"
            "        txt, ext_used = '', 'none'\n"
            "        if has_pdftotext:\n"
            "            r = subprocess.run(['pdftotext', '-f', str(p), '-l', str(p), '-layout', path, '-'], capture_output=True, text=True, timeout=15)\n"
            "            if r.returncode == 0:\n"
            "                txt, ext_used = r.stdout, 'pdftotext'\n"
            "        if ext_used == 'none':\n"
            "            if pdf_cache['reader'] is None:\n"
            "                for mod in ('pypdf', 'PyPDF2'):\n"
            "                    try:\n"
            "                        m = __import__(mod)\n"
            "                        pdf_cache['reader'] = m.PdfReader(path)\n"
            "                        break\n"
            "                    except Exception:\n"
            "                        pass\n"
            "            if pdf_cache['reader'] is not None:\n"
            "                try:\n"
            "                    txt, ext_used = (pdf_cache['reader'].pages[p - 1].extract_text() or ''), 'pypdf'\n"
            "                except Exception:\n"
            "                    pass\n"
            "        if ext_used == 'none' and has_fitz:\n"
            "            if pdf_cache['fitz'] is None:\n"
            "                try:\n"
            "                    import fitz\n"
            "                    pdf_cache['fitz'] = fitz.open(path)\n"
            "                except Exception:\n"
            "                    pass\n"
            "            if pdf_cache['fitz'] is not None:\n"
            "                try:\n"
            "                    txt, ext_used = (pdf_cache['fitz'][p - 1].get_text() or ''), 'fitz'\n"
            "                except Exception:\n"
            "                    pass\n"
            "        if extractor == 'none' and ext_used != 'none':\n"
            "            extractor = ext_used\n"
            "        non_ws = len(''.join(txt.split()))\n"
            "        page_texts[str(p)] = txt\n"
            "        page_chars[str(p)] = non_ws\n"
            "        if non_ws < min_chars:\n"
            "            scanned.append(p)\n"
            "    cands = req_sorted if force_render else scanned\n"
            "    candidate_lists.append([(idx, path, p) for p in cands])\n"
            "    docs.append({\n"
            "        'idx': idx,\n"
            "        'path': path,\n"
            "        'ok': True,\n"
            "        'size': size,\n"
            "        'total_pages': total_pages,\n"
            "        'requested_pages': req_sorted,\n"
            "        'page_texts': page_texts,\n"
            "        'page_chars': page_chars,\n"
            "        'scanned_pages': scanned,\n"
            "        'extractor': extractor,\n"
            "    })\n"
            "\n"
            "# Round-robin across PDFs so each PDF gets page coverage before exhausting 9 tiles.\n"
            "render_queue = []\n"
            "omitted_render = []\n"
            "max_len = max((len(lst) for lst in candidate_lists), default=0)\n"
            "for round_i in range(max_len):\n"
            "    for lst in candidate_lists:\n"
            "        if round_i < len(lst):\n"
            "            item = lst[round_i]\n"
            "            if len(render_queue) < max_render_tiles:\n"
            "                render_queue.append({'idx': item[0], 'path': item[1], 'page': item[2]})\n"
            "            else:\n"
            "                omitted_render.append({'path': item[1], 'page': item[2]})\n"
            "\n"
            "print(json.dumps({\n"
            "    'docs': docs,\n"
            "    'render_queue': render_queue,\n"
            "    'omitted_render': omitted_render,\n"
            "    'has_pdftoppm': has_pdftoppm,\n"
            "    'has_fitz': has_fitz,\n"
            "}))\n"
            "PY"
        )
        res1 = await self._env.exec(command=step1_script, timeout_sec=90)
        raw_out = (res1.stdout or "").strip()
        if not raw_out:
            err = (res1.stderr or f"exit_code={res1.return_code}").strip()[:300]
            return ToolResult(text=f"Error batch-inspecting PDFs: {err}", is_error=True)
        try:
            payload = json.loads(raw_out.splitlines()[-1])
        except json.JSONDecodeError:
            return ToolResult(text=f"Error batch-inspecting PDFs: invalid output: {raw_out[:300]}", is_error=True)

        docs: list[dict[str, Any]] = payload.get("docs") or []
        render_queue: list[dict[str, Any]] = (payload.get("render_queue") or [])[:MAX_PDF_BATCH_TILES]
        omitted_render: list[dict[str, Any]] = payload.get("omitted_render") or []
        has_pdftoppm = bool(payload.get("has_pdftoppm"))
        has_fitz = bool(payload.get("has_fitz"))

        # Step 1.5: Auto offline CPU OCR for scanned PDFs in the batch at 0 VLM tokens.
        ocr_by_doc_page: dict[tuple[str, int], OCRResult] = {}
        ocr_handled_docs: set[str] = set()
        if not force_render and get_ocr_engine() is not None:
            for doc in docs:
                if not doc.get("ok"):
                    continue
                dpath = str(doc.get("path") or "")
                sc_pages: list[int] = doc.get("scanned_pages") or []
                req_p: list[int] = doc.get("requested_pages") or []
                if not sc_pages or not dpath:
                    continue
                all_sc = bool(req_p) and len(sc_pages) >= len(req_p)
                target_p = None if (not pages_explicit and all_sc) else list(sc_pages)
                max_p = MAX_AUTO_OCR_BATCH_PDF_PAGES if target_p is None else None
                fd, tmp_pdf_name = tempfile.mkstemp(prefix="vnpt_ocr_pdfb_", suffix=".pdf")
                os.close(fd)
                tmp_pdf = Path(tmp_pdf_name)
                try:
                    await self._env.download_file(source_path=dpath, target_path=tmp_pdf)
                    ocr_out = await ocr_pdf_async(
                        tmp_pdf,
                        source_label=dpath,
                        dpi=max(DEFAULT_OCR_PDF_DPI, dpi_clamped),
                        pages=target_p,
                        max_pages=max_p,
                    )
                    if ocr_out is not None:
                        pdf_total, ocr_list = ocr_out
                        if pdf_total > 0:
                            doc["total_pages"] = pdf_total
                        if ocr_list:
                            for pnum, ores in ocr_list:
                                ocr_by_doc_page[(dpath, pnum)] = ores
                            doc["requested_pages"] = sorted(set(req_p) | {p for p, _ in ocr_list})
                            ocr_handled_docs.add(dpath)
                except Exception:
                    pass
                finally:
                    tmp_pdf.unlink(missing_ok=True)

            if ocr_handled_docs:
                render_queue = [
                    it for it in render_queue if str(it.get("path") or "") not in ocr_handled_docs
                ]
                omitted_render = [
                    it for it in omitted_render if str(it.get("path") or "") not in ocr_handled_docs
                ]

        header_lines = [
            f"inspect_pdf(batch, {len(batch_paths)} PDFs, pages={pages!r}):"
        ]
        if ocr_by_doc_page:
            header_lines.append(
                f"offline_cpu_ocr: {len(ocr_handled_docs)} scanned PDF(s), {len(ocr_by_doc_page)} page(s) OCR'd offline (0 VLM tokens)."
            )
            hw_labels = [
                f"{posixpath.basename(dp)}:P{pn}"
                for (dp, pn), ores in ocr_by_doc_page.items()
                if ores.is_handwritten_hint
            ]
            red_labels = [
                f"{posixpath.basename(dp)}:P{pn}"
                for (dp, pn), ores in ocr_by_doc_page.items()
                if ores.has_red_stamp_hint
            ]
            if red_labels:
                header_lines.append(f"NOTE: RED_STAMP detected on {red_labels}.")
            if hw_labels:
                header_lines.append(
                    f"WARNING: HANDWRITTEN content detected on {hw_labels} — call inspect_pdf(..., force_render=True) or view_image to verify!"
                )
        if omitted_render:
            omit_labels = [
                f"{posixpath.basename(it['path'])}:P{it['page']}" for it in omitted_render[:12]
            ]
            more = f" (+{len(omitted_render) - 12} more)" if len(omitted_render) > 12 else ""
            header_lines.append(
                f"NOTE: batch render capped at {MAX_PDF_BATCH_TILES} tiles (3x3); omitted={omit_labels}{more}."
            )

        # Compute raw text lengths across all PDFs/pages first (no truncation under budget).
        all_entries: list[tuple[dict[str, Any], int, str, int, bool]] = []
        for doc in docs:
            if not doc.get("ok"):
                continue
            dpath = str(doc.get("path") or "")
            ptexts = doc.get("page_texts") or {}
            pchars = doc.get("page_chars") or {}
            for p in doc.get("requested_pages") or []:
                p_int = int(p)
                ores = ocr_by_doc_page.get((dpath, p_int))
                if ores is not None:
                    txt = (ores.full_text or "").strip()
                    all_entries.append((doc, p_int, txt, len(txt), True))
                else:
                    txt = (ptexts.get(str(p_int)) or "").strip()
                    nchars = int(pchars.get(str(p_int), 0))
                    all_entries.append((doc, p_int, txt, nchars, False))

        total_raw_len = sum(len(txt) for _, _, txt, _, _ in all_entries)
        # Spill batch OCR output (>=2 files or >3,500 chars) to /tmp/ocr_batch_<N>.{json,txt}
        # when no visual fallback tiles remain, returning only a compact <=2500-char index.
        if ocr_by_doc_page and not render_queue and (
            len(batch_paths) >= 2 or total_raw_len > OCR_INLINE_MAX_CHARS
        ):
            dump_entries: list[dict[str, Any]] = []
            txt_parts = list(header_lines) + [""]
            for doc in docs:
                dpath = str(doc.get("path") or "")
                base = posixpath.basename(dpath) or dpath
                if not doc.get("ok"):
                    err_msg = str(doc.get("error") or "unknown")
                    dump_entries.append({"path": dpath, "pages": [], "error": err_msg})
                    txt_parts.append(f"=== {base} ({dpath}) — ERROR: {err_msg} ===")
                    continue
                ptexts = doc.get("page_texts") or {}
                dpages: list[dict[str, Any]] = []
                txt_parts.append(f"=== {base} ({dpath}) ===")
                for p in doc.get("requested_pages") or []:
                    p_int = int(p)
                    ores = ocr_by_doc_page.get((dpath, p_int))
                    if ores is not None:
                        ptxt = (ores.full_text or "").strip()
                        flags = _format_ocr_flags(ores)
                        flag_note = f", {', '.join(flags)}" if flags else ""
                        dpages.append(
                            {
                                "page": p_int,
                                "text": ptxt,
                                "checkboxes": ores.checkbox_count,
                                "red_stamp": bool(ores.has_red_stamp_hint),
                                "handwritten": bool(ores.is_handwritten_hint),
                            }
                        )
                        txt_parts.append(f"--- {base}:P{p_int} [SCANNED -> OFFLINE OCR{flag_note}] ---\n{ptxt}")
                    else:
                        ptxt = (ptexts.get(str(p_int)) or "").strip()
                        dpages.append(
                            {
                                "page": p_int,
                                "text": ptxt,
                                "checkboxes": 0,
                                "red_stamp": False,
                                "handwritten": False,
                            }
                        )
                        txt_parts.append(f"--- {base}:P{p_int} ---\n{ptxt}")
                dump_entries.append({"path": dpath, "pages": dpages})
            uploaded = await self._upload_ocr_dump(dump_entries, "\n".join(txt_parts))
            if uploaded is not None:
                json_path, txt_path = uploaded
                compact = _build_compact_ocr_index(header_lines, dump_entries, json_path, txt_path)
                return ToolResult(text=compact, image_data_uri=None)

        max_out_limit = MAX_OCR_OUTPUT_CHARS if ocr_by_doc_page else MAX_PDF_TEXT_OUTPUT_CHARS
        text_budget = max_out_limit - 1200
        non_empty_total = sum(
            len(txt)
            for _, _, txt, nchars, is_ocr in all_entries
            if (is_ocr and bool(txt)) or nchars >= SCANNED_PAGE_MIN_CHARS
        )
        truncated_items: list[str] = []

        body_blocks: list[str] = []
        for doc in docs:
            dpath = str(doc.get("path") or "")
            base = posixpath.basename(dpath) or dpath
            if not doc.get("ok"):
                body_blocks.append(f"=== {base} ({dpath}) — ERROR: {doc.get('error', 'unknown')} ===")
                continue
            total_pages = doc.get("total_pages")
            req_pages: list[int] = doc.get("requested_pages") or []
            scanned_pages: list[int] = doc.get("scanned_pages") or []
            ptexts = doc.get("page_texts") or {}
            pchars = doc.get("page_chars") or {}
            sc_note = f", scanned={scanned_pages}" if scanned_pages else ""
            body_blocks.append(
                f"=== {base} (total_pages={total_pages if total_pages is not None else 'unknown'}, "
                f"size={doc.get('size', '?')}B, extracted={req_pages}, extractor={doc.get('extractor', 'none')}{sc_note}) ==="
            )
            for p in req_pages:
                p_int = int(p)
                ores = ocr_by_doc_page.get((dpath, p_int))
                if ores is not None:
                    txt = (ores.full_text or "").strip()
                    flags = _format_ocr_flags(ores)
                    flag_note = f", {', '.join(flags)}" if flags else ""
                    tag = f"[SCANNED -> OFFLINE OCR{flag_note}]"
                    if not txt:
                        preview = "(no text detected by offline OCR)"
                    elif total_raw_len <= text_budget:
                        preview = txt
                    else:
                        share = int(text_budget * (len(txt) / max(1, non_empty_total)))
                        limit = max(400, share)
                        if len(txt) > limit:
                            preview = truncate_middle(txt, limit=limit)
                            truncated_items.append(f"{base}:P{p_int}")
                        else:
                            preview = txt
                else:
                    txt = (ptexts.get(str(p_int)) or "").strip()
                    nchars = int(pchars.get(str(p_int), 0))
                    if nchars < SCANNED_PAGE_MIN_CHARS:
                        tag = "[SCANNED/LOW-TEXT]"
                        if txt and len(txt) > 250 and total_raw_len > text_budget:
                            preview = truncate_middle(txt, limit=250)
                            truncated_items.append(f"{base}:P{p_int}")
                        else:
                            preview = txt if txt else "(no extractable text)"
                    else:
                        tag = f"[{nchars} non-ws chars]"
                        if total_raw_len <= text_budget:
                            preview = txt
                        else:
                            share = int(text_budget * (len(txt) / max(1, non_empty_total)))
                            limit = max(400, share)
                            if len(txt) > limit:
                                preview = truncate_middle(txt, limit=limit)
                                truncated_items.append(f"{base}:P{p_int}")
                            else:
                                preview = txt
                body_blocks.append(f"--- {base}:P{p_int} {tag} ---\n{preview}")

        if truncated_items:
            header_lines.append(
                f"WARNING: PDF text truncated on {truncated_items} — "
                "re-call inspect_pdf(path=..., pages='<p>') for full untruncated text!"
            )

        # Step 2: render queued scanned/forced pages into ONE 3x3 labeled contact sheet.
        image_data_uri: str | None = None
        if render_queue:
            if not has_pdftoppm and not has_fitz:
                header_lines.append(
                    "WARNING: neither pdftoppm nor PyMuPDF (fitz) available in container; cannot render scanned pages."
                )
            else:
                render_params_b64 = base64.b64encode(
                    json.dumps(
                        {
                            "queue": render_queue,
                            "dpi": dpi_clamped,
                            "use_pdftoppm": has_pdftoppm,
                        }
                    ).encode("utf-8")
                ).decode("ascii")
                step2_script = (
                    f"PDF_BRENDER_B64={shlex.quote(render_params_b64)} python3 - <<'PY'\n"
                    "import base64, json, os, subprocess, tempfile\n"
                    "cfg = json.loads(base64.b64decode(os.environ['PDF_BRENDER_B64']).decode('utf-8'))\n"
                    "queue = cfg['queue'][:9]\n"
                    "dpi = int(cfg['dpi'])\n"
                    "use_pdftoppm = bool(cfg['use_pdftoppm'])\n"
                    "tmp_dir = tempfile.mkdtemp(prefix='_harness_pdfb_')\n"
                    "files = {}\n"
                    "errs = []\n"
                    "fitz_docs = {}\n"
                    "for qi, item in enumerate(queue):\n"
                    "    path = item['path']\n"
                    "    p = int(item['page'])\n"
                    "    key = str(qi)\n"
                    "    prefix = os.path.join(tmp_dir, f'tile_{qi}_p{p}')\n"
                    "    if use_pdftoppm:\n"
                    "        r = subprocess.run(\n"
                    "            ['pdftoppm', '-png', '-r', str(dpi), '-f', str(p), '-l', str(p), '-singlefile', path, prefix],\n"
                    "            capture_output=True, text=True, timeout=30\n"
                    "        )\n"
                    "        out_png = prefix + '.png'\n"
                    "        if r.returncode == 0 and os.path.isfile(out_png):\n"
                    "            files[key] = out_png\n"
                    "        else:\n"
                    "            errs.append(f'{os.path.basename(path)}:P{p}: {(r.stderr or r.stdout).strip()[:100]}')\n"
                    "    else:\n"
                    "        try:\n"
                    "            import fitz\n"
                    "            doc = fitz_docs.get(path)\n"
                    "            if doc is None:\n"
                    "                doc = fitz.open(path)\n"
                    "                fitz_docs[path] = doc\n"
                    "            zoom = dpi / 72.0\n"
                    "            pix = doc[p - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom))\n"
                    "            out_png = prefix + '.png'\n"
                    "            pix.save(out_png)\n"
                    "            files[key] = out_png\n"
                    "        except Exception as exc:\n"
                    "            errs.append(f'{os.path.basename(path)}:P{p}: {exc}')\n"
                    "print(json.dumps({'tmp_dir': tmp_dir, 'files': files, 'errors': errs}))\n"
                    "PY"
                )
                res2 = await self._env.exec(command=step2_script, timeout_sec=90)
                remote_tmp_dir = ""
                host_tmps: list[Path] = []
                try:
                    r2_out = (res2.stdout or "").strip()
                    r2_data = json.loads(r2_out.splitlines()[-1]) if r2_out else {}
                    remote_tmp_dir = str(r2_data.get("tmp_dir") or "")
                    rendered_files: dict[str, str] = r2_data.get("files") or {}
                    render_errs: list[str] = r2_data.get("errors") or []
                    if render_errs:
                        header_lines.append(f"render_warnings: {'; '.join(render_errs)}")

                    tiles: list[tuple[str, Image.Image]] = []
                    rendered_labels: list[str] = []
                    for qi, item in enumerate(render_queue):
                        remote_png = rendered_files.get(str(qi))
                        if not remote_png:
                            continue
                        fd, tmp_name = tempfile.mkstemp(prefix=f"vnpt_pdfb_{qi}_", suffix=".png")
                        os.close(fd)
                        tp = Path(tmp_name)
                        host_tmps.append(tp)
                        await self._env.download_file(source_path=remote_png, target_path=tp)
                        lbl = f"{posixpath.basename(item['path'])}:P{item['page']}"
                        with Image.open(tp) as raw_img:
                            tiles.append((lbl, ImageOps.exif_transpose(raw_img).copy()))
                        rendered_labels.append(lbl)

                    if tiles:
                        sheet_max = DEFAULT_IMAGE_MAX_SIDE if len(tiles) == 1 else DEFAULT_GRID_MAX_SIDE
                        sheet = _build_contact_sheet(tiles, max_side=sheet_max)
                        image_data_uri, mime, nbytes = _encode_pil_image(sheet)
                        cols, rows = _grid_dims(len(tiles))
                        header_lines.append(
                            f"rendered_contact_sheet: tiles={rendered_labels}, layout={cols}x{rows}, "
                            f"dpi={dpi_clamped}, sent={sheet.width}x{sheet.height}, format={mime}, bytes={nbytes}"
                        )
                except Exception as exc:
                    header_lines.append(f"render_error: {type(exc).__name__}: {exc}")
                finally:
                    for tp in host_tmps:
                        tp.unlink(missing_ok=True)
                    if remote_tmp_dir:
                        await self._env.exec(
                            command=f"rm -rf {shlex.quote(remote_tmp_dir)}",
                            timeout_sec=10,
                        )

        full_text = truncate_middle(
            "\n".join(header_lines + [""] + body_blocks),
            limit=max_out_limit,
        )
        grid_key = f"grid:{','.join(posixpath.basename(p) for p in batch_paths)}"
        return ToolResult(
            text=full_text,
            image_data_uri=image_data_uri,
            image_path=grid_key if image_data_uri else None,
        )

    async def _ocr_verify(
        self,
        *,
        path: str,
        question: str,
        page: int = 1,
        regions: list[list[float | int]] | None = None,
    ) -> ToolResult:
        """Run isolated blind-read OCR verification and return text-only JSON."""
        if self._ocr_verifier is None:
            return ToolResult(
                text=json.dumps(
                    {
                        "status": "disabled",
                        "path": path,
                        "page": page,
                        "question": question,
                        "vlm": None,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                is_error=True,
            )

        with tempfile.TemporaryDirectory(prefix="vnpt_ocr_verify_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            ext = posixpath.splitext(path)[1].lower()
            safe_ext = ext if ext and len(ext) <= 8 else ".bin"
            local_src = tmp_dir / f"source{safe_ext}"
            await self._env.download_file(source_path=path, target_path=local_src)

            image_path = local_src
            if ext == ".pdf":
                try:
                    rendered = await asyncio.to_thread(
                        render_pdf_pages_local,
                        local_src,
                        tmp_dir / "pages",
                        dpi=150,
                        pages=[page],
                    )
                except Exception:
                    rendered = []
                if rendered:
                    image_path = rendered[0][1]
                else:
                    # Container fallback if pypdfium2 is unavailable or fails locally.
                    remote_prefix = f"/tmp/vnpt_ocrv_{os.getpid()}_{time.monotonic_ns()}"
                    cmd = (
                        f"pdftoppm -png -r 150 -f {int(page)} -l {int(page)} "
                        f"{shlex.quote(path)} {shlex.quote(remote_prefix)} && "
                        f"ls -1 {shlex.quote(remote_prefix)}*.png 2>/dev/null | head -n 1"
                    )
                    image_path = tmp_dir / f"page_{page}.png"
                    try:
                        res = await self._env.exec(command=cmd, timeout_sec=30)
                        remote_png = (res.stdout or "").strip().splitlines()
                        if not remote_png:
                            return ToolResult(
                                text=f"Error: failed to render PDF page {page} of {path} for ocr_verify.",
                                is_error=True,
                            )
                        await self._env.download_file(
                            source_path=remote_png[0].strip(),
                            target_path=image_path,
                        )
                    finally:
                        await self._env.exec(
                            command=f"rm -f {shlex.quote(remote_prefix)}*.png",
                            timeout_sec=10,
                        )

            result = await self._ocr_verifier.verify(
                local_image_path=image_path,
                display_path=path,
                page=page,
                question=question,
                regions=regions,
            )
            return ToolResult(
                text=json.dumps(result, ensure_ascii=False, indent=2),
                image_data_uri=None,
                is_error=False,
            )

    async def _ocr_files(
        self,
        paths: list[str],
        max_pages_per_pdf: int = DEFAULT_OCR_MAX_PAGES_PER_PDF,
    ) -> ToolResult:
        """Batch-OCR 1-60 scanned PDFs and/or PNG/JPEG images offline on CPU (0 VLM tokens)."""
        engine = get_ocr_engine()
        if engine is None:
            return ToolResult(
                text=(
                    "Error: offline CPU OCR engine is unavailable (missing OCR models or disabled). "
                    "Use inspect_pdf or view_image instead."
                ),
                is_error=True,
            )

        batch_paths = list(paths[:MAX_OCR_FILES_BATCH])
        max_pages = max(1, min(int(max_pages_per_pdf), MAX_OCR_MAX_PAGES_PER_PDF))
        t0 = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix="vnpt_ocr_batch_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            dl_sem = asyncio.Semaphore(4)
            downloaded: list[tuple[int, str, Path | None, str | None]] = []

            async def _download_one(idx: int, cpath: str) -> tuple[int, str, Path | None, str | None]:
                ext = posixpath.splitext(cpath)[1].lower()
                safe_ext = ext if ext and len(ext) <= 8 else ".bin"
                local_path = tmp_dir / f"item_{idx:03d}{safe_ext}"
                async with dl_sem:
                    try:
                        await self._env.download_file(source_path=cpath, target_path=local_path)
                        return idx, cpath, local_path, None
                    except Exception as exc:
                        return idx, cpath, None, f"{type(exc).__name__}: {exc}"

            downloaded = list(
                await asyncio.gather(*(_download_one(i, p) for i, p in enumerate(batch_paths)))
            )

            def _run_batch_sync() -> list[dict[str, Any]]:
                records: list[dict[str, Any]] = [
                    {
                        "path": cpath,
                        "ok": False,
                        "error": err,
                        "is_pdf": posixpath.splitext(cpath)[1].lower() == ".pdf",
                        "total_pages": None,
                        "pages": [],  # list[tuple[int | None, OCRResult]]
                    }
                    for _, cpath, _, err in downloaded
                ]

                # Work units: (file_idx, container_path, page_num_or_none, kind, payload)
                work_units: list[tuple[int, str, int | None, str, Any]] = []
                for idx, cpath, local_path, err in downloaded:
                    if err is not None or local_path is None:
                        continue
                    ext = posixpath.splitext(cpath)[1].lower()
                    if ext == ".pdf":
                        try:
                            total_p, rendered = render_pdf_pages_bgr(
                                local_path,
                                dpi=DEFAULT_OCR_PDF_DPI,
                                max_pages=max_pages,
                            )
                            records[idx]["total_pages"] = total_p
                            if not rendered:
                                records[idx]["error"] = "PDF has 0 renderable pages"
                            else:
                                for pnum, img_bgr in rendered:
                                    work_units.append((idx, cpath, pnum, "bgr", img_bgr))
                        except Exception as exc:
                            records[idx]["error"] = f"PDF render error: {type(exc).__name__}: {exc}"
                    elif ext in _OCR_IMAGE_EXTENSIONS or not ext:
                        work_units.append((idx, cpath, None, "image", local_path))
                    else:
                        # Attempt image decode for unusual extensions; record clean error if unsupported.
                        work_units.append((idx, cpath, None, "image", local_path))

                def _exec_unit(
                    unit: tuple[int, str, int | None, str, Any],
                ) -> tuple[int, int | None, OCRResult | None, str | None]:
                    f_idx, cpath, pnum, kind, payload = unit
                    try:
                        if kind == "bgr":
                            res = engine.ocr_bgr(payload, source_label=f"{cpath}#page={pnum}")
                        else:
                            res = engine.ocr_image(payload, source_label=cpath)
                        return f_idx, pnum, res, None
                    except Exception as exc:
                        return f_idx, pnum, None, f"{type(exc).__name__}: {exc}"

                if work_units:
                    workers = min(resolve_ocr_workers(), len(work_units))
                    if workers <= 1 or len(work_units) == 1:
                        unit_results = [_exec_unit(u) for u in work_units]
                    else:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                            unit_results = list(pool.map(_exec_unit, work_units))

                    for f_idx, pnum, ores, uerr in unit_results:
                        rec = records[f_idx]
                        if uerr is not None or ores is None:
                            if not rec["error"]:
                                rec["error"] = uerr or "OCR failed"
                        else:
                            rec["pages"].append((pnum, ores))

                for rec in records:
                    if rec["pages"]:
                        rec["pages"].sort(key=lambda t: (t[0] or 0))
                        rec["ok"] = True
                return records

            records = await asyncio.to_thread(_run_batch_sync)

        elapsed = time.perf_counter() - t0
        ok_files = sum(1 for r in records if r["ok"])
        total_units = sum(len(r["pages"]) for r in records)

        hw_refs: list[str] = []
        red_refs: list[str] = []
        cb_refs: list[str] = []
        capped_pdfs: list[str] = []

        for rec in records:
            base = posixpath.basename(rec["path"]) or rec["path"]
            tp = rec.get("total_pages")
            if rec["is_pdf"] and tp is not None and tp > max_pages:
                capped_pdfs.append(f"{base} ({max_pages}/{tp}p)")
            for pnum, ores in rec["pages"]:
                ref = f"{base}:P{pnum}" if pnum is not None else base
                if ores.is_handwritten_hint:
                    hw_refs.append(ref)
                if ores.has_red_stamp_hint:
                    red_refs.append(ref)
                if ores.checkbox_count > 0 or ores.has_checkbox_hint:
                    cb_refs.append(ref)

        header_lines = [
            f"ocr_files({ok_files}/{len(batch_paths)} files OK, {total_units} pages/images OCR'd offline, "
            f"0 VLM tokens, {elapsed:.2f}s):"
        ]
        if cb_refs:
            shown = ", ".join(cb_refs[:20]) + (f" (+{len(cb_refs) - 20} more)" if len(cb_refs) > 20 else "")
            header_lines.append(
                f"NOTE: ☑/☒ checkboxes detected on: {shown} (classified inline as ☑=checked, ☒=crossed)."
            )
        if red_refs:
            shown = ", ".join(red_refs[:20]) + (f" (+{len(red_refs) - 20} more)" if len(red_refs) > 20 else "")
            header_lines.append(f"NOTE: RED_STAMP detected on: {shown}.")
        if hw_refs:
            shown = ", ".join(hw_refs[:20]) + (f" (+{len(hw_refs) - 20} more)" if len(hw_refs) > 20 else "")
            header_lines.append(
                f"WARNING: HANDWRITTEN form(s) detected: {shown} — call view_image on these files to verify cursive fields/amounts!"
            )
        if capped_pdfs:
            header_lines.append(
                f"NOTE: max_pages_per_pdf={max_pages} capped: {', '.join(capped_pdfs[:15])}."
            )
        header_lines.append(
            "TIP: Offline CPU OCR is accurate for printed Vietnamese & ☑/☒ checkboxes. "
            "Use view_image ONLY on handwritten forms or to double-check narrow SL quantity digits on target receipts."
        )

        # Allocate character budget proportionally across all OCR'd units so no file is dropped silently.
        all_texts = [
            (ores.full_text or "").strip()
            for rec in records
            for _, ores in rec["pages"]
        ]
        total_raw_len = sum(len(t) for t in all_texts)

        # For multi-file batches (>=2 files) or large OCR output (>3,500 chars), upload the full
        # structured JSON + plain-text dump to /tmp/ocr_batch_<N>.{json,txt} and return a compact
        # <=2,500-char index so chat history never bloats into TPM 429 storms.
        if ok_files > 0 and (len(batch_paths) >= 2 or total_raw_len > OCR_INLINE_MAX_CHARS):
            dump_entries: list[dict[str, Any]] = []
            txt_parts = list(header_lines) + [""]
            for rec in records:
                cpath = rec["path"]
                base = posixpath.basename(cpath) or cpath
                if not rec["ok"]:
                    err_msg = str(rec.get("error") or "unknown")
                    dump_entries.append({"path": cpath, "pages": [], "error": err_msg})
                    txt_parts.append(f"=== {base} ({cpath}) — ERROR: {err_msg} ===")
                    continue
                dpages: list[dict[str, Any]] = []
                txt_parts.append(f"=== {base} ({cpath}) ===")
                for pnum, ores in rec["pages"]:
                    ptxt = (ores.full_text or "").strip()
                    p_idx = pnum if pnum is not None else 1
                    flags = _format_ocr_flags(ores)
                    flag_note = f" [{', '.join(flags)}]" if flags else ""
                    dpages.append(
                        {
                            "page": p_idx,
                            "text": ptxt,
                            "checkboxes": ores.checkbox_count,
                            "red_stamp": bool(ores.has_red_stamp_hint),
                            "handwritten": bool(ores.is_handwritten_hint),
                        }
                    )
                    if pnum is not None:
                        txt_parts.append(f"--- {base}:P{pnum}{flag_note} ---\n{ptxt}")
                    else:
                        txt_parts.append(f"--- {base}{flag_note} ---\n{ptxt}")
                dump_entries.append({"path": cpath, "pages": dpages})
            uploaded = await self._upload_ocr_dump(dump_entries, "\n".join(txt_parts))
            if uploaded is not None:
                json_path, txt_path = uploaded
                compact = _build_compact_ocr_index(header_lines, dump_entries, json_path, txt_path)
                return ToolResult(
                    text=compact,
                    image_data_uri=None,
                    is_error=(ok_files == 0),
                )

        text_budget = MAX_OCR_OUTPUT_CHARS - 1600
        truncated_refs: list[str] = []

        body_blocks: list[str] = []
        for rec in records:
            cpath = rec["path"]
            base = posixpath.basename(cpath) or cpath
            if not rec["ok"]:
                body_blocks.append(f"=== {base} ({cpath}) — ERROR: {rec.get('error', 'unknown')} ===")
                continue
            if rec["is_pdf"]:
                tp = rec.get("total_pages")
                body_blocks.append(
                    f"=== {base} ({cpath}, pdf, {len(rec['pages'])}/{tp if tp is not None else '?'} page(s)) ==="
                )
            else:
                body_blocks.append(f"=== {base} ({cpath}, image) ===")

            for pnum, ores in rec["pages"]:
                txt = (ores.full_text or "").strip()
                flags = _format_ocr_flags(ores)
                flag_note = f" [{', '.join(flags)}]" if flags else ""
                ref = f"{base}:P{pnum}" if pnum is not None else base
                if not txt:
                    preview = "(no text detected)"
                elif total_raw_len <= text_budget:
                    preview = txt
                else:
                    share = int(text_budget * (len(txt) / max(1, total_raw_len)))
                    limit = max(320, share)
                    if len(txt) > limit:
                        preview = truncate_middle(txt, limit=limit)
                        truncated_refs.append(ref)
                    else:
                        preview = txt
                if pnum is not None:
                    body_blocks.append(f"--- {base}:P{pnum}{flag_note} ---\n{preview}")
                else:
                    body_blocks.append(f"--- {base}{flag_note} ---\n{preview}")

        if truncated_refs:
            shown = ", ".join(truncated_refs[:15]) + (
                f" (+{len(truncated_refs) - 15} more)" if len(truncated_refs) > 15 else ""
            )
            header_lines.append(
                f"WARNING: OCR text truncated on {shown} — re-call ocr_files on a smaller subset for full text."
            )

        full_text = truncate_middle(
            "\n".join(header_lines + [""] + body_blocks),
            limit=MAX_OCR_OUTPUT_CHARS,
        )
        return ToolResult(
            text=full_text,
            image_data_uri=None,
            is_error=(ok_files == 0),
        )
