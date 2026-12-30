"""Minimal general-purpose tools executed strictly through Harbor's BaseEnvironment."""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import fnmatch
import hashlib
import io
import json
import logging
import os
import posixpath
import re
import shlex
import tempfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.environments.base import BaseEnvironment
from PIL import Image, ImageOps

from .gui import (
    ACTION_ALIASES,
    DEFAULT_GUI_MAX_SIDE,
    MAX_ACTIONS_PER_CALL,
    VALID_ACTION_TYPES,
    GuiController,
    InvalidCropError,
    _encode_pil_image,
    _load_label_font,
    apply_safe_crop,
    draw_coordinate_grid,
    ensure_safe_image_geometry,
)
from .ocr import (
    OCRResult,
    _PDFIUM_LOCK,
    get_ocr_engine,
    is_ocr_available,
    ocr_pdf_async,
    render_pdf_pages_bgr,
    resolve_ocr_workers,
)

if TYPE_CHECKING:
    from .probe import EnvProbe

MAX_TEXT_OUTPUT_CHARS = 6_000
MAX_PDF_TEXT_OUTPUT_CHARS = 12_000
MAX_OCR_OUTPUT_CHARS = 36_000
OCR_INLINE_MAX_CHARS = 3_500
OCR_COMPACT_INDEX_MAX_CHARS = 2_500
MAX_STDERR_CHARS = 2_000
MAX_PNG_BYTES = 300_000
DEFAULT_IMAGE_MAX_SIDE = 1024
DEFAULT_GRID_MAX_SIDE = 1600
MAX_OCR_PAGE_CACHE_ENTRIES = 500
MAX_CONTACT_SHEET_ITEMS = 6
MAX_PDF_RENDER_PAGES = 16
MAX_PDF_BATCH_FILES = 16
MAX_PDF_BATCH_TILES = 16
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
_OCR_SUPPORTED_EXTENSIONS: frozenset[str] = _OCR_IMAGE_EXTENSIONS | {".pdf"}
_OCR_NON_VISUAL_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".csv",
        ".tsv",
        ".json",
        ".jsonl",
        ".xml",
        ".html",
        ".htm",
        ".log",
        ".yaml",
        ".yml",
        ".py",
        ".sh",
        ".docx",
        ".xlsx",
        ".xlsm",
    }
)
_GUI_DESKTOP_API_SHELL_RE = re.compile(
    r"(?:\b(?:curl|wget)\b|\burllib\b|\brequests\b|\bhttp_get\b|\bhttp_post\b|\bhttpx\b)"
    r"[^\n]*(?:gui\.local\s*:\s*8000|(?:localhost|127\.0\.0\.1)\s*:\s*8000/v1/)",
    re.IGNORECASE,
)
_GUI_DESKTOP_LOCAL_URL_RE = re.compile(
    r"(?:\b(?:curl|wget)\b|\burllib\b|\brequests\b|\bhttp_get\b|\bhttp_post\b|\bhttpx\b)"
    r"[^\n]*https?://[A-Za-z0-9_.-]+\.local\b",
    re.IGNORECASE,
)
_GUI_DESKTOP_NET_ERR_HINTS: tuple[str, ...] = (
    "could not resolve host",
    "connection refused",
    "name or service not known",
    "failed to connect",
    "cannot open",
    "temporary failure in name resolution",
    "no such file or directory",
)


def _is_gui_desktop_api_shell_call(command: str) -> bool:
    """Return True if a shell command calls the gui.local:8000 desktop wrapper API directly."""
    return bool(command and _GUI_DESKTOP_API_SHELL_RE.search(command))


_SQLITE_USAGE_RE = re.compile(
    r"(?:\bsqlite3\b|\bimport\s+sqlite3\b|\bfrom\s+sqlite3\b|\bsqlite3\.connect\b)",
    re.IGNORECASE,
)
_DB_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(/[A-Za-z0-9_./-]+\.(?:sqlite3?|db)|[A-Za-z0-9_./-]+\.(?:sqlite3?|db))(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _is_allowed_gui_db_path(raw_path: str) -> bool:
    if not raw_path.startswith("/"):
        return False
    norm = posixpath.normpath(raw_path)
    return norm.startswith("/app/files/") or norm.startswith("/tmp/")


def _is_gui_db_bypass_command(command: str) -> bool:
    """Return True if a GUI-task shell command accesses SQLite/DB files outside /app/files/ and /tmp/."""
    if not command:
        return False
    uses_sqlite = bool(_SQLITE_USAGE_RE.search(command))
    db_paths = _DB_FILE_PATH_RE.findall(command)
    if not uses_sqlite and not db_paths:
        return False
    if db_paths:
        return any(not _is_allowed_gui_db_path(p) for p in db_paths)
    # Bare sqlite3 invocation without any explicitly allowed /app/files/ or /tmp/ DB path.
    return True


def _gui_desktop_local_curl_hint(command: str, return_code: int, stdout: str, stderr: str) -> str:
    """Return a concise hint when gui_desktop run_shell tries to curl/fetch a *.local browser app."""
    if not command or not _GUI_DESKTOP_LOCAL_URL_RE.search(command):
        return ""
    combined_l = f"{stdout}\n{stderr}".lower()
    is_curl_or_wget = bool(re.search(r"\b(?:curl|wget)\b", command, re.IGNORECASE))
    has_net_err = any(h in combined_l for h in _GUI_DESKTOP_NET_ERR_HINTS)
    if return_code != 0 or has_net_err or (is_curl_or_wget and not (stdout or "").strip()):
        return (
            "[gui_desktop hint: Browser web apps (*.local) run in the isolated desktop container and are "
            "NOT reachable from run_shell. Read and interact with them exclusively inside Chromium using "
            "gui_screenshot / gui_act — do NOT retry curl/wget against *.local.]"
        )
    return ""

IMAGE_TRANSCRIBE_REMINDER = (
    "\n[Transcribe reminder: Transcribe ALL key text, dates, numbers, and ☑/☒ marks "
    "from this image into your reply or /tmp/facts.md now — images drop from context after 2 turns.]"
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
            "description": "Run a bash command in the container (Python, curl, PDF/Excel tools).",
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
                "Inspect 1 PNG/JPEG/PDF file ('path') or composite 2-6 images/PDFs ('paths') into one labeled "
                "contact-sheet grid. Accepts .pdf directly (renders requested 'pages', default page 1). "
                "Set auto_bands=true on handwritten receipts/forms to auto-crop dense horizontal text bands "
                "without slicing off digits. Provide either 'path' or 'paths'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute image or PDF path (single item).",
                    },
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": MAX_CONTACT_SHEET_ITEMS,
                        "description": "1-6 absolute image or PDF paths (composited into one labeled grid when >1).",
                    },
                    "pages": {
                        "type": "string",
                        "description": "Optional page selection when viewing a .pdf (e.g. '1', '2', '1-3', 'last'; default '1').",
                    },
                    "max_side": {
                        "type": "integer",
                        "description": "Max width/height px (default 1024 single, 1600 grid/auto_bands).",
                    },
                    "crop": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": (
                            "Optional [x1, y1, x2, y2] crop box in ORIGINAL image pixel coordinates "
                            "(0..orig_w, 0..orig_h; single image only)."
                        ),
                    },
                    "grid": {
                        "type": "boolean",
                        "description": "Overlay original-pixel coordinate grid (default false; single image only).",
                    },
                    "auto_bands": {
                        "type": "boolean",
                        "description": "Auto-crop horizontal ink-dense text/field bands into labeled strips (ideal for handwritten receipts; single item only).",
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
                f"Inspect 1 PDF ('path') or batch-inspect 2-{MAX_PDF_BATCH_FILES} PDFs ('paths') in one call: report page counts, "
                "extract per-page text, and for scanned/image-only pages (<40 non-whitespace chars) automatically "
                "run offline CPU Hybrid OCR (PP-OCRv5_det + VietOCR INT8 printed + HTR-ConvText handwritten CTC, "
                "with inline ☑/☒ checkboxes and RED_STAMP/HANDWRITTEN flags) across "
                "all pages at 0 VLM tokens. When visual rendering is used (force_render=true or offline OCR unavailable), "
                f"auto-trims blank margins and packs up to {MAX_PDF_BATCH_TILES} labeled pages per contact sheet. "
                "Use page_filter ('1', '2', 'last', '1,last', 'all') for fast multi-PDF triage. Provide either 'path' or 'paths'."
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
                        "description": f"1-{MAX_PDF_BATCH_FILES} absolute PDF paths to inspect in one batch call.",
                    },
                    "pages": {
                        "type": "string",
                        "description": "Page selection such as '1-6', '2,5', 'last', '1,last', or 'all' (default '1-6'; auto-expands for scanned PDFs).",
                    },
                    "page_filter": {
                        "type": "string",
                        "description": "Shorthand triage page filter resolved per PDF (e.g. '1', '2', 'last', '1,last', 'all'). Overrides default 'pages'.",
                    },
                    "dpi": {
                        "type": "integer",
                        "description": "Render DPI for scanned pages, 80-250 (default 130; offline OCR uses >=150).",
                    },
                    "force_render": {
                        "type": "boolean",
                        "description": "Visually render requested pages as a margin-trimmed VLM contact sheet instead of offline OCR (default false).",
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
                "using fast offline CPU Hybrid OCR (PP-OCRv5_det + VietOCR INT8 printed + HTR-ConvText handwritten CTC, "
                "0 VLM tokens). Returns per-file/per-page Vietnamese "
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
                                "url": {"type": "string"},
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
                        "description": (
                            "Wait 100-5000ms after actions before screenshot (default 700). "
                            "Omit when your batch already ends with a 'wait' action to avoid double sleeping."
                        ),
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


def get_tool_schemas(
    gui_mode: str = "none",
    *,
    include_ocr: bool | None = None,
) -> list[dict[str, Any]]:
    """Return core tool schemas, dynamically omitting ocr_files when offline OCR is unavailable.

    Includes GUI tools only when gui_mode != 'none'.
    """
    use_ocr = is_ocr_available() if include_ocr is None else bool(include_ocr)
    core = [
        schema
        for schema in TOOL_SCHEMAS
        if use_ocr or (schema.get("function") or {}).get("name") != "ocr_files"
    ]
    if gui_mode and gui_mode != "none":
        return core + list(GUI_TOOL_SCHEMAS)
    return core


@dataclass
class ToolResult:
    """Result returned by executing a single tool call."""

    text: str
    image_data_uri: str | None = None
    image_path: str | None = None
    is_finish: bool = False
    is_error: bool = False
    screen_changed: bool | None = None
    needs_transcribe: bool = False


def normalize_container_path(path: str) -> str:
    """Strip whitespace and stray matching outer quotes ('...', \"...\", \\\"...\\\") from a path."""
    s = (path or "").strip()
    for _ in range(4):
        prev = s
        if len(s) >= 4 and (
            (s.startswith('\\"') and s.endswith('\\"'))
            or (s.startswith("\\'") and s.endswith("\\'"))
        ):
            s = s[2:-2].strip()
        elif len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'", "`"):
            s = s[1:-1].strip()
        if s == prev:
            break
    return s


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
    "view_image": {"path", "paths", "pages", "max_side", "crop", "grid", "auto_bands"},
    "inspect_pdf": {"path", "paths", "pages", "page_filter", "dpi", "force_render"},
    "ocr_files": {"paths", "max_pages_per_pdf"},
    "gui_screenshot": {"crop", "grid", "max_side"},
    "gui_act": {"actions", "wait_after_ms", "crop", "grid", "max_side"},
    "finish": {"summary"},
}

_MAIL_ENDPOINT_RE = re.compile(
    r"(?:mail\.local(?::\d+)?(?:/[^\s'\"\\)]*)?|https?://[^\s'\"\\)]*/(?:api/(?:v\d+/)?)?(?:mail|messages?|emails?)/(?:send|reply|compose)|https?://[^\s'\"\\)]*/(?:send|reply)(?:[/?#\s'\"]|$))",
    re.IGNORECASE,
)
_MAIL_POST_SIGNAL_RE = re.compile(
    r"(?:(?:-X|--request)\s*['\"]?POST|\s(?:-d|--data|--data-raw|--data-binary|--data-urlencode|-F|--form)\b|requests\.post\s*\(|http_post\s*\(|method\s*=\s*['\"]POST['\"]|\.sendmail\s*\(|\.send_message\s*\()",
    re.IGNORECASE,
)
_EMAIL_ADDR_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_MAIL_TO_FIELD_RE = re.compile(
    r"(?:['\"](?:to|recipient|to_email|nguoi_nhan)['\"]\s*[:=]\s*['\"]([^'\"]+)['\"]|"
    r"\b(?:to|recipient|to_email|nguoi_nhan)=([^&\s'\"]+))",
    re.IGNORECASE,
)
_MAIL_THREAD_FIELD_RE = re.compile(
    r"(?:['\"](?:in_reply_to|thread_id|reply_to_id|message_id|parent_id|subject|tieu_de)['\"]\s*[:=]\s*['\"]([^'\"]+)['\"]|"
    r"\b(?:in_reply_to|thread_id|reply_to_id|message_id|parent_id|subject|tieu_de)=([^&'\"]+)|"
    r"/(?:messages?|threads?|mail|emails?)/([A-Za-z0-9_-]+)/reply\b|"
    r"/reply/([A-Za-z0-9_-]+)\b)",
    re.IGNORECASE,
)
_APP_PATH_IN_CMD_RE = re.compile(r"/app/(?:files|chia_se|logs|du_lieu_cu)/[^\s'\"`,;:|&<>()\[\]{}]+")
_APP_DIR_IN_CMD_RE = re.compile(r"/app/(?:files|chia_se|logs|du_lieu_cu)(?:/[^\s'\"`,;:|&<>()\[\]{}]+)?")


def _detect_email_send_targets(command: str) -> tuple[bool, list[tuple[str, str]]]:
    """Detect whether a shell command performs a mail send/reply POST and extract (recipient, thread/subject)."""
    if not command:
        return False, []
    is_smtp = bool(re.search(r"\b(?:smtplib|sendmail|send_message|SMTP_SSL)\b|\bmail\s+-s\b", command))
    has_mail_ep = bool(_MAIL_ENDPOINT_RE.search(command))
    if not is_smtp and not has_mail_ep:
        return False, []
    if not is_smtp and not _MAIL_POST_SIGNAL_RE.search(command):
        return False, []
    # For mail.local without explicit /send or /reply, avoid flagging GETs (already filtered by POST signal)
    # and require either /send|/reply|/compose|/messages or explicit recipient/subject payload.
    if has_mail_ep and not is_smtp:
        low = command.lower()
        if not any(tok in low for tok in ("/send", "/reply", "/compose", "/messages", "/outbox", "to=", '"to"', "'to'")):
            return False, []

    recipients: list[str] = []
    for m in _MAIL_TO_FIELD_RE.finditer(command):
        raw = urllib.parse.unquote_plus((m.group(1) or m.group(2) or "").strip())
        addrs = _EMAIL_ADDR_RE.findall(raw)
        if addrs:
            for a in addrs:
                a_low = a.lower()
                if a_low not in recipients:
                    recipients.append(a_low)
        elif raw:
            r_low = raw.lower()
            if r_low not in recipients:
                recipients.append(r_low)
    if not recipients:
        for a in _EMAIL_ADDR_RE.findall(command):
            a_low = a.lower()
            if a_low not in recipients:
                recipients.append(a_low)

    threads: list[str] = []
    for m in _MAIL_THREAD_FIELD_RE.finditer(command):
        val = next((g for g in m.groups() if g), "")
        norm = re.sub(r"\s+", " ", urllib.parse.unquote_plus(val)).strip().lower()
        # Strip leading "re:" / "đính chính:" prefixes so correction emails match the original thread/subject.
        norm = re.sub(r"^(?:(?:re|fwd|fw|đính chính|dinh chinh)\s*:\s*)+", "", norm).strip()
        if norm and norm not in threads:
            threads.append(norm)

    if not recipients and not threads:
        return True, [("*", "*")]
    if not recipients:
        return True, [("*", t) for t in threads]
    if not threads:
        return True, [(r, "") for r in recipients]
    return True, [(r, t) for r in recipients for t in threads]


def _extract_shell_inspected_paths(command: str) -> tuple[set[str], set[str]]:
    """Best-effort extract literal inspected /app/... paths and glob/directory patterns from a shell command."""
    files: set[str] = set()
    patterns: set[str] = set()
    if not command:
        return files, patterns
    for match in _APP_PATH_IN_CMD_RE.findall(command):
        cleaned = match.rstrip(".,;:")
        if any(ch in cleaned for ch in ("*", "?", "[")):
            patterns.add(cleaned)
        elif "$" not in cleaned and "{" not in cleaned:
            files.add(cleaned)
    # Detect broad Python/shell directory walks over /app/files, /app/chia_se, /app/logs, /app/du_lieu_cu
    if re.search(r"\b(?:os\.walk|os\.listdir|glob\.glob|rglob|Path\(|find\s+/app/)", command):
        for dmatch in _APP_DIR_IN_CMD_RE.findall(command):
            dclean = dmatch.rstrip("/.,;:")
            if "$" not in dclean and not posixpath.splitext(dclean)[1]:
                patterns.add(f"{dclean}/*")
    return files, patterns


_HTML_TAG_RE = re.compile(r"<(?:html|table|a\s|nav|ul|div)\b", re.IGNORECASE)
_HTML_PAGINATION_RE = re.compile(
    r"(?:(?:[?&]|&amp;)(?:page|p|trang|pg)=(?:[2-9]|[1-9]\d+)\b"
    r"|(?:[?&]|&amp;)offset=[1-9]\d*\b"
    r"|/page/(?:[2-9]|[1-9]\d+)\b"
    r"|rel=[\"']?next[\"']?)",
    re.IGNORECASE,
)
_HTML_PAGE_FRAC_RE = re.compile(r"(?:Trang|Page)\s+(\d+)\s*/\s*(\d+)\b", re.IGNORECASE)


def _html_pagination_warning(stdout: str) -> str | None:
    """Warn when HTML shell output shows multi-page pagination signals."""
    if not stdout or not _HTML_TAG_RE.search(stdout):
        return None
    has_more = bool(_HTML_PAGINATION_RE.search(stdout))
    if not has_more:
        for cur_s, tot_s in _HTML_PAGE_FRAC_RE.findall(stdout):
            try:
                if int(tot_s) >= 2 and int(cur_s) < int(tot_s):
                    has_more = True
                    break
            except ValueError:
                continue
    if not has_more:
        return None
    return (
        "[System notice: HTML pagination detected (multiple pages exist) — "
        "fetch ALL pages (e.g. kh.extract_pagination_links(html, base_url=...)) "
        "before concluding any record is missing.]"
    )


_SHELL_POST_CMD_RE = re.compile(
    r"(?:-X\s*POST|--request\s+POST|\bhttp_post\b|\.post\s*\(|\bcurl\b[^\n]*(?:\s-d\s|\s--data))",
    re.IGNORECASE,
)
_HTML_POST_FORM_RE = re.compile(r"<form\b[^>]*method\s*=\s*['\"]?post['\"]?", re.IGNORECASE)
_HTML_CONFIRM_TITLE_RE = re.compile(
    r"<title[^>]*>[^<]*(?:xác nhận|xac nhan|confirm)[^<]*</title>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_HIDDEN_INPUT_RE = re.compile(r"<input\b[^>]*type\s*=\s*['\"]?hidden['\"]?", re.IGNORECASE)


def _html_2step_confirm_warning(command: str, stdout: str) -> str | None:
    """Warn when a POST command outputs an HTML 2-step confirmation form (not yet committed)."""
    if not command or not stdout:
        return None
    if not _SHELL_POST_CMD_RE.search(command):
        return None
    if not _HTML_POST_FORM_RE.search(stdout):
        return None
    out_l = stdout.lower()
    if _HTML_CONFIRM_TITLE_RE.search(stdout) or (
        "xác nhận thao tác" in out_l
        or (_HTML_HIDDEN_INPUT_RE.search(stdout) and ("xác nhận" in out_l or "confirm" in out_l))
    ):
        return (
            "WARNING: POST response contains a 2-step confirmation HTML form — the action is NOT "
            "committed yet! Parse the form with kh.parse_html(...) and submit the confirmation POST."
        )
    return None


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
    if getattr(res, "orientation_deg", 0):
        flags.append(f"rot={res.orientation_deg}°")
    if getattr(res, "tables", None):
        flags.append(f"tables={len(res.tables)}")
    return flags


def _ocr_dump_page_entry(page_num: int, text: str, ores: OCRResult | None) -> dict[str, Any]:
    """Build one page entry for /tmp/ocr_batch_<N>.json, preserving legacy keys intact."""
    if ores is None:
        return {
            "page": page_num,
            "text": text,
            "checkboxes": 0,
            "red_stamp": False,
            "handwritten": False,
        }
    entry: dict[str, Any] = {
        "page": page_num,
        "text": text,
        "checkboxes": ores.checkbox_count,
        "red_stamp": bool(ores.has_red_stamp_hint),
        "handwritten": bool(ores.is_handwritten_hint),
    }
    if hasattr(ores, "to_structured_dict"):
        sd = ores.to_structured_dict()
        if sd.get("orientation_deg"):
            entry["orientation_deg"] = sd["orientation_deg"]
        if sd.get("recognizers_used"):
            entry["recognizers"] = sd["recognizers_used"]
        if sd.get("layout_blocks"):
            entry["layout_blocks"] = sd["layout_blocks"]
        if sd.get("tables"):
            entry["tables"] = sd["tables"]
        if sd.get("key_values"):
            entry["key_values"] = sd["key_values"]
    return entry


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
    all_batch_paths: list[str] | None = None,
) -> str:
    """Build a compact <= max_chars OCR index pointing to full /tmp/ocr_batch_<N>.json/.txt."""
    top = list(header_lines)
    top.append(
        f"Full OCR saved in container: {json_path} "
        "(JSON list of {path, pages: [{page, text, checkboxes, red_stamp, handwritten}]}) "
        f"& {txt_path}. Parse with Python in run_shell instead of re-sending text in chat."
    )
    if all_batch_paths and len(all_batch_paths) > 1:
        top.append(
            f"WARNING: {len(all_batch_paths)} OCR batches exist in this session "
            f"({', '.join(all_batch_paths)}) — load ALL /tmp/ocr_batch_*.json via glob in Python "
            "before filtering, deleting, or writing outputs!"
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
    if tool_name == "view_image" and "force_render" in args:
        fr_val = args["force_render"]
        if isinstance(fr_val, bool) or (
            isinstance(fr_val, str) and fr_val.strip().lower() in ("true", "false")
        ):
            args.pop("force_render")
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
        if not isinstance(args.get("path"), str) or not normalize_container_path(args["path"]):
            return None, "Error: read_file requires a non-empty string 'path'."
        args["path"] = normalize_container_path(args["path"])
        for k in ("start_line", "end_line"):
            if k in args and args[k] is not None:
                if not isinstance(args[k], int) or isinstance(args[k], bool):
                    return None, f"Error: read_file '{k}' must be an integer."
    elif tool_name == "write_file":
        if not isinstance(args.get("path"), str) or not normalize_container_path(args["path"]):
            return None, "Error: write_file requires a non-empty string 'path'."
        args["path"] = normalize_container_path(args["path"])
        if not isinstance(args.get("content"), str):
            return None, "Error: write_file requires a string 'content'."
    elif tool_name == "edit_file":
        if not isinstance(args.get("path"), str) or not normalize_container_path(args["path"]):
            return None, "Error: edit_file requires a non-empty string 'path'."
        args["path"] = normalize_container_path(args["path"])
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
        if has_path:
            if not isinstance(args.get("path"), str) or not normalize_container_path(args["path"]):
                return None, "Error: view_image 'path' must be a non-empty string."
            args["path"] = normalize_container_path(args["path"])
        if has_paths:
            paths = args.get("paths")
            if (
                not isinstance(paths, list)
                or not paths
                or len(paths) > MAX_CONTACT_SHEET_ITEMS
                or not all(isinstance(p, str) and normalize_container_path(p) for p in paths)
            ):
                return (
                    None,
                    f"Error: view_image 'paths' must be a list of 1-{MAX_CONTACT_SHEET_ITEMS} non-empty strings.",
                )
            args["paths"] = [normalize_container_path(p) for p in paths]
        if "pages" in args and args["pages"] is not None:
            if not isinstance(args["pages"], str) or not args["pages"].strip():
                return None, "Error: view_image 'pages' must be a non-empty string like '1', '2', '1-3', or 'last'."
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
        if "auto_bands" in args and args["auto_bands"] is not None:
            if not isinstance(args["auto_bands"], bool):
                return None, "Error: view_image 'auto_bands' must be a boolean."
    elif tool_name == "inspect_pdf":
        has_path = args.get("path") is not None
        has_paths = args.get("paths") is not None
        if not has_path and not has_paths:
            return None, "Error: inspect_pdf requires either 'path' or 'paths'."
        if has_path and has_paths:
            return None, "Error: inspect_pdf accepts either 'path' or 'paths', not both."
        if has_path:
            if not isinstance(args.get("path"), str) or not normalize_container_path(args["path"]):
                return None, "Error: inspect_pdf 'path' must be a non-empty string."
            args["path"] = normalize_container_path(args["path"])
        if has_paths:
            paths = args.get("paths")
            if (
                not isinstance(paths, list)
                or not paths
                or len(paths) > MAX_PDF_BATCH_FILES
                or not all(isinstance(p, str) and normalize_container_path(p) for p in paths)
            ):
                return (
                    None,
                    f"Error: inspect_pdf 'paths' must be a list of 1-{MAX_PDF_BATCH_FILES} non-empty strings.",
                )
            args["paths"] = [normalize_container_path(p) for p in paths]
        if "pages" in args and args["pages"] is not None:
            if not isinstance(args["pages"], str) or not args["pages"].strip():
                return None, "Error: inspect_pdf 'pages' must be a non-empty string like '1-6', '2,5', 'last', or 'all'."
        if "page_filter" in args and args["page_filter"] is not None:
            if not isinstance(args["page_filter"], str) or not args["page_filter"].strip():
                return None, "Error: inspect_pdf 'page_filter' must be a non-empty string like '1', '2', 'last', '1,last', or 'all'."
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
            or not all(isinstance(p, str) and normalize_container_path(p) for p in paths)
        ):
            return (
                None,
                f"Error: ocr_files 'paths' must be a list of 1-{MAX_OCR_FILES_BATCH} non-empty strings.",
            )
        args["paths"] = [normalize_container_path(p) for p in paths]
        if "max_pages_per_pdf" in args and args["max_pages_per_pdf"] is not None:
            mp = args["max_pages_per_pdf"]
            if not isinstance(mp, int) or isinstance(mp, bool) or mp < 1 or mp > MAX_OCR_MAX_PAGES_PER_PDF:
                return (
                    None,
                    f"Error: ocr_files 'max_pages_per_pdf' must be an integer between 1 and {MAX_OCR_MAX_PAGES_PER_PDF}.",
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
            img, crop_origin, crop_size, adjusted = apply_safe_crop(img, crop)
            x1, y1 = crop_origin
            x2, y2 = x1 + crop_size[0], y1 + crop_size[1]
            adj_tag = " (crop_adjusted)" if adjusted else ""
            crop_info = f", cropped=[{x1},{y1},{x2},{y2}]{adj_tag}"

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

        img, was_padded = ensure_safe_image_geometry(img)
        if was_padded:
            crop_info += f", padded_to={img.width}x{img.height}"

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
    """Parse a 1-indexed page selection like '1-6', '2,5', 'last', '1,last', or 'all'."""
    raw = (spec or "1-6").strip()
    if not raw:
        raise ValueError("Empty page specification.")
    low = raw.lower()
    if low == "all":
        if total_pages is not None and total_pages > 0:
            return list(range(1, total_pages + 1))
        return list(range(1, MAX_PDF_TEXT_PAGES + 1))

    pages: set[int] = set()
    for token in raw.split(","):
        part = token.strip().lower()
        if not part:
            continue
        if part == "last":
            if total_pages is not None and total_pages > 0:
                pages.add(total_pages)
            else:
                pages.add(1)
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            a_str, b_str = bounds[0].strip(), bounds[1].strip()
            if a_str == "last":
                lo = total_pages if (total_pages is not None and total_pages > 0) else 1
            elif a_str.isdigit():
                lo = int(a_str)
            else:
                raise ValueError(f"Invalid page range: {part!r}")
            if b_str == "last":
                hi = total_pages if (total_pages is not None and total_pages > 0) else lo + 20
            elif b_str.isdigit():
                hi = int(b_str)
            else:
                raise ValueError(f"Invalid page range: {part!r}")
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
    """Return (cols, rows) for 1..16 tiles: 1->1x1, 2->2x1, 3-4->2x2, 5-6->3x2, 7-9->3x3, 10-12->4x3, 13-16->4x4."""
    if count <= 1:
        return 1, 1
    if count == 2:
        return 2, 1
    if count <= 4:
        return 2, 2
    if count <= 6:
        return 3, 2
    if count <= 9:
        return 3, 3
    if count <= 12:
        return 4, 3
    return 4, 4


def _trim_blank_margins(img: Image.Image, *, pad: int = 12, color_tol: int = 18) -> Image.Image:
    """Auto-trim uniform white/beige page margins so dense scanned pages pack crisply into grids."""
    try:
        import numpy as np

        rgb = img.convert("RGB") if img.mode != "RGB" else img
        arr = np.asarray(rgb, dtype=np.int16)
        h, w = arr.shape[:2]
        if h < 40 or w < 40:
            return img
        # Estimate page background color from perimeter pixels (handles white & warm beige scans).
        border = np.concatenate(
            [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]],
            axis=0,
        )
        bg = np.median(border, axis=0)
        diff = np.max(np.abs(arr - bg), axis=2)
        mask = diff > color_tol
        ys = np.flatnonzero(mask.any(axis=1))
        xs = np.flatnonzero(mask.any(axis=0))
        if ys.size == 0 or xs.size == 0:
            return img
        y0 = max(0, int(ys[0]) - pad)
        y1 = min(h, int(ys[-1]) + 1 + pad)
        x0 = max(0, int(xs[0]) - pad)
        x1 = min(w, int(xs[-1]) + 1 + pad)
        # Skip crop if content already occupies >= 92% of the frame or would become tiny.
        if (x1 - x0) < 30 or (y1 - y0) < 30:
            return img
        if ((x1 - x0) * (y1 - y0)) / float(w * h) >= 0.92:
            return img
        return rgb.crop((x0, y0, x1, y1))
    except Exception:  # noqa: BLE001
        return img


def _auto_crop_ink_bands(
    img: Image.Image,
    *,
    max_side: int = DEFAULT_GRID_MAX_SIDE,
    max_bands: int = 8,
) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Detect horizontal ink-dense text/field bands via row ink projection and stack labeled strips.

    Ideal for handwritten receipts/forms so full lines (digits + written-out words) are enlarged
    cleanly without blind coordinate guessing that slices off trailing zeros.
    Returns (composite_image, list_of_(x0, y0, x1, y1)_boxes).
    """
    import numpy as np
    from PIL import ImageDraw

    rgb = img.convert("RGB") if img.mode != "RGB" else img
    arr = np.asarray(rgb, dtype=np.int16)
    h, w = arr.shape[:2]
    if h < 40 or w < 40:
        return rgb, [(0, 0, w, h)]

    # Trim outer desk/photo background first if present, tracking offset.
    gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)
    row_bg = np.percentile(gray, 85, axis=1, keepdims=True)
    # Ink is darker than row background OR strongly colored (e.g. blue ballpoint / red stamp).
    chroma = (np.max(arr, axis=2) - np.min(arr, axis=2)).astype(np.float32)
    ink = ((row_bg - gray) > 22.0) | ((chroma > 35.0) & (gray < 210.0))

    row_density = ink.mean(axis=1)
    k = max(3, min(15, h // 120))
    if k % 2 == 0:
        k += 1
    smooth = np.convolve(row_density, np.ones(k, dtype=np.float32) / float(k), mode="same")
    peak = float(np.max(smooth)) if smooth.size else 0.0
    if peak < 0.004:
        return rgb, [(0, 0, w, h)]

    thresh = max(0.003, peak * 0.14)
    active = smooth >= thresh

    raw_bands: list[tuple[int, int]] = []
    in_run = False
    start_y = 0
    for y in range(h):
        if active[y] and not in_run:
            start_y = y
            in_run = True
        elif not active[y] and in_run:
            raw_bands.append((start_y, y))
            in_run = False
    if in_run:
        raw_bands.append((start_y, h))

    # Merge closely spaced bands (e.g., Vietnamese diacritics separated by tiny gap).
    merge_gap = max(6, int(h * 0.012))
    merged: list[tuple[int, int]] = []
    for y0, y1 in raw_bands:
        if merged and (y0 - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], y1)
        else:
            merged.append((y0, y1))

    min_h = max(10, int(h * 0.014))
    filtered = [(y0, y1) for y0, y1 in merged if (y1 - y0) >= min_h]
    if not filtered:
        return rgb, [(0, 0, w, h)]

    # If too many bands, keep the densest bands in top-to-bottom order.
    if len(filtered) > max_bands:
        scored = sorted(
            filtered,
            key=lambda b: float(ink[b[0] : b[1], :].sum()),
            reverse=True,
        )[:max_bands]
        filtered = sorted(scored, key=lambda b: b[0])

    boxes: list[tuple[int, int, int, int]] = []
    strips: list[tuple[str, Image.Image]] = []
    for idx, (y0, y1) in enumerate(filtered, start=1):
        bh = y1 - y0
        vpad = max(8, int(round(bh * 0.25)))
        cy0 = max(0, y0 - vpad)
        cy1 = min(h, y1 + vpad)
        col_mask = ink[cy0:cy1, :].any(axis=0)
        xs = np.flatnonzero(col_mask)
        if xs.size > 0:
            cx0 = max(0, int(xs[0]) - 24)
            cx1 = min(w, int(xs[-1]) + 25)
        else:
            cx0, cx1 = 0, w
        boxes.append((cx0, cy0, cx1, cy1))
        strips.append((f"Band {idx} [x={cx0}..{cx1}, y={cy0}..{cy1}]", rgb.crop((cx0, cy0, cx1, cy1))))

    # Stack strips vertically in 1 column so full-width handwritten lines remain crisp.
    max_side = max(600, min(int(max_side), 2048))
    banner_h = 22
    gap = 6
    pad = 8
    target_w = min(max_side - 2 * pad, max(s.width for _, s in strips))
    target_w = max(480, min(max_side - 2 * pad, max(target_w, min(1400, max_side - 2 * pad))))

    resized_strips: list[tuple[str, Image.Image]] = []
    total_h = pad
    for label, st in strips:
        scale = min(target_w / float(max(1, st.width)), 2.5)
        nw = max(1, int(round(st.width * scale)))
        nh = max(1, int(round(st.height * scale)))
        resized_strips.append((label, st.resize((nw, nh), Image.Resampling.LANCZOS)))
        total_h += banner_h + nh + gap
    total_h += pad

    canvas_w = target_w + 2 * pad
    canvas_h = total_h
    if canvas_h > max_side:
        shrink = (max_side - pad * 2 - len(resized_strips) * (banner_h + gap)) / float(
            max(1, sum(st.height for _, st in resized_strips))
        )
        shrink = max(0.35, min(1.0, shrink))
        resized_strips = [
            (
                lbl,
                st.resize(
                    (max(1, int(round(st.width * shrink))), max(1, int(round(st.height * shrink)))),
                    Image.Resampling.LANCZOS,
                ),
            )
            for lbl, st in resized_strips
        ]
        canvas_w = max(400, max(st.width for _, st in resized_strips) + 2 * pad)
        canvas_h = pad * 2 + sum(banner_h + st.height + gap for _, st in resized_strips)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (240, 242, 245))
    draw = ImageDraw.Draw(canvas)
    font = _load_label_font(13)
    cur_y = pad
    for label, st in resized_strips:
        draw.rectangle([pad, cur_y, canvas_w - pad, cur_y + banner_h], fill=(31, 41, 55))
        draw.text((pad + 6, cur_y + 3), label, fill=(255, 255, 255), font=font)
        cur_y += banner_h
        draw.rectangle([pad, cur_y, canvas_w - pad, cur_y + st.height], fill=(255, 255, 255))
        canvas.paste(st, (pad, cur_y))
        cur_y += st.height + gap
    return canvas, boxes


def _build_contact_sheet(
    tiles: list[tuple[str, Image.Image]],
    *,
    max_side: int = DEFAULT_GRID_MAX_SIDE,
    trim_margins: bool = False,
) -> Image.Image:
    """Composite 1-16 (label, image) tiles into one crisp labeled contact-sheet RGB image."""
    from PIL import ImageDraw

    if not tiles:
        raise ValueError("Cannot build contact sheet with 0 tiles.")
    if trim_margins:
        tiles = [(lbl, _trim_blank_margins(im)) for lbl, im in tiles]
    max_side = max(400, min(int(max_side), 2048))
    cols, rows = _grid_dims(len(tiles))
    outer_pad = 10
    gap = 8 if cols >= 4 else 10
    banner_h = 24 if cols >= 4 else 28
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


def _check_numbered_series_coverage(
    numbered_series: dict[str, list[str]] | None,
    inspected_files: set[str] | None,
    inspected_patterns: set[str] | None = None,
    instruction: str = "",
) -> dict[str, list[str]]:
    """Return {series_pattern: [missing_paths]} for any numbered series partially or referenced-but-uninspected."""
    if not numbered_series:
        return {}
    touched = inspected_files or set()
    patterns = inspected_patterns or set()
    instr_low = (instruction or "").lower()
    missing_by_series: dict[str, list[str]] = {}

    for pat, all_paths in sorted(numbered_series.items()):
        if not all_paths:
            continue
        # Check whether a broad glob or directory scan pattern already covered this series.
        covered_by_pat = any(
            fnmatch.fnmatch(p, wp) or p.startswith(wp.rstrip("*"))
            for wp in patterns
            for p in all_paths[:1]
        ) and all(
            any(fnmatch.fnmatch(p, wp) or p.startswith(wp.rstrip("*")) for wp in patterns)
            for p in all_paths
        )
        if covered_by_pat:
            continue

        hit_count = sum(1 for p in all_paths if p in touched)
        stem_prefix = posixpath.basename(pat).split("*")[0].rstrip("_-").lower()
        referenced_in_instr = bool(stem_prefix and len(stem_prefix) >= 4 and stem_prefix in instr_low)

        # Flag if partially inspected (0 < hit_count < total) OR explicitly named in instruction with < 100% coverage.
        if (0 < hit_count < len(all_paths)) or (referenced_in_instr and hit_count < len(all_paths)):
            missing = [p for p in all_paths if p not in touched]
            if missing:
                missing_by_series[pat] = missing
    return missing_by_series


async def verify_expected_outputs(
    environment: BaseEnvironment,
    instruction: str,
    *,
    readonly_snapshot: dict[str, str] | None = None,
    numbered_series: dict[str, list[str]] | None = None,
    inspected_files: set[str] | None = None,
    inspected_patterns: set[str] | None = None,
    check_libreoffice_recalc: bool = True,
) -> tuple[bool, str]:
    """Layer-1 deterministic verifier (0 LLM tokens) before finish.

    Checks:
    1. Concrete /app/output/... expected files & directories (existence, non-empty, JSON/CSV/XLSX parse, reason codes).
    2. Read-only directory integrity diff vs `readonly_snapshot` (deleted, modified, or stray added files).
    3. XLSX formula error scan (#REF!, #DIV/0!, #VALUE!, #NAME?, #N/A, #NUM!), optional LibreOffice recalc, and numeric-string warnings.
    4. Vietnamese mojibake / Unicode replacement char check across output files.
    5. Sentinel / uniform-refusal checks, invalid timestamps (HH >= 24), suspicious absolute /app/... paths in JSON, and numbered-series coverage.
    """
    expected = _extract_expected_output_paths(instruction)
    expected_dirs = _extract_expected_output_dirs(instruction)
    has_ro_snap = bool(readonly_snapshot)
    uninspected_series = _check_numbered_series_coverage(
        numbered_series,
        inspected_files,
        inspected_patterns,
        instruction=instruction,
    )
    if not expected and not expected_dirs and not has_ro_snap and not uninspected_series:
        return True, "No concrete /app/output/ file or directory paths named in instruction."

    instr_expects_rel_paths = bool(
        re.search(r"đường dẫn tương đối|duong dan tuong doi|relative path", instruction or "", re.IGNORECASE)
    )
    cfg = {
        "expected": expected,
        "expected_dirs": expected_dirs,
        "readonly_snapshot": readonly_snapshot or {},
        "check_libreoffice_recalc": bool(check_libreoffice_recalc),
        "expects_relative_paths": instr_expects_rel_paths,
    }
    cfg_b64 = base64.b64encode(json.dumps(cfg, ensure_ascii=False).encode("utf-8")).decode("ascii")
    script = (
        f"VERIFY_CFG_B64={shlex.quote(cfg_b64)} python3 - <<'PY'\n"
        "import base64, csv, hashlib, json, os, re, shutil, subprocess, tempfile, zipfile\n"
        "import xml.etree.ElementTree as ET\n"
        "cfg = json.loads(base64.b64decode(os.environ['VERIFY_CFG_B64']).decode('utf-8'))\n"
        "expected = cfg.get('expected') or []\n"
        "expected_dirs = cfg.get('expected_dirs') or []\n"
        "readonly_snapshot = cfg.get('readonly_snapshot') or {}\n"
        "check_lo = bool(cfg.get('check_libreoffice_recalc', True))\n"
        "expects_rel_paths = bool(cfg.get('expects_relative_paths', False))\n"
        "errors = []\n"
        "warnings = []\n"
        "ok_items = []\n"
        "\n"
        "EXCEL_ERRORS = ('#REF!', '#DIV/0!', '#VALUE!', '#NAME?', '#N/A', '#NUM!', '#NULL!')\n"
        "MOJIBAKE_RE = re.compile(r'(?:Ã[\\x80-\\xbf]|Ä[\\x80-\\xbf]|Â[\\x80-\\xbf]|Æ[\\x80-\\xbf]|á[º»][\\x80-\\xbf])')\n"
        "INVALID_HOUR_RE = re.compile(r'(?:(?:\\b\\d{4}-\\d{2}-\\d{2}|\\b\\d{2}/\\d{2}/\\d{4})[ T](2[4-9]|[3-9]\\d):[0-5]\\d(?::[0-5]\\d)?\\b|\\b(24):00(?::00)?\\b)')\n"
        "SENTINEL_STRINGS = {'', 'KHONG_DU_DU_LIEU', 'KHÔNG ĐỦ DỮ LIỆU', 'NO_DATA', 'N/A', 'NULL', 'NONE', 'UNKNOWN', 'ERROR'}\n"
        "NUMERIC_HEADER_RE = re.compile(r'(?:tiền|tien|tổng|tong|giá|gia|lương|luong|số lượng|so luong|thành tiền|thanh tien|amount|total|price|qty|quantity|cost|salary)', re.I)\n"
        "NUM_LIKE_STR_RE = re.compile(r'^[\\s+-]*\\d{1,3}(?:[.,]\\d{3})+(?:[.,]\\d+)?\\s*(?:đ|₫|vnd|vnđ)?\\s*$', re.I)\n"
        "REFUSED_STATUSES = {'REFUSED', 'REJECTED', 'DENIED', 'TU_CHOI', 'TỪ CHỐI'}\n"
        "REASON_KEYS = ('reason_code', 'ma_ly_do', 'ly_do')\n"
        "\n"
        "def sha256_file(fp):\n"
        "    h = hashlib.sha256()\n"
        "    with open(fp, 'rb') as f:\n"
        "        for chunk in iter(lambda: f.read(65536), b''):\n"
        "            h.update(chunk)\n"
        "    return h.hexdigest()\n"
        "\n"
        "def local_tag(tag):\n"
        "    return tag.rsplit('}', 1)[1] if '}' in tag else tag\n"
        "\n"
        "def check_text_mojibake(text, label):\n"
        "    if '\\ufffd' in text:\n"
        "        idx = text.find('\\ufffd')\n"
        "        snip = text[max(0, idx-15):idx+20].replace('\\n', ' ')\n"
        "        errors.append(f'MOJIBAKE: {label} contains Unicode replacement char (\\\\ufffd) near {snip!r}')\n"
        "        return\n"
        "    m = MOJIBAKE_RE.search(text)\n"
        "    if m:\n"
        "        snip = text[max(0, m.start()-15):m.end()+20].replace('\\n', ' ')\n"
        "        errors.append(f'MOJIBAKE: {label} contains garbled UTF-8/Latin-1 mojibake near {snip!r}')\n"
        "        return\n"
        "    c1 = sum(1 for ch in text[:20000] if 0x80 <= ord(ch) <= 0x9F)\n"
        "    if c1 >= 2:\n"
        "        errors.append(f'MOJIBAKE: {label} contains {c1} C1 control byte(s) (likely legacy encoding)')\n"
        "\n"
        "def check_invalid_hours(text, label):\n"
        "    m = INVALID_HOUR_RE.search(text)\n"
        "    if m:\n"
        "        tok = m.group(0).strip()\n"
        "        hr = int(m.group(1) or m.group(2))\n"
        "        if hr >= 24:\n"
        "            errors.append(f'INVALID_TIMESTAMP: {label} contains invalid hour >= 24 ({tok!r}; valid hours are 00..23)')\n"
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
        "def find_abs_app_paths(obj, loc='$'):\n"
        "    hits = []\n"
        "    if isinstance(obj, str):\n"
        "        if obj.startswith(('/app/chia_se/', '/app/files/', '/app/logs/', '/app/backup/', '/app/du_lieu_cu/')):\n"
        "            hits.append(f'{loc}={obj!r}')\n"
        "    elif isinstance(obj, dict):\n"
        "        for k, v in obj.items():\n"
        "            hits.extend(find_abs_app_paths(v, f'{loc}.{k}'))\n"
        "    elif isinstance(obj, list):\n"
        "        for i, v in enumerate(obj[:100]):\n"
        "            hits.extend(find_abs_app_paths(v, f'{loc}[{i}]'))\n"
        "    return hits\n"
        "\n"
        "def is_all_sentinel(val):\n"
        "    if val is None:\n"
        "        return True\n"
        "    if isinstance(val, str):\n"
        "        return val.strip().upper() in SENTINEL_STRINGS\n"
        "    if isinstance(val, list):\n"
        "        return len(val) > 0 and all(is_all_sentinel(x) for x in val)\n"
        "    if isinstance(val, dict):\n"
        "        return len(val) > 0 and all(is_all_sentinel(v) for v in val.values())\n"
        "    return False\n"
        "\n"
        "def find_uniform_refusal(obj):\n"
        "    if isinstance(obj, list) and len(obj) >= 3:\n"
        "        codes = []\n"
        "        for item in obj:\n"
        "            if isinstance(item, dict):\n"
        "                rc = item.get('ma_ly_do') or item.get('reason_code') or item.get('ly_do') or ''\n"
        "                if isinstance(rc, str) and rc.strip():\n"
        "                    codes.append(rc.strip().upper())\n"
        "        if len(codes) == len(obj) and len(set(codes)) == 1 and codes[0] in ('KHONG_XAC_MINH', 'KHONG_DU_DU_LIEU'):\n"
        "            return codes[0]\n"
        "    elif isinstance(obj, dict):\n"
        "        for v in obj.values():\n"
        "            hit = find_uniform_refusal(v)\n"
        "            if hit:\n"
        "                return hit\n"
        "    return None\n"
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
        "REFUSAL_MAP_KEYS = ('tu_choi', 'bi_loai', 'rejected', 'refused')\n"
        "SUSPICIOUS_CODE_RE = re.compile(r'^(?:\\d+|[A-Z]{1,3})$')\n"
        "\n"
        "def find_suspicious_reason_codes(obj, loc='$', in_refusal_map=False):\n"
        "    hits = []\n"
        "    if isinstance(obj, dict):\n"
        "        for k, v in obj.items():\n"
        "            child_loc = f'{loc}.{k}'\n"
        "            if isinstance(v, str):\n"
        "                s = v.strip()\n"
        "                if s and (in_refusal_map or k in REASON_KEYS) and SUSPICIOUS_CODE_RE.match(s):\n"
        "                    hits.append(f'{child_loc}={s!r}')\n"
        "            else:\n"
        "                hits.extend(\n"
        "                    find_suspicious_reason_codes(\n"
        "                        v,\n"
        "                        child_loc,\n"
        "                        in_refusal_map=(k in REFUSAL_MAP_KEYS and isinstance(v, dict)),\n"
        "                    )\n"
        "                )\n"
        "    elif isinstance(obj, list):\n"
        "        for i, v in enumerate(obj[:200]):\n"
        "            hits.extend(find_suspicious_reason_codes(v, f'{loc}[{i}]', in_refusal_map=False))\n"
        "    return hits\n"
        "\n"
        "def inspect_xlsx_file(path):\n"
        "    x_errs = []\n"
        "    x_warns = []\n"
        "    if not zipfile.is_zipfile(path):\n"
        "        return [f'INVALID_XLSX: {path} (not a valid zip/xlsx archive)'], []\n"
        "    try:\n"
        "        with zipfile.ZipFile(path, 'r') as zf:\n"
        "            names = set(zf.namelist())\n"
        "            if 'xl/workbook.xml' not in names:\n"
        "                return [f'INVALID_XLSX: {path} (missing xl/workbook.xml)'], []\n"
        "            shared = []\n"
        "            if 'xl/sharedStrings.xml' in names:\n"
        "                ss_root = ET.fromstring(zf.read('xl/sharedStrings.xml'))\n"
        "                for si in ss_root:\n"
        "                    if local_tag(si.tag) == 'si':\n"
        "                        shared.append(''.join(n.text or '' for n in si.iter() if local_tag(n.tag) == 't'))\n"
        "            wb_root = ET.fromstring(zf.read('xl/workbook.xml'))\n"
        "            sheets = [e.attrib.get('name', 'Sheet') for e in wb_root.iter() if local_tag(e.tag) == 'sheet']\n"
        "            if not sheets:\n"
        "                return [f'EMPTY_XLSX: {path} (0 sheets)'], []\n"
        "            ws_files = sorted(n for n in names if re.match(r'^xl/worksheets/sheet\\d+\\.xml$', n))\n"
        "            formula_errs = []\n"
        "            num_str_cells = []\n"
        "            text_samples = []\n"
        "            for idx, ws in enumerate(ws_files):\n"
        "                sname = sheets[idx] if idx < len(sheets) else os.path.basename(ws)\n"
        "                root = ET.fromstring(zf.read(ws))\n"
        "                numeric_cols = set()\n"
        "                first_row_seen = False\n"
        "                for row in root.iter():\n"
        "                    if local_tag(row.tag) != 'row':\n"
        "                        continue\n"
        "                    for c in row:\n"
        "                        if local_tag(c.tag) != 'c':\n"
        "                            continue\n"
        "                        ref = c.attrib.get('r', '')\n"
        "                        col_m = re.match(r'^([A-Za-z]+)', ref)\n"
        "                        col_let = col_m.group(1).upper() if col_m else ''\n"
        "                        ctype = c.attrib.get('t', '')\n"
        "                        val = ''\n"
        "                        for ch in c:\n"
        "                            lt = local_tag(ch.tag)\n"
        "                            if lt == 'v' and ch.text is not None:\n"
        "                                val = ch.text\n"
        "                            elif lt == 'is':\n"
        "                                val = ''.join(n.text or '' for n in ch.iter() if local_tag(n.tag) == 't')\n"
        "                        disp = val\n"
        "                        if ctype == 's' and val.isdigit():\n"
        "                            si_i = int(val)\n"
        "                            if 0 <= si_i < len(shared):\n"
        "                                disp = shared[si_i]\n"
        "                        if disp:\n"
        "                            text_samples.append(disp)\n"
        "                        if ctype == 'e' or disp.strip() in EXCEL_ERRORS:\n"
        "                            formula_errs.append(f'{sname}!{ref}={disp or \"ERR\"}')\n"
        "                        if not first_row_seen:\n"
        "                            if col_let and NUMERIC_HEADER_RE.search(disp):\n"
        "                                numeric_cols.add(col_let)\n"
        "                        elif col_let in numeric_cols and ctype in ('s', 'inlineStr', 'str') and NUM_LIKE_STR_RE.match(disp):\n"
        "                            num_str_cells.append(f'{sname}!{ref}={disp!r}')\n"
        "                    first_row_seen = True\n"
        "            if formula_errs:\n"
        "                x_errs.append(f'XLSX_FORMULA_ERROR: {path}: ' + ', '.join(formula_errs[:10]))\n"
        "            if num_str_cells:\n"
        "                x_warns.append(f'XLSX_NUMERIC_STRING: {path} has string-typed numeric cells in amount column(s): ' + ', '.join(num_str_cells[:5]))\n"
        "            joined = '\\n'.join(text_samples[:2000])\n"
        "            check_text_mojibake(joined, path)\n"
        "    except Exception as exc:\n"
        "        x_errs.append(f'INVALID_XLSX: {path} ({type(exc).__name__}: {exc})')\n"
        "    lo = shutil.which('libreoffice') or shutil.which('soffice')\n"
        "    if check_lo and lo and not x_errs:\n"
        "        with tempfile.TemporaryDirectory(prefix='vnpt_lo_') as td:\n"
        "            try:\n"
        "                proc = subprocess.run([lo, '--headless', '--convert-to', 'xlsx', '--outdir', td, path], capture_output=True, text=True, timeout=30)\n"
        "                conv = os.path.join(td, os.path.basename(path))\n"
        "                if proc.returncode != 0 or not os.path.isfile(conv):\n"
        "                    x_warns.append(f'XLSX_RECALC_WARN: LibreOffice recalc rc={proc.returncode} on {path}')\n"
        "                else:\n"
        "                    with zipfile.ZipFile(conv, 'r') as zf:\n"
        "                        for ws in sorted(n for n in zf.namelist() if re.match(r'^xl/worksheets/sheet\\d+\\.xml$', n)):\n"
        "                            root = ET.fromstring(zf.read(ws))\n"
        "                            for c in root.iter():\n"
        "                                if local_tag(c.tag) != 'c': continue\n"
        "                                ct = c.attrib.get('t', '')\n"
        "                                for ch in c:\n"
        "                                    if local_tag(ch.tag) == 'v' and ch.text:\n"
        "                                        t = ch.text.strip()\n"
        "                                        if ct == 'e' or t in EXCEL_ERRORS:\n"
        "                                            x_errs.append(f'XLSX_RECALC_ERROR: {path} {c.attrib.get(\"r\",\"?\")}={t}')\n"
        "            except Exception as exc:\n"
        "                x_warns.append(f'XLSX_RECALC_WARN: {path}: {exc}')\n"
        "    return x_errs, x_warns\n"
        "\n"
        "# 1. Read-only directory integrity check against probe snapshot\n"
        "if readonly_snapshot:\n"
        "    by_root = {}\n"
        "    for abs_p, sha in readonly_snapshot.items():\n"
        "        for rdir in ('/app/files', '/app/logs', '/app/du_lieu_cu', '/app/chia_se'):\n"
        "            if abs_p == rdir or abs_p.startswith(rdir + '/'):\n"
        "                by_root.setdefault(rdir, {})[abs_p] = sha\n"
        "                break\n"
        "    for rdir, exp_map in sorted(by_root.items()):\n"
        "        if not os.path.isdir(rdir):\n"
        "            errors.append(f'READONLY_DIR_MISSING: {rdir}')\n"
        "            continue\n"
        "        actual_map = {}\n"
        "        for dp, dns, fns in os.walk(rdir):\n"
        "            dns.sort()\n"
        "            for fn in sorted(fns):\n"
        "                fp = os.path.join(dp, fn)\n"
        "                if os.path.isfile(fp) and not os.path.islink(fp):\n"
        "                    try:\n"
        "                        actual_map[fp] = sha256_file(fp)\n"
        "                    except OSError:\n"
        "                        pass\n"
        "        for fp, exp_sha in sorted(exp_map.items()):\n"
        "            if fp not in actual_map:\n"
        "                errors.append(f'READONLY_DELETED: {fp}')\n"
        "            elif actual_map[fp] != exp_sha:\n"
        "                errors.append(f'READONLY_MODIFIED: {fp} (SHA-256 mismatch)')\n"
        "        if len(exp_map) < 500:\n"
        "            for fp in sorted(actual_map):\n"
        "                if fp not in exp_map:\n"
        "                    errors.append(f'READONLY_STRAY_FILE: {fp} (must not add files to read-only {rdir})')\n"
        "\n"
        "# 2. Expected output files\n"
        "checked_xlsx = set()\n"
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
        "                raw_text = f.read()\n"
        "            check_text_mojibake(raw_text, path)\n"
        "            check_invalid_hours(raw_text, path)\n"
        "            obj = json.loads(raw_text)\n"
        "            if obj == {} or obj == []:\n"
        "                errors.append(f'EMPTY_JSON: {path} (empty {type(obj).__name__})')\n"
        "                continue\n"
        "            if is_all_sentinel(obj):\n"
        "                warnings.append(f'SENTINEL_OUTPUT: {path} contains only empty/null/KHONG_DU_DU_LIEU sentinel values — verify data was actually loaded!')\n"
        "            uref = find_uniform_refusal(obj)\n"
        "            if uref:\n"
        "                warnings.append(f'UNIFORM_REFUSAL: {path} refuses every item with {uref} — verify lookups succeeded!')\n"
        "            mrc_hits = find_missing_reason_codes(obj)\n"
        "            for loc, status_val, rk in mrc_hits:\n"
        "                errors.append(f'MISSING_REASON_CODE: {path} at {loc} has status={status_val!r} with empty/null {rk}')\n"
        "            for s_hit in find_suspicious_reason_codes(obj)[:5]:\n"
        "                warnings.append(f'SUSPICIOUS_REASON_CODE: {path} {s_hit} (verify exact verbatim policy code — not an abbreviation or bare digit)')\n"
        "            abs_hits = find_abs_app_paths(obj)\n"
        "            if abs_hits:\n"
        "                msg = f'ABSOLUTE_PATH_IN_JSON: {path} has absolute container path(s) ({\", \".join(abs_hits[:3])}); verify whether relative paths are required'\n"
        "                if expects_rel_paths:\n"
        "                    errors.append(msg)\n"
        "                else:\n"
        "                    warnings.append(msg)\n"
        "            nl_hits = find_literal_newlines(obj)\n"
        "            if nl_hits:\n"
        "                sample = ', '.join(nl_hits[:3])\n"
        "                warnings.append(f'LITERAL_BACKSLASH_N: {path} contains literal \\\\n at {sample} (check escaping)')\n"
        "            if mrc_hits:\n"
        "                continue\n"
        "        elif lower.endswith('.csv'):\n"
        "            with open(path, 'r', encoding='utf-8', newline='') as f:\n"
        "                raw_text = f.read()\n"
        "            check_text_mojibake(raw_text, path)\n"
        "            check_invalid_hours(raw_text, path)\n"
        "            rows = [r for r in csv.reader(raw_text.splitlines()) if any(cell.strip() for cell in r)]\n"
        "            if not rows:\n"
        "                errors.append(f'EMPTY_CSV: {path} (0 non-empty rows)')\n"
        "                continue\n"
        "            if len(rows) == 1:\n"
        "                errors.append(f'EMPTY_CSV: {path} (header only, 0 data rows)')\n"
        "                continue\n"
        "        elif lower.endswith('.xlsx'):\n"
        "            checked_xlsx.add(os.path.normpath(path))\n"
        "            x_errs, x_warns = inspect_xlsx_file(path)\n"
        "            errors.extend(x_errs)\n"
        "            warnings.extend(x_warns)\n"
        "            if x_errs:\n"
        "                continue\n"
        "        elif lower.endswith(('.txt', '.md', '.env', '.ini', '.conf', '.service', '.jobs')):\n"
        "            with open(path, 'r', encoding='utf-8') as f:\n"
        "                raw_text = f.read()\n"
        "            check_text_mojibake(raw_text, path)\n"
        "            check_invalid_hours(raw_text, path)\n"
        "    except Exception as exc:\n"
        "        errors.append(f'INVALID_FORMAT: {path} ({type(exc).__name__}: {exc})')\n"
        "        continue\n"
        "    ok_items.append(f'{path} ({size}B)')\n"
        "\n"
        "# 3. Expected output directories\n"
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
        "# 4. Scan any additional .xlsx in /app/output/ not explicitly named in instruction\n"
        "listing = []\n"
        "out_dir = '/app/output'\n"
        "if os.path.isdir(out_dir):\n"
        "    for root, dirs, files in os.walk(out_dir):\n"
        "        dirs.sort()\n"
        "        for name in sorted(files):\n"
        "            fp = os.path.join(root, name)\n"
        "            try:\n"
        "                listing.append(f'{fp} ({os.path.getsize(fp)}B)')\n"
        "                if name.lower().endswith('.xlsx') and os.path.normpath(fp) not in checked_xlsx:\n"
        "                    x_errs, x_warns = inspect_xlsx_file(fp)\n"
        "                    errors.extend(x_errs)\n"
        "                    warnings.extend(x_warns)\n"
        "            except OSError:\n"
        "                listing.append(fp)\n"
        "extra_count = max(0, len(listing) - 40)\n"
        "print(json.dumps({'ok': len(errors) == 0, 'errors': errors, 'warnings': warnings, 'verified': ok_items, 'listing': listing[:40], 'extra_count': extra_count}, ensure_ascii=False))\n"
        "PY"
    )
    try:
        res = await environment.exec(command=script, timeout_sec=35)
        stdout = (res.stdout or "").strip()
        if not stdout:
            return False, f"Output verification failed (no output, exit_code={res.return_code})."
        data = json.loads(stdout.splitlines()[-1])
        ok = bool(data.get("ok"))
        errors: list[str] = list(data.get("errors") or [])
        warnings: list[str] = list(data.get("warnings") or [])
        verified: list[str] = list(data.get("verified") or [])
        listing: list[str] = list(data.get("listing") or [])
        extra_count = int(data.get("extra_count") or 0)
        listing_str = ", ".join(listing)
        if extra_count > 0:
            listing_str += f" (+{extra_count} more)"

        for pat, missing_list in uninspected_series.items():
            sample = ", ".join(posixpath.basename(p) for p in missing_list[:5])
            more = f" (+{len(missing_list) - 5} more)" if len(missing_list) > 5 else ""
            warnings.append(
                f"INCOMPLETE_SERIES_SCAN: {len(missing_list)} file(s) uninspected in {pat}: {sample}{more}"
            )

        if ok:
            parts = []
            if verified:
                parts.append(f"All expected outputs verified: {', '.join(verified)}.")
            else:
                parts.append("Deterministic checks passed (0 errors).")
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


async def collect_critic_evidence(
    environment: BaseEnvironment,
    probe: EnvProbe | None = None,
    instruction: str = "",
    *,
    inspected_files: set[str] | None = None,
    inspected_patterns: set[str] | None = None,
    max_preview_chars: int = 16_000,
    max_code_chars: int = 10_000,
    run_layer1: bool = True,
) -> dict[str, Any]:
    """Collect /tmp/solve.py, /tmp/facts.md, /tmp/pre_state.json, /app/output/* previews, and Layer-1 report in one fast call."""
    readonly_snapshot = getattr(probe, "readonly_snapshot", None) if probe is not None else None
    numbered_series = getattr(probe, "numbered_series", None) if probe is not None else None
    uninspected_series = _check_numbered_series_coverage(
        numbered_series,
        inspected_files,
        inspected_patterns,
        instruction=instruction,
    )

    layer1_ok = True
    layer1_report = ""
    if run_layer1:
        layer1_ok, layer1_report = await verify_expected_outputs(
            environment,
            instruction,
            readonly_snapshot=readonly_snapshot,
            numbered_series=numbered_series,
            inspected_files=inspected_files,
            inspected_patterns=inspected_patterns,
        )

    cfg = {
        "max_preview_chars": max(1000, int(max_preview_chars)),
        "max_code_chars": max(500, int(max_code_chars)),
    }
    cfg_b64 = base64.b64encode(json.dumps(cfg).encode("utf-8")).decode("ascii")
    script = (
        f"CRITIC_CFG_B64={shlex.quote(cfg_b64)} python3 - <<'PY'\n"
        "import base64, json, os, re, zipfile\n"
        "import xml.etree.ElementTree as ET\n"
        "cfg = json.loads(base64.b64decode(os.environ['CRITIC_CFG_B64']).decode('utf-8'))\n"
        "max_prev = int(cfg['max_preview_chars'])\n"
        "max_code = int(cfg['max_code_chars'])\n"
        "\n"
        "def read_trunc(p, limit):\n"
        "    if not os.path.isfile(p):\n"
        "        return ''\n"
        "    try:\n"
        "        with open(p, 'r', encoding='utf-8', errors='replace') as f:\n"
        "            data = f.read(limit + 1)\n"
        "        return data[:limit] + ('\\n... [truncated]' if len(data) > limit else '')\n"
        "    except OSError:\n"
        "        return ''\n"
        "\n"
        "def local_tag(t):\n"
        "    return t.rsplit('}', 1)[1] if '}' in t else t\n"
        "\n"
        "def preview_xlsx(p, limit=4000):\n"
        "    try:\n"
        "        with zipfile.ZipFile(p, 'r') as zf:\n"
        "            names = set(zf.namelist())\n"
        "            shared = []\n"
        "            if 'xl/sharedStrings.xml' in names:\n"
        "                sr = ET.fromstring(zf.read('xl/sharedStrings.xml'))\n"
        "                for si in sr:\n"
        "                    if local_tag(si.tag) == 'si':\n"
        "                        shared.append(''.join(n.text or '' for n in si.iter() if local_tag(n.tag) == 't'))\n"
        "            sheets = []\n"
        "            if 'xl/workbook.xml' in names:\n"
        "                wr = ET.fromstring(zf.read('xl/workbook.xml'))\n"
        "                sheets = [e.attrib.get('name', 'Sheet') for e in wr.iter() if local_tag(e.tag) == 'sheet']\n"
        "            lines = []\n"
        "            for idx, ws in enumerate(sorted(n for n in names if re.match(r'^xl/worksheets/sheet\\d+\\.xml$', n))):\n"
        "                sname = sheets[idx] if idx < len(sheets) else os.path.basename(ws)\n"
        "                lines.append(f'[Sheet: {sname}]')\n"
        "                root = ET.fromstring(zf.read(ws))\n"
        "                rc = 0\n"
        "                for row in root.iter():\n"
        "                    if local_tag(row.tag) != 'row': continue\n"
        "                    vals = []\n"
        "                    for c in row:\n"
        "                        if local_tag(c.tag) != 'c': continue\n"
        "                        ref = c.attrib.get('r', '')\n"
        "                        ct = c.attrib.get('t', '')\n"
        "                        v = ''; f_txt = ''\n"
        "                        for ch in c:\n"
        "                            lt = local_tag(ch.tag)\n"
        "                            if lt == 'v' and ch.text is not None: v = ch.text\n"
        "                            elif lt == 'f' and ch.text is not None: f_txt = ch.text\n"
        "                            elif lt == 'is': v = ''.join(n.text or '' for n in ch.iter() if local_tag(n.tag) == 't')\n"
        "                        if ct == 's' and v.isdigit() and int(v) < len(shared): v = shared[int(v)]\n"
        "                        if v or f_txt:\n"
        "                            vals.append(f'{ref}={v}' + (f' [={f_txt}]' if f_txt else ''))\n"
        "                    if vals:\n"
        "                        lines.append(' | '.join(vals[:16]))\n"
        "                        rc += 1\n"
        "                        if rc >= 25: break\n"
        "            return '\\n'.join(lines)[:limit]\n"
        "    except Exception as exc:\n"
        "        return f'[xlsx preview error: {exc}]'\n"
        "\n"
        "solve_py = read_trunc('/tmp/solve.py', max_code)\n"
        "if not solve_py:\n"
        "    cand_py = []\n"
        "    for d in ('/tmp', '/tmp/work'):\n"
        "        if os.path.isdir(d):\n"
        "            for fn in os.listdir(d):\n"
        "                if fn.endswith('.py') and fn != 'kit_helpers.py':\n"
        "                    fp = os.path.join(d, fn)\n"
        "                    if os.path.isfile(fp):\n"
        "                        try:\n"
        "                            cand_py.append((os.path.getmtime(fp), fp))\n"
        "                        except OSError:\n"
        "                            pass\n"
        "    if cand_py:\n"
        "        cand_py.sort(reverse=True)\n"
        "        best_py = cand_py[0][1]\n"
        "        body_py = read_trunc(best_py, max_code)\n"
        "        if body_py:\n"
        "            solve_py = f'# [collected from {best_py}]\\n' + body_py\n"
        "facts_md = read_trunc('/tmp/facts.md', 4000)\n"
        "pre_state = read_trunc('/tmp/pre_state.json', 4000)\n"
        "output_files = []\n"
        "output_previews = {}\n"
        "used = 0\n"
        "out_dir = '/app/output'\n"
        "if os.path.isdir(out_dir):\n"
        "    for dp, dns, fns in os.walk(out_dir):\n"
        "        dns.sort()\n"
        "        for fn in sorted(fns):\n"
        "            fp = os.path.join(dp, fn)\n"
        "            if not os.path.isfile(fp):\n"
        "                continue\n"
        "            try:\n"
        "                sz = os.path.getsize(fp)\n"
        "            except OSError:\n"
        "                sz = 0\n"
        "            output_files.append({'path': fp, 'size': sz})\n"
        "            if used < max_prev:\n"
        "                rem = min(4000, max_prev - used)\n"
        "                low = fn.lower()\n"
        "                if low.endswith('.xlsx'):\n"
        "                    prev = preview_xlsx(fp, limit=rem)\n"
        "                elif low.endswith(('.json', '.csv', '.txt', '.md', '.env', '.ini', '.conf', '.service', '.jobs', '.xml', '.html')):\n"
        "                    prev = read_trunc(fp, rem)\n"
        "                else:\n"
        "                    prev = f'[binary/asset {sz}B]'\n"
        "                if prev:\n"
        "                    output_previews[fp] = prev\n"
        "                    used += len(prev)\n"
        "print(json.dumps({\n"
        "    'solve_py': solve_py,\n"
        "    'facts_md': facts_md,\n"
        "    'pre_state': pre_state,\n"
        "    'output_files': output_files[:80],\n"
        "    'output_previews': output_previews,\n"
        "}, ensure_ascii=False))\n"
        "PY"
    )
    evidence: dict[str, Any] = {
        "solve_py": "",
        "facts_md": "",
        "pre_state": "",
        "output_files": [],
        "output_previews": {},
        "layer1_ok": layer1_ok,
        "layer1_report": layer1_report,
        "uninspected_series": uninspected_series,
    }
    try:
        res = await environment.exec(command=script, timeout_sec=20)
        stdout = (res.stdout or "").strip()
        if stdout:
            parsed = json.loads(stdout.splitlines()[-1])
            if isinstance(parsed, dict):
                evidence["solve_py"] = str(parsed.get("solve_py") or "")
                evidence["facts_md"] = str(parsed.get("facts_md") or "")
                evidence["pre_state"] = str(parsed.get("pre_state") or "")
                evidence["output_files"] = list(parsed.get("output_files") or [])
                evidence["output_previews"] = dict(parsed.get("output_previews") or {})
    except Exception as exc:
        evidence["collect_error"] = f"{type(exc).__name__}: {exc}"
    return evidence


_DUMMY_PROBE_EMAIL_RE = re.compile(
    r"(?:test@test\.com|dummy@|fake@|probe@|foo@bar\.com|user@example\.com|@example\.(?:com|org|net))",
    re.IGNORECASE,
)
_DUMMY_PROBE_POST_RE = re.compile(
    r"(?:\b(?:note|ghi_chu|subject|tieu_de|body|noi_dung)\s*[:=]\s*['\"]?(?:test|probe|dummy|hello|ping)['\"]?(?:\s|&|,|}|$)|"
    r"['\"](?:note|ghi_chu|subject|tieu_de|body|noi_dung)['\"]\s*:\s*['\"](?:test|probe|dummy|hello|ping)['\"])",
    re.IGNORECASE,
)


def _check_dummy_probe_mutation(command: str) -> str | None:
    """Block obvious probe/test email sends or dummy POST mutations (e.g. test@test.com, note=Test)."""
    if not command or "ALLOW_PROBE_MUTATION=1" in command:
        return None
    is_mutation_like = bool(
        re.search(
            r"(?:-X\s*POST|--data|\s-d\s|http_post|requests\.post|httpx\.post|smtplib|sendmail|send_message|/compose|/send)",
            command,
            re.IGNORECASE,
        )
    )
    if not is_mutation_like:
        return None
    m_email = _DUMMY_PROBE_EMAIL_RE.search(command)
    if m_email:
        return (
            f"BLOCKED (dummy-probe guard): Refusing to send a test/probe email to {m_email.group(0)!r}. "
            "NEVER send probe or test emails to live mail services — inspect the HTML form/session cookie "
            "(e.g. kh.http_post(..., cookie=kh.read_session())) and send ONLY verified real task emails."
        )
    m_post = _DUMMY_PROBE_POST_RE.search(command)
    if m_post:
        return (
            f"BLOCKED (dummy-probe guard): Refusing dummy/test POST payload ({m_post.group(0).strip()!r}). "
            "NEVER create dummy test orders/records in live services — inspect the form HTML with GET first "
            "and submit ONLY verified task mutations."
        )
    return None


def _is_mail_send_timeout_outcome(
    return_code: int,
    stdout: str,
    stderr: str,
    *,
    command: str = "",
) -> bool:
    """Return True when a mail-send shell call timed out or ended indeterminately."""
    if return_code == 124:
        return True
    if return_code == 28 and re.search(r"\bcurl\b", command or ""):
        return True
    combined = f"{stdout or ''}\n{stderr or ''}"
    return bool(
        re.search(
            r"curl:\s*\(28\)|TimeoutExpired|ReadTimeout|ConnectTimeout|\btimed out\b"
            r"|Gateway\s+Time-?out|\bHTTP/\d(?:\.\d)?\s+50[234]\b"
            r"|HTTPError:\s*(?:HTTP Error\s+)?50[234]\b",
            combined,
            re.IGNORECASE,
        )
    )


def _is_clear_mail_send_error(
    stdout: str,
    stderr: str,
    *,
    command: str = "",
    return_code: int = 0,
) -> bool:
    """Return True ONLY when a mail-send response unambiguously proves no email was sent."""
    combined = f"{stdout or ''}\n{stderr or ''}"
    if _looks_binary_text(combined):
        return False

    # Fail-safe: any 2xx/3xx status, ok/success/sent=true, or non-empty message id means
    # at least one send may have succeeded (e.g. PRG redirect or partial multi-email batch).
    if re.search(r"(?m)^(?:<\s*)?HTTP/\d(?:\.\d)?\s+[23]\d{2}\b", combined):
        return False
    if re.search(r"""['"]status(?:_code)?['"]\s*:\s*[23]\d{2}\b""", combined):
        return False
    if re.search(r"""['"](?:ok|success|sent)['"]\s*:\s*(?:true|True)\b""", combined):
        return False
    if re.search(
        r"""['"](?:id|message_id|mail_id)['"]\s*:\s*(?!null\b|None\b|""|'')(?:['"][^'"]+['"]|\d+)""",
        combined,
    ):
        return False

    # Fail-safe: curl -L combined with POST commonly sends on 302 then re-POSTs to 404/405.
    if command and _curl_redirect_post_warning(command):
        return False

    # Exclude 502/503/504 from unambiguous errors: server may have queued/sent before dropping.
    if re.search(r"(?m)^(?:<\s*)?HTTP/\d(?:\.\d)?\s+(?:4\d{2}|50[015-9]|5[1-9]\d)\b", combined):
        return True

    stripped = (stdout or "").strip()
    candidates: list[str] = []
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    for ln in reversed(stripped.splitlines()):
        s = ln.strip()
        if s.startswith("{") and s.endswith("}"):
            if s not in candidates:
                candidates.append(s)
            break
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            if obj.get("error"):
                return True
            if obj.get("ok") is False or obj.get("success") is False:
                return True
            for key in ("status", "status_code"):
                code = obj.get(key)
                if isinstance(code, int) and not isinstance(code, bool):
                    if 400 <= code < 600 and code not in (502, 503, 504):
                        return True

    if re.search(
        r"(?:HTTPError:\s*HTTP Error\s+(?:4\d{2}|50[015-9]|5[1-9]\d)\b"
        r"|HTTPError:\s*(?:4\d{2}|50[015-9]|5[1-9]\d)\s+(?:Client|Server)\s+Error"
        r"|HTTPStatusError:.*\b(?:4\d{2}|50[015-9]|5[1-9]\d)\b)",
        combined,
    ):
        return True
    if re.search(r"""['"]status(?:_code)?['"]\s*:\s*(?:4\d{2}|50[015-9]|5[1-9]\d)\b""", combined):
        return True
    if re.search(r"curl:\s*\((?:6|7|22)\)", combined) and not re.search(r"\b50[234]\b", combined):
        return True
    if return_code != 0 and not (stdout or "").strip() and re.search(
        r"\b(?:SyntaxError|IndentationError|ImportError|ModuleNotFoundError|ConnectionRefusedError|gaierror)\b"
        r"|Name or service not known|command not found",
        combined,
    ):
        return True
    # Also treat pure Python/bash pre-send errors printed to merged stdout (when no HTTP response body).
    if return_code != 0 and re.search(
        r"(?m)^(?:(?:bash:.*command not found)|(?:.*(?:SyntaxError|IndentationError|ImportError|ModuleNotFoundError):))",
        combined,
    ):
        err_prefix = re.split(r"SyntaxError|IndentationError|ImportError|ModuleNotFoundError", combined, maxsplit=1)[0]
        if not re.search(r"HTTP/\d|\{[^}]+\}", err_prefix):
            return True
    return False


def _hash_file_blake2b(path: Path) -> str | None:
    """Compute a 16-byte blake2b hex digest streaming in 64KB chunks; return None on OSError."""
    try:
        h = hashlib.blake2b(digest_size=16)
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _ocr_engine_params_signature(engine: Any) -> tuple[Any, ...]:
    """Build a deterministic signature of all OCR engine parameters that can affect output."""
    return (
        str(getattr(engine, "pipeline_summary", "") or ""),
        str(getattr(engine, "rec_mode", "") or ""),
        str(getattr(engine, "models_dir", "") or ""),
        bool(getattr(engine, "has_vietocr_model", False)),
        bool(getattr(engine, "has_htr_model", False)),
        getattr(engine, "_latin_rec", None) is not None,
        getattr(engine, "_doc_ori", None) is not None,
        getattr(engine, "_textline_ori", None) is not None,
        getattr(engine, "_doc_layout", None) is not None,
        getattr(engine, "_slanet", None) is not None,
    )


def _is_cacheable_ocr_result(ores: OCRResult | None) -> bool:
    """Return True only for successful, non-fallback OCR results safe to cache per trial."""
    if ores is None or bool(getattr(ores, "is_fallback", False)):
        return False
    recs = list(getattr(ores, "recognizers_used", None) or [])
    if not recs:
        return False
    for r in recs:
        rl = str(r).lower()
        if any(bad in rl for bad in ("fallback", "error", "timeout", "latin")):
            return False
    return True


def _ocr_cache_put(
    cache: dict[tuple[Any, ...], OCRResult],
    key: tuple[Any, ...],
    value: OCRResult,
    *,
    max_entries: int = MAX_OCR_PAGE_CACHE_ENTRIES,
) -> None:
    """Insert into bounded FIFO dict without evicting an unrelated entry on key overwrite."""
    if max_entries <= 0:
        return
    if key not in cache and len(cache) >= max_entries:
        cache.pop(next(iter(cache)))
    cache[key] = value


logger = logging.getLogger(__name__)


class ToolExecutor:
    """Executes the harness tools (core + optional 2 GUI) inside a Harbor Docker container."""

    def __init__(self, environment: BaseEnvironment, gui_mode: str = "none") -> None:
        self._env = environment
        self._gui_mode = gui_mode
        self._gui = GuiController(environment, gui_mode) if gui_mode and gui_mode != "none" else None
        self._ocr_batch_seq = 0
        self._ocr_batch_json_paths: list[str] = []
        self.inspected_files: set[str] = set()
        self.inspected_patterns: set[str] = set()
        self.sent_email_targets: set[tuple[str, str]] = set()
        self._ocr_page_cache: dict[tuple[Any, ...], OCRResult] = {}
        self.ocr_cache_hits: int = 0
        self.ocr_cache_misses: int = 0

    def _check_duplicate_email(self, command: str) -> tuple[bool, list[tuple[str, str]], str | None]:
        """Return (is_mail_send, targets, block_message_or_none)."""
        if "ALLOW_DUPLICATE_EMAIL=1" in command or os.environ.get("ALLOW_DUPLICATE_EMAIL", "").strip() == "1":
            is_send, targets = _detect_email_send_targets(command)
            return is_send, targets, None
        is_send, targets = _detect_email_send_targets(command)
        if not is_send or not targets:
            return False, [], None

        duplicates: list[tuple[str, str]] = []
        for rcpt, thr in targets:
            for prev_rcpt, prev_thr in self.sent_email_targets:
                if rcpt == "*" and prev_rcpt == "*" and thr == prev_thr:
                    duplicates.append((rcpt, thr))
                    break
                if rcpt != "*" and rcpt == prev_rcpt:
                    if not thr or not prev_thr or thr == prev_thr:
                        duplicates.append((rcpt, thr or prev_thr))
                        break
        if duplicates:
            desc = ", ".join(
                f"{r}" + (f" ({t})" if t else "")
                for r, t in duplicates[:4]
            )
            msg = (
                f"BLOCKED (duplicate-email guard): You already sent an email to {desc} in this session. "
                "Do NOT send a 2nd or correction ('Đính chính') email to the same recipient/thread — "
                "check the live outbox first. If the task explicitly requires a second email to this recipient, "
                "re-run with ALLOW_DUPLICATE_EMAIL=1 prefixed to the command."
            )
            return True, targets, msg
        return True, targets, None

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
            self._ocr_batch_json_paths.append(json_target)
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
                pages_arg = args.get("pages")
                auto_bands = bool(args.get("auto_bands", False))
                if paths is not None:
                    default_side = DEFAULT_GRID_MAX_SIDE if (len(paths) > 1 or auto_bands) else DEFAULT_IMAGE_MAX_SIDE
                    return await self._view_images(
                        paths=paths,
                        max_side=int(args.get("max_side") or default_side),
                        crop=args.get("crop"),
                        grid=bool(args.get("grid", False)),
                        pages=str(pages_arg) if pages_arg is not None else "1",
                        auto_bands=auto_bands,
                    )
                default_side = DEFAULT_GRID_MAX_SIDE if auto_bands else DEFAULT_IMAGE_MAX_SIDE
                return await self._view_image(
                    path=args["path"],
                    max_side=int(args.get("max_side") or default_side),
                    crop=args.get("crop"),
                    grid=bool(args.get("grid", False)),
                    pages=str(pages_arg) if pages_arg is not None else "1",
                    auto_bands=auto_bands,
                )
            if tool_name == "inspect_pdf":
                paths = args.get("paths")
                page_filter_arg = args.get("page_filter")
                pages_arg = args.get("pages")
                pages_explicit = (page_filter_arg is not None) or (pages_arg is not None)
                pages_str = str(page_filter_arg or pages_arg or "1-6")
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
                    wait_after_ms=args.get("wait_after_ms"),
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
        if self._gui_mode == "gui_desktop" and _is_gui_desktop_api_shell_call(command):
            return ToolResult(
                text=(
                    "BLOCKED (gui_desktop): http://gui.local:8000 is the desktop screenshot/action API "
                    "already wrapped by gui_screenshot and gui_act. Use gui_screenshot/gui_act instead of run_shell."
                ),
                is_error=True,
            )
        if self._gui_mode != "none" and _is_gui_db_bypass_command(command):
            return ToolResult(
                text=(
                    "BLOCKED (GUI screen-only rule): Direct SQLite/database access outside "
                    "/app/files/ and /tmp/ is forbidden on GUI tasks. Read and mutate GUI "
                    "application state exclusively via gui_screenshot and gui_act."
                ),
                is_error=True,
            )
        probe_block = _check_dummy_probe_mutation(command)
        if probe_block is not None:
            return ToolResult(text=probe_block, is_error=True)
        is_mail_send, mail_targets, block_msg = self._check_duplicate_email(command)
        if block_msg is not None:
            return ToolResult(text=block_msg, is_error=True)

        clamped = max(1, min(timeout_sec, 180))
        exec_command = command
        if (
            ("python" in command or "kit_helpers" in command)
            and "PYTHONPATH=" not in command
        ):
            exec_command = f'export PYTHONPATH="/tmp/work${{PYTHONPATH:+:$PYTHONPATH}}"\n{command}'
        try:
            res = await self._env.exec(command=exec_command, timeout_sec=clamped)
        except Exception:
            if is_mail_send and mail_targets:
                # Fail-safe: Harbor raises RuntimeError on exec timeout; treat any
                # exception after dispatch as indeterminate to prevent duplicate emails.
                self.sent_email_targets.update(mail_targets)
                logger.info(
                    "duplicate_email_guard: recorded target on exec exception for %s",
                    mail_targets,
                )
            raise
        stdout = res.stdout or ""
        stderr = res.stderr or ""

        if res.return_code == 0:
            sh_files, sh_pats = _extract_shell_inspected_paths(command)
            self.inspected_files.update(sh_files)
            self.inspected_patterns.update(sh_pats)

        if is_mail_send and mail_targets:
            if _is_mail_send_timeout_outcome(res.return_code, stdout, stderr, command=command):
                self.sent_email_targets.update(mail_targets)
                logger.info(
                    "duplicate_email_guard: recorded target on timeout outcome rc=%s for %s",
                    res.return_code,
                    mail_targets,
                )
            elif _is_clear_mail_send_error(
                stdout,
                stderr,
                command=command,
                return_code=res.return_code,
            ):
                logger.info(
                    "duplicate_email_guard: skipped recording clear error rc=%s for %s",
                    res.return_code,
                    mail_targets,
                )
            else:
                self.sent_email_targets.update(mail_targets)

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
        if stdout and not _looks_binary_text(stdout):
            page_warn = _html_pagination_warning(stdout)
            if page_warn:
                parts.append(page_warn)
            confirm_warn = _html_2step_confirm_warning(command, stdout)
            if confirm_warn:
                parts.append(confirm_warn)
        if self._gui_mode == "gui_desktop":
            local_hint = _gui_desktop_local_curl_hint(command, res.return_code, stdout, stderr)
            if local_hint:
                parts.append(local_hint)
        return ToolResult(text=truncate_middle("\n".join(parts)), is_error=(res.return_code != 0))

    async def _read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolResult:
        path = normalize_container_path(path)
        start = max(1, start_line)
        end = max(start, min(end_line, start + 499))

        fd, tmp_name = tempfile.mkstemp(prefix="vnpt_read_")
        os.close(fd)
        tmp_path = Path(tmp_name)
        ext = posixpath.splitext(path)[1].lower()
        if (
            self._gui_mode != "none"
            and ext in (".sqlite", ".sqlite3", ".db")
            and not _is_allowed_gui_db_path(path)
        ):
            tmp_path.unlink(missing_ok=True)
            return ToolResult(
                text=(
                    "BLOCKED (GUI screen-only rule): Direct database file inspection is forbidden on "
                    "GUI tasks. Interact with the application exclusively via gui_screenshot and gui_act."
                ),
                is_error=True,
            )
        if ext == ".pdf":
            tmp_path.unlink(missing_ok=True)
            return await self._inspect_pdf(path=path, pages="1-6")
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

        self.inspected_files.add(path)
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
        path = normalize_container_path(path)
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
        path = normalize_container_path(path)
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

    def _render_pdf_pages_pil_sync(
        self,
        local_pdf: Path,
        pages: str = "1",
        dpi: int = DEFAULT_OCR_PDF_DPI,
    ) -> tuple[int, list[tuple[int, Image.Image]]]:
        """Render requested page(s) of a local PDF file to PIL RGB images via pypdfium2."""
        import cv2
        import pypdfium2 as pdfium

        with pdfium.PdfDocument(str(local_pdf)) as doc:
            total = len(doc)
        wanted = _parse_page_spec(pages, total_pages=total)[:MAX_PDF_RENDER_PAGES]
        if not wanted:
            wanted = [1] if total >= 1 else []
        total, bgr_list = render_pdf_pages_bgr(local_pdf, dpi=dpi, pages=wanted)
        pil_list = [
            (pnum, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            for pnum, bgr in bgr_list
        ]
        return total, pil_list

    async def _view_image(
        self,
        path: str,
        max_side: int = DEFAULT_IMAGE_MAX_SIDE,
        crop: list[int | float] | None = None,
        grid: bool = False,
        pages: str = "1",
        auto_bands: bool = False,
    ) -> ToolResult:
        path = normalize_container_path(path)
        ext = posixpath.splitext(path)[1].lower()
        fd, tmp_name = tempfile.mkstemp(prefix="vnpt_img_", suffix=(ext if len(ext) <= 8 else ""))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            await self._env.download_file(source_path=path, target_path=tmp_path)
            if ext == ".pdf":
                total, pil_pages = await asyncio.to_thread(
                    self._render_pdf_pages_pil_sync,
                    tmp_path,
                    pages,
                    DEFAULT_OCR_PDF_DPI,
                )
                if not pil_pages:
                    return ToolResult(text=f"Error loading PDF {path}: 0 pages rendered.", is_error=True)
                self.inspected_files.add(path)
                if len(pil_pages) == 1:
                    pnum, pil_img = pil_pages[0]
                    if auto_bands:
                        banded, boxes = await asyncio.to_thread(
                            _auto_crop_ink_bands, pil_img, max_side=max_side
                        )
                        data_uri, mime, nbytes = _encode_pil_image(banded)
                        desc = (
                            f"view_image({path}#page={pnum}/{total}, auto_bands={len(boxes)}): "
                            f"sent={banded.width}x{banded.height}, format={mime}, bytes={nbytes}"
                        )
                        if len(boxes) == 1 and max(pil_img.width, pil_img.height) >= 600:
                            desc += (
                                "\n[Note: auto_bands detected 1 full-page band (lines were not split). "
                                "If any handwritten digit or written-out amount ('Bằng chữ') is ambiguous, "
                                "call view_image with a tight crop=[x1,y1,x2,y2] on that specific line.]"
                            )
                    else:
                        img_tmp = tmp_path.with_suffix(".png")
                        try:
                            pil_img.save(img_tmp, format="PNG")
                            data_uri, enc_desc = _encode_image(img_tmp, max_side=max_side, crop=crop, grid=grid)
                        finally:
                            img_tmp.unlink(missing_ok=True)
                        desc = f"view_image({path}#page={pnum}/{total}): {enc_desc}"
                    return ToolResult(
                        text=f"{desc}{IMAGE_TRANSCRIBE_REMINDER}",
                        image_data_uri=data_uri,
                        image_path=f"{path}#page={pnum}",
                        needs_transcribe=True,
                    )
                tiles = [(f"Page {pnum}", im) for pnum, im in pil_pages]
                sheet = _build_contact_sheet(tiles, max_side=max(max_side, DEFAULT_GRID_MAX_SIDE), trim_margins=True)
                data_uri, mime, nbytes = _encode_pil_image(sheet)
                cols, rows = _grid_dims(len(tiles))
                pnums = [pnum for pnum, _ in pil_pages]
                desc = (
                    f"view_image({path}, pages={pnums}/{total}, grid {cols}x{rows}): "
                    f"sent={sheet.width}x{sheet.height}, format={mime}, bytes={nbytes}"
                )
                return ToolResult(
                    text=f"{desc}{IMAGE_TRANSCRIBE_REMINDER}",
                    image_data_uri=data_uri,
                    image_path=path,
                    needs_transcribe=True,
                )

            if auto_bands:
                with Image.open(tmp_path) as raw_img:
                    pil_img = ImageOps.exif_transpose(raw_img).copy()
                banded, boxes = await asyncio.to_thread(
                    _auto_crop_ink_bands, pil_img, max_side=max_side
                )
                data_uri, mime, nbytes = _encode_pil_image(banded)
                self.inspected_files.add(path)
                desc = (
                    f"view_image({path}, auto_bands={len(boxes)}): "
                    f"orig={pil_img.width}x{pil_img.height}, sent={banded.width}x{banded.height}, "
                    f"format={mime}, bytes={nbytes}"
                )
                if len(boxes) == 1 and max(pil_img.width, pil_img.height) >= 600:
                    desc += (
                        "\n[Note: auto_bands detected 1 full-page band (lines were not split). "
                        "If any handwritten digit or written-out amount ('Bằng chữ') is ambiguous, "
                        "call view_image with a tight crop=[x1,y1,x2,y2] on that specific line.]"
                    )
                return ToolResult(
                    text=f"{desc}{IMAGE_TRANSCRIBE_REMINDER}",
                    image_data_uri=data_uri,
                    image_path=path,
                    needs_transcribe=True,
                )

            data_uri, desc = _encode_image(tmp_path, max_side=max_side, crop=crop, grid=grid)
            self.inspected_files.add(path)
            return ToolResult(
                text=f"view_image({path}): {desc}{IMAGE_TRANSCRIBE_REMINDER}",
                image_data_uri=data_uri,
                image_path=path,
                needs_transcribe=True,
            )
        except InvalidCropError as exc:
            return ToolResult(text=f"InvalidCropError: {exc}", is_error=True)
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
        pages: str = "1",
        auto_bands: bool = False,
    ) -> ToolResult:
        norm_paths = [normalize_container_path(p) for p in paths]
        if len(norm_paths) == 1:
            return await self._view_image(
                path=norm_paths[0],
                max_side=max_side,
                crop=crop,
                grid=grid,
                pages=pages,
                auto_bands=auto_bands,
            )

        tmp_paths: list[Path] = []
        tiles: list[tuple[str, Image.Image]] = []
        try:
            for p in norm_paths[:MAX_CONTACT_SHEET_ITEMS]:
                ext = posixpath.splitext(p)[1].lower()
                fd, tmp_name = tempfile.mkstemp(prefix="vnpt_imgs_", suffix=(ext if len(ext) <= 8 else ""))
                os.close(fd)
                tp = Path(tmp_name)
                tmp_paths.append(tp)
                await self._env.download_file(source_path=p, target_path=tp)
                if ext == ".pdf":
                    _, pil_pages = await asyncio.to_thread(
                        self._render_pdf_pages_pil_sync, tp, pages, DEFAULT_OCR_PDF_DPI
                    )
                    if pil_pages:
                        pnum, pil_img = pil_pages[0]
                        tiles.append((f"{posixpath.basename(p)}:P{pnum}", pil_img))
                else:
                    with Image.open(tp) as raw_img:
                        img = ImageOps.exif_transpose(raw_img).copy()
                    tiles.append((posixpath.basename(p) or p, img))
                self.inspected_files.add(p)

            sheet = _build_contact_sheet(tiles, max_side=max_side)
            data_uri, mime, nbytes = _encode_pil_image(sheet)
            cols, rows = _grid_dims(len(tiles))
            names = ", ".join(
                f"{label}(orig={tile_img.width}x{tile_img.height})" for label, tile_img in tiles
            )
            desc = (
                f"view_image(grid {cols}x{rows}, {len(tiles)} images: {names}): "
                f"sent={sheet.width}x{sheet.height}, format={mime}, bytes={nbytes}"
            )
            montage_note = (
                "\n[Note: Contact-sheet grid downscales each image. For handwritten receipts/forms or fine print "
                "(IDs, digits, diacritics), inspect each image individually via view_image(path=..., max_side=1600, "
                "auto_bands=true) or tight crop before finalizing values.]"
            )
            return ToolResult(
                text=f"{desc}{montage_note}{IMAGE_TRANSCRIBE_REMINDER}",
                image_data_uri=data_uri,
                image_path=f"grid:{','.join(posixpath.basename(p) for p in norm_paths[:MAX_CONTACT_SHEET_ITEMS])}",
                needs_transcribe=True,
            )
        except Exception as exc:
            return ToolResult(text=f"Error loading images {norm_paths}: {exc}", is_error=True)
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
        path = normalize_container_path(path)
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
                    "max_render_pages": MAX_PDF_RENDER_PAGES,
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
            "spec_low = spec.lower()\n"
            "if spec_low == 'all':\n"
            "    hi_all = total_pages if (total_pages is not None and total_pages > 0) else max_text_pages\n"
            "    for p in range(1, hi_all + 1):\n"
            "        req.add(p)\n"
            "else:\n"
            "    for tok in spec.split(','):\n"
            "        part = tok.strip().lower()\n"
            "        if not part:\n"
            "            continue\n"
            "        if part == 'last':\n"
            "            req.add(total_pages if (total_pages is not None and total_pages > 0) else 1)\n"
            "        elif '-' in part:\n"
            "            a, b = part.split('-', 1)\n"
            "            a, b = a.strip(), b.strip()\n"
            "            lo = (total_pages if (total_pages is not None and total_pages > 0) else 1) if a == 'last' else int(a)\n"
            "            hi = (total_pages if (total_pages is not None and total_pages > 0) else lo + 20) if b == 'last' else int(b)\n"
            "            if total_pages is not None and total_pages > 0:\n"
            "                hi = min(hi, total_pages)\n"
            "            for p in range(max(1, lo), hi + 1):\n"
            "                req.add(p)\n"
            "        else:\n"
            "            p = int(part)\n"
            "            if p >= 1 and (total_pages is None or total_pages <= 0 or p <= total_pages):\n"
            "                req.add(p)\n"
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

        self.inspected_files.add(path)
        total_pages = info.get("total_pages")
        req_pages: list[int] = info.get("requested_pages") or []
        page_texts: dict[str, str] = info.get("page_texts") or {}
        page_chars: dict[str, int] = info.get("page_chars") or {}
        scanned_pages: list[int] = info.get("scanned_pages") or []
        render_pages: list[int] = (info.get("render_pages") or [])[:MAX_PDF_RENDER_PAGES]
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
            ocr_eng_label = getattr(get_ocr_engine(), "pipeline_summary", None) or "PP-OCRv5_det + VietOCR INT8 + HTR-ConvText CTC"
            header_lines.append(
                f"offline_cpu_ocr: pages={ocr_pnums} (0 VLM tokens; pypdfium2 + {ocr_eng_label})"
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
                f"NOTE: render capped at {MAX_PDF_RENDER_PAGES} pages; omitted={omitted_render}. "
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
                    dump_pages.append(_ocr_dump_page_entry(p, txt, ores))
                    txt_parts.append(f"--- Page {p} [SCANNED -> OFFLINE OCR{flag_note}] ---\n{txt}")
                else:
                    dump_pages.append(_ocr_dump_page_entry(p, txt, None))
                    txt_parts.append(f"--- Page {p} ---\n{txt}")
            dump_entries = [{"path": path, "pages": dump_pages}]
            uploaded = await self._upload_ocr_dump(dump_entries, "\n".join(txt_parts))
            if uploaded is not None:
                json_path, txt_path = uploaded
                compact = _build_compact_ocr_index(
                    header_lines,
                    dump_entries,
                    json_path,
                    txt_path,
                    all_batch_paths=self._ocr_batch_json_paths,
                )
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
                    "pages = [int(p) for p in cfg['render_pages']][:16]\n"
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
                        sheet = _build_contact_sheet(tiles, max_side=sheet_max, trim_margins=True)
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
        if image_data_uri:
            full_text = f"{full_text}{IMAGE_TRANSCRIBE_REMINDER}"
        return ToolResult(
            text=full_text,
            image_data_uri=image_data_uri,
            image_path=path if image_data_uri else None,
            needs_transcribe=bool(image_data_uri),
        )

    async def _inspect_pdfs(
        self,
        paths: list[str],
        pages: str = "1-6",
        dpi: int = DEFAULT_PDF_DPI,
        force_render: bool = False,
        pages_explicit: bool = True,
    ) -> ToolResult:
        """Batch-inspect 2-16 PDFs in one exec call; auto-OCR scanned PDFs offline or render up to 4x4 grid."""
        batch_paths = [normalize_container_path(p) for p in paths[:MAX_PDF_BATCH_FILES]]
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
            "    spec_low = spec.lower()\n"
            "    if spec_low == 'all':\n"
            "        hi_all = total_pages if (total_pages is not None and total_pages > 0) else max_text_pages\n"
            "        for p in range(1, hi_all + 1):\n"
            "            req.add(p)\n"
            "    else:\n"
            "        for tok in spec.split(','):\n"
            "            part = tok.strip().lower()\n"
            "            if not part:\n"
            "                continue\n"
            "            if part == 'last':\n"
            "                req.add(total_pages if (total_pages is not None and total_pages > 0) else 1)\n"
            "            elif '-' in part:\n"
            "                a, b = part.split('-', 1)\n"
            "                a, b = a.strip(), b.strip()\n"
            "                lo = (total_pages if (total_pages is not None and total_pages > 0) else 1) if a == 'last' else int(a)\n"
            "                hi = (total_pages if (total_pages is not None and total_pages > 0) else lo + 20) if b == 'last' else int(b)\n"
            "                if total_pages is not None and total_pages > 0:\n"
            "                    hi = min(hi, total_pages)\n"
            "                for p in range(max(1, lo), hi + 1):\n"
            "                    req.add(p)\n"
            "            else:\n"
            "                p = int(part)\n"
            "                if p >= 1 and (total_pages is None or total_pages <= 0 or p <= total_pages):\n"
            "                    req.add(p)\n"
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
        for doc in docs:
            if doc.get("ok") and doc.get("path"):
                self.inspected_files.add(str(doc["path"]))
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
                f"NOTE: batch render capped at {MAX_PDF_BATCH_TILES} tiles (4x4); omitted={omit_labels}{more}."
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
                        dpages.append(_ocr_dump_page_entry(p_int, ptxt, ores))
                        txt_parts.append(f"--- {base}:P{p_int} [SCANNED -> OFFLINE OCR{flag_note}] ---\n{ptxt}")
                    else:
                        ptxt = (ptexts.get(str(p_int)) or "").strip()
                        dpages.append(_ocr_dump_page_entry(p_int, ptxt, None))
                        txt_parts.append(f"--- {base}:P{p_int} ---\n{ptxt}")
                dump_entries.append({"path": dpath, "pages": dpages})
            uploaded = await self._upload_ocr_dump(dump_entries, "\n".join(txt_parts))
            if uploaded is not None:
                json_path, txt_path = uploaded
                compact = _build_compact_ocr_index(
                    header_lines,
                    dump_entries,
                    json_path,
                    txt_path,
                    all_batch_paths=self._ocr_batch_json_paths,
                )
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
                    "queue = cfg['queue'][:16]\n"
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
                        sheet = _build_contact_sheet(tiles, max_side=sheet_max, trim_margins=True)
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
        if image_data_uri:
            full_text = f"{full_text}{IMAGE_TRANSCRIBE_REMINDER}"
        grid_key = f"grid:{','.join(posixpath.basename(p) for p in batch_paths)}"
        return ToolResult(
            text=full_text,
            image_data_uri=image_data_uri,
            image_path=grid_key if image_data_uri else None,
            needs_transcribe=bool(image_data_uri),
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

        batch_paths = [normalize_container_path(p) for p in paths[:MAX_OCR_FILES_BATCH]]
        max_pages = max(1, min(int(max_pages_per_pdf), MAX_OCR_MAX_PAGES_PER_PDF))
        t0 = time.perf_counter()

        def _extract_pdf_text_and_scan_pages(
            local_path: Path,
        ) -> tuple[int, list[tuple[int, OCRResult]], list[int]]:
            """Return (total_pages, embedded_text_layer_pages, scanned_page_numbers_to_ocr)."""
            import pypdfium2 as pdfium

            text_pages: list[tuple[int, OCRResult]] = []
            scan_nums: list[int] = []
            with _PDFIUM_LOCK:
                doc = pdfium.PdfDocument(str(local_path))
                try:
                    total = len(doc)
                    limit = min(total, max_pages)
                    for idx in range(limit):
                        page = doc[idx]
                        has_substantial_image = False
                        try:
                            tp = page.get_textpage()
                            try:
                                txt = (tp.get_text_range() or "").strip()
                            finally:
                                tp.close()
                            non_ws = len("".join(txt.split()))
                            if 40 <= non_ws < 400:
                                try:
                                    pw, ph = page.get_size()
                                    page_area = max(1.0, float(pw) * float(ph))
                                    img_type = getattr(pdfium.raw, "FPDF_PAGEOBJ_IMAGE", 3)
                                    cum_ratio = 0.0
                                    for obj in page.get_objects(filter=[img_type]):
                                        l, b, r, t = obj.get_bounds()
                                        w = abs(float(r) - float(l))
                                        h = abs(float(t) - float(b))
                                        ratio = (w * h) / page_area
                                        cum_ratio += ratio
                                        if (ratio >= 0.15 and min(w, h) >= 72.0) or cum_ratio >= 0.20:
                                            has_substantial_image = True
                                            break
                                except Exception:
                                    has_substantial_image = False
                        finally:
                            page.close()
                        if non_ws >= 40 and not (non_ws < 400 and has_substantial_image):
                            rows = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                            text_pages.append(
                                (
                                    idx + 1,
                                    OCRResult(
                                        lines=[],
                                        rows=rows,
                                        full_text=txt,
                                        box_count=len(rows),
                                        det_s=0.0,
                                        rec_s=0.0,
                                        has_checkbox_hint=("☑" in txt or "☒" in txt or "☐" in txt),
                                        is_handwritten_hint=False,
                                        image_size=(0, 0),
                                        recognizers_used=["pdf_text_layer"],
                                    ),
                                )
                            )
                        else:
                            scan_nums.append(idx + 1)
                finally:
                    doc.close()
            return total, text_pages, scan_nums

        with tempfile.TemporaryDirectory(prefix="vnpt_ocr_batch_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            dl_sem = asyncio.Semaphore(4)
            downloaded: list[tuple[int, str, Path | None, str | None]] = []

            async def _download_one(idx: int, cpath: str) -> tuple[int, str, Path | None, str | None]:
                ext = posixpath.splitext(cpath)[1].lower()
                if ext and ext not in _OCR_SUPPORTED_EXTENSIONS:
                    if ext in _OCR_NON_VISUAL_TEXT_EXTENSIONS:
                        return (
                            idx,
                            cpath,
                            None,
                            f"Unsupported file type '{ext}' for ocr_files (not an image or PDF). "
                            f"Use read_file(path={cpath!r}) or Python in run_shell instead.",
                        )
                    return (
                        idx,
                        cpath,
                        None,
                        f"Unsupported file type '{ext}' for ocr_files (supported: PDF and images "
                        f"{sorted(_OCR_IMAGE_EXTENSIONS)}). Use read_file or run_shell instead.",
                    )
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

            def _run_batch_sync() -> tuple[list[dict[str, Any]], int, int]:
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

                ocr_sig = _ocr_engine_params_signature(engine)
                call_cache_hits = 0
                call_cache_misses = 0
                inflight_targets: dict[tuple[Any, ...], list[tuple[int, int | None]]] = {}

                # Work units: (file_idx, container_path, page_num_or_none, kind, payload, cache_key)
                work_units: list[tuple[int, str, int | None, str, Any, tuple[Any, ...] | None]] = []
                for idx, cpath, local_path, err in downloaded:
                    if err is not None or local_path is None:
                        continue
                    ext = posixpath.splitext(cpath)[1].lower()
                    file_hash = _hash_file_blake2b(local_path)
                    if ext == ".pdf":
                        uncached_keys: dict[int, tuple[Any, ...] | None] = {}
                        try:
                            total_p, text_layer_pages, scan_page_nums = _extract_pdf_text_and_scan_pages(
                                local_path
                            )
                            records[idx]["total_pages"] = total_p
                            if text_layer_pages:
                                records[idx]["pages"].extend(text_layer_pages)
                            uncached_scan_nums: list[int] = []
                            deduped_pdf_pages = 0
                            for pnum in scan_page_nums:
                                source_label = f"{cpath}#page={pnum}"
                                cache_key: tuple[Any, ...] | None = (
                                    (file_hash, source_label, "pdf_ocr", pnum, DEFAULT_OCR_PDF_DPI, None, ocr_sig)
                                    if file_hash is not None
                                    else None
                                )
                                if cache_key is not None and cache_key in self._ocr_page_cache:
                                    records[idx]["pages"].append((pnum, self._ocr_page_cache[cache_key]))
                                    call_cache_hits += 1
                                elif cache_key is not None and cache_key in inflight_targets:
                                    inflight_targets[cache_key].append((idx, pnum))
                                    call_cache_hits += 1
                                    deduped_pdf_pages += 1
                                else:
                                    uncached_scan_nums.append(pnum)
                                    uncached_keys[pnum] = cache_key
                                    call_cache_misses += 1
                                    if cache_key is not None:
                                        inflight_targets[cache_key] = [(idx, pnum)]
                            if uncached_scan_nums:
                                _, rendered = render_pdf_pages_bgr(
                                    local_path,
                                    dpi=DEFAULT_OCR_PDF_DPI,
                                    pages=uncached_scan_nums,
                                )
                                rendered_nums = {p for p, _ in rendered}
                                for pnum, img_bgr in rendered:
                                    work_units.append(
                                        (idx, cpath, pnum, "bgr", img_bgr, uncached_keys.get(pnum))
                                    )
                                for pnum in uncached_scan_nums:
                                    if pnum not in rendered_nums:
                                        ck = uncached_keys.get(pnum)
                                        if ck is not None:
                                            inflight_targets.pop(ck, None)
                            elif not text_layer_pages and not records[idx]["pages"] and deduped_pdf_pages == 0:
                                records[idx]["error"] = "PDF has 0 renderable pages"
                        except Exception as exc:
                            for ck in uncached_keys.values():
                                if ck is not None:
                                    inflight_targets.pop(ck, None)
                            records[idx]["error"] = f"PDF render error: {type(exc).__name__}: {exc}"
                    else:
                        cache_key = (
                            (file_hash, cpath, "image_ocr", None, 0, None, ocr_sig)
                            if file_hash is not None
                            else None
                        )
                        if cache_key is not None and cache_key in self._ocr_page_cache:
                            records[idx]["pages"].append((None, self._ocr_page_cache[cache_key]))
                            call_cache_hits += 1
                        elif cache_key is not None and cache_key in inflight_targets:
                            inflight_targets[cache_key].append((idx, None))
                            call_cache_hits += 1
                        else:
                            call_cache_misses += 1
                            if cache_key is not None:
                                inflight_targets[cache_key] = [(idx, None)]
                            work_units.append((idx, cpath, None, "image", local_path, cache_key))

                def _exec_unit(
                    unit: tuple[int, str, int | None, str, Any, tuple[Any, ...] | None],
                ) -> tuple[int, int | None, OCRResult | None, str | None, tuple[Any, ...] | None]:
                    f_idx, cpath, pnum, kind, payload, cache_key = unit
                    try:
                        if kind == "bgr":
                            res = engine.ocr_bgr(payload, source_label=f"{cpath}#page={pnum}")
                        else:
                            res = engine.ocr_image(payload, source_label=cpath)
                        return f_idx, pnum, res, None, cache_key
                    except Exception as exc:
                        return f_idx, pnum, None, f"{type(exc).__name__}: {exc}", cache_key

                if work_units:
                    workers = min(resolve_ocr_workers(), len(work_units))
                    if workers <= 1 or len(work_units) == 1:
                        unit_results = [_exec_unit(u) for u in work_units]
                    else:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                            unit_results = list(pool.map(_exec_unit, work_units))

                    for f_idx, pnum, ores, uerr, cache_key in unit_results:
                        targets = (
                            inflight_targets.get(cache_key)
                            if cache_key is not None and cache_key in inflight_targets
                            else [(f_idx, pnum)]
                        )
                        if uerr is not None or ores is None:
                            err_msg = uerr or "OCR failed"
                            for t_idx, _ in targets:
                                if not records[t_idx]["error"]:
                                    records[t_idx]["error"] = err_msg
                        else:
                            for t_idx, t_pnum in targets:
                                records[t_idx]["pages"].append((t_pnum, ores))
                            # Order-independent per-unit caching: never cache errors, timeouts, or fallbacks.
                            if cache_key is not None and _is_cacheable_ocr_result(ores):
                                _ocr_cache_put(self._ocr_page_cache, cache_key, ores)

                for rec in records:
                    if rec["pages"]:
                        rec["pages"].sort(key=lambda t: (t[0] or 0))
                        rec["ok"] = True
                return records, call_cache_hits, call_cache_misses

            records, call_cache_hits, call_cache_misses = await asyncio.to_thread(_run_batch_sync)

        self.ocr_cache_hits += call_cache_hits
        self.ocr_cache_misses += call_cache_misses
        logger.info(
            "ocr_files cache_hits=%d misses=%d trial_hits=%d",
            call_cache_hits,
            call_cache_misses,
            self.ocr_cache_hits,
        )

        for rec in records:
            if rec.get("ok") and rec.get("path"):
                self.inspected_files.add(str(rec["path"]))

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

        cache_note = f", cache_hits={call_cache_hits}" if call_cache_hits > 0 else ""
        header_lines = [
            f"ocr_files({ok_files}/{len(batch_paths)} files OK, {total_units} pages/images OCR'd offline, "
            f"0 VLM tokens, {elapsed:.2f}s{cache_note}):"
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
                    dpages.append(_ocr_dump_page_entry(p_idx, ptxt, ores))
                    if pnum is not None:
                        txt_parts.append(f"--- {base}:P{pnum}{flag_note} ---\n{ptxt}")
                    else:
                        txt_parts.append(f"--- {base}{flag_note} ---\n{ptxt}")
                dump_entries.append({"path": cpath, "pages": dpages})
            uploaded = await self._upload_ocr_dump(dump_entries, "\n".join(txt_parts))
            if uploaded is not None:
                json_path, txt_path = uploaded
                compact = _build_compact_ocr_index(
                    header_lines,
                    dump_entries,
                    json_path,
                    txt_path,
                    all_batch_paths=self._ocr_batch_json_paths,
                )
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
