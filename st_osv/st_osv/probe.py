"""Stage 0 container probe for st_osv.

Runs a single compound Python 3.12 stdlib script inside the task container to
classify the task surface, snapshot read-only directory SHA-256 hashes, walk
workspace directories, extract PDF/text/XLSX previews, detect legacy encodings,
list images, and inventory available CLI tools.
"""

from __future__ import annotations

import json
import re
from typing import Any

from harbor.environments.base import BaseEnvironment

from st_osv.types import ProbeReport, SurfaceMode

PROBE_START_MARKER = "===ST_OSV_PROBE_JSON_START==="
PROBE_END_MARKER = "===ST_OSV_PROBE_JSON_END==="
LEGACY_MARKER_PREFIX = "[LEGACY_NON_UTF8:"

_GUI_URL_RE = re.compile(r"https?://gui\.local(?::\d+)?(?:/[^\s\"'`<>)\]]*)?", re.IGNORECASE)
_LOCAL_URL_RE = re.compile(
    r"https?://(?:[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?\.local(?::\d+)?|(?:[a-z0-9._-]+:\d+))(?:/[^\s\"'`<>)\]]*)?",
    re.IGNORECASE,
)
_DISPLAY_99_RE = re.compile(r"DISPLAY\s*=\s*:99\b")

# Container-side Python 3.12 stdlib script template.
# Uses only stdlib modules; NO third-party packages required.
_PROBE_SCRIPT_TEMPLATE = r'''
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET

START_MARKER = __START_MARKER__
END_MARKER = __END_MARKER__
LEGACY_PREFIX = __LEGACY_PREFIX__

READONLY_DIRS = ["/app/files", "/app/logs", "/app/du_lieu_cu"]
WALK_DIRS = ["/app/files", "/app/logs", "/app/du_lieu_cu", "/app/output"]
IMAGE_DIRS = ["/app/files", "/app/du_lieu_cu"]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_EXTS = {".txt", ".csv", ".tsv", ".json", ".xml", ".md", ".log", ".ini", ".yaml", ".yml"}
SKIP_GUI_EXTS = {".db", ".sqlite", ".sqlite3", ".sql"}

MAX_HASH_FILES_PER_DIR = 500
MAX_TREE_ENTRIES = 1000
MAX_PDF_FILES = 40
MAX_PDF_CHARS = 60000
MAX_TEXT_FILES = 60
MAX_TEXT_BYTES = 200000
MAX_TEXT_CHARS = 60000
MAX_TOTAL_EXTRACTED_CHARS = 240000
MAX_XLSX_FILES = 15
MAX_XLSX_SHEETS = 12
MAX_XLSX_ROWS = 35
MAX_XLSX_COLS = 30
MIN_PDF_NON_WS_CHARS = 80

CHECK_TOOLS = [
    "pdftotext",
    "libreoffice",
    "xdotool",
    "import",
    "curl",
    "jq",
    "pdftoppm",
    "soffice",
    "gs",
    "tesseract",
    "python3",
]


def safe_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def decode_legacy_summary(raw):
    length = len(raw)
    high_bytes = [b for b in raw if b >= 0x80]
    high_ratio = (len(high_bytes) / length) if length else 0.0
    # Simple heuristic hints for Vietnamese legacy encodings
    hints = []
    # VNI commonly uses 0xD1..0xF9 combos or 0xA1..0xFE after ASCII vowels
    if any(b in (0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE) for b in high_bytes):
        hints.append("possible_TCVN3_or_VISCII")
    if any(b in (0xCC, 0xD2, 0xD3, 0xDE, 0xEC, 0xF2) for b in high_bytes):
        hints.append("possible_CP1258_or_VNI")
    if not hints:
        hints.append("unknown_non_utf8")

    hex_sample = raw[:256].hex()
    latin1_preview = raw[:4000].decode("latin-1", errors="replace")
    cp1258_preview = raw[:4000].decode("cp1258", errors="replace")
    return (
        f"{LEGACY_PREFIX} bytes={length} high_byte_ratio={high_ratio:.3f} hints={','.join(hints)}]\n"
        f"HEX_FIRST_256: {hex_sample}\n"
        f"LATIN1_PREVIEW:\n{latin1_preview}\n"
        f"CP1258_PREVIEW:\n{cp1258_preview}"
    )


def local_tag(tag):
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def col_to_index(cell_ref):
    letters = []
    for ch in cell_ref:
        if ch.isalpha():
            letters.append(ch.upper())
        else:
            break
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1 if idx > 0 else 0


def parse_xlsx(path):
    result = {"sheets": [], "sheet_names": [], "error": None}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            shared_strings = []
            if "xl/sharedStrings.xml" in names:
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root:
                    if local_tag(si.tag) != "si":
                        continue
                    parts = []
                    for elem in si.iter():
                        if local_tag(elem.tag) == "t" and elem.text:
                            parts.append(elem.text)
                    shared_strings.append("".join(parts))

            rels = {}
            if "xl/_rels/workbook.xml.rels" in names:
                rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
                for rel in rel_root:
                    rid = rel.attrib.get("Id")
                    target = rel.attrib.get("Target", "")
                    if rid and target:
                        target = target.lstrip("/")
                        if not target.startswith("xl/"):
                            target = "xl/" + target
                        rels[rid] = target

            sheet_entries = []
            if "xl/workbook.xml" in names:
                wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
                for elem in wb_root.iter():
                    if local_tag(elem.tag) == "sheet":
                        s_name = elem.attrib.get("name", f"Sheet{len(sheet_entries)+1}")
                        rid = None
                        for k, v in elem.attrib.items():
                            if k == "r:id" or local_tag(k) == "id":
                                rid = v
                                break
                        target = rels.get(rid) if rid else None
                        if not target:
                            candidate = f"xl/worksheets/sheet{len(sheet_entries)+1}.xml"
                            target = candidate if candidate in names else None
                        sheet_entries.append((s_name, target))

            if not sheet_entries:
                ws_files = sorted(
                    n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
                )
                for i, wf in enumerate(ws_files, 1):
                    sheet_entries.append((f"Sheet{i}", wf))

            result["sheet_names"] = [s[0] for s in sheet_entries]

            for s_name, target in sheet_entries[:MAX_XLSX_SHEETS]:
                if not target or target not in names:
                    result["sheets"].append({"name": s_name, "error": "missing_worksheet_xml"})
                    continue
                ws_root = ET.fromstring(zf.read(target))
                dimension = None
                rows_out = []
                total_rows_seen = 0
                has_formulas = False
                for elem in ws_root:
                    tag = local_tag(elem.tag)
                    if tag == "dimension":
                        dimension = elem.attrib.get("ref")
                    elif tag == "sheetData":
                        for row_elem in elem:
                            if local_tag(row_elem.tag) != "row":
                                continue
                            total_rows_seen += 1
                            if len(rows_out) >= MAX_XLSX_ROWS:
                                continue
                            row_cells = {}
                            max_col = -1
                            for c_elem in row_elem:
                                if local_tag(c_elem.tag) != "c":
                                    continue
                                c_ref = c_elem.attrib.get("r", "")
                                c_type = c_elem.attrib.get("t", "")
                                col_idx = col_to_index(c_ref) if c_ref else (max_col + 1)
                                if col_idx >= MAX_XLSX_COLS:
                                    continue
                                val = None
                                formula = None
                                inline_text = None
                                for child in c_elem:
                                    ctag = local_tag(child.tag)
                                    if ctag == "v":
                                        val = child.text
                                    elif ctag == "f":
                                        formula = child.text
                                    elif ctag == "is":
                                        t_parts = [
                                            t.text for t in child.iter()
                                            if local_tag(t.tag) == "t" and t.text
                                        ]
                                        inline_text = "".join(t_parts)
                                if c_type == "s" and val is not None:
                                    try:
                                        display_val = shared_strings[int(val)]
                                    except (ValueError, IndexError):
                                        display_val = val
                                elif c_type == "inlineStr":
                                    display_val = inline_text or ""
                                elif c_type == "b" and val is not None:
                                    display_val = "TRUE" if val == "1" else "FALSE"
                                else:
                                    display_val = val if val is not None else ""
                                if formula:
                                    has_formulas = True
                                    cell_repr = f"{display_val} [={formula}]" if display_val != "" else f"[={formula}]"
                                else:
                                    cell_repr = display_val
                                if cell_repr != "":
                                    row_cells[col_idx] = cell_repr
                                    if col_idx > max_col:
                                        max_col = col_idx
                            if row_cells:
                                r_num = row_elem.attrib.get("r", str(total_rows_seen))
                                arr = [row_cells.get(i, "") for i in range(max_col + 1)]
                                rows_out.append({"row": r_num, "cells": arr})
                result["sheets"].append({
                    "name": s_name,
                    "dimension": dimension,
                    "total_rows_seen": total_rows_seen,
                    "has_formulas": has_formulas,
                    "preview_rows": rows_out,
                })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def main():
    os.makedirs("/tmp/work", exist_ok=True)

    has_gui_token = os.path.exists("/app/.gui_token")
    has_x11_socket = os.path.exists("/tmp/.X11-unix/X99")
    has_session = os.path.exists("/app/.session")
    display_env = os.environ.get("DISPLAY") or None
    is_gui_mode = has_gui_token or has_x11_socket

    readonly_hashes = {}
    for d in READONLY_DIRS:
        if not os.path.isdir(d):
            continue
        file_map = {}
        count = 0
        for root, dirs, files in os.walk(d):
            dirs.sort()
            for fname in sorted(files):
                if count >= MAX_HASH_FILES_PER_DIR:
                    break
                fpath = os.path.join(root, fname)
                if not os.path.isfile(fpath):
                    continue
                ext = os.path.splitext(fname)[1].lower()
                if is_gui_mode and ext in SKIP_GUI_EXTS:
                    continue
                rel = os.path.relpath(fpath, d)
                try:
                    file_map[rel] = safe_sha256(fpath)
                    count += 1
                except OSError:
                    pass
            if count >= MAX_HASH_FILES_PER_DIR:
                break
        readonly_hashes[d] = file_map

    files_tree = []
    image_files = []
    pdf_files = []
    text_files = []
    xlsx_files = []

    for d in WALK_DIRS:
        if not os.path.isdir(d):
            continue
        for root, dirs, files in os.walk(d):
            dirs.sort()
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                if not os.path.isfile(fpath):
                    continue
                ext = os.path.splitext(fname)[1].lower()
                if is_gui_mode and ext in SKIP_GUI_EXTS:
                    continue
                try:
                    size = os.path.getsize(fpath)
                except OSError:
                    size = -1
                if len(files_tree) < MAX_TREE_ENTRIES:
                    files_tree.append({"path": fpath, "size": size, "ext": ext})
                if d in IMAGE_DIRS and ext in IMAGE_EXTS:
                    image_files.append(fpath)
                if d in READONLY_DIRS:
                    if ext == ".pdf":
                        pdf_files.append(fpath)
                    elif ext in TEXT_EXTS:
                        text_files.append(fpath)
                    elif ext == ".xlsx":
                        xlsx_files.append(fpath)

    available_tools = [t for t in CHECK_TOOLS if shutil.which(t) is not None]
    has_pdftotext = "pdftotext" in available_tools

    extracted_texts = {}
    scanned_pdfs = []
    total_chars = 0

    for p in pdf_files[:MAX_PDF_FILES]:
        if total_chars >= MAX_TOTAL_EXTRACTED_CHARS:
            break
        if not has_pdftotext:
            scanned_pdfs.append(p)
            continue
        try:
            proc = subprocess.run(
                ["pdftotext", "-layout", p, "-"],
                capture_output=True,
                timeout=15,
                check=False,
            )
            raw_out = proc.stdout or b""
            text = raw_out.decode("utf-8", errors="replace")
            non_ws = len("".join(text.split()))
            if proc.returncode != 0 or non_ws < MIN_PDF_NON_WS_CHARS:
                scanned_pdfs.append(p)
            if text.strip():
                if len(text) > MAX_PDF_CHARS:
                    text = text[:MAX_PDF_CHARS] + "\n...[PDF_TEXT_TRUNCATED]"
                extracted_texts[p] = text
                total_chars += len(text)
        except Exception as exc:
            scanned_pdfs.append(p)
            extracted_texts[p] = f"[PDF_EXTRACT_ERROR: {type(exc).__name__}: {exc}]"

    for p in text_files[:MAX_TEXT_FILES]:
        if total_chars >= MAX_TOTAL_EXTRACTED_CHARS:
            break
        try:
            with open(p, "rb") as f:
                raw = f.read(MAX_TEXT_BYTES)
            file_size = os.path.getsize(p)
            try:
                text = raw.decode("utf-8-sig")
                if file_size > MAX_TEXT_BYTES:
                    text += f"\n...[FILE_TRUNCATED_AT_{MAX_TEXT_BYTES}_OF_{file_size}_BYTES]"
            except UnicodeDecodeError:
                text = decode_legacy_summary(raw)
            if len(text) > MAX_TEXT_CHARS:
                text = text[:MAX_TEXT_CHARS] + "\n...[TEXT_TRUNCATED]"
            extracted_texts[p] = text
            total_chars += len(text)
        except Exception as exc:
            extracted_texts[p] = f"[TEXT_READ_ERROR: {type(exc).__name__}: {exc}]"

    xlsx_previews = {}
    for p in xlsx_files[:MAX_XLSX_FILES]:
        xlsx_previews[p] = parse_xlsx(p)

    payload = {
        "has_gui_token": has_gui_token,
        "has_x11_socket": has_x11_socket,
        "has_session": has_session,
        "display": display_env,
        "readonly_hashes": readonly_hashes,
        "files_tree": files_tree,
        "extracted_texts": extracted_texts,
        "scanned_pdfs": scanned_pdfs,
        "image_files": image_files,
        "xlsx_previews": xlsx_previews,
        "available_tools": available_tools,
    }

    print(START_MARKER)
    print(json.dumps(payload, ensure_ascii=False))
    print(END_MARKER)


if __name__ == "__main__":
    main()
'''


def build_probe_script() -> str:
    """Return the self-contained Python 3.12 stdlib probe script."""
    return (
        _PROBE_SCRIPT_TEMPLATE
        .replace("__START_MARKER__", repr(PROBE_START_MARKER))
        .replace("__END_MARKER__", repr(PROBE_END_MARKER))
        .replace("__LEGACY_PREFIX__", repr(LEGACY_MARKER_PREFIX))
    )


def extract_urls_from_instruction(instruction: str) -> tuple[str | None, list[str]]:
    """Extract GUI URL (gui.local) and internal service URLs from instruction text."""
    trailing = ".,;:)`\"'"
    gui_match = _GUI_URL_RE.search(instruction or "")
    gui_url = gui_match.group(0).rstrip(trailing) if gui_match else None

    service_urls: list[str] = []
    seen: set[str] = set()
    for match in _LOCAL_URL_RE.finditer(instruction or ""):
        url = match.group(0).rstrip(trailing)
        lower = url.lower()
        if "gui.local" in lower:
            if gui_url is None:
                gui_url = url
            continue
        if url not in seen:
            seen.add(url)
            service_urls.append(url)
    return gui_url, service_urls


def classify_surface(
    instruction: str,
    *,
    has_gui_token: bool,
    has_x11_socket: bool,
    has_session: bool,
    display_env: str | None = None,
) -> tuple[SurfaceMode, str | None, str | None, list[str]]:
    """Determine SurfaceMode using strict priority order.

    Priority:
      1. GUI_HTTP: `/app/.gui_token` exists or `gui.local:8000` in instruction.
      2. GUI_X11: `/tmp/.X11-unix/X99` exists or `DISPLAY=:99` in instruction.
      3. HTTP_WEB: `/app/.session` exists or internal service URL in instruction.
      4. CLI_FILES otherwise.
    """
    gui_url, service_urls = extract_urls_from_instruction(instruction)
    instr_has_gui_http = bool(re.search(r"gui\.local:8000", instruction or "", re.IGNORECASE))
    instr_has_x11 = bool(_DISPLAY_99_RE.search(instruction or ""))

    display = display_env
    if not display and (has_x11_socket or instr_has_x11):
        display = ":99"

    if has_gui_token or instr_has_gui_http:
        return SurfaceMode.GUI_HTTP, gui_url or "http://gui.local:8000", display, service_urls

    if has_x11_socket or instr_has_x11:
        return SurfaceMode.GUI_X11, gui_url, display or ":99", service_urls

    if has_session or service_urls:
        return SurfaceMode.HTTP_WEB, gui_url, display, service_urls

    return SurfaceMode.CLI_FILES, gui_url, display, service_urls


def parse_probe_output(stdout: str, stderr: str = "") -> dict[str, Any]:
    """Parse JSON payload emitted by the probe script, tolerating stdout noise."""
    text = stdout or ""
    if PROBE_START_MARKER in text and PROBE_END_MARKER in text:
        after_start = text.split(PROBE_START_MARKER, 1)[1]
        json_str = after_start.split(PROBE_END_MARKER, 1)[0].strip()
        data = json.loads(json_str)
        if isinstance(data, dict):
            return data

    # Fallback: single marker convention
    if "===ST_OSV_PROBE_JSON===" in text:
        tail = text.split("===ST_OSV_PROBE_JSON===", 1)[1].strip()
        # Take first JSON object line or block
        decoder = json.JSONDecoder()
        data, _ = decoder.raw_decode(tail)
        if isinstance(data, dict):
            return data

    # Last resort: outermost JSON object
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace : last_brace + 1]
        data = json.loads(candidate)
        if isinstance(data, dict):
            return data

    raise RuntimeError(
        f"Failed to parse probe JSON output. stdout_len={len(text)}, "
        f"stderr_snippet={stderr[:300]!r}"
    )


def _build_raw_summary(report_fields: dict[str, Any]) -> str:
    extracted = report_fields["extracted_texts"]
    legacy_files = [p for p, t in extracted.items() if t.startswith(LEGACY_MARKER_PREFIX)]
    lines = [
        f"surface={report_fields['surface'].value}",
        f"has_gui_token={report_fields['has_gui_token']} gui_url={report_fields['gui_url']}",
        f"display={report_fields['display']} has_session={report_fields['has_session']}",
        f"service_urls={report_fields['service_urls']}",
        f"files_count={len(report_fields['files_tree'])}",
        f"readonly_dirs={ {k: len(v) for k, v in report_fields['readonly_hashes'].items()} }",
        f"extracted_texts={len(extracted)} legacy_non_utf8={len(legacy_files)}",
        f"scanned_pdfs={len(report_fields['scanned_pdfs'])}",
        f"image_files={len(report_fields['image_files'])}",
        f"xlsx_files={len(report_fields['xlsx_previews'])}",
        f"tools={report_fields['available_tools']}",
    ]
    return " | ".join(lines)


async def run_probe(environment: BaseEnvironment, instruction: str) -> ProbeReport:
    """Execute Stage 0 container probe and return a structured ProbeReport."""
    script = build_probe_script()
    cmd = f"python3 - <<'__ST_OSV_PROBE__'\n{script}\n__ST_OSV_PROBE__"
    exec_result = await environment.exec(cmd, timeout_sec=60)
    stdout = exec_result.stdout or ""
    stderr = exec_result.stderr or ""
    if exec_result.return_code != 0 and PROBE_START_MARKER not in stdout:
        raise RuntimeError(
            f"Probe script failed (rc={exec_result.return_code}): {stderr[:500]}"
        )

    data = parse_probe_output(stdout, stderr)
    has_gui_token = bool(data.get("has_gui_token", False))
    has_x11_socket = bool(data.get("has_x11_socket", False))
    has_session = bool(data.get("has_session", False))
    display_env = data.get("display")

    surface, gui_url, display, service_urls = classify_surface(
        instruction,
        has_gui_token=has_gui_token,
        has_x11_socket=has_x11_socket,
        has_session=has_session,
        display_env=display_env,
    )

    fields: dict[str, Any] = {
        "surface": surface,
        "has_gui_token": has_gui_token,
        "gui_url": gui_url,
        "display": display,
        "has_session": has_session,
        "service_urls": service_urls,
        "readonly_hashes": data.get("readonly_hashes", {}),
        "files_tree": data.get("files_tree", []),
        "extracted_texts": data.get("extracted_texts", {}),
        "scanned_pdfs": data.get("scanned_pdfs", []),
        "image_files": data.get("image_files", []),
        "xlsx_previews": data.get("xlsx_previews", {}),
        "available_tools": data.get("available_tools", []),
    }
    fields["raw_summary"] = _build_raw_summary(fields)
    return ProbeReport(**fields)
