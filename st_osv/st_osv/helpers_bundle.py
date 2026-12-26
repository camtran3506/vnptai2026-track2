"""Self-contained Python 3.12 stdlib helper library uploaded to /tmp/work/kit_helpers.py."""

from __future__ import annotations

KIT_HELPERS_SOURCE = r'''"""kit_helpers.py — Pure Python 3.12 stdlib helpers for ST-OSV container execution."""

from __future__ import annotations

import csv
import html
import io
import json
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
_NS_DECL_RE = re.compile(r'xmlns(?::([A-Za-z0-9_.-]+))?="([^"]+)"')
_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_FORMULA_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!")
_ASSET_EXTS = (
    ".pdf",
    ".xlsx",
    ".xls",
    ".csv",
    ".json",
    ".xml",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".zip",
    ".doc",
    ".docx",
    ".txt",
)
_MOJIBAKE_LATIN1_RE = re.compile(r"(?:Ã[\x80-\xbf]|Ä[\x80-\xbf]|Â[\x80-\xbf]|Æ[\x80-\xbf]|á[º»][\x80-\xbf])")


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _index_to_col_letters(idx: int) -> str:
    n = idx + 1
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def _parse_cell_ref(ref: str) -> tuple[int, int] | None:
    m = _CELL_REF_RE.match(ref.strip())
    if not m:
        return None
    col = _col_letters_to_index(m.group(1))
    row = int(m.group(2)) - 1
    return row, col


def _resolve_sheet_target(target: str) -> str:
    t = target.replace("\\", "/").strip()
    if t.startswith("/"):
        return t.lstrip("/")
    if t.startswith("xl/"):
        return t
    return posixpath.normpath(posixpath.join("xl", t))


def _read_workbook_sheets(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
    rels: dict[str, str] = {}
    rels_name = "xl/_rels/workbook.xml.rels"
    if rels_name in zf.namelist():
        rels_root = ET.fromstring(zf.read(rels_name))
        for rel in rels_root:
            if _local_tag(rel.tag) == "Relationship":
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    rels[rid] = _resolve_sheet_target(target)

    sheets: list[tuple[str, str]] = []
    fallback_idx = 1
    for elem in wb_xml.iter():
        if _local_tag(elem.tag) != "sheet":
            continue
        name = elem.attrib.get("name", f"Sheet{fallback_idx}")
        rid = elem.attrib.get(f"{{{_REL_NS}}}id") or ""
        if not rid:
            for k, v in elem.attrib.items():
                if k.endswith("}id") or k == "id":
                    rid = v
                    break
        target = rels.get(rid, f"xl/worksheets/sheet{fallback_idx}.xml")
        sheets.append((name, target))
        fallback_idx += 1
    return sheets


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for si in root:
        if _local_tag(si.tag) != "si":
            continue
        parts: list[str] = []
        for child in si.iter():
            if _local_tag(child.tag) == "t" and child.text:
                parts.append(child.text)
        strings.append("".join(parts))
    return strings


def _decode_cell_value(cell: ET.Element, shared_strings: list[str]) -> Any:
    ctype = cell.attrib.get("t", "")
    v_text: str | None = None
    f_text: str | None = None
    is_parts: list[str] = []

    for child in cell:
        tag = _local_tag(child.tag)
        if tag == "v" and child.text is not None:
            v_text = child.text
        elif tag == "f" and child.text is not None:
            f_text = child.text
        elif tag == "is":
            for sub in child.iter():
                if _local_tag(sub.tag) == "t" and sub.text:
                    is_parts.append(sub.text)

    if ctype == "inlineStr":
        return "".join(is_parts)
    if ctype == "s":
        if v_text is None:
            return None
        try:
            idx = int(float(v_text))
            return shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
        except ValueError:
            return v_text
    if ctype == "b":
        return (v_text or "").strip() == "1"
    if ctype in ("str", "e"):
        return v_text if v_text is not None else (f"={f_text}" if f_text is not None else "")
    if v_text is not None and v_text != "":
        try:
            num = float(v_text)
            if num.is_integer() and "." not in v_text and "e" not in v_text.lower():
                return int(v_text)
            return int(num) if num.is_integer() and abs(num) < 1e15 else num
        except ValueError:
            return v_text
    if f_text is not None:
        return f"={f_text}"
    return None


def _parse_sheet_rows(xml_bytes: bytes, shared_strings: list[str]) -> list[list[Any]]:
    root = ET.fromstring(xml_bytes)
    grid: dict[int, dict[int, Any]] = {}
    max_row = -1
    max_col = -1
    cur_row = -1

    for elem in root.iter():
        if _local_tag(elem.tag) != "row":
            continue
        r_attr = elem.attrib.get("r")
        row_idx = int(r_attr) - 1 if (r_attr and r_attr.isdigit()) else cur_row + 1
        cur_row = row_idx
        row_map = grid.setdefault(row_idx, {})
        cur_col = -1
        for cell in elem:
            if _local_tag(cell.tag) != "c":
                continue
            ref = cell.attrib.get("r", "")
            parsed_ref = _parse_cell_ref(ref) if ref else None
            if parsed_ref is not None:
                c_row, c_col = parsed_ref
                row_idx_use = c_row
            else:
                row_idx_use = row_idx
                c_col = cur_col + 1
            cur_col = c_col
            val = _decode_cell_value(cell, shared_strings)
            grid.setdefault(row_idx_use, {})[c_col] = val
            if row_idx_use > max_row:
                max_row = row_idx_use
            if c_col > max_col:
                max_col = c_col

    if max_row < 0 or max_col < 0:
        return []

    rows: list[list[Any]] = []
    width = max_col + 1
    for r in range(max_row + 1):
        rmap = grid.get(r)
        if not rmap:
            rows.append([None] * width)
        else:
            rows.append([rmap.get(c) for c in range(width)])
    return rows


def read_xlsx(path: str | Path, sheet: str | int | None = None) -> dict[str, list[list[Any]]] | list[list[Any]]:
    """Read an OOXML .xlsx file safely using Python stdlib only.

    Uses exact sparse column-reference indexing so missing cells never cause IndexError.
    If `sheet` is None, returns `{sheet_name: rows}`. Otherwise returns `rows` for that sheet.
    """
    p = Path(path)
    with zipfile.ZipFile(p, "r") as zf:
        names = set(zf.namelist())
        shared = _read_shared_strings(zf)
        sheets = _read_workbook_sheets(zf)
        if sheet is not None:
            selected: tuple[str, str] | None = None
            if isinstance(sheet, int):
                if 0 <= sheet < len(sheets):
                    selected = sheets[sheet]
            else:
                for sname, target in sheets:
                    if sname == sheet:
                        selected = (sname, target)
                        break
            if selected is None:
                raise KeyError(f"Sheet {sheet!r} not found in {p}. Available: {[s[0] for s in sheets]}")
            if selected[1] not in names:
                raise FileNotFoundError(f"Sheet XML {selected[1]} missing in {p}")
            return _parse_sheet_rows(zf.read(selected[1]), shared)

        result: dict[str, list[list[Any]]] = {}
        for sname, target in sheets:
            if target in names:
                result[sname] = _parse_sheet_rows(zf.read(target), shared)
        return result


def _register_xml_namespaces(xml_bytes: bytes) -> str:
    text = xml_bytes.decode("utf-8", errors="ignore")
    head = text[:2000]
    default_ns = _MAIN_NS
    for prefix, uri in _NS_DECL_RE.findall(head):
        if not prefix:
            default_ns = uri
            ET.register_namespace("", uri)
        else:
            ET.register_namespace(prefix, uri)
    return default_ns


def _normalize_updates(updates: dict[Any, Any]) -> dict[tuple[int, int], tuple[str, Any]]:
    norm: dict[tuple[int, int], tuple[str, Any]] = {}
    for key, val in updates.items():
        if isinstance(key, tuple) and len(key) == 2:
            r1, c1 = int(key[0]), int(key[1])
            ref = f"{_index_to_col_letters(c1 - 1)}{r1}"
            norm[(r1 - 1, c1 - 1)] = (ref, val)
        else:
            ref = str(key).strip().upper()
            parsed = _parse_cell_ref(ref)
            if parsed is None:
                raise ValueError(f"Invalid cell reference: {key!r}")
            norm[parsed] = (ref, val)
    return norm


def _apply_value_to_cell(cell: ET.Element, val: Any, ns: str) -> None:
    def _q(local: str) -> str:
        return f"{{{ns}}}{local}" if ns else local

    # Remove old value/formula/inline string elements while preserving style `s`
    for child in list(cell):
        if _local_tag(child.tag) in ("v", "f", "is"):
            cell.remove(child)

    if val is None:
        cell.attrib.pop("t", None)
        return

    if isinstance(val, bool):
        cell.attrib["t"] = "b"
        v_el = ET.SubElement(cell, _q("v"))
        v_el.text = "1" if val else "0"
        return

    if isinstance(val, (int, float)):
        cell.attrib.pop("t", None)
        v_el = ET.SubElement(cell, _q("v"))
        v_el.text = str(val)
        return

    s = str(val)
    if s.startswith("="):
        # Clear cached <v> so LibreOffice recalculates the formula cleanly.
        cell.attrib.pop("t", None)
        f_el = ET.SubElement(cell, _q("f"))
        f_el.text = s[1:]
        return

    cell.attrib["t"] = "inlineStr"
    is_el = ET.SubElement(cell, _q("is"))
    t_el = ET.SubElement(is_el, _q("t"))
    if s.startswith(" ") or s.endswith(" ") or "\n" in s:
        t_el.attrib["{http://www.w3.org/XML/1998/namespace}space"] = "preserve"
    t_el.text = s


def _scan_xlsx_formula_errors(path: Path) -> list[str]:
    errs: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if not (name.startswith("xl/worksheets/") and name.endswith(".xml")):
                continue
            root = ET.fromstring(zf.read(name))
            for c in root.iter():
                if _local_tag(c.tag) != "c":
                    continue
                ctype = c.attrib.get("t", "")
                for ch in c:
                    if _local_tag(ch.tag) == "v" and ch.text:
                        txt = ch.text.strip()
                        if ctype == "e" or any(tok in txt for tok in _FORMULA_ERRORS):
                            errs.append(f"{name}:{c.attrib.get('r', '?')}={txt}")
    return errs


def write_xlsx_cells(
    src_path: str | Path,
    dst_path: str | Path,
    sheet: str | int,
    updates: dict[Any, Any],
    recalc: bool = True,
) -> dict[str, Any]:
    """Update targeted cells in an OOXML .xlsx preserving untouched sheets/styles/rels verbatim."""
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    norm_updates = _normalize_updates(updates)

    with zipfile.ZipFile(src, "r") as zin:
        sheets = _read_workbook_sheets(zin)
        target_xml_path: str | None = None
        if isinstance(sheet, int):
            if 0 <= sheet < len(sheets):
                target_xml_path = sheets[sheet][1]
        else:
            for sname, spath in sheets:
                if sname == sheet:
                    target_xml_path = spath
                    break
        if target_xml_path is None:
            raise KeyError(f"Sheet {sheet!r} not found in {src}. Available: {[s[0] for s in sheets]}")

        raw_sheet = zin.read(target_xml_path)
        ns = _register_xml_namespaces(raw_sheet)
        root = ET.fromstring(raw_sheet)

        def _q(local: str) -> str:
            return f"{{{ns}}}{local}" if ns else local

        sheet_data = None
        for elem in root:
            if _local_tag(elem.tag) == "sheetData":
                sheet_data = elem
                break
        if sheet_data is None:
            sheet_data = ET.SubElement(root, _q("sheetData"))

        # Index existing rows
        rows_by_idx: dict[int, ET.Element] = {}
        for row_el in sheet_data:
            if _local_tag(row_el.tag) == "row" and row_el.attrib.get("r", "").isdigit():
                rows_by_idx[int(row_el.attrib["r"]) - 1] = row_el

        # Group updates by row
        by_row: dict[int, list[tuple[int, str, Any]]] = {}
        for (r_idx, c_idx), (ref, val) in norm_updates.items():
            by_row.setdefault(r_idx, []).append((c_idx, ref, val))

        for r_idx, cell_updates in by_row.items():
            row_el = rows_by_idx.get(r_idx)
            if row_el is None:
                row_el = ET.Element(_q("row"), {"r": str(r_idx + 1)})
                # Insert row in numeric order
                inserted = False
                for pos, existing in enumerate(list(sheet_data)):
                    er = existing.attrib.get("r", "")
                    if er.isdigit() and int(er) > r_idx + 1:
                        sheet_data.insert(pos, row_el)
                        inserted = True
                        break
                if not inserted:
                    sheet_data.append(row_el)
                rows_by_idx[r_idx] = row_el

            cells_by_col: dict[int, ET.Element] = {}
            for c_el in list(row_el):
                if _local_tag(c_el.tag) == "c":
                    pr = _parse_cell_ref(c_el.attrib.get("r", ""))
                    if pr is not None:
                        cells_by_col[pr[1]] = c_el

            for c_idx, ref, val in cell_updates:
                c_el = cells_by_col.get(c_idx)
                if c_el is None:
                    c_el = ET.Element(_q("c"), {"r": ref})
                    inserted = False
                    for pos, existing in enumerate(list(row_el)):
                        pr = _parse_cell_ref(existing.attrib.get("r", ""))
                        if pr is not None and pr[1] > c_idx:
                            row_el.insert(pos, c_el)
                            inserted = True
                            break
                    if not inserted:
                        row_el.append(c_el)
                    cells_by_col[c_idx] = c_el
                _apply_value_to_cell(c_el, val, ns)

        new_sheet_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".xlsx_tmp_", suffix=".xlsx", dir=str(dst.parent))
        os.close(tmp_fd)
        try:
            with zipfile.ZipFile(tmp_name, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    data = new_sheet_bytes if info.filename == target_xml_path else zin.read(info.filename)
                    zout.writestr(info, data)
            os.replace(tmp_name, dst)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    result: dict[str, Any] = {
        "dst_path": str(dst),
        "updated": len(norm_updates),
        "recalc_ok": True,
        "formula_errors": [],
    }
    if recalc and shutil.which("libreoffice"):
        with tempfile.TemporaryDirectory(prefix="lo_recalc_") as tmpdir:
            proc = subprocess.run(
                ["libreoffice", "--headless", "--convert-to", "xlsx", "--outdir", tmpdir, str(dst)],
                capture_output=True,
                text=True,
                timeout=45,
            )
            recalc_file = Path(tmpdir) / dst.name
            if proc.returncode != 0 or not recalc_file.exists():
                result["recalc_ok"] = False
                result["recalc_stderr"] = (proc.stderr or proc.stdout)[:500]
            else:
                ferrs = _scan_xlsx_formula_errors(recalc_file)
                result["formula_errors"] = ferrs
                result["recalc_ok"] = len(ferrs) == 0
    return result


def read_pdf(path: str | Path, layout: bool = True) -> str:
    """Extract UTF-8 text from a PDF using pdftotext."""
    if not shutil.which("pdftotext"):
        raise RuntimeError("pdftotext is not available in container PATH")
    cmd = ["pdftotext"]
    if layout:
        cmd.append("-layout")
    cmd.extend([str(path), "-"])
    proc = subprocess.run(cmd, capture_output=True, timeout=30)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"pdftotext failed (rc={proc.returncode}) on {path}: {err}")
    return proc.stdout.decode("utf-8", errors="replace")


def read_session(path: str | Path = "/app/.session") -> str:
    """Read stripped session cookie string from /app/.session."""
    return Path(path).read_text(encoding="utf-8", errors="replace").strip()


def _decode_http_body(raw: bytes, headers: dict[str, str]) -> str:
    ct = headers.get("Content-Type") or headers.get("content-type") or ""
    m = re.search(r"charset=([^\s;]+)", ct, re.IGNORECASE)
    charset = m.group(1).strip('"\'') if m else "utf-8"
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def http_get(
    url: str,
    cookie: str | None = None,
    timeout: int = 20,
    headers: dict[str, str] | None = None,
    raise_for_status: bool = True,
) -> dict[str, Any]:
    """Perform an HTTP GET request preserving exact URL case."""
    req_headers: dict[str, str] = {"User-Agent": "st-osv-helpers/2.0"}
    if cookie:
        req_headers["Cookie"] = cookie.strip()
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            resp_headers = dict(resp.headers.items())
            body = _decode_http_body(raw, resp_headers)
            return {
                "status": int(resp.status),
                "url": resp.geturl(),
                "headers": resp_headers,
                "body": body,
            }
    except urllib.error.HTTPError as exc:
        raw = exc.read() if exc.fp is not None else b""
        resp_headers = dict(exc.headers.items()) if exc.headers else {}
        body = _decode_http_body(raw, resp_headers)
        if raise_for_status:
            raise RuntimeError(f"HTTP GET {exc.code} for {url}: {body[:300]}") from exc
        return {
            "status": int(exc.code),
            "url": exc.geturl() or url,
            "headers": resp_headers,
            "body": body,
        }


def http_post(
    url: str,
    data: Any = None,
    content_type: str = "application/x-www-form-urlencoded",
    cookie: str | None = None,
    timeout: int = 20,
    headers: dict[str, str] | None = None,
    raise_for_status: bool = True,
) -> dict[str, Any]:
    """Perform an HTTP POST request with UTF-8 form or JSON body encoding."""
    if data is None:
        payload = b""
    elif isinstance(data, (bytes, bytearray)):
        payload = bytes(data)
    elif "json" in content_type.lower() and not isinstance(data, str):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
    elif isinstance(data, dict):
        payload = urllib.parse.urlencode(data, doseq=True).encode("utf-8")
    else:
        payload = str(data).encode("utf-8")

    req_headers: dict[str, str] = {
        "User-Agent": "st-osv-helpers/2.0",
        "Content-Type": content_type,
    }
    if cookie:
        req_headers["Cookie"] = cookie.strip()
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=payload, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            resp_headers = dict(resp.headers.items())
            body = _decode_http_body(raw, resp_headers)
            return {
                "status": int(resp.status),
                "url": resp.geturl(),
                "headers": resp_headers,
                "body": body,
            }
    except urllib.error.HTTPError as exc:
        raw = exc.read() if exc.fp is not None else b""
        resp_headers = dict(exc.headers.items()) if exc.headers else {}
        body = _decode_http_body(raw, resp_headers)
        if raise_for_status:
            raise RuntimeError(f"HTTP POST {exc.code} for {url}: {body[:300]}") from exc
        return {
            "status": int(exc.code),
            "url": exc.geturl() or url,
            "headers": resp_headers,
            "body": body,
        }


class _StructuredHTMLParser(HTMLParser):
    def __init__(self, base_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self._skip_depth = 0
        self.text_parts: list[str] = []

        self.links: list[dict[str, str]] = []
        self._cur_link: dict[str, Any] | None = None

        self.tables: list[dict[str, Any]] = []
        self._table_stack: list[dict[str, Any]] = []

        self.forms: list[dict[str, Any]] = []
        self._cur_form: dict[str, Any] | None = None
        self._cur_select: dict[str, Any] | None = None
        self._cur_option: dict[str, Any] | None = None
        self._cur_textarea: dict[str, Any] | None = None
        self._cur_button: dict[str, Any] | None = None

    def _finalize_option(self) -> None:
        if self._cur_option is not None and self._cur_select is not None:
            text = re.sub(r"\s+", " ", "".join(self._cur_option["text_parts"])).strip()
            val = self._cur_option["value"] if self._cur_option["value"] is not None else text
            self._cur_select["options"].append(
                {"value": val, "text": text, "selected": self._cur_option["selected"]}
            )
            self._cur_option = None

    def _finalize_select(self) -> None:
        self._finalize_option()
        if self._cur_select is not None:
            sel = self._cur_select
            options = sel["options"]
            selected_opts = [o["value"] for o in options if o["selected"]]
            if sel["multiple"]:
                sel["selected_values"] = selected_opts
                sel["selected_value"] = selected_opts[0] if selected_opts else ""
                sel["value"] = sel["selected_value"]
            else:
                val = selected_opts[-1] if selected_opts else (options[0]["value"] if options else "")
                sel["selected_values"] = [val] if (val != "" or selected_opts) else []
                sel["selected_value"] = val
                sel["value"] = val
            self._cur_select = None

    def _finalize_textarea(self) -> None:
        if self._cur_textarea is not None:
            self._cur_textarea["value"] = "".join(self._cur_textarea.pop("value_parts"))
            self._cur_textarea = None

    def _finalize_button(self) -> None:
        if self._cur_button is not None:
            text = re.sub(r"\s+", " ", "".join(self._cur_button.pop("text_parts"))).strip()
            self._cur_button["text"] = text
            self._cur_button = None

    def _resolve(self, href: str) -> str:
        # Preserve exact URL case (M-302 != m-302)
        if not href:
            return self.base_url
        if not self.base_url:
            return href
        return urllib.parse.urljoin(self.base_url, href)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr = {k.lower(): (v if v is not None else "") for k, v in attrs}

        if t in ("script", "style", "noscript"):
            self._skip_depth += 1
            return

        if t == "a":
            href = attr.get("href", "")
            self._cur_link = {"href": href, "url": self._resolve(href), "text_parts": []}
        elif t == "table":
            self._table_stack.append({"rows": [], "cur_row": None, "cur_cell": None})
        elif t == "tr" and self._table_stack:
            self._table_stack[-1]["cur_row"] = {"cells": [], "is_header": False}
        elif t in ("td", "th") and self._table_stack:
            row = self._table_stack[-1]["cur_row"]
            if row is not None:
                if t == "th":
                    row["is_header"] = True
                self._table_stack[-1]["cur_cell"] = []
        elif t == "form":
            action = attr.get("action", "")
            self._cur_form = {
                "action": action,
                "resolved_action": self._resolve(action),
                "method": (attr.get("method") or "GET").upper(),
                "enctype": attr.get("enctype") or "application/x-www-form-urlencoded",
                "fields": [],
            }
        elif t == "input" and self._cur_form is not None:
            field = {
                "tag": "input",
                "name": attr.get("name", ""),
                "type": (attr.get("type") or "text").lower(),
                "value": attr.get("value", ""),
                "checked": "checked" in attr,
                "required": "required" in attr,
                "disabled": "disabled" in attr,
                "placeholder": attr.get("placeholder", ""),
            }
            self._cur_form["fields"].append(field)
        elif t == "select" and self._cur_form is not None:
            self._finalize_select()
            self._cur_select = {
                "tag": "select",
                "name": attr.get("name", ""),
                "type": "select",
                "multiple": "multiple" in attr,
                "required": "required" in attr,
                "disabled": "disabled" in attr,
                "options": [],
            }
            self._cur_form["fields"].append(self._cur_select)
        elif t == "option" and self._cur_select is not None:
            self._finalize_option()
            self._cur_option = {
                "value": attr.get("value"),
                "selected": "selected" in attr,
                "text_parts": [],
            }
        elif t == "textarea" and self._cur_form is not None:
            self._finalize_textarea()
            self._cur_textarea = {
                "tag": "textarea",
                "name": attr.get("name", ""),
                "type": "textarea",
                "required": "required" in attr,
                "disabled": "disabled" in attr,
                "placeholder": attr.get("placeholder", ""),
                "value_parts": [],
            }
            self._cur_form["fields"].append(self._cur_textarea)
        elif t == "button" and self._cur_form is not None:
            self._finalize_button()
            self._cur_button = {
                "tag": "button",
                "name": attr.get("name", ""),
                "type": (attr.get("type") or "submit").lower(),
                "value": attr.get("value", ""),
                "disabled": "disabled" in attr,
                "text_parts": [],
            }
            if "formaction" in attr:
                self._cur_button["formaction"] = self._resolve(attr.get("formaction", ""))
            if "formmethod" in attr:
                self._cur_button["formmethod"] = (attr.get("formmethod") or "").upper()
            self._cur_form["fields"].append(self._cur_button)

        if t in ("br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4"):
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return

        if t == "a" and self._cur_link is not None:
            text = re.sub(r"\s+", " ", "".join(self._cur_link["text_parts"])).strip()
            self.links.append(
                {
                    "href": self._cur_link["href"],
                    "url": self._cur_link["url"],
                    "text": text,
                }
            )
            self._cur_link = None
        elif t in ("td", "th") and self._table_stack:
            tbl = self._table_stack[-1]
            if tbl["cur_row"] is not None and tbl["cur_cell"] is not None:
                cell_text = re.sub(r"\s+", " ", "".join(tbl["cur_cell"])).strip()
                tbl["cur_row"]["cells"].append(cell_text)
                tbl["cur_cell"] = None
        elif t == "tr" and self._table_stack:
            tbl = self._table_stack[-1]
            if tbl["cur_row"] is not None:
                if tbl["cur_row"]["cells"]:
                    tbl["rows"].append(tbl["cur_row"])
                tbl["cur_row"] = None
        elif t == "table" and self._table_stack:
            tbl = self._table_stack.pop()
            rows = tbl["rows"]
            if rows:
                if rows[0]["is_header"]:
                    headers = rows[0]["cells"]
                    body_rows = [r["cells"] for r in rows[1:]]
                else:
                    headers = rows[0]["cells"]
                    body_rows = [r["cells"] for r in rows[1:]]
                self.tables.append({"headers": headers, "rows": body_rows})
        elif t == "option":
            self._finalize_option()
        elif t == "select":
            self._finalize_select()
        elif t == "textarea":
            self._finalize_textarea()
        elif t == "button":
            self._finalize_button()
        elif t == "form" and self._cur_form is not None:
            self._finalize_select()
            self._finalize_textarea()
            self._finalize_button()
            default_body: dict[str, Any] = {}
            required_fields: list[str] = []
            for fld in self._cur_form["fields"]:
                if fld.get("disabled"):
                    continue
                fname = fld.get("name") or ""
                if not fname:
                    continue
                if fld.get("required") and fname not in required_fields:
                    required_fields.append(fname)
                ftag = fld.get("tag", "")
                ftype = fld.get("type", "")
                if ftag == "input":
                    if ftype in ("submit", "button", "reset", "image", "file"):
                        continue
                    if ftype in ("checkbox", "radio"):
                        if not fld.get("checked"):
                            continue
                        val = fld.get("value") if fld.get("value") != "" else "on"
                        if ftype == "checkbox" and fname in default_body:
                            prev = default_body[fname]
                            default_body[fname] = (prev + [val]) if isinstance(prev, list) else [prev, val]
                        else:
                            default_body[fname] = val
                    else:
                        default_body[fname] = fld.get("value", "")
                elif ftag == "select":
                    if fld.get("multiple"):
                        default_body[fname] = list(fld.get("selected_values") or [])
                    else:
                        default_body[fname] = fld.get("selected_value", "")
                elif ftag == "textarea":
                    default_body[fname] = fld.get("value", "")
            self._cur_form["default_body"] = default_body
            self._cur_form["required_fields"] = required_fields
            self.forms.append(self._cur_form)
            self._cur_form = None

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self.text_parts.append(data)
        if self._cur_link is not None:
            self._cur_link["text_parts"].append(data)
        if self._table_stack and self._table_stack[-1]["cur_cell"] is not None:
            self._table_stack[-1]["cur_cell"].append(data)
        if self._cur_option is not None:
            self._cur_option["text_parts"].append(data)
        if self._cur_textarea is not None:
            self._cur_textarea["value_parts"].append(data)
        if self._cur_button is not None:
            self._cur_button["text_parts"].append(data)


def parse_html(html_text: str, base_url: str = "") -> dict[str, Any]:
    """Parse HTML into structured text, links, tables, forms, and attachments preserving URL case."""
    parser = _StructuredHTMLParser(base_url=base_url)
    parser.feed(html_text)
    parser.close()

    raw_text = html.unescape("".join(parser.text_parts))
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_text.splitlines()]
    clean_text = "\n".join(ln for ln in lines if ln)

    attachments: list[dict[str, str]] = []
    seen_att: set[str] = set()
    for link in parser.links:
        parsed_url = urllib.parse.urlsplit(link["url"])
        ext = Path(parsed_url.path).suffix.lower()
        if ext in _ASSET_EXTS and link["url"] not in seen_att:
            seen_att.add(link["url"])
            attachments.append(
                {
                    "href": link["href"],
                    "url": link["url"],
                    "text": link["text"],
                    "ext": ext,
                }
            )

    return {
        "text": clean_text,
        "links": parser.links,
        "tables": parser.tables,
        "forms": parser.forms,
        "attachments": attachments,
    }


def build_form_mutation(
    form: dict[str, Any],
    overrides: dict[str, Any] | None = None,
    *,
    description: str = "",
    verify_url: str | None = None,
    verify_contains: list[str] | str | None = None,
    verify_not_contains: list[str] | str | None = None,
    submit_name: str | None = None,
    strict_required: bool = True,
) -> dict[str, Any]:
    """Build a staged_mutations.json entry directly from a parse_html() form dict.

    Preserves exact resolved_action URL, HTTP method, hidden/CSRF inputs, and default
    control values while applying overrides and validating required_fields.
    """
    url = str(form.get("resolved_action") or form.get("action") or "").strip()
    if not url or not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError(f"Form has invalid or unresolved action URL: {url!r}")

    method = str(form.get("method") or "POST").strip().upper()
    if method == "GET":
        method = "POST"

    body: dict[str, Any] = dict(form.get("default_body") or {})
    if submit_name:
        for fld in form.get("fields") or []:
            if fld.get("name") == submit_name and fld.get("type") == "submit":
                body[submit_name] = fld.get("value", "")
                if fld.get("formaction"):
                    url = str(fld["formaction"]).strip()
                if fld.get("formmethod"):
                    method = str(fld["formmethod"]).strip().upper()
                break

    if overrides:
        for k, v in overrides.items():
            body[str(k)] = v

    if strict_required:
        missing_req = [
            req_name
            for req_name in (form.get("required_fields") or [])
            if body.get(req_name) in (None, "", [])
        ]
        if missing_req:
            raise ValueError(
                f"Form mutation for {url} is missing required non-empty field(s): {missing_req}"
            )

    enctype = str(form.get("enctype") or "application/x-www-form-urlencoded").strip()
    entry: dict[str, Any] = {
        "url": url,
        "method": method,
        "content_type": enctype,
        "body": body,
        "description": description or f"{method} {url}",
    }
    if verify_url:
        entry["verify_url"] = verify_url
    if verify_contains is not None:
        entry["verify_contains"] = verify_contains
    if verify_not_contains is not None:
        entry["verify_not_contains"] = verify_not_contains
    return entry


def norm_phone(s: Any) -> str:
    """Normalize Vietnamese/international phone strings to canonical leading-0 digits."""
    if s is None:
        return ""
    raw = str(s).strip()
    digits = re.sub(r"\D+", "", raw)
    if digits.startswith("0084") and len(digits) >= 13:
        digits = "0" + digits[4:]
    elif digits.startswith("84") and len(digits) in (11, 12):
        digits = "0" + digits[2:]
    return digits


def parse_vnd(s: Any, default: int | None = None) -> int:
    """Parse Vietnamese/English VND currency strings into an exact integer."""
    if isinstance(s, bool):
        raise ValueError(f"Cannot parse bool as VND: {s!r}")
    if isinstance(s, int):
        return s
    if isinstance(s, float):
        return int(round(s))
    raw = str(s or "").strip()
    if not raw:
        if default is not None:
            return default
        raise ValueError("Empty VND string")

    negative = False
    if (raw.startswith("(") and raw.endswith(")")) or raw.startswith("-"):
        negative = True
    work = raw.strip("()+- ").lower()

    multiplier = 1
    if re.search(r"\b(tỷ|ty|billion|bn)\b", work):
        multiplier = 1_000_000_000
    elif re.search(r"\b(triệu|trieu|tr|million|mn)\b", work):
        multiplier = 1_000_000
    elif re.search(r"\b(nghìn|nghin|ngàn|ngan)\b", work) or re.search(r"\d\s*k\b", work):
        multiplier = 1_000

    # Strip currency tokens
    work = re.sub(r"(vnd|vnđ|đồng|dong|đ|₫|tỷ|ty|triệu|trieu|tr|nghìn|nghin|ngàn|ngan|billion|bn|million|mn|k)", "", work)
    work = re.sub(r"[\s\u00a0]+", "", work)
    if not work:
        if default is not None:
            return default
        raise ValueError(f"Could not parse VND amount: {raw!r}")

    if multiplier > 1:
        num_str = work.replace(",", ".")
        # Handle multiple dots if malformed
        if num_str.count(".") > 1:
            num_str = num_str.replace(".", "")
        val = int(round(float(num_str) * multiplier))
    else:
        # Handle decimal suffixes like .00 or ,00
        if "," in work and "." in work:
            if work.rfind(",") > work.rfind("."):
                # 1.234.567,00
                work = work.replace(".", "").replace(",", ".")
            else:
                # 1,234,567.00
                work = work.replace(",", "")
            val = int(round(float(work)))
        elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", work):
            val = int(work.replace(".", ""))
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", work):
            val = int(work.replace(",", ""))
        elif re.fullmatch(r"\d+[.,]\d{1,2}", work):
            val = int(round(float(work.replace(",", "."))))
        else:
            digits = re.sub(r"\D+", "", work)
            if not digits:
                if default is not None:
                    return default
                raise ValueError(f"Could not parse VND amount: {raw!r}")
            val = int(digits)

    return -val if negative else val


def check_mojibake(text: str) -> dict[str, Any]:
    """Detect Unicode replacement chars and common Vietnamese mojibake markers."""
    s = str(text or "")
    repl_count = s.count("\ufffd")
    latin1_hits = len(_MOJIBAKE_LATIN1_RE.findall(s))
    high_bytes = sum(1 for ch in s if 0x80 <= ord(ch) <= 0x9F)
    samples: list[str] = []
    if repl_count:
        idx = s.find("\ufffd")
        samples.append(s[max(0, idx - 20) : idx + 25])
    m = _MOJIBAKE_LATIN1_RE.search(s)
    if m:
        samples.append(s[max(0, m.start() - 15) : m.end() + 20])
    ok = (repl_count == 0) and (latin1_hits == 0) and (high_bytes == 0)
    return {
        "ok": ok,
        "replacement_count": repl_count,
        "latin1_mojibake_hits": latin1_hits,
        "high_byte_hits": high_bytes,
        "samples": samples,
    }


def save_json(path: str | Path, obj: Any) -> Path:
    """Save JSON as UTF-8 creating parent directories."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def save_csv(path: str | Path, headers: list[str], rows: list[list[Any]]) -> Path:
    """Save UTF-8 CSV creating parent directories."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    p.write_text(buf.getvalue(), encoding="utf-8")
    return p
'''

__all__ = ["KIT_HELPERS_SOURCE"]
