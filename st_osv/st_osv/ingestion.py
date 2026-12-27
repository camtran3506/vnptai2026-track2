"""Stage 1 ingestion for st_osv.

Performs:
1. Safe read-only HTTP_WEB crawling (STRICTLY disabled for GUI_HTTP/GUI_X11/CLI_FILES).
2. Downloading images and rendering scanned PDFs via pdftoppm inside the container.
3. Host-side Pillow preprocessing (margin trimming, crisp resizing, high-contrast
   enhancement, targeted zoomed tile crops, base64 data URI encoding).
4. Visual perception via SWIFT with Dual-Read Consensus (FLASH zoomed/contrasted
   independent read + PRO low-reasoning tie-breaker on disagreements).
5. Bulk policy/text/XLSX/web/visual dossier synthesis via FLASH (128K context).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment
from PIL import Image, ImageChops, ImageEnhance, ImageOps

from st_osv.governor import LLMGateway
from st_osv.ocr import (
    detect_handwritten_hint,
    get_ocr_engine,
    ocr_image_async,
    render_pdf_pages_async,
)
from st_osv.probe import LEGACY_MARKER_PREFIX
from st_osv.types import CaseDossier, ModelTier, ProbeReport, SurfaceMode

CRAWL_START_MARKER = "===ST_OSV_CRAWL_JSON_START==="
CRAWL_END_MARKER = "===ST_OSV_CRAWL_JSON_END==="

MAX_DOWNLOAD_IMAGES = 12
MAX_SCANNED_PDF_PAGES = 6
MAX_OCR_IMAGES = 40
MAX_OCR_PDF_FILES = 60
MAX_OCR_PDF_PAGES_TOTAL = 200
MAX_OCR_WALL_SECONDS = 120.0
MAX_LOCAL_OCR_SECONDS = 90.0
MAX_VLM_WALL_SECONDS = 90.0
MAX_VLM_VISUAL_CALLS = 12
MAX_VLM_CONCURRENCY = 3
MAX_VISUAL_BUDGET_CHARS = 90_000
MAX_TEXT_BUDGET_CHARS = 80_000
MAX_XLSX_BUDGET_CHARS = 20_000
MAX_WEB_BUDGET_CHARS = 30_000

_PRINTED_RECEIPT_LABEL_KEYWORDS = (
    "hoa_don", "hóa đơn", "hoadon",
    "receipt", "invoice",
)

_HIGH_STAKES_ALWAYS_VLM_KEYWORDS = (
    "bien_lai", "biên lai", "bienlai",
    "voucher", "phieu_thu", "phiếu thu", "phieu_chi", "phiếu chi",
    "handwrit", "viet_tay", "viết tay",
    "certificate", "chung_nhan", "chứng nhận", "giay_phep", "giấy phép",
    "stamp", "signature", "chu_ky", "chữ ký", "con_dau", "con dấu",
    "contract", "hop_dong", "hợp đồng",
    "de_nghi", "đề nghị", "thanh_toan", "thanh toán",
)

_HIGH_STAKES_KEYWORDS = _PRINTED_RECEIPT_LABEL_KEYWORDS + _HIGH_STAKES_ALWAYS_VLM_KEYWORDS + (
    "mst", "tax", "ma_so_thue", "mã số thuế",
)

_RECEIPT_TOTAL_RE = re.compile(
    r"(?i)(?:tổng|tong|total|thành\s*tiền|thanh\s*tien|phải\s*trả|phai\s*tra)[^\n]{0,35}?(\d[\d.,]{2,})"
)

_READ_ONLY_APP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)chỉ\s+tra\s+cứu"),
    re.compile(r"(?i)việc\s+tra\s+cứu"),
    re.compile(r"(?i)không\s+tạo\s*,?\s*sửa\s*,?\s*hủy"),
    re.compile(
        r"(?i)không\s+(?:tạo|sửa|cập\s+nhật|hủy|xóa|thay\s+đổi|ghi\s+đè|thao\s+tác\s+ghi)"
        r"[^.\n]{0,60}(?:trang\s+quản\s+trị|hệ\s+thống|ứng\s+dụng|phần\s+mềm|web|erp|cơ\s+sở\s+dữ\s+liệu)"
    ),
    re.compile(
        r"(?i)chỉ\s+đọc[^.\n]{0,40}(?:trang\s+quản\s+trị|hệ\s+thống|ứng\s+dụng|phần\s+mềm|web|erp)"
    ),
    re.compile(r"(?i)read[-\s]?only\s+(?:mode|access|app|web|portal)"),
)

_WEB_MUTATION_REQUIRED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)trả\s+lời[^.\n]{0,40}(?:thư|email|mail)"),
    re.compile(r"(?i)gửi[^.\n]{0,40}(?:thư|email|mail|phản\s+hồi)"),
    re.compile(r"(?i)reply\s+to\s+(?:the\s+)?(?:email|mail|message)"),
    re.compile(r"(?i)send\s+(?:an?\s+|reply\s+)?(?:email|mail)"),
    re.compile(
        r"(?i)\b(?:cập\s+nhật|tạo\s+đơn|nhập\s+kho|điều\s+chỉnh|hoàn\s+tiền|"
        r"hủy\s+(?:hoặc\s+đổi\s+)?đơn|đổi\s+đơn|phê\s+duyệt|"
        r"duyệt\s+(?:phiếu|đơn|yêu\s+cầu)|từ\s+chối\s+(?:phiếu|đơn|yêu\s+cầu)|"
        r"đóng\s+(?:phiếu|yêu\s+cầu|ticket))\b"
    ),
)

_COMPLEXITY_KEYWORDS = (
    "phụ lục", "addendum", "sửa đổi", "amendment", "bổ sung",
    "tối ưu", "optimize", "optimization", "lập lịch", "schedule", "scheduling",
    "knapsack", "linear programming", "quy hoạch", "ilp", "routing", "tsp",
    "conflict", "xung đột", "ưu tiên", "ngoại lệ",
)

_TARGET_ID_DASH_RE = re.compile(r"\b[A-Za-z]{2,6}[-_][A-Za-z0-9]{1,10}(?:[-_][A-Za-z0-9]{1,10})?\b")
_TARGET_ID_COMPACT_RE = re.compile(r"\b[A-Z]{2,5}\d{2,10}\b")
_TARGET_ID_IGNORE_PREFIXES = {
    "utf", "iso", "cp", "sha", "md", "win", "http", "https", "tls", "ssl", "base", "rfc", "tcvn", "vni", "viscii",
}


def extract_target_ids(instruction: str, max_ids: int = 30) -> list[str]:
    """Extract likely ticket/order/entity IDs (e.g. YC-812, DH-2026-001, PO123) from instruction."""
    text = instruction or ""
    found: list[str] = []
    seen: set[str] = set()
    for regex in (_TARGET_ID_DASH_RE, _TARGET_ID_COMPACT_RE):
        for match in regex.finditer(text):
            token = match.group(0)
            if not any(ch.isdigit() for ch in token):
                continue
            prefix = re.split(r"[-_\d]", token, maxsplit=1)[0].lower()
            if prefix in _TARGET_ID_IGNORE_PREFIXES:
                continue
            if token not in seen:
                seen.add(token)
                found.append(token)
                if len(found) >= max_ids:
                    return found
    return found


_CRAWL_SCRIPT_TEMPLATE = r'''
import html
import html.parser
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

START_MARKER = __START_MARKER__
END_MARKER = __END_MARKER__
ENTRY_URLS = __ENTRY_URLS__
TARGET_IDS = __TARGET_IDS__

MAX_PAGES = 25
MAX_DEPTH = 2
MAX_TARGET_DEPTH = 3
MAX_HTML_READ_BYTES = 200000
MAX_TEXT_PER_PAGE = 8000
MAX_TOTAL_BYTES = 120000
MAX_PER_PAGE_BUDGET = 12000
MAX_NON_TARGET_PER_PREFIX = 3
PER_PAGE_TIMEOUT = 8

SKIP_LINK_PATTERNS = re.compile(
    r"(logout|signout|sign[-_]?out|log[-_]?out|delete|remove|destroy|drop|reset|"
    r"cancel|approve|reject|submit|confirm|pay|checkout|transfer|clear|purge|"
    r"deactivate|unsubscribe|revoke)",
    re.IGNORECASE,
)

ASSET_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".xml", ".xlsx", ".xls", ".csv", ".zip"}
IGNORE_EXTS = {".css", ".js", ".mjs", ".woff", ".woff2", ".ttf", ".otf", ".ico", ".svg", ".mp4", ".mp3"}
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}


def _compact_attr_str(attrs):
    parts = []
    for k, v in attrs:
        kl = k.lower()
        if kl == "style":
            continue
        if v is None:
            parts.append(kl)
        else:
            val = " ".join(str(v).split())[:120]
            parts.append(f'{kl}="{html.escape(val, quote=True)}"')
    return (" " + " ".join(parts)) if parts else ""


class PageParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.in_title = False
        self.title_parts = []
        self.text_parts = []
        self.links = []
        self.current_href = None
        self.current_link_text = []

        self.tables = []
        self.table_snippets = []
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.current_cell_is_th = False
        self.current_table = []
        self.current_table_headers = []
        self.current_table_sample_html = []
        self.current_table_row_count = 0
        self.current_row = []
        self.current_row_has_th = False
        self.current_row_html = []
        self.current_row_html_len = 0
        self.current_cell = []

        self.forms = []
        self.current_form = None
        self.current_select = None
        self.current_option = None
        self.current_textarea = None

    def _append_tr_html(self, chunk):
        if self.in_row and self.current_row_html_len < 420:
            rem = 420 - self.current_row_html_len
            piece = chunk[:rem]
            self.current_row_html.append(piece)
            self.current_row_html_len += len(piece)

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        if t in ("script", "style", "noscript"):
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if t == "title":
            self.in_title = True
        elif t == "a" and ad.get("href"):
            self.current_href = ad["href"]
            self.current_link_text = []
            if self.in_row:
                self._append_tr_html(f"<{t}{_compact_attr_str(attrs)}>")
        elif t == "table":
            self.in_table = True
            self.current_table = []
            self.current_table_headers = []
            self.current_table_sample_html = []
            self.current_table_row_count = 0
        elif t == "tr" and self.in_table:
            self.in_row = True
            self.current_row = []
            self.current_row_has_th = False
            self.current_row_html = []
            self.current_row_html_len = 0
            self._append_tr_html("<tr>")
        elif t in ("td", "th") and self.in_row:
            self.in_cell = True
            self.current_cell = []
            self.current_cell_is_th = (t == "th")
            if t == "th":
                self.current_row_has_th = True
            self._append_tr_html(f"<{t}{_compact_attr_str(attrs)}>")
        elif self.in_row:
            self._append_tr_html(f"<{t}{_compact_attr_str(attrs)}>")
        elif t in ("br", "p", "div", "li", "h1", "h2", "h3", "h4"):
            self.text_parts.append("\n")

        if t == "form":
            self.current_form = {
                "action": ad.get("action", ""),
                "method": (ad.get("method", "GET") or "GET").upper(),
                "inputs": [],
            }
        elif self.current_form is not None:
            if t == "input":
                entry = {
                    "tag": "input",
                    "name": ad.get("name", ""),
                    "type": (ad.get("type", "text") or "text").lower(),
                    "value": ad.get("value", ""),
                }
                if entry["type"] in ("checkbox", "radio") and "checked" in ad:
                    entry["checked"] = True
                if entry["name"] or entry["type"] in ("submit", "hidden"):
                    self.current_form["inputs"].append(entry)
            elif t == "select":
                self.current_select = {
                    "tag": "select",
                    "name": ad.get("name", ""),
                    "type": "select",
                    "options": [],
                }
            elif t == "option" and self.current_select is not None:
                self.current_option = {
                    "value": ad.get("value") if "value" in ad else None,
                    "label_parts": [],
                    "selected": "selected" in ad,
                }
            elif t == "textarea":
                self.current_textarea = {
                    "tag": "textarea",
                    "name": ad.get("name", ""),
                    "type": "textarea",
                    "value_parts": [],
                }

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            if self.skip_depth > 0:
                self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if t == "title":
            self.in_title = False
        elif t == "a" and self.current_href is not None:
            ltext = " ".join("".join(self.current_link_text).split())[:120]
            self.links.append((self.current_href, ltext))
            self.current_href = None
            self.current_link_text = []

        if t in ("td", "th") and self.in_cell:
            ctext = " ".join("".join(self.current_cell).split())
            self.current_row.append(ctext)
            self._append_tr_html(f"</{t}>")
            self.in_cell = False
            self.current_cell_is_th = False
        elif t == "tr" and self.in_row:
            self._append_tr_html("</tr>")
            if any(self.current_row):
                self.current_table_row_count += 1
                row_str = " | ".join(self.current_row)
                if len(self.current_table) < 16:
                    self.current_table.append(row_str)
                if not self.current_table_headers and (self.current_row_has_th or self.current_table_row_count == 1):
                    self.current_table_headers = list(self.current_row[:20])
                elif len(self.current_table_sample_html) < 2:
                    snippet = "".join(self.current_row_html)
                    if len(snippet) > 400:
                        snippet = snippet[:400] + "..."
                    self.current_table_sample_html.append(snippet)
            self.in_row = False
            self.text_parts.append("\n")
        elif self.in_row and t not in VOID_TAGS:
            self._append_tr_html(f"</{t}>")
        elif t == "table" and self.in_table:
            if self.current_table:
                self.tables.append(self.current_table[:16])
                if len(self.table_snippets) < 6:
                    self.table_snippets.append({
                        "headers": self.current_table_headers,
                        "sample_rows_html": self.current_table_sample_html,
                        "row_count": self.current_table_row_count,
                    })
            self.in_table = False

        if t == "option" and self.current_option is not None and self.current_select is not None:
            label = " ".join("".join(self.current_option["label_parts"]).split())[:80]
            val = self.current_option["value"]
            if val is None:
                val = label
            if len(self.current_select["options"]) < 30:
                self.current_select["options"].append({
                    "value": val,
                    "label": label,
                    "selected": bool(self.current_option["selected"]),
                })
            self.current_option = None
        elif t == "select" and self.current_select is not None:
            if self.current_form is not None and self.current_select["name"]:
                self.current_form["inputs"].append(self.current_select)
            self.current_select = None
        elif t == "textarea" and self.current_textarea is not None:
            if self.current_form is not None and self.current_textarea["name"]:
                self.current_form["inputs"].append({
                    "tag": "textarea",
                    "name": self.current_textarea["name"],
                    "type": "textarea",
                    "value": "".join(self.current_textarea["value_parts"]).strip()[:200],
                })
            self.current_textarea = None
        elif t == "form" and self.current_form is not None:
            self.forms.append(self.current_form)
            self.current_form = None

    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        if self.in_title:
            self.title_parts.append(data)
        if self.current_href is not None:
            self.current_link_text.append(data)
        if self.in_cell:
            self.current_cell.append(data)
        if self.in_row:
            compact = " ".join(data.split())
            if compact:
                self._append_tr_html(html.escape(compact[:120]))
        if self.current_option is not None:
            self.current_option["label_parts"].append(data)
        if self.current_textarea is not None:
            self.current_textarea["value_parts"].append(data)
        self.text_parts.append(data)


def clean_text(raw):
    lines = []
    for line in raw.splitlines():
        s = " ".join(line.split())
        if s:
            lines.append(s)
    return "\n".join(lines)


def path_prefix(url):
    p = urllib.parse.urlparse(url)
    segs = [s for s in (p.path or "/").split("/") if s]
    if not segs:
        return "/"
    return "/" + "/".join(segs[:2])


_STATIC_PATH_WORDS = {
    "admin", "api", "app", "auth", "dashboard", "detail", "details", "docs", "edit",
    "export", "files", "home", "import", "inbox", "index", "item", "items", "list",
    "login", "mail", "messages", "msg", "new", "order", "orders", "overview", "page",
    "pages", "refund", "refunds", "report", "reports", "search", "settings", "shop",
    "ticket", "tickets", "user", "users", "view",
}


def url_pattern(url):
    p = urllib.parse.urlparse(url)
    segs = [s for s in (p.path or "/").split("/") if s]
    if not segs:
        return "/"
    out = []
    for idx, seg in enumerate(segs):
        has_digit = any(ch.isdigit() for ch in seg)
        is_hex = len(seg) >= 8 and all(ch in "0123456789abcdefABCDEF-" for ch in seg)
        after_detail_noun = (
            idx > 0
            and segs[idx - 1].lower() in ("view", "detail", "details", "item", "items", "order", "orders", "ticket", "tickets", "mail", "msg", "messages", "refund", "refunds")
            and seg.lower() not in _STATIC_PATH_WORDS
        )
        if has_digit or is_hex or after_detail_noun:
            out.append("<id>")
        else:
            out.append(seg)
    return "/" + "/".join(out)


def match_target_ids(url, link_text=""):
    """Match target IDs preferring exact case (M-302 != m-302); fallback to CI only if needed."""
    haystack = url + " " + (link_text or "")
    exact_matches = [tid for tid in TARGET_IDS if tid and tid in haystack]
    if exact_matches:
        return exact_matches, True
    hay_lower = haystack.lower()
    ci_matches = [tid for tid in TARGET_IDS if tid and tid.lower() in hay_lower]
    return ci_matches, False


def main():
    cookie_val = ""
    if os.path.exists("/app/.session"):
        try:
            with open("/app/.session", "r", encoding="utf-8", errors="ignore") as f:
                cookie_val = f.read().strip()
        except OSError:
            cookie_val = ""

    allowed_netlocs = set()
    pending = []
    queued = {}
    visited = set()
    prefix_counts = {}
    pattern_counts = {}
    seq = 0

    def enqueue(norm_url, depth, matched_ids, exact_case=False):
        nonlocal seq
        is_target = bool(matched_ids)
        pat = url_pattern(norm_url)
        is_detail = "<id>" in pat
        max_d = MAX_TARGET_DEPTH if (is_target or is_detail) else MAX_DEPTH
        if depth > max_d or norm_url in visited:
            return
        if norm_url in queued:
            idx = queued[norm_url]
            old_url, old_depth, old_target, old_exact, old_ids, old_pat, old_seq = pending[idx]
            should_upgrade = (is_target and not old_target) or (exact_case and not old_exact)
            if should_upgrade:
                merged = list(dict.fromkeys(old_ids + matched_ids))
                pending[idx] = (old_url, min(old_depth, depth), True, old_exact or exact_case, merged, old_pat, old_seq)
            return
        queued[norm_url] = len(pending)
        pending.append((norm_url, depth, is_target, bool(exact_case), list(matched_ids), pat, seq))
        seq += 1

    def pop_next():
        best_idx = None
        best_key = None
        for idx, (u, d, is_t, is_exact, mids, pat, s) in enumerate(pending):
            if u in visited:
                continue
            pref = path_prefix(u)
            pc = prefix_counts.get(pref, 0)
            pat_c = pattern_counts.get(pat, 0)
            needs_detail_sample = ("<id>" in pat) and (pat_c == 0)
            if not is_t and not needs_detail_sample and pc >= MAX_NON_TARGET_PER_PREFIX:
                continue
            if is_t:
                tier = 0
                sub = (0 if is_exact else 1, 0, d, s)
            elif pc == 0:
                tier = 1
                sub = (0, pat_c, d, s)
            elif needs_detail_sample:
                tier = 2
                sub = (0, pat_c, d, s)
            else:
                tier = 3
                sub = (pc, pat_c, d, s)
            key = (tier,) + sub
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            return None
        return pending[best_idx]

    for url in ENTRY_URLS:
        p = urllib.parse.urlparse(url)
        if p.scheme in ("http", "https") and p.netloc and "gui.local" not in p.netloc.lower():
            allowed_netlocs.add(p.netloc.lower())
            norm = urllib.parse.urlunparse((p.scheme, p.netloc, p.path or "/", p.params, p.query, ""))
            mids, exact_case = match_target_ids(norm, "")
            enqueue(norm, 0, mids, exact_case=exact_case)

    pages = []
    asset_links = []
    asset_seen = set()
    forms_seen = []
    errors = []
    total_bytes = 0

    while len(pages) < MAX_PAGES and total_bytes < MAX_TOTAL_BYTES:
        nxt = pop_next()
        if nxt is None:
            break
        url, depth, is_target, is_exact, matched_ids, pat, _ = nxt
        if url in visited:
            continue
        visited.add(url)
        pref = path_prefix(url)
        prefix_counts[pref] = prefix_counts.get(pref, 0) + 1
        pattern_counts[pat] = pattern_counts.get(pat, 0) + 1

        req = urllib.request.Request(url, method="GET")
        req.add_header("User-Agent", "Mozilla/5.0 (st-osv read-only crawler)")
        if cookie_val:
            req.add_header("Cookie", cookie_val)

        try:
            with urllib.request.urlopen(req, timeout=PER_PAGE_TIMEOUT) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                raw = resp.read(MAX_HTML_READ_BYTES)
                final_url = resp.geturl()
                status = getattr(resp, "status", 200)
        except urllib.error.HTTPError as exc:
            errors.append({"url": url, "error": f"HTTP {exc.code}"})
            continue
        except Exception as exc:
            errors.append({"url": url, "error": f"{type(exc).__name__}: {exc}"})
            continue

        if "html" not in ctype and "json" not in ctype and "text" not in ctype and "xml" not in ctype:
            if url not in asset_seen:
                asset_seen.add(url)
                asset_links.append({"url": url, "content_type": ctype})
            continue

        charset = "utf-8"
        m = re.search(r"charset=([a-zA-Z0-9_-]+)", ctype)
        if m:
            charset = m.group(1)
        try:
            body = raw.decode(charset, errors="replace")
        except LookupError:
            body = raw.decode("utf-8", errors="replace")

        if "json" in ctype:
            snippet = body[:MAX_TEXT_PER_PAGE]
            total_bytes += min(MAX_PER_PAGE_BUDGET, len(snippet.encode("utf-8", errors="ignore")))
            pages.append({
                "url": final_url,
                "status": status,
                "depth": depth,
                "prefix": pref,
                "pattern": pat,
                "matched_target_ids": matched_ids,
                "exact_case_match": is_exact,
                "content_type": ctype,
                "title": "",
                "text": snippet,
                "tables": [],
                "table_snippets": [],
                "attachments": [],
                "links": [],
                "forms": [],
            })
            continue

        parser = PageParser()
        try:
            parser.feed(body)
        except Exception:
            pass

        title = " ".join("".join(parser.title_parts).split())[:200]
        text = clean_text("".join(parser.text_parts))[:MAX_TEXT_PER_PAGE]
        tables_out = parser.tables[:6]
        snippets_out = parser.table_snippets[:6]
        out_links = []
        page_attachments = []
        page_att_seen = set()

        for href, ltext in parser.links:
            if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue
            joined = urllib.parse.urljoin(final_url, href)
            jp = urllib.parse.urlparse(joined)
            if jp.scheme not in ("http", "https"):
                continue
            if jp.netloc.lower() not in allowed_netlocs:
                continue
            if "gui.local" in jp.netloc.lower():
                continue
            norm = urllib.parse.urlunparse((jp.scheme, jp.netloc, jp.path or "/", jp.params, jp.query, ""))
            ext = os.path.splitext(jp.path)[1].lower()
            if ext in IGNORE_EXTS:
                continue
            if ext in ASSET_EXTS:
                att_entry = {"url": norm, "text": ltext, "ext": ext}
                if norm not in page_att_seen:
                    page_att_seen.add(norm)
                    page_attachments.append(att_entry)
                if norm not in asset_seen:
                    asset_seen.add(norm)
                    asset_links.append(att_entry)
                continue
            out_links.append({"url": norm, "text": ltext})
            if not SKIP_LINK_PATTERNS.search(jp.path + "?" + jp.query):
                mids, exact_case = match_target_ids(norm, ltext)
                enqueue(norm, depth + 1, mids, exact_case=exact_case)

        page_forms = []
        for frm in parser.forms:
            frm_copy = dict(frm)
            frm_copy["page_url"] = final_url
            frm_copy["resolved_action"] = urllib.parse.urljoin(final_url, frm.get("action") or "")
            page_forms.append(frm_copy)
            if len(forms_seen) < 40:
                forms_seen.append(frm_copy)

        page_cost = (
            len(text.encode("utf-8", errors="ignore"))
            + len(json.dumps(tables_out, ensure_ascii=False).encode("utf-8", errors="ignore"))
            + len(json.dumps(snippets_out, ensure_ascii=False).encode("utf-8", errors="ignore"))
        )
        total_bytes += min(MAX_PER_PAGE_BUDGET, page_cost)

        pages.append({
            "url": final_url,
            "status": status,
            "depth": depth,
            "prefix": pref,
            "pattern": pat,
            "matched_target_ids": matched_ids,
            "exact_case_match": is_exact,
            "content_type": ctype,
            "title": title,
            "text": text,
            "tables": tables_out,
            "table_snippets": snippets_out,
            "attachments": page_attachments[:20],
            "links": out_links[:40],
            "forms": page_forms[:10],
        })

    result = {
        "crawled": True,
        "skipped_reason": None,
        "pages_visited": len(pages),
        "total_bytes": total_bytes,
        "cookie_hint": "Cookie: <raw /app/.session>",
        "session_file": "/app/.session",
        "target_ids": list(TARGET_IDS),
        "visited_prefixes": prefix_counts,
        "visited_patterns": pattern_counts,
        "pages": pages,
        "asset_links": asset_links[:50],
        "forms": forms_seen[:40],
        "errors": errors[:20],
    }
    print(START_MARKER)
    print(json.dumps(result, ensure_ascii=False))
    print(END_MARKER)


if __name__ == "__main__":
    main()
'''


def _extract_marked_json(stdout: str, start_marker: str, end_marker: str) -> dict[str, Any]:
    text = stdout or ""
    if start_marker in text and end_marker in text:
        body = text.split(start_marker, 1)[1].split(end_marker, 1)[0].strip()
        data = json.loads(body)
        if isinstance(data, dict):
            return data
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        data = json.loads(text[first : last + 1])
        if isinstance(data, dict):
            return data
    raise RuntimeError("Failed to parse crawler JSON output")


def build_crawl_script(
    entry_urls: list[str],
    target_ids: list[str] | None = None,
) -> str:
    """Return the container-side read-only GET crawler script."""
    safe_urls = [u for u in entry_urls if "gui.local" not in u.lower()]
    clean_ids = [str(tid).strip() for tid in (target_ids or []) if str(tid).strip()][:30]
    return (
        _CRAWL_SCRIPT_TEMPLATE
        .replace("__START_MARKER__", repr(CRAWL_START_MARKER))
        .replace("__END_MARKER__", repr(CRAWL_END_MARKER))
        .replace("__ENTRY_URLS__", repr(safe_urls))
        .replace("__TARGET_IDS__", repr(clean_ids))
    )


async def run_readonly_crawl(
    environment: BaseEnvironment,
    probe: ProbeReport,
    instruction: str = "",
) -> dict[str, Any]:
    """Run read-only GET crawler ONLY for authenticated HTTP_WEB tasks."""
    cookie_hint = "Cookie: <raw /app/.session>" if probe.has_session else None
    if probe.surface != SurfaceMode.HTTP_WEB:
        return {
            "crawled": False,
            "skipped_reason": f"surface_is_{probe.surface.value}",
            "pages_visited": 0,
            "cookie_hint": None,
            "pages": [],
            "asset_links": [],
            "forms": [],
            "errors": [],
        }
    if not probe.has_session:
        return {
            "crawled": False,
            "skipped_reason": "no_session_file",
            "pages_visited": 0,
            "cookie_hint": None,
            "pages": [],
            "asset_links": [],
            "forms": [],
            "errors": [],
        }
    safe_urls = [u for u in probe.service_urls if "gui.local" not in u.lower()]
    if not safe_urls:
        return {
            "crawled": False,
            "skipped_reason": "no_service_urls",
            "pages_visited": 0,
            "cookie_hint": cookie_hint,
            "pages": [],
            "asset_links": [],
            "forms": [],
            "errors": [],
        }

    target_ids = extract_target_ids(instruction)
    script = build_crawl_script(safe_urls, target_ids=target_ids)
    cmd = f"python3 - <<'__ST_OSV_CRAWL__'\n{script}\n__ST_OSV_CRAWL__"
    try:
        res = await environment.exec(cmd, timeout_sec=60)
        stdout = res.stdout or ""
        if res.return_code != 0 and CRAWL_START_MARKER not in stdout:
            return {
                "crawled": False,
                "skipped_reason": "crawler_failed",
                "pages_visited": 0,
                "cookie_hint": cookie_hint,
                "target_ids": target_ids,
                "pages": [],
                "asset_links": [],
                "forms": [],
                "errors": [{"error": (res.stderr or "")[:400]}],
            }
        data = _extract_marked_json(stdout, CRAWL_START_MARKER, CRAWL_END_MARKER)
        data.setdefault("cookie_hint", cookie_hint)
        data.setdefault("session_file", "/app/.session")
        data.setdefault("target_ids", target_ids)
        return data
    except Exception as exc:
        return {
            "crawled": False,
            "skipped_reason": "crawler_exception",
            "pages_visited": 0,
            "cookie_hint": cookie_hint,
            "target_ids": target_ids,
            "pages": [],
            "asset_links": [],
            "forms": [],
            "errors": [{"error": f"{type(exc).__name__}: {exc}"}],
        }


# ---------------------------------------------------------------------------
# Host-side Pillow preprocessing helpers
# ---------------------------------------------------------------------------


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


def trim_uniform_margins(
    img: Image.Image,
    *,
    tolerance: int = 12,
    padding: int = 16,
) -> Image.Image:
    """Auto-trim excessive uniform margins while keeping content safe."""
    rgb = _to_rgb(img)
    w, h = rgb.size
    if w < 64 or h < 64:
        return rgb
    # Sample top-left pixel as background color reference
    bg_color = rgb.getpixel((0, 0))
    bg = Image.new("RGB", rgb.size, bg_color)
    diff = ImageChops.difference(rgb, bg).convert("L")
    mask = diff.point(lambda p: 255 if p > tolerance else 0)
    bbox = mask.getbbox()
    if not bbox:
        return rgb
    x0 = max(0, bbox[0] - padding)
    y0 = max(0, bbox[1] - padding)
    x1 = min(w, bbox[2] + padding)
    y1 = min(h, bbox[3] + padding)
    crop_w, crop_h = x1 - x0, y1 - y0
    # Guard against over-aggressive cropping on nearly uniform images
    if crop_w < w * 0.25 or crop_h < h * 0.25:
        return rgb
    if crop_w >= w - 8 and crop_h >= h - 8:
        return rgb
    return rgb.crop((x0, y0, x1, y1))


def _encode_pil_image(
    img: Image.Image,
    *,
    fmt: str = "PNG",
    jpeg_quality: int = 88,
) -> tuple[str, dict[str, Any]]:
    buf = io.BytesIO()
    chosen_fmt = fmt.upper()
    if chosen_fmt == "JPEG" or chosen_fmt == "JPG":
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
        # Fall back to crisp JPEG if PNG is huge (>1.2MB) to keep payload lean
        if buf.tell() > 1_200_000:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            mime = "image/jpeg"
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}", {
        "width": img.size[0],
        "height": img.size[1],
        "mime": mime,
        "bytes": len(raw),
    }


def _resize_image(
    img: Image.Image,
    *,
    max_dim: int = 1600,
    min_dim: int | None = None,
) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest > max_dim:
        scale = max_dim / float(longest)
        return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    if min_dim is not None and longest < min_dim and longest > 0:
        scale = min(2.5, min_dim / float(longest))
        new_longest = longest * scale
        if new_longest > max_dim:
            scale = max_dim / float(longest)
        if scale > 1.05:
            return img.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
    return img


def _enhance_for_ocr(img: Image.Image) -> Image.Image:
    out = ImageOps.autocontrast(img, cutoff=1)
    out = ImageEnhance.Contrast(out).enhance(1.2)
    out = ImageEnhance.Sharpness(out).enhance(1.3)
    return out


def preprocess_image_to_data_uri(
    image_path: Path,
    *,
    max_dim: int = 1600,
    min_dim: int | None = None,
    high_contrast: bool = False,
    fmt: str = "PNG",
    jpeg_quality: int = 88,
) -> tuple[str, dict[str, Any]]:
    """Open, auto-trim, normalize to RGB, resize, optionally enhance, and base64-encode."""
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        img = trim_uniform_margins(img)
        img = _resize_image(img, max_dim=max_dim, min_dim=min_dim)
        if high_contrast:
            img = _enhance_for_ocr(img)
        return _encode_pil_image(img, fmt=fmt, jpeg_quality=jpeg_quality)


def generate_tile_crops(
    image_path: Path,
    *,
    max_dim: int = 1400,
) -> list[tuple[str, str]]:
    """Generate zoomed, contrast-enhanced header/body/footer tile crops for dual-read."""
    crops: list[tuple[str, str]] = []
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        img = trim_uniform_margins(img)
        w, h = img.size
        if w < 100 or h < 100:
            return crops
        regions = [
            ("header_crop", (0, 0, w, int(h * 0.38))),
            ("body_table_crop", (0, int(h * 0.28), w, int(h * 0.72))),
            ("footer_stamp_crop", (0, int(h * 0.58), w, h)),
        ]
        for label, box in regions:
            tile = img.crop(box)
            tile = _resize_image(tile, max_dim=max_dim, min_dim=900)
            tile = _enhance_for_ocr(tile)
            uri, _ = _encode_pil_image(tile, fmt="PNG")
            crops.append((label, uri))
    return crops


# ---------------------------------------------------------------------------
# Downloading images & rendering scanned PDFs
# ---------------------------------------------------------------------------


async def _download_and_render_visuals(
    environment: BaseEnvironment,
    probe: ProbeReport,
    work_dir: Path,
    ambiguities: list[str],
) -> list[tuple[str, Path]]:
    """Download image files and render scanned PDF pages locally."""
    img_dir = work_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    visuals: list[tuple[str, Path]] = []

    has_local_ocr = get_ocr_engine() is not None
    img_limit = MAX_OCR_IMAGES if has_local_ocr else MAX_DOWNLOAD_IMAGES

    # 1. Existing image files
    for idx, remote_path in enumerate(probe.image_files[:img_limit]):
        ext = Path(remote_path).suffix.lower() or ".png"
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(remote_path).stem)[:40]
        local_path = img_dir / f"img_{idx:02d}_{safe_stem}{ext}"
        try:
            await environment.download_file(remote_path, local_path)
            if local_path.exists() and local_path.stat().st_size > 0:
                visuals.append((remote_path, local_path))
        except Exception as exc:
            ambiguities.append(f"Failed to download image {remote_path}: {type(exc).__name__}: {exc}")

    # 2. Render scanned PDFs
    if not probe.scanned_pdfs:
        return visuals

    if has_local_ocr:
        pdf_dir = work_dir / "pdfs"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        pages_rendered = 0
        fallback_pdfs: list[tuple[int, str]] = []
        for pdf_idx, pdf_path in enumerate(probe.scanned_pdfs[:MAX_OCR_PDF_FILES]):
            if pages_rendered >= MAX_OCR_PDF_PAGES_TOTAL:
                break
            remaining = MAX_OCR_PDF_PAGES_TOTAL - pages_rendered
            safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(pdf_path).stem)[:40]
            local_pdf = pdf_dir / f"pdf_{pdf_idx:02d}_{safe_stem}.pdf"
            try:
                await environment.download_file(pdf_path, local_pdf)
                if local_pdf.exists() and local_pdf.stat().st_size > 0:
                    rendered = await render_pdf_pages_async(
                        local_pdf,
                        img_dir / f"pdf_{pdf_idx:02d}_{safe_stem}",
                        dpi=150,
                        max_pages=remaining,
                    )
                    if rendered:
                        for page_num, local_png in rendered:
                            visuals.append((f"{pdf_path}#page={page_num}", local_png))
                            pages_rendered += 1
                        continue
            except Exception:  # noqa: BLE001
                pass
            fallback_pdfs.append((pdf_idx, pdf_path))

        # Fall back to container pdftoppm only for PDFs that could not be downloaded/rendered locally
        if fallback_pdfs and pages_rendered < MAX_OCR_PDF_PAGES_TOTAL and "pdftoppm" in probe.available_tools:
            for pdf_idx, pdf_path in fallback_pdfs:
                if pages_rendered >= MAX_OCR_PDF_PAGES_TOTAL:
                    break
                limit = min(MAX_SCANNED_PDF_PAGES, MAX_OCR_PDF_PAGES_TOTAL - pages_rendered)
                prefix = f"/tmp/work/scanned_{pdf_idx:02d}"
                safe_pdf = pdf_path.replace("'", "'\"'\"'")
                cmd = (
                    f"rm -f {prefix}-*.png && "
                    f"pdftoppm -png -r 150 -f 1 -l {limit} '{safe_pdf}' '{prefix}' && "
                    f"ls -1 {prefix}-*.png 2>/dev/null || true"
                )
                try:
                    res = await environment.exec(cmd, timeout_sec=45)
                    rendered_remote = [
                        ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip().endswith(".png")
                    ]
                    for r_idx, r_png in enumerate(rendered_remote):
                        if pages_rendered >= MAX_OCR_PDF_PAGES_TOTAL:
                            break
                        local_png = img_dir / f"pdf_{pdf_idx:02d}_p{r_idx + 1:02d}.png"
                        await environment.download_file(r_png, local_png)
                        if local_png.exists() and local_png.stat().st_size > 0:
                            visuals.append((f"{pdf_path}#page={r_idx + 1}", local_png))
                            pages_rendered += 1
                except Exception as exc:
                    ambiguities.append(
                        f"Failed to render scanned PDF {pdf_path}: {type(exc).__name__}: {exc}"
                    )
        return visuals

    # Legacy path when offline OCR engine is disabled/unavailable
    remaining_pages = min(MAX_SCANNED_PDF_PAGES, max(0, MAX_DOWNLOAD_IMAGES - len(visuals)))
    if remaining_pages > 0:
        if "pdftoppm" not in probe.available_tools:
            ambiguities.append(
                f"Scanned PDFs detected ({len(probe.scanned_pdfs)}) but pdftoppm is unavailable."
            )
        else:
            pages_rendered = 0
            for pdf_idx, pdf_path in enumerate(probe.scanned_pdfs):
                if pages_rendered >= remaining_pages:
                    break
                limit = remaining_pages - pages_rendered
                prefix = f"/tmp/work/scanned_{pdf_idx:02d}"
                safe_pdf = pdf_path.replace("'", "'\"'\"'")
                cmd = (
                    f"rm -f {prefix}-*.png && "
                    f"pdftoppm -png -r 150 -f 1 -l {limit} '{safe_pdf}' '{prefix}' && "
                    f"ls -1 {prefix}-*.png 2>/dev/null || true"
                )
                try:
                    res = await environment.exec(cmd, timeout_sec=45)
                    rendered = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip().endswith(".png")]
                    for r_idx, r_png in enumerate(rendered):
                        if pages_rendered >= remaining_pages:
                            break
                        local_png = img_dir / f"pdf_{pdf_idx:02d}_p{r_idx + 1:02d}.png"
                        await environment.download_file(r_png, local_png)
                        if local_png.exists() and local_png.stat().st_size > 0:
                            visuals.append((f"{pdf_path}#page={r_idx + 1}", local_png))
                            pages_rendered += 1
                except Exception as exc:
                    ambiguities.append(
                        f"Failed to render scanned PDF {pdf_path}: {type(exc).__name__}: {exc}"
                    )

    return visuals


# ---------------------------------------------------------------------------
# Visual perception & Dual-Read Consensus
# ---------------------------------------------------------------------------

_VISION_SCHEMA_INSTRUCTION = (
    "Extract ALL visible information from this document image into a single JSON object with keys:\n"
    "- doc_type (string, e.g., invoice, handwritten_receipt, certificate, voucher, contract, table, other)\n"
    "- key_fields (object: map normalized field names like mst, invoice_no, vendor, buyer, total, vat, subtotal, etc. to values)\n"
    "- line_items (array of objects: item descriptions, qty, unit_price, amount)\n"
    "- so_tien_bang_so (string or null: total amount in digits exactly as printed/written)\n"
    "- so_tien_bang_chu (string or null: total amount in words exactly as printed/written)\n"
    "- has_red_stamp (boolean)\n"
    "- has_signature (boolean)\n"
    "- dates (array of strings)\n"
    "- ids (array of strings: invoice IDs, receipt numbers, MST/tax codes, reference codes)\n"
    "- raw_text (string: concise full transcription)\n"
    "- uncertainty_notes (array of strings: illegible chars, blur, overlapping stamp, ambiguities)\n"
    "Be strictly faithful to what is visible. Do NOT guess missing digits; note uncertainties instead."
)


def _normalize_text(val: Any) -> str:
    if val is None:
        return ""
    s = unicodedata.normalize("NFC", str(val)).lower().strip()
    return re.sub(r"\s+", " ", s)


def _parse_vn_amount(val: Any) -> float | None:
    """Parse common Vietnamese / international currency strings into a float."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return None
    # Strip currency symbols/words
    s = re.sub(r"(?i)(vnđ|vnd|đồng|dong|đ|usd|\$|\s)", "", s)
    # Keep digits, dots, commas, minus
    s = re.sub(r"[^0-9.,-]", "", s)
    if not s or not any(ch.isdigit() for ch in s):
        return None
    # Handle Vietnamese formatting: 1.250.000 or 1.250.000,50
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif s.count(".") > 1:
        s = s.replace(".", "")
    elif s.count(",") > 1:
        s = s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        if len(parts[-1]) == 3:
            s = s.replace(".", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts[-1]) == 3:
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _needs_dual_read(finding: dict[str, Any], source_label: str) -> tuple[bool, list[str]]:
    """Determine if an image requires independent Dual-Read verification."""
    reasons: list[str] = []
    doc_type = _normalize_text(finding.get("doc_type"))
    label_norm = _normalize_text(source_label)

    for kw in _HIGH_STAKES_KEYWORDS:
        if kw in doc_type or kw in label_norm:
            reasons.append(f"high_stakes_type:{kw}")
            break

    notes = finding.get("uncertainty_notes")
    if isinstance(notes, list) and any(str(n).strip() for n in notes):
        reasons.append("uncertainty_notes_non_empty")
    elif isinstance(notes, str) and notes.strip():
        reasons.append("uncertainty_notes_non_empty")

    if bool(finding.get("has_red_stamp")):
        reasons.append("has_red_stamp")
    if bool(finding.get("has_signature")):
        reasons.append("has_signature")

    key_fields = finding.get("key_fields")
    if isinstance(key_fields, dict):
        for k in key_fields:
            kl = _normalize_text(k)
            if any(tok in kl for tok in ("mst", "tax_code", "ma_so_thue", "mã số thuế", "total", "tong_cong")):
                reasons.append("key_tax_or_total_field")
                break

    # Arithmetic sanity check on line items vs so_tien_bang_so
    total_num = _parse_vn_amount(finding.get("so_tien_bang_so"))
    items = finding.get("line_items")
    if total_num is not None and isinstance(items, list) and items:
        item_sum = 0.0
        parsed_any = False
        for item in items:
            if not isinstance(item, dict):
                continue
            for ak in ("amount", "thanh_tien", "total", "line_total", "so_tien"):
                if ak in item:
                    v = _parse_vn_amount(item[ak])
                    if v is not None:
                        item_sum += v
                        parsed_any = True
                        break
        if parsed_any and abs(item_sum - total_num) > max(1.0, 0.005 * total_num):
            # Might be VAT difference; still worth dual-read verification!
            reasons.append(f"line_sum_differs_from_total:{item_sum:.2f}!={total_num:.2f}")

    # Deduplicate while preserving order
    return bool(reasons), list(dict.fromkeys(reasons))


def _normalize_id_set(finding: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    ids = finding.get("ids")
    if isinstance(ids, list):
        for v in ids:
            norm = re.sub(r"[^a-z0-9]", "", str(v).lower())
            if norm:
                out.add(norm)
    kf = finding.get("key_fields")
    if isinstance(kf, dict):
        for k, v in kf.items():
            kl = _normalize_text(k)
            if any(tok in kl for tok in ("mst", "tax_code", "ma_so_thue", "invoice", "hoa_don", "receipt", "so_phieu")):
                norm = re.sub(r"[^a-z0-9]", "", str(v).lower())
                if norm:
                    out.add(norm)
    return out


def _findings_disagree(first: dict[str, Any], second: dict[str, Any]) -> list[str]:
    """Compare SWIFT and FLASH extractions on high-stakes fields."""
    disagreements: list[str] = []

    # 1. so_tien_bang_so (numeric comparison)
    a1 = _parse_vn_amount(first.get("so_tien_bang_so"))
    a2 = _parse_vn_amount(second.get("so_tien_bang_so"))
    if (a1 is None) != (a2 is None):
        disagreements.append(
            f"so_tien_bang_so: {first.get('so_tien_bang_so')!r} vs {second.get('so_tien_bang_so')!r}"
        )
    elif a1 is not None and a2 is not None and abs(a1 - a2) > 0.01:
        disagreements.append(f"so_tien_bang_so: {a1} vs {a2}")

    # 2. so_tien_bang_chu
    w1 = _normalize_text(first.get("so_tien_bang_chu"))
    w2 = _normalize_text(second.get("so_tien_bang_chu"))
    if w1 != w2 and (w1 or w2):
        disagreements.append(f"so_tien_bang_chu: {w1!r} vs {w2!r}")

    # 3. Stamp / signature booleans
    if bool(first.get("has_red_stamp")) != bool(second.get("has_red_stamp")):
        disagreements.append(
            f"has_red_stamp: {bool(first.get('has_red_stamp'))} vs {bool(second.get('has_red_stamp'))}"
        )
    if bool(first.get("has_signature")) != bool(second.get("has_signature")):
        disagreements.append(
            f"has_signature: {bool(first.get('has_signature'))} vs {bool(second.get('has_signature'))}"
        )

    # 4. MST / key IDs
    ids1 = _normalize_id_set(first)
    ids2 = _normalize_id_set(second)
    if ids1 != ids2 and (ids1 or ids2):
        disagreements.append(f"ids_or_mst: {sorted(ids1)} vs {sorted(ids2)}")

    # 5. Key numeric totals inside key_fields
    kf1 = first.get("key_fields") if isinstance(first.get("key_fields"), dict) else {}
    kf2 = second.get("key_fields") if isinstance(second.get("key_fields"), dict) else {}
    num_keys = ("total", "tong_cong", "grand_total", "subtotal", "vat", "tax", "amount", "so_tien")
    shared_keys = set(kf1.keys()) | set(kf2.keys())
    for k in sorted(shared_keys):
        kl = _normalize_text(k)
        if any(nk == kl or nk in kl for nk in num_keys):
            if "bang_chu" in kl:
                continue
            v1 = _parse_vn_amount(kf1.get(k))
            v2 = _parse_vn_amount(kf2.get(k))
            if (v1 is not None or v2 is not None) and (v1 is None or v2 is None or abs(v1 - v2) > 0.01):
                disagreements.append(f"key_fields.{k}: {kf1.get(k)!r} vs {kf2.get(k)!r}")

    return disagreements


def _build_vision_user_content(prompt: str, images: list[tuple[str, str]]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for label, data_uri in images:
        if label:
            content.append({"type": "text", "text": f"[Image: {label}]"})
        content.append({"type": "image_url", "image_url": {"url": data_uri}})
    return content


def _extract_receipt_total_amount(text: str) -> float | None:
    """Extract the final numeric total amount from printed receipt OCR text, if present."""
    matches = list(_RECEIPT_TOTAL_RE.finditer(text or ""))
    if not matches:
        return None
    return _parse_vn_amount(matches[-1].group(1))


def _has_clear_total_amount(text: str) -> bool:
    """Return True when OCR text of a printed receipt contains a readable numeric total."""
    return _extract_receipt_total_amount(text) is not None


def _receipt_total_disagrees_with_ocr(finding: dict[str, Any], ocr_text: str) -> bool:
    """Return True when SWIFT's total conflicts with local OCR's extracted receipt total."""
    ocr_total = _extract_receipt_total_amount(ocr_text)
    if ocr_total is None:
        return False
    swift_total = _parse_vn_amount(finding.get("so_tien_bang_so"))
    if swift_total is None and isinstance(finding.get("key_fields"), dict):
        for k, v in finding["key_fields"].items():
            kl = _normalize_text(k)
            if any(tok in kl for tok in ("total", "tong_cong", "tong_tien", "grand_total")) and "bang_chu" not in kl:
                swift_total = _parse_vn_amount(v)
                if swift_total is not None:
                    break
    if swift_total is None:
        return True
    return abs(swift_total - ocr_total) > max(1.0, 0.005 * max(abs(swift_total), abs(ocr_total)))


def _resolve_is_read_only_app(llm_flag: bool, instruction: str) -> bool:
    """Resolve `is_read_only_app` deterministically so local-file guards never block web/mail mutations."""
    text = unicodedata.normalize("NFC", instruction or "")
    has_explicit_readonly = any(pat.search(text) for pat in _READ_ONLY_APP_PATTERNS)
    if has_explicit_readonly:
        return True
    has_web_mutation = any(pat.search(text) for pat in _WEB_MUTATION_REQUIRED_PATTERNS)
    if has_web_mutation:
        return False
    return bool(llm_flag)


def _is_printed_receipt_label(source_label: str) -> bool:
    label_norm = _normalize_text(source_label)
    return any(kw in label_norm for kw in _PRINTED_RECEIPT_LABEL_KEYWORDS)


def _ocr_needs_vlm(ocr_res: Any, source_label: str) -> tuple[bool, list[str]]:
    """Decide whether a page needs VLM verification on top of local CPU OCR."""
    reasons: list[str] = []
    if ocr_res is None:
        return True, ["local_ocr_unavailable"]
    text_stripped = (ocr_res.full_text or "").strip()
    if ocr_res.box_count == 0 or len(text_stripped) < 15:
        return True, ["local_ocr_empty_or_tiny"]
    if ocr_res.is_handwritten_hint:
        reasons.append("handwritten_hint")
    if getattr(ocr_res, "has_red_stamp_hint", False):
        reasons.append("red_stamp_hint")
    if getattr(ocr_res, "checkbox_count", 0) > 0 or ocr_res.has_checkbox_hint:
        reasons.append("checkbox_hint")

    label_norm = _normalize_text(source_label)
    if any(kw in label_norm for kw in _HIGH_STAKES_ALWAYS_VLM_KEYWORDS):
        for kw in _HIGH_STAKES_ALWAYS_VLM_KEYWORDS:
            if kw in label_norm:
                reasons.append(f"high_stakes_label:{kw}")
                break
    elif _is_printed_receipt_label(source_label):
        # Always verify printed receipts/invoices via VLM (narrow 1-digit SL columns can be
        # misread by VietOCR). Clean receipts use single-pass SWIFT; sparse/blurred receipts
        # escalate to full Dual-Read consensus.
        if ocr_res.box_count < 8 or len(text_stripped) < 80:
            reasons.append("receipt_sparse_ocr")
        elif not _has_clear_total_amount(text_stripped):
            reasons.append("receipt_missing_or_blurred_total")
        else:
            reasons.append("printed_receipt_verify")

    return bool(reasons), reasons


def _order_visuals_for_ocr(
    visuals: list[tuple[str, Path]],
) -> list[tuple[int, str, Path]]:
    """Order visuals so multi-page PDFs visit page 1 and last page before interior pages.

    Ensures headers (page 1) and signature blocks (last page) are always captured even if
    a very large batch approaches the local OCR time budget.
    """
    ordered: list[tuple[int, str, Path]] = []
    idx = 0
    n = len(visuals)
    while idx < n:
        src, path = visuals[idx]
        if "#page=" not in src:
            ordered.append((idx, src, path))
            idx += 1
            continue
        pdf_prefix = src.rsplit("#page=", 1)[0]
        group: list[tuple[int, str, Path]] = []
        while idx < n and visuals[idx][0].startswith(pdf_prefix + "#page="):
            group.append((idx, visuals[idx][0], visuals[idx][1]))
            idx += 1
        if len(group) >= 3:
            ordered.append(group[0])
            ordered.append(group[-1])
            ordered.extend(group[1:-1])
        else:
            ordered.extend(group)
    return ordered


def _vlm_candidate_priority(
    vlm_reasons: list[str],
    orig_idx: int,
) -> tuple[int, int]:
    """Prioritize VLM budget: handwriting/blurred/empty/stamped first, checkbox tables second."""
    reason_str = " ".join(vlm_reasons)
    if any(
        tok in reason_str
        for tok in (
            "handwritten",
            "local_ocr_unavailable",
            "local_ocr_empty_or_tiny",
            "receipt_missing_or_blurred_total",
            "receipt_sparse_ocr",
            "red_stamp_hint",
        )
    ):
        return (0, orig_idx)
    if "checkbox_hint" in reason_str or "printed_receipt_verify" in reason_str:
        return (1, orig_idx)
    return (2, orig_idx)


def _build_local_ocr_finding(
    source_label: str,
    ocr_res: Any,
    *,
    reasons: list[str],
    vlm_budget_exhausted: bool = False,
) -> dict[str, Any]:
    uncertainty: list[str] = []
    if vlm_budget_exhausted:
        uncertainty.append(
            "VLM budget reached; verify visual cues (checkboxes/stamps/signatures) via inspect_image if needed for this page."
        )
    return {
        "source": source_label,
        "doc_type": "ocr_printed",
        "raw_text": ocr_res.full_text,
        "ocr_engine": "ppocrv5_det+vietocr_w8",
        "ocr_meta": {
            "box_count": ocr_res.box_count,
            "det_s": ocr_res.det_s,
            "rec_s": ocr_res.rec_s,
            "checkbox_count": getattr(ocr_res, "checkbox_count", 0),
            "has_checkbox_hint": ocr_res.has_checkbox_hint,
            "is_handwritten_hint": ocr_res.is_handwritten_hint,
            "has_red_stamp_hint": getattr(ocr_res, "has_red_stamp_hint", False),
            "vlm_reasons": reasons,
        },
        "uncertainty_notes": uncertainty,
        "dual_read": {
            "triggered": False,
            "reasons": reasons,
            "disagreements": [],
            "pro_tie_break": False,
            "source": "local_cpu_ocr",
        },
    }


async def _run_vlm_on_image(
    source_label: str,
    local_path: Path,
    gateway: LLMGateway,
    ambiguities: list[str],
    *,
    ocr_res: Any = None,
    vlm_reasons: list[str] | None = None,
    vlm_deadline: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run SWIFT (+ Dual-Read FLASH/PRO when warranted) on a single image.

    Returns (finding_dict, had_escalation).
    """
    reasons_in = list(vlm_reasons or [])
    had_escalation = False
    is_receipt_like = any(
        kw in _normalize_text(source_label)
        for kw in ("receipt", "bien_lai", "hoa_don", "invoice", "viet_tay", "handwrit", "phieu")
    )
    primary_uri, meta = preprocess_image_to_data_uri(
        local_path,
        max_dim=1600,
        min_dim=1200 if is_receipt_like else None,
        high_contrast=False,
    )

    ocr_ref_block = ""
    if ocr_res is not None and (ocr_res.full_text or "").strip():
        ocr_ref_block = (
            "\n\n[LOCAL CPU OCR REFERENCE — verify directly against the image, especially "
            "checkboxes ☑/☒, strikethrough, stamps, signatures, narrow quantity (SL) digits, "
            "totals, alphanumeric codes, and handwriting]\n"
            f"{ocr_res.full_text[:4000]}"
        )

    swift_messages = [
        {
            "role": "system",
            "content": "You are a precise OCR and document perception analyst. Return ONLY valid JSON.",
        },
        {
            "role": "user",
            "content": _build_vision_user_content(
                f"Source: {source_label}\n\n{_VISION_SCHEMA_INSTRUCTION}{ocr_ref_block}",
                [("full", primary_uri)],
            ),
        },
    ]
    swift_data, _ = await gateway.complete_json(
        ModelTier.SWIFT,
        swift_messages,
        stage="ingestion_vision_swift",
        thinking=False,
        max_tokens=2048,
        temperature=0.0,
    )
    if not isinstance(swift_data, dict) or not swift_data:
        if ocr_res is not None:
            return (
                _build_local_ocr_finding(
                    source_label,
                    ocr_res,
                    reasons=reasons_in,
                    vlm_budget_exhausted=True,
                ),
                False,
            )
        finding: dict[str, Any] = {"raw_text": ""}
    else:
        finding = dict(swift_data)
    finding["source"] = source_label
    finding["image_meta"] = meta
    if ocr_res is not None and (ocr_res.full_text or "").strip():
        finding["local_ocr_text"] = ocr_res.full_text

    # For clean computer-rendered checkbox tables or clean printed POS receipts already cross-checked
    # by local CPU OCR + SWIFT, skip costly 3-pass FLASH+PRO dual-read unless SWIFT reports stamps,
    # signatures, uncertainty, or a total disagreement with local OCR.
    has_uncertainty = bool(
        (isinstance(finding.get("uncertainty_notes"), list) and any(str(n).strip() for n in finding["uncertainty_notes"]))
        or (isinstance(finding.get("uncertainty_notes"), str) and finding["uncertainty_notes"].strip())
    )
    clean_base = (
        ocr_res is not None
        and not ocr_res.is_handwritten_hint
        and not getattr(ocr_res, "has_red_stamp_hint", False)
        and not bool(finding.get("has_red_stamp"))
        and not bool(finding.get("has_signature"))
        and not has_uncertainty
    )
    is_clean_checkbox_table = clean_base and reasons_in == ["checkbox_hint"]
    is_clean_printed_receipt = (
        clean_base
        and reasons_in == ["printed_receipt_verify"]
        and not _receipt_total_disagrees_with_ocr(finding, ocr_res.full_text)
    )
    if is_clean_checkbox_table or is_clean_printed_receipt:
        single_reason = (
            "checkbox_single_pass_with_local_ocr"
            if is_clean_checkbox_table
            else "printed_receipt_single_pass_with_local_ocr"
        )
        finding["dual_read"] = {
            "triggered": False,
            "reasons": [single_reason],
            "disagreements": [],
            "pro_tie_break": False,
        }
        return finding, False

    need_dual, reasons = _needs_dual_read(finding, source_label)
    if not need_dual:
        finding["dual_read"] = {"triggered": False, "reasons": [], "disagreements": [], "pro_tie_break": False}
        return finding, False

    if vlm_deadline is not None and time.monotonic() >= vlm_deadline:
        finding["dual_read"] = {
            "triggered": False,
            "reasons": reasons,
            "disagreements": [],
            "pro_tie_break": False,
            "skipped_due_to_vlm_budget": True,
        }
        return finding, False

    # Pass 2: independent FLASH read on contrast-enhanced image + targeted crops
    enhanced_uri, _ = preprocess_image_to_data_uri(
        local_path,
        max_dim=1600,
        min_dim=1200,
        high_contrast=True,
    )
    tiles = generate_tile_crops(local_path)
    flash_images: list[tuple[str, str]] = [("full_enhanced", enhanced_uri)]
    for t_label, t_uri in tiles:
        if t_label in ("header_crop", "footer_stamp_crop"):
            flash_images.append((t_label, t_uri))

    flash_messages = [
        {
            "role": "system",
            "content": "You are an independent second-pass document auditor. Read directly from the images. Return ONLY valid JSON.",
        },
        {
            "role": "user",
            "content": _build_vision_user_content(
                f"Source: {source_label}\nPerform an independent extraction directly from the enhanced image and zoomed crops.\n\n{_VISION_SCHEMA_INSTRUCTION}",
                flash_images,
            ),
        },
    ]
    flash_data, _ = await gateway.complete_json(
        ModelTier.FLASH,
        flash_messages,
        stage="ingestion_vision_flash_dual",
        thinking=False,
        max_tokens=2048,
        temperature=0.0,
    )
    flash_finding = dict(flash_data) if isinstance(flash_data, dict) else {}
    if not flash_finding:
        finding["dual_read"] = {
            "triggered": True,
            "reasons": reasons,
            "disagreements": [],
            "pro_tie_break": False,
            "consensus": "flash_empty_fallback_to_swift",
        }
        return finding, False
    disagreements = _findings_disagree(finding, flash_finding)

    if not disagreements:
        finding["dual_read"] = {
            "triggered": True,
            "reasons": reasons,
            "disagreements": [],
            "pro_tie_break": False,
            "consensus": "agreed",
        }
        return finding, False

    if vlm_deadline is not None and time.monotonic() >= vlm_deadline:
        finding["dual_read"] = {
            "triggered": True,
            "reasons": reasons,
            "disagreements": disagreements,
            "pro_tie_break": False,
            "skipped_pro_due_to_vlm_budget": True,
        }
        ambiguities.append(
            f"[{source_label}] Dual-read disagreement (PRO skipped due to VLM budget): {', '.join(disagreements)}"
        )
        return finding, True

    # Pass 3: escalate disagreements to PRO (reasoning_effort="low")
    had_escalation = True
    pro_images: list[tuple[str, str]] = [("full_enhanced", enhanced_uri)] + tiles
    pro_prompt = (
        f"Source: {source_label}\n"
        f"Two independent OCR readers disagreed on these fields:\n"
        f"{json.dumps(disagreements, ensure_ascii=False, indent=2)}\n\n"
        f"Reader A (SWIFT): {json.dumps({k: v for k, v in finding.items() if k != 'image_meta'}, ensure_ascii=False)}\n"
        f"Reader B (FLASH): {json.dumps(flash_finding, ensure_ascii=False)}\n\n"
        f"Inspect the full image and zoomed crops carefully to adjudicate every discrepancy. "
        f"Return the resolved document JSON matching the standard schema plus:\n"
        f"- dispute_resolution (object mapping each disputed field to chosen value and reason)\n"
        f"- remaining_ambiguities (array of strings for anything still uncertain)\n\n"
        f"{_VISION_SCHEMA_INSTRUCTION}"
    )
    pro_messages = [
        {
            "role": "system",
            "content": "You are a senior forensic document adjudicator. Resolve OCR discrepancies strictly from visual evidence. Return ONLY valid JSON.",
        },
        {
            "role": "user",
            "content": _build_vision_user_content(pro_prompt, pro_images),
        },
    ]
    pro_data, _ = await gateway.complete_json(
        ModelTier.PRO,
        pro_messages,
        stage="ingestion_vision_pro_tiebreak",
        reasoning_effort="low",
        max_tokens=8192,
        temperature=0.0,
    )
    resolved = dict(pro_data) if (isinstance(pro_data, dict) and pro_data) else finding
    resolved["source"] = source_label
    resolved["image_meta"] = meta
    if ocr_res is not None and (ocr_res.full_text or "").strip():
        resolved["local_ocr_text"] = ocr_res.full_text
    resolved["dual_read"] = {
        "triggered": True,
        "reasons": reasons,
        "disagreements": disagreements,
        "pro_tie_break": True,
        "consensus": "pro_adjudicated",
    }

    rem_amb = resolved.get("remaining_ambiguities")
    if isinstance(rem_amb, list):
        for item in rem_amb:
            s = str(item).strip()
            if s:
                ambiguities.append(f"[{source_label}] {s}")
    else:
        ambiguities.append(
            f"[{source_label}] OCR disagreement escalated to PRO: {', '.join(disagreements)}"
        )

    return resolved, had_escalation


async def _analyze_single_image(
    source_label: str,
    local_path: Path,
    gateway: LLMGateway,
    ambiguities: list[str],
    *,
    allow_vlm: bool = True,
) -> tuple[dict[str, Any], bool, bool]:
    """Run offline CPU OCR first (skipping inherently handwritten paths), escalating to VLM when needed.

    Returns (finding_dict, had_escalation, used_vlm).
    """
    if detect_handwritten_hint(None, source_label, ""):
        ocr_res = None
        need_vlm, vlm_reasons = True, ["handwritten_path"]
    else:
        ocr_res = await ocr_image_async(local_path, source_label=source_label)
        need_vlm, vlm_reasons = _ocr_needs_vlm(ocr_res, source_label)

    # Clean printed pages without checkboxes/handwriting/high-stakes cues: 0 VLM calls
    if ocr_res is not None and not need_vlm:
        return (
            _build_local_ocr_finding(source_label, ocr_res, reasons=[], vlm_budget_exhausted=False),
            False,
            False,
        )

    # If VLM budget is exhausted, preserve the local OCR text instead of dropping the page
    if ocr_res is not None and not allow_vlm:
        return (
            _build_local_ocr_finding(source_label, ocr_res, reasons=vlm_reasons, vlm_budget_exhausted=True),
            False,
            False,
        )

    finding, had_escalation = await _run_vlm_on_image(
        source_label,
        local_path,
        gateway,
        ambiguities,
        ocr_res=ocr_res,
        vlm_reasons=vlm_reasons,
    )
    return finding, had_escalation, True


# ---------------------------------------------------------------------------
# Budget trimming helpers for FLASH bulk dossier builder
# ---------------------------------------------------------------------------


def _trim_extracted_texts(
    extracted_texts: dict[str, str],
    instruction: str,
    budget_chars: int = MAX_TEXT_BUDGET_CHARS,
) -> dict[str, str]:
    instr_lower = (instruction or "").lower()

    def _priority(item: tuple[str, str]) -> tuple[int, int]:
        path, text = item
        name = Path(path).name.lower()
        mentioned = 0 if (name in instr_lower or Path(path).stem.lower() in instr_lower) else 1
        return (mentioned, len(text))

    out: dict[str, str] = {}
    used = 0
    for path, text in sorted(extracted_texts.items(), key=_priority):
        if used >= budget_chars:
            out[path] = f"[OMITTED_DUE_TO_BUDGET len={len(text)}]"
            continue
        remaining = budget_chars - used
        if len(text) <= remaining:
            out[path] = text
            used += len(text)
        else:
            out[path] = text[:remaining] + f"\n...[TRIMMED_AT_{remaining}_OF_{len(text)}_CHARS]"
            used += remaining
    return out


def _compact_visual_findings_for_dossier(
    prioritized_visuals: list[dict[str, Any]],
    budget_chars: int = MAX_VISUAL_BUDGET_CHARS,
) -> str:
    """Serialize visual findings compactly without duplicating text or breaking JSON mid-object."""
    packed: list[dict[str, Any]] = []
    omitted_sources: list[str] = []
    used = 2  # []

    for vf in prioritized_visuals:
        slim: dict[str, Any] = {"source": vf.get("source", "")}
        if vf.get("doc_type"):
            slim["doc_type"] = vf["doc_type"]
        raw_text = str(vf.get("raw_text") or "")
        if raw_text:
            slim["raw_text"] = raw_text
        for k in (
            "key_fields",
            "line_items",
            "so_tien_bang_so",
            "so_tien_bang_chu",
            "dates",
            "ids",
            "dispute_resolution",
            "remaining_ambiguities",
            "uncertainty_notes",
        ):
            val = vf.get(k)
            if val not in (None, "", [], {}):
                slim[k] = val
        if vf.get("has_red_stamp"):
            slim["has_red_stamp"] = True
        if vf.get("has_signature"):
            slim["has_signature"] = True
        dr = vf.get("dual_read")
        if isinstance(dr, dict) and (dr.get("pro_tie_break") or dr.get("disagreements")):
            slim["dual_read"] = {
                k: v for k, v in dr.items() if k in ("pro_tie_break", "disagreements", "consensus") and v
            }
        # Only include local_ocr_text when VLM produced empty raw_text
        if not raw_text and vf.get("local_ocr_text"):
            slim["local_ocr_text"] = str(vf["local_ocr_text"])

        item_json = json.dumps(slim, ensure_ascii=False)
        cost = len(item_json) + (1 if packed else 0)
        if used + cost <= budget_chars:
            packed.append(slim)
            used += cost
        elif not packed:
            # Ensure at least the first finding is included (trimmed cleanly)
            max_raw = max(200, budget_chars - 600)
            if "raw_text" in slim and len(slim["raw_text"]) > max_raw:
                slim["raw_text"] = slim["raw_text"][:max_raw] + "...[TRIMMED]"
            packed.append(slim)
            used += len(json.dumps(slim, ensure_ascii=False))
        else:
            omitted_sources.append(str(vf.get("source") or ""))

    if omitted_sources:
        packed.append({
            "omitted_due_to_visual_budget_count": len(omitted_sources),
            "omitted_sources_sample": omitted_sources[:30],
        })
    return json.dumps(packed, ensure_ascii=False)


def _compact_json_budget(data: Any, budget_chars: int) -> str:
    raw = json.dumps(data, ensure_ascii=False)
    if len(raw) <= budget_chars:
        return raw
    return raw[:budget_chars] + "...[TRUNCATED]"


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _as_dict_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [v if isinstance(v, dict) else {"description": str(v)} for v in value]
    return []


def _detect_high_complexity(
    *,
    llm_flag: bool,
    instruction: str,
    probe: ProbeReport,
    exceptions: list[str],
    had_ocr_escalation: bool,
) -> bool:
    if llm_flag:
        return True
    if had_ocr_escalation:
        return True
    if len(exceptions) > 5:
        return True
    if any(t.startswith(LEGACY_MARKER_PREFIX) for t in probe.extracted_texts.values()):
        return True
    combined = (instruction or "").lower()
    if any(kw in combined for kw in _COMPLEXITY_KEYWORDS):
        return True
    return False


# ---------------------------------------------------------------------------
# Public Stage 1 entrypoint
# ---------------------------------------------------------------------------


async def run_ingestion(
    environment: BaseEnvironment,
    instruction: str,
    probe: ProbeReport,
    gateway: LLMGateway,
    work_dir: Path,
) -> CaseDossier:
    """Run Stage 1 ingestion and return a structured CaseDossier."""
    work_dir.mkdir(parents=True, exist_ok=True)
    ambiguities: list[str] = []

    # 1. Safe read-only HTTP_WEB crawl (strictly locked off for GUI/CLI surfaces)
    web_findings = await run_readonly_crawl(environment, probe, instruction=instruction)

    # 2. Download images & render scanned PDFs
    # For GUI tasks, strictly limit visual/text ingestion to /app/files/*
    is_gui_surface = probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11)
    if is_gui_surface:
        gui_probe = ProbeReport(
            surface=probe.surface,
            has_gui_token=probe.has_gui_token,
            gui_url=probe.gui_url,
            display=probe.display,
            has_session=probe.has_session,
            service_urls=[],
            readonly_hashes=probe.readonly_hashes,
            files_tree=probe.files_tree,
            extracted_texts={
                p: t for p, t in probe.extracted_texts.items() if p.startswith("/app/files/")
            },
            scanned_pdfs=[p for p in probe.scanned_pdfs if p.startswith("/app/files/")],
            image_files=[p for p in probe.image_files if p.startswith("/app/files/")],
            xlsx_previews={
                p: v for p, v in probe.xlsx_previews.items() if p.startswith("/app/files/")
            },
            available_tools=probe.available_tools,
            raw_summary=probe.raw_summary,
        )
        # If instruction explicitly references specific /app/files/* filenames, prefer those
        instr_lower = (instruction or "").lower()
        ref_imgs = [p for p in gui_probe.image_files if Path(p).name.lower() in instr_lower]
        if ref_imgs:
            gui_probe.image_files = ref_imgs
        ref_pdfs = [p for p in gui_probe.scanned_pdfs if Path(p).name.lower() in instr_lower]
        if ref_pdfs:
            gui_probe.scanned_pdfs = ref_pdfs
        effective_probe = gui_probe
    else:
        effective_probe = probe

    visuals = await _download_and_render_visuals(environment, effective_probe, work_dir, ambiguities)

    # 3. Two-phase hybrid visual perception:
    #    Phase A: Fast local CPU OCR (separate budget, never polluted by VLM latency/timeouts).
    #             Skip CPU OCR for inherently handwritten paths (e.g., phieu_thu/viet_tay).
    #    Phase B: Priority-ordered VLM escalation with bounded concurrency & separate budget.
    #             Any page exceeding VLM budget retains its Phase A local OCR text (with ☑/☒).
    results_by_idx: dict[int, dict[str, Any]] = {}
    had_ocr_escalation = False
    vlm_candidates: list[tuple[int, str, Path, Any, list[str]]] = []

    ordered_visuals = _order_visuals_for_ocr(visuals)
    local_ocr_elapsed = 0.0
    local_ocr_skipped: list[str] = []

    for orig_idx, source_label, local_path in ordered_visuals:
        if detect_handwritten_hint(None, source_label, ""):
            vlm_candidates.append((orig_idx, source_label, local_path, None, ["handwritten_path"]))
            continue

        if local_ocr_elapsed >= MAX_LOCAL_OCR_SECONDS and (results_by_idx or vlm_candidates):
            local_ocr_skipped.append(source_label)
            continue

        t0 = time.monotonic()
        try:
            ocr_res = await ocr_image_async(local_path, source_label=source_label)
        except Exception as exc:
            ocr_res = None
            ambiguities.append(f"Local OCR failed for {source_label}: {type(exc).__name__}: {exc}")
        local_ocr_elapsed += time.monotonic() - t0

        need_vlm, vlm_reasons = _ocr_needs_vlm(ocr_res, source_label)
        if ocr_res is not None and not need_vlm:
            results_by_idx[orig_idx] = _build_local_ocr_finding(
                source_label,
                ocr_res,
                reasons=[],
                vlm_budget_exhausted=False,
            )
        else:
            vlm_candidates.append((orig_idx, source_label, local_path, ocr_res, vlm_reasons))

    if local_ocr_skipped:
        ambiguities.append(
            f"Local OCR wall-clock budget ({MAX_LOCAL_OCR_SECONDS:.0f}s) reached; {len(local_ocr_skipped)} remaining pages starting at {local_ocr_skipped[0]} were skipped (use inspect_image with #page=N if needed)."
        )

    if vlm_candidates:
        vlm_candidates.sort(key=lambda item: _vlm_candidate_priority(item[4], item[0]))
        to_vlm = vlm_candidates[:MAX_VLM_VISUAL_CALLS]
        overflow = vlm_candidates[MAX_VLM_VISUAL_CALLS:]

        for orig_idx, source_label, _local_path, ocr_res, vlm_reasons in overflow:
            if ocr_res is not None:
                results_by_idx[orig_idx] = _build_local_ocr_finding(
                    source_label,
                    ocr_res,
                    reasons=vlm_reasons,
                    vlm_budget_exhausted=True,
                )
            else:
                ambiguities.append(
                    f"VLM call cap ({MAX_VLM_VISUAL_CALLS}) reached; {source_label} was skipped (use inspect_image if needed)."
                )

        vlm_deadline = time.monotonic() + MAX_VLM_WALL_SECONDS
        sem = asyncio.Semaphore(MAX_VLM_CONCURRENCY)
        vlm_budget_skipped: list[str] = []

        async def _process_vlm_item(
            item: tuple[int, str, Path, Any, list[str]],
        ) -> tuple[int, dict[str, Any] | None, bool]:
            orig_idx, source_label, local_path, ocr_res, vlm_reasons = item
            async with sem:
                if time.monotonic() >= vlm_deadline and (results_by_idx or len(to_vlm) > 1):
                    vlm_budget_skipped.append(source_label)
                    if ocr_res is not None:
                        return (
                            orig_idx,
                            _build_local_ocr_finding(
                                source_label,
                                ocr_res,
                                reasons=vlm_reasons,
                                vlm_budget_exhausted=True,
                            ),
                            False,
                        )
                    return orig_idx, None, False
                try:
                    vf, escalated = await _run_vlm_on_image(
                        source_label,
                        local_path,
                        gateway,
                        ambiguities,
                        ocr_res=ocr_res,
                        vlm_reasons=vlm_reasons,
                        vlm_deadline=vlm_deadline,
                    )
                    return orig_idx, vf, escalated
                except Exception as exc:
                    ambiguities.append(f"Visual analysis failed for {source_label}: {type(exc).__name__}: {exc}")
                    if ocr_res is not None:
                        return (
                            orig_idx,
                            _build_local_ocr_finding(
                                source_label,
                                ocr_res,
                                reasons=vlm_reasons,
                                vlm_budget_exhausted=True,
                            ),
                            False,
                        )
                    return orig_idx, None, False

        vlm_outcomes = await asyncio.gather(*(_process_vlm_item(it) for it in to_vlm))
        for orig_idx, vf, escalated in vlm_outcomes:
            if vf is not None:
                results_by_idx[orig_idx] = vf
            if escalated:
                had_ocr_escalation = True

        if vlm_budget_skipped:
            ambiguities.append(
                f"VLM wall-clock budget ({MAX_VLM_WALL_SECONDS:.0f}s) reached; {len(vlm_budget_skipped)} images fell back to local OCR / skipped starting at {vlm_budget_skipped[0]}."
            )

    visual_findings: list[dict[str, Any]] = [
        results_by_idx[idx] for idx in sorted(results_by_idx.keys())
    ]

    # Flag legacy non-UTF-8 files explicitly
    legacy_files = [p for p, t in effective_probe.extracted_texts.items() if t.startswith(LEGACY_MARKER_PREFIX)]
    if legacy_files:
        ambiguities.append(f"Legacy non-UTF-8 encoding detected in files: {legacy_files}")

    # 4. Bulk text/policy dossier builder via FLASH (128K context)
    trimmed_texts = _trim_extracted_texts(effective_probe.extracted_texts, instruction, MAX_TEXT_BUDGET_CHARS)
    xlsx_json = _compact_json_budget(effective_probe.xlsx_previews, MAX_XLSX_BUDGET_CHARS)
    web_json = _compact_json_budget(web_findings, MAX_WEB_BUDGET_CHARS)

    def _visual_priority(vf: dict[str, Any]) -> tuple[int, int]:
        dr = vf.get("dual_read") if isinstance(vf.get("dual_read"), dict) else {}
        om = vf.get("ocr_meta") if isinstance(vf.get("ocr_meta"), dict) else {}
        is_vlm = dr.get("source") != "local_cpu_ocr"
        is_risky = bool(om.get("checkbox_count") or om.get("has_checkbox_hint") or om.get("is_handwritten_hint"))
        text_len = len(str(vf.get("raw_text") or ""))
        tier = 0 if (is_vlm or is_risky) else 1
        return (tier, -text_len)

    prioritized_visuals = sorted(visual_findings, key=_visual_priority)
    visual_json = _compact_visual_findings_for_dossier(prioritized_visuals, MAX_VISUAL_BUDGET_CHARS)

    dossier_prompt = (
        "You are building a complete CaseDossier JSON for an autonomous task-solving agent.\n"
        "Analyze the task instruction, extracted texts, spreadsheets, crawled web pages, and OCR/vision findings.\n\n"
        "CRITICAL INTERPRETATION RULES:\n"
        "1. Formulas vs plain values: Phrases like \"bạn được dùng công thức\" / \"bộ chấm sẽ mở file bằng LibreOffice, tính lại mọi công thức rồi so giá trị kết quả\" / \"formulas are allowed\" mean formulas are OPTIONAL/ALLOWED — NOT mandatory. Plain computed values are valid and must NOT be forbidden unless the instruction explicitly requires formulas (e.g., \"bắt buộc dùng công thức\" / \"must use formulas\").\n"
        "2. Ambiguities discipline: Record ONLY genuine unresolved contradictions, missing required data, legacy encodings, or OCR disagreements in `ambiguities`. Do NOT add self-resolved style remarks, hypothetical edge cases, or speculative notes. Return `[]` if there are no real unresolved ambiguities.\n"
        "3. `is_read_only_app` discipline: Set `is_read_only_app` to `true` ONLY when the instruction explicitly forbids mutating the WEB/GUI application (e.g., \"chỉ tra cứu\", \"việc tra cứu\", \"không tạo, sửa, hủy hay xóa ... trên trang quản trị\"). NEVER set `is_read_only_app=true` because of local input-file immutability guards like \"không sửa tệp gốc\" / read-only `/app/files/`. If the task requires sending/replying to emails or creating/updating/approving/canceling web/GUI records, `is_read_only_app` MUST be `false`.\n\n"
        "Return a SINGLE JSON object with EXACTLY these keys:\n"
        "- task_summary (string): clear summary of goal and deliverables\n"
        "- rules (array of strings): all business/calculation/validation rules verbatim or precisely summarized\n"
        "- exceptions (array of strings): all edge cases, addenda, overrides, exemptions\n"
        "- reason_code_priority (array of strings): ordered precedence for reason codes/statuses if applicable\n"
        "- scope_constraints (array of strings): date ranges, filters, entities, read-only rules, explicitly forbidden actions\n"
        "- output_requirements (array of objects): each describing path, format, schema/columns, sheet names, encoding\n"
        "- ambiguities (array of strings): ONLY genuine unresolved contradictions, missing data, OCR disagreements, or legacy encodings\n"
        "- is_read_only_app (boolean): true ONLY if task forbids mutating a web/GUI app (NEVER for local-file guards like \"không sửa tệp gốc\")\n"
        "- high_complexity (boolean): true if multiple policies/addenda, optimization/scheduling, legacy encodings, OCR disagreements, or >5 exceptions\n\n"
        f"=== SURFACE ===\n{probe.surface.value}\n\n"
        f"=== PROBE SUMMARY ===\n{probe.raw_summary}\n\n"
        f"=== FILES TREE (count={len(probe.files_tree)}) ===\n"
        f"{_compact_json_budget(probe.files_tree[:150], 8000)}\n\n"
        f"=== VERBATIM INSTRUCTION ===\n{instruction}\n\n"
        f"=== EXTRACTED TEXTS ===\n{json.dumps(trimmed_texts, ensure_ascii=False)}\n\n"
        f"=== XLSX PREVIEWS ===\n{xlsx_json}\n\n"
        f"=== WEB FINDINGS ===\n{web_json}\n\n"
        f"=== VISUAL FINDINGS ===\n{visual_json}\n\n"
        f"=== INGESTION NOTES / AMBIGUITIES ===\n{json.dumps(ambiguities, ensure_ascii=False)}\n"
    )

    flash_messages = [
        {
            "role": "system",
            "content": (
                "You are a meticulous systems analyst constructing a ground-truth CaseDossier. "
                "Preserve every rule, exception, output path, and discrepancy faithfully. Return ONLY valid JSON."
            ),
        },
        {"role": "user", "content": dossier_prompt},
    ]
    dossier_raw, _ = await gateway.complete_json(
        ModelTier.FLASH,
        flash_messages,
        stage="ingestion_dossier_flash",
        thinking=False,
        max_tokens=4096,
        temperature=0.0,
    )
    if not isinstance(dossier_raw, dict):
        dossier_raw = {}

    merged_ambiguities = list(dict.fromkeys(_as_str_list(dossier_raw.get("ambiguities")) + ambiguities))
    exceptions = _as_str_list(dossier_raw.get("exceptions"))
    high_complexity = _detect_high_complexity(
        llm_flag=bool(dossier_raw.get("high_complexity", False)),
        instruction=instruction,
        probe=probe,
        exceptions=exceptions,
        had_ocr_escalation=had_ocr_escalation,
    )

    return CaseDossier(
        task_summary=str(dossier_raw.get("task_summary") or instruction[:400]),
        rules=_as_str_list(dossier_raw.get("rules")),
        exceptions=exceptions,
        reason_code_priority=_as_str_list(dossier_raw.get("reason_code_priority")),
        scope_constraints=_as_str_list(dossier_raw.get("scope_constraints")),
        output_requirements=_as_dict_list(dossier_raw.get("output_requirements")),
        visual_findings=visual_findings,
        web_findings=web_findings,
        ambiguities=merged_ambiguities,
        is_read_only_app=_resolve_is_read_only_app(
            bool(dossier_raw.get("is_read_only_app", False)),
            instruction,
        ),
        high_complexity=high_complexity,
    )
