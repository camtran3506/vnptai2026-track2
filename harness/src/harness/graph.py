"""Pure-Python async Role-Routed ReAct + Independent Critic loop for VNPT Track 2 (v5.0.0)."""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from typing import Any, Awaitable, Callable, TypedDict

import httpx
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from .models import (
    BULK_PROMPT_TOKEN_THRESHOLD,
    ModelConfig,
    ModelRoster,
    StepRole,
    build_completion_kwargs,
    build_model_roster,
    default_tool_choice_for_model,
    get_context_limit,
    model_short_name,
    model_tier,
    select_model_for_role,
    step_down_reasoning,
)
from .ocr import is_ocr_available
from .probe import EnvProbe
from .ratelimit import RateLimiter, RateLimitWaitExceeded
from .tools import (
    ToolExecutor,
    collect_critic_evidence,
    get_tool_schemas,
    verify_expected_outputs,
)
from .trajectory import (
    DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
    GUI_SOFT_PROMPT_TOKEN_LIMIT,
    TrajectoryLogger,
    _estimate_chars,
    compact_messages,
    convert_multimodal_tool_messages,
    estimate_messages_tokens,
    extract_pinned_policy_context,
    is_protected_policy_message,
)

SYSTEM_PROMPT = """You are an autonomous agent in a Linux Docker container.

Tools:
- run_shell(command, timeout_sec): bash (Python, PDF/Office/CSV/JSON CLI tools). Pre-deployed pure-stdlib helpers live at `/tmp/work/kit_helpers.py` — import `sys.path.insert(0, '/tmp/work'); import kit_helpers as kh` instead of rewriting brittle parsers! Exact key signatures: `kh.http_get(url) -> dict['status','url','headers','body']`, `kh.http_post(url, data) -> dict['status','url','headers','body']` (both auto-attach `/app/.session` cookie; NEVER unpack as 2-tuple!), `kh.parse_html(html, base_url=...)`, `kh.extract_pagination_links(html, base_url=...)`, `kh.build_form_mutation`, `kh.read_session`, `kh.read_xlsx`, `kh.write_xlsx_cells`, `kh.parse_date`, `kh.parse_vnd`, `kh.norm_phone`, `kh.detect_vietnamese_encoding`, `kh.decode_vietnamese_bytes`, `kh.check_mojibake`, `kh.save_json`, `kh.save_csv`.
- read_file(path, start_line, end_line): read UTF-8 text, and natively extract ALL sheets of `.xlsx`/`.xlsm` and all paragraphs/tables of `.docx` (no `openpyxl` needed for reading!).
- write_file(path, content): write UTF-8 file (creates parent dirs).
- edit_file(path, old_text, new_text): replace one unique snippet in a UTF-8 file.
- ocr_files(paths, max_pages_per_pdf): offline CPU Hybrid OCR (PP-OCRv5_det + VietOCR INT8 printed + HTR-ConvText handwritten CTC + optional orientation/layout/SLANet_plus tables) for 1–60 scanned PDFs/images in ONE call at 0 vision tokens — returns exact text (or compact index + `/tmp/ocr_batch_*.json` path for multi-file/large dumps to parse with Python), inline `☑`/`☒` checkboxes, and `RED_STAMP`/`HANDWRITTEN` flags.
- inspect_pdf(path, paths, pages, page_filter, dpi, force_render): extract text and auto-OCR scanned PDFs offline (returns Vietnamese text or `/tmp/ocr_batch_*.json` path + `☑`/`☒` checkboxes + `RED_STAMP`/`HANDWRITTEN` flags at 0 vision tokens); pass `paths` (up to 16 PDFs) + `page_filter` (`"1"`, `"last"`, `"1,last"`, `"all"`) to build a 16-tile contact sheet for multi-doc triage, or `force_render=true` for visual pages.
- view_image(path, paths, pages, max_side, crop, grid, auto_bands): inspect PNG/JPEG or `.pdf` pages directly (`crop=[x1,y1,x2,y2]`, `auto_bands=true` for dense handwritten receipts/forms, or `paths` for a contact-sheet montage).
- finish(summary): stop only after required outputs and live state changes are verified.

Rules:
1. Only final container state (/app/output/*, DB/web/GUI state) is graded—never chat text.
2. Be fast and token-efficient: batch inspections, use parallel tool calls, keep prose minimal. Trust the `[Environment]` summary—do NOT waste steps probing tools already listed. Persist extracted facts/numbers to `/tmp/facts.md` so compaction never loses them. When `ocr_files`/`inspect_pdf` writes `/tmp/ocr_batch_*.json`, parse it with Python in `run_shell` instead of printing the whole file to stdout. If multiple `/tmp/ocr_batch_*.json` exist, load ALL of them via glob before filtering, deleting, or computing outputs.
3. Full inventory: inspect ALL relevant files before computing—rotated logs (`.log.1`), hidden dotfiles, ALL sheets of `.xlsx`, ALL PNGs/PDFs (every file in any numbered series like `*_01..26.pdf`), ALL emails AND their downloadable attachments (e.g. `http://mail.local:8080/files/*.pdf`, `lich_ban_dot_xuat_*.pdf`)/addenda/exclusion lists. For bulk scanned PDFs or image folders (invoices, contracts, forms), call `ocr_files(paths=[...])` FIRST (up to 60 files per call, 0 vision tokens) or `inspect_pdf(paths=[...])` (up to 16 PDFs, with `page_filter="1,last"` for 16-tile contact-sheet triage) instead of viewing images page-by-page. Never `cat` binary files or dump huge HTML to stdout.
4. Vision/handwriting discipline: rely on `ocr_files` / auto-OCR `inspect_pdf` (Hybrid `VietOCR INT8` printed + `HTR-ConvText` handwritten CTC) for printed scans and `☑`/`☒` checkboxes, and call `view_image` (`max_side=1600`, `auto_bands=true`, or tight `crop=[x1,y1,x2,y2]`) on dense receipts or forms flagged `HANDWRITTEN` and to visually verify narrow `SL` quantity digits, handwritten IDs/dates/prefixes, and key amounts. Treat `view_image(paths=[...])` montages as triage ONLY—NEVER transcribe final digits, names, or amounts from a downscaled montage of handwritten receipts/forms; inspect each handwritten file individually (`auto_bands=true` or tight `crop`). ALWAYS cross-check numeric figures against Vietnamese written-out words ("Bằng chữ") and arithmetic totals (`qty × unit_price == line_total` — if OCR reads `qty=0` or a mismatched digit while `line_total > 0`, visually verify via `view_image` before sending any rejection/mutation; do NOT alter an amount that already matches "Bằng chữ" + subtotal!). Double-check Vietnamese diacritics before writing/typing. Do NOT repeatedly re-crop already-legible images. When a field is visually blurred/redacted/obstructed and the task specifies an unreadable placeholder, record that placeholder verbatim—NEVER guess or back-calculate it from totals or other fields.
5. Spreadsheet & encoding discipline: use Python for ALL filtering/math (never mental math). For `.xlsx`, use `kit_helpers.read_xlsx` / `write_xlsx_cells` FIRST (do NOT `import openpyxl` unless `py:openpyxl` appears in `[Environment]`; fallback to `zipfile`+`xml.etree.ElementTree` reading exact column letters like `r="C5"` dynamically up to `ws.max_column` from each sheet's own header row—never hardcoded column offsets). Assert aggregate invariants (row counts, column totals) in code. Preserve existing sheets, styles, and untouched cells. Use `kit_helpers.detect_vietnamese_encoding`/`decode_vietnamese_bytes` for legacy CP1258/TCVN3/VNI files and `kit_helpers.parse_date` and Python `datetime.date.weekday()` for ALL working-day / weekend / deadline cutoff counts (never count days mentally).
6. HTML/web apps (`/app/.session`): inspect HTML `<form>`/`<table>`/pagination early with `/tmp/work/kit_helpers.py` (`kh.parse_html(html, base_url=...)`, `kh.extract_pagination_links(html, base_url=...)`, `kh.build_form_mutation`, `kh.http_get(url) -> dict['status','body',...]`, `kh.http_post(url, data) -> dict['status','body',...]` — both return a `dict`, NOT a tuple, and auto-attach `/app/.session` or accept `cookie=kh.read_session()`)—never dump raw HTML with bare `curl`. Never combine `curl -L` with `-X POST` (it turns 302/303 redirects into re-POSTs causing false 404s; use `kh.http_post(..., cookie=kh.read_session())`/Python `urllib`/`requests` or `curl -i` without `-L` for POST).
7. Pre-mutation & side-effect hygiene:
   - Read ALL referenced PDFs, email attachments (`/files/*.pdf`, `lich_ban_dot_xuat_*.pdf`), and policy addenda FIRST before any write—post-hoc checks cannot undo committed POSTs/GUI clicks (zero-side-effect gate).
   - Snapshot pre-mutation live ERP/DB/email state to `/tmp/pre_state.json` BEFORE sending any mutation.
   - Compute ALL mutations AND `/app/output/*` (e.g. `answer.json`, derived programmatically from live ID mappings and ALL processed files/batches—never hand-typed from memory) in ONE clean `/tmp/solve.py` file (NOT throwaway inline heredocs — write `/tmp/solve.py` via `write_file`, using dynamic header lookup, `ws.max_column`, and aggregate invariant assertions, then execute `python3 /tmp/solve.py` and patch with `edit_file`) BEFORE any irreversible POST/DB write or email send.
   - If an email/mutation script crashes mid-loop, ALWAYS inspect outbox/live state first and skip already-sent/already-mutated items before retrying!
   - NEVER recompute diffs from post-mutation ERP views. NEVER send probe/test emails, NEVER create dummy test orders, and NEVER send a 2nd/duplicate/correction email to the same recipient (check the outbox/DB/list page first). NEVER probe or brute-force `/admin`, `/reset`, or `/delete` endpoints. Inspect full POST HTML responses for 2-step confirmation forms (`Xác nhận`). Stage output rewrites in `/tmp/` instead of `rm -rf /app/output/...`.
8. Early output & verification gate: write valid required output files BEFORE `remaining < 90s` so you never time out with empty outputs. ALWAYS re-read live DB/API/email/GUI state after writes to confirm persistence and zero unintended side effects. Before calling `finish`, verify every output file exists, matches exact schema/value semantics (`<mã>` codes vs filenames, relative vs absolute paths, types/encoding), and satisfies every policy clause (cutoff dates, exclusions, tie-breakers, reason codes).
"""

GUI_SYSTEM_ADDENDUM = """
GUI Tools:
- gui_screenshot(max_side, crop, grid): capture 1:1 native screen with 4-edge coordinate-grid overlay and last-click red crosshair. Coordinates are ALWAYS in original screen pixels (never resized image pixels).
- gui_act(actions): execute deterministic GUI actions in sequence (`click`, `double_click`, `triple_click`, `clear_field`, `type`, `key`, `scroll`, `drag`, `navigate`/`goto`, `wait`) with a single post-batch screenshot. Returns `screen_changed`, `pixel_diff_ratio`, `roi_diff_ratio`, `state_changing`, and `last_click` red crosshair feedback.

GUI Rules:
- Use `crop` `[x1,y1,x2,y2]` to read small text, numbers, stamps, or signatures accurately.
- **ALWAYS batch 2–5 deterministic actions in ONE `gui_act(actions=[...])` call** instead of 1 action per turn:
  - Web/Tkinter form fill recipe: `[clear_field(x1,y1,"val1"), clear_field(x2,y2,"val2"), click(combo_x,combo_y), key("Down"), key("Return")]`
  - Tkinter Tab-chaining recipe: click inside the **white input box** (NEVER on the label text!), then `[click(box1_x,box1_y), clear_field(...), key("Tab"), type("val2"), click(save_x,save_y)]`
  - Native `<select>` / Tkinter `ttk.Combobox`: ALWAYS use `click` on the dropdown box + `key("Down")` / `key("Up")` + `key("Return")` (never blindly click floating menu coordinates without verifying), and NEVER combine `Down`/`Up` + `Return` with a trailing `click(Submit/Approve/Reject)` in the same `gui_act` batch — inspect the visible selected value on the screenshot first before submitting.
  - Webmail `Soạn thư` Compose form: click `Soạn thư`, fill Recipient (`Người nhận`), Subject (`Tiêu đề`), and Body (`Nội dung`) by clicking inside each white field, verify with `grid=false` crop BEFORE clicking Send (`Gửi`), and NEVER send duplicate emails.
- Chromium URL navigation: on `gui_desktop`, use `{"type": "navigate", "url": "http://..."}` (or alias `goto`) to jump directly to known URLs instead of wasting clicks. NEVER spam `ctrl+w` (closing tabs breaks the browser); use `{"type": "key", "key": "Alt+Left"}` to go back!
- **In-browser PDFs**: before clicking a PDF link in Chromium, check if the file already exists under `/app/files/` (read it in 1 step via `inspect_pdf`/`read_file`!). If it only exists in the browser, check the PDF viewer page counter (`1 / 1` means ONLY 1 page — do NOT scroll/pagedown looking for page 2), and NEVER click Chromium's dark PDF viewer toolbar (`y ~ 80–135`, rotate/zoom/print icons). To scroll a multi-page PDF, click once inside the white document body (`x~640, y~400`) to focus it before `pagedown`/scroll; read it in <=3 steps using `pagedown` + `gui_screenshot(crop=..., grid=false)`. If a PDF/attachment opened in a new browser tab, `Alt+Left` has no effect — click the original app tab in the top tab bar (`y ~ 18–24`) or use `navigate(url=...)` to return immediately. On `gui_desktop`, NEVER use `ctrl+a`/`ctrl+c` to copy text out of Chromium (the desktop clipboard is isolated from `run_shell`), and do NOT zoom out (`ctrl+minus`) making text blurry — read PDFs cleanly by cropping the document body with `gui_screenshot(crop=..., grid=false)`.
- Replacing input text: on Linux Tkinter/X11 forms, always prefer `clear_field` (`{"type": "clear_field", "x": ..., "y": ..., "text": "..."}`) over `triple_click` or `ctrl+a` so multi-word text is cleared completely and old/new values never concatenate.
- Scrolling: **POSITIVE `dy` scrolls DOWN**, negative `dy` scrolls UP (keep `|dy| <= 10` on `gui_desktop`). For long pages or PDF viewers in Chromium, clicking inside the content pane and pressing `pagedown`/`pageup`/`home`/`end` is also reliable. Before saving/finishing a form, crop the filled form with `grid=false` to verify EVERY required input field has the exact value.
- Check `screen_changed`, `pixel_diff_ratio`, and `roi_diff_ratio` after every `gui_act`: if `screen_changed=False`, check the red crosshair offset or crop the target area with `grid=true` to re-locate before retrying—do NOT repeat blind clicks. After clicking Save/Submit/Approve/Reject (`Lưu`, `Lưu đáp án`, `Xác nhận`, `Gửi`), if `screen_changed=False` and no explicit saved/submitted confirmation appears, you MUST re-target (crop the button with `grid=true` or use `Tab`+`Space`/`Enter`) until confirmed — filled input fields alone do NOT prove saving. If `Alt+Left` reports `screen_changed=False`, stop pressing it and use `navigate(url=...)` directly. On multi-voucher/form tasks, verify every policy clause (including secondary tabs such as balances/limits), confirm active status filters (e.g., pending-only), and confirm the exact selected dropdown/reason value before clicking irreversible Approve/Reject/Save actions—NEVER blindly approve/reject unverified items even when time is running low (start live UI actions well before `remaining ~240s`).
- 100% screen-only for GUI tasks (STRICT COMPETITION RULE): NEVER inspect or modify GUI application source code, processes, or backend databases/APIs via run_shell/read_file, and never invoke raw `xdotool` or `DISPLAY=:99` directly (neither in `gui_desktop` nor `gui_x11`)—use `gui_screenshot` and `gui_act` exclusively for all GUI interaction.
- For `gui_desktop`: Chromium runs in a **separate container** (`gui.local:8000` ONLY serves `/v1/screenshot` and `/v1/action`, already wrapped by `gui_screenshot` and `gui_act`). NEVER navigate Chromium to `http://gui.local:8000` or `http://localhost:8000`, NEVER click window close/minimize at top-right (`y<35, x>1180`), and NEVER run `curl` against `gui.local` or browser-bar hostnames (`erp.local`, etc.). Use `run_shell`/`write_file` ONLY for local math, `/tmp/facts.md`, and writing `/app/output/*`.
- Re-capture a screenshot after state-changing submissions to confirm persistence before calling `finish`.
"""

_CRITIC_SYSTEM_PROMPT = """You are an independent, strict, adversarial pre-finish Critic auditing a worker agent's final outputs and container/live state before submission.

Your job is to catch real defects — NEVER invent hypothetical issues not grounded in the instruction, policy extracts, or evidence below.

Audit these 4 mandatory checklists:
1. Policy & Calculation Completeness: check EVERY numbered policy/instruction clause — date parsing & boundary intervals (inclusive vs exclusive), priority/exclusion rules, rounding/units, arithmetic sanity checks (`qty × unit_price == line_total`, subtotal sums), calendar/weekday deadline checks, and dynamic Excel column coverage (verify aggregate invariants/totals in `/tmp/solve.py`, not just single-row spot checks).
2. Output Schema & Value Semantics: check exact output filenames, JSON/CSV/XLSX schema keys & types, `<mã>` entity codes vs raw filenames, `.pdf` extensions, relative vs absolute paths, Vietnamese diacritics, and non-null reason codes on refused/rejected rows.
3. Live Post-State vs Output Reconciliation: reconcile DB/ERP/email/GUI mutations against `/app/output/*` (e.g. `answer.json`) and `/tmp/pre_state.json`. On GUI tasks, check the attached screenshot AND `gui_state_changing_count` — if the task requires GUI edits/submissions and `gui_state_changing_count == 0` or the screenshot shows an unsubmitted/empty form, FAIL immediately! If `last_gui_state_changing_screen_changed=False` and the screenshot shows no explicit saved/submitted confirmation (merely filled input boxes does NOT prove saving), FAIL immediately! On authenticated web/service CLI tasks (`has_session_cookie=True`), check `service_mutation_count` and the action log — if the task requires live web/ERP/DB/email writes or approvals and `service_mutation_count == 0` (only `/app/output/*` was written), FAIL immediately!
4. Source Coverage Completeness: check `uninspected_series` and multi-page scanned PDFs/attachments — if a required numbered file series or referenced attachment was partially skipped, FAIL and list the missing files.

Response format (STRICT):
- Line 1 MUST be exactly `VERDICT: PASS` or `VERDICT: FAIL`.
- If `VERDICT: PASS`, add at most 1 concise confirmation line.
- If `VERDICT: FAIL`, list concrete numbered defects (`1. ...`, `2. ...`) naming the exact file/field/clause and exact surgical fix required. Do NOT suggest re-sending already-sent emails or re-submitting already-persisted writes. NEVER FAIL solely to demand undoing or re-creating an already-committed, irreversible ERP/DB/email mutation that has no edit/cancel endpoint; if FAILing for other fixable defects, explicitly mark already-committed items `DO NOT RE-CREATE / DO NOT DOUBLE-POST`."""


def build_system_prompt(
    gui_mode: str = "none",
    *,
    include_ocr: bool | None = None,
) -> str:
    """Build the system prompt, dynamically omitting `ocr_files` guidance when offline OCR is unavailable."""
    ocr_enabled = is_ocr_available() if include_ocr is None else bool(include_ocr)
    base = SYSTEM_PROMPT
    if not ocr_enabled:
        lines: list[str] = []
        for line in base.splitlines():
            if line.strip().startswith("- ocr_files("):
                continue
            cleaned = line.replace("`ocr_files`/`inspect_pdf`", "`inspect_pdf`")
            cleaned = cleaned.replace("call `ocr_files(paths=[...])` FIRST (up to 60 files per call, 0 vision tokens) or ", "call ")
            cleaned = cleaned.replace("rely on `ocr_files` / auto-OCR `inspect_pdf`", "rely on `inspect_pdf`")
            cleaned = cleaned.replace("auto-OCR scanned PDFs offline (returns Vietnamese text or `/tmp/ocr_batch_*.json` path + `☑`/`☒` checkboxes + `RED_STAMP`/`HANDWRITTEN` flags at 0 vision tokens); ", "extract embedded PDF text and render visual contact sheets; ")
            lines.append(cleaned)
        base = "\n".join(lines) + "\n"
    if (gui_mode or "none").strip().lower() != "none":
        return base + GUI_SYSTEM_ADDENDUM
    return base


_CONTEXT_ERROR_HINTS = (
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
    "token limit",
    "prompt is too long",
    "exceeds the maximum",
)

_MULTIMODAL_TOOL_HINTS = (
    "image_url",
    "tool message",
    "role 'tool'",
    'role "tool"',
    "content must be a string",
    "expected a string",
    "multimodal",
)

_PARAM_ERROR_HINTS = (
    "reasoning_effort",
    "chat_template_kwargs",
    "enable_thinking",
    "tool_choice",
    "extra_body",
    "max_tokens",
    "invalid parameter",
    "unsupported parameter",
    "unexpected keyword",
    "unknown parameter",
    "validation error",
    "not supported",
)

_MAX_RECOVERY_ACTIONS = 10
_MAX_RATE_LIMIT_RETRIES = 6
_SHARED_MAX_RECOVERY_ACTIONS = 30
_SHARED_MAX_RATE_LIMIT_RETRIES = 12
_SHARED_MAX_TRANSIENT_RETRIES_PER_MODEL = 3
_SHARED_MAX_TRANSIENT_CYCLES = 2
_TRANSIENT_BACKOFF_CAP_SEC = 30.0
MAX_IMAGE_ERROR_RECOVERIES_PER_TASK = 3
_IMAGE_PROCESSING_ERROR_HINTS = (
    "qwen3vlprocessor",
    "pil.image",
    "image_pad",
    "vision_start",
    "invalid image",
    "cannot identify image",
    "image size",
)
_IMAGE_REMOVED_PLACEHOLDER = (
    "[image removed after gateway image-processing error; retry with valid crop or full image]"
)
_RATE_LIMIT_BACKOFF_RANGES: tuple[tuple[float, float], ...] = (
    (3.0, 6.0),
    (7.0, 13.0),
    (14.0, 22.0),
    (22.0, 35.0),
    (30.0, 45.0),
)
_MAX_TRANSIENT_RETRIES_PER_MODEL = 2
_MAX_TEXT_ONLY_RETRIES = 2
_MAX_LENGTH_RETRIES = 4
_MAX_FINISH_REJECTIONS = 2
_MAX_FALLBACK_FINISH_REJECTIONS = 2
_FALLBACK_FINISH_MIN_REMAINING_SEC = 25.0
_MAX_CRITIC_CYCLES = 2
_MAX_AUDIT_VISION_CROPS = 4
_CRITIC_MIN_REMAINING_SEC = 50.0
_CRITIC_SECOND_CYCLE_MIN_REMAINING_SEC = 95.0
_UNVERIFIED_MUTATION_MIN_REMAINING_SEC = 25.0
_BULK_INGEST_TOOL_CHARS_THRESHOLD = 6_000
_STICKY_FAILOVER_MIN_STEPS = 3
_STICKY_FAILOVER_COOLDOWN_SEC = 45.0
_GUI_X11_DEESCALATE_PROGRESS_STEPS = 4
_NON_GUI_DEESCALATE_PROGRESS_STEPS = 3
_AUDIT_PATCHING_MAX_STEPS = 4
_CONSECUTIVE_TOOL_ERRORS_ESCALATE = 3
_REPEATED_ERROR_SIG_ESCALATE = 3
_GUI_NEAR_CLICK_RADIUS_PX = 12

_SOFT_HTML_ERROR_RE = re.compile(
    r"<title>\s*([^<]{0,80}?(?:không tìm thấy|không lưu được|lỗi|error|400|403|404|405|422|500|"
    r"bad request|not found|forbidden|method not allowed|unprocessable|internal server)[^<]{0,60})\s*</title>",
    re.IGNORECASE,
)
_SOFT_HTTP_STATUS_RE = re.compile(
    r"\bHTTP/\d(?:\.\d)?\s+([45]\d\d)\b",
    re.IGNORECASE,
)
_SOFT_JSON_ERROR_RE = re.compile(
    r'"(?:error|err|message)"\s*:\s*"([^"]{3,80})"',
    re.IGNORECASE,
)

_HTTP_MUTATION_RE = re.compile(
    r"(?:-X\s*(?:POST|PUT|DELETE|PATCH)|--request\s+(?:POST|PUT|DELETE|PATCH)|"
    r"\b(?:requests|httpx|session)\.(?:post|put|delete|patch)\s*\(|"
    r"\b(?:http_post|build_form_mutation)\s*\(|"
    r"\b(?:Request|urlopen)\s*\([^\n]*\bdata\s*=\s*(?!None\b)|"
    r"\bmethod\s*=\s*['\"](?:POST|PUT|DELETE|PATCH)['\"]|"
    r"\bcurl\b[^\n]*(?:\s-d\s|\s--data(?:-(?:raw|binary|urlencode))?\s|\s-F\s))",
    re.IGNORECASE,
)
_SQL_MUTATION_RE = re.compile(
    r"\b(?:INSERT\s+INTO|UPDATE\s+\S+\s+SET|DELETE\s+FROM|REPLACE\s+INTO|"
    r"DROP\s+TABLE|ALTER\s+TABLE)\b",
    re.IGNORECASE,
)
_EMAIL_MUTATION_RE = re.compile(
    r"\b(?:smtplib|sendmail|send_message|SMTP_SSL)\b|\bmail\s+-s\b",
    re.IGNORECASE,
)
_LIVE_VERIFY_SHELL_RE = re.compile(
    r"(?:\b(?:SELECT\s+|PRAGMA\s+|sqlite3\b|psql\b|mysql\b|imaplib\b|poplib\b|http_get\s*\(|"
    r"requests\.get\s*\(|httpx\.get\s*\(|urlopen\s*\()|"
    r"\bcurl\b[^\n]*https?://|"
    r"https?://[^\s'\"]+(?:/list|/outbox|/sent|/inbox|/orders|/inventory|/verify|/status|/api/))",
    re.IGNORECASE,
)
_OUTPUT_SHELL_REDIRECT_RE = re.compile(
    r"(?:>{1,2}\s*['\"]?/app/output/|\b(?:tee|cp|mv|install)\b[^\n]*/app/output/)",
    re.IGNORECASE,
)
_PYTHON_CMD_RE = re.compile(r"\bpython3?\b", re.IGNORECASE)
_PYTHON_FILE_WRITE_RE = re.compile(
    r"(?:\bopen\s*\([^)]*(?:['\"][wax+]|mode\s*=\s*['\"][wax+])"
    r"|write_text\s*\(|write_bytes\s*\(|json\.dump\s*\(|csv\.(?:Dict)?[Ww]riter\s*\("
    r"|\.to_csv\s*\(|\.to_excel\s*\(|\.save\s*\(|shutil\.(?:copy|move)\s*\()",
    re.IGNORECASE,
)
_SCRIPT_EXEC_RE = re.compile(r"(?:\b(?:python3?|bash|sh)\b|\./[^\s]+)", re.IGNORECASE)
_SOLVE_OR_MUTATION_SCRIPT_RE = re.compile(
    r"(?:/tmp/solve\.py|pre_state\.json|http_post|requests\.post|smtplib|UPDATE\s+\S+\s+SET|INSERT\s+INTO)",
    re.IGNORECASE,
)
_FORM_INSPECT_RE = re.compile(
    r"(?:<form\b|parse_html|build_form_mutation|pre_state\.json|action=['\"]/)",
    re.IGNORECASE,
)
_POLICY_COMPLEXITY_RE = re.compile(
    r"(?:quy\s+chế|quy_che|phụ\s+lục|phu_luc|loại\s+trừ|ngoại\s+lệ|ưu\s+tiên|"
    r"đối\s+chiếu|công\s+thức|reason_code|ma_ly_do|gửi\s+email|gửi\s+thư|erp\.local|mail\.local)",
    re.IGNORECASE,
)
_CRITIC_VERDICT_RE = re.compile(r"VERDICT\s*:\s*(PASS|FAIL)\b", re.IGNORECASE)


class AgentState(TypedDict):
    messages: list[dict[str, Any]]
    step: int
    done: bool
    stop_reason: str
    last_prompt_tokens: int
    total_prompt_tokens: int
    total_completion_tokens: int
    tool_image_fallback: bool
    reasoning_override: str | None
    active_model_id: str
    active_short_name: str
    active_tool_choice: str
    max_tokens_override: int | None
    text_only_retries: int
    length_retries: int


def _extract_error_info(exc: Exception) -> tuple[int | None, str | None, str, str | None]:
    """Extract (status_code, error_code, error_message, response_id) from an OpenAI SDK error."""
    status_code: int | None = getattr(exc, "status_code", None)
    error_code: str | None = None
    error_message = str(exc)
    response_id: str | None = None

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error") if isinstance(body.get("error"), dict) else body
        raw_code = err_obj.get("code")
        if raw_code is not None:
            error_code = str(raw_code)
        raw_msg = err_obj.get("message")
        if isinstance(raw_msg, str) and raw_msg.strip():
            error_message = raw_msg.strip()
        raw_id = body.get("id") or err_obj.get("request_id")
        if isinstance(raw_id, str) and raw_id.strip():
            response_id = raw_id.strip()

    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None)
        if headers is not None and response_id is None:
            for hdr in ("x-request-id", "request-id"):
                val = headers.get(hdr)
                if val:
                    response_id = str(val).strip()
                    break

    return status_code, error_code, error_message, response_id


_UPSTREAM_TRANSIENT_401_HINTS = (
    "litellm",
    "openaiexception",
    "provided: none",
    "incorrect api key provided: none",
)


def _is_transient_upstream_401(
    status_code: int | None,
    error_code: str | None,
    msg: str,
    *,
    step: int = 0,
) -> bool:
    """Detect transient upstream LiteLLM/gateway 401 hiccups (not a bad team virtual key)."""
    if status_code != 401:
        return False
    code_l = (error_code or "").lower()
    msg_l = msg.lower()
    # Explicit team-key / policy rejections remain fatal auth errors.
    if code_l == "policy_service_error" or (error_code == "IDG-00000418" and "virtual key" in msg_l):
        return False
    if any(hint in msg_l for hint in _UPSTREAM_TRANSIENT_401_HINTS):
        return True
    # Earlier turns already succeeded with the same key -> mid-trial 401 is an upstream hiccup.
    if step > 0:
        return True
    return False


def _is_auth_or_key_error(
    status_code: int | None,
    error_code: str | None,
    msg: str,
    *,
    step: int = 0,
) -> bool:
    if status_code is not None and status_code >= 500:
        return False
    if _is_transient_upstream_401(status_code, error_code, msg, step=step):
        return False
    code_l = (error_code or "").lower()
    msg_l = msg.lower()
    if status_code == 401 or code_l == "policy_service_error":
        return True
    if error_code == "IDG-00000418" and "virtual key" in msg_l:
        return True
    return False


def _is_model_unavailable_error(status_code: int | None, error_code: str | None, msg: str) -> bool:
    msg_l = msg.lower()
    if error_code == "IDG-00000418" and "proxy model" in msg_l:
        return True
    if status_code == 403 or error_code == "IDG-00000403":
        return True
    if status_code == 404:
        return True
    return False


def _is_context_error(status_code: int | None, error_code: str | None, msg: str) -> bool:
    if status_code == 429:
        return False
    msg_l = msg.lower()
    if any(hint in msg_l for hint in _CONTEXT_ERROR_HINTS):
        return True
    if status_code == 400 and (error_code or "").lower() == "bad_request":
        return True
    return False


def _make_empty_choices_error(client: Any, message: str) -> InternalServerError:
    """Build a valid InternalServerError with a real httpx.Response (openai>=3.x requires response.request)."""
    raw_url = str(getattr(client, "base_url", "") or "http://localhost").rstrip("/")
    if not raw_url.startswith(("http://", "https://")):
        raw_url = "http://localhost"
    req = httpx.Request("POST", f"{raw_url}/chat/completions")
    resp = httpx.Response(500, request=req)
    return InternalServerError(
        message,
        response=resp,
        body={"error": {"code": "empty_choices", "message": "Empty choices"}},
    )


def _is_multimodal_tool_error(msg: str) -> bool:
    msg_l = msg.lower()
    if any(hint in msg_l for hint in _MULTIMODAL_TOOL_HINTS):
        return True
    if (
        "tool" in msg_l
        and ("content" in msg_l or "image" in msg_l)
        and ("invalid" in msg_l or "string" in msg_l or "unsupported" in msg_l)
    ):
        return True
    return False


def _is_image_processing_error(status_code: int | None, msg: str) -> bool:
    """Detect gateway HTTP 400/500 failures caused by malformed/degenerate image inputs."""
    if status_code not in (400, 500):
        return False
    msg_l = (msg or "").lower()
    return any(hint in msg_l for hint in _IMAGE_PROCESSING_ERROR_HINTS)


def _strip_images_for_recovery(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove image_url parts from messages while preserving role/tool_call_id/tool_calls structure.

    Strips the most recent message(s) containing image_url first, returning (updated_messages, removed_count).
    """
    updated = list(messages)
    removed = 0
    for idx in range(len(updated) - 1, -1, -1):
        msg = updated[idx]
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        if not any(isinstance(p, dict) and p.get("type") == "image_url" for p in content):
            continue
        new_parts: list[dict[str, Any]] = []
        msg_removed = 0
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                new_parts.append({"type": "text", "text": _IMAGE_REMOVED_PLACEHOLDER})
                msg_removed += 1
            else:
                new_parts.append(part)
        if msg_removed > 0:
            new_msg = dict(msg)
            if msg.get("role") == "tool" and all(
                isinstance(p, dict) and p.get("type") == "text" for p in new_parts
            ):
                new_msg["content"] = "\n".join(str(p.get("text", "")) for p in new_parts)
            else:
                new_msg["content"] = new_parts
            updated[idx] = new_msg
            removed += msg_removed
            # Remove newest offending image message first; next recovery handles older ones if needed.
            break
    return updated, removed


def _is_param_error(status_code: int | None, error_code: str | None, msg: str) -> bool:
    if (error_code or "").lower() == "invalid_request":
        return True
    if status_code in (400, 422, 500):
        msg_l = msg.lower()
        return any(hint in msg_l for hint in _PARAM_ERROR_HINTS)
    return False


def _is_daily_quota_error(error_code: str | None, msg: str) -> bool:
    msg_l = msg.lower()
    code_l = (error_code or "").lower()
    if code_l == "insufficient_quota":
        return True
    if "insufficient_quota" in msg_l or "daily quota" in msg_l or "billing" in msg_l:
        return True
    return False


def _retry_after_seconds(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
    except ValueError:
        return None
    return max(1.0, min(val, 65.0))


def _compute_rate_limit_wait(
    exc: Exception,
    attempt: int,
    backoff_base_sec: float,
    remaining: float,
    *,
    wall_now: float | None = None,
) -> float:
    """Compute jittered exponential backoff wait for HTTP 429 (honoring Retry-After)."""
    _ = wall_now  # Kept for signature compatibility; avoids :01.5 herd wakeups.
    max_wait = max(0.0, remaining - 15.0)
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return max(0.0, min(retry_after, max_wait))
    if backoff_base_sec <= 0.0:
        return 0.0

    lo, hi = _RATE_LIMIT_BACKOFF_RANGES[min(max(0, attempt), len(_RATE_LIMIT_BACKOFF_RANGES) - 1)]
    wait_s = random.uniform(lo, hi)
    return max(0.0, min(wait_s, max_wait))


def _has_invalid_tool_call_json(tool_calls: list[dict[str, Any]]) -> bool:
    """Return True if any tool_call has malformed JSON OR is missing required args due to length truncation."""
    _REQUIRED_TOOL_ARGS: dict[str, tuple[str, ...]] = {
        "write_file": ("path", "content"),
        "edit_file": ("path", "old_text", "new_text"),
        "run_shell": ("command",),
        "read_file": ("path",),
        "finish": ("summary",),
    }
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw = fn.get("arguments")
        if not isinstance(raw, str):
            return True
        try:
            parsed = json.loads(raw)
        except Exception:
            return True
        if not isinstance(parsed, dict):
            return True
        req_keys = _REQUIRED_TOOL_ARGS.get(name)
        if req_keys:
            for k in req_keys:
                if k not in parsed or parsed[k] is None:
                    return True
    return False


def _is_mutation_shell_command(cmd: str) -> bool:
    if not cmd:
        return False
    if _HTTP_MUTATION_RE.search(cmd) or _EMAIL_MUTATION_RE.search(cmd):
        return True
    if _SQL_MUTATION_RE.search(cmd) and ("sqlite" in cmd.lower() or ".db" in cmd.lower()):
        return True
    return False


def _is_output_write_shell_command(cmd: str) -> bool:
    """Return True when run_shell writes to /app/output/ (ignores read-only ls/cat/json.load)."""
    if not cmd or "/app/output/" not in cmd:
        return False
    if _OUTPUT_SHELL_REDIRECT_RE.search(cmd):
        return True
    if _PYTHON_CMD_RE.search(cmd) and _PYTHON_FILE_WRITE_RE.search(cmd):
        return True
    return False


def _is_script_execution_command(cmd: str, script_paths: set[str]) -> bool:
    """Return True when run_shell executes one of the previously written mutation scripts."""
    if not cmd or not script_paths:
        return False
    if "-m py_compile" in cmd or "--dry-run" in cmd:
        return False
    if not _SCRIPT_EXEC_RE.search(cmd):
        return False
    return any(sp and sp in cmd for sp in script_paths)


def _is_live_verification_shell_command(cmd: str) -> bool:
    """Return True ONLY for live DB/HTTP/service verification queries, NOT local file reads (cat/ls/head)."""
    if not cmd:
        return False
    if _is_mutation_shell_command(cmd):
        return False
    return bool(_LIVE_VERIFY_SHELL_RE.search(cmd))


def _extract_error_signature(tool_name: str, result_text: str, is_error: bool) -> str | None:
    """Return a normalized signature for hard tool errors or soft HTTP/script errors."""
    text = (result_text or "").strip()
    if not text:
        return f"err:{tool_name}:empty" if is_error else None

    if is_error:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        tail = lines[-1] if lines else text[:120]
        norm = re.sub(r"\s+", " ", tail)[:120].lower()
        return f"err:{tool_name}:{norm}"

    if tool_name != "run_shell":
        return None

    m_html = _SOFT_HTML_ERROR_RE.search(text)
    if m_html:
        title = re.sub(r"\s+", " ", m_html.group(1)).strip().lower()[:100]
        return f"soft:html:{title}"

    if "traceback (most recent call last):" in text.lower():
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        tail = re.sub(r"\s+", " ", lines[-1])[:120].lower() if lines else "traceback"
        return f"soft:py:{tail}"

    m_http = _SOFT_HTTP_STATUS_RE.search(text)
    if m_http:
        return f"soft:http:{m_http.group(1)}"

    m_json = _SOFT_JSON_ERROR_RE.search(text)
    if m_json and ('"ok": false' in text.lower() or '"ok":false' in text.lower() or '"error"' in text.lower()):
        msg = re.sub(r"\s+", " ", m_json.group(1)).strip().lower()[:100]
        return f"soft:json:{msg}"

    return None


def _extract_primary_gui_click(raw_args: str) -> tuple[int, int] | None:
    """Return (x, y) if a gui_act call is a single click-like action."""
    try:
        parsed = json.loads(raw_args)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    actions = parsed.get("actions")
    if isinstance(actions, list) and len(actions) == 1 and isinstance(actions[0], dict):
        act = actions[0]
    elif isinstance(actions, dict):
        act = actions
    elif isinstance(parsed.get("action"), dict):
        act = parsed["action"]
    elif isinstance(parsed.get("action") or parsed.get("type"), str):
        act = parsed
    else:
        return None
    atype = str(act.get("type") or act.get("action") or "").strip().lower()
    if atype not in {
        "click",
        "left_click",
        "right_click",
        "middle_click",
        "double_click",
        "dblclick",
        "doubleclick",
        "triple_click",
        "tripleclick",
        "clear_field",
    }:
        return None
    x = act.get("x")
    y = act.get("y")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
        return int(round(x)), int(round(y))
    return None


def _is_abab_loop(sigs: list[str]) -> bool:
    """Return True when the last 4 signatures form an alternating A, B, A, B loop."""
    if len(sigs) < 4:
        return False
    a1, b1, a2, b2 = sigs[-4], sigs[-3], sigs[-2], sigs[-1]
    return bool(a1 and b1 and a1 == a2 and b1 == b2 and a1 != b1)


def _adapt_reasoning_for_model(short_name: str, reasoning: str) -> str:
    norm = (reasoning or "off").strip().lower()
    if norm in {"", "off", "false", "0", "none"}:
        return "off"
    if model_tier(short_name) == "pro":
        if norm in {"low", "medium", "xhigh"}:
            return norm
        return "medium"
    return "on"


def _reasoning_rank(short_name: str, reasoning: str) -> int:
    norm = (reasoning or "off").strip().lower()
    if norm in {"", "off", "false", "0", "none"}:
        return 0
    if model_tier(short_name) == "pro":
        return {"low": 1, "medium": 2, "xhigh": 3, "on": 2}.get(norm, 2)
    return 1


def _is_harbor_retryable_infra_error(exc: Exception) -> bool:
    # APITimeoutError is a subclass of APIConnectionError, NOT in track2 INFRA_ERRORS.
    if isinstance(exc, APITimeoutError):
        return False
    return isinstance(exc, (RateLimitError, InternalServerError, APIConnectionError))


def _serialize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for tc in tool_calls or []:
        serialized.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            }
        )
    return serialized


def _append_step_notice(msg: dict[str, Any], notice: str) -> None:
    content = msg.get("content")
    if isinstance(content, str):
        msg["content"] = f"{content}{notice}"
    elif isinstance(content, list):
        content.append({"type": "text", "text": notice.strip()})


def _build_effective_roster(
    *,
    model_roster: ModelRoster | None,
    full_model_id: str,
    primary_model: tuple[str, str] | None,
    flash_model: tuple[str, str] | None,
    escalation_model: tuple[str, str] | None,
    long_context_model: tuple[str, str] | None,
    fallbacks: list[tuple[str, str]],
) -> ModelRoster:
    if model_roster is not None and model_roster.allowed:
        return model_roster
    fids: list[str] = []
    seen: set[str] = set()

    def _add(fid: str | None) -> None:
        if not fid:
            return
        clean = fid.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            fids.append(clean)

    if primary_model is not None:
        _add(primary_model[0])
    _add(full_model_id)
    for fid, _ in fallbacks:
        _add(fid)
    if escalation_model is not None:
        _add(escalation_model[0])
    if flash_model is not None:
        _add(flash_model[0])
    if long_context_model is not None:
        _add(long_context_model[0])

    return build_model_roster(",".join(fids), fallback_model_id=full_model_id)


def _extract_finish_summary(raw_args: str) -> str:
    try:
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict):
            return str(parsed.get("summary") or "").strip()
    except Exception:
        pass
    return raw_args.strip()[:500]


def _parse_critic_verdict(text: str | None) -> tuple[bool, str]:
    """Parse Critic output -> (passed: bool, feedback: str)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True, ""
    m = _CRITIC_VERDICT_RE.search(cleaned)
    if m:
        verdict = m.group(1).upper()
        if verdict == "PASS":
            return True, cleaned
        return False, cleaned
    # Fallback: if first line contains FAIL, treat as FAIL; otherwise pass cleanly.
    first_line = cleaned.splitlines()[0].upper()
    if "FAIL" in first_line and "PASS" not in first_line:
        return False, cleaned
    return True, cleaned


def _format_critic_user_message(
    *,
    instruction: str,
    finish_summary: str,
    pinned_policy: str,
    evidence: dict[str, Any],
    action_log: list[str],
    gui_mode: str,
    gui_act_count: int,
    gui_state_changing_count: int,
    latest_gui_screenshot: str | None,
    last_gui_state_changing_screen_changed: bool | None = None,
    service_mutation_count: int | None = None,
    has_session_cookie: bool = False,
) -> Any:
    sections: list[str] = []
    if instruction.strip():
        sections.append(f"## Task Instruction\n{instruction.strip()[:6000]}")
    if pinned_policy.strip():
        sections.append(f"## Pinned Policy & Data Extracts\n{pinned_policy.strip()[:10000]}")
    if finish_summary:
        sections.append(f"## Worker finish(summary)\n{finish_summary[:2000]}")

    if gui_mode != "none":
        gui_lines = [
            f"gui_mode={gui_mode}",
            f"gui_act_calls={gui_act_count}",
            f"gui_state_changing_count={gui_state_changing_count}",
        ]
        if last_gui_state_changing_screen_changed is not None:
            gui_lines.append(
                f"last_gui_state_changing_screen_changed={last_gui_state_changing_screen_changed}"
            )
        if gui_state_changing_count == 0:
            gui_lines.append(
                "WARNING: 0 state-changing GUI actions succeeded! Verify whether the task required GUI mutations."
            )
        if last_gui_state_changing_screen_changed is False:
            gui_lines.append(
                "WARNING: The last state-changing GUI action reported screen_changed=False! "
                "Filled input fields alone do NOT prove the form was saved/submitted — unless the "
                "screenshot clearly shows an explicit saved/submitted confirmation or updated status, "
                "VERDICT MUST BE FAIL."
            )
        sections.append("## GUI State Summary\n" + "\n".join(gui_lines))

    if gui_mode == "none" and has_session_cookie:
        svc_cnt = int(service_mutation_count or 0)
        svc_lines = [
            f"has_session_cookie={has_session_cookie}",
            f"service_mutation_count={svc_cnt}",
        ]
        if svc_cnt == 0:
            svc_lines.append(
                "WARNING: 0 live HTTP/DB/email mutation commands succeeded in this authenticated "
                "web/service container! Check the Task Instruction carefully: if the task requires "
                "live approvals, rejections, submissions, form POSTs, status updates, or emails "
                "(not just writing /app/output/*), VERDICT MUST BE FAIL."
            )
        sections.append("## Live Web/Service Mutation Summary\n" + "\n".join(svc_lines))

    if action_log:
        sections.append("## Worker Action & Mutation Log (recent)\n" + "\n".join(action_log[-25:]))

    layer1_report = str(evidence.get("layer1_report") or "").strip()
    if layer1_report:
        sections.append(f"## Layer-1 Deterministic Verifier\n{layer1_report[:2000]}")

    uninspected = evidence.get("uninspected_series") or {}
    if isinstance(uninspected, dict) and uninspected:
        un_lines = []
        for pat, missing in sorted(uninspected.items()):
            sample = ", ".join(missing[:8])
            more = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
            un_lines.append(f"- {pat}: {len(missing)} uninspected ({sample}{more})")
        sections.append("## Uninspected Numbered File Series\n" + "\n".join(un_lines))

    solve_py = str(evidence.get("solve_py") or "").strip()
    if solve_py:
        sections.append(f"## /tmp/solve.py\n```python\n{solve_py[:7000]}\n```")

    facts_md = str(evidence.get("facts_md") or "").strip()
    if facts_md:
        sections.append(f"## /tmp/facts.md\n{facts_md[:3000]}")

    pre_state = str(evidence.get("pre_state") or "").strip()
    if pre_state:
        sections.append(f"## /tmp/pre_state.json\n{pre_state[:3000]}")

    out_files = evidence.get("output_files") or []
    if out_files:
        listing = ", ".join(
            f"{item.get('path')} ({item.get('size', '?')}B)"
            for item in out_files[:40]
            if isinstance(item, dict)
        )
        sections.append(f"## /app/output Files\n{listing}")

    previews = evidence.get("output_previews") or {}
    if isinstance(previews, dict) and previews:
        prev_blocks: list[str] = []
        used = 0
        for fpath, body in previews.items():
            snippet = str(body or "")
            if not snippet:
                continue
            rem = max(0, 10_000 - used)
            if rem <= 200:
                break
            chunk = snippet[:rem]
            prev_blocks.append(f"### {fpath}\n{chunk}")
            used += len(chunk)
        if prev_blocks:
            sections.append("## /app/output Previews\n" + "\n\n".join(prev_blocks))

    body_text = "\n\n".join(sections) if sections else "No output artifacts collected."
    if latest_gui_screenshot:
        return [
            {"type": "text", "text": body_text},
            {"type": "image_url", "image_url": {"url": latest_gui_screenshot}},
        ]
    return body_text


class _AgentLoop:
    """Minimal pure-Python async ReAct runner exposing `.ainvoke(state)`."""

    def __init__(self, compact_fn, llm_fn, tools_fn, max_steps: int | None) -> None:
        self._compact = compact_fn
        self._call_llm = llm_fn
        self._execute_tools = tools_fn
        self._max_steps = max_steps

    async def ainvoke(
        self,
        initial_state: AgentState,
        config: dict[str, Any] | None = None,
    ) -> AgentState:
        _ = config
        state: AgentState = dict(initial_state)  # type: ignore[assignment]
        max_iters = (self._max_steps * 4 + 10) if self._max_steps is not None else 500

        for _ in range(max_iters):
            updates = await self._compact(state)
            if updates:
                state.update(updates)  # type: ignore[typeddict-item]

            updates = await self._call_llm(state)
            if updates:
                state.update(updates)  # type: ignore[typeddict-item]

            if state.get("done") or (self._max_steps is not None and state["step"] >= self._max_steps):
                break

            last = state["messages"][-1] if state["messages"] else {}
            if last.get("role") == "assistant" and last.get("tool_calls"):
                updates = await self._execute_tools(state)
                if updates:
                    state.update(updates)  # type: ignore[typeddict-item]
                if state.get("done") or (self._max_steps is not None and state["step"] >= self._max_steps):
                    break

        return state


def build_agent_graph(
    *,
    client: AsyncOpenAI,
    executor: ToolExecutor,
    trajectory: TrajectoryLogger,
    full_model_id: str,
    short_name: str,
    reasoning: str,
    max_tokens: int | None,
    tool_choice: str,
    max_steps: int | None,
    time_budget_sec: int,
    started_at: float,
    fallback_models: list[tuple[str, str]] | None = None,
    request_timeout_sec: int = 90,
    backoff_base_sec: float = 3.0,
    rate_limiter: RateLimiter | None = None,
    soft_prompt_token_limit: int = DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
    system_prompt: str | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    pre_finish_check: Callable[[], Awaitable[tuple[bool, str]]] | None = None,
    escalation_model: tuple[str, str] | None = None,
    escalation_reasoning: str = "medium",
    escalate_after_steps: int | None = None,
    escalate_after_sec: float | None = None,
    long_context_model: tuple[str, str] | None = None,
    tool_choice_explicit: bool = False,
    gui_mode: str = "none",
    primary_model: tuple[str, str] | None = None,
    flash_model: tuple[str, str] | None = None,
    model_roster: ModelRoster | None = None,
    env_probe: EnvProbe | None = None,
    instruction: str = "",
) -> _AgentLoop:
    """Build the pure-Python async Role-Routed ReAct + Independent Critic loop for one trial."""
    fallbacks = list(fallback_models or [])
    norm_gui_mode = (gui_mode or "none").strip().lower()
    is_gui = norm_gui_mode != "none"
    is_gui_desktop = norm_gui_mode == "gui_desktop"
    is_gui_x11 = norm_gui_mode == "gui_x11"

    active_tool_schemas = (
        tool_schemas
        if tool_schemas is not None
        else get_tool_schemas(norm_gui_mode, include_ocr=is_ocr_available())
    )
    roster = _build_effective_roster(
        model_roster=model_roster,
        full_model_id=full_model_id,
        primary_model=primary_model,
        flash_model=flash_model,
        escalation_model=escalation_model,
        long_context_model=long_context_model,
        fallbacks=fallbacks,
    )
    effective_escalation_model = (
        escalation_model
        if escalation_model is not None
        else (roster.pro if model_roster is not None else None)
    )
    effective_flash_model = flash_model or roster.flash
    effective_long_context_model = long_context_model or roster.long_context or effective_flash_model

    base_model_id = primary_model[0] if primary_model is not None else full_model_id
    base_short_name = primary_model[1] if primary_model is not None else short_name
    base_reasoning = reasoning
    base_tier = model_tier(base_model_id)
    allow_any_failover = bool(fallbacks) or (model_roster is not None and len(roster.allowed) > 1 and fallback_models is None)

    # Effective instruction text for policy-complexity & Critic evidence
    effective_instruction = (instruction or "").strip()
    high_policy_complexity = (
        len(_POLICY_COMPLEXITY_RE.findall(effective_instruction)) >= 2
        or len(re.findall(r"(?m)^\s*\d+[\.\)]\s+", effective_instruction)) >= 3
    )

    warned_180 = False
    warned_90 = False
    warned_45 = False
    recent_call_sigs: list[str] = []
    recent_step_error_sigs: list[str | None] = []
    recent_unchanged_gui_pts: list[tuple[int, int]] = []
    consecutive_dup_steps = 0
    consecutive_unchanged_gui_steps = 0
    consecutive_tool_errors = 0
    finish_rejections = 0

    # Calibrated unverified_mutation state ("gui" | "service" | None)
    unverified_mutation = False
    unverified_mutation_kind: str | None = None
    post_write_nudged = False
    suspicious_code_nudged = False

    # Two-layer pre-finish Critic state
    critic_cycles = 0
    audit_patching_active = False
    audit_patching_steps = 0
    audit_vision_crops_used = 0
    critic_enabled = (
        effective_escalation_model is not None
        and model_tier(effective_escalation_model[0]) == "pro"
        and (
            bool(effective_instruction)
            or model_roster is not None
            or env_probe is not None
            or escalation_model is not None
        )
    )

    # Escalation & GUI hysteresis state
    escalated = False
    deescalate_after_progress = False
    pro_progress_steps = 0
    gui_escalation_count = 0
    gui_pinned_pro = False
    gui_interactive_progress_steps = 0
    gui_act_total_count = 0
    gui_state_changing_count = 0
    latest_gui_screenshot: str | None = None
    last_tool_was_pure_screenshot = False
    last_gui_state_changing_screen_changed: bool | None = None

    # Sticky 429 failover state (prevents 1-step v-swift <-> v-pro ping-pong)
    sticky_failover_model: tuple[str, str] | None = None
    sticky_failover_reasoning: str = "off"
    sticky_failover_max_tokens: int | None = None
    sticky_failover_until_step: int = -1
    sticky_failover_until_ts: float = 0.0

    # Dynamic step-role classification signals
    seen_policy_or_data_reads = 0
    has_entered_mutation_phase = False
    has_session_cookie = bool(env_probe and env_probe.has_session_cookie)
    service_mutation_count = 0
    written_mutation_scripts: set[str] = set()
    last_turn_tool_chars = 0
    last_turn_was_readonly_ingest = False
    last_turn_had_image = False
    last_turn_was_local_non_gui = False
    next_turn_role_hint: StepRole | None = None
    last_llm_model_id: str = full_model_id
    last_llm_was_rate_limit_fallback = False
    fallback_finish_rejections = 0
    pro_finish_verify_next_step = False
    image_error_recoveries = 0
    worker_action_log: list[str] = []
    last_inline_calc_script: str = ""

    switched_long_context = False
    tool_choice_relaxed_global = False
    view_image_counts: dict[str, int] = {}
    tmp_distinct_images: set[str] = set()
    warned_tmp_many_images = False
    vision_boost_next_step = False

    def _next_tool_choice_for(next_short: str, current_choice: str) -> str:
        if tool_choice_relaxed_global:
            return "auto"
        if model_tier(next_short) == "flash" and active_tool_schemas:
            return "required"
        if tool_choice_explicit:
            return current_choice
        return default_tool_choice_for_model(next_short, None)

    def _is_sticky_failover_active(step_idx: int) -> bool:
        if sticky_failover_model is None:
            return False
        now = time.monotonic()
        if step_idx < sticky_failover_until_step:
            return True
        if sticky_failover_until_ts > 0.0 and now < sticky_failover_until_ts:
            return True
        return False

    def _set_sticky_failover(
        fid: str,
        sn: str,
        step_idx: int,
        *,
        r_override: str,
        mt_override: int | None,
    ) -> None:
        nonlocal sticky_failover_model, sticky_failover_reasoning
        nonlocal sticky_failover_max_tokens, sticky_failover_until_step, sticky_failover_until_ts
        sticky_failover_model = (fid, sn)
        sticky_failover_reasoning = r_override
        sticky_failover_max_tokens = mt_override
        sticky_failover_until_step = step_idx + _STICKY_FAILOVER_MIN_STEPS
        sticky_failover_until_ts = (
            time.monotonic() + _STICKY_FAILOVER_COOLDOWN_SEC
            if backoff_base_sec > 0.0
            else 0.0
        )

    def _clear_sticky_failover() -> None:
        nonlocal sticky_failover_model, sticky_failover_until_step, sticky_failover_until_ts
        sticky_failover_model = None
        sticky_failover_until_step = -1
        sticky_failover_until_ts = 0.0

    def _try_escalate(
        state: AgentState,
        reason: str,
        step_idx: int,
        *,
        target_override: str | None = None,
        temporary: bool = False,
    ) -> dict[str, Any]:
        nonlocal escalated, deescalate_after_progress, pro_progress_steps
        nonlocal gui_escalation_count, gui_pinned_pro, gui_interactive_progress_steps
        nonlocal consecutive_dup_steps, consecutive_tool_errors, consecutive_unchanged_gui_steps
        if effective_escalation_model is None:
            return {}
        esc_fid, esc_short = effective_escalation_model
        active_fid = state.get("active_model_id") or full_model_id
        active_reasoning = (
            state["reasoning_override"] if state["reasoning_override"] is not None else reasoning
        )
        active_mt = (
            state["max_tokens_override"] if state.get("max_tokens_override") is not None else max_tokens
        )

        # In GUI mode with a fast base model (gui_x11: v-swift -> v-pro), cap stuck
        # escalations at v-pro(low). Never de-escalate on gui_desktop or after 2 escalations on gui_x11.
        gui_stuck_reason = reason in {
            "gui_no_screen_change",
            "gui_abab_loop",
            "duplicate_call",
            "consecutive_tool_errors",
            "repeated_error",
        }
        if is_gui and base_model_id != esc_fid and gui_stuck_reason:
            target_override = "low"
            if is_gui_desktop or gui_pinned_pro:
                temporary = False
            elif is_gui_x11:
                temporary = True

        if active_fid == esc_fid:
            if is_gui and base_model_id != esc_fid and gui_stuck_reason:
                consecutive_dup_steps = 0
                consecutive_tool_errors = 0
                consecutive_unchanged_gui_steps = 0
                recent_unchanged_gui_pts.clear()
                return {}
            if target_override is not None:
                target_reasoning = _adapt_reasoning_for_model(esc_short, target_override)
            elif _reasoning_rank(esc_short, active_reasoning) == _reasoning_rank(esc_short, "low"):
                target_reasoning = _adapt_reasoning_for_model(esc_short, "medium")
            else:
                target_reasoning = _adapt_reasoning_for_model(esc_short, escalation_reasoning)
            if _reasoning_rank(esc_short, active_reasoning) >= _reasoning_rank(esc_short, target_reasoning):
                return {}
            escalated = True
            deescalate_after_progress = temporary and (base_model_id != esc_fid) and not gui_pinned_pro
            pro_progress_steps = 0
            _clear_sticky_failover()
            consecutive_dup_steps = 0
            consecutive_tool_errors = 0
            consecutive_unchanged_gui_steps = 0
            recent_call_sigs.clear()
            recent_unchanged_gui_pts.clear()
            trajectory.record_error(
                step=step_idx,
                model=active_fid,
                error_type=f"escalate:{reason}",
                message=f"Reasoning escalated {active_reasoning} -> {target_reasoning}",
            )
            esc_out: dict[str, Any] = {"reasoning_override": target_reasoning}
            if model_tier(esc_short) == "pro" and active_mt is not None and int(active_mt) < 12288:
                esc_out["max_tokens_override"] = 12288
            return esc_out

        if escalated and reason not in {
            "gui_no_screen_change",
            "gui_abab_loop",
            "duplicate_call",
            "consecutive_tool_errors",
            "repeated_error",
        }:
            return {}
        raw_target = target_override if target_override is not None else escalation_reasoning
        target_reasoning = _adapt_reasoning_for_model(esc_short, raw_target)
        escalated = True
        _clear_sticky_failover()

        if is_gui_x11:
            gui_escalation_count += 1
            gui_interactive_progress_steps = 0
            if gui_escalation_count >= 2:
                gui_pinned_pro = True
                temporary = False
        elif is_gui_desktop:
            gui_pinned_pro = True
            temporary = False

        deescalate_after_progress = temporary and (base_model_id != esc_fid) and not gui_pinned_pro
        pro_progress_steps = 0
        consecutive_dup_steps = 0
        consecutive_tool_errors = 0
        consecutive_unchanged_gui_steps = 0
        recent_call_sigs.clear()
        recent_unchanged_gui_pts.clear()
        next_tc = _next_tool_choice_for(esc_short, state.get("active_tool_choice") or tool_choice)
        trajectory.record_error(
            step=step_idx,
            model=active_fid,
            error_type=f"escalate:{reason}",
            message=(
                f"Escalating {active_fid} -> {esc_fid} (reasoning={target_reasoning}"
                + (", pinned=True" if gui_pinned_pro else "")
                + ")"
            ),
        )
        esc_out = {
            "active_model_id": esc_fid,
            "active_short_name": esc_short,
            "reasoning_override": target_reasoning,
            "active_tool_choice": next_tc,
        }
        if model_tier(esc_short) == "pro" and active_mt is not None and int(active_mt) < 12288:
            esc_out["max_tokens_override"] = 12288
        return esc_out

    def _deescalate_to_base(state: AgentState, reason: str, step_idx: int) -> dict[str, Any]:
        nonlocal escalated, deescalate_after_progress, pro_progress_steps, gui_interactive_progress_steps
        nonlocal consecutive_dup_steps, consecutive_tool_errors, consecutive_unchanged_gui_steps
        active_fid = state.get("active_model_id") or full_model_id
        if active_fid == base_model_id or is_gui_desktop or gui_pinned_pro or audit_patching_active:
            return {}
        escalated = False
        deescalate_after_progress = False
        pro_progress_steps = 0
        gui_interactive_progress_steps = 0
        consecutive_dup_steps = 0
        consecutive_tool_errors = 0
        consecutive_unchanged_gui_steps = 0
        recent_step_error_sigs.clear()
        recent_unchanged_gui_pts.clear()
        next_tc = _next_tool_choice_for(base_short_name, state.get("active_tool_choice") or tool_choice)
        trajectory.record_error(
            step=step_idx,
            model=active_fid,
            error_type=f"deescalate:{reason}",
            message=f"Unstuck -> returning {active_fid} -> {base_model_id} (reasoning={base_reasoning})",
        )
        return {
            "active_model_id": base_model_id,
            "active_short_name": base_short_name,
            "reasoning_override": base_reasoning,
            "active_tool_choice": next_tc,
            "max_tokens_override": max_tokens,
        }

    def _next_fallback_model(
        tried_models: set[str],
        *,
        prefer_higher_context_than: int | None = None,
        allow_long_context: bool = False,
        allow_flash: bool = False,
        forbid_swift: bool = False,
    ) -> tuple[str, str] | None:
        candidates = [
            (fid, sn)
            for fid, sn in fallbacks
            if fid not in tried_models
            and (allow_flash or model_tier(fid) != "flash")
            and (not forbid_swift or model_tier(fid) != "swift")
        ]
        if prefer_higher_context_than is not None:
            pool = list(candidates)
            if (
                effective_long_context_model is not None
                and effective_long_context_model[0] not in tried_models
                and effective_long_context_model not in pool
            ):
                pool.append(effective_long_context_model)
            larger = [
                (fid, sn)
                for fid, sn in pool
                if get_context_limit(sn) > prefer_higher_context_than
            ]
            return larger[0] if larger else None
        if candidates:
            return candidates[0]
        if (
            allow_flash
            and effective_flash_model is not None
            and effective_flash_model[0] not in tried_models
        ):
            return effective_flash_model
        if (
            allow_long_context
            and effective_long_context_model is not None
            and effective_long_context_model[0] not in tried_models
        ):
            return effective_long_context_model
        return None

    def _pick_rate_limit_switch_candidate(
        *,
        current_fid: str,
        tried_models: set[str],
        est_tokens: int,
        current_role: StepRole,
        allow_failover_to_swift: bool,
        forbid_flash: bool = False,
        remaining_sec: float | None = None,
    ) -> tuple[str, str, str, int | None] | None:
        """Pick an alternate allowed tier with headroom when current tier is rate-limited/waiting."""
        if rate_limiter is not None and bool(getattr(rate_limiter, "shared_bucket", False)):
            return None
        if current_role == "critic" or not allow_any_failover:
            return None

        # NEVER switch directly from v-pro to v-flash, and never switch vision_boost,
        # GUI, escalated, audit_patching, logic_synthesis, pre_mutation_check, mutation-phase,
        # or low-remaining-budget turns to v-flash.
        allow_flash = (
            not forbid_flash
            and not has_entered_mutation_phase
            and (remaining_sec is None or remaining_sec > 150.0)
            and current_role in ("cli_routine", "bulk_ingest")
            and not is_gui
            and not escalated
            and not audit_patching_active
            and model_tier(current_fid) != "pro"
        )
        # Allow v-swift as a congestion relief valve for v-pro on all non-Critic turns.
        forbid_swift = (current_role == "critic") or (
            not allow_failover_to_swift and model_tier(current_fid) != "pro"
        )

        pool_pairs: list[tuple[str, str]] = []
        seen_ids: set[str] = {current_fid} | set(tried_models)

        def _push(pair: tuple[str, str] | None) -> None:
            if pair is None:
                return
            fid, sn = pair
            if fid in seen_ids:
                return
            t = model_tier(fid)
            if t == "flash" and not allow_flash:
                return
            if t == "swift" and forbid_swift:
                return
            seen_ids.add(fid)
            pool_pairs.append((fid, sn))

        # Prefer flash offload first on routine/bulk_ingest when available; otherwise v-swift/fallbacks.
        if allow_flash and effective_flash_model is not None and (
            model_roster is not None or flash_model is not None
        ):
            _push(effective_flash_model)
        if model_tier(current_fid) == "pro" and not forbid_swift and roster.swift is not None:
            _push(roster.swift)
        for pair in fallbacks:
            _push(pair)
        if not pool_pairs and allow_flash:
            _push(effective_flash_model)

        if not pool_pairs:
            return None

        candidate_ids = [fid for fid, _ in pool_pairs]
        if rate_limiter is not None and hasattr(rate_limiter, "pick_available_model"):
            chosen_fid = rate_limiter.pick_available_model(
                candidate_ids[0],
                candidate_ids[1:],
                est_tokens,
                max_acceptable_wait=2.0,
            )
        else:
            chosen_fid = candidate_ids[0]

        chosen_sn = next((sn for fid, sn in pool_pairs if fid == chosen_fid), model_short_name(chosen_fid))
        chosen_tier = model_tier(chosen_fid)
        if chosen_tier == "pro":
            next_r = "low"
            next_mt = max(max_tokens or 8192, 12288)
        else:
            next_r = "off"
            next_mt = max_tokens
        return chosen_fid, chosen_sn, next_r, next_mt

    def _classify_step_role(
        state: AgentState,
        messages: list[dict[str, Any]],
        est_prompt_tokens: int,
    ) -> tuple[StepRole, bool]:
        """Classify the current ReAct turn into a StepRole and whether role-based routing applies.

        Returns (role, should_apply_role_router).
        """
        if audit_patching_active:
            return "pre_mutation_check", False
        if is_gui_desktop:
            # Keep gui_desktop 100% on v-pro(low) from step 0 (zero v-swift blind clicks/hallucinations).
            return "gui_grounding", (roster.pro is not None)
        if is_gui_x11:
            return "gui_grounding", False

        # Non-GUI: determine role dynamically
        if next_turn_role_hint == "pre_mutation_check":
            return "pre_mutation_check", (roster.pro is not None and not escalated)
        if next_turn_role_hint == "logic_synthesis":
            return "logic_synthesis", (roster.pro is not None and not escalated)

        if (
            est_prompt_tokens > BULK_PROMPT_TOKEN_THRESHOLD
            and roster.flash is not None
            and not escalated
        ):
            return "bulk_ingest", True

        if (
            not escalated
            and last_turn_was_readonly_ingest
            and not last_turn_had_image
            and last_turn_tool_chars > _BULK_INGEST_TOOL_CHARS_THRESHOLD
            and roster.flash is not None
        ):
            return "bulk_ingest", True

        # Routine CLI step: use role router when multi-tier roster is present and base is not explicitly v-pro
        can_route_routine = (
            not escalated
            and base_tier != "pro"
            and (roster.flash is not None or roster.swift is not None)
        )
        return "cli_routine", can_route_routine

    async def _run_layer2_critic(
        state: AgentState,
        messages: list[dict[str, Any]],
        finish_summary: str,
        *,
        layer1_already_ran: bool,
        layer1_report: str = "",
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Run 1 compact fresh-context v-pro(low) Critic call.

        Returns (passed: bool, feedback: str, critic_log_entry: dict | None).
        """
        if roster.pro is None:
            return True, "", None

        rem_now = time_budget_sec - (time.monotonic() - started_at)
        if rem_now < _CRITIC_MIN_REMAINING_SEC:
            return True, "", None

        critic_instruction = effective_instruction
        if not critic_instruction:
            for msg in messages:
                if msg.get("role") == "user":
                    raw_c = msg.get("content")
                    if isinstance(raw_c, str) and raw_c.strip():
                        critic_instruction = raw_c.strip()
                        break

        # Collect compact container evidence in one fast exec (if real environment exists)
        env_obj = getattr(executor, "_env", None)
        if env_obj is not None and hasattr(env_obj, "exec"):
            try:
                evidence = await collect_critic_evidence(
                    env_obj,
                    probe=env_probe,
                    instruction=critic_instruction,
                    inspected_files=getattr(executor, "inspected_files", None),
                    inspected_patterns=getattr(executor, "inspected_patterns", None),
                    run_layer1=not layer1_already_ran,
                )
            except Exception as exc:
                evidence = {"layer1_ok": True, "layer1_report": f"evidence_error: {exc}"}
        else:
            evidence = {
                "solve_py": "",
                "facts_md": "",
                "pre_state": "",
                "output_files": [],
                "output_previews": {},
                "layer1_ok": True,
                "layer1_report": "",
                "uninspected_series": {},
            }

        if layer1_already_ran and layer1_report and not str(evidence.get("layer1_report") or "").strip():
            evidence["layer1_report"] = layer1_report
        if not str(evidence.get("solve_py") or "").strip() and last_inline_calc_script:
            evidence["solve_py"] = last_inline_calc_script

        # On GUI tasks, capture a fresh screenshot for visual Critic verification unless the
        # immediately preceding step already took a pure gui_screenshot; bound with asyncio.wait_for
        # because gui.py hardcodes a 30s exec timeout.
        gui_shot_for_critic = latest_gui_screenshot
        if is_gui and (not gui_shot_for_critic or not last_tool_was_pure_screenshot):
            try:
                shot_timeout = min(12.0, max(5.0, rem_now - 35.0))
                shot_res = await asyncio.wait_for(
                    executor.execute("gui_screenshot", '{"grid": false}'),
                    timeout=shot_timeout,
                )
                if not shot_res.is_error and shot_res.image_data_uri:
                    gui_shot_for_critic = shot_res.image_data_uri
            except Exception:
                pass

        pinned_policy = extract_pinned_policy_context(messages, max_chars=12_000)
        critic_user_content = _format_critic_user_message(
            instruction=critic_instruction,
            finish_summary=finish_summary,
            pinned_policy=pinned_policy,
            evidence=evidence,
            action_log=worker_action_log,
            gui_mode=norm_gui_mode,
            gui_act_count=gui_act_total_count,
            gui_state_changing_count=gui_state_changing_count,
            latest_gui_screenshot=gui_shot_for_critic,
            last_gui_state_changing_screen_changed=last_gui_state_changing_screen_changed,
            service_mutation_count=service_mutation_count,
            has_session_cookie=has_session_cookie,
        )
        critic_messages: list[dict[str, Any]] = [
            {"role": "system", "content": _CRITIC_SYSTEM_PROMPT},
            {"role": "user", "content": critic_user_content},
        ]

        critic_est_tokens = estimate_messages_tokens(critic_messages, 0) + 1500
        critic_cfg, critic_opts = select_model_for_role(
            "critic",
            roster,
            rate_limiter,
            est_tokens=critic_est_tokens,
            critic_reasoning="low",
            max_tokens=12288,
        )
        critic_model_id = critic_cfg.model_id
        critic_req_kwargs = dict(critic_opts["completion_kwargs"])
        # Critic call has NO tools (pure text VERDICT: PASS/FAIL); omit tool_choice.
        critic_req_kwargs.pop("tool_choice", None)
        critic_req_kwargs["max_tokens"] = max(int(critic_req_kwargs.get("max_tokens") or 12288), 8192)

        critic_response = None
        for attempt in range(2):
            rem_c = time_budget_sec - (time.monotonic() - started_at)
            if rem_c < 20.0:
                return True, "", None
            acquired_critic = False
            if rate_limiter is not None:
                try:
                    waited_s = await rate_limiter.acquire(
                        critic_model_id,
                        critic_est_tokens,
                        deadline=started_at + time_budget_sec - 10.0,
                        remaining_budget_sec=max(0.0, rem_c - 10.0),
                    )
                    acquired_critic = True
                    if waited_s >= 1.0:
                        trajectory.record_wait(
                            step=state["step"],
                            model=critic_model_id,
                            reason="critic_rate_limit_pace",
                            wait_sec=waited_s,
                        )
                except RateLimitWaitExceeded:
                    # Critic NEVER fails over to v-swift; fail-open if time budget cannot fit v-pro.
                    return True, "", None

            try:
                call_timeout = min(float(request_timeout_sec), 70.0, max(15.0, rem_c - 10.0))
                critic_response = await client.chat.completions.create(
                    model=critic_model_id,
                    messages=critic_messages,  # type: ignore[arg-type]
                    timeout=call_timeout,
                    **critic_req_kwargs,
                )
                if not getattr(critic_response, "choices", None):
                    raise _make_empty_choices_error(client, "Critic returned empty choices.")
                if rate_limiter is not None:
                    u = getattr(critic_response, "usage", None)
                    used = int(getattr(u, "total_tokens", 0) or 0)
                    await rate_limiter.record_usage(
                        critic_model_id,
                        used,
                        reserved_tokens=critic_est_tokens,
                    )
                    await rate_limiter.on_success(critic_model_id)
                break
            except APIError as exc:
                status_code, _, _, _ = _extract_error_info(exc)
                is_429 = isinstance(exc, RateLimitError) or status_code == 429
                if rate_limiter is not None and acquired_critic:
                    if is_429:
                        await rate_limiter.on_rate_limit(
                            critic_model_id,
                            retry_after=_retry_after_seconds(exc),
                            reserved_tokens=critic_est_tokens,
                        )
                    else:
                        await rate_limiter.release(
                            critic_model_id,
                            reserved_tokens=critic_est_tokens,
                        )
                # Critic NEVER fails over to v-swift; retry v-pro once on 429 or transient 5xx/connection error if budget allows, else fail-open.
                is_transient_critic = (
                    (
                        isinstance(exc, (InternalServerError, APIConnectionError))
                        or (status_code is not None and status_code >= 500)
                    )
                    and not isinstance(exc, APITimeoutError)
                )
                if (is_429 or is_transient_critic) and attempt == 0:
                    rem_after = time_budget_sec - (time.monotonic() - started_at)
                    if is_429:
                        wait_s = _compute_rate_limit_wait(exc, 0, backoff_base_sec, rem_after)
                    else:
                        wait_s = min(3.0, max(0.0, rem_after - 20.0)) if backoff_base_sec > 0.0 else 0.0
                    if rem_after > wait_s + 20.0:
                        if wait_s > 0:
                            await asyncio.sleep(wait_s)
                        continue
                return True, "", None
            except Exception:
                if rate_limiter is not None and acquired_critic:
                    await rate_limiter.release(critic_model_id, reserved_tokens=critic_est_tokens)
                return True, "", None

        if critic_response is None:
            return True, "", None

        c_choice = critic_response.choices[0]
        c_msg = c_choice.message
        c_content = c_msg.content or ""
        c_reasoning = getattr(c_msg, "reasoning_content", None)
        c_finish_reason = c_choice.finish_reason
        c_usage = getattr(critic_response, "usage", None)
        c_pt = int(getattr(c_usage, "prompt_tokens", 0) or 0)
        c_ct = int(getattr(c_usage, "completion_tokens", 0) or 0)
        c_tt = int(getattr(c_usage, "total_tokens", c_pt + c_ct) or 0)

        critic_log = {
            "step": state["step"],
            "model": critic_model_id,
            "response_id": getattr(critic_response, "id", None),
            "finish_reason": c_finish_reason,
            "usage": {
                "prompt_tokens": c_pt,
                "completion_tokens": c_ct,
                "total_tokens": c_tt,
            },
            "content": f"[CRITIC] {c_content}".strip(),
            "reasoning_content": c_reasoning,
        }

        passed, feedback = _parse_critic_verdict(c_content)
        return passed, feedback, critic_log

    async def compact_context(state: AgentState) -> dict[str, Any]:
        nonlocal switched_long_context
        orig_msgs = state["messages"]
        active_short = state.get("active_short_name") or short_name
        active_reasoning = (
            state["reasoning_override"] if state["reasoning_override"] is not None else reasoning
        )
        active_max_tokens = (
            state["max_tokens_override"] if state.get("max_tokens_override") is not None else max_tokens
        )
        reserve = int(active_max_tokens) if active_max_tokens else (
            8192 if active_reasoning not in {"", "off", "false", "0", "none"} else 4096
        )

        est_before = max(
            state["last_prompt_tokens"],
            estimate_messages_tokens(orig_msgs, state["last_prompt_tokens"]),
        )
        # Keep the 28K soft compaction cap on mixed v-swift/v-pro tasks so 35K-48.5K prompts
        # never hit v-pro's 52K TPM bucket; only widen to 90K when locked on v-flash.
        context_limit = get_context_limit(active_short)
        if is_gui:
            eff_soft_limit = min(soft_prompt_token_limit, GUI_SOFT_PROMPT_TOKEN_LIMIT)
        elif switched_long_context or base_tier == "flash":
            eff_soft_limit = max(soft_prompt_token_limit, 90_000)
        else:
            eff_soft_limit = soft_prompt_token_limit

        new_messages, did_compact = compact_messages(
            orig_msgs,
            context_limit=context_limit,
            last_prompt_tokens=state["last_prompt_tokens"],
            force=False,
            reserve_output_tokens=reserve,
            soft_token_limit=eff_soft_limit,
            gui_mode=is_gui,
        )
        updates: dict[str, Any] = {}
        if did_compact:
            updates["messages"] = new_messages

        if effective_long_context_model is not None and not switched_long_context:
            lc_fid, lc_short = effective_long_context_model
            active_fid = state.get("active_model_id") or full_model_id
            active_ctx_limit = get_context_limit(active_short)
            if lc_fid != active_fid and get_context_limit(lc_short) > active_ctx_limit:
                if did_compact and state["last_prompt_tokens"] > 0:
                    orig_chars = _estimate_chars(orig_msgs)
                    observed_cpt = (
                        max(1.0, min(4.0, orig_chars / float(state["last_prompt_tokens"])))
                        if orig_chars > 0
                        else 2.5
                    )
                    est_after = int(_estimate_chars(new_messages) / observed_cpt)
                elif not did_compact:
                    est_after = est_before
                else:
                    est_after = estimate_messages_tokens(new_messages, 0)

                if est_after > int(active_ctx_limit * 0.80):
                    switched_long_context = True
                    next_tc = _next_tool_choice_for(
                        lc_short,
                        state.get("active_tool_choice") or tool_choice,
                    )
                    trajectory.record_error(
                        step=state["step"],
                        model=active_fid,
                        error_type="switch:long_context",
                        message=(
                            f"Prompt tokens ~{est_after} > 80% of {active_ctx_limit} "
                            f"after compaction -> switching to {lc_fid}"
                        ),
                    )
                    updates["active_model_id"] = lc_fid
                    updates["active_short_name"] = lc_short
                    updates["reasoning_override"] = _adapt_reasoning_for_model(
                        lc_short, active_reasoning
                    )
                    updates["active_tool_choice"] = next_tc

        return updates

    async def call_llm(state: AgentState) -> dict[str, Any]:
        nonlocal tool_choice_relaxed_global, vision_boost_next_step
        nonlocal escalated, deescalate_after_progress, pro_progress_steps
        nonlocal gui_pinned_pro, next_turn_role_hint, last_llm_model_id
        nonlocal last_llm_was_rate_limit_fallback, pro_finish_verify_next_step
        nonlocal image_error_recoveries, last_turn_was_readonly_ingest, last_turn_tool_chars
        remaining = time_budget_sec - (time.monotonic() - started_at)
        if remaining <= 5:
            trajectory.set_stop_reason("time_budget")
            return {"done": True, "stop_reason": "time_budget"}

        if max_steps is not None and state["step"] >= max_steps:
            trajectory.set_stop_reason("max_steps")
            return {"done": True, "stop_reason": "max_steps"}

        messages = list(state["messages"])
        if system_prompt is not None and (not messages or messages[0].get("role") != "system"):
            messages.insert(0, {"role": "system", "content": system_prompt})
        tool_image_fallback = state["tool_image_fallback"]
        active_model_id = state.get("active_model_id") or full_model_id
        active_short_name = state.get("active_short_name") or short_name
        active_reasoning = (
            state["reasoning_override"] if state["reasoning_override"] is not None else reasoning
        )
        active_tool_choice = state.get("active_tool_choice") or tool_choice
        active_max_tokens = (
            state["max_tokens_override"] if state.get("max_tokens_override") is not None else max_tokens
        )

        # Budget-based escalation (escalate_after_steps / escalate_after_sec)
        if effective_escalation_model is not None and active_model_id != effective_escalation_model[0]:
            elapsed = time.monotonic() - started_at
            budget_reason: str | None = None
            if escalate_after_steps is not None and state["step"] >= escalate_after_steps:
                budget_reason = "step_budget"
            elif escalate_after_sec is not None and elapsed >= escalate_after_sec:
                budget_reason = "time_budget"
            if budget_reason is not None:
                esc = _try_escalate(state, budget_reason, state["step"], target_override="low")
                if esc:
                    active_model_id = esc.get("active_model_id", active_model_id)
                    active_short_name = esc.get("active_short_name", active_short_name)
                    active_reasoning = esc.get("reasoning_override", active_reasoning)
                    active_tool_choice = esc.get("active_tool_choice", active_tool_choice)
                    if "max_tokens_override" in esc:
                        active_max_tokens = esc["max_tokens_override"]

        persisted_model_id = active_model_id
        persisted_short_name = active_short_name
        persisted_reasoning = active_reasoning
        persisted_max_tokens = active_max_tokens
        persisted_tool_choice = active_tool_choice
        transient_step_override = False

        est_prompt_tokens = max(
            state["last_prompt_tokens"],
            estimate_messages_tokens(messages, state["last_prompt_tokens"]),
        )
        current_role, apply_role_router = _classify_step_role(state, messages, est_prompt_tokens)
        role_allow_failover_to_swift = current_role != "critic"
        is_vision_boost_turn = False
        # Clear single-turn role hint once consumed
        next_turn_role_hint = None

        # Priority 1: Active audit patching defaults to v-pro(low) with v-swift relief on congestion
        if audit_patching_active and effective_escalation_model is not None:
            esc_fid, esc_short = effective_escalation_model
            active_model_id = esc_fid
            active_short_name = esc_short
            active_reasoning = _adapt_reasoning_for_model(esc_short, "low")
            active_max_tokens = max(int(active_max_tokens) if active_max_tokens else 12288, 12288)
            active_tool_choice = _next_tool_choice_for(esc_short, active_tool_choice)
            role_allow_failover_to_swift = True
            persisted_model_id = active_model_id
            persisted_short_name = active_short_name
            persisted_reasoning = active_reasoning
            persisted_max_tokens = active_max_tokens
            persisted_tool_choice = active_tool_choice

        # Priority 2: gui_desktop prefers v-pro(low), relieving to v-swift(off) when v-pro is congested (>10s)
        elif is_gui_desktop and current_role == "gui_grounding" and roster.pro is not None:
            role_cfg, role_opts = select_model_for_role(
                "gui_grounding",
                roster,
                rate_limiter,
                est_tokens=est_prompt_tokens + 1500,
                prompt_tokens=est_prompt_tokens,
                tool_choice_override=(active_tool_choice if tool_choice_explicit else None),
                max_tokens=active_max_tokens,
            )
            active_model_id = role_cfg.model_id
            active_short_name = role_cfg.short_name
            role_allow_failover_to_swift = role_cfg.allow_failover_to_swift
            if model_tier(role_cfg.model_id) == "pro":
                # Keep higher reasoning if already escalated, otherwise low
                if _reasoning_rank(active_short_name, active_reasoning) < _reasoning_rank(active_short_name, "low"):
                    active_reasoning = role_opts["reasoning"]
                active_max_tokens = max(
                    int(active_max_tokens) if active_max_tokens else 12288,
                    int(role_opts["max_tokens"]),
                    12288,
                )
                active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
                persisted_model_id = active_model_id
                persisted_short_name = active_short_name
                persisted_reasoning = active_reasoning
                persisted_max_tokens = active_max_tokens
                persisted_tool_choice = active_tool_choice
            else:
                active_reasoning = role_opts["reasoning"]
                active_max_tokens = int(role_opts["max_tokens"])
                active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
                transient_step_override = True

        # Priority 3: 1-step vision boost for single non-/tmp/ view_image on v-swift
        elif vision_boost_next_step:
            vision_boost_next_step = False
            is_vision_boost_turn = True
            role_allow_failover_to_swift = True
            if effective_escalation_model is not None and active_model_id != effective_escalation_model[0]:
                esc_fid, esc_short = effective_escalation_model
                trajectory.record_error(
                    step=state["step"],
                    model=active_model_id,
                    error_type="vision_boost",
                    message=f"1-step vision boost {active_model_id} -> {esc_fid} (reasoning=low, max_tokens=12288)",
                )
                active_model_id = esc_fid
                active_short_name = esc_short
                active_reasoning = _adapt_reasoning_for_model(esc_short, "low")
                active_max_tokens = 12288
                active_tool_choice = _next_tool_choice_for(esc_short, active_tool_choice)
                transient_step_override = True

        # Priority 4: Sticky 429 failover (holds switched tier >=3 steps & cooldown to prevent ping-pong)
        elif _is_sticky_failover_active(state["step"]) and not escalated:
            assert sticky_failover_model is not None
            active_model_id, active_short_name = sticky_failover_model
            active_reasoning = sticky_failover_reasoning
            active_max_tokens = sticky_failover_max_tokens
            active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
            persisted_model_id = active_model_id
            persisted_short_name = active_short_name
            persisted_reasoning = active_reasoning
            persisted_max_tokens = active_max_tokens
            persisted_tool_choice = active_tool_choice

        # Priority 5: Dynamic Role-Routed ReAct selection via select_model_for_role
        elif apply_role_router and not switched_long_context:
            _clear_sticky_failover()
            role_est_tokens = est_prompt_tokens + (1500 if current_role in ("logic_synthesis", "pre_mutation_check") else 600)
            block_flash_now = (
                has_entered_mutation_phase
                and current_role in ("cli_routine", "bulk_ingest")
                and roster.swift is not None
                and est_prompt_tokens <= BULK_PROMPT_TOKEN_THRESHOLD
            )
            role_roster = (
                ModelRoster(
                    allowed=tuple(f for f in roster.allowed if model_tier(f) != "flash"),
                    by_short={k: v for k, v in roster.by_short.items() if model_tier(v) != "flash"},
                    by_tier={k: v for k, v in roster.by_tier.items() if k != "flash"},
                    flash=None,
                    swift=roster.swift,
                    pro=roster.pro,
                    primary=roster.swift,
                    escalation=roster.escalation,
                    long_context=None,
                )
                if block_flash_now
                else roster
            )
            role_cfg, role_opts = select_model_for_role(
                current_role,
                role_roster,
                rate_limiter,
                est_tokens=role_est_tokens,
                prompt_tokens=est_prompt_tokens,
                tool_choice_override=(active_tool_choice if tool_choice_explicit else None),
                max_tokens=active_max_tokens,
            )
            role_allow_failover_to_swift = role_cfg.allow_failover_to_swift
            if role_cfg.model_id != active_model_id or role_opts["reasoning"] != active_reasoning:
                # Per-turn role routing (e.g. bulk_ingest -> v-flash, logic_synthesis -> v-pro(low))
                # should not permanently overwrite base model unless escalated.
                transient_step_override = True
                active_model_id = role_cfg.model_id
                active_short_name = role_cfg.short_name
                active_reasoning = role_opts["reasoning"]
                active_max_tokens = int(role_opts["max_tokens"])
                active_tool_choice = _next_tool_choice_for(
                    active_short_name,
                    str(role_opts["tool_choice"]),
                )

        # Clear expired sticky failover cleanly so we return to base tier after cooldown
        if sticky_failover_model is not None and not _is_sticky_failover_active(state["step"]):
            _clear_sticky_failover()
            if not escalated and not audit_patching_active and not is_gui_desktop and not transient_step_override:
                active_model_id = base_model_id
                active_short_name = base_short_name
                active_reasoning = base_reasoning
                active_max_tokens = max_tokens
                active_tool_choice = _next_tool_choice_for(base_short_name, tool_choice)
                persisted_model_id = active_model_id
                persisted_short_name = active_short_name
                persisted_reasoning = active_reasoning
                persisted_max_tokens = active_max_tokens
                persisted_tool_choice = active_tool_choice

        # Always enforce tool_choice="required" whenever calling v-flash with tools (AGENTS.md)
        if model_tier(active_model_id) == "flash" and active_tool_schemas and not tool_choice_relaxed_global:
            active_tool_choice = "required"

        drop_extra_body = False
        tool_choice_relaxed = tool_choice_relaxed_global

        tried_models: set[str] = {active_model_id}
        rate_limit_attempts = 0
        transient_attempts = 0
        compacted_once = False
        multimodal_fallback_once = False
        last_exc: Exception | None = None
        response = None
        verify_pro_finish_now = pro_finish_verify_next_step
        pro_finish_verify_next_step = False
        switched_from_pro_rate_limit = False

        is_shared_mode = bool(getattr(rate_limiter, "shared_bucket", False))
        max_recovery_actions = _SHARED_MAX_RECOVERY_ACTIONS if is_shared_mode else _MAX_RECOVERY_ACTIONS
        max_rate_limit_retries = _SHARED_MAX_RATE_LIMIT_RETRIES if is_shared_mode else _MAX_RATE_LIMIT_RETRIES
        max_transient_retries = (
            _SHARED_MAX_TRANSIENT_RETRIES_PER_MODEL if is_shared_mode else _MAX_TRANSIENT_RETRIES_PER_MODEL
        )
        transient_cycles = 0

        for _ in range(max_recovery_actions):
            remaining = time_budget_sec - (time.monotonic() - started_at)
            if remaining <= 5:
                trajectory.set_stop_reason("time_budget")
                return {
                    "messages": messages,
                    "tool_image_fallback": tool_image_fallback,
                    "active_model_id": active_model_id,
                    "active_short_name": active_short_name,
                    "active_tool_choice": active_tool_choice,
                    "reasoning_override": active_reasoning,
                    "max_tokens_override": active_max_tokens,
                    "done": True,
                    "stop_reason": "time_budget",
                }

            est_tokens = 0
            acquired_slot = False
            if rate_limiter is not None:
                reasoning_enabled = active_reasoning not in {"", "off", "false", "0", "none"}
                eff_out_cap = (
                    max(int(active_max_tokens) if active_max_tokens else 8192, 8192)
                    if reasoning_enabled
                    else (int(active_max_tokens) if active_max_tokens else 4096)
                )
                output_allowance = min(eff_out_cap, 1200 if reasoning_enabled else 600)
                schema_overhead = (
                    800 if (active_tool_schemas and state["last_prompt_tokens"] == 0) else 0
                )
                est_tokens = (
                    estimate_messages_tokens(messages, state["last_prompt_tokens"])
                    + schema_overhead
                    + output_allowance
                )
                deadline_ts = started_at + time_budget_sec - 10.0
                rem_budget = max(0.0, remaining - 10.0)
                # Bound acquire wait on ALL non-Critic turns when an allowed alternate tier is
                # significantly freer (12s for routine/GUI, 18s for vision_boost/escalated/audit/pro roles).
                acquire_max_wait: float | None = None
                is_shared_rl = bool(getattr(rate_limiter, "shared_bucket", False))
                if current_role != "critic" and not is_shared_rl:
                    is_routine_switch = (
                        current_role in ("cli_routine", "bulk_ingest")
                        and not is_gui
                        and not is_vision_boost_turn
                        and not escalated
                        and not audit_patching_active
                    )
                    wait_cap = (
                        25.0
                        if (verify_pro_finish_now and model_tier(active_model_id) == "pro")
                        else (12.0 if (is_gui or is_routine_switch) else 18.0)
                    )
                    alt_preview = _pick_rate_limit_switch_candidate(
                        current_fid=active_model_id,
                        tried_models=tried_models,
                        est_tokens=est_tokens,
                        current_role=current_role,
                        allow_failover_to_swift=role_allow_failover_to_swift,
                        forbid_flash=is_vision_boost_turn,
                        remaining_sec=remaining,
                    )
                    if alt_preview is not None:
                        alt_fid = alt_preview[0]
                        if hasattr(rate_limiter, "wait_needed"):
                            cur_w = float(rate_limiter.wait_needed(active_model_id, est_tokens))
                            alt_w = float(rate_limiter.wait_needed(alt_fid, est_tokens))
                            if cur_w > wait_cap and alt_w + 2.0 < cur_w:
                                acquire_max_wait = wait_cap
                try:
                    waited_s = await rate_limiter.acquire(
                        active_model_id,
                        est_tokens,
                        max_wait_sec=acquire_max_wait,
                        deadline=deadline_ts,
                        remaining_budget_sec=rem_budget,
                    )
                    acquired_slot = True
                except RateLimitWaitExceeded as wait_exc:
                    switched = (
                        None
                        if is_shared_rl
                        else _pick_rate_limit_switch_candidate(
                            current_fid=active_model_id,
                            tried_models=tried_models,
                            est_tokens=est_tokens,
                            current_role=current_role,
                            allow_failover_to_swift=role_allow_failover_to_swift,
                            forbid_flash=is_vision_boost_turn,
                            remaining_sec=remaining,
                        )
                    )
                    if switched is not None:
                        next_fid, next_short, next_r, next_mt = switched
                        prev_fid = active_model_id
                        if model_tier(prev_fid) == "pro" and model_tier(next_fid) != "pro":
                            switched_from_pro_rate_limit = True
                        active_model_id = next_fid
                        active_short_name = next_short
                        active_reasoning = next_r
                        active_max_tokens = next_mt
                        active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
                        drop_extra_body = False
                        tried_models.add(active_model_id)
                        transient_step_override = True
                        is_routine_switch = (
                            current_role in ("cli_routine", "bulk_ingest")
                            and not is_gui
                            and not is_vision_boost_turn
                            and not escalated
                            and not audit_patching_active
                        )
                        if is_routine_switch:
                            _set_sticky_failover(
                                active_model_id,
                                active_short_name,
                                state["step"],
                                r_override=active_reasoning,
                                mt_override=active_max_tokens,
                            )
                        trajectory.record_error(
                            step=state["step"],
                            model=prev_fid,
                            error_type="rate_limit_wait_switch",
                            message=(
                                f"{wait_exc} -> switched to {active_model_id} "
                                f"(reasoning={active_reasoning})"
                            ),
                        )
                        continue
                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type="rate_limit_wait_exceeded",
                        message=str(wait_exc),
                    )
                    trajectory.set_stop_reason("time_budget")
                    return {
                        "messages": messages,
                        "tool_image_fallback": tool_image_fallback,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
                        "active_tool_choice": active_tool_choice,
                        "reasoning_override": active_reasoning,
                        "max_tokens_override": active_max_tokens,
                        "done": True,
                        "stop_reason": "time_budget",
                    }

                if waited_s >= 1.0:
                    trajectory.record_wait(
                        step=state["step"],
                        model=active_model_id,
                        reason="rate_limit_pace",
                        wait_sec=waited_s,
                    )
                remaining = time_budget_sec - (time.monotonic() - started_at)
                if remaining <= 5:
                    await rate_limiter.release(active_model_id, reserved_tokens=est_tokens)
                    trajectory.set_stop_reason("time_budget")
                    return {
                        "messages": messages,
                        "tool_image_fallback": tool_image_fallback,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
                        "active_tool_choice": active_tool_choice,
                        "reasoning_override": active_reasoning,
                        "max_tokens_override": active_max_tokens,
                        "done": True,
                        "stop_reason": "time_budget",
                    }

            reasoning_enabled_now = active_reasoning not in {"", "off", "false", "0", "none"}
            is_fast_tier = model_tier(active_model_id) in {"swift", "flash"} and not reasoning_enabled_now
            if remaining <= 180.0:
                tier_cap = 45.0 if is_fast_tier else 60.0
            elif remaining <= 240.0:
                tier_cap = 60.0 if is_fast_tier else 75.0
            else:
                tier_cap = 80.0 if is_fast_tier else float(request_timeout_sec)
            base_call_timeout = min(float(request_timeout_sec), tier_cap)
            call_timeout = min(base_call_timeout, max(10.0, remaining - 5.0))
            if model_tier(active_model_id) == "flash" and active_tool_schemas and not tool_choice_relaxed:
                active_tool_choice = "required"
            req_kwargs = build_completion_kwargs(
                short_name=active_short_name,
                reasoning=active_reasoning,
                max_tokens=active_max_tokens,
                tool_choice=active_tool_choice,
            )
            if drop_extra_body:
                req_kwargs.pop("extra_body", None)

            try:
                response = await client.chat.completions.create(
                    model=active_model_id,
                    messages=messages,  # type: ignore[arg-type]
                    tools=active_tool_schemas,  # type: ignore[arg-type]
                    timeout=call_timeout,
                    **req_kwargs,
                )
                if not getattr(response, "choices", None):
                    raise _make_empty_choices_error(client, "Gateway returned response with empty choices.")
                last_llm_model_id = active_model_id
                last_llm_was_rate_limit_fallback = switched_from_pro_rate_limit
                if rate_limiter is not None:
                    u = getattr(response, "usage", None)
                    used = int(getattr(u, "total_tokens", 0) or 0)
                    await rate_limiter.record_usage(
                        active_model_id,
                        used,
                        reserved_tokens=est_tokens,
                    )
                    await rate_limiter.on_success(active_model_id)
                break
            except APIError as exc:
                last_exc = exc
                status_code, error_code, error_message, err_resp_id = _extract_error_info(exc)
                error_type = type(exc).__name__
                msg_l = error_message.lower()
                is_rate_limit = isinstance(exc, RateLimitError) or status_code == 429

                # Release reservation on non-429 errors (429 zeroes reservation inside on_rate_limit)
                if rate_limiter is not None and acquired_slot and not is_rate_limit:
                    await rate_limiter.release(active_model_id, reserved_tokens=est_tokens)

                # 1. Authentication / virtual key failure: stop cleanly, do not retry.
                # (Transient upstream LiteLLM 401s or mid-trial 401s fall through to #6b transient retry/failover.)
                if _is_auth_or_key_error(status_code, error_code, error_message, step=state["step"]):
                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type=error_type,
                        message=error_message,
                        status_code=status_code,
                        error_code=error_code,
                        response_id=err_resp_id,
                    )
                    trajectory.set_stop_reason("auth_error")
                    return {
                        "messages": messages,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
                        "done": True,
                        "stop_reason": "auth_error",
                    }

                # 2. Context overflow (400 bad_request or context error on 400/500 — NEVER on HTTP 429).
                if not is_rate_limit and _is_context_error(status_code, error_code, error_message):
                    context_limit = get_context_limit(active_short_name)
                    if not compacted_once:
                        compacted, did_compact = compact_messages(
                            messages,
                            context_limit=context_limit,
                            last_prompt_tokens=context_limit,
                            force=True,
                            soft_token_limit=soft_prompt_token_limit,
                        )
                        compacted_once = True
                        if did_compact:
                            messages = compacted
                            trajectory.record_error(
                                step=state["step"],
                                model=active_model_id,
                                error_type=f"{error_type}:compacted",
                                message=error_message,
                                status_code=status_code,
                                error_code=error_code,
                                response_id=err_resp_id,
                            )
                            continue
                    larger = _next_fallback_model(
                        tried_models,
                        prefer_higher_context_than=context_limit,
                    )
                    if larger is not None:
                        next_fid, next_short = larger
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:fallback_context",
                            message=f"{error_message} -> switching to {next_fid}",
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        active_model_id, active_short_name = next_fid, next_short
                        active_reasoning = _adapt_reasoning_for_model(active_short_name, active_reasoning)
                        active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
                        tried_models.add(active_model_id)
                        transient_attempts = 0
                        continue
                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type=error_type,
                        message=error_message,
                        status_code=status_code,
                        error_code=error_code,
                        response_id=err_resp_id,
                    )
                    trajectory.set_stop_reason("bad_request")
                    return {
                        "messages": messages,
                        "tool_image_fallback": tool_image_fallback,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
                        "done": True,
                        "stop_reason": "bad_request",
                    }

                # 2b. Gateway image-processing failure (e.g. Qwen3VLProcessor HTTP 500 on sliver image).
                # Strip the offending image while preserving role/tool_call structure and retry through rate_limiter.
                if (
                    not is_rate_limit
                    and _is_image_processing_error(status_code, error_message)
                    and image_error_recoveries < MAX_IMAGE_ERROR_RECOVERIES_PER_TASK
                ):
                    cleaned_msgs, removed_cnt = _strip_images_for_recovery(messages)
                    if removed_cnt > 0:
                        image_error_recoveries += 1
                        messages = cleaned_msgs
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:image_error_recovered",
                            message=(
                                f"Removed {removed_cnt} image(s) "
                                f"(recovery {image_error_recoveries}/{MAX_IMAGE_ERROR_RECOVERIES_PER_TASK}): "
                                f"{error_message}"
                            ),
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        continue

                # 3. Multimodal tool content rejected (400 or 500 — NEVER on HTTP 429).
                if not is_rate_limit and not multimodal_fallback_once and _is_multimodal_tool_error(error_message):
                    converted, did_convert = convert_multimodal_tool_messages(messages)
                    multimodal_fallback_once = True
                    if did_convert:
                        messages = converted
                        tool_image_fallback = True
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:multimodal_fallback",
                            message=error_message,
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        continue

                # 4. Invalid / unsupported parameter (400 invalid_request or HTTP 500 per PDF §3.7 — NEVER on HTTP 429).
                if not is_rate_limit and _is_param_error(status_code, error_code, error_message):
                    relaxed = False
                    if active_tool_choice == "required" and (
                        "tool_choice" in msg_l or not tool_choice_relaxed
                    ):
                        active_tool_choice = "auto"
                        tool_choice_relaxed = True
                        tool_choice_relaxed_global = True
                        relaxed = True
                    if (
                        "chat_template_kwargs" in msg_l
                        or "enable_thinking" in msg_l
                        or "extra_body" in msg_l
                    ) and not drop_extra_body:
                        drop_extra_body = True
                        active_reasoning = "off"
                        relaxed = True
                    elif active_reasoning not in {"", "off", "false", "0", "none"}:
                        active_reasoning = "off"
                        relaxed = True
                    if "max_tokens" in msg_l and (active_max_tokens is None or active_max_tokens > 4096):
                        active_max_tokens = 4096
                        relaxed = True
                    if relaxed:
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:param_relaxed",
                            message=error_message,
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        continue
                    alt = _next_fallback_model(tried_models)
                    if alt is not None:
                        next_fid, next_short = alt
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:fallback_param",
                            message=f"{error_message} -> switching to {next_fid}",
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        active_model_id, active_short_name = next_fid, next_short
                        active_reasoning = _adapt_reasoning_for_model(active_short_name, active_reasoning)
                        active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
                        drop_extra_body = False
                        tried_models.add(active_model_id)
                        transient_attempts = 0
                        continue
                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type=error_type,
                        message=error_message,
                        status_code=status_code,
                        error_code=error_code,
                        response_id=err_resp_id,
                    )
                    trajectory.set_stop_reason("bad_request")
                    return {
                        "messages": messages,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
                        "active_tool_choice": active_tool_choice,
                        "reasoning_override": active_reasoning,
                        "max_tokens_override": active_max_tokens,
                        "done": True,
                        "stop_reason": "bad_request",
                    }

                # 5. Model unavailable / disallowed (403 IDG-00000403, 400 Proxy model, 404).
                if _is_model_unavailable_error(status_code, error_code, error_message):
                    alt = _next_fallback_model(tried_models, allow_long_context=True)
                    if alt is not None:
                        next_fid, next_short = alt
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:fallback_model",
                            message=f"{error_message} -> switching to {next_fid}",
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        active_model_id, active_short_name = next_fid, next_short
                        active_reasoning = _adapt_reasoning_for_model(active_short_name, active_reasoning)
                        active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
                        drop_extra_body = False
                        tried_models.add(active_model_id)
                        transient_attempts = 0
                        continue
                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type=error_type,
                        message=error_message,
                        status_code=status_code,
                        error_code=error_code,
                        response_id=err_resp_id,
                    )
                    trajectory.set_stop_reason("model_unavailable")
                    return {
                        "messages": messages,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
                        "done": True,
                        "stop_reason": "model_unavailable",
                    }

                # 6a. Rate Limit (429): per-model isolated cooldown, NO context compaction on 429,
                # sticky failover (>=3 steps & 45s) when permitted by role policy (NEVER v-pro -> v-swift
                # during critic/pre_finish_audit/pre_mutation_check).
                if is_rate_limit:
                    if rate_limiter is not None:
                        await rate_limiter.on_rate_limit(
                            active_model_id,
                            retry_after=_retry_after_seconds(exc),
                            reserved_tokens=est_tokens,
                        )

                    if _is_daily_quota_error(error_code, error_message):
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=error_type,
                            message=error_message,
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        trajectory.set_stop_reason("quota_exceeded")
                        return {
                            "messages": messages,
                            "active_model_id": active_model_id,
                            "active_short_name": active_short_name,
                            "done": True,
                            "stop_reason": "quota_exceeded",
                        }

                    remaining = time_budget_sec - (time.monotonic() - started_at)
                    if rate_limit_attempts < max_rate_limit_retries and remaining > 20:
                        rate_limit_attempts += 1
                        if rate_limit_attempts >= 2:
                            switched = _pick_rate_limit_switch_candidate(
                                current_fid=active_model_id,
                                tried_models=tried_models,
                                est_tokens=max(1, est_tokens or 4_000),
                                current_role=current_role,
                                allow_failover_to_swift=role_allow_failover_to_swift,
                                remaining_sec=remaining,
                            )
                            if switched is not None:
                                next_fid, next_short, next_r, next_mt = switched
                                prev_model_id = active_model_id
                                active_model_id, active_short_name = next_fid, next_short
                                active_reasoning = next_r
                                active_max_tokens = next_mt
                                active_tool_choice = _next_tool_choice_for(
                                    active_short_name, active_tool_choice
                                )
                                drop_extra_body = False
                                transient_step_override = False
                                tried_models.add(active_model_id)
                                _set_sticky_failover(
                                    active_model_id,
                                    active_short_name,
                                    state["step"],
                                    r_override=active_reasoning,
                                    mt_override=active_max_tokens,
                                )
                                failover_wait = (
                                    min(1.5, max(0.0, remaining - 15.0))
                                    if backoff_base_sec > 0.0
                                    else 0.0
                                )
                                trajectory.record_error(
                                    step=state["step"],
                                    model=prev_model_id,
                                    error_type="rate_limit_failover",
                                    message=(
                                        f"{error_message} -> sticky failover {prev_model_id} -> "
                                        f"{active_model_id} (reasoning={active_reasoning}, "
                                        f"min_steps={_STICKY_FAILOVER_MIN_STEPS}, sleep {failover_wait:.1f}s)"
                                    ),
                                    status_code=status_code,
                                    error_code=error_code,
                                    response_id=err_resp_id,
                                )
                                if failover_wait >= 1.0:
                                    trajectory.record_wait(
                                        step=state["step"],
                                        model=prev_model_id,
                                        reason="rate_limit_failover",
                                        wait_sec=failover_wait,
                                    )
                                if failover_wait > 0.0:
                                    await asyncio.sleep(failover_wait)
                                continue

                        wait_s = _compute_rate_limit_wait(
                            exc,
                            rate_limit_attempts - 1,
                            backoff_base_sec,
                            remaining,
                        )
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:retry_{rate_limit_attempts}",
                            message=f"{error_message} (sleep {wait_s:.1f}s)",
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        if wait_s >= 1.0:
                            trajectory.record_wait(
                                step=state["step"],
                                model=active_model_id,
                                reason="rate_limit_429",
                                wait_sec=wait_s,
                            )
                        if wait_s > 0:
                            await asyncio.sleep(wait_s)
                        continue

                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type=error_type,
                        message=error_message,
                        status_code=status_code,
                        error_code=error_code,
                        response_id=err_resp_id,
                    )
                    if state["step"] == 0 and not is_shared_mode:
                        trajectory.set_stop_reason("infra_error")
                        raise exc
                    stop = "time_budget" if remaining <= 20 else "api_error"
                    trajectory.set_stop_reason(stop)
                    return {
                        "messages": messages,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
                        "active_tool_choice": active_tool_choice,
                        "reasoning_override": active_reasoning,
                        "max_tokens_override": active_max_tokens,
                        "done": True,
                        "stop_reason": stop,
                    }

                # 6b. Other transient errors (500/503, timeout, connection error, transient upstream 401).
                is_upstream_401 = _is_transient_upstream_401(
                    status_code, error_code, error_message, step=state["step"]
                )
                is_transient = (
                    is_upstream_401
                    or isinstance(exc, (InternalServerError, APITimeoutError, APIConnectionError))
                    or (status_code is not None and status_code >= 500)
                )
                if is_transient:
                    is_timeout = isinstance(exc, APITimeoutError)
                    lowered_r: str | None = None
                    if is_timeout:
                        lowered_r = step_down_reasoning(active_short_name, active_reasoning)
                        if lowered_r is not None:
                            prev_r = active_reasoning
                            active_reasoning = lowered_r
                            trajectory.record_error(
                                step=state["step"],
                                model=active_model_id,
                                error_type=f"{error_type}:step_down_reasoning",
                                message=f"Timeout -> stepped down reasoning {prev_r} -> {lowered_r}",
                                status_code=status_code,
                                error_code=error_code,
                                response_id=err_resp_id,
                            )

                    remaining = time_budget_sec - (time.monotonic() - started_at)
                    min_retry_rem = 12.0 if is_timeout else 20.0
                    forbid_swift_now = (not role_allow_failover_to_swift) and (model_tier(active_model_id) == "pro")

                    # If v-pro times out (on 2nd timeout, already reasoning=off, or <=150s left),
                    # fall back to fast v-swift (off) when permitted by role policy.
                    if (
                        is_timeout
                        and model_tier(active_model_id) == "pro"
                        and remaining > min_retry_rem
                        and not forbid_swift_now
                    ):
                        swift_alt = _next_fallback_model(tried_models, forbid_swift=forbid_swift_now)
                        if swift_alt is not None and (
                            transient_attempts >= 1 or lowered_r is None or remaining <= 150.0
                        ):
                            next_fid, next_short = swift_alt
                            trajectory.record_error(
                                step=state["step"],
                                model=active_model_id,
                                error_type=f"{error_type}:fallback_swift",
                                message=f"{error_message} -> switching to {next_fid} (reasoning=off)",
                                status_code=status_code,
                                error_code=error_code,
                                response_id=err_resp_id,
                            )
                            active_model_id, active_short_name = next_fid, next_short
                            active_reasoning = "off"
                            active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
                            active_max_tokens = max_tokens
                            drop_extra_body = False
                            tried_models.add(active_model_id)
                            transient_attempts = 0
                            escalated = False
                            deescalate_after_progress = False
                            pro_progress_steps = 0
                            transient_step_override = False
                            continue

                    if transient_attempts < max_transient_retries and remaining > min_retry_rem:
                        wait_s = _retry_after_seconds(exc)
                        if wait_s is None:
                            jitter = random.uniform(0.0, 1.0) if backoff_base_sec > 0 else 0.0
                            wait_s = min(
                                _TRANSIENT_BACKOFF_CAP_SEC,
                                backoff_base_sec * (2**transient_attempts) + jitter,
                            )
                        wait_s = min(wait_s, max(0.0, remaining - min_retry_rem))
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:retry_{transient_attempts + 1}",
                            message=f"{error_message} (sleep {wait_s:.1f}s)",
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        if wait_s > 0:
                            await asyncio.sleep(wait_s)
                        transient_attempts += 1
                        continue

                    alt = _next_fallback_model(tried_models, forbid_swift=forbid_swift_now)
                    if alt is not None and remaining > min_retry_rem:
                        next_fid, next_short = alt
                        next_reasoning = (
                            "off"
                            if (is_timeout and model_tier(next_fid) == "swift")
                            else _adapt_reasoning_for_model(next_short, active_reasoning)
                        )
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:fallback_transient",
                            message=f"{error_message} -> switching to {next_fid} (reasoning={next_reasoning})",
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        active_model_id, active_short_name = next_fid, next_short
                        active_reasoning = next_reasoning
                        active_tool_choice = _next_tool_choice_for(active_short_name, active_tool_choice)
                        if model_tier(next_fid) == "swift":
                            active_max_tokens = max_tokens
                            escalated = False
                            deescalate_after_progress = False
                            pro_progress_steps = 0
                        drop_extra_body = False
                        tried_models.add(active_model_id)
                        transient_attempts = 0
                        transient_step_override = False
                        continue

                    if (
                        is_shared_mode
                        and not is_timeout
                        and transient_cycles < _SHARED_MAX_TRANSIENT_CYCLES
                        and remaining > 35.0
                    ):
                        transient_cycles += 1
                        tried_models = {active_model_id}
                        transient_attempts = 0
                        cycle_wait = min(15.0, max(0.0, remaining - 25.0)) if backoff_base_sec > 0.0 else 0.0
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:outage_cycle_{transient_cycles}",
                            message=f"{error_message} (gateway outage cycle {transient_cycles}/{_SHARED_MAX_TRANSIENT_CYCLES}, sleep {cycle_wait:.1f}s)",
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
                        )
                        if cycle_wait >= 1.0:
                            trajectory.record_wait(
                                step=state["step"],
                                model=active_model_id,
                                reason="gateway_outage_retry",
                                wait_sec=cycle_wait,
                            )
                        if cycle_wait > 0.0:
                            await asyncio.sleep(cycle_wait)
                        continue

                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type=error_type,
                        message=error_message,
                        status_code=status_code,
                        error_code=error_code,
                        response_id=err_resp_id,
                    )
                    if state["step"] == 0 and not is_shared_mode and (_is_harbor_retryable_infra_error(exc) or is_upstream_401):
                        trajectory.set_stop_reason("infra_error")
                        if is_upstream_401:
                            raise _make_empty_choices_error(
                                client,
                                f"Transient upstream 401 on step 0: {error_message}",
                            ) from exc
                        raise exc
                    if remaining <= min_retry_rem:
                        stop = "time_budget"
                    elif is_timeout:
                        stop = "api_timeout"
                    else:
                        stop = "api_error"
                    trajectory.set_stop_reason(stop)
                    return {
                        "messages": messages,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
                        "active_tool_choice": active_tool_choice,
                        "reasoning_override": active_reasoning,
                        "max_tokens_override": active_max_tokens,
                        "done": True,
                        "stop_reason": stop,
                    }

                # 7. Any other non-retryable APIError.
                trajectory.record_error(
                    step=state["step"],
                    model=active_model_id,
                    error_type=error_type,
                    message=error_message,
                    status_code=status_code,
                    error_code=error_code,
                    response_id=err_resp_id,
                )
                stop = "bad_request" if isinstance(exc, BadRequestError) else "api_error"
                trajectory.set_stop_reason(stop)
                return {
                    "messages": messages,
                    "active_model_id": active_model_id,
                    "active_short_name": active_short_name,
                    "done": True,
                    "stop_reason": stop,
                }

        if response is None:
            if last_exc is not None and state["step"] == 0 and not is_shared_mode and _is_harbor_retryable_infra_error(last_exc):
                trajectory.set_stop_reason("infra_error")
                raise last_exc
            remaining_end = time_budget_sec - (time.monotonic() - started_at)
            if remaining_end <= 20:
                stop = "time_budget"
            elif last_exc is not None:
                stop = "api_error"
            else:
                stop = "no_response"
            trajectory.set_stop_reason(stop)
            return {
                "messages": messages,
                "active_model_id": active_model_id,
                "active_short_name": active_short_name,
                "done": True,
                "stop_reason": stop,
            }

        choice = response.choices[0]
        msg = choice.message
        finish_reason = choice.finish_reason
        content = msg.content
        reasoning_content = getattr(msg, "reasoning_content", None)
        tool_calls = _serialize_tool_calls(msg.tool_calls)

        usage_obj = response.usage
        prompt_t = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        comp_t = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        total_t = int(getattr(usage_obj, "total_tokens", prompt_t + comp_t) or 0)

        trajectory.record_llm_step(
            step=state["step"],
            model=active_model_id,
            response_id=getattr(response, "id", None),
            finish_reason=finish_reason,
            usage={
                "prompt_tokens": prompt_t,
                "completion_tokens": comp_t,
                "total_tokens": total_t,
            },
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        )

        truncated_tool_args_dropped = False
        if finish_reason == "length" and tool_calls and _has_invalid_tool_call_json(tool_calls):
            trajectory.record_error(
                step=state["step"],
                model=active_model_id,
                error_type="length_truncated_tool_args",
                message="finish_reason=length with invalid/truncated tool_calls JSON; dropping tool_calls and retrying.",
                response_id=getattr(response, "id", None),
            )
            tool_calls = []
            truncated_tool_args_dropped = True

        updates: dict[str, Any] = {
            "messages": messages,
            "tool_image_fallback": tool_image_fallback,
            "active_model_id": persisted_model_id if transient_step_override else active_model_id,
            "active_short_name": persisted_short_name if transient_step_override else active_short_name,
            "active_tool_choice": persisted_tool_choice if transient_step_override else active_tool_choice,
            "reasoning_override": persisted_reasoning if transient_step_override else active_reasoning,
            "max_tokens_override": persisted_max_tokens if transient_step_override else active_max_tokens,
            "last_prompt_tokens": prompt_t,
            "total_prompt_tokens": state["total_prompt_tokens"] + prompt_t,
            "total_completion_tokens": state["total_completion_tokens"] + comp_t,
        }

        if tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                }
            )
            updates["text_only_retries"] = 0
            updates["length_retries"] = 0
            return updates

        # No tool_calls returned: handle finish_reason == "length" (PDF §3.3 p. 7).
        if finish_reason == "length":
            if state["length_retries"] < _MAX_LENGTH_RETRIES and (max_steps is None or state["step"] < max_steps - 1):
                if model_tier(active_model_id) == "flash":
                    swift_target = (
                        (base_model_id, base_short_name)
                        if base_tier == "swift"
                        else _next_fallback_model({active_model_id}, forbid_swift=False)
                    )
                    if swift_target is not None:
                        next_fid, next_short = swift_target
                        next_r = base_reasoning if next_fid == base_model_id else "off"
                        last_turn_was_readonly_ingest = False
                        last_turn_tool_chars = 0
                        _set_sticky_failover(
                            next_fid,
                            next_short,
                            state["step"],
                            r_override=next_r,
                            mt_override=max_tokens,
                        )
                        updates["active_model_id"] = next_fid
                        updates["active_short_name"] = next_short
                        updates["reasoning_override"] = next_r
                        updates["max_tokens_override"] = max_tokens
                        updates["active_tool_choice"] = _next_tool_choice_for(
                            next_short, active_tool_choice
                        )
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type="length_flash_fallback_swift",
                            message=(
                                f"v-flash hit finish_reason=length (truncated_tool_args={truncated_tool_args_dropped}) "
                                f"-> switching to {next_fid}"
                            ),
                            response_id=getattr(response, "id", None),
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": "Output hit max_tokens before a valid tool call. Call one concise tool now.",
                            }
                        )
                        updates["step"] = state["step"] + 1
                        updates["length_retries"] = state["length_retries"] + 1
                        return updates

                current_mt = int(active_max_tokens) if active_max_tokens else (
                    8192 if active_reasoning not in {"", "off", "false", "0", "none"} else 4096
                )
                bumped_mt = max(current_mt, 16384)
                lowered = step_down_reasoning(active_short_name, active_reasoning)
                if (content or "").strip():
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Output hit max_tokens before a tool call. Call one concise tool now.",
                        }
                    )
                    if lowered is not None:
                        updates["reasoning_override"] = lowered
                    updates["max_tokens_override"] = bumped_mt
                elif lowered is not None:
                    updates["active_model_id"] = active_model_id
                    updates["active_short_name"] = active_short_name
                    updates["reasoning_override"] = lowered
                    updates["max_tokens_override"] = bumped_mt
                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type="length_empty_step_down",
                        message=f"Empty length response -> reasoning {active_reasoning} -> {lowered}, max_tokens={bumped_mt}",
                        response_id=getattr(response, "id", None),
                    )
                elif (
                    truncated_tool_args_dropped
                    and model_tier(active_model_id) == "pro"
                    and (
                        swift_alt_trunc := _next_fallback_model(
                            {active_model_id},
                            forbid_swift=audit_patching_active,
                        )
                    )
                    is not None
                ):
                    next_fid, next_short = swift_alt_trunc
                    updates["active_model_id"] = next_fid
                    updates["active_short_name"] = next_short
                    updates["reasoning_override"] = "off"
                    updates["max_tokens_override"] = max_tokens
                    updates["active_tool_choice"] = _next_tool_choice_for(
                        next_short, active_tool_choice
                    )
                    escalated = False
                    deescalate_after_progress = False
                    pro_progress_steps = 0
                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type="length_truncated_fallback_swift",
                        message=f"v-pro(off) truncated tool args -> switching {active_model_id} -> {next_fid}",
                        response_id=getattr(response, "id", None),
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": "Output hit max_tokens before a valid tool call. Call one concise tool now.",
                        }
                    )
                elif current_mt < 16384:
                    updates["active_model_id"] = active_model_id
                    updates["active_short_name"] = active_short_name
                    updates["reasoning_override"] = active_reasoning
                    updates["max_tokens_override"] = 16384
                    trajectory.record_error(
                        step=state["step"],
                        model=active_model_id,
                        error_type="length_empty_bump_tokens",
                        message=f"Empty length response -> max_tokens {current_mt} -> 16384",
                        response_id=getattr(response, "id", None),
                    )
                else:
                    swift_alt = (
                        _next_fallback_model(
                            {active_model_id},
                            forbid_swift=audit_patching_active,
                        )
                        if model_tier(active_model_id) == "pro"
                        else None
                    )
                    if swift_alt is not None:
                        next_fid, next_short = swift_alt
                        updates["active_model_id"] = next_fid
                        updates["active_short_name"] = next_short
                        updates["reasoning_override"] = "off"
                        updates["max_tokens_override"] = 16384
                        updates["active_tool_choice"] = _next_tool_choice_for(
                            next_short, active_tool_choice
                        )
                        escalated = False
                        deescalate_after_progress = False
                        pro_progress_steps = 0
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type="length_empty_fallback_swift",
                            message=f"Repeated empty length response -> switching {active_model_id} -> {next_fid}",
                            response_id=getattr(response, "id", None),
                        )
                    messages.append(
                        {
                            "role": "user",
                            "content": "Output hit max_tokens before a tool call. Call one concise tool now.",
                        }
                    )

                updates["step"] = state["step"] + 1
                updates["length_retries"] = state["length_retries"] + 1
                return updates

            trajectory.set_stop_reason("length_limit")
            updates["done"] = True
            updates["stop_reason"] = "length_limit"
            return updates

        # Plain-text response without tool_calls: nudge and escalate to tool_choice="required" (PDF §3.5 p. 9).
        if state["text_only_retries"] < _MAX_TEXT_ONLY_RETRIES and (max_steps is None or state["step"] < max_steps - 1):
            messages.append({"role": "assistant", "content": content or ""})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Respond with tool calls only. Execute the next action with a tool, "
                        "or call finish(summary) if outputs are complete and verified."
                    ),
                }
            )
            if not tool_choice_relaxed:
                updates["active_tool_choice"] = "required"
            updates["step"] = state["step"] + 1
            updates["text_only_retries"] = state["text_only_retries"] + 1
            return updates

        messages.append({"role": "assistant", "content": content})
        trajectory.set_stop_reason("no_tool_calls")
        updates["done"] = True
        updates["stop_reason"] = "no_tool_calls"
        return updates

    async def execute_tools(state: AgentState) -> dict[str, Any]:
        nonlocal warned_180, warned_90, warned_45, consecutive_dup_steps
        nonlocal consecutive_unchanged_gui_steps, consecutive_tool_errors
        nonlocal finish_rejections, unverified_mutation, unverified_mutation_kind, post_write_nudged, suspicious_code_nudged
        nonlocal critic_cycles, audit_patching_active, audit_patching_steps, audit_vision_crops_used
        nonlocal warned_tmp_many_images, vision_boost_next_step
        nonlocal consecutive_dup_steps, consecutive_tool_errors
        nonlocal pro_progress_steps, gui_interactive_progress_steps
        nonlocal gui_act_total_count, gui_state_changing_count, latest_gui_screenshot, last_tool_was_pure_screenshot
        nonlocal last_gui_state_changing_screen_changed
        nonlocal seen_policy_or_data_reads, last_turn_tool_chars, has_entered_mutation_phase
        nonlocal service_mutation_count
        nonlocal fallback_finish_rejections, pro_finish_verify_next_step
        nonlocal last_turn_was_readonly_ingest, last_turn_had_image, last_turn_was_local_non_gui
        nonlocal next_turn_role_hint, last_inline_calc_script

        messages = list(state["messages"])
        last = messages[-1]
        tool_calls = last.get("tool_calls") or []
        tool_image_fallback = state["tool_image_fallback"]

        log_results: list[dict[str, Any]] = []
        pending_user_images: list[dict[str, Any]] = []
        pending_critic_logs: list[dict[str, Any]] = []
        critic_prompt_tokens_added = 0
        critic_comp_tokens_added = 0
        finished = False
        last_tool_msg: dict[str, Any] | None = None
        sig_parts: list[str] = []
        non_finish_calls = 0
        non_finish_errors = 0
        step_error_sig: str | None = None
        esc_updates: dict[str, Any] = {}
        same_image_loop_warning = False
        tmp_many_images_warning = False
        vision_boost_notice = False
        any_needs_transcribe = False
        audit_vision_reminder = False
        gui_act_called = False
        gui_screenshot_called = False
        any_gui_screen_changed = False
        any_gui_interactive_progress = False
        all_gui_screen_unchanged = True
        step_gui_click_pt: tuple[int, int] | None = None
        gui_stuck_alt_left_hint = False
        gui_stuck_scroll_hint = False
        gui_clipboard_copy_hint = False

        turn_tool_chars = 0
        turn_readonly_ingest = True
        turn_had_image = False
        turn_all_local_non_gui = True

        def _inject_notice(notice: str) -> None:
            if last_tool_msg is not None:
                _append_step_notice(last_tool_msg, notice)
            if log_results:
                log_results[-1]["output"] = f"{log_results[-1].get('output') or ''}{notice}"

        async def _run_layer1_check() -> tuple[bool, str, bool]:
            """Run Layer-1 deterministic verifier (0 LLM tokens). Returns (ok, diag, ran)."""
            if pre_finish_check is not None:
                try:
                    ok_val, diag_val = await pre_finish_check()
                    return ok_val, diag_val, True
                except Exception as exc:
                    return False, f"pre_finish_check raised error: {exc}", True
            env_obj = getattr(executor, "_env", None)
            if env_obj is not None and (effective_instruction or (env_probe and env_probe.readonly_snapshot)):
                try:
                    ok_val, diag_val = await verify_expected_outputs(
                        env_obj,
                        effective_instruction,
                        readonly_snapshot=(env_probe.readonly_snapshot if env_probe else None),
                        numbered_series=(env_probe.numbered_series if env_probe else None),
                        inspected_files=getattr(executor, "inspected_files", None),
                        inspected_patterns=getattr(executor, "inspected_patterns", None),
                    )
                    return ok_val, diag_val, True
                except Exception as exc:
                    return False, f"verify_expected_outputs raised error: {exc}", True
            return True, "", False

        for tc in tool_calls:
            tc_id = tc["id"]
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            raw_args = fn.get("arguments") or "{}"
            if name != "finish":
                sig_parts.append(f"{name}:{raw_args.strip()}")

            remaining_for_tool = time_budget_sec - (time.monotonic() - started_at)
            max_tool_timeout = max(5, int(remaining_for_tool - 10))

            # Cap vision re-crop steps during active audit patching to max 4 steps
            if name == "view_image" and audit_patching_active:
                audit_vision_crops_used += 1
                if audit_vision_crops_used > _MAX_AUDIT_VISION_CROPS:
                    result_text = (
                        f"Audit vision re-crop cap reached ({_MAX_AUDIT_VISION_CROPS}/{_MAX_AUDIT_VISION_CROPS}). "
                        "Do NOT re-crop further — keep values consistent with Vietnamese written-out words ('Bằng chữ') "
                        "and arithmetic totals, finalize your surgical fix, and call finish."
                    )
                    result_is_error = True
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": result_text,
                    }
                    messages.append(tool_msg)
                    last_tool_msg = tool_msg
                    log_results.append(
                        {
                            "tool_call_id": tc_id,
                            "name": name,
                            "output": result_text,
                            "has_image": False,
                            "is_error": True,
                        }
                    )
                    non_finish_calls += 1
                    non_finish_errors += 1
                    continue
                audit_vision_reminder = True

            result = await executor.execute(name, raw_args, max_timeout_sec=max_tool_timeout)
            result_text = result.text
            result_is_error = result.is_error
            if result.is_finish:
                state_fid_now = state.get("active_model_id") or full_model_id
                actual_fid_now = last_llm_model_id or state_fid_now
                is_weak_tier = model_tier(actual_fid_now) != "pro"
                can_bounce_to_pro = (
                    effective_escalation_model is not None
                    and model_tier(effective_escalation_model[0]) == "pro"
                    and fallback_finish_rejections < _MAX_FALLBACK_FINISH_REJECTIONS
                )
                is_pro_owner_rate_limit_fallback = (
                    last_llm_was_rate_limit_fallback
                    and (
                        escalated
                        or gui_pinned_pro
                        or is_gui_desktop
                        or model_tier(state_fid_now) == "pro"
                    )
                    and remaining_for_tool >= _FALLBACK_FINISH_MIN_REMAINING_SEC
                )
                # Guard: NEVER let a fallback weak tier call finish() during an active audit
                # or during a temporary local rate-limit wait switch while v-pro owns the task!
                if audit_patching_active and is_weak_tier and can_bounce_to_pro:
                    fallback_finish_rejections += 1
                    pro_finish_verify_next_step = True
                    _clear_sticky_failover()
                    result_is_error = True
                    result_text = (
                        f"Audit guard: finish() cannot be approved from fallback {model_short_name(actual_fid_now)} during an active audit. "
                        "Switching to v-pro(low) to verify audit fixes before calling finish."
                    )
                    esc = _try_escalate(state, "audit_guard_pro", state["step"], target_override="low")
                    if esc:
                        esc_updates.update(esc)
                    else:
                        esc_fid, esc_short = effective_escalation_model
                        trajectory.record_error(
                            step=state["step"],
                            model=actual_fid_now,
                            error_type="audit_guard_pro",
                            message=f"Blocked fallback {model_short_name(actual_fid_now)} finish() during active audit -> returning to {esc_fid}",
                        )
                        esc_updates["active_model_id"] = esc_fid
                        esc_updates["active_short_name"] = esc_short
                        esc_updates["reasoning_override"] = _adapt_reasoning_for_model(esc_short, "low")
                        esc_updates["active_tool_choice"] = _next_tool_choice_for(
                            esc_short, state.get("active_tool_choice") or tool_choice
                        )
                elif is_pro_owner_rate_limit_fallback and is_weak_tier and can_bounce_to_pro:
                    fallback_finish_rejections += 1
                    pro_finish_verify_next_step = True
                    _clear_sticky_failover()
                    result_is_error = True
                    esc_fid, esc_short = effective_escalation_model
                    result_text = (
                        f"Fallback model guard: finish() cannot be finalized by temporary rate-limit fallback "
                        f"{model_short_name(actual_fid_now)} while {esc_short} owns this task. "
                        f"Returning to {esc_short}(low) to verify live GUI/ERP/output state before calling finish."
                    )
                    esc = _try_escalate(state, "fallback_finish_guard_pro", state["step"], target_override="low")
                    if esc:
                        esc_updates.update(esc)
                    else:
                        trajectory.record_error(
                            step=state["step"],
                            model=actual_fid_now,
                            error_type="fallback_finish_guard_pro",
                            message=f"Blocked rate-limit fallback {model_short_name(actual_fid_now)} finish() -> returning to {esc_fid}",
                        )
                        esc_updates["active_model_id"] = esc_fid
                        esc_updates["active_short_name"] = esc_short
                        esc_updates["reasoning_override"] = _adapt_reasoning_for_model(esc_short, "low")
                        esc_updates["active_tool_choice"] = _next_tool_choice_for(
                            esc_short, state.get("active_tool_choice") or tool_choice
                        )
                else:
                    # Layer 1 (0 LLM tokens): deterministic verifier
                    layer1_ok = True
                    layer1_diag = ""
                    layer1_ran = False
                    if finish_rejections < _MAX_FINISH_REJECTIONS and remaining_for_tool >= 15:
                        layer1_ok, layer1_diag, layer1_ran = await _run_layer1_check()

                    if not layer1_ok:
                        finish_rejections += 1
                        result_is_error = True
                        result_text = (
                            f"Output verification FAILED ({finish_rejections}/{_MAX_FINISH_REJECTIONS}):\n"
                            f"{layer1_diag}\n"
                            "Fix the issue(s) above, verify the outputs, and call finish again."
                        )
                        esc = _try_escalate(
                            state,
                            "pre_finish_reject",
                            state["step"],
                        )
                        if esc:
                            esc_updates.update(esc)
                    elif (
                        unverified_mutation
                        and not post_write_nudged
                        and remaining_for_tool >= _UNVERIFIED_MUTATION_MIN_REMAINING_SEC
                    ):
                        post_write_nudged = True
                        result_is_error = True
                        if unverified_mutation_kind == "gui_no_change":
                            result_text = (
                                "Post-write verification required: your last state-changing GUI action had "
                                "screen_changed=False (click/submit likely missed target or failed to save). "
                                "Crop the target button with grid=true (or focus and press Tab+Space/Enter), "
                                "re-submit until screen_changed=True or an explicit saved/submitted confirmation "
                                "is visible, then call finish again."
                            )
                        else:
                            result_text = (
                                "Post-write verification required: you performed a state-changing action "
                                f"({unverified_mutation_kind or 'GUI/HTTP write/DB write/email send'}) without checking live state afterward. "
                                "Re-read the live DB/API/email/GUI state to verify persistence and confirm zero "
                                "unintended side effects, then call finish again."
                            )
                    elif (
                        critic_enabled
                        and not (finish_rejections >= _MAX_FINISH_REJECTIONS and not layer1_ran)
                        and critic_cycles < _MAX_CRITIC_CYCLES
                        and remaining_for_tool >= (
                            _CRITIC_MIN_REMAINING_SEC
                            if critic_cycles == 0
                            else _CRITIC_SECOND_CYCLE_MIN_REMAINING_SEC
                        )
                    ):
                        # Layer 2: Compact Fresh-Context v-pro(low) Independent Critic
                        finish_summary = _extract_finish_summary(raw_args)
                        c_passed, c_feedback, c_log = await _run_layer2_critic(
                            state,
                            messages,
                            finish_summary,
                            layer1_already_ran=layer1_ran,
                            layer1_report=layer1_diag,
                        )
                        if c_log is not None:
                            pending_critic_logs.append(c_log)
                            c_u = c_log.get("usage") or {}
                            critic_prompt_tokens_added += int(c_u.get("prompt_tokens", 0) or 0)
                            critic_comp_tokens_added += int(c_u.get("completion_tokens", 0) or 0)
                        if c_passed:
                            audit_patching_active = False
                            audit_patching_steps = 0
                            finished = True
                        else:
                            critic_cycles += 1
                            audit_patching_active = True
                            audit_patching_steps = 0
                            audit_vision_crops_used = 0
                            result_is_error = False
                            result_text = (
                                f"[Independent Critic Audit — VERDICT: FAIL (cycle {critic_cycles}/{_MAX_CRITIC_CYCLES})]\n"
                                f"{c_feedback}\n\n"
                                "Surgical patching rules: fix ONLY the concrete defect(s) listed above, re-verify live state/outputs, "
                                "and call finish again. Do NOT re-send already-sent emails or re-submit already-persisted writes. "
                                "NEVER create a 2nd/duplicate voucher, refund, order, or approval for an item/product/ID that "
                                "ALREADY has a committed record in live ERP/DB — inspect live state first; if an already-committed "
                                "record has no edit/cancel endpoint, do NOT duplicate it (reconcile /app/output/* or fix only "
                                "unacted/editable items). If re-inspecting an image (max 4 vision re-crops), verify digit-vs-words "
                                "('Bằng chữ') consistency before changing any already-matching amount."
                            )
                            esc = _try_escalate(
                                state,
                                "critic_reject",
                                state["step"],
                                target_override="low",
                                temporary=False,
                            )
                            if esc:
                                esc_updates.update(esc)
                            elif effective_escalation_model is not None:
                                esc_fid, esc_short = effective_escalation_model
                                esc_updates["active_model_id"] = esc_fid
                                esc_updates["active_short_name"] = esc_short
                                esc_updates["reasoning_override"] = _adapt_reasoning_for_model(esc_short, "low")
                                esc_updates["active_tool_choice"] = _next_tool_choice_for(
                                    esc_short, state.get("active_tool_choice") or tool_choice
                                )
                    elif (
                        "SUSPICIOUS_REASON_CODE" in layer1_diag
                        and not suspicious_code_nudged
                        and remaining_for_tool >= 20.0
                    ):
                        suspicious_code_nudged = True
                        result_is_error = True
                        flagged_items = re.findall(r"SUSPICIOUS_REASON_CODE:[^;.\n]+", layer1_diag)[:5]
                        if not flagged_items:
                            flagged_items = [layer1_diag[:240]]
                        result_text = (
                            "Reason code verification required (abbreviated or bare-digit code detected):\n"
                            + "\n".join(item.strip() for item in flagged_items)
                            + "\nVerify each flagged value verbatim against the policy/instruction "
                            "(use the exact full code if defined, do not invent abbreviations), "
                            "update the output file if needed, and call finish again."
                        )
                    else:
                        finished = True
            else:
                non_finish_calls += 1
                turn_tool_chars += len(result_text or "")
                if name in ("gui_act", "gui_screenshot", "view_image"):
                    turn_all_local_non_gui = False
                if result.image_data_uri:
                    turn_had_image = True
                if getattr(result, "needs_transcribe", False) and not result_is_error:
                    any_needs_transcribe = True

                # Record concise action summary for Critic (keep up to 400 chars for mutations so
                # probe emails / POST payloads / recipients are never truncated out of Critic view).
                if name in ("write_file", "edit_file", "run_shell", "gui_act"):
                    is_mut_entry = name in ("write_file", "edit_file", "gui_act") or (
                        name == "run_shell" and _is_mutation_shell_command(raw_args)
                    )
                    arg_cap = 400 if is_mut_entry else 160
                    worker_action_log.append(
                        f"step {state['step']}: {name}({raw_args[:arg_cap]}) -> {'ERR' if result_is_error else 'OK'}"
                    )
                    if len(worker_action_log) > 40:
                        del worker_action_log[:-40]

                if name in ("gui_act", "run_shell"):
                    last_tool_was_pure_screenshot = False

                if result_is_error:
                    non_finish_errors += 1
                else:
                    if name == "gui_act":
                        gui_act_total_count += 1
                        is_sc = bool(getattr(result, "state_changing", True))
                        sc_now = getattr(result, "screen_changed", None)
                        if is_gui_desktop:
                            try:
                                parsed_ga_cb = json.loads(raw_args)
                                ga_acts_cb = parsed_ga_cb.get("actions") if isinstance(parsed_ga_cb, dict) else None
                                if isinstance(ga_acts_cb, list):
                                    _saw_ctrl_a = False
                                    _saw_ctrl_c = False
                                    _saw_ctrl_v = False
                                    for _a in ga_acts_cb:
                                        if not isinstance(_a, dict):
                                            continue
                                        if str(_a.get("type") or _a.get("action") or "").strip().lower() != "key":
                                            continue
                                        _rk = str(_a.get("key") or _a.get("combo") or _a.get("keys") or "").lower().replace(" ", "")
                                        _toks = [t for t in re.sub(r"[\[\]'\",]", "+", _rk).split("+") if t]
                                        if any(t in ("ctrl", "control", "control_l", "control_r") for t in _toks):
                                            if "a" in _toks:
                                                _saw_ctrl_a = True
                                            if "c" in _toks:
                                                _saw_ctrl_c = True
                                            if "v" in _toks:
                                                _saw_ctrl_v = True
                                    if _saw_ctrl_a and _saw_ctrl_c and not _saw_ctrl_v:
                                        gui_clipboard_copy_hint = True
                            except Exception:
                                pass
                        if is_sc:
                            turn_readonly_ingest = False
                            if sc_now is not None:
                                last_gui_state_changing_screen_changed = bool(sc_now)
                            if sc_now is True and result.image_data_uri:
                                # gui_act already captured and returned a fresh screenshot confirming visual change!
                                if unverified_mutation_kind in ("gui", "gui_no_change"):
                                    unverified_mutation = False
                                    unverified_mutation_kind = None
                            elif sc_now is False:
                                unverified_mutation = True
                                unverified_mutation_kind = "gui_no_change"
                            else:
                                # sc_now is None or no screenshot returned -> still require verification
                                unverified_mutation = True
                                unverified_mutation_kind = "gui"
                        elif is_gui_desktop and sc_now is False:
                            try:
                                parsed_ga = json.loads(raw_args)
                                ga_acts = parsed_ga.get("actions") if isinstance(parsed_ga, dict) else None
                                if isinstance(ga_acts, list):
                                    for _a in ga_acts:
                                        if not isinstance(_a, dict):
                                            continue
                                        _at = str(_a.get("type") or _a.get("action") or "").strip().lower()
                                        if _at == "key":
                                            _rk = str(_a.get("key") or _a.get("combo") or _a.get("keys") or "").lower().replace(" ", "")
                                            if "alt+left" in _rk or ("alt" in _rk and "left" in _rk):
                                                gui_stuck_alt_left_hint = True
                                                break
                                            if any(k in _rk for k in ("pagedown", "page_down", "pageup", "page_up", "next", "prior")):
                                                gui_stuck_scroll_hint = True
                                        elif _at == "scroll":
                                            gui_stuck_scroll_hint = True
                            except Exception:
                                pass
                        if result.image_data_uri:
                            latest_gui_screenshot = result.image_data_uri
                    elif name == "gui_screenshot":
                        gui_screenshot_called = True
                        if unverified_mutation_kind == "gui":
                            unverified_mutation = False
                            unverified_mutation_kind = None
                        is_partial_shot = True
                        try:
                            parsed_gs = json.loads(raw_args)
                            if isinstance(parsed_gs, dict):
                                is_partial_shot = bool(parsed_gs.get("crop")) or bool(parsed_gs.get("grid"))
                        except Exception:
                            is_partial_shot = True
                        if result.image_data_uri:
                            latest_gui_screenshot = result.image_data_uri
                            last_tool_was_pure_screenshot = not is_partial_shot
                        else:
                            last_tool_was_pure_screenshot = False
                    elif name == "run_shell":
                        cmd_str = ""
                        try:
                            parsed_shell = json.loads(raw_args)
                            if isinstance(parsed_shell, dict):
                                cmd_str = str(parsed_shell.get("command") or "")
                        except Exception:
                            cmd_str = raw_args
                        if _is_mutation_shell_command(cmd_str) or _is_script_execution_command(cmd_str, written_mutation_scripts):
                            unverified_mutation = True
                            unverified_mutation_kind = "service"
                            turn_readonly_ingest = False
                            has_entered_mutation_phase = True
                            service_mutation_count += 1
                        elif unverified_mutation and unverified_mutation_kind == "service" and _is_live_verification_shell_command(cmd_str):
                            unverified_mutation = False
                            unverified_mutation_kind = None
                        if "/tmp/solve.py" in cmd_str or _is_output_write_shell_command(cmd_str):
                            has_entered_mutation_phase = True
                        # Capture nontrivial inline Python/heredoc calc scripts as fallback Critic evidence
                        if len(cmd_str) > 200 and (
                            "python3 <<" in cmd_str
                            or "python3 - <<" in cmd_str
                            or "python3 -c" in cmd_str
                            or "/app/output/" in cmd_str
                        ):
                            last_inline_calc_script = f"# [captured inline shell step {state['step']}]\n{cmd_str[:7000]}"
                        # Detect policy/data reads, form inspection, or script prep for proactive role routing
                        # (strictly 1-shot on the specific transition step, NOT every subsequent read turn!)
                        if "/app/files" in cmd_str or "http://" in cmd_str or "https://" in cmd_str or ".xlsx" in cmd_str or ".pdf" in cmd_str:
                            seen_policy_or_data_reads += 1
                        if (
                            "/tmp/solve.py" in cmd_str
                            and _is_mutation_shell_command(cmd_str)
                            and seen_policy_or_data_reads >= 1
                        ):
                            turn_readonly_ingest = False
                            next_turn_role_hint = "pre_mutation_check"
                        elif _SOLVE_OR_MUTATION_SCRIPT_RE.search(cmd_str):
                            turn_readonly_ingest = False
                    elif name in ("write_file", "edit_file"):
                        turn_readonly_ingest = False
                        path_arg = ""
                        content_arg = ""
                        try:
                            parsed_w = json.loads(raw_args)
                            if isinstance(parsed_w, dict):
                                path_arg = str(parsed_w.get("path") or "")
                                content_arg = str(parsed_w.get("content") or parsed_w.get("new_text") or "")
                        except Exception:
                            pass
                        if "/tmp/solve.py" in path_arg or "/tmp/pre_state.json" in path_arg:
                            next_turn_role_hint = "pre_mutation_check"
                            if "/tmp/solve.py" in path_arg:
                                has_entered_mutation_phase = True
                        elif "/app/output/" in path_arg:
                            has_entered_mutation_phase = True
                        elif path_arg.endswith(".py") and _SOLVE_OR_MUTATION_SCRIPT_RE.search(content_arg):
                            next_turn_role_hint = "pre_mutation_check"
                        elif "/tmp/facts.md" in path_arg and seen_policy_or_data_reads >= 2:
                            next_turn_role_hint = "logic_synthesis"
                        if path_arg.endswith((".py", ".sh")):
                            if _is_mutation_shell_command(content_arg):
                                written_mutation_scripts.add(path_arg)
                            elif name == "write_file":
                                written_mutation_scripts.discard(path_arg)
                        if path_arg.endswith(".py") and len(content_arg) > 100:
                            last_inline_calc_script = f"# [written {path_arg} at step {state['step']}]\n{content_arg[:7000]}"
                    elif name in ("read_file", "inspect_pdf", "ocr_files"):
                        # Note: read_file NEVER clears an ERP/DB/GUI unverified_mutation!
                        seen_policy_or_data_reads += 1
                        if (
                            high_policy_complexity
                            and seen_policy_or_data_reads == 3
                            and is_protected_policy_message({"role": "tool", "content": result_text[:2000]}, tc)
                        ):
                            next_turn_role_hint = "logic_synthesis"

                if name == "gui_act":
                    gui_act_called = True
                    sc = getattr(result, "screen_changed", None)
                    is_state_chg = bool(getattr(result, "state_changing", True))
                    if sc is True:
                        any_gui_screen_changed = True
                        all_gui_screen_unchanged = False
                        if is_state_chg and not result_is_error:
                            any_gui_interactive_progress = True
                            gui_state_changing_count += 1
                    elif sc is not False:
                        all_gui_screen_unchanged = False
                    pt = _extract_primary_gui_click(raw_args)
                    if pt is not None:
                        step_gui_click_pt = pt

                err_sig = _extract_error_signature(name, result_text, result_is_error)
                if err_sig is not None and step_error_sig is None:
                    step_error_sig = err_sig

                if name == "view_image":
                    arg_path = ""
                    has_paths_arg = False
                    paths_arg: Any = None
                    try:
                        parsed_args = json.loads(raw_args)
                        if isinstance(parsed_args, dict):
                            arg_path = str(parsed_args.get("path") or "").strip()
                            paths_arg = parsed_args.get("paths")
                            if isinstance(paths_arg, list) and len(paths_arg) > 0:
                                has_paths_arg = True
                    except Exception:
                        pass
                    res_img_path = (result.image_path or "").strip()
                    is_montage = has_paths_arg or res_img_path.startswith("grid:")
                    all_non_tmp_source = (
                        has_paths_arg
                        and isinstance(paths_arg, list)
                        and 0 < len(paths_arg) <= 4
                        and all(not str(p).strip().startswith("/tmp/") for p in paths_arg)
                    )
                    img_path = res_img_path or arg_path
                    if img_path and not is_montage:
                        view_image_counts[img_path] = view_image_counts.get(img_path, 0) + 1
                        if view_image_counts[img_path] >= 3:
                            same_image_loop_warning = True
                        if img_path.startswith("/tmp/"):
                            tmp_distinct_images.add(img_path)
                            if len(tmp_distinct_images) > 6 and not warned_tmp_many_images:
                                warned_tmp_many_images = True
                                tmp_many_images_warning = True
                    if (
                        not result_is_error
                        and (
                            (not is_montage and img_path and not img_path.startswith("/tmp/"))
                            or all_non_tmp_source
                        )
                        and effective_escalation_model is not None
                        and (state.get("active_model_id") or full_model_id) != effective_escalation_model[0]
                    ):
                        vision_boost_next_step = True
                        vision_boost_notice = True

            if result.image_data_uri:
                if not tool_image_fallback:
                    tool_content: Any = [
                        {"type": "text", "text": result_text},
                        {"type": "image_url", "image_url": {"url": result.image_data_uri}},
                    ]
                else:
                    tool_content = result_text
                    pending_user_images.append(
                        {"type": "text", "text": f"Image from {name}({result.image_path}):"}
                    )
                    pending_user_images.append(
                        {"type": "image_url", "image_url": {"url": result.image_data_uri}}
                    )
            else:
                tool_content = result_text

            tool_msg = {
                "role": "tool",
                "tool_call_id": tc_id,
                "content": tool_content,
            }
            messages.append(tool_msg)
            last_tool_msg = tool_msg
            log_results.append(
                {
                    "tool_call_id": tc_id,
                    "name": name,
                    "output": result_text,
                    "has_image": bool(result.image_data_uri),
                    "is_error": result_is_error,
                }
            )

        if pending_user_images:
            messages.append({"role": "user", "content": pending_user_images})

        # Save turn-level ingest signals for next turn's role router
        last_turn_tool_chars = turn_tool_chars
        last_turn_was_readonly_ingest = turn_readonly_ingest and non_finish_calls > 0 and non_finish_errors == 0
        last_turn_had_image = turn_had_image
        last_turn_was_local_non_gui = (
            turn_all_local_non_gui and not turn_had_image and non_finish_calls > 0 and non_finish_errors == 0
        )

        def _recover_from_flash_or_escalate(
            reason: str,
            *,
            target_override: str | None = None,
        ) -> dict[str, Any]:
            nonlocal consecutive_dup_steps, consecutive_tool_errors
            active_fid_cur = last_llm_model_id or state.get("active_model_id") or full_model_id
            if model_tier(active_fid_cur) == "flash" and base_tier == "swift":
                _clear_sticky_failover()
                consecutive_dup_steps = 0
                consecutive_tool_errors = 0
                recent_call_sigs.clear()
                recent_step_error_sigs.clear()
                next_tc = _next_tool_choice_for(
                    base_short_name, state.get("active_tool_choice") or tool_choice
                )
                trajectory.record_error(
                    step=state["step"],
                    model=active_fid_cur,
                    error_type=f"deescalate:flash_{reason}",
                    message=f"v-flash hit {reason} -> returning to {base_model_id} before escalating to v-pro",
                )
                return {
                    "active_model_id": base_model_id,
                    "active_short_name": base_short_name,
                    "reasoning_override": base_reasoning,
                    "active_tool_choice": next_tc,
                    "max_tokens_override": max_tokens,
                }
            return _try_escalate(
                state,
                reason,
                state["step"],
                target_override=target_override,
                temporary=(not is_gui_desktop),
            )

        next_step = state["step"] + 1
        repeat_stop = False
        if not finished:
            if audit_patching_active and non_finish_calls > 0:
                audit_patching_steps += 1
                if audit_patching_steps >= _AUDIT_PATCHING_MAX_STEPS:
                    audit_patching_active = False
                    audit_patching_steps = 0
            if non_finish_calls > 0:
                if non_finish_errors == non_finish_calls:
                    consecutive_tool_errors += 1
                    if consecutive_tool_errors >= _CONSECUTIVE_TOOL_ERRORS_ESCALATE:
                        esc = _recover_from_flash_or_escalate("consecutive_tool_errors")
                        if esc:
                            esc_updates.update(esc)
                else:
                    consecutive_tool_errors = 0

                recent_step_error_sigs.append(step_error_sig)
                if len(recent_step_error_sigs) > 6:
                    del recent_step_error_sigs[:-6]
                if (
                    step_error_sig is not None
                    and not esc_updates
                    and recent_step_error_sigs.count(step_error_sig) >= _REPEATED_ERROR_SIG_ESCALATE
                ):
                    esc = _recover_from_flash_or_escalate("repeated_error", target_override="low")
                    if esc:
                        esc_updates.update(esc)
                    recent_step_error_sigs.clear()
                    if last_tool_msg is not None:
                        _inject_notice(
                            "\n[System notice: Repeated identical error detected (3x). Step back and inspect "
                            "the actual route, HTML form/JS, or error root cause instead of retrying the same pattern.]",
                        )

            gui_made_progress = gui_act_called and any_gui_screen_changed
            if gui_act_called:
                if any_gui_screen_changed:
                    consecutive_unchanged_gui_steps = 0
                    recent_unchanged_gui_pts.clear()
                elif all_gui_screen_unchanged:
                    consecutive_unchanged_gui_steps += 1
                    near_dup_click = False
                    if step_gui_click_pt is not None:
                        near_dup_click = any(
                            abs(step_gui_click_pt[0] - px) <= _GUI_NEAR_CLICK_RADIUS_PX
                            and abs(step_gui_click_pt[1] - py) <= _GUI_NEAR_CLICK_RADIUS_PX
                            for px, py in recent_unchanged_gui_pts
                        )
                        recent_unchanged_gui_pts.append(step_gui_click_pt)
                        if len(recent_unchanged_gui_pts) > 6:
                            del recent_unchanged_gui_pts[:-6]
                    if consecutive_unchanged_gui_steps >= 2 or near_dup_click:
                        esc = _try_escalate(
                            state,
                            "gui_no_screen_change",
                            state["step"],
                            temporary=is_gui_x11,
                        )
                        if esc:
                            esc_updates.update(esc)

            step_sig = "|".join(sig_parts)
            is_exact_dup = bool(step_sig and step_sig in recent_call_sigs)
            is_abab = bool(step_sig and _is_abab_loop(recent_call_sigs + [step_sig]))
            if gui_made_progress:
                consecutive_dup_steps = 0
            elif is_exact_dup or is_abab:
                consecutive_dup_steps += 1
                if consecutive_dup_steps >= 2 and not is_abab:
                    repeat_stop = True
                elif consecutive_dup_steps >= 3:
                    repeat_stop = True
                elif last_tool_msg is not None:
                    _inject_notice(
                        "\n[System notice: You already ran this exact tool call or alternating loop. Do NOT repeat "
                        "identical commands/clicks; either change your approach/coordinates to fix remaining issues, "
                        "or if outputs are written and verified, call finish immediately.]",
                    )
                    if is_gui:
                        esc = _try_escalate(
                            state,
                            "gui_abab_loop" if is_abab else "duplicate_call",
                            state["step"],
                            temporary=is_gui_x11,
                        )
                    else:
                        esc = _recover_from_flash_or_escalate("duplicate_call")
                    if esc:
                        esc_updates.update(esc)
            else:
                consecutive_dup_steps = 0
            if step_sig and not esc_updates:
                recent_call_sigs.append(step_sig)
                if len(recent_call_sigs) > 8:
                    del recent_call_sigs[:-8]

            # Calibrated de-escalation hysteresis:
            # - gui_desktop: NEVER de-escalates (stays pinned to v-pro(low)).
            # - gui_x11: NEVER counts gui_screenshot as progress; requires >=4 consecutive interactive
            #   gui_act progress steps (screen_changed=True & state_changing=True) AND stays pinned
            #   once escalated twice (gui_pinned_pro).
            # - non-GUI: de-escalate only if temporary escalation was requested.
            active_fid_now = esc_updates.get("active_model_id") or state.get("active_model_id") or full_model_id
            if (
                not repeat_stop
                and not esc_updates
                and deescalate_after_progress
                and not gui_pinned_pro
                and not is_gui_desktop
                and not audit_patching_active
                and active_fid_now != base_model_id
            ):
                if is_gui_x11:
                    if gui_act_called:
                        if any_gui_interactive_progress and non_finish_errors == 0 and not is_exact_dup and not is_abab:
                            gui_interactive_progress_steps += 1
                            if gui_interactive_progress_steps >= _GUI_X11_DEESCALATE_PROGRESS_STEPS:
                                deesc = _deescalate_to_base(state, "gui_unstuck", state["step"])
                                if deesc:
                                    esc_updates.update(deesc)
                        else:
                            gui_interactive_progress_steps = 0
                    elif gui_screenshot_called:
                        # NEVER count gui_screenshot as progress!
                        pass
                    elif non_finish_errors > 0 or is_exact_dup or is_abab:
                        gui_interactive_progress_steps = 0
                else:
                    if (
                        non_finish_calls > 0
                        and non_finish_errors == 0
                        and step_error_sig is None
                        and not is_exact_dup
                        and not is_abab
                    ):
                        pro_progress_steps += 1
                        if pro_progress_steps >= _NON_GUI_DEESCALATE_PROGRESS_STEPS:
                            deesc = _deescalate_to_base(state, "pro_unstuck", state["step"])
                            if deesc:
                                esc_updates.update(deesc)
                    elif non_finish_errors > 0 or is_exact_dup or is_abab:
                        pro_progress_steps = 0

        if not finished and not repeat_stop and effective_escalation_model is not None and not esc_updates:
            active_fid_now = state.get("active_model_id") or full_model_id
            if active_fid_now != effective_escalation_model[0]:
                elapsed_now = time.monotonic() - started_at
                budget_reason: str | None = None
                if escalate_after_steps is not None and next_step >= escalate_after_steps:
                    budget_reason = "step_budget"
                elif escalate_after_sec is not None and elapsed_now >= escalate_after_sec:
                    budget_reason = "time_budget"
                if budget_reason is not None:
                    esc = _try_escalate(state, budget_reason, state["step"], target_override="low")
                    if esc:
                        esc_updates.update(esc)

        if not finished and not repeat_stop and last_tool_msg is not None:
            if gui_stuck_alt_left_hint:
                _inject_notice(
                    "\n[GUI hint: Alt+Left had no effect — this page/PDF likely opened in a new browser tab. "
                    "Click the original app tab in the top tab bar (y~18-24) or use navigate(url=...) instead.]",
                )
            elif gui_stuck_scroll_hint:
                _inject_notice(
                    "\n[GUI hint: Scroll/PageDown had no effect — either the PDF/page has only 1 page "
                    "(check '1 / 1' in toolbar) or the document pane is unfocused. Click once inside the "
                    "white document body (e.g. x=640, y=400) before scrolling, or read via "
                    "gui_screenshot(crop=..., grid=false) and return to the app.]",
                )
            if gui_clipboard_copy_hint:
                _inject_notice(
                    "\n[GUI hint: On gui_desktop, Chromium's clipboard is isolated inside the desktop container "
                    "and cannot be read from run_shell. Do NOT repeat ctrl+a/ctrl+c to extract text from web pages "
                    "or PDFs — read directly via gui_screenshot(crop=[x1,y1,x2,y2], grid=false) and transcribe key "
                    "facts to /tmp/facts.md.]",
                )
            if vision_boost_notice or any_needs_transcribe:
                _inject_notice(
                    "\n[System notice: Image loaded — transcribe ALL text, dates, numbers, and checkmarks/crosses "
                    "from this image into your reply or /tmp/facts.md right now before running other commands, "
                    "as images are dropped from context after 2 turns.]",
                )
            if audit_vision_reminder:
                _inject_notice(
                    f"\n[System notice: Audit vision check {audit_vision_crops_used}/{_MAX_AUDIT_VISION_CROPS} — "
                    "verify digit-vs-words ('Bằng chữ') and arithmetic totals consistency before changing any already-matching amount.]",
                )
            if same_image_loop_warning:
                _inject_notice(
                    "\n[System notice: You already viewed this same image 3+ times. Stop re-viewing/cropping it; "
                    "transcribe the values you have to /tmp/facts.md, run your calculation, and proceed.]",
                )
            elif tmp_many_images_warning:
                _inject_notice(
                    "\n[System notice: You have viewed >6 distinct /tmp/ images. For remaining multi-page PDFs or image sets, "
                    "use inspect_pdf(page_filter=...) or view_image(paths=[...]) contact-sheet montages to save steps, and persist extracted facts to /tmp/facts.md.]",
                )
            remaining = time_budget_sec - (time.monotonic() - started_at)
            if remaining <= 45 and not warned_45:
                warned_45 = True
                warned_90 = True
                warned_180 = True
                _inject_notice(
                    f"\n[System notice: URGENT — ~{max(0, int(remaining))}s remaining! Stop ALL new exploration. "
                    "Verify existing output files/live state immediately (NEVER perform irreversible Approve/Reject/POST/email "
                    "actions without verifying target status and selected dropdown/reason value, even when time is almost up) "
                    "and call finish(summary) NOW before timeout. If all target items are already updated and required "
                    "/app/output/* files match live state, stop re-checking and call finish(summary) immediately.]",
                )
            elif remaining <= 90 and not warned_90:
                warned_90 = True
                warned_180 = True
                _inject_notice(
                    f"\n[System notice: ~{max(0, int(remaining))}s remaining! Stop exploring new files/pages — "
                    "write all required output files and complete ONLY verified live mutations NOW "
                    "(NEVER perform irreversible Approve/Reject/POST/email actions without first verifying target status "
                    "and selected dropdown/reason value, even when short on time), verify them, and call finish(summary). "
                    "If all target items are already updated and required /app/output/* files match live state, "
                    "stop re-checking and call finish(summary) immediately.]",
                )
            elif remaining <= 180 and not warned_180:
                warned_180 = True
                _inject_notice(
                    f"\n[System notice: ~{max(0, int(remaining))}s remaining. Wrap up remaining inspections, "
                    "finalize calculations/actions, and begin writing and verifying required outputs.]",
                )
            if max_steps is not None:
                steps_left = max_steps - next_step
                if steps_left in (1, 2, 3):
                    _inject_notice(
                        f"\n[System notice: {steps_left} step(s) remaining; finalize and verify outputs then call finish.]",
                    )

        # Record worker's tool results FIRST so they attach to the worker's LLM step,
        # then record any Layer-2 Critic LLM call(s) with their response_id in trajectory.json.
        trajectory.record_tool_results(log_results)
        for c_log in pending_critic_logs:
            trajectory.record_llm_step(
                step=int(c_log["step"]),
                model=str(c_log["model"]),
                response_id=c_log.get("response_id"),
                finish_reason=c_log.get("finish_reason"),
                usage=c_log.get("usage"),
                content=c_log.get("content"),
                reasoning_content=c_log.get("reasoning_content"),
                tool_calls=[],
            )

        updates: dict[str, Any] = {
            **esc_updates,
            "messages": messages,
            "step": next_step,
            "total_prompt_tokens": state["total_prompt_tokens"] + critic_prompt_tokens_added,
            "total_completion_tokens": state["total_completion_tokens"] + critic_comp_tokens_added,
        }
        if finished:
            trajectory.set_stop_reason("finish_tool")
            updates["done"] = True
            updates["stop_reason"] = "finish_tool"
        elif repeat_stop:
            trajectory.set_stop_reason("repeat_loop")
            updates["done"] = True
            updates["stop_reason"] = "repeat_loop"
        elif max_steps is not None and next_step >= max_steps:
            trajectory.set_stop_reason("max_steps")
            updates["done"] = True
            updates["stop_reason"] = "max_steps"
        return updates

    return _AgentLoop(compact_context, call_llm, execute_tools, max_steps=max_steps)
