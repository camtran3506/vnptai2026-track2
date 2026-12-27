"""Stage 3A: Interactive Multi-Model Tool-Calling CodeAct Executor (ST-OSV v2).

Routes routine turns to `ModelTier.FLASH` (`thinking=False`, dynamically overflowing to
`ModelTier.SWIFT` via `LLMGateway.pick_available_tier`) and reserves `ModelTier.PRO`
(`reasoning_effort="low"`, `"medium"` on Critic patch rounds when >= 200s remain) for
high-leverage escalation turns:
  - Turn 1 of a Critic patch round (`prior_defects` non-empty).
  - Escalation after `consecutive_errors >= 2` (counter reset after the Pro turn).
  - Escalation if a fast model hits `finish_reason == "length"` without tool calls or
    fails `finish()` validation twice in a row.

Uses OpenAI tool calling (`parallel_tool_calls=False`; `tool_choice="required"` on a fast
turn immediately following plain-text non-tool output):
  - `run_python(code, purpose)`: AST-validated Python 3.12 stdlib execution inside the
    container (`PYTHONPATH=/tmp/work python3 /tmp/work/step_N.py`, timeout <= 90s).
    Blocks direct writes to read-only input dirs and `/app/output/`, and blocks live
    mutating HTTP requests during staging.
  - `delegate_flash_script(task_spec, context)`: delegates heavy script generation or
    large-context extraction to `ModelTier.FLASH` (`thinking=False`, 8192).
  - `inspect_image(container_path, question)`: downloads container image, enhances via
    host Pillow, runs `ModelTier.SWIFT` (+ `ModelTier.FLASH` Dual-Read consensus for
    numbers/stamps/handwriting/dates), returning structured JSON (no base64 leaks).
  - `finish(summary)`: validates candidate outputs under `/tmp/work/candidate_output/`
    and `/tmp/work/staged_mutations.json`, snapshots `/tmp/work/best_candidate/`, and
    persists `work_dir / "code_session_notes.txt"` + `work_dir / "explore_summary.txt"`.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import re
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment

from st_osv.governor import LLMGateway
from st_osv.ocr import ocr_image_async, render_pdf_pages_async
from st_osv.types import (
    CaseDossier,
    DecisionContract,
    ExecutionResult,
    LLMResponse,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)

WORK_ROOT = "/tmp/work"
CANDIDATE_OUTPUT_DIR = "/tmp/work/candidate_output"
BEST_CANDIDATE_DIR = "/tmp/work/best_candidate"
STAGED_MUTATIONS_PATH = "/tmp/work/staged_mutations.json"
EXPLORE_SUMMARY_FILENAME = "explore_summary.txt"
SESSION_NOTES_FILENAME = "code_session_notes.txt"
FINAL_SOLUTION_CODE_FILENAME = "final_solution_code.py"

MAX_TURNS = 16
MIN_REMAINING_SECONDS = 105.0
STEP_EXEC_TIMEOUT_SEC = 90
MAX_TOOL_RESULT_CHARS = 5000
COMPACTED_TOOL_RESULT_CHARS = 600
KEEP_FULL_TOOL_RESULTS = 2
COMPACTED_TOOL_CALL_CODE_CHARS = 300

MAX_EXTRACTED_TEXT_CHARS = 40000
MAX_INSTRUCTION_CHARS = 12000
MAX_SESSION_NOTES_CHARS = 16000
MAX_FINAL_CODE_CHARS = 14000
MAX_PRIOR_NOTES_CHARS = 6000
MAX_DELEGATE_CONTEXT_CHARS = 30000
MAX_STDOUT_SUMMARY_CHARS = 3800

PRO_MAX_TOKENS = 8192
FLASH_MAX_TOKENS = 8192
SWIFT_MAX_TOKENS = 2048
SWIFT_ORCH_MAX_TOKENS = 8192

# Third-party libraries guaranteed absent in vnptaihackathon/track2-env-base.
FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "bs4",
        "beautifulsoup4",
        "docx",
        "fitz",
        "httpx",
        "lxml",
        "numpy",
        "openpyxl",
        "pandas",
        "pdfminer",
        "pdfplumber",
        "PIL",
        "Pillow",
        "pypdf",
        "PyPDF2",
        "requests",
        "scipy",
        "xlrd",
        "xlwt",
        "yaml",
    }
)

PROTECTED_WRITE_PREFIXES: tuple[str, ...] = (
    "/app/files",
    "/app/logs",
    "/app/du_lieu_cu",
    "/app/output",
)

VALID_MUTATION_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})

_NON_FILE_SPEC_TYPES: frozenset[str] = frozenset(
    {"web_mutation", "mutation", "http_mutation", "gui", "gui_action", "db_check"}
)

_FILENAME_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,8}$")
_FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_CURL_MUTATE_RE = re.compile(
    r"\bcurl\b[^\n]*?(?:-X\s*|--request\s+)(?:POST|PUT|PATCH|DELETE)\b"
    r"|\bcurl\b[^\n]*?(?:\s-d\s|--data\b|--data-raw\b|--data-urlencode\b|--data-binary\b|--form\b|\s-F\s)",
    re.IGNORECASE,
)
_CURL_MUTATE_DOTALL_RE = re.compile(
    r"\bcurl\b.*?(?:-X\s*|--request\s+)(?:POST|PUT|PATCH|DELETE)\b"
    r"|\bcurl\b.*?(?:\s-d\s|--data\b|--data-raw\b|--data-urlencode\b|--data-binary\b|--form\b|\s-F\s)",
    re.IGNORECASE | re.DOTALL,
)
_CURL_MUTATE_FLAGS: frozenset[str] = frozenset(
    {"-d", "--data", "--data-raw", "--data-urlencode", "--data-binary", "--form", "-F"}
)
_COMPACTED_STUB_MARKERS: tuple[str, ...] = (
    "[compacted step code:",
    "<OMITTED_PREVIOUS_STEP_CODE",
)
_DUAL_READ_KEYWORDS_RE = re.compile(
    r"(?:number|amount|total|sum|price|vnd|money|tiền|tổng|số|hóa đơn|invoice|receipt|"
    r"date|ngày|stamp|dấu|handwrit|chữ viết tay|code|mã|qty|quantity|tax|thuế|vat|"
    r"phone|sđt|id|serial|check)",
    re.IGNORECASE,
)

_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a Python 3.12 stdlib script inside the task container with "
                "PYTHONPATH=/tmp/work (so `import kit_helpers` is available on CLI/HTTP tasks). "
                "Returns stdout/stderr plus current /tmp/work/candidate_output listing and "
                "staged_mutations.json validation status."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Self-contained Python 3.12 stdlib code to execute.",
                    },
                    "purpose": {
                        "type": "string",
                        "description": "Short description of what this step inspects, computes, or writes.",
                    },
                },
                "required": ["code", "purpose"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_flash_script",
            "description": (
                "Delegate a heavy (>100-line) Python 3.12 stdlib script generation or large-context "
                "extraction (>25k chars) to v-flash. Returns the generated script/result for review "
                "before running via run_python."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_spec": {
                        "type": "string",
                        "description": "Exact specification of the script or extraction to produce.",
                    },
                    "context": {
                        "type": "string",
                        "description": "Relevant file paths, schemas, sample rows, or source text.",
                    },
                },
                "required": ["task_spec", "context"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image",
            "description": (
                "Inspect an image file inside the container using vision (v-swift, plus v-flash "
                "Dual-Read consensus for numbers, amounts, dates, codes, stamps, or handwriting)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "container_path": {
                        "type": "string",
                        "description": "Absolute path to the image inside the container (e.g. /app/files/inv.png).",
                    },
                    "question": {
                        "type": "string",
                        "description": "Specific question or fields to extract from the image.",
                    },
                },
                "required": ["container_path", "question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Validate /tmp/work/candidate_output/ and /tmp/work/staged_mutations.json and complete "
                "Stage 3A. If validation reports any missing or malformed outputs, fix them and call "
                "finish again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": (
                            "Concise summary of outputs produced, verified counts, staged mutations, "
                            "and any cross-period boundary rows / secondary-table totals (refunds, "
                            "returns, adjustments, amendments) so Stage 4 Critic can audit them."
                        ),
                    },
                },
                "required": ["summary"],
            },
        },
    },
]

_KIT_HELPERS_CHEATSHEET = """\
`import kit_helpers` (available on PYTHONPATH=/tmp/work, 100% Python 3.12 stdlib):
- `read_xlsx(path, sheet=None)` -> `{sheet_name: rows}` (or single sheet rows), sparse-safe OOXML.
- `write_xlsx_cells(src_path, dst_path, sheet, updates, recalc=True)` -> preserves untouched sheets/styles/rels, clears `<v>` for `<f>` formulas.
- `read_pdf(path, layout=True)` -> UTF-8 text via `pdftotext`.
- `read_session(path="/app/.session")` -> stripped `session=...` cookie string.
- `http_get(url, cookie=None, timeout=20, headers=None)` -> `{"status", "url", "headers", "body"}`.
- `parse_html(html_text, base_url="")` -> `{"text", "links", "tables", "forms", "attachments"}` (preserves EXACT URL case! Each form includes `resolved_action`, `method`, `enctype`, `fields`, `default_body`, and `required_fields`).
- `build_form_mutation(form, overrides=None, *, description="", verify_url=None, verify_contains=None, verify_not_contains=None)` -> builds a validated `staged_mutations.json` entry directly from a `parse_html` form dict (preserving exact `resolved_action`, hidden fields, `<select>` defaults, and checking `required_fields`).
- `norm_phone(s)`, `parse_vnd(s)`, `check_mojibake(text)` -> normalization & encoding diagnostics.
- `save_json(path, obj)`, `save_csv(path, headers, rows)` -> UTF-8 writers (create parent dirs).
NOTE: NEVER call `kit_helpers.http_post(...)` during Stage 3A — stage mutations to `/tmp/work/staged_mutations.json` instead!"""

_SYSTEM_PROMPT = """\
You are an expert interactive Python 3.12 automation engineer running Stage 3A (CodeAct dry-run) inside an isolated Linux container.

WORKFLOW:
Use the provided tools step-by-step (one tool call per turn):
1. Combine initial inspection (list pages, headers, sample rows, one detail page, secondary/adjustment tables) into 1–2 `run_python` calls rather than 6 tiny turns (and use `inspect_image` for images/scanned pages). Read Vietnamese emails, tickets, adjustments, and notes directly by printing them — NEVER rely on fragile regexes for Vietnamese prose!
2. Target writing candidate files by turn 7–8 so Stage 4 Critic has plenty of time to verify!
3. Use `delegate_flash_script` when you need a heavy >100-line script or bulk extraction over large text.
4. For bulk datasets/calculations, inspect ALL edge cases before finishing (refund cutoffs, tie-breakers, adjustments, ledger rows, duplicate/canceled items, UTC+7 dates, integer VND math, and decoded Vietnamese text checked with `check_mojibake`).
   **CROSS-PERIOD SECONDARY RECORDS (CRITICAL)**: NEVER write `if parent_id not in target_period_ids: continue` when processing secondary tables (refunds, returns, credit notes, adjustments, amendments, approvals). Always iterate ALL rows in secondary tables and check BOTH the parent record's date AND the secondary record's own creation/approval date against any cutoff / close-day / carry-over / addendum clause in the verbatim policy text. Print a compact cross-period boundary table showing every secondary row where the parent date and secondary date fall in different periods (or past the close-day).
   **CLAUSE SCOPING**: When applying any exclusion rule (e.g., internal accounts, gifts, shipping, test records), double-check WHICH exact questions/metrics the clause governs — never apply a report-specific exclusion globally to other totals.
5. Write ALL output files strictly under `/tmp/work/candidate_output/`. Stage 4 `atomic_commit` automatically copies `/tmp/work/candidate_output/` to `/app/output/` and executes `/tmp/work/staged_mutations.json` AFTER verification — NEVER copy directly to `/app/output/` or run live `curl -X POST` in Stage 3A!
6. For `HTTP_WEB` mutations: ALWAYS inspect the actual `<form>` (`resolved_action`, `method`, `enctype`, `default_body`, `required_fields`, and ALL form controls: `hidden`, `select` options/selected values, `checkbox`/`radio`, `textarea`, and `submit` button `name`/`value`) via `kit_helpers.parse_html` (or actual JS/API routes for SPA apps — NEVER guess POST URLs or field names!). Preserve EXACT URL case (e.g. `M-302` != `m-302`), prefer `kit_helpers.build_form_mutation(form, overrides, ...)` for HTML forms, ALWAYS pass `body` as a JSON object (`dict`) for form/JSON payloads (never hand-concatenated unencoded strings), and write a JSON array to `/tmp/work/staged_mutations.json`:
   {"url": "http://...", "method": "POST", "content_type": "application/x-www-form-urlencoded" | "application/json", "body": {...}, "description": "...", "verify_url": "http://...", "verify_contains": ["..."], "verify_not_contains": ["..."]}
   (`verify_url`, `verify_contains`, and `verify_not_contains` are optional; ONLY populate `verify_contains` with strings whose exact format you verified on that specific GET endpoint — never guess Vietnamese labels on JSON APIs or check `/api/v1/mails` inbox for an `/api/v1/outbox` POST.)
7. Call `finish(summary)` only after printing verification counts, inspecting decoded sample rows, including any cross-period boundary rows / secondary-table totals in `summary`, and double-checking every requirement from the instruction.

STRICT CONTAINER & SAFETY RULES:
- Python 3.12 STDLIB ONLY (plus `import kit_helpers` and CLI tools `pdftotext`, `libreoffice`, `curl`, `jq`). NO `openpyxl`, `pandas`, `PIL`, `pypdf`, `bs4`, `requests`, `httpx`, `lxml`, `yaml`, `numpy`, `scipy`, `python-docx`, `xlrd`.
- NEVER modify, move, or delete `/app/files`, `/app/logs`, `/app/du_lieu_cu`, or write directly to `/app/output/`.
- NEVER send live `POST`/`PUT`/`PATCH`/`DELETE` HTTP requests (no `http_post`, no `curl -X POST`, no `urllib.request.Request(..., data=...)` / `method='POST'`). Stage mutations in `/tmp/work/staged_mutations.json`.
- NO silent `try/except` fallbacks returning `"KHONG_DU_DU_LIEU"`, `0`, `null`, or `[]` on errors — fail loudly and fix the root cause.
- Money (VND): use integer arithmetic or `decimal.Decimal` (`ROUND_HALF_UP`).
- Legacy Vietnamese encodings (`TCVN3`/`VNI`/`VISCII`/`CP1258`): parse exact mapping tables from PDFs/files and verify decoded strings with `kit_helpers.check_mojibake`.
- Timezone: use `datetime.timezone(datetime.timedelta(hours=7))` for `UTC+7`.
- Never print secrets or API keys.
"""


def _truncate_text(text: str, max_chars: int, *, keep_tail: bool = False) -> str:
    """Truncate text cleanly while staying within max_chars."""
    if len(text) <= max_chars:
        return text
    marker = "\n...[truncated]...\n"
    budget = max(0, max_chars - len(marker))
    if keep_tail:
        head = budget // 4
        tail = budget - head
        if head > 0:
            return text[:head] + marker + text[-tail:]
        return marker.lstrip() + text[-budget:]
    return text[:budget] + marker


def _head_tail(text: str, max_chars: int) -> str:
    """Keep head and tail of text when truncating tool outputs."""
    if len(text) <= max_chars:
        return text
    marker = "\n...[truncated]...\n"
    budget = max(0, max_chars - len(marker))
    head = budget // 2
    tail = budget - head
    return text[:head] + marker + text[-tail:]


def _redact_secrets(text: str, api_key: str | None) -> str:
    """Redact known gateway API key and Bearer tokens from output text."""
    result = text
    if api_key and len(api_key) >= 6:
        result = result.replace(api_key, "[REDACTED]")
    result = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{12,}", r"\1[REDACTED]", result)
    return result


def _strip_json_wrapper(raw: str) -> dict[str, Any] | None:
    """Try to parse a JSON object directly or from a ```json fenced block."""
    text = raw.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    for match in _FENCED_BLOCK_RE.finditer(text):
        lang = match.group(1).strip().lower()
        body = match.group(2).strip()
        if lang in ("json", "") and body.startswith("{"):
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def _looks_like_python(text: str) -> bool:
    """Heuristic check for raw Python source code."""
    markers = (
        "#!/usr/bin/env python",
        "#!/usr/bin/python",
        "import ",
        "from ",
        "def ",
        "class ",
        "with open(",
        "if __name__",
        "print(",
    )
    stripped = text.lstrip()
    if not stripped:
        return False
    if any(stripped.startswith(m) for m in markers):
        return True
    if "\nimport " in stripped or "\nfrom " in stripped or "\ndef " in stripped:
        return True
    return False


def extract_python_script(content: str) -> tuple[str, str]:
    """Extract Python script source and optional notes from an LLM response.

    Supports:
    1. Fenced ```python / ```py / ```python3 blocks (preferred; picks the longest block).
    2. Strict JSON payload: {"script": "...", "notes": "..."} (or fenced ```json).
    3. Generic fenced block that looks like Python.
    4. Raw Python source code.
    """
    if not content or not content.strip():
        return "", ""

    python_blocks: list[str] = []
    generic_blocks: list[str] = []
    for match in _FENCED_BLOCK_RE.finditer(content):
        lang = match.group(1).strip().lower()
        body = match.group(2).strip()
        if not body:
            continue
        if lang in ("python", "py", "python3"):
            python_blocks.append(body)
        elif lang == "" and _looks_like_python(body):
            generic_blocks.append(body)

    if python_blocks:
        return max(python_blocks, key=len) + "\n", ""

    parsed = _strip_json_wrapper(content)
    if parsed is not None:
        script_val = parsed.get("script")
        if not isinstance(script_val, str) or not script_val.strip():
            alt = parsed.get("code")
            if isinstance(alt, str) and alt.strip():
                script_val = alt
        notes_val = parsed.get("notes", "")
        notes = notes_val.strip() if isinstance(notes_val, str) else ""
        if isinstance(script_val, str) and script_val.strip():
            return script_val.strip() + "\n", notes

    if generic_blocks:
        return max(generic_blocks, key=len) + "\n", ""

    stripped = content.strip()
    if _looks_like_python(stripped):
        return stripped + "\n", ""

    return "", ""


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_protected_path(path_str: str) -> bool:
    norm = path_str.strip()
    for prefix in PROTECTED_WRITE_PREFIXES:
        if norm == prefix or norm.startswith(prefix + "/"):
            return True
    return False


def _call_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _validate_script_ast(script: str, filename: str = "/tmp/work/step.py") -> list[str]:
    """Validate syntax, disallow third-party packages, protected writes, and live HTTP mutations."""
    errors: list[str] = []
    if any(marker in script for marker in _COMPACTED_STUB_MARKERS):
        errors.append(
            "Blocked compacted-history placeholder in run_python code. "
            "Write complete, executable Python 3.12 code instead of copying history omission markers."
        )
        return errors

    try:
        tree = ast.parse(script, filename=filename)
    except SyntaxError as exc:
        loc = f"line {exc.lineno}, col {exc.offset}" if exc.lineno is not None else "unknown location"
        errors.append(f"Python syntax error in {filename} ({loc}): {exc.msg}")
        return errors

    if not tree.body or all(isinstance(stmt, ast.Pass) for stmt in tree.body):
        errors.append(
            "Blocked empty or comment-only Python script. "
            "Write executable Python 3.12 statements to inspect data, compute results, or stage outputs."
        )
        return errors

    forbidden_found: set[str] = set()
    protected_writes: set[str] = set()
    http_mutations: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in FORBIDDEN_IMPORTS:
                    forbidden_found.add(top)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                top = node.module.split(".", 1)[0]
                if top in FORBIDDEN_IMPORTS:
                    forbidden_found.add(top)
        elif isinstance(node, (ast.List, ast.Tuple)):
            str_elems = [
                e.value.strip()
                for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            if any(el == "curl" or el.endswith("/curl") for el in str_elems):
                has_data_flag = any(
                    el in _CURL_MUTATE_FLAGS
                    or el.startswith(("--data=", "--data-raw=", "--data-urlencode=", "--data-binary=", "--form=", "-F"))
                    or (len(el) > 2 and el.startswith("-d"))
                    for el in str_elems
                )
                has_method_flag = False
                for idx, el in enumerate(str_elems):
                    if el in ("-X", "--request") and idx + 1 < len(str_elems):
                        if str_elems[idx + 1].upper() in VALID_MUTATION_METHODS:
                            has_method_flag = True
                            break
                    elif el.startswith("-X") and el[2:].upper() in VALID_MUTATION_METHODS:
                        has_method_flag = True
                        break
                    elif el.startswith("--request=") and el.split("=", 1)[1].upper() in VALID_MUTATION_METHODS:
                        has_method_flag = True
                        break
                if has_data_flag or has_method_flag:
                    http_mutations.add("subprocess curl HTTP mutation (POST/PUT/PATCH/DELETE/-d/-F) is forbidden during staging")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "curl" in node.value.lower() and _CURL_MUTATE_DOTALL_RE.search(node.value):
                http_mutations.add("curl HTTP mutation command string is forbidden during staging")
        elif isinstance(node, ast.Call):
            cname = _call_name(node.func)

            # Block live HTTP mutations during Stage 3A dry-run staging.
            if cname == "http_post":
                http_mutations.add("http_post() call is forbidden during staging")

            for kw in node.keywords:
                if kw.arg == "method":
                    mval = _const_str(kw.value)
                    if mval and mval.upper() in VALID_MUTATION_METHODS:
                        http_mutations.add(f"method={mval!r} call is forbidden during staging")

            if cname == "Request":
                # urllib.request.Request(url, data=...) sends POST implicitly when data is non-None.
                if len(node.args) >= 2 and not (
                    isinstance(node.args[1], ast.Constant) and node.args[1].value is None
                ):
                    http_mutations.add("urllib.request.Request(..., data=...) sends live POST")
                for kw in node.keywords:
                    if kw.arg == "data" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is None
                    ):
                        http_mutations.add("urllib.request.Request(..., data=...) sends live POST")
            elif cname == "request" and node.args:
                mval = _const_str(node.args[0])
                if mval and mval.upper() in VALID_MUTATION_METHODS:
                    http_mutations.add(f".request({mval!r}, ...) is forbidden during staging")

            # Block direct writes to protected input directories and /app/output/.
            if cname == "open" and node.args:
                target = _const_str(node.args[0])
                mode = _const_str(node.args[1]) if len(node.args) >= 2 else None
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode = _const_str(kw.value)
                if target and _is_protected_path(target) and mode:
                    if any(ch in mode for ch in ("w", "a", "x", "+")):
                        protected_writes.add(f"open({target!r}, {mode!r})")
            elif cname in ("save_json", "save_csv") and node.args:
                target = _const_str(node.args[0])
                if target and _is_protected_path(target):
                    protected_writes.add(f"{cname}({target!r})")
            elif cname == "write_xlsx_cells" and len(node.args) >= 2:
                dst = _const_str(node.args[1])
                if dst and _is_protected_path(dst):
                    protected_writes.add(f"write_xlsx_cells(..., {dst!r})")
            elif cname in ("write_text", "write_bytes", "unlink", "rmdir", "mkdir"):
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Call):
                    if _call_name(node.func.value.func) == "Path" and node.func.value.args:
                        target = _const_str(node.func.value.args[0])
                        if target and _is_protected_path(target):
                            protected_writes.add(f"Path({target!r}).{cname}()")
            elif cname in ("remove", "unlink", "rmdir", "makedirs", "mkdir", "rmtree") and node.args:
                target = _const_str(node.args[0])
                if target and _is_protected_path(target):
                    protected_writes.add(f"{cname}({target!r})")
            elif cname in ("copy", "copy2", "copyfile", "move", "rename", "replace") and len(node.args) >= 2:
                src = _const_str(node.args[0])
                dst = _const_str(node.args[1])
                if dst and _is_protected_path(dst):
                    protected_writes.add(f"{cname}(..., {dst!r})")
                if cname in ("move", "rename", "replace") and src and _is_protected_path(src):
                    protected_writes.add(f"{cname}({src!r}, ...)")

    if forbidden_found:
        pkgs = ", ".join(sorted(forbidden_found))
        errors.append(
            f"Forbidden non-stdlib import(s) detected ({pkgs}). "
            "Task container has Python 3.12 stdlib only (plus kit_helpers)."
        )
    if protected_writes:
        items = "; ".join(sorted(protected_writes))
        errors.append(
            f"Blocked direct write/delete targeting protected path(s): {items}. "
            f"Write all outputs strictly under {CANDIDATE_OUTPUT_DIR}/."
        )
    if http_mutations:
        items = "; ".join(sorted(http_mutations))
        errors.append(
            f"Blocked live HTTP mutation during staging: {items}. "
            f"Write intended mutations as JSON entries to {STAGED_MUTATIONS_PATH} instead."
        )
    if _CURL_MUTATE_RE.search(script):
        errors.append(
            "Blocked live curl HTTP mutation (POST/PUT/PATCH/DELETE/-d/--data/-F). "
            f"Stage mutations in {STAGED_MUTATIONS_PATH} instead."
        )
    # Catch obvious literal write redirects or mutating shell strings targeting protected paths.
    for prefix in PROTECTED_WRITE_PREFIXES:
        if re.search(rf"(?:>|tee\s+|cp\s+[^\n]*\s+|mv\s+[^\n]*\s+|rm\s+[^\n]*){re.escape(prefix)}(?:/|\s|['\"]|$)", script):
            errors.append(
                f"Blocked shell command writing/modifying protected path {prefix}. "
                f"Write outputs strictly under {CANDIDATE_OUTPUT_DIR}/."
            )
            break

    return errors


def _validate_staged_mutations_payload(payload: Any) -> tuple[bool, list[str], int]:
    """Validate schema of parsed staged_mutations.json payload."""
    if not isinstance(payload, list):
        return False, ["staged_mutations.json must be a JSON array of mutation objects."], 0

    errors: list[str] = []
    for idx, entry in enumerate(payload):
        if not isinstance(entry, dict):
            errors.append(f"staged_mutations[{idx}] must be a JSON object.")
            continue
        url = entry.get("url")
        if not isinstance(url, str) or not url.strip():
            errors.append(f"staged_mutations[{idx}].url must be a non-empty string.")
        elif not (url.startswith("http://") or url.startswith("https://")):
            errors.append(f"staged_mutations[{idx}].url must start with http:// or https://.")

        method = entry.get("method")
        if not isinstance(method, str) or method.upper() not in VALID_MUTATION_METHODS:
            allowed = ", ".join(sorted(VALID_MUTATION_METHODS))
            errors.append(f"staged_mutations[{idx}].method must be one of: {allowed}.")

        if "content_type" in entry and entry["content_type"] is not None:
            if not isinstance(entry["content_type"], str) or not entry["content_type"].strip():
                errors.append(f"staged_mutations[{idx}].content_type must be a non-empty string.")

        if "description" in entry and entry["description"] is not None:
            if not isinstance(entry["description"], str):
                errors.append(f"staged_mutations[{idx}].description must be a string.")

        if "verify_url" in entry and entry["verify_url"] is not None:
            vurl = entry["verify_url"]
            if not isinstance(vurl, str) or not vurl.strip():
                errors.append(f"staged_mutations[{idx}].verify_url must be a non-empty string.")

        for vkey in ("verify_contains", "verify_not_contains"):
            if vkey in entry and entry[vkey] is not None:
                vval = entry[vkey]
                is_valid_str = isinstance(vval, str)
                is_valid_list = isinstance(vval, list) and all(
                    isinstance(item, str) for item in vval
                )
                if not (is_valid_str or is_valid_list):
                    errors.append(
                        f"staged_mutations[{idx}].{vkey} must be a string or list of strings."
                    )

        if "body" not in entry:
            errors.append(f"staged_mutations[{idx}] is missing required field 'body'.")
        else:
            body = entry["body"]
            if not isinstance(body, (str, dict, list, type(None))):
                errors.append(
                    f"staged_mutations[{idx}].body must be a string, object, array, or null."
                )

    return len(errors) == 0, errors, len(payload)


def _extract_expected_outputs(
    output_specs: list[dict[str, Any]], surface: SurfaceMode
) -> tuple[bool, list[str]]:
    """Extract whether candidate files are expected and any explicit relative filenames."""
    if not output_specs:
        return False, []

    expects_any_file = False
    expected_paths: list[str] = []

    for spec in output_specs:
        if not isinstance(spec, dict):
            continue
        spec_type = str(spec.get("type", "")).strip().lower()
        if spec_type in _NON_FILE_SPEC_TYPES:
            continue

        raw_path = ""
        for key in ("path", "output_path", "target_path", "filename", "file", "name"):
            val = spec.get(key)
            if isinstance(val, str) and val.strip():
                raw_path = val.strip()
                break
        low_path = raw_path.lower()
        if (
            low_path.startswith(("n/a", "none", "http://", "https://"))
            or "staged_mutations.json" in low_path
            or "no file" in low_path
        ):
            continue

        expects_any_file = True
        if raw_path.endswith("/"):
            continue
        for key in ("path", "output_path", "target_path", "filename", "file", "name"):
            val = spec.get(key)
            if not isinstance(val, str):
                continue
            raw = val.strip()
            if not raw or raw.startswith("http://") or raw.startswith("https://") or raw.endswith("/"):
                continue
            if raw.startswith("/app/output/"):
                rel = raw[len("/app/output/") :].lstrip("/")
                if rel and rel not in expected_paths:
                    expected_paths.append(rel)
                break
            if raw.startswith(CANDIDATE_OUTPUT_DIR + "/"):
                rel = raw[len(CANDIDATE_OUTPUT_DIR) + 1 :].lstrip("/")
                if rel and rel not in expected_paths:
                    expected_paths.append(rel)
                break
            if _FILENAME_EXT_RE.search(raw):
                rel = raw.lstrip("./")
                if "/" in rel:
                    rel = rel.rsplit("/", 1)[-1]
                if rel and rel not in expected_paths:
                    expected_paths.append(rel)
                break

    if surface == SurfaceMode.CLI_FILES and output_specs:
        expects_any_file = True

    return expects_any_file, expected_paths


def _validate_outputs(
    *,
    surface: SurfaceMode,
    contract: DecisionContract,
    candidate_files: list[dict[str, Any]],
    staged_exists: bool,
    staged_valid: bool,
    staged_errors: list[str],
    staged_count: int,
) -> list[str]:
    """Check candidate outputs and staged mutations against DecisionContract."""
    errors: list[str] = []

    if staged_exists and not staged_valid:
        errors.extend(staged_errors or ["staged_mutations.json is malformed or invalid."])

    if contract.is_read_only_app and staged_exists and staged_valid and staged_count > 0:
        errors.append(
            f"Contract marks app read-only, but staged_mutations.json contains {staged_count} mutation(s)."
        )

    expects_any_file, expected_paths = _extract_expected_outputs(contract.output_specs, surface)
    if expects_any_file and not candidate_files:
        errors.append(
            f"No output files produced in {CANDIDATE_OUTPUT_DIR}/ despite contract output_specs."
        )

    if candidate_files and expected_paths:
        rel_map: dict[str, int] = {}
        base_map: dict[str, int] = {}
        for item in candidate_files:
            rel = str(item.get("path", "")).lstrip("./")
            size = int(item.get("size", 0) or 0)
            rel_map[rel] = size
            base_map[rel.rsplit("/", 1)[-1]] = max(base_map.get(rel.rsplit("/", 1)[-1], -1), size)

        for expected in expected_paths:
            exp_norm = expected.lstrip("./")
            exp_base = exp_norm.rsplit("/", 1)[-1]
            if exp_norm in rel_map:
                if rel_map[exp_norm] <= 0:
                    errors.append(f"Expected output file is empty (0 bytes): {expected}")
            elif exp_base in base_map:
                if base_map[exp_base] <= 0:
                    errors.append(f"Expected output file is empty (0 bytes): {expected}")
            else:
                errors.append(
                    f"Expected output file missing from {CANDIDATE_OUTPUT_DIR}/: {expected}"
                )

    if (
        surface == SurfaceMode.HTTP_WEB
        and not contract.is_read_only_app
        and not candidate_files
        and not (staged_exists and staged_valid and staged_count > 0)
    ):
        errors.append(
            "HTTP_WEB task produced neither candidate output files nor non-empty valid staged_mutations.json."
        )

    return errors


def _compact_json(obj: Any, max_chars: int) -> str:
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    return _truncate_text(text, max_chars)


def _format_extracted_texts(extracted: dict[str, str], budget: int) -> str:
    """Pack verbatim extracted text previews cleanly up to budget (40k chars)."""
    if not extracted:
        return "(none)"
    parts: list[str] = []
    used = 0
    remaining_items = len(extracted)
    for path, content in extracted.items():
        header = f"--- {path} ---\n"
        per_item = max(500, (budget - used) // max(1, remaining_items))
        body = _truncate_text(content, max(300, per_item - len(header)))
        chunk = header + body
        if used + len(chunk) > budget and parts:
            parts.append(f"...[{remaining_items} more extracted file(s) omitted]...")
            break
        parts.append(chunk)
        used += len(chunk) + 2
        remaining_items -= 1
    return "\n\n".join(parts)


async def _upload_script_to(
    environment: BaseEnvironment,
    local_script: Path,
    target_path: str,
    script: str,
    timeout_sec: int,
) -> None:
    """Upload a script via environment.upload_file, falling back to stdin heredoc."""
    import uuid

    await environment.exec(f"mkdir -p {WORK_ROOT}", timeout_sec=min(30, timeout_sec))
    try:
        await environment.upload_file(local_script, target_path)
        return
    except Exception:
        pass

    marker = f"__ST_OSV_EOF_{uuid.uuid4().hex}__"
    while marker in script:
        marker = f"__ST_OSV_EOF_{uuid.uuid4().hex}__"
    cmd = f"cat <<'{marker}' > {target_path}\n{script}\n{marker}\n"
    res = await environment.exec(cmd, timeout_sec=min(30, timeout_sec))
    if res.return_code != 0:
        raise RuntimeError(
            f"Failed to write {target_path} via fallback heredoc (rc={res.return_code}): "
            f"{(res.stderr or '').strip()}"
        )


def _build_inspect_command() -> str:
    """Return a portable base64-encoded Python 3.12 stdlib snippet inspecting candidate outputs."""
    inspector = f"""
import json, os
out_dir = {CANDIDATE_OUTPUT_DIR!r}
staged_path = {STAGED_MUTATIONS_PATH!r}
files = []
if os.path.isdir(out_dir):
    for root, _, names in os.walk(out_dir):
        for name in sorted(names):
            full = os.path.join(root, name)
            if os.path.isfile(full):
                rel = os.path.relpath(full, out_dir)
                files.append({{"path": rel, "size": os.path.getsize(full)}})
files.sort(key=lambda x: x["path"])
staged_exists = os.path.isfile(staged_path)
staged_raw = None
staged_read_err = None
if staged_exists:
    try:
        with open(staged_path, "r", encoding="utf-8") as fh:
            staged_raw = fh.read()
    except Exception as exc:
        staged_read_err = str(exc)
print(json.dumps({{
    "candidate_files": files,
    "staged_exists": staged_exists,
    "staged_raw": staged_raw,
    "staged_read_err": staged_read_err,
}}, ensure_ascii=False))
""".strip()
    encoded = base64.b64encode(inspector.encode("utf-8")).decode("ascii")
    return f"python3 -c 'import base64; exec(base64.b64decode(\"{encoded}\").decode(\"utf-8\"))'"


async def _inspect_outputs(
    environment: BaseEnvironment, timeout_sec: int
) -> tuple[list[dict[str, Any]], bool, bool, list[str], int, str | None]:
    """Inspect candidate_output directory and validate staged_mutations.json."""
    try:
        res = await environment.exec(_build_inspect_command(), timeout_sec=min(30, timeout_sec))
    except Exception as exc:
        return (
            [],
            False,
            True,
            [],
            0,
            f"Output inspection command raised {type(exc).__name__}: {exc}",
        )
    raw_out = (res.stdout or "").strip()
    raw_err = (res.stderr or "").strip()
    if res.return_code != 0:
        detail = _truncate_text(raw_err or raw_out or "no output", 400, keep_tail=True)
        return (
            [],
            False,
            True,
            [],
            0,
            f"Output inspection command failed (rc={res.return_code}): {detail}",
        )
    if not raw_out:
        return [], False, True, [], 0, "Output inspection command returned empty stdout."

    try:
        data = json.loads(raw_out.splitlines()[-1])
    except json.JSONDecodeError as exc:
        detail = _truncate_text(raw_out, 300, keep_tail=True)
        return (
            [],
            False,
            True,
            [],
            0,
            f"Output inspection command returned invalid JSON ({exc.msg}): {detail}",
        )

    candidate_files = data.get("candidate_files")
    if not isinstance(candidate_files, list):
        candidate_files = []

    staged_exists = bool(data.get("staged_exists", False))
    if not staged_exists:
        return candidate_files, False, True, [], 0, None

    read_err = data.get("staged_read_err")
    if read_err:
        return candidate_files, True, False, [f"Failed to read staged_mutations.json: {read_err}"], 0, None

    staged_raw = data.get("staged_raw")
    if not isinstance(staged_raw, str) or not staged_raw.strip():
        return candidate_files, True, False, ["staged_mutations.json is empty."], 0, None

    try:
        parsed = json.loads(staged_raw)
    except json.JSONDecodeError as exc:
        return (
            candidate_files,
            True,
            False,
            [f"staged_mutations.json contains malformed JSON: {exc.msg} (line {exc.lineno})"],
            0,
            None,
        )

    valid, schema_errors, count = _validate_staged_mutations_payload(parsed)
    return candidate_files, True, valid, schema_errors, count, None


async def _backup_best_candidate(
    environment: BaseEnvironment, timeout_sec: int, *, only_if_empty: bool = False
) -> None:
    """Snapshot candidate_output and staged_mutations.json into BEST_CANDIDATE_DIR."""
    if only_if_empty:
        cmd = (
            f"if [ ! -d {BEST_CANDIDATE_DIR}/candidate_output ] && "
            f"[ -d {CANDIDATE_OUTPUT_DIR} ] && "
            f"[ -n \"$(ls -A {CANDIDATE_OUTPUT_DIR} 2>/dev/null)\" ]; then "
            f"rm -rf {BEST_CANDIDATE_DIR} && mkdir -p {BEST_CANDIDATE_DIR} && "
            f"cp -r {CANDIDATE_OUTPUT_DIR} {BEST_CANDIDATE_DIR}/candidate_output && "
            f"if [ -f {STAGED_MUTATIONS_PATH} ]; then cp {STAGED_MUTATIONS_PATH} {BEST_CANDIDATE_DIR}/staged_mutations.json; fi; "
            f"fi"
        )
    else:
        cmd = (
            f"rm -rf {BEST_CANDIDATE_DIR} && mkdir -p {BEST_CANDIDATE_DIR} && "
            f"if [ -d {CANDIDATE_OUTPUT_DIR} ]; then cp -r {CANDIDATE_OUTPUT_DIR} {BEST_CANDIDATE_DIR}/candidate_output; fi && "
            f"if [ -f {STAGED_MUTATIONS_PATH} ]; then cp {STAGED_MUTATIONS_PATH} {BEST_CANDIDATE_DIR}/staged_mutations.json; fi"
        )
    await environment.exec(cmd, timeout_sec=min(30, timeout_sec))


async def _restore_best_candidate(environment: BaseEnvironment, timeout_sec: int) -> bool:
    """Restore BEST_CANDIDATE_DIR back to candidate_output/staged_mutations.json if present."""
    cmd = (
        f"if [ -d {BEST_CANDIDATE_DIR}/candidate_output ] && "
        f"[ -n \"$(ls -A {BEST_CANDIDATE_DIR}/candidate_output 2>/dev/null)\" ]; then "
        f"rm -rf {CANDIDATE_OUTPUT_DIR} {STAGED_MUTATIONS_PATH} && "
        f"cp -r {BEST_CANDIDATE_DIR}/candidate_output {CANDIDATE_OUTPUT_DIR} && "
        f"if [ -f {BEST_CANDIDATE_DIR}/staged_mutations.json ]; then cp {BEST_CANDIDATE_DIR}/staged_mutations.json {STAGED_MUTATIONS_PATH}; fi && "
        f"echo RESTORED_BEST; "
        f"fi"
    )
    res = await environment.exec(cmd, timeout_sec=min(30, timeout_sec))
    return res.return_code == 0 and "RESTORED_BEST" in (res.stdout or "")


def _compact_tool_history(messages: list[dict[str, Any]]) -> None:
    """Keep the last KEEP_FULL_TOOL_RESULTS tool outputs & tool_calls full; compact older ones.

    Compacts old `tool` contents to <= COMPACTED_TOOL_RESULT_CHARS and compacts bulky
    `run_python` `code` arguments in old assistant `tool_calls` beyond the last
    KEEP_FULL_TOOL_RESULTS assistant tool-calling turns while preserving valid OpenAI
    `tool_calls` JSON and exact `tool_call_id` matching.
    """
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indices) > KEEP_FULL_TOOL_RESULTS:
        older_indices = tool_indices[:-KEEP_FULL_TOOL_RESULTS]
        for idx in older_indices:
            content = messages[idx].get("content")
            if isinstance(content, str) and len(content) > COMPACTED_TOOL_RESULT_CHARS:
                messages[idx]["content"] = _head_tail(content, COMPACTED_TOOL_RESULT_CHARS)

    assistant_tc_indices = [
        i
        for i, m in enumerate(messages)
        if m.get("role") == "assistant"
        and isinstance(m.get("tool_calls"), list)
        and m.get("tool_calls")
    ]
    if len(assistant_tc_indices) > KEEP_FULL_TOOL_RESULTS:
        for idx in assistant_tc_indices[:-KEEP_FULL_TOOL_RESULTS]:
            orig_tcs = messages[idx]["tool_calls"]
            new_tcs: list[dict[str, Any]] = []
            changed = False
            for tc in orig_tcs:
                if not isinstance(tc, dict):
                    new_tcs.append(tc)
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict) or fn.get("name") != "run_python":
                    new_tcs.append(tc)
                    continue
                raw_args = fn.get("arguments")
                if not isinstance(raw_args, str):
                    new_tcs.append(tc)
                    continue
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError:
                    new_tcs.append(tc)
                    continue
                if not isinstance(parsed, dict):
                    new_tcs.append(tc)
                    continue
                code_val = parsed.get("code")
                if not isinstance(code_val, str) or len(code_val) <= COMPACTED_TOOL_CALL_CODE_CHARS:
                    new_tcs.append(tc)
                    continue
                n_lines = code_val.count("\n") + 1
                stub = f"<OMITTED_PREVIOUS_STEP_CODE: {len(code_val)} chars, {n_lines} lines>"
                new_args = dict(parsed)
                new_args["code"] = stub
                new_fn = dict(fn)
                new_fn["arguments"] = json.dumps(new_args, ensure_ascii=False)
                new_tc = dict(tc)
                new_tc["function"] = new_fn
                new_tcs.append(new_tc)
                changed = True
            if changed:
                messages[idx] = {**messages[idx], "tool_calls": new_tcs}


def _append_budget_footer(
    text: str,
    *,
    turn: int,
    max_turns: int,
    remaining_sec: float,
    candidate_count: int,
    staged_count: int,
) -> str:
    """Append turn/time budget counter and urgent write-before-verify directive when low."""
    rem_str = f"{int(remaining_sec)}" if remaining_sec != float("inf") else "inf"
    footer = (
        f"\n[Budget: turn {turn}/{max_turns} | {rem_str}s remaining | "
        f"candidate_files={candidate_count}]"
    )
    if (
        (turn >= max_turns - 4 or remaining_sec < 185.0)
        and candidate_count == 0
        and staged_count == 0
    ):
        footer += (
            "\nURGENT: Few turns/seconds remain and no candidate outputs have been staged yet! "
            f"Write all required files to {CANDIDATE_OUTPUT_DIR}/ "
            f"(and {STAGED_MUTATIONS_PATH} if needed) and call finish() IMMEDIATELY "
            "so Stage 4 Critic can verify your work."
        )
    max_body = max(200, MAX_TOOL_RESULT_CHARS - len(footer))
    if len(text) > max_body:
        text = _head_tail(text, max_body)
    return text + footer


def _build_initial_user_prompt(
    *,
    instruction: str,
    probe: ProbeReport,
    dossier: CaseDossier,
    contract: DecisionContract,
    prior_defects: list[str] | None,
    prior_notes: str,
    current_candidate_files: list[dict[str, Any]],
    current_staged_info: dict[str, Any],
) -> str:
    """Construct orchestrator prompt with verbatim instruction + verbatim extracted texts."""
    sections = [
        f"## Surface & Environment\n"
        f"- surface: {probe.surface.value}\n"
        f"- has_session: {probe.has_session}\n"
        f"- service_urls: {probe.service_urls}\n"
        f"- available_tools: {probe.available_tools}\n"
        f"- scanned_pdfs: {probe.scanned_pdfs}\n"
        f"- image_files: {probe.image_files}",
        f"## Helper Library\n{_KIT_HELPERS_CHEATSHEET}",
        f"## Task Instruction (Verbatim)\n{_truncate_text(instruction.strip(), MAX_INSTRUCTION_CHARS)}",
    ]

    if prior_defects:
        defect_lines = "\n".join(f"- {d}" for d in prior_defects)
        sections.append(
            "## PRIOR CRITIC DEFECTS — SURGICAL PATCH MODE (MUST FIX ALL)\n"
            + _truncate_text(defect_lines, 4000)
        )
        sections.append(
            "## Existing Staged State\n"
            f"- candidate_output_files: {json.dumps(current_candidate_files, ensure_ascii=False)}\n"
            f"- staged_mutations: {json.dumps(current_staged_info, ensure_ascii=False)}"
        )
        if prior_notes.strip():
            sections.append(
                "## Previous Code Session Notes (Resume Here)\n"
                f"```\n{_truncate_text(prior_notes.strip(), MAX_PRIOR_NOTES_CHARS)}\n```"
            )

    sections.append(f"## Decision Contract\n{_compact_json(contract.to_dict(), 5000)}")

    if dossier.visual_findings:
        sections.append(f"## Visual Findings\n{_compact_json(dossier.visual_findings, 5000)}")
    if dossier.web_findings:
        sections.append(f"## Web Findings\n{_compact_json(dossier.web_findings, 6000)}")
    if probe.files_tree:
        sections.append(f"## Files Tree\n{_compact_json(probe.files_tree, 4000)}")
    if probe.xlsx_previews:
        sections.append(f"## XLSX Previews\n{_compact_json(probe.xlsx_previews, 3500)}")
    if probe.extracted_texts:
        sections.append(
            "## Extracted Texts (Verbatim)\n"
            + _format_extracted_texts(probe.extracted_texts, MAX_EXTRACTED_TEXT_CHARS)
        )

    if prior_defects:
        sections.append(
            "Start with a targeted `run_python` inspecting/patching the exact defect(s), verify outputs, "
            "then call `finish(summary)`."
        )
    else:
        sections.append(
            "Begin by inspecting the task data/pages/files with `run_python` (and `inspect_image` if needed). "
            f"Stage all outputs under `{CANDIDATE_OUTPUT_DIR}/` (and HTTP mutations in `{STAGED_MUTATIONS_PATH}`), "
            "verify everything thoroughly, then call `finish(summary)`."
        )
    return "\n\n".join(sections)


def _encode_image_variants(img_path: Path, max_dim: int = 1600) -> tuple[str, str]:
    """Return (primary_png_data_uri, enhanced_png_data_uri) via host Pillow."""
    from PIL import Image, ImageEnhance, ImageOps

    with Image.open(img_path) as raw:
        img = raw.convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        buf1 = io.BytesIO()
        img.save(buf1, format="PNG")
        primary_b64 = base64.b64encode(buf1.getvalue()).decode("ascii")

        enhanced = ImageOps.autocontrast(img)
        enhanced = ImageEnhance.Contrast(enhanced).enhance(1.35)
        buf2 = io.BytesIO()
        enhanced.save(buf2, format="PNG")
        enhanced_b64 = base64.b64encode(buf2.getvalue()).decode("ascii")

    return (
        f"data:image/png;base64,{primary_b64}",
        f"data:image/png;base64,{enhanced_b64}",
    )


async def _handle_inspect_image(
    *,
    environment: BaseEnvironment,
    gateway: LLMGateway,
    work_dir: Path,
    container_path: str,
    question: str,
    img_counter: int,
    api_key: str | None,
) -> dict[str, Any]:
    """Download container image (or PDF `#page=N`), run offline OCR, and verify via SWIFT (+ FLASH Dual-Read)."""
    path = container_path.strip()
    if not path or not path.startswith("/"):
        return {"error": f"container_path must be an absolute path inside the container: {path!r}"}

    page_match = re.match(r"^(.*\.pdf)#page=(\d+)$", path, flags=re.IGNORECASE)
    local_img = work_dir / f"inspect_img_{img_counter}.png"
    if page_match:
        pdf_remote = page_match.group(1)
        page_num = int(page_match.group(2))
        local_pdf = work_dir / f"inspect_pdf_{img_counter}.pdf"
        try:
            await environment.download_file(pdf_remote, local_pdf)
            rendered = await render_pdf_pages_async(
                local_pdf,
                work_dir / f"inspect_pdf_pages_{img_counter}",
                dpi=150,
                pages=[page_num],
            )
            if not rendered:
                return {"error": f"PDF page {page_num} not found in {pdf_remote}"}
            local_img = rendered[0][1]
        except Exception as exc:
            return {"error": f"Failed to download/render PDF {path}: {_redact_secrets(str(exc), api_key)}"}
    else:
        try:
            await environment.download_file(path, local_img)
        except Exception as exc:
            return {"error": f"Failed to download image {path}: {_redact_secrets(str(exc), api_key)}"}

    try:
        primary_uri, enhanced_uri = _encode_image_variants(local_img)
    except Exception as exc:
        return {"error": f"Failed to process image {path} with Pillow: {exc}"}

    ocr_res = await ocr_image_async(local_img, source_label=path)
    ocr_text = _redact_secrets(ocr_res.full_text.strip(), api_key) if ocr_res is not None else ""
    ocr_ref = (
        f"\n\n[LOCAL CPU OCR REFERENCE — verify directly against the image, especially "
        f"checkboxes ☑/☒, strikethrough, stamps, signatures, and handwriting]\n{ocr_text[:3000]}"
        if ocr_text
        else ""
    )

    prompt_text = (
        f"Answer this question accurately from the image. Respond with concise JSON "
        f'({{"answer": ..., "key_values": {{...}}, "notes": "..."}}). '
        f"Question: {question}{ocr_ref}"
    )

    swift_resp = await gateway.complete(
        ModelTier.SWIFT,
        [
            {
                "role": "system",
                "content": "You are a precise OCR & visual document reader. Transcribe exact digits, codes, dates, names, and stamps.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": primary_uri}},
                ],
            },
        ],
        stage=f"code_inspect_image_swift_{img_counter}",
        thinking=False,
        max_tokens=SWIFT_MAX_TOKENS,
        temperature=0.0,
    )

    swift_text = _redact_secrets(swift_resp.content.strip(), api_key)
    needs_dual_read = bool(_DUAL_READ_KEYWORDS_RE.search(question)) and gateway.seconds_remaining() >= 135.0
    flash_text: str | None = None
    if needs_dual_read:
        flash_resp = await gateway.complete(
            ModelTier.FLASH,
            [
                {
                    "role": "system",
                    "content": "You are a second independent OCR verifier. Carefully double-check every digit, date, code, stamp, and handwritten mark.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": enhanced_uri}},
                    ],
                },
            ],
            stage=f"code_inspect_image_flash_{img_counter}",
            thinking=False,
            max_tokens=SWIFT_MAX_TOKENS,
            temperature=0.0,
        )
        flash_text = _redact_secrets(flash_resp.content.strip(), api_key)

    result: dict[str, Any] = {
        "container_path": path,
        "question": question,
        "swift_read": _truncate_text(swift_text, 2500),
        "dual_read_used": flash_text is not None,
    }
    if ocr_text:
        result["local_ocr_text"] = _truncate_text(ocr_text, 3000)
    if flash_text is not None:
        result["flash_read"] = _truncate_text(flash_text, 2500)
        result["consensus_match"] = swift_text.strip() == flash_text.strip()
    return result


async def _handle_delegate_flash(
    *,
    gateway: LLMGateway,
    task_spec: str,
    context: str,
    turn_idx: int,
    api_key: str | None,
) -> dict[str, Any]:
    """Delegate heavy script generation or large extraction to v-flash."""
    prompt = (
        f"## Task Specification\n{_truncate_text(task_spec.strip(), 5000)}\n\n"
        f"## Context\n{_truncate_text(context.strip(), MAX_DELEGATE_CONTEXT_CHARS)}\n\n"
        "Respond with a concise Python 3.12 stdlib-only script in a single fenced ```python ... ``` block "
        "(you may use `import kit_helpers`)."
    )
    resp = await gateway.complete(
        ModelTier.FLASH,
        [
            {
                "role": "system",
                "content": (
                    "You are a fast Python 3.12 stdlib code & extraction specialist. "
                    "Never use third-party packages (openpyxl/pandas/PIL/requests/bs4/pypdf). "
                    "Never write to /app/output or send live POST/PUT/PATCH/DELETE. "
                    "Respond with a single concise fenced ```python ... ``` block."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        stage=f"code_delegate_flash_{turn_idx}",
        thinking=False,
        max_tokens=FLASH_MAX_TOKENS,
        temperature=0.0,
    )
    script, _ = extract_python_script(resp.content)
    if script:
        warnings = _validate_script_ast(script, filename="/tmp/work/delegated.py")
        return {
            "model": resp.model or ModelTier.FLASH.value,
            "finish_reason": resp.finish_reason,
            "script": _head_tail(_redact_secrets(script, api_key), 6500),
            "validation_warnings": warnings,
        }
    return {
        "model": resp.model or ModelTier.FLASH.value,
        "finish_reason": resp.finish_reason,
        "output": _head_tail(_redact_secrets(resp.content.strip(), api_key), 6500),
        "validation_warnings": ["No fenced Python block extracted."],
    }


def _save_session_notes(
    work_dir: Path,
    entries: list[str],
    candidate_files: list[dict[str, Any]],
    staged_exists: bool,
    staged_valid: bool,
    staged_count: int,
    final_summary: str = "",
) -> None:
    """Persist compact session digest to both code_session_notes.txt and explore_summary.txt."""
    header = [
        f"candidate_files={json.dumps(candidate_files, ensure_ascii=False)}",
        f"staged_mutations=exists:{staged_exists},valid:{staged_valid},count:{staged_count}",
    ]
    if final_summary.strip():
        header.append(f"final_summary={final_summary.strip()}")
    body = "\n\n".join(header + entries)
    trimmed = _truncate_text(body, MAX_SESSION_NOTES_CHARS, keep_tail=True)
    (work_dir / SESSION_NOTES_FILENAME).write_text(trimmed, encoding="utf-8")
    (work_dir / EXPLORE_SUMMARY_FILENAME).write_text(trimmed, encoding="utf-8")


def _is_output_writer_script(code: str) -> bool:
    """Return True if script source targets candidate_output or staged_mutations.json."""
    return (
        CANDIDATE_OUTPUT_DIR in code
        or "candidate_output" in code
        or STAGED_MUTATIONS_PATH in code
        or "staged_mutations.json" in code
    )


def _is_computation_script(code: str) -> bool:
    """Return True if script performs non-trivial data loading, aggregation, or logic."""
    stripped = code.strip()
    if len(stripped) < 40:
        return False
    markers = (
        "for ",
        "while ",
        "def ",
        "read_xlsx",
        "read_pdf",
        "http_get",
        "parse_html",
        "csv.",
        "sum(",
        "Decimal",
        "Counter",
        "defaultdict",
        "re.",
    )
    return len(stripped) >= 120 or any(m in stripped for m in markers)


def _save_final_solution_code(
    work_dir: Path,
    writer_scripts: list[tuple[int, str, str]],
    all_executed_scripts: list[tuple[int, str, str]],
    api_key: str | None,
) -> None:
    """Persist latest writer script(s) alongside recent computation scripts for Stage 4 Critic."""
    if not all_executed_scripts and not writer_scripts:
        return

    # Deduplicate by step_idx while preserving newest-first priority selection:
    # 1) latest writer script, 2) up to 4 most recent computation scripts,
    # 3) remaining recent writer scripts, 4) fallback to last 2 executed scripts.
    by_step: dict[int, tuple[int, str, str]] = {}
    for entry in all_executed_scripts:
        by_step[entry[0]] = entry
    for entry in writer_scripts:
        by_step[entry[0]] = entry

    priority_steps: list[int] = []
    if writer_scripts:
        priority_steps.append(writer_scripts[-1][0])

    comp_added = 0
    for step_idx, _, code in reversed(all_executed_scripts):
        if step_idx in priority_steps:
            continue
        if _is_computation_script(code):
            priority_steps.append(step_idx)
            comp_added += 1
            if comp_added >= 4:
                break

    for step_idx, _, _ in reversed(writer_scripts):
        if step_idx not in priority_steps:
            priority_steps.append(step_idx)

    if not priority_steps:
        fallback = (
            [s for s in all_executed_scripts if len(s[2].strip()) >= 20]
            or all_executed_scripts
        )[-2:]
        priority_steps = [s[0] for s in reversed(fallback)]

    # Reserve space cleanly so a single giant script never crowds out the rest.
    per_script_cap = max(3200, MAX_FINAL_CODE_CHARS // min(len(priority_steps), 3))
    selected_blocks: list[tuple[int, str]] = []
    used_chars = 0
    for step_idx in priority_steps:
        _, purpose, code = by_step[step_idx]
        redacted_code = _redact_secrets(code.strip(), api_key)
        block = f"# === step {step_idx}: {purpose} ===\n{redacted_code}\n"
        if len(block) > per_script_cap and len(priority_steps) > 1:
            block = _head_tail(block, per_script_cap)
        elif len(block) > MAX_FINAL_CODE_CHARS:
            block = _head_tail(block, MAX_FINAL_CODE_CHARS)
        sep = 1 if selected_blocks else 0
        if used_chars + sep + len(block) > MAX_FINAL_CODE_CHARS:
            remaining = MAX_FINAL_CODE_CHARS - used_chars - sep
            if remaining >= 400:
                selected_blocks.append((step_idx, _head_tail(block, remaining)))
            break
        selected_blocks.append((step_idx, block))
        used_chars += sep + len(block)

    # Emit in chronological order so Critic reads computation before final write.
    selected_blocks.sort(key=lambda item: item[0])
    content = "\n".join(block for _, block in selected_blocks)
    (work_dir / FINAL_SOLUTION_CODE_FILENAME).write_text(content, encoding="utf-8")


def _build_stdout_summary(
    *,
    turns: int,
    model_name: str,
    return_code: int | None,
    stdout_text: str,
    stderr_text: str,
    candidate_files: list[dict[str, Any]],
    staged_exists: bool,
    staged_valid: bool,
    staged_count: int,
    api_key: str | None,
) -> str:
    """Build concise, redacted stdout_summary strictly under 4000 chars."""
    file_summary = ", ".join(
        f"{f.get('path')} ({f.get('size', 0)}B)" for f in candidate_files[:20]
    )
    if len(candidate_files) > 20:
        file_summary += f", +{len(candidate_files) - 20} more"
    if not file_summary:
        file_summary = "(none)"

    parts = [
        f"turns={turns} model={model_name} rc={return_code}",
        f"candidate_files=[{file_summary}]",
        f"staged_mutations=exists:{staged_exists},valid:{staged_valid},count:{staged_count}",
    ]
    if stdout_text.strip():
        parts.append("stdout:\n" + _truncate_text(stdout_text.strip(), 1500, keep_tail=True))
    if stderr_text.strip():
        parts.append("stderr:\n" + _truncate_text(stderr_text.strip(), 1200, keep_tail=True))

    redacted = _redact_secrets("\n".join(parts), api_key)
    return _truncate_text(redacted, MAX_STDOUT_SUMMARY_CHARS, keep_tail=True)


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw_args, dict):
        return raw_args, None
    if not isinstance(raw_args, str):
        return None, f"Tool arguments must be JSON object or string, got {type(raw_args).__name__}."
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON tool arguments: {exc.msg} (line {exc.lineno}, col {exc.colno})."
    if not isinstance(parsed, dict):
        return None, "Tool arguments JSON must be an object."
    return parsed, None


async def run_code_stage(
    environment: BaseEnvironment,
    instruction: str,
    probe: ProbeReport,
    dossier: CaseDossier,
    contract: DecisionContract,
    gateway: LLMGateway,
    work_dir: Path,
    prior_defects: list[str] | None = None,
) -> ExecutionResult:
    """Run Stage 3A Interactive Multi-Model Tool-Calling CodeAct Executor."""
    if probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11):
        raise ValueError(
            f"code_executor cannot execute on GUI surface '{probe.surface.value}'. "
            "Route GUI tasks to gui_executor instead."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    api_key = getattr(gateway, "api_key", None)
    has_prior_defects = bool(prior_defects)

    prior_notes = ""
    notes_path = work_dir / SESSION_NOTES_FILENAME
    if has_prior_defects and notes_path.is_file():
        prior_notes = notes_path.read_text(encoding="utf-8", errors="replace")

    current_candidate_files: list[dict[str, Any]] = []
    current_staged_exists = False
    current_staged_valid = True
    current_staged_count = 0

    if gateway.seconds_remaining() >= MIN_REMAINING_SECONDS:
        # Ensure candidate_output exists & snapshot existing valid candidate before edits.
        await environment.exec(f"mkdir -p {CANDIDATE_OUTPUT_DIR}", timeout_sec=20)
        if has_prior_defects:
            await _backup_best_candidate(environment, 20, only_if_empty=True)
            (
                current_candidate_files,
                current_staged_exists,
                current_staged_valid,
                _,
                current_staged_count,
                _,
            ) = await _inspect_outputs(environment, 20)

    initial_prompt = _build_initial_user_prompt(
        instruction=instruction,
        probe=probe,
        dossier=dossier,
        contract=contract,
        prior_defects=prior_defects,
        prior_notes=prior_notes,
        current_candidate_files=current_candidate_files,
        current_staged_info={
            "exists": current_staged_exists,
            "valid": current_staged_valid,
            "count": current_staged_count,
        },
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": initial_prompt},
    ]

    orchestrator_effort = (
        "medium" if has_prior_defects and gateway.seconds_remaining() >= 200.0 else "low"
    )

    models_used: list[str] = []
    session_entries: list[str] = []
    writer_scripts: list[tuple[int, str, str]] = []
    all_executed_scripts: list[tuple[int, str, str]] = []
    last_errors: list[str] = []
    last_stdout = ""
    last_stderr = ""
    last_return_code: int | None = None
    last_candidate_files = list(current_candidate_files)
    last_staged_exists = current_staged_exists
    last_staged_valid = current_staged_valid
    last_staged_count = current_staged_count
    step_counter = 0
    img_counter = 0
    turns_run = 0
    pro_turns = 0
    fast_turns = 0
    consecutive_errors = 0
    consecutive_finish_failures = 0
    escalate_next_turn = False
    force_tool_choice_required = False
    stopped_early_reason: str | None = None
    last_executed_code_norm: str | None = None
    tool_counts: dict[str, int] = {
        "run_python": 0,
        "delegate_flash_script": 0,
        "inspect_image": 0,
        "finish": 0,
        "fenced_fallback": 0,
    }

    async def _execute_python(code: str, purpose: str) -> tuple[str, list[str]]:
        nonlocal step_counter, last_stdout, last_stderr, last_return_code
        nonlocal last_candidate_files, last_staged_exists, last_staged_valid, last_staged_count

        step_counter += 1
        container_path = f"{WORK_ROOT}/step_{step_counter}.py"
        local_path = work_dir / f"step_{step_counter}.py"

        safety_errors = _validate_script_ast(code, filename=container_path)
        if safety_errors:
            note = f"[step {step_counter}: {purpose}] BLOCKED: {'; '.join(safety_errors)}"
            session_entries.append(_truncate_text(note, 1200))
            return json.dumps({"ok": False, "blocked_errors": safety_errors}, ensure_ascii=False), safety_errors

        local_path.write_text(code, encoding="utf-8")
        all_executed_scripts.append((step_counter, purpose, code))
        if _is_output_writer_script(code):
            writer_scripts.append((step_counter, purpose, code))
        exec_timeout = max(
            15,
            min(STEP_EXEC_TIMEOUT_SEC, int(gateway.seconds_remaining() - 20)),
        )
        try:
            await _upload_script_to(environment, local_path, container_path, code, exec_timeout)
            run_res = await environment.exec(
                f"PYTHONPATH={WORK_ROOT} python3 {container_path}",
                timeout_sec=exec_timeout,
            )
        except Exception as exc:
            err_msg = _redact_secrets(f"{type(exc).__name__}: {exc}", api_key)
            timed_out = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
            last_return_code = -1
            last_stdout = ""
            last_stderr = err_msg
            note = f"[step {step_counter}: {purpose}] {'TIMEOUT' if timed_out else 'EXEC_ERROR'}: {err_msg}"
            session_entries.append(_truncate_text(note, 1200))
            payload = {
                "step": step_counter,
                "purpose": purpose,
                "return_code": -1,
                "timed_out": timed_out,
                "error": err_msg,
                "hint": (
                    "Command timed out or failed during execution. Never start blocking foreground "
                    "daemons (e.g., Xvfb without backgrounding) and always pass explicit timeouts."
                ),
            }
            step_errs = [
                f"exec_timeout:{exec_timeout}s" if timed_out else f"exec_error:{type(exc).__name__}"
            ]
            return json.dumps(payload, ensure_ascii=False), step_errs
        last_return_code = run_res.return_code
        last_stdout = _redact_secrets(run_res.stdout or "", api_key)
        last_stderr = _redact_secrets(run_res.stderr or "", api_key)

        (
            last_candidate_files,
            last_staged_exists,
            last_staged_valid,
            staged_errors,
            last_staged_count,
            inspect_error,
        ) = await _inspect_outputs(environment, exec_timeout)

        step_errors: list[str] = []
        if last_return_code != 0:
            step_errors.append(f"exit_code={last_return_code}")
        if inspect_error:
            step_errors.append(inspect_error)
        if last_staged_exists and not last_staged_valid:
            step_errors.extend(staged_errors)

        out_budget = 2800
        err_budget = 1400
        stdout_slice = _head_tail(last_stdout, out_budget) if last_stdout else ""
        stderr_slice = _head_tail(last_stderr, err_budget) if last_stderr else ""

        payload = {
            "step": step_counter,
            "purpose": purpose,
            "return_code": last_return_code,
            "stdout": stdout_slice,
            "stderr": stderr_slice,
            "candidate_output_files": last_candidate_files,
            "staged_mutations": {
                "exists": last_staged_exists,
                "valid": last_staged_valid,
                "count": last_staged_count,
                "errors": staged_errors,
            },
        }
        if inspect_error:
            payload["inspect_error"] = inspect_error

        text = json.dumps(payload, ensure_ascii=False)
        if len(text) > MAX_TOOL_RESULT_CHARS:
            text = _head_tail(text, MAX_TOOL_RESULT_CHARS)

        digest = (
            f"[step {step_counter}: {purpose}] rc={last_return_code} "
            f"files={len(last_candidate_files)} staged={last_staged_count}\n"
            + _head_tail((stdout_slice + ("\nSTDERR:\n" + stderr_slice if stderr_slice else "")).strip(), 1500)
        )
        session_entries.append(digest)
        return text, step_errors

    for turn in range(1, MAX_TURNS + 1):
        remaining = gateway.seconds_remaining()
        if remaining < MIN_REMAINING_SECONDS:
            stopped_early_reason = (
                f"Stopped early before turn {turn}: {remaining:.1f}s remaining "
                f"(< {MIN_REMAINING_SECONDS:.0f}s safety margin)."
            )
            last_errors.append(stopped_early_reason)
            break

        turns_run = turn
        _compact_tool_history(messages)

        use_pro = (
            (has_prior_defects and turn == 1)
            or consecutive_errors >= 2
            or escalate_next_turn
            or consecutive_finish_failures >= 2
        )
        if use_pro:
            turn_tier = ModelTier.PRO
            turn_effort: str | None = (
                "medium" if has_prior_defects and remaining >= 200.0 else "low"
            )
            turn_max_tokens = PRO_MAX_TOKENS
            turn_tool_choice = "auto"
            pro_turns += 1
        else:
            picker = getattr(gateway, "pick_available_tier", None)
            if callable(picker):
                turn_tier = picker(
                    [ModelTier.FLASH, ModelTier.SWIFT],
                    messages,
                    max_tokens=FLASH_MAX_TOKENS,
                )
            else:
                turn_tier = ModelTier.FLASH
            # Never pass reasoning_effort to non-Pro models.
            turn_effort = (
                ("medium" if has_prior_defects and remaining >= 200.0 else "low")
                if turn_tier == ModelTier.PRO
                else None
            )
            turn_max_tokens = (
                FLASH_MAX_TOKENS if turn_tier == ModelTier.FLASH else SWIFT_ORCH_MAX_TOKENS
            )
            turn_tool_choice = "required" if force_tool_choice_required else "auto"
            fast_turns += 1

        llm_resp: LLMResponse = await gateway.complete(
            turn_tier,
            messages,
            stage=f"code_agent_turn_{turn}_{turn_tier.value}",
            thinking=False,
            reasoning_effort=turn_effort,
            max_tokens=turn_max_tokens,
            temperature=0.0,
            tools=_TOOLS,
            tool_choice=turn_tool_choice,
            parallel_tool_calls=False,
        )
        models_used.append(llm_resp.model or turn_tier.value)

        if use_pro:
            consecutive_errors = 0
            consecutive_finish_failures = 0
            escalate_next_turn = False
            force_tool_choice_required = False

        if llm_resp.finish_reason == "length" and not llm_resp.tool_calls:
            if not use_pro:
                escalate_next_turn = True
                consecutive_errors += 1
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous response hit finish_reason='length'. Use a shorter tool call "
                        "or call `delegate_flash_script` for large scripts."
                    ),
                }
            )
            last_errors = ["Orchestrator hit finish_reason='length' without a tool call."]
            continue

        def _with_budget(payload_text: str) -> str:
            valid_staged_cnt = last_staged_count if (last_staged_exists and last_staged_valid) else 0
            return _append_budget_footer(
                payload_text,
                turn=turn,
                max_turns=MAX_TURNS,
                remaining_sec=gateway.seconds_remaining(),
                candidate_count=len(last_candidate_files),
                staged_count=valid_staged_cnt,
            )

        if not llm_resp.tool_calls:
            # Safe fallback: execute plain fenced Python directly if model skipped tool calling.
            script, _ = extract_python_script(llm_resp.content)
            if script:
                tool_counts["fenced_fallback"] += 1
                if not use_pro:
                    force_tool_choice_required = False
                messages.append({"role": "assistant", "content": llm_resp.content})
                result_text, step_errors = await _execute_python(script, f"fenced_fallback_turn_{turn}")
                last_errors = step_errors
                if not use_pro:
                    if step_errors:
                        consecutive_errors += 1
                    else:
                        consecutive_errors = 0
                        consecutive_finish_failures = 0
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Executed your fenced Python snippet via run_python:\n"
                            f"{_with_budget(result_text)}\n\n"
                            "Continue using the declared tools (`run_python`, `delegate_flash_script`, "
                            "`inspect_image`, or `finish`)."
                        ),
                    }
                )
                continue

            if not use_pro:
                force_tool_choice_required = True
                consecutive_errors += 1
            if llm_resp.content.strip():
                messages.append({"role": "assistant", "content": llm_resp.content})
            messages.append(
                {
                    "role": "user",
                    "content": _with_budget(
                        "Please call one of the provided tools (`run_python`, `delegate_flash_script`, "
                        "`inspect_image`, or `finish`)."
                    ),
                }
            )
            last_errors = ["Model returned text without calling a tool or emitting Python code."]
            continue

        if not use_pro:
            force_tool_choice_required = False

        # Preserve assistant tool_calls message verbatim per OpenAI contract.
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "tool_calls": llm_resp.tool_calls,
        }
        if llm_resp.content:
            assistant_msg["content"] = llm_resp.content
        messages.append(assistant_msg)

        for tc in llm_resp.tool_calls:
            tc_id = str(tc.get("id", f"call_{turn}"))
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name", ""))
            args, arg_err = _parse_tool_arguments(fn.get("arguments", "{}"))

            if arg_err is not None or args is None:
                err_text = json.dumps({"error": arg_err or "Invalid tool arguments"}, ensure_ascii=False)
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": _with_budget(err_text)})
                last_errors = [arg_err or "Invalid tool arguments"]
                if not use_pro:
                    consecutive_errors += 1
                    if llm_resp.finish_reason == "length":
                        escalate_next_turn = True
                continue

            if fn_name == "run_python":
                tool_counts["run_python"] += 1
                code = args.get("code")
                purpose = str(args.get("purpose", f"step_{step_counter + 1}"))
                if not isinstance(code, str) or not code.strip():
                    hint = (
                        " Your previous response hit finish_reason='length' and truncated the tool call; "
                        "write a shorter script or call delegate_flash_script."
                        if llm_resp.finish_reason == "length"
                        else ""
                    )
                    msg = json.dumps(
                        {"error": f"run_python requires a non-empty string 'code'.{hint}"},
                        ensure_ascii=False,
                    )
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": _with_budget(msg)})
                    last_errors = ["run_python called with empty 'code'."]
                    if not use_pro:
                        consecutive_errors += 1
                        if llm_resp.finish_reason == "length":
                            escalate_next_turn = True
                    continue
                code_norm = code.strip()
                is_duplicate_code = (
                    last_executed_code_norm is not None and code_norm == last_executed_code_norm
                )
                result_text, step_errors = await _execute_python(code, purpose)
                last_executed_code_norm = code_norm
                if is_duplicate_code and not step_errors:
                    step_errors = ["duplicate_script_repeated"]
                    result_text = (
                        result_text
                        + "\n[NOTE: You just ran the exact same script twice in a row. "
                        "Advance to writing candidate outputs or calling finish().]"
                    )
                last_errors = step_errors
                if not use_pro:
                    if step_errors:
                        consecutive_errors += 1
                    else:
                        consecutive_errors = 0
                        consecutive_finish_failures = 0
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": _with_budget(result_text)})

            elif fn_name == "delegate_flash_script":
                tool_counts["delegate_flash_script"] += 1
                task_spec = str(args.get("task_spec", "")).strip()
                context = str(args.get("context", ""))
                if not task_spec:
                    msg = json.dumps({"error": "delegate_flash_script requires non-empty 'task_spec'."}, ensure_ascii=False)
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": _with_budget(msg)})
                    if not use_pro:
                        consecutive_errors += 1
                    continue
                delegated = await _handle_delegate_flash(
                    gateway=gateway,
                    task_spec=task_spec,
                    context=context,
                    turn_idx=turn,
                    api_key=api_key,
                )
                models_used.append(delegated.get("model", ModelTier.FLASH.value))
                session_entries.append(f"[delegate_flash turn {turn}] {task_spec[:240]}")
                if not use_pro:
                    consecutive_errors = 0
                    consecutive_finish_failures = 0
                result_text = _head_tail(json.dumps(delegated, ensure_ascii=False), MAX_TOOL_RESULT_CHARS)
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": _with_budget(result_text)})

            elif fn_name == "inspect_image":
                tool_counts["inspect_image"] += 1
                img_counter += 1
                container_path = str(args.get("container_path", "")).strip()
                question = str(args.get("question", "")).strip()
                if not container_path or not question:
                    msg = json.dumps(
                        {"error": "inspect_image requires non-empty 'container_path' and 'question'."},
                        ensure_ascii=False,
                    )
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": _with_budget(msg)})
                    if not use_pro:
                        consecutive_errors += 1
                    continue
                img_result = await _handle_inspect_image(
                    environment=environment,
                    gateway=gateway,
                    work_dir=work_dir,
                    container_path=container_path,
                    question=question,
                    img_counter=img_counter,
                    api_key=api_key,
                )
                models_used.append(ModelTier.SWIFT.value)
                if img_result.get("dual_read_used"):
                    models_used.append(ModelTier.FLASH.value)
                session_entries.append(
                    f"[inspect_image {container_path}] {question[:120]} -> "
                    + _truncate_text(str(img_result.get("swift_read", img_result.get("error", ""))), 400)
                )
                if not use_pro:
                    if img_result.get("error"):
                        consecutive_errors += 1
                    else:
                        consecutive_errors = 0
                        consecutive_finish_failures = 0
                result_text = _head_tail(json.dumps(img_result, ensure_ascii=False), MAX_TOOL_RESULT_CHARS)
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": _with_budget(result_text)})

            elif fn_name == "finish":
                tool_counts["finish"] += 1
                finish_summary = str(args.get("summary", "")).strip()
                check_timeout = max(15, min(30, int(gateway.seconds_remaining() - 10)))
                (
                    last_candidate_files,
                    last_staged_exists,
                    last_staged_valid,
                    staged_errors,
                    last_staged_count,
                    inspect_error,
                ) = await _inspect_outputs(environment, check_timeout)

                finish_errors: list[str] = []
                if inspect_error:
                    finish_errors.append(inspect_error)
                finish_errors.extend(
                    _validate_outputs(
                        surface=probe.surface,
                        contract=contract,
                        candidate_files=last_candidate_files,
                        staged_exists=last_staged_exists,
                        staged_valid=last_staged_valid,
                        staged_errors=staged_errors,
                        staged_count=last_staged_count,
                    )
                )

                if finish_errors:
                    last_errors = finish_errors
                    if not use_pro:
                        consecutive_finish_failures += 1
                        consecutive_errors += 1
                    err_payload = json.dumps(
                        {
                            "ok": False,
                            "errors": finish_errors,
                            "candidate_output_files": last_candidate_files,
                            "staged_mutations": {
                                "exists": last_staged_exists,
                                "valid": last_staged_valid,
                                "count": last_staged_count,
                            },
                        },
                        ensure_ascii=False,
                    )
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": _with_budget(err_payload)})
                    continue

                await _backup_best_candidate(environment, check_timeout, only_if_empty=False)
                _save_final_solution_code(work_dir, writer_scripts, all_executed_scripts, api_key)
                _save_session_notes(
                    work_dir,
                    session_entries,
                    last_candidate_files,
                    last_staged_exists,
                    last_staged_valid,
                    last_staged_count,
                    final_summary=_redact_secrets(finish_summary, api_key),
                )
                stdout_summary = _build_stdout_summary(
                    turns=turns_run,
                    model_name=llm_resp.model or turn_tier.value,
                    return_code=last_return_code if last_return_code is not None else 0,
                    stdout_text=(finish_summary + "\n" + last_stdout).strip(),
                    stderr_text=last_stderr,
                    candidate_files=last_candidate_files,
                    staged_exists=last_staged_exists,
                    staged_valid=last_staged_valid,
                    staged_count=last_staged_count,
                    api_key=api_key,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps({"ok": True, "summary": finish_summary}, ensure_ascii=False),
                    }
                )
                return ExecutionResult(
                    success=True,
                    candidate_output_dir=CANDIDATE_OUTPUT_DIR,
                    staged_mutations_path=STAGED_MUTATIONS_PATH if last_staged_exists and last_staged_valid else None,
                    gui_applied=False,
                    stdout_summary=stdout_summary,
                    errors=[],
                    artifacts_notes={
                        "turns": turns_run,
                        "orchestrator_effort": orchestrator_effort,
                        "pro_turns": pro_turns,
                        "fast_turns": fast_turns,
                        "tool_counts": tool_counts,
                        "models_used": models_used,
                        "candidate_files": last_candidate_files,
                        "staged_mutations_exists": last_staged_exists,
                        "staged_mutations_valid": last_staged_valid,
                        "staged_mutations_count": last_staged_count,
                        "return_code": last_return_code if last_return_code is not None else 0,
                        "stopped_early_reason": None,
                        "restored_best_candidate": False,
                        "finish_summary": _redact_secrets(finish_summary, api_key),
                    },
                )
            else:
                msg = json.dumps({"error": f"Unknown tool '{fn_name}'."}, ensure_ascii=False)
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                last_errors = [f"Model called unknown tool '{fn_name}'."]
                if not use_pro:
                    consecutive_errors += 1

    # Loop exited without a passing `finish` call: only restore best_candidate if
    # current outputs are missing or malformed (never clobber freshly patched valid outputs!).
    has_valid_current_outputs = bool(
        (last_candidate_files or (last_staged_exists and last_staged_valid and last_staged_count > 0))
        and (not last_staged_exists or last_staged_valid)
    )
    restored_best = False
    if not has_valid_current_outputs:
        restored_best = await _restore_best_candidate(environment, 30)
        if restored_best:
            (
                last_candidate_files,
                last_staged_exists,
                last_staged_valid,
                _,
                last_staged_count,
                _,
            ) = await _inspect_outputs(environment, 20)

    _save_final_solution_code(work_dir, writer_scripts, all_executed_scripts, api_key)
    _save_session_notes(
        work_dir,
        session_entries,
        last_candidate_files,
        last_staged_exists,
        last_staged_valid,
        last_staged_count,
        final_summary=stopped_early_reason or "Did not finish cleanly within turn/time budget.",
    )
    if not last_errors:
        last_errors.append(f"Reached max_turns={MAX_TURNS} without calling finish().")

    stdout_summary = _build_stdout_summary(
        turns=turns_run,
        model_name=models_used[-1] if models_used else ModelTier.PRO.value,
        return_code=last_return_code,
        stdout_text=last_stdout,
        stderr_text=last_stderr,
        candidate_files=last_candidate_files,
        staged_exists=last_staged_exists,
        staged_valid=last_staged_valid,
        staged_count=last_staged_count,
        api_key=api_key,
    )
    return ExecutionResult(
        success=False,
        candidate_output_dir=CANDIDATE_OUTPUT_DIR,
        staged_mutations_path=STAGED_MUTATIONS_PATH if last_staged_exists and last_staged_valid else None,
        gui_applied=False,
        stdout_summary=stdout_summary,
        errors=[_redact_secrets(err, api_key) for err in last_errors],
        artifacts_notes={
            "turns": turns_run,
            "orchestrator_effort": orchestrator_effort,
            "pro_turns": pro_turns,
            "fast_turns": fast_turns,
            "tool_counts": tool_counts,
            "models_used": models_used,
            "candidate_files": last_candidate_files,
            "staged_mutations_exists": last_staged_exists,
            "staged_mutations_valid": last_staged_valid,
            "staged_mutations_count": last_staged_count,
            "return_code": last_return_code,
            "stopped_early_reason": stopped_early_reason,
            "restored_best_candidate": restored_best,
        },
    )
