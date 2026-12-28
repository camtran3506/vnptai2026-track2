"""Pure-Python async ReAct loop with VNPT rate-limit pacing and error recovery."""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from typing import Any, Awaitable, Callable, TypedDict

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
    build_completion_kwargs,
    default_tool_choice_for_model,
    get_context_limit,
    step_down_reasoning,
)
from .ratelimit import RateLimiter
from .tools import TOOL_SCHEMAS, ToolExecutor
from .trajectory import (
    DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
    TrajectoryLogger,
    _estimate_chars,
    compact_messages,
    convert_multimodal_tool_messages,
    estimate_messages_tokens,
)

SYSTEM_PROMPT = """You are an autonomous agent in a Linux Docker container.

Tools:
- run_shell(command, timeout_sec): bash (Python, PDF/Office/CSV/JSON CLI tools).
- read_file(path, start_line, end_line): read UTF-8 text, and natively extract ALL sheets of `.xlsx`/`.xlsm` and all paragraphs/tables of `.docx` (no `openpyxl` needed for reading!).
- write_file(path, content): write UTF-8 file (creates parent dirs).
- edit_file(path, old_text, new_text): replace one unique snippet in a UTF-8 file.
- ocr_files(paths, max_pages_per_pdf): offline CPU Hybrid OCR (PP-OCRv5_det + VietOCR INT8 printed + HTR-ConvText handwritten CTC + optional orientation/layout/SLANet_plus tables) for 1–60 scanned PDFs/images in ONE call at 0 vision tokens — returns text (or compact index + `/tmp/ocr_batch_*.json` structured JSON dump), inline `☑`/`☒` checkboxes, and `RED_STAMP`/`HANDWRITTEN` flags.
- inspect_pdf(path, paths, pages, dpi, force_render): extract text and auto-OCR scanned PDFs offline with Hybrid OCR (returns Vietnamese text or structured `/tmp/ocr_batch_*.json` + `☑`/`☒` checkboxes + `RED_STAMP`/`HANDWRITTEN` flags at 0 vision tokens); pass `paths` (up to 6 PDFs) to batch-inspect, or `force_render=true` for a visual contact sheet.
- view_image(path, paths, max_side, crop, grid): inspect PNG/JPEG (crop [x1,y1,x2,y2], or pass `paths` for a contact-sheet montage).
- finish(summary): stop only after required outputs and live state changes are verified.

Rules:
1. Only final container state (/app/output/*, DB/web/GUI state) is graded—never chat text.
2. Be fast and token-efficient: batch inspections, use parallel tool calls, keep prose minimal. Trust the `[Environment]` summary—do NOT waste steps probing tools already listed. Persist extracted facts/numbers to `/tmp/facts.md` so compaction never loses them. When `ocr_files`/`inspect_pdf` writes `/tmp/ocr_batch_*.json`, parse it with Python in `run_shell` instead of printing the whole file to stdout.
3. Full inventory: inspect ALL relevant files before computing—rotated logs (`.log.1`), hidden dotfiles, ALL sheets of `.xlsx`, ALL PNGs/PDFs, ALL emails AND their downloadable attachments (e.g. `http://mail.local:8080/files/*.pdf`, `lich_ban_dot_xuat_*.pdf`)/addenda/exclusion lists. For bulk scanned PDFs or image folders (invoices, contracts, forms), call `ocr_files(paths=[...])` FIRST (up to 60 files per call, 0 vision tokens) or `inspect_pdf(paths=[...])` to batch 4–6 PDFs per call instead of viewing images page-by-page. Never `cat` binary files or dump huge HTML to stdout.
4. Vision/handwriting OCR: rely on `ocr_files` / auto-OCR `inspect_pdf` (Hybrid `VietOCR INT8` printed + `HTR-ConvText` handwritten CTC) for scans and `☑`/`☒` checkboxes, and STILL call `view_image` (`max_side=1600` or tight `crop=[x1,y1,x2,y2]`) when critical handwritten amounts, narrow `SL` quantity digits, or signatures/stamps need visual confirmation. Cross-check numeric figures against Vietnamese written-out words ("Bằng chữ") and arithmetic totals. Double-check Vietnamese diacritics before writing/typing. Do NOT repeatedly re-crop already-legible images.
5. Spreadsheet/tabular data: use Python for ALL filtering/math (never mental math). For `.xlsx`, use `openpyxl` (or `zipfile`+`xml.etree.ElementTree` reading exact column letters like `r="C5"` from each sheet's own header row—never regex with hardcoded column offsets). Preserve existing sheets, styles, and untouched cells.
6. HTML/web apps (`/app/.session`): inspect HTML/JS structure with ONE short Python script (`html.parser`/regex) to discover routes/forms/API endpoints—never dump raw HTML with bare `curl`. Never combine `curl -L` with `-X POST` (it turns 302/303 redirects into re-POSTs causing false 404s; use Python `urllib`/`requests` or `curl -i` without `-L` for POST).
7. Mutation & side-effect hygiene: NEVER send probe/test emails or create dummy orders in live services. Download and read EVERY email attachment (including `/files/*.pdf` and `lich_ban_dot_xuat_*.pdf`) and policy addendum BEFORE sending ANY irreversible email or POST mutation. NEVER send a 2nd/duplicate/correction email to the same recipient (check the outbox/DB/list page first so you NEVER create duplicates); NEVER probe or brute-force `/admin`, `/reset`, or `/delete` endpoints. Inspect full POST HTML responses for 2-step confirmation forms (`Xác nhận`). Stage output rewrites in `/tmp/` instead of `rm -rf /app/output/...` before writing. Write ONE clean script (`/tmp/solve.py`) and patch with `edit_file`.
8. Verification gate: ALWAYS re-read live DB/API/email/GUI state after writes to confirm persistence and zero unintended side effects. Before calling `finish`, verify every output file exists, matches exact schema/types/encoding, and satisfies all policy clauses (cutoff dates, exclusions, tie-breakers, reason codes).
"""

GUI_SYSTEM_ADDENDUM = """
GUI Tools:
- gui_screenshot(max_side, crop, grid): capture screen with optional coordinate-grid overlay and last-click red crosshair. Coordinates are ALWAYS in original screen pixels (never resized image pixels).
- gui_act(actions): execute deterministic GUI actions in sequence (`click`, `double_click`, `triple_click`, `clear_field`, `type`, `key`, `scroll`, `drag`, `wait`) with a single post-batch screenshot. Returns `screen_changed`, `pixel_diff_ratio`, and `last_click` red crosshair feedback.

GUI Rules:
- Use `crop` `[x1,y1,x2,y2]` to read small text, numbers, stamps, or signatures accurately.
- **ALWAYS batch 2–5 deterministic actions in ONE `gui_act(actions=[...])` call** (e.g., `clear_field` + `clear_field` + `click` Save, or clicking a row + acting/scrolling) instead of emitting 1 action per turn—this cuts 30-step tasks down to ~10 steps and avoids timeouts.
- Replacing input text: prefer `clear_field` (`{"type": "clear_field", "x": ..., "y": ..., "text": "..."}`) or `triple_click` over `ctrl+a` so Linux Tkinter/web fields never concatenate old and new text.
- Scrolling: **POSITIVE `dy` scrolls DOWN**, negative `dy` scrolls UP (keep `|dy| <= 10` on `gui_desktop`). For long pages or PDF viewers in Chromium, clicking inside the content pane and pressing `pagedown`/`pageup`/`home`/`end` is also reliable. Before saving/finishing a form, crop the filled form with `grid=false` to verify EVERY required input field has the exact value.
- Check `screen_changed` and `pixel_diff_ratio` after every `gui_act`: if `screen_changed=False`, check the red crosshair offset or crop the target area with `grid=true` to re-locate before retrying—do NOT repeat blind clicks.
- 100% screen-only for GUI tasks: never invoke raw `xdotool` or `DISPLAY=:99` directly (neither in `gui_desktop` nor `gui_x11`)—use `gui_screenshot` and `gui_act` exclusively for GUI interaction.
- For `gui_desktop`: Chromium runs in a **separate container** (`gui.local:8000` ONLY serves `/v1/screenshot` and `/v1/action`, already wrapped by `gui_screenshot` and `gui_act`). NEVER run `curl` against `gui.local` or browser-bar hostnames (`erp.local`, etc.). Use `run_shell`/`write_file` ONLY for local math, `/tmp/facts.md`, and writing `/app/output/*`.
- Re-capture a screenshot after state-changing submissions to confirm persistence before calling `finish`.
"""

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
_VERIFY_SHELL_RE = re.compile(
    r"\b(?:SELECT|PRAGMA|GET|verify|check|status|inspect|cat|head|tail|ls|stat|jq|grep|sqlite3|curl|requests\.get|httpx\.get|urlopen)\b",
    re.IGNORECASE,
)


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


def _is_auth_or_key_error(status_code: int | None, error_code: str | None, msg: str) -> bool:
    if status_code is not None and status_code >= 500:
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
    msg_l = msg.lower()
    if any(hint in msg_l for hint in _CONTEXT_ERROR_HINTS):
        return True
    if status_code == 400 and (error_code or "").lower() == "bad_request":
        return True
    return False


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
    for tc in tool_calls:
        raw = (tc.get("function") or {}).get("arguments")
        if not isinstance(raw, str):
            return True
        try:
            parsed = json.loads(raw)
        except Exception:
            return True
        if not isinstance(parsed, dict):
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


def _is_verification_shell_command(cmd: str) -> bool:
    if not cmd:
        return False
    return bool(_VERIFY_SHELL_RE.search(cmd))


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
    if short_name == "v-pro":
        if norm in {"low", "medium", "xhigh"}:
            return norm
        return "medium"
    return "on"


def _reasoning_rank(short_name: str, reasoning: str) -> int:
    norm = (reasoning or "off").strip().lower()
    if norm in {"", "off", "false", "0", "none"}:
        return 0
    if short_name == "v-pro":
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
) -> _AgentLoop:
    """Build the pure-Python async ReAct loop for one trial."""
    fallbacks = list(fallback_models or [])
    active_tool_schemas = tool_schemas if tool_schemas is not None else TOOL_SCHEMAS
    is_gui = (gui_mode or "none").strip().lower() != "none"
    base_model_id = full_model_id
    base_short_name = short_name
    base_reasoning = reasoning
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
    unverified_mutation = False
    post_write_nudged = False
    pre_finish_audited = False
    escalated = False
    deescalate_after_progress = False
    pro_progress_steps = 0
    switched_long_context = False
    tool_choice_relaxed_global = False
    view_image_counts: dict[str, int] = {}
    tmp_distinct_images: set[str] = set()
    warned_tmp_many_images = False
    vision_boost_next_step = False

    def _next_tool_choice_for(next_short: str, current_choice: str) -> str:
        if tool_choice_relaxed_global:
            return "auto"
        if tool_choice_explicit:
            return current_choice
        return default_tool_choice_for_model(next_short, None)

    def _try_escalate(
        state: AgentState,
        reason: str,
        step_idx: int,
        *,
        target_override: str | None = None,
        temporary: bool = False,
    ) -> dict[str, Any]:
        nonlocal escalated, deescalate_after_progress, pro_progress_steps
        nonlocal consecutive_dup_steps, consecutive_tool_errors, consecutive_unchanged_gui_steps
        if escalation_model is None:
            return {}
        esc_fid, esc_short = escalation_model
        active_fid = state.get("active_model_id") or full_model_id
        active_reasoning = (
            state["reasoning_override"] if state["reasoning_override"] is not None else reasoning
        )
        active_mt = (
            state["max_tokens_override"] if state.get("max_tokens_override") is not None else max_tokens
        )

        # In GUI mode with a fast base model (e.g. v-swift -> v-pro), cap stuck
        # escalations at v-pro(low) so routine GUI clicks never burn medium-reasoning budgets.
        gui_stuck_reason = reason in {
            "gui_no_screen_change",
            "gui_abab_loop",
            "duplicate_call",
            "consecutive_tool_errors",
            "repeated_error",
        }
        if is_gui and base_model_id != esc_fid and gui_stuck_reason:
            target_override = "low"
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
            if esc_short == "v-pro" and active_mt is not None and int(active_mt) < 12288:
                esc_out["max_tokens_override"] = 12288
            return esc_out

        if escalated:
            return {}
        raw_target = target_override if target_override is not None else escalation_reasoning
        target_reasoning = _adapt_reasoning_for_model(esc_short, raw_target)
        escalated = True
        deescalate_after_progress = temporary and (base_model_id != esc_fid)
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
            message=f"Escalating {active_fid} -> {esc_fid} (reasoning={target_reasoning})",
        )
        esc_out = {
            "active_model_id": esc_fid,
            "active_short_name": esc_short,
            "reasoning_override": target_reasoning,
            "active_tool_choice": next_tc,
        }
        if esc_short == "v-pro" and active_mt is not None and int(active_mt) < 12288:
            esc_out["max_tokens_override"] = 12288
        return esc_out

    def _deescalate_to_base(state: AgentState, reason: str, step_idx: int) -> dict[str, Any]:
        nonlocal escalated, deescalate_after_progress, pro_progress_steps
        nonlocal consecutive_dup_steps, consecutive_tool_errors, consecutive_unchanged_gui_steps
        active_fid = state.get("active_model_id") or full_model_id
        if active_fid == base_model_id:
            return {}
        escalated = False
        deescalate_after_progress = False
        pro_progress_steps = 0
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
    ) -> tuple[str, str] | None:
        candidates = [(fid, sn) for fid, sn in fallbacks if fid not in tried_models]
        if prefer_higher_context_than is not None:
            pool = list(candidates)
            if long_context_model is not None and long_context_model[0] not in tried_models and long_context_model not in pool:
                pool.append(long_context_model)
            larger = [
                (fid, sn)
                for fid, sn in pool
                if get_context_limit(sn) > prefer_higher_context_than
            ]
            return larger[0] if larger else None
        if candidates:
            return candidates[0]
        if allow_long_context and long_context_model is not None and long_context_model[0] not in tried_models:
            return long_context_model
        return None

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
        context_limit = get_context_limit(active_short)
        new_messages, did_compact = compact_messages(
            orig_msgs,
            context_limit=context_limit,
            last_prompt_tokens=state["last_prompt_tokens"],
            force=False,
            reserve_output_tokens=reserve,
            soft_token_limit=soft_prompt_token_limit,
        )
        updates: dict[str, Any] = {}
        if did_compact:
            updates["messages"] = new_messages

        if long_context_model is not None and not switched_long_context:
            lc_fid, lc_short = long_context_model
            active_fid = state.get("active_model_id") or full_model_id
            if lc_fid != active_fid and get_context_limit(lc_short) > context_limit:
                if did_compact and state["last_prompt_tokens"] > 0:
                    orig_chars = _estimate_chars(orig_msgs)
                    observed_cpt = (
                        max(1.0, min(4.0, orig_chars / float(state["last_prompt_tokens"])))
                        if orig_chars > 0
                        else 2.5
                    )
                    est_after = int(_estimate_chars(new_messages) / observed_cpt)
                elif not did_compact:
                    est_after = max(
                        state["last_prompt_tokens"],
                        estimate_messages_tokens(orig_msgs, state["last_prompt_tokens"]),
                    )
                else:
                    est_after = estimate_messages_tokens(new_messages, 0)

                if est_after > int(context_limit * 0.80):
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
                            f"Prompt tokens ~{est_after} > 80% of {context_limit} "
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
        if escalation_model is not None and active_model_id != escalation_model[0]:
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
        active_max_tokens = (
            state["max_tokens_override"] if state.get("max_tokens_override") is not None else max_tokens
        )
        persisted_model_id = active_model_id
        persisted_short_name = active_short_name
        persisted_reasoning = active_reasoning
        persisted_max_tokens = active_max_tokens
        persisted_tool_choice = active_tool_choice
        boosted_this_call = False
        if vision_boost_next_step:
            vision_boost_next_step = False
            if escalation_model is not None and active_model_id != escalation_model[0]:
                esc_fid, esc_short = escalation_model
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
                boosted_this_call = True
        drop_extra_body = False
        tool_choice_relaxed = tool_choice_relaxed_global

        tried_models: set[str] = {active_model_id}
        rate_limit_attempts = 0
        transient_attempts = 0
        compacted_once = False
        multimodal_fallback_once = False
        last_exc: Exception | None = None
        response = None

        for _ in range(_MAX_RECOVERY_ACTIONS):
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

            slot_id = 0
            if rate_limiter is not None:
                reasoning_enabled = active_reasoning not in {"", "off", "false", "0", "none"}
                output_allowance = 1500 if reasoning_enabled else 600
                schema_overhead = (
                    800 if (active_tool_schemas and state["last_prompt_tokens"] == 0) else 0
                )
                est_tokens = (
                    estimate_messages_tokens(messages, state["last_prompt_tokens"])
                    + schema_overhead
                    + output_allowance
                )
                slot_id, waited_s = await rate_limiter.acquire(
                    est_tokens,
                    max_wait_sec=min(15.0, max(0.0, remaining - 15.0)),
                )
                if waited_s >= 1.0:
                    trajectory.record_wait(
                        step=state["step"],
                        model=active_model_id,
                        reason="rate_limit_pace",
                        wait_sec=waited_s,
                    )
                remaining = time_budget_sec - (time.monotonic() - started_at)
                if remaining <= 5:
                    await rate_limiter.release(slot_id)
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
            if active_short_name in {"v-swift", "v-flash"} and not reasoning_enabled_now:
                base_call_timeout = min(float(request_timeout_sec), 80.0)
            else:
                base_call_timeout = float(request_timeout_sec)
            call_timeout = min(base_call_timeout, max(10.0, remaining - 5.0))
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
                    raise InternalServerError(
                        "Gateway returned response with empty choices.",
                        response=None,  # type: ignore[arg-type]
                        body={"error": {"code": "empty_choices", "message": "Empty choices"}},
                    )
                if rate_limiter is not None:
                    if slot_id > 0:
                        u = getattr(response, "usage", None)
                        used = int(getattr(u, "total_tokens", 0) or 0)
                        await rate_limiter.record_usage(slot_id, used)
                    await rate_limiter.on_success()
                break
            except APIError as exc:
                if rate_limiter is not None and slot_id > 0:
                    await rate_limiter.release(slot_id)

                last_exc = exc
                status_code, error_code, error_message, err_resp_id = _extract_error_info(exc)
                error_type = type(exc).__name__
                msg_l = error_message.lower()

                # 1. Authentication / virtual key failure: stop cleanly, do not retry.
                if _is_auth_or_key_error(status_code, error_code, error_message):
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

                # 2. Context overflow (400 bad_request or context error on 400/500).
                if _is_context_error(status_code, error_code, error_message):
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

                # 3. Multimodal tool content rejected (400 or 500).
                if not multimodal_fallback_once and _is_multimodal_tool_error(error_message):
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

                # 4. Invalid / unsupported parameter (400 invalid_request or HTTP 500 per PDF §3.7).
                if _is_param_error(status_code, error_code, error_message):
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

                # 6a. Rate Limit (429): retry on the same model, with 1-step failover to an
                # untried non-flash alternate model after the 1st retry fails.
                is_rate_limit = isinstance(exc, RateLimitError) or status_code == 429
                if is_rate_limit:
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
                    if rate_limit_attempts < _MAX_RATE_LIMIT_RETRIES and remaining > 20:
                        rate_limit_attempts += 1
                        if rate_limit_attempts >= 2:
                            alt = next(
                                (
                                    (fid, sn)
                                    for fid, sn in fallbacks
                                    if fid not in tried_models and sn != "v-flash"
                                ),
                                None,
                            )
                            if alt is not None:
                                next_fid, next_short = alt
                                prev_model_id = active_model_id
                                active_model_id, active_short_name = next_fid, next_short
                                active_reasoning = "low" if next_short == "v-pro" else "off"
                                if next_short == "v-pro":
                                    active_max_tokens = max(active_max_tokens or 8192, 12288)
                                active_tool_choice = _next_tool_choice_for(
                                    active_short_name, active_tool_choice
                                )
                                drop_extra_body = False
                                boosted_this_call = True
                                tried_models.add(active_model_id)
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
                                        f"{error_message} -> 1-step failover {prev_model_id} -> "
                                        f"{active_model_id} (reasoning={active_reasoning}, sleep {failover_wait:.1f}s)"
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

                        if not compacted_once and estimate_messages_tokens(messages, state["last_prompt_tokens"]) > 6_000:
                            compacted, did_compact = compact_messages(
                                messages,
                                context_limit=get_context_limit(active_short_name),
                                last_prompt_tokens=state["last_prompt_tokens"],
                                force=True,
                                soft_token_limit=soft_prompt_token_limit,
                            )
                            compacted_once = True
                            if did_compact:
                                messages = compacted

                        wait_s = _compute_rate_limit_wait(
                            exc,
                            rate_limit_attempts - 1,
                            backoff_base_sec,
                            remaining,
                        )

                        if rate_limiter is not None and wait_s > 0:
                            await rate_limiter.on_rate_limit(wait_s, slot_id=slot_id)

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
                    if state["step"] == 0:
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

                # 6b. Other transient errors (500/503, timeout, connection error).
                is_transient = isinstance(
                    exc, (InternalServerError, APITimeoutError, APIConnectionError)
                ) or (status_code is not None and status_code >= 500)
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

                    # If v-pro times out (on 2nd timeout, already reasoning=off, or <=65s left),
                    # immediately fall back to fast v-swift (off) rather than burning another 100s.
                    if is_timeout and active_short_name == "v-pro" and remaining > min_retry_rem:
                        swift_alt = _next_fallback_model(tried_models)
                        if swift_alt is not None and (
                            transient_attempts >= 1 or lowered_r is None or remaining <= 65.0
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
                            boosted_this_call = False
                            continue

                    if transient_attempts < _MAX_TRANSIENT_RETRIES_PER_MODEL and remaining > min_retry_rem:
                        wait_s = _retry_after_seconds(exc)
                        if wait_s is None:
                            jitter = random.uniform(0.0, 1.0) if backoff_base_sec > 0 else 0.0
                            wait_s = backoff_base_sec * (2**transient_attempts) + jitter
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

                    alt = _next_fallback_model(tried_models)
                    if alt is not None and remaining > min_retry_rem:
                        next_fid, next_short = alt
                        next_reasoning = (
                            "off"
                            if (is_timeout and next_short == "v-swift")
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
                        if next_short == "v-swift":
                            active_max_tokens = max_tokens
                            escalated = False
                            deescalate_after_progress = False
                            pro_progress_steps = 0
                        drop_extra_body = False
                        tried_models.add(active_model_id)
                        transient_attempts = 0
                        boosted_this_call = False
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
                    if state["step"] == 0 and _is_harbor_retryable_infra_error(exc):
                        trajectory.set_stop_reason("infra_error")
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
            if last_exc is not None and state["step"] == 0 and _is_harbor_retryable_infra_error(last_exc):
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

        if finish_reason == "length" and tool_calls and _has_invalid_tool_call_json(tool_calls):
            trajectory.record_error(
                step=state["step"],
                model=active_model_id,
                error_type="length_truncated_tool_args",
                message="finish_reason=length with invalid/truncated tool_calls JSON; dropping tool_calls and retrying.",
                response_id=getattr(response, "id", None),
            )
            tool_calls = []

        updates: dict[str, Any] = {
            "messages": messages,
            "tool_image_fallback": tool_image_fallback,
            "active_model_id": persisted_model_id if boosted_this_call else active_model_id,
            "active_short_name": persisted_short_name if boosted_this_call else active_short_name,
            "active_tool_choice": persisted_tool_choice if boosted_this_call else active_tool_choice,
            "reasoning_override": persisted_reasoning if boosted_this_call else active_reasoning,
            "max_tokens_override": persisted_max_tokens if boosted_this_call else active_max_tokens,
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
                    # Empty-content length exhaustion (reasoning consumed max_tokens):
                    # step down reasoning_effort AND bump max_tokens=16384 together.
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
                    # Already reasoning=off and max_tokens>=16384: if on v-pro, fall back to v-swift.
                    swift_alt = (
                        _next_fallback_model({active_model_id})
                        if active_short_name == "v-pro"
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
        nonlocal finish_rejections, unverified_mutation, post_write_nudged, pre_finish_audited
        nonlocal warned_tmp_many_images, vision_boost_next_step
        nonlocal pro_progress_steps
        messages = list(state["messages"])
        last = messages[-1]
        tool_calls = last.get("tool_calls") or []
        tool_image_fallback = state["tool_image_fallback"]

        log_results: list[dict[str, Any]] = []
        pending_user_images: list[dict[str, Any]] = []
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
        gui_act_called = False
        any_gui_screen_changed = False
        all_gui_screen_unchanged = True
        step_gui_click_pt: tuple[int, int] | None = None

        def _inject_notice(notice: str) -> None:
            if last_tool_msg is not None:
                _append_step_notice(last_tool_msg, notice)
            if log_results:
                log_results[-1]["output"] = f"{log_results[-1].get('output') or ''}{notice}"

        for tc in tool_calls:
            tc_id = tc["id"]
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            raw_args = fn.get("arguments") or "{}"
            if name != "finish":
                sig_parts.append(f"{name}:{raw_args.strip()}")

            remaining_for_tool = time_budget_sec - (time.monotonic() - started_at)
            max_tool_timeout = max(5, int(remaining_for_tool - 10))
            result = await executor.execute(name, raw_args, max_timeout_sec=max_tool_timeout)
            result_text = result.text
            result_is_error = result.is_error
            if result.is_finish:
                def _maybe_audit_finish() -> bool:
                    nonlocal pre_finish_audited, result_is_error, result_text
                    active_fid_now = state.get("active_model_id") or full_model_id
                    if (
                        not pre_finish_audited
                        and escalation_model is not None
                        and active_fid_now != escalation_model[0]
                        and remaining_for_tool >= 120
                    ):
                        pre_finish_audited = True
                        result_is_error = False
                        result_text = (
                            "Pre-finish audit checkpoint: before finalizing, re-read your output files and verify "
                            "EVERY value and state change against EVERY clause of the instructions and policy documents "
                            "(check formulas, deductions/refunds, taxes/fees, cutoff dates, exclusions, tie-breakers, "
                            "reason codes, Vietnamese diacritics, and untouched out-of-scope records). Do NOT re-send "
                            "already-sent emails or re-submit already-recorded POST/DB writes (inspect live outbox/DB "
                            "first if unsure). If everything is verified exact, call finish immediately; otherwise fix "
                            "ONLY what is wrong, re-verify, and call finish."
                        )
                        esc = _try_escalate(
                            state,
                            "pre_finish_audit",
                            state["step"],
                            target_override="low" if is_gui else None,
                            temporary=is_gui,
                        )
                        if esc:
                            esc_updates.update(esc)
                        return True
                    return False

                if pre_finish_check is not None and finish_rejections < _MAX_FINISH_REJECTIONS:
                    try:
                        check_ok, check_diag = await pre_finish_check()
                    except Exception as exc:
                        check_ok, check_diag = False, f"pre_finish_check raised error: {exc}"
                    if not check_ok:
                        finish_rejections += 1
                        result_is_error = True
                        result_text = (
                            f"Output verification FAILED ({finish_rejections}/{_MAX_FINISH_REJECTIONS}):\n"
                            f"{check_diag}\n"
                            "Fix the issue(s) above, verify the outputs, and call finish again."
                        )
                        esc = _try_escalate(state, "pre_finish_reject", state["step"])
                        if esc:
                            esc_updates.update(esc)
                    elif unverified_mutation and not post_write_nudged:
                        post_write_nudged = True
                        result_is_error = True
                        result_text = (
                            "Post-write verification required: you performed a state-changing action "
                            "(GUI/HTTP write/DB write/email send) without checking live state afterward. "
                            "Re-read the DB/API/email/GUI state to verify persistence and confirm zero "
                            "unintended side effects, then call finish again."
                        )
                    elif not _maybe_audit_finish():
                        finished = True
                elif unverified_mutation and not post_write_nudged:
                    post_write_nudged = True
                    result_is_error = True
                    result_text = (
                        "Post-write verification required: you performed a state-changing action "
                        "(GUI/HTTP write/DB write/email send) without checking live state afterward. "
                        "Re-read the DB/API/email/GUI state to verify persistence and confirm zero "
                        "unintended side effects, then call finish again."
                    )
                elif not _maybe_audit_finish():
                    finished = True
            else:
                non_finish_calls += 1
                if result_is_error:
                    non_finish_errors += 1
                else:
                    if name == "gui_act":
                        unverified_mutation = True
                    elif name == "gui_screenshot":
                        unverified_mutation = False
                    elif name == "run_shell":
                        cmd_str = ""
                        try:
                            parsed_shell = json.loads(raw_args)
                            if isinstance(parsed_shell, dict):
                                cmd_str = str(parsed_shell.get("command") or "")
                        except Exception:
                            cmd_str = raw_args
                        if _is_mutation_shell_command(cmd_str):
                            unverified_mutation = True
                        elif unverified_mutation and _is_verification_shell_command(cmd_str):
                            unverified_mutation = False
                    elif name == "read_file" and unverified_mutation:
                        unverified_mutation = False

                if name == "gui_act":
                    gui_act_called = True
                    sc = getattr(result, "screen_changed", None)
                    if sc is True:
                        any_gui_screen_changed = True
                        all_gui_screen_unchanged = False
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
                        elif (
                            not result_is_error
                            and not img_path.startswith("grid:")
                            and escalation_model is not None
                            and (state.get("active_model_id") or full_model_id) != escalation_model[0]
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
                        {"type": "text", "text": f"Image from view_image({result.image_path}):"}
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

        next_step = state["step"] + 1
        repeat_stop = False
        if not finished:
            if non_finish_calls > 0:
                if non_finish_errors == non_finish_calls:
                    consecutive_tool_errors += 1
                    if consecutive_tool_errors >= _CONSECUTIVE_TOOL_ERRORS_ESCALATE:
                        esc = _try_escalate(
                            state,
                            "consecutive_tool_errors",
                            state["step"],
                            temporary=is_gui,
                        )
                        if esc:
                            esc_updates.update(esc)
                else:
                    consecutive_tool_errors = 0

                # Track rolling error signatures (hard tool errors + soft HTTP/script errors)
                # to catch repeated identical failures like curl -L -X POST -> 404 HTML loops.
                recent_step_error_sigs.append(step_error_sig)
                if len(recent_step_error_sigs) > 6:
                    del recent_step_error_sigs[:-6]
                if (
                    step_error_sig is not None
                    and not esc_updates
                    and recent_step_error_sigs.count(step_error_sig) >= _REPEATED_ERROR_SIG_ESCALATE
                ):
                    esc = _try_escalate(
                        state,
                        "repeated_error",
                        state["step"],
                        target_override="low",
                        temporary=is_gui,
                    )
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
                            temporary=is_gui,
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
                    esc = _try_escalate(
                        state,
                        "gui_abab_loop" if (is_gui and is_abab) else "duplicate_call",
                        state["step"],
                        temporary=is_gui,
                    )
                    if esc:
                        esc_updates.update(esc)
            else:
                consecutive_dup_steps = 0
            if step_sig and not esc_updates:
                recent_call_sigs.append(step_sig)
                if len(recent_call_sigs) > 8:
                    del recent_call_sigs[:-8]

            # Step back from temporary v-pro escalation to fast v-swift once unstuck/resolved!
            active_fid_now = esc_updates.get("active_model_id") or state.get("active_model_id") or full_model_id
            if (
                not repeat_stop
                and not esc_updates
                and deescalate_after_progress
                and active_fid_now != base_model_id
            ):
                if is_gui and gui_made_progress:
                    deesc = _deescalate_to_base(state, "gui_unstuck", state["step"])
                    if deesc:
                        esc_updates.update(deesc)
                elif (
                    non_finish_calls > 0
                    and non_finish_errors == 0
                    and step_error_sig is None
                    and not is_exact_dup
                    and not is_abab
                    and not (gui_act_called and all_gui_screen_unchanged)
                ):
                    pro_progress_steps += 1
                    if pro_progress_steps >= 2:
                        reason = "gui_unstuck" if is_gui else "error_resolved"
                        deesc = _deescalate_to_base(state, reason, state["step"])
                        if deesc:
                            esc_updates.update(deesc)
                else:
                    pro_progress_steps = 0

        if not finished and not repeat_stop and escalation_model is not None and not esc_updates:
            active_fid_now = state.get("active_model_id") or full_model_id
            if active_fid_now != escalation_model[0]:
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
            if vision_boost_notice:
                _inject_notice(
                    "\n[System notice: Image loaded — transcribe ALL text, dates, numbers, and checkmarks/crosses "
                    "from this image into your reply or /tmp/facts.md right now before running other commands, "
                    "as images are dropped from context after 2 turns.]",
                )
            if same_image_loop_warning:
                _inject_notice(
                    "\n[System notice: You already viewed this same image 3+ times. Stop re-viewing/cropping it; "
                    "transcribe the values you have to /tmp/facts.md, run your calculation, and proceed.]",
                )
            elif tmp_many_images_warning:
                _inject_notice(
                    "\n[System notice: You have viewed >6 distinct /tmp/ images. For remaining multi-page PDFs or image sets, "
                    "use inspect_pdf or view_image(paths=[...]) contact-sheet montages to save steps, and persist extracted facts to /tmp/facts.md.]",
                )
            remaining = time_budget_sec - (time.monotonic() - started_at)
            if remaining <= 45 and not warned_45:
                warned_45 = True
                warned_90 = True
                warned_180 = True
                _inject_notice(
                    f"\n[System notice: URGENT — ~{max(0, int(remaining))}s remaining! Stop ALL new exploration. "
                    "Verify existing output files/live state immediately and call finish(summary) NOW before timeout.]",
                )
            elif remaining <= 90 and not warned_90:
                warned_90 = True
                warned_180 = True
                _inject_notice(
                    f"\n[System notice: ~{max(0, int(remaining))}s remaining! Stop exploring new files/pages — "
                    "write all required output files and complete final live mutations NOW, verify them, and call finish(summary).]",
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

        trajectory.record_tool_results(log_results)

        updates: dict[str, Any] = {
            **esc_updates,
            "messages": messages,
            "step": next_step,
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
