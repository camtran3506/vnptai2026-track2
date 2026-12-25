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
    select_role_model,
    step_down_reasoning,
    strip_json_fences,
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
- inspect_pdf(path, paths, pages, dpi, force_render): extract text or render scanned PDF pages; pass `paths` (up to 6 PDFs) to batch-inspect a directory.
- view_image(path, paths, max_side, crop, grid): inspect PNG/JPEG (crop [x1,y1,x2,y2], or pass `paths` for a contact-sheet montage).
- ocr_consensus(path, crop, question, max_side): run parallel 3-model OCR consensus (v-flash + v-swift + v-pro) on handwritten receipts/names/amounts and flag disagreements.
- finish(summary): stop only after required outputs and live state changes are verified.

Rules:
1. Only final container state (/app/output/*, DB/web/GUI state) is graded—never chat text.
2. Be fast and token-efficient: batch inspections, use parallel tool calls, keep prose minimal. Trust the `[Environment]` summary—do NOT waste steps probing tools already listed. Persist extracted facts/numbers to `/tmp/facts.md` (and plans to `/tmp/plan.md`) so compaction never loses them.
3. Full inventory: inspect ALL relevant files before computing—rotated logs (`.log.1`), hidden dotfiles, ALL sheets of `.xlsx`, ALL PNGs/PDFs, ALL emails/addenda/exclusion lists. Use `inspect_pdf(paths=[...])` to batch 4–6 PDFs per call when scanning a directory of 8+ PDFs, and `view_image(paths=[...])` montages for multi-image sets. Never `cat` binary files or dump huge HTML to stdout—strip HTML noise inside Python.
4. Vision/handwriting OCR: ALWAYS use `ocr_consensus(path, crop=..., question=...)` for handwritten receipts, names, IDs, and amounts—never rely on single-model OCR for names/numbers! Cross-check numeric figures against Vietnamese written-out words ("Bằng chữ") and arithmetic totals; zoom-crop any disagreement. If a field is visibly blurred after 1 zoom crop, immediately record `"không đọc được"` (never fight intentional blur for 20+ turns). Double-check Vietnamese diacritics before writing/typing.
5. Spreadsheet/tabular data: use Python for ALL filtering/math (never mental math). For `.xlsx` reading use `read_file` (native all-sheets) or `openpyxl`. For `.xlsx` XML edits, use `openpyxl` or call `ET.register_namespace('', 'http://schemas.openxmlformats.org/spreadsheetml/2006/main')` before writing so the SpreadsheetML namespace is never stripped! Preserve existing sheets, styles, and untouched cells.
6. Backup restores & HTML/web apps: for incremental backup restores, apply ONLY the single latest valid `TOAN_PHAN` chain (never stack earlier chains); `ban_hong` = SHA-256 mismatch only. For web apps (`/app/.session`), inspect HTML/JS forms ONCE with a short Python script (`html.parser`/regex) to discover exact routes/schema—never dump raw HTML with bare `curl`.
7. Mutation & side-effect hygiene: batch HTTP/DB writes in ONE Python script after confirming schema. NEVER send probe/test emails or create dummy orders in live services. Before retrying ANY POST or email send, query the outbox/DB/list page first so you NEVER create duplicates; NEVER probe or brute-force `/admin`, `/reset`, or `/delete` endpoints. Inspect full POST HTML responses for 2-step confirmation forms (`Xác nhận`). Stage output rewrites in `/tmp/` instead of `rm -rf /app/output/...` before writing. Write ONE clean script (`/tmp/solve.py`) and patch with `edit_file`.
8. Verification gate: ALWAYS re-read live DB/API/email/GUI state after writes to confirm persistence and zero unintended side effects. Before calling `finish`, verify every output file exists, matches exact schema/types/encoding, and satisfies all policy clauses (cutoff dates, exclusions, tie-breakers, reason codes).
"""

GUI_SYSTEM_ADDENDUM = """
GUI Tools:
- gui_screenshot(max_side, crop, grid): capture screen with optional coordinate-grid overlay. Coordinates are ALWAYS in original screen pixels (never resized image pixels).
- gui_act(actions): execute deterministic GUI actions in order following the tool schema. Returns `screen_changed` pixel-diff feedback.

GUI Rules:
- Use `crop` `[x1,y1,x2,y2]` to read small text, numbers, stamps, or signatures accurately.
- Batch consecutive deterministic clicks/typing/keys/scrolls (up to 60 actions) in ONE `gui_act` call when coordinates are known.
- To scroll long pages or PDF viewers in Chromium, click inside the content pane and press `pagedown`/`pageup`/`home`/`end` (more reliable than mousewheel scrolls). Before saving/finishing a form, crop the filled form with `grid=false` to verify EVERY required input field has the exact value.
- Check `screen_changed` after every `gui_act`: if `screen_changed=False`, crop the target area with `grid=true` to re-locate before retrying—do NOT repeat blind clicks.
- NEVER run raw `xdotool type` or `DISPLAY=:99` in `run_shell` (neither in `gui_desktop` nor `gui_x11`)—raw `xdotool type` mangles Vietnamese diacritics! Use `gui_screenshot` and `gui_act` (clipboard `xsel`) exclusively.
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
_MAX_LENGTH_RETRIES = 3
_MAX_FINISH_REJECTIONS = 2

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


def _is_irreversible_remote_write(cmd: str) -> bool:
    """True for HTTP write, SMTP/email send, or non-/tmp sqlite3 write commands."""
    if not cmd:
        return False
    if _HTTP_MUTATION_RE.search(cmd) or _EMAIL_MUTATION_RE.search(cmd):
        return True
    if _SQL_MUTATION_RE.search(cmd):
        low = cmd.lower()
        if "sqlite" in low or ".db" in low:
            # Skip purely scratch /tmp/ databases.
            if "/tmp/" in low and "/app/" not in low:
                return False
            return True
    return False


_NUMERIC_TOKEN_RE = re.compile(r"^[\d.,\s]+(?:\s*(?:đ|₫|vnd|vnđ))?$", re.IGNORECASE)


def _norm_ocr_val(val: Any) -> str:
    if val is None:
        return ""
    s = re.sub(r"\s+", " ", str(val)).strip().lower()
    if _NUMERIC_TOKEN_RE.match(s):
        digits = re.sub(r"[^\d]", "", s)
        if digits:
            return digits
    return s


def _compare_ocr_readings(readings: dict[str, str]) -> tuple[str, str]:
    """Compare per-model OCR readings and emit consensus verdict + disagreement notes.

    Returns (decision, formatted_summary) where decision is 'agree', 'disagree', or 'single'.
    """
    valid = {k: v for k, v in readings.items() if v and not v.startswith("[ERROR:")}
    if len(valid) <= 1:
        return "single", "CONSENSUS: SINGLE (insufficient model responses for voting)"

    parsed: dict[str, dict[str, Any]] = {}
    for sn, raw in valid.items():
        cleaned = strip_json_fences(raw).strip()
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                parsed[sn] = obj
        except Exception:
            pass

    if len(parsed) == len(valid):
        all_keys: list[str] = []
        for obj in parsed.values():
            for k in obj.keys():
                if k not in all_keys:
                    all_keys.append(k)
        diffs: list[str] = []
        flash_swift_over_pro = False
        has_word_num_key = False
        for k in all_keys:
            kl = k.lower()
            if any(h in kl for h in ("word", "chu", "chữ", "bang_chu", "so_tien", "amount", "total")):
                has_word_num_key = True
            vals = {sn: _norm_ocr_val(parsed[sn].get(k)) for sn in parsed}
            if len(set(vals.values())) > 1:
                detail = ", ".join(f"{sn}={parsed[sn].get(k)!r}" for sn in parsed)
                diffs.append(f"  - {k}: {detail}")
                if (
                    "v-flash" in vals
                    and "v-swift" in vals
                    and "v-pro" in vals
                    and vals["v-flash"]
                    and vals["v-flash"] == vals["v-swift"]
                    and vals["v-flash"] != vals["v-pro"]
                ):
                    flash_swift_over_pro = True
        if not diffs:
            return "agree", "CONSENSUS: AGREE (all models match on every field)"
        lines = ["CONSENSUS: DISAGREE (flag fields!)"] + diffs
        if flash_swift_over_pro:
            lines.append(
                "NOTE: v-flash & v-swift AGREE against v-pro — re-crop closely or prefer flash/swift on handwritten names/words."
            )
        if has_word_num_key:
            lines.append(
                "NOTE: Check numeric amount against Vietnamese written-out words ('Bằng chữ'); v-pro:low is strongest on số≠chữ logic."
            )
        return "disagree", "\n".join(lines)

    norm_texts = {sn: _norm_ocr_val(strip_json_fences(raw)) for sn, raw in valid.items()}
    if len(set(norm_texts.values())) == 1:
        return "agree", "CONSENSUS: AGREE (all models match)"
    notes = ["CONSENSUS: DISAGREE (flag fields!)"]
    if (
        "v-flash" in norm_texts
        and "v-swift" in norm_texts
        and "v-pro" in norm_texts
        and norm_texts["v-flash"] == norm_texts["v-swift"]
        and norm_texts["v-flash"] != norm_texts["v-pro"]
    ):
        notes.append(
            "NOTE: v-flash & v-swift AGREE against v-pro — re-crop closely or prefer flash/swift on handwritten names/words."
        )
    return "disagree", "\n".join(notes)


def make_ocr_consensus_fn(
    *,
    client: AsyncOpenAI,
    model_map: dict[str, str],
    rate_limiter: RateLimiter | None,
    trajectory: TrajectoryLogger,
    step_ref: list[int],
    time_budget_sec: int,
    started_at: float,
    per_call_timeout_sec: float = 32.0,
) -> Callable[..., Awaitable[str]]:
    """Build parallel 3-model OCR consensus callback injected into ToolExecutor."""

    def _ocr_targets() -> list[tuple[str, str, str, int]]:
        targets: list[tuple[str, str, str, int]] = []
        seen: set[str] = set()
        for short, reas, mt in (
            ("v-flash", "off", 1024),
            ("v-swift", "off", 1024),
            ("v-pro", "low", 4096),
        ):
            fid = model_map.get(short)
            if fid and fid not in seen:
                seen.add(fid)
                targets.append((fid, short, reas, mt))
        if not targets and model_map:
            fid, sn, reas = select_role_model("executor", model_map)
            targets.append((fid, sn, reas, 1024))
        return targets

    async def _ocr_consensus(
        *,
        data_uri: str,
        question: str,
        path: str = "",
        crop: list[int] | None = None,
    ) -> str:
        t0 = time.monotonic()
        remaining = time_budget_sec - (t0 - started_at)
        call_timeout = min(per_call_timeout_sec, max(10.0, remaining - 15.0))
        targets = _ocr_targets()
        sys_msg = (
            "You are a precise Vietnamese OCR specialist. Transcribe ONLY what is visibly printed or handwritten "
            "in the image. Preserve exact Vietnamese diacritics. If a field is genuinely blurred/illegible, write "
            "\"không đọc được\". Return concise JSON when structured fields are requested."
        )

        async def _call_one(fid: str, short: str, reas: str, max_tok: int) -> tuple[str, str, int]:
            req_kw = build_completion_kwargs(
                short_name=short,
                reasoning=reas,
                max_tokens=max_tok,
                tool_choice="auto",
            )
            # No tools needed for OCR consensus calls.
            req_kw.pop("tool_choice", None)
            msgs = [
                {"role": "system", "content": sys_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ]
            slot_id = 0
            try:
                if rate_limiter is not None:
                    slot_id, _ = await rate_limiter.acquire(
                        2500,
                        max_wait_sec=max(0.0, remaining - 20.0),
                    )
                resp = await client.chat.completions.create(
                    model=fid,
                    messages=msgs,  # type: ignore[arg-type]
                    timeout=call_timeout,
                    **req_kw,
                )
                content = ""
                if getattr(resp, "choices", None):
                    content = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                toks = int(getattr(usage, "total_tokens", 0) or 0)
                if rate_limiter is not None:
                    if slot_id > 0:
                        await rate_limiter.record_usage(slot_id, toks)
                    await rate_limiter.on_success()
                return short, strip_json_fences(content).strip(), toks
            except Exception as exc:
                if rate_limiter is not None and slot_id > 0:
                    await rate_limiter.release(slot_id)
                if rate_limiter is not None and (
                    isinstance(exc, RateLimitError) or getattr(exc, "status_code", None) == 429
                ):
                    await rate_limiter.on_rate_limit(5.0)
                return short, f"[ERROR: {type(exc).__name__}: {str(exc)[:120]}]", 0

        raw_results = await asyncio.gather(
            *[_call_one(fid, sn, reas, mt) for fid, sn, reas, mt in targets],
            return_exceptions=False,
        )
        readings: dict[str, str] = {}
        total_tokens = 0
        models_used: list[str] = []
        for (fid, _, _, _), (short, text, toks) in zip(targets, raw_results):
            models_used.append(fid)
            readings[short] = text
            total_tokens += toks

        decision, verdict_text = _compare_ocr_readings(readings)
        lat_ms = int((time.monotonic() - t0) * 1000)
        trajectory.record_orchestration(
            step=step_ref[0],
            role="ocr_consensus",
            models_used=models_used,
            decision=decision,
            detail=f"path={path} crop={crop} | {verdict_text[:300]}",
            latency_ms=lat_ms,
            total_tokens=total_tokens,
        )

        lines = [f"ocr_consensus({path}, crop={crop}):", verdict_text, ""]
        for sn, text in readings.items():
            lines.append(f"[{sn}]: {text}")
        return "\n".join(lines)

    return _ocr_consensus


def _is_verification_shell_command(cmd: str) -> bool:
    if not cmd:
        return False
    return bool(_VERIFY_SHELL_RE.search(cmd))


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
    model_map: dict[str, str] | None = None,
    enable_orchestration: bool = False,
    instruction_text: str = "",
    step_ref: list[int] | None = None,
) -> _AgentLoop:
    """Build the pure-Python async ReAct loop for one trial."""
    fallbacks = list(fallback_models or [])
    active_tool_schemas = tool_schemas if tool_schemas is not None else TOOL_SCHEMAS
    eff_model_map: dict[str, str] = dict(model_map or {})
    if not eff_model_map:
        eff_model_map[short_name] = full_model_id
        for fid, sn in fallbacks:
            eff_model_map.setdefault(sn, fid)
        if escalation_model is not None:
            eff_model_map.setdefault(escalation_model[1], escalation_model[0])
        if long_context_model is not None:
            eff_model_map.setdefault(long_context_model[1], long_context_model[0])
    step_box = step_ref if step_ref is not None else [0]
    warned_120 = False
    warned_60 = False
    recent_call_sigs: list[str] = []
    consecutive_dup_steps = 0
    consecutive_unchanged_gui_steps = 0
    consecutive_tool_errors = 0
    finish_rejections = 0
    unverified_mutation = False
    post_write_nudged = False
    pre_finish_audited = False
    escalated = False
    switched_long_context = False
    tool_choice_relaxed_global = False
    view_image_counts: dict[str, int] = {}
    tmp_distinct_images: set[str] = set()
    warned_tmp_many_images = False
    vision_boost_next_step = False
    # v3.0.0 multi-model orchestration state (active when enable_orchestration=True)
    orchestrated_step0 = False
    classified_task_type = "general"
    execution_plan_text = ""
    pro_boost_remaining = 0
    pro_boost_tier = "low"
    pro_boost_reason = ""
    pro_boost_ever_used = False
    last_tool_names: set[str] = set()
    last_used_gui_tool = False
    pre_write_gates_used = 0
    step28_checkpoint_fired = False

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
    ) -> dict[str, Any]:
        nonlocal escalated, consecutive_dup_steps, consecutive_tool_errors, consecutive_unchanged_gui_steps
        nonlocal pro_boost_remaining, pro_boost_tier, pro_boost_reason, pro_boost_ever_used
        if escalation_model is None:
            return {}
        esc_fid, esc_short = escalation_model

        if enable_orchestration:
            if target_override is not None:
                next_tier = _adapt_reasoning_for_model(esc_short, target_override)
            elif reason in {"vision_boost", "pre_finish_audit"}:
                next_tier = "low"
            elif pro_boost_remaining > 0 or pro_boost_ever_used:
                next_tier = "medium"
            else:
                next_tier = _adapt_reasoning_for_model(esc_short, escalation_reasoning)
            turns = 1 if reason in {"vision_boost", "pre_finish_audit"} else 2
            pro_boost_remaining = max(pro_boost_remaining, turns) if turns == 1 else turns
            pro_boost_tier = next_tier
            pro_boost_reason = reason
            if reason not in {"vision_boost", "pre_finish_audit"}:
                pro_boost_ever_used = True
            consecutive_dup_steps = 0
            consecutive_tool_errors = 0
            consecutive_unchanged_gui_steps = 0
            recent_call_sigs.clear()
            trajectory.record_orchestration(
                step=step_idx,
                role="pro_boost",
                models_used=[esc_fid],
                decision=f"{next_tier}x{pro_boost_remaining}",
                detail=f"reason={reason} (non-sticky)",
            )
            trajectory.record_error(
                step=step_idx,
                model=state.get("active_model_id") or full_model_id,
                error_type=f"escalate:{reason}",
                message=f"Non-sticky boost -> {esc_fid} (reasoning={next_tier}, turns={pro_boost_remaining})",
            )
            return {}

        active_fid = state.get("active_model_id") or full_model_id
        active_reasoning = (
            state["reasoning_override"] if state["reasoning_override"] is not None else reasoning
        )

        if active_fid == esc_fid:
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
            trajectory.record_error(
                step=step_idx,
                model=active_fid,
                error_type=f"escalate:{reason}",
                message=f"Reasoning escalated {active_reasoning} -> {target_reasoning}",
            )
            return {"reasoning_override": target_reasoning}

        if escalated:
            return {}
        raw_target = target_override if target_override is not None else escalation_reasoning
        target_reasoning = _adapt_reasoning_for_model(esc_short, raw_target)
        escalated = True
        consecutive_dup_steps = 0
        consecutive_tool_errors = 0
        consecutive_unchanged_gui_steps = 0
        recent_call_sigs.clear()
        next_tc = _next_tool_choice_for(esc_short, state.get("active_tool_choice") or tool_choice)
        trajectory.record_error(
            step=step_idx,
            model=active_fid,
            error_type=f"escalate:{reason}",
            message=f"Escalating {active_fid} -> {esc_fid} (reasoning={target_reasoning})",
        )
        return {
            "active_model_id": esc_fid,
            "active_short_name": esc_short,
            "reasoning_override": target_reasoning,
            "active_tool_choice": next_tc,
        }

    def _next_fallback_model(
        tried_models: set[str],
        *,
        prefer_higher_context_than: int | None = None,
    ) -> tuple[str, str] | None:
        candidates = [(fid, sn) for fid, sn in fallbacks if fid not in tried_models]
        if prefer_higher_context_than is not None:
            larger = [
                (fid, sn)
                for fid, sn in candidates
                if get_context_limit(sn) > prefer_higher_context_than
            ]
            return larger[0] if larger else None
        return candidates[0] if candidates else None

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

    async def _run_step0_orchestration(messages: list[dict[str, Any]], remaining: float) -> None:
        nonlocal orchestrated_step0, classified_task_type, execution_plan_text
        orchestrated_step0 = True
        if remaining < 90 or not eff_model_map:
            return
        user_idx = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
        if user_idx is None:
            return
        user_text = str(messages[user_idx].get("content") or "")
        if not user_text.strip():
            return

        # 1) Fast v-flash:off JSON classifier
        cls_fid, cls_short, cls_reas = select_role_model("classifier", eff_model_map)
        cls_timeout = min(20.0, max(5.0, remaining - 30.0))
        cls_data: dict[str, Any] = {}
        t0 = time.monotonic()
        try:
            cls_kw = build_completion_kwargs(
                short_name=cls_short,
                reasoning=cls_reas,
                max_tokens=512,
                tool_choice="auto",
                response_format={"type": "json_object"},
            )
            cls_kw.pop("tool_choice", None)
            cls_resp = await client.chat.completions.create(
                model=cls_fid,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Classify the task strictly as JSON with keys: "
                            "complexity ('simple'|'medium'|'complex'), "
                            "task_type ('cli_code'|'pdf_multi'|'data_audit'|'ocr'|'gui_desktop'|'gui_x11'|'web_api'|'general'), "
                            "has_irreversible_writes (bool), has_images_or_scans (bool), key_constraints (list of short strings)."
                        ),
                    },
                    {"role": "user", "content": user_text[:3500]},
                ],
                timeout=cls_timeout,
                **cls_kw,
            )
            raw_cls = (cls_resp.choices[0].message.content or "") if getattr(cls_resp, "choices", None) else ""
            cls_toks = int(getattr(getattr(cls_resp, "usage", None), "total_tokens", 0) or 0)
            parsed = json.loads(strip_json_fences(raw_cls))
            if isinstance(parsed, dict):
                cls_data = parsed
                classified_task_type = str(parsed.get("task_type") or "general").strip().lower()
            trajectory.record_orchestration(
                step=0,
                role="classifier",
                models_used=[cls_fid],
                decision=f"{cls_data.get('complexity', '?')}/{classified_task_type}",
                detail=f"writes={cls_data.get('has_irreversible_writes')} imgs={cls_data.get('has_images_or_scans')}",
                latency_ms=int((time.monotonic() - t0) * 1000),
                total_tokens=cls_toks,
            )
        except Exception as exc:
            trajectory.record_orchestration(
                step=0,
                role="classifier",
                models_used=[cls_fid],
                decision="fail_open",
                detail=f"{type(exc).__name__}: {str(exc)[:120]}",
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            return

        # 2) Conditional v-pro:low Planner
        needs_plan = (
            str(cls_data.get("complexity") or "").lower() == "complex"
            or bool(cls_data.get("has_irreversible_writes"))
            or classified_task_type in {"pdf_multi", "data_audit", "gui_desktop", "gui_x11"}
        )
        remaining_after = time_budget_sec - (time.monotonic() - started_at)
        if not needs_plan or "v-pro" not in eff_model_map or remaining_after < 110:
            return

        plan_fid, plan_short, plan_reas = select_role_model("planner", eff_model_map)
        plan_timeout = min(45.0, max(10.0, remaining_after - 40.0))
        t1 = time.monotonic()
        try:
            plan_kw = build_completion_kwargs(
                short_name=plan_short,
                reasoning=plan_reas,
                max_tokens=8192,
                tool_choice="auto",
            )
            plan_kw.pop("tool_choice", None)
            plan_resp = await client.chat.completions.create(
                model=plan_fid,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a concise task planner. Produce 5-8 crisp bullet points: exact steps, "
                            "key files/sources to inspect completely, exact output schema/keys, and trap checks "
                            "(only latest valid TOAN_PHAN backup chain, triple-key invoice matching, out-of-scope records, "
                            ".xlsx SpreadsheetML namespace, intentional blur -> 'không đọc được', single-script batching, "
                            "ocr_consensus for handwriting). Do NOT solve the task—only plan."
                        ),
                    },
                    {"role": "user", "content": user_text[:4000]},
                ],
                timeout=plan_timeout,
                **plan_kw,
            )
            plan_txt = (plan_resp.choices[0].message.content or "").strip() if getattr(plan_resp, "choices", None) else ""
            plan_toks = int(getattr(getattr(plan_resp, "usage", None), "total_tokens", 0) or 0)
            if plan_txt:
                capped_plan = plan_txt[:1500]
                execution_plan_text = capped_plan
                messages[user_idx] = {
                    **messages[user_idx],
                    "content": f"{user_text}\n\n[Execution Plan]\n{capped_plan}",
                }
            trajectory.record_orchestration(
                step=0,
                role="planner",
                models_used=[plan_fid],
                decision="planned" if plan_txt else "empty",
                detail=f"chars={len(plan_txt)}",
                latency_ms=int((time.monotonic() - t1) * 1000),
                total_tokens=plan_toks,
            )
        except Exception as exc:
            trajectory.record_orchestration(
                step=0,
                role="planner",
                models_used=[plan_fid],
                decision="fail_open",
                detail=f"{type(exc).__name__}: {str(exc)[:120]}",
                latency_ms=int((time.monotonic() - t1) * 1000),
            )

    async def _run_pre_write_gate(cmd: str, step_idx: int) -> tuple[str, list[str]]:
        """Run a 1-call v-pro:low policy gate before an irreversible remote write."""
        nonlocal pre_write_gates_used
        if "v-pro" not in eff_model_map:
            return "OK", []
        remaining_now = time_budget_sec - (time.monotonic() - started_at)
        if remaining_now < 60:
            return "OK", []
        pre_write_gates_used += 1
        gate_fid, gate_short, gate_reas = select_role_model("policy_gate", eff_model_map)
        gate_timeout = min(35.0, max(10.0, remaining_now - 20.0))
        t0 = time.monotonic()
        ctx_parts = []
        if instruction_text:
            ctx_parts.append(f"Instruction (excerpt):\n{instruction_text[:1500]}")
        if execution_plan_text:
            ctx_parts.append(f"Plan:\n{execution_plan_text[:700]}")
        ctx_parts.append(f"Pending command:\n{cmd[:2500]}")
        try:
            gate_kw = build_completion_kwargs(
                short_name=gate_short,
                reasoning=gate_reas,
                max_tokens=8192,
                tool_choice="auto",
                response_format={"type": "json_object"},
            )
            gate_kw.pop("tool_choice", None)
            resp = await client.chat.completions.create(
                model=gate_fid,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a fast pre-write safety/policy reviewer before an irreversible HTTP POST/PUT/DELETE/PATCH, "
                            "email send, or DB write. Check: (1) in-scope IDs only, (2) obvious policy violations/exceptions "
                            "(e.g. unreceipted/handwritten taxi, duplicate send, wrong triple-key, expired cutoff), "
                            "(3) schema/payload bugs (literal '\\\\n', filename instead of doc code, non-ASCII code like HĐTT). "
                            "Return STRICT JSON: {\"verdict\": \"OK\" or \"BLOCK\", \"issues\": [\"...\"]}. "
                            "Only BLOCK when there is a concrete error you can name clearly."
                        ),
                    },
                    {"role": "user", "content": "\n\n".join(ctx_parts)},
                ],
                timeout=gate_timeout,
                **gate_kw,
            )
            raw = (resp.choices[0].message.content or "") if getattr(resp, "choices", None) else ""
            toks = int(getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0)
            parsed = json.loads(strip_json_fences(raw))
            verdict = str(parsed.get("verdict") or "OK").strip().upper() if isinstance(parsed, dict) else "OK"
            issues = (
                [str(x) for x in (parsed.get("issues") or []) if str(x).strip()]
                if isinstance(parsed, dict)
                else []
            )
            if verdict != "BLOCK":
                verdict = "OK"
            trajectory.record_orchestration(
                step=step_idx,
                role="pre_write_gate",
                models_used=[gate_fid],
                decision=verdict,
                detail="; ".join(issues)[:300],
                latency_ms=int((time.monotonic() - t0) * 1000),
                total_tokens=toks,
            )
            return verdict, issues
        except Exception as exc:
            trajectory.record_orchestration(
                step=step_idx,
                role="pre_write_gate",
                models_used=[gate_fid],
                decision="fail_open",
                detail=f"{type(exc).__name__}: {str(exc)[:120]}",
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            return "OK", []

    async def call_llm(state: AgentState) -> dict[str, Any]:
        nonlocal tool_choice_relaxed_global, vision_boost_next_step
        nonlocal pro_boost_remaining, pro_boost_tier, pro_boost_reason
        step_box[0] = state["step"]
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

        if enable_orchestration and state["step"] == 0 and not orchestrated_step0:
            await _run_step0_orchestration(messages, remaining)
            remaining = time_budget_sec - (time.monotonic() - started_at)
            if remaining <= 5:
                trajectory.set_stop_reason("time_budget")
                return {"messages": messages, "done": True, "stop_reason": "time_budget"}

        tool_image_fallback = state["tool_image_fallback"]
        active_model_id = state.get("active_model_id") or full_model_id
        active_short_name = state.get("active_short_name") or short_name
        active_reasoning = (
            state["reasoning_override"] if state["reasoning_override"] is not None else reasoning
        )
        active_tool_choice = state.get("active_tool_choice") or tool_choice
        if not enable_orchestration and escalation_model is not None and active_model_id != escalation_model[0]:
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
        if enable_orchestration:
            if pro_boost_remaining > 0 and escalation_model is not None:
                esc_fid, esc_short = escalation_model
                active_model_id = esc_fid
                active_short_name = esc_short
                active_reasoning = _adapt_reasoning_for_model(esc_short, pro_boost_tier)
                active_max_tokens = 12288 if active_reasoning != "off" else active_max_tokens
                active_tool_choice = _next_tool_choice_for(esc_short, active_tool_choice)
                pro_boost_remaining -= 1
                boosted_this_call = True
                if vision_boost_next_step:
                    vision_boost_next_step = False
                if pro_boost_reason == "vision_boost":
                    trajectory.record_error(
                        step=state["step"],
                        model=persisted_model_id,
                        error_type="vision_boost",
                        message=f"1-step vision boost {persisted_model_id} -> {esc_fid} (reasoning={active_reasoning}, max_tokens={active_max_tokens})",
                    )
            elif (
                not last_used_gui_tool
                and "v-flash" in eff_model_map
                and (
                    state["last_prompt_tokens"] > 28_000
                    or bool(last_tool_names & {"write_file", "edit_file"})
                    or (classified_task_type == "cli_code" and state["step"] >= 1)
                )
            ):
                fc_fid, fc_short, fc_reas = select_role_model("fast_coder", eff_model_map)
                if fc_fid != active_model_id:
                    active_model_id = fc_fid
                    active_short_name = fc_short
                    active_reasoning = fc_reas
                    active_tool_choice = _next_tool_choice_for(fc_short, active_tool_choice)
                    boosted_this_call = True
                    trajectory.record_orchestration(
                        step=state["step"],
                        role="fast_coder",
                        models_used=[fc_fid],
                        decision="routed",
                        detail=f"last_tools={sorted(last_tool_names)} prompt_tok={state['last_prompt_tokens']}",
                    )
            elif vision_boost_next_step:
                vision_boost_next_step = False
        elif vision_boost_next_step:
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
                output_allowance = 3500 if reasoning_enabled else 1500
                est_tokens = (
                    estimate_messages_tokens(messages, state["last_prompt_tokens"])
                    + output_allowance
                )
                slot_id, waited_s = await rate_limiter.acquire(
                    est_tokens,
                    max_wait_sec=max(0.0, remaining - 15.0),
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
            if enable_orchestration:
                if active_short_name == "v-pro":
                    base_call_timeout = min(float(request_timeout_sec), 60.0)
                else:
                    base_call_timeout = min(float(request_timeout_sec), 45.0)
            elif active_short_name in {"v-swift", "v-flash"} and not reasoning_enabled_now:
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
                    alt = _next_fallback_model(tried_models)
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

                # 6a. Rate Limit (429): retry on the SAME model (all 3 models share the RPM/TPM bucket).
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
                        if not compacted_once and estimate_messages_tokens(messages, state["last_prompt_tokens"]) > 10_000:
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
                            rate_limit_attempts,
                            backoff_base_sec,
                            remaining,
                        )

                        if rate_limiter is not None and wait_s > 0:
                            await rate_limiter.on_rate_limit(wait_s)

                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:retry_{rate_limit_attempts + 1}",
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
                        rate_limit_attempts += 1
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
                    if isinstance(exc, APITimeoutError):
                        if enable_orchestration and active_short_name == "v-pro":
                            pro_boost_remaining = 0
                            exec_fid, exec_short, exec_reas = select_role_model("executor", eff_model_map)
                            if exec_fid == active_model_id and "v-flash" in eff_model_map:
                                exec_fid, exec_short, exec_reas = select_role_model("fast_coder", eff_model_map)
                            if exec_fid != active_model_id and exec_fid not in tried_models and remaining > 20:
                                trajectory.record_error(
                                    step=state["step"],
                                    model=active_model_id,
                                    error_type=f"{error_type}:failover_fast",
                                    message=f"v-pro timeout -> failing over immediately to {exec_fid} (pro_boost_remaining=0)",
                                    status_code=status_code,
                                    error_code=error_code,
                                    response_id=err_resp_id,
                                )
                                active_model_id = exec_fid
                                active_short_name = exec_short
                                active_reasoning = exec_reas
                                active_tool_choice = _next_tool_choice_for(exec_short, active_tool_choice)
                                active_max_tokens = persisted_max_tokens
                                drop_extra_body = False
                                tried_models.add(active_model_id)
                                transient_attempts = 0
                                continue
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
                    if transient_attempts < _MAX_TRANSIENT_RETRIES_PER_MODEL and remaining > 20:
                        wait_s = _retry_after_seconds(exc)
                        if wait_s is None:
                            jitter = random.uniform(0.0, 1.0) if backoff_base_sec > 0 else 0.0
                            wait_s = backoff_base_sec * (2**transient_attempts) + jitter
                        wait_s = min(wait_s, max(0.0, remaining - 15.0))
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
                    if alt is not None and remaining > 20:
                        next_fid, next_short = alt
                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:fallback_transient",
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
                    if state["step"] == 0 and _is_harbor_retryable_infra_error(exc):
                        trajectory.set_stop_reason("infra_error")
                        raise exc
                    if remaining <= 20:
                        stop = "time_budget"
                    elif isinstance(exc, APITimeoutError):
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
                lowered = step_down_reasoning(active_short_name, active_reasoning)
                if (content or "").strip():
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Output hit max_tokens before a tool call. Call one concise tool now.",
                        }
                    )
                elif lowered is not None:
                    updates["reasoning_override"] = lowered
                elif current_mt < 16384:
                    updates["max_tokens_override"] = 16384
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Output hit max_tokens before a tool call. Call one concise tool now.",
                        }
                    )

                if lowered is not None and (content or "").strip():
                    updates["reasoning_override"] = lowered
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
        nonlocal warned_120, warned_60, consecutive_dup_steps
        nonlocal consecutive_unchanged_gui_steps, consecutive_tool_errors
        nonlocal finish_rejections, unverified_mutation, post_write_nudged, pre_finish_audited
        nonlocal warned_tmp_many_images, vision_boost_next_step
        nonlocal pro_boost_remaining, pro_boost_tier, pro_boost_reason
        nonlocal last_tool_names, last_used_gui_tool, step28_checkpoint_fired
        step_box[0] = state["step"]
        messages = list(state["messages"])
        last = messages[-1]
        tool_calls = last.get("tool_calls") or []
        tool_image_fallback = state["tool_image_fallback"]

        log_results: list[dict[str, Any]] = []
        pending_user_images: list[dict[str, Any]] = []
        finished = False
        last_tool_msg: dict[str, Any] | None = None
        sig_parts: list[str] = []
        step_tool_names: set[str] = set()
        step_used_gui = False
        non_finish_calls = 0
        non_finish_errors = 0
        esc_updates: dict[str, Any] = {}
        same_image_loop_warning = False
        tmp_many_images_warning = False
        vision_boost_notice = False
        gui_act_called = False
        any_gui_screen_changed = False
        all_gui_screen_unchanged = True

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
            step_tool_names.add(name)
            if name in {"gui_act", "gui_screenshot"}:
                step_used_gui = True
            if name != "finish":
                sig_parts.append(f"{name}:{raw_args.strip()}")

            remaining_for_tool = time_budget_sec - (time.monotonic() - started_at)
            max_tool_timeout = max(5, int(remaining_for_tool - 10))
            gate_blocked_msg: str | None = None
            if (
                enable_orchestration
                and name == "run_shell"
                and pre_write_gates_used < 2
            ):
                cmd_check = ""
                try:
                    parsed_sh = json.loads(raw_args)
                    if isinstance(parsed_sh, dict):
                        cmd_check = str(parsed_sh.get("command") or "")
                except Exception:
                    cmd_check = raw_args
                if _is_irreversible_remote_write(cmd_check):
                    verdict, issues = await _run_pre_write_gate(cmd_check, state["step"])
                    if verdict == "BLOCK":
                        bullet = "\n".join(f"- {it}" for it in (issues or ["Policy/schema issue detected."]))
                        gate_blocked_msg = (
                            f"PRE-WRITE GATE BLOCKED this command before execution:\n{bullet}\n"
                            "Fix the script/payload and re-run (or verify live state first)."
                        )
            if gate_blocked_msg is not None:
                from .tools import ToolResult

                result = ToolResult(text=gate_blocked_msg, is_error=True)
            else:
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
                        and remaining_for_tool >= 100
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
                        esc = _try_escalate(state, "pre_finish_audit", state["step"])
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
                            if enable_orchestration and pro_boost_remaining < 1:
                                pro_boost_remaining = 1
                                pro_boost_tier = "low"
                                pro_boost_reason = "vision_boost"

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
                    if consecutive_tool_errors >= 2:
                        esc = _try_escalate(state, "consecutive_tool_errors", state["step"])
                        if esc:
                            esc_updates.update(esc)
                else:
                    consecutive_tool_errors = 0

            gui_made_progress = gui_act_called and any_gui_screen_changed
            if gui_act_called:
                if any_gui_screen_changed:
                    consecutive_unchanged_gui_steps = 0
                elif all_gui_screen_unchanged:
                    consecutive_unchanged_gui_steps += 1
                    if consecutive_unchanged_gui_steps >= 2:
                        esc = _try_escalate(
                            state,
                            "gui_no_screen_change",
                            state["step"],
                        )
                        if esc:
                            esc_updates.update(esc)

            step_sig = "|".join(sig_parts)
            if gui_made_progress:
                consecutive_dup_steps = 0
            elif step_sig and step_sig in recent_call_sigs:
                consecutive_dup_steps += 1
                if consecutive_dup_steps >= 2:
                    repeat_stop = True
                elif last_tool_msg is not None:
                    _inject_notice(
                        "\n[System notice: You already ran this exact tool call. Do NOT repeat identical commands; "
                        "either change your logic to fix remaining issues, or if outputs are written and verified, call finish immediately.]",
                    )
                    esc = _try_escalate(
                        state,
                        "duplicate_call",
                        state["step"],
                    )
                    if esc:
                        esc_updates.update(esc)
            else:
                consecutive_dup_steps = 0
            if step_sig and not esc_updates:
                recent_call_sigs.append(step_sig)
                if len(recent_call_sigs) > 8:
                    del recent_call_sigs[:-8]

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
                    "as images are dropped from context after 2 turns. For handwritten receipts/names/amounts, "
                    "call ocr_consensus(path, crop=..., question=...) to cross-check across all 3 models.]",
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
            if (
                enable_orchestration
                and not step28_checkpoint_fired
                and next_step == 28
                and remaining >= 90
            ):
                step28_checkpoint_fired = True
                if pro_boost_remaining == 0 and escalation_model is not None:
                    pro_boost_remaining = 1
                    pro_boost_tier = "low"
                    pro_boost_reason = "step28_checkpoint"
                    trajectory.record_orchestration(
                        step=next_step,
                        role="step28_checkpoint",
                        models_used=[escalation_model[0]],
                        decision="lowx1",
                        detail="Step 28 wrap-up checkpoint (non-sticky)",
                    )
                else:
                    trajectory.record_orchestration(
                        step=next_step,
                        role="step28_checkpoint",
                        models_used=[],
                        decision="notice_only",
                        detail="Step 28 wrap-up checkpoint",
                    )
                _inject_notice(
                    "\n[System notice: Step 28 checkpoint — stop exploring and focus strictly on finishing all "
                    "remaining required writes/outputs and verifying them before the time budget runs out. "
                    "Batch remaining work into one script/action sequence.]",
                )
            if remaining <= 60 and not warned_60:
                warned_60 = True
                warned_120 = True
                _inject_notice(
                    f"\n[System notice: ~{max(0, int(remaining))}s remaining! Write final output files immediately, verify them, and call finish.]",
                )
            elif remaining <= 120 and not warned_120:
                warned_120 = True
                _inject_notice(
                    f"\n[System notice: ~{max(0, int(remaining))}s remaining. Finalize calculations, write required output files now, and verify them.]",
                )
            if max_steps is not None:
                steps_left = max_steps - next_step
                if steps_left in (1, 2, 3):
                    _inject_notice(
                        f"\n[System notice: {steps_left} step(s) remaining; finalize and verify outputs then call finish.]",
                    )

        last_tool_names = step_tool_names
        last_used_gui_tool = step_used_gui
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
