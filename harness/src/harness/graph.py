"""Pure-Python async ReAct loop with VNPT rate-limit pacing and error recovery."""
from __future__ import annotations

import asyncio
import json
import random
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
- read_file(path, start_line, end_line): read UTF-8 text with line numbers.
- write_file(path, content): write UTF-8 file (creates parent dirs).
- edit_file(path, old_text, new_text): replace one unique snippet in a UTF-8 file.
- view_image(path, max_side, crop): inspect PNG/JPEG (crop [x1,y1,x2,y2] for fine details).
- finish(summary): stop only after required outputs and state changes are verified.

Rules:
1. Only final container state (/app/output/*, DB/web/GUI state) is graded—never chat text.
2. Be fast and token-efficient: batch initial inspections, use parallel tool calls, keep assistant prose empty or minimal. Trust the `[Environment]` summary at the top of the prompt — do NOT waste steps running `which`/`pip list`/`python3 --version` for tools already listed.
3. Read ALL policy/instruction/addendum PDFs COMPLETELY (`pdftotext -layout <pdf> -` if installed, else Python); if empty or garbled (scanned PDF), render with `pdftoppm -png -r 200` and inspect via view_image. Never `cat` binary files or dump huge HTML to stdout.
4. For invoices/receipts/images: inspect the FULL image once (`max_side=1600` if dense), transcribe all key fields, rows, numbers, and dates immediately into notes or a file, and proceed straight to computation/submission. NEVER slice, binarize, or re-crop an already-legible image with `convert`/`PIL` (e.g., `colA.png`, strips); only use 1-2 targeted crops if a digit/word is genuinely illegible.
5. For Excel workbooks: check if `openpyxl` is installed first (otherwise use `zipfile`+`xml.etree.ElementTree` or `libreoffice`); preserve existing sheets, styles, and untouched cells; check whether formulas or values are requested; verify written cells.
6. For HTML/web apps (`/app/.session`), inspect HTML/JS structure with ONE short Python script (`html.parser` or regex on `<script>`/`<a href>`/`<form>`) to discover routes/API endpoints — NEVER dump raw HTML pages with bare `curl` or guess random `/api/...` paths one-by-one. Never modify unrelated records or source files.
7. Write ONE clean reusable script (`/tmp/solve.py`) via write_file and patch with edit_file; avoid repeating long inline heredocs.
8. Before calling finish, verify every output file exists, matches exact schema/types/encoding, and satisfies all policy clauses & edge cases (cutoff dates, exclusions, tie-breakers, reason codes). Do not repeat identical commands.
"""

GUI_SYSTEM_ADDENDUM = """
GUI Tools:
- gui_screenshot(max_side, crop, grid): capture screen with optional coordinate-grid overlay. Coordinates are ALWAYS in original screen pixels (never resized image pixels).
- gui_act(actions): execute one or more deterministic GUI actions in order following the tool schema.

GUI Rules:
- Use `crop` `[x1,y1,x2,y2]` to read small text, numbers, stamps, or signatures accurately.
- Batch consecutive deterministic clicks/typing/keys/scrolls (up to 30 actions) in ONE `gui_act` call when target coordinates are known, and write `/app/output/*` promptly once facts are collected.
- For `gui_desktop`: Chromium runs in a **separate container** (`gui.local:8000` ONLY serves `/v1/screenshot` and `/v1/action`, already wrapped by `gui_screenshot` and `gui_act`). NEVER run `curl` against `gui.local` or browser-bar hostnames (`erp.local`, etc.), and NEVER probe `DISPLAY=:99` or `xdotool` in `gui_desktop` mode — open PDF links, navigate, and read pages strictly via `gui_screenshot` and `gui_act`; use `run_shell`/`write_file` ONLY for local math and writing `/app/output/*`.
- Re-capture a screenshot after state-changing submissions to confirm persistence before calling finish.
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
_RATE_LIMIT_WAIT_MULTS = (3, 6, 10, 15, 20, 25)
_MAX_TRANSIENT_RETRIES_PER_MODEL = 2
_MAX_TEXT_ONLY_RETRIES = 2
_MAX_LENGTH_RETRIES = 3
_MAX_FINISH_REJECTIONS = 2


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
    """Compute wait duration for HTTP 429, aligning early retries to wall-clock minute boundary."""
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return max(0.0, min(retry_after, remaining - 15.0))
    if backoff_base_sec <= 0.0:
        return 0.0

    now_ts = time.time() if wall_now is None else wall_now
    secs_to_next_min = 60.0 - (now_ts % 60.0)
    if attempt == 0 and secs_to_next_min <= 45.0:
        wait_s = secs_to_next_min + 1.5 + random.uniform(0.0, 1.0)
    elif attempt == 1 and secs_to_next_min <= 50.0:
        wait_s = secs_to_next_min + 1.5 + random.uniform(0.0, 1.0)
    else:
        mult = _RATE_LIMIT_WAIT_MULTS[min(attempt, len(_RATE_LIMIT_WAIT_MULTS) - 1)]
        wait_s = backoff_base_sec * mult + random.uniform(0.0, 2.0)

    return max(0.0, min(wait_s, remaining - 15.0))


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
) -> _AgentLoop:
    """Build the pure-Python async ReAct loop for one trial."""
    fallbacks = list(fallback_models or [])
    active_tool_schemas = tool_schemas if tool_schemas is not None else TOOL_SCHEMAS
    warned_120 = False
    warned_60 = False
    recent_call_sigs: list[str] = []
    consecutive_dup_steps = 0
    consecutive_tool_errors = 0
    finish_rejections = 0
    escalated = False
    switched_long_context = False
    tool_choice_relaxed_global = False
    view_image_counts: dict[str, int] = {}
    tmp_view_image_count = 0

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
        nonlocal escalated
        if escalation_model is None:
            return {}
        esc_fid, esc_short = escalation_model
        active_fid = state.get("active_model_id") or full_model_id
        active_reasoning = (
            state["reasoning_override"] if state["reasoning_override"] is not None else reasoning
        )
        raw_target = target_override if target_override is not None else escalation_reasoning
        target_reasoning = _adapt_reasoning_for_model(esc_short, raw_target)

        if active_fid == esc_fid:
            if _reasoning_rank(esc_short, active_reasoning) >= _reasoning_rank(esc_short, target_reasoning):
                return {}
            escalated = True
            trajectory.record_error(
                step=step_idx,
                model=active_fid,
                error_type=f"escalate:{reason}",
                message=f"Reasoning escalated {active_reasoning} -> {target_reasoning}",
            )
            return {"reasoning_override": target_reasoning}

        if escalated:
            return {}
        escalated = True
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

    async def call_llm(state: AgentState) -> dict[str, Any]:
        nonlocal tool_choice_relaxed_global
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
                slot_id, _ = await rate_limiter.acquire(
                    est_tokens,
                    max_wait_sec=max(0.0, remaining - 15.0),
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

            call_timeout = min(float(request_timeout_sec), max(10.0, remaining - 5.0))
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
                if rate_limiter is not None and slot_id > 0:
                    u = getattr(response, "usage", None)
                    used = int(getattr(u, "total_tokens", 0) or 0)
                    await rate_limiter.record_usage(slot_id, used)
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
                            await rate_limiter.record_rate_limit(wait_s)

                        trajectory.record_error(
                            step=state["step"],
                            model=active_model_id,
                            error_type=f"{error_type}:retry_{rate_limit_attempts + 1}",
                            message=f"{error_message} (sleep {wait_s:.1f}s)",
                            status_code=status_code,
                            error_code=error_code,
                            response_id=err_resp_id,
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
                    trajectory.set_stop_reason("infra_error")
                    raise exc

                # 6b. Other transient errors (500/503, timeout, connection error).
                is_transient = isinstance(
                    exc, (InternalServerError, APITimeoutError, APIConnectionError)
                ) or (status_code is not None and status_code >= 500)
                if is_transient:
                    if isinstance(exc, APITimeoutError) and active_reasoning not in {"", "off", "false", "0", "none"}:
                        active_reasoning = "off"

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
                    if _is_harbor_retryable_infra_error(exc):
                        trajectory.set_stop_reason("infra_error")
                        raise exc
                    stop = "api_timeout" if isinstance(exc, APITimeoutError) else "api_error"
                    trajectory.set_stop_reason(stop)
                    return {
                        "messages": messages,
                        "active_model_id": active_model_id,
                        "active_short_name": active_short_name,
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
            if last_exc is not None and _is_harbor_retryable_infra_error(last_exc):
                trajectory.set_stop_reason("infra_error")
                raise last_exc
            trajectory.set_stop_reason("no_response")
            return {
                "messages": messages,
                "active_model_id": active_model_id,
                "active_short_name": active_short_name,
                "done": True,
                "stop_reason": "no_response",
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

        updates: dict[str, Any] = {
            "messages": messages,
            "tool_image_fallback": tool_image_fallback,
            "active_model_id": active_model_id,
            "active_short_name": active_short_name,
            "active_tool_choice": active_tool_choice,
            "reasoning_override": active_reasoning,
            "max_tokens_override": active_max_tokens,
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
        nonlocal consecutive_tool_errors, finish_rejections, tmp_view_image_count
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
        esc_updates: dict[str, Any] = {}
        crop_loop_warning = False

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
                    else:
                        finished = True
                else:
                    finished = True
            else:
                non_finish_calls += 1
                if result_is_error:
                    non_finish_errors += 1
                if name == "view_image":
                    img_path = (result.image_path or "").strip()
                    if not img_path:
                        try:
                            parsed_args = json.loads(raw_args)
                            if isinstance(parsed_args, dict):
                                img_path = str(parsed_args.get("path") or "").strip()
                        except Exception:
                            img_path = ""
                    if img_path:
                        view_image_counts[img_path] = view_image_counts.get(img_path, 0) + 1
                        if view_image_counts[img_path] >= 3:
                            crop_loop_warning = True
                        if img_path.startswith("/tmp/"):
                            tmp_view_image_count += 1
                            if tmp_view_image_count >= 4:
                                crop_loop_warning = True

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

            step_sig = "|".join(sig_parts)
            if step_sig and step_sig in recent_call_sigs:
                consecutive_dup_steps += 1
                if consecutive_dup_steps >= 2:
                    repeat_stop = True
                elif last_tool_msg is not None:
                    _append_step_notice(
                        last_tool_msg,
                        "\n[System notice: You already ran this exact tool call. Do NOT repeat identical commands; "
                        "either change your logic to fix remaining issues, or if outputs are written and verified, call finish immediately.]",
                    )
                    esc = _try_escalate(
                        state,
                        "duplicate_call",
                        state["step"],
                        target_override="low",
                    )
                    if esc:
                        esc_updates.update(esc)
            else:
                consecutive_dup_steps = 0
            if step_sig:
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
            if crop_loop_warning:
                _append_step_notice(
                    last_tool_msg,
                    "\n[System notice: Stop cropping/re-viewing images! You already inspected the image. "
                    "Transcribe the values you have, run your calculation, write the required /app/output/* files, and call finish.]",
                )
            remaining = time_budget_sec - (time.monotonic() - started_at)
            if remaining <= 60 and not warned_60:
                warned_60 = True
                warned_120 = True
                _append_step_notice(
                    last_tool_msg,
                    f"\n[System notice: ~{max(0, int(remaining))}s remaining! Write final output files immediately, verify them, and call finish.]",
                )
            elif remaining <= 120 and not warned_120:
                warned_120 = True
                _append_step_notice(
                    last_tool_msg,
                    f"\n[System notice: ~{max(0, int(remaining))}s remaining. Finalize calculations, write required output files now, and verify them.]",
                )
            if max_steps is not None:
                steps_left = max_steps - next_step
                if steps_left in (1, 2, 3):
                    _append_step_notice(
                        last_tool_msg,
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
