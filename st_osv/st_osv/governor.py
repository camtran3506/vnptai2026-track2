"""LLM gateway, suffix model resolver, rolling-window rate governor, and trajectory logger."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harbor.models.agent.context import AgentContext, ModelUsage
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from st_osv.types import LLMResponse, ModelTier

logger = logging.getLogger(__name__)

VALID_PRO_REASONING_EFFORTS = frozenset({"low", "medium", "xhigh"})
MIN_REASONING_MAX_TOKENS = 8192
MAX_AUTO_RETRY_TOKENS = 32768
WINDOW_SECONDS = 60.0

# Phase 1 limits: 20 RPM, 200k TPM split 6:5:4 (80k / 66.7k / 53.3k).
# Target safe headroom below hard ceilings to avoid 429 bursts under -n 4.
DEFAULT_RPM_LIMIT = 19
DEFAULT_TOTAL_TPM_LIMIT = 192_000
DEFAULT_TIER_TPM_LIMITS: dict[ModelTier, int] = {
    ModelTier.FLASH: 77_000,
    ModelTier.SWIFT: 64_000,
    ModelTier.PRO: 51_000,
}


def _parse_positive_int_env(name: str, default: int) -> int:
    """Parse a positive integer override from env, ignoring invalid values with a warning."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning(
            "Ignoring invalid integer env var %s=%r; using default %d",
            name,
            raw,
            default,
        )
        return default
    if val <= 0:
        logger.warning(
            "Ignoring non-positive env var %s=%d; using default %d",
            name,
            val,
            default,
        )
        return default
    return val


def _build_default_tier_tpm_limits() -> dict[ModelTier, int]:
    return {
        ModelTier.FLASH: _parse_positive_int_env(
            "ST_OSV_FLASH_TPM_LIMIT", DEFAULT_TIER_TPM_LIMITS[ModelTier.FLASH]
        ),
        ModelTier.SWIFT: _parse_positive_int_env(
            "ST_OSV_SWIFT_TPM_LIMIT", DEFAULT_TIER_TPM_LIMITS[ModelTier.SWIFT]
        ),
        ModelTier.PRO: _parse_positive_int_env(
            "ST_OSV_PRO_TPM_LIMIT", DEFAULT_TIER_TPM_LIMITS[ModelTier.PRO]
        ),
    }

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_PRO_EFFORT_STEPDOWN: dict[str, str | None] = {
    "xhigh": "medium",
    "medium": "low",
    "low": None,
}
_CONTEXT_OVERFLOW_HINTS = (
    "context length",
    "maximum context",
    "too many tokens",
    "token limit",
    "exceeds the maximum",
    "prompt is too long",
    "context_length_exceeded",
)
_FORMAT_500_HINTS = (
    "invalid",
    "unsupported",
    "bad request",
    "reasoning_effort",
    "parameter",
    "schema",
    "malformed",
    "missing required",
    "not allowed",
    "enable_thinking",
)


def parse_models_env(models_env: str | None = None) -> dict[str, str]:
    """Resolve model IDs strictly by suffix from VNPTAI_MODELS.

    Never assumes index 0 is any particular model (Phase 2 puts v-flash first).
    """
    raw = models_env if models_env is not None else os.environ.get("VNPTAI_MODELS", "")
    mapping: dict[str, str] = {}
    for item in raw.split(","):
        model_id = item.strip()
        if not model_id:
            continue
        suffix = model_id.split("/")[-1].strip()
        mapping[suffix] = model_id
    return mapping


def resolve_model_id(tier: ModelTier, model_map: dict[str, str]) -> str:
    """Resolve a ModelTier to its runtime model ID by suffix."""
    if tier.value in model_map:
        return model_map[tier.value]
    if len(model_map) == 1:
        return next(iter(model_map.values()))
    raise ValueError(
        f"Model tier '{tier.value}' not found in configured VNPTAI_MODELS suffixes: "
        f"{sorted(model_map.keys())}"
    )


def validate_reasoning_params(
    tier: ModelTier,
    thinking: bool,
    reasoning_effort: str | None,
    max_tokens: int | None,
) -> tuple[dict[str, Any] | None, str | None, int | None]:
    """Validate and build per-tier reasoning parameters per LLM API v1.2.

    Returns (extra_body, effective_reasoning_effort, effective_max_tokens).
    """
    if tier == ModelTier.PRO:
        if reasoning_effort is not None:
            if reasoning_effort not in VALID_PRO_REASONING_EFFORTS:
                raise ValueError(
                    f"Unsupported reasoning_effort '{reasoning_effort}' for v-pro. "
                    f"Allowed values: {sorted(VALID_PRO_REASONING_EFFORTS)}"
                )
            eff = reasoning_effort
        elif thinking:
            eff = "medium"
        else:
            eff = None
        eff_max = max_tokens
        if eff is not None:
            eff_max = max(eff_max or 0, MIN_REASONING_MAX_TOKENS)
        return None, eff, eff_max

    # v-flash and v-swift use extra_body.chat_template_kwargs.enable_thinking
    if reasoning_effort is not None:
        raise ValueError(
            f"reasoning_effort is only supported on v-pro, not {tier.value}"
        )
    extra_body = {"chat_template_kwargs": {"enable_thinking": bool(thinking)}}
    eff_max = max_tokens
    if thinking:
        eff_max = max(eff_max or 0, MIN_REASONING_MAX_TOKENS)
    return extra_body, None, eff_max


def sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of messages with any image_url stripped from system messages."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "system" and isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    logger.warning("Stripped disallowed image_url from system message.")
                    continue
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
                elif isinstance(part, str):
                    text_parts.append(part)
            new_msg = dict(msg)
            new_msg["content"] = "\n".join(p for p in text_parts if p)
            cleaned.append(new_msg)
        else:
            cleaned.append(msg)
    return cleaned


def estimate_messages_tokens(messages: list[dict[str, Any]], max_tokens: int | None) -> int:
    """Rough token estimate for rolling TPM reservation (conservative but fast)."""
    char_count = 0
    image_tokens = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            char_count += len(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    char_count += len(str(part))
                elif part.get("type") == "text":
                    char_count += len(str(part.get("text", "")))
                elif part.get("type") == "image_url":
                    # Images cost ~1 token per 1024px; reserve ~1024 tokens conservatively.
                    image_tokens += 1024
                else:
                    char_count += len(json.dumps(part, ensure_ascii=False))
        else:
            char_count += len(str(content or ""))
        if msg.get("tool_calls"):
            char_count += len(json.dumps(msg["tool_calls"], ensure_ascii=False))
    prompt_est = max(64, char_count // 4 + image_tokens)
    output_est = min(max_tokens or 1024, 1536)
    return prompt_est + output_est


def is_context_overflow_error(exc: Exception) -> bool:
    """Detect whether a BadRequestError likely indicates context overflow."""
    msg = str(exc).lower()
    return any(hint in msg for hint in _CONTEXT_OVERFLOW_HINTS)


_TRANSIENT_GATEWAY_HINTS = (
    "upstream server",
    "bad gateway",
    "gateway timeout",
    "service unavailable",
    "temporarily unavailable",
)


def is_format_error_500(exc: Exception) -> bool:
    """Detect HTTP 500 errors caused by invalid request params/format.

    Always treats 502/503/504 and upstream/gateway errors as transient.
    """
    status_code = getattr(exc, "status_code", None)
    if status_code is not None and status_code != 500:
        return False
    msg = str(exc).lower()
    if any(hint in msg for hint in _TRANSIENT_GATEWAY_HINTS):
        return False
    return any(hint in msg for hint in _FORMAT_500_HINTS)


def _strip_images_and_redact(value: Any, secret: str) -> Any:
    """Recursively replace base64 image data URIs with sha256/len metadata and redact api_key."""
    if isinstance(value, str):
        match = _DATA_URI_RE.match(value)
        if match:
            mime, payload = match.group(1), match.group(2)
            digest = hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()[:16]
            return {
                "type": "image_ref",
                "mime": mime,
                "len": len(payload),
                "sha256": digest,
            }
        if secret and secret in value:
            value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, dict):
        return {str(k): _strip_images_and_redact(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_images_and_redact(item, secret) for item in value]
    return value


def extract_json_object(text: str) -> dict[str, Any]:
    """Strip markdown fences and parse a JSON object from model output."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty JSON response text")

    candidates: list[str] = [stripped]
    for match in _FENCE_RE.finditer(stripped):
        candidates.insert(0, match.group(1).strip())

    # Also try outermost balanced {...} slice if prose surrounds JSON
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    last_err: Exception | None = None
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise ValueError(f"Failed to parse JSON object from model output: {last_err}")


def _extract_retry_after(exc: Exception) -> float | None:
    """Best-effort extraction of Retry-After header from an OpenAI API exception."""
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(raw)
        return val if val >= 0 else None
    except ValueError:
        return None


def _compact_messages_for_overflow(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggressively truncate bulky middle messages on a context-overflow BadRequest."""
    compacted: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        new_msg = dict(msg)
        content = msg.get("content")
        # Keep system message intact as much as possible, trim huge user/tool text.
        limit = 8000 if idx == 0 else 12000
        if isinstance(content, str) and len(content) > limit:
            new_msg["content"] = (
                content[: limit // 2]
                + "\n...[COMPACTED FOR CONTEXT LIMIT]...\n"
                + content[-(limit // 2) :]
            )
        elif isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    txt = str(part.get("text", ""))
                    if len(txt) > limit:
                        part = dict(part)
                        part["text"] = (
                            txt[: limit // 2]
                            + "\n...[COMPACTED FOR CONTEXT LIMIT]...\n"
                            + txt[-(limit // 2) :]
                        )
                new_parts.append(part)
            new_msg["content"] = new_parts
        compacted.append(new_msg)
    return compacted


@dataclass
class _WindowEntry:
    timestamp: float
    tier: ModelTier
    tokens: int


@dataclass
class _GovernorBucket:
    rpm_limit: int = field(
        default_factory=lambda: _parse_positive_int_env("ST_OSV_RPM_LIMIT", DEFAULT_RPM_LIMIT)
    )
    total_tpm_limit: int = field(
        default_factory=lambda: _parse_positive_int_env(
            "ST_OSV_TOTAL_TPM_LIMIT", DEFAULT_TOTAL_TPM_LIMIT
        )
    )
    tier_tpm_limits: dict[ModelTier, int] = field(default_factory=_build_default_tier_tpm_limits)
    entries: deque[_WindowEntry] = field(default_factory=deque)

    def prune(self, now: float) -> None:
        cutoff = now - WINDOW_SECONDS
        while self.entries and self.entries[0].timestamp <= cutoff:
            self.entries.popleft()

    def _compute_wait(
        self,
        entries: list[_WindowEntry],
        now: float,
        tier: ModelTier,
        est_tokens: int,
    ) -> float:
        wait = 0.0

        # 1. Global RPM check
        if len(entries) >= self.rpm_limit:
            oldest = entries[0].timestamp
            wait = max(wait, (oldest + WINDOW_SECONDS) - now)

        # 2. Global TPM check (allow single oversized request if window empty)
        total_used = sum(e.tokens for e in entries)
        if entries and total_used + est_tokens > self.total_tpm_limit:
            deficit = (total_used + est_tokens) - self.total_tpm_limit
            freed = 0
            for entry in entries:
                freed += entry.tokens
                if freed >= deficit:
                    wait = max(wait, (entry.timestamp + WINDOW_SECONDS) - now)
                    break

        # 3. Per-tier TPM check (allow single oversized request if tier empty)
        tier_entries = [e for e in entries if e.tier == tier]
        tier_limit = self.tier_tpm_limits.get(tier, self.total_tpm_limit)
        tier_used = sum(e.tokens for e in tier_entries)
        if tier_entries and tier_used + est_tokens > tier_limit:
            deficit = (tier_used + est_tokens) - tier_limit
            freed = 0
            for entry in tier_entries:
                freed += entry.tokens
                if freed >= deficit:
                    wait = max(wait, (entry.timestamp + WINDOW_SECONDS) - now)
                    break

        return max(0.0, wait)

    def required_wait(self, now: float, tier: ModelTier, est_tokens: int) -> float:
        """Compute minimum seconds to wait before admitting (tier, est_tokens)."""
        self.prune(now)
        return self._compute_wait(list(self.entries), now, tier, est_tokens)

    def estimated_wait(self, now: float, tier: ModelTier, est_tokens: int) -> float:
        """Non-blocking estimate of seconds before admitting (tier, est_tokens)."""
        cutoff = now - WINDOW_SECONDS
        active = [e for e in list(self.entries) if e.timestamp > cutoff]
        return self._compute_wait(active, now, tier, est_tokens)

    def pick_available_tier(
        self,
        now: float,
        candidates: list[ModelTier],
        est_tokens: int,
        max_acceptable_wait: float = 3.0,
    ) -> ModelTier:
        """Return first candidate with wait <= max_acceptable_wait, else smallest wait."""
        if not candidates:
            raise ValueError("candidates must be non-empty")
        waits: list[tuple[ModelTier, float]] = []
        for tier in candidates:
            wait = self.estimated_wait(now, tier, est_tokens)
            if wait <= max_acceptable_wait:
                return tier
            waits.append((tier, wait))
        return min(waits, key=lambda pair: pair[1])[0]

    def reserve(self, now: float, tier: ModelTier, est_tokens: int) -> _WindowEntry:
        self.prune(now)
        entry = _WindowEntry(timestamp=now, tier=tier, tokens=max(0, est_tokens))
        self.entries.append(entry)
        return entry

    def reconcile(self, entry: _WindowEntry, actual_tokens: int) -> None:
        if actual_tokens > 0:
            entry.tokens = actual_tokens

    def rollover_wait(self, now: float, tier: ModelTier | None = None) -> float:
        self.prune(now)
        candidates = (
            [e for e in self.entries if e.tier == tier] if tier is not None else list(self.entries)
        )
        if not candidates:
            return 2.0
        oldest = candidates[0].timestamp
        return max(1.0, (oldest + WINDOW_SECONDS) - now)


# Process-wide shared governor state keyed by api_key hash.
_BUCKETS: dict[str, _GovernorBucket] = {}
_LOOP_LOCKS: dict[tuple[str, int], asyncio.Lock] = {}


def _get_bucket(api_key: str) -> _GovernorBucket:
    key_hash = hashlib.sha256((api_key or "default").encode("utf-8")).hexdigest()[:16]
    bucket = _BUCKETS.get(key_hash)
    if bucket is None:
        bucket = _GovernorBucket()
        _BUCKETS[key_hash] = bucket
    return bucket


def _get_bucket_and_lock(api_key: str) -> tuple[_GovernorBucket, asyncio.Lock]:
    key_hash = hashlib.sha256((api_key or "default").encode("utf-8")).hexdigest()[:16]
    bucket = _get_bucket(api_key)
    loop_id = id(asyncio.get_running_loop())
    lock_key = (key_hash, loop_id)
    lock = _LOOP_LOCKS.get(lock_key)
    if lock is None:
        lock = asyncio.Lock()
        _LOOP_LOCKS[lock_key] = lock
    return bucket, lock


def reset_governor_state() -> None:
    """Clear process-wide governor buckets and locks (intended for unit tests)."""
    _BUCKETS.clear()
    _LOOP_LOCKS.clear()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


class LLMGateway:
    """Async OpenAI-compatible gateway with suffix routing, rate governor, and trajectory logging."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        logs_dir: Path,
        models_env: str | None = None,
        deadline_monotonic: float | None = None,
        *,
        client: Any | None = None,
        max_rate_limit_retries: int = 4,
        max_infra_retries: int = 2,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.trajectory_path = self.logs_dir / "trajectory.json"
        self.deadline_monotonic = deadline_monotonic
        self.model_map = parse_models_env(models_env)
        self.max_rate_limit_retries = max_rate_limit_retries
        self.max_infra_retries = max_infra_retries

        self._client = (
            client
            if client is not None
            else AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=90.0,
                max_retries=0,
            )
        )

        self._steps: list[dict[str, Any]] = []
        self._step_counter = 0
        self._usage_by_model: dict[str, dict[str, int]] = {}
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._error_count = 0
        self._governor_wait_s = 0.0

    @property
    def governor_wait_s(self) -> float:
        """Cumulative seconds spent sleeping in the governor pacer."""
        return self._governor_wait_s

    def estimated_wait(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        max_tokens: int | None = None,
    ) -> float:
        """Non-blocking estimate of governor wait seconds for (tier, messages)."""
        bucket = _get_bucket(self.api_key)
        est_tokens = estimate_messages_tokens(messages, max_tokens)
        return bucket.estimated_wait(time.monotonic(), tier, est_tokens)

    def pick_available_tier(
        self,
        candidates: list[ModelTier],
        messages: list[dict[str, Any]],
        max_tokens: int | None = None,
        max_acceptable_wait: float = 3.0,
    ) -> ModelTier:
        """Pick the first configured candidate within max_acceptable_wait, else smallest wait."""
        if not candidates:
            raise ValueError("candidates must be non-empty")
        configured = [tier for tier in candidates if tier.value in self.model_map]
        pool = configured if configured else list(candidates)
        bucket = _get_bucket(self.api_key)
        est_tokens = estimate_messages_tokens(messages, max_tokens)
        return bucket.pick_available_tier(
            time.monotonic(), pool, est_tokens, max_acceptable_wait=max_acceptable_wait
        )

    def seconds_remaining(self) -> float:
        if self.deadline_monotonic is None:
            return float("inf")
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def resolve_model(self, tier: ModelTier) -> str:
        return resolve_model_id(tier, self.model_map)

    def ensure_trajectory_file(self) -> None:
        """Guarantee trajectory.json exists even if zero LLM calls succeeded."""
        if not self.trajectory_path.exists():
            self._write_trajectory()

    def _write_trajectory(self) -> None:
        payload = {
            "agent": "st-osv",
            "started_at": self._started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "model_usage": self._usage_by_model,
            "error_count": self._error_count,
            "steps": self._steps,
        }
        sanitized = _strip_images_and_redact(payload, self.api_key)
        _atomic_write_json(self.trajectory_path, sanitized)

    def _record_step(
        self,
        *,
        stage: str,
        tier: ModelTier,
        model: str,
        response: LLMResponse | None = None,
        messages_summary: Any = None,
        error: str | None = None,
    ) -> None:
        self._step_counter += 1
        if response is not None:
            self._total_input_tokens += response.prompt_tokens
            self._total_output_tokens += response.completion_tokens
            mu = self._usage_by_model.setdefault(
                model, {"n_input_tokens": 0, "n_output_tokens": 0, "calls": 0}
            )
            mu["n_input_tokens"] += response.prompt_tokens
            mu["n_output_tokens"] += response.completion_tokens
            mu["calls"] += 1
            entry: dict[str, Any] = {
                "step": self._step_counter,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "tier": tier.value,
                "model": model,
                "response_id": response.response_id,
                "finish_reason": response.finish_reason,
                "usage": {
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "total_tokens": response.total_tokens,
                },
                "content": response.content,
                "reasoning_content": (
                    response.reasoning_content[:4000]
                    if response.reasoning_content
                    else None
                ),
                "tool_calls": response.tool_calls,
            }
        else:
            self._error_count += 1
            entry = {
                "step": self._step_counter,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "tier": tier.value,
                "model": model,
                "response_id": None,
                "finish_reason": "error",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "content": "",
                "reasoning_content": None,
                "tool_calls": [],
                "error": error or "unknown error",
            }
        if messages_summary is not None:
            entry["request_meta"] = messages_summary
        self._steps.append(entry)
        self._write_trajectory()

    async def _pace_and_reserve(
        self, tier: ModelTier, est_tokens: int
    ) -> tuple[_GovernorBucket, _WindowEntry, float]:
        bucket, lock = _get_bucket_and_lock(self.api_key)
        waited = 0.0
        while True:
            async with lock:
                now = time.monotonic()
                wait_sec = bucket.required_wait(now, tier, est_tokens)
                if wait_sec <= 0.0:
                    entry = bucket.reserve(now, tier, est_tokens)
                    return bucket, entry, waited
            jitter = random.uniform(0.05, 0.35)
            sleep_for = wait_sec + jitter
            remaining = self.seconds_remaining()
            if remaining < sleep_for + 5.0:
                # Never sleep past the task deadline; proceed immediately so caller can recover.
                if remaining <= 2.0:
                    async with lock:
                        entry = bucket.reserve(time.monotonic(), tier, est_tokens)
                        return bucket, entry, waited
                sleep_for = max(0.05, remaining - 5.0)
            await asyncio.sleep(sleep_for)
            waited += sleep_for
            self._governor_wait_s += sleep_for

    def _parse_sdk_response(self, model: str, raw: Any) -> LLMResponse:
        resp_id = str(getattr(raw, "id", "") or "")
        choices = getattr(raw, "choices", None) or []
        content = ""
        reasoning_content: str | None = None
        tool_calls_out: list[dict[str, Any]] = []
        finish_reason = "stop"
        if choices:
            choice = choices[0]
            finish_reason = str(getattr(choice, "finish_reason", "stop") or "stop")
            msg = getattr(choice, "message", None)
            if msg is not None:
                raw_content = getattr(msg, "content", None)
                if isinstance(raw_content, str):
                    content = raw_content
                elif raw_content is not None:
                    content = str(raw_content)
                rc = getattr(msg, "reasoning_content", None)
                if rc is not None:
                    reasoning_content = str(rc)
                raw_tcs = getattr(msg, "tool_calls", None) or []
                for tc in raw_tcs:
                    fn = getattr(tc, "function", None)
                    tool_calls_out.append(
                        {
                            "id": str(getattr(tc, "id", "") or ""),
                            "type": str(getattr(tc, "type", "function") or "function"),
                            "function": {
                                "name": str(getattr(fn, "name", "") or ""),
                                "arguments": str(getattr(fn, "arguments", "") or ""),
                            },
                        }
                    )
        usage = getattr(raw, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
        return LLMResponse(
            model=str(getattr(raw, "model", model) or model),
            response_id=resp_id,
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls_out,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    async def complete(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        timeout_override: float | None = None,
    ) -> LLMResponse:
        model = self.resolve_model(tier)
        extra_body, eff_reasoning, eff_max_tokens = validate_reasoning_params(
            tier=tier,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
        )
        safe_messages = sanitize_messages(messages)

        # Recommend explicit tool_choice="required" for v-flash only when caller passed tools
        # and omitted tool_choice? Respect caller's explicit value; keep optional override off.
        cur_messages = safe_messages
        cur_max_tokens = eff_max_tokens
        cur_reasoning_effort = eff_reasoning
        compacted_once = False
        expanded_once = False
        rl_attempts = 0
        infra_attempts = 0

        def _build_kwargs(
            msgs: list[dict[str, Any]],
            cur_mt: int | None,
            cur_effort: str | None,
        ) -> dict[str, Any]:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": msgs,
                "stream": False,
            }
            if extra_body is not None:
                kwargs["extra_body"] = extra_body
            if cur_effort is not None:
                kwargs["reasoning_effort"] = cur_effort
            if cur_mt is not None:
                kwargs["max_tokens"] = cur_mt
            if temperature is not None:
                kwargs["temperature"] = temperature
            if response_format is not None:
                kwargs["response_format"] = response_format
            if tools is not None:
                kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
            if parallel_tool_calls is not None:
                kwargs["parallel_tool_calls"] = parallel_tool_calls
            if timeout_override is not None:
                kwargs["timeout"] = float(timeout_override)
            return kwargs

        while True:
            est_tokens = estimate_messages_tokens(cur_messages, cur_max_tokens)
            bucket, entry, step_wait_s = await self._pace_and_reserve(tier, est_tokens)
            req_meta = _strip_images_and_redact(
                {
                    "n_messages": len(cur_messages),
                    "reasoning_effort": cur_reasoning_effort,
                    "timeout_override": timeout_override,
                    "governor_wait_s": round(step_wait_s, 3),
                    "messages_preview": [
                        {
                            k: m.get(k)
                            for k in ("role", "content", "tool_calls", "tool_call_id", "name")
                            if k in m
                        }
                        for m in cur_messages[-2:]
                    ],
                },
                self.api_key,
            )
            try:
                raw = await self._client.chat.completions.create(
                    **_build_kwargs(cur_messages, cur_max_tokens, cur_reasoning_effort)
                )
            except RateLimitError as exc:
                self._record_step(
                    stage=stage,
                    tier=tier,
                    model=model,
                    messages_summary=req_meta,
                    error=f"RateLimitError: {exc}",
                )
                rl_attempts += 1
                if rl_attempts > self.max_rate_limit_retries:
                    raise
                retry_after = _extract_retry_after(exc)
                if retry_after is None:
                    retry_after = bucket.rollover_wait(time.monotonic(), tier)
                sleep_for = retry_after + random.uniform(0.25, 1.0)
                if self.seconds_remaining() < sleep_for + 5.0:
                    raise
                logger.warning(
                    "RateLimitError on %s (%s); sleeping %.2fs (retry %d/%d)",
                    model,
                    stage,
                    sleep_for,
                    rl_attempts,
                    self.max_rate_limit_retries,
                )
                await asyncio.sleep(sleep_for)
                continue
            except BadRequestError as exc:
                overflow = is_context_overflow_error(exc)
                self._record_step(
                    stage=stage,
                    tier=tier,
                    model=model,
                    messages_summary=req_meta,
                    error=f"BadRequestError(overflow={overflow}): {exc}",
                )
                if overflow and not compacted_once and self.seconds_remaining() > 20.0:
                    compacted_once = True
                    cur_messages = _compact_messages_for_overflow(cur_messages)
                    logger.warning(
                        "Context overflow detected on %s (%s); retrying with compacted messages.",
                        model,
                        stage,
                    )
                    continue
                raise
            except (InternalServerError, APIConnectionError, APITimeoutError, APIStatusError) as exc:
                if (
                    isinstance(exc, APIStatusError)
                    and not isinstance(exc, InternalServerError)
                    and getattr(exc, "status_code", 0) < 500
                ):
                    self._record_step(
                        stage=stage,
                        tier=tier,
                        model=model,
                        messages_summary=req_meta,
                        error=f"{type(exc).__name__}({getattr(exc, 'status_code', '?')}): {exc}",
                    )
                    raise
                self._record_step(
                    stage=stage,
                    tier=tier,
                    model=model,
                    messages_summary=req_meta,
                    error=f"{type(exc).__name__}: {exc}",
                )
                if (
                    isinstance(exc, InternalServerError)
                    and getattr(exc, "status_code", 500) == 500
                    and is_format_error_500(exc)
                ):
                    logger.error(
                        "Non-transient HTTP 500 format/param error on %s (%s): %s",
                        model,
                        stage,
                        exc,
                    )
                    raise
                infra_attempts += 1
                if infra_attempts > self.max_infra_retries:
                    raise

                # On APITimeoutError for v-pro, step down reasoning_effort instead of
                # repeating the same slow effort setting (xhigh -> medium -> low -> None).
                stepped_down = False
                if (
                    isinstance(exc, APITimeoutError)
                    and tier == ModelTier.PRO
                    and cur_reasoning_effort in _PRO_EFFORT_STEPDOWN
                ):
                    prev_effort = cur_reasoning_effort
                    cur_reasoning_effort = _PRO_EFFORT_STEPDOWN[prev_effort]
                    if cur_reasoning_effort is not None:
                        cur_max_tokens = max(cur_max_tokens or 0, MIN_REASONING_MAX_TOKENS)
                    sleep_for = random.uniform(0.5, 1.5)
                    min_remaining = sleep_for + 45.0
                    if self.seconds_remaining() < min_remaining:
                        raise
                    logger.warning(
                        "APITimeoutError on %s (%s); stepping down reasoning_effort %s -> %s "
                        "(retry %d/%d, sleep %.2fs)",
                        model,
                        stage,
                        prev_effort,
                        cur_reasoning_effort,
                        infra_attempts,
                        self.max_infra_retries,
                        sleep_for,
                    )
                    await asyncio.sleep(sleep_for)
                    continue

                if isinstance(exc, APITimeoutError) and self.seconds_remaining() < 95.0:
                    raise

                sleep_for = min(2.0**infra_attempts + random.uniform(0.1, 0.5), 10.0)
                if self.seconds_remaining() < sleep_for + 5.0:
                    raise
                logger.warning(
                    "%s on %s (%s); retrying in %.2fs (%d/%d)",
                    type(exc).__name__,
                    model,
                    stage,
                    sleep_for,
                    infra_attempts,
                    self.max_infra_retries,
                )
                await asyncio.sleep(sleep_for)
                continue

            parsed = self._parse_sdk_response(model, raw)
            bucket.reconcile(entry, parsed.total_tokens)
            self._record_step(
                stage=stage,
                tier=tier,
                model=model,
                response=parsed,
                messages_summary=req_meta,
            )

            # Reasoning exhausted max_tokens with empty content -> expand once if possible.
            cur_reasoning_enabled = (extra_body is not None and bool(thinking)) or (
                cur_reasoning_effort is not None
            )
            if (
                cur_reasoning_enabled
                and not parsed.content.strip()
                and not parsed.tool_calls
                and parsed.finish_reason == "length"
                and not expanded_once
                and self.seconds_remaining() > 45.0
            ):
                expanded_once = True
                prev_max = cur_max_tokens or MIN_REASONING_MAX_TOKENS
                new_max = min(prev_max * 2, MAX_AUTO_RETRY_TOKENS)
                if new_max > prev_max:
                    cur_max_tokens = new_max
                    logger.warning(
                        "Empty content with finish_reason='length' on %s (%s); "
                        "retrying with max_tokens=%d",
                        model,
                        stage,
                        cur_max_tokens,
                    )
                    continue

            return parsed

    async def complete_json(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout_override: float | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        resp = await self.complete(
            tier=tier,
            messages=messages,
            stage=stage,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format={"type": "json_object"},
            timeout_override=timeout_override,
        )
        try:
            return extract_json_object(resp.content), resp
        except ValueError as first_err:
            logger.warning(
                "Malformed JSON in stage '%s' (%s): %s; attempting one repair retry.",
                stage,
                tier.value,
                first_err,
            )
            repair_messages = list(messages) + [
                {"role": "assistant", "content": resp.content or "(empty)"},
                {
                    "role": "user",
                    "content": (
                        "Your previous output was not a valid JSON object. "
                        f"Parse error: {first_err}. "
                        "Return ONLY a single valid JSON object with no markdown fences "
                        "and no extra commentary."
                    ),
                },
            ]
            repair_resp = await self.complete(
                tier=tier,
                messages=repair_messages,
                stage=f"{stage}_json_repair",
                thinking=False,
                reasoning_effort=None if tier != ModelTier.PRO else "low",
                max_tokens=max(max_tokens or 4096, 4096 if tier != ModelTier.PRO else MIN_REASONING_MAX_TOKENS),
                temperature=0.0,
                response_format={"type": "json_object"},
                timeout_override=timeout_override,
            )
            return extract_json_object(repair_resp.content), repair_resp

    def update_context(self, context: AgentContext) -> None:
        """Populate Harbor AgentContext with cumulative token usage and metadata."""
        context.n_input_tokens = self._total_input_tokens
        context.n_output_tokens = self._total_output_tokens
        context.model_usage = {
            model: ModelUsage(
                n_input_tokens=stats["n_input_tokens"],
                n_cache_tokens=0,
                n_output_tokens=stats["n_output_tokens"],
                cost_usd=None,
            )
            for model, stats in self._usage_by_model.items()
        }
        context.metadata = {
            **(context.metadata or {}),
            "agent": "st-osv",
            "steps": len(self._steps),
            "error_count": self._error_count,
            "seconds_remaining": (
                None if self.deadline_monotonic is None else round(self.seconds_remaining(), 2)
            ),
            "model_calls": {
                model: stats["calls"] for model, stats in self._usage_by_model.items()
            },
            "governor_wait_s": round(self._governor_wait_s, 3),
        }


__all__ = [
    "LLMGateway",
    "parse_models_env",
    "resolve_model_id",
    "validate_reasoning_params",
    "sanitize_messages",
    "estimate_messages_tokens",
    "extract_json_object",
    "is_context_overflow_error",
    "is_format_error_500",
    "reset_governor_state",
]
