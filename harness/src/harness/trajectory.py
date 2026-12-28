"""Per-step trajectory.json logger and conversation context compaction."""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_REASONING_LOG_CHARS = 8_000
MAX_TOOL_ARGS_LOG_CHARS = 4_000
MAX_TOOL_RESULT_LOG_CHARS = 4_000
OLD_TOOL_RESULT_COMPACT_CHARS = 600
ROLLING_TOOL_RESULT_THRESHOLD = 1_800
ROLLING_TOOL_RESULT_KEEP_CHARS = 600
DEFAULT_SOFT_PROMPT_TOKEN_LIMIT = 18_000

_TMP_PATH_HINT_RE = re.compile(r"/tmp/[A-Za-z0-9_./-]+\.(?:json|txt|md|csv|py|log|pdf)\b")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cap_text(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n... [truncated {len(value) - limit} chars]"


def _sanitize_for_log(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """Ensure base64 image data URIs and API secrets never enter trajectory.json."""
    if isinstance(value, str):
        if value.startswith("data:image/") and ";base64," in value:
            return "[image_data_uri omitted]"
        out = value
        for secret in secrets:
            if secret and secret in out:
                out = out.replace(secret, "[REDACTED]")
        return out
    if isinstance(value, list):
        return [_sanitize_for_log(item, secrets) for item in value]
    if isinstance(value, dict):
        return {k: _sanitize_for_log(v, secrets) for k, v in value.items()}
    return value


class TrajectoryLogger:
    """Atomically writes lean per-step trajectory.json into self.logs_dir."""

    def __init__(
        self,
        logs_dir: Path,
        metadata: dict[str, Any],
        secrets: list[str] | None = None,
    ) -> None:
        self._logs_dir = Path(logs_dir)
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._logs_dir / "trajectory.json"
        self._secrets: tuple[str, ...] = tuple(
            dict.fromkeys(s for s in (secrets or []) if isinstance(s, str) and len(s) >= 4)
        )
        now = _now_iso()
        clean_meta = _sanitize_for_log(metadata, self._secrets)
        self._data: dict[str, Any] = {
            "metadata": {
                **clean_meta,
                "started_at": now,
                "updated_at": now,
            },
            "totals": {
                "steps": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            "stop_reason": None,
            "steps": [],
            "waits": [],
        }
        self._flush()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def totals(self) -> dict[str, int]:
        return dict(self._data["totals"])

    def record_llm_step(
        self,
        *,
        step: int,
        model: str,
        response_id: str | None,
        finish_reason: str | None,
        usage: dict[str, int] | None,
        content: str | None,
        reasoning_content: str | None,
        tool_calls: list[dict[str, Any]] | None,
    ) -> None:
        usage_clean = usage or {}
        prompt_t = int(usage_clean.get("prompt_tokens", 0) or 0)
        comp_t = int(usage_clean.get("completion_tokens", 0) or 0)
        total_t = int(usage_clean.get("total_tokens", prompt_t + comp_t) or 0)

        sanitized_calls = []
        for call in tool_calls or []:
            fn = call.get("function") or {}
            args_clean = _sanitize_for_log(fn.get("arguments"), self._secrets)
            sanitized_calls.append(
                {
                    "id": call.get("id"),
                    "name": fn.get("name"),
                    "arguments": _cap_text(args_clean, MAX_TOOL_ARGS_LOG_CHARS),
                }
            )

        self._data["steps"].append(
            {
                "step": step,
                "timestamp": _now_iso(),
                "model": model,
                "response_id": response_id,
                "finish_reason": finish_reason,
                "usage": {
                    "prompt_tokens": prompt_t,
                    "completion_tokens": comp_t,
                    "total_tokens": total_t,
                },
                "content": _sanitize_for_log(content, self._secrets),
                "reasoning_content": _cap_text(
                    _sanitize_for_log(reasoning_content, self._secrets),
                    MAX_REASONING_LOG_CHARS,
                ),
                "tool_calls": sanitized_calls,
                "tool_results": [],
            }
        )

        totals = self._data["totals"]
        totals["steps"] = len(self._data["steps"])
        totals["prompt_tokens"] += prompt_t
        totals["completion_tokens"] += comp_t
        totals["total_tokens"] += total_t
        self._data["metadata"]["updated_at"] = _now_iso()
        self._flush()

    def record_tool_results(self, results: list[dict[str, Any]]) -> None:
        if not self._data["steps"]:
            return
        entry = self._data["steps"][-1]
        entry["tool_results"] = [
            {
                "tool_call_id": r.get("tool_call_id"),
                "name": r.get("name"),
                "output": _cap_text(
                    _sanitize_for_log(r.get("output"), self._secrets),
                    MAX_TOOL_RESULT_LOG_CHARS,
                ),
                "has_image": bool(r.get("has_image")),
                "is_error": bool(r.get("is_error")),
            }
            for r in results
        ]
        self._data["metadata"]["updated_at"] = _now_iso()
        self._flush()

    def record_error(
        self,
        *,
        step: int,
        model: str,
        error_type: str,
        message: str,
        status_code: int | None = None,
        error_code: str | None = None,
        response_id: str | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "step": step,
            "timestamp": _now_iso(),
            "model": model,
            "response_id": response_id,
            "error_type": error_type,
            "error_message": _cap_text(_sanitize_for_log(message, self._secrets), 2000),
        }
        if status_code is not None:
            entry["status_code"] = status_code
        if error_code is not None:
            entry["error_code"] = _sanitize_for_log(error_code, self._secrets)
        self._data["steps"].append(entry)
        self._data["metadata"]["updated_at"] = _now_iso()
        self._flush()

    def record_wait(
        self,
        step: int,
        model: str,
        reason: str,
        wait_sec: float,
    ) -> None:
        """Record a rate-limit or pacing sleep event cleanly without inflating step count."""
        waits = self._data.setdefault("waits", [])
        waits.append(
            {
                "step": int(step),
                "timestamp": _now_iso(),
                "model": model,
                "reason": _cap_text(_sanitize_for_log(reason, self._secrets), 200),
                "wait_sec": round(max(0.0, float(wait_sec)), 2),
            }
        )
        self._data["metadata"]["updated_at"] = _now_iso()
        self._flush()

    def record_aux_call(
        self,
        *,
        kind: str,
        model: str,
        response_id: str | None,
        usage: dict[str, int] | None,
        detail: str = "",
    ) -> None:
        """Record an isolated auxiliary model call without inflating step count.

        Adds token usage to trajectory totals while keeping base64 images out of logs.
        """
        prompt_t = int((usage or {}).get("prompt_tokens") or 0)
        comp_t = int((usage or {}).get("completion_tokens") or 0)
        total_t = int((usage or {}).get("total_tokens") or (prompt_t + comp_t))

        aux_calls = self._data.setdefault("aux_calls", [])
        aux_calls.append(
            {
                "timestamp": _now_iso(),
                "kind": _cap_text(_sanitize_for_log(kind, self._secrets), 80),
                "model": _sanitize_for_log(str(model), self._secrets),
                "response_id": response_id,
                "usage": {
                    "prompt_tokens": prompt_t,
                    "completion_tokens": comp_t,
                    "total_tokens": total_t,
                },
                "detail": _cap_text(_sanitize_for_log(detail or "", self._secrets), 1000),
            }
        )

        totals = self._data["totals"]
        totals["prompt_tokens"] += prompt_t
        totals["completion_tokens"] += comp_t
        totals["total_tokens"] += total_t
        self._data["metadata"]["updated_at"] = _now_iso()
        self._flush()

    def set_stop_reason(self, reason: str) -> None:
        self._data["stop_reason"] = reason
        self._data["metadata"]["updated_at"] = _now_iso()
        self._flush()

    def _flush(self) -> None:
        payload = json.dumps(self._data, ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix=".traj_", suffix=".tmp", dir=str(self._logs_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, self._path)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise


def _estimate_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    total += len(part.get("text") or "")
                elif part.get("type") == "image_url":
                    # Approximate ~2000 tokens * 4 chars for a screenshot
                    total += 8_000
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            total += len(fn.get("name") or "") + len(fn.get("arguments") or "")
    return total


def _is_multimodal_user_message(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "image_url" for part in content
    )


def _group_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group messages after [system, user] into atomic turn units.

    An assistant message with tool_calls is ALWAYS kept together with its matching
    tool messages (and any immediately following multimodal user follow-up image).
    """
    groups: list[list[dict[str, Any]]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            expected_ids = {tc.get("id") for tc in msg["tool_calls"] if isinstance(tc, dict)}
            group = [msg]
            i += 1
            while i < n and messages[i].get("role") == "tool" and messages[i].get("tool_call_id") in expected_ids:
                group.append(messages[i])
                i += 1
            # Keep any trailing tool messages just in case
            while i < n and messages[i].get("role") == "tool":
                group.append(messages[i])
                i += 1
            # Keep immediately following multimodal user follow-up images attached to this turn.
            while i < n and _is_multimodal_user_message(messages[i]):
                group.append(messages[i])
                i += 1
            groups.append(group)
        else:
            groups.append([msg])
            i += 1
    return groups


def _strip_images_in_message(msg: dict[str, Any]) -> bool:
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    changed = False
    new_parts = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            new_parts.append(
                {
                    "type": "text",
                    "text": "[earlier image omitted — rely on transcribed notes or re-view original file only if a detail is unclear]",
                }
            )
            changed = True
        else:
            new_parts.append(part)
    if changed:
        msg["content"] = new_parts
    return changed


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    last_prompt_tokens: int = 0,
) -> int:
    """Estimate prompt token count calibrated against the last gateway reading.

    When last_prompt_tokens > 0, clamps observed chars/token to [1.5, 3.5] so steady
    turns track ~1.0x actual usage while sudden large tool outputs (>3.5) still scale
    up and post-compaction shrinks (<1.5) still scale down. Defaults to 2.5 chars/token
    on the initial uncalibrated turn.
    """
    est_chars = _estimate_chars(messages)
    if est_chars <= 0:
        return 0
    if last_prompt_tokens > 0:
        observed_cpt = max(1.5, min(3.5, est_chars / float(last_prompt_tokens)))
    else:
        observed_cpt = 2.5
    return int(est_chars / observed_cpt)


def _truncate_text_head_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 80:
        return text[:limit] + f"\n... [compacted {len(text) - limit} chars]"
    head = int((limit - 45) * 0.6)
    tail = max(20, (limit - 45) - head)
    omitted = len(text) - (head + tail)
    if omitted <= 0:
        return text
    head_s = text[:head]
    tail_s = text[-tail:]
    middle = text[head : len(text) - tail]
    kept = head_s + tail_s
    hints: list[str] = []
    for m in _TMP_PATH_HINT_RE.findall(middle):
        if m not in kept and m not in hints:
            hints.append(m)
            if len(hints) >= 4:
                break
    hint_suffix = f"; paths: {', '.join(hints)}" if hints else ""
    return f"{head_s}\n... [compacted {omitted} chars{hint_suffix}] ...\n{tail_s}"


def _truncate_tool_message(
    msg: dict[str, Any],
    limit: int = OLD_TOOL_RESULT_COMPACT_CHARS,
    *,
    min_len_to_compact: int | None = None,
) -> bool:
    if msg.get("role") != "tool":
        return False
    threshold = limit if min_len_to_compact is None else max(limit, min_len_to_compact)
    content = msg.get("content")
    if isinstance(content, str) and len(content) > threshold:
        msg["content"] = _truncate_text_head_tail(content, limit)
        return True
    if isinstance(content, list):
        changed = False
        new_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                txt = part.get("text") or ""
                if len(txt) > threshold:
                    new_parts.append({"type": "text", "text": _truncate_text_head_tail(txt, limit)})
                    changed = True
                else:
                    new_parts.append(part)
            else:
                new_parts.append(part)
        if changed:
            msg["content"] = new_parts
        return changed
    return False


def compact_messages(
    messages: list[dict[str, Any]],
    context_limit: int,
    last_prompt_tokens: int = 0,
    *,
    force: bool = False,
    keep_recent_groups: int = 3,
    reserve_output_tokens: int = 4096,
    soft_token_limit: int | None = DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
) -> tuple[list[dict[str, Any]], bool]:
    """Compact conversation history with rolling observation masking and token ceilings.

    Tier 1 (always runs when len(groups) > 1):
    - Strips images from all turn groups except the latest 1 group.
    - Trims older (> keep_recent_groups) oversized tool outputs (> 4,000 chars) down to
      2,000 chars using head+tail truncation so full policy PDFs/rules stay intact.

    Tier 2 (runs when force=True or above soft/hard token ceiling):
    - Compacts older tool outputs down to 500 chars.
    - Drops oldest complete atomic turn groups to stay within budget.
    - Applies last-resort truncation if still oversized or force=True made no change.

    Guarantees:
    - Always preserves messages[0] (system) and messages[1] (task instruction).
    - Never splits an assistant tool_calls message from its matching tool messages.
    """
    if len(messages) <= 2:
        return messages, False

    header = copy.deepcopy(messages[:2])
    groups = _group_turns(copy.deepcopy(messages[2:]))
    if not groups:
        return messages, False

    changed = False

    # Tier 1: Rolling observation masking (always keeps prompt lean for TPM scoring).
    # Keep images from the latest 2 turn groups so a single targeted crop does not wipe out
    # the preceding full-page view.
    if len(groups) > 2:
        for g in groups[:-2]:
            for msg in g:
                if _strip_images_in_message(msg):
                    changed = True

    rolling_cutoff = max(0, len(groups) - max(1, keep_recent_groups))
    for g in groups[:rolling_cutoff]:
        for msg in g:
            if _truncate_tool_message(
                msg,
                limit=ROLLING_TOOL_RESULT_KEEP_CHARS,
                min_len_to_compact=ROLLING_TOOL_RESULT_THRESHOLD,
            ):
                changed = True

    # Compute current token pressure using original message sizes vs last_prompt_tokens.
    effective_limit = max(4096, context_limit - max(0, reserve_output_tokens))
    orig_chars = _estimate_chars(messages)
    if last_prompt_tokens > 0 and orig_chars > 0:
        observed_cpt = max(1.0, min(4.0, orig_chars / float(last_prompt_tokens)))
    else:
        observed_cpt = 2.5

    def _rebuild(with_note: bool = False, *, pinned_first: bool = False) -> list[dict[str, Any]]:
        if not with_note:
            return header + [m for g in groups for m in g]
        if pinned_first and groups:
            return header + groups[0] + [note] + [m for g in groups[1:] for m in g]
        return header + [note] + [m for g in groups for m in g]

    note = {
        "role": "user",
        "content": (
            "[Earlier turns compacted to fit context window — check /tmp/facts.md and "
            "/app/output/ to recover any earlier notes or staged results before repeating work]"
        ),
    }
    tier1_rebuilt = _rebuild(with_note=False)
    tier1_tokens = int(_estimate_chars(tier1_rebuilt) / observed_cpt)

    if soft_token_limit is not None and soft_token_limit > 0:
        soft_limit = min(int(soft_token_limit), int(effective_limit * 0.65))
    else:
        soft_limit = int(effective_limit * 0.72)

    need_tier2 = force or last_prompt_tokens >= soft_limit or tier1_tokens >= soft_limit
    if not need_tier2:
        if not changed:
            return messages, False
        return tier1_rebuilt, True

    # Tier 2: Aggressive compaction under soft/hard token ceiling.
    target_tokens = int(effective_limit * 0.45) if force else int(soft_limit * 0.65)
    target_chars = int(target_tokens * observed_cpt)

    # Pass 1: truncate tool outputs in groups older than the latest 2 groups.
    tier2_cutoff = max(0, len(groups) - 2)
    for g in groups[:tier2_cutoff]:
        for msg in g:
            if _truncate_tool_message(msg, limit=OLD_TOOL_RESULT_COMPACT_CHARS):
                changed = True

    # Pass 2: drop oldest complete turn groups while pinning group 0 (initial recon /
    # policy PDFs) as long as possible; only drop group 0 if len(groups) == min_keep + 1.
    rebuilt = _rebuild(with_note=False)
    dropped = 0
    pinned_first = False
    min_keep = 1 if force else min(2, len(groups))
    while len(groups) > min_keep and ((force and dropped == 0) or _estimate_chars(rebuilt) > target_chars):
        if len(groups) > min_keep + 1:
            groups.pop(1)
            pinned_first = True
        else:
            groups.pop(0)
            pinned_first = False
        dropped += 1
        changed = True
        rebuilt = _rebuild(with_note=True, pinned_first=pinned_first)

    # Pass 3: last resort when still over target or force=True made no change yet.
    rebuilt = _rebuild(with_note=(dropped > 0), pinned_first=pinned_first)
    if _estimate_chars(rebuilt) > target_chars or (force and not changed):
        for g in groups:
            for msg in g:
                if _truncate_tool_message(msg, limit=OLD_TOOL_RESULT_COMPACT_CHARS):
                    changed = True
        rebuilt = _rebuild(with_note=(dropped > 0), pinned_first=pinned_first)
    if _estimate_chars(rebuilt) > target_chars or (force and not changed):
        for g in groups:
            for msg in g:
                if _strip_images_in_message(msg):
                    changed = True
        rebuilt = _rebuild(with_note=(dropped > 0), pinned_first=pinned_first)
    if _estimate_chars(rebuilt) > target_chars or (force and not changed):
        for g in groups:
            for msg in g:
                if _truncate_tool_message(msg, limit=300):
                    changed = True
        rebuilt = _rebuild(with_note=(dropped > 0), pinned_first=pinned_first)

    if not changed:
        return messages, False
    return rebuilt, True


def convert_multimodal_tool_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Convert tool messages with image_url content arrays into plain text tool + user image messages.

    Used as a fallback if the gateway rejects multimodal content arrays on role='tool'.
    """
    new_messages: list[dict[str, Any]] = []
    converted = False
    pending_images: list[dict[str, Any]] = []

    def flush_images() -> None:
        if pending_images:
            new_messages.append({"role": "user", "content": pending_images.copy()})
            pending_images.clear()

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "tool" and isinstance(content, list):
            texts: list[str] = []
            imgs: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    imgs.append(part)
                elif isinstance(part, dict) and part.get("type") == "text":
                    texts.append(part.get("text") or "")
            if imgs:
                converted = True
                new_msg = dict(msg)
                new_msg["content"] = "\n".join(texts).strip() or "Image loaded."
                new_messages.append(new_msg)
                pending_images.append({"type": "text", "text": f"Image from tool result ({msg.get('tool_call_id')}):"})
                pending_images.extend(imgs)
                continue
        if role != "tool":
            flush_images()
        new_messages.append(msg)

    flush_images()
    return new_messages, converted
