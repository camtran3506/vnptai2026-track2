"""Per-step trajectory.json logger and conversation context compaction."""
from __future__ import annotations

import copy
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_REASONING_LOG_CHARS = 8_000
MAX_TOOL_ARGS_LOG_CHARS = 4_000
MAX_TOOL_RESULT_LOG_CHARS = 4_000
OLD_TOOL_RESULT_COMPACT_CHARS = 600


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cap_text(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n... [truncated {len(value) - limit} chars]"


def _sanitize_for_log(value: Any) -> Any:
    """Ensure base64 image data URIs never enter trajectory.json."""
    if isinstance(value, str):
        if value.startswith("data:image/") and ";base64," in value:
            return "[image_data_uri omitted]"
        return value
    if isinstance(value, list):
        return [_sanitize_for_log(item) for item in value]
    if isinstance(value, dict):
        return {k: _sanitize_for_log(v) for k, v in value.items()}
    return value


class TrajectoryLogger:
    """Atomically writes lean per-step trajectory.json into self.logs_dir."""

    def __init__(self, logs_dir: Path, metadata: dict[str, Any]) -> None:
        self._logs_dir = Path(logs_dir)
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._logs_dir / "trajectory.json"
        now = _now_iso()
        self._data: dict[str, Any] = {
            "metadata": {
                **metadata,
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
        }
        self._flush()

    @property
    def path(self) -> Path:
        return self._path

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
            sanitized_calls.append(
                {
                    "id": call.get("id"),
                    "name": fn.get("name"),
                    "arguments": _cap_text(fn.get("arguments"), MAX_TOOL_ARGS_LOG_CHARS),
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
                "content": _sanitize_for_log(content),
                "reasoning_content": _cap_text(reasoning_content, MAX_REASONING_LOG_CHARS),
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
                "output": _cap_text(_sanitize_for_log(r.get("output")), MAX_TOOL_RESULT_LOG_CHARS),
                "has_image": bool(r.get("has_image")),
                "is_error": bool(r.get("is_error")),
            }
            for r in results
        ]
        self._data["metadata"]["updated_at"] = _now_iso()
        self._flush()

    def record_error(self, *, step: int, model: str, error_type: str, message: str) -> None:
        self._data["steps"].append(
            {
                "step": step,
                "timestamp": _now_iso(),
                "model": model,
                "response_id": None,
                "error_type": error_type,
                "error_message": _cap_text(message, 2000),
            }
        )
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
            new_parts.append({"type": "text", "text": "[earlier image omitted]"})
            changed = True
        else:
            new_parts.append(part)
    if changed:
        msg["content"] = new_parts
    return changed


def _truncate_tool_message(msg: dict[str, Any], limit: int = OLD_TOOL_RESULT_COMPACT_CHARS) -> bool:
    if msg.get("role") != "tool":
        return False
    content = msg.get("content")
    if isinstance(content, str) and len(content) > limit:
        msg["content"] = content[:limit] + f"\n... [compacted {len(content) - limit} chars]"
        return True
    if isinstance(content, list):
        changed = False
        new_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                txt = part.get("text") or ""
                if len(txt) > limit:
                    new_parts.append({"type": "text", "text": txt[:limit] + f"\n... [compacted {len(txt) - limit} chars]"})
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
    keep_recent_groups: int = 4,
) -> tuple[list[dict[str, Any]], bool]:
    """Compact conversation history before hitting the model's context limit.

    Guarantees:
    - Always preserves messages[0] (system) and messages[1] (task instruction).
    - Never splits an assistant tool_calls message from its matching tool messages.
    - Returns (new_messages, did_compact).
    """
    if len(messages) <= 2:
        return messages, False

    est_chars = _estimate_chars(messages)
    token_trigger = int(context_limit * 0.72)
    char_trigger = int(context_limit * 2.5)
    should_compact = force or last_prompt_tokens >= token_trigger or est_chars >= char_trigger
    if not should_compact:
        return messages, False

    header = copy.deepcopy(messages[:2])
    groups = _group_turns(copy.deepcopy(messages[2:]))
    if not groups:
        return messages, False

    changed = False
    cutoff = max(0, len(groups) - keep_recent_groups)

    # Pass 1: strip images and shorten tool outputs in older groups.
    for g in groups[:cutoff]:
        for msg in g:
            if _strip_images_in_message(msg):
                changed = True
            if _truncate_tool_message(msg):
                changed = True

    # Also drop images from even earlier recent groups if forced or still huge.
    rebuilt = header + [m for g in groups for m in g]
    if force or _estimate_chars(rebuilt) >= int(context_limit * 2.2):
        # Leave at most the latest 1 group with images intact when forcing.
        img_cutoff = max(0, len(groups) - (1 if force else 2))
        for g in groups[:img_cutoff]:
            for msg in g:
                if _strip_images_in_message(msg):
                    changed = True

    # Pass 2: drop oldest complete turn groups while keeping recent groups intact.
    rebuilt = header + [m for g in groups for m in g]
    target_chars = int(context_limit * 1.8) if force else int(context_limit * 2.2)
    dropped = 0
    min_keep = 1 if force else min(2, len(groups))
    while len(groups) > min_keep and (force and dropped == 0 or _estimate_chars(rebuilt) > target_chars):
        groups.pop(0)
        dropped += 1
        changed = True
        note = {"role": "user", "content": "[Earlier turns compacted to fit context window]"}
        rebuilt = header + [note] + [m for g in groups for m in g]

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
