"""Per-step trajectory.json logger and conversation context compaction."""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_REASONING_LOG_CHARS = 8_000
MAX_TOOL_ARGS_LOG_CHARS = 4_000
MAX_TOOL_RESULT_LOG_CHARS = 4_000
OLD_TOOL_RESULT_COMPACT_CHARS = 800
ROLLING_TOOL_RESULT_THRESHOLD = 4_000
ROLLING_TOOL_RESULT_KEEP_CHARS = 2_000
POLICY_TOOL_RESULT_THRESHOLD = 8_000
POLICY_TOOL_RESULT_KEEP_CHARS = 8_000
POLICY_TIER2_COMPACT_CHARS = 4_000
DEFAULT_KEEP_RECENT_GROUPS = 4
DEFAULT_SOFT_PROMPT_TOKEN_LIMIT = 28_000
GUI_SOFT_PROMPT_TOKEN_LIMIT = 13_000
GUI_KEEP_RECENT_IMAGES = 1
GUI_KEEP_RECENT_GROUPS = 4

_TMP_PATH_HINT_RE = re.compile(r"/tmp/[A-Za-z0-9_./-]+\.(?:json|txt|md|csv|py|log|pdf)\b")
_APP_FILES_PATH_RE = re.compile(r"/app/files/[^\s`'\"(),;:\]}>]+", re.IGNORECASE)
_POLICY_KEYWORD_RE = re.compile(
    r"(?:"
    r"policy|quy[_ -]?che|quy\s+chế|the[_ -]?le|thể\s+lệ|"
    r"phu[_ -]?luc|phụ\s+lục|huong[_ -]?dan|hướng\s+dẫn|"
    r"dieu[_ -]?le|điều\s+lệ|quy[_ -]?dinh|quy\s+định|"
    r"chinh[_ -]?sach|chính\s+sách|bo[_ -]?sung|bổ\s+sung|"
    r"thong[_ -]?bao|thông\s+báo|pre[_ -]?state|instruction|"
    r"facts\.md|addendum|amendment|rules\b|readme\b"
    r")",
    re.IGNORECASE,
)
_POLICY_READ_TOOLS = frozenset({"read_file", "inspect_pdf", "ocr_files", "run_shell"})
_READ_PATH_HEADER_RE = re.compile(
    r"^(?:File:\s*|inspect_pdf\(|ocr_files\()([^\s),]+)",
    re.IGNORECASE,
)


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
            last_err: OSError | None = None
            for attempt in range(8):
                try:
                    os.replace(tmp_name, self._path)
                    return
                except PermissionError as exc:
                    last_err = exc
                    time.sleep(0.02 * (attempt + 1))
                except OSError as exc:
                    # Windows sharing violation (WinError 32) / transient lock.
                    if getattr(exc, "winerror", None) in (5, 32):
                        last_err = exc
                        time.sleep(0.02 * (attempt + 1))
                    else:
                        raise
            # Fallback: remove temp file and write directly in case atomic replace is blocked.
            Path(tmp_name).unlink(missing_ok=True)
            for attempt in range(3):
                try:
                    self._path.write_text(payload, encoding="utf-8")
                    return
                except OSError as exc:
                    if isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32):
                        last_err = exc
                        time.sleep(0.05 * (attempt + 1))
                    else:
                        raise
            if last_err is not None:
                raise last_err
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


def _extract_tool_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return ""


def _tool_calls_by_id(group: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for msg in group:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    mapping[str(tc["id"])] = tc
    return mapping


def _extract_source_label(msg: dict[str, Any], tool_call: dict[str, Any] | None = None) -> str:
    """Return best-effort source path or label for a tool message."""
    if tool_call is not None:
        fn = tool_call.get("function") or {}
        raw_args = fn.get("arguments") or ""
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else {}
        except Exception:
            parsed = {}
        if isinstance(parsed, dict):
            path = parsed.get("path")
            if isinstance(path, str) and path.strip():
                return path.strip()
            paths = parsed.get("paths")
            if isinstance(paths, list) and paths:
                clean_paths = [str(p).strip() for p in paths if isinstance(p, str) and p.strip()]
                if clean_paths:
                    return ", ".join(clean_paths[:3]) + (f" (+{len(clean_paths) - 3})" if len(clean_paths) > 3 else "")
            cmd = parsed.get("command")
            if isinstance(cmd, str):
                m_app = _APP_FILES_PATH_RE.search(cmd)
                if m_app:
                    return m_app.group(0)
                m_tmp = _TMP_PATH_HINT_RE.search(cmd)
                if m_tmp:
                    return m_tmp.group(0)

    text = _extract_tool_text(msg)
    head = text[:500]
    m_hdr = _READ_PATH_HEADER_RE.search(head)
    if m_hdr:
        return m_hdr.group(1).strip("'\"")
    m_app = _APP_FILES_PATH_RE.search(head)
    if m_app:
        return m_app.group(0)
    return ""


def is_protected_policy_message(
    msg: dict[str, Any],
    tool_call: dict[str, Any] | None = None,
) -> bool:
    """Return True when a tool result contains policy, instruction, /app/files/, or state context.

    Protected messages are preserved up to POLICY_TOOL_RESULT_KEEP_CHARS (8,000 chars)
    during Tier 1 rolling compaction and prioritized over ordinary dumps in Tier 2.
    """
    if msg.get("role") != "tool":
        return False

    tool_name = ""
    raw_args = ""
    if tool_call is not None:
        fn = tool_call.get("function") or {}
        tool_name = str(fn.get("name") or "").strip().lower()
        raw_args = str(fn.get("arguments") or "")
        if tool_name and tool_name not in _POLICY_READ_TOOLS:
            if not (tool_name == "write_file" and "facts.md" in raw_args.lower()):
                return False

    text = _extract_tool_text(msg)
    if not text.strip():
        return False
    head = text[:800]

    # Check tool arguments first (paths, commands referencing /app/files/ or policy/state files)
    if raw_args:
        if "/app/files/" in raw_args or _POLICY_KEYWORD_RE.search(raw_args):
            return True

    # Check tool output header / leading text
    if "/app/files/" in head or _POLICY_KEYWORD_RE.search(head):
        return True

    return False


def _group_has_protected_policy(group: list[dict[str, Any]]) -> bool:
    tc_map = _tool_calls_by_id(group)
    for msg in group:
        if msg.get("role") == "tool":
            tc = tc_map.get(str(msg.get("tool_call_id") or ""))
            if is_protected_policy_message(msg, tc):
                return True
    return False


def extract_pinned_policy_context(
    messages: list[dict[str, Any]],
    max_chars: int = 16_000,
) -> str:
    """Extract uncompacted policy, /app/files/, and state-note excerpts from conversation history.

    Intended for feeding a fresh-context Layer-2 Adversarial Critic directly with
    policy/rule/state context without dragging in bulky raw shell/HTML noise.
    Never emits base64 image data URIs and strictly respects `max_chars`.
    """
    if not messages or max_chars <= 0:
        return ""

    groups = _group_turns(messages[2:] if len(messages) > 2 else messages)
    # Ordered map of source_key -> (display_label, best_text)
    collected: dict[str, tuple[str, str]] = {}
    anon_idx = 0

    for group in groups:
        tc_map = _tool_calls_by_id(group)
        for msg in group:
            if msg.get("role") != "tool":
                continue
            tc = tc_map.get(str(msg.get("tool_call_id") or ""))
            if not is_protected_policy_message(msg, tc):
                continue
            raw_text = _extract_tool_text(msg).strip()
            if not raw_text:
                continue
            # Ensure no inline data URI leaks into critic context.
            clean_text = re.sub(
                r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]+",
                "[image_data_uri omitted]",
                raw_text,
            )
            label = _extract_source_label(msg, tc)
            if label:
                key = label.lower()
            else:
                anon_idx += 1
                label = f"policy_excerpt_{anon_idx}"
                key = f"{label}:{clean_text[:80]}"

            prev = collected.get(key)
            if prev is None or len(clean_text) > len(prev[1]):
                collected[key] = (label, clean_text)

    if not collected:
        return ""

    entries = list(collected.values())
    total_len = sum(len(lbl) + len(txt) + 24 for lbl, txt in entries)
    sections: list[str] = []

    if total_len <= max_chars:
        for lbl, txt in entries:
            sections.append(f"--- [Source: {lbl}] ---\n{txt}")
        out = "\n\n".join(sections)
        return out[:max_chars]

    # Budget proportionally across entries so every policy document keeps representation.
    overhead_per_entry = 40
    avail = max(120, max_chars - overhead_per_entry * len(entries))
    raw_sum = max(1, sum(len(txt) for _, txt in entries))
    used = 0
    for idx, (lbl, txt) in enumerate(entries):
        header = f"--- [Source: {lbl}] ---\n"
        remaining_budget = max_chars - used - (2 if sections else 0)
        if remaining_budget <= len(header) + 40:
            break
        share = max(200, int(avail * (len(txt) / raw_sum)))
        # Never exceed remaining budget
        entries_left = len(entries) - idx - 1
        reserve_for_rest = min(entries_left * 240, max(0, remaining_budget // 2))
        per_entry_cap = max(80, min(share, remaining_budget - len(header) - reserve_for_rest))
        body = _truncate_text_head_tail(txt, per_entry_cap) if len(txt) > per_entry_cap else txt
        block = header + body
        if used + len(block) + (2 if sections else 0) > max_chars:
            trim = max_chars - used - (2 if sections else 0)
            if trim <= len(header) + 20:
                break
            block = header + _truncate_text_head_tail(txt, trim - len(header))
        sections.append(block)
        used += len(block) + (2 if len(sections) > 1 else 0)

    out = "\n\n".join(sections)
    if len(out) > max_chars:
        return out[:max_chars]
    return out


def _summarize_old_gui_tool_message(msg: dict[str, Any], tc: dict[str, Any] | None) -> bool:
    """Compact an older gui_act/gui_screenshot tool result into a 1-line summary (saves ~150-400 chars/turn)."""
    if msg.get("role") != "tool" or not isinstance(tc, dict):
        return False
    fn = tc.get("function") or {}
    tname = str(fn.get("name") or "")
    if tname not in ("gui_act", "gui_screenshot"):
        return False
    raw_content = msg.get("content")
    if isinstance(raw_content, str):
        text = raw_content
    elif isinstance(raw_content, list):
        text = " ".join(
            str(p.get("text") or "")
            for p in raw_content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    else:
        return False
    if len(text) <= 140 and isinstance(raw_content, str):
        return False
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), text.strip())
    summary = first_line[:135] + ("..." if len(first_line) > 135 else "")
    msg["content"] = summary
    return True


def compact_messages(
    messages: list[dict[str, Any]],
    context_limit: int,
    last_prompt_tokens: int = 0,
    *,
    force: bool = False,
    keep_recent_groups: int = DEFAULT_KEEP_RECENT_GROUPS,
    reserve_output_tokens: int = 4096,
    soft_token_limit: int | None = DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
    gui_mode: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """Compact conversation history with policy-aware rolling masking and token ceilings.

    Tier 1 (always runs when len(groups) > 1):
    - Strips images from all turn groups except the latest 2 groups.
    - Trims older (> keep_recent_groups=4) ordinary oversized tool outputs (> 4,000 chars)
      down to 2,000 chars using head+tail truncation with /tmp/* path hints preserved.
    - Protects policy/instruction/state/files reads (`/app/files/*`, quy_che, the_le,
      phu_luc, huong_dan, dieu_le, pre_state, facts.md) up to 8,000 chars so policy
      clauses are never destroyed by rolling compaction.

    Tier 2 (runs when force=True or above soft/hard token ceiling, default 28,000):
    - Compacts older ordinary tool outputs down to 800 chars, while keeping protected
      policy/state reads at up to 4,000 chars.
    - Drops oldest non-protected atomic turn groups first (pinning group 0 and protected
      policy groups as long as possible) to stay within budget.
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

    # Tier 1: Rolling observation masking (preserves policy/files reads at 8,000 chars).
    # In GUI mode, keep only the latest 1 screenshot group (each 1280x720 screenshot costs ~900-1100
    # image tokens!) and summarize older gui_act/gui_screenshot tool outputs beyond the last 4 turns
    # into 1-line action summaries so GUI prompts stay lean (~8-9.5K tokens instead of 15K+).
    keep_img_groups = GUI_KEEP_RECENT_IMAGES if gui_mode else 2
    if len(groups) > keep_img_groups:
        for g in groups[:-keep_img_groups]:
            for msg in g:
                if _strip_images_in_message(msg):
                    changed = True

    eff_keep_recent = min(keep_recent_groups, GUI_KEEP_RECENT_GROUPS) if gui_mode else keep_recent_groups
    rolling_cutoff = max(0, len(groups) - max(1, eff_keep_recent))
    for g in groups[:rolling_cutoff]:
        tc_map = _tool_calls_by_id(g)
        for msg in g:
            if msg.get("role") != "tool":
                continue
            tc = tc_map.get(str(msg.get("tool_call_id") or ""))
            if gui_mode and _summarize_old_gui_tool_message(msg, tc):
                changed = True
                continue
            if is_protected_policy_message(msg, tc):
                if _truncate_tool_message(
                    msg,
                    limit=POLICY_TOOL_RESULT_KEEP_CHARS,
                    min_len_to_compact=POLICY_TOOL_RESULT_THRESHOLD,
                ):
                    changed = True
            else:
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
        eff_soft_cap = min(int(soft_token_limit), GUI_SOFT_PROMPT_TOKEN_LIMIT) if gui_mode else int(soft_token_limit)
        soft_limit = min(eff_soft_cap, int(effective_limit * 0.65))
    elif gui_mode:
        soft_limit = min(GUI_SOFT_PROMPT_TOKEN_LIMIT, int(effective_limit * 0.65))
    else:
        soft_limit = int(effective_limit * 0.72)

    need_tier2 = force or last_prompt_tokens >= soft_limit or tier1_tokens >= soft_limit
    if not need_tier2:
        if not changed:
            return messages, False
        return tier1_rebuilt, True

    # Tier 2: Aggressive compaction under soft/hard token ceiling.
    if gui_mode and not force:
        target_tokens = int(soft_limit * 0.72)
        # In GUI mode, observed_cpt from last_prompt_tokens includes ~1K image tokens + tool schemas;
        # cap observed_cpt at 2.5 and floor at header + kept screenshot + recent turn buffer so
        # soft compaction NEVER wipes recent turns or strips the active screenshot.
        base_target_chars = int(target_tokens * min(observed_cpt, 2.5))
        kept_img_chars = (
            8_000
            if groups
            and any(
                isinstance(m.get("content"), list)
                and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
                for m in groups[-1]
            )
            else 0
        )
        gui_floor_chars = _estimate_chars(header) + kept_img_chars + 4_500
        target_chars = max(base_target_chars, gui_floor_chars)
    else:
        target_tokens = int(effective_limit * 0.45) if force else int(soft_limit * 0.65)
        target_chars = int(target_tokens * observed_cpt)

    # Pass 1: truncate tool outputs (and older verbose assistant prose in GUI mode)
    tier2_cutoff = max(0, len(groups) - 2)
    for g in groups[:tier2_cutoff]:
        tc_map = _tool_calls_by_id(g)
        for msg in g:
            if gui_mode and msg.get("role") == "assistant" and isinstance(msg.get("content"), str) and len(msg["content"]) > 240:
                msg["content"] = msg["content"][:220] + "... [compacted]"
                changed = True
                continue
            if msg.get("role") != "tool":
                continue
            tc = tc_map.get(str(msg.get("tool_call_id") or ""))
            if gui_mode and _summarize_old_gui_tool_message(msg, tc):
                changed = True
                continue
            lim = POLICY_TIER2_COMPACT_CHARS if is_protected_policy_message(msg, tc) else OLD_TOOL_RESULT_COMPACT_CHARS
            if _truncate_tool_message(msg, limit=lim):
                changed = True

    # Pass 2: drop oldest complete turn groups while pinning group 0 AND protected policy
    # groups as long as possible; only drop protected/group-0 groups when no ordinary
    # droppable groups remain.
    rebuilt = _rebuild(with_note=False)
    dropped = 0
    pinned_first = False
    min_keep = (
        min(4, len(groups))
        if (gui_mode and not force)
        else (1 if force else min(2, len(groups)))
    )
    while len(groups) > min_keep and ((force and dropped == 0) or _estimate_chars(rebuilt) > target_chars):
        droppable_end = len(groups) - min_keep
        drop_idx: int | None = None
        # First prefer dropping oldest non-protected group strictly before the protected tail `groups[-min_keep:]`
        for idx in range(1, droppable_end):
            if not _group_has_protected_policy(groups[idx]):
                drop_idx = idx
                break
        if drop_idx is None:
            if droppable_end > 1:
                drop_idx = 1
            else:
                drop_idx = 0

        if drop_idx == 0:
            groups.pop(0)
            pinned_first = False
        else:
            groups.pop(drop_idx)
            pinned_first = True
        dropped += 1
        changed = True
        rebuilt = _rebuild(with_note=True, pinned_first=pinned_first)

    # Pass 3: last resort when still over target or force=True made no change yet.
    # On soft compaction (force=False), NEVER touch the latest turn group so the active
    # screenshot and tool output are preserved intact.
    pass3_groups = groups if force else groups[:-1]
    rebuilt = _rebuild(with_note=(dropped > 0), pinned_first=pinned_first)
    if _estimate_chars(rebuilt) > target_chars or (force and not changed):
        for g in pass3_groups:
            for msg in g:
                if _truncate_tool_message(msg, limit=OLD_TOOL_RESULT_COMPACT_CHARS):
                    changed = True
        rebuilt = _rebuild(with_note=(dropped > 0), pinned_first=pinned_first)
    if _estimate_chars(rebuilt) > target_chars or (force and not changed):
        for g in pass3_groups:
            for msg in g:
                if _strip_images_in_message(msg):
                    changed = True
        rebuilt = _rebuild(with_note=(dropped > 0), pinned_first=pinned_first)
    if _estimate_chars(rebuilt) > target_chars or (force and not changed):
        for g in pass3_groups:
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
