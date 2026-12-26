"""Stage 2: Strategic Policy & Decision Contract Planner (ModelTier.PRO)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from typing import Any

from openai import APITimeoutError

from st_osv.governor import LLMGateway
from st_osv.types import (
    CaseDossier,
    DecisionContract,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """You are an expert enterprise policy compiler for VNPT AI Hackathon Track 2.
Your task is to read the verbatim task instruction, the structured CaseDossier, and a concise
environment ProbeReport, and compile a precise, unambiguous, executable DecisionContract as JSON.

Carefully handle both Vietnamese and English enterprise policies, legal/internal addenda,
date/timezone rules (especially UTC+7 / Asia/Ho_Chi_Minh), VND integer rounding, words-vs-digits
reconciliation, legacy Vietnamese encoding notes, exception precedence, and read-only constraints.

Return ONLY a valid JSON object matching this exact schema:
{
  "scope_filter": "string describing exact in-scope vs out-of-scope records, dates, IDs, or files",
  "rules_ordered": ["ordered list of concrete business/policy rules with precedence (exceptions & addenda first)"],
  "reason_code_priority": ["ordered list of reason codes when multiple conditions match"],
  "output_specs": [
    {
      "path": "/app/output/...",
      "format": "json | csv | xlsx | txt | md | other",
      "required_keys_or_columns": ["list of required keys or column headers"],
      "constraints": "rounding, sorting, row count, encoding, formula, sign, or date constraints"
    }
  ],
  "assertions": ["concrete verifiable Python/data assertions to check before final commit"],
  "execution_steps": ["ordered concrete execution steps respecting the task surface mode"],
  "is_read_only_app": false,
  "mutation_policy": "explicit statement of allowed vs forbidden HTTP/DB/GUI/file mutations"
}

Strict constraints:
- Never include raw HTML dumps, conversational prose, or markdown fences outside JSON.
- Keep every JSON string concise and action-oriented (single short sentence per item; at most 15 rules, 10 assertions, and 10 execution steps; zero essays or repeated text) so the entire JSON fits comfortably within 1,500 output tokens.
- Respect surface boundaries:
  - cli_files: read from /app/files, /app/du_lieu_cu, /app/logs (never modify them); write outputs to /app/output/ (staged in /tmp/work/candidate_output/ first).
  - http_web: stage POST/PUT/DELETE mutations in /tmp/work/staged_mutations.json during execution; only GET during dry-run; read-only apps forbid ALL writes.
  - gui_http / gui_x11: screen-only interactions (screenshots + mouse/keyboard). NEVER inspect backend DBs or call backend APIs directly.
- Set `is_read_only_app: true` ONLY when the task instruction explicitly forbids ALL mutations to the web/mail/GUI app itself (e.g., "chỉ tra cứu", "việc tra cứu: không tạo, sửa, hủy hay xóa bất cứ thứ gì trên trang quản trị", "read-only lookup").
- NEVER set `is_read_only_app: true` merely because of local input file guards (e.g., "không sửa tệp gốc", "không chỉnh sửa tệp này", "không sửa, xóa tệp trong /app/files/"), conditional skip rules (e.g., "yêu cầu không đủ điều kiện thì không thay đổi"), or Stage 3A dry-run staging of HTTP mutations in `/tmp/work/staged_mutations.json`. If the instruction asks to reply/send mail, update prices/inventory, approve/reject requests, create/modify/cancel orders, or close tickets on the app, `is_read_only_app` MUST be `false`.
- Preserve exact Vietnamese diacritics, field names, reason codes, file paths, and numeric thresholds."""

_MAX_SUMMARY_CHARS = 1200
_MAX_FILES_TREE = 80
_MAX_VISUAL_RAW_TEXT = 800
_MAX_WEB_FINDINGS_CHARS = 4000
_MAX_INSTRUCTION_CHARS = 24_000
_MAX_DOSSIER_ITEM_CHARS = 1200
_MAX_DOSSIER_LIST_ITEMS = 30
_LOW_TIME_MEDIUM_THRESHOLD_S = 360.0

_EXPLICIT_APP_READONLY_RE = re.compile(
    r"(?:"
    r"chỉ\s+tra\s+cứu|"
    r"việc\s+tra\s+cứu|"
    r"không\s+tạo\s*,?\s*sửa\s*,?\s*hủy\s*(?:hay|hoặc)\s*xóa|"
    r"không\s+(?:được\s+)?(?:tạo|sửa|thay\s+đổi|cập\s+nhật|xóa|ghi)\b[^.\n]{0,50}\b"
    r"(?:trên\s+trang\s+quản\s+trị|trên\s+phần\s+mềm|trên\s+hệ\s+thống)|"
    r"\bread[- ]only\b|"
    r"\baudit\s+only\b|"
    r"\bdo\s+not\s+(?:modify|mutate|edit|create|delete|submit|post)\b[^.\n]{0,40}\b"
    r"(?:app|web|portal|admin|site|database|server)\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_WEB_MUTATION_RE = re.compile(
    r"(?:"
    r"trả\s+lời\b[^.\n]{0,30}\bthư|"
    r"gửi\b[^.\n]{0,30}\bthư|"
    r"cập\s+nhật\s+(?:giá|tồn\s+kho|thông\s+tin|trạng\s+thái)|"
    r"lập\s+phiếu|"
    r"tạo\s+(?:đơn|phiếu|yêu\s+cầu)|"
    r"nhập\s+kho|"
    r"điều\s+chỉnh\s+(?:tồn\s+kho|kiểm\s+kê)|"
    r"đóng\s+(?:yêu\s+cầu|ticket)|"
    r"áp\s+(?:dụng\s+)?mã\s+giảm\s+giá|"
    r"hoàn\s+tiền|"
    r"hủy\s*,?\s*đổi\s+đơn|"
    r"duyệt\s+công\s+nợ|"
    r"(?:duyệt|từ\s+chối)\b[^.\n]{0,40}\b(?:đề\s+nghị|đơn|phiếu|yêu\s+cầu)|"
    r"xử\s+lý\b[^.\n]{0,40}\b(?:yêu\s+cầu|đề\s+nghị|đơn\s+nghỉ|đơn\s+hàng|kết\s+quả\s+kiểm\s+kê)|"
    r"(?:reply|send)\b[^.\n]{0,25}\b(?:email|mail|message)"
    r")",
    re.IGNORECASE,
)


def _instruction_forbids_app_mutation(instruction: str) -> bool:
    """Return True if instruction explicitly marks the web/GUI app as read-only/lookup-only."""
    if not instruction:
        return False
    clean = re.sub(r"[*_`]+", "", instruction)
    return bool(_EXPLICIT_APP_READONLY_RE.search(clean))


def _instruction_requires_web_mutation(instruction: str) -> bool:
    """Return True if instruction explicitly requires web/mail/app mutations (and is not lookup-only)."""
    if not instruction:
        return False
    clean = re.sub(r"[*_`]+", "", instruction)
    if _EXPLICIT_APP_READONLY_RE.search(clean):
        return False
    return bool(_EXPLICIT_WEB_MUTATION_RE.search(clean))


def _truncate(value: Any, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [truncated {len(text) - limit} chars]"


def _compact_probe(probe: ProbeReport) -> dict[str, Any]:
    """Build a compact probe summary with zero raw dumps or full hash maps."""
    readonly_counts = {
        directory: len(hashes) if isinstance(hashes, dict) else 0
        for directory, hashes in (probe.readonly_hashes or {}).items()
    }

    files_summary: list[dict[str, Any]] = []
    for entry in (probe.files_tree or [])[:_MAX_FILES_TREE]:
        if isinstance(entry, dict):
            files_summary.append(
                {
                    "path": entry.get("path", ""),
                    "size": entry.get("size"),
                    "ext": entry.get("ext", ""),
                }
            )
    if len(probe.files_tree or []) > _MAX_FILES_TREE:
        files_summary.append(
            {"path": f"... ({len(probe.files_tree) - _MAX_FILES_TREE} more files)"}
        )

    xlsx_summary: dict[str, Any] = {}
    for path, meta in (probe.xlsx_previews or {}).items():
        if isinstance(meta, dict):
            sheets = meta.get("sheets") or []
            if isinstance(sheets, list):
                sheet_names = [
                    s.get("name", s) if isinstance(s, dict) else str(s)
                    for s in sheets[:20]
                ]
            elif isinstance(sheets, dict):
                sheet_names = list(sheets.keys())[:20]
            else:
                sheet_names = []
            xlsx_summary[path] = {"sheets": sheet_names}
        else:
            xlsx_summary[path] = {"present": True}

    extracted_file_sizes = {
        path: len(text or "") for path, text in (probe.extracted_texts or {}).items()
    }

    return {
        "surface": probe.surface.value if isinstance(probe.surface, SurfaceMode) else str(probe.surface),
        "has_gui_token": bool(probe.has_gui_token),
        "gui_url": probe.gui_url,
        "display": probe.display,
        "has_session": bool(probe.has_session),
        "service_urls": list(probe.service_urls or [])[:20],
        "readonly_dir_file_counts": readonly_counts,
        "files_tree": files_summary,
        "extracted_text_chars": extracted_file_sizes,
        "scanned_pdfs": list(probe.scanned_pdfs or [])[:30],
        "image_files": list(probe.image_files or [])[:30],
        "xlsx_sheets": xlsx_summary,
        "available_tools": list(probe.available_tools or []),
        "raw_summary": _truncate(probe.raw_summary, _MAX_SUMMARY_CHARS),
    }


def _compact_dossier(dossier: CaseDossier) -> dict[str, Any]:
    """Return compact dossier dict without oversized raw OCR, rambling text, or HTML dumps."""
    raw = dossier.to_dict()

    if raw.get("task_summary"):
        raw["task_summary"] = _truncate(raw["task_summary"], _MAX_DOSSIER_ITEM_CHARS)

    for list_key in ("rules", "exceptions", "ambiguities", "scope_constraints"):
        items = raw.get(list_key)
        if isinstance(items, list):
            raw[list_key] = [
                _truncate(item, _MAX_DOSSIER_ITEM_CHARS)
                for item in items[:_MAX_DOSSIER_LIST_ITEMS]
            ]

    visual_compact: list[dict[str, Any]] = []
    for item in raw.get("visual_findings") or []:
        if isinstance(item, dict):
            copied = dict(item)
            if "raw_text" in copied and copied["raw_text"]:
                copied["raw_text"] = _truncate(copied["raw_text"], _MAX_VISUAL_RAW_TEXT)
            visual_compact.append(copied)
    raw["visual_findings"] = visual_compact

    web = raw.get("web_findings")
    if web:
        web_json = json.dumps(web, ensure_ascii=False)
        if len(web_json) > _MAX_WEB_FINDINGS_CHARS:
            raw["web_findings"] = {
                "truncated": True,
                "original_chars": len(web_json),
                "preview": web_json[:_MAX_WEB_FINDINGS_CHARS],
            }

    return raw


def _as_str_list(value: Any, fallback: list[str] | None = None) -> list[str]:
    if isinstance(value, list):
        items = [str(x).strip() for x in value if str(x).strip()]
        if items:
            return items
    elif isinstance(value, str) and value.strip():
        return [value.strip()]
    return list(fallback or [])


def _normalize_output_specs(
    raw_specs: Any,
    dossier_reqs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    source = raw_specs if isinstance(raw_specs, list) and raw_specs else dossier_reqs
    normalized: list[dict[str, Any]] = []
    for item in source or []:
        if isinstance(item, str) and item.strip():
            path = item.strip()
            ext = path.rsplit(".", 1)[-1].lower() if "." in path else "other"
            normalized.append(
                {
                    "path": path,
                    "format": ext,
                    "required_keys_or_columns": [],
                    "constraints": "",
                }
            )
            continue
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or item.get("file") or item.get("output_path") or "").strip()
        fmt = str(item.get("format") or item.get("type") or "").strip().lower()
        if not fmt and "." in path:
            fmt = path.rsplit(".", 1)[-1].lower()
        req_keys = (
            item.get("required_keys_or_columns")
            or item.get("required_keys")
            or item.get("columns")
            or item.get("keys")
            or []
        )
        if isinstance(req_keys, str):
            req_keys = [k.strip() for k in req_keys.split(",") if k.strip()]
        elif not isinstance(req_keys, list):
            req_keys = []
        else:
            req_keys = [str(k).strip() for k in req_keys if str(k).strip()]
        constraints = item.get("constraints") or item.get("notes") or ""
        if isinstance(constraints, list):
            constraints = "; ".join(str(c).strip() for c in constraints if str(c).strip())
        normalized.append(
            {
                "path": path,
                "format": fmt or "other",
                "required_keys_or_columns": req_keys,
                "constraints": str(constraints).strip(),
            }
        )
    return normalized


def _normalize_contract(
    data: dict[str, Any],
    probe: ProbeReport,
    dossier: CaseDossier,
    instruction: str = "",
) -> DecisionContract:
    """Validate and normalize raw planner JSON into a strict DecisionContract."""
    if not isinstance(data, dict):
        data = {}

    scope_filter = str(data.get("scope_filter") or "").strip()
    if not scope_filter and dossier.scope_constraints:
        scope_filter = "; ".join(str(s) for s in dossier.scope_constraints if str(s).strip())
    if not scope_filter:
        scope_filter = "Process all items explicitly requested by the task instruction."

    rules_ordered = _as_str_list(data.get("rules_ordered"), fallback=list(dossier.rules or []))
    reason_code_priority = _as_str_list(
        data.get("reason_code_priority"),
        fallback=list(dossier.reason_code_priority or []),
    )
    output_specs = _normalize_output_specs(
        data.get("output_specs"),
        list(dossier.output_requirements or []),
    )
    assertions = _as_str_list(data.get("assertions"))
    execution_steps = _as_str_list(data.get("execution_steps"))

    raw_read_only = data.get("is_read_only_app")
    is_read_only = bool(raw_read_only) if isinstance(raw_read_only, bool) else False
    if _instruction_forbids_app_mutation(instruction):
        is_read_only = True
    elif _instruction_requires_web_mutation(instruction):
        if is_read_only or dossier.is_read_only_app:
            logger.warning(
                "Overriding false-positive is_read_only_app=True because instruction explicitly requires web/app mutations."
            )
        is_read_only = False
    elif dossier.is_read_only_app:
        is_read_only = True

    mutation_policy = str(data.get("mutation_policy") or "").strip()
    is_gui = probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11)

    if is_read_only:
        forbidden_clause = (
            "FORBIDDEN: This app is read-only. Do NOT perform any HTTP POST/PUT/PATCH/DELETE "
            "or database/backend writes."
        )
        if not mutation_policy:
            mutation_policy = forbidden_clause
        elif "forbid" not in mutation_policy.lower() and "read-only" not in mutation_policy.lower():
            mutation_policy = f"{forbidden_clause} {mutation_policy}"
    elif is_gui:
        gui_clause = (
            "GUI screen-only: apply mutations ONLY via on-screen mouse/keyboard actions; "
            "NEVER inspect backend DBs or call backend APIs directly."
        )
        if not mutation_policy:
            mutation_policy = gui_clause
        elif "screen" not in mutation_policy.lower():
            mutation_policy = f"{gui_clause} {mutation_policy}"
    else:
        # Clear misleading FORBIDDEN/read-only phrasing if a false-positive read-only flag was overridden.
        if _instruction_requires_web_mutation(instruction) and (
            "forbid" in mutation_policy.lower() or "read-only" in mutation_policy.lower()
        ):
            mutation_policy = ""
        if not mutation_policy:
            if probe.surface == SurfaceMode.HTTP_WEB:
                mutation_policy = (
                    "Stage all state-changing HTTP mutations in /tmp/work/staged_mutations.json "
                    "during dry-run; apply sequentially only during atomic commit."
                )
            else:
                mutation_policy = (
                    "Read-only inputs (/app/files, /app/logs, /app/du_lieu_cu) must remain unchanged. "
                    "Write outputs only to /tmp/work/candidate_output/ before atomic commit to /app/output/."
                )

    return DecisionContract(
        scope_filter=scope_filter,
        rules_ordered=rules_ordered,
        reason_code_priority=reason_code_priority,
        output_specs=output_specs,
        assertions=assertions,
        execution_steps=execution_steps,
        is_read_only_app=is_read_only,
        mutation_policy=mutation_policy,
    )


def _select_reasoning_budget(
    dossier: CaseDossier,
    gateway: LLMGateway,
    *,
    is_gui: bool = False,
) -> tuple[str, int]:
    """Select fast v-pro reasoning_effort in {'low', 'medium'} (never xhigh) and max_tokens >= 8192."""
    if is_gui:
        return "low", 8192
    if dossier.high_complexity and gateway.seconds_remaining() >= _LOW_TIME_MEDIUM_THRESHOLD_S:
        return "medium", 8192
    return "low", 8192


async def build_contract(
    instruction: str,
    probe: ProbeReport,
    dossier: CaseDossier,
    gateway: LLMGateway,
) -> DecisionContract:
    """Compile the Stage 2 DecisionContract using ModelTier.PRO with fast resilience fallbacks."""
    is_gui = probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11)
    reasoning_effort, max_tokens = _select_reasoning_budget(dossier, gateway, is_gui=is_gui)

    payload = {
        "instruction": _truncate(instruction, _MAX_INSTRUCTION_CHARS),
        "probe_summary": _compact_probe(probe),
        "case_dossier": _compact_dossier(dossier),
    }

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Compile the DecisionContract JSON for this task. "
                "Double-check scope boundaries, exception precedence, reason codes, "
                "output formats/keys, UTC+7 dates, VND integer rounding, and read-only rules.\n\n"
                + json.dumps(payload, ensure_ascii=False)
            ),
        },
    ]

    remaining = gateway.seconds_remaining()
    timeout_override: float | None = None
    if math.isfinite(remaining):
        timeout_override = min(75.0, max(20.0, remaining - 90.0))

    data: dict[str, Any] = {}
    need_swift_fallback = False
    try:
        call_kwargs: dict[str, Any] = {
            "stage": "planner",
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
        }
        if timeout_override is not None:
            call_kwargs["timeout_override"] = timeout_override
        data, resp = await gateway.complete_json(
            ModelTier.PRO,
            messages,
            **call_kwargs,
        )
        if not data and getattr(resp, "finish_reason", "stop") in ("length", "timeout", "error"):
            need_swift_fallback = True
    except (APITimeoutError, asyncio.TimeoutError, ValueError) as exc:
        logger.warning(
            "Planner PRO call failed (%s); will attempt fast fallback or deterministic contract.",
            exc,
        )
        need_swift_fallback = True

    if need_swift_fallback and gateway.seconds_remaining() > 45.0:
        try:
            swift_timeout = (
                min(35.0, max(15.0, gateway.seconds_remaining() - 25.0))
                if math.isfinite(gateway.seconds_remaining())
                else 35.0
            )
            data, _ = await gateway.complete_json(
                ModelTier.SWIFT,
                messages,
                stage="planner_fallback_swift",
                thinking=False,
                max_tokens=4096,
                temperature=0.0,
                timeout_override=swift_timeout,
            )
        except (APITimeoutError, asyncio.TimeoutError, ValueError) as exc:
            logger.warning(
                "Planner SWIFT fallback also failed (%s); using deterministic contract from dossier.",
                exc,
            )
            data = {}

    return _normalize_contract(data, probe, dossier, instruction=instruction)
