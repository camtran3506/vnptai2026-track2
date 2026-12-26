"""Stage 4: Two-Layer Independent Adversarial Verifier & Atomic Commit."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment
from PIL import Image

from st_osv.governor import LLMGateway
from st_osv.types import (
    CaseDossier,
    CriticVerdict,
    DecisionContract,
    ExecutionResult,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)

_VERIFY_MARKER = "===ST_OSV_VERIFY_JSON==="
_COMMIT_MARKER = "===ST_OSV_COMMIT_JSON==="
_LOW_TIME_SKIP_CRITIC_S = 95.0
_MAX_PREVIEW_BUDGET_CHARS = 25000
_MAX_MUTATIONS_PREVIEW_CHARS = 6000
_MAX_STDOUT_PREVIEW_CHARS = 3000
_MAX_EXPLORE_PREVIEW_CHARS = 10000
_MAX_POLICY_TEXTS_CHARS = 24000
_MAX_FINAL_CODE_CHARS = 14000
_CRITIC_MEDIUM_MIN_REMAINING_S = 300.0

CRITIC_SYSTEM_PROMPT = """You are an independent, adversarial QA auditor for VNPT AI Hackathon Track 2.
You have NO prior worker context. Cross-check EVERY single number, date, cutoff rule,
refund/adjustment rule, tie-breaker, reason_code, and staged HTTP mutation URL/method/field
against the VERBATIM policy_texts, explore_summary, and actual candidate outputs.

STAGING ARCHITECTURE (CRITICAL — DO NOT FALSE-FAIL ON THIS):
- Stage 3A is a dry-run staging phase: the executor is FORBIDDEN from writing directly to `/app/output/`
  or sending live `POST`/`PUT`/`PATCH`/`DELETE` HTTP requests during Stage 3A.
- Candidate files are staged in `/tmp/work/candidate_output/` (shown in `candidate_files` & `candidate_previews`),
  and HTTP mutations are staged in `/tmp/work/staged_mutations.json` (shown in `staged_mutations_preview`).
- Stage 4 `atomic_commit` AUTOMATICALLY copies `/tmp/work/candidate_output/` -> `/app/output/` and replays
  `/tmp/work/staged_mutations.json` AFTER you return PASS.
- NEVER fail a candidate merely because files are staged under `/tmp/work/candidate_output/` instead of
  `/app/output/` or because HTTP mutations are staged in `staged_mutations.json` rather than already executed live!
  Only fail if required files are absent from `candidate_files`, if `staged_mutations_count == 0` when web mutations
  are required, or if staged URLs/methods/body fields/values are wrong.

Check aggressively for:
1. Scope leaks: out-of-scope records included, or in-scope records omitted.
2. Wrong reason_code priority or violated addendum/exception precedence.
3. Missing output files, wrong paths/filenames, missing required keys/columns, or missing emails/staged mutations.
4. Rounding, sign, currency (integer VND), refund/adjustment, tie-breaker, or aggregation arithmetic errors.
5. Date, cutoff, or timezone (UTC+7 / Asia/Ho_Chi_Minh) errors.
6. Words-vs-digits mismatch (số tiền bằng chữ vs số tiền bằng số).
7. Unrequested edits, extra stray files, or read-only app violations.
8. For GUI tasks, inspect the confirmation screenshot carefully to verify every requested action is visibly applied.
9. Reject "KHONG_DU_DU_LIEU", empty [], null, or zero staged mutations unless explore_summary / observed data clearly proves the records do not exist or every item was legitimately refused under the policy.
10. Encoding/mojibake audit: inspect Vietnamese text fields in candidate CSV/JSON — if names, units, or addresses contain garbled legacy-encoding/Latin-1 artifacts (Ã, Ä, ®, µ, ¶, ¸, ¹, ¾, ¿, Ð, ×, Þ, ß, æ, ÷, ø, or \\ufffd), return FAIL with exact sample rows.
11. Uniform refusal / zero-detail audit: reject if ALL target items are uniformly refused with a verification/lookup error (e.g., KHONG_XAC_MINH) OR stdout_summary shows "0 details" / "0 slots" / None fields despite valid records in explore_summary.
12. Staged HTTP mutation audit: verify every URL (exact case), HTTP method, content_type, and form/JSON field name matches the real <form> observed in explore_summary / web_findings and satisfies policy_texts.
13. Cross-period / carry-over / close-day audit: whenever the verbatim policy mentions a cutoff, close-day, carry-over, addendum, or effective date for secondary records (refunds, returns, adjustments, amendments, approvals), explicitly verify from stdout/explore_summary that ALL cross-period secondary records (whose parent transaction is from an earlier/later period) were printed and checked — if only parent-filtered records appear or boundary rows are absent, return FAIL asking Stage 3A to print and audit every cross-period row.
14. Clause-by-Clause Code Audit: when final_solution_code is provided, do NOT trust headings or claims in stdout_summary alone — audit the ACTUAL Python code line-by-line against EVERY numbered clause/exception in verbatim policy_texts! Explicitly verify: (a) every exclusion clause (e.g., internal customers, gifts, shipping, cancelled rows) is applied ONLY to the exact metrics/questions it governs and NOT over-applied to other totals; (b) secondary/adjustment/refund tables are NOT pre-filtered by parent-period IDs before applying close-day/carry-over/cutoff rules; (c) date boundaries, tie-breakers, and rounding formulas in the code match the verbatim policy word-for-word. Cite the exact buggy code condition in defects and patch_instructions when returning FAIL.

Return ONLY a valid JSON object:
{
  "verdict": "PASS" or "FAIL",
  "defects": ["concise concrete defect descriptions (empty list if PASS)"],
  "patch_instructions": "exact targeted fix instructions if FAIL, else empty string"
}

If deterministic_errors is non-empty, you MUST return verdict "FAIL".
Keep internal reasoning and output concise (audit formulas/code logic and spot-check boundary rows rather than recomputing large tables row-by-row) so the JSON response always finishes cleanly within budget.
Do not give benefit of the doubt when a concrete discrepancy or missing requirement is visible."""


# Pure Python 3.12 stdlib script executed inside the task container for Layer 1 verification.
_LAYER1_SCRIPT = r'''
import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET

CONFIG = json.loads(base64.b64decode("__CONFIG_B64__").decode("utf-8"))
MARKER = "__MARKER__"
EXCEL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")
MAX_PREVIEW_TOTAL = CONFIG.get("max_preview_chars", 25000)
MAX_HASH_FILES = 500


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_readonly_hashes(readonly_hashes):
    errors = []
    for root_dir, expected in (readonly_hashes or {}).items():
        if not isinstance(expected, dict):
            continue
        if not os.path.isdir(root_dir):
            if expected:
                errors.append(f"Read-only directory missing: {root_dir}")
            continue
        actual = {}
        count = 0
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames.sort()
            for fname in sorted(filenames):
                full = os.path.join(dirpath, fname)
                if not os.path.isfile(full):
                    continue
                rel = os.path.relpath(full, root_dir).replace(os.sep, "/")
                try:
                    actual[rel] = sha256_file(full)
                except OSError as exc:
                    errors.append(f"Read-only file unreadable ({root_dir}/{rel}): {exc}")
                count += 1
                if count >= MAX_HASH_FILES:
                    break
            if count >= MAX_HASH_FILES:
                break

        for rel, exp_hash in expected.items():
            if rel not in actual:
                errors.append(f"Read-only file deleted: {root_dir}/{rel}")
            elif actual[rel] != exp_hash:
                errors.append(f"Read-only file modified (SHA-256 mismatch): {root_dir}/{rel}")
        if len(expected) < MAX_HASH_FILES:
            for rel in actual:
                if rel not in expected:
                    errors.append(f"Read-only file added: {root_dir}/{rel}")
    return errors


def resolve_candidate_path(spec_path, candidate_dir):
    p = (spec_path or "").strip()
    if not p:
        return ""
    if candidate_dir and p.startswith(candidate_dir.rstrip("/") + "/"):
        return p
    for prefix in ("/app/output/", "app/output/", "/app/output", "./"):
        if p.startswith(prefix):
            p = p[len(prefix):]
            break
    p = p.lstrip("/")
    return os.path.join(candidate_dir, p) if p else candidate_dir


def _local_tag(tag):
    return tag.split("}", 1)[-1] if "}" in tag else tag


def read_shared_strings(zf):
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    try:
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    except Exception:
        return []
    out = []
    for si in root:
        if _local_tag(si.tag) != "si":
            continue
        parts = []
        for elem in si.iter():
            if _local_tag(elem.tag) == "t" and elem.text:
                parts.append(elem.text)
        out.append("".join(parts))
    return out


def inspect_xlsx_xml(path, max_preview_rows=20):
    errors = []
    preview_lines = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
                errors.append(f"Invalid XLSX structure (missing required XML): {path}")
                return errors, ""
            shared = read_shared_strings(zf)
            sheet_names = []
            try:
                wb = ET.fromstring(zf.read("xl/workbook.xml"))
                for elem in wb.iter():
                    if _local_tag(elem.tag) == "sheet":
                        sheet_names.append(elem.attrib.get("name", "Sheet"))
            except Exception:
                pass
            ws_files = sorted(n for n in names if re.match(r"^xl/worksheets/sheet\d+\.xml$", n))
            found_errors = []
            for idx, ws in enumerate(ws_files):
                try:
                    root = ET.fromstring(zf.read(ws))
                except Exception as exc:
                    errors.append(f"XLSX worksheet XML parse error in {ws}: {exc}")
                    continue
                sname = sheet_names[idx] if idx < len(sheet_names) else os.path.basename(ws)
                rows_preview = []
                for row in root.iter():
                    if _local_tag(row.tag) != "row":
                        continue
                    row_vals = []
                    for c in row:
                        if _local_tag(c.tag) != "c":
                            continue
                        ctype = c.attrib.get("t", "")
                        ref = c.attrib.get("r", "")
                        val = ""
                        formula = ""
                        for child in c:
                            ctag = _local_tag(child.tag)
                            if ctag == "v" and child.text is not None:
                                val = child.text
                            elif ctag == "f" and child.text is not None:
                                formula = child.text
                            elif ctag == "is":
                                val = "".join(
                                    t.text for t in child.iter()
                                    if _local_tag(t.tag) == "t" and t.text
                                )
                        display_val = val
                        if ctype == "s" and val.isdigit():
                            si_idx = int(val)
                            if 0 <= si_idx < len(shared):
                                display_val = shared[si_idx]
                        if ctype == "e" or display_val.strip() in EXCEL_ERRORS:
                            found_errors.append(f"{sname}!{ref}={display_val or 'ERR'}")
                        row_vals.append(f"{display_val}" + (f" [={formula}]" if formula else ""))
                    if row_vals and len(rows_preview) < max_preview_rows:
                        rows_preview.append(" | ".join(row_vals[:15]))
                preview_lines.append(f"[Sheet: {sname}]")
                preview_lines.extend(rows_preview)
            if found_errors:
                sample = ", ".join(found_errors[:10])
                errors.append(f"XLSX formula error(s) in {path}: {sample}")
    except zipfile.BadZipFile:
        errors.append(f"Invalid XLSX (not a valid zip file): {path}")
    except Exception as exc:
        errors.append(f"XLSX inspection failed for {path}: {exc}")
    return errors, "\n".join(preview_lines)


def check_xlsx(path):
    errors, preview = inspect_xlsx_xml(path)
    lo = shutil.which("libreoffice")
    if lo and not any("not a valid zip" in e for e in errors):
        with tempfile.TemporaryDirectory(prefix="st_osv_lo_") as td:
            try:
                proc = subprocess.run(
                    [lo, "--headless", "--convert-to", "xlsx", "--outdir", td, path],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                converted = os.path.join(td, os.path.basename(path))
                if proc.returncode != 0 or not os.path.isfile(converted):
                    err_txt = (proc.stderr or proc.stdout or "").strip()[:300]
                    errors.append(f"LibreOffice recalc failed for {path}: rc={proc.returncode} {err_txt}")
                else:
                    recalc_errors, recalc_preview = inspect_xlsx_xml(converted)
                    for re_err in recalc_errors:
                        if re_err not in errors:
                            errors.append(f"[recalc] {re_err}")
                    if recalc_preview:
                        preview = recalc_preview
            except subprocess.TimeoutExpired:
                errors.append(f"LibreOffice recalc timed out for {path}")
            except Exception as exc:
                errors.append(f"LibreOffice recalc exception for {path}: {exc}")
    return errors, preview


_SENTINEL_STRINGS = {
    "",
    "KHONG_DU_DU_LIEU",
    "KHÔNG ĐỦ DỮ LIỆU",
    "NO_DATA",
    "N/A",
    "NULL",
    "NONE",
    "UNKNOWN",
    "ERROR",
}
_FETCH_ERROR_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:401|403|404|500)(?![A-Za-z0-9_-])"
    r"|JSONDecodeError|RemoteDisconnected|URLError|HTTPError"
    r"|0\s+records?|failed\s+to\s+fetch",
    re.IGNORECASE,
)


def _is_sentinel_or_empty(val):
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip().upper() in _SENTINEL_STRINGS
    if isinstance(val, list):
        return len(val) == 0 or all(_is_sentinel_or_empty(x) for x in val)
    if isinstance(val, dict):
        return len(val) == 0 or all(_is_sentinel_or_empty(v) for v in val.values())
    return False


def _is_non_file_spec(spec):
    spec_type = str(spec.get("type") or "").strip().lower()
    if spec_type in ("web_mutation", "mutation", "http_mutation", "gui", "gui_action", "db_check"):
        return True
    rel_target = str(spec.get("path") or "").strip()
    if not rel_target:
        return True
    low = rel_target.lower()
    if low.startswith(("n/a", "none", "http://", "https://")):
        return True
    if "staged_mutations.json" in low or "no file" in low:
        return True
    return False


def _clean_key_spec(raw_key):
    s = str(raw_key or "").strip()
    if not s:
        return ""
    # Strip trailing parenthetical type annotations like "ma_hang (string)"
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    return cleaned


def _looks_like_prose_key(key_str):
    # Planner occasionally puts prose sentences in required_keys_or_columns; ignore those.
    if len(key_str) > 60:
        return True
    if ": " in key_str:
        return True
    if re.search(r"\b(?:must|should|preserved|unchanged|directory|containing|mirrors)\b", key_str, re.I):
        return True
    return False


def _check_json_key_path(data, key_path):
    """Check flat or dotted/bracketed key paths (e.g. 'chenh_lech[].ma_hang', 'a.b') against a dict.

    Returns True if satisfied (including when a nested array is legitimately empty []), False if missing.
    """
    if key_path in data:
        return True
    if "." not in key_path and "[]" not in key_path:
        return False
    parts = [p for p in key_path.split(".") if p]
    cur_objs = [data]
    for idx, part in enumerate(parts):
        is_arr = part.endswith("[]")
        field = part[:-2] if is_arr else part
        next_objs = []
        for obj in cur_objs:
            if not isinstance(obj, dict) or field not in obj:
                return False
            val = obj[field]
            if is_arr:
                if not isinstance(val, list):
                    return False
                # Empty nested array [] legitimately has no element sub-keys to check.
                if not val:
                    return True
                for item in val:
                    if isinstance(item, dict):
                        next_objs.append(item)
                    elif idx + 1 < len(parts):
                        return False
            else:
                if idx + 1 < len(parts):
                    if isinstance(val, dict):
                        next_objs.append(val)
                    elif isinstance(val, list):
                        if not val:
                            return True
                        for item in val:
                            if isinstance(item, dict):
                                next_objs.append(item)
                            else:
                                return False
                    else:
                        return False
        cur_objs = next_objs
    return True


def check_spec_file(spec, candidate_dir, exec_log_text=""):
    errors = []
    if _is_non_file_spec(spec):
        return errors, ""
    rel_target = str(spec.get("path") or "").strip()
    full_path = resolve_candidate_path(rel_target, candidate_dir)
    if not rel_target:
        return errors, ""
    # Directory output specs (e.g., /app/output/da_sap_xep/)
    if rel_target.endswith("/") or os.path.isdir(full_path):
        if not os.path.isdir(full_path):
            errors.append(f"Missing expected output directory: {rel_target} (looked at {full_path})")
            return errors, ""
        dir_files = []
        for dp, dns, fns in os.walk(full_path):
            dns.sort()
            for fn in sorted(fns):
                fp = os.path.join(dp, fn)
                if os.path.isfile(fp):
                    dir_files.append(os.path.relpath(fp, full_path).replace(os.sep, "/"))
        if not dir_files:
            errors.append(f"Expected output directory is empty (0 files): {rel_target}")
        preview = f"[directory {rel_target}: {len(dir_files)} files: {', '.join(dir_files[:30])}]"
        return errors, preview
    if not os.path.isfile(full_path):
        errors.append(f"Missing expected output file: {rel_target} (looked at {full_path})")
        return errors, ""
    size = os.path.getsize(full_path)
    if size == 0:
        errors.append(f"Output file is empty (0 bytes): {rel_target}")
        return errors, ""

    fmt = (spec.get("format") or "").lower()
    if not fmt and "." in full_path:
        fmt = full_path.rsplit(".", 1)[-1].lower()
    req_keys = spec.get("required_keys_or_columns") or []
    constraints = str(spec.get("constraints") or "")
    preview = ""

    if fmt == "json" or full_path.lower().endswith(".json"):
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
            if "\ufffd" in raw_text:
                rep_count = raw_text.count("\ufffd")
                idx = raw_text.find("\ufffd")
                snippet = raw_text[max(0, idx - 20): idx + 20].replace("\n", " ")
                errors.append(
                    f"JSON {rel_target} contains {rep_count} Unicode replacement character(s) (\\ufffd) near: {snippet!r}"
                )
            data = json.loads(raw_text)
            preview = raw_text[:6000]
            expects_object = bool(
                re.search(r"\b(?:json\s+object|object|dict)\b", constraints, re.I)
                and not re.search(r"\b(?:list|array)\s+of\b", constraints, re.I)
            )
            effective_keys = []
            for rk in req_keys:
                ck = _clean_key_spec(rk)
                if ck and not _looks_like_prose_key(ck):
                    effective_keys.append((str(rk), ck))
            if isinstance(data, dict):
                if effective_keys:
                    missing = [
                        raw_k
                        for raw_k, ck in effective_keys
                        if (raw_k not in data and not _check_json_key_path(data, ck))
                    ]
                    if missing:
                        errors.append(f"JSON {rel_target} missing required keys: {missing}")
            elif isinstance(data, list):
                if expects_object:
                    errors.append(
                        f"JSON {rel_target} schema mismatch: expected object/dict, got list (len={len(data)})"
                    )
                elif effective_keys:
                    if not data:
                        errors.append(
                            f"JSON {rel_target} schema mismatch: got empty list [] but expected required keys {[rk for rk, _ in effective_keys]}"
                        )
                    elif not isinstance(data[0], dict):
                        errors.append(
                            f"JSON {rel_target} schema mismatch: expected object with keys {[rk for rk, _ in effective_keys]}, got list of {type(data[0]).__name__}"
                        )
                    else:
                        missing = [
                            raw_k
                            for raw_k, ck in effective_keys
                            if (raw_k not in data[0] and not _check_json_key_path(data[0], ck))
                        ]
                        if missing:
                            errors.append(f"JSON {rel_target} items missing required keys: {missing}")
            elif effective_keys:
                errors.append(
                    f"JSON {rel_target} schema mismatch: expected object with keys {[rk for rk, _ in effective_keys]}, got {type(data).__name__}"
                )

            if _is_sentinel_or_empty(data) and exec_log_text:
                m_err = _FETCH_ERROR_RE.search(exec_log_text)
                if m_err:
                    errors.append(
                        f"JSON {rel_target} contains only empty/null/KHONG_DU_DU_LIEU values "
                        f"while execution log reports error: {m_err.group(0)}"
                    )
        except Exception as exc:
            errors.append(f"Invalid UTF-8 JSON in {rel_target}: {exc}")
    elif fmt == "csv" or full_path.lower().endswith(".csv"):
        try:
            with open(full_path, "r", encoding="utf-8-sig", newline="") as f:
                raw_text = f.read()
            if "\ufffd" in raw_text:
                rep_count = raw_text.count("\ufffd")
                idx = raw_text.find("\ufffd")
                snippet = raw_text[max(0, idx - 20): idx + 20].replace("\n", " ")
                errors.append(
                    f"CSV {rel_target} contains {rep_count} Unicode replacement character(s) (\\ufffd) near: {snippet!r}"
                )
            rows = list(csv.reader(io.StringIO(raw_text)))
            preview = raw_text[:6000]
            if not rows:
                errors.append(f"CSV {rel_target} has no rows")
            else:
                header = [h.strip() for h in rows[0]]
                if req_keys:
                    csv_keys = [
                        str(k).strip()
                        for k in req_keys
                        if str(k).strip() and not _looks_like_prose_key(str(k).strip())
                    ]
                    missing = [k for k in csv_keys if k not in header]
                    if missing:
                        errors.append(f"CSV {rel_target} missing required columns: {missing} (got {header})")
                data_rows = len(rows) - 1
                m_exact = re.search(r"(?:exact(?:ly)?|đúng)\s+(\d+)\s+(?:data\s+)?(?:rows?|dòng)", constraints, re.I)
                if m_exact:
                    expected_n = int(m_exact.group(1))
                    if data_rows != expected_n:
                        errors.append(f"CSV {rel_target} expected {expected_n} data rows, got {data_rows}")
        except Exception as exc:
            errors.append(f"Invalid UTF-8 CSV in {rel_target}: {exc}")
    elif fmt == "xlsx" or full_path.lower().endswith(".xlsx"):
        x_errs, x_prev = check_xlsx(full_path)
        errors.extend(x_errs)
        preview = x_prev[:6000]
    else:
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                preview = f.read(6000)
        except UnicodeDecodeError:
            preview = f"[binary file: {size} bytes]"
        except Exception as exc:
            errors.append(f"Could not read {rel_target}: {exc}")

    return errors, preview


def main():
    det_errors = []
    det_errors.extend(check_readonly_hashes(CONFIG.get("readonly_hashes") or {}))

    candidate_dir = CONFIG.get("candidate_output_dir") or "/tmp/work/candidate_output"
    check_outputs = bool(CONFIG.get("check_outputs"))
    output_specs = CONFIG.get("output_specs") or []
    previews = {}
    used_chars = 0
    candidate_files = []

    if os.path.isdir(candidate_dir):
        for dirpath, dirnames, filenames in os.walk(candidate_dir):
            dirnames.sort()
            for fname in sorted(filenames):
                full = os.path.join(dirpath, fname)
                if os.path.isfile(full):
                    rel = os.path.relpath(full, candidate_dir).replace(os.sep, "/")
                    candidate_files.append({"path": rel, "size": os.path.getsize(full)})

    exec_log_text = str(CONFIG.get("exec_log_text") or "")
    seen_preview_paths = set()
    if check_outputs:
        for spec in output_specs:
            s_errs, s_prev = check_spec_file(spec, candidate_dir, exec_log_text=exec_log_text)
            det_errors.extend(s_errs)
            rel_key = str(spec.get("path") or "")
            if s_prev and rel_key and used_chars < MAX_PREVIEW_TOTAL:
                chunk = s_prev[:MAX_PREVIEW_TOTAL - used_chars]
                previews[rel_key] = chunk
                used_chars += len(chunk)
                seen_preview_paths.add(os.path.normpath(resolve_candidate_path(rel_key, candidate_dir)))

    # Include previews of any remaining candidate files within budget.
    for entry in candidate_files:
        if used_chars >= MAX_PREVIEW_TOTAL:
            break
        full = os.path.join(candidate_dir, entry["path"])
        if os.path.normpath(full) in seen_preview_paths:
            continue
        if full.lower().endswith(".xlsx"):
            _, text = inspect_xlsx_xml(full)
        else:
            try:
                with open(full, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read(4000)
            except Exception:
                continue
        if text:
            chunk = text[:MAX_PREVIEW_TOTAL - used_chars]
            previews[entry["path"]] = chunk
            used_chars += len(chunk)

    staged_path = CONFIG.get("staged_mutations_path")
    staged_preview = ""
    staged_count = 0
    if staged_path and os.path.isfile(staged_path):
        try:
            with open(staged_path, "r", encoding="utf-8") as f:
                raw_mut = f.read()
            staged_preview = raw_mut[:CONFIG.get("max_mutations_chars", 6000)]
            parsed = json.loads(raw_mut)
            if not isinstance(parsed, list):
                det_errors.append(f"staged_mutations.json must be a JSON list, got {type(parsed).__name__}")
            else:
                staged_count = len(parsed)
                if CONFIG.get("is_read_only_app") and staged_count > 0:
                    det_errors.append(
                        f"Read-only app violation: staged_mutations.json contains {staged_count} mutation(s)"
                    )
                for idx, item in enumerate(parsed):
                    if not isinstance(item, dict):
                        det_errors.append(f"staged_mutations[{idx}] must be a dict")
                        continue
                    url = str(item.get("url") or "").strip()
                    method = str(item.get("method") or "").strip()
                    if not url or not (url.startswith("http://") or url.startswith("https://")):
                        det_errors.append(f"staged_mutations[{idx}] missing valid http(s) 'url'")
                    if not method:
                        det_errors.append(f"staged_mutations[{idx}] missing 'method'")
        except Exception as exc:
            det_errors.append(f"Invalid staged_mutations.json: {exc}")

    out = {
        "deterministic_errors": det_errors,
        "candidate_files": candidate_files,
        "previews": previews,
        "staged_count": staged_count,
        "staged_preview": staged_preview,
    }
    print(MARKER + json.dumps(out, ensure_ascii=False))


main()
'''


# Pure Python 3.12 stdlib script executed inside the task container for atomic commit.
_COMMIT_SCRIPT = r'''
import base64
import hashlib
import html
import json
import os
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request

CONFIG = json.loads(base64.b64decode("__CONFIG_B64__").decode("utf-8"))
MARKER = "__MARKER__"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_and_verify(candidate_dir, output_dir="/app/output"):
    copied = []
    errors = []
    if not candidate_dir or not os.path.isdir(candidate_dir):
        return copied, errors

    manifest = []
    for dirpath, dirnames, filenames in os.walk(candidate_dir):
        dirnames.sort()
        for fname in sorted(filenames):
            src = os.path.join(dirpath, fname)
            if not os.path.isfile(src):
                continue
            rel = os.path.relpath(src, candidate_dir)
            dst = os.path.join(output_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            src_size = os.path.getsize(src)
            src_hash = sha256_file(src)
            tmp_dst = dst + ".st_osv_tmp"
            try:
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, dst)
                manifest.append((rel.replace(os.sep, "/"), dst, src_size, src_hash))
            except Exception as exc:
                if os.path.exists(tmp_dst):
                    try:
                        os.remove(tmp_dst)
                    except OSError:
                        pass
                errors.append(f"Failed copying {rel}: {exc}")

    for rel, dst, src_size, src_hash in manifest:
        if not os.path.isfile(dst):
            errors.append(f"Read-back verify missing: {dst}")
            continue
        dst_size = os.path.getsize(dst)
        dst_hash = sha256_file(dst)
        if dst_size != src_size or dst_hash != src_hash:
            errors.append(
                f"Read-back verify mismatch for {rel}: size {dst_size}!={src_size} or sha256 mismatch"
            )
        else:
            copied.append({"path": rel, "size": dst_size, "sha256": dst_hash})
    return copied, errors


def load_session_cookie():
    session_path = "/app/.session"
    if not os.path.isfile(session_path):
        return ""
    try:
        with open(session_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read().strip()
        if raw.lower().startswith("cookie:"):
            raw = raw.split(":", 1)[1].strip()
        raw = re.sub(r"[\r\n]+", "", raw)
        return raw
    except OSError:
        return ""


def _html_to_visible_text(text):
    if not text:
        return ""
    s = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    s = re.sub(
        r"<(script|style|noscript|svg|head)\b[^>]*>.*?</\1>",
        " ",
        s,
        flags=re.I | re.S,
    )
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def _is_html_body(text):
    if not text:
        return False
    return bool(
        re.search(
            r"<(?:!doctype\s+html|html|head|body|div|p|span|form|table|section|main|h[1-6])\b",
            text,
            re.I,
        )
    )


def _make_response_preview(raw_body, limit=180):
    text = (raw_body or "").strip()
    if not text:
        return ""
    if _is_html_body(text):
        visible = _html_to_visible_text(text)
        return re.sub(r"\s+", " ", visible).strip()[:limit]
    return re.sub(r"\s+", " ", text).strip()[:limit]


_STRONG_ERROR_CLASS_RE = re.compile(
    r"(?:alert-danger|alert-warning|alert-error|error-msg|error-message|msg-err"
    r"|flash-err|flash-error|flash-danger|flash-warning"
    r"|notice-err|notice-error|notice-warning|invalid-feedback"
    r"|\berror\b|\bloi\b|\bfail(?:ed|ure)?\b|\binvalid\b)",
    re.I,
)
_BADGE_CLASS_RE = re.compile(r"(?:\bbadge\b|\bpill\b|\bchip\b)", re.I)
_UTILITY_ERROR_CLASS_RE = re.compile(
    r"(?:text-danger|bg-danger|text-warning|bg-warning|border-danger|border-warning|\bdanger\b|\bwarning\b)",
    re.I,
)
_GENERIC_BANNER_CLASS_RE = re.compile(r"(?:\balert\b|\bflash\b|\bnotice\b)", re.I)
_SUCCESS_CLASS_RE = re.compile(r"(?:\bsuccess\b|\bvalid\b|alert-info|notice-info|flash-info|is-valid)", re.I)
_SUCCESS_SIGNAL_RE = re.compile(
    r"(?:thành\s+công|đã\s+lưu|đã\s+cập\s+nhật|hoàn\s+tất|\bsuccess(?:ful(?:ly)?)?\b|\bsaved\b|\bupdated\b|da_luu=1)",
    re.I,
)
_STRICT_VISIBLE_ERROR_RE = re.compile(
    r"(?:invalid\s+csrf|csrf\s+(?:token\s+)?(?:invalid|missing|mismatch|failed|error)"
    r"|sai\s+mã\s+csrf|thiếu\s+mã\s+csrf"
    r"|\binternal\s+server\s+error\b|\bbad\s+request\b|\bunauthorized\b|\bforbidden\b"
    r"|\bmethod\s+not\s+allowed\b|\bfailed\s+to\s+save\b|\btraceback\s*\(most\s+recent\s+call\s+last\)"
    r"|lỗi\s+hệ\s+thống|có\s+lỗi\s+xảy\s+ra|đã\s+xảy\s+ra\s+lỗi|gặp\s+lỗi|xảy\s+ra\s+lỗi"
    r"|lỗi\s+xử\s+lý|lỗi\s+lưu|lỗi\s+cập\s+nhật|lỗi\s+xác\s+thực|lỗi\s+máy\s+chủ|lỗi\s*:"
    r"|không\s+hợp\s+lệ"
    r"|chưa\s+đăng\s+nhập|hết\s+hạn\s+đăng\s+nhập|phiên\s+đăng\s+nhập\s+hết\s+hạn"
    r"|từ\s+chối\s+truy\s+cập|yêu\s+cầu\s+bị\s+từ\s+chối|bị\s+từ\s+chối|không\s+có\s+quyền"
    r"|không\s+thể\s+thực\s+hiện|không\s+thể\s+lưu|không\s+thể\s+cập\s+nhật"
    r"|(?:lưu|cập\s+nhật|xử\s+lý|thao\s+tác|yêu\s+cầu|gửi|đăng\s+nhập|xác\s+thực)\s+thất\s+bại"
    r"|thất\s+bại\s*[!.:])",
    re.I,
)
_CONTEXTUAL_VISIBLE_ERROR_RE = re.compile(
    r"(?:không\s+tìm\s+thấy\s+(?:sản\s+phẩm|hàng\s+hóa|mã|bản\s+ghi|đơn\s+hàng|phiếu|dữ\s+liệu|tài\s+khoản|người\s+dùng|trang|yêu\s+cầu|mục|nhân\s+viên|khách\s+hàng)"
    r"|thiếu\s+(?:mã|trường|thông\s+tin|dữ\s+liệu|tham\s+số|giá|số\s+lượng|lý\s+do|token|csrf|file|tệp|bắt\s+buộc)"
    r"|bắt\s+buộc\s+nhập|vui\s+lòng\s+nhập|vui\s+lòng\s+chọn"
    r"|\blỗi\s+(?:nhập|dữ\s+liệu|kết\s+nối|định\s+dạng|tham\s+số)\b"
    r"|\bthất\s+bại\b)",
    re.I,
)


def _has_success_signal(final_url, visible_text):
    if re.search(r"(?:[?&](?:da_luu|saved|success|updated)=1\b)", final_url or "", re.I):
        return True
    if visible_text and _SUCCESS_SIGNAL_RE.search(visible_text):
        return True
    return False


def _detect_body_error(orig_url, final_url, body_text):
    text = (body_text or "").strip()
    orig_path = urllib.parse.urlparse(orig_url).path.lower()
    final_path = urllib.parse.urlparse(final_url).path.lower()
    if (
        final_path
        and any(tok in final_path for tok in ("/login", "/signin"))
        and not any(tok in orig_path for tok in ("/login", "/signin"))
    ):
        return f"Redirected to login page: {final_url}"

    if not text:
        return ""

    stripped_lstrip = text.lstrip()
    if stripped_lstrip.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                if obj.get("ok") is False or obj.get("success") is False:
                    return f"JSON response reported failure: {text[:240]}"
                if obj.get("error"):
                    return f"JSON response contains error: {str(obj.get('error'))[:200]}"
        except Exception:
            pass

    if _is_html_body(text):
        # Strip scripts/styles/comments before banner scan so JS/CSS never false-positives.
        cleaned_html = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
        cleaned_html = re.sub(
            r"<(script|style|noscript|svg|head)\b[^>]*>.*?</\1>",
            " ",
            cleaned_html,
            flags=re.I | re.S,
        )
        for m in re.finditer(
            r"<(?P<tag>div|p|span|li|section|aside|small|strong|em|b|label)(?P<attrs>\b[^>]*)>(?P<inner>.*?)</(?P=tag)>",
            cleaned_html,
            re.I | re.S,
        ):
            attrs = m.group("attrs") or ""
            if re.search(r"\bhidden\b|display\s*:\s*none", attrs, re.I):
                continue
            m_cls = re.search(r'\bclass\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', attrs, re.I)
            cls = (m_cls.group(1) if m_cls and m_cls.group(1) is not None else (m_cls.group(2) if m_cls else "")) or ""
            has_role_alert = bool(re.search(r'\brole\s*=\s*(?:"alert"|\'alert\')', attrs, re.I))
            is_badge = bool(_BADGE_CLASS_RE.search(cls))
            is_strong = bool(_STRONG_ERROR_CLASS_RE.search(cls)) and not is_badge
            is_utility = bool(_UTILITY_ERROR_CLASS_RE.search(cls))
            is_generic = bool(_GENERIC_BANNER_CLASS_RE.search(cls)) or has_role_alert
            if not (is_strong or is_utility or is_generic or is_badge):
                continue

            inner = _html_to_visible_text(m.group("inner"))
            if not inner or not re.search(r"[A-Za-zÀ-ỹ0-9]", inner):
                continue

            has_explicit_err = bool(
                _STRICT_VISIBLE_ERROR_RE.search(inner) or _CONTEXTUAL_VISIBLE_ERROR_RE.search(inner)
            )
            if is_strong:
                return f"HTML error banner: {inner[:200]}"
            if is_badge or (is_utility and not is_generic):
                if has_explicit_err:
                    return f"HTML error banner: {inner[:200]}"
                continue

            is_success_cls = bool(_SUCCESS_CLASS_RE.search(cls))
            if is_success_cls:
                continue

            # Generic alert/flash/notice/role=alert: skip clear success messages.
            if has_explicit_err or not _SUCCESS_SIGNAL_RE.search(inner):
                return f"HTML error banner: {inner[:200]}"

        visible = _html_to_visible_text(cleaned_html)
        m_strict = _STRICT_VISIBLE_ERROR_RE.search(visible)
        if m_strict:
            return f"HTML response indicates error: {m_strict.group(0)}"
        if not _has_success_signal(final_url, visible):
            m_ctx = _CONTEXTUAL_VISIBLE_ERROR_RE.search(visible)
            if m_ctx:
                return f"HTML response indicates error: {m_ctx.group(0)}"
        return ""

    m_plain = re.search(
        r"(?:^traceback\b|\binternal server error\b|\bbad request\b|\bunauthorized\b|\bforbidden\b"
        r"|\bmethod not allowed\b|\binvalid csrf\b|\bfailed to save\b"
        r"|lỗi hệ thống|chưa đăng nhập|hết hạn đăng nhập|từ chối truy cập|không thể thực hiện|không hợp lệ|thất bại)",
        text[:1000],
        re.I,
    )
    if m_plain:
        return f"Response body indicates error: {m_plain.group(0)}"
    return ""


def _same_url(url_a, url_b):
    a = urllib.parse.urlsplit(url_a or "")
    b = urllib.parse.urlsplit(url_b or "")
    return (a.scheme.lower(), a.netloc.lower(), a.path, a.query) == (
        b.scheme.lower(),
        b.netloc.lower(),
        b.path,
        b.query,
    )


def _detect_silent_noop(method, status, orig_url, final_url, body_text):
    if (method or "").upper() not in ("POST", "PUT", "PATCH"):
        return ""
    if status != 200:
        return ""
    if not _same_url(orig_url, final_url):
        return ""
    if not body_text or not re.search(r"<form\b", body_text, re.I):
        return ""
    visible = _html_to_visible_text(body_text)
    if _has_success_signal(final_url, visible):
        return ""
    return (
        f"Silent no-op suspected: {method.upper()} returned HTTP 200 on same URL "
        f"with <form> and no success signal"
    )


def _normalize_str_list(val):
    if val is None:
        return []
    if isinstance(val, str):
        return [val] if val else []
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if x is not None and str(x) != ""]
    return [str(val)]


_CONFIRM_PROMPT_RE = re.compile(
    r"(?:xác\s+nhận\s+thao\s+tác|xác\s+nhận\s+(?:đổi|cập\s+nhật|lưu|tạo|xóa|duyệt|gửi|thực\s+hiện)"
    r"|bạn\s+sắp\s+|bạn\s+có\s+chắc\s+chắn"
    r"|\bconfirm\s+(?:action|operation|change|update|submission|delete|creation)\b)",
    re.I,
)
_CONFIRM_BTN_RE = re.compile(r"(?:xác\s+nhận|đồng\s+ý|tiếp\s+tục|confirm|proceed|yes|submit|lưu)", re.I)
_CANCEL_BTN_RE = re.compile(r"(?:hủy|huỷ|quay\s+lại|cancel|back|abort)", re.I)


def _has_strong_commit_confirmation(method, status, orig_url, final_url, body_text):
    """Return True when the HTTP response itself strongly confirms mutation persistence."""
    if status in (201, 204):
        return True
    text = (body_text or "").strip()
    if text.lstrip().startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and (obj.get("ok") is True or obj.get("success") is True):
                return True
        except Exception:
            pass
    if 200 <= status < 300 and not _same_url(orig_url, final_url):
        final_path = urllib.parse.urlparse(final_url or "").path.lower()
        if not any(tok in final_path for tok in ("/login", "/signin")):
            return True
    visible = _html_to_visible_text(text) if _is_html_body(text) else text
    if _has_success_signal(final_url, visible):
        return True
    return False


def _extract_confirmation_form(final_url, body_text):
    """If an HTML 200 POST response is a 2-step confirmation page, extract its POST form."""
    if not body_text or not _is_html_body(body_text):
        return None
    visible = _html_to_visible_text(body_text)
    if _has_success_signal(final_url, visible):
        return None
    if not _CONFIRM_PROMPT_RE.search(visible):
        return None

    from html.parser import HTMLParser

    class _ConfirmFormParser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.forms = []
            self._cur = None
            self._sel = None
            self._opt = None
            self._ta = None
            self._btn = None

        def _end_opt(self):
            if self._opt is not None and self._sel is not None:
                txt = re.sub(r"\s+", " ", "".join(self._opt["parts"])).strip()
                val = self._opt["value"] if self._opt["value"] is not None else txt
                self._sel["options"].append({"value": val, "selected": self._opt["selected"]})
                self._opt = None

        def _end_sel(self):
            self._end_opt()
            if self._sel is not None:
                opts = self._sel["options"]
                sels = [o["value"] for o in opts if o["selected"]]
                self._sel["value"] = sels[-1] if sels else (opts[0]["value"] if opts else "")
                self._sel = None

        def _end_ta(self):
            if self._ta is not None:
                self._ta["value"] = "".join(self._ta.pop("parts"))
                self._ta = None

        def _end_btn(self):
            if self._btn is not None:
                self._btn["text"] = re.sub(r"\s+", " ", "".join(self._btn.pop("parts"))).strip()
                self._btn = None

        def handle_starttag(self, tag, attrs):
            t = tag.lower()
            a = {k.lower(): (v if v is not None else "") for k, v in attrs}
            if t == "form":
                self._cur = {
                    "action": a.get("action", ""),
                    "method": (a.get("method") or "GET").upper(),
                    "fields": [],
                }
            elif self._cur is None:
                return
            elif t == "input":
                self._cur["fields"].append({
                    "tag": "input",
                    "name": a.get("name", ""),
                    "type": (a.get("type") or "text").lower(),
                    "value": a.get("value", ""),
                    "checked": "checked" in a,
                    "disabled": "disabled" in a,
                })
            elif t == "select":
                self._end_sel()
                self._sel = {"tag": "select", "name": a.get("name", ""), "disabled": "disabled" in a, "options": []}
                self._cur["fields"].append(self._sel)
            elif t == "option" and self._sel is not None:
                self._end_opt()
                self._opt = {"value": a.get("value"), "selected": "selected" in a, "parts": []}
            elif t == "textarea":
                self._end_ta()
                self._ta = {"tag": "textarea", "name": a.get("name", ""), "disabled": "disabled" in a, "parts": []}
                self._cur["fields"].append(self._ta)
            elif t == "button":
                self._end_btn()
                self._btn = {
                    "tag": "button",
                    "name": a.get("name", ""),
                    "type": (a.get("type") or "submit").lower(),
                    "value": a.get("value", ""),
                    "disabled": "disabled" in a,
                    "formaction": a.get("formaction", ""),
                    "parts": [],
                }
                self._cur["fields"].append(self._btn)

        def handle_endtag(self, tag):
            t = tag.lower()
            if t == "option":
                self._end_opt()
            elif t == "select":
                self._end_sel()
            elif t == "textarea":
                self._end_ta()
            elif t == "button":
                self._end_btn()
            elif t == "form" and self._cur is not None:
                self._end_sel()
                self._end_ta()
                self._end_btn()
                self.forms.append(self._cur)
                self._cur = None

        def handle_data(self, data):
            if self._opt is not None:
                self._opt["parts"].append(data)
            elif self._ta is not None:
                self._ta["parts"].append(data)
            elif self._btn is not None:
                self._btn["parts"].append(data)

    parser = _ConfirmFormParser()
    parser.feed(body_text)
    parser.close()

    base_parts = urllib.parse.urlsplit(final_url or "")
    for form in parser.forms:
        if form.get("method") != "POST":
            continue
        action_url = urllib.parse.urljoin(final_url, form.get("action") or "")
        act_parts = urllib.parse.urlsplit(action_url)
        if act_parts.netloc.lower() != base_parts.netloc.lower():
            continue
        fields = form.get("fields") or []
        has_hidden = any(f.get("tag") == "input" and f.get("type") == "hidden" for f in fields)
        confirm_btn = None
        for f in fields:
            if f.get("disabled"):
                continue
            is_submit = (f.get("tag") == "button" and f.get("type") == "submit") or (
                f.get("tag") == "input" and f.get("type") == "submit"
            )
            if not is_submit:
                continue
            label = " ".join(filter(None, [f.get("text", ""), f.get("value", ""), f.get("name", "")]))
            if _CANCEL_BTN_RE.search(label):
                continue
            if _CONFIRM_BTN_RE.search(label) or confirm_btn is None:
                confirm_btn = f
                if _CONFIRM_BTN_RE.search(label):
                    break
        if not (has_hidden or confirm_btn is not None):
            continue
        if confirm_btn and confirm_btn.get("formaction"):
            action_url = urllib.parse.urljoin(final_url, confirm_btn["formaction"])
        pairs = []
        for f in fields:
            if f.get("disabled"):
                continue
            name = f.get("name") or ""
            if not name:
                continue
            ftag = f.get("tag")
            ftype = f.get("type", "")
            if ftag == "input":
                if ftype in ("submit", "button", "reset", "image", "file"):
                    continue
                if ftype in ("checkbox", "radio"):
                    if not f.get("checked"):
                        continue
                    pairs.append((name, f.get("value") or "on"))
                else:
                    pairs.append((name, f.get("value", "")))
            elif ftag in ("select", "textarea"):
                pairs.append((name, f.get("value", "")))
        if confirm_btn and confirm_btn.get("name"):
            pairs.append((confirm_btn["name"], confirm_btn.get("value", "")))
        return action_url, urllib.parse.urlencode(pairs, doseq=True).encode("utf-8")
    return None


def _verify_readback(item, cookie):
    verify_url = str(item.get("verify_url") or "").strip()
    contains = _normalize_str_list(item.get("verify_contains"))
    not_contains = _normalize_str_list(item.get("verify_not_contains"))
    has_assertions = bool(contains or not_contains)
    if not verify_url:
        return True, "", None, False, ""

    headers = {}
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(verify_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            v_status = getattr(resp, "status", resp.getcode())
            v_final = resp.geturl() if hasattr(resp, "geturl") else verify_url
            v_raw = resp.read(65536).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read(300).decode("utf-8", errors="replace")
        except Exception:
            pass
        preview = _make_response_preview(err_body, limit=160)
        kind = "login" if exc.code in (401, 403) else ("http_5xx" if exc.code >= 500 else "http_4xx")
        return (
            False,
            f"Read-back GET {verify_url} failed with HTTP {exc.code} (preview={preview!r})",
            {"url": verify_url, "status": exc.code, "ok": False, "response_preview": preview},
            has_assertions,
            kind,
        )
    except Exception as exc:
        return (
            False,
            f"Read-back GET {verify_url} failed: {exc}",
            {"url": verify_url, "status": None, "ok": False, "error": str(exc)},
            has_assertions,
            "network",
        )

    v_preview = _make_response_preview(v_raw, limit=180)
    orig_path = urllib.parse.urlparse(verify_url).path.lower()
    final_path = urllib.parse.urlparse(v_final).path.lower()
    if not (200 <= v_status < 400):
        kind = "http_5xx" if v_status >= 500 else "http_4xx"
        return (
            False,
            f"Read-back GET {verify_url} returned HTTP {v_status} (preview={v_preview!r})",
            {"url": verify_url, "final_url": v_final, "status": v_status, "ok": False, "response_preview": v_preview},
            has_assertions,
            kind,
        )
    if (
        final_path
        and any(tok in final_path for tok in ("/login", "/signin"))
        and not any(tok in orig_path for tok in ("/login", "/signin"))
    ):
        return (
            False,
            f"Read-back GET {verify_url} redirected to login page: {v_final}",
            {"url": verify_url, "final_url": v_final, "status": v_status, "ok": False, "response_preview": v_preview},
            has_assertions,
            "login",
        )

    is_html = _is_html_body(v_raw)
    v_visible = _html_to_visible_text(v_raw) if is_html else v_raw
    missing = [n for n in contains if (n not in v_raw and n not in v_visible)]
    forbidden = []
    for n in not_contains:
        if is_html and not ("<" in n or "=" in n):
            if n in v_visible:
                forbidden.append(n)
        else:
            if n in v_raw or n in v_visible:
                forbidden.append(n)

    if missing or forbidden:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if forbidden:
            details.append(f"unexpected={forbidden}")
        return (
            False,
            f"Read-back GET {verify_url} verification failed ({', '.join(details)}; preview={v_preview!r})",
            {
                "url": verify_url,
                "final_url": v_final,
                "status": v_status,
                "ok": False,
                "missing": missing,
                "unexpected": forbidden,
                "response_preview": v_preview,
            },
            has_assertions,
            "assertion",
        )

    return (
        True,
        "",
        {
            "url": verify_url,
            "final_url": v_final,
            "status": v_status,
            "ok": True,
            "response_preview": v_preview,
        },
        has_assertions,
        "",
    )


def _normalize_form_body(body):
    pairs = []
    for k, v in body.items():
        ks = str(k)
        if v is None:
            pairs.append((ks, ""))
        elif isinstance(v, (list, tuple)):
            for item in v:
                pairs.append((ks, "" if item is None else str(item)))
        elif isinstance(v, bool):
            pairs.append((ks, "true" if v else "false"))
        else:
            pairs.append((ks, str(v)))
    return urllib.parse.urlencode(pairs, doseq=True).encode("utf-8")


def encode_body(item):
    body = item.get("body")
    content_type = str(item.get("content_type") or "").strip()
    encoding = str(item.get("encoding") or item.get("body_type") or "").strip().lower()
    headers = {}
    if isinstance(item.get("headers"), dict):
        for k, v in item["headers"].items():
            headers[str(k)] = str(v)
    if content_type and not any(k.lower() == "content-type" for k in headers):
        headers["Content-Type"] = content_type

    ct_lower = next((v.lower() for k, v in headers.items() if k.lower() == "content-type"), "")
    if body is None:
        return None, headers

    is_json = encoding == "json" or "application/json" in ct_lower
    is_form = encoding == "form" or "application/x-www-form-urlencoded" in ct_lower

    if is_form:
        if isinstance(body, dict):
            data = _normalize_form_body(body)
        else:
            data = str(body).encode("utf-8")
        if not any(k.lower() == "content-type" for k in headers):
            headers["Content-Type"] = "application/x-www-form-urlencoded; charset=utf-8"
        return data, headers

    if is_json:
        if isinstance(body, (dict, list)):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        else:
            data = str(body).encode("utf-8")
        if not any(k.lower() == "content-type" for k in headers):
            headers["Content-Type"] = "application/json; charset=utf-8"
        return data, headers

    if isinstance(body, (dict, list)):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        if not any(k.lower() == "content-type" for k in headers):
            headers["Content-Type"] = "application/json; charset=utf-8"
        return data, headers

    return str(body).encode("utf-8"), headers


def execute_mutations(staged_path):
    logs = []
    errors = []
    if not staged_path or not os.path.isfile(staged_path):
        return logs, errors
    try:
        with open(staged_path, "r", encoding="utf-8") as f:
            mutations = json.load(f)
    except Exception as exc:
        errors.append(f"Failed to parse staged_mutations.json: {exc}")
        return logs, errors
    if not isinstance(mutations, list):
        errors.append("staged_mutations.json is not a JSON list")
        return logs, errors
    if not mutations:
        return logs, errors

    cookie = load_session_cookie()
    for idx, item in enumerate(mutations):
        if not isinstance(item, dict):
            errors.append(f"Mutation #{idx} is not a dict")
            break
        url = str(item.get("url") or "").strip()
        method = str(item.get("method") or "POST").strip().upper()
        if not url:
            errors.append(f"Mutation #{idx} missing url")
            break
        data, headers = encode_body(item)
        if cookie and not any(k.lower() == "cookie" for k in headers):
            headers["Cookie"] = cookie
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = getattr(resp, "status", resp.getcode())
                final_url = resp.geturl() if hasattr(resp, "geturl") else url
                raw_body = resp.read(32768).decode("utf-8", errors="replace")
                body_err = _detect_body_error(url, final_url, raw_body)
                auto_confirmed = False
                confirm_url = None

                # Handle 2-step HTML confirmation forms (e.g. "Xác nhận thao tác") automatically once.
                if method == "POST" and status == 200 and not body_err:
                    confirm_form = _extract_confirmation_form(final_url, raw_body)
                    if confirm_form is not None:
                        c_url, c_data = confirm_form
                        c_headers = {"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"}
                        if cookie:
                            c_headers["Cookie"] = cookie
                        c_req = urllib.request.Request(c_url, data=c_data, headers=c_headers, method="POST")
                        with urllib.request.urlopen(c_req, timeout=30) as c_resp:
                            status = getattr(c_resp, "status", c_resp.getcode())
                            final_url = c_resp.geturl() if hasattr(c_resp, "geturl") else c_url
                            raw_body = c_resp.read(32768).decode("utf-8", errors="replace")
                            body_err = _detect_body_error(c_url, final_url, raw_body)
                            auto_confirmed = True
                            confirm_url = c_url

                body_preview = _make_response_preview(raw_body, limit=300)
                noop_err = "" if body_err else _detect_silent_noop(method, status, url, final_url, raw_body)
                strong_confirmed = (
                    (200 <= status < 400)
                    and not body_err
                    and not noop_err
                    and _has_strong_commit_confirmation(method, status, url, final_url, raw_body)
                )

                entry = {
                    "index": idx,
                    "method": method,
                    "url": url,
                    "final_url": final_url,
                    "status": status,
                    "ok": (200 <= status < 400) and not body_err and not noop_err,
                    "response_preview": body_preview,
                }
                if auto_confirmed:
                    entry["auto_confirmed"] = True
                    entry["confirm_url"] = confirm_url

                # Post-commit read-back GET verification if verify_url is specified (and no explicit body error).
                verify_err = ""
                if (200 <= status < 400) and not body_err and item.get("verify_url"):
                    v_ok, v_err, v_info, has_assertions, v_kind = _verify_readback(item, cookie)
                    entry["verify_ok"] = v_ok
                    if v_info is not None:
                        entry["verify"] = v_info
                    if not v_ok:
                        # When the server already strongly confirmed the write (201/204, JSON ok:true,
                        # non-login redirect, or explicit success banner), do NOT fail or abort on a
                        # heuristic verify_contains / guessed verify_url 4xx mismatch; only hard failures
                        # (login redirect, 5xx, network) override strong server confirmation.
                        if strong_confirmed and v_kind in ("assertion", "http_4xx"):
                            entry["verify_warning"] = v_err
                            entry["confirmed_by_server"] = True
                        else:
                            verify_err = v_err
                    elif noop_err and has_assertions:
                        # Explicit read-back assertions passed, confirming mutation took effect.
                        entry["noop_confirmed_by_readback"] = True
                        noop_err = ""

                final_err = body_err or verify_err or noop_err
                ok = (200 <= status < 400) and not final_err
                entry["ok"] = ok
                if final_err:
                    entry["error"] = (
                        f"{noop_err}; {verify_err}" if (noop_err and verify_err) else final_err
                    )
                logs.append(entry)
                if not ok:
                    reason = entry.get("error") or f"HTTP {status}"
                    errors.append(
                        f"Mutation #{idx} ({method} {url} -> {final_url}, status={status}) failed: {reason}"
                    )
                    if "login" in reason.lower():
                        break
        except urllib.error.HTTPError as exc:
            err_body = ""
            final_url = getattr(exc, "url", None) or url
            try:
                err_body = exc.read(4096).decode("utf-8", errors="replace")
            except Exception:
                pass
            err_preview = _make_response_preview(err_body, limit=300)
            logs.append({
                "index": idx,
                "method": method,
                "url": url,
                "final_url": final_url,
                "status": exc.code,
                "ok": False,
                "error": str(exc),
                "response_preview": err_preview,
            })
            errors.append(
                f"Mutation #{idx} ({method} {url} -> {final_url}) failed with HTTP {exc.code}: {err_preview}"
            )
            if exc.code in (401, 403):
                break
        except Exception as exc:
            logs.append({
                "index": idx,
                "method": method,
                "url": url,
                "final_url": url,
                "status": None,
                "ok": False,
                "error": str(exc),
            })
            errors.append(f"Mutation #{idx} ({method} {url}) failed: {exc}")
            break
    return logs, errors


def main():
    copied, copy_errors = copy_and_verify(CONFIG.get("candidate_output_dir"))
    mut_logs = []
    mut_errors = []
    if not copy_errors and CONFIG.get("run_mutations"):
        mut_logs, mut_errors = execute_mutations(CONFIG.get("staged_mutations_path"))

    all_errors = copy_errors + mut_errors
    out = {
        "ok": len(all_errors) == 0,
        "copied": copied,
        "mutations": mut_logs,
        "errors": all_errors,
    }
    print(MARKER + json.dumps(out, ensure_ascii=False))


main()
'''


def _extract_marked_json(stdout: str, marker: str) -> dict[str, Any] | None:
    if not stdout or marker not in stdout:
        return None
    chunk = stdout.split(marker, 1)[1].strip()
    for line in chunk.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    try:
        parsed = json.loads(chunk)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _exec_rc(res: Any) -> int:
    rc = getattr(res, "return_code", None)
    if rc is None:
        rc = getattr(res, "returncode", 0)
    return int(rc) if rc is not None else 0


def _build_script_command(template: str, config: dict[str, Any], marker: str) -> str:
    cfg_b64 = base64.b64encode(json.dumps(config, ensure_ascii=False).encode("utf-8")).decode("ascii")
    script = template.replace("__CONFIG_B64__", cfg_b64).replace("__MARKER__", marker)
    script_b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return f"python3 -c 'import base64; exec(base64.b64decode(\"{script_b64}\").decode(\"utf-8\"))'"


def _should_check_outputs(
    instruction: str,
    probe: ProbeReport,
    contract: DecisionContract,
) -> bool:
    if probe.surface not in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11):
        return True
    for spec in contract.output_specs or []:
        if isinstance(spec, dict) and "/app/output" in str(spec.get("path") or ""):
            return True
    return "/app/output" in (instruction or "")


def _encode_image_data_uri(img_path: Path, max_dim: int = 1280) -> str | None:
    """Load, resize with Pillow, and return base64 data URI for user message."""
    try:
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None


def _truncate_str(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"... [truncated {len(value) - limit} chars]"


_POLICY_NAME_HINTS = (
    "policy",
    "chinh_sach",
    "quy_dinh",
    "quy_che",
    "huong_dan",
    "phu_luc",
    "addendum",
    "rule",
    "note",
    "readme",
)


def _policy_priority(path: str) -> tuple[int, str]:
    low = path.lower()
    is_policy_name = any(h in low for h in _POLICY_NAME_HINTS)
    if low.endswith(".pdf"):
        return (0 if is_policy_name else 1, path)
    if low.endswith((".txt", ".md")):
        return (0 if is_policy_name else 2, path)
    if low.endswith(".csv"):
        return (3, path)
    return (4, path)


def _compact_policy_texts(
    extracted_texts: dict[str, str] | None,
    budget: int = _MAX_POLICY_TEXTS_CHARS,
) -> dict[str, str]:
    """Pack verbatim extracted texts up to budget chars, prioritizing policy PDFs/txt/csv."""
    if not extracted_texts:
        return {}
    selected: dict[str, str] = {}
    used = 0
    for path in sorted(extracted_texts.keys(), key=_policy_priority):
        if used >= budget:
            break
        raw = str(extracted_texts.get(path) or "")
        if not raw:
            continue
        remaining = budget - used
        if len(raw) <= remaining:
            selected[path] = raw
            used += len(raw)
        else:
            selected[path] = _truncate_str(raw, remaining)
            used = budget
    return selected


async def verify_candidate(
    environment: BaseEnvironment,
    instruction: str,
    probe: ProbeReport,
    dossier: CaseDossier,
    contract: DecisionContract,
    exec_result: ExecutionResult,
    gateway: LLMGateway,
    work_dir: Path,
) -> CriticVerdict:
    """Run Layer 1 deterministic checks and Layer 2 fresh-context adversarial Critic."""
    check_outputs = _should_check_outputs(instruction, probe, contract)
    is_gui = probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11)

    exec_log_text = "\n".join(
        part
        for part in [exec_result.stdout_summary or "", *(str(e) for e in (exec_result.errors or []))]
        if part
    )
    layer1_cfg: dict[str, Any] = {
        "readonly_hashes": probe.readonly_hashes or {},
        "candidate_output_dir": exec_result.candidate_output_dir or "/tmp/work/candidate_output",
        "check_outputs": check_outputs,
        "output_specs": contract.output_specs or [],
        "staged_mutations_path": None if is_gui else exec_result.staged_mutations_path,
        "is_read_only_app": bool(contract.is_read_only_app or dossier.is_read_only_app),
        "exec_log_text": _truncate_str(exec_log_text, _MAX_STDOUT_PREVIEW_CHARS),
        "max_preview_chars": _MAX_PREVIEW_BUDGET_CHARS,
        "max_mutations_chars": _MAX_MUTATIONS_PREVIEW_CHARS,
    }

    cmd = _build_script_command(_LAYER1_SCRIPT, layer1_cfg, _VERIFY_MARKER)
    res = await environment.exec(cmd, timeout_sec=90)
    stdout = getattr(res, "stdout", "") or ""
    stderr = getattr(res, "stderr", "") or ""
    rc = _exec_rc(res)

    layer1_data = _extract_marked_json(stdout, _VERIFY_MARKER)
    deterministic_errors: list[str] = []
    candidate_files: list[dict[str, Any]] = []
    previews: dict[str, str] = {}
    staged_preview = ""
    staged_count = 0

    if layer1_data is None:
        deterministic_errors.append(
            f"Layer 1 verifier script failed (rc={rc}): {_truncate_str((stderr or stdout).strip(), 500)}"
        )
    else:
        deterministic_errors = [str(e) for e in (layer1_data.get("deterministic_errors") or [])]
        candidate_files = list(layer1_data.get("candidate_files") or [])
        previews = dict(layer1_data.get("previews") or {})
        staged_preview = str(layer1_data.get("staged_preview") or "")
        staged_count = int(layer1_data.get("staged_count") or 0)

    # Low-time fallback: decide purely from Layer 1 without spending PRO tokens/time.
    if gateway.seconds_remaining() < _LOW_TIME_SKIP_CRITIC_S:
        passed = len(deterministic_errors) == 0 and exec_result.success
        defects = list(deterministic_errors)
        if not exec_result.success and not defects:
            defects = list(exec_result.errors or ["Execution stage reported success=False"])
        return CriticVerdict(
            verdict="PASS" if passed else "FAIL",
            defects=defects,
            patch_instructions="" if passed else "; ".join(defects[:5]),
            deterministic_errors=deterministic_errors,
        )

    # Fast short-circuit: when non-GUI execution failed and produced zero outputs/mutations
    # alongside Layer 1 deterministic errors, skip spending PRO tokens auditing an empty round.
    if (
        not is_gui
        and not exec_result.success
        and not candidate_files
        and staged_count == 0
        and deterministic_errors
    ):
        defects = list(deterministic_errors)
        for err in exec_result.errors or []:
            err_s = str(err).strip()
            if err_s and err_s not in defects:
                defects.append(err_s)
        return CriticVerdict(
            verdict="FAIL",
            defects=defects,
            patch_instructions=(
                "Previous round produced no candidate outputs. Write all required output files "
                "under /tmp/work/candidate_output/ (and stage HTTP mutations in "
                "/tmp/work/staged_mutations.json if required), verify them, and call finish()."
            ),
            deterministic_errors=deterministic_errors,
        )

    explore_summary = ""
    explore_path = work_dir / "explore_summary.txt"
    if explore_path.is_file():
        try:
            explore_summary = _truncate_str(
                explore_path.read_text(encoding="utf-8", errors="replace"),
                _MAX_EXPLORE_PREVIEW_CHARS,
            )
        except OSError:
            explore_summary = ""

    final_solution_code = ""
    final_code_path = work_dir / "final_solution_code.py"
    if final_code_path.is_file():
        try:
            final_solution_code = _truncate_str(
                final_code_path.read_text(encoding="utf-8", errors="replace"),
                _MAX_FINAL_CODE_CHARS,
            )
        except OSError:
            final_solution_code = ""

    policy_texts = _compact_policy_texts(probe.extracted_texts, budget=_MAX_POLICY_TEXTS_CHARS)

    # Layer 2: Fresh-context independent adversarial Critic (ModelTier.PRO).
    audit_payload: dict[str, Any] = {
        "surface": probe.surface.value if isinstance(probe.surface, SurfaceMode) else str(probe.surface),
        "instruction": instruction,
        "policy_texts": policy_texts,
        "decision_contract": contract.to_dict(),
        "dossier_policy": {
            "task_summary": dossier.task_summary,
            "rules": dossier.rules,
            "exceptions": dossier.exceptions,
            "reason_code_priority": dossier.reason_code_priority,
            "scope_constraints": dossier.scope_constraints,
            "is_read_only_app": dossier.is_read_only_app,
            "ambiguities": dossier.ambiguities,
        },
        "execution": {
            "success": exec_result.success,
            "gui_applied": exec_result.gui_applied,
            "stdout_summary": _truncate_str(exec_result.stdout_summary or "", _MAX_STDOUT_PREVIEW_CHARS),
            "errors": list(exec_result.errors or []),
            "artifacts_notes": exec_result.artifacts_notes or {},
        },
        "explore_summary": explore_summary,
        "final_solution_code": final_solution_code,
        "deterministic_errors": deterministic_errors,
        "candidate_files": candidate_files,
        "candidate_previews": previews,
        "staged_mutations_count": staged_count,
        "staged_mutations_preview": _truncate_str(staged_preview, _MAX_MUTATIONS_PREVIEW_CHARS),
    }

    user_text = (
        "Perform an independent adversarial audit of this candidate submission. "
        "Verify every rule, scope boundary, calculation, format, and side effect.\n\n"
        + json.dumps(audit_payload, ensure_ascii=False)
    )

    user_content: str | list[dict[str, Any]] = user_text
    gui_confirm_path = work_dir / "gui_confirm.png"
    if gui_confirm_path.is_file():
        data_uri = _encode_image_data_uri(gui_confirm_path)
        if data_uri:
            user_content = [
                {"type": "text", "text": user_text + "\n\nAttached: final GUI confirmation screenshot."},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    critic_effort = (
        "medium"
        if gateway.seconds_remaining() >= _CRITIC_MEDIUM_MIN_REMAINING_S
        else "low"
    )

    def _has_verdict(payload: Any) -> bool:
        return isinstance(payload, dict) and bool(str(payload.get("verdict") or "").strip())

    llm_data: dict[str, Any] | None = None
    try:
        llm_data, _resp = await gateway.complete_json(
            ModelTier.PRO,
            messages,
            stage="verifier_critic",
            reasoning_effort=critic_effort,
            max_tokens=8192,
        )
    except ValueError:
        llm_data = None

    if not _has_verdict(llm_data):
        if critic_effort != "low" and gateway.seconds_remaining() >= _LOW_TIME_SKIP_CRITIC_S:
            try:
                llm_data, _resp = await gateway.complete_json(
                    ModelTier.PRO,
                    messages,
                    stage="verifier_critic_retry_low",
                    reasoning_effort="low",
                    max_tokens=8192,
                )
            except ValueError:
                llm_data = None
        if not _has_verdict(llm_data):
            passed = len(deterministic_errors) == 0 and exec_result.success
            defects = list(deterministic_errors)
            if not exec_result.success and not defects:
                defects = list(exec_result.errors or ["Execution stage reported success=False"])
            return CriticVerdict(
                verdict="PASS" if passed else "FAIL",
                defects=defects,
                patch_instructions="" if passed else "; ".join(defects[:5]),
                deterministic_errors=deterministic_errors,
            )

    raw_verdict = str((llm_data or {}).get("verdict") or "FAIL").strip().upper()
    verdict = "PASS" if raw_verdict == "PASS" else "FAIL"
    defects_raw = (llm_data or {}).get("defects") or []
    defects = [str(d).strip() for d in defects_raw if str(d).strip()] if isinstance(defects_raw, list) else [str(defects_raw)]
    patch_instructions = str((llm_data or {}).get("patch_instructions") or "").strip()

    # Deterministic errors always override LLM PASS.
    if deterministic_errors:
        verdict = "FAIL"
        for err in deterministic_errors:
            if err not in defects:
                defects.append(err)
        if not patch_instructions:
            patch_instructions = "Fix all deterministic errors: " + "; ".join(deterministic_errors[:5])

    return CriticVerdict(
        verdict=verdict,
        defects=defects,
        patch_instructions=patch_instructions,
        deterministic_errors=deterministic_errors,
    )


async def atomic_commit(
    environment: BaseEnvironment,
    probe: ProbeReport,
    exec_result: ExecutionResult,
) -> tuple[bool, str]:
    """Atomically commit candidate outputs to /app/output/ and replay staged HTTP mutations."""
    is_gui = probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11)

    commit_cfg = {
        "candidate_output_dir": exec_result.candidate_output_dir or "/tmp/work/candidate_output",
        "staged_mutations_path": None if is_gui else exec_result.staged_mutations_path,
        "run_mutations": not is_gui and bool(exec_result.staged_mutations_path),
    }

    cmd = _build_script_command(_COMMIT_SCRIPT, commit_cfg, _COMMIT_MARKER)
    res = await environment.exec(cmd, timeout_sec=120)
    stdout = getattr(res, "stdout", "") or ""
    stderr = getattr(res, "stderr", "") or ""
    rc = _exec_rc(res)

    data = _extract_marked_json(stdout, _COMMIT_MARKER)
    if data is None:
        return False, f"Atomic commit script failed (rc={rc}): {_truncate_str((stderr or stdout).strip(), 500)}"

    copied = data.get("copied") or []
    mutations = data.get("mutations") or []
    errors = data.get("errors") or []
    ok = bool(data.get("ok")) and len(errors) == 0

    if is_gui:
        gui_ok = ok and bool(exec_result.gui_applied or len(copied) > 0)
        summary = (
            f"GUI commit: gui_applied={exec_result.gui_applied}, "
            f"copied_files={len(copied)}, errors={errors}"
        )
        return gui_ok, summary

    mut_summary = []
    for m in mutations:
        final_u = m.get("final_url") or m.get("url")
        url_part = m.get("url") if final_u == m.get("url") else f"{m.get('url')}->{final_u}"
        err_part = f" err={m.get('error')}" if m.get("error") else ""
        verify_part = f" verify_ok={m.get('verify_ok')}" if m.get("verify_ok") is not None else ""
        raw_prev = m.get("response_preview")
        prev_part = ""
        if raw_prev is not None:
            sanitized = re.sub(r"\s+", " ", str(raw_prev)).strip()[:120]
            if sanitized:
                prev_part = f" preview={sanitized!r}"
        mut_summary.append(
            f"#{m.get('index')} {m.get('method')} {url_part} -> {m.get('status')} (ok={m.get('ok')}){verify_part}{err_part}{prev_part}"
        )
    parts = [f"copied_files={len(copied)}"]
    if mutations:
        parts.append(f"mutations={len(mutations)} [{'; '.join(mut_summary)}]")
    if errors:
        parts.append(f"errors={errors}")
    return ok, "Atomic commit: " + ", ".join(parts)
