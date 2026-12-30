#!/usr/bin/env python3
"""Validate repo compliance and package code.zip for VNPT AI Hackathon 2026 Track 2 Round 2.

Checks against SUBMISSION GUIDELINE (Vòng 2 Private Test, v1.0 - 12/2026):
  - submission.json at ZIP root with valid {"agent_import_path": "module:Class"}
  - harness/ package at ZIP root matching /harness/harness inside Docker image byte-for-byte
  - Dockerfile, .dockerignore, requirements.txt (harbor==0.27.0), README.md
  - bao_cao_ky_thuat.pdf (<= 5 pages) at ZIP root
  - Zero secrets (.env*, API keys, Bearer tokens), zero __pycache__/*.pyc, size <= 1 GB
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

MAX_CODE_ZIP_BYTES = 1_073_741_824  # 1 GB
MAX_REPORT_PAGES = 5

CORE_OCR_MODEL_FILES: tuple[str, ...] = (
    "ppocrv5_mobile_det.onnx",
    "encoder_w8.onnx",
    "decoder_init_w8.onnx",
    "decoder_step_w8.onnx",
    "vocab.txt",
    "htr_convtext_vnondb_int8.onnx",
    "htr_convtext_vocab.txt",
)

_SKIP_DIR_NAMES: frozenset[str] = frozenset({"__pycache__", ".pytest_cache"})
_SKIP_FILE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo"})
_SKIP_FILE_NAMES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db"})

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("VNPTAI_API_KEY assignment", re.compile(r"VNPTAI_API_KEY\s*=\s*(?!<|your_|dummy|test|xxx|\$\{)[^\s'\"#]{10,}")),
    ("Bearer token", re.compile(r"Bearer\s+(?!<|token|your_|dummy|test|xxx|\$\{)[A-Za-z0-9._\-]{20,}")),
    ("sk- API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _matches_dockerignore(rel_path: str, rules: list[str]) -> bool:
    import fnmatch

    norm = rel_path.strip("/")
    ignored = False
    for raw in rules:
        negated = raw.startswith("!")
        pat = raw[1:] if negated else raw
        pat = pat.strip("/")
        matched = fnmatch.fnmatch(norm, pat) or fnmatch.fnmatch(norm, f"{pat}/*")
        if not matched and pat.startswith("**/"):
            suffix = pat[3:]
            matched = fnmatch.fnmatch(norm, suffix) or fnmatch.fnmatch(
                norm.rsplit("/", 1)[-1], suffix
            )
        if matched:
            ignored = not negated
    return ignored


def _iter_package_files(pkg_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(pkg_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(pkg_dir).parts
        if any(part in _SKIP_DIR_NAMES for part in rel_parts):
            continue
        if path.name in _SKIP_FILE_NAMES or path.suffix.lower() in _SKIP_FILE_SUFFIXES:
            continue
        files.append(path)
    return files


def _scan_secrets(path: Path, display_name: str) -> list[str]:
    errors: list[str] = []
    name_l = path.name.lower()
    if name_l == ".env" or (name_l.startswith(".env.") and name_l != ".env.example"):
        errors.append(f"Forbidden secret file in submission: {display_name}")
        return errors
    if path.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".onnx", ".pth", ".zip", ".gz"}:
        return errors
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        errors.append(f"Cannot read {display_name} for secret scan: {exc}")
        return errors
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            errors.append(f"Potential secret ({label}) detected in {display_name}")
    return errors


def _validate_pdf(pdf_path: Path) -> list[str]:
    errors: list[str] = []
    try:
        with pdf_path.open("rb") as f:
            header = f.read(5)
        if header != b"%PDF-":
            return [f"{pdf_path.name} does not start with %PDF- magic header"]
    except OSError as exc:
        return [f"Cannot read {pdf_path}: {exc}"]

    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]

        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            page_count = len(doc)
        finally:
            doc.close()
    except Exception as exc:
        return [f"Failed to inspect PDF page count for {pdf_path.name}: {exc}"]

    if page_count < 1 or page_count > MAX_REPORT_PAGES:
        errors.append(
            f"{pdf_path.name} has {page_count} page(s); BTC limit is 1..{MAX_REPORT_PAGES} pages"
        )
    return errors


def _load_submission_import_path(repo_root: Path) -> tuple[str | None, str | None, list[str]]:
    sub_path = repo_root / "submission.json"
    if not sub_path.is_file():
        return None, None, ["Missing submission.json at repo root"]
    try:
        data = json.loads(sub_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, None, [f"Invalid JSON in submission.json: {exc}"]
    if not isinstance(data, dict):
        return None, None, ["submission.json must be a JSON object"]
    if list(data.keys()) != ["agent_import_path"]:
        return None, None, [
            f"submission.json must contain only 'agent_import_path', got keys {list(data.keys())}"
        ]
    import_path = data.get("agent_import_path")
    if not isinstance(import_path, str) or ":" not in import_path:
        return None, None, [f"Invalid agent_import_path {import_path!r}; expected 'module:Class'"]
    mod_name, cls_name = import_path.split(":", 1)
    if not mod_name or not cls_name or ":" in cls_name:
        return None, None, [f"Invalid agent_import_path {import_path!r}; expected 'module:Class'"]
    top_pkg = mod_name.split(".", 1)[0]
    return import_path, top_pkg, []


def validate_repo_compliance(
    repo_root: Path,
    *,
    pdf_path: Path | None = None,
    require_pdf: bool = True,
) -> list[str]:
    """Return a list of Round 2 compliance error strings (empty list means PASS)."""
    repo_root = Path(repo_root).resolve()
    errors: list[str] = []

    # 1. submission.json
    import_path, top_pkg, sub_errors = _load_submission_import_path(repo_root)
    errors.extend(sub_errors)

    # 2. Package source directory + Harbor BaseAgent import check
    if top_pkg is not None:
        src_root = repo_root / "harness" / "src"
        pkg_dir = src_root / top_pkg
        if not pkg_dir.is_dir():
            errors.append(f"Missing package directory: {pkg_dir}")
        elif not (pkg_dir / "__init__.py").is_file():
            errors.append(f"Missing __init__.py in {pkg_dir}")
        else:
            pkg_files = _iter_package_files(pkg_dir)
            if not pkg_files:
                errors.append(f"No source files found under {pkg_dir}")
            for pf in pkg_files:
                rel = pf.relative_to(src_root).as_posix()
                if pf.suffix.lower() in {".onnx", ".pth", ".so", ".dll", ".exe", ".zip", ".gz"}:
                    errors.append(f"Unexpected binary file inside harness package: {rel}")
                errors.extend(_scan_secrets(pf, rel))

            if import_path is not None:
                added = False
                src_str = str(src_root)
                if src_str not in sys.path:
                    sys.path.insert(0, src_str)
                    added = True
                try:
                    from harbor.agents.base import BaseAgent

                    mod_name, cls_name = import_path.split(":", 1)
                    cls = getattr(importlib.import_module(mod_name), cls_name)
                    if not isinstance(cls, type) or not issubclass(cls, BaseAgent):
                        errors.append(f"{import_path} is not a subclass of harbor.agents.base.BaseAgent")
                    else:
                        if getattr(cls, "MODEL_CONNECTION", None) is None:
                            errors.append(f"{import_path} missing MODEL_CONNECTION")
                        caps = getattr(cls, "capabilities", None)
                        if not getattr(caps, "base_url", False):
                            errors.append(f"{import_path} missing capabilities=AgentCapabilities(base_url=True)")
                except Exception as exc:
                    errors.append(f"Failed to import {import_path} from {src_root}: {type(exc).__name__}: {exc}")
                finally:
                    if added and src_str in sys.path:
                        sys.path.remove(src_str)

    # 3. requirements.txt
    req_path = repo_root / "requirements.txt"
    if not req_path.is_file():
        errors.append("Missing requirements.txt at repo root")
    else:
        req_lines = [
            ln.strip()
            for ln in req_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if "harbor==0.27.0" not in req_lines:
            errors.append("requirements.txt must contain exact line 'harbor==0.27.0'")
        errors.extend(_scan_secrets(req_path, "requirements.txt"))

    # 4. README.md
    readme_path = repo_root / "README.md"
    if not readme_path.is_file():
        errors.append("Missing README.md at repo root")
    elif not readme_path.read_text(encoding="utf-8").strip():
        errors.append("README.md is empty")
    else:
        errors.extend(_scan_secrets(readme_path, "README.md"))

    # 5. Dockerfile
    df_path = repo_root / "Dockerfile"
    if not df_path.is_file():
        errors.append("Missing Dockerfile at repo root")
    else:
        df_text = df_path.read_text(encoding="utf-8")
        errors.extend(_scan_secrets(df_path, "Dockerfile"))
        df_lines = [
            ln.strip()
            for ln in df_text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        required_tokens = [
            "FROM --platform=linux/amd64 python:3.12",
            "WORKDIR /harness",
            "COPY requirements.txt",
            "chmod -R a+rX /harness",
            "VNPT_RATE_LIMIT_MODE=shared",
            "OMP_NUM_THREADS=1",
            "OPENBLAS_NUM_THREADS=1",
            "OPENCV_FOR_THREADS_NUM=1",
            "PYTHONDONTWRITEBYTECODE=1",
            "LITELLM_LOCAL_MODEL_COST_MAP=True",
        ]
        if top_pkg is not None:
            required_tokens.append(f"COPY harness/src/{top_pkg} /harness/{top_pkg}")
        for tok in required_tokens:
            if tok not in df_text:
                errors.append(f"Dockerfile missing required directive/env: {tok!r}")

        for ln in df_lines:
            upper = ln.upper()
            if upper.startswith("VOLUME ") or upper.startswith("VOLUME["):
                errors.append(f"Dockerfile must not use VOLUME: {ln}")
            if upper.startswith("ENTRYPOINT ") or upper.startswith("ENTRYPOINT["):
                errors.append(f"Dockerfile must not use ENTRYPOINT: {ln}")
            if upper.startswith("CMD ") or upper.startswith("CMD["):
                errors.append(f"Dockerfile must not use CMD: {ln}")
            if upper.startswith("COPY ") and ("kit" in ln.lower() or ".env" in ln.lower()):
                errors.append(f"Dockerfile must never COPY kit/ or .env*: {ln}")

    # 6. .dockerignore
    di_path = repo_root / ".dockerignore"
    if not di_path.is_file():
        errors.append("Missing .dockerignore at repo root")
    else:
        rules = [
            ln.strip()
            for ln in di_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        must_ignore = (
            ".env",
            ".env.team",
            "kit/track2.json",
            "harness/__pycache__/a.pyc",
            "harness/ocr_models/hands-vnondb.pth",
            "harness/ocr_models/htr_convtext_vnondb.onnx",
            "harness/ocr_models/pp_lcnet_x1_0_doc_ori.onnx",
            "harness/ocr_models/pp_lcnet_x0_25_textline_ori.onnx",
            "harness/ocr_models/pp_doclayout_s.onnx",
            "harness/ocr_models/slanet_plus.onnx",
            "harness/ocr_models/latin_ppocrv5_mobile_rec.onnx",
        )
        for sample in must_ignore:
            if not _matches_dockerignore(sample, rules):
                errors.append(f".dockerignore must exclude {sample}")
        for fname in CORE_OCR_MODEL_FILES:
            rel = f"harness/ocr_models/{fname}"
            if _matches_dockerignore(rel, rules):
                errors.append(f".dockerignore must NOT exclude core OCR model {rel}")

    # 7. bao_cao_ky_thuat.pdf
    resolved_pdf = Path(pdf_path) if pdf_path is not None else (repo_root / "bao_cao_ky_thuat.pdf")
    if resolved_pdf.is_file():
        errors.extend(_validate_pdf(resolved_pdf))
    elif require_pdf:
        errors.append(f"Missing technical report PDF: {resolved_pdf}")

    # 8. Check submission.json secret scan
    sub_path = repo_root / "submission.json"
    if sub_path.is_file():
        errors.extend(_scan_secrets(sub_path, "submission.json"))

    return errors


def pack_code_zip(
    repo_root: Path,
    output_zip: Path,
    *,
    pdf_path: Path | None = None,
    allow_missing_pdf: bool = False,
) -> dict[str, Any]:
    """Validate repo compliance and build deterministic code.zip matching Docker /harness/<pkg>."""
    repo_root = Path(repo_root).resolve()
    output_zip = Path(output_zip).resolve()
    resolved_pdf = Path(pdf_path).resolve() if pdf_path is not None else (repo_root / "bao_cao_ky_thuat.pdf")

    errors = validate_repo_compliance(
        repo_root,
        pdf_path=resolved_pdf,
        require_pdf=not allow_missing_pdf,
    )
    if errors:
        raise ValueError("Compliance check failed:\n- " + "\n- ".join(errors))

    import_path, top_pkg, _ = _load_submission_import_path(repo_root)
    assert import_path is not None and top_pkg is not None

    src_root = repo_root / "harness" / "src"
    pkg_dir = src_root / top_pkg
    pkg_files = _iter_package_files(pkg_dir)

    entries: list[tuple[Path, str]] = [
        (repo_root / "submission.json", "submission.json"),
        (repo_root / "Dockerfile", "Dockerfile"),
        (repo_root / ".dockerignore", ".dockerignore"),
        (repo_root / "requirements.txt", "requirements.txt"),
        (repo_root / "README.md", "README.md"),
    ]
    if resolved_pdf.is_file():
        entries.append((resolved_pdf, "bao_cao_ky_thuat.pdf"))
    for pf in pkg_files:
        arcname = pf.relative_to(src_root).as_posix()
        entries.append((pf, arcname))

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in sorted(entries, key=lambda pair: pair[1]):
            zf.write(file_path, arcname=arcname)

    size_bytes = output_zip.stat().st_size
    if size_bytes > MAX_CODE_ZIP_BYTES:
        output_zip.unlink(missing_ok=True)
        raise ValueError(
            f"{output_zip.name} exceeds 1 GB limit ({size_bytes} > {MAX_CODE_ZIP_BYTES} bytes)"
        )

    sha256 = _sha256_file(output_zip)
    return {
        "output": str(output_zip),
        "agent_import_path": import_path,
        "package_name": top_pkg,
        "package_files": [pf.relative_to(src_root).as_posix() for pf in pkg_files],
        "entries": sorted(arcname for _, arcname in entries),
        "pdf_included": resolved_pdf.is_file(),
        "size_bytes": size_bytes,
        "sha256": sha256,
    }


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument("--output", type=Path, default=default_root / "code.zip")
    parser.add_argument("--pdf", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--allow-missing-pdf", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    pdf_path = args.pdf.resolve() if args.pdf is not None else (repo_root / "bao_cao_ky_thuat.pdf")

    if args.verify_only:
        errors = validate_repo_compliance(
            repo_root,
            pdf_path=pdf_path,
            require_pdf=not args.allow_missing_pdf,
        )
        if errors:
            print("FAIL: Round 2 compliance check found issue(s):")
            for err in errors:
                print(f"  - {err}")
            return 1
        _, top_pkg, _ = _load_submission_import_path(repo_root)
        pkg_dir = repo_root / "harness" / "src" / (top_pkg or "harness")
        pkg_files = [
            p.relative_to(repo_root / "harness" / "src").as_posix()
            for p in _iter_package_files(pkg_dir)
        ]
        print("OK: Repository passes static Round 2 compliance checks.")
        if not pdf_path.is_file() and args.allow_missing_pdf:
            print(f"WARNING: Technical report PDF missing ({pdf_path}); export <= 5 pages before final pack.")
        ocr_dir = repo_root / "harness" / "ocr_models"
        present_ocr = [fn for fn in CORE_OCR_MODEL_FILES if (ocr_dir / fn).is_file()]
        missing_ocr = [fn for fn in CORE_OCR_MODEL_FILES if not (ocr_dir / fn).is_file()]
        print(f"Core OCR weights ({len(present_ocr)}/{len(CORE_OCR_MODEL_FILES)} present in harness/ocr_models/):")
        if missing_ocr:
            for fn in missing_ocr:
                print(f"  - MISSING: {fn}")
        print(f"Package files ({len(pkg_files)}):")
        for rel in pkg_files:
            print(f"  - {rel}")
        return 0

    try:
        summary = pack_code_zip(
            repo_root,
            args.output,
            pdf_path=pdf_path,
            allow_missing_pdf=args.allow_missing_pdf,
        )
    except ValueError as exc:
        print(f"FAIL: {exc}")
        return 1

    if not summary["pdf_included"]:
        print(f"WARNING: Packed without bao_cao_ky_thuat.pdf (dry-run mode).")
    print(f"OK: Wrote {summary['output']} ({summary['size_bytes']} bytes)")
    print(f"SHA-256: {summary['sha256']}")
    print(f"Entries ({len(summary['entries'])}):")
    for name in summary["entries"]:
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
