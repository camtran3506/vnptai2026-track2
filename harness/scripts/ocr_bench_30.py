#!/usr/bin/env python3
"""30-sample OCR benchmark (6 samples x 5 archetypes A-E) from kit/tasks/public/.

Strictly read-only on kit/tasks/public/. Supports:
  --mode local : run offline CPU OCR (vietocr_w8_fix, 0 API tokens) on all 30 samples
  --mode live  : run ocr_verify (v-swift, v-flash) via gateway with RateLimiter pacing
                 (reads VNPTAI_API_KEY / VNPTAI_BASE_URL / VNPTAI_MODELS from env or --env-file;
                  never prints or logs API keys)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_HARNESS_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(REPO_HARNESS_SRC))

from harness.ocr import get_ocr_engine, ocr_image_async, ocr_pdf_async, render_pdf_pages_local

DEFAULT_PUBLIC_DIR = Path(__file__).resolve().parents[3] / "kit" / "tasks" / "public"
SAMPLES_PER_ARCHETYPE = 6

# Deterministic archetype selection rules matching the team's OCR Benchmark A-E table.
ARCHETYPE_SPECS: dict[str, dict[str, Any]] = {
    "A_clean_pdf": {
        "kind": "pdf",
        "patterns": [
            "d3.don-thu-muc-chung.*/environment/**/van_ban_*.pdf",
            "d3.don-thu-muc-chung.*/environment/**/tep_tong_hop_*.pdf",
            "d3.don-thu-muc-chung.*/environment/**/ho_so_goc_*.pdf",
        ],
    },
    "B_dense_circular": {
        "kind": "pdf",
        "patterns": [
            "d3.khoi-phuc-sao-luu.*/environment/**/quy_che_sao_luu.pdf",
            "d3.phan-tich-nhat-ky.*/environment/**/quy_che_nhat_ky.pdf",
            "d3.phan-tich-nhat-ky.*/environment/**/phu_luc_van_hanh.pdf",
            "d3.sua-cau-hinh.*/environment/**/chinh_sach_thay_doi.pdf",
            "d5.doi-chieu-ba-ben.*/environment/**/quy_che_doi_chieu.pdf",
            "d5.don-hang-b2b.*/environment/**/quy_che_ban_hang.pdf",
            "d5.tra-cuu-bao-hanh.*/environment/**/chinh_sach_bao_hanh_bo_sung.pdf",
        ],
    },
    "C_tilted_receipt": {
        "kind": "img",
        "patterns": [
            "d4.tim-hoa-don.*/environment/**/hoa_don/HD_*.png",
            "d4.tong-theo-cua-hang.*/environment/**/hoa_don/HD_*.png",
        ],
    },
    "D_form_table_script": {
        "kind": "img",
        "patterns": [
            "d1.nhap-kho-theo-giao-hang.*/environment/**/phieu_giao_*.png",
            "d1.dieu-chinh-ton-kho.*/environment/**/trang_01.png",
            "d1.duyet-phieu-chi-gui.*/environment/**/IMG_000*.png",
            "d3.khoi-phuc-sao-luu.*/environment/**/phieu_kiem_ke_kho_*.png",
        ],
    },
    "E_handwriting": {
        "kind": "img",
        "patterns": [
            "d4.hoa-don-viet-tay.*/environment/**/phieu_thu/IMG_*.png",
        ],
    },
}


def select_samples(public_dir: Path, per_archetype: int = SAMPLES_PER_ARCHETYPE) -> list[dict[str, Any]]:
    """Select diverse deterministic samples across distinct task directories for A-E."""
    selected: list[dict[str, Any]] = []
    for arch, spec in ARCHETYPE_SPECS.items():
        candidates: list[Path] = []
        seen_paths: set[Path] = set()
        for pat in spec["patterns"]:
            for p in sorted(public_dir.glob(pat)):
                if p.is_file() and p not in seen_paths:
                    seen_paths.add(p)
                    candidates.append(p)

        chosen: list[Path] = []
        seen_tasks: set[str] = set()
        seen_names: set[str] = set()
        # First pass: maximize task and filename diversity.
        for p in candidates:
            rel = p.relative_to(public_dir)
            task_name = rel.parts[0]
            if task_name in seen_tasks or p.name in seen_names:
                continue
            chosen.append(p)
            seen_tasks.add(task_name)
            seen_names.add(p.name)
            if len(chosen) >= per_archetype:
                break
        # Second pass: fill remaining slots from distinct files if needed.
        if len(chosen) < per_archetype:
            for p in candidates:
                if p not in chosen:
                    chosen.append(p)
                    if len(chosen) >= per_archetype:
                        break

        for p in chosen:
            selected.append(
                {
                    "archetype": arch,
                    "kind": spec["kind"],
                    "rel_path": str(p.relative_to(public_dir)),
                    "abs_path": str(p),
                    "page": 1,
                }
            )
    return selected


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


async def run_local_bench(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    engine = get_ocr_engine()
    if engine is None:
        raise RuntimeError("Offline CPU OCR engine unavailable (check dependencies and harness/ocr_models/*.onnx).")

    rows: list[dict[str, Any]] = []
    for idx, s in enumerate(samples, start=1):
        path = Path(s["abs_path"])
        t0 = time.perf_counter()
        flags: list[str] = []
        text = ""
        if s["kind"] == "pdf":
            res = await ocr_pdf_async(path, source_label=s["rel_path"], dpi=150, pages=[s["page"]])
            if res and res[1]:
                ores = res[1][0][1]
                text = (ores.full_text or "").strip()
                if ores.is_handwritten_hint:
                    flags.append("HANDWRITTEN")
                if ores.has_red_stamp_hint:
                    flags.append("RED_STAMP")
        else:
            ores = await ocr_image_async(path, source_label=s["rel_path"])
            if ores is not None:
                text = (ores.full_text or "").strip()
                if ores.is_handwritten_hint:
                    flags.append("HANDWRITTEN")
                if ores.has_red_stamp_hint:
                    flags.append("RED_STAMP")
        elapsed = round(time.perf_counter() - t0, 2)
        rows.append(
            {
                "idx": idx,
                "archetype": s["archetype"],
                "rel_path": s["rel_path"],
                "page": s["page"],
                "local_ocr_sec": elapsed,
                "local_ocr_chars": len(text),
                "flags": flags,
                "local_ocr_preview": text[:400],
                "ground_truth": "",
            }
        )
        print(f"[{idx:02d}/{len(samples)}] {s['archetype']:20s} {elapsed:5.2f}s chars={len(text):4d} flags={flags} | {s['rel_path']}")
    return rows


async def run_live_bench(
    samples: list[dict[str, Any]],
    *,
    models: list[str],
    question: str,
    env_file: Path | None,
) -> list[dict[str, Any]]:
    from openai import AsyncOpenAI

    from harness.models import resolve_model_map
    from harness.ocr_verifier import OCRVerifier
    from harness.ratelimit import SAFE_MAX_RPM, SAFE_MAX_TPM, SAFE_MIN_INTERVAL_SEC, SAFE_WINDOW_SEC, RateLimiter

    if env_file is not None:
        _load_env_file(env_file)
    api_key = os.environ.get("VNPTAI_API_KEY", "").strip()
    base_url = os.environ.get("VNPTAI_BASE_URL", "").strip()
    env_models = os.environ.get("VNPTAI_MODELS", "").strip()
    if not api_key or not base_url or not env_models:
        raise RuntimeError("Missing VNPTAI_API_KEY, VNPTAI_BASE_URL, or VNPTAI_MODELS.")

    model_map = resolve_model_map(env_models, fallback_model_id=env_models.split(",")[0])
    limiter = RateLimiter(
        max_rpm=SAFE_MAX_RPM,
        max_tpm=SAFE_MAX_TPM,
        window_sec=SAFE_WINDOW_SEC,
        min_interval_sec=max(SAFE_MIN_INTERVAL_SEC, 3.5),
    )
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=45.0, max_retries=0)
    results: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="vnpt_ocr_bench_") as td:
            tmp_dir = Path(td)
            for idx, s in enumerate(samples, start=1):
                src = Path(s["abs_path"])
                img_path = src
                if s["kind"] == "pdf":
                    rendered = render_pdf_pages_local(src, tmp_dir / f"pdf_{idx}", dpi=150, pages=[s["page"]])
                    if not rendered:
                        continue
                    img_path = rendered[0][1]

                entry: dict[str, Any] = {
                    "idx": idx,
                    "archetype": s["archetype"],
                    "rel_path": s["rel_path"],
                    "page": s["page"],
                    "models": {},
                }
                for m in models:
                    # Wait for the limiter window before invoking OCRVerifier's non-blocking try_acquire().
                    if len(results) > 0 or entry["models"]:
                        await asyncio.sleep(4.0)
                    verifier = OCRVerifier(
                        client=client,
                        model_map=model_map,
                        rate_limiter=limiter,
                        trajectory=None,
                        started_at=time.monotonic(),
                        time_budget_sec=600.0,
                        preferred_model=m,
                        max_calls=1,
                        min_remaining_sec=0.0,
                    )
                    t0 = time.perf_counter()
                    out = await verifier.verify(
                        local_image_path=img_path,
                        display_path=s["rel_path"],
                        page=s["page"],
                        question=question,
                    )
                    dt = round(time.perf_counter() - t0, 2)
                    entry["models"][m] = {
                        "status": out.get("status"),
                        "latency_sec": dt,
                        "vlm": out.get("vlm"),
                        "error": out.get("error"),
                    }
                    print(f"[{idx:02d}/{len(samples)}] {s['archetype']} {m}: {out.get('status')} ({dt}s)")
                results.append(entry)
    finally:
        await client.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="30-sample OCR benchmark (6 x 5 archetypes A-E).")
    parser.add_argument("--public-dir", type=Path, default=DEFAULT_PUBLIC_DIR)
    parser.add_argument("--per-archetype", type=int, default=SAMPLES_PER_ARCHETYPE)
    parser.add_argument("--mode", choices=("list", "local", "live"), default="local")
    parser.add_argument("--output", type=Path, default=Path("/tmp/ocr_bench_30.json"))
    parser.add_argument("--models", default="v-swift,v-flash")
    parser.add_argument("--question", default="Transcribe all key fields, names, codes, dates, quantities, and totals verbatim.")
    parser.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args()

    samples = select_samples(args.public_dir, per_archetype=args.per_archetype)
    print(f"Selected {len(samples)} samples across {len(ARCHETYPE_SPECS)} archetypes.")
    if args.mode == "list":
        for i, s in enumerate(samples, start=1):
            print(f"{i:02d}. [{s['archetype']}] {s['rel_path']}")
        return 0

    if args.mode == "local":
        rows = asyncio.run(run_local_bench(samples))
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        rows = asyncio.run(run_live_bench(samples, models=models, question=args.question, env_file=args.env_file))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
