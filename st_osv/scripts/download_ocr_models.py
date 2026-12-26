#!/usr/bin/env python3
"""Download and SHA-256-verify the offline CPU OCR ONNX models for st_osv.

Usage:
    python st_osv/scripts/download_ocr_models.py [--dest st_osv/ocr_models]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

MODEL_SPECS: list[tuple[str, str, str, str]] = [
    # (local_filename, hf_repo_id, hf_filename, expected_sha256)
    (
        "ppocrv5_mobile_det.onnx",
        "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
        "inference.onnx",
        "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
    ),
    (
        "encoder_w8.onnx",
        "dzngo/vietocr-models",
        "vietocr/encoder_w8.onnx",
        "30f214dfc30b7b6b57a8b3e35dc42e0ad10457306be4f6b6a062184889d135bd",
    ),
    (
        "decoder_init_w8.onnx",
        "dzngo/vietocr-models",
        "vietocr/decoder_init_w8.onnx",
        "589b29b5abedc38eb407bc6940f23c9b199191db06c7ec8278b37933bbf393b2",
    ),
    (
        "decoder_step_w8.onnx",
        "dzngo/vietocr-models",
        "vietocr/decoder_step_w8.onnx",
        "b2f1aac545026b030fd0326205e6415db9a8b64a3c4b57363c2f0f19c28c7a4b",
    ),
    (
        "vocab.txt",
        "dzngo/vietocr-models",
        "vietocr/vocab.txt",
        "48795e0b373d0e0eeb1acbfc6b0cb067b179375250ab5a78066e436256693d7c",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_models(dest: Path) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    dest.mkdir(parents=True, exist_ok=True)
    for local_name, repo_id, hf_name, expected_sha in MODEL_SPECS:
        target = dest / local_name
        if target.exists() and sha256_file(target) == expected_sha:
            print(f"[OK] {local_name} already verified")
            continue
        cached = Path(hf_hub_download(repo_id=repo_id, filename=hf_name))
        shutil.copy2(cached, target)
        target.chmod(0o644)
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            target.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {local_name}: expected {expected_sha}, got {actual_sha}"
            )
        size_mb = target.stat().st_size / (1024 * 1024)
        print(f"[DL] {local_name} ({size_mb:.2f} MB) verified")


def main() -> int:
    default_dest = Path(__file__).resolve().parent.parent / "ocr_models"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=default_dest)
    args = parser.parse_args()
    download_models(args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
