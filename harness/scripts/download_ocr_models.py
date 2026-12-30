#!/usr/bin/env python3
"""Download and prepare Pipeline 1 (Hybrid OCR — Option 1) models for harness.

Required core models:
  - PaddlePaddle/PP-OCRv5_mobile_det_onnx        -> ppocrv5_mobile_det.onnx
  - dzngo/vietocr-models (INT8 KV-cached)        -> encoder_w8.onnx
                                                    decoder_init_w8.onnx
                                                    decoder_step_w8.onnx
                                                    vocab.txt (233 chars, full Vietnamese diacritics)
  - DAIR-Group/HTR-ConvText (hands-vnondb.pth)   -> hands-vnondb.pth
                                                    htr_convtext_vocab.txt

Optional fallback printed recognizer (--include-latin):
  - PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx  -> latin_ppocrv5_mobile_rec.onnx
                                                    latin_ppocrv5_inference.yml
                                                    latin_ppocrv5_dict.txt
  (Note: latin_PP-OCRv5 lacks Vietnamese U+1EA0-U+1EFF stacked diacritics.)

Optional structural/orientation models (--include-optional):
  - PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx      -> pp_lcnet_x1_0_doc_ori.onnx
  - PaddlePaddle/PP-LCNet_x0_25_textline_ori_onnx-> pp_lcnet_x0_25_textline_ori.onnx
  - stefanj0/PP-DocLayout-S-ONNX                 -> pp_doclayout_s.onnx + pp_doclayout_s_labels.txt
  - PaddlePaddle/SLANet_plus_onnx                -> slanet_plus.onnx + slanet_plus_dict.txt

Optional TCM-stripped ONNX export for lightweight 2 vCPU / 4 GB Docker containers:
  --export-htr-onnx [--quantize-int8] [--remove-pth-after-export]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

# Allow running script directly from repo root or harness/.
_HARNESS_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_HARNESS_SRC) not in sys.path:
    sys.path.insert(0, str(_HARNESS_SRC))

from harness.htr_convtext import VNOND_ALPHABET, export_htr_convtext_to_onnx  # noqa: E402

CORE_SPECS: list[tuple[str, str, str, str | None]] = [
    # (local_filename, hf_repo_id, hf_filename, expected_sha256_or_none)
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
    (
        "hands-vnondb.pth",
        "DAIR-Group/HTR-ConvText",
        "checkpoints/hands-vnondb.pth",
        "7208c41f3e58cf02bc228e29aa669836393bb1c08ae33a077e42dfa119645a61",
    ),
]

LATIN_SPECS: list[tuple[str, str, str, str | None]] = [
    (
        "latin_ppocrv5_mobile_rec.onnx",
        "PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx",
        "inference.onnx",
        None,
    ),
    (
        "latin_ppocrv5_inference.yml",
        "PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx",
        "inference.yml",
        None,
    ),
]

OPTIONAL_SPECS: list[tuple[str, str, str, str | None]] = [
    (
        "pp_lcnet_x1_0_doc_ori.onnx",
        "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx",
        "inference.onnx",
        None,
    ),
    (
        "pp_lcnet_x0_25_textline_ori.onnx",
        "PaddlePaddle/PP-LCNet_x0_25_textline_ori_onnx",
        "inference.onnx",
        None,
    ),
    (
        "pp_doclayout_s.onnx",
        "stefanj0/PP-DocLayout-S-ONNX",
        "pp_doclayout_s.onnx",
        None,
    ),
    (
        "pp_doclayout_s_inference.yml",
        "PaddlePaddle/PP-DocLayout-S",
        "inference.yml",
        None,
    ),
    (
        "slanet_plus.onnx",
        "PaddlePaddle/SLANet_plus_onnx",
        "inference.onnx",
        None,
    ),
    (
        "slanet_plus_inference.yml",
        "PaddlePaddle/SLANet_plus_onnx",
        "inference.yml",
        None,
    ),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_dict_from_yml(yml_path: Path, out_txt: Path, *, list_key: str = "character_dict") -> None:
    import yaml

    data = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    if list_key == "label_list":
        items = data.get("label_list") or []
    else:
        items = (data.get("PostProcess") or {}).get(list_key) or []
    if not items:
        raise RuntimeError(f"Could not find {list_key!r} inside {yml_path}")
    out_txt.write_text("\n".join(str(x) for x in items) + "\n", encoding="utf-8")
    print(f"[GEN] {out_txt.name} ({len(items)} entries)")


def _download_one(repo_id: str, hf_name: str, target: Path) -> None:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError:
        hf_hub_download = None

    if hf_hub_download is not None:
        cached = Path(hf_hub_download(repo_id=repo_id, filename=hf_name))
        shutil.copy2(cached, target)
        return

    url = f"https://huggingface.co/{repo_id}/resolve/main/{hf_name}"
    req = urllib.request.Request(url, headers={"User-Agent": "vnpt-track2-harness/1.0"})
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".dl_", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _download_spec_list(
    dest: Path,
    specs: list[tuple[str, str, str, str | None]],
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for local_name, repo_id, hf_name, expected_sha in specs:
        target = dest / local_name
        if target.exists():
            if expected_sha is None or _sha256_file(target) == expected_sha:
                print(f"[OK] {local_name} already present")
                continue
        print(f"[DL] {repo_id}/{hf_name} -> {target.name} ...")
        _download_one(repo_id, hf_name, target)
        target.chmod(0o644)
        actual_sha = _sha256_file(target)
        if expected_sha is not None and actual_sha != expected_sha:
            target.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {local_name}: expected {expected_sha}, got {actual_sha}"
            )
        size_mb = target.stat().st_size / (1024 * 1024)
        print(f"[OK] {local_name} ({size_mb:.2f} MB, sha256={actual_sha[:12]}...)")


def main(argv: list[str] | None = None) -> int:
    default_dest = Path(__file__).resolve().parents[1] / "ocr_models"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=default_dest)
    parser.add_argument(
        "--skip-htr",
        action="store_true",
        help="Skip downloading DAIR-Group/HTR-ConvText hands-vnondb.pth (505 MB).",
    )
    parser.add_argument(
        "--include-latin",
        action="store_true",
        help="Also download optional latin_PP-OCRv5_mobile_rec fallback (lacks Vietnamese U+1EA0-U+1EFF stacked diacritics).",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Also download doc/line orientation, PP-DocLayout-S, and SLANet_plus ONNX models.",
    )
    parser.add_argument(
        "--export-htr-onnx",
        action="store_true",
        help="Export hands-vnondb.pth (TCM stripped) to htr_convtext_vnondb.onnx.",
    )
    parser.add_argument(
        "--quantize-int8",
        action="store_true",
        help="With --export-htr-onnx, also produce INT8 dynamic quantized htr_convtext_vnondb_int8.onnx.",
    )
    parser.add_argument(
        "--remove-pth-after-export",
        action="store_true",
        help="Remove hands-vnondb.pth after successful ONNX export to keep Docker image lean.",
    )
    args = parser.parse_args(argv)

    core = [s for s in CORE_SPECS if not (args.skip_htr and s[0] == "hands-vnondb.pth")]
    _download_spec_list(args.dest, core)

    if args.include_latin:
        _download_spec_list(args.dest, LATIN_SPECS)
        latin_yml = args.dest / "latin_ppocrv5_inference.yml"
        if latin_yml.is_file():
            _extract_dict_from_yml(latin_yml, args.dest / "latin_ppocrv5_dict.txt", list_key="character_dict")

    vocab_txt = args.dest / "htr_convtext_vocab.txt"
    vocab_txt.write_text("\n".join(list(VNOND_ALPHABET)) + "\n", encoding="utf-8")
    print(f"[GEN] {vocab_txt.name} ({len(VNOND_ALPHABET)} chars + blank = {len(VNOND_ALPHABET) + 1} classes)")

    if args.include_optional:
        _download_spec_list(args.dest, OPTIONAL_SPECS)
        layout_yml = args.dest / "pp_doclayout_s_inference.yml"
        if layout_yml.is_file():
            _extract_dict_from_yml(layout_yml, args.dest / "pp_doclayout_s_labels.txt", list_key="label_list")
        slanet_yml = args.dest / "slanet_plus_inference.yml"
        if slanet_yml.is_file():
            _extract_dict_from_yml(slanet_yml, args.dest / "slanet_plus_dict.txt", list_key="character_dict")

    if args.export_htr_onnx:
        pth_path = args.dest / "hands-vnondb.pth"
        if not pth_path.is_file():
            raise SystemExit(f"Cannot export ONNX: {pth_path} not found.")
        onnx_path = args.dest / "htr_convtext_vnondb.onnx"
        q_path = (args.dest / "htr_convtext_vnondb_int8.onnx") if args.quantize_int8 else None
        out = export_htr_convtext_to_onnx(pth_path, onnx_path, quantize_int8_path=q_path)
        size_mb = out.stat().st_size / (1024 * 1024)
        print(f"[EXP] Exported {out.name} ({size_mb:.2f} MB)")
        if args.remove_pth_after_export and out.is_file():
            pth_path.unlink()
            print(f"[DEL] Removed {pth_path.name} after export")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
