"""Unit tests for Pipeline 1 — Hybrid OCR Option 1 (PP-OCRv5_det + VietOCR INT8 + HTR-ConvText CTC)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from harness.htr_convtext import (
    HTR_IMG_HEIGHT,
    HTR_IMG_WIDTH,
    VNOND_ALPHABET,
    VNOND_NUM_CLASSES,
    create_htr_convtext_model,
    is_torch_available,
)
from harness.ocr import (
    DET_MODEL_FILE,
    HTR_ONNX_INT8_FILE,
    HTR_PTH_FILE,
    LATIN_REC_DICT_FILE,
    LATIN_REC_MODEL_FILE,
    REQUIRED_MODEL_FILES,
    VIETOCR_DEC_INIT_FILE,
    VIETOCR_DEC_STEP_FILE,
    VIETOCR_ENC_FILE,
    VIETOCR_VOCAB_FILE,
    LayoutBlock,
    LocalOCREngine,
    OCRLine,
    OCRResult,
    _build_table_from_cells,
    _parse_doc_layout_outputs,
    _parse_slanet_outputs,
    classify_crop_handwriting,
    decode_ctc_greedy,
    decode_htr_convtext_ctc,
    extract_key_values_from_rows,
    load_paddle_character_dict,
    preprocess_doc_layout,
    preprocess_doc_ori,
    preprocess_htr_convtext_crop,
    preprocess_latin_rec_crop,
    preprocess_slanet,
    preprocess_textline_ori,
    preprocess_vietocr_crop,
    reset_ocr_engine_cache,
    resolve_ocr_models_dir,
    rotate_image_clockwise,
)


def _make_fake_onnx_session(input_names: list[str], run_fn):
    return SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name=n) for n in input_names],
        run=lambda _out_names, feed: run_fn(feed),
    )


def test_vnond_alphabet_and_class_count() -> None:
    assert len(VNOND_ALPHABET) == 161
    assert VNOND_NUM_CLASSES == 162
    assert len(set(VNOND_ALPHABET)) == len(VNOND_ALPHABET)
    for ch in ("ă", "đ", "ệ", "ố", "ơ", "ư", "ỷ", "ỹ"):
        assert ch in VNOND_ALPHABET


def _wire_mock_vietocr(eng: LocalOCREngine, target_text: str) -> None:
    """Attach mocked KV-cached VietOCR INT8 sessions that emit ``target_text``."""
    unique_chars = list(dict.fromkeys(target_text))
    vocab = ["<pad>", "<sos>", "<eos>", "<unk>", *unique_chars]
    token_seq = [vocab.index(ch) for ch in target_text] + [2]  # append <eos>

    def _run_enc(feed):
        assert feed["img"].shape[1:3] == (3, 32)
        return [np.zeros((1, 8, 256), dtype=np.float32)]

    def _run_init(feed):
        assert "memory" in feed
        return [
            np.zeros((6, 8, 8, 32), dtype=np.float32),
            np.zeros((6, 8, 8, 32), dtype=np.float32),
        ]

    def _run_step(feed):
        pos = int(feed["pos"][0])
        next_tok = token_seq[pos] if pos < len(token_seq) else 2
        logits = np.full((1, len(vocab)), -6.0, dtype=np.float32)
        logits[0, next_tok] = 12.0
        past_k = np.zeros((6, 8, pos + 1, 32), dtype=np.float32)
        past_v = np.zeros((6, 8, pos + 1, 32), dtype=np.float32)
        return [logits, past_k, past_v]

    eng._vietocr_enc = _make_fake_onnx_session(["img"], _run_enc)
    eng._vietocr_dec_init = _make_fake_onnx_session(["memory"], _run_init)
    eng._vietocr_dec_step = _make_fake_onnx_session(
        ["token", "pos", "past_k", "past_v", "cross_k", "cross_v"], _run_step
    )
    eng._vietocr_enc_input_name = "img"
    eng._vietocr_vocab = vocab


def test_vietocr_preprocess_and_kv_decode() -> None:
    crop = np.full((40, 160, 3), (20, 100, 240), dtype=np.uint8)  # distinct BGR values
    tensor = preprocess_vietocr_crop(crop, max_width=512)
    assert tensor.dtype == np.float32
    assert tensor.shape == (1, 3, 32, 128)
    # RGB ordering: channel 0 (red=240) > channel 2 (blue=20)
    assert float(tensor[0, 0, 10, 10]) > float(tensor[0, 2, 10, 10])
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0

    eng = LocalOCREngine(rec_mode="printed", _skip_load=True)
    _wire_mock_vietocr(eng, "Tiền mặt")
    text, conf = eng._decode_vietocr_crop(crop)
    assert text == "Tiền mặt"
    assert conf > 0.99


def test_latin_rec_preprocess_and_ctc_decode(tmp_path: Path) -> None:
    crop = np.full((30, 140, 3), (20, 100, 240), dtype=np.uint8)  # distinct BGR values
    tensor = preprocess_latin_rec_crop(crop, img_h=48, max_w=3200)
    assert tensor.dtype == np.float32
    assert tensor.shape[0] == 1 and tensor.shape[1] == 3 and tensor.shape[2] == 48
    assert tensor.shape[3] % 32 == 0 and tensor.shape[3] >= 224
    # BGR ordering preserved: channel 0 (blue=20) < channel 2 (red=240)
    assert float(tensor[0, 0, 10, 10]) < float(tensor[0, 2, 10, 10])
    assert -1.01 <= float(tensor.min()) and float(tensor.max()) <= 1.01

    # Load dict from txt with automatic space append
    (tmp_path / LATIN_REC_DICT_FILE).write_text("A\nB\nC\n", encoding="utf-8")
    vocab = load_paddle_character_dict(tmp_path, LATIN_REC_DICT_FILE, use_space_char=True)
    assert vocab == ["[blank]", "A", "B", "C", " "]

    # CTC greedy collapse: [1,1,0,2,4,3,3] -> "AB C"
    logits = np.full((1, 7, 5), -5.0, dtype=np.float32)
    seq = [1, 1, 0, 2, 4, 3, 3]
    for t, idx in enumerate(seq):
        logits[0, t, idx] = 10.0
    text, conf = decode_ctc_greedy(logits, vocab)
    assert text == "AB C"
    assert conf > 0.99

    # Load dict from Paddle inference.yml
    yml_path = tmp_path / "sample.yml"
    yml_path.write_text(
        "PostProcess:\n  character_dict:\n  - '0'\n  - '1'\n  - 'đ'\n",
        encoding="utf-8",
    )
    vocab_yml = load_paddle_character_dict(tmp_path, "missing.txt", "sample.yml", use_space_char=True)
    assert vocab_yml == ["[blank]", "0", "1", "đ", " "]


def test_htr_convtext_preprocess_and_ctc_decode() -> None:
    crop = np.zeros((40, 180, 3), dtype=np.uint8)
    tensor = preprocess_htr_convtext_crop(crop)
    assert tensor.dtype == np.float32
    assert tensor.shape == (1, 1, HTR_IMG_HEIGHT, HTR_IMG_WIDTH)
    # Ink region on left is 0.0, white right-padding is 1.0
    assert float(tensor[0, 0, 10, 10]) == pytest.approx(0.0, abs=1e-5)
    assert float(tensor[0, 0, 10, 500]) == pytest.approx(1.0, abs=1e-5)

    target_word = "Tiền"
    target_ids = [1 + VNOND_ALPHABET.index(ch) for ch in target_word]
    logits = np.full((1, 10, VNOND_NUM_CLASSES), -6.0, dtype=np.float32)
    for t, tid in enumerate([0, target_ids[0], target_ids[0], target_ids[1], 0, target_ids[2], target_ids[3], 0, 0, 0]):
        logits[0, t, tid] = 12.0
    text, conf = decode_htr_convtext_ctc(logits)
    assert text == target_word
    assert conf > 0.99


def test_classify_crop_handwriting_printed_vs_blue_cursive() -> None:
    # Clean uniform black printed text bars
    printed = np.full((48, 220, 3), 255, dtype=np.uint8)
    for i in range(6):
        x0 = 15 + i * 32
        cv2.rectangle(printed, (x0, 14), (x0 + 18, 34), (20, 20, 20), 2)
    is_hw_p, score_p = classify_crop_handwriting(printed, doc_handwritten_hint=False)
    assert not is_hw_p
    assert score_p < 0.50

    # Blue ballpoint handwritten-style strokes with uneven width & baseline drift
    hw = np.full((56, 240, 3), 255, dtype=np.uint8)
    pts = [(20, 32), (45, 22), (70, 36), (105, 18), (135, 39), (165, 25), (205, 34)]
    for i in range(len(pts) - 1):
        cv2.line(hw, pts[i], pts[i + 1], (170, 60, 20), 2 + (i % 3))
    is_hw_b, score_b = classify_crop_handwriting(hw, doc_handwritten_hint=False)
    assert is_hw_b
    assert score_b >= 0.50


def test_classify_crop_handwriting_rejects_subpixel_antialiased_black_print() -> None:
    # Simulate pypdfium2 RGB subpixel fringes on black printed glyphs (balanced blue/red edges)
    crop = np.full((34, 240, 3), 255, dtype=np.uint8)
    for i in range(10):
        x0 = 12 + i * 22
        crop[8:26, x0 : x0 + 2] = (180, 120, 80)   # left blue fringe
        crop[8:26, x0 + 2 : x0 + 8] = (20, 20, 20)  # black glyph stem
        crop[8:26, x0 + 8 : x0 + 10] = (80, 120, 180)  # right red fringe
    is_hw, score = classify_crop_handwriting(crop, doc_handwritten_hint=False)
    assert not is_hw
    assert score < 0.50


def test_optional_preprocessors_ori_layout_slanet() -> None:
    img = np.full((600, 900, 3), 240, dtype=np.uint8)

    ori = preprocess_doc_ori(img)
    assert ori.shape == (1, 3, 224, 224) and ori.dtype == np.float32
    rot = rotate_image_clockwise(img, 90)
    assert rot.shape[:2] == (900, 600)

    lori = preprocess_textline_ori(img[:60, :200])
    assert lori.shape == (1, 3, 80, 160) and lori.dtype == np.float32

    lay, sf = preprocess_doc_layout(img)
    assert lay.shape == (1, 3, 480, 480)
    assert sf.shape == (1, 2)
    assert float(sf[0, 0]) == pytest.approx(480.0 / 600.0)
    assert float(sf[0, 1]) == pytest.approx(480.0 / 900.0)

    sla, orig_sz = preprocess_slanet(img[:200, :400])
    assert sla.shape == (1, 3, 488, 488)
    assert orig_sz == (200, 400)


def test_structured_json_layout_tables_and_kv() -> None:
    lines = [
        OCRLine("Số phiếu: PT-102", (20, 20, 220, 45), (120, 32), confidence=0.98, recognizer="latin_ppocrv5"),
        OCRLine("Họ tên: Nguyễn Văn A", (20, 60, 260, 88), (140, 74), confidence=0.92, recognizer="htr_convtext"),
        OCRLine("SKU", (20, 120, 80, 145), (50, 132), confidence=0.99, recognizer="latin_ppocrv5"),
        OCRLine("SL", (150, 120, 200, 145), (175, 132), confidence=0.99, recognizer="latin_ppocrv5"),
        OCRLine("SP01", (20, 160, 90, 185), (55, 172), confidence=0.97, recognizer="latin_ppocrv5"),
        OCRLine("3", (160, 160, 190, 185), (175, 172), confidence=0.95, recognizer="htr_convtext"),
    ]
    tbl = _build_table_from_cells(
        ["<tbody>", "<tr>", "<td></td>", "<td></td>", "</tr>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</tbody>"],
        [(10, 110, 110, 150), (140, 110, 220, 150), (10, 152, 110, 195), (140, 152, 220, 195)],
        (10, 110, 230, 195),
        lines,
    )
    assert tbl.rows == [["SKU", "SL"], ["SP01", "3"]]
    assert "<td>SP01</td><td>3</td>" in tbl.html

    rows = ["Số phiếu: PT-102", "Họ tên: Nguyễn Văn A", "Giờ: 12:30", "12:30"]
    kvs = extract_key_values_from_rows(rows)
    assert kvs["Số phiếu"] == "PT-102"
    assert kvs["Họ tên"] == "Nguyễn Văn A"
    assert "12" not in kvs

    res = OCRResult(
        lines=lines,
        rows=rows,
        full_text="\n".join(rows),
        box_count=len(lines),
        det_s=0.1,
        rec_s=0.2,
        has_checkbox_hint=False,
        is_handwritten_hint=True,
        image_size=(800, 600),
        orientation_deg=90,
        layout_blocks=[LayoutBlock(label="table", score=0.91, bbox=(10, 110, 230, 195))],
        tables=[tbl],
        recognizers_used=["htr_convtext", "latin_ppocrv5"],
        handwritten_line_count=2,
        printed_line_count=4,
    )
    sd = res.to_structured_dict()
    assert sd["orientation_deg"] == 90
    assert sd["recognizers_used"] == ["htr_convtext", "latin_ppocrv5"]
    assert sd["flags"]["handwritten_lines"] == 2
    assert sd["tables"][0]["rows"] == [["SKU", "SL"], ["SP01", "3"]]
    assert sd["key_values"]["Họ tên"] == "Nguyễn Văn A"


def test_parse_doc_layout_and_slanet_outputs() -> None:
    det_out = [np.array([[8, 0.92, 10.0, 20.0, 300.0, 180.0], [16, 0.77, 320.0, 200.0, 410.0, 280.0]], dtype=np.float32)]
    blocks = _parse_doc_layout_outputs(det_out, (500, 400), ["a"] * 8 + ["table"] + ["b"] * 7 + ["seal"])
    assert [b.label for b in blocks] == ["table", "seal"]

    # Mock SLANet_plus outputs: 1 row with 1 cell then eos (token_id = 1 + 48 = 49)
    dict_tokens = ["<tr>", "<td></td>", "</tr>"]
    vocab = ["sos"] + dict_tokens + ["eos"]
    struct = np.full((1, 4, len(vocab)), -5.0, dtype=np.float32)
    for t, tid in enumerate([1, 2, 3, 4]):
        struct[0, t, tid] = 10.0
    loc = np.zeros((1, 4, 8), dtype=np.float32)
    loc[0, 1] = np.array([0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 0.0, 0.5], dtype=np.float32)
    region = _parse_slanet_outputs(
        [loc, struct],
        dict_tokens,
        (0, 0, 200, 200),
        [OCRLine("OK", (20, 20, 60, 40), (40, 30))],
        pad_size=488,
    )
    assert region is not None
    assert region.rows == [["OK"]]


def test_hybrid_engine_routing_with_mocked_sessions() -> None:
    # Build synthetic image with 1 black printed bar region (top) and 1 blue handwritten region (bottom)
    img = np.full((260, 320, 3), 255, dtype=np.uint8)
    for i in range(6):
        cv2.rectangle(img, (25 + i * 32, 34), (43 + i * 32, 54), (20, 20, 20), 2)
    pts = [(25, 165), (55, 150), (95, 172), (135, 148), (175, 175), (215, 156)]
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], (180, 50, 15), 2 + (i % 3))

    eng = LocalOCREngine(rec_mode="hybrid", _skip_load=True)
    eng._det = lambda _bgr: (
        [
            np.array([[20, 28], [230, 28], [230, 60], [20, 60]], dtype=np.float32),
            np.array([[20, 142], [230, 142], [230, 182], [20, 182]], dtype=np.float32),
        ],
        None,
    )

    # Primary Option 1 printed recognizer: VietOCR INT8 KV-cached
    _wire_mock_vietocr(eng, "Tổng tiền")

    target_hw = "Võ"
    hw_ids = [1 + VNOND_ALPHABET.index(ch) for ch in target_hw]
    htr_logits = np.full((1, 3, VNOND_NUM_CLASSES), -5.0, dtype=np.float32)
    htr_logits[0, 0, hw_ids[0]] = 10.0
    htr_logits[0, 1, hw_ids[1]] = 10.0
    htr_logits[0, 2, 0] = 10.0
    eng._htr_onnx = _make_fake_onnx_session(["image"], lambda _feed: [htr_logits])
    eng._htr_onnx_input_name = "image"
    eng._htr_onnx_label = "HTR-ConvText-ONNX(INT8)"

    # Optional doc_ori returning 0 deg
    ori_logits = np.array([[5.0, -2.0, -2.0, -2.0]], dtype=np.float32)
    eng._doc_ori = _make_fake_onnx_session(["x"], lambda _feed: [ori_logits])
    eng._doc_ori_input_name = "x"

    # Optional textline_ori returning 0 deg
    line_ori_logits = np.array([[5.0, -2.0]], dtype=np.float32)
    eng._textline_ori = _make_fake_onnx_session(["x"], lambda _feed: [line_ori_logits])
    eng._textline_ori_input_name = "x"

    res = eng.ocr_bgr(img, source_label="scan.png")
    assert res.printed_line_count == 1
    assert res.handwritten_line_count == 1
    assert res.is_handwritten_hint is True
    assert res.recognizers_used == ["htr_convtext", "vietocr_int8"]
    assert res.rows == ["Tổng tiền", "Võ"]
    assert "VietOCR-INT8" in eng.pipeline_summary
    assert "HTR-ConvText-ONNX(INT8)" in eng.pipeline_summary
    assert "doc_ori" in eng.pipeline_summary and "line_ori" in eng.pipeline_summary


def test_resolve_ocr_models_dir_supports_hybrid_and_single_rec_layouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_ocr_engine_cache()
    monkeypatch.delenv("ST_OSV_OCR_MODELS_DIR", raising=False)

    # 0) Primary Option 1 REQUIRED_MODEL_FILES (det + VietOCR INT8 4 files)
    d0 = tmp_path / "vietocr_primary"
    d0.mkdir()
    assert REQUIRED_MODEL_FILES == (
        DET_MODEL_FILE,
        VIETOCR_ENC_FILE,
        VIETOCR_DEC_INIT_FILE,
        VIETOCR_DEC_STEP_FILE,
        VIETOCR_VOCAB_FILE,
    )
    for fname in REQUIRED_MODEL_FILES:
        (d0 / fname).write_bytes(b"ok")
    monkeypatch.setenv("VNPT_OCR_MODELS_DIR", str(d0))
    assert resolve_ocr_models_dir() == d0

    # 1) det + HTR INT8 ONNX only
    d1 = tmp_path / "htr_only"
    d1.mkdir()
    (d1 / DET_MODEL_FILE).write_bytes(b"ok")
    (d1 / HTR_ONNX_INT8_FILE).write_bytes(b"ok")
    monkeypatch.setenv("VNPT_OCR_MODELS_DIR", str(d1))
    assert resolve_ocr_models_dir() == d1

    # 2) det + hands-vnondb.pth only
    d2 = tmp_path / "pth_only"
    d2.mkdir()
    (d2 / DET_MODEL_FILE).write_bytes(b"ok")
    (d2 / HTR_PTH_FILE).write_bytes(b"ok")
    monkeypatch.setenv("VNPT_OCR_MODELS_DIR", str(d2))
    assert resolve_ocr_models_dir() == d2

    # 3) legacy fallback: det + latin rec + dict
    d3 = tmp_path / "printed_only"
    d3.mkdir()
    (d3 / DET_MODEL_FILE).write_bytes(b"ok")
    (d3 / LATIN_REC_MODEL_FILE).write_bytes(b"ok")
    (d3 / LATIN_REC_DICT_FILE).write_text("a\nb\n", encoding="utf-8")
    monkeypatch.setenv("VNPT_OCR_MODELS_DIR", str(d3))
    assert resolve_ocr_models_dir() == d3


@pytest.mark.skipif(not is_torch_available(), reason="PyTorch not installed in this venv")
def test_htr_convtext_pytorch_model_forward_and_param_count() -> None:
    import torch

    model = create_htr_convtext_model()
    model.eval()
    # Zero training-only TCM keys and zero timm dependency
    sd_keys = list(model.state_dict().keys())
    assert not any("tcm" in k.lower() for k in sd_keys)
    assert not any(k == "timm" or k.startswith("timm.") for k in sys.modules)

    n_params = sum(p.numel() for p in model.parameters())
    # Paper / README states ~65.9M params for HTR-ConvText
    assert 55_000_000 <= n_params <= 75_000_000, f"Unexpected param count: {n_params}"

    dummy = torch.ones((1, 1, HTR_IMG_HEIGHT, HTR_IMG_WIDTH), dtype=torch.float32)
    with torch.no_grad():
        logits = model(dummy)
    assert tuple(logits.shape) == (1, 128, VNOND_NUM_CLASSES)
