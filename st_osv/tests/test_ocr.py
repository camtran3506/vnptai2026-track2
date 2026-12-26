"""Unit, end-to-end ONNX, and hybrid ingestion tests for st_osv.ocr."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from st_osv.ingestion import run_ingestion
from st_osv.ocr import (
    OCRLine,
    OCRResult,
    detect_checkbox_hint,
    detect_handwritten_hint,
    get_ocr_engine,
    get_rotate_crop_image,
    ocr_image_async,
    render_pdf_pages_local,
    reset_ocr_engine_cache,
    resolve_ocr_models_dir,
    sort_and_group_boxes,
    split_wide_crop,
)
from st_osv.types import LLMResponse, ModelTier, ProbeReport, SurfaceMode

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PUBLIC_TASKS = REPO_ROOT / "kit" / "tasks" / "public"
HAS_MODELS = resolve_ocr_models_dir() is not None


class _FakeExecResult:
    def __init__(self, stdout: str = "", stderr: str = "", return_code: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.return_code = return_code


class _MockEnv:
    def __init__(self, files: dict[str, Path] | None = None) -> None:
        self.files = dict(files or {})
        self.exec_calls: list[str] = []
        self.download_calls: list[str] = []

    async def exec(self, command: str, timeout_sec: int | None = None, **kwargs: Any) -> _FakeExecResult:
        self.exec_calls.append(command)
        return _FakeExecResult()

    async def download_file(self, source_path: str, target_path: str | Path) -> None:
        self.download_calls.append(source_path)
        if source_path not in self.files:
            raise FileNotFoundError(source_path)
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.files[source_path], dst)


class _MockGateway:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete_json(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        *,
        stage: str = "",
        **kwargs: Any,
    ) -> tuple[dict[str, Any], LLMResponse]:
        self.calls.append({"tier": tier, "stage": stage, "messages": messages, "kwargs": kwargs})
        data = self.responses.pop(0) if self.responses else {}
        return data, LLMResponse(model=tier.value, response_id=f"r-{len(self.calls)}", content="{}")


def test_resolve_ocr_models_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("ST_OSV_OCR_MODELS_DIR", str(empty_dir))
    resolved = resolve_ocr_models_dir()
    if HAS_MODELS:
        assert resolved is not None and resolved != empty_dir
    else:
        assert resolved is None


def test_split_wide_crop_short_vs_ultra_wide() -> None:
    short = np.full((32, 300, 3), 255, dtype=np.uint8)
    assert len(split_wide_crop(short)) == 1

    # Ultra-wide line (scaled_w = 1200 > 640) with clear blank gaps between blocks
    wide = np.full((32, 1200, 3), 255, dtype=np.uint8)
    for x0, x1 in [(20, 380), (420, 780), (820, 1180)]:
        wide[6:26, x0:x1] = 20
    parts = split_wide_crop(wide, max_scaled_w=512, split_thresh_w=640)
    assert len(parts) >= 2
    assert sum(p.shape[1] for p in parts) == wide.shape[1]
    for p in parts:
        # Each chunk stays comfortably close to the 512px target window
        assert p.shape[1] <= 700


def test_get_rotate_crop_image_pads_diacritics() -> None:
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    quad = np.array([[50, 80], [250, 80], [250, 100], [50, 100]], dtype=np.float32)
    crop = get_rotate_crop_image(img, quad, pad_v_ratio=0.10, pad_h_ratio=0.02)
    assert crop.shape[0] >= 22  # 20px height padded both top and bottom
    assert crop.shape[1] >= 204


def test_sort_and_group_boxes_orders_rows_and_columns() -> None:
    boxes = [
        np.array([[200, 100], [300, 100], [300, 120], [200, 120]], dtype=np.float32),  # row 2 col 2
        np.array([[10, 10], [100, 10], [100, 30], [10, 30]], dtype=np.float32),       # row 1 col 1
        np.array([[10, 102], [110, 102], [110, 122], [10, 122]], dtype=np.float32),   # row 2 col 1
        np.array([[180, 12], [280, 12], [280, 32], [180, 32]], dtype=np.float32),     # row 1 col 2
    ]
    rows = sort_and_group_boxes(boxes)
    assert len(rows) == 2
    assert float(rows[0][0][:, 0].min()) == 10.0
    assert float(rows[0][1][:, 0].min()) == 180.0
    assert float(rows[1][0][:, 0].min()) == 10.0
    assert float(rows[1][1][:, 0].min()) == 200.0


def test_detect_checkbox_hint_text_and_contours() -> None:
    blank = np.full((300, 400, 3), 255, dtype=np.uint8)
    assert not detect_checkbox_hint(blank, "Báo cáo doanh thu quý IV")
    assert detect_checkbox_hint(blank, "Chỉ lấy dòng có dấu tích")

    # Draw 3 vertically aligned 24x24 checkbox squares
    cb_img = np.full((300, 400, 3), 255, dtype=np.uint8)
    for y in (40, 90, 140):
        cv2.rectangle(cb_img, (320, y), (344, y + 24), (20, 20, 20), 2)
    assert detect_checkbox_hint(cb_img, "Bảng danh mục")


def test_detect_handwritten_hint_keywords_only_no_subpixel_fp() -> None:
    blank = np.full((300, 400, 3), 255, dtype=np.uint8)
    assert not detect_handwritten_hint(blank, "/app/files/doc.png", "Công văn nội bộ đã có hiệu lực")
    assert detect_handwritten_hint(blank, "/app/files/phieu_thu/img1.png", "")
    assert detect_handwritten_hint(blank, "/app/files/scan.png", "Số tiền (Viết bằng chữ):")
    assert detect_handwritten_hint(blank, "/app/files/scan.png", "Mẫu số 01-TT")

    # Blue anti-aliasing fringes on printed text should NOT trigger handwriting alone
    subpx_img = np.full((300, 400, 3), 245, dtype=np.uint8)
    cv2.line(subpx_img, (20, 60), (350, 60), (210, 166, 115), 4)
    assert not detect_handwritten_hint(subpx_img, "/app/files/cong_van.pdf#page=1", "Quy chế chi tiêu")


def test_format_grounded_index_groups_rows() -> None:
    res = OCRResult(
        lines=[
            OCRLine("Duyệt", (200, 100, 280, 130), (240, 115)),
            OCRLine("Mã đơn", (20, 102, 100, 132), (60, 117)),
            OCRLine("DH-01", (20, 180, 90, 205), (55, 192)),
        ],
        rows=["Mã đơn | Duyệt", "DH-01"],
        full_text="Mã đơn | Duyệt\nDH-01",
        box_count=3,
        det_s=0.1,
        rec_s=0.2,
        has_checkbox_hint=False,
        is_handwritten_hint=False,
        image_size=(800, 600),
    )
    idx = res.format_grounded_index()
    assert idx.splitlines() == [
        "(60,117) Mã đơn | (240,115) Duyệt",
        "(55,192) DH-01",
    ]


def test_disable_local_ocr_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_ocr_engine_cache()
    monkeypatch.setenv("ST_OSV_DISABLE_LOCAL_OCR", "1")
    assert get_ocr_engine() is None
    reset_ocr_engine_cache()


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_real_ocr_cong_van_and_zero_vlm_ingestion(tmp_path: Path) -> None:
    import pypdfium2 as pdfium

    pdf_path = PUBLIC_TASKS / "d4.trich-cong-van.s0100/environment/files/cong_van.pdf"
    if not pdf_path.exists():
        pytest.skip("Public task fixture missing")

    # Build a 1-page PDF from page 1 of cong_van.pdf so the full ingestion path runs once
    one_page_pdf = tmp_path / "cong_van_p1.pdf"
    src_doc = pdfium.PdfDocument(str(pdf_path))
    dst_doc = pdfium.PdfDocument.new()
    dst_doc.import_pages(src_doc, [0])
    dst_doc.save(str(one_page_pdf))
    dst_doc.close()
    src_doc.close()

    env = _MockEnv(files={"/app/files/cong_van.pdf": one_page_pdf})
    probe = ProbeReport(
        surface=SurfaceMode.CLI_FILES,
        scanned_pdfs=["/app/files/cong_van.pdf"],
        available_tools=[],
        raw_summary="surface=cli_files",
    )
    gw = _MockGateway([
        {
            "task_summary": "Extract fields from cong_van.pdf.",
            "rules": [],
            "exceptions": [],
            "reason_code_priority": [],
            "scope_constraints": [],
            "output_requirements": [],
            "ambiguities": [],
            "is_read_only_app": False,
            "high_complexity": False,
        }
    ])
    dossier = asyncio.run(run_ingestion(env, "Trích thông tin từ /app/files/cong_van.pdf", probe, gw, tmp_path / "ing"))
    assert len(gw.calls) == 1
    assert gw.calls[0]["tier"] == ModelTier.FLASH
    assert gw.calls[0]["stage"] == "ingestion_dossier_flash"
    assert len(dossier.visual_findings) == 1
    vf = dossier.visual_findings[0]
    assert vf["dual_read"]["source"] == "local_cpu_ocr"
    assert not vf["ocr_meta"]["has_checkbox_hint"]
    assert not vf["ocr_meta"]["is_handwritten_hint"]
    assert "200/CV-VP" in vf["raw_text"]
    assert "TRIỂN KHAI QUY CHẾ CHI TIÊU NỘI BỘ" in vf["raw_text"].upper()


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_real_ocr_receipt_checkbox_and_handwriting(tmp_path: Path) -> None:
    receipt = PUBLIC_TASKS / "d4.tim-hoa-don.s0100/environment/files/hoa_don/HD_11037.png"
    checkbox_tbl = PUBLIC_TASKS / "d3.ra-soat-du-lieu-ca-nhan.s0100/environment/chia_se/tai_chinh/tl_100_42.png"
    handwritten = PUBLIC_TASKS / "d4.hoa-don-viet-tay.s0100/environment/files/phieu_thu/IMG_20260120_3774.png"
    if not (receipt.exists() and checkbox_tbl.exists() and handwritten.exists()):
        pytest.skip("Public task fixtures missing")

    r_rec = asyncio.run(ocr_image_async(receipt, source_label="/app/files/hoa_don/HD_11037.png"))
    assert r_rec is not None
    assert "CỬA HÀNG TIỆN LỢI PHÚC LÂM" in r_rec.full_text.upper()
    assert "2,066,000" in r_rec.full_text

    r_cb = asyncio.run(ocr_image_async(checkbox_tbl, source_label="/app/chia_se/tai_chinh/tl_100_42.png"))
    assert r_cb is not None
    assert r_cb.has_checkbox_hint is True
    assert "Hoàng Thu Thảo" in r_cb.full_text
    assert "0306888096" in r_cb.full_text

    r_hw = asyncio.run(ocr_image_async(handwritten, source_label="/app/files/phieu_thu/IMG_20260120_3774.png"))
    assert r_hw is not None
    assert r_hw.is_handwritten_hint is True

    # Verify checkbox table escalates to VLM with LOCAL CPU OCR REFERENCE injected
    env = _MockEnv(files={"/app/chia_se/tai_chinh/tl_100_42.png": checkbox_tbl})
    probe = ProbeReport(
        surface=SurfaceMode.CLI_FILES,
        image_files=["/app/chia_se/tai_chinh/tl_100_42.png"],
        raw_summary="surface=cli_files",
    )
    gw = _MockGateway([
        {
            "doc_type": "table",
            "key_fields": {},
            "line_items": [],
            "so_tien_bang_so": None,
            "so_tien_bang_chu": None,
            "has_red_stamp": False,
            "has_signature": False,
            "dates": [],
            "ids": ["0306888096"],
            "raw_text": "Hoàng Thu Thảo",
            "uncertainty_notes": [],
        },
        {
            "task_summary": "Audit contact sheet.",
            "rules": [],
            "exceptions": [],
            "reason_code_priority": [],
            "scope_constraints": [],
            "output_requirements": [],
            "ambiguities": [],
            "is_read_only_app": False,
            "high_complexity": False,
        },
    ])
    dossier = asyncio.run(run_ingestion(env, "Review table", probe, gw, tmp_path / "ing_cb"))
    assert gw.calls[0]["stage"] == "ingestion_vision_swift"
    swift_user = gw.calls[0]["messages"][1]["content"][0]["text"]
    assert "LOCAL CPU OCR REFERENCE" in swift_user
    assert "0306888096" in swift_user
    assert dossier.visual_findings[0].get("local_ocr_text")


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_multipage_scanned_pdf_exceeds_old_6_page_cap(tmp_path: Path) -> None:
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw

    # Build a synthetic 8-page PDF (exceeds old MAX_SCANNED_PDF_PAGES=6)
    pdf_path = tmp_path / "eight_pages.pdf"
    imgs = []
    for i in range(1, 9):
        im = Image.new("RGB", (600, 140), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.text((20, 45), f"Document Page {i} reference DOC-2026-00{i}", fill=(0, 0, 0))
        imgs.append(im)
    imgs[0].save(pdf_path, save_all=True, append_images=imgs[1:], resolution=150.0)
    # Sanity check page count
    doc = pdfium.PdfDocument(str(pdf_path))
    assert len(doc) == 8
    doc.close()

    env = _MockEnv(files={"/app/files/eight_pages.pdf": pdf_path})
    probe = ProbeReport(
        surface=SurfaceMode.CLI_FILES,
        scanned_pdfs=["/app/files/eight_pages.pdf"],
        available_tools=[],
        raw_summary="surface=cli_files",
    )
    gw = _MockGateway([
        {
            "task_summary": "Read all 8 pages.",
            "rules": [],
            "exceptions": [],
            "reason_code_priority": [],
            "scope_constraints": [],
            "output_requirements": [],
            "ambiguities": [],
            "is_read_only_app": False,
            "high_complexity": False,
        }
    ])
    dossier = asyncio.run(run_ingestion(env, "Read eight_pages.pdf", probe, gw, tmp_path / "ing_8"))
    assert len(dossier.visual_findings) == 8
    assert len(gw.calls) == 1  # 0 VLM calls for clean printed pages
    assert dossier.visual_findings[7]["source"] == "/app/files/eight_pages.pdf#page=8"
