"""Unit and real-fixture tests for harness.ocr and OCR/HTTP upgrades in harness.tools."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from harness.ocr import (
    OCRLine,
    OCRResult,
    REQUIRED_MODEL_FILES,
    detect_checkbox_hint,
    detect_checkbox_marks,
    detect_handwritten_hint,
    detect_red_stamp_hint,
    get_ocr_engine,
    get_rotate_crop_image,
    is_ocr_available,
    ocr_image_async,
    ocr_pdf_async,
    reset_ocr_engine_cache,
    resolve_ocr_models_dir,
    sort_and_group_boxes,
    split_wide_crop,
)
from harness.tools import (
    GUI_TOOL_SCHEMAS,
    MAX_OCR_FILES_BATCH,
    MAX_OCR_MAX_PAGES_PER_PDF,
    OCR_COMPACT_INDEX_MAX_CHARS,
    OCR_INLINE_MAX_CHARS,
    TOOL_SCHEMAS,
    ToolExecutor,
    _curl_redirect_post_warning,
    _parse_and_validate_args,
    get_tool_schemas,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# Support running inside a git worktree where kit/ lives in the main repo or worktree.
_PUBLIC_CANDIDATES = [
    REPO_ROOT / "kit" / "tasks" / "public",
    Path("/Users/nguyendaitruongdanh/Developer/VNPT-AI/kit/tasks/public"),
]
PUBLIC_TASKS = next((p for p in _PUBLIC_CANDIDATES if p.is_dir()), _PUBLIC_CANDIDATES[0])
HAS_MODELS = resolve_ocr_models_dir() is not None


class _FakeExecResult:
    def __init__(self, stdout: str = "", stderr: str = "", return_code: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.return_code = return_code


class _MockEnv:
    def __init__(
        self,
        files: dict[str, Path] | None = None,
        exec_stdout: str = "",
        exec_handler: Any | None = None,
    ) -> None:
        self.files = dict(files or {})
        self.exec_stdout = exec_stdout
        self.exec_handler = exec_handler
        self.exec_calls: list[str] = []
        self.download_calls: list[str] = []
        self.uploaded_files: dict[str, bytes] = {}

    async def exec(self, command: str, timeout_sec: int | None = None, **kwargs: Any) -> _FakeExecResult:
        self.exec_calls.append(command)
        if self.exec_handler is not None:
            return self.exec_handler(command, timeout_sec)
        return _FakeExecResult(stdout=self.exec_stdout)

    async def download_file(self, source_path: str, target_path: str | Path) -> None:
        self.download_calls.append(source_path)
        if source_path not in self.files:
            raise FileNotFoundError(source_path)
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.files[source_path], dst)

    async def upload_file(self, source_path: str | Path, target_path: str) -> None:
        self.uploaded_files[target_path] = Path(source_path).read_bytes()


def _draw_marked_checkbox(img: np.ndarray, x: int, y: int, size: int, kind: str) -> None:
    cv2.rectangle(img, (x, y), (x + size, y + size), (25, 25, 25), 2)
    if kind == "X":
        cv2.line(img, (x + 5, y + 5), (x + size - 5, y + size - 5), (25, 25, 25), 2)
        cv2.line(img, (x + size - 5, y + 5), (x + 5, y + size - 5), (25, 25, 25), 2)
    else:
        cv2.line(img, (x + 4, y + int(size * 0.55)), (x + int(size * 0.42), y + size - 5), (25, 25, 25), 2)
        cv2.line(img, (x + int(size * 0.42), y + size - 5), (x + size - 4, y + 5), (25, 25, 25), 2)


# ---------------------------------------------------------------------------
# 1. Model directory resolution & env flags
# ---------------------------------------------------------------------------


def test_resolve_ocr_models_dir_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vnpt_dir = tmp_path / "vnpt_models"
    st_dir = tmp_path / "st_models"
    vnpt_dir.mkdir()
    st_dir.mkdir()
    for fname in REQUIRED_MODEL_FILES:
        (vnpt_dir / fname).write_bytes(b"ok")
        (st_dir / fname).write_bytes(b"ok")

    monkeypatch.setenv("VNPT_OCR_MODELS_DIR", str(vnpt_dir))
    monkeypatch.setenv("ST_OSV_OCR_MODELS_DIR", str(st_dir))
    assert resolve_ocr_models_dir() == vnpt_dir

    # When VNPT_OCR_MODELS_DIR is empty/invalid, falls back to ST_OSV_OCR_MODELS_DIR
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("VNPT_OCR_MODELS_DIR", str(empty_dir))
    assert resolve_ocr_models_dir() == st_dir


def test_disable_local_ocr_env_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_ocr_engine_cache()
    monkeypatch.setenv("VNPT_DISABLE_LOCAL_OCR", "1")
    assert get_ocr_engine() is None
    monkeypatch.delenv("VNPT_DISABLE_LOCAL_OCR", raising=False)
    monkeypatch.setenv("ST_OSV_DISABLE_LOCAL_OCR", "true")
    assert get_ocr_engine() is None
    reset_ocr_engine_cache()


# ---------------------------------------------------------------------------
# 2. OCR geometry, checkbox classifier, red-stamp & handwriting heuristics
# ---------------------------------------------------------------------------


def test_split_wide_crop_and_rotate_crop() -> None:
    short = np.full((32, 300, 3), 255, dtype=np.uint8)
    assert len(split_wide_crop(short)) == 1

    wide = np.full((32, 1200, 3), 255, dtype=np.uint8)
    for x0, x1 in [(20, 380), (420, 780), (820, 1180)]:
        wide[6:26, x0:x1] = 20
    parts = split_wide_crop(wide, max_scaled_w=512, split_thresh_w=640)
    assert len(parts) >= 2
    assert sum(p.shape[1] for p in parts) == wide.shape[1]

    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    quad = np.array([[50, 80], [250, 80], [250, 100], [50, 100]], dtype=np.float32)
    crop = get_rotate_crop_image(img, quad, pad_v_ratio=0.10, pad_h_ratio=0.02)
    assert crop.shape[0] >= 22
    assert crop.shape[1] >= 204


def test_sort_and_group_boxes_and_grounded_index() -> None:
    boxes = [
        np.array([[200, 100], [300, 100], [300, 120], [200, 120]], dtype=np.float32),
        np.array([[10, 10], [100, 10], [100, 30], [10, 30]], dtype=np.float32),
        np.array([[10, 102], [110, 102], [110, 122], [10, 122]], dtype=np.float32),
        np.array([[180, 12], [280, 12], [280, 32], [180, 32]], dtype=np.float32),
    ]
    rows = sort_and_group_boxes(boxes)
    assert len(rows) == 2
    assert float(rows[0][0][:, 0].min()) == 10.0
    assert float(rows[0][1][:, 0].min()) == 180.0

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
    assert res.format_grounded_index().splitlines() == [
        "(60,117) Mã đơn | (240,115) Duyệt",
        "(55,192) DH-01",
    ]


def test_checkbox_classifier_red_stamp_and_handwriting_heuristics() -> None:
    mat_img = np.full((260, 500, 3), 255, dtype=np.uint8)
    _draw_marked_checkbox(mat_img, 360, 40, 24, "V")
    _draw_marked_checkbox(mat_img, 360, 100, 24, "X")
    _draw_marked_checkbox(mat_img, 360, 160, 24, "V")
    marks = detect_checkbox_marks(mat_img)
    assert [m.symbol for m in marks] == ["☑", "☒", "☑"]
    assert detect_checkbox_hint(mat_img, "Bảng đối chiếu")

    blank = np.full((300, 400, 3), 255, dtype=np.uint8)
    assert not detect_checkbox_hint(
        blank,
        "GHI CHÚ VẬN HÀNH\nĐọc đủ cả 4 trang; chỉ áp dụng quy ước có dấu tích.",
    )

    subpx = np.full((200, 300, 3), 255, dtype=np.uint8)
    subpx[40:60, 20:280] = (108, 158, 211)
    assert not detect_red_stamp_hint(subpx)

    stamped = np.full((200, 300, 3), 255, dtype=np.uint8)
    cv2.circle(stamped, (220, 130), 32, (30, 30, 210), 4)
    assert detect_red_stamp_hint(stamped)

    assert not detect_handwritten_hint(blank, "/app/files/doc.png", "Công văn nội bộ")
    assert detect_handwritten_hint(blank, "/app/files/phieu_thu/img1.png", "")
    assert detect_handwritten_hint(blank, "/app/files/scan.png", "Mẫu số 01-TT")


# ---------------------------------------------------------------------------
# 3. Tool schemas, argument validation & HTTP curl -L -X POST hint
# ---------------------------------------------------------------------------


def test_tool_schemas_include_ocr_files_and_gui_scroll_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(TOOL_SCHEMAS) == 8

    # When OCR is explicitly available/included, ocr_files is present
    core_names = {s["function"]["name"] for s in get_tool_schemas("none", include_ocr=True)}
    assert "ocr_files" in core_names
    assert "inspect_pdf" in core_names
    assert "gui_act" not in core_names

    gui_schemas = get_tool_schemas("gui_desktop", include_ocr=True)
    assert len(gui_schemas) == 10
    gui_names = {s["function"]["name"] for s in gui_schemas}
    assert {"ocr_files", "inspect_pdf", "gui_act", "gui_screenshot"} <= gui_names

    # When OCR is disabled/unavailable, get_tool_schemas dynamically omits ocr_files
    reset_ocr_engine_cache()
    monkeypatch.setenv("VNPT_DISABLE_LOCAL_OCR", "1")
    try:
        assert not is_ocr_available()
        no_ocr_names = {s["function"]["name"] for s in get_tool_schemas("none")}
        assert "ocr_files" not in no_ocr_names
        assert len(no_ocr_names) == 7
        no_ocr_gui = {s["function"]["name"] for s in get_tool_schemas("gui_desktop")}
        assert "ocr_files" not in no_ocr_gui
        assert len(no_ocr_gui) == 9
    finally:
        reset_ocr_engine_cache()

    gui_act_schema = next(s for s in GUI_TOOL_SCHEMAS if s["function"]["name"] == "gui_act")
    act_props = gui_act_schema["function"]["parameters"]["properties"]["actions"]["items"]["properties"]
    assert "dx" in act_props and "delta_x" in act_props
    assert set(act_props["direction"]["enum"]) == {"up", "down", "left", "right"}


def test_ocr_files_arg_validation() -> None:
    args, err = _parse_and_validate_args(
        "ocr_files",
        json.dumps({"paths": ["/app/a.pdf", "/app/b.png"], "max_pages_per_pdf": 12}),
    )
    assert err is None and args is not None
    assert args["max_pages_per_pdf"] == 12

    _, err_empty = _parse_and_validate_args("ocr_files", json.dumps({"paths": []}))
    assert err_empty is not None

    _, err_too_many = _parse_and_validate_args(
        "ocr_files",
        json.dumps({"paths": [f"/app/{i}.pdf" for i in range(MAX_OCR_FILES_BATCH + 1)]}),
    )
    assert err_too_many is not None

    _, err_bad_pages = _parse_and_validate_args(
        "ocr_files",
        json.dumps({"paths": ["/app/a.pdf"], "max_pages_per_pdf": MAX_OCR_MAX_PAGES_PER_PDF + 1}),
    )
    assert err_bad_pages is not None

    _, err_bool_pages = _parse_and_validate_args(
        "ocr_files",
        json.dumps({"paths": ["/app/a.pdf"], "max_pages_per_pdf": True}),
    )
    assert err_bool_pages is not None

    _, err_unknown = _parse_and_validate_args(
        "ocr_files",
        json.dumps({"paths": ["/app/a.pdf"], "dpi": 150}),
    )
    assert err_unknown is not None


def test_curl_redirect_post_warning_and_run_shell_integration() -> None:
    # Direct curl -L -X POST (the exact b0004 d1.dieu-chinh-ton-kho.s0101 trap)
    w1 = _curl_redirect_post_warning(
        'curl -s -b "session=abc" -L -X POST "http://shop.local:8080/erp" --data-urlencode "m=ton-kho"'
    )
    assert w1 is not None and "302/303" in w1

    # Python subprocess.run(['curl', ..., '-L', '-X', 'POST', ...])
    w2 = _curl_redirect_post_warning(
        "python3 -c \"subprocess.run(['curl', '-s', '-L', '-X', 'POST', 'http://shop.local:8080/erp'])\""
    )
    assert w2 is not None

    # Safe variants must NOT trigger warning
    assert _curl_redirect_post_warning("curl -s -L -d 'm=ton-kho' http://shop.local:8080/erp") is None
    assert _curl_redirect_post_warning("curl -i -X POST -d 'm=ton-kho' http://shop.local:8080/erp") is None
    assert _curl_redirect_post_warning("ls -la /app/files") is None

    env = _MockEnv(exec_stdout="<h1>Không tìm thấy</h1>")
    executor = ToolExecutor(env)  # type: ignore[arg-type]
    res = asyncio.run(
        executor.execute(
            "run_shell",
            json.dumps({"command": "curl -sL -X POST http://shop.local:8080/erp -d 'm=ton-kho'"}),
        )
    )
    assert not res.is_error
    assert "Do NOT combine 'curl -L' with '-X POST'" in res.text


def test_ocr_files_when_engine_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_ocr_engine_cache()
    monkeypatch.setenv("VNPT_DISABLE_LOCAL_OCR", "1")
    try:
        env = _MockEnv()
        executor = ToolExecutor(env)  # type: ignore[arg-type]
        res = asyncio.run(executor.execute("ocr_files", json.dumps({"paths": ["/app/a.png"]})))
        assert res.is_error
        assert "unavailable" in res.text.lower()
    finally:
        reset_ocr_engine_cache()


# ---------------------------------------------------------------------------
# 4. Real-fixture end-to-end offline CPU OCR tests (0 VLM tokens)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_ocr_engine_lock_free_parallel_thread_safety() -> None:
    pil = Image.new("RGB", (520, 120), (255, 255, 255))
    dr = ImageDraw.Draw(pil)
    dr.text((20, 35), "PO-2100 Total 76.000.000", fill=(0, 0, 0))
    bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    _draw_marked_checkbox(bgr, 440, 35, 24, "V")

    eng = get_ocr_engine()
    assert eng is not None
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(lambda _: eng.ocr_bgr(bgr, source_label="par.png"), range(3)))

    assert all(r.checkbox_count == 1 and "☑" in r.full_text for r in results)
    assert results[0].full_text == results[1].full_text == results[2].full_text


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_inspect_pdf_auto_offline_ocr_all_pages_zero_vlm_tokens(tmp_path: Path) -> None:
    # Build a synthetic 8-page image-only PDF (exceeds default pages='1-6')
    pdf_path = tmp_path / "scanned_8p.pdf"
    imgs: list[Image.Image] = []
    for i in range(1, 9):
        im = Image.new("RGB", (620, 150), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.text((20, 45), f"Document Page {i} code DOC-2026-00{i}", fill=(0, 0, 0))
        if i == 3:
            bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
            _draw_marked_checkbox(bgr, 520, 45, 24, "V")
            cv2.circle(bgr, (565, 110), 22, (25, 25, 210), 3)  # crimson red stamp
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        imgs.append(im)
    imgs[0].save(pdf_path, save_all=True, append_images=imgs[1:], resolution=150.0)

    # Mock container Step 1 reporting 8 scanned pages (0 extractable text)
    step1_payload = json.dumps(
        {
            "ok": True,
            "size": pdf_path.stat().st_size,
            "total_pages": 8,
            "requested_pages": [1, 2, 3, 4, 5, 6],
            "truncated_text_pages": 0,
            "page_texts": {str(i): "" for i in range(1, 7)},
            "page_chars": {str(i): 0 for i in range(1, 7)},
            "scanned_pages": [1, 2, 3, 4, 5, 6],
            "render_pages": [1, 2, 3, 4, 5, 6],
            "omitted_render_pages": [],
            "extractor": "pdftotext",
            "has_pdftoppm": True,
            "has_fitz": False,
        }
    )
    env = _MockEnv(files={"/app/files/scanned_8p.pdf": pdf_path}, exec_stdout=step1_payload)
    executor = ToolExecutor(env)  # type: ignore[arg-type]

    # Omit 'pages' -> auto-expands to ALL 8 pages via offline CPU OCR at 0 VLM tokens!
    res = asyncio.run(executor.execute("inspect_pdf", json.dumps({"path": "/app/files/scanned_8p.pdf"})))
    assert not res.is_error
    assert res.image_data_uri is None  # 0 VLM tokens!
    assert "offline_cpu_ocr" in res.text
    assert "Page 1" in res.text and "Page 8" in res.text
    assert "DOC-2026-008" in res.text
    assert "☑" in res.text
    assert "RED_STAMP" in res.text
    # Only 1 container exec (Step 1); no Step 2 pdftoppm exec needed!
    assert len(env.exec_calls) == 1


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_inspect_pdf_real_scanned_cong_van_and_force_render_escape_hatch(tmp_path: Path) -> None:
    import pypdfium2 as pdfium

    src_pdf = PUBLIC_TASKS / "d4.trich-cong-van.s0100/environment/files/cong_van.pdf"
    if not src_pdf.exists():
        pytest.skip("Public task fixture cong_van.pdf missing")

    one_page_pdf = tmp_path / "cong_van_p1.pdf"
    src_doc = pdfium.PdfDocument(str(src_pdf))
    dst_doc = pdfium.PdfDocument.new()
    dst_doc.import_pages(src_doc, [0])
    dst_doc.save(str(one_page_pdf))
    dst_doc.close()
    src_doc.close()

    # Render PNG for force_render Step 2 verification
    rendered_png = tmp_path / "rendered_p1.png"
    bmp_doc = pdfium.PdfDocument(str(one_page_pdf))
    bmp_doc[0].render(scale=130 / 72.0).to_pil().save(rendered_png)
    bmp_doc.close()

    step1_payload = json.dumps(
        {
            "ok": True,
            "size": one_page_pdf.stat().st_size,
            "total_pages": 1,
            "requested_pages": [1],
            "truncated_text_pages": 0,
            "page_texts": {"1": ""},
            "page_chars": {"1": 0},
            "scanned_pages": [1],
            "render_pages": [1],
            "omitted_render_pages": [],
            "extractor": "pdftotext",
            "has_pdftoppm": True,
            "has_fitz": False,
        }
    )

    # 1) Default inspect_pdf -> offline CPU OCR (0 VLM tokens)
    env = _MockEnv(files={"/app/files/cong_van.pdf": one_page_pdf}, exec_stdout=step1_payload)
    executor = ToolExecutor(env)  # type: ignore[arg-type]
    res = asyncio.run(executor.execute("inspect_pdf", json.dumps({"path": "/app/files/cong_van.pdf"})))
    assert not res.is_error
    assert res.image_data_uri is None
    assert "200/CV-VP" in res.text
    assert "TRIỂN KHAI QUY CHẾ CHI TIÊU NỘI BỘ" in res.text.upper()

    # 2) force_render=True -> bypasses offline OCR and renders visual contact sheet
    def _force_render_exec(cmd: str, _timeout: int | None) -> _FakeExecResult:
        if "PDF_PARAMS_B64" in cmd:
            return _FakeExecResult(stdout=step1_payload)
        if "PDF_RENDER_B64" in cmd:
            return _FakeExecResult(stdout=json.dumps({"tmp_dir": "/tmp/fake", "files": {"1": "/tmp/fake/p1.png"}, "errors": []}))
        return _FakeExecResult(stdout="")

    env_fr = _MockEnv(
        files={"/app/files/cong_van.pdf": one_page_pdf, "/tmp/fake/p1.png": rendered_png},
        exec_handler=_force_render_exec,
    )
    exec_fr = ToolExecutor(env_fr)  # type: ignore[arg-type]
    res_fr = asyncio.run(
        exec_fr.execute(
            "inspect_pdf",
            json.dumps({"path": "/app/files/cong_van.pdf", "pages": "1", "force_render": True}),
        )
    )
    assert not res_fr.is_error
    assert res_fr.image_data_uri is not None
    assert "rendered_contact_sheet" in res_fr.text


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_ocr_files_mixed_real_fixtures_batch(tmp_path: Path) -> None:
    import pypdfium2 as pdfium

    src_pdf = PUBLIC_TASKS / "d4.trich-cong-van.s0100/environment/files/cong_van.pdf"
    receipt = PUBLIC_TASKS / "d4.tim-hoa-don.s0100/environment/files/hoa_don/HD_11037.png"
    checkbox_tbl = PUBLIC_TASKS / "d3.ra-soat-du-lieu-ca-nhan.s0100/environment/chia_se/tai_chinh/tl_100_42.png"
    handwritten = PUBLIC_TASKS / "d4.hoa-don-viet-tay.s0100/environment/files/phieu_thu/IMG_20260120_3774.png"
    if not (src_pdf.exists() and receipt.exists() and checkbox_tbl.exists() and handwritten.exists()):
        pytest.skip("Public task fixtures missing")

    one_page_pdf = tmp_path / "cong_van_p1.pdf"
    src_doc = pdfium.PdfDocument(str(src_pdf))
    dst_doc = pdfium.PdfDocument.new()
    dst_doc.import_pages(src_doc, [0])
    dst_doc.save(str(one_page_pdf))
    dst_doc.close()
    src_doc.close()

    env = _MockEnv(
        files={
            "/app/files/cong_van.pdf": one_page_pdf,
            "/app/files/hoa_don/HD_11037.png": receipt,
            "/app/chia_se/tai_chinh/tl_100_42.png": checkbox_tbl,
            "/app/files/phieu_thu/IMG_20260120_3774.png": handwritten,
        }
    )
    executor = ToolExecutor(env)  # type: ignore[arg-type]
    res = asyncio.run(
        executor.execute(
            "ocr_files",
            json.dumps(
                {
                    "paths": [
                        "/app/files/cong_van.pdf",
                        "/app/files/hoa_don/HD_11037.png",
                        "/app/chia_se/tai_chinh/tl_100_42.png",
                        "/app/files/phieu_thu/IMG_20260120_3774.png",
                        "/app/files/missing.png",
                    ],
                    "max_pages_per_pdf": 5,
                }
            ),
        )
    )
    assert not res.is_error
    assert res.image_data_uri is None  # 0 VLM tokens!
    assert len(res.text) <= OCR_COMPACT_INDEX_MAX_CHARS
    assert "4/5 files OK" in res.text
    assert "/tmp/ocr_batch_1.json" in res.text
    assert "/tmp/ocr_batch_1.txt" in res.text
    assert "HANDWRITTEN" in res.text
    assert "view_image ONLY on handwritten forms" in res.text
    assert "missing.png" in res.text and "ERROR" in res.text

    # Full structured OCR dump uploaded to /tmp/ocr_batch_1.json and .txt
    assert "/tmp/ocr_batch_1.json" in env.uploaded_files
    assert "/tmp/ocr_batch_1.txt" in env.uploaded_files
    dump = json.loads(env.uploaded_files["/tmp/ocr_batch_1.json"].decode("utf-8"))
    assert len(dump) == 5
    by_path = {entry["path"]: entry for entry in dump}
    assert "200/CV-VP" in by_path["/app/files/cong_van.pdf"]["pages"][0]["text"]
    rec_text = by_path["/app/files/hoa_don/HD_11037.png"]["pages"][0]["text"]
    assert "CỬA HÀNG TIỆN LỢI PHÚC LÂM" in rec_text.upper()
    assert "2,066,000" in rec_text
    cb_page = by_path["/app/chia_se/tai_chinh/tl_100_42.png"]["pages"][0]
    assert "Hoàng Thu Thảo" in cb_page["text"]
    assert "0306888096" in cb_page["text"]
    assert isinstance(cb_page["checkboxes"], int)
    hw_page = by_path["/app/files/phieu_thu/IMG_20260120_3774.png"]["pages"][0]
    assert hw_page["handwritten"] is True
    assert by_path["/app/files/missing.png"]["pages"] == []
    assert by_path["/app/files/missing.png"].get("error")

    txt_dump = env.uploaded_files["/tmp/ocr_batch_1.txt"].decode("utf-8")
    assert "200/CV-VP" in txt_dump and "2,066,000" in txt_dump


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_ocr_files_single_small_image_returns_inline() -> None:
    receipt = PUBLIC_TASKS / "d4.tim-hoa-don.s0100/environment/files/hoa_don/HD_11037.png"
    if not receipt.exists():
        pytest.skip("Public task fixture HD_11037.png missing")

    env = _MockEnv(files={"/app/files/hoa_don/HD_11037.png": receipt})
    executor = ToolExecutor(env)  # type: ignore[arg-type]
    res = asyncio.run(
        executor.execute("ocr_files", json.dumps({"paths": ["/app/files/hoa_don/HD_11037.png"]}))
    )
    assert not res.is_error
    assert res.image_data_uri is None
    # Single small file (<= 3,500 chars) stays inline with zero /tmp dump uploads
    assert env.uploaded_files == {}
    assert "CỬA HÀNG TIỆN LỢI PHÚC LÂM" in res.text.upper()
    assert "2,066,000" in res.text


def test_inspect_pdf_large_ocr_spills_to_tmp_json_and_txt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_pdf = tmp_path / "big_scan.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    # Mock ocr_pdf_async to return > 3,500 chars across 3 pages without waiting on ONNX
    long_page = "Điều khoản thanh toán hợp đồng mua bán hàng hóa. " * 40  # ~2,000 chars/page

    async def _fake_ocr_pdf_async(*args: Any, **kwargs: Any) -> tuple[int, list[tuple[int, OCRResult]]]:
        pages_out = [
            (
                i,
                OCRResult(
                    lines=[],
                    rows=[f"Trang {i}: {long_page}"],
                    full_text=f"Trang {i}: {long_page}",
                    box_count=10,
                    det_s=0.1,
                    rec_s=0.2,
                    has_checkbox_hint=(i == 2),
                    is_handwritten_hint=False,
                    image_size=(800, 1100),
                    checkbox_count=(2 if i == 2 else 0),
                    has_red_stamp_hint=(i == 3),
                ),
            )
            for i in (1, 2, 3)
        ]
        return 3, pages_out

    monkeypatch.setattr("harness.tools.get_ocr_engine", lambda: object())
    monkeypatch.setattr("harness.tools.ocr_pdf_async", _fake_ocr_pdf_async)

    step1_payload = json.dumps(
        {
            "ok": True,
            "size": 1000,
            "total_pages": 3,
            "requested_pages": [1, 2, 3],
            "truncated_text_pages": 0,
            "page_texts": {"1": "", "2": "", "3": ""},
            "page_chars": {"1": 0, "2": 0, "3": 0},
            "scanned_pages": [1, 2, 3],
            "render_pages": [1, 2, 3],
            "omitted_render_pages": [],
            "extractor": "pdftotext",
            "has_pdftoppm": True,
            "has_fitz": False,
        }
    )
    env = _MockEnv(files={"/app/files/big_scan.pdf": dummy_pdf}, exec_stdout=step1_payload)
    executor = ToolExecutor(env)  # type: ignore[arg-type]
    res = asyncio.run(executor.execute("inspect_pdf", json.dumps({"path": "/app/files/big_scan.pdf"})))
    assert not res.is_error
    assert res.image_data_uri is None
    assert len(res.text) <= OCR_COMPACT_INDEX_MAX_CHARS
    assert "/tmp/ocr_batch_1.json" in res.text
    assert "/tmp/ocr_batch_1.txt" in res.text
    assert "checkboxes=2" in res.text and "RED_STAMP" in res.text

    dump = json.loads(env.uploaded_files["/tmp/ocr_batch_1.json"].decode("utf-8"))
    assert len(dump) == 1
    assert dump[0]["path"] == "/app/files/big_scan.pdf"
    assert len(dump[0]["pages"]) == 3
    assert sum(len(p["text"]) for p in dump[0]["pages"]) > OCR_INLINE_MAX_CHARS
    assert dump[0]["pages"][1]["checkboxes"] == 2
    assert dump[0]["pages"][2]["red_stamp"] is True


@pytest.mark.skipif(not HAS_MODELS, reason="Offline OCR ONNX models not staged")
def test_inspect_pdf_batch_auto_offline_ocr(tmp_path: Path) -> None:
    pdf_a = tmp_path / "a.pdf"
    pdf_b = tmp_path / "b.pdf"
    for p, txt in [(pdf_a, "Report Alpha 2026-A"), (pdf_b, "Report Beta 2026-B")]:
        im = Image.new("RGB", (520, 120), (255, 255, 255))
        ImageDraw.Draw(im).text((20, 40), txt, fill=(0, 0, 0))
        im.save(p, resolution=150.0)

    batch_payload = json.dumps(
        {
            "docs": [
                {
                    "idx": 0,
                    "path": "/app/a.pdf",
                    "ok": True,
                    "size": pdf_a.stat().st_size,
                    "total_pages": 1,
                    "requested_pages": [1],
                    "page_texts": {"1": ""},
                    "page_chars": {"1": 0},
                    "scanned_pages": [1],
                    "extractor": "pdftotext",
                },
                {
                    "idx": 1,
                    "path": "/app/b.pdf",
                    "ok": True,
                    "size": pdf_b.stat().st_size,
                    "total_pages": 1,
                    "requested_pages": [1],
                    "page_texts": {"1": ""},
                    "page_chars": {"1": 0},
                    "scanned_pages": [1],
                    "extractor": "pdftotext",
                },
            ],
            "render_queue": [
                {"idx": 0, "path": "/app/a.pdf", "page": 1},
                {"idx": 1, "path": "/app/b.pdf", "page": 1},
            ],
            "omitted_render": [],
            "has_pdftoppm": True,
            "has_fitz": False,
        }
    )
    env = _MockEnv(files={"/app/a.pdf": pdf_a, "/app/b.pdf": pdf_b}, exec_stdout=batch_payload)
    executor = ToolExecutor(env)  # type: ignore[arg-type]
    res = asyncio.run(
        executor.execute("inspect_pdf", json.dumps({"paths": ["/app/a.pdf", "/app/b.pdf"]}))
    )
    assert not res.is_error
    assert res.image_data_uri is None  # 0 VLM tokens!
    assert len(res.text) <= OCR_COMPACT_INDEX_MAX_CHARS
    assert "/tmp/ocr_batch_1.json" in res.text
    assert "offline_cpu_ocr" in res.text
    assert len(env.exec_calls) == 1

    dump = json.loads(env.uploaded_files["/tmp/ocr_batch_1.json"].decode("utf-8"))
    by_path = {entry["path"]: entry for entry in dump}
    assert "2026-A" in by_path["/app/a.pdf"]["pages"][0]["text"]
    assert "2026-B" in by_path["/app/b.pdf"]["pages"][0]["text"]
