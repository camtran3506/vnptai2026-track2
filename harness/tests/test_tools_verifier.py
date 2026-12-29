"""Comprehensive unit tests for Phase 2A tools, probe, helpers_bundle, and Layer-1 verifier."""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from harness.helpers_bundle import (
    KIT_HELPERS_CONTAINER_PATH,
    KIT_HELPERS_SOURCE,
)
from harness.ocr import REQUIRED_MODEL_FILES, is_ocr_available, reset_ocr_engine_cache
from harness.probe import EnvProbe, SESSION_COOKIE_WARNING, probe_environment
from harness.tools import (
    IMAGE_TRANSCRIBE_REMINDER,
    MAX_PDF_BATCH_FILES,
    MAX_PDF_BATCH_TILES,
    ToolExecutor,
    _auto_crop_ink_bands,
    _build_contact_sheet,
    _detect_email_send_targets,
    _grid_dims,
    _parse_and_validate_args,
    _parse_page_spec,
    _trim_blank_margins,
    collect_critic_evidence,
    get_tool_schemas,
    normalize_container_path,
    verify_expected_outputs,
)


class _FakeExecResult:
    def __init__(self, stdout: str = "", stderr: str = "", return_code: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.return_code = return_code


class _LocalHostEnv:
    """Runs python3/bash commands directly on host with path remapping /app -> tmp_root/app."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.app_dir = root / "app"
        self.tmp_dir = root / "tmp"
        self.app_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.uploaded: dict[str, bytes] = {}
        self.exec_calls: list[str] = []

    def _map_path(self, container_path: str) -> Path:
        if container_path == "/app" or container_path.startswith("/app/"):
            rel = container_path[len("/app"):].lstrip("/")
            return self.app_dir / rel if rel else self.app_dir
        if container_path == "/tmp" or container_path.startswith("/tmp/"):
            rel = container_path[len("/tmp"):].lstrip("/")
            return self.tmp_dir / rel if rel else self.tmp_dir
        return Path(container_path)

    async def exec(self, command: str, timeout_sec: int | None = None, **kwargs: Any) -> _FakeExecResult:
        import base64
        import re

        self.exec_calls.append(command)
        # Remap /app/ paths inside base64 JSON configs (e.g. VERIFY_CFG_B64=...) for host test execution
        def _remap_b64(match: re.Match[str]) -> str:
            prefix, b64_val = match.group(1), match.group(2)
            try:
                decoded = base64.b64decode(b64_val).decode("utf-8")
                remapped = decoded.replace("/app/", f"{self.app_dir}/")
                return prefix + base64.b64encode(remapped.encode("utf-8")).decode("ascii")
            except Exception:
                return match.group(0)

        mapped = re.sub(r"(VERIFY_CFG_B64=)'?([A-Za-z0-9+/=]+)'?", _remap_b64, command)
        mapped = mapped.replace("/app/", f"{self.app_dir}/").replace("'/app'", f"'{self.app_dir}'")
        mapped = mapped.replace("/tmp/work", f"{self.tmp_dir}/work")
        mapped = mapped.replace("'/tmp/solve.py'", f"'{self.tmp_dir}/solve.py'")
        mapped = mapped.replace("'/tmp/facts.md'", f"'{self.tmp_dir}/facts.md'")
        mapped = mapped.replace("'/tmp/pre_state.json'", f"'{self.tmp_dir}/pre_state.json'")
        proc = subprocess.run(
            ["bash", "-c", mapped],
            capture_output=True,
            text=True,
            timeout=timeout_sec or 30,
        )
        return _FakeExecResult(stdout=proc.stdout, stderr=proc.stderr, return_code=proc.returncode)

    async def download_file(self, source_path: str, target_path: str | Path) -> None:
        src = self._map_path(source_path)
        if not src.exists():
            raise FileNotFoundError(source_path)
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    async def upload_file(self, source_path: str | Path, target_path: str) -> None:
        raw = Path(source_path).read_bytes()
        self.uploaded[target_path] = raw
        dst = self._map_path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)


def _create_minimal_xlsx(path: Path, sheet_name: str, rows: list[list[Any]]) -> None:
    """Write a minimal valid OOXML .xlsx file using stdlib zipfile."""
    sheet_rows_xml: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cells: list[str] = []
        for c_idx, val in enumerate(row):
            col = chr(ord("A") + c_idx)
            ref = f"{col}{r_idx}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            elif isinstance(val, str) and val.startswith("="):
                cells.append(f'<c r="{ref}"><f>{val[1:]}</f></c>')
            elif isinstance(val, str) and val.startswith("#"):
                cells.append(f'<c r="{ref}" t="e"><v>{val}</v></c>')
            else:
                esc = (
                    str(val)
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{esc}</t></is></c>')
        sheet_rows_xml.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets>'
            "</workbook>",
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(sheet_rows_xml)}</sheetData>'
            "</worksheet>",
        )


# ---------------------------------------------------------------------------
# 1. OCR availability & dynamic schema gating
# ---------------------------------------------------------------------------


def test_is_ocr_available_tracks_models_and_disable_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_ocr_engine_cache()
    mdir = tmp_path / "models"
    mdir.mkdir()
    for fname in REQUIRED_MODEL_FILES:
        (mdir / fname).write_bytes(b"ok")

    monkeypatch.setenv("VNPT_OCR_MODELS_DIR", str(mdir))
    monkeypatch.delenv("VNPT_DISABLE_LOCAL_OCR", raising=False)
    monkeypatch.delenv("ST_OSV_DISABLE_LOCAL_OCR", raising=False)
    assert is_ocr_available() is True
    assert "ocr_files" in {s["function"]["name"] for s in get_tool_schemas("none")}

    # Missing one model file -> unavailable -> omitted from tool schemas
    (mdir / "vocab.txt").unlink()
    monkeypatch.setenv("ST_OSV_OCR_MODELS_DIR", str(tmp_path / "nope"))
    # Also mock resolve_ocr_models_dir to avoid picking up host repo st_osv/ocr_models
    monkeypatch.setattr("harness.ocr.resolve_ocr_models_dir", lambda: None)
    assert is_ocr_available() is False
    assert "ocr_files" not in {s["function"]["name"] for s in get_tool_schemas("none")}
    reset_ocr_engine_cache()


# ---------------------------------------------------------------------------
# 2. helpers_bundle.py pure-stdlib module execution
# ---------------------------------------------------------------------------


def test_helpers_bundle_stdlib_functions(tmp_path: Path) -> None:
    mod_path = tmp_path / "kit_helpers.py"
    mod_path.write_text(KIT_HELPERS_SOURCE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("kit_helpers_test", mod_path)
    assert spec and spec.loader
    kh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kh)

    # HTML form + table + pagination extraction (including single quotes!)
    sample_html = """
    <html><body>
      <table><tr><th>SKU</th><th>Qty</th></tr><tr><td>SP-01</td><td>12</td></tr></table>
      <form action='/erp/submit' method='post'>
        <input type='hidden' name='csrf' value='tok123'/>
        <input type='text' name='sku' required/>
        <select name='action'><option value='approve' selected>OK</option></select>
      </form>
      <nav>
        <a href='/erp/list?page=2'>2</a>
        <a href="/erp/list?page=3">Tiếp</a>
      </nav>
    </body></html>
    """
    parsed = kh.parse_html(sample_html, base_url="http://shop.local:8080/erp/list")
    assert parsed["tables"][0]["headers"] == ["SKU", "Qty"]
    assert parsed["tables"][0]["rows"] == [["SP-01", "12"]]
    assert len(parsed["forms"]) == 1
    assert parsed["forms"][0]["resolved_action"] == "http://shop.local:8080/erp/submit"
    assert parsed["forms"][0]["default_body"] == {"csrf": "tok123", "sku": "", "action": "approve"}
    assert parsed["pagination_links"] == [
        "http://shop.local:8080/erp/list?page=2",
        "http://shop.local:8080/erp/list?page=3",
    ]
    assert kh.extract_pagination_links(sample_html, "http://shop.local:8080/erp/list") == parsed["pagination_links"]

    # Date parsing (DD/MM/YYYY, ISO, Vietnamese prose)
    assert kh.parse_date("21/08/2026") == dt.date(2026, 8, 21)
    assert kh.parse_date("2026-09-07T10:20:30+07:00") == dt.date(2026, 9, 7)
    assert kh.parse_date("ngày 27 tháng 02 năm 2025") == dt.date(2025, 2, 27)
    assert kh.parse_date("21/08/2026") < kh.parse_date("07/09/2026")

    # Sparse OOXML read + write
    xlsx = tmp_path / "book.xlsx"
    _create_minimal_xlsx(xlsx, "Tong hop", [["Cửa hàng", "Tổng tiền"], ["Quán A", 100000]])
    data = kh.read_xlsx(xlsx)
    assert data["Tong hop"][1] == ["Quán A", 100000]
    out_xlsx = tmp_path / "book_out.xlsx"
    res = kh.write_xlsx_cells(xlsx, out_xlsx, "Tong hop", {"B2": 250000}, recalc=False)
    assert res["updated"] == 1
    assert kh.read_xlsx(out_xlsx, "Tong hop")[1] == ["Quán A", 250000]

    # Vietnamese encoding detection & mojibake
    utf8_bytes = "Công ty TNHH Ánh Dương".encode("utf-8")
    assert kh.detect_vietnamese_encoding(utf8_bytes)["encoding"] == "utf-8"
    tcvn3_bytes = bytes([0x43, 0xAB, 0x6E, 0x67, 0x20, 0x68, 0xDF, 0xB8])  # Công hòá
    txt_tcvn, enc_tcvn = kh.decode_vietnamese_bytes(tcvn3_bytes)
    assert enc_tcvn == "tcvn3" and "ô" in txt_tcvn
    assert not kh.check_mojibake("CÃ´ng ty")["ok"]
    assert kh.check_mojibake("Công ty")["ok"]


# ---------------------------------------------------------------------------
# 3. Smart Probe: helpers deploy, cookie warning, readonly snapshot, numbered series
# ---------------------------------------------------------------------------


def test_probe_deploys_helpers_warns_cookie_and_snapshots_readonly(tmp_path: Path) -> None:
    env = _LocalHostEnv(tmp_path)
    (env.app_dir / ".session").write_text("session=abc123\n", encoding="utf-8")
    fdir = env.app_dir / "files"
    fdir.mkdir(parents=True)
    for i in range(1, 5):
        (fdir / f"phieu_kiem_tra_dich_vu_{i:02d}.pdf").write_bytes(f"pdf-{i}".encode())
    (fdir / "quy_che.txt").write_text("rule 1", encoding="utf-8")

    probe = asyncio.run(probe_environment(env))  # type: ignore[arg-type]
    assert isinstance(probe, EnvProbe)
    assert probe.has_session_cookie is True
    assert SESSION_COOKIE_WARNING in probe.summary_text
    assert probe.helpers_path == KIT_HELPERS_CONTAINER_PATH
    assert KIT_HELPERS_CONTAINER_PATH in env.uploaded
    assert "kit_helpers" in probe.summary_text
    # Check readonly snapshot captured files with sha256
    assert len(probe.readonly_snapshot) == 5
    # Check numbered series detected
    series_keys = list(probe.numbered_series.keys())
    assert any("phieu_kiem_tra_dich_vu_*.pdf" in k for k in series_keys)
    series_paths = next(v for k, v in probe.numbered_series.items() if "phieu_kiem_tra_dich_vu_*.pdf" in k)
    assert len(series_paths) == 4


# ---------------------------------------------------------------------------
# 4. Path quoting normalization, PDF view_image, ink-band auto-crop, 16-tile contact sheets
# ---------------------------------------------------------------------------


def test_path_quoting_normalization() -> None:
    assert normalize_container_path('"/app/files/a.png"') == "/app/files/a.png"
    assert normalize_container_path('\"/app/files/a.png\"') == "/app/files/a.png"
    assert normalize_container_path("  '/app/files/b.pdf'  ") == "/app/files/b.pdf"
    assert normalize_container_path('"\'/app/files/c.txt\'"') == "/app/files/c.txt"

    args, err = _parse_and_validate_args("read_file", json.dumps({"path": '"/app/files/a.txt"'}))
    assert err is None and args is not None and args["path"] == "/app/files/a.txt"

    args2, err2 = _parse_and_validate_args(
        "inspect_pdf",
        json.dumps({"paths": ['"/app/files/1.pdf"', "'/app/files/2.pdf'"], "page_filter": "1,last"}),
    )
    assert err2 is None and args2 is not None
    assert args2["paths"] == ["/app/files/1.pdf", "/app/files/2.pdf"]
    assert args2["page_filter"] == "1,last"


def test_view_image_accepts_pdf_and_auto_bands_and_emits_transcribe_reminder(tmp_path: Path) -> None:
    env = _LocalHostEnv(tmp_path)
    fdir = env.app_dir / "files"
    fdir.mkdir(parents=True)

    # Create a 2-page PDF
    pdf_path = fdir / "sample.pdf"
    p1 = Image.new("RGB", (600, 300), (245, 240, 230))
    ImageDraw.Draw(p1).text((40, 40), "PAGE 1 HEADER", fill=(10, 10, 10))
    p2 = Image.new("RGB", (600, 300), (245, 240, 230))
    ImageDraw.Draw(p2).text((40, 40), "PAGE 2 APPROVAL", fill=(10, 10, 10))
    p1.save(pdf_path, save_all=True, append_images=[p2], resolution=150.0)

    # Create a receipt PNG with distinct horizontal text bands
    img_path = fdir / "receipt.png"
    im = Image.new("RGB", (900, 500), (250, 248, 244))
    dr = ImageDraw.Draw(im)
    for y, txt in [(60, "PHIEU THU 0480"), (160, "Nguoi nop: Tran Van Minh"), (280, "So tien: 110.000 d"), (380, "Mot tram muoi nghin dong")]:
        dr.rectangle([80, y, 760, y + 18], fill=(25, 40, 140))
        dr.text((80, y), txt, fill=(25, 40, 140))
    im.save(img_path)

    executor = ToolExecutor(env)  # type: ignore[arg-type]

    # 1) view_image on .pdf with quoted path + pages='last'
    res_pdf = asyncio.run(
        executor.execute("view_image", json.dumps({"path": '"/app/files/sample.pdf"', "pages": "last"}))
    )
    assert not res_pdf.is_error
    assert res_pdf.image_data_uri is not None
    assert res_pdf.needs_transcribe is True
    assert IMAGE_TRANSCRIBE_REMINDER.strip() in res_pdf.text
    assert "#page=2/2" in res_pdf.text
    assert "/app/files/sample.pdf" in executor.inspected_files

    # 2) view_image with auto_bands=True
    res_bands = asyncio.run(
        executor.execute("view_image", json.dumps({"path": "/app/files/receipt.png", "auto_bands": True}))
    )
    assert not res_bands.is_error
    assert res_bands.image_data_uri is not None
    assert res_bands.needs_transcribe is True
    assert "auto_bands=" in res_bands.text
    assert IMAGE_TRANSCRIBE_REMINDER.strip() in res_bands.text
    assert "/app/files/receipt.png" in executor.inspected_files

    # Direct helper checks
    banded_img, boxes = _auto_crop_ink_bands(im)
    assert len(boxes) >= 3
    assert banded_img.width >= 400


def test_parse_page_spec_and_16_tile_margin_trimmed_contact_sheet() -> None:
    assert _parse_page_spec("last", total_pages=5) == [5]
    assert _parse_page_spec("1,last", total_pages=5) == [1, 5]
    assert _parse_page_spec("all", total_pages=4) == [1, 2, 3, 4]
    assert _grid_dims(16) == (4, 4)
    assert MAX_PDF_BATCH_FILES == 16 and MAX_PDF_BATCH_TILES == 16

    # Beige-bordered page gets trimmed before tiling
    beige = Image.new("RGB", (600, 800), (244, 240, 232))
    ImageDraw.Draw(beige).rectangle([40, 40, 560, 180], outline=(30, 30, 30), width=3)
    trimmed = _trim_blank_margins(beige)
    assert trimmed.height < 260  # bottom 600px of beige margin removed!

    tiles = [(f"doc_{i:02d}:P5", beige) for i in range(1, 17)]
    sheet = _build_contact_sheet(tiles, max_side=1600, trim_margins=True)
    assert sheet.width <= 1600 and sheet.height <= 1600


# ---------------------------------------------------------------------------
# 5. Hard duplicate-email guard in run_shell
# ---------------------------------------------------------------------------


def test_duplicate_email_guard_blocks_second_send_and_allows_override(tmp_path: Path) -> None:
    env = _LocalHostEnv(tmp_path)
    executor = ToolExecutor(env)  # type: ignore[arg-type]

    # GET inbox must never be flagged as a send
    is_send_get, _ = _detect_email_send_targets("curl -s http://mail.local:8080/inbox")
    assert not is_send_get

    # 1st send to alice@co.vn succeeds
    cmd1 = (
        "echo 'HTTP/1.1 200 OK' # curl -s -X POST http://mail.local:8080/send "
        "-d 'to=alice@co.vn&subject=Bao+hanh+SP1&body=OK'"
    )
    r1 = asyncio.run(executor.execute("run_shell", json.dumps({"command": cmd1})))
    assert not r1.is_error
    assert ("alice@co.vn", "bao hanh sp1") in executor.sent_email_targets

    # 2nd "Đính chính" send to same recipient & subject is BLOCKED before executing!
    n_exec_before = len(env.exec_calls)
    cmd2 = (
        "echo 'SHOULD_NOT_RUN' # curl -s -X POST http://mail.local:8080/send "
        "-d 'to=alice@co.vn&subject=Đính chính: Bao hanh SP1&body=Fix'"
    )
    r2 = asyncio.run(executor.execute("run_shell", json.dumps({"command": cmd2})))
    assert r2.is_error
    assert "BLOCKED (duplicate-email guard)" in r2.text
    assert len(env.exec_calls) == n_exec_before

    # Send to a DIFFERENT recipient bob@co.vn is allowed
    cmd3 = (
        "echo 'OK' # curl -s -X POST http://mail.local:8080/send "
        "-d 'to=bob@co.vn&subject=Bao+hanh+SP2&body=OK'"
    )
    r3 = asyncio.run(executor.execute("run_shell", json.dumps({"command": cmd3})))
    assert not r3.is_error

    # Explicit ALLOW_DUPLICATE_EMAIL=1 bypasses the guard
    cmd4 = (
        "ALLOW_DUPLICATE_EMAIL=1 echo 'FORCED' # curl -s -X POST http://mail.local:8080/send "
        "-d 'to=alice@co.vn&subject=Bao+hanh+SP1&body=OK2'"
    )
    r4 = asyncio.run(executor.execute("run_shell", json.dumps({"command": cmd4})))
    assert not r4.is_error


# ---------------------------------------------------------------------------
# 6. Layer-1 deterministic verifier & collect_critic_evidence
# ---------------------------------------------------------------------------


def test_verify_expected_outputs_catches_readonly_stray_mojibake_24h_abs_paths_xlsx_errors_and_series(
    tmp_path: Path,
) -> None:
    env = _LocalHostEnv(tmp_path)
    fdir = env.app_dir / "files"
    odir = env.app_dir / "output"
    fdir.mkdir(parents=True)
    odir.mkdir(parents=True)

    # Snapshot /app/files cleanly
    orig_file = fdir / "quy_che.txt"
    orig_file.write_text("ok", encoding="utf-8")
    orig_sha = hashlib.sha256(orig_file.read_bytes()).hexdigest()
    ro_snap = {f"{env.app_dir}/files/quy_che.txt": orig_sha}
    # Use container path keys as probe produces; in _LocalHostEnv /app/ maps to env.app_dir/
    ro_snap_container = {"/app/files/quy_che.txt": orig_sha}

    # Introduce stray file in /app/files/ (like d1.cap-nhat-gia-hang-loat.s0101 tb_copy.png!)
    (fdir / "tb_copy.png").write_bytes(b"stray")

    # Write answer.json with 24:00 timestamp, absolute path, and mojibake
    bad_ans = {
        "trung_lap": [[f"{env.app_dir}/chia_se/a.pdf", f"{env.app_dir}/chia_se/b.pdf"]],
        "khoang_thieu": [{"dich_vu": "notify", "tu_gio_vn": "2026-04-12 21:00", "den_gio_vn": "2026-04-12 24:00"}],
        "note": "CÃ´ng ty",
    }
    (odir / "answer.json").write_text(json.dumps(bad_ans, ensure_ascii=False), encoding="utf-8")

    # Write XLSX with formula error #REF! and numeric string in amount column
    _create_minimal_xlsx(
        odir / "bang_ke.xlsx",
        "Tong hop",
        [["Cửa hàng", "Tổng tiền"], ["Quán A", "#REF!"], ["Quán B", "1.261.500 đ"]],
    )

    instr = (
        "Ghi /app/output/answer.json (đường dẫn tương đối trong /app/chia_se/) "
        "và /app/output/bang_ke.xlsx."
    )
    series = {
        "/app/files/phieu_kiem_tra_dich_vu_*.pdf": [
            f"/app/files/phieu_kiem_tra_dich_vu_{i:02d}.pdf" for i in range(1, 5)
        ]
    }
    ok, report = asyncio.run(
        verify_expected_outputs(
            env,  # type: ignore[arg-type]
            instr,
            readonly_snapshot=ro_snap_container,
            numbered_series=series,
            inspected_files={"/app/files/phieu_kiem_tra_dich_vu_01.pdf"},
            check_libreoffice_recalc=False,
        )
    )
    assert not ok
    assert "READONLY_STRAY_FILE" in report
    assert "INVALID_TIMESTAMP" in report and "24:00" in report
    assert "ABSOLUTE_PATH_IN_JSON" in report
    assert "MOJIBAKE" in report
    assert "XLSX_FORMULA_ERROR" in report
    assert "XLSX_NUMERIC_STRING" in report
    assert "INCOMPLETE_SERIES_SCAN" in report


def test_collect_critic_evidence_gathers_code_facts_prestate_outputs_and_layer1(tmp_path: Path) -> None:
    env = _LocalHostEnv(tmp_path)
    odir = env.app_dir / "output"
    odir.mkdir(parents=True)
    (env.tmp_dir / "solve.py").write_text("print('solving')\n", encoding="utf-8")
    (env.tmp_dir / "facts.md").write_text("- cutoff: 2026-04-12\n", encoding="utf-8")
    (env.tmp_dir / "pre_state.json").write_text('{"SKU-1": 100}\n', encoding="utf-8")
    (odir / "answer.json").write_text('{"tong_loi": 2}\n', encoding="utf-8")
    _create_minimal_xlsx(odir / "bang_ke.xlsx", "Tong hop", [["Cửa hàng", "Tổng tiền"], ["Quán A", 500000]])

    probe = EnvProbe(
        gui_mode="none",
        has_session_cookie=False,
        has_gui_token=False,
        app_tree="",
        available_tools=[],
        summary_text="",
        readonly_snapshot={},
        numbered_series={
            "/app/files/doc_*.pdf": ["/app/files/doc_01.pdf", "/app/files/doc_02.pdf", "/app/files/doc_03.pdf"]
        },
    )
    ev = asyncio.run(
        collect_critic_evidence(
            env,  # type: ignore[arg-type]
            probe=probe,
            instruction="Ghi /app/output/answer.json và /app/output/bang_ke.xlsx",
            inspected_files={"/app/files/doc_01.pdf"},
        )
    )
    assert ev["layer1_ok"] is True
    assert "print('solving')" in ev["solve_py"]
    assert "cutoff: 2026-04-12" in ev["facts_md"]
    assert '"SKU-1": 100' in ev["pre_state"]
    assert len(ev["output_files"]) == 2
    assert any("tong_loi" in v for v in ev["output_previews"].values())
    assert any("[Sheet: Tong hop]" in v for v in ev["output_previews"].values())
    assert "/app/files/doc_*.pdf" in ev["uninspected_series"]
    assert len(ev["uninspected_series"]["/app/files/doc_*.pdf"]) == 2


def test_helpers_http_post_json_iri_and_run_shell_pythonpath(tmp_path: Path) -> None:
    import urllib.request
    from types import SimpleNamespace
    from unittest.mock import patch

    mod_path = tmp_path / "kit_helpers_http.py"
    mod_path.write_text(KIT_HELPERS_SOURCE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("kit_helpers_http_test", mod_path)
    assert spec and spec.loader
    kh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kh)

    # 1. Vietnamese non-ASCII URL encodes cleanly without UnicodeEncodeError
    norm = kh._normalize_url("http://shop.local:8080/api/v1/từ-chối?ten=Nguyễn Văn A")
    norm.encode("ascii")
    assert "%E1%BB%AB" in norm and "Nguyễn" not in norm

    # 2. http_post auto-encodes JSON for /api/ endpoints & respects explicit Content-Type header
    captured_reqs: list[urllib.request.Request] = []

    class _FakeResp:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"ok":true}'

        def geturl(self):
            return captured_reqs[-1].full_url

    def _fake_urlopen(req, timeout=20):
        _ = timeout
        captured_reqs.append(req)
        return _FakeResp()

    with patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen):
        res_api = kh.http_post("http://shop.local:8080/api/v1/orders", {"sku": "SP-1", "qty": 2})
        assert res_api["status"] == 200
        assert "application/json" in captured_reqs[-1].get_header("Content-type").lower()
        assert json.loads(captured_reqs[-1].data.decode("utf-8")) == {"sku": "SP-1", "qty": 2}

        res_hdr = kh.http_post(
            "http://shop.local:8080/submit",
            {"note": "Đơn hàng"},
            headers={"Content-Type": "application/json"},
        )
        assert res_hdr["status"] == 200
        assert json.loads(captured_reqs[-1].data.decode("utf-8")) == {"note": "Đơn hàng"}

        res_get = kh.http_get("http://shop.local:8080/từ-khóa?q=điện thoại")
        assert res_get["status"] == 200
        captured_reqs[-1].full_url.encode("ascii")

    # 3. _run_shell prepends PYTHONPATH=/tmp/work for Python commands (without breaking non-Python cmds)
    env = _LocalHostEnv(tmp_path)
    executor = ToolExecutor(env)  # type: ignore[arg-type]
    asyncio.run(executor.execute("run_shell", json.dumps({"command": "python3 -c 'import kit_helpers'"})))
    assert env.exec_calls[-1].startswith('export PYTHONPATH="/tmp/work${PYTHONPATH:+:$PYTHONPATH}"\npython3')
    asyncio.run(executor.execute("run_shell", json.dumps({"command": "echo plain"})))
    assert env.exec_calls[-1] == "echo plain"


def test_helpers_detect_encoding_str_and_write_xlsx_invalid_zip(tmp_path: Path) -> None:
    mod_path = tmp_path / "kit_helpers_safe.py"
    mod_path.write_text(KIT_HELPERS_SOURCE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("kit_helpers_safe_test", mod_path)
    assert spec and spec.loader
    kh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kh)

    # Already-decoded str no longer crashes with TypeError
    assert kh.detect_vietnamese_encoding("Tiếng Việt có dấu")["encoding"] == "utf-8"
    assert kh.detect_vietnamese_encoding("Chuoi khong co dau")["encoding"] == "utf-8"
    assert kh.detect_vietnamese_encoding("Co\u0302ng ty")["encoding"] == "utf-8"
    assert kh.detect_vietnamese_encoding("a\u00f8 o\u00fb \u00f1 \u00f6")["encoding"] == "vni"

    # Non-zip or zip missing xl/workbook.xml raises clear ValueError
    not_zip = tmp_path / "broken.xlsx"
    not_zip.write_text("not a zip", encoding="utf-8")
    with pytest.raises(ValueError) as exc1:
        kh.write_xlsx_cells(not_zip, tmp_path / "out1.xlsx", 0, {"A1": "x"}, recalc=False)
    assert "xl/workbook.xml" in str(exc1.value)

    empty_zip = tmp_path / "empty.xlsx"
    with zipfile.ZipFile(empty_zip, "w") as zf:
        zf.writestr("dummy.txt", "hello")
    with pytest.raises(ValueError) as exc2:
        kh.write_xlsx_cells(empty_zip, tmp_path / "out2.xlsx", 0, {"A1": "x"}, recalc=False)
    assert "xl/workbook.xml" in str(exc2.value)
