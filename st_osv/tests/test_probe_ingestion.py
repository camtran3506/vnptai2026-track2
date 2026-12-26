"""Unit tests for st_osv.probe and st_osv.ingestion."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any

from harbor.environments.base import ExecResult
from PIL import Image, ImageDraw

from st_osv.ingestion import (
    CRAWL_END_MARKER,
    CRAWL_START_MARKER,
    _compact_visual_findings_for_dossier,
    _findings_disagree,
    _needs_dual_read,
    _ocr_needs_vlm,
    _order_visuals_for_ocr,
    _parse_vn_amount,
    _resolve_is_read_only_app,
    build_crawl_script,
    generate_tile_crops,
    preprocess_image_to_data_uri,
    run_ingestion,
    run_readonly_crawl,
)
from st_osv.ocr import OCRResult
from st_osv.probe import (
    LEGACY_MARKER_PREFIX,
    PROBE_END_MARKER,
    PROBE_START_MARKER,
    build_probe_script,
    classify_surface,
    parse_probe_output,
    run_probe,
)
from st_osv.types import LLMResponse, ModelTier, ProbeReport, SurfaceMode


def _make_sample_xlsx(path: Path) -> None:
    """Create a real minimal .xlsx workbook using only Python stdlib zipfile."""
    shared_strings = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="3" uniqueCount="3">
  <si><t>Item</t></si>
  <si><t>Amount</t></si>
  <si><r><t>Phi </t></r><r><t>van chuyen</t></r></si>
</sst>"""
    workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="BaoCao" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
    Target="worksheets/sheet1.xml"/>
</Relationships>"""
    sheet1 = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:B3"/>
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="B1" t="s"><v>1</v></c>
    </row>
    <row r="2">
      <c r="A2" t="s"><v>2</v></c>
      <c r="B2"><v>150000</v></c>
    </row>
    <row r="3">
      <c r="A3" t="inlineStr"><is><t>Total</t></is></c>
      <c r="B3"><f>SUM(B2:B2)</f><v>150000</v></c>
    </row>
  </sheetData>
</worksheet>"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", shared_strings)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)


def _make_sample_png(path: Path, size: tuple[int, int] = (800, 1000)) -> None:
    """Generate a real PNG with generous uniform white margin and drawn shapes."""
    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Draw document border and red stamp-like circle inside generous margins
    draw.rectangle([150, 180, 650, 820], outline=(20, 20, 20), width=4)
    draw.text((200, 230), "HOA DON GTGT 123", fill=(0, 0, 0))
    draw.text((200, 280), "MST: 0312345678", fill=(0, 0, 0))
    draw.ellipse([480, 650, 600, 770], outline=(210, 30, 30), width=5)
    img.save(path, format="PNG")


class MockEnvironment:
    """Minimal mock matching Harbor BaseEnvironment exec / download_file."""

    def __init__(
        self,
        exec_handler=None,
        files_to_copy: dict[str, Path] | None = None,
    ):
        self.exec_calls: list[str] = []
        self.download_calls: list[tuple[str, str]] = []
        self._exec_handler = exec_handler
        self._files_to_copy = files_to_copy or {}

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        self.exec_calls.append(command)
        if self._exec_handler is not None:
            return self._exec_handler(command)
        return ExecResult(stdout="", stderr="", return_code=0)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        self.download_calls.append((source_path, str(target_path)))
        src = self._files_to_copy.get(source_path)
        if src is None:
            raise FileNotFoundError(f"Mock missing file: {source_path}")
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        Path(target_path).write_bytes(src.read_bytes())


class MockGateway:
    """Records all complete_json calls and returns queued responses."""

    def __init__(self, responses: list[dict[str, Any]]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete_json(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        # Verify LLM API v1.2 rule: NEVER place image_url in system message
        for msg in messages:
            if msg.get("role") == "system":
                content = msg.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            raise AssertionError("image_url found in system message!")
        self.calls.append(
            {
                "tier": tier,
                "stage": stage,
                "messages": messages,
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if not self._responses:
            raise RuntimeError(f"MockGateway ran out of responses at stage={stage}")
        payload = self._responses.pop(0)
        return payload, LLMResponse(
            model=tier.value,
            response_id=f"resp_{len(self.calls)}",
            content=json.dumps(payload, ensure_ascii=False),
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
        )


class TestProbeSurfaceAndParsing(unittest.TestCase):
    def test_surface_classification_priority(self) -> None:
        # 1. GUI_HTTP beats everything
        s, gui_url, disp, svc = classify_surface(
            "Open http://gui.local:8000 and check http://erp.local",
            has_gui_token=True,
            has_x11_socket=True,
            has_session=True,
        )
        self.assertEqual(s, SurfaceMode.GUI_HTTP)
        self.assertIn("gui.local", gui_url or "")
        self.assertIn("http://erp.local", svc)

        # 2. GUI_HTTP from instruction URL alone
        s, gui_url, _, _ = classify_surface(
            "Visit http://gui.local:8000/dashboard",
            has_gui_token=False,
            has_x11_socket=False,
            has_session=False,
        )
        self.assertEqual(s, SurfaceMode.GUI_HTTP)
        self.assertEqual(gui_url, "http://gui.local:8000/dashboard")

        # 3. GUI_X11 beats HTTP_WEB
        s, _, disp, _ = classify_surface(
            "Use DISPLAY=:99 app and http://shop.local",
            has_gui_token=False,
            has_x11_socket=True,
            has_session=True,
        )
        self.assertEqual(s, SurfaceMode.GUI_X11)
        self.assertEqual(disp, ":99")

        # 4. HTTP_WEB from session or service URL
        s, _, _, svc = classify_surface(
            "Audit http://mail.local:8080/inbox and http://erp.local/api",
            has_gui_token=False,
            has_x11_socket=False,
            has_session=False,
        )
        self.assertEqual(s, SurfaceMode.HTTP_WEB)
        self.assertEqual(len(svc), 2)

        # 5. CLI_FILES fallback
        s, _, _, svc = classify_surface(
            "Process CSV files in /app/files and write /app/output/report.csv",
            has_gui_token=False,
            has_x11_socket=False,
            has_session=False,
        )
        self.assertEqual(s, SurfaceMode.CLI_FILES)
        self.assertEqual(svc, [])

    def test_extract_urls_preserves_local_port_and_path_and_strips_punctuation(self) -> None:
        from st_osv.probe import extract_urls_from_instruction

        instr = (
            "Open http://shop.local:8080/admin, then inspect `http://erp.local:9000/v1/items`, "
            "(also check http://mail.local:8025/inbox?page=2)."
        )
        gui_url, svc = extract_urls_from_instruction(instr)
        self.assertIsNone(gui_url)
        self.assertEqual(
            svc,
            [
                "http://shop.local:8080/admin",
                "http://erp.local:9000/v1/items",
                "http://mail.local:8025/inbox?page=2",
            ],
        )

        # gui.local with port + backtick + trailing punctuation
        gui_instr = "Go to `http://gui.local:8000/app/index.html`."
        gui_url2, svc2 = extract_urls_from_instruction(gui_instr)
        self.assertEqual(gui_url2, "http://gui.local:8000/app/index.html")
        self.assertEqual(svc2, [])

    def test_parse_probe_output_with_noise(self) -> None:
        raw = (
            "noisy docker warning\n"
            f"{PROBE_START_MARKER}\n"
            '{"has_gui_token": false, "has_x11_socket": false, "has_session": true}\n'
            f"{PROBE_END_MARKER}\n"
            "trailing banner\n"
        )
        parsed = parse_probe_output(raw)
        self.assertTrue(parsed["has_session"])
        self.assertFalse(parsed["has_gui_token"])

    def test_probe_script_parses_real_xlsx_and_legacy_bytes(self) -> None:
        """Actually run the generated container probe script against a temp directory."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files_dir = root / "files"
            files_dir.mkdir()
            # Real XLSX file
            xlsx_path = files_dir / "bao_cao.xlsx"
            _make_sample_xlsx(xlsx_path)
            # Legacy non-UTF-8 file (TCVN3/CP1258-style high bytes)
            legacy_path = files_dir / "legacy_note.txt"
            legacy_path.write_bytes(b"Ten khach hang: Nguy\xean V\xa8n A - T\xe6ng: 1.000.000\n")
            # Valid UTF-8 file
            utf8_path = files_dir / "policy.txt"
            utf8_path.write_text("Quy dinh: chiet khau 5%", encoding="utf-8")
            # Image file
            img_path = files_dir / "receipt.png"
            _make_sample_png(img_path, size=(300, 400))

            script = build_probe_script()
            # Redirect hardcoded /app/* paths inside script to our tempdir
            script = script.replace('"/app/files"', repr(str(files_dir)))
            script = script.replace('"/app/logs"', repr(str(root / "logs")))
            script = script.replace('"/app/du_lieu_cu"', repr(str(root / "old")))
            script = script.replace('"/app/output"', repr(str(root / "output")))
            script = script.replace('"/app/.gui_token"', repr(str(root / ".gui_token")))
            script = script.replace('"/app/.session"', repr(str(root / ".session")))
            script = script.replace('"/tmp/work"', repr(str(root / "work")))

            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            data = parse_probe_output(proc.stdout, proc.stderr)

            # Verify XLSX extraction
            self.assertIn(str(xlsx_path), data["xlsx_previews"])
            xp = data["xlsx_previews"][str(xlsx_path)]
            self.assertIsNone(xp["error"])
            self.assertEqual(xp["sheet_names"], ["BaoCao"])
            sheet = xp["sheets"][0]
            self.assertEqual(sheet["dimension"], "A1:B3")
            self.assertTrue(sheet["has_formulas"])
            self.assertEqual(sheet["preview_rows"][0]["cells"], ["Item", "Amount"])
            self.assertEqual(sheet["preview_rows"][1]["cells"], ["Phi van chuyen", "150000"])
            self.assertIn("SUM(B2:B2)", sheet["preview_rows"][2]["cells"][1])

            # Verify legacy non-UTF-8 encoding did not crash and emitted marker
            legacy_txt = data["extracted_texts"][str(legacy_path)]
            self.assertTrue(legacy_txt.startswith(LEGACY_MARKER_PREFIX))
            self.assertIn("HEX_FIRST_256:", legacy_txt)

            # Verify UTF-8 text and image listing and SHA-256 snapshot
            self.assertIn("Quy dinh: chiet khau 5%", data["extracted_texts"][str(utf8_path)])
            self.assertEqual(data["image_files"], [str(img_path)])
            self.assertIn("bao_cao.xlsx", data["readonly_hashes"][str(files_dir)])

    def test_run_probe_returns_probe_report(self) -> None:
        payload = {
            "has_gui_token": False,
            "has_x11_socket": False,
            "has_session": True,
            "display": None,
            "readonly_hashes": {"/app/files": {"a.txt": "abc123"}},
            "files_tree": [{"path": "/app/files/a.txt", "size": 10, "ext": ".txt"}],
            "extracted_texts": {"/app/files/a.txt": "hello"},
            "scanned_pdfs": ["/app/files/scan.pdf"],
            "image_files": ["/app/files/inv.png"],
            "xlsx_previews": {},
            "available_tools": ["pdftotext", "pdftoppm"],
        }
        stdout = f"banner\n{PROBE_START_MARKER}\n{json.dumps(payload)}\n{PROBE_END_MARKER}\n"
        env = MockEnvironment(exec_handler=lambda _: ExecResult(stdout=stdout, return_code=0))
        report = asyncio.run(run_probe(env, "Check http://erp.local/orders"))
        self.assertEqual(report.surface, SurfaceMode.HTTP_WEB)
        self.assertEqual(report.service_urls, ["http://erp.local/orders"])
        self.assertEqual(report.scanned_pdfs, ["/app/files/scan.pdf"])
        self.assertIn("surface=http_web", report.raw_summary)


class TestIngestion(unittest.TestCase):
    def test_pillow_preprocess_and_tile_crops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "invoice.png"
            _make_sample_png(png, size=(1200, 1600))
            uri, meta = preprocess_image_to_data_uri(png, max_dim=1000, high_contrast=True)
            self.assertTrue(uri.startswith("data:image/png;base64,"))
            self.assertLessEqual(max(meta["width"], meta["height"]), 1000)
            # Margins should have been trimmed so width < original aspect-scaled width
            self.assertLess(meta["width"], meta["height"])

            crops = generate_tile_crops(png)
            labels = [lbl for lbl, _ in crops]
            self.assertEqual(labels, ["header_crop", "body_table_crop", "footer_stamp_crop"])
            for _, c_uri in crops:
                self.assertTrue(c_uri.startswith("data:image/"))

    def test_vn_amount_parsing_and_dual_read_helpers(self) -> None:
        self.assertEqual(_parse_vn_amount("1.250.000 VNĐ"), 1_250_000.0)
        self.assertEqual(_parse_vn_amount("1.250.000,50"), 1_250_000.5)
        self.assertEqual(_parse_vn_amount("2,500,000 đồng"), 2_500_000.0)
        self.assertEqual(_parse_vn_amount("500000"), 500_000.0)

        swift = {
            "doc_type": "invoice",
            "so_tien_bang_so": "1.250.000",
            "so_tien_bang_chu": "Một triệu hai trăm năm mươi nghìn đồng",
            "has_red_stamp": True,
            "has_signature": True,
            "ids": ["0312345678"],
            "key_fields": {"mst": "0312345678", "total": "1.250.000"},
            "line_items": [{"desc": "A", "amount": "1.000.000"}],
            "uncertainty_notes": [],
        }
        need, reasons = _needs_dual_read(swift, "/app/files/hoa_don_01.png")
        self.assertTrue(need)
        self.assertIn("has_red_stamp", reasons)
        self.assertTrue(any(r.startswith("line_sum_differs_from_total") for r in reasons))

        flash_disagree = dict(swift)
        flash_disagree["so_tien_bang_so"] = "1.280.000"
        flash_disagree["has_red_stamp"] = False
        diffs = _findings_disagree(swift, flash_disagree)
        self.assertGreaterEqual(len(diffs), 2)

    def test_gui_surface_locks_out_http_crawler(self) -> None:
        env = MockEnvironment()
        probe_gui_http = ProbeReport(
            surface=SurfaceMode.GUI_HTTP,
            has_gui_token=True,
            gui_url="http://gui.local:8000",
            has_session=True,
            service_urls=["http://gui.local:8000", "http://erp.local"],
        )
        res = asyncio.run(run_readonly_crawl(env, probe_gui_http))
        self.assertFalse(res["crawled"])
        self.assertEqual(env.exec_calls, [])

        probe_gui_x11 = ProbeReport(
            surface=SurfaceMode.GUI_X11,
            display=":99",
            has_session=True,
            service_urls=["http://erp.local"],
        )
        res2 = asyncio.run(run_readonly_crawl(env, probe_gui_x11))
        self.assertFalse(res2["crawled"])
        self.assertEqual(env.exec_calls, [])

        # Also check build_crawl_script defensively strips gui.local
        script = build_crawl_script(["http://gui.local:8000", "http://shop.local"])
        self.assertNotIn("http://gui.local:8000", script)
        self.assertIn("http://shop.local", script)

    def test_http_web_crawl_invoked_when_authenticated(self) -> None:
        crawl_json = {
            "crawled": True,
            "skipped_reason": None,
            "pages_visited": 1,
            "total_bytes": 120,
            "pages": [{"url": "http://erp.local/", "title": "ERP", "text": "Orders", "tables": [], "links": []}],
            "asset_links": [],
            "forms": [{"action": "/submit", "method": "POST", "inputs": []}],
            "errors": [],
        }
        stdout = f"{CRAWL_START_MARKER}\n{json.dumps(crawl_json)}\n{CRAWL_END_MARKER}\n"
        env = MockEnvironment(exec_handler=lambda _: ExecResult(stdout=stdout, return_code=0))
        probe = ProbeReport(
            surface=SurfaceMode.HTTP_WEB,
            has_session=True,
            service_urls=["http://erp.local/"],
        )
        res = asyncio.run(run_readonly_crawl(env, probe))
        self.assertTrue(res["crawled"])
        self.assertEqual(len(env.exec_calls), 1)
        self.assertEqual(res["pages_visited"], 1)

    def test_dual_read_consensus_and_pro_tie_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            src_png = work_dir / "source_hoa_don.png"
            _make_sample_png(src_png, size=(600, 800))

            env = MockEnvironment(files_to_copy={"/app/files/hoa_don.png": src_png})
            probe = ProbeReport(
                surface=SurfaceMode.CLI_FILES,
                image_files=["/app/files/hoa_don.png"],
                extracted_texts={"/app/files/rules.txt": "Check all invoices."},
                raw_summary="surface=cli_files",
            )

            swift_resp = {
                "doc_type": "invoice",
                "key_fields": {"mst": "0312345678", "total": "1.250.000"},
                "line_items": [{"desc": "Service", "amount": "1.250.000"}],
                "so_tien_bang_so": "1.250.000",
                "so_tien_bang_chu": "Mot trieu hai tram nam muoi nghin",
                "has_red_stamp": True,
                "has_signature": True,
                "dates": ["2026-01-15"],
                "ids": ["0312345678"],
                "raw_text": "HOA DON 1.250.000",
                "uncertainty_notes": [],
            }
            flash_dual_resp = dict(swift_resp)
            flash_dual_resp["so_tien_bang_so"] = "1.280.000"  # Disagreement!
            flash_dual_resp["key_fields"] = {"mst": "0312345678", "total": "1.280.000"}

            pro_resp = dict(swift_resp)
            pro_resp["so_tien_bang_so"] = "1.280.000"
            pro_resp["dispute_resolution"] = {"so_tien_bang_so": "Zoomed crop clearly shows 8 not 5"}
            pro_resp["remaining_ambiguities"] = ["Digit 8 slightly overlapped by red stamp"]

            dossier_resp = {
                "task_summary": "Validate invoice totals.",
                "rules": ["Sum invoice totals accurately."],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [{"path": "/app/output/result.json", "format": "json"}],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }

            gw = MockGateway([swift_resp, flash_dual_resp, pro_resp, dossier_resp])
            dossier = asyncio.run(
                run_ingestion(env, "Summarize /app/files/hoa_don.png", probe, gw, work_dir)
            )

            # Verify exact model tier escalation sequence: SWIFT -> FLASH -> PRO -> FLASH
            self.assertEqual(
                [c["tier"] for c in gw.calls],
                [ModelTier.SWIFT, ModelTier.FLASH, ModelTier.PRO, ModelTier.FLASH],
            )
            self.assertEqual(gw.calls[2]["reasoning_effort"], "low")
            self.assertTrue(dossier.high_complexity)  # Escalated because of OCR disagreement!
            self.assertEqual(len(dossier.visual_findings), 1)
            self.assertTrue(dossier.visual_findings[0]["dual_read"]["pro_tie_break"])
            self.assertTrue(
                any("red stamp" in a for a in dossier.ambiguities),
                f"Expected PRO ambiguity in {dossier.ambiguities}",
            )

    def test_zero_images_zero_web_single_flash_call(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = MockEnvironment()
            probe = ProbeReport(
                surface=SurfaceMode.CLI_FILES,
                extracted_texts={"/app/files/data.csv": "a,b\n1,2\n"},
                raw_summary="surface=cli_files",
            )
            dossier_resp = {
                "task_summary": "Aggregate CSV.",
                "rules": ["Add column a and b"],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [{"path": "/app/output/out.csv", "format": "csv"}],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }
            gw = MockGateway([dossier_resp])
            dossier = asyncio.run(run_ingestion(env, "Sum a+b", probe, gw, Path(td)))
            self.assertEqual(len(gw.calls), 1)
            self.assertEqual(gw.calls[0]["tier"], ModelTier.FLASH)
            flash_prompt = gw.calls[0]["messages"][1]["content"]
            self.assertIn("OPTIONAL/ALLOWED", flash_prompt)
            self.assertIn("ONLY genuine unresolved contradictions", flash_prompt)
            self.assertFalse(dossier.high_complexity)
            self.assertFalse(dossier.web_findings["crawled"])
            self.assertEqual(env.exec_calls, [])

    def test_gui_ingestion_scopes_to_app_files_and_no_crawl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            img_ref = work_dir / "ref.png"
            _make_sample_png(img_ref, size=(300, 300))
            env = MockEnvironment(files_to_copy={"/app/files/ref.png": img_ref})
            probe = ProbeReport(
                surface=SurfaceMode.GUI_HTTP,
                has_gui_token=True,
                gui_url="http://gui.local:8000",
                has_session=True,
                service_urls=["http://gui.local:8000", "http://erp.local"],
                extracted_texts={
                    "/app/files/ref.txt": "Allowed attachment content",
                    "/app/logs/backend.log": "Should NOT be ingested for GUI",
                },
                image_files=[
                    "/app/files/ref.png",
                    "/app/files/other.png",
                    "/app/du_lieu_cu/old.png",
                ],
                raw_summary="surface=gui_http",
            )
            swift_resp = {
                "doc_type": "table",
                "key_fields": {},
                "line_items": [],
                "so_tien_bang_so": None,
                "so_tien_bang_chu": None,
                "has_red_stamp": False,
                "has_signature": False,
                "dates": [],
                "ids": [],
                "raw_text": "ref table",
                "uncertainty_notes": [],
            }
            dossier_resp = {
                "task_summary": "Fill GUI form from ref.png and ref.txt.",
                "rules": [],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }
            gw = MockGateway([swift_resp, dossier_resp])
            dossier = asyncio.run(
                run_ingestion(env, "Read ref.png and enter into GUI", probe, gw, work_dir)
            )
            self.assertFalse(dossier.web_findings["crawled"])
            self.assertEqual(env.exec_calls, [])
            # Only referenced /app/files/ref.png downloaded
            self.assertEqual([s for s, _ in env.download_calls], ["/app/files/ref.png"])
            # FLASH dossier prompt must NOT include /app/logs/backend.log content
            flash_prompt = gw.calls[-1]["messages"][1]["content"]
            self.assertIn("Allowed attachment content", flash_prompt)
            self.assertNotIn("Should NOT be ingested for GUI", flash_prompt)

    def test_scanned_pdf_render_and_download(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            rendered_png = work_dir / "rendered_page.png"
            _make_sample_png(rendered_png, size=(400, 500))

            def exec_handler(cmd: str) -> ExecResult:
                if "pdftoppm" in cmd:
                    return ExecResult(stdout="/tmp/work/scanned_00-1.png\n", return_code=0)
                return ExecResult(stdout="", return_code=0)

            env = MockEnvironment(
                exec_handler=exec_handler,
                files_to_copy={"/tmp/work/scanned_00-1.png": rendered_png},
            )
            probe = ProbeReport(
                surface=SurfaceMode.CLI_FILES,
                scanned_pdfs=["/app/files/scan.pdf"],
                available_tools=["pdftotext", "pdftoppm"],
                raw_summary="surface=cli_files",
            )
            swift_resp = {
                "doc_type": "note",
                "key_fields": {},
                "line_items": [],
                "so_tien_bang_so": None,
                "so_tien_bang_chu": None,
                "has_red_stamp": False,
                "has_signature": False,
                "dates": [],
                "ids": [],
                "raw_text": "Scanned text",
                "uncertainty_notes": [],
            }
            dossier_resp = {
                "task_summary": "Read scanned PDF.",
                "rules": [],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }
            gw = MockGateway([swift_resp, dossier_resp])
            dossier = asyncio.run(run_ingestion(env, "Summarize scan.pdf", probe, gw, work_dir))
            self.assertEqual(len(dossier.visual_findings), 1)
            self.assertEqual(dossier.visual_findings[0]["source"], "/app/files/scan.pdf#page=1")

    def test_crawl_script_skips_dangerous_links_and_extracts_tables(self) -> None:
        """Execute generated crawler script with mocked urlopen (no real network)."""
        script = build_crawl_script(["http://erp.local/"])
        harness = f"""
import io, urllib.request
class FakeResp:
    def __init__(self, url, body, ctype="text/html; charset=utf-8"):
        self._url = url
        self._body = body.encode("utf-8")
        self.headers = {{"Content-Type": ctype}}
        self.status = 200
    def read(self, n=-1): return self._body[:n] if n >= 0 else self._body
    def geturl(self): return self._url
    def __enter__(self): return self
    def __exit__(self, *a): pass

requested = []
PAGES = {{
    "http://erp.local/": '''
        <html><head><title>ERP Home</title><script>var secret=1;</script></head>
        <body>
          <h1>Dashboard</h1>
          <table><tr><th>ID</th><th>Total</th></tr><tr><td>1</td><td>500</td></tr></table>
          <a href="/orders">Orders</a>
          <a href="/logout">Logout</a>
          <a href="/orders/delete?id=1">Delete</a>
          <a href="/docs/policy.pdf">Policy PDF</a>
          <form action="/approve" method="POST"><input name="id" type="hidden"/></form>
        </body></html>
    ''',
    "http://erp.local/orders": "<html><title>Orders</title><body><p>Order list</p></body></html>",
}}
def fake_urlopen(req, timeout=8):
    assert req.get_method() == "GET", f"Non-GET method: {{req.get_method()}}"
    requested.append(req.full_url)
    return FakeResp(req.full_url, PAGES[req.full_url])

urllib.request.urlopen = fake_urlopen
{script}
import json
assert "http://erp.local/logout" not in requested
assert "http://erp.local/orders/delete?id=1" not in requested
assert "http://erp.local/orders" in requested
"""
        proc = subprocess.run(
            [sys.executable, "-c", harness],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        body = proc.stdout.split(CRAWL_START_MARKER, 1)[1].split(CRAWL_END_MARKER, 1)[0]
        data = json.loads(body)
        self.assertTrue(data["crawled"])
        self.assertEqual(data["pages_visited"], 2)
        self.assertEqual(data["pages"][0]["title"], "ERP Home")
        self.assertIn("ID | Total", data["pages"][0]["tables"][0][0])
        self.assertNotIn("secret=1", data["pages"][0]["text"])
        self.assertEqual(data["asset_links"][0]["url"], "http://erp.local/docs/policy.pdf")
        self.assertEqual(data["forms"][0]["action"], "/approve")

    def test_extract_target_ids(self) -> None:
        from st_osv.ingestion import extract_target_ids

        instr = (
            "Xu ly phieu YC-812, don DH-2026-001, ung vien UV_014, va ma PO9001. "
            "Xuat UTF-8, bo qua CP1258 va SHA256, dung HTTP va YC-812 trung lap."
        )
        ids = extract_target_ids(instr)
        self.assertEqual(ids, ["YC-812", "DH-2026-001", "UV_014", "PO9001"])

    def test_crawl_script_diverse_prefixes_target_ids_forms_snippets_and_caps(self) -> None:
        """Verify Iter 2 crawler: diverse prefix BFS, target-ID priority, per-page cap, form/select/textarea, table_snippets, cookie_hint."""
        script = build_crawl_script(["http://shop.local:8080/admin"], target_ids=["YC-812"])
        big_rows = "".join(
            f"<tr><td>{i}</td><td><a href='/admin/orders/item-{i}'>Order {i}</a></td><td>{'X' * 400}</td></tr>"
            for i in range(1, 35)
        )
        harness = f"""
import json, urllib.request
class FakeResp:
    def __init__(self, url, body, ctype="text/html; charset=utf-8"):
        self._url = url
        self._body = body.encode("utf-8")
        self.headers = {{"Content-Type": ctype}}
        self.status = 200
    def read(self, n=-1): return self._body[:n] if n >= 0 else self._body
    def geturl(self): return self._url
    def __enter__(self): return self
    def __exit__(self, *a): pass

requested = []
PAGES = {{
    "http://shop.local:8080/admin": '''
        <html><title>Admin</title><body>
          <nav>
            <a href="/admin/orders">Orders</a>
            <a href="/admin/tickets">Tickets</a>
            <a href="/admin/refunds">Refunds</a>
            <a href="/mail/inbox">Mail</a>
          </nav>
        </body></html>
    ''',
    "http://shop.local:8080/admin/orders": '''
        <html><title>Orders</title><body>
          <table>
            <thead><tr><th>ID</th><th>Link</th><th>Note</th></tr></thead>
            <tbody>{big_rows}</tbody>
          </table>
        </body></html>
    ''',
    "http://shop.local:8080/admin/tickets": '''
        <html><title>Tickets</title><body>
          <a href="/admin/tickets/view/YC-812">Ticket YC-812</a>
          <a href="/admin/tickets/view/YC-100">Ticket YC-100</a>
        </body></html>
    ''',
    "http://shop.local:8080/admin/tickets/view/YC-812": '''
        <html><title>YC-812 Detail</title><body>
          <form action="update" method="POST">
            <input type="hidden" name="ticket_id" value="YC-812"/>
            <input type="checkbox" name="urgent" value="1" checked/>
            <select name="decision">
              <option value="approve">Approve</option>
              <option value="reject" selected="selected">Reject</option>
            </select>
            <textarea name="reason">Cho duyet</textarea>
            <input type="submit" name="btn" value="Save"/>
          </form>
        </body></html>
    ''',
    "http://shop.local:8080/admin/tickets/view/YC-100": "<html><title>YC-100</title><body>other</body></html>",
    "http://shop.local:8080/admin/refunds": "<html><title>Refunds</title><body>refund list</body></html>",
    "http://shop.local:8080/mail/inbox": "<html><title>Mail</title><body>inbox</body></html>",
}}
for i in range(1, 35):
    PAGES[f"http://shop.local:8080/admin/orders/item-{{i}}"] = f"<html><title>Item {{i}}</title><body>detail {{i}}</body></html>"

def fake_urlopen(req, timeout=8):
    assert req.get_method() == "GET"
    requested.append(req.full_url)
    return FakeResp(req.full_url, PAGES[req.full_url])

urllib.request.urlopen = fake_urlopen
{script}
"""
        proc = subprocess.run(
            [sys.executable, "-c", harness],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        body = proc.stdout.split(CRAWL_START_MARKER, 1)[1].split(CRAWL_END_MARKER, 1)[0]
        data = json.loads(body)

        self.assertTrue(data["crawled"])
        self.assertEqual(data["cookie_hint"], "Cookie: <raw /app/.session>")
        self.assertEqual(data["session_file"], "/app/.session")
        self.assertEqual(data["target_ids"], ["YC-812"])

        visited_urls = [p["url"] for p in data["pages"]]
        # All distinct nav sections sampled
        for must_have in (
            "http://shop.local:8080/admin",
            "http://shop.local:8080/admin/orders",
            "http://shop.local:8080/admin/tickets",
            "http://shop.local:8080/admin/refunds",
            "http://shop.local:8080/mail/inbox",
            "http://shop.local:8080/admin/tickets/view/YC-812",
        ):
            self.assertIn(must_have, visited_urls, f"Missing {must_have} in {visited_urls}")

        # Non-target /admin/orders prefix capped so it doesn't swamp crawl
        orders_prefix_count = sum(1 for u in visited_urls if u.startswith("http://shop.local:8080/admin/orders"))
        self.assertLessEqual(orders_prefix_count, 3)

        # YC-812 target page visited BEFORE non-target order detail pages
        yc_idx = visited_urls.index("http://shop.local:8080/admin/tickets/view/YC-812")
        detail_indices = [i for i, u in enumerate(visited_urls) if "/admin/orders/item-" in u]
        if detail_indices:
            self.assertLess(yc_idx, min(detail_indices))

        # Per-page text cap & table_snippets preserved on large /admin/orders page
        orders_page = next(p for p in data["pages"] if p["url"].endswith("/admin/orders"))
        self.assertLessEqual(len(orders_page["text"]), 8000)
        self.assertLessEqual(data["total_bytes"], 120000)
        self.assertEqual(len(orders_page["table_snippets"]), 1)
        ts = orders_page["table_snippets"][0]
        self.assertEqual(ts["headers"], ["ID", "Link", "Note"])
        self.assertEqual(len(ts["sample_rows_html"]), 2)
        self.assertIn("/admin/orders/item-1", ts["sample_rows_html"][0])
        self.assertEqual(ts["row_count"], 35)

        # Complete structured <form> metadata on YC-812 detail page
        yc_page = next(p for p in data["pages"] if p["url"].endswith("/YC-812"))
        self.assertEqual(yc_page["matched_target_ids"], ["YC-812"])
        self.assertEqual(len(yc_page["forms"]), 1)
        frm = yc_page["forms"][0]
        self.assertEqual(frm["method"], "POST")
        self.assertEqual(frm["resolved_action"], "http://shop.local:8080/admin/tickets/view/update")
        inputs_by_name = {inp["name"]: inp for inp in frm["inputs"]}
        self.assertEqual(inputs_by_name["ticket_id"]["value"], "YC-812")
        self.assertTrue(inputs_by_name["urgent"]["checked"])
        self.assertEqual(inputs_by_name["reason"]["tag"], "textarea")
        self.assertEqual(inputs_by_name["reason"]["value"], "Cho duyet")
        decision_opts = inputs_by_name["decision"]["options"]
        self.assertEqual(len(decision_opts), 2)
        self.assertEqual(decision_opts[1], {"value": "reject", "label": "Reject", "selected": True})

    def test_crawl_script_iter3_detail_samples_attachments_and_exact_case(self) -> None:
        """Verify Iter 3: 1 sample detail per URL pattern, per-page attachments (.pdf/.xml/.csv/.xlsx/.png), exact URL case."""
        script = build_crawl_script(["http://shop.local:8080/admin"], target_ids=["M-302"])
        harness = f"""
import json, urllib.request
class FakeResp:
    def __init__(self, url, body, ctype="text/html; charset=utf-8"):
        self._url = url
        self._body = body.encode("utf-8")
        self.headers = {{"Content-Type": ctype}}
        self.status = 200
    def read(self, n=-1): return self._body[:n] if n >= 0 else self._body
    def geturl(self): return self._url
    def __enter__(self): return self
    def __exit__(self, *a): pass

PAGES = {{
    "http://shop.local:8080/admin": '''
        <html><title>Admin</title><body>
          <a href="/admin/orders">Orders</a>
          <a href="/admin/orders/list">Orders List</a>
          <a href="/admin/orders/export">Orders Export</a>
          <a href="/admin/orders/ORD-901">Order 901</a>
          <a href="/admin/orders/ORD-902">Order 902</a>
          <a href="/admin/tickets/TK-11">Ticket 11</a>
          <a href="/mail/m-302">Mail lower m-302</a>
          <a href="/mail/M-302">Mail exact M-302</a>
        </body></html>
    ''',
    "http://shop.local:8080/admin/orders": "<html><title>Orders</title><body>list</body></html>",
    "http://shop.local:8080/admin/orders/list": "<html><title>Orders List</title><body>list2</body></html>",
    "http://shop.local:8080/admin/orders/export": "<html><title>Orders Export</title><body>export</body></html>",
    "http://shop.local:8080/admin/orders/ORD-901": '''
        <html><title>ORD-901</title><body>
          <p>Order detail 901</p>
          <a href="/files/Invoice_901.PDF">PDF</a>
          <a href="/files/RawData.xml">XML</a>
          <a href="/files/Sheet.xlsx">XLSX</a>
          <a href="/files/Export.csv">CSV</a>
          <a href="/files/Stamp.png">PNG</a>
          <form action="/admin/orders/ORD-901/note" method="POST"><input name="note" value="ok"/></form>
        </body></html>
    ''',
    "http://shop.local:8080/admin/orders/ORD-902": "<html><title>ORD-902</title><body>detail 902</body></html>",
    "http://shop.local:8080/admin/tickets/TK-11": "<html><title>TK-11</title><body>ticket detail</body></html>",
    "http://shop.local:8080/mail/m-302": "<html><title>lower m-302</title><body>wrong case body</body></html>",
    "http://shop.local:8080/mail/M-302": '''
        <html><title>exact M-302</title><body>
          <p>Correct case body</p>
          <a href="/attachments/Policy_M-302.pdf">Policy</a>
        </body></html>
    ''',
}}

requested = []
def fake_urlopen(req, timeout=8):
    assert req.get_method() == "GET"
    requested.append(req.full_url)
    return FakeResp(req.full_url, PAGES[req.full_url])

urllib.request.urlopen = fake_urlopen
{script}
"""
        proc = subprocess.run(
            [sys.executable, "-c", harness],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        body = proc.stdout.split(CRAWL_START_MARKER, 1)[1].split(CRAWL_END_MARKER, 1)[0]
        data = json.loads(body)

        visited_urls = [p["url"] for p in data["pages"]]
        # Exact case preserved: M-302 AND m-302 are distinct and both visited; M-302 prioritized first
        self.assertIn("http://shop.local:8080/mail/M-302", visited_urls)
        self.assertIn("http://shop.local:8080/mail/m-302", visited_urls)
        self.assertLess(
            visited_urls.index("http://shop.local:8080/mail/M-302"),
            visited_urls.index("http://shop.local:8080/mail/m-302"),
        )
        m_exact = next(p for p in data["pages"] if p["url"].endswith("/mail/M-302"))
        m_lower = next(p for p in data["pages"] if p["url"].endswith("/mail/m-302"))
        self.assertTrue(m_exact["exact_case_match"])
        self.assertFalse(m_lower["exact_case_match"])
        self.assertEqual(m_exact["attachments"][0]["url"], "http://shop.local:8080/attachments/Policy_M-302.pdf")

        # At least 1 sample detail page per unique URL pattern, even though /admin/orders has 3 non-detail pages
        self.assertIn("http://shop.local:8080/admin/orders/ORD-901", visited_urls)
        self.assertIn("http://shop.local:8080/admin/tickets/TK-11", visited_urls)
        self.assertIn("/admin/orders/<id>", data["visited_patterns"])
        self.assertIn("/admin/tickets/<id>", data["visited_patterns"])
        self.assertIn("/mail/<id>", data["visited_patterns"])

        # Attachments & forms captured on ORD-901 with exact case preserved
        ord_page = next(p for p in data["pages"] if p["url"].endswith("/ORD-901"))
        att_urls = [a["url"] for a in ord_page["attachments"]]
        self.assertEqual(
            att_urls,
            [
                "http://shop.local:8080/files/Invoice_901.PDF",
                "http://shop.local:8080/files/RawData.xml",
                "http://shop.local:8080/files/Sheet.xlsx",
                "http://shop.local:8080/files/Export.csv",
                "http://shop.local:8080/files/Stamp.png",
            ],
        )
        self.assertEqual(ord_page["forms"][0]["action"], "/admin/orders/ORD-901/note")

    def test_order_visuals_for_ocr_visits_first_and_last_pdf_page_first(self) -> None:
        visuals = [
            ("/app/files/img.png", Path("/tmp/img.png")),
            ("/app/files/cong_van.pdf#page=1", Path("/tmp/p1.png")),
            ("/app/files/cong_van.pdf#page=2", Path("/tmp/p2.png")),
            ("/app/files/cong_van.pdf#page=3", Path("/tmp/p3.png")),
            ("/app/files/cong_van.pdf#page=4", Path("/tmp/p4.png")),
            ("/app/files/cong_van.pdf#page=5", Path("/tmp/p5.png")),
        ]
        ordered = _order_visuals_for_ocr(visuals)
        self.assertEqual(
            [src for _, src, _ in ordered],
            [
                "/app/files/img.png",
                "/app/files/cong_van.pdf#page=1",
                "/app/files/cong_van.pdf#page=5",
                "/app/files/cong_van.pdf#page=2",
                "/app/files/cong_van.pdf#page=3",
                "/app/files/cong_van.pdf#page=4",
            ],
        )

    def test_ocr_needs_vlm_printed_receipt_escalates_clean_vs_blurred(self) -> None:
        clean_receipt = OCRResult(
            lines=[],
            rows=["CỬA HÀNG TIỆN LỢI PHÚC LÂM", "TỔNG CỘNG: 2,066,000"],
            full_text=(
                "CỬA HÀNG TIỆN LỢI PHÚC LÂM\nsố 7 Láng Hạ, Thanh Hóa\n"
                "Cà phê phin robusta | 2 | 238.000\nMuối i-ốt | 5 | 570.000\n"
                "Ngày bán: 09/10/2026 09:35 | TỔNG CỘNG: 2,066,000"
            ),
            box_count=18,
            det_s=0.05,
            rec_s=0.9,
            has_checkbox_hint=False,
            is_handwritten_hint=False,
            image_size=(430, 700),
            checkbox_count=0,
            has_red_stamp_hint=False,
        )
        need, reasons = _ocr_needs_vlm(clean_receipt, "/app/files/hoa_don/HD_11037.png")
        self.assertTrue(need)
        self.assertEqual(reasons, ["printed_receipt_verify"])

        blurred_receipt = OCRResult(
            lines=[],
            rows=["Cửa hàng tiện lợi An Phát", "Tổng cộng thanh toán:"],
            full_text=(
                "Cửa hàng tiện lợi An Phát\nsố 120 Hàng Bài, Bình Dương\n"
                "Sữa tươi tiệt trùng | 1 | 166.500\nGiảm giá: -23.500\n"
                "Tổng cộng thanh toán: | Tiền khách đưa: 500.000\nNgày bán: 20/10/2026"
            ),
            box_count=19,
            det_s=0.05,
            rec_s=1.0,
            has_checkbox_hint=False,
            is_handwritten_hint=False,
            image_size=(430, 700),
            checkbox_count=0,
            has_red_stamp_hint=False,
        )
        need2, reasons2 = _ocr_needs_vlm(blurred_receipt, "/app/files/hoa_don/HD_68122.png")
        self.assertTrue(need2)
        self.assertIn("receipt_missing_or_blurred_total", reasons2)

    def test_clean_printed_receipt_uses_single_pass_swift_and_escalates_on_total_mismatch(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            rec_png = work_dir / "HD_5953.png"
            _make_sample_png(rec_png, size=(430, 700))
            env = MockEnvironment(files_to_copy={"/app/files/hoa_don/HD_5953.png": rec_png})
            probe = ProbeReport(
                surface=SurfaceMode.CLI_FILES,
                image_files=["/app/files/hoa_don/HD_5953.png"],
                raw_summary="surface=cli_files",
            )
            fake_ocr = OCRResult(
                lines=[],
                rows=["Cửa hàng A", "TỔNG CỘNG: 2,066,000"],
                full_text=(
                    "Cửa hàng tiện lợi Phúc Lâm\nsố 7 Láng Hạ, Thanh Hóa\n"
                    "Cà phê | s | 238.000\nMuối | 0 | 570.000\n"
                    "Ngày bán: 09/10/2026 09:35 | TỔNG CỘNG: 2,066,000"
                ),
                box_count=18,
                det_s=0.05,
                rec_s=0.9,
                has_checkbox_hint=False,
                is_handwritten_hint=False,
                image_size=(430, 700),
                checkbox_count=0,
                has_red_stamp_hint=False,
            )
            swift_agree = {
                "doc_type": "receipt",
                "key_fields": {"total": "2,066,000"},
                "line_items": [{"desc": "Cà phê", "qty": 5, "amount": "238.000"}],
                "so_tien_bang_so": "2,066,000",
                "so_tien_bang_chu": None,
                "has_red_stamp": False,
                "has_signature": False,
                "dates": ["09/10/2026"],
                "ids": [],
                "raw_text": "Cửa hàng tiện lợi Phúc Lâm | SL: 5 | TỔNG CỘNG: 2,066,000",
                "uncertainty_notes": [],
            }
            dossier_resp = {
                "task_summary": "Sum receipt quantities.",
                "rules": [],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }
            gw = MockGateway([swift_agree, dossier_resp])

            async def _fake_ocr_async(path: Path, **kwargs: Any) -> OCRResult:
                return fake_ocr

            with patch("st_osv.ingestion.ocr_image_async", side_effect=_fake_ocr_async):
                dossier = asyncio.run(run_ingestion(env, "Read HD_5953.png", probe, gw, work_dir))

            # Clean printed receipt with matching total -> single-pass SWIFT + FLASH dossier (NO FLASH/PRO dual-read!)
            self.assertEqual([c["stage"] for c in gw.calls], ["ingestion_vision_swift", "ingestion_dossier_flash"])
            self.assertFalse(dossier.visual_findings[0]["dual_read"]["triggered"])

            # If SWIFT total disagrees with local OCR total -> escalates to FLASH dual-read!
            swift_mismatch = dict(swift_agree, so_tien_bang_so="2,096,000", key_fields={"total": "2,096,000"})
            gw2 = MockGateway([swift_mismatch, swift_mismatch, dossier_resp])
            with patch("st_osv.ingestion.ocr_image_async", side_effect=_fake_ocr_async):
                dossier2 = asyncio.run(run_ingestion(env, "Read HD_5953.png", probe, gw2, work_dir))
            self.assertEqual(
                [c["stage"] for c in gw2.calls],
                ["ingestion_vision_swift", "ingestion_vision_flash_dual", "ingestion_dossier_flash"],
            )
            self.assertTrue(dossier2.visual_findings[0]["dual_read"]["triggered"])

    def test_resolve_is_read_only_app_distinguishes_local_file_guards_from_lookup_only(self) -> None:
        # d5.xep-lich-phong-van.s0001: local file guard "(không sửa tệp gốc)" + required email reply -> NOT read-only!
        interview_instr = (
            "Đọc /app/files/lich_trong.xlsx (không sửa tệp gốc). "
            "Trả lời đúng **1 thư** cho mỗi ứng viên qua http://mail.local:8080/mail."
        )
        self.assertFalse(_resolve_is_read_only_app(True, interview_instr))

        # d5.tra-cuu-bao-hanh: says "Tra cứu đơn hàng" AND "Gửi đúng **1 thư trả lời**" -> NOT read-only!
        warranty_instr = (
            "Tra cứu đơn hàng tương ứng trên phần mềm. "
            "Gửi đúng **1 thư trả lời** cho mỗi yêu cầu bảo hành."
        )
        self.assertFalse(_resolve_is_read_only_app(True, warranty_instr))

        # d1.tra-cuu-doanh-so.s0001: explicit lookup-only -> MUST be read-only!
        lookup_instr = (
            "Tra cứu trên trang quản trị bán hàng tại http://shop.local:8080/admin. "
            "Đây là việc tra cứu: không tạo, sửa, hủy hay xóa bất cứ thứ gì trên trang quản trị."
        )
        self.assertTrue(_resolve_is_read_only_app(False, lookup_instr))
        self.assertTrue(_resolve_is_read_only_app(True, lookup_instr))

        # Explicit "chỉ tra cứu" -> read-only even if noun "điều chỉnh" appears in text
        self.assertTrue(_resolve_is_read_only_app(False, "Chỉ tra cứu danh sách phiếu điều chỉnh trên ERP."))

        # End-to-end run_ingestion overrides false-positive LLM is_read_only_app=True
        with tempfile.TemporaryDirectory() as td:
            env = MockEnvironment()
            probe = ProbeReport(surface=SurfaceMode.CLI_FILES, raw_summary="surface=cli_files")
            gw = MockGateway([
                {
                    "task_summary": "Schedule interviews and reply via mail.",
                    "rules": [],
                    "exceptions": [],
                    "reason_code_priority": [],
                    "scope_constraints": [],
                    "output_requirements": [],
                    "ambiguities": [],
                    "is_read_only_app": True,  # False positive from "(không sửa tệp gốc)"
                    "high_complexity": False,
                }
            ])
            dossier = asyncio.run(run_ingestion(env, interview_instr, probe, gw, Path(td)))
            self.assertFalse(dossier.is_read_only_app)

    def test_handwritten_path_skips_local_ocr_and_vlm_budget_is_isolated(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            img1 = work_dir / "h1.png"
            img2 = work_dir / "h2.png"
            _make_sample_png(img1, size=(500, 400))
            _make_sample_png(img2, size=(500, 400))

            env = MockEnvironment(
                files_to_copy={
                    "/app/files/phieu_thu/IMG_1.png": img1,
                    "/app/files/phieu_thu/IMG_2.png": img2,
                }
            )
            probe = ProbeReport(
                surface=SurfaceMode.CLI_FILES,
                image_files=["/app/files/phieu_thu/IMG_1.png", "/app/files/phieu_thu/IMG_2.png"],
                raw_summary="surface=cli_files",
            )
            vlm_ok = {
                "doc_type": "handwritten_receipt",
                "key_fields": {"total": "500.000"},
                "line_items": [],
                "so_tien_bang_so": "500.000",
                "so_tien_bang_chu": "Năm trăm nghìn đồng",
                "has_red_stamp": False,
                "has_signature": False,
                "dates": ["2026-02-10"],
                "ids": ["PT-01"],
                "raw_text": "PHIẾU THU 500.000",
                "uncertainty_notes": [],
            }
            dossier_resp = {
                "task_summary": "Read handwritten receipts.",
                "rules": [],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }
            # Each image gets SWIFT + FLASH (agree -> no PRO), then 1 FLASH dossier
            gw = MockGateway([vlm_ok, vlm_ok, vlm_ok, vlm_ok, dossier_resp])

            ocr_called: list[str] = []

            async def _spy_ocr(path: Path, **kwargs: Any) -> Any:
                ocr_called.append(str(path))
                return None

            with patch("st_osv.ingestion.ocr_image_async", side_effect=_spy_ocr):
                dossier = asyncio.run(run_ingestion(env, "Read phieu_thu", probe, gw, work_dir))

            self.assertEqual(ocr_called, [])
            self.assertEqual(len(dossier.visual_findings), 2)
            self.assertEqual(
                [vf["source"] for vf in dossier.visual_findings],
                ["/app/files/phieu_thu/IMG_1.png", "/app/files/phieu_thu/IMG_2.png"],
            )

    def test_clean_checkbox_table_uses_single_pass_swift_without_dual_read(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            po_png = work_dir / "po.png"
            _make_sample_png(po_png, size=(600, 400))
            env = MockEnvironment(files_to_copy={"/app/files/don_mua/PO-2100.png": po_png})
            probe = ProbeReport(
                surface=SurfaceMode.CLI_FILES,
                image_files=["/app/files/don_mua/PO-2100.png"],
                raw_summary="surface=cli_files",
            )
            fake_ocr = OCRResult(
                lines=[],
                rows=["Công ty Thiên Long | 0102345601 | ☑", "Công ty Thiên Long | 0102345688 | ☒"],
                full_text="ĐƠN ĐẶT MUA HÀNG SỐ PO-2100\nCông ty Thiên Long | 0102345601 | ☑\nCông ty Thiên Long | 0102345688 | ☒",
                box_count=12,
                det_s=0.1,
                rec_s=0.5,
                has_checkbox_hint=True,
                is_handwritten_hint=False,
                image_size=(600, 400),
                checkbox_count=2,
                has_red_stamp_hint=False,
            )
            swift_resp = {
                "doc_type": "table",
                "key_fields": {"mst": "0102345601", "total": "76.000.000"},
                "line_items": [],
                "so_tien_bang_so": "76.000.000",
                "so_tien_bang_chu": None,
                "has_red_stamp": False,
                "has_signature": False,
                "dates": ["2026-08-16"],
                "ids": ["PO-2100", "0102345601"],
                "raw_text": "PO-2100 0102345601 ☑",
                "uncertainty_notes": [],
            }
            dossier_resp = {
                "task_summary": "Reconcile PO-2100.",
                "rules": [],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }
            gw = MockGateway([swift_resp, dossier_resp])

            async def _fake_ocr_async(path: Path, **kwargs: Any) -> OCRResult:
                return fake_ocr

            with patch("st_osv.ingestion.ocr_image_async", side_effect=_fake_ocr_async):
                dossier = asyncio.run(run_ingestion(env, "Check PO-2100", probe, gw, work_dir))

            # Only 1 SWIFT vision call + 1 FLASH dossier call (NO FLASH dual-read, NO PRO tie-break!)
            self.assertEqual([c["stage"] for c in gw.calls], ["ingestion_vision_swift", "ingestion_dossier_flash"])
            self.assertEqual(len(dossier.visual_findings), 1)
            self.assertFalse(dossier.visual_findings[0]["dual_read"]["triggered"])

    def test_vlm_budget_overflow_preserves_local_ocr_findings(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            p1 = work_dir / "t1.png"
            p2 = work_dir / "t2.png"
            _make_sample_png(p1, size=(400, 300))
            _make_sample_png(p2, size=(400, 300))
            env = MockEnvironment(
                files_to_copy={"/app/files/t1.png": p1, "/app/files/t2.png": p2}
            )
            probe = ProbeReport(
                surface=SurfaceMode.CLI_FILES,
                image_files=["/app/files/t1.png", "/app/files/t2.png"],
                raw_summary="surface=cli_files",
            )
            fake_ocr = OCRResult(
                lines=[],
                rows=["Row A | ☑"],
                full_text="Bảng kiểm soát\nRow A | ☑",
                box_count=5,
                det_s=0.1,
                rec_s=0.2,
                has_checkbox_hint=True,
                is_handwritten_hint=False,
                image_size=(400, 300),
                checkbox_count=1,
                has_red_stamp_hint=False,
            )
            swift_resp = {
                "doc_type": "table",
                "key_fields": {},
                "line_items": [],
                "so_tien_bang_so": None,
                "so_tien_bang_chu": None,
                "has_red_stamp": False,
                "has_signature": False,
                "dates": [],
                "ids": [],
                "raw_text": "Row A | ☑",
                "uncertainty_notes": [],
            }
            dossier_resp = {
                "task_summary": "Check tables.",
                "rules": [],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }
            gw = MockGateway([swift_resp, dossier_resp])

            async def _fake_ocr_async(path: Path, **kwargs: Any) -> OCRResult:
                return fake_ocr

            with (
                patch("st_osv.ingestion.MAX_VLM_VISUAL_CALLS", 1),
                patch("st_osv.ingestion.ocr_image_async", side_effect=_fake_ocr_async),
            ):
                dossier = asyncio.run(run_ingestion(env, "Check tables", probe, gw, work_dir))

            self.assertEqual(len(dossier.visual_findings), 2)
            self.assertEqual(dossier.visual_findings[1]["dual_read"]["source"], "local_cpu_ocr")
            self.assertIn("☑", dossier.visual_findings[1]["raw_text"])

    def test_compact_visual_findings_for_dossier_never_truncates_mid_json(self) -> None:
        findings = [
            {
                "source": f"/app/files/p{i}.pdf#page=1",
                "doc_type": "ocr_printed",
                "raw_text": f"Page {i} content " + ("A" * 400),
                "ocr_rows": ["duplicate row " * 30],
                "image_meta": {"width": 1000, "height": 1200},
                "local_ocr_text": "duplicate local text " * 20,
                "uncertainty_notes": [],
            }
            for i in range(10)
        ]
        compact = _compact_visual_findings_for_dossier(findings, budget_chars=1500)
        parsed = json.loads(compact)
        self.assertIsInstance(parsed, list)
        self.assertNotIn("ocr_rows", compact)
        self.assertNotIn("image_meta", compact)
        self.assertNotIn("duplicate local text", compact)
        self.assertIn("omitted_due_to_visual_budget_count", parsed[-1])

    def test_empty_vlm_payload_falls_back_to_local_ocr_and_swift(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            p1 = work_dir / "t1.png"
            _make_sample_png(p1, size=(400, 300))
            env = MockEnvironment(files_to_copy={"/app/files/t1.png": p1})
            probe = ProbeReport(
                surface=SurfaceMode.CLI_FILES,
                image_files=["/app/files/t1.png"],
                raw_summary="surface=cli_files",
            )
            fake_ocr = OCRResult(
                lines=[],
                rows=["Row A | ☑"],
                full_text="Bảng kiểm soát\nRow A | ☑",
                box_count=5,
                det_s=0.1,
                rec_s=0.2,
                has_checkbox_hint=True,
                is_handwritten_hint=False,
                image_size=(400, 300),
                checkbox_count=1,
                has_red_stamp_hint=False,
            )
            dossier_resp = {
                "task_summary": "Check table.",
                "rules": [],
                "exceptions": [],
                "reason_code_priority": [],
                "scope_constraints": [],
                "output_requirements": [],
                "ambiguities": [],
                "is_read_only_app": False,
                "high_complexity": False,
            }
            # Simulate governor returning empty {} on unrecoverable VLM JSON/timeout
            gw = MockGateway([{}, dossier_resp])

            async def _fake_ocr_async(path: Path, **kwargs: Any) -> OCRResult:
                return fake_ocr

            with patch("st_osv.ingestion.ocr_image_async", side_effect=_fake_ocr_async):
                dossier = asyncio.run(run_ingestion(env, "Check table", probe, gw, work_dir))

            self.assertEqual(len(dossier.visual_findings), 1)
            self.assertEqual(dossier.visual_findings[0]["dual_read"]["source"], "local_cpu_ocr")
            self.assertIn("☑", dossier.visual_findings[0]["raw_text"])


if __name__ == "__main__":
    unittest.main()
