"""Unit tests for b0009 atomic commit, Layer 1/2 verifier, and form helper fixes."""

from __future__ import annotations

import base64
import http.server
import json
import socketserver
import subprocess
import tempfile
import threading
import unittest
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from st_osv.helpers_bundle import KIT_HELPERS_SOURCE
from st_osv.types import (
    CaseDossier,
    DecisionContract,
    ExecutionResult,
    LLMResponse,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)
from st_osv.verifier import _COMMIT_MARKER, _COMMIT_SCRIPT, verify_candidate


def _run_embedded_script_locally(cmd: str) -> SimpleNamespace:
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    return SimpleNamespace(stdout=proc.stdout, stderr=proc.stderr, return_code=proc.returncode)


def _make_probe(surface: SurfaceMode = SurfaceMode.HTTP_WEB) -> ProbeReport:
    return ProbeReport(
        surface=surface,
        has_gui_token=False,
        gui_url=None,
        display=None,
        has_session=(surface == SurfaceMode.HTTP_WEB),
        service_urls=["http://shop.local:8080"] if surface == SurfaceMode.HTTP_WEB else [],
        readonly_hashes={},
        files_tree=[],
        extracted_texts={},
        scanned_pdfs=[],
        image_files=[],
        xlsx_previews={},
        available_tools=["python3", "pdftotext", "libreoffice"],
        raw_summary="probe ok",
    )


def _make_dossier() -> CaseDossier:
    return CaseDossier(
        task_summary="Verify commit and schema fixes",
        rules=[],
        exceptions=[],
        reason_code_priority=[],
        scope_constraints=[],
        output_requirements=[],
        visual_findings=[],
        web_findings={},
        ambiguities=[],
        is_read_only_app=False,
        high_complexity=False,
    )


def _fake_llm_resp() -> LLMResponse:
    return LLMResponse(
        model="vnptai-hackathon-2026/v-pro",
        response_id="resp-fix-1",
        content='{"verdict": "PASS", "defects": [], "patch_instructions": ""}',
        reasoning_content=None,
        tool_calls=[],
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=40,
        total_tokens=140,
    )


class _FastHTTPServer(http.server.ThreadingHTTPServer):
    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


class TestAtomicCommitFixes(unittest.IsolatedAsyncioTestCase):
    async def test_strong_201_json_and_redirect_confirmations_not_failed_by_heuristic_readback(self) -> None:
        """Covers b0009 false negatives: s0111 (201 receipt), s0102 (201 outbox), s0104 (redirect to DH-40105)."""
        posts: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                posts.append(self.path)
                if self.path == "/api/v1/purchase-orders/DMH-6263/receipts":
                    self.send_response(201)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok": true, "id": "PN-3720"}')
                elif self.path == "/api/v1/outbox":
                    self.send_response(201)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok": true, "id": 1}')
                elif self.path == "/admin/orders/new":
                    self.send_response(302)
                    self.send_header("Location", "/admin/orders/DH-40105")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_GET(self):
                if self.path == "/api/v1/purchase-orders/DMH-6263":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    # Uses English code 'partial' instead of Vietnamese 'Nhận một phần'
                    self.wfile.write(b'{"id": "DMH-6263", "status": "partial"}')
                elif self.path == "/api/v1/mails":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"items": [{"id": "M-2103"}]}')
                elif self.path == "/admin/orders/DH-40105":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(
                        "<html><body><h1>Đơn hàng DH-40105</h1><p>Công ty TNHH Logistics Bắc Hải</p></body></html>".encode("utf-8")
                    )
                elif self.path == "/admin/orders":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    # List table renders customer name, NOT code KH-204
                    self.wfile.write(
                        "<html><body><table><tr><td>DH-40105</td><td>Công ty TNHH Logistics Bắc Hải</td></tr></table></body></html>".encode("utf-8")
                    )
                else:
                    self.send_response(404)
                    self.end_headers()

        server = _FastHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                sess = root / "session"
                sess.write_text("session=tok\n", encoding="utf-8")
                script = (
                    _COMMIT_SCRIPT.replace(
                        "__CONFIG_B64__",
                        base64.b64encode(json.dumps({"candidate_output_dir": str(root / "none"), "run_mutations": False}).encode("utf-8")).decode("ascii"),
                    )
                    .replace("__MARKER__", _COMMIT_MARKER)
                    .replace('session_path = "/app/.session"', f'session_path = "{sess}"')
                )
                ns: dict = {}
                exec(script, ns)

                muts_file = root / "muts.json"
                muts_file.write_text(
                    json.dumps(
                        [
                            {
                                "url": f"http://127.0.0.1:{port}/api/v1/purchase-orders/DMH-6263/receipts",
                                "method": "POST",
                                "content_type": "application/json",
                                "body": {"items": []},
                                "verify_url": f"http://127.0.0.1:{port}/api/v1/purchase-orders/DMH-6263",
                                "verify_contains": ["Nhận một phần"],
                            },
                            {
                                "url": f"http://127.0.0.1:{port}/api/v1/outbox",
                                "method": "POST",
                                "content_type": "application/json",
                                "body": {"to": "a@b.vn"},
                                "verify_url": f"http://127.0.0.1:{port}/api/v1/mails",
                                "verify_contains": ["PC-PC-2100"],
                            },
                            {
                                "url": f"http://127.0.0.1:{port}/admin/orders/new",
                                "method": "POST",
                                "content_type": "application/x-www-form-urlencoded",
                                "body": {"customer_id": "KH-204"},
                                "verify_url": f"http://127.0.0.1:{port}/admin/orders",
                                "verify_contains": ["KH-204"],
                            },
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                logs, errs = ns["execute_mutations"](str(muts_file))
                self.assertEqual(errs, [])
                self.assertEqual(len(logs), 3)
                self.assertEqual(len(posts), 3)  # All 3 mutations executed without aborting!
                for entry in logs:
                    self.assertTrue(entry["ok"])
                    self.assertFalse(entry["verify_ok"])
                    self.assertTrue(entry["confirmed_by_server"])
                    self.assertIn("verify_warning", entry)
        finally:
            server.shutdown()
            server.server_close()

    async def test_two_step_html_confirmation_form_auto_confirmed(self) -> None:
        """Covers b0009 d1.cap-nhat-gia-hang-loat.s0103: POST returns 'Xác nhận thao tác' interstitial."""
        state = {"SP773139": {"gia_nhap": "402400", "gia_ban": "524000"}}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                form = urllib.parse.parse_qs(raw)
                if self.path == "/quan-ly/hang-hoa/doi-gia":
                    if form.get("confirm", [""])[0] == "1":
                        state["SP773139"]["gia_nhap"] = form["gia_nhap"][0]
                        state["SP773139"]["gia_ban"] = form["gia_ban"][0]
                        self.send_response(302)
                        self.send_header("Location", "/quan-ly/hang-hoa/xem?ma=SP773139&da_luu=1")
                        self.end_headers()
                    else:
                        # Interstitial 2-step confirmation page
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.end_headers()
                        html_page = (
                            "<html><body><h1>Xác nhận thao tác</h1>"
                            "<p>Bạn sắp đổi giá mặt hàng SP773139</p>"
                            '<form method="POST" action="/quan-ly/hang-hoa/doi-gia">'
                            '<input type="hidden" name="ma" value="SP773139">'
                            f'<input type="hidden" name="gia_nhap" value="{form["gia_nhap"][0]}">'
                            f'<input type="hidden" name="gia_ban" value="{form["gia_ban"][0]}">'
                            '<input type="hidden" name="confirm" value="1">'
                            '<button type="submit">Xác nhận đổi giá</button>'
                            "</form></body></html>"
                        )
                        self.wfile.write(html_page.encode("utf-8"))
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_GET(self):
                if self.path.startswith("/quan-ly/hang-hoa/xem"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(
                        f"<html><body>SP773139 nhập={state['SP773139']['gia_nhap']} bán={state['SP773139']['gia_ban']}</body></html>".encode("utf-8")
                    )
                else:
                    self.send_response(404)
                    self.end_headers()

        server = _FastHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                sess = root / "session"
                sess.write_text("session=tok\n", encoding="utf-8")
                script = (
                    _COMMIT_SCRIPT.replace(
                        "__CONFIG_B64__",
                        base64.b64encode(json.dumps({"candidate_output_dir": str(root / "none"), "run_mutations": False}).encode("utf-8")).decode("ascii"),
                    )
                    .replace("__MARKER__", _COMMIT_MARKER)
                    .replace('session_path = "/app/.session"', f'session_path = "{sess}"')
                )
                ns: dict = {}
                exec(script, ns)

                muts_file = root / "muts.json"
                muts_file.write_text(
                    json.dumps(
                        [
                            {
                                "url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/doi-gia",
                                "method": "POST",
                                "content_type": "application/x-www-form-urlencoded",
                                "body": {"ma": "SP773139", "gia_nhap": "442600", "gia_ban": "576000"},
                                "verify_url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/xem?ma=SP773139",
                                "verify_contains": ["442600", "576000"],
                                "verify_not_contains": ["402400", "524000"],
                            }
                        ]
                    ),
                    encoding="utf-8",
                )

                logs, errs = ns["execute_mutations"](str(muts_file))
                self.assertEqual(errs, [])
                self.assertTrue(logs[0]["ok"])
                self.assertTrue(logs[0]["auto_confirmed"])
                self.assertTrue(logs[0]["verify_ok"])
                self.assertEqual(state["SP773139"], {"gia_nhap": "442600", "gia_ban": "576000"})
        finally:
            server.shutdown()
            server.server_close()

    async def test_non_auth_400_continues_remaining_independent_mutations(self) -> None:
        applied: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/bad":
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"Bad item")
                elif self.path == "/good":
                    applied.append(self.path)
                    self.send_response(201)
                    self.end_headers()
                    self.wfile.write(b'{"ok": true}')
                elif self.path == "/unauth":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b"Unauthorized")

        server = _FastHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                sess = root / "session"
                sess.write_text("session=tok\n", encoding="utf-8")
                script = (
                    _COMMIT_SCRIPT.replace(
                        "__CONFIG_B64__",
                        base64.b64encode(json.dumps({"candidate_output_dir": str(root / "none"), "run_mutations": False}).encode("utf-8")).decode("ascii"),
                    )
                    .replace("__MARKER__", _COMMIT_MARKER)
                    .replace('session_path = "/app/.session"', f'session_path = "{sess}"')
                )
                ns: dict = {}
                exec(script, ns)

                p = root / "m.json"
                p.write_text(
                    json.dumps(
                        [
                            {"url": f"http://127.0.0.1:{port}/bad", "method": "POST", "body": {}},
                            {"url": f"http://127.0.0.1:{port}/good", "method": "POST", "body": {}},
                        ]
                    ),
                    encoding="utf-8",
                )
                logs, errs = ns["execute_mutations"](str(p))
                self.assertEqual(len(logs), 2)
                self.assertFalse(logs[0]["ok"])
                self.assertTrue(logs[1]["ok"])
                self.assertEqual(applied, ["/good"])
                self.assertEqual(len(errs), 1)

                # Auth failure (401) still breaks early
                applied.clear()
                p2 = root / "m2.json"
                p2.write_text(
                    json.dumps(
                        [
                            {"url": f"http://127.0.0.1:{port}/unauth", "method": "POST", "body": {}},
                            {"url": f"http://127.0.0.1:{port}/good", "method": "POST", "body": {}},
                        ]
                    ),
                    encoding="utf-8",
                )
                logs2, errs2 = ns["execute_mutations"](str(p2))
                self.assertEqual(len(logs2), 1)
                self.assertEqual(applied, [])
                self.assertEqual(len(errs2), 1)
        finally:
            server.shutdown()
            server.server_close()


class TestLayer1AndCriticFixes(unittest.IsolatedAsyncioTestCase):
    async def test_layer1_handles_nested_keys_empty_subarrays_directories_and_non_file_specs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand = root / "cand"
            (cand / "da_sap_xep").mkdir(parents=True)
            (cand / "da_sap_xep" / "doc.pdf").write_bytes(b"%PDF-1.4")
            (cand / "answer.json").write_text(
                json.dumps(
                    {
                        "chenh_lech": [
                            {"phieu_giao": "PG-1", "ma_hang": "MH-1", "loai": "GIAO_THIEU", "so_luong": 5}
                        ],
                        "tu_choi": [],
                        "tong_gia_tri_nhap": 100000,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            contract = DecisionContract(
                scope_filter="all",
                rules_ordered=[],
                reason_code_priority=[],
                output_specs=[
                    {
                        "path": "/app/output/answer.json",
                        "format": "json",
                        "required_keys_or_columns": [
                            "chenh_lech",
                            "chenh_lech[].phieu_giao (string)",
                            "chenh_lech[].ma_hang",
                            "chenh_lech[].loai",
                            "chenh_lech[].so_luong (integer)",
                            "tu_choi",
                            "tu_choi[].phieu_giao",
                            "tong_gia_tri_nhap (signed integer VND)",
                        ],
                        "constraints": "",
                    },
                    {"path": "/app/output/da_sap_xep/", "format": "dir", "required_keys_or_columns": [], "constraints": ""},
                    {"path": "/tmp/work/staged_mutations.json", "format": "json", "required_keys_or_columns": ["url"], "constraints": ""},
                    {"path": "N/A – output is form submission inside GUI (no file written to /app/output)", "format": "", "required_keys_or_columns": [], "constraints": ""},
                ],
                assertions=[],
                execution_steps=[],
                is_read_only_app=False,
                mutation_policy="",
            )
            exec_res = ExecutionResult(True, str(cand), None, False, "ok", [], {})
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            gw = MagicMock()
            gw.seconds_remaining.return_value = 60.0
            gw.complete_json = AsyncMock()

            verdict = await verify_candidate(
                env, "test", _make_probe(SurfaceMode.CLI_FILES), _make_dossier(), contract, exec_res, gw, root
            )
            self.assertEqual(verdict.deterministic_errors, [])
            self.assertEqual(verdict.verdict, "PASS")

            # Also verify a genuinely missing nested sub-key IS still caught!
            (cand / "answer.json").write_text(
                json.dumps({"chenh_lech": [{"phieu_giao": "PG-1"}], "tu_choi": [], "tong_gia_tri_nhap": 100}),
                encoding="utf-8",
            )
            verdict2 = await verify_candidate(
                env, "test", _make_probe(SurfaceMode.CLI_FILES), _make_dossier(), contract, exec_res, gw, root
            )
            self.assertEqual(verdict2.verdict, "FAIL")
            self.assertTrue(any("chenh_lech[].ma_hang" in e for e in verdict2.deterministic_errors))

    async def test_critic_short_circuits_empty_failed_round_and_recovers_from_pro_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand = root / "cand"
            cand.mkdir()

            contract = DecisionContract(
                scope_filter="all",
                rules_ordered=[],
                reason_code_priority=[],
                output_specs=[{"path": "/app/output/answer.json", "format": "json", "required_keys_or_columns": [], "constraints": ""}],
                assertions=[],
                execution_steps=[],
                is_read_only_app=False,
                mutation_policy="",
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))

            # 1) Empty failed round short-circuits without calling PRO Critic
            gw1 = MagicMock()
            gw1.seconds_remaining.return_value = 350.0
            gw1.complete_json = AsyncMock()
            empty_fail = ExecutionResult(False, str(cand), None, False, "max_turns=16", ["Reached max_turns=16"], {})
            v_short = await verify_candidate(
                env, "test", _make_probe(SurfaceMode.CLI_FILES), _make_dossier(), contract, empty_fail, gw1, root
            )
            self.assertEqual(v_short.verdict, "FAIL")
            gw1.complete_json.assert_not_called()

            # 2) PRO medium ValueError retries once with low and succeeds
            (cand / "answer.json").write_text('{"ok": 1}', encoding="utf-8")
            ok_exec = ExecutionResult(True, str(cand), None, False, "done", [], {})
            gw2 = MagicMock()
            gw2.seconds_remaining.return_value = 350.0
            gw2.complete_json = AsyncMock(
                side_effect=[
                    ValueError("Empty content with finish_reason='length'"),
                    ({"verdict": "PASS", "defects": [], "patch_instructions": ""}, _fake_llm_resp()),
                ]
            )
            v_retry = await verify_candidate(
                env, "test", _make_probe(SurfaceMode.CLI_FILES), _make_dossier(), contract, ok_exec, gw2, root
            )
            self.assertEqual(v_retry.verdict, "PASS")
            self.assertEqual(gw2.complete_json.call_count, 2)
            self.assertEqual(gw2.complete_json.call_args_list[0].kwargs["reasoning_effort"], "medium")
            self.assertEqual(gw2.complete_json.call_args_list[1].kwargs["reasoning_effort"], "low")
            # Ensure staging architecture note is in system prompt
            sys_prompt = gw2.complete_json.call_args_list[0].args[1][0]["content"]
            self.assertIn("STAGING ARCHITECTURE", sys_prompt)
            self.assertIn("/tmp/work/candidate_output/", sys_prompt)

            # 3) complete_json returning ({}, resp) (governor graceful fallback) retries at low and recovers
            gw3 = MagicMock()
            gw3.seconds_remaining.return_value = 350.0
            gw3.complete_json = AsyncMock(
                side_effect=[
                    ({}, _fake_llm_resp()),
                    ({"verdict": "PASS", "defects": [], "patch_instructions": ""}, _fake_llm_resp()),
                ]
            )
            v_empty_retry = await verify_candidate(
                env, "test", _make_probe(SurfaceMode.CLI_FILES), _make_dossier(), contract, ok_exec, gw3, root
            )
            self.assertEqual(v_empty_retry.verdict, "PASS")
            self.assertEqual(gw3.complete_json.call_count, 2)
            self.assertEqual(gw3.complete_json.call_args_list[0].kwargs["reasoning_effort"], "medium")
            self.assertEqual(gw3.complete_json.call_args_list[1].kwargs["reasoning_effort"], "low")

            # 4) complete_json returning ({}, resp) on both medium and low falls back cleanly to Layer 1 PASS
            gw4 = MagicMock()
            gw4.seconds_remaining.return_value = 350.0
            gw4.complete_json = AsyncMock(
                side_effect=[
                    ({}, _fake_llm_resp()),
                    ({}, _fake_llm_resp()),
                ]
            )
            v_layer1_fb = await verify_candidate(
                env, "test", _make_probe(SurfaceMode.CLI_FILES), _make_dossier(), contract, ok_exec, gw4, root
            )
            self.assertEqual(v_layer1_fb.verdict, "PASS")
            self.assertEqual(v_layer1_fb.defects, [])
            self.assertEqual(gw4.complete_json.call_count, 2)

            # 5) Layer 1 fallback still returns FAIL when deterministic_errors is non-empty
            (cand / "answer.json").write_text("{bad json", encoding="utf-8")
            gw5 = MagicMock()
            gw5.seconds_remaining.return_value = 250.0  # starts at low
            gw5.complete_json = AsyncMock(return_value=({}, _fake_llm_resp()))
            v_layer1_fail = await verify_candidate(
                env, "test", _make_probe(SurfaceMode.CLI_FILES), _make_dossier(), contract, ok_exec, gw5, root
            )
            self.assertEqual(v_layer1_fail.verdict, "FAIL")
            self.assertTrue(v_layer1_fail.deterministic_errors)
            self.assertEqual(gw5.complete_json.call_count, 1)


class TestHelpersBuildFormMutation(unittest.TestCase):
    def test_parse_html_default_body_required_fields_and_build_form_mutation(self) -> None:
        ns: dict = {}
        exec(KIT_HELPERS_SOURCE, ns)
        parse_html = ns["parse_html"]
        build_form_mutation = ns["build_form_mutation"]

        html_doc = """
        <html><body>
          <form action="/quan-ly/chung-tu-kho/dieu-chinh-kiem-ke" method="POST">
            <input type="hidden" name="csrf" value="abc">
            <select name="ma_kho" required>
              <option value="KHO-HK" selected>Kho Hòa Khánh</option>
              <option value="KHO-LB">Kho Long Biên</option>
            </select>
            <input type="text" name="ma_hang" required>
            <textarea name="ly_do" required></textarea>
            <button type="submit" name="btn" value="save">Lưu</button>
          </form>
        </body></html>
        """
        parsed = parse_html(html_doc, base_url="http://shop.local:8080/quan-ly/ton-kho/kiem-ke")
        form = parsed["forms"][0]
        self.assertEqual(form["resolved_action"], "http://shop.local:8080/quan-ly/chung-tu-kho/dieu-chinh-kiem-ke")
        self.assertEqual(form["default_body"], {"csrf": "abc", "ma_kho": "KHO-HK", "ma_hang": "", "ly_do": ""})
        self.assertEqual(form["required_fields"], ["ma_kho", "ma_hang", "ly_do"])

        # Missing required field raises ValueError immediately in Stage 3A!
        with self.assertRaises(ValueError) as ctx:
            build_form_mutation(form, {"ma_hang": "SP-1"})
        self.assertIn("ly_do", str(ctx.exception))

        # Valid overrides produce ready-to-stage mutation preserving hidden CSRF & resolved_action
        mut = build_form_mutation(
            form,
            {"ma_kho": "KHO-LB", "ma_hang": "SP-1", "ly_do": "Kiểm kê cuối kỳ"},
            description="Adjust SP-1",
            submit_name="btn",
        )
        self.assertEqual(mut["url"], "http://shop.local:8080/quan-ly/chung-tu-kho/dieu-chinh-kiem-ke")
        self.assertEqual(mut["method"], "POST")
        self.assertEqual(mut["body"]["csrf"], "abc")
        self.assertEqual(mut["body"]["ma_kho"], "KHO-LB")
        self.assertEqual(mut["body"]["ly_do"], "Kiểm kê cuối kỳ")
        self.assertEqual(mut["body"]["btn"], "save")


if __name__ == "__main__":
    unittest.main()
