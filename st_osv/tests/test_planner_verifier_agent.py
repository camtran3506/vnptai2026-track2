"""Unit tests for planner.py, verifier.py, and STOSVAgent end-to-end orchestration."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
from openai import APIConnectionError, APITimeoutError
from PIL import Image

from st_osv.agent import STOSVAgent
from st_osv.planner import build_contract
from st_osv.types import (
    CaseDossier,
    CriticVerdict,
    DecisionContract,
    ExecutionResult,
    LLMResponse,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)
from st_osv.verifier import (
    _COMMIT_MARKER,
    _VERIFY_MARKER,
    atomic_commit,
    verify_candidate,
)


def _make_probe(
    surface: SurfaceMode = SurfaceMode.CLI_FILES,
    readonly_hashes: dict[str, dict[str, str]] | None = None,
) -> ProbeReport:
    return ProbeReport(
        surface=surface,
        has_gui_token=(surface == SurfaceMode.GUI_HTTP),
        gui_url="http://gui.local:8000" if surface == SurfaceMode.GUI_HTTP else None,
        display=":99" if surface == SurfaceMode.GUI_X11 else None,
        has_session=(surface == SurfaceMode.HTTP_WEB),
        service_urls=["http://shop.local:8000"] if surface == SurfaceMode.HTTP_WEB else [],
        readonly_hashes={} if readonly_hashes is None else readonly_hashes,
        files_tree=[{"path": "/app/files/a.txt", "size": 100, "ext": ".txt"}],
        extracted_texts={"/app/files/a.txt": "sample policy text"},
        scanned_pdfs=[],
        image_files=[],
        xlsx_previews={"/app/files/data.xlsx": {"sheets": ["Sheet1"]}},
        available_tools=["pdftotext", "libreoffice"],
        raw_summary="probe ok",
    )


def _make_dossier(
    *,
    high_complexity: bool = False,
    ambiguities: list[str] | None = None,
    is_read_only_app: bool = False,
) -> CaseDossier:
    return CaseDossier(
        task_summary="Filter and summarize orders",
        rules=["Rule 1: only approved orders", "Rule 2: round VND to integer"],
        exceptions=["Exception A: VIP orders get priority"],
        reason_code_priority=["ERR_FRAUD", "ERR_MISSING", "OK"],
        scope_constraints=["Date >= 2026-01-01"],
        output_requirements=[
            {
                "path": "/app/output/result.json",
                "format": "json",
                "required_keys_or_columns": ["total_vnd", "items"],
                "constraints": "UTF-8 JSON",
            }
        ],
        visual_findings=[{"doc_type": "invoice", "raw_text": "x" * 2000}],
        web_findings={"pages": [{"url": "http://shop.local", "html": "<div>" + "a" * 5000 + "</div>"}]},
        ambiguities=list(ambiguities or []),
        is_read_only_app=is_read_only_app,
        high_complexity=high_complexity,
    )


def _make_contract(*, is_read_only_app: bool = False) -> DecisionContract:
    return DecisionContract(
        scope_filter="2026 orders only",
        rules_ordered=["Exception A", "Rule 1", "Rule 2"],
        reason_code_priority=["ERR_FRAUD", "ERR_MISSING", "OK"],
        output_specs=[
            {
                "path": "/app/output/result.json",
                "format": "json",
                "required_keys_or_columns": ["total_vnd"],
                "constraints": "",
            }
        ],
        assertions=["total_vnd is integer"],
        execution_steps=["compute", "write /tmp/work/candidate_output/result.json"],
        is_read_only_app=is_read_only_app,
        mutation_policy="read-only" if is_read_only_app else "stage mutations",
    )


def _fake_llm_resp(model: str = "vnptai-hackathon-2026/v-pro") -> LLMResponse:
    return LLMResponse(
        model=model,
        response_id="resp-123",
        content="{}",
        reasoning_content=None,
        tool_calls=[],
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
    )


def _run_embedded_script_locally(cmd: str) -> SimpleNamespace:
    """Extract and run the base64 python3 -c script inside a local subprocess? Or exec directly."""
    import subprocess

    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    return SimpleNamespace(stdout=proc.stdout, stderr=proc.stderr, return_code=proc.returncode)


class TestPlanner(unittest.IsolatedAsyncioTestCase):
    async def test_build_contract_low_when_simple_or_minor_ambiguities(self) -> None:
        gateway = MagicMock()
        gateway.seconds_remaining.return_value = 400.0
        gateway.complete_json = AsyncMock(
            return_value=(
                {
                    "scope_filter": "approved orders",
                    "rules_ordered": ["r1"],
                    "reason_code_priority": ["OK"],
                    "output_specs": [
                        {
                            "path": "/app/output/out.csv",
                            "format": "csv",
                            "required_keys_or_columns": ["id"],
                            "constraints": "",
                        }
                    ],
                    "assertions": ["id unique"],
                    "execution_steps": ["parse", "write"],
                    "is_read_only_app": False,
                    "mutation_policy": "no external writes",
                },
                _fake_llm_resp(),
            )
        )

        contract = await build_contract(
            "Summarize orders", _make_probe(), _make_dossier(), gateway
        )
        self.assertEqual(contract.scope_filter, "approved orders")
        _, kwargs = gateway.complete_json.call_args
        self.assertEqual(gateway.complete_json.call_args.args[0], ModelTier.PRO)
        self.assertEqual(kwargs["reasoning_effort"], "low")
        self.assertEqual(kwargs["max_tokens"], 8192)
        # Ensure huge visual/web blobs were compacted
        user_msg = gateway.complete_json.call_args.args[1][1]["content"]
        self.assertNotIn("a" * 5000, user_msg)
        self.assertNotIn("x" * 2000, user_msg)
        self.assertNotIn("deadbeef", user_msg)

        # Minor ambiguity without high_complexity must NOT escalate to xhigh/medium
        await build_contract(
            "Minor note",
            _make_probe(),
            _make_dossier(high_complexity=False, ambiguities=["Missing cutoff date"]),
            gateway,
        )
        self.assertEqual(gateway.complete_json.call_args.kwargs["reasoning_effort"], "low")
        self.assertEqual(gateway.complete_json.call_args.kwargs["max_tokens"], 8192)

    async def test_build_contract_medium_only_for_non_gui_high_complexity_and_never_xhigh(self) -> None:
        gateway = MagicMock()
        gateway.seconds_remaining.return_value = 400.0
        gateway.complete_json = AsyncMock(return_value=({}, _fake_llm_resp()))

        # Non-GUI high_complexity=True with >=360s -> medium (never xhigh even with >2 ambiguities)
        await build_contract(
            "Complex task",
            _make_probe(SurfaceMode.CLI_FILES),
            _make_dossier(high_complexity=True, ambiguities=["a1", "a2", "a3", "a4"]),
            gateway,
        )
        self.assertEqual(gateway.complete_json.call_args.kwargs["reasoning_effort"], "medium")
        self.assertEqual(gateway.complete_json.call_args.kwargs["max_tokens"], 8192)

        # GUI tasks ALWAYS use low even when high_complexity=True and >=360s
        for gui_surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11):
            await build_contract(
                "Complex GUI task",
                _make_probe(gui_surface),
                _make_dossier(high_complexity=True, ambiguities=["a1", "a2", "a3"]),
                gateway,
            )
            self.assertEqual(gateway.complete_json.call_args.kwargs["reasoning_effort"], "low")
            self.assertEqual(gateway.complete_json.call_args.kwargs["max_tokens"], 8192)

        # Non-GUI high_complexity=True with 300s remaining (<360s) -> low
        gateway.seconds_remaining.return_value = 300.0
        await build_contract(
            "Complex task lower budget",
            _make_probe(SurfaceMode.HTTP_WEB),
            _make_dossier(high_complexity=True, ambiguities=["a1", "a2", "a3"]),
            gateway,
        )
        self.assertEqual(gateway.complete_json.call_args.kwargs["reasoning_effort"], "low")
        self.assertEqual(gateway.complete_json.call_args.kwargs["max_tokens"], 8192)

    async def test_build_contract_low_time_downgrade_and_read_only_enforcement(self) -> None:
        gateway = MagicMock()
        gateway.seconds_remaining.return_value = 180.0
        gateway.complete_json = AsyncMock(
            return_value=(
                {
                    "is_read_only_app": False,
                    "mutation_policy": "allow POST",
                },
                _fake_llm_resp(),
            )
        )

        dossier = _make_dossier(high_complexity=True, ambiguities=["a1", "a2", "a3"], is_read_only_app=True)
        contract = await build_contract("Audit only", _make_probe(SurfaceMode.HTTP_WEB), dossier, gateway)
        self.assertEqual(gateway.complete_json.call_args.kwargs["reasoning_effort"], "low")
        self.assertEqual(gateway.complete_json.call_args.kwargs["max_tokens"], 8192)
        self.assertTrue(contract.is_read_only_app)
        self.assertIn("FORBIDDEN", contract.mutation_policy)
        # Fallback seeded from dossier.output_requirements and reason_code_priority
        self.assertEqual(contract.output_specs[0]["path"], "/app/output/result.json")
        self.assertEqual(contract.reason_code_priority, ["ERR_FRAUD", "ERR_MISSING", "OK"])

    async def test_build_contract_fallback_on_pro_timeout_or_length_and_compacts_rambling_dossier(self) -> None:
        # 1. PRO returns empty dict with finish_reason='length' -> falls back to SWIFT
        gateway = MagicMock()
        gateway.seconds_remaining.return_value = 300.0
        length_resp = LLMResponse("p/v-pro", "r1", "", "think", [], "length", 100, 8192, 8292)
        swift_resp = _fake_llm_resp("p/v-swift")
        gateway.complete_json = AsyncMock(
            side_effect=[
                ({}, length_resp),
                (
                    {
                        "scope_filter": "Accounting pending only",
                        "rules_ordered": ["Check policy PDF"],
                        "output_specs": [{"path": "/app/output/answer.json", "format": "json"}],
                    },
                    swift_resp,
                ),
            ]
        )
        rambling_dossier = _make_dossier(is_read_only_app=True)
        rambling_dossier.exceptions = ["rambling " * 500]

        contract = await build_contract(
            "Process accounting requests", _make_probe(SurfaceMode.HTTP_WEB), rambling_dossier, gateway
        )
        self.assertEqual(gateway.complete_json.await_count, 2)
        self.assertEqual(gateway.complete_json.call_args_list[0].args[0], ModelTier.PRO)
        self.assertEqual(gateway.complete_json.call_args_list[1].args[0], ModelTier.SWIFT)
        self.assertEqual(gateway.complete_json.call_args_list[1].kwargs["stage"], "planner_fallback_swift")
        self.assertEqual(contract.scope_filter, "Accounting pending only")
        self.assertTrue(contract.is_read_only_app)
        # Ensure rambling exception was truncated in prompt
        prompt_text = gateway.complete_json.call_args_list[0].args[1][1]["content"]
        self.assertNotIn("rambling " * 300, prompt_text)

        # 2. Both PRO and SWIFT raise APITimeoutError -> deterministic fallback contract from dossier
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        gateway2 = MagicMock()
        gateway2.seconds_remaining.return_value = 200.0
        gateway2.complete_json = AsyncMock(side_effect=APITimeoutError(request=req))
        contract2 = await build_contract(
            "Audit orders", _make_probe(SurfaceMode.CLI_FILES), _make_dossier(is_read_only_app=True), gateway2
        )
        self.assertTrue(contract2.is_read_only_app)
        self.assertIn("FORBIDDEN", contract2.mutation_policy)
        self.assertEqual(contract2.output_specs[0]["path"], "/app/output/result.json")
        self.assertEqual(contract2.rules_ordered, ["Rule 1: only approved orders", "Rule 2: round VND to integer"])

    async def test_build_contract_overrides_false_positive_readonly_on_web_mutation_tasks(self) -> None:
        """Reproduces d5.xep-lich-phong-van.s0001: '(không sửa tệp gốc)' must NOT lock is_read_only_app=True."""
        gateway = MagicMock()
        gateway.seconds_remaining.return_value = 400.0
        gateway.complete_json = AsyncMock(
            return_value=(
                {
                    "scope_filter": "all candidates",
                    "rules_ordered": ["Reply 1 email per candidate"],
                    "is_read_only_app": True,
                    "mutation_policy": "FORBIDDEN: read-only app",
                },
                _fake_llm_resp(),
            )
        )
        # Dossier falsely marked is_read_only_app=True because of "(không sửa tệp gốc)"
        false_ro_dossier = _make_dossier(is_read_only_app=True)
        d5_instruction = (
            "Hãy đọc toàn bộ thư trong hộp thư `http://mail.local:8080/mail` "
            "và quy chế tại `/app/files/quy_che_phong_van.pdf` (không sửa tệp gốc):\n"
            "- Trả lời đúng **1 thư** cho mỗi ứng viên qua `http://mail.local:8080/mail`."
        )
        contract = await build_contract(
            d5_instruction, _make_probe(SurfaceMode.HTTP_WEB), false_ro_dossier, gateway
        )
        self.assertFalse(contract.is_read_only_app)
        self.assertIn("staged_mutations.json", contract.mutation_policy)
        self.assertNotIn("FORBIDDEN", contract.mutation_policy)
        # System prompt explicitly warns against local file guard confusion
        sys_prompt = gateway.complete_json.call_args.args[1][0]["content"]
        self.assertIn("không sửa tệp gốc", sys_prompt)

        # Genuine lookup-only web task (d1.tra-cuu-doanh-so.s0001) MUST stay strictly read-only
        gateway_ro = MagicMock()
        gateway_ro.seconds_remaining.return_value = 400.0
        gateway_ro.complete_json = AsyncMock(
            return_value=(
                {
                    "scope_filter": "Q1 sales",
                    "is_read_only_app": False,
                    "mutation_policy": "allow writes",
                },
                _fake_llm_resp(),
            )
        )
        d1_instruction = (
            "Tra cứu trên trang quản trị bán hàng tại http://shop.local:8080/admin.\n"
            "Đây là việc tra cứu: không tạo, sửa, hủy hay xóa bất cứ thứ gì trên trang quản trị."
        )
        ro_contract = await build_contract(
            d1_instruction, _make_probe(SurfaceMode.HTTP_WEB), _make_dossier(is_read_only_app=False), gateway_ro
        )
        self.assertTrue(ro_contract.is_read_only_app)
        self.assertIn("FORBIDDEN", ro_contract.mutation_policy)


class TestVerifier(unittest.IsolatedAsyncioTestCase):
    async def test_layer1_catches_readonly_hash_change_and_bad_json_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ro_dir = root / "ro_files"
            cand_dir = root / "cand"
            ro_dir.mkdir()
            cand_dir.mkdir()

            f_ro = ro_dir / "policy.txt"
            f_ro.write_text("tampered content", encoding="utf-8")
            (ro_dir / "extra.txt").write_text("unexpected", encoding="utf-8")

            # Invalid JSON and CSV missing column
            (cand_dir / "result.json").write_text("{bad json", encoding="utf-8")
            (cand_dir / "rows.csv").write_text("col_a,col_b\n1,2\n", encoding="utf-8")

            probe = _make_probe(readonly_hashes={str(ro_dir): {"policy.txt": "000000"}})
            contract = DecisionContract(
                scope_filter="all",
                rules_ordered=[],
                reason_code_priority=[],
                output_specs=[
                    {"path": "/app/output/result.json", "format": "json", "required_keys_or_columns": ["total"], "constraints": ""},
                    {"path": "/app/output/rows.csv", "format": "csv", "required_keys_or_columns": ["col_a", "required_col"], "constraints": "exact 2 rows"},
                ],
                assertions=[],
                execution_steps=[],
                is_read_only_app=False,
                mutation_policy="",
            )
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="ok",
                errors=[],
                artifacts_notes={},
            )

            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))

            # LLM erroneously says PASS — verifier MUST override to FAIL
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 300.0
            gateway.complete_json = AsyncMock(
                return_value=({"verdict": "PASS", "defects": [], "patch_instructions": ""}, _fake_llm_resp())
            )

            verdict = await verify_candidate(
                env, "do task", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            self.assertEqual(verdict.verdict, "FAIL")
            joined = "\n".join(verdict.deterministic_errors)
            self.assertIn("modified", joined)
            self.assertIn("added", joined)
            self.assertIn("Invalid UTF-8 JSON", joined)
            self.assertIn("missing required columns", joined)
            self.assertIn("expected 2 data rows", joined)

    async def test_layer1_catches_readonly_app_mutation_and_low_time_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            (cand_dir / "result.json").write_text('{"total_vnd": 100}', encoding="utf-8")
            mut_path = root / "staged_mutations.json"
            mut_path.write_text(
                json.dumps([{"url": "http://shop.local/delete", "method": "POST", "body": {"id": 1}}]),
                encoding="utf-8",
            )

            probe = _make_probe(surface=SurfaceMode.HTTP_WEB, readonly_hashes={})
            contract = _make_contract(is_read_only_app=True)
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=str(mut_path),
                gui_applied=False,
                stdout_summary="done",
                errors=[],
                artifacts_notes={},
            )

            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))

            # Low time budget skips Layer 2 LLM call
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 60.0
            gateway.complete_json = AsyncMock()

            verdict = await verify_candidate(
                env, "read only", probe, _make_dossier(is_read_only_app=True), contract, exec_res, gateway, root
            )
            gateway.complete_json.assert_not_called()
            self.assertEqual(verdict.verdict, "FAIL")
            self.assertTrue(any("Read-only app violation" in e for e in verdict.deterministic_errors))

    async def test_critic_fail_then_pass_and_gui_screenshot_attached(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            confirm_img = root / "gui_confirm.png"
            Image.new("RGB", (64, 48), (120, 180, 220)).save(confirm_img)

            probe = _make_probe(surface=SurfaceMode.GUI_HTTP, readonly_hashes={})
            contract = _make_contract(is_read_only_app=False)
            contract.output_specs = []
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(root / "empty_cand"),
                staged_mutations_path=None,
                gui_applied=True,
                stdout_summary="clicked approve",
                errors=[],
                artifacts_notes={"gui_confirm_path": str(confirm_img)},
            )

            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))

            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 250.0
            gateway.complete_json = AsyncMock(
                side_effect=[
                    (
                        {"verdict": "FAIL", "defects": ["Wrong reason code"], "patch_instructions": "Select ERR_FRAUD"},
                        _fake_llm_resp(),
                    ),
                    (
                        {"verdict": "PASS", "defects": [], "patch_instructions": ""},
                        _fake_llm_resp(),
                    ),
                ]
            )

            v1 = await verify_candidate(
                env, "Approve via GUI", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            self.assertEqual(v1.verdict, "FAIL")
            self.assertEqual(v1.defects, ["Wrong reason code"])
            self.assertEqual(gateway.complete_json.call_args_list[0].kwargs["reasoning_effort"], "low")
            self.assertEqual(gateway.complete_json.call_args_list[0].kwargs["max_tokens"], 8192)
            # Ensure screenshot is in user message, NEVER system
            msgs = gateway.complete_json.call_args_list[0].args[1]
            self.assertIsInstance(msgs[0]["content"], str)
            self.assertIsInstance(msgs[1]["content"], list)
            self.assertEqual(msgs[1]["content"][1]["type"], "image_url")
            self.assertTrue(msgs[1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

            # With >=300s remaining, Critic uses medium regardless of high_complexity
            gateway.seconds_remaining.return_value = 320.0
            v2 = await verify_candidate(
                env, "Approve via GUI", probe, _make_dossier(high_complexity=False), contract, exec_res, gateway, root
            )
            self.assertEqual(v2.verdict, "PASS")
            self.assertEqual(v2.defects, [])
            self.assertEqual(gateway.complete_json.call_args_list[1].kwargs["reasoning_effort"], "medium")

    async def test_layer1_catches_xlsx_formula_error(self) -> None:
        import zipfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            xlsx_path = cand_dir / "report.xlsx"
            with zipfile.ZipFile(xlsx_path, "w") as zf:
                zf.writestr("[Content_Types].xml", "<Types/>")
                zf.writestr(
                    "xl/workbook.xml",
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheets><sheet name="Summary" sheetId="1"/></sheets></workbook>',
                )
                zf.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1"><c r="A1" t="e"><f>1/0</f><v>#DIV/0!</v></c></row></sheetData>'
                    "</worksheet>",
                )

            probe = _make_probe(readonly_hashes={})
            contract = DecisionContract(
                scope_filter="all",
                rules_ordered=[],
                reason_code_priority=[],
                output_specs=[
                    {"path": "/app/output/report.xlsx", "format": "xlsx", "required_keys_or_columns": [], "constraints": ""}
                ],
                assertions=[],
                execution_steps=[],
                is_read_only_app=False,
                mutation_policy="",
            )
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="ok",
                errors=[],
                artifacts_notes={},
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 60.0
            gateway.complete_json = AsyncMock()

            verdict = await verify_candidate(
                env, "Generate report.xlsx", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            self.assertEqual(verdict.verdict, "FAIL")
            self.assertTrue(any("#DIV/0!" in e for e in verdict.deterministic_errors))

    async def test_layer1_catches_object_vs_list_schema_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            (cand_dir / "result.json").write_text("[]", encoding="utf-8")

            probe = _make_probe(readonly_hashes={})
            contract = DecisionContract(
                scope_filter="all",
                rules_ordered=[],
                reason_code_priority=[],
                output_specs=[
                    {
                        "path": "/app/output/result.json",
                        "format": "json",
                        "required_keys_or_columns": ["q1", "q2"],
                        "constraints": "JSON object with answers",
                    }
                ],
                assertions=[],
                execution_steps=[],
                is_read_only_app=False,
                mutation_policy="",
            )
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="done",
                errors=[],
                artifacts_notes={},
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 60.0
            gateway.complete_json = AsyncMock()

            verdict = await verify_candidate(
                env, "Answer questions", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            self.assertEqual(verdict.verdict, "FAIL")
            self.assertTrue(
                any("schema mismatch" in e and "expected object/dict" in e for e in verdict.deterministic_errors)
            )

    async def test_layer1_catches_empty_list_when_required_keys_expected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            (cand_dir / "items.json").write_text("[]", encoding="utf-8")

            probe = _make_probe(readonly_hashes={})
            contract = DecisionContract(
                scope_filter="all",
                rules_ordered=[],
                reason_code_priority=[],
                output_specs=[
                    {
                        "path": "/app/output/items.json",
                        "format": "json",
                        "required_keys_or_columns": ["id", "total"],
                        "constraints": "",
                    }
                ],
                assertions=[],
                execution_steps=[],
                is_read_only_app=False,
                mutation_policy="",
            )
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="done",
                errors=[],
                artifacts_notes={},
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 60.0
            gateway.complete_json = AsyncMock()

            verdict = await verify_candidate(
                env, "List items", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            self.assertEqual(verdict.verdict, "FAIL")
            self.assertTrue(any("empty list []" in e for e in verdict.deterministic_errors))

    async def test_layer1_catches_khong_du_du_lieu_with_fetch_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            (cand_dir / "answers.json").write_text(
                json.dumps(
                    {
                        "q1": "KHONG_DU_DU_LIEU",
                        "q2": None,
                        "q3": [],
                    }
                ),
                encoding="utf-8",
            )

            probe = _make_probe(surface=SurfaceMode.HTTP_WEB, readonly_hashes={})
            contract = DecisionContract(
                scope_filter="all",
                rules_ordered=[],
                reason_code_priority=[],
                output_specs=[
                    {
                        "path": "/app/output/answers.json",
                        "format": "json",
                        "required_keys_or_columns": ["q1", "q2", "q3"],
                        "constraints": "",
                    }
                ],
                assertions=[],
                execution_steps=[],
                is_read_only_app=True,
                mutation_policy="read-only",
            )
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="Fetched /admin/api/sales -> HTTP 401; JSONDecodeError; 0 records",
                errors=[],
                artifacts_notes={},
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            # Even if Critic tries to rubber-stamp PASS, deterministic error overrides to FAIL!
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 300.0
            gateway.complete_json = AsyncMock(
                return_value=({"verdict": "PASS", "defects": [], "patch_instructions": ""}, _fake_llm_resp())
            )

            verdict = await verify_candidate(
                env, "Lookup sales", probe, _make_dossier(is_read_only_app=True), contract, exec_res, gateway, root
            )
            self.assertEqual(verdict.verdict, "FAIL")
            self.assertTrue(
                any("KHONG_DU_DU_LIEU" in e and "401" in e for e in verdict.deterministic_errors)
            )

    async def test_layer1_catches_unicode_replacement_char_in_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            (cand_dir / "out.json").write_text('{"name": "Nguy\ufffdn V\ufffdn A"}', encoding="utf-8")
            (cand_dir / "out.csv").write_text("id,ho_ten\n1,Tr\ufffdn B\n", encoding="utf-8")

            probe = _make_probe(readonly_hashes={})
            contract = DecisionContract(
                scope_filter="all",
                rules_ordered=[],
                reason_code_priority=[],
                output_specs=[
                    {"path": "/app/output/out.json", "format": "json", "required_keys_or_columns": ["name"], "constraints": ""},
                    {"path": "/app/output/out.csv", "format": "csv", "required_keys_or_columns": ["id", "ho_ten"], "constraints": ""},
                ],
                assertions=[],
                execution_steps=[],
                is_read_only_app=False,
                mutation_policy="",
            )
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="done",
                errors=[],
                artifacts_notes={},
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 60.0
            gateway.complete_json = AsyncMock()

            verdict = await verify_candidate(
                env, "Decode legacy records", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            self.assertEqual(verdict.verdict, "FAIL")
            joined = "\n".join(verdict.deterministic_errors)
            self.assertIn("JSON /app/output/out.json contains 2 Unicode replacement character", joined)
            self.assertIn("CSV /app/output/out.csv contains 1 Unicode replacement character", joined)

    async def test_critic_receives_explore_summary_and_strict_rejection_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            (cand_dir / "result.json").write_text('{"total_vnd": 50000}', encoding="utf-8")
            (root / "explore_summary.txt").write_text(
                "OBSERVED_ORDER_ID=DH-9999 TOTAL=50000\n" + "z" * 11000,
                encoding="utf-8",
            )

            probe = _make_probe(surface=SurfaceMode.HTTP_WEB, readonly_hashes={})
            contract = _make_contract()
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="ok",
                errors=[],
                artifacts_notes={},
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 300.0
            gateway.complete_json = AsyncMock(
                return_value=({"verdict": "PASS", "defects": [], "patch_instructions": ""}, _fake_llm_resp())
            )

            verdict = await verify_candidate(
                env, "Verify total", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            self.assertEqual(verdict.verdict, "PASS")
            msgs = gateway.complete_json.call_args.args[1]
            sys_prompt = msgs[0]["content"]
            user_prompt = msgs[1]["content"]
            self.assertIn("KHONG_DU_DU_LIEU", sys_prompt)
            self.assertIn("zero staged mutations", sys_prompt)
            self.assertIn("Encoding/mojibake audit", sys_prompt)
            self.assertIn("Uniform refusal / zero-detail audit", sys_prompt)
            self.assertIn("Cross-period / carry-over / close-day audit", sys_prompt)
            self.assertIn("KHONG_XAC_MINH", sys_prompt)
            self.assertIn("0 details", sys_prompt)
            self.assertIn("OBSERVED_ORDER_ID=DH-9999", user_prompt)
            # Ensure explore_summary keeps >8000 chars (10k cap) and truncates 11k+
            self.assertIn("z" * 8000, user_prompt)
            self.assertNotIn("z" * 10500, user_prompt)

    async def test_critic_receives_verbatim_policy_texts_prioritized_and_capped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            (cand_dir / "result.json").write_text('{"total_vnd": 50000}', encoding="utf-8")

            probe = _make_probe(surface=SurfaceMode.CLI_FILES, readonly_hashes={})
            probe.extracted_texts = {
                "/app/files/z_misc.json": "MISC_BLOB_" + "m" * 30000,
                "/app/files/chinh_sach_hoan_tien.pdf": "POLICY_CUTOFF_2026_05_01=EXACT",
                "/app/files/data.csv": "CSV_SAMPLE_ROW_1",
                "/app/files/notes.txt": "NOTE_TIEBREAKER=ORDER_ID_ASC",
            }
            contract = _make_contract()
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="ok",
                errors=[],
                artifacts_notes={},
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 300.0
            gateway.complete_json = AsyncMock(
                return_value=({"verdict": "PASS", "defects": [], "patch_instructions": ""}, _fake_llm_resp())
            )

            await verify_candidate(
                env, "Audit policy", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            self.assertEqual(gateway.complete_json.call_args.kwargs["reasoning_effort"], "medium")
            user_prompt = gateway.complete_json.call_args.args[1][1]["content"]
            self.assertIn("POLICY_CUTOFF_2026_05_01=EXACT", user_prompt)
            self.assertIn("NOTE_TIEBREAKER=ORDER_ID_ASC", user_prompt)
            self.assertIn("CSV_SAMPLE_ROW_1", user_prompt)
            # Misc blob should be capped within total 24k budget
            self.assertNotIn("m" * 25000, user_prompt)
            self.assertIn("truncated", user_prompt)

    async def test_critic_receives_final_solution_code_and_clause_audit_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / "cand"
            cand_dir.mkdir()
            (cand_dir / "result.json").write_text('{"total_vnd": 50000}', encoding="utf-8")
            (root / "final_solution_code.py").write_text(
                "def compute_total(rows):\n    return sum(r['net'] for r in rows)\n" + "# " + "c" * 16000,
                encoding="utf-8",
            )

            probe = _make_probe(surface=SurfaceMode.CLI_FILES, readonly_hashes={})
            contract = _make_contract()
            exec_res = ExecutionResult(
                success=True,
                candidate_output_dir=str(cand_dir),
                staged_mutations_path=None,
                gui_applied=False,
                stdout_summary="ok",
                errors=[],
                artifacts_notes={},
            )
            env = MagicMock()
            env.exec = AsyncMock(side_effect=lambda cmd, timeout_sec=90: _run_embedded_script_locally(cmd))
            gateway = MagicMock()
            gateway.seconds_remaining.return_value = 250.0
            gateway.complete_json = AsyncMock(
                return_value=({"verdict": "PASS", "defects": [], "patch_instructions": ""}, _fake_llm_resp())
            )

            await verify_candidate(
                env, "Audit code", probe, _make_dossier(), contract, exec_res, gateway, root
            )
            msgs = gateway.complete_json.call_args.args[1]
            sys_prompt = msgs[0]["content"]
            user_prompt = msgs[1]["content"]
            self.assertIn("Clause-by-Clause Code Audit", sys_prompt)
            self.assertIn("final_solution_code", sys_prompt)
            self.assertIn("NOT over-applied to other totals", sys_prompt)
            self.assertIn("def compute_total(rows):", user_prompt)
            self.assertIn("c" * 12000, user_prompt)
            self.assertNotIn("c" * 15000, user_prompt)


class TestAtomicCommit(unittest.IsolatedAsyncioTestCase):
    async def test_atomic_commit_copies_and_verifies_files_and_mutations(self) -> None:
        env = MagicMock()
        captured_cmds: list[str] = []

        async def fake_exec(cmd: str, timeout_sec: int = 120):
            captured_cmds.append(cmd)
            payload = {
                "ok": True,
                "copied": [{"path": "sub/result.json", "size": 42, "sha256": "abc"}],
                "mutations": [{"index": 0, "method": "POST", "url": "http://shop.local/act", "status": 200, "ok": True}],
                "errors": [],
            }
            return SimpleNamespace(
                stdout=_COMMIT_MARKER + json.dumps(payload),
                stderr="",
                return_code=0,
            )

        env.exec = AsyncMock(side_effect=fake_exec)
        probe = _make_probe(surface=SurfaceMode.HTTP_WEB)
        exec_res = ExecutionResult(
            success=True,
            candidate_output_dir="/tmp/work/candidate_output",
            staged_mutations_path="/tmp/work/staged_mutations.json",
            gui_applied=False,
            stdout_summary="ok",
            errors=[],
            artifacts_notes={},
        )

        ok, summary = await atomic_commit(env, probe, exec_res)
        self.assertTrue(ok)
        self.assertIn("copied_files=1", summary)
        self.assertIn("mutations=1", summary)
        self.assertIn("POST http://shop.local/act -> 200", summary)

        # Decode script to verify stdlib-only and mutation encoding support
        raw_b64 = captured_cmds[0].split('b64decode("', 1)[1].split('")', 1)[0]
        script = base64.b64decode(raw_b64).decode("utf-8")
        self.assertNotIn("import requests", script)
        self.assertIn("urllib.request", script)
        self.assertIn("application/x-www-form-urlencoded", script)
        self.assertIn("application/json", script)

    async def test_atomic_commit_logs_sanitized_response_preview_when_ok(self) -> None:
        env = MagicMock()
        long_preview = "Đã cập nhật giá\n   cho sản phẩm SP123456 " + ("x" * 160)
        payload = {
            "ok": True,
            "copied": [],
            "mutations": [
                {
                    "index": 0,
                    "method": "POST",
                    "url": "http://shop.local/doi-gia",
                    "final_url": "http://shop.local/doi-gia?da_luu=1",
                    "status": 200,
                    "ok": True,
                    "verify_ok": True,
                    "response_preview": long_preview,
                }
            ],
            "errors": [],
        }
        env.exec = AsyncMock(
            return_value=SimpleNamespace(
                stdout=_COMMIT_MARKER + json.dumps(payload, ensure_ascii=False),
                stderr="",
                return_code=0,
            )
        )
        probe = _make_probe(surface=SurfaceMode.HTTP_WEB)
        exec_res = ExecutionResult(
            success=True,
            candidate_output_dir="/tmp/work/candidate_output",
            staged_mutations_path="/tmp/work/staged_mutations.json",
            gui_applied=False,
            stdout_summary="ok",
            errors=[],
            artifacts_notes={},
        )
        ok, summary = await atomic_commit(env, probe, exec_res)
        self.assertTrue(ok)
        self.assertIn("verify_ok=True", summary)
        self.assertIn("preview='Đã cập nhật giá cho sản phẩm SP123456 ", summary)
        self.assertNotIn("\n", summary)
        # Verify truncated at 120 chars inside preview='...'
        preview_val = summary.split("preview='", 1)[1].rsplit("'", 1)[0]
        self.assertLessEqual(len(preview_val), 120)

    async def test_atomic_commit_gui_surface_never_runs_mutations(self) -> None:
        env = MagicMock()
        captured_cmds: list[str] = []

        async def fake_exec(cmd: str, timeout_sec: int = 120):
            captured_cmds.append(cmd)
            return SimpleNamespace(
                stdout=_COMMIT_MARKER + json.dumps({"ok": True, "copied": [], "mutations": [], "errors": []}),
                stderr="",
                return_code=0,
            )

        env.exec = AsyncMock(side_effect=fake_exec)
        probe = _make_probe(surface=SurfaceMode.GUI_HTTP)
        exec_res = ExecutionResult(
            success=True,
            candidate_output_dir="/tmp/work/candidate_output",
            staged_mutations_path="/tmp/work/should_be_ignored.json",
            gui_applied=True,
            stdout_summary="ok",
            errors=[],
            artifacts_notes={},
        )

        ok, summary = await atomic_commit(env, probe, exec_res)
        self.assertTrue(ok)
        self.assertIn("gui_applied=True", summary)
        raw_b64 = captured_cmds[0].split('b64decode("', 1)[1].split('")', 1)[0]
        script = base64.b64decode(raw_b64).decode("utf-8")
        cfg_b64 = script.split('b64decode("', 1)[1].split('")', 1)[0]
        cfg = json.loads(base64.b64decode(cfg_b64).decode("utf-8"))
        self.assertFalse(cfg["run_mutations"])
        self.assertIsNone(cfg["staged_mutations_path"])

    async def test_atomic_commit_actually_copies_locally_via_script(self) -> None:
        """Smoke-test the embedded copy_and_verify logic inside a temp dir."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand = root / "cand"
            out = root / "out"
            (cand / "nested").mkdir(parents=True)
            (cand / "nested" / "a.txt").write_text("xin chào Việt Nam", encoding="utf-8")

            from st_osv.verifier import _COMMIT_SCRIPT

            cfg = {"candidate_output_dir": str(cand), "staged_mutations_path": None, "run_mutations": False}
            script = _COMMIT_SCRIPT.replace(
                "__CONFIG_B64__",
                base64.b64encode(json.dumps(cfg).encode("utf-8")).decode("ascii"),
            ).replace("__MARKER__", _COMMIT_MARKER)
            script = script.replace('output_dir="/app/output"', f'output_dir="{out}"')
            ns: dict = {}
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                exec(script, ns)
            parsed = json.loads(buf.getvalue().split(_COMMIT_MARKER, 1)[1].strip())
            self.assertTrue(parsed["ok"])
            self.assertEqual((out / "nested" / "a.txt").read_text(encoding="utf-8"), "xin chào Việt Nam")

    async def test_commit_script_form_encoding_redirect_and_body_error_detection(self) -> None:
        """Execute embedded mutation helpers locally against a real HTTPServer."""
        import http.server
        import threading
        import urllib.parse

        from st_osv.verifier import _COMMIT_SCRIPT

        received: list[dict] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                received.append(
                    {
                        "path": self.path,
                        "cookie": self.headers.get("Cookie"),
                        "content_type": self.headers.get("Content-Type"),
                        "raw": raw,
                        "parsed": urllib.parse.parse_qs(raw),
                    }
                )
                if self.path == "/submit-ok":
                    self.send_response(302)
                    self.send_header("Location", "/done")
                    self.end_headers()
                elif self.path == "/submit-banner-err":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(
                        '<div class="alert alert-danger">Yêu cầu không hợp lệ</div>'.encode("utf-8")
                    )
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

            def do_GET(self):
                if self.path == "/done":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write("<html><body>Đã lưu thành công</body></html>".encode("utf-8"))
                else:
                    self.send_response(404)
                    self.end_headers()

        import socketserver

        class FastHTTPServer(http.server.ThreadingHTTPServer):
            def server_bind(self):
                socketserver.TCPServer.server_bind(self)
                host, port = self.server_address[:2]
                self.server_name = str(host)
                self.server_port = int(port)

        server = FastHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                sess = root / "session"
                sess.write_text("session=abc123\r\n", encoding="utf-8")
                mut_ok = root / "mut_ok.json"
                mut_ok.write_text(
                    json.dumps(
                        [
                            {
                                "url": f"http://127.0.0.1:{port}/submit-ok",
                                "method": "POST",
                                "content_type": "application/x-www-form-urlencoded",
                                "body": {"note": "Từ chối đơn hàng", "tag": ["a", "b"], "empty": None},
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                mut_err = root / "mut_err.json"
                mut_err.write_text(
                    json.dumps(
                        [
                            {
                                "url": f"http://127.0.0.1:{port}/submit-banner-err",
                                "method": "POST",
                                "content_type": "application/x-www-form-urlencoded",
                                "body": {"id": "YC-1"},
                            }
                        ]
                    ),
                    encoding="utf-8",
                )

                script = _COMMIT_SCRIPT.replace(
                    "__CONFIG_B64__",
                    base64.b64encode(json.dumps({"candidate_output_dir": str(root / "none"), "run_mutations": False}).encode("utf-8")).decode("ascii"),
                ).replace("__MARKER__", _COMMIT_MARKER).replace('session_path = "/app/.session"', f'session_path = "{sess}"')
                ns: dict = {}
                exec(script, ns)

                logs_ok, errs_ok = ns["execute_mutations"](str(mut_ok))
                self.assertEqual(errs_ok, [])
                self.assertTrue(logs_ok[0]["ok"])
                self.assertTrue(logs_ok[0]["final_url"].endswith("/done"))
                self.assertEqual(received[0]["cookie"], "session=abc123")
                self.assertEqual(received[0]["parsed"]["note"], ["Từ chối đơn hàng"])
                self.assertEqual(received[0]["parsed"]["tag"], ["a", "b"])
                self.assertEqual(received[0]["parsed"].get("empty", [""]), [""])

                # Also test body error banner detection on HTTP 200
                logs_err, errs_err = ns["execute_mutations"](str(mut_err))
                self.assertFalse(logs_err[0]["ok"])
                self.assertTrue(any("không hợp lệ" in e for e in errs_err))

                # Ensure legitimate JSON {"ok": true} does NOT falsely fail, and "Từ chối" in plain text doesn't either
                self.assertEqual(ns["_detect_body_error"]("http://x/a", "http://x/a", '{"ok": true}'), "")
                self.assertIn("failure", ns["_detect_body_error"]("http://x/a", "http://x/a", '{"ok": false}').lower())
                self.assertEqual(ns["_detect_body_error"]("http://x/a", "http://x/a", "Đã cập nhật trạng thái: Từ chối"), "")
                self.assertIn("login", ns["_detect_body_error"]("http://x/submit", "http://x/login", "<html>login</html>").lower())
        finally:
            server.shutdown()
            server.server_close()

    async def test_detect_body_error_html_vietnamese_and_banner_guards(self) -> None:
        from st_osv.verifier import _COMMIT_SCRIPT

        script = _COMMIT_SCRIPT.replace(
            "__CONFIG_B64__",
            base64.b64encode(json.dumps({"candidate_output_dir": "/nonexistent", "run_mutations": False}).encode("utf-8")).decode("ascii"),
        ).replace("__MARKER__", _COMMIT_MARKER)
        ns: dict = {}
        exec(script, ns)
        detect = ns["_detect_body_error"]

        # Banner classes that MUST fail
        for html_body in (
            '<html><body><div class="alert alert-danger">Yêu cầu không hợp lệ</div></body></html>',
            '<html><body><div class="alert-warning">Chưa có thay đổi nào</div></body></html>',
            '<html><body><div class="flash">Thiếu mã hàng hóa</div></body></html>',
            '<html><body><div class="notice msg-err">Không tìm thấy sản phẩm</div></body></html>',
            '<html><body><span class="loi">Giá bán không hợp lệ</span></body></html>',
            '<html><body><p class="fail">Cập nhật thất bại</p></body></html>',
            '<html><body><div class="invalid">Dữ liệu sai</div></body></html>',
            '<html><body><div role="alert">Có lỗi khi lưu</div></body></html>',
            '<html><body><div class="danger">Dữ liệu không hợp lệ</div></body></html>',
            '<html><body><div class="warning">Thiếu mã hàng hóa</div></body></html>',
            '<html><body><span class="badge bg-danger">Lỗi hệ thống</span></body></html>',
            '<html><body><span class="text-danger">Không hợp lệ</span></body></html>',
            '<html><body><div class="error-message">Something broke</div></body></html>',
        ):
            self.assertTrue(detect("http://x/a", "http://x/a", html_body), f"Expected error for {html_body}")

        # Visible text error phrases WITHOUT banner classes that MUST fail
        for html_body in (
            "<html><body><p>Có lỗi xảy ra khi cập nhật giá</p></body></html>",
            "<html><body><p>Lỗi: Giá bán phải lớn hơn 0</p></body></html>",
            "<html><body><p>Không tìm thấy sản phẩm SP999999</p></body></html>",
            "<html><body><p>Thiếu trường bắt buộc: gia_ban</p></body></html>",
            "<html><body><p>Cập nhật thất bại!</p></body></html>",
            "<html><body><p>Từ chối truy cập</p></body></html>",
            "<html><body><p>Invalid CSRF token</p></body></html>",
            "<html><body><p>Bad Request</p></body></html>",
            "<html><body><p>403 Forbidden</p></body></html>",
            "<html><body><p>Unauthorized</p></body></html>",
        ):
            self.assertTrue(detect("http://x/a", "http://x/a", html_body), f"Expected error for {html_body}")

        # Benign HTML / CSS / JS / success banners / badges / utility classes that MUST NOT false-positive
        for html_body in (
            '<html><head><style>.alert-danger { color: red; } .error { display: block; }</style></head>'
            '<body><script>const err = "không hợp lệ"; const msg = "Invalid CSRF";</script>'
            '<div class="alert alert-success">Đã lưu thành công</div></body></html>',
            '<html><body><div class="flash flash-success">Đã cập nhật thành công</div>'
            '<button type="submit">Từ chối</button>'
            '<table><tr><td>Hàng lỗi nhẹ</td><td>Đang xử lý</td></tr></table></body></html>',
            '<html><body><span class="text-danger">*</span><div class="alert-info">Lưu ý: đơn vị VND</div></body></html>',
            '<html><body><div class="alert alert-danger" style="display:none">Ẩn</div><p>Đã lưu</p></body></html>',
            '<html><body><div class="notice">Hoàn tất cập nhật 4 mặt hàng thành công</div></body></html>',
            '<html><body><nav><span class="badge bg-danger">3</span></nav><div class="alert alert-success">Đã cập nhật</div></body></html>',
            '<html><body><table><tr><td><span class="text-danger">-50,000</span></td></tr></table></body></html>',
            '<html><body><table><tr><td><span class="badge bg-warning">Chờ duyệt</span></td></tr></table></body></html>',
            '<html><body><table><tr><td><span class="badge bg-danger">Quá hạn</span></td></tr></table></body></html>',
            '<html><body><span class="pill danger">Hết hạn</span><span class="chip warning">Tạm ngưng</span></body></html>',
            '<html><body><div class="text-warning">Cần xem xét</div><div class="bg-danger">Mức cao</div></body></html>',
        ):
            self.assertEqual(detect("http://x/a", "http://x/a", html_body), "", f"Unexpected false positive for {html_body}")

    async def test_silent_noop_and_readback_get_verification(self) -> None:
        import http.server
        import socketserver
        import threading
        import urllib.parse

        from st_osv.verifier import _COMMIT_SCRIPT

        state = {"SP773139": 524000}
        seen_cookies: list[str | None] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                form = urllib.parse.parse_qs(raw)
                if self.path == "/quan-ly/hang-hoa/doi-gia-noop":
                    # Silent HTTP 200 on same URL with form and NO success message, NO DB write
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(
                        '<html><body><script>const x="saved";</script>'
                        '<form method="POST" action="/quan-ly/hang-hoa/doi-gia-noop">'
                        '<input name="ma" value="SP773139"><input name="gia_ban" value="524000">'
                        '</form></body></html>'.encode("utf-8")
                    )
                elif self.path == "/quan-ly/hang-hoa/doi-gia-saved-no-redir":
                    # HTTP 200 same URL with form, actually writes DB (no success text!)
                    if "gia_ban" in form:
                        state["SP773139"] = int(form["gia_ban"][0])
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(
                        '<html><body><form method="POST">'
                        f'<input name="ma" value="SP773139"><input name="gia_ban" value="{state["SP773139"]}">'
                        '</form></body></html>'.encode("utf-8")
                    )
                elif self.path == "/quan-ly/hang-hoa/doi-gia-with-msg":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(
                        '<html><body><div class="alert alert-success">Đã lưu thành công</div>'
                        '<form method="POST"><input name="ma" value="SP773139"></form></body></html>'.encode("utf-8")
                    )
                elif self.path == "/quan-ly/hang-hoa/doi-gia-redir":
                    if "gia_ban" in form:
                        state["SP773139"] = int(form["gia_ban"][0])
                    self.send_response(302)
                    self.send_header("Location", "/erp?m=hang-hoa&id=SP773139&da_luu=1")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_GET(self):
                seen_cookies.append(self.headers.get("Cookie"))
                if self.path.startswith("/erp?m=hang-hoa"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(
                        f"<html><body><h1>SP773139</h1><p>Giá bán: {state['SP773139']}</p></body></html>".encode("utf-8")
                    )
                elif self.path == "/login":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"<html>login</html>")
                elif self.path == "/need-auth":
                    self.send_response(302)
                    self.send_header("Location", "/login")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b"not found")

        class FastHTTPServer(http.server.ThreadingHTTPServer):
            def server_bind(self):
                socketserver.TCPServer.server_bind(self)
                host, port = self.server_address[:2]
                self.server_name = str(host)
                self.server_port = int(port)

        server = FastHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                sess = root / "session"
                sess.write_text("sid=secret_cookie\n", encoding="utf-8")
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
                run_mut = ns["execute_mutations"]

                def _run(items):
                    p = root / "m.json"
                    p.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
                    return run_mut(str(p))

                # 1. Silent 200 form no-op without read-back -> FAIL
                logs, errs = _run([
                    {
                        "url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/doi-gia-noop",
                        "method": "POST",
                        "content_type": "application/x-www-form-urlencoded",
                        "body": {"ma": "SP773139", "gia_ban": "576000"},
                    }
                ])
                self.assertFalse(logs[0]["ok"])
                self.assertTrue(any("Silent no-op" in e for e in errs))

                # 2. Silent 200 form WITH success banner -> PASS
                logs, errs = _run([
                    {
                        "url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/doi-gia-with-msg",
                        "method": "POST",
                        "content_type": "application/x-www-form-urlencoded",
                        "body": {"ma": "SP773139", "gia_ban": "576000"},
                    }
                ])
                self.assertEqual(errs, [])
                self.assertTrue(logs[0]["ok"])
                self.assertIn("Đã lưu thành công", logs[0]["response_preview"])

                # 3. Silent 200 form WITH failing read-back GET -> FAIL with preview
                state["SP773139"] = 524000
                logs, errs = _run([
                    {
                        "url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/doi-gia-noop",
                        "method": "POST",
                        "content_type": "application/x-www-form-urlencoded",
                        "body": {"ma": "SP773139", "gia_ban": "576000"},
                        "verify_url": f"http://127.0.0.1:{port}/erp?m=hang-hoa&id=SP773139",
                        "verify_contains": ["576000"],
                        "verify_not_contains": "524000",
                    }
                ])
                self.assertFalse(logs[0]["ok"])
                self.assertFalse(logs[0]["verify_ok"])
                self.assertTrue(any("Read-back GET" in e and "576000" in e and "524000" in e for e in errs))
                self.assertIn("SP773139", logs[0]["verify"]["response_preview"])

                # 4. Silent 200 form WITH verify_url but NO assertions -> STILL FAIL
                logs, errs = _run([
                    {
                        "url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/doi-gia-noop",
                        "method": "POST",
                        "content_type": "application/x-www-form-urlencoded",
                        "body": {"ma": "SP773139", "gia_ban": "576000"},
                        "verify_url": f"http://127.0.0.1:{port}/erp?m=hang-hoa&id=SP773139",
                    }
                ])
                self.assertFalse(logs[0]["ok"])
                self.assertTrue(any("Silent no-op" in e for e in errs))

                # 5. Silent 200 form WITH passing read-back GET assertions -> PASS (confirmed)
                state["SP773139"] = 524000
                logs, errs = _run([
                    {
                        "url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/doi-gia-saved-no-redir",
                        "method": "POST",
                        "content_type": "application/x-www-form-urlencoded",
                        "body": {"ma": "SP773139", "gia_ban": "576000"},
                        "verify_url": f"http://127.0.0.1:{port}/erp?m=hang-hoa&id=SP773139",
                        "verify_contains": ["SP773139", "576000"],
                        "verify_not_contains": ["524000"],
                    }
                ])
                self.assertEqual(errs, [])
                self.assertTrue(logs[0]["ok"])
                self.assertTrue(logs[0]["verify_ok"])
                self.assertTrue(logs[0]["noop_confirmed_by_readback"])
                self.assertIn("sid=secret_cookie", seen_cookies)

                # 6. Redirected mutation WITH failing verify_url (redirect to /login) -> FAIL
                logs, errs = _run([
                    {
                        "url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/doi-gia-redir",
                        "method": "POST",
                        "content_type": "application/x-www-form-urlencoded",
                        "body": {"ma": "SP773139", "gia_ban": "600000"},
                        "verify_url": f"http://127.0.0.1:{port}/need-auth",
                        "verify_contains": "600000",
                    }
                ])
                self.assertFalse(logs[0]["ok"])
                self.assertFalse(logs[0]["verify_ok"])
                self.assertTrue(any("login" in e.lower() for e in errs))

                # 7. Redirected mutation WITH passing read-back GET -> PASS
                logs, errs = _run([
                    {
                        "url": f"http://127.0.0.1:{port}/quan-ly/hang-hoa/doi-gia-redir",
                        "method": "POST",
                        "content_type": "application/x-www-form-urlencoded",
                        "body": {"ma": "SP773139", "gia_ban": "612000"},
                        "verify_url": f"http://127.0.0.1:{port}/erp?m=hang-hoa&id=SP773139",
                        "verify_contains": "612000",
                        "verify_not_contains": "524000",
                    }
                ])
                self.assertEqual(errs, [])
                self.assertTrue(logs[0]["ok"])
                self.assertTrue(logs[0]["verify_ok"])
        finally:
            server.shutdown()
            server.server_close()


class TestHelpersParseHtmlForms(unittest.TestCase):
    def test_parse_html_extracts_all_form_controls(self) -> None:
        from st_osv.helpers_bundle import KIT_HELPERS_SOURCE

        ns: dict = {}
        exec(KIT_HELPERS_SOURCE, ns)
        parse_html = ns["parse_html"]

        html_doc = """
        <html><body>
          <form action="/quan-ly/hang-hoa/doi-gia" method="post" enctype="multipart/form-data">
            <input type="hidden" name="_csrf" value="tok_123">
            <input type="text" name="ma" value="SP773139">
            <input type="checkbox" name="ap_dung" value="1" checked>
            <input type="radio" name="loai" value="le">
            <input type="radio" name="loai" value="si" checked>
            <select name="ly_do">
              <option value="R1">Giảm giá</option>
              <option value="R2" selected>Điều chỉnh NCC</option>
            </select>
            <select name="nhan" multiple>
              <option value="a" selected>A</option>
              <option value="b">B</option>
              <option value="c" selected>C</option>
            </select>
            <select name="mac_dinh">
              <option value="first">Đầu tiên</option>
              <option value="second">Thứ hai</option>
            </select>
            <textarea name="ghi_chu">Cập nhật theo bảng giá mới</textarea>
            <input type="submit" name="submit_btn" value="Lưu giá">
            <button name="action" value="approve" formaction="/duyet" formmethod="post">Phê duyệt</button>
          </form>
        </body></html>
        """
        parsed = parse_html(html_doc, base_url="http://shop.local:8080")
        self.assertEqual(len(parsed["forms"]), 1)
        form = parsed["forms"][0]
        self.assertEqual(form["action"], "/quan-ly/hang-hoa/doi-gia")
        self.assertEqual(form["resolved_action"], "http://shop.local:8080/quan-ly/hang-hoa/doi-gia")
        self.assertEqual(form["method"], "POST")
        self.assertEqual(form["enctype"], "multipart/form-data")

        by_name = {f["name"]: f for f in form["fields"]}
        self.assertEqual(by_name["_csrf"]["type"], "hidden")
        self.assertEqual(by_name["_csrf"]["value"], "tok_123")
        self.assertEqual(by_name["ap_dung"]["type"], "checkbox")
        self.assertTrue(by_name["ap_dung"]["checked"])
        self.assertEqual(by_name["submit_btn"]["type"], "submit")
        self.assertEqual(by_name["submit_btn"]["value"], "Lưu giá")

        radios = [f for f in form["fields"] if f["name"] == "loai"]
        self.assertEqual(len(radios), 2)
        self.assertFalse(radios[0]["checked"])
        self.assertTrue(radios[1]["checked"])

        sel = by_name["ly_do"]
        self.assertEqual(sel["selected_value"], "R2")
        self.assertEqual(sel["value"], "R2")
        self.assertEqual(sel["selected_values"], ["R2"])
        self.assertEqual(len(sel["options"]), 2)

        msel = by_name["nhan"]
        self.assertTrue(msel["multiple"])
        self.assertEqual(msel["selected_values"], ["a", "c"])

        dsel = by_name["mac_dinh"]
        self.assertEqual(dsel["selected_value"], "first")

        self.assertEqual(by_name["ghi_chu"]["value"], "Cập nhật theo bảng giá mới")

        btn = by_name["action"]
        self.assertEqual(btn["tag"], "button")
        self.assertEqual(btn["type"], "submit")
        self.assertEqual(btn["value"], "approve")
        self.assertEqual(btn["text"], "Phê duyệt")
        self.assertEqual(btn["formaction"], "http://shop.local:8080/duyet")
        self.assertEqual(btn["formmethod"], "POST")


class TestSTOSVAgentEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def test_agent_cli_patch_retry_then_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            agent = STOSVAgent(logs_dir=logs_dir)
            conn = SimpleNamespace(
                resolved_base_url="https://example.invalid/llm/v1",
                api_key="test-key-secret",
                model_id="vnptai-hackathon-2026/v-flash",
            )
            env = MagicMock()
            context = MagicMock()
            context.metadata = {}

            probe = _make_probe(SurfaceMode.CLI_FILES)
            dossier = _make_dossier()
            contract = _make_contract()
            exec_res_1 = ExecutionResult(True, "/tmp/work/candidate_output", None, False, "try1", [], {})
            exec_res_2 = ExecutionResult(True, "/tmp/work/candidate_output", None, False, "try2", [], {})
            verdict_fail = CriticVerdict("FAIL", ["rounding off by 1"], "round half up", [])
            verdict_pass = CriticVerdict("PASS", [], "", [])

            mock_code = AsyncMock(side_effect=[exec_res_1, exec_res_2])
            mock_gui = AsyncMock()
            mock_verify = AsyncMock(side_effect=[verdict_fail, verdict_pass])
            mock_commit = AsyncMock(return_value=(True, "committed 1 file"))

            with (
                patch.object(STOSVAgent, "model_connection", new_callable=PropertyMock, return_value=conn),
                patch.dict(os.environ, {"VNPTAI_MODELS": "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"}),
                patch("st_osv.agent.run_probe", AsyncMock(return_value=probe)),
                patch("st_osv.agent.run_ingestion", AsyncMock(return_value=dossier)),
                patch("st_osv.agent.build_contract", AsyncMock(return_value=contract)),
                patch("st_osv.agent.run_code_stage", mock_code),
                patch("st_osv.agent.run_gui_stage", mock_gui),
                patch("st_osv.agent.verify_candidate", mock_verify),
                patch("st_osv.agent.atomic_commit", mock_commit),
            ):
                await agent.run("Do CLI task", env, context)

            self.assertEqual(mock_code.call_count, 2)
            self.assertEqual(mock_gui.call_count, 0)
            self.assertEqual(mock_verify.call_count, 2)
            self.assertEqual(mock_commit.call_count, 1)
            # Second code attempt should receive prior_defects
            second_call = mock_code.call_args_list[1]
            prior = second_call.kwargs.get("prior_defects")
            self.assertTrue(prior and any("rounding" in d for d in prior))
            self.assertTrue((logs_dir / "trajectory.json").exists())

    async def test_agent_routes_gui_http_to_run_gui_stage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            agent = STOSVAgent(logs_dir=logs_dir)
            conn = SimpleNamespace(
                resolved_base_url="https://example.invalid/llm/v1",
                api_key="test-key-secret",
                model_id="vnptai-hackathon-2026/v-flash",
            )
            env = MagicMock()
            context = MagicMock()
            context.metadata = {}

            probe = _make_probe(SurfaceMode.GUI_HTTP)
            dossier = _make_dossier()
            contract = _make_contract()
            exec_res = ExecutionResult(True, "/tmp/work/candidate_output", None, True, "gui ok", [], {})
            verdict_pass = CriticVerdict("PASS", [], "", [])

            mock_code = AsyncMock()
            mock_gui = AsyncMock(return_value=exec_res)
            mock_verify = AsyncMock(return_value=verdict_pass)
            mock_commit = AsyncMock(return_value=(True, "gui committed"))

            with (
                patch.object(STOSVAgent, "model_connection", new_callable=PropertyMock, return_value=conn),
                patch.dict(os.environ, {"VNPTAI_MODELS": "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"}),
                patch("st_osv.agent.run_probe", AsyncMock(return_value=probe)),
                patch("st_osv.agent.run_ingestion", AsyncMock(return_value=dossier)),
                patch("st_osv.agent.build_contract", AsyncMock(return_value=contract)),
                patch("st_osv.agent.run_code_stage", mock_code),
                patch("st_osv.agent.run_gui_stage", mock_gui),
                patch("st_osv.agent.verify_candidate", mock_verify),
                patch("st_osv.agent.atomic_commit", mock_commit),
            ):
                await agent.run("Approve orders on GUI", env, context)

            self.assertEqual(mock_gui.call_count, 1)
            self.assertEqual(mock_code.call_count, 0)
            self.assertEqual(mock_verify.call_count, 1)
            self.assertEqual(mock_commit.call_count, 1)
            self.assertEqual(context.metadata["critic_verdict"], "PASS")
            self.assertTrue(context.metadata["commit_ok"])
            self.assertEqual(context.metadata["commit_summary"], "gui committed")

    async def test_agent_records_commit_metadata_when_critic_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            agent = STOSVAgent(logs_dir=logs_dir)
            agent.TASK_BUDGET_SECONDS = 50.0  # <= HARD_COMMIT_SECONDS (90.0), so Critic is skipped
            conn = SimpleNamespace(
                resolved_base_url="https://example.invalid/llm/v1",
                api_key="test-key-secret",
                model_id="vnptai-hackathon-2026/v-flash",
            )
            env = MagicMock()
            context = MagicMock()
            context.metadata = {}

            probe = _make_probe(SurfaceMode.HTTP_WEB)
            dossier = _make_dossier()
            contract = _make_contract()
            exec_res = ExecutionResult(True, "/tmp/work/candidate_output", "/tmp/work/staged_mutations.json", False, "done", [], {})

            mock_verify = AsyncMock()
            mock_commit = AsyncMock(return_value=(False, "Atomic commit: mutation #0 failed"))

            with (
                patch.object(STOSVAgent, "model_connection", new_callable=PropertyMock, return_value=conn),
                patch.dict(os.environ, {"VNPTAI_MODELS": "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"}),
                patch("st_osv.agent.run_probe", AsyncMock(return_value=probe)),
                patch("st_osv.agent.run_ingestion", AsyncMock(return_value=dossier)),
                patch("st_osv.agent.build_contract", AsyncMock(return_value=contract)),
                patch("st_osv.agent.run_code_stage", AsyncMock(return_value=exec_res)),
                patch("st_osv.agent.run_gui_stage", AsyncMock()),
                patch("st_osv.agent.verify_candidate", mock_verify),
                patch("st_osv.agent.atomic_commit", mock_commit),
            ):
                await agent.run("Update prices", env, context)

            mock_verify.assert_not_called()
            mock_commit.assert_called_once()
            self.assertEqual(context.metadata["critic_verdict"], "SKIPPED")
            self.assertFalse(context.metadata["commit_ok"])
            self.assertEqual(context.metadata["commit_summary"], "Atomic commit: mutation #0 failed")

    async def test_agent_commits_best_exec_when_critic_raises_api_timeout_without_propagating(self) -> None:
        """Reproduces d2.bang-cong-luong.s0101: APITimeoutError must NOT escape to Harbor."""
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            agent = STOSVAgent(logs_dir=logs_dir)
            conn = SimpleNamespace(
                resolved_base_url="https://example.invalid/llm/v1",
                api_key="test-key-secret",
                model_id="vnptai-hackathon-2026/v-flash",
            )
            env = MagicMock()
            context = MagicMock()
            context.metadata = {}

            probe = _make_probe(SurfaceMode.CLI_FILES)
            dossier = _make_dossier()
            contract = _make_contract()
            exec_res = ExecutionResult(True, "/tmp/work/candidate_output", None, False, "done", [], {})
            mock_commit = AsyncMock(return_value=(True, "committed after timeout"))

            with (
                patch.object(STOSVAgent, "model_connection", new_callable=PropertyMock, return_value=conn),
                patch.dict(os.environ, {"VNPTAI_MODELS": "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"}),
                patch("st_osv.agent.run_probe", AsyncMock(return_value=probe)),
                patch("st_osv.agent.run_ingestion", AsyncMock(return_value=dossier)),
                patch("st_osv.agent.build_contract", AsyncMock(return_value=contract)),
                patch("st_osv.agent.run_code_stage", AsyncMock(return_value=exec_res)),
                patch("st_osv.agent.verify_candidate", AsyncMock(side_effect=APITimeoutError(request=req))),
                patch("st_osv.agent.atomic_commit", mock_commit),
            ):
                # Must NOT raise APITimeoutError!
                await agent.run("Compute payroll", env, context)

            mock_commit.assert_called_once()
            self.assertTrue(context.metadata["commit_ok"])
            self.assertEqual(context.metadata["critic_verdict"], "TIMEOUT")
            self.assertEqual(context.metadata["commit_summary"], "committed after timeout")

    async def test_agent_commits_best_exec_when_critic_hangs_past_stage_timeout(self) -> None:
        """Reproduces d2.bang-cong-luong.s0100 / d2.max-theo-nhom.s0101: hung Critic must not prevent commit."""
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            agent = STOSVAgent(logs_dir=logs_dir)
            # Tight budget so verify_timeout triggers quickly if mocked wait_for is bounded
            agent.TASK_BUDGET_SECONDS = 200.0
            agent.HARD_COMMIT_SECONDS = 50.0
            agent.COMMIT_RESERVE_SECONDS = 199.8  # forces verify_timeout = max(15.0, ...) -> override via patch below
            conn = SimpleNamespace(
                resolved_base_url="https://example.invalid/llm/v1",
                api_key="test-key-secret",
                model_id="vnptai-hackathon-2026/v-flash",
            )
            env = MagicMock()
            context = MagicMock()
            context.metadata = {}

            probe = _make_probe(SurfaceMode.CLI_FILES)
            dossier = _make_dossier()
            contract = _make_contract()
            exec_res = ExecutionResult(True, "/tmp/work/candidate_output", None, False, "done", [], {})
            mock_commit = AsyncMock(return_value=(True, "committed before 600s"))

            async def _hang_verify(*args, **kwargs):
                await asyncio.sleep(30.0)
                return CriticVerdict("PASS", [], "", [])

            real_wait_for = asyncio.wait_for

            async def _short_wait_for(aw, timeout=None):
                # Shorten only verify timeout for fast deterministic test execution
                return await real_wait_for(aw, timeout=min(float(timeout or 1.0), 0.1))

            with (
                patch.object(STOSVAgent, "model_connection", new_callable=PropertyMock, return_value=conn),
                patch.dict(os.environ, {"VNPTAI_MODELS": "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"}),
                patch("st_osv.agent.asyncio.wait_for", side_effect=_short_wait_for),
                patch("st_osv.agent.run_probe", AsyncMock(return_value=probe)),
                patch("st_osv.agent.run_ingestion", AsyncMock(return_value=dossier)),
                patch("st_osv.agent.build_contract", AsyncMock(return_value=contract)),
                patch("st_osv.agent.run_code_stage", AsyncMock(return_value=exec_res)),
                patch("st_osv.agent.verify_candidate", side_effect=_hang_verify),
                patch("st_osv.agent.atomic_commit", mock_commit),
            ):
                await agent.run("Compute max by group", env, context)

            mock_commit.assert_called_once()
            self.assertTrue(context.metadata["commit_ok"])
            self.assertEqual(context.metadata["critic_verdict"], "TIMEOUT")

    async def test_agent_still_propagates_non_timeout_connection_error(self) -> None:
        """Genuine APIConnectionError (not APITimeoutError) must still propagate for Harbor retry."""
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            agent = STOSVAgent(logs_dir=logs_dir)
            conn = SimpleNamespace(
                resolved_base_url="https://example.invalid/llm/v1",
                api_key="test-key-secret",
                model_id="vnptai-hackathon-2026/v-flash",
            )
            env = MagicMock()
            context = MagicMock()
            context.metadata = {}

            probe = _make_probe(SurfaceMode.CLI_FILES)
            dossier = _make_dossier()
            contract = _make_contract()
            exec_res = ExecutionResult(True, "/tmp/work/candidate_output", None, False, "done", [], {})
            mock_commit = AsyncMock(return_value=(True, "fallback commit"))

            with (
                patch.object(STOSVAgent, "model_connection", new_callable=PropertyMock, return_value=conn),
                patch.dict(os.environ, {"VNPTAI_MODELS": "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"}),
                patch("st_osv.agent.run_probe", AsyncMock(return_value=probe)),
                patch("st_osv.agent.run_ingestion", AsyncMock(return_value=dossier)),
                patch("st_osv.agent.build_contract", AsyncMock(return_value=contract)),
                patch("st_osv.agent.run_code_stage", AsyncMock(return_value=exec_res)),
                patch("st_osv.agent.verify_candidate", AsyncMock(side_effect=APIConnectionError(request=req))),
                patch("st_osv.agent.atomic_commit", mock_commit),
            ):
                with self.assertRaises(APIConnectionError):
                    await agent.run("Compute payroll", env, context)

            mock_commit.assert_called_once()
            self.assertTrue(context.metadata["commit_ok"])

    async def test_agent_stage1_and_stage2_timeout_fallbacks_still_execute_and_commit(self) -> None:
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            agent = STOSVAgent(logs_dir=logs_dir)
            conn = SimpleNamespace(
                resolved_base_url="https://example.invalid/llm/v1",
                api_key="test-key-secret",
                model_id="vnptai-hackathon-2026/v-flash",
            )
            env = MagicMock()
            context = MagicMock()
            context.metadata = {}

            probe = _make_probe(SurfaceMode.HTTP_WEB)
            exec_res = ExecutionResult(True, "/tmp/work/candidate_output", None, False, "done", [], {})
            mock_code = AsyncMock(return_value=exec_res)
            mock_commit = AsyncMock(return_value=(True, "committed"))

            with (
                patch.object(STOSVAgent, "model_connection", new_callable=PropertyMock, return_value=conn),
                patch.dict(os.environ, {"VNPTAI_MODELS": "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"}),
                patch("st_osv.agent.run_probe", AsyncMock(return_value=probe)),
                patch("st_osv.agent.run_ingestion", AsyncMock(side_effect=APITimeoutError(request=req))),
                patch("st_osv.agent.build_contract", AsyncMock(side_effect=APITimeoutError(request=req))),
                patch("st_osv.agent.run_code_stage", mock_code),
                patch("st_osv.agent.verify_candidate", AsyncMock(return_value=CriticVerdict("PASS", [], "", []))),
                patch("st_osv.agent.atomic_commit", mock_commit),
            ):
                await agent.run("HTTP task", env, context)

            mock_code.assert_called_once()
            mock_commit.assert_called_once()
            self.assertTrue(context.metadata["commit_ok"])


if __name__ == "__main__":
    unittest.main()
