"""Unit tests for planner.py, verifier.py, and STOSVAgent end-to-end orchestration."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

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


if __name__ == "__main__":
    unittest.main()
