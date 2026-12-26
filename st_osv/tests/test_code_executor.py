"""Unit tests for ST-OSV v2 interactive tool-calling st_osv.code_executor."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from harbor.environments.base import ExecResult
from PIL import Image

from st_osv.code_executor import (
    CANDIDATE_OUTPUT_DIR,
    COMPACTED_TOOL_RESULT_CHARS,
    EXPLORE_SUMMARY_FILENAME,
    FINAL_SOLUTION_CODE_FILENAME,
    MAX_FINAL_CODE_CHARS,
    SESSION_NOTES_FILENAME,
    STAGED_MUTATIONS_PATH,
    _append_budget_footer,
    _build_inspect_command,
    _compact_tool_history,
    _inspect_outputs,
    _validate_script_ast,
    extract_python_script,
    run_code_stage,
)
from st_osv.types import (
    CaseDossier,
    DecisionContract,
    LLMResponse,
    ModelTier,
    ProbeReport,
    SurfaceMode,
)


def _make_probe(
    surface: SurfaceMode = SurfaceMode.CLI_FILES,
    extracted_texts: dict[str, str] | None = None,
) -> ProbeReport:
    return ProbeReport(
        surface=surface,
        has_gui_token=surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11),
        gui_url="http://localhost:8080" if surface == SurfaceMode.GUI_HTTP else None,
        display=":99" if surface == SurfaceMode.GUI_X11 else None,
        has_session=(surface == SurfaceMode.HTTP_WEB),
        service_urls=["http://localhost:8000"] if surface == SurfaceMode.HTTP_WEB else [],
        readonly_hashes={},
        files_tree=[{"path": "/app/files/data.csv", "size": 256}],
        extracted_texts=(
            extracted_texts
            if extracted_texts is not None
            else {"/app/files/data.csv": "ma,so_tien\nA1,100000\n"}
        ),
        scanned_pdfs=[],
        image_files=[],
        xlsx_previews={},
        available_tools=["python3", "pdftotext", "libreoffice", "curl", "jq"],
        raw_summary="Sample probe report",
    )


def _make_dossier(*, is_read_only_app: bool = False) -> CaseDossier:
    return CaseDossier(
        task_summary="Process Vietnamese sales CSV and output JSON summary.",
        rules=["Use integer VND amounts", "Use UTC+7"],
        exceptions=[],
        reason_code_priority=["EXPIRED", "DUPLICATE"],
        scope_constraints=["Only 2026 records"],
        output_requirements=[{"path": "/app/output/summary.json", "format": "json"}],
        visual_findings=[],
        web_findings={},
        ambiguities=[],
        is_read_only_app=is_read_only_app,
        high_complexity=False,
    )


def _make_contract(
    *,
    output_specs: list[dict[str, Any]] | None = None,
    is_read_only_app: bool = False,
) -> DecisionContract:
    specs = (
        output_specs
        if output_specs is not None
        else [{"path": "/app/output/summary.json", "format": "json"}]
    )
    return DecisionContract(
        scope_filter="year == 2026",
        rules_ordered=["Parse UTF-8-SIG CSV", "Sum integer VND"],
        reason_code_priority=["EXPIRED", "DUPLICATE"],
        output_specs=specs,
        assertions=["total > 0"],
        execution_steps=["Read /app/files/data.csv", "Write summary.json"],
        is_read_only_app=is_read_only_app,
        mutation_policy="stage_only",
    )


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def _resp(
    *,
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    model: str = "vnptai-hackathon-2026/v-pro",
    finish_reason: str = "stop",
) -> LLMResponse:
    return LLMResponse(
        model=model,
        response_id="resp-1",
        content=content,
        reasoning_content=None,
        tool_calls=list(tool_calls or []),
        finish_reason=finish_reason,
        prompt_tokens=100,
        completion_tokens=100,
        total_tokens=200,
    )


class FakeGateway:
    def __init__(
        self,
        responses: list[LLMResponse],
        remaining: float = 400.0,
        api_key: str = "sk-super-secret-test-key",
    ) -> None:
        self._responses = list(responses)
        self._remaining = remaining
        self.api_key = api_key
        self.calls: list[dict[str, Any]] = []

    def seconds_remaining(self) -> float:
        return self._remaining

    async def complete(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
    ) -> LLMResponse:
        # Deep-snapshot messages so later mutations (compaction) don't obscure assertions.
        self.calls.append(
            {
                "tier": tier,
                "messages": json.loads(json.dumps(messages)),
                "stage": stage,
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "tools": tools,
                "tool_choice": tool_choice,
                "parallel_tool_calls": parallel_tool_calls,
            }
        )
        if not self._responses:
            raise AssertionError("FakeGateway ran out of scripted responses")
        return self._responses.pop(0)


class FakeEnvironment:
    def __init__(
        self,
        run_results: list[ExecResult] | None = None,
        inspect_payloads: list[dict[str, Any]] | None = None,
        image_source: Path | None = None,
        restore_returns_true: bool = False,
    ) -> None:
        self.commands: list[str] = []
        self.uploads: list[tuple[str, str]] = []
        self.downloads: list[tuple[str, str]] = []
        self.run_results = list(run_results) if run_results is not None else [
            ExecResult(stdout="ok\n", stderr="", return_code=0)
        ]
        self.inspect_payloads = list(inspect_payloads) if inspect_payloads is not None else [
            {
                "candidate_files": [{"path": "summary.json", "size": 64}],
                "staged_exists": False,
                "staged_raw": None,
                "staged_read_err": None,
            }
        ]
        self.image_source = image_source
        self.restore_returns_true = restore_returns_true

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploads.append((str(source_path), target_path))

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        self.downloads.append((source_path, str(target_path)))
        if self.image_source is None:
            raise FileNotFoundError(source_path)
        Path(target_path).write_bytes(self.image_source.read_bytes())

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        self.commands.append(command)
        if "RESTORED_BEST" in command:
            return ExecResult(
                stdout="RESTORED_BEST\n" if self.restore_returns_true else "",
                stderr="",
                return_code=0,
            )
        if (
            command.startswith("mkdir -p")
            or command.startswith("rm -rf")
            or command.startswith("if [")
            or command.startswith("cat <<'")
        ):
            return ExecResult(stdout="", stderr="", return_code=0)
        if "python3 /tmp/work/step_" in command:
            if self.run_results:
                return self.run_results.pop(0)
            return ExecResult(stdout="ok\n", stderr="", return_code=0)
        if command.startswith("python3 -c "):
            payload = (
                self.inspect_payloads.pop(0)
                if self.inspect_payloads
                else {
                    "candidate_files": [],
                    "staged_exists": False,
                    "staged_raw": None,
                    "staged_read_err": None,
                }
            )
            return ExecResult(stdout=json.dumps(payload, ensure_ascii=False), stderr="", return_code=0)
        return ExecResult(stdout="", stderr="", return_code=0)


class TestStaticGuardrails(unittest.TestCase):
    def test_extract_python_script_prefers_fenced_python(self) -> None:
        raw = "Plan\n```python\nimport json\nprint(1)\n```\n"
        script, _ = extract_python_script(raw)
        self.assertEqual(script, "import json\nprint(1)\n")

    def test_blocks_forbidden_imports_protected_writes_and_live_http_mutations(self) -> None:
        self.assertTrue(any("openpyxl" in e for e in _validate_script_ast("import openpyxl\n")))
        self.assertTrue(
            any("/app/output" in e for e in _validate_script_ast("open('/app/output/a.json', 'w').write('{}')\n"))
        )
        self.assertTrue(
            any("/app/files" in e for e in _validate_script_ast("save_json('/app/files/x.json', {})\n"))
        )
        self.assertTrue(
            any("http_post" in e for e in _validate_script_ast("kit_helpers.http_post('http://a.local', {'x': 1})\n"))
        )
        self.assertTrue(
            any("POST" in e for e in _validate_script_ast("urllib.request.Request('http://a.local', method='POST')\n"))
        )
        self.assertTrue(
            any("POST" in e for e in _validate_script_ast("urllib.request.Request('http://a.local', data=b'x=1')\n"))
        )
        self.assertTrue(
            any("curl" in e for e in _validate_script_ast("import subprocess\nsubprocess.run('curl -X POST http://a.local', shell=True)\n"))
        )

    def test_allows_reading_inputs_and_staging_mutation_dicts(self) -> None:
        safe = (
            "import json, kit_helpers\n"
            "data = open('/app/files/in.csv', 'r', encoding='utf-8-sig').read()\n"
            "muts = [{'url': 'http://shop.local/update', 'method': 'POST', 'body': {'id': 1}}]\n"
            "kit_helpers.save_json('/tmp/work/staged_mutations.json', muts)\n"
        )
        self.assertEqual(_validate_script_ast(safe), [])

    def test_compact_tool_history_keeps_last_four_full(self) -> None:
        msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}]
        for i in range(6):
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"R{i}-" + ("X" * 3000)})
        _compact_tool_history(msgs)
        # First 2 tool messages compacted; last 4 remain full.
        self.assertLessEqual(len(msgs[2]["content"]), COMPACTED_TOOL_RESULT_CHARS)
        self.assertLessEqual(len(msgs[3]["content"]), COMPACTED_TOOL_RESULT_CHARS)
        self.assertGreater(len(msgs[4]["content"]), 2500)
        self.assertGreater(len(msgs[7]["content"]), 2500)

    def test_build_inspect_command_runs_in_real_shell(self) -> None:
        proc = subprocess.run(_build_inspect_command(), shell=True, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertIn("candidate_files", data)


class TestRunCodeStageV2(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_gui_surfaces(self) -> None:
        for surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    await run_code_stage(
                        FakeEnvironment(),
                        "gui task",
                        _make_probe(surface),
                        _make_dossier(),
                        _make_contract(),
                        FakeGateway([]),  # type: ignore[arg-type]
                        Path(tmp),
                    )

    async def test_tool_loop_run_python_then_finish_with_staged_mutations(self) -> None:
        muts = [
            {
                "url": "http://localhost:8000/orders/cancel",
                "method": "POST",
                "content_type": "application/x-www-form-urlencoded",
                "body": {"id": "DH-1", "reason": "Hủy"},
                "description": "Cancel order DH-1",
            }
        ]
        gateway = FakeGateway(
            [
                _resp(
                    tool_calls=[
                        _tool_call(
                            "tc1",
                            "run_python",
                            {
                                "code": "import kit_helpers\nprint('token sk-super-secret-test-key')\n",
                                "purpose": "compute and stage outputs",
                            },
                        )
                    ]
                ),
                _resp(
                    tool_calls=[
                        _tool_call(
                            "tc2",
                            "finish",
                            {"summary": "Wrote summary.json and staged 1 POST mutation."},
                        )
                    ]
                ),
            ]
        )
        env = FakeEnvironment(
            run_results=[ExecResult(stdout="token sk-super-secret-test-key\nrows=10\n", stderr="", return_code=0)],
            inspect_payloads=[
                {
                    "candidate_files": [{"path": "summary.json", "size": 120}],
                    "staged_exists": True,
                    "staged_raw": json.dumps(muts, ensure_ascii=False),
                    "staged_read_err": None,
                },
                {
                    "candidate_files": [{"path": "summary.json", "size": 120}],
                    "staged_exists": True,
                    "staged_raw": json.dumps(muts, ensure_ascii=False),
                    "staged_read_err": None,
                },
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = await run_code_stage(
                env,
                "Cancel DH-1 and write summary.json",
                _make_probe(SurfaceMode.HTTP_WEB, {"/app/files/policy.txt": "EXACT_POLICY_TOKEN_99"}),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                tmp_path,
            )
            notes = (tmp_path / SESSION_NOTES_FILENAME).read_text(encoding="utf-8")
            explore = (tmp_path / EXPLORE_SUMMARY_FILENAME).read_text(encoding="utf-8")

        self.assertTrue(result.success)
        self.assertFalse(result.gui_applied)
        self.assertEqual(result.candidate_output_dir, CANDIDATE_OUTPUT_DIR)
        self.assertEqual(result.staged_mutations_path, STAGED_MUTATIONS_PATH)
        self.assertNotIn("sk-super-secret-test-key", result.stdout_summary)
        self.assertIn("[REDACTED]", result.stdout_summary)
        self.assertIn("staged 1 POST mutation", notes)
        self.assertIn("staged 1 POST mutation", explore)
        self.assertTrue(any("PYTHONPATH=/tmp/work python3 /tmp/work/step_1.py" in c for c in env.commands))

        # Orchestrator runs on v-pro with parallel_tool_calls=False and verbatim extracted text.
        call0 = gateway.calls[0]
        self.assertEqual(call0["tier"], ModelTier.PRO)
        self.assertEqual(call0["reasoning_effort"], "low")
        self.assertFalse(call0["parallel_tool_calls"])
        self.assertIn("EXACT_POLICY_TOKEN_99", call0["messages"][1]["content"])
        self.assertIn("kit_helpers", call0["messages"][1]["content"])

    async def test_blocked_write_and_post_returns_error_to_model(self) -> None:
        gateway = FakeGateway(
            [
                _resp(
                    tool_calls=[
                        _tool_call(
                            "tc1",
                            "run_python",
                            {
                                "code": "import kit_helpers\nkit_helpers.http_post('http://a.local', {'x': 1})\n",
                                "purpose": "illegal live post",
                            },
                        )
                    ]
                ),
                _resp(
                    tool_calls=[
                        _tool_call(
                            "tc2",
                            "finish",
                            {"summary": "fixed and staged"},
                        )
                    ]
                ),
            ]
        )
        env = FakeEnvironment(
            inspect_payloads=[
                {
                    "candidate_files": [{"path": "summary.json", "size": 50}],
                    "staged_exists": False,
                    "staged_raw": None,
                    "staged_read_err": None,
                }
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = await run_code_stage(
                env,
                "Generate summary.json",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                Path(tmp),
            )
        self.assertTrue(result.success)
        # Blocked step must NOT have been uploaded/executed in container.
        self.assertEqual(env.uploads, [])
        tool_msg = next(m for m in gateway.calls[1]["messages"] if m["role"] == "tool")
        self.assertIn("blocked_errors", tool_msg["content"])
        self.assertIn("http_post", tool_msg["content"])

    async def test_delegate_flash_script_calls_flash(self) -> None:
        gateway = FakeGateway(
            [
                _resp(
                    tool_calls=[
                        _tool_call(
                            "tc1",
                            "delegate_flash_script",
                            {"task_spec": "Parse big CSV", "context": "col1,col2\n1,2"},
                        )
                    ]
                ),
                _resp(
                    content="```python\nprint('delegated ok')\n```",
                    model="vnptai-hackathon-2026/v-flash",
                ),
                _resp(tool_calls=[_tool_call("tc2", "finish", {"summary": "done"})]),
            ]
        )
        env = FakeEnvironment()
        with tempfile.TemporaryDirectory() as tmp:
            result = await run_code_stage(
                env,
                "Parse big CSV",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                Path(tmp),
            )
        self.assertTrue(result.success)
        self.assertEqual(gateway.calls[1]["tier"], ModelTier.FLASH)
        self.assertFalse(gateway.calls[1]["thinking"])
        self.assertEqual(result.artifacts_notes["tool_counts"]["delegate_flash_script"], 1)

    async def test_inspect_image_runs_swift_and_flash_dual_read_for_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "sample.png"
            Image.new("RGB", (64, 64), (255, 255, 255)).save(img_path, format="PNG")

            gateway = FakeGateway(
                [
                    _resp(
                        tool_calls=[
                            _tool_call(
                                "tc1",
                                "inspect_image",
                                {"container_path": "/app/files/inv.png", "question": "Read total VND amount"},
                            )
                        ]
                    ),
                    _resp(content='{"answer": 500000}', model="vnptai-hackathon-2026/v-swift"),
                    _resp(content='{"answer": 500000}', model="vnptai-hackathon-2026/v-flash"),
                    _resp(tool_calls=[_tool_call("tc2", "finish", {"summary": "read 500000"})]),
                ]
            )
            env = FakeEnvironment(image_source=img_path)
            result = await run_code_stage(
                env,
                "Read invoice amount",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                tmp_path,
            )

        self.assertTrue(result.success)
        self.assertEqual(gateway.calls[1]["tier"], ModelTier.SWIFT)
        self.assertEqual(gateway.calls[2]["tier"], ModelTier.FLASH)
        # Verify images placed in user message only (never system).
        for idx in (1, 2):
            self.assertIsInstance(gateway.calls[idx]["messages"][0]["content"], str)
            self.assertIsInstance(gateway.calls[idx]["messages"][1]["content"], list)
        self.assertEqual(result.artifacts_notes["tool_counts"]["inspect_image"], 1)

    async def test_prior_defects_uses_pro_medium_and_resumes_notes(self) -> None:
        gateway = FakeGateway(
            [
                _resp(tool_calls=[_tool_call("tc1", "finish", {"summary": "patched ok"})]),
            ]
        )
        env = FakeEnvironment(
            inspect_payloads=[
                {"candidate_files": [{"path": "summary.json", "size": 64}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [{"path": "summary.json", "size": 64}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / SESSION_NOTES_FILENAME).write_text("PREV_STEP_NOTE=ABC123\n", encoding="utf-8")
            result = await run_code_stage(
                env,
                "Generate summary.json",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                tmp_path,
                prior_defects=["Wrong total on row 9"],
            )
        self.assertTrue(result.success)
        call0 = gateway.calls[0]
        self.assertEqual(call0["tier"], ModelTier.PRO)
        self.assertEqual(call0["reasoning_effort"], "medium")
        self.assertIn("Wrong total on row 9", call0["messages"][1]["content"])
        self.assertIn("PREV_STEP_NOTE=ABC123", call0["messages"][1]["content"])

    async def test_fenced_python_fallback_when_no_tool_calls(self) -> None:
        gateway = FakeGateway(
            [
                _resp(content="```python\nprint('fallback ran')\n```", tool_calls=[]),
                _resp(tool_calls=[_tool_call("tc2", "finish", {"summary": "done after fallback"})]),
            ]
        )
        env = FakeEnvironment(
            inspect_payloads=[
                {"candidate_files": [{"path": "summary.json", "size": 64}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [{"path": "summary.json", "size": 64}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = await run_code_stage(
                env,
                "Generate summary.json",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                Path(tmp),
            )
        self.assertTrue(result.success)
        self.assertEqual(result.artifacts_notes["tool_counts"]["fenced_fallback"], 1)
        self.assertTrue(any("python3 /tmp/work/step_1.py" in c for c in env.commands))

    async def test_restores_best_candidate_on_early_stop(self) -> None:
        gateway = FakeGateway([], remaining=90.0)
        env = FakeEnvironment(restore_returns_true=True)
        with tempfile.TemporaryDirectory() as tmp:
            result = await run_code_stage(
                env,
                "Generate summary.json",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                Path(tmp),
            )
        self.assertFalse(result.success)
        self.assertTrue(result.artifacts_notes["restored_best_candidate"])
        self.assertTrue(any("RESTORED_BEST" in c for c in env.commands))

    async def test_finish_rejects_missing_output_and_retries(self) -> None:
        gateway = FakeGateway(
            [
                _resp(tool_calls=[_tool_call("tc1", "finish", {"summary": "done too early"})]),
                _resp(tool_calls=[_tool_call("tc2", "finish", {"summary": "done for real"})]),
            ]
        )
        env = FakeEnvironment(
            inspect_payloads=[
                {"candidate_files": [], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {
                    "candidate_files": [{"path": "summary.json", "size": 80}],
                    "staged_exists": False,
                    "staged_raw": None,
                    "staged_read_err": None,
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = await run_code_stage(
                env,
                "Generate summary.json",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                Path(tmp),
            )
        self.assertTrue(result.success)
        tool_msg = next(m for m in gateway.calls[1]["messages"] if m["role"] == "tool")
        self.assertIn("No output files produced", tool_msg["content"])

    async def test_inspect_outputs_failure_surfaces_explicit_error(self) -> None:
        class FailingInspectEnv(FakeEnvironment):
            async def exec(self, command: str, **kwargs: Any) -> ExecResult:
                if command.startswith("python3 -c "):
                    return ExecResult(stdout="", stderr="SyntaxError: boom\n", return_code=1)
                return await super().exec(command, **kwargs)

        _, _, _, _, _, inspect_err = await _inspect_outputs(FailingInspectEnv(), 30)
        self.assertIsNotNone(inspect_err)
        self.assertIn("rc=1", inspect_err or "")

    async def test_budget_counter_and_urgent_write_nudge_on_low_turns_or_time(self) -> None:
        # Low-time URGENT nudge inside run_code_stage tool result.
        gateway = FakeGateway(
            [
                _resp(
                    tool_calls=[
                        _tool_call("tc1", "run_python", {"code": "print('exploring')\n", "purpose": "inspect"})
                    ]
                ),
                _resp(tool_calls=[_tool_call("tc2", "finish", {"summary": "wrote outputs"})]),
            ],
            remaining=170.0,
        )
        env = FakeEnvironment(
            inspect_payloads=[
                {"candidate_files": [], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {
                    "candidate_files": [{"path": "summary.json", "size": 75}],
                    "staged_exists": False,
                    "staged_raw": None,
                    "staged_read_err": None,
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = await run_code_stage(
                env,
                "Generate summary.json",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                Path(tmp),
            )
        self.assertTrue(result.success)
        sys_prompt = gateway.calls[0]["messages"][0]["content"]
        self.assertIn("Combine initial inspection", sys_prompt)
        self.assertIn("CROSS-PERIOD SECONDARY RECORDS", sys_prompt)
        self.assertIn("if parent_id not in target_period_ids: continue", sys_prompt)
        self.assertIn("cross-period boundary table", sys_prompt)
        self.assertIn("turn 7–8", sys_prompt)
        tool_msg = next(m for m in gateway.calls[1]["messages"] if m["role"] == "tool")
        self.assertIn("[Budget: turn 1/16 | 170s remaining | candidate_files=0]", tool_msg["content"])
        self.assertIn("URGENT:", tool_msg["content"])

        # Direct test: low remaining turns triggers URGENT when no outputs exist, suppressed when files exist.
        low_turn_empty = _append_budget_footer(
            '{"ok": true}', turn=12, max_turns=16, remaining_sec=320.0, candidate_count=0, staged_count=0
        )
        self.assertIn("[Budget: turn 12/16 | 320s remaining | candidate_files=0]", low_turn_empty)
        self.assertIn("URGENT:", low_turn_empty)

        low_turn_has_file = _append_budget_footer(
            '{"ok": true}', turn=12, max_turns=16, remaining_sec=320.0, candidate_count=1, staged_count=0
        )
        self.assertIn("[Budget: turn 12/16 | 320s remaining | candidate_files=1]", low_turn_has_file)
        self.assertNotIn("URGENT:", low_turn_has_file)

    async def test_cross_period_boundary_rule_and_finish_digest_persisted(self) -> None:
        boundary_summary = (
            "Wrote summary.json. Cross-period boundary table: "
            "RF-901 parent=2025-08-29 secondary=2025-09-02 amount=1325000 (allocated to Sep)."
        )
        gateway = FakeGateway(
            [
                _resp(
                    tool_calls=[
                        _tool_call(
                            "tc1",
                            "run_python",
                            {
                                "code": "print('BOUNDARY RF-901 parent=2025-08-29 sec=2025-09-02 1325000')\n",
                                "purpose": "print cross-period secondary rows",
                            },
                        )
                    ]
                ),
                _resp(tool_calls=[_tool_call("tc2", "finish", {"summary": boundary_summary})]),
            ]
        )
        env = FakeEnvironment(
            run_results=[
                ExecResult(
                    stdout="BOUNDARY RF-901 parent=2025-08-29 sec=2025-09-02 1325000\n",
                    stderr="",
                    return_code=0,
                )
            ],
            inspect_payloads=[
                {"candidate_files": [{"path": "summary.json", "size": 90}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [{"path": "summary.json", "size": 90}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = await run_code_stage(
                env,
                "Compute monthly net revenue",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                tmp_path,
            )
            explore_digest = (tmp_path / EXPLORE_SUMMARY_FILENAME).read_text(encoding="utf-8")

        self.assertTrue(result.success)
        finish_tool = next(t for t in gateway.calls[0]["tools"] if t["function"]["name"] == "finish")
        self.assertIn("cross-period boundary", finish_tool["function"]["parameters"]["properties"]["summary"]["description"])
        self.assertIn("RF-901", explore_digest)
        self.assertIn("1325000", explore_digest)

    async def test_final_solution_code_persisted_on_finish_and_early_exit(self) -> None:
        # 1) On finish(): writer script(s) selected over earlier exploration script, clause-scoping rule present.
        explore_code = "import os\nprint('EXPLORE_ONLY_MARKER')\n"
        writer_code = (
            "import json\n"
            "out = {'q4': 512333000}\n"
            "with open('/tmp/work/candidate_output/summary.json', 'w', encoding='utf-8') as f:\n"
            "    json.dump(out, f)\n"
        )
        gateway = FakeGateway(
            [
                _resp(tool_calls=[_tool_call("t1", "run_python", {"code": explore_code, "purpose": "explore"})]),
                _resp(tool_calls=[_tool_call("t2", "run_python", {"code": writer_code, "purpose": "write final"})]),
                _resp(tool_calls=[_tool_call("t3", "finish", {"summary": "all done"})]),
            ]
        )
        env = FakeEnvironment(
            run_results=[
                ExecResult(stdout="EXPLORE_ONLY_MARKER\n", stderr="", return_code=0),
                ExecResult(stdout="wrote\n", stderr="", return_code=0),
            ],
            inspect_payloads=[
                {"candidate_files": [], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [{"path": "summary.json", "size": 24}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [{"path": "summary.json", "size": 24}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = await run_code_stage(
                env,
                "Compute totals",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                tmp_path,
            )
            saved_code = (tmp_path / FINAL_SOLUTION_CODE_FILENAME).read_text(encoding="utf-8")

        self.assertTrue(result.success)
        self.assertIn("CLAUSE SCOPING", gateway.calls[0]["messages"][0]["content"])
        self.assertIn("512333000", saved_code)
        self.assertNotIn("EXPLORE_ONLY_MARKER", saved_code)
        self.assertLessEqual(len(saved_code), MAX_FINAL_CODE_CHARS)

        # 2) On early/max-turn exit with no writer script: fallback persists last 2 non-trivial scripts.
        s1 = "x = 1\nprint('SCRIPT_ONE_OLD_MARKER')\n"
        s2 = "y = 2\nprint('SCRIPT_TWO_KEPT_MARKER')\n"
        s3 = "z = 3\nprint('SCRIPT_THREE_KEPT_MARKER')\n"
        rem_values = [400.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0, 90.0]

        class ExhaustAfterScriptedGateway(FakeGateway):
            def seconds_remaining(self) -> float:
                return 400.0 if self._responses else 90.0

        gw2 = ExhaustAfterScriptedGateway(
            [
                _resp(tool_calls=[_tool_call("a1", "run_python", {"code": s1, "purpose": "s1"})]),
                _resp(tool_calls=[_tool_call("a2", "run_python", {"code": s2, "purpose": "s2"})]),
                _resp(tool_calls=[_tool_call("a3", "run_python", {"code": s3, "purpose": "s3"})]),
            ]
        )
        env2 = FakeEnvironment(
            run_results=[
                ExecResult(stdout="1\n", stderr="", return_code=0),
                ExecResult(stdout="2\n", stderr="", return_code=0),
                ExecResult(stdout="3\n", stderr="", return_code=0),
            ],
            inspect_payloads=[
                {"candidate_files": [], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
            ],
        )
        with tempfile.TemporaryDirectory() as tmp2:
            tmp_path2 = Path(tmp2)
            res2 = await run_code_stage(
                env2,
                "Compute totals",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gw2,  # type: ignore[arg-type]
                tmp_path2,
            )
            saved_fallback = (tmp_path2 / FINAL_SOLUTION_CODE_FILENAME).read_text(encoding="utf-8")

        self.assertFalse(res2.success)
        self.assertNotIn("SCRIPT_ONE_OLD_MARKER", saved_fallback)
        self.assertIn("SCRIPT_TWO_KEPT_MARKER", saved_fallback)
        self.assertIn("SCRIPT_THREE_KEPT_MARKER", saved_fallback)

    async def test_final_solution_code_includes_computation_and_tiny_writer(self) -> None:
        comp_code = (
            "import kit_helpers\n"
            "rows = kit_helpers.read_xlsx('/app/files/data.xlsx')\n"
            "total = 0\n"
            "for r in rows:\n"
            "    if r['don'] not in sep_ids:\n"
            "        continue\n"
            "    total += r['amt']\n"
            "print('COMPUTED_TOTAL_MARKER', total)\n"
        )
        tiny_writer = (
            "import json\n"
            "with open('/tmp/work/candidate_output/summary.json', 'w') as f:\n"
            "    json.dump({'q4': 513658000}, f)\n"
        )
        gateway = FakeGateway(
            [
                _resp(tool_calls=[_tool_call("c1", "run_python", {"code": comp_code, "purpose": "aggregate revenue"})]),
                _resp(tool_calls=[_tool_call("c2", "run_python", {"code": tiny_writer, "purpose": "write summary.json"})]),
                _resp(tool_calls=[_tool_call("c3", "finish", {"summary": "done"})]),
            ]
        )
        env = FakeEnvironment(
            run_results=[
                ExecResult(stdout="COMPUTED_TOTAL_MARKER 513658000\n", stderr="", return_code=0),
                ExecResult(stdout="wrote\n", stderr="", return_code=0),
            ],
            inspect_payloads=[
                {"candidate_files": [], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [{"path": "summary.json", "size": 22}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
                {"candidate_files": [{"path": "summary.json", "size": 22}], "staged_exists": False, "staged_raw": None, "staged_read_err": None},
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = await run_code_stage(
                env,
                "Compute net revenue",
                _make_probe(),
                _make_dossier(),
                _make_contract(),
                gateway,  # type: ignore[arg-type]
                tmp_path,
            )
            saved_code = (tmp_path / FINAL_SOLUTION_CODE_FILENAME).read_text(encoding="utf-8")

        self.assertTrue(result.success)
        # Both the computation script and the final tiny hardcoded writer MUST be included chronologically.
        self.assertIn("COMPUTED_TOTAL_MARKER", saved_code)
        self.assertIn("if r['don'] not in sep_ids:", saved_code)
        self.assertIn("json.dump({'q4': 513658000}, f)", saved_code)
        self.assertLess(
            saved_code.index("COMPUTED_TOTAL_MARKER"),
            saved_code.index("json.dump({'q4': 513658000}, f)"),
        )


if __name__ == "__main__":
    unittest.main()
