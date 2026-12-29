"""Unit tests for surgical accuracy fixes on takryudor/exp-accuracy-fixes."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from harness.graph import (
    GUI_SYSTEM_ADDENDUM,
    SYSTEM_PROMPT,
    build_agent_graph,
)
from harness.models import build_model_roster
from harness.probe import EnvProbe
from harness.tools import (
    ToolExecutor,
    ToolResult,
    _html_pagination_warning,
    verify_expected_outputs,
)
from harness.trajectory import TrajectoryLogger


def _make_tc(tc_id: str, name: str, args: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=tc_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _make_response(content: str | None = None, tool_calls: list | None = None) -> SimpleNamespace:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls" if tool_calls else "stop")
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    return SimpleNamespace(id="resp-test", choices=[choice], usage=usage)


def _initial_state(
    instruction: str = "Complete the task.",
    *,
    model_id: str = "vnptai-hackathon-2026/v-swift",
    short_name: str = "v-swift",
    tool_choice: str = "auto",
) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        "step": 0,
        "done": False,
        "stop_reason": "",
        "last_prompt_tokens": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "tool_image_fallback": False,
        "reasoning_override": None,
        "active_model_id": model_id,
        "active_short_name": short_name,
        "active_tool_choice": tool_choice,
        "max_tokens_override": None,
    }


class TestHtmlPaginationWarning(unittest.TestCase):
    def test_triggers_on_multipage_html(self) -> None:
        cases = [
            '<html><table><tr><td>a</td></tr></table><a href="/erp?m=ton_kho&page=2">Next</a></html>',
            '<html><a href="/erp?m=ton_kho&amp;page=2">Next</a></html>',
            '<div><a href="/list?p=3">3</a></div>',
            '<div><a href="/list?trang=2">Trang 2</a></div>',
            '<div><a href="/list?pg=4">4</a></div>',
            '<div><a href="/list?offset=20">Next</a></div>',
            '<div><a href="/list?m=x&amp;offset=40">Next</a></div>',
            '<div><a href="/items/page/2">Next</a></div>',
            '<html><a rel="next" href="/next">Tiếp</a></html>',
            '<html><a rel=next href="/next">Tiếp</a></html>',
            '<html><nav>Trang 1 / 3</nav></html>',
            '<html><div>Page 2 / 5</div></html>',
        ]
        for html in cases:
            with self.subTest(html=html):
                warn = _html_pagination_warning(html)
                self.assertIsNotNone(warn)
                self.assertIn("HTML pagination detected", warn)
                self.assertIn("kh.extract_pagination_links", warn)

    def test_ignores_single_page_and_non_html(self) -> None:
        cases = [
            "",
            '{"page": 2, "next": true}',
            "plain text mentioning Trang 1 / 3 without html tags",
            '<div class="pagination">Trang 1 / 1</div>',
            '<ul class="pagination"><li class="active">1</li></ul>',
            '<html><nav>Trang 2 / 2</nav></html>',
            '<html><a href="/list?page=1">1</a></html>',
            '<html><a href="/list?page=01">01</a></html>',
            '<html><a href="/list?offset=0">0</a></html>',
        ]
        for sample in cases:
            with self.subTest(sample=sample):
                self.assertIsNone(_html_pagination_warning(sample))

    def test_run_shell_appends_warning_and_skips_binary(self) -> None:
        async def _run() -> None:
            html_out = '<html><table></table><a href="/erp?page=2">Next</a></html>'
            fake_env = SimpleNamespace(
                exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout=html_out, stderr=""))
            )
            ex = ToolExecutor(fake_env)  # type: ignore[arg-type]
            res = await ex.execute("run_shell", json.dumps({"command": "curl -s http://erp.local/list"}))
            self.assertIn("HTML pagination detected", res.text)

            bin_out = '<html><a href="/erp?page=2"></a>\x00\x00\x01\x02\x03</html>'
            fake_env.exec = AsyncMock(return_value=SimpleNamespace(return_code=0, stdout=bin_out, stderr=""))
            res_bin = await ex.execute("run_shell", json.dumps({"command": "curl -s http://erp.local/bin"}))
            self.assertNotIn("HTML pagination detected", res_bin.text)

        asyncio.run(_run())


class TestSuspiciousReasonCodes(unittest.IsolatedAsyncioTestCase):
    async def test_flags_abbreviated_and_digit_codes_as_warnings_only(self) -> None:
        from test_tools_verifier import _LocalHostEnv

        with tempfile.TemporaryDirectory() as tmp:
            env = _LocalHostEnv(Path(tmp))
            out_dir = env.app_dir / "output"
            out_dir.mkdir(parents=True)
            (out_dir / "answer.json").write_text(
                json.dumps(
                    {
                        "tu_choi": {"DH-1": "HM", "DH-2": "VUOT_HAN_MUC"},
                        "bi_loai": {"NCC-1": "1"},
                        "rejected": {"R-1": "QH"},
                        "refused": {"R-2": "2"},
                        "nested_list_refused": {
                            "tu_choi": [
                                {"id": "1", "kho": "HN", "tien_te": "VND", "ly_do": "VUOT_HAN_MUC"},
                                {"id": "2", "kho": "HCM", "ly_do": "HM"},
                            ]
                        },
                        "nested_dict_refused": {
                            "rejected": {"DH-9": {"loai": "A", "kho": "DN", "reason_code": "HET_PHEP"}}
                        },
                        "items": [
                            {"id": "A", "status": "REFUSED", "reason_code": "TC"},
                            {"id": "B", "status": "REFUSED", "ma_ly_do": "HET_PHEP"},
                            {"id": "C", "status": "REFUSED", "ly_do": "3"},
                            {"id": "D", "status": "APPROVED", "count": 2},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            ok, report = await verify_expected_outputs(
                env,  # type: ignore[arg-type]
                "Write /app/output/answer.json.",
                check_libreoffice_recalc=False,
            )
            self.assertTrue(ok, f"Warnings must NOT hard-block finish: {report}")
            self.assertIn("SUSPICIOUS_REASON_CODE", report)
            self.assertIn("$.tu_choi.DH-1='HM'", report)
            self.assertIn("$.bi_loai.NCC-1='1'", report)
            self.assertIn("$.rejected.R-1='QH'", report)
            self.assertIn("$.refused.R-2='2'", report)
            self.assertIn("$.nested_list_refused.tu_choi[1].ly_do='HM'", report)
            self.assertNotIn("kho='HN'", report)
            self.assertNotIn("tien_te='VND'", report)
            self.assertNotIn("kho='HCM'", report)
            self.assertNotIn("loai='A'", report)
            self.assertNotIn("kho='DN'", report)
            self.assertNotIn("VUOT_HAN_MUC", report)
            self.assertNotIn("HET_PHEP", report)
            self.assertNotIn("$.items[3].count", report)

    async def test_one_shot_soft_reject_when_critic_skipped(self) -> None:
        roster = build_model_roster(
            "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro",
            "vnptai-hackathon-2026/v-swift",
        )
        responses = [
            _make_response(tool_calls=[_make_tc("f1", "finish", {"summary": "done"})]),
            _make_response(tool_calls=[_make_tc("f2", "finish", {"summary": "verified"})]),
        ]
        create_mock = AsyncMock(side_effect=responses)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        class _WarnExec:
            def __init__(self) -> None:
                self._env = SimpleNamespace(
                    exec=AsyncMock(
                        return_value=SimpleNamespace(
                            return_code=0,
                            stdout=json.dumps(
                                {
                                    "ok": True,
                                    "errors": [],
                                    "warnings": [
                                        "SUSPICIOUS_REASON_CODE: /app/output/answer.json "
                                        "$.tu_choi.DH-46408='HM' (verify exact verbatim policy code)"
                                    ],
                                    "verified": ["/app/output/answer.json (100B)"],
                                    "listing": [],
                                    "extra_count": 0,
                                }
                            ),
                            stderr="",
                        )
                    )
                )

            async def execute(self, name: str, raw_args: str, max_timeout_sec: int = 120) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                if name == "finish":
                    return ToolResult(text="done", is_finish=True)
                return ToolResult(text="ok")

        # remaining=40s -> Layer-1 runs (>=15s), Critic skipped (<50s), soft-reject fires ONCE (>=20s).
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_WarnExec(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=40,
                started_at=time.monotonic(),
                request_timeout_sec=15,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                env_probe=EnvProbe("none", False, False, "", [], ""),
                instruction="Write /app/output/answer.json.",
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.await_count, 2)
        tool_msgs = [m["content"] for m in final["messages"] if m.get("role") == "tool"]
        self.assertTrue(any("Reason code verification required" in str(m) for m in tool_msgs))

    async def test_no_soft_reject_when_remaining_below_20s(self) -> None:
        roster = build_model_roster(
            "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro",
            "vnptai-hackathon-2026/v-swift",
        )
        create_mock = AsyncMock(
            side_effect=[_make_response(tool_calls=[_make_tc("f1", "finish", {"summary": "done"})])]
        )
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))

        class _WarnExec:
            def __init__(self) -> None:
                self._env = SimpleNamespace(
                    exec=AsyncMock(
                        return_value=SimpleNamespace(
                            return_code=0,
                            stdout=json.dumps(
                                {
                                    "ok": True,
                                    "errors": [],
                                    "warnings": [
                                        "SUSPICIOUS_REASON_CODE: /app/output/answer.json $.tu_choi.X='HM'"
                                    ],
                                    "verified": ["/app/output/answer.json (100B)"],
                                    "listing": [],
                                    "extra_count": 0,
                                }
                            ),
                            stderr="",
                        )
                    )
                )

            async def execute(self, name: str, raw_args: str, max_timeout_sec: int = 120) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                return ToolResult(text="done", is_finish=(name == "finish"))

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            graph = build_agent_graph(
                client=fake_client,  # type: ignore[arg-type]
                executor=_WarnExec(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=4,
                time_budget_sec=18,
                started_at=time.monotonic(),
                request_timeout_sec=15,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                env_probe=EnvProbe("none", False, False, "", [], ""),
                instruction="Write /app/output/answer.json.",
            )
            final = await graph.ainvoke(_initial_state())

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(create_mock.await_count, 1)


class TestGuiCriticScreenshotAndPrompts(unittest.IsolatedAsyncioTestCase):
    async def test_critic_recaptures_after_gui_act_and_skips_after_pure_screenshot(self) -> None:
        roster = build_model_roster(
            "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro",
            "vnptai-hackathon-2026/v-swift",
        )

        class _CountingGuiExec:
            def __init__(self, fail_fresh_shot: bool = False) -> None:
                self._env = None
                self.shot_calls = 0
                self.fail_fresh_shot = fail_fresh_shot

            async def execute(self, name: str, raw_args: str, max_timeout_sec: int = 120) -> ToolResult:
                _ = (raw_args, max_timeout_sec)
                if name == "finish":
                    return ToolResult(text="done", is_finish=True)
                if name == "gui_screenshot":
                    self.shot_calls += 1
                    if self.fail_fresh_shot and self.shot_calls >= 1:
                        raise asyncio.TimeoutError("simulated gui stall")
                    return ToolResult(
                        text="shot",
                        image_data_uri="data:image/png;base64,FRESH",
                    )
                return ToolResult(
                    text="gui_act ok",
                    image_data_uri="data:image/png;base64,ACTIMG",
                    screen_changed=True,
                )

        # Case A: gui_act -> finish (post-write nudge) -> finish (Critic recaptures fresh shot; fails -> falls back to ACTIMG)
        exec_a = _CountingGuiExec(fail_fresh_shot=True)
        client_a = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        side_effect=[
                            _make_response(tool_calls=[_make_tc("g1", "gui_act", {"actions": [{"type": "click", "x": 10, "y": 10}]})]),
                            _make_response(tool_calls=[_make_tc("f1", "finish", {"summary": "done"})]),
                            _make_response(tool_calls=[_make_tc("f2", "finish", {"summary": "done"})]),
                            _make_response(content="VERDICT: PASS"),
                        ]
                    )
                )
            )
        )
        with tempfile.TemporaryDirectory() as tmp_a:
            traj_a = TrajectoryLogger(Path(tmp_a), {"model": "vnptai-hackathon-2026/v-swift"})
            g_a = build_agent_graph(
                client=client_a,  # type: ignore[arg-type]
                executor=exec_a,  # type: ignore[arg-type]
                trajectory=traj_a,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=15,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                gui_mode="gui_x11",
            )
            res_a = await g_a.ainvoke(_initial_state())
        self.assertEqual(res_a["stop_reason"], "finish_tool")
        self.assertGreaterEqual(exec_a.shot_calls, 1)

        # Case B: gui_screenshot -> finish (MUST skip redundant extra capture before Critic)
        exec_b = _CountingGuiExec(fail_fresh_shot=False)
        client_b = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        side_effect=[
                            _make_response(tool_calls=[_make_tc("gs", "gui_screenshot", {"grid": False})]),
                            _make_response(tool_calls=[_make_tc("f2", "finish", {"summary": "done"})]),
                            _make_response(content="VERDICT: PASS"),
                        ]
                    )
                )
            )
        )
        with tempfile.TemporaryDirectory() as tmp_b:
            traj_b = TrajectoryLogger(Path(tmp_b), {"model": "vnptai-hackathon-2026/v-swift"})
            g_b = build_agent_graph(
                client=client_b,  # type: ignore[arg-type]
                executor=exec_b,  # type: ignore[arg-type]
                trajectory=traj_b,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=15,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                gui_mode="gui_x11",
            )
            res_b = await g_b.ainvoke(_initial_state())
        self.assertEqual(res_b["stop_reason"], "finish_tool")
        self.assertEqual(exec_b.shot_calls, 1)

        # Case C: cropped gui_screenshot(crop=[...], grid=False) -> finish (MUST recapture full screen!)
        exec_c = _CountingGuiExec(fail_fresh_shot=False)
        client_c = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        side_effect=[
                            _make_response(tool_calls=[_make_tc("gsc", "gui_screenshot", {"crop": [0, 0, 120, 80], "grid": False})]),
                            _make_response(tool_calls=[_make_tc("f3", "finish", {"summary": "done"})]),
                            _make_response(content="VERDICT: PASS"),
                        ]
                    )
                )
            )
        )
        with tempfile.TemporaryDirectory() as tmp_c:
            traj_c = TrajectoryLogger(Path(tmp_c), {"model": "vnptai-hackathon-2026/v-swift"})
            g_c = build_agent_graph(
                client=client_c,  # type: ignore[arg-type]
                executor=exec_c,  # type: ignore[arg-type]
                trajectory=traj_c,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=6,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=15,
                backoff_base_sec=0.0,
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                gui_mode="gui_x11",
            )
            res_c = await g_c.ainvoke(_initial_state())
        self.assertEqual(res_c["stop_reason"], "finish_tool")
        self.assertEqual(exec_c.shot_calls, 2)

        # Verify Critic payload received FRESH screenshot in Case C and ACTIMG fallback in Case A
        critic_msg_a = str(client_a.chat.completions.create.call_args_list[-1].kwargs["messages"])
        critic_msg_c = str(client_c.chat.completions.create.call_args_list[-1].kwargs["messages"])
        self.assertIn("base64,ACTIMG", critic_msg_a)
        self.assertIn("base64,FRESH", critic_msg_c)

    def test_prompt_hygiene_keeps_240s_anchor_and_rules(self) -> None:
        self.assertIn("remaining ~240s", GUI_SYSTEM_ADDENDUM)
        self.assertIn("active status filters", GUI_SYSTEM_ADDENDUM)
        self.assertIn("secondary tabs", GUI_SYSTEM_ADDENDUM)
        self.assertIn("handwritten IDs/dates/prefixes", SYSTEM_PROMPT)
        self.assertIn("zero-side-effect gate", SYSTEM_PROMPT)


class TestNarrowPdfImageSkipGuard(unittest.IsolatedAsyncioTestCase):
    async def test_short_text_with_large_image_routes_to_ocr_while_watermark_and_logo_skip(self) -> None:
        import pypdfium2 as pdfium

        # Fake engine that simply records OCR calls and returns a marker result.
        ocr_calls: list[str] = []

        class _FakeEngine:
            def ocr_bgr(self, img_bgr, *, source_label: str = "", max_boxes=None):
                from harness.ocr import OCRResult
                ocr_calls.append(source_label)
                return OCRResult(
                    lines=[],
                    rows=["OCR_OK"],
                    full_text="OCR_OK",
                    box_count=1,
                    det_s=0.01,
                    rec_s=0.01,
                    has_checkbox_hint=False,
                    is_handwritten_hint=False,
                    image_size=(32, 32),
                    recognizers_used=["fake_ocr"],
                )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Create 3 synthetic PDFs via Pillow/report-free image-to-PDF or pypdfium2:
            # Instead of requiring reportlab, mock pypdfium2.PdfDocument to cleanly test
            # all 4 exact branches: pure text, long text + watermark, short text + small logo,
            # and short text + substantial embedded image.
            class _FakeObj:
                def __init__(self, bounds: tuple[float, float, float, float]) -> None:
                    self._b = bounds

                def get_bounds(self) -> tuple[float, float, float, float]:
                    return self._b

            class _FakeTextPage:
                def __init__(self, txt: str) -> None:
                    self._txt = txt

                def get_text_range(self) -> str:
                    return self._txt

                def close(self) -> None:
                    pass

            class _FakePage:
                def __init__(self, txt: str, imgs: list[tuple[float, float, float, float]]) -> None:
                    self._txt = txt
                    self._imgs = imgs

                def get_textpage(self) -> _FakeTextPage:
                    return _FakeTextPage(self._txt)

                def get_size(self) -> tuple[float, float]:
                    return (600.0, 800.0)  # area = 480,000

                def get_objects(self, filter=None):
                    return [_FakeObj(b) for b in self._imgs]

                def close(self) -> None:
                    pass

            page_map = {
                "pure.pdf": [_FakePage("A" * 100, [])],
                "watermark.pdf": [_FakePage("B" * 500, [(0, 0, 600, 800)])],
                "logo.pdf": [_FakePage("C" * 100, [(10, 720, 90, 790)])],  # 80x70 = 5600 (1.2%)
                "hybrid.pdf": [_FakePage("D" * 100, [(50, 100, 450, 500)])],  # 400x400 = 160,000 (33%)
                "multi_img.pdf": [
                    _FakePage(
                        "E" * 100,
                        [
                            (10, 10, 260, 210),  # 250x200 = 50,000 (10.4%)
                            (10, 220, 260, 420),  # 250x200 = 50,000 (10.4%) -> cum 20.8%
                        ],
                    )
                ],
            }

            class _FakeDoc:
                def __init__(self, path_str: str) -> None:
                    self._pages = page_map[Path(path_str).name]

                def __len__(self) -> int:
                    return len(self._pages)

                def __getitem__(self, idx: int) -> _FakePage:
                    return self._pages[idx]

                def close(self) -> None:
                    pass

            # Create tiny dummy files for download_file mock
            dummy_files = {}
            for name in page_map:
                p = tdir / name
                p.write_bytes(b"%PDF-1.4\n%%EOF\n")
                dummy_files[f"/app/{name}"] = p

            async def _fake_download(source_path: str, target_path: Path) -> None:
                Path(target_path).write_bytes(dummy_files[source_path].read_bytes())
                # Keep original name suffix logic simple by storing mapped name
                mapped_key = Path(source_path).name
                _last_downloaded[str(target_path)] = mapped_key

            _last_downloaded: dict[str, str] = {}

            class _NamedFakeDoc(_FakeDoc):
                def __init__(self, path_str: str) -> None:
                    key = _last_downloaded[path_str]
                    self._pages = page_map[key]

            fake_env = SimpleNamespace(
                download_file=_fake_download,
                exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="", stderr="")),
            )
            ex = ToolExecutor(fake_env)  # type: ignore[arg-type]

            rendered_called: list[str] = []

            def _fake_render(local_path: Path, dpi: int = 200, max_pages: int = 6, pages=None, page_numbers=None):
                _ = (dpi, max_pages, pages, page_numbers)
                rendered_called.append(_last_downloaded[str(local_path)])
                import numpy as np
                return 1, [(1, np.zeros((32, 32, 3), dtype=np.uint8))]

            with (
                patch("harness.tools.get_ocr_engine", return_value=_FakeEngine()),
                patch.object(pdfium, "PdfDocument", _NamedFakeDoc),
                patch("harness.tools.render_pdf_pages_bgr", side_effect=_fake_render),
            ):
                res = await ex.execute(
                    "ocr_files",
                    json.dumps({"paths": list(dummy_files.keys())}),
                )

            self.assertFalse(res.is_error, res.text)
            self.assertEqual(sorted(rendered_called), ["hybrid.pdf", "multi_img.pdf"])
            self.assertEqual(sorted(ocr_calls), ["/app/hybrid.pdf#page=1", "/app/multi_img.pdf#page=1"])
            self.assertIn("A" * 100, res.text)
            self.assertIn("B" * 500, res.text)
            self.assertIn("C" * 100, res.text)
            self.assertIn("OCR_OK", res.text)


if __name__ == "__main__":
    unittest.main()
