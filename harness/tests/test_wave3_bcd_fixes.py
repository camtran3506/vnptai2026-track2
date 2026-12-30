"""Pure unittest suite covering Wave 3 B+C+D fixes (excluding #10)."""
from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from openai import APITimeoutError
from PIL import Image

from harness.graph import (
    GUI_SYSTEM_ADDENDUM,
    SYSTEM_PROMPT,
    _CRITIC_SYSTEM_PROMPT,
    _format_critic_user_message,
    build_agent_graph,
)
from harness.gui import _DESKTOP_ACTION_RUNNER, _X11_ACTION_RUNNER, _parse_key_tokens
from harness.models import build_model_roster
from harness.ocr import OCRResult
from harness.tools import (
    ToolExecutor,
    ToolResult,
    _build_compact_ocr_index,
    _is_gui_desktop_api_shell_call,
    _parse_and_validate_args,
)
from harness.trajectory import TrajectoryLogger

ENV_MODELS = "vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-pro"


def _make_png_bytes(color: tuple[int, int, int] = (200, 200, 200), size: tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_tc(tc_id: str, name: str, args: dict | str):
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return SimpleNamespace(id=tc_id, function=SimpleNamespace(name=name, arguments=raw))


def _make_finish_tc(tc_id: str = "fin_1", summary: str = "done"):
    return _make_tc(tc_id, "finish", {"summary": summary})


def _make_response(
    *,
    content: str = "",
    tool_calls=None,
    finish_reason: str = "tool_calls",
    response_id: str = "resp-1",
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(id=response_id, choices=[choice], usage=usage)


def _initial_state(
    *,
    model_id: str = "vnptai-hackathon-2026/v-swift",
    short_name: str = "v-swift",
    prompt: str = "Do task.",
) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": prompt},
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
        "active_tool_choice": "auto",
        "max_tokens_override": None,
        "text_only_retries": 0,
        "length_retries": 0,
    }


class _FakeEnv:
    def __init__(self, *, stdout: str = "", stderr: str = "", return_code: int = 0, files: dict[str, bytes] | None = None):
        self.stdout = stdout
        self.stderr = stderr
        self.return_code = return_code
        self.files = dict(files or {})
        self.commands: list[str] = []
        self.downloads: list[str] = []
        self.uploaded: dict[str, bytes] = {}

    async def exec(self, command: str, timeout_sec: int = 60, **_kwargs):
        self.commands.append(command)
        return SimpleNamespace(stdout=self.stdout, stderr=self.stderr, return_code=self.return_code)

    async def download_file(self, source_path: str, target_path: Path):
        self.downloads.append(source_path)
        if source_path not in self.files:
            raise FileNotFoundError(source_path)
        Path(target_path).write_bytes(self.files[source_path])

    async def upload_file(self, source_path: Path, target_path: str):
        self.uploaded[target_path] = Path(source_path).read_bytes()


class _FakeExecutor:
    def __init__(self, result_fn=None, env=None):
        self._result_fn = result_fn
        self._env = env
        self.inspected_files: set[str] = set()
        self.inspected_patterns: set[str] = set()

    async def execute(self, name: str, raw_args: str, *, max_timeout_sec: int | None = None) -> ToolResult:
        _ = max_timeout_sec
        if self._result_fn is not None:
            return self._result_fn(name, raw_args)
        if name == "finish":
            return ToolResult(text="done", is_finish=True)
        return ToolResult(text="ok")


def _fake_ocr_result(text: str = "Hóa đơn mẫu") -> OCRResult:
    return OCRResult(
        lines=[],
        rows=[text],
        full_text=text,
        box_count=1,
        det_s=0.01,
        rec_s=0.02,
        has_checkbox_hint=False,
        is_handwritten_hint=False,
        image_size=(64, 64),
        recognizers_used=["VietOCR-ONNX(INT8)"],
    )


class TestD11KeyTokenParsing(unittest.TestCase):
    def test_parse_key_tokens_trailing_and_standalone_plus(self) -> None:
        self.assertEqual(_parse_key_tokens({"key": "+"}), ["+"])
        self.assertEqual(_parse_key_tokens({"key": "ctrl+"}), ["ctrl", "+"])
        self.assertEqual(_parse_key_tokens({"key": "ctrl++"}), ["ctrl", "+"])
        self.assertEqual(_parse_key_tokens({"key": "ctrl+shift+"}), ["ctrl", "shift", "+"])
        self.assertEqual(_parse_key_tokens({"key": "ctrl+plus"}), ["ctrl", "+"])
        self.assertEqual(_parse_key_tokens({"key": "ctrl+equal"}), ["ctrl", "="])
        self.assertEqual(_parse_key_tokens({"key": "ctrl+a"}), ["ctrl", "a"])
        self.assertEqual(_parse_key_tokens({"key": "Alt+Left"}), ["alt", "left"])

    def test_desktop_and_x11_runners_handle_plus_key(self) -> None:
        self.assertIn("'+': 'plus'", _DESKTOP_ACTION_RUNNER)
        self.assertIn("'=': 'equal'", _DESKTOP_ACTION_RUNNER)
        self.assertIn("'-': 'minus'", _DESKTOP_ACTION_RUNNER)
        self.assertIn("safe_lower_joined = ['plus' if k == '+' else k for k in lower_keys]", _DESKTOP_ACTION_RUNNER)

        # Execute norm_key from _X11_ACTION_RUNNER snippet directly
        ns: dict = {}
        key_map_end = _X11_ACTION_RUNNER.index("def run(")
        snippet = _X11_ACTION_RUNNER[_X11_ACTION_RUNNER.index("KEY_MAP = {") : key_map_end]
        exec(snippet, ns)
        self.assertEqual(ns["norm_key"]({"key": "ctrl+"}), "ctrl+plus")
        self.assertEqual(ns["norm_key"]({"key": "ctrl++"}), "ctrl+plus")
        self.assertEqual(ns["norm_key"]({"key": "+"}), "plus")
        self.assertEqual(ns["norm_key"]({"key": "Alt+Left"}), "alt+Left")


class TestD13ViewImageForceRender(unittest.TestCase):
    def test_view_image_tolerates_force_render_and_rejects_other_unknowns(self) -> None:
        args_b, err_b = _parse_and_validate_args("view_image", '{"path": "/tmp/a.pdf", "force_render": true}')
        self.assertIsNone(err_b)
        assert args_b is not None
        self.assertNotIn("force_render", args_b)

        args_s, err_s = _parse_and_validate_args("view_image", '{"path": "/tmp/a.pdf", "force_render": "true"}')
        self.assertIsNone(err_s)
        assert args_s is not None
        self.assertNotIn("force_render", args_s)

        _, err_bad = _parse_and_validate_args("view_image", '{"path": "/tmp/a.pdf", "unknown_param": 1}')
        self.assertIsNotNone(err_bad)
        self.assertIn("unexpected parameter", err_bad or "")


class TestD12OcrFilesExtensionGuard(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_non_visual_files_before_download(self) -> None:
        env = _FakeEnv(files={"/app/files/scan.png": _make_png_bytes()})
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        fake_engine = SimpleNamespace(
            ocr_image=lambda _p, source_label="": _fake_ocr_result("OK"),
            pipeline_summary="test",
            rec_mode="hybrid",
            models_dir="/tmp/m",
            has_vietocr_model=True,
            has_htr_model=True,
        )

        with patch("harness.tools.get_ocr_engine", return_value=fake_engine):
            res_all_bad = await ex.execute(
                "ocr_files",
                json.dumps(
                    {
                        "paths": [
                            "/app/files/note.txt",
                            "/app/files/doc.docx",
                            "/app/files/sheet.xlsx",
                            "/app/files/data.csv",
                            "/app/files/meta.json",
                        ]
                    }
                ),
            )
            self.assertTrue(res_all_bad.is_error)
            self.assertEqual(env.downloads, [])
            self.assertIn("read_file", res_all_bad.text)
            self.assertNotIn("UnidentifiedImageError", res_all_bad.text)

            res_mixed = await ex.execute(
                "ocr_files",
                json.dumps({"paths": ["/app/files/note.txt", "/app/files/scan.png"]}),
            )
            self.assertFalse(res_mixed.is_error)
            self.assertEqual(env.downloads, ["/app/files/scan.png"])
            self.assertIn("1/2 files OK", res_mixed.text)


class TestB7GuiDesktopShellAndNavHints(unittest.IsolatedAsyncioTestCase):
    async def test_gui_desktop_blocks_gui_local_8000_and_hints_dot_local_curl(self) -> None:
        self.assertTrue(_is_gui_desktop_api_shell_call("curl -s http://gui.local:8000/v1/screenshot"))
        self.assertTrue(_is_gui_desktop_api_shell_call("curl http://127.0.0.1:8000/v1/action -d '{}'"))
        self.assertFalse(_is_gui_desktop_api_shell_call("curl -s http://erp.local:8080/tep/q.pdf"))

        env = _FakeEnv(stderr="curl: (6) Could not resolve host: erp.local", return_code=6)
        ex = ToolExecutor(env, gui_mode="gui_desktop")  # type: ignore[arg-type]

        res_blocked = await ex.execute(
            "run_shell",
            json.dumps({"command": "curl -s http://gui.local:8000/v1/screenshot"}),
        )
        self.assertTrue(res_blocked.is_error)
        self.assertIn("BLOCKED (gui_desktop)", res_blocked.text)
        self.assertEqual(env.commands, [])

        res_hint = await ex.execute(
            "run_shell",
            json.dumps({"command": "curl -s http://erp.local:8080/tep/quy_che.pdf -o /tmp/q.pdf"}),
        )
        self.assertTrue(res_hint.is_error)
        self.assertIn("[gui_desktop hint:", res_hint.text)

    async def test_gui_desktop_runtime_alt_left_and_scroll_hints(self) -> None:
        alt_tc = _make_tc("k1", "gui_act", {"actions": [{"type": "key", "key": "Alt+Left"}]})
        scroll_tc = _make_tc("s1", "gui_act", {"actions": [{"type": "scroll", "x": 640, "y": 400, "dy": 5}]})
        cm = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[alt_tc]),
                _make_response(tool_calls=[scroll_tc]),
                _make_response(tool_calls=[_make_finish_tc("f1")]),
            ]
        )
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

        def exec_fn(name: str, _raw: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            res = ToolResult(text="unchanged", screen_changed=False, image_data_uri="data:image/png;base64,AA==")
            res.state_changing = False  # type: ignore[attr-defined]
            return res

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-pro"})
            graph = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_fn),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                gui_mode="gui_desktop",
            )
            final = await graph.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
            data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        out_alt = data["steps"][0]["tool_results"][0]["output"]
        out_scroll = data["steps"][1]["tool_results"][0]["output"]
        self.assertIn("[GUI hint: Alt+Left had no effect", out_alt)
        self.assertIn("[GUI hint: Scroll/PageDown had no effect", out_scroll)


class TestB5B6GuiPostWriteAndFakeSave(unittest.IsolatedAsyncioTestCase):
    async def test_b5_gui_act_with_screenshot_and_screen_changed_true_skips_post_write_gate(self) -> None:
        click_tc = _make_tc("c1", "gui_act", {"actions": [{"type": "click", "x": 100, "y": 100}]})
        cm_ok = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[click_tc]),
                _make_response(tool_calls=[_make_finish_tc("f1")]),
            ]
        )
        fc_ok = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_ok)))

        def exec_changed(name: str, _raw: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            res = ToolResult(text="clicked", screen_changed=True, image_data_uri="data:image/png;base64,AA==")
            res.state_changing = True  # type: ignore[attr-defined]
            return res

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc_ok,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_changed),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,  # ~40s remaining (>25s, <50s)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                gui_mode="gui_x11",
            )
            final = await g.ainvoke(_initial_state())
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(cm_ok.call_count, 2)

        # When image_data_uri is None, post-write gate still fires!
        cm_no_img = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[click_tc]),
                _make_response(tool_calls=[_make_finish_tc("f1")]),
                _make_response(tool_calls=[_make_tc("gs", "gui_screenshot", {"grid": False})]),
                _make_response(tool_calls=[_make_finish_tc("f2")]),
            ]
        )
        fc_no_img = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_no_img)))

        def exec_no_img(name: str, _raw: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            res = ToolResult(text="ok", screen_changed=True, image_data_uri=None)
            res.state_changing = True  # type: ignore[attr-defined]
            return res

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            g2 = build_agent_graph(
                client=fc_no_img,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_no_img),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                gui_mode="gui_x11",
            )
            final2 = await g2.ainvoke(_initial_state())
            t2 = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
        self.assertEqual(final2["stop_reason"], "finish_tool")
        self.assertEqual(cm_no_img.call_count, 4)
        self.assertIn("Post-write verification required", t2["steps"][1]["tool_results"][0]["output"])

    async def test_b6_screen_changed_false_cannot_be_cleared_by_screenshot_and_warns_critic(self) -> None:
        click_miss = _make_tc("c1", "gui_act", {"actions": [{"type": "click", "x": 1145, "y": 728}]})
        shot_tc = _make_tc("gs1", "gui_screenshot", {"grid": False})
        click_hit = _make_tc("c2", "gui_act", {"actions": [{"type": "click", "x": 1145, "y": 728}]})
        cm = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[click_miss]),
                _make_response(tool_calls=[shot_tc]),
                _make_response(tool_calls=[_make_finish_tc("f1")]),  # MUST reject (gui_no_change!)
                _make_response(tool_calls=[click_hit]),
                _make_response(tool_calls=[_make_finish_tc("f2")]),  # cleared by screen_changed=True + img
            ]
        )
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

        def exec_fn(name: str, _raw: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            if name == "gui_screenshot":
                return ToolResult(text="shot", image_data_uri="data:image/png;base64,AA==")
            # First gui_act misses, second hits
            nonlocal hits
            hits += 1
            res = ToolResult(
                text="act",
                screen_changed=(hits >= 2),
                image_data_uri="data:image/png;base64,AA==",
            )
            res.state_changing = True  # type: ignore[attr-defined]
            return res

        hits = 0
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_fn),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 260,
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                gui_mode="gui_x11",
            )
            final = await g.ainvoke(_initial_state())
            data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        rej_out = data["steps"][2]["tool_results"][0]["output"]
        self.assertIn("screen_changed=False", rej_out)
        self.assertIn("Tab+Space/Enter", rej_out)

        critic_msg = _format_critic_user_message(
            instruction="Save answers",
            finish_summary="done",
            pinned_policy="",
            evidence={},
            action_log=[],
            gui_mode="gui_x11",
            gui_act_count=3,
            gui_state_changing_count=2,
            latest_gui_screenshot=None,
            last_gui_state_changing_screen_changed=False,
        )
        self.assertIn("last_gui_state_changing_screen_changed=False", critic_msg)
        self.assertIn("WARNING: The last state-changing GUI action reported screen_changed=False!", critic_msg)


class TestC8TimeoutsAndLengthFallbacks(unittest.IsolatedAsyncioTestCase):
    async def test_v_flash_truncated_tool_args_switches_immediately_to_v_swift(self) -> None:
        # Step 0: v-swift performs a big readonly read_file (>6000 chars) -> routes step 1 to v-flash (bulk_ingest).
        # Step 1: v-flash returns finish_reason="length" with truncated tool_calls JSON.
        # Step 2: must switch to v-swift with max_tokens=8192 and NOT bounce back to v-flash.
        read_tc = _make_tc("r0", "read_file", {"path": "/app/files/big.txt"})
        bad_tc = _make_tc("c_bad", "write_file", '{"path":"/tmp/solve.py","content":"trunc')
        r0 = _make_response(tool_calls=[read_tc], finish_reason="tool_calls")
        trunc = _make_response(content="", tool_calls=[bad_tc], finish_reason="length")
        ok = _make_response(tool_calls=[_make_finish_tc("f1")], finish_reason="tool_calls")
        cm = AsyncMock(side_effect=[r0, trunc, ok])
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

        def exec_big_read(name: str, _raw: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            return ToolResult(text="x" * 7000)

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_big_read),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                primary_model=("vnptai-hackathon-2026/v-swift", "v-swift"),
                flash_model=("vnptai-hackathon-2026/v-flash", "v-flash"),
                fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift")],
                model_roster=build_model_roster(ENV_MODELS),
                request_timeout_sec=100,
                backoff_base_sec=0.0,
            )
            final = await g.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-swift", short_name="v-swift"))
            data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(cm.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-flash")
        self.assertEqual(cm.call_args_list[2].kwargs["model"], "vnptai-hackathon-2026/v-swift")
        self.assertEqual(cm.call_args_list[2].kwargs["max_tokens"], 8192)
        self.assertTrue(any(s.get("error_type") == "length_flash_fallback_swift" for s in data["steps"]))

    async def test_dynamic_timeout_caps_and_early_v_pro_timeout_fallback(self) -> None:
        ok = _make_response(tool_calls=[_make_finish_tc()], finish_reason="tool_calls")
        for elapsed, model_id, short_name, reasoning, expected in [
            (100, "vnptai-hackathon-2026/v-pro", "v-pro", "low", 75.0),     # rem=200s
            (100, "vnptai-hackathon-2026/v-swift", "v-swift", "off", 60.0), # rem=200s
            (160, "vnptai-hackathon-2026/v-pro", "v-pro", "low", 60.0),     # rem=140s
            (160, "vnptai-hackathon-2026/v-swift", "v-swift", "off", 45.0), # rem=140s
        ]:
            cm = AsyncMock(return_value=ok)
            fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))
            with tempfile.TemporaryDirectory() as tmp:
                traj = TrajectoryLogger(Path(tmp), {"model": model_id})
                g = build_agent_graph(
                    client=fc,  # type: ignore[arg-type]
                    executor=_FakeExecutor(),  # type: ignore[arg-type]
                    trajectory=traj,
                    full_model_id=model_id,
                    short_name=short_name,
                    reasoning=reasoning,
                    max_tokens=8192,
                    tool_choice="auto",
                    max_steps=5,
                    time_budget_sec=300,
                    started_at=time.monotonic() - elapsed,
                    request_timeout_sec=100,
                    backoff_base_sec=0.0,
                )
                await g.ainvoke(_initial_state(model_id=model_id, short_name=short_name))
            self.assertEqual(cm.call_args_list[0].kwargs["timeout"], expected)

        # v-pro timeout at remaining=120s (<=150s) falls back immediately to v-swift(off)
        req = httpx.Request("POST", "https://api.genai.vnpt.vn/llm/v1/chat/completions")
        to_err = APITimeoutError(request=req)
        cm_to = AsyncMock(side_effect=[to_err, ok])
        fc_to = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_to)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-pro"})
            g_to = build_agent_graph(
                client=fc_to,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="medium",
                max_tokens=12288,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=300,
                started_at=time.monotonic() - 180,  # ~120s remaining
                fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift")],
                request_timeout_sec=100,
                backoff_base_sec=0.0,
            )
            final = await g_to.ainvoke(_initial_state(model_id="vnptai-hackathon-2026/v-pro", short_name="v-pro"))
        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(cm_to.call_count, 2)
        self.assertEqual(cm_to.call_args_list[0].kwargs["model"], "vnptai-hackathon-2026/v-pro")
        self.assertEqual(cm_to.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")


class TestC9CriticBudgetAndDuplicateRules(unittest.IsolatedAsyncioTestCase):
    async def test_critic_cycle2_skipped_below_95s_while_cycle1_runs_at_70s(self) -> None:
        responses = [
            _make_response(tool_calls=[_make_finish_tc("f1")], response_id="w1"),
            _make_response(content="VERDICT: FAIL\n1. Check amount.", finish_reason="stop", response_id="c1"),
            _make_response(tool_calls=[_make_finish_tc("f2")], response_id="w2"),
        ]
        cm = AsyncMock(side_effect=responses)
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            traj = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_FakeExecutor(),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic() - 230,  # ~70s remaining (>=50s for c1, <95s for c2)
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_roster=build_model_roster(ENV_MODELS),
                instruction="Check ERP refunds.",
            )
            final = await g.ainvoke(_initial_state())
            data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(final["stop_reason"], "finish_tool")
        self.assertEqual(cm.call_count, 3)  # w1, c1, w2 (NO c2!)
        all_tool_outputs = [
            tr.get("output", "")
            for s in data["steps"]
            for tr in (s.get("tool_results") or [])
        ]
        self.assertTrue(any("NEVER create a 2nd/duplicate voucher" in o for o in all_tool_outputs))
        self.assertIn("DO NOT RE-CREATE / DO NOT DOUBLE-POST", _CRITIC_SYSTEM_PROMPT)


class TestD14MontageBoostMultiBatchAndPrompts(unittest.IsolatedAsyncioTestCase):
    async def test_view_image_source_montage_triggers_vision_boost_and_downscale_note(self) -> None:
        env = _FakeEnv(
            files={
                "/app/files/phieu_thu/a.png": _make_png_bytes((220, 220, 220)),
                "/app/files/phieu_thu/b.png": _make_png_bytes((200, 200, 200)),
            }
        )
        ex = ToolExecutor(env)  # type: ignore[arg-type]
        res = await ex.execute(
            "view_image",
            json.dumps({"paths": ["/app/files/phieu_thu/a.png", "/app/files/phieu_thu/b.png"]}),
        )
        self.assertFalse(res.is_error)
        self.assertIn("Contact-sheet grid downscales each image", res.text)

        # In graph, source montage boosts next step to v-pro; /tmp/ montage does NOT.
        src_tc = _make_tc("vi1", "view_image", {"paths": ["/app/files/a.png", "/app/files/b.png"]})
        tmp_tc = _make_tc("vi2", "view_image", {"paths": ["/tmp/a.png", "/tmp/b.png"]})
        cm = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[src_tc]),
                _make_response(tool_calls=[_make_finish_tc("f1")]),
            ]
        )
        fc = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm)))

        def exec_grid(name: str, _raw: str) -> ToolResult:
            if name == "finish":
                return ToolResult(text="done", is_finish=True)
            return ToolResult(text="grid", image_data_uri="data:image/png;base64,AA==", image_path="grid:a.png,b.png")

        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g = build_agent_graph(
                client=fc,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_grid),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_roster=build_model_roster(ENV_MODELS),
            )
            await g.ainvoke(_initial_state())
        self.assertEqual(cm.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-pro")

        cm_tmp = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[tmp_tc]),
                _make_response(tool_calls=[_make_finish_tc("f1")]),
            ]
        )
        fc_tmp = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=cm_tmp)))
        with tempfile.TemporaryDirectory() as tmp:
            traj = TrajectoryLogger(Path(tmp), {"model": "vnptai-hackathon-2026/v-swift"})
            g_tmp = build_agent_graph(
                client=fc_tmp,  # type: ignore[arg-type]
                executor=_FakeExecutor(result_fn=exec_grid),  # type: ignore[arg-type]
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-swift",
                short_name="v-swift",
                reasoning="off",
                max_tokens=8192,
                tool_choice="auto",
                max_steps=10,
                time_budget_sec=300,
                started_at=time.monotonic(),
                request_timeout_sec=30,
                backoff_base_sec=0.0,
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_reasoning="low",
                model_roster=build_model_roster(ENV_MODELS),
            )
            await g_tmp.ainvoke(_initial_state())
        self.assertEqual(cm_tmp.call_args_list[1].kwargs["model"], "vnptai-hackathon-2026/v-swift")

    def test_multi_batch_ocr_index_warning(self) -> None:
        idx = _build_compact_ocr_index(
            ["ocr_files(2/2 files OK):"],
            [{"path": "/app/a.png", "pages": [{"page": 1, "text": "hi"}]}],
            "/tmp/ocr_batch_2.json",
            "/tmp/ocr_batch_2.txt",
            all_batch_paths=["/tmp/ocr_batch_1.json", "/tmp/ocr_batch_2.json"],
        )
        self.assertIn("WARNING: 2 OCR batches exist in this session", idx)
        self.assertIn("/tmp/ocr_batch_1.json", idx)
        self.assertIn("/tmp/ocr_batch_2.json", idx)

    def test_prompt_updates_present(self) -> None:
        self.assertIn("load ALL of them via glob", SYSTEM_PROMPT)
        self.assertIn("qty × unit_price == line_total", SYSTEM_PROMPT)
        self.assertIn("datetime.date.weekday()", SYSTEM_PROMPT)
        self.assertIn("triage ONLY", SYSTEM_PROMPT)
        self.assertIn("1 / 1", GUI_SYSTEM_ADDENDUM)
        self.assertIn("filled input fields alone do NOT prove saving", GUI_SYSTEM_ADDENDUM)
        self.assertIn("last_gui_state_changing_screen_changed=False", _CRITIC_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
