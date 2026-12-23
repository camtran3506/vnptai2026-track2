"""Unit tests for the minimal VNPT Track 2 LangGraph baseline harness."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harness.agent import BaselineAgent
from harness.models import build_completion_kwargs, get_context_limit, resolve_model
from harness.tools import _parse_and_validate_args
from harness.trajectory import (
    TrajectoryLogger,
    compact_messages,
    convert_multimodal_tool_messages,
)

ENV_MODELS = "vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-pro"


class TestModels(unittest.TestCase):
    def test_resolve_short_aliases(self) -> None:
        self.assertEqual(
            resolve_model("v-swift", ENV_MODELS),
            ("vnptai-hackathon-2026/v-swift", "v-swift"),
        )
        self.assertEqual(
            resolve_model("v-flash", ENV_MODELS),
            ("vnptai-hackathon-2026/v-flash", "v-flash"),
        )
        self.assertEqual(
            resolve_model("v-pro", ENV_MODELS),
            ("vnptai-hackathon-2026/v-pro", "v-pro"),
        )

    def test_resolve_full_id_and_default(self) -> None:
        self.assertEqual(
            resolve_model("vnptai-hackathon-2026/v-pro", ENV_MODELS),
            ("vnptai-hackathon-2026/v-pro", "v-pro"),
        )
        self.assertEqual(
            resolve_model(None, ENV_MODELS, "openai/vnptai-hackathon-2026/v-flash"),
            ("vnptai-hackathon-2026/v-flash", "v-flash"),
        )
        self.assertEqual(
            resolve_model("", ENV_MODELS, None),
            ("vnptai-hackathon-2026/v-swift", "v-swift"),
        )

    def test_resolve_invalid_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_model("gpt-4o", ENV_MODELS)

    def test_context_limits(self) -> None:
        self.assertEqual(get_context_limit("v-flash"), 128_000)
        self.assertEqual(get_context_limit("v-swift"), 64_000)
        self.assertEqual(get_context_limit("v-pro"), 64_000)

    def test_completion_kwargs_swift_and_flash(self) -> None:
        off_kw = build_completion_kwargs("v-swift", reasoning="off", tool_choice="auto")
        self.assertFalse(off_kw["stream"])
        self.assertEqual(off_kw["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(off_kw["max_tokens"], 4096)

        on_kw = build_completion_kwargs("v-flash", reasoning="on", max_tokens=2048, tool_choice="required")
        self.assertEqual(on_kw["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}})
        self.assertEqual(on_kw["tool_choice"], "required")
        self.assertGreaterEqual(on_kw["max_tokens"], 8192)

    def test_completion_kwargs_pro(self) -> None:
        off_kw = build_completion_kwargs("v-pro", reasoning="off")
        self.assertNotIn("reasoning_effort", off_kw)
        self.assertNotIn("extra_body", off_kw)

        for level in ("low", "medium", "xhigh"):
            kw = build_completion_kwargs("v-pro", reasoning=level, max_tokens=1000)
            self.assertEqual(kw["reasoning_effort"], level)
            self.assertGreaterEqual(kw["max_tokens"], 8192)

        for bad in ("minimal", "high", "max"):
            with self.assertRaises(ValueError):
                build_completion_kwargs("v-pro", reasoning=bad)


class TestToolsValidation(unittest.TestCase):
    def test_valid_args(self) -> None:
        args, err = _parse_and_validate_args("run_shell", '{"command": "ls -la"}')
        self.assertIsNone(err)
        self.assertEqual(args["command"], "ls -la")

        args, err = _parse_and_validate_args("view_image", '{"path": "/tmp/a.png", "crop": [0, 0, 100, 100]}')
        self.assertIsNone(err)
        self.assertEqual(args["crop"], [0, 0, 100, 100])

    def test_invalid_args(self) -> None:
        _, err = _parse_and_validate_args("run_shell", "{bad json")
        self.assertIn("invalid JSON", err)
        _, err = _parse_and_validate_args("read_file", "{}")
        self.assertIn("requires", err)
        _, err = _parse_and_validate_args("view_image", '{"path": "/tmp/a.png", "crop": [1, 2]}')
        self.assertIn("crop", err)
        _, err = _parse_and_validate_args("unknown_tool", "{}")
        self.assertIn("unknown tool", err)


class TestTrajectoryAndCompaction(unittest.TestCase):
    def test_trajectory_logger_strips_images_and_writes_response_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            logger = TrajectoryLogger(logs_dir, {"model": "vnptai-hackathon-2026/v-swift"})
            logger.record_llm_step(
                step=0,
                model="vnptai-hackathon-2026/v-swift",
                response_id="chatcmpl-test-123",
                finish_reason="tool_calls",
                usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                content=None,
                reasoning_content="thinking...",
                tool_calls=[
                    {"id": "call_1", "function": {"name": "view_image", "arguments": '{"path": "/a.png"}'}}
                ],
            )
            logger.record_tool_results(
                [
                    {
                        "tool_call_id": "call_1",
                        "name": "view_image",
                        "output": "data:image/png;base64,AAAA",
                        "has_image": True,
                        "is_error": False,
                    }
                ]
            )
            logger.set_stop_reason("finish_tool")

            data = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(data["totals"]["total_tokens"], 120)
            self.assertEqual(data["steps"][0]["response_id"], "chatcmpl-test-123")
            self.assertNotIn("base64,AAAA", json.dumps(data))
            self.assertEqual(data["stop_reason"], "finish_tool")

    def test_compaction_keeps_tool_pairs_and_strips_old_images(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        for i in range(6):
            tc_id = f"call_{i}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": tc_id, "type": "function", "function": {"name": "view_image", "arguments": "{}"}}
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": [
                        {"type": "text", "text": "x" * 1200},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
                    ],
                }
            )

        compacted, did_compact = compact_messages(msgs, context_limit=64_000, last_prompt_tokens=50_000)
        self.assertTrue(did_compact)
        self.assertEqual(compacted[0]["role"], "system")
        self.assertEqual(compacted[1]["role"], "user")

        # Verify every tool message still matches an immediately preceding assistant tool_call id.
        valid_ids = set()
        for m in compacted:
            if m["role"] == "assistant" and m.get("tool_calls"):
                valid_ids = {tc["id"] for tc in m["tool_calls"]}
            elif m["role"] == "tool":
                self.assertIn(m["tool_call_id"], valid_ids)

        # Older image should be stripped.
        first_tool = next(m for m in compacted if m["role"] == "tool")
        self.assertNotIn("data:image/png;base64,BBBB", json.dumps(first_tool))

    def test_convert_multimodal_tool_messages(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "view_image", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [
                    {"type": "text", "text": "Image loaded"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,CCCC"}},
                ],
            },
        ]
        out, converted = convert_multimodal_tool_messages(msgs)
        self.assertTrue(converted)
        self.assertEqual(out[3]["role"], "tool")
        self.assertIsInstance(out[3]["content"], str)
        self.assertEqual(out[4]["role"], "user")
        self.assertEqual(out[4]["content"][1]["type"], "image_url")


class TestAgentContract(unittest.TestCase):
    def test_agent_capabilities(self) -> None:
        self.assertIsNotNone(BaselineAgent.MODEL_CONNECTION)
        self.assertTrue(BaselineAgent.capabilities.base_url)
        self.assertEqual(BaselineAgent.name(), "vnpt-baseline-agent")


if __name__ == "__main__":
    unittest.main()
