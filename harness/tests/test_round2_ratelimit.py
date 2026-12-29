"""Unit tests for PR 2: Round 2 shared-bucket rate limit mode and congestion-offload guard."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.agent import VnptAgent
from harness.models import build_model_roster, select_model_for_role
from harness.ratelimit import (
    SAFE_MAX_RPM,
    SAFE_MAX_TPM,
    SHARED_DEFAULT_MAX_RPM,
    SHARED_DEFAULT_MAX_TPM,
    RateLimiter,
    clear_rate_limiters,
    get_rate_limiter,
    resolve_rate_limit_config,
)


class _FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class TestRound2SharedBucketConfig(unittest.TestCase):
    def tearDown(self) -> None:
        clear_rate_limiters()

    def test_non_shared_mode_ignores_vnpt_max_env_and_keeps_v1_defaults(self) -> None:
        env = {"VNPT_MAX_RPM": "5", "VNPT_MAX_TPM": "50000"}
        with patch.dict(os.environ, env, clear=True):
            rpm, tpm, shared = resolve_rate_limit_config(
                default_max_rpm=SAFE_MAX_RPM,
                default_max_tpm=SAFE_MAX_TPM,
            )
        self.assertFalse(shared)
        self.assertEqual(rpm, SAFE_MAX_RPM)
        self.assertEqual(tpm, SAFE_MAX_TPM)

    def test_shared_mode_defaults_to_27_rpm_275k_tpm(self) -> None:
        with patch.dict(os.environ, {"VNPT_RATE_LIMIT_MODE": "shared"}, clear=True):
            rpm, tpm, shared = resolve_rate_limit_config(
                default_max_rpm=SAFE_MAX_RPM,
                default_max_tpm=SAFE_MAX_TPM,
            )
        self.assertTrue(shared)
        self.assertEqual(rpm, SHARED_DEFAULT_MAX_RPM)
        self.assertEqual(tpm, SHARED_DEFAULT_MAX_TPM)
        self.assertEqual((rpm, tpm), (27, 275_000))

    def test_precedence_ak_over_env_over_default(self) -> None:
        env = {
            "VNPT_RATE_LIMIT_MODE": "shared",
            "VNPT_MAX_RPM": "5",
            "VNPT_MAX_TPM": "50000",
        }
        with patch.dict(os.environ, env, clear=True):
            # env overrides default
            self.assertEqual(
                resolve_rate_limit_config(default_max_rpm=18, default_max_tpm=185_000),
                (5, 50_000, True),
            )
            # explicit --ak overrides env
            self.assertEqual(
                resolve_rate_limit_config(
                    explicit_max_rpm=12,
                    explicit_max_tpm=120_000,
                    default_max_rpm=18,
                    default_max_tpm=185_000,
                ),
                (12, 120_000, True),
            )
            # VnptAgent honors env when --ak omitted, and --ak when passed
            with tempfile.TemporaryDirectory() as td:
                a_env = VnptAgent(logs_dir=Path(td))
                self.assertTrue(a_env._shared_bucket)
                self.assertEqual((a_env._max_rpm, a_env._max_tpm), (5, 50_000))

                a_ak = VnptAgent(logs_dir=Path(td), max_rpm="9", max_tpm="90000")
                self.assertTrue(a_ak._shared_bucket)
                self.assertEqual((a_ak._max_rpm, a_ak._max_tpm), (9, 90_000))

    def test_cache_separates_shared_and_tiered_limiters(self) -> None:
        lim_tiered = get_rate_limiter("https://x", "k", max_rpm=27, max_tpm=275_000, shared_bucket=False)
        lim_shared = get_rate_limiter("https://x", "k", max_rpm=27, max_tpm=275_000, shared_bucket=True)
        self.assertIsNot(lim_tiered, lim_shared)
        self.assertFalse(lim_tiered.shared_bucket)
        self.assertTrue(lim_shared.shared_bucket)


class TestRound2SharedBucketBehavior(unittest.IsolatedAsyncioTestCase):
    async def test_interleaved_three_models_capped_at_27_rpm_not_81(self) -> None:
        clk = _FakeClock(100.0)
        limiter = RateLimiter(
            max_rpm=27,
            max_tpm=275_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            shared_bucket=True,
            clock=clk,
        )
        models = [
            "vnptai-hackathon-2026/v-flash",
            "vnptai-hackathon-2026/v-swift",
            "vnptai-hackathon-2026/v-pro",
        ]
        for i in range(27):
            m = models[i % 3]
            self.assertEqual(limiter.wait_needed(m, 1000), 0.0)
            await limiter.acquire(m, 1000, max_wait_sec=0.0)

        # The 28th request across ANY model must wait until window rolls over.
        for m in models:
            self.assertGreater(limiter.wait_needed(m, 1000), 0.0)
            self.assertEqual(limiter.available_headroom(m), 0)

    async def test_single_v_pro_can_use_200k_tpm_without_v1_52k_cap(self) -> None:
        clk = _FakeClock(100.0)
        limiter = RateLimiter(
            max_rpm=27,
            max_tpm=275_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            shared_bucket=True,
            clock=clk,
        )
        pro = "vnptai-hackathon-2026/v-pro"
        for _ in range(4):
            self.assertEqual(limiter.wait_needed(pro, 50_000), 0.0)
            await limiter.acquire(pro, 50_000, max_wait_sec=0.0)
        self.assertEqual(limiter.available_headroom(pro), 75_000)

        # Exceeding 275K total TPM blocks.
        self.assertGreater(limiter.wait_needed(pro, 80_000), 0.0)

    async def test_shared_mode_disables_congestion_offload_in_router(self) -> None:
        roster = build_model_roster(
            "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"
        )

        class _CongestedSharedLimiter:
            shared_bucket = True

            def wait_needed(self, model_id: str, est_tokens: int) -> float:
                return 25.0

            def available_headroom(self, model_id: str) -> int:
                return 0

        lim = _CongestedSharedLimiter()
        # Even though wait_needed is 25s and headroom is 0, shared mode MUST NOT switch models for congestion.
        cfg_gui, _ = select_model_for_role("gui_grounding", roster, lim, est_tokens=4000, prompt_tokens=5000)
        self.assertEqual(cfg_gui.short_name, "v-pro")

        cfg_logic, _ = select_model_for_role("logic_synthesis", roster, lim, est_tokens=4000, prompt_tokens=5000)
        self.assertEqual(cfg_logic.short_name, "v-pro")

        cfg_routine, _ = select_model_for_role("cli_routine", roster, lim, est_tokens=4000, prompt_tokens=5000)
        self.assertEqual(cfg_routine.short_name, "v-swift")

        cfg_bulk, _ = select_model_for_role("bulk_ingest", roster, lim, est_tokens=4000, prompt_tokens=5000)
        self.assertEqual(cfg_bulk.short_name, "v-flash")

        # True long-context offload (> BULK_PROMPT_TOKEN_THRESHOLD) still routes cli_routine -> v-flash.
        cfg_long, _ = select_model_for_role("cli_routine", roster, lim, est_tokens=4000, prompt_tokens=40_000)
        self.assertEqual(cfg_long.short_name, "v-flash")

    async def test_shared_mode_429_cooldown_is_global_not_per_tier(self) -> None:
        clk = _FakeClock(100.0)
        limiter = RateLimiter(
            max_rpm=27,
            max_tpm=275_000,
            window_sec=61.0,
            min_interval_sec=0.0,
            shared_bucket=True,
            clock=clk,
        )
        await limiter.acquire("vnptai-hackathon-2026/v-swift", 1000, max_wait_sec=0.0)
        cd = await limiter.on_rate_limit("vnptai-hackathon-2026/v-swift", retry_after=5.0, reserved_tokens=1000)
        self.assertEqual(cd, 5.0)
        self.assertGreaterEqual(limiter.wait_needed("vnptai-hackathon-2026/v-pro", 1000), 4.9)
        self.assertGreaterEqual(limiter.wait_needed("vnptai-hackathon-2026/v-flash", 1000), 4.9)

        # on_success() must reset global streak and decay global adaptive interval.
        prev_interval = limiter._adaptive_interval
        await limiter.on_success("vnptai-hackathon-2026/v-pro")
        self.assertEqual(limiter._global_consecutive_429, 0)
        self.assertLessEqual(limiter._adaptive_interval, prev_interval)

    async def test_shared_cache_key_ignores_tier_tpm_limits(self) -> None:
        clear_rate_limiters()
        l1 = get_rate_limiter(
            "https://x", "k", max_rpm=27, max_tpm=275_000, shared_bucket=True, tier_tpm_limits={"pro": 10_000}
        )
        l2 = get_rate_limiter(
            "https://x", "k", max_rpm=27, max_tpm=275_000, shared_bucket=True, tier_tpm_limits={"pro": 99_000}
        )
        self.assertIs(l1, l2)
        clear_rate_limiters()

    async def test_invalid_zero_negative_env_values_fall_back_to_shared_defaults(self) -> None:
        for bad_val in ("abc", "0", "-5", ""):
            with patch.dict(
                os.environ,
                {"VNPT_RATE_LIMIT_MODE": "shared", "VNPT_MAX_RPM": bad_val, "VNPT_MAX_TPM": bad_val},
                clear=True,
            ):
                rpm, tpm, shared = resolve_rate_limit_config(default_max_rpm=18, default_max_tpm=185_000)
                self.assertTrue(shared)
                self.assertEqual((rpm, tpm), (27, 275_000))

    async def test_graph_429_retries_stay_on_same_model_in_shared_mode(self) -> None:
        import time
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        import httpx
        from openai import RateLimitError

        from harness.graph import build_agent_graph
        from harness.models import build_model_roster
        from harness.trajectory import TrajectoryLogger

        models_called: list[str] = []

        async def _create(**kwargs):
            models_called.append(kwargs["model"])
            if len(models_called) <= 2:
                req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
                resp = httpx.Response(429, request=req, json={"error": {"message": "rate limit"}})
                raise RateLimitError("rate limit", response=resp, body={"error": {"message": "rate limit"}})
            return SimpleNamespace(
                id="chatcmpl-ok",
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="",
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_fin",
                                    type="function",
                                    function=SimpleNamespace(name="finish", arguments='{"summary":"done"}'),
                                )
                            ],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10, total_tokens=110),
            )

        clk = _FakeClock(100.0)
        limiter = RateLimiter(
            max_rpm=27, max_tpm=275_000, window_sec=61.0, min_interval_sec=0.0, shared_bucket=True, clock=clk
        )
        roster = build_model_roster(
            "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"
        )
        fake_client = SimpleNamespace(
            base_url="https://example.invalid/v1",
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        )
        fake_executor = SimpleNamespace(
            execute=AsyncMock(
                return_value=SimpleNamespace(
                    text="finished",
                    image_data_uri=None,
                    image_path=None,
                    is_error=False,
                    is_finish=True,
                    needs_transcribe=False,
                )
            ),
            inspected_files=set(),
        )
        with tempfile.TemporaryDirectory() as td:
            traj = TrajectoryLogger(Path(td), metadata={})
            graph = build_agent_graph(
                client=fake_client,
                executor=fake_executor,
                trajectory=traj,
                full_model_id="vnptai-hackathon-2026/v-pro",
                short_name="v-pro",
                reasoning="low",
                max_tokens=4096,
                tool_choice="auto",
                max_steps=5,
                time_budget_sec=120,
                started_at=time.monotonic(),
                fallback_models=[("vnptai-hackathon-2026/v-swift", "v-swift")],
                model_roster=roster,
                primary_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                escalation_model=("vnptai-hackathon-2026/v-pro", "v-pro"),
                request_timeout_sec=30,
                rate_limiter=limiter,
                backoff_base_sec=0.0,
                soft_prompt_token_limit=22_000,
                system_prompt="sys",
                tool_schemas=[],
            )
            state = {
                "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
                "step": 0,
                "done": False,
                "stop_reason": "",
                "last_prompt_tokens": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "tool_image_fallback": False,
                "reasoning_override": None,
                "active_model_id": "vnptai-hackathon-2026/v-pro",
                "active_short_name": "v-pro",
                "active_tool_choice": "auto",
                "max_tokens_override": 4096,
                "text_only_retries": 0,
                "length_retries": 0,
            }
            # Patch asyncio.sleep to avoid waiting on 429 cooldown inside unit test
            from unittest.mock import patch as _patch

            with _patch("harness.graph.asyncio.sleep", new=AsyncMock()), _patch(
                "harness.ratelimit.asyncio.sleep", new=AsyncMock()
            ):
                # Advance fake clock whenever limiter sleeps so acquire returns immediately
                async def _adv_sleep(sec: float) -> None:
                    clk.now += max(0.0, float(sec))

                with _patch("harness.ratelimit.asyncio.sleep", side_effect=_adv_sleep):
                    final = await graph.ainvoke(state)

        self.assertEqual(final["stop_reason"], "finish_tool")
        # Must NEVER switch from v-pro to v-swift on repeated 429s in shared mode!
        self.assertTrue(all(m == "vnptai-hackathon-2026/v-pro" for m in models_called), models_called)

    async def test_round2_model_order_selects_v_swift_primary(self) -> None:
        roster = build_model_roster(
            env_models_raw="vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro",
            fallback_model_id="vnptai-hackathon-2026/v-flash",
        )
        self.assertEqual(roster.primary, ("vnptai-hackathon-2026/v-swift", "v-swift"))
        self.assertEqual(roster.flash, ("vnptai-hackathon-2026/v-flash", "v-flash"))
        self.assertEqual(roster.pro, ("vnptai-hackathon-2026/v-pro", "v-pro"))


if __name__ == "__main__":
    unittest.main()
