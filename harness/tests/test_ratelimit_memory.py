"""Comprehensive unit tests for per-model 6:5:4 governor, role routing, agent wiring, and policy-pinned memory."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

from harness.agent import VnptAgent
from harness.models import (
    BULK_PROMPT_TOKEN_THRESHOLD,
    ModelConfig,
    ModelRoster,
    build_completion_kwargs,
    build_model_roster,
    default_tool_choice_for_model,
    get_context_limit,
    model_tier,
    select_model_for_role,
    step_down_reasoning,
)
from harness.ratelimit import (
    DEFAULT_TIER_TPM_LIMITS,
    RateLimiter,
    RateLimitWaitExceeded,
    SAFE_MAX_RPM,
    SAFE_MAX_TPM,
    SAFE_MIN_INTERVAL_SEC,
    SAFE_WINDOW_SEC,
    clear_rate_limiters,
    get_rate_limiter,
)
from harness.trajectory import (
    DEFAULT_KEEP_RECENT_GROUPS,
    DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
    POLICY_TOOL_RESULT_KEEP_CHARS,
    ROLLING_TOOL_RESULT_KEEP_CHARS,
    ROLLING_TOOL_RESULT_THRESHOLD,
    TrajectoryLogger,
    compact_messages,
    extract_pinned_policy_context,
    is_protected_policy_message,
)

ROUND1_MODELS = (
    "vnptai-hackathon-2026/v-swift,"
    "vnptai-hackathon-2026/v-flash,"
    "vnptai-hackathon-2026/v-pro"
)
# Round 2 puts v-flash first and may use custom org prefixes.
ROUND2_MODELS = (
    "round2-org/eval-v-flash,"
    "round2-org/eval-v-swift,"
    "round2-org/eval-v-pro"
)


class TestPerModelRateLimiter(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        clear_rate_limiters()

    def test_default_6_5_4_constants(self) -> None:
        from harness.ratelimit import DEFAULT_TIER_RPM_LIMITS

        self.assertEqual(SAFE_MAX_RPM, 18)
        self.assertEqual(SAFE_MAX_TPM, 185_000)
        self.assertEqual(SAFE_WINDOW_SEC, 61.0)
        self.assertEqual(DEFAULT_TIER_TPM_LIMITS["flash"], 72_000)
        self.assertEqual(DEFAULT_TIER_TPM_LIMITS["swift"], 58_000)
        self.assertEqual(DEFAULT_TIER_TPM_LIMITS["pro"], 52_000)
        self.assertEqual(DEFAULT_TIER_TPM_LIMITS["other"], 50_000)
        self.assertEqual(DEFAULT_TIER_RPM_LIMITS["flash"], 10)
        self.assertEqual(DEFAULT_TIER_RPM_LIMITS["swift"], 7)
        self.assertEqual(DEFAULT_TIER_RPM_LIMITS["pro"], 8)

    async def test_per_model_tpm_isolation_and_headroom(self) -> None:
        now = [1000.0]
        limiter = RateLimiter(
            max_rpm=16,
            max_tpm=180_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )

        # Saturate v-swift (58K cap) with 48K tokens.
        w1 = await limiter.acquire("round2-org/eval-v-swift", 48_000)
        self.assertEqual(w1, 0.0)
        self.assertEqual(limiter.available_headroom("round2-org/eval-v-swift"), 10_000)
        # Another 20K on v-swift requires waiting ~60s!
        self.assertGreater(limiter.wait_needed("round2-org/eval-v-swift", 20_000), 59.0)

        # Meanwhile v-flash (72K cap) and v-pro (52K cap) STILL have full immediate headroom!
        self.assertEqual(limiter.available_headroom("round2-org/eval-v-flash"), 72_000)
        self.assertEqual(limiter.available_headroom("round2-org/eval-v-pro"), 52_000)
        self.assertEqual(limiter.wait_needed("round2-org/eval-v-flash", 25_000), 0.0)
        self.assertEqual(limiter.wait_needed("round2-org/eval-v-pro", 25_000), 0.0)

        # Reconcile actual usage downwards at completion time -> preserves request-start timestamp & restores headroom!
        now[0] = 1025.0
        await limiter.record_usage("round2-org/eval-v-swift", 10_000, reserved_tokens=48_000)
        self.assertEqual(limiter.available_headroom("round2-org/eval-v-swift"), 48_000)
        self.assertEqual(limiter.wait_needed("round2-org/eval-v-swift", 20_000), 0.0)
        # Preserve original request-start timestamp (1000.0) so the sliding window stays 61s, not 71s.
        rec = next(iter(limiter._records.values()))
        self.assertEqual(rec[0], 1000.0)

    async def test_per_model_429_cooldown_never_locks_out_other_tiers(self) -> None:
        now = [500.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=190_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        await limiter.acquire("vnptai-hackathon-2026/v-swift", 15_000)
        cd = await limiter.on_rate_limit("vnptai-hackathon-2026/v-swift", retry_after=8.0, reserved_tokens=15_000)
        self.assertEqual(cd, 8.0)

        # v-swift is cooling down for 8s and has 0 headroom...
        self.assertGreaterEqual(limiter.wait_needed("vnptai-hackathon-2026/v-swift", 5_000), 7.9)
        self.assertEqual(limiter.available_headroom("vnptai-hackathon-2026/v-swift"), 0)

        # ...while v-flash and v-pro are completely unaffected!
        self.assertEqual(limiter.wait_needed("vnptai-hackathon-2026/v-flash", 5_000), 0.0)
        self.assertEqual(limiter.wait_needed("vnptai-hackathon-2026/v-pro", 5_000), 0.0)
        self.assertEqual(limiter.available_headroom("vnptai-hackathon-2026/v-flash"), 72_000)
        self.assertEqual(limiter.available_headroom("vnptai-hackathon-2026/v-pro"), 52_000)

        # Rejected 429 reservation was zeroed so global TPM was not polluted.
        self.assertEqual(limiter.available_headroom("vnptai-hackathon-2026/v-flash"), 72_000)

        # Consecutive 429s escalate backoff exponentially for that tier, and on_success resets it.
        cd2 = await limiter.on_rate_limit("vnptai-hackathon-2026/v-swift")
        self.assertGreater(cd2, 2.0)
        await limiter.on_success("vnptai-hackathon-2026/v-swift")
        cd_after_ok = await limiter.on_rate_limit("vnptai-hackathon-2026/v-swift")
        self.assertAlmostEqual(cd_after_ok, 2.0, places=2)

    async def test_acquire_refuses_silent_bypass_and_respects_deadline(self) -> None:
        now = [100.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=190_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        await limiter.acquire("org/v-pro", 40_000)
        # Second 20K request on v-pro exceeds 49K cap -> needs 60s wait.
        # With max_wait_sec=15.0, MUST raise RateLimitWaitExceeded instead of blindly admitting!
        with self.assertRaises(RateLimitWaitExceeded) as ctx_max:
            await limiter.acquire("org/v-pro", 20_000, max_wait_sec=15.0)
        self.assertEqual(ctx_max.exception.reason, "max_wait")
        self.assertGreater(ctx_max.exception.wait_needed_sec, 59.0)

        # With deadline=110.0 (only 10s left), MUST raise with reason="deadline" without sleeping past deadline!
        with self.assertRaises(RateLimitWaitExceeded) as ctx_dl:
            await limiter.acquire("org/v-pro", 20_000, deadline=110.0)
        self.assertEqual(ctx_dl.exception.reason, "deadline")

        # Same with remaining_budget_sec=5.0.
        with self.assertRaises(RateLimitWaitExceeded) as ctx_rem:
            await limiter.acquire("org/v-pro", 20_000, remaining_budget_sec=5.0)
        self.assertEqual(ctx_rem.exception.reason, "deadline")

        # Confirm NO rogue second slot was admitted!
        self.assertEqual(len(limiter._records), 1)

    async def test_pick_available_model_routes_around_congested_tier(self) -> None:
        now = [200.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=190_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        swift = "round2-org/eval-v-swift"
        flash = "round2-org/eval-v-flash"
        pro = "round2-org/eval-v-pro"

        # Healthy state -> returns preferred (swift).
        self.assertEqual(limiter.pick_available_model(swift, [flash, pro], 10_000), swift)

        # Congest swift -> picks flash immediately.
        await limiter.acquire(swift, 58_000)
        self.assertEqual(limiter.pick_available_model(swift, [flash, pro], 10_000), flash)

        # Also congest flash -> picks pro.
        await limiter.acquire(flash, 70_000)
        self.assertEqual(limiter.pick_available_model(swift, [flash, pro], 10_000), pro)

    async def test_single_oversized_request_on_empty_window_does_not_deadlock(self) -> None:
        now = [300.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=190_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        # Single 55K request on v-pro (49K tier cap) when tier window is empty -> admitted cleanly!
        w = await limiter.acquire("org/v-pro", 55_000)
        self.assertEqual(w, 0.0)
        # Next request on v-pro MUST wait until window rolls over.
        self.assertGreater(limiter.wait_needed("org/v-pro", 1_000), 59.0)

    async def test_global_rpm_enforced_across_all_tiers(self) -> None:
        now = [400.0]
        limiter = RateLimiter(
            max_rpm=3,
            max_tpm=190_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        await limiter.acquire("org/v-flash", 1_000)
        await limiter.acquire("org/v-swift", 1_000)
        await limiter.acquire("org/v-pro", 1_000)
        # 4th call on ANY tier must wait for global RPM=3.
        self.assertGreater(limiter.wait_needed("org/v-flash", 1_000), 59.0)
        self.assertEqual(limiter.available_headroom("org/v-flash"), 0)

    async def test_release_by_model_id_frees_tpm(self) -> None:
        now = [500.0]
        limiter = RateLimiter(max_rpm=16, max_tpm=180_000, window_sec=60.0, clock=lambda: now[0])
        await limiter.acquire("org/v-swift", 40_000)
        self.assertEqual(limiter.available_headroom("org/v-swift"), 18_000)
        await limiter.release("org/v-swift", reserved_tokens=40_000)
        self.assertEqual(limiter.available_headroom("org/v-swift"), 58_000)

    def test_get_rate_limiter_key_and_tier_isolation(self) -> None:
        l1 = get_rate_limiter("https://gw.local/v1", "secret-key-1", max_rpm=18, max_tpm=190_000)
        l2 = get_rate_limiter("https://gw.local/v1/", "secret-key-1", max_rpm=18, max_tpm=190_000)
        l3 = get_rate_limiter("https://gw.local/v1", "secret-key-2", max_rpm=18, max_tpm=190_000)
        l4 = get_rate_limiter(
            "https://gw.local/v1",
            "secret-key-1",
            max_rpm=18,
            max_tpm=190_000,
            tier_tpm_limits={"pro": 40_000},
        )
        self.assertIs(l1, l2)
        self.assertIsNot(l1, l3)
        self.assertIsNot(l1, l4)
        self.assertEqual(l4.tier_tpm_limits["pro"], 40_000)

    async def test_fifo_fairness_prevents_slot_starvation(self) -> None:
        import asyncio

        now = [1000.0]
        limiter = RateLimiter(
            max_rpm=18,
            max_tpm=185_000,
            window_sec=60.0,
            min_interval_sec=0.0,
            clock=lambda: now[0],
        )
        # Fill v-pro (52K cap) with 40K so a 20K request must wait 60s.
        await limiter.acquire("org/v-pro", 40_000)
        order: list[str] = []

        async def _first_waiter() -> None:
            await limiter.acquire("org/v-pro", 20_000, max_wait_sec=120.0)
            order.append("first")

        async def _second_waiter() -> None:
            await limiter.acquire("org/v-pro", 20_000, max_wait_sec=120.0)
            order.append("second")

        orig_sleep = asyncio.sleep

        async def _fake_sleep(delay: float) -> None:
            # Advance clock only on real waits; yield on 0.05s FIFO handoffs.
            if delay > 0.1:
                now[0] += delay
            await orig_sleep(0)

        with patch("harness.ratelimit.asyncio.sleep", side_effect=_fake_sleep):
            t1 = asyncio.create_task(_first_waiter())
            await orig_sleep(0)
            # Release slot after t1 queued, and immediately launch t2 to try stealing.
            t2 = asyncio.create_task(_second_waiter())
            await orig_sleep(0)
            await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)

        self.assertEqual(order, ["first", "second"])
        self.assertEqual(limiter._tier_waiters, {})

        # Bounded max_wait_sec still raises immediately without sleeping past cap.
        with self.assertRaises(RateLimitWaitExceeded):
            await limiter.acquire("org/v-pro", 20_000, max_wait_sec=5.0)


class TestDynamicRosterAndRoleRouter(unittest.IsolatedAsyncioTestCase):
    def test_model_tier_and_roster_round2_dynamic(self) -> None:
        self.assertEqual(model_tier("round2-org/eval-v-flash"), "flash")
        self.assertEqual(model_tier("openai/round2-org/eval-v-swift"), "swift")
        self.assertEqual(model_tier("custom-pro"), "pro")
        self.assertEqual(model_tier("some-unknown-model"), "other")

        self.assertEqual(get_context_limit("round2-org/eval-v-flash"), 128_000)
        self.assertEqual(get_context_limit("round2-org/eval-v-pro"), 64_000)
        self.assertEqual(default_tool_choice_for_model("eval-v-flash", None), "required")
        self.assertEqual(step_down_reasoning("eval-v-pro", "medium"), "low")
        pro_kw = build_completion_kwargs("eval-v-pro", reasoning="low")
        self.assertEqual(pro_kw["reasoning_effort"], "low")

        roster = build_model_roster(ROUND2_MODELS)
        self.assertIsInstance(roster, ModelRoster)
        self.assertEqual(roster.flash, ("round2-org/eval-v-flash", "eval-v-flash"))
        self.assertEqual(roster.swift, ("round2-org/eval-v-swift", "eval-v-swift"))
        self.assertEqual(roster.pro, ("round2-org/eval-v-pro", "eval-v-pro"))
        # Even though v-flash is index 0 in ROUND2_MODELS, primary prefers swift!
        self.assertEqual(roster.primary, ("round2-org/eval-v-swift", "eval-v-swift"))
        self.assertEqual(roster.escalation, ("round2-org/eval-v-pro", "eval-v-pro"))
        self.assertEqual(roster.long_context, ("round2-org/eval-v-flash", "eval-v-flash"))
        self.assertEqual(
            roster.non_flash_pairs(),
            [("round2-org/eval-v-swift", "eval-v-swift"), ("round2-org/eval-v-pro", "eval-v-pro")],
        )

    async def test_select_model_for_all_step_roles(self) -> None:
        now = [100.0]
        roster = build_model_roster(ROUND2_MODELS)
        limiter = RateLimiter(max_rpm=18, max_tpm=190_000, window_sec=60.0, clock=lambda: now[0])

        # 1. bulk_ingest -> prefers v-flash (128K ctx) + tool_choice="required"
        cfg, opts = select_model_for_role("bulk_ingest", roster, limiter, est_tokens=8_000)
        self.assertIsInstance(cfg, ModelConfig)
        self.assertEqual(cfg.model_id, "round2-org/eval-v-flash")
        self.assertEqual(cfg.tier, "flash")
        self.assertEqual(cfg.context_limit, 128_000)
        self.assertEqual(opts["tool_choice"], "required")
        self.assertEqual(opts["completion_kwargs"]["tool_choice"], "required")

        # 2. cli_routine (healthy swift) -> prefers v-swift
        cfg, opts = select_model_for_role("cli_routine", roster, limiter, est_tokens=6_000)
        self.assertEqual(cfg.model_id, "round2-org/eval-v-swift")
        self.assertEqual(cfg.tier, "swift")
        self.assertEqual(opts["tool_choice"], "auto")

        # 3. cli_routine when prompt_tokens > 32K -> proactively offloads to v-flash (128K ctx, required)
        cfg, opts = select_model_for_role(
            "cli_routine",
            roster,
            limiter,
            est_tokens=6_000,
            prompt_tokens=BULK_PROMPT_TOKEN_THRESHOLD + 500,
        )
        self.assertEqual(cfg.model_id, "round2-org/eval-v-flash")
        self.assertEqual(opts["tool_choice"], "required")
        self.assertIn("long_context", opts["routing_reason"])

        # 4. cli_routine when v-swift TPM headroom is tight -> proactively offloads to v-flash!
        await limiter.acquire("round2-org/eval-v-swift", 58_000)
        cfg, opts = select_model_for_role("cli_routine", roster, limiter, est_tokens=8_000)
        self.assertEqual(cfg.model_id, "round2-org/eval-v-flash")
        self.assertEqual(opts["tool_choice"], "required")
        self.assertIn("swift_tight", opts["routing_reason"])

        # 5. gui_grounding -> v-pro(low) when healthy, relieves to v-swift when v-pro wait > 10s
        cfg, opts = select_model_for_role("gui_grounding", roster, limiter, est_tokens=8_000)
        self.assertEqual(cfg.model_id, "round2-org/eval-v-pro")
        self.assertEqual(opts["reasoning_effort"], "low")
        self.assertTrue(cfg.allow_deescalate)
        self.assertTrue(cfg.allow_failover_to_swift)

        # 6. logic_synthesis & pre_mutation_check -> v-pro(low) when healthy, relieves to v-swift when v-pro congested
        now[0] = 200.0  # clear swift congestion
        for role in ("logic_synthesis", "pre_mutation_check"):
            cfg, opts = select_model_for_role(role, roster, limiter, est_tokens=8_000)
            self.assertEqual(cfg.model_id, "round2-org/eval-v-pro")
            self.assertEqual(opts["reasoning_effort"], "low")
            self.assertTrue(cfg.prefer_wait_over_degrade)
            self.assertTrue(cfg.allow_failover_to_swift)

        # Congest v-pro (>15s wait) while v-swift is free -> gui_grounding, logic_synthesis, pre_mutation_check relieve to v-swift
        await limiter.acquire("round2-org/eval-v-pro", 45_000)
        for role in ("gui_grounding", "logic_synthesis", "pre_mutation_check"):
            cfg, opts = select_model_for_role(role, roster, limiter, est_tokens=8_000)
            self.assertEqual(cfg.model_id, "round2-org/eval-v-swift")
            self.assertEqual(opts["reasoning"], "off")
            self.assertIn("pro_congested_fallback_swift", opts["routing_reason"])

        # 7. critic -> strictly v-pro(low|medium), NEVER fails over to v-swift even when pro is cooling down!
        await limiter.on_rate_limit("round2-org/eval-v-pro", retry_after=10.0)
        cfg, opts = select_model_for_role("critic", roster, limiter, critic_reasoning="medium")
        self.assertEqual(cfg.model_id, "round2-org/eval-v-pro")
        self.assertEqual(opts["reasoning_effort"], "medium")
        self.assertFalse(cfg.allow_failover_to_swift)
        self.assertGreaterEqual(opts["max_tokens"], 8192)

        # 8. critic without pro in roster -> raises ValueError (never silently degrades to v-swift)
        roster_no_pro = build_model_roster("round2-org/eval-v-swift,round2-org/eval-v-flash")
        with self.assertRaises(ValueError):
            select_model_for_role("critic", roster_no_pro, limiter)


class TestPolicyPinningAndMemory(unittest.TestCase):
    def test_restored_compaction_constants(self) -> None:
        self.assertEqual(ROLLING_TOOL_RESULT_THRESHOLD, 4_000)
        self.assertEqual(ROLLING_TOOL_RESULT_KEEP_CHARS, 2_000)
        self.assertEqual(POLICY_TOOL_RESULT_KEEP_CHARS, 8_000)
        self.assertEqual(DEFAULT_KEEP_RECENT_GROUPS, 4)
        self.assertEqual(DEFAULT_SOFT_PROMPT_TOKEN_LIMIT, 18_000)

    def test_policy_reads_protected_during_tier1_and_tier2(self) -> None:
        msgs: list[dict] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        # Group 0: /app/files/quy_che_chiet_khau.pdf (6,500 chars -> > 4,000 normal threshold, <= 8,000 policy threshold!)
        policy_body = "Dieu 1: Quy che chiet khau. " + ("P" * 6_400) + " DIEU_CUOI_QUAN_TRONG"
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tc_policy",
                        "type": "function",
                        "function": {
                            "name": "inspect_pdf",
                            "arguments": '{"path": "/app/files/quy_che_chiet_khau.pdf"}',
                        },
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": "tc_policy",
                "content": f"inspect_pdf(/app/files/quy_che_chiet_khau.pdf):\n{policy_body}",
            }
        )
        # Group 1: ordinary noisy HTML dump (6,500 chars -> SHOULD be compacted to ~2,000 chars!)
        html_body = "<html>" + ("X" * 6_480) + "</html>"
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tc_html",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": '{"command": "curl http://erp.local/list"}'},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": "tc_html", "content": html_body})

        # Groups 2..6 (5 more groups so groups 0 and 1 are both > keep_recent_groups=4 turns old)
        for i in range(2, 7):
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": f"tc_{i}", "type": "function", "function": {"name": "run_shell", "arguments": '{"command": "echo step"}'}}
                    ],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "content": f"step_{i}_output"})

        # Tier 1 check (below 28K soft limit)
        compacted, did_compact = compact_messages(msgs, context_limit=64_000, last_prompt_tokens=10_000)
        self.assertTrue(did_compact)
        policy_msg = next(m for m in compacted if m.get("tool_call_id") == "tc_policy")
        html_msg = next(m for m in compacted if m.get("tool_call_id") == "tc_html")
        # Protected policy stays 100% intact (all 6,500 chars preserved!).
        self.assertIn("DIEU_CUOI_QUAN_TRONG", policy_msg["content"])
        self.assertNotIn("[compacted", policy_msg["content"])
        # Ordinary HTML dump was compacted down to ~2,000 chars.
        self.assertIn("[compacted", html_msg["content"])
        self.assertLess(len(html_msg["content"]), 2_200)

        # Tier 2 check: drops ordinary group 1 BEFORE dropping protected policy group 0!
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "tc_phu_luc", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "/app/phu_luc_02.txt"}'}}
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": "tc_phu_luc",
                "content": "File: /app/phu_luc_02.txt\nPHU_LUC_CLAUSE_KEEP_ME " + ("Q" * 1_500),
            }
        )
        self.assertTrue(is_protected_policy_message(msgs[-1], msgs[-2]["tool_calls"][0]))

        compacted2, did_t2 = compact_messages(msgs, context_limit=64_000, last_prompt_tokens=30_000, force=True)
        self.assertTrue(did_t2)
        dumped2 = json.dumps(compacted2)
        self.assertIn("quy_che_chiet_khau.pdf", dumped2)
        self.assertIn("PHU_LUC_CLAUSE_KEEP_ME", dumped2)
        self.assertNotIn("tc_html", dumped2)

    def test_extract_pinned_policy_context_dedup_strip_and_cap(self) -> None:
        msgs: list[dict] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "/app/files/the_le.txt"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "File: /app/files/the_le.txt\nShort draft"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "/app/files/the_le.txt"}'}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "content": "File: /app/files/the_le.txt\nFull policy with cutoff 2026-04-20 and data:image/png;base64,ABCDEF1234",
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c3", "type": "function", "function": {"name": "run_shell", "arguments": '{"command": "cat /tmp/pre_state.json"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c3", "content": '{"orders": 12}'},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c4", "type": "function", "function": {"name": "run_shell", "arguments": '{"command": "ls /tmp"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c4", "content": "random_noise_output"},
        ]

        ctx = extract_pinned_policy_context(msgs, max_chars=16_000)
        self.assertIn("/app/files/the_le.txt", ctx)
        self.assertIn("cutoff 2026-04-20", ctx)
        self.assertNotIn("Short draft", ctx)  # deduplicated to longest version
        self.assertNotIn("base64,ABCDEF1234", ctx)
        self.assertIn('{"orders": 12}', ctx)
        self.assertNotIn("random_noise_output", ctx)

        # Strict max_chars enforcement
        tiny = extract_pinned_policy_context(msgs, max_chars=200)
        self.assertLessEqual(len(tiny), 200)

    def test_trajectory_logger_remains_lean_and_secret_free(self) -> None:
        secret = "sk-vnpt-r2-secret-xyz"
        with tempfile.TemporaryDirectory() as tmp:
            logger = TrajectoryLogger(Path(tmp), {"model": "round2/v-swift"}, secrets=[secret])
            logger.record_llm_step(
                step=0,
                model="round2/v-swift",
                response_id="resp-1",
                finish_reason="tool_calls",
                usage={"prompt_tokens": 500, "completion_tokens": 50, "total_tokens": 550},
                content=f"Authorization: {secret}",
                reasoning_content=None,
                tool_calls=[],
            )
            logger.record_tool_results(
                [
                    {
                        "tool_call_id": "c1",
                        "name": "view_image",
                        "output": "data:image/png;base64," + ("A" * 50_000),
                        "has_image": True,
                        "is_error": False,
                    }
                ]
            )
            raw = (Path(tmp) / "trajectory.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, raw)
            self.assertNotIn("AAAA", raw)
            self.assertLess(len(raw), 5_000)


class TestVnptAgentWiring(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        clear_rate_limiters()

    def test_vnpt_agent_updated_defaults_and_contract(self) -> None:
        self.assertIsNotNone(VnptAgent.MODEL_CONNECTION)
        self.assertTrue(VnptAgent.capabilities.base_url)
        with tempfile.TemporaryDirectory() as tmp:
            agent = VnptAgent(logs_dir=Path(tmp))
            self.assertEqual(agent._time_budget_sec, 560)
            self.assertEqual(agent._soft_prompt_token_limit, 18_000)
            self.assertEqual(agent._max_rpm, SAFE_MAX_RPM)
            self.assertEqual(agent._max_tpm, SAFE_MAX_TPM)

    async def test_vnpt_agent_wires_flash_model_and_roster_into_graph(self) -> None:
        captured: dict = {}

        class _StubLoop:
            async def ainvoke(self, state):
                return {**state, "step": 1, "done": True, "stop_reason": "finish_tool"}

        def fake_build_graph(
            *,
            client,
            executor,
            trajectory,
            full_model_id,
            short_name,
            primary_model=None,
            flash_model=None,
            model_roster=None,
            escalation_model=None,
            long_context_model=None,
            rate_limiter=None,
            **kwargs,
        ):
            captured.update(
                {
                    "full_model_id": full_model_id,
                    "short_name": short_name,
                    "primary_model": primary_model,
                    "flash_model": flash_model,
                    "model_roster": model_roster,
                    "escalation_model": escalation_model,
                    "long_context_model": long_context_model,
                    "rate_limiter": rate_limiter,
                    "kwargs": kwargs,
                }
            )
            return _StubLoop()

        fake_env = MagicMock()
        fake_env.exec = AsyncMock(
            return_value=SimpleNamespace(
                return_code=0,
                stdout=json.dumps(
                    {
                        "gui_mode": "none",
                        "has_session_cookie": False,
                        "has_gui_token": False,
                        "entries": [],
                        "available_tools": ["python3"],
                    }
                ),
                stderr="",
            )
        )
        fake_client = MagicMock()
        fake_client.close = AsyncMock()
        ctx = SimpleNamespace(n_input_tokens=0, n_output_tokens=0, metadata={})
        fake_conn = SimpleNamespace(
            resolved_base_url="https://api.genai.vnpt.vn/llm/v1",
            api_key="sk-test-r2",
            model_id="openai/round2-org/eval-v-flash",
        )

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            agent = VnptAgent(logs_dir=logs_dir)
            with (
                patch.dict(os.environ, {"VNPTAI_MODELS": ROUND2_MODELS}, clear=False),
                patch.object(VnptAgent, "model_connection", new_callable=PropertyMock, return_value=fake_conn),
                patch("harness.agent.AsyncOpenAI", return_value=fake_client),
                patch("harness.agent.build_agent_graph", side_effect=fake_build_graph),
            ):
                await agent.run("Solve task.", fake_env, ctx)  # type: ignore[arg-type]

            self.assertEqual(captured["full_model_id"], "round2-org/eval-v-swift")
            self.assertEqual(captured["primary_model"], ("round2-org/eval-v-swift", "eval-v-swift"))
            self.assertEqual(captured["flash_model"], ("round2-org/eval-v-flash", "eval-v-flash"))
            self.assertEqual(captured["escalation_model"], ("round2-org/eval-v-pro", "eval-v-pro"))
            self.assertEqual(captured["long_context_model"], ("round2-org/eval-v-flash", "eval-v-flash"))
            self.assertIsInstance(captured["model_roster"], ModelRoster)
            self.assertIsInstance(captured["rate_limiter"], RateLimiter)

            traj = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(traj["metadata"]["flash_model"], "round2-org/eval-v-flash")
            self.assertEqual(traj["metadata"]["time_budget_sec"], 560)
            self.assertEqual(traj["metadata"]["tier_tpm_limits"]["pro"], 52_000)


if __name__ == "__main__":
    unittest.main()
