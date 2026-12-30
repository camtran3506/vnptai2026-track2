"""Pure-Python per-model 6:5:4 sliding-window RPM/TPM rate governor for VNPT AI gateway."""
from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import os
import time
from typing import Callable, overload

from .models import ModelTier, model_tier

DEFAULT_MAX_RPM = 20
DEFAULT_MAX_TPM = 200_000
DEFAULT_WINDOW_SEC = 60.0

# Round 2 shared-bucket defaults (30 RPM / 300K TPM per task, kept under ceiling for safety).
SHARED_DEFAULT_MAX_RPM = 27
SHARED_DEFAULT_MAX_TPM = 275_000


def is_shared_rate_limit_mode() -> bool:
    """Return True only when VNPT_RATE_LIMIT_MODE=shared is explicitly enabled."""
    return os.environ.get("VNPT_RATE_LIMIT_MODE", "").strip().lower() == "shared"


def _parse_positive_env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def resolve_rate_limit_config(
    *,
    explicit_max_rpm: int | None = None,
    explicit_max_tpm: int | None = None,
    default_max_rpm: int = DEFAULT_MAX_RPM,
    default_max_tpm: int = DEFAULT_MAX_TPM,
) -> tuple[int, int, bool]:
    """Resolve (max_rpm, max_tpm, shared_bucket) with precedence: --ak > env > default.

    When VNPT_RATE_LIMIT_MODE is NOT 'shared', VNPT_MAX_RPM and VNPT_MAX_TPM are ignored
    so Round 1 defaults remain completely unchanged.
    """
    shared = is_shared_rate_limit_mode()
    if shared:
        env_rpm = _parse_positive_env_int("VNPT_MAX_RPM")
        env_tpm = _parse_positive_env_int("VNPT_MAX_TPM")
        max_rpm = (
            max(0, int(explicit_max_rpm))
            if explicit_max_rpm is not None
            else (env_rpm if env_rpm is not None else SHARED_DEFAULT_MAX_RPM)
        )
        max_tpm = (
            max(0, int(explicit_max_tpm))
            if explicit_max_tpm is not None
            else (env_tpm if env_tpm is not None else SHARED_DEFAULT_MAX_TPM)
        )
        return max_rpm, max_tpm, True

    max_rpm = max(0, int(explicit_max_rpm)) if explicit_max_rpm is not None else max(0, int(default_max_rpm))
    max_tpm = max(0, int(explicit_max_tpm)) if explicit_max_tpm is not None else max(0, int(default_max_tpm))
    return max_rpm, max_tpm, False

# Safe global & per-tier ceilings matching BTC's 20 RPM + 200K TPM split 6:5:4
# with empirical headroom so single GUI tasks on v-pro never starve at 4 steps/min.
SAFE_MAX_RPM = 18
SAFE_MAX_TPM = 185_000
SAFE_WINDOW_SEC = 61.0
SAFE_MIN_INTERVAL_SEC = 0.4

DEFAULT_TIER_TPM_LIMITS: dict[ModelTier, int] = {
    "flash": 72_000,
    "swift": 58_000,
    "pro": 52_000,
    "other": 50_000,
}

DEFAULT_TIER_RPM_LIMITS: dict[ModelTier, int] = {
    "flash": 10,
    "swift": 7,
    "pro": 8,
    "other": 7,
}

DEFAULT_TIER_MIN_INTERVAL_SEC: dict[ModelTier, float] = {
    "flash": 0.4,
    "swift": 1.0,
    "pro": 1.0,
    "other": 1.0,
}

_TIER_ENV_OVERRIDES: dict[ModelTier, str] = {
    "flash": "VNPT_FLASH_TPM_LIMIT",
    "swift": "VNPT_SWIFT_TPM_LIMIT",
    "pro": "VNPT_PRO_TPM_LIMIT",
    "other": "VNPT_OTHER_TPM_LIMIT",
}

_TIER_RPM_ENV_OVERRIDES: dict[ModelTier, str] = {
    "flash": "VNPT_FLASH_RPM_LIMIT",
    "swift": "VNPT_SWIFT_RPM_LIMIT",
    "pro": "VNPT_PRO_RPM_LIMIT",
    "other": "VNPT_OTHER_RPM_LIMIT",
}


class RateLimitWaitExceeded(TimeoutError):
    """Raised when acquire() cannot satisfy a request within max_wait_sec or deadline."""

    def __init__(
        self,
        model_id: str,
        wait_needed_sec: float,
        max_wait_sec: float,
        reason: str = "max_wait",
    ) -> None:
        self.model_id = model_id
        self.wait_needed_sec = float(wait_needed_sec)
        self.max_wait_sec = float(max_wait_sec)
        self.reason = reason
        super().__init__(
            f"RateLimiter wait {wait_needed_sec:.2f}s for {model_id!r} exceeds "
            f"{reason} cap {max_wait_sec:.2f}s"
        )


def _resolve_tier_tpm_limits(
    overrides: dict[str, int] | None = None,
) -> dict[ModelTier, int]:
    limits: dict[ModelTier, int] = dict(DEFAULT_TIER_TPM_LIMITS)
    for tier, env_key in _TIER_ENV_OVERRIDES.items():
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                val = int(raw)
                if val > 0:
                    limits[tier] = val
            except ValueError:
                pass
    if overrides:
        for k, v in overrides.items():
            tier_key = k if k in limits else model_tier(k)
            limits[tier_key] = max(0, int(v))
    return limits


def _resolve_tier_rpm_limits(
    overrides: dict[str, int] | None = None,
) -> dict[ModelTier, int]:
    limits: dict[ModelTier, int] = dict(DEFAULT_TIER_RPM_LIMITS)
    for tier, env_key in _TIER_RPM_ENV_OVERRIDES.items():
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                val = int(raw)
                if val > 0:
                    limits[tier] = val
            except ValueError:
                pass
    if overrides:
        for k, v in overrides.items():
            tier_key = k if k in limits else model_tier(k)
            limits[tier_key] = max(0, int(v))
    return limits


class RateLimiter:
    """Async global + per-model sliding-window RPM/TPM governor.

    Tracks:
    - Global rolling 60s RPM and TPM limits across all models sharing an API key.
    - Per-model-tier rolling 60s TPM limits matching BTC's 6:5:4 split
      (flash: 75K, swift: 62K, pro: 49K, other: 55K), matched dynamically by model suffix.
    - Strictly isolated per-model cooldowns & AIMD spacing so a 429 on v-swift
      never locks out v-pro or v-flash.
    - Non-blocking inspection (`wait_needed`, `available_headroom`, `pick_available_model`)
      and deadline-safe `acquire()` without silent limit bypasses.
    """

    def __init__(
        self,
        max_rpm: int = DEFAULT_MAX_RPM,
        max_tpm: int = DEFAULT_MAX_TPM,
        window_sec: float = DEFAULT_WINDOW_SEC,
        min_interval_sec: float = 0.0,
        *,
        tier_tpm_limits: dict[str, int] | None = None,
        tier_rpm_limits: dict[str, int] | None = None,
        shared_bucket: bool = False,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_rpm = max(0, int(max_rpm))
        self.max_tpm = max(0, int(max_tpm))
        self.window_sec = max(0.05, float(window_sec))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.shared_bucket = bool(shared_bucket)
        self.tier_tpm_limits: dict[ModelTier, int] = _resolve_tier_tpm_limits(tier_tpm_limits)
        self.tier_rpm_limits: dict[ModelTier, int] = _resolve_tier_rpm_limits(tier_rpm_limits)

        self._clock = clock or time.monotonic
        self._locks: dict[int, asyncio.Lock] = {}
        self._next_slot_id = 1
        self._next_waiter_id = 1
        self._tier_waiters: dict[tuple[int, str], deque[int]] = {}
        # slot_id -> [request_start_timestamp, reserved_or_actual_tokens, tier_or_empty, reconciled_bool]
        self._records: dict[int, list[object]] = {}

        # Global pacing/cooldown state (used by shared_bucket mode and legacy untyped calls)
        self._adaptive_interval: float = self.min_interval_sec
        self._next_allowed_at: float = 0.0
        self._cooldown_until: float = 0.0
        self._global_consecutive_429: int = 0

        # Per-tier isolated cooldown & AIMD pacing state
        self._tier_cooldown_until: dict[ModelTier, float] = {}
        self._tier_next_allowed_at: dict[ModelTier, float] = {}
        self._tier_adaptive_interval: dict[ModelTier, float] = {}
        self._tier_consecutive_429: dict[ModelTier, int] = {}

    def _get_lock(self) -> asyncio.Lock:
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = 0
        lock = self._locks.get(loop_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[loop_id] = lock
        return lock

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        expired = [sid for sid, rec in self._records.items() if float(rec[0]) <= cutoff]
        for sid in expired:
            del self._records[sid]

    def _tier_limit_for(self, tier: ModelTier) -> int:
        tier_cap = self.tier_tpm_limits.get(tier, DEFAULT_TIER_TPM_LIMITS["other"])
        if self.max_tpm > 0 and tier_cap > 0:
            return min(tier_cap, self.max_tpm)
        return tier_cap

    def _tier_rpm_limit_for(self, tier: ModelTier) -> int:
        tier_rpm = self.tier_rpm_limits.get(tier, DEFAULT_TIER_RPM_LIMITS["other"])
        if self.max_rpm > 0 and tier_rpm > 0:
            return min(tier_rpm, self.max_rpm)
        return tier_rpm

    def _base_interval_for(self, tier: ModelTier) -> float:
        if self.min_interval_sec <= 0.0:
            return 0.0
        return max(self.min_interval_sec, DEFAULT_TIER_MIN_INTERVAL_SEC.get(tier, self.min_interval_sec))

    def _required_wait(
        self,
        now: float,
        est_tokens: int,
        tier: ModelTier | None = None,
    ) -> float:
        wait = 0.0
        if self._cooldown_until > now:
            wait = max(wait, self._cooldown_until - now)
        if tier is None or self.shared_bucket:
            if self._next_allowed_at > now:
                wait = max(wait, self._next_allowed_at - now)
        else:
            t_cd = self._tier_cooldown_until.get(tier, 0.0)
            if t_cd > now:
                wait = max(wait, t_cd - now)
            t_next = self._tier_next_allowed_at.get(tier, 0.0)
            if t_next > now:
                wait = max(wait, t_next - now)

        if not self._records:
            return wait

        ordered = sorted(self._records.values(), key=lambda r: float(r[0]))

        # 1. Global RPM limit
        if self.max_rpm > 0 and len(ordered) >= self.max_rpm:
            overflow = len(ordered) - self.max_rpm + 1
            release_at = float(ordered[overflow - 1][0]) + self.window_sec
            wait = max(wait, release_at - now)

        # 2. Global TPM limit (allow a single oversized request when window is empty)
        if self.max_tpm > 0 and ordered:
            total = sum(int(r[1]) for r in ordered)
            if total + est_tokens > self.max_tpm:
                freed = 0
                release_at = float(ordered[-1][0]) + self.window_sec
                for rec in ordered:
                    freed += int(rec[1])
                    release_at = float(rec[0]) + self.window_sec
                    if total - freed + est_tokens <= self.max_tpm:
                        break
                wait = max(wait, release_at - now)

        # 3. Per-tier RPM and TPM limits (skipped when shared_bucket=True for Round 2).
        if tier is not None and not self.shared_bucket:
            tier_ordered = [r for r in ordered if r[2] == tier]
            tier_rpm = self._tier_rpm_limit_for(tier)
            if tier_rpm > 0 and len(tier_ordered) >= tier_rpm:
                overflow = len(tier_ordered) - tier_rpm + 1
                release_at = float(tier_ordered[overflow - 1][0]) + self.window_sec
                wait = max(wait, release_at - now)

            tier_limit = self._tier_limit_for(tier)
            if tier_limit > 0 and tier_ordered:
                tier_total = sum(int(r[1]) for r in tier_ordered)
                if tier_total + est_tokens > tier_limit:
                    freed = 0
                    release_at = float(tier_ordered[-1][0]) + self.window_sec
                    for rec in tier_ordered:
                        freed += int(rec[1])
                        release_at = float(rec[0]) + self.window_sec
                        if tier_total - freed + est_tokens <= tier_limit:
                            break
                    wait = max(wait, release_at - now)

        return max(0.0, wait)

    def wait_needed(self, model_id: str, est_tokens: int) -> float:
        """Non-blocking estimate of seconds to wait before sending (model_id, est_tokens)."""
        now = self._clock()
        self._prune(now)
        tier = model_tier(model_id)
        return self._required_wait(now, max(1, int(est_tokens)), tier=tier)

    def available_headroom(self, model_id: str) -> int:
        """Return remaining token headroom in the current window for model_id (0 if saturated/cooling down)."""
        now = self._clock()
        self._prune(now)
        tier = model_tier(model_id)

        if self._cooldown_until > now or (
            not self.shared_bucket and self._tier_cooldown_until.get(tier, 0.0) > now
        ):
            return 0
        if self.max_rpm > 0 and len(self._records) >= self.max_rpm:
            return 0
        if not self.shared_bucket:
            tier_rpm = self._tier_rpm_limit_for(tier)
            if tier_rpm > 0:
                tier_count = sum(1 for r in self._records.values() if r[2] == tier)
                if tier_count >= tier_rpm:
                    return 0

        caps: list[int] = []
        if self.max_tpm > 0:
            global_used = sum(int(r[1]) for r in self._records.values())
            caps.append(max(0, self.max_tpm - global_used))

        if not self.shared_bucket:
            tier_limit = self._tier_limit_for(tier)
            if tier_limit > 0:
                tier_used = sum(int(r[1]) for r in self._records.values() if r[2] == tier)
                caps.append(max(0, tier_limit - tier_used))

        return min(caps) if caps else 0

    def pick_available_model(
        self,
        preferred: str,
        candidates: list[str],
        est_tokens: int,
        *,
        max_acceptable_wait: float = 2.0,
    ) -> str:
        """Select the best available model ID based on per-tier wait & headroom.

        Returns `preferred` if its required wait <= `max_acceptable_wait`.
        Otherwise returns the first candidate in `candidates` with wait <= `max_acceptable_wait`,
        or the model with the lowest required wait across `[preferred, *candidates]`.
        """
        ordered_pool: list[str] = []
        seen: set[str] = set()
        for mid in [preferred, *candidates]:
            if mid and mid not in seen:
                seen.add(mid)
                ordered_pool.append(mid)
        if not ordered_pool:
            return preferred

        waits: list[tuple[str, float]] = []
        for mid in ordered_pool:
            w = self.wait_needed(mid, est_tokens)
            if w <= max_acceptable_wait:
                return mid
            waits.append((mid, w))

        return min(waits, key=lambda pair: pair[1])[0]

    @overload
    async def acquire(
        self,
        model_id: str,
        est_tokens: int,
        *,
        max_wait_sec: float | None = None,
        deadline: float | None = None,
        remaining_budget_sec: float | None = None,
        allow_overrun: bool = False,
    ) -> float: ...

    @overload
    async def acquire(
        self,
        est_tokens: int,
        max_wait_sec: float | None = None,
    ) -> tuple[int, float]: ...

    async def acquire(
        self,
        model_or_tokens: str | int,
        est_tokens_or_max_wait: int | float | None = None,
        *,
        max_wait_sec: float | None = None,
        deadline: float | None = None,
        remaining_budget_sec: float | None = None,
        allow_overrun: bool = False,
    ) -> float | tuple[int, float]:
        """Reserve a request slot under global RPM/TPM and per-model 6:5:4 TPM limits.

        Model-aware API (recommended):
            waited_s = await limiter.acquire(
                model_id,
                est_tokens,
                max_wait_sec=...,
                deadline=...,
                remaining_budget_sec=...,
            )
        Does NOT silently admit over-limit requests when `max_wait_sec` or `deadline`
        is exceeded; raises `RateLimitWaitExceeded` unless `allow_overrun=True`.

        Legacy API (backward-compatible with pre-5.0 callers):
            slot_id, waited_s = await limiter.acquire(est_tokens, max_wait_sec=...)
        """
        if isinstance(model_or_tokens, str):
            model_id = model_or_tokens
            tokens = max(1, int(est_tokens_or_max_wait or 1))
            return await self._acquire_for_model(
                model_id=model_id,
                tokens=tokens,
                max_wait_sec=max_wait_sec,
                deadline=deadline,
                remaining_budget_sec=remaining_budget_sec,
                allow_overrun=allow_overrun,
            )

        # Legacy positional signature: acquire(est_tokens: int, max_wait_sec: float | None = None)
        tokens = max(1, int(model_or_tokens))
        legacy_max_wait = (
            max_wait_sec
            if max_wait_sec is not None
            else (float(est_tokens_or_max_wait) if est_tokens_or_max_wait is not None else None)
        )
        return await self._acquire_legacy(tokens=tokens, max_wait_sec=legacy_max_wait)

    async def _acquire_for_model(
        self,
        *,
        model_id: str,
        tokens: int,
        max_wait_sec: float | None,
        deadline: float | None,
        remaining_budget_sec: float | None,
        allow_overrun: bool,
    ) -> float:
        tier = model_tier(model_id)
        slept = 0.0
        start_now = self._clock()
        eff_deadline = deadline
        if remaining_budget_sec is not None:
            budget_deadline = start_now + max(0.0, float(remaining_budget_sec))
            eff_deadline = min(eff_deadline, budget_deadline) if eff_deadline is not None else budget_deadline

        lock = self._get_lock()
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = 0
        q_key: tuple[int, str] = (loop_id, "shared" if self.shared_bucket else tier)
        waiter_id: int | None = None
        try:
            while True:
                async with lock:
                    now = self._clock()
                    self._prune(now)
                    wait = self._required_wait(now, tokens, tier=tier)

                    cap_sec: float | None = None
                    cap_reason = "max_wait"
                    if max_wait_sec is not None:
                        cap_sec = max(0.0, float(max_wait_sec) - slept)
                        cap_reason = "max_wait"
                    if eff_deadline is not None:
                        dl_rem = max(0.0, eff_deadline - now)
                        if cap_sec is None or dl_rem < cap_sec:
                            cap_sec = dl_rem
                            cap_reason = "deadline"

                    q = self._tier_waiters.get(q_key)
                    if wait <= 0.0 and (not q or (waiter_id is not None and q[0] == waiter_id)):
                        if q and waiter_id is not None and q[0] == waiter_id:
                            q.popleft()
                            waiter_id = None
                            if not q:
                                self._tier_waiters.pop(q_key, None)
                        slot_id = self._next_slot_id
                        self._next_slot_id += 1
                        self._records[slot_id] = [now, tokens, tier, False]
                        if self.shared_bucket:
                            self._next_allowed_at = max(
                                self._next_allowed_at,
                                now + self._adaptive_interval,
                            )
                        else:
                            interval = self._tier_adaptive_interval.get(tier, self._base_interval_for(tier))
                            self._tier_next_allowed_at[tier] = max(
                                self._tier_next_allowed_at.get(tier, 0.0),
                                now + interval,
                            )
                        return slept

                    if wait <= 0.0 and q:
                        # Another waiter is ahead in the FIFO queue; yield briefly instead of stealing.
                        wait = 0.05

                    if cap_sec is not None and wait > cap_sec:
                        if not allow_overrun:
                            raise RateLimitWaitExceeded(
                                model_id=model_id,
                                wait_needed_sec=wait,
                                max_wait_sec=cap_sec,
                                reason=cap_reason,
                            )
                        if cap_sec <= 0.0:
                            if waiter_id is not None and q is not None:
                                try:
                                    q.remove(waiter_id)
                                except ValueError:
                                    pass
                                waiter_id = None
                                if not q:
                                    self._tier_waiters.pop(q_key, None)
                            slot_id = self._next_slot_id
                            self._next_slot_id += 1
                            self._records[slot_id] = [now, tokens, tier, False]
                            return slept
                        sleep_for = cap_sec
                    else:
                        sleep_for = wait

                    if waiter_id is None:
                        waiter_id = self._next_waiter_id
                        self._next_waiter_id += 1
                        self._tier_waiters.setdefault(q_key, deque()).append(waiter_id)

                await asyncio.sleep(sleep_for)
                slept += sleep_for
        finally:
            if waiter_id is not None:
                q = self._tier_waiters.get(q_key)
                if q is not None:
                    try:
                        q.remove(waiter_id)
                    except ValueError:
                        pass
                    if not q:
                        self._tier_waiters.pop(q_key, None)

    async def _acquire_legacy(
        self,
        *,
        tokens: int,
        max_wait_sec: float | None,
    ) -> tuple[int, float]:
        slept = 0.0
        lock = self._get_lock()
        while True:
            async with lock:
                now = self._clock()
                self._prune(now)
                wait = self._required_wait(now, tokens, tier=None)
                if wait <= 0.0:
                    slot_id = self._next_slot_id
                    self._next_slot_id += 1
                    self._records[slot_id] = [now, tokens, "", False]
                    self._next_allowed_at = max(self._next_allowed_at, now + self._adaptive_interval)
                    return slot_id, slept

                if max_wait_sec is not None:
                    remaining_wait = max_wait_sec - slept
                    if remaining_wait <= 0.0:
                        slot_id = self._next_slot_id
                        self._next_slot_id += 1
                        self._records[slot_id] = [now, tokens, "", False]
                        self._next_allowed_at = max(self._next_allowed_at, now + self._adaptive_interval)
                        return slot_id, slept
                    sleep_for = min(wait, remaining_wait)
                else:
                    sleep_for = wait

            await asyncio.sleep(sleep_for)
            slept += sleep_for

    @overload
    async def record_usage(
        self,
        model_id: str,
        actual_tokens: int,
        *,
        reserved_tokens: int = 0,
    ) -> None: ...

    @overload
    async def record_usage(
        self,
        slot_id: int,
        actual_tokens: int,
    ) -> None: ...

    async def record_usage(
        self,
        model_or_slot: str | int,
        actual_tokens: int,
        *,
        reserved_tokens: int = 0,
    ) -> None:
        """Reconcile a reservation's estimated tokens with actual gateway usage."""
        actual = max(0, int(actual_tokens))
        lock = self._get_lock()
        if isinstance(model_or_slot, int):
            if model_or_slot <= 0:
                return
            async with lock:
                rec = self._records.get(model_or_slot)
                if rec is not None:
                    rec[1] = actual
                    rec[3] = True
            return

        tier = model_tier(model_or_slot)
        async with lock:
            now = self._clock()
            self._prune(now)
            target_sid = self._find_unreconciled_slot(tier, reserved_tokens=reserved_tokens)
            if target_sid is not None:
                rec = self._records[target_sid]
                # Preserve original request-start timestamp so the sliding window stays 61s
                # instead of inflating to 71s and starving concurrent v-pro calls.
                rec[1] = actual
                rec[3] = True
            else:
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                self._records[slot_id] = [now, actual, tier, True]

    def _find_unreconciled_slot(
        self,
        tier: ModelTier,
        *,
        reserved_tokens: int = 0,
    ) -> int | None:
        candidates = [
            (sid, rec)
            for sid, rec in self._records.items()
            if rec[2] == tier and not bool(rec[3])
        ]
        if not candidates:
            return None
        if reserved_tokens > 0:
            exact = [sid for sid, rec in candidates if int(rec[1]) == int(reserved_tokens)]
            if exact:
                return max(exact)
        return max(sid for sid, _ in candidates)

    async def release(
        self,
        slot_or_model: int | str,
        *,
        reserved_tokens: int = 0,
    ) -> None:
        """Remove a reservation when a request fails before consuming gateway tokens."""
        lock = self._get_lock()
        if isinstance(slot_or_model, int):
            if slot_or_model <= 0:
                return
            async with lock:
                self._records.pop(slot_or_model, None)
            return

        tier = model_tier(slot_or_model)
        async with lock:
            sid = self._find_unreconciled_slot(tier, reserved_tokens=reserved_tokens)
            if sid is not None:
                self._records.pop(sid, None)

    @overload
    async def on_rate_limit(
        self,
        model_id: str,
        retry_after: float | None = None,
        *,
        reserved_tokens: int = 0,
    ) -> float: ...

    @overload
    async def on_rate_limit(
        self,
        cooldown_sec: float,
        *,
        slot_id: int | None = None,
    ) -> None: ...

    async def on_rate_limit(
        self,
        model_or_cooldown: str | float,
        retry_after: float | None = None,
        *,
        slot_id: int | None = None,
        reserved_tokens: int = 0,
    ) -> float | None:
        """Apply backoff cooldown & AIMD spacing after HTTP 429.

        Model-aware API (`model_id: str`):
            Applies strictly per-tier cooldown and AIMD spacing (NEVER locks out
            other model tiers), removes/zeroes the rejected request's token reservation,
            and returns the applied cooldown in seconds.

        Legacy API (`cooldown_sec: float`):
            Applies capped global cooldown and zeroes `slot_id` if present.
        """
        lock = self._get_lock()
        if isinstance(model_or_cooldown, str):
            tier = model_tier(model_or_cooldown)
            async with lock:
                now = self._clock()
                self._prune(now)
                sid = self._find_unreconciled_slot(tier, reserved_tokens=reserved_tokens)
                if sid is not None:
                    self._records[sid][1] = 0
                    self._records[sid][3] = True

                if self.shared_bucket:
                    consec = self._global_consecutive_429 + 1
                    self._global_consecutive_429 = consec
                    if retry_after is not None:
                        cooldown = max(0.0, min(float(retry_after), 30.0))
                    else:
                        cooldown = min(16.0, round(2.0 * (1.6 ** (consec - 1)), 2))
                    if cooldown > 0.0:
                        self._cooldown_until = max(self._cooldown_until, now + cooldown)
                    self._adaptive_interval = min(6.0, max(self._adaptive_interval * 1.35, 1.0))
                    return cooldown

                consec = self._tier_consecutive_429.get(tier, 0) + 1
                self._tier_consecutive_429[tier] = consec

                if retry_after is not None:
                    cooldown = max(0.0, min(float(retry_after), 30.0))
                else:
                    cooldown = min(16.0, round(2.0 * (1.6 ** (consec - 1)), 2))

                if cooldown > 0.0:
                    self._tier_cooldown_until[tier] = max(
                        self._tier_cooldown_until.get(tier, 0.0),
                        now + cooldown,
                    )
                cur_int = self._tier_adaptive_interval.get(tier, self.min_interval_sec)
                self._tier_adaptive_interval[tier] = min(6.0, max(cur_int * 1.35, 1.0))
                return cooldown

        # Legacy signature: on_rate_limit(cooldown_sec: float, *, slot_id: int | None = None)
        cooldown_sec = float(model_or_cooldown)
        async with lock:
            if slot_id is not None and slot_id > 0:
                rec = self._records.get(slot_id)
                if rec is not None:
                    rec[1] = 0
                    rec[3] = True
            if cooldown_sec > 0.0:
                now = self._clock()
                capped = min(cooldown_sec, 8.0)
                self._cooldown_until = max(self._cooldown_until, now + capped)
            self._adaptive_interval = min(8.0, max(self._adaptive_interval * 1.35, 2.0))
        return None

    async def on_success(self, model_id: str | None = None) -> None:
        """Reset 429 streak and smoothly decay adaptive spacing after a successful call."""
        lock = self._get_lock()
        async with lock:
            if model_id is not None and not self.shared_bucket:
                tier = model_tier(model_id)
                self._tier_consecutive_429[tier] = 0
                base_int = self._base_interval_for(tier)
                cur = self._tier_adaptive_interval.get(tier, base_int)
                self._tier_adaptive_interval[tier] = max(base_int, cur * 0.85)
            else:
                self._global_consecutive_429 = 0
                self._adaptive_interval = max(self.min_interval_sec, self._adaptive_interval * 0.90)

    async def record_rate_limit(self, cooldown_sec: float) -> None:
        """Legacy helper: pause tasks sharing this limiter after an HTTP 429 response."""
        await self.on_rate_limit(cooldown_sec)


_LIMITERS: dict[tuple[str, str, int, int, float, float, bool, tuple[tuple[str, int], ...]], RateLimiter] = {}


def get_rate_limiter(
    base_url: str,
    api_key: str,
    *,
    max_rpm: int = DEFAULT_MAX_RPM,
    max_tpm: int = DEFAULT_MAX_TPM,
    window_sec: float = DEFAULT_WINDOW_SEC,
    min_interval_sec: float = 0.0,
    tier_tpm_limits: dict[str, int] | None = None,
    shared_bucket: bool = False,
) -> RateLimiter:
    """Get or create a process-wide RateLimiter keyed by (base_url, sha256(api_key)[:16]).

    Never stores plaintext API keys in memory keys.
    """
    norm_url = (base_url or "").rstrip("/")
    key_hash = hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:16]
    norm_window = max(0.05, float(window_sec))
    norm_min_interval = max(0.0, float(min_interval_sec))
    resolved_tiers = _resolve_tier_tpm_limits(tier_tpm_limits)
    is_shared = bool(shared_bucket)
    tier_key = () if is_shared else tuple(sorted(resolved_tiers.items()))
    cache_key = (
        norm_url,
        key_hash,
        max(0, int(max_rpm)),
        max(0, int(max_tpm)),
        norm_window,
        norm_min_interval,
        is_shared,
        tier_key,
    )
    limiter = _LIMITERS.get(cache_key)
    if limiter is None:
        limiter = RateLimiter(
            max_rpm=max_rpm,
            max_tpm=max_tpm,
            window_sec=norm_window,
            min_interval_sec=norm_min_interval,
            tier_tpm_limits=dict(resolved_tiers),
            shared_bucket=is_shared,
        )
        _LIMITERS[cache_key] = limiter
    return limiter


def clear_rate_limiters() -> None:
    """Clear the limiter cache (used by unit tests)."""
    _LIMITERS.clear()
