"""Pure-Python sliding-window RPM/TPM rate limiter for VNPT AI gateway."""
from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Callable


DEFAULT_MAX_RPM = 20
DEFAULT_MAX_TPM = 200_000
DEFAULT_WINDOW_SEC = 60.0

SAFE_MAX_RPM = 16
SAFE_MAX_TPM = 185_000
SAFE_WINDOW_SEC = 61.0
SAFE_MIN_INTERVAL_SEC = 1.2


class RateLimiter:
    """Async sliding-window RPM & TPM pacer shared per (base_url, hashed api_key).

    Coordinates concurrent tasks sharing the same key while keeping isolated
    budgets when each task runs with its own key or process.
    """

    def __init__(
        self,
        max_rpm: int = DEFAULT_MAX_RPM,
        max_tpm: int = DEFAULT_MAX_TPM,
        window_sec: float = DEFAULT_WINDOW_SEC,
        min_interval_sec: float = 0.0,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_rpm = max(0, int(max_rpm))
        self.max_tpm = max(0, int(max_tpm))
        self.window_sec = max(0.05, float(window_sec))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._adaptive_interval: float = self.min_interval_sec
        self._next_allowed_at: float = 0.0
        self._clock = clock or time.monotonic
        self._lock = asyncio.Lock()
        self._next_slot_id = 1
        # slot_id -> [request_start_timestamp, estimated_or_actual_tokens]
        self._records: dict[int, list[float | int]] = {}
        self._cooldown_until: float = 0.0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        expired = [sid for sid, rec in self._records.items() if float(rec[0]) <= cutoff]
        for sid in expired:
            del self._records[sid]

    def _required_wait(self, now: float, est_tokens: int) -> float:
        wait = 0.0
        if self._cooldown_until > now:
            wait = max(wait, self._cooldown_until - now)
        if self._next_allowed_at > now:
            wait = max(wait, self._next_allowed_at - now)

        if not self._records:
            return wait

        ordered = sorted(self._records.values(), key=lambda r: float(r[0]))
        if self.max_rpm > 0 and len(ordered) >= self.max_rpm:
            overflow = len(ordered) - self.max_rpm + 1
            release_at = float(ordered[overflow - 1][0]) + self.window_sec
            wait = max(wait, release_at - now)

        if self.max_tpm > 0:
            total = sum(int(r[1]) for r in ordered)
            if total + est_tokens > self.max_tpm:
                freed = 0
                release_at = now
                for rec in ordered:
                    freed += int(rec[1])
                    release_at = float(rec[0]) + self.window_sec
                    if total - freed + est_tokens <= self.max_tpm:
                        break
                wait = max(wait, release_at - now)

        return wait

    async def acquire(
        self,
        est_tokens: int,
        max_wait_sec: float | None = None,
    ) -> tuple[int, float]:
        """Reserve a request slot, waiting if needed to stay under RPM/TPM limits.

        Returns (slot_id, total_slept_sec).
        """
        tokens = max(1, int(est_tokens))
        slept = 0.0

        while True:
            async with self._lock:
                now = self._clock()
                self._prune(now)
                wait = self._required_wait(now, tokens)
                if wait <= 0.0:
                    slot_id = self._next_slot_id
                    self._next_slot_id += 1
                    self._records[slot_id] = [now, tokens]
                    self._next_allowed_at = max(self._next_allowed_at, now + self._adaptive_interval)
                    return slot_id, slept

                if max_wait_sec is not None:
                    remaining_wait = max_wait_sec - slept
                    if remaining_wait <= 0.0:
                        slot_id = self._next_slot_id
                        self._next_slot_id += 1
                        self._records[slot_id] = [now, tokens]
                        self._next_allowed_at = max(self._next_allowed_at, now + self._adaptive_interval)
                        return slot_id, slept
                    sleep_for = min(wait, remaining_wait)
                else:
                    sleep_for = wait

            await asyncio.sleep(sleep_for)
            slept += sleep_for

    async def try_acquire(self, est_tokens: int) -> int | None:
        """Non-blocking slot reservation for optional auxiliary calls.

        Returns a slot_id immediately if budget and spacing allow right now,
        otherwise returns None without sleeping or forcing a send.
        """
        tokens = max(1, int(est_tokens))
        async with self._lock:
            now = self._clock()
            self._prune(now)
            if self._required_wait(now, tokens) > 0.0:
                return None
            slot_id = self._next_slot_id
            self._next_slot_id += 1
            self._records[slot_id] = [now, tokens]
            self._next_allowed_at = max(self._next_allowed_at, now + self._adaptive_interval)
            return slot_id

    async def record_usage(self, slot_id: int, actual_tokens: int) -> None:
        """Replace a slot's estimated token reservation with actual usage.

        Preserves the original request start timestamp so sliding-window RPM/TPM
        expiry reflects when the gateway accepted the request.
        """
        if slot_id <= 0:
            return
        async with self._lock:
            rec = self._records.get(slot_id)
            if rec is not None:
                rec[1] = max(0, int(actual_tokens))

    async def release(self, slot_id: int) -> None:
        """Remove a slot reservation when a request fails before consuming tokens."""
        if slot_id <= 0:
            return
        async with self._lock:
            self._records.pop(slot_id, None)

    async def on_rate_limit(self, cooldown_sec: float, *, slot_id: int | None = None) -> None:
        """Apply a capped shared cooldown and AIMD backoff increase after HTTP 429.

        If slot_id is still present in active records, zeroes its reserved tokens so
        rejected 429 requests never double-count against the TPM budget.
        """
        async with self._lock:
            if slot_id is not None and slot_id > 0:
                rec = self._records.get(slot_id)
                if rec is not None:
                    rec[1] = 0
            if cooldown_sec > 0.0:
                now = self._clock()
                capped = min(float(cooldown_sec), 8.0)
                self._cooldown_until = max(self._cooldown_until, now + capped)
            self._adaptive_interval = min(8.0, max(self._adaptive_interval * 1.35, 2.0))

    async def on_success(self) -> None:
        """Smoothly decay adaptive inter-request spacing after a successful request."""
        async with self._lock:
            self._adaptive_interval = max(self.min_interval_sec, self._adaptive_interval * 0.90)

    async def record_rate_limit(self, cooldown_sec: float) -> None:
        """Pause all tasks sharing this limiter after an HTTP 429 response."""
        await self.on_rate_limit(cooldown_sec)


_LIMITERS: dict[tuple[str, str, int, int, float, float], RateLimiter] = {}


def get_rate_limiter(
    base_url: str,
    api_key: str,
    *,
    max_rpm: int = DEFAULT_MAX_RPM,
    max_tpm: int = DEFAULT_MAX_TPM,
    window_sec: float = DEFAULT_WINDOW_SEC,
    min_interval_sec: float = 0.0,
) -> RateLimiter:
    """Get or create a process-wide RateLimiter keyed by (base_url, sha256(api_key)[:16]).

    Never stores plaintext API keys in memory keys.
    """
    norm_url = (base_url or "").rstrip("/")
    key_hash = hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:16]
    norm_window = max(0.05, float(window_sec))
    norm_min_interval = max(0.0, float(min_interval_sec))
    cache_key = (
        norm_url,
        key_hash,
        max(0, int(max_rpm)),
        max(0, int(max_tpm)),
        norm_window,
        norm_min_interval,
    )
    limiter = _LIMITERS.get(cache_key)
    if limiter is None:
        limiter = RateLimiter(
            max_rpm=max_rpm,
            max_tpm=max_tpm,
            window_sec=norm_window,
            min_interval_sec=norm_min_interval,
        )
        _LIMITERS[cache_key] = limiter
    return limiter


def clear_rate_limiters() -> None:
    """Clear the limiter cache (used by unit tests)."""
    _LIMITERS.clear()
