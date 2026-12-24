"""Pure-Python sliding-window RPM/TPM rate limiter for VNPT AI gateway."""
from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Callable


DEFAULT_MAX_RPM = 20
DEFAULT_MAX_TPM = 200_000
DEFAULT_WINDOW_SEC = 60.0

SAFE_MAX_RPM = 18
SAFE_MAX_TPM = 175_000
SAFE_WINDOW_SEC = 61.0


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
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_rpm = max(0, int(max_rpm))
        self.max_tpm = max(0, int(max_tpm))
        self.window_sec = max(0.05, float(window_sec))
        self._clock = clock or time.monotonic
        self._lock = asyncio.Lock()
        self._next_slot_id = 1
        # slot_id -> [timestamp, estimated_or_actual_tokens]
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
                    return slot_id, slept

                if max_wait_sec is not None:
                    remaining_wait = max_wait_sec - slept
                    if remaining_wait <= 0.0:
                        slot_id = self._next_slot_id
                        self._next_slot_id += 1
                        self._records[slot_id] = [now, tokens]
                        return slot_id, slept
                    sleep_for = min(wait, remaining_wait)
                else:
                    sleep_for = wait

            await asyncio.sleep(sleep_for)
            slept += sleep_for

    async def record_usage(self, slot_id: int, actual_tokens: int) -> None:
        """Replace a slot's estimated token reservation with actual usage and completion time."""
        if slot_id <= 0:
            return
        async with self._lock:
            rec = self._records.get(slot_id)
            if rec is not None:
                rec[0] = self._clock()
                rec[1] = max(0, int(actual_tokens))

    async def release(self, slot_id: int) -> None:
        """Remove a slot reservation when a request fails before consuming tokens."""
        if slot_id <= 0:
            return
        async with self._lock:
            self._records.pop(slot_id, None)

    async def record_rate_limit(self, cooldown_sec: float) -> None:
        """Pause all tasks sharing this limiter after an HTTP 429 response."""
        if cooldown_sec <= 0.0:
            return
        async with self._lock:
            now = self._clock()
            self._cooldown_until = max(self._cooldown_until, now + float(cooldown_sec))


_LIMITERS: dict[tuple[str, str, int, int, float], RateLimiter] = {}


def get_rate_limiter(
    base_url: str,
    api_key: str,
    *,
    max_rpm: int = DEFAULT_MAX_RPM,
    max_tpm: int = DEFAULT_MAX_TPM,
    window_sec: float = DEFAULT_WINDOW_SEC,
) -> RateLimiter:
    """Get or create a process-wide RateLimiter keyed by (base_url, sha256(api_key)[:16]).

    Never stores plaintext API keys in memory keys.
    """
    norm_url = (base_url or "").rstrip("/")
    key_hash = hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:16]
    norm_window = max(0.05, float(window_sec))
    cache_key = (norm_url, key_hash, max(0, int(max_rpm)), max(0, int(max_tpm)), norm_window)
    limiter = _LIMITERS.get(cache_key)
    if limiter is None:
        limiter = RateLimiter(max_rpm=max_rpm, max_tpm=max_tpm, window_sec=norm_window)
        _LIMITERS[cache_key] = limiter
    return limiter


def clear_rate_limiters() -> None:
    """Clear the limiter cache (used by unit tests)."""
    _LIMITERS.clear()
