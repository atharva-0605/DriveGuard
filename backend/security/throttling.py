"""Bounded in-memory login failure throttling using monotonic timestamps."""

from dataclasses import dataclass
import threading
import time


@dataclass(slots=True)
class _AttemptBucket:
    failures: int = 0
    locked_until: float = 0.0
    last_seen: float = 0.0


class LoginAttemptTracker:
    """Bounded per-account login throttling to resist repeated credential stuffing."""

    def __init__(
        self,
        *,
        max_failed_attempts: int = 5,
        lockout_seconds: int = 300,
        max_entries: int = 2048,
    ) -> None:
        self._max_attempts = max(1, int(max_failed_attempts))
        self._lockout_sec = max(1, int(lockout_seconds))
        self._max_entries = max(32, int(max_entries))
        self._lock = threading.Lock()
        self._buckets: dict[str, _AttemptBucket] = {}

    def check_allowed(
        self, key: str, *, now: float | None = None
    ) -> tuple[bool, float]:
        """Return (allowed, remaining_lockout_seconds)."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                return True, 0.0
            if bucket.locked_until > ts:
                return False, round(bucket.locked_until - ts, 1)
            if bucket.locked_until > 0.0 and bucket.locked_until <= ts:
                bucket.failures = 0
                bucket.locked_until = 0.0
            return True, 0.0

    def record_failure(self, key: str, *, now: float | None = None) -> tuple[int, bool]:
        """Record a failed login attempt and return (failure_count, now_locked)."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._evict_if_full(ts)
            bucket = self._buckets.setdefault(key, _AttemptBucket())
            bucket.last_seen = ts
            if bucket.locked_until > ts:
                return bucket.failures, True
            bucket.failures += 1
            if bucket.failures >= self._max_attempts:
                bucket.locked_until = ts + float(self._lockout_sec)
                return bucket.failures, True
            return bucket.failures, False

    def record_success(self, key: str) -> None:
        """Reset failure tracking after successful authentication."""
        with self._lock:
            self._buckets.pop(key, None)

    def _evict_if_full(self, now: float) -> None:
        if len(self._buckets) < self._max_entries:
            return
        expired = [k for k, b in self._buckets.items() if b.locked_until <= now]
        for k in expired[: len(self._buckets) // 2 + 1]:
            self._buckets.pop(k, None)
        while len(self._buckets) >= self._max_entries:
            oldest_key = min(self._buckets.keys(), key=lambda k: self._buckets[k].last_seen)
            self._buckets.pop(oldest_key, None)
