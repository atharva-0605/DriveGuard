"""Timestamp-based eye closure, blink frequency, and prolonged closure monitor."""

from collections import deque

from backend.vision.fatigue.types import BlinkEvent, EyeMetricsSnapshot, EyeState


class EyeClosureMonitor:
    """Monitors eye state, normal blinks, and prolonged closures using EAR hysteresis."""

    def __init__(
        self,
        *,
        ear_close_threshold: float,
        ear_open_threshold: float,
        min_blink_duration_sec: float = 0.05,
        max_blink_duration_sec: float = 0.50,
        prolonged_closure_sec: float = 1.2,
        blink_window_sec: float = 60.0,
        max_gap_sec: float = 0.75,
    ) -> None:
        if ear_open_threshold <= ear_close_threshold:
            raise ValueError("ear_open_threshold must be greater than ear_close_threshold.")
        self.ear_close_threshold = ear_close_threshold
        self.ear_open_threshold = ear_open_threshold
        self.min_blink_duration_sec = min_blink_duration_sec
        self.max_blink_duration_sec = max_blink_duration_sec
        self.prolonged_closure_sec = prolonged_closure_sec
        self.blink_window_sec = blink_window_sec
        self.max_gap_sec = max_gap_sec

        self._state = EyeState.UNKNOWN
        self._last_ts: float | None = None
        self._first_valid_ts: float | None = None
        self._closure_start_ts: float | None = None
        self._prolonged_counted_in_episode = False
        self._blink_count = 0
        self._prolonged_closure_count = 0
        self._prolonged_closure_timestamps: deque[float] = deque()
        self._valid_open_since_prolonged_sec = 0.0
        self._last_blink_duration_sec: float | None = None
        self._blink_history: deque[BlinkEvent] = deque()

    def reset(self) -> None:
        """Reset transient and rolling eye metrics."""
        self._state = EyeState.UNKNOWN
        self._last_ts = None
        self._first_valid_ts = None
        self._closure_start_ts = None
        self._prolonged_counted_in_episode = False
        self._blink_count = 0
        self._prolonged_closure_count = 0
        self._prolonged_closure_timestamps.clear()
        self._valid_open_since_prolonged_sec = 0.0
        self._last_blink_duration_sec = None
        self._blink_history.clear()

    def _invalidate_incomplete_closure(self) -> None:
        self._closure_start_ts = None
        self._prolonged_counted_in_episode = False
        self._state = EyeState.UNKNOWN

    def _prune_blinks(self, now: float) -> None:
        cutoff = now - self.blink_window_sec
        while self._blink_history and self._blink_history[0].timestamp < cutoff:
            self._blink_history.popleft()
        while self._prolonged_closure_timestamps and self._prolonged_closure_timestamps[0] < cutoff:
            self._prolonged_closure_timestamps.popleft()

    def update(self, ear: float | None, timestamp: float) -> EyeMetricsSnapshot:
        """Update eye monitoring state with one monotonic timestamped EAR observation."""
        new_blink: BlinkEvent | None = None
        completed_closure: float | None = None
        dt = 0.0

        if self._last_ts is not None:
            raw_dt = timestamp - self._last_ts
            if raw_dt <= 0.0 or raw_dt > self.max_gap_sec:
                self._invalidate_incomplete_closure()
                self._valid_open_since_prolonged_sec = 0.0
            else:
                dt = raw_dt

        if ear is None:
            self._invalidate_incomplete_closure()
            self._valid_open_since_prolonged_sec = 0.0
            self._last_ts = timestamp
            self._prune_blinks(timestamp)
            return self._snapshot(ear=None, timestamp=timestamp, new_blink=None, completed_closure=None)

        if self._first_valid_ts is None:
            self._first_valid_ts = timestamp
        self._last_ts = timestamp

        if self._state in (EyeState.OPEN, EyeState.UNKNOWN):
            if ear < self.ear_close_threshold:
                self._state = EyeState.CLOSED
                self._closure_start_ts = timestamp
                self._prolonged_counted_in_episode = False
                self._valid_open_since_prolonged_sec = 0.0
            else:
                was_open = self._state == EyeState.OPEN
                self._state = EyeState.OPEN
                if was_open and dt > 0.0:
                    self._valid_open_since_prolonged_sec += dt
        elif self._state in (EyeState.CLOSED, EyeState.PROLONGED_CLOSURE):
            assert self._closure_start_ts is not None
            closure_dur = max(0.0, timestamp - self._closure_start_ts)
            if ear >= self.ear_open_threshold:
                completed_closure = round(closure_dur, 3)
                if self.min_blink_duration_sec <= closure_dur <= self.max_blink_duration_sec:
                    new_blink = BlinkEvent(timestamp=timestamp, duration_sec=round(closure_dur, 3))
                    self._blink_count += 1
                    self._last_blink_duration_sec = new_blink.duration_sec
                    self._blink_history.append(new_blink)
                self._state = EyeState.OPEN
                self._closure_start_ts = None
                self._prolonged_counted_in_episode = False
                self._valid_open_since_prolonged_sec = 0.0
            else:
                self._valid_open_since_prolonged_sec = 0.0
                if closure_dur >= self.prolonged_closure_sec:
                    self._state = EyeState.PROLONGED_CLOSURE
                    if not self._prolonged_counted_in_episode:
                        self._prolonged_closure_count += 1
                        self._prolonged_closure_timestamps.append(timestamp)
                        self._prolonged_counted_in_episode = True

        self._prune_blinks(timestamp)
        return self._snapshot(
            ear=ear,
            timestamp=timestamp,
            new_blink=new_blink,
            completed_closure=completed_closure,
        )

    def _snapshot(
        self,
        *,
        ear: float | None,
        timestamp: float,
        new_blink: BlinkEvent | None,
        completed_closure: float | None,
    ) -> EyeMetricsSnapshot:
        current_closure = (
            round(max(0.0, timestamp - self._closure_start_ts), 3)
            if self._closure_start_ts is not None
            else 0.0
        )
        valid_span = (
            max(0.0, timestamp - self._first_valid_ts)
            if self._first_valid_ts is not None
            else 0.0
        )
        effective_window = min(self.blink_window_sec, max(20.0, valid_span))
        blinks_per_min = round(len(self._blink_history) * (60.0 / effective_window), 1)
        avg_blink_dur = (
            round(
                sum(b.duration_sec for b in self._blink_history) / len(self._blink_history),
                3,
            )
            if self._blink_history
            else 0.0
        )
        return EyeMetricsSnapshot(
            state=self._state,
            ear=ear,
            blink_count=self._blink_count,
            blinks_per_min=blinks_per_min,
            avg_blink_duration_sec=avg_blink_dur,
            last_blink_duration_sec=self._last_blink_duration_sec,
            current_closure_duration_sec=current_closure,
            prolonged_closure_active=(self._state == EyeState.PROLONGED_CLOSURE),
            prolonged_closure_count=self._prolonged_closure_count,
            new_blink_event=new_blink,
            completed_closure_duration_sec=completed_closure,
            recent_prolonged_closure_count=len(self._prolonged_closure_timestamps),
            valid_open_since_prolonged_sec=round(self._valid_open_since_prolonged_sec, 3),
        )
