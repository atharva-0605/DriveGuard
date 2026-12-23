"""Sustained MAR-based yawn detector using temporal hysteresis."""

from collections import deque

from backend.vision.fatigue.types import YawnEvent, YawnMetricsSnapshot, YawnState


class YawnMonitor:
    """Detects sustained mouth opening episodes while filtering brief speech movements."""

    def __init__(
        self,
        *,
        mar_yawn_threshold: float,
        mar_yawn_release_threshold: float,
        min_yawn_duration_sec: float = 1.5,
        yawn_window_sec: float = 180.0,
        max_gap_sec: float = 0.75,
    ) -> None:
        if mar_yawn_threshold <= mar_yawn_release_threshold:
            raise ValueError("mar_yawn_threshold must be greater than mar_yawn_release_threshold.")
        self.mar_yawn_threshold = mar_yawn_threshold
        self.mar_yawn_release_threshold = mar_yawn_release_threshold
        self.min_yawn_duration_sec = min_yawn_duration_sec
        self.yawn_window_sec = yawn_window_sec
        self.max_gap_sec = max_gap_sec

        self._state = YawnState.UNKNOWN
        self._last_ts: float | None = None
        self._open_start_ts: float | None = None
        self._peak_mar: float = 0.0
        self._yawn_counted_in_episode = False
        self._yawn_count = 0
        self._last_yawn_duration_sec: float | None = None
        self._valid_quiet_since_yawn_sec = 0.0
        self._yawn_events: deque[YawnEvent] = deque()

    def reset(self) -> None:
        """Reset transient and rolling yawn state."""
        self._state = YawnState.UNKNOWN
        self._last_ts = None
        self._open_start_ts = None
        self._peak_mar = 0.0
        self._yawn_counted_in_episode = False
        self._yawn_count = 0
        self._last_yawn_duration_sec = None
        self._valid_quiet_since_yawn_sec = 0.0
        self._yawn_events.clear()

    def _invalidate_open_episode(self) -> None:
        self._open_start_ts = None
        self._peak_mar = 0.0
        self._yawn_counted_in_episode = False
        self._state = YawnState.UNKNOWN

    def _prune_yawns(self, now: float) -> None:
        cutoff = now - self.yawn_window_sec
        while self._yawn_events and self._yawn_events[0].end_timestamp < cutoff:
            self._yawn_events.popleft()

    def update(self, mar: float | None, timestamp: float) -> YawnMetricsSnapshot:
        """Update yawn detection state with one monotonic timestamped MAR observation."""
        dt = 0.0
        if self._last_ts is not None:
            raw_dt = timestamp - self._last_ts
            if raw_dt <= 0.0 or raw_dt > self.max_gap_sec:
                self._invalidate_open_episode()
                self._valid_quiet_since_yawn_sec = 0.0
            else:
                dt = raw_dt

        if mar is None:
            self._invalidate_open_episode()
            self._valid_quiet_since_yawn_sec = 0.0
            self._last_ts = timestamp
            self._prune_yawns(timestamp)
            return self._snapshot(mar=None, timestamp=timestamp)

        self._last_ts = timestamp

        if self._state in (YawnState.CLOSED, YawnState.UNKNOWN):
            if mar >= self.mar_yawn_threshold:
                self._state = YawnState.OPENING
                self._open_start_ts = timestamp
                self._peak_mar = mar
                self._yawn_counted_in_episode = False
                self._valid_quiet_since_yawn_sec = 0.0
            else:
                was_closed = self._state == YawnState.CLOSED
                self._state = YawnState.CLOSED
                if was_closed and dt > 0.0:
                    self._valid_quiet_since_yawn_sec += dt
        elif self._state in (YawnState.OPENING, YawnState.YAWNING):
            assert self._open_start_ts is not None
            self._peak_mar = max(self._peak_mar, mar)
            open_dur = max(0.0, timestamp - self._open_start_ts)
            if mar <= self.mar_yawn_release_threshold:
                if self._yawn_counted_in_episode:
                    rounded_dur = round(open_dur, 3)
                    self._last_yawn_duration_sec = rounded_dur
                    self._yawn_events.append(
                        YawnEvent(
                            start_timestamp=self._open_start_ts,
                            end_timestamp=timestamp,
                            duration_sec=rounded_dur,
                            peak_mar=round(self._peak_mar, 4),
                        )
                    )
                self._state = YawnState.CLOSED
                self._open_start_ts = None
                self._peak_mar = 0.0
                self._yawn_counted_in_episode = False
                self._valid_quiet_since_yawn_sec = 0.0
            elif open_dur >= self.min_yawn_duration_sec:
                self._state = YawnState.YAWNING
                self._valid_quiet_since_yawn_sec = 0.0
                if not self._yawn_counted_in_episode:
                    self._yawn_count += 1
                    self._yawn_counted_in_episode = True

        self._prune_yawns(timestamp)
        return self._snapshot(mar=mar, timestamp=timestamp)

    def _snapshot(self, *, mar: float | None, timestamp: float) -> YawnMetricsSnapshot:
        open_dur = (
            round(max(0.0, timestamp - self._open_start_ts), 3)
            if self._open_start_ts is not None
            else 0.0
        )
        active_window_yawns = len(self._yawn_events) + (1 if self._yawn_counted_in_episode else 0)
        return YawnMetricsSnapshot(
            state=self._state,
            mar=mar,
            yawn_count=self._yawn_count,
            yawns_in_window=active_window_yawns,
            is_yawning=(self._state == YawnState.YAWNING),
            current_open_duration_sec=open_dur,
            last_yawn_duration_sec=self._last_yawn_duration_sec,
            valid_quiet_since_yawn_sec=round(self._valid_quiet_since_yawn_sec, 3),
        )
