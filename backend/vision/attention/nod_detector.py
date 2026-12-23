"""Lightweight temporal head-nodding detector using smoothed relative pitch."""

from collections import deque

from backend.vision.attention.types import HeadNodEvent, NodMetricsSnapshot


class HeadNodDetector:
    """Detects downward-then-neutral head nod cycles distinct from sustained downward gaze."""

    def __init__(
        self,
        *,
        baseline_pitch: float,
        pitch_nod_threshold: float = 0.14,
        pitch_return_threshold: float = 0.07,
        min_nod_duration_sec: float = 0.25,
        max_nod_duration_sec: float = 1.8,
        window_sec: float = 60.0,
        max_gap_sec: float = 0.75,
        ema_alpha: float = 0.45,
    ) -> None:
        if pitch_return_threshold >= pitch_nod_threshold:
            raise ValueError("pitch_return_threshold must be less than pitch_nod_threshold.")
        self.baseline_pitch = baseline_pitch
        self.pitch_nod_threshold = pitch_nod_threshold
        self.pitch_return_threshold = pitch_return_threshold
        self.min_nod_duration_sec = min_nod_duration_sec
        self.max_nod_duration_sec = max_nod_duration_sec
        self.window_sec = window_sec
        self.max_gap_sec = max_gap_sec
        self.ema_alpha = ema_alpha

        self._last_ts: float | None = None
        self._smoothed_pitch: float | None = None
        self._nod_start_ts: float | None = None
        self._peak_pitch_delta: float = 0.0
        self._cooldown_until_neutral = False
        self._nod_count = 0
        self._last_nod_duration_sec: float | None = None
        self._events: deque[HeadNodEvent] = deque()

    def reset(self) -> None:
        """Reset transient smoothing and rolling nod history."""
        self._last_ts = None
        self._smoothed_pitch = None
        self._nod_start_ts = None
        self._peak_pitch_delta = 0.0
        self._cooldown_until_neutral = False
        self._nod_count = 0
        self._last_nod_duration_sec = None
        self._events.clear()

    def _invalidate(self) -> None:
        self._smoothed_pitch = None
        self._nod_start_ts = None
        self._peak_pitch_delta = 0.0
        self._cooldown_until_neutral = False

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._events and self._events[0].end_timestamp < cutoff:
            self._events.popleft()

    def update(self, pitch: float | None, timestamp: float) -> NodMetricsSnapshot:
        """Update head nodding state with one monotonic timestamped raw pitch observation."""
        new_event: HeadNodEvent | None = None

        if self._last_ts is not None:
            dt = timestamp - self._last_ts
            if dt <= 0.0 or dt > self.max_gap_sec:
                self._invalidate()

        if pitch is None:
            self._invalidate()
            self._last_ts = timestamp
            self._prune(timestamp)
            return self._snapshot(new_event=None)

        self._last_ts = timestamp
        rel_pitch = pitch - self.baseline_pitch
        if self._smoothed_pitch is None:
            self._smoothed_pitch = rel_pitch
        else:
            self._smoothed_pitch = (
                self.ema_alpha * rel_pitch + (1.0 - self.ema_alpha) * self._smoothed_pitch
            )

        smoothed = round(self._smoothed_pitch, 4)

        if self._cooldown_until_neutral:
            if smoothed <= self.pitch_return_threshold:
                self._cooldown_until_neutral = False
        elif self._nod_start_ts is None:
            if smoothed >= self.pitch_nod_threshold:
                self._nod_start_ts = timestamp
                self._peak_pitch_delta = smoothed
        else:
            self._peak_pitch_delta = max(self._peak_pitch_delta, smoothed)
            dur = max(0.0, timestamp - self._nod_start_ts)
            if dur > self.max_nod_duration_sec:
                # Sustained downward orientation is not a quick nod cycle.
                self._nod_start_ts = None
                self._peak_pitch_delta = 0.0
                self._cooldown_until_neutral = True
            elif smoothed <= self.pitch_return_threshold:
                if dur >= self.min_nod_duration_sec:
                    rounded_dur = round(dur, 3)
                    new_event = HeadNodEvent(
                        start_timestamp=self._nod_start_ts,
                        end_timestamp=timestamp,
                        duration_sec=rounded_dur,
                        peak_pitch_delta=round(self._peak_pitch_delta, 4),
                    )
                    self._nod_count += 1
                    self._last_nod_duration_sec = rounded_dur
                    self._events.append(new_event)
                self._nod_start_ts = None
                self._peak_pitch_delta = 0.0

        self._prune(timestamp)
        return self._snapshot(new_event=new_event)

    def _snapshot(self, *, new_event: HeadNodEvent | None) -> NodMetricsSnapshot:
        return NodMetricsSnapshot(
            nod_count=self._nod_count,
            nods_in_window=len(self._events),
            smoothed_pitch_delta=self._smoothed_pitch,
            nod_in_progress=(self._nod_start_ts is not None),
            last_nod_duration_sec=self._last_nod_duration_sec,
            new_nod_event=new_event,
            recent_events=tuple(self._events),
        )
