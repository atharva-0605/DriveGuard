"""Rolling time-weighted PERCLOS-style sustained eye-closure calculator."""

from collections import deque
from dataclasses import dataclass
import math

from backend.vision.fatigue.types import PerclosSnapshot


@dataclass(slots=True)
class _ObservationSegment:
    end_ts: float
    duration_sec: float
    episode_id: int | None
    sustained_closed: bool
    valid_end_sec: float = 0.0


class PerclosCalculator:
    """Computes rolling time-weighted sustained eye closure excluding brief blinks and gaps.

    Operational definition:
    Within a rolling window (default 60s), PERCLOS is the proportion of valid tracked
    observation time during which eyes are in a sustained closure episode exceeding
    max_blink_duration_sec. Missing/invalid frames and gaps > max_gap_sec are excluded
    from both numerator and denominator, reducing observation_coverage instead.
    """

    def __init__(
        self,
        *,
        window_sec: float = 60.0,
        min_coverage: float = 0.40,
        max_gap_sec: float = 0.75,
        max_blink_duration_sec: float = 0.50,
        recency_tau_sec: float = 6.0,
    ) -> None:
        if window_sec <= 0.0:
            raise ValueError("window_sec must be > 0.")
        if not 0.0 < min_coverage <= 1.0:
            raise ValueError("min_coverage must be in (0, 1].")
        if recency_tau_sec <= 0.0:
            raise ValueError("recency_tau_sec must be > 0.")
        self.window_sec = window_sec
        self.min_coverage = min_coverage
        self.max_gap_sec = max_gap_sec
        self.max_blink_duration_sec = max_blink_duration_sec
        self.recency_tau_sec = recency_tau_sec

        self._segments: deque[_ObservationSegment] = deque()
        self._last_valid_ts: float | None = None
        self._valid_elapsed_sec: float = 0.0
        self._current_episode_id: int = 0
        self._active_episode_id: int | None = None
        self._active_episode_start_ts: float | None = None
        self._active_episode_sustained: bool = False

    def reset(self) -> None:
        """Clear rolling observation history."""
        self._segments.clear()
        self._last_valid_ts = None
        self._valid_elapsed_sec = 0.0
        self._current_episode_id = 0
        self._active_episode_id = None
        self._active_episode_start_ts = None
        self._active_episode_sustained = False

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._segments and self._segments[0].end_ts < cutoff:
            self._segments.popleft()

    def _promote_episode(self, episode_id: int) -> None:
        for seg in self._segments:
            if seg.episode_id == episode_id:
                seg.sustained_closed = True

    def update(
        self,
        *,
        is_valid: bool,
        eyes_closed: bool,
        timestamp: float,
    ) -> PerclosSnapshot:
        """Record one timestamped observation and return the updated PERCLOS snapshot."""
        if not is_valid:
            self._last_valid_ts = None
            self._active_episode_id = None
            self._active_episode_start_ts = None
            self._active_episode_sustained = False
            self._prune(timestamp)
            return self.snapshot(timestamp)

        if self._last_valid_ts is not None:
            dt = timestamp - self._last_valid_ts
            if dt <= 0.0 or dt > self.max_gap_sec:
                # Do not bridge long observation gaps; restart closure episode tracking cleanly.
                self._active_episode_id = None
                self._active_episode_start_ts = None
                self._active_episode_sustained = False
            else:
                self._valid_elapsed_sec += dt
                if eyes_closed:
                    if self._active_episode_id is None:
                        self._current_episode_id += 1
                        self._active_episode_id = self._current_episode_id
                        self._active_episode_start_ts = self._last_valid_ts
                        self._active_episode_sustained = False
                    assert self._active_episode_start_ts is not None
                    episode_dur = timestamp - self._active_episode_start_ts
                    if (
                        not self._active_episode_sustained
                        and episode_dur > self.max_blink_duration_sec
                    ):
                        self._active_episode_sustained = True
                        self._promote_episode(self._active_episode_id)

                    self._segments.append(
                        _ObservationSegment(
                            end_ts=timestamp,
                            duration_sec=dt,
                            episode_id=self._active_episode_id,
                            sustained_closed=self._active_episode_sustained,
                            valid_end_sec=self._valid_elapsed_sec,
                        )
                    )
                else:
                    self._active_episode_id = None
                    self._active_episode_start_ts = None
                    self._active_episode_sustained = False
                    self._segments.append(
                        _ObservationSegment(
                            end_ts=timestamp,
                            duration_sec=dt,
                            episode_id=None,
                            sustained_closed=False,
                            valid_end_sec=self._valid_elapsed_sec,
                        )
                    )

        if eyes_closed and self._active_episode_id is None:
            self._current_episode_id += 1
            self._active_episode_id = self._current_episode_id
            self._active_episode_start_ts = timestamp
            self._active_episode_sustained = False

        self._last_valid_ts = timestamp
        self._prune(timestamp)
        return self.snapshot(timestamp)

    def snapshot(self, now: float) -> PerclosSnapshot:
        """Compute current rolling PERCLOS metrics without mutating state."""
        self._prune(now)
        valid_sec = sum(seg.duration_sec for seg in self._segments)
        sustained_closed_sec = sum(
            seg.duration_sec for seg in self._segments if seg.sustained_closed
        )
        perclos = (sustained_closed_sec / valid_sec) if valid_sec > 0.0 else 0.0
        weighted_total = 0.0
        weighted_closed = 0.0
        for seg in self._segments:
            age_valid = max(0.0, self._valid_elapsed_sec - seg.valid_end_sec)
            w = seg.duration_sec * math.exp(-age_valid / self.recency_tau_sec)
            weighted_total += w
            if seg.sustained_closed:
                weighted_closed += w
        recent_perclos = (weighted_closed / weighted_total) if weighted_total > 0.0 else 0.0
        coverage = min(1.0, valid_sec / self.window_sec)
        return PerclosSnapshot(
            value=round(perclos, 4),
            window_sec=self.window_sec,
            valid_observation_sec=round(valid_sec, 2),
            sustained_closed_sec=round(sustained_closed_sec, 2),
            observation_coverage=round(coverage, 4),
            sufficient_data=(coverage >= self.min_coverage),
            recent_value=round(recent_perclos, 4),
        )
