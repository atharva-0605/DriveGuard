"""Timestamp-based directional head orientation and sustained looking-away monitor."""

from collections import deque

from backend.vision.attention.types import (
    DirectionalMetricsSnapshot,
    HeadDirection,
    LookingAwayEvent,
)
from backend.vision.landmarks import HeadOrientation


class DirectionalAttentionMonitor:
    """Classifies head direction relative to baseline with hysteresis and duration tracking."""

    def __init__(
        self,
        *,
        baseline_yaw: float,
        baseline_pitch: float,
        baseline_roll: float,
        yaw_threshold: float = 0.20,
        yaw_recovery_threshold: float = 0.12,
        pitch_up_threshold: float = 0.16,
        pitch_down_threshold: float = 0.16,
        pitch_recovery_threshold: float = 0.09,
        roll_threshold_deg: float = 18.0,
        roll_recovery_deg: float = 10.0,
        looking_away_sec: float = 2.0,
        window_sec: float = 60.0,
        max_gap_sec: float = 0.75,
    ) -> None:
        self.baseline_yaw = baseline_yaw
        self.baseline_pitch = baseline_pitch
        self.baseline_roll = baseline_roll
        self.yaw_threshold = yaw_threshold
        self.yaw_recovery_threshold = yaw_recovery_threshold
        self.pitch_up_threshold = pitch_up_threshold
        self.pitch_down_threshold = pitch_down_threshold
        self.pitch_recovery_threshold = pitch_recovery_threshold
        self.roll_threshold_deg = roll_threshold_deg
        self.roll_recovery_deg = roll_recovery_deg
        self.looking_away_sec = looking_away_sec
        self.window_sec = window_sec
        self.max_gap_sec = max_gap_sec

        self._direction = HeadDirection.UNKNOWN
        self._last_ts: float | None = None
        self._away_start_ts: float | None = None
        self._away_direction: HeadDirection = HeadDirection.UNKNOWN
        self._sustained_active = False
        self._counted_in_episode = False
        self._looking_away_count = 0
        self._events: deque[LookingAwayEvent] = deque()

    def reset(self) -> None:
        """Reset transient directional and rolling looking-away state."""
        self._direction = HeadDirection.UNKNOWN
        self._last_ts = None
        self._away_start_ts = None
        self._away_direction = HeadDirection.UNKNOWN
        self._sustained_active = False
        self._counted_in_episode = False
        self._looking_away_count = 0
        self._events.clear()

    def _invalidate(self) -> None:
        self._direction = HeadDirection.UNKNOWN
        self._away_start_ts = None
        self._away_direction = HeadDirection.UNKNOWN
        self._sustained_active = False
        self._counted_in_episode = False

    def _prune_events(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._events and self._events[0].end_timestamp < cutoff:
            self._events.popleft()

    def _classify_direction(
        self,
        rel_yaw: float,
        rel_pitch: float,
        rel_roll: float,
    ) -> HeadDirection:
        if self._direction not in (HeadDirection.FORWARD, HeadDirection.UNKNOWN):
            if (
                abs(rel_yaw) <= self.yaw_recovery_threshold
                and abs(rel_pitch) <= self.pitch_recovery_threshold
                and abs(rel_roll) <= self.roll_recovery_deg
            ):
                return HeadDirection.FORWARD

            # Still outside recovery band: keep reporting the strongest deviated axis.
            candidates = (
                (
                    abs(rel_yaw) / max(self.yaw_recovery_threshold, 1e-6),
                    HeadDirection.LOOKING_LEFT if rel_yaw >= 0.0 else HeadDirection.LOOKING_RIGHT,
                ),
                (
                    abs(rel_pitch) / max(self.pitch_recovery_threshold, 1e-6),
                    HeadDirection.LOOKING_DOWN if rel_pitch >= 0.0 else HeadDirection.LOOKING_UP,
                ),
                (
                    abs(rel_roll) / max(self.roll_recovery_deg, 1e-6),
                    HeadDirection.HEAD_TILTED,
                ),
            )
            return max(candidates, key=lambda item: item[0])[1]

        exceeded: list[tuple[float, HeadDirection]] = []
        if rel_yaw >= self.yaw_threshold:
            exceeded.append((rel_yaw / self.yaw_threshold, HeadDirection.LOOKING_LEFT))
        elif rel_yaw <= -self.yaw_threshold:
            exceeded.append((-rel_yaw / self.yaw_threshold, HeadDirection.LOOKING_RIGHT))

        if rel_pitch >= self.pitch_down_threshold:
            exceeded.append((rel_pitch / self.pitch_down_threshold, HeadDirection.LOOKING_DOWN))
        elif rel_pitch <= -self.pitch_up_threshold:
            exceeded.append((-rel_pitch / self.pitch_up_threshold, HeadDirection.LOOKING_UP))

        if abs(rel_roll) >= self.roll_threshold_deg:
            exceeded.append((abs(rel_roll) / self.roll_threshold_deg, HeadDirection.HEAD_TILTED))

        if not exceeded:
            return HeadDirection.FORWARD
        return max(exceeded, key=lambda item: item[0])[1]

    def update(
        self,
        orientation: HeadOrientation | None,
        timestamp: float,
    ) -> DirectionalMetricsSnapshot:
        """Update directional classification and sustained looking-away state."""
        if self._last_ts is not None:
            dt = timestamp - self._last_ts
            if dt <= 0.0 or dt > self.max_gap_sec:
                self._invalidate()

        if orientation is None:
            self._invalidate()
            self._last_ts = timestamp
            self._prune_events(timestamp)
            return self._snapshot(None, None, None, timestamp)

        self._last_ts = timestamp
        rel_yaw = round(orientation.yaw - self.baseline_yaw, 4)
        rel_pitch = round(orientation.pitch - self.baseline_pitch, 4)
        rel_roll = round(orientation.roll - self.baseline_roll, 2)

        self._direction = self._classify_direction(rel_yaw, rel_pitch, rel_roll)

        if self._direction == HeadDirection.FORWARD:
            if self._counted_in_episode and self._away_start_ts is not None:
                self._events.append(
                    LookingAwayEvent(
                        direction=self._away_direction,
                        start_timestamp=self._away_start_ts,
                        end_timestamp=timestamp,
                        duration_sec=round(max(0.0, timestamp - self._away_start_ts), 3),
                    )
                )
            self._away_start_ts = None
            self._away_direction = HeadDirection.FORWARD
            self._sustained_active = False
            self._counted_in_episode = False
        else:
            if self._away_start_ts is None:
                self._away_start_ts = timestamp
                self._away_direction = self._direction
            away_dur = max(0.0, timestamp - self._away_start_ts)
            if away_dur >= self.looking_away_sec:
                self._sustained_active = True
                if not self._counted_in_episode:
                    self._looking_away_count += 1
                    self._counted_in_episode = True

        self._prune_events(timestamp)
        return self._snapshot(rel_yaw, rel_pitch, rel_roll, timestamp)

    def _snapshot(
        self,
        rel_yaw: float | None,
        rel_pitch: float | None,
        rel_roll: float | None,
        timestamp: float,
    ) -> DirectionalMetricsSnapshot:
        away_dur = (
            round(max(0.0, timestamp - self._away_start_ts), 3)
            if self._away_start_ts is not None
            else 0.0
        )
        in_window = len(self._events) + (1 if self._counted_in_episode else 0)
        return DirectionalMetricsSnapshot(
            direction=self._direction,
            relative_yaw=rel_yaw,
            relative_pitch=rel_pitch,
            relative_roll_deg=rel_roll,
            looking_away_active=(
                self._direction not in (HeadDirection.FORWARD, HeadDirection.UNKNOWN)
            ),
            sustained_looking_away=self._sustained_active,
            current_looking_away_sec=away_dur,
            looking_away_count=self._looking_away_count,
            looking_away_in_window=in_window,
        )
