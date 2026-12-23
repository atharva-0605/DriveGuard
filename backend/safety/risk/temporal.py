"""Temporal risk smoothing, hysteresis, recurrence tracking, and trend computation."""

from collections import deque

from backend.safety.risk.config import RiskConfig
from backend.safety.risk.types import RiskEvent, RiskLevel, RiskTrend

_LEVEL_ORDER: dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MODERATE: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


class TemporalRiskTracker:
    """Maintains bounded risk history, recurrence events, and hysteresis transitions."""

    def __init__(
        self,
        config: RiskConfig,
        *,
        alpha_up: float = 0.65,
        alpha_down: float = 0.25,
        max_unavailable_hold_sec: float = 10.0,
    ) -> None:
        self.config = config
        self.alpha_up = alpha_up
        self.alpha_down = alpha_down
        self.max_unavailable_hold_sec = max_unavailable_hold_sec

        self._smoothed_score: float | None = None
        self._level: RiskLevel | None = None
        self._level_started_ts: float | None = None
        self._recovery_since_ts: float | None = None
        self._unavailable_since_ts: float | None = None

        self._history: deque[tuple[float, float]] = deque()
        self._events: deque[RiskEvent] = deque()
        self._active_event_keys: set[str] = set()

    def reset(self) -> None:
        """Clear all session temporal state and histories."""
        self._smoothed_score = None
        self._level = None
        self._level_started_ts = None
        self._recovery_since_ts = None
        self._unavailable_since_ts = None
        self._history.clear()
        self._events.clear()
        self._active_event_keys.clear()

    def _prune(self, now: float) -> None:
        hist_cutoff = now - self.config.history_window_sec
        while self._history and self._history[0][0] < hist_cutoff:
            self._history.popleft()

        rec_cutoff = now - self.config.recurrence_window_sec
        while self._events and self._events[0].timestamp < rec_cutoff:
            self._events.popleft()

    def _score_to_level(self, score: float) -> RiskLevel:
        if score >= self.config.critical_threshold:
            return RiskLevel.CRITICAL
        if score >= self.config.high_threshold:
            return RiskLevel.HIGH
        if score >= self.config.moderate_threshold:
            return RiskLevel.MODERATE
        return RiskLevel.LOW

    def _lower_exit_threshold(self, level: RiskLevel) -> float:
        margin = self.config.hysteresis_margin
        if level == RiskLevel.CRITICAL:
            return self.config.critical_threshold - margin
        if level == RiskLevel.HIGH:
            return self.config.high_threshold - margin
        if level == RiskLevel.MODERATE:
            return self.config.moderate_threshold - margin
        return -1.0

    def _compute_trend(self, now: float) -> RiskTrend:
        if len(self._history) < 4:
            return RiskTrend.UNKNOWN
        span = self._history[-1][0] - self._history[0][0]
        if span < 3.0:
            return RiskTrend.UNKNOWN

        recent_cutoff = now - 2.5
        prior_cutoff = now - 10.0
        recent = [s for t, s in self._history if t >= recent_cutoff]
        prior = [s for t, s in self._history if prior_cutoff <= t < recent_cutoff]
        if not recent or not prior:
            return RiskTrend.UNKNOWN

        delta = (sum(recent) / len(recent)) - (sum(prior) / len(prior))
        if delta >= 4.0:
            return RiskTrend.RISING
        if delta <= -4.0:
            return RiskTrend.FALLING
        return RiskTrend.STABLE

    def record_active_signals(
        self,
        *,
        now: float,
        active_events: dict[str, tuple[RiskLevel, str]],
    ) -> None:
        """Deduplicate ongoing signal episodes so each episode records one RiskEvent."""
        self._prune(now)
        ended = self._active_event_keys - set(active_events.keys())
        for key in ended:
            self._active_event_keys.discard(key)

        for key, (level, desc) in active_events.items():
            if key not in self._active_event_keys:
                self._active_event_keys.add(key)
                self._events.append(
                    RiskEvent(
                        timestamp=now,
                        event_type=key,
                        level=level,
                        description=desc,
                    )
                )

    def handle_unavailable(self, now: float) -> tuple[RiskTrend, float, tuple[RiskEvent, ...]]:
        """Pause recovery when tracking is lost and expire stale high-risk states safely."""
        self._prune(now)
        self._recovery_since_ts = None
        if self._unavailable_since_ts is None:
            self._unavailable_since_ts = now
        elif (now - self._unavailable_since_ts) > self.max_unavailable_hold_sec:
            self._smoothed_score = None
            self._level = None
            self._level_started_ts = None
            self._history.clear()
            self._active_event_keys.clear()
        return RiskTrend.UNKNOWN, 0.0, tuple(self._events)

    def update(
        self,
        *,
        now: float,
        instantaneous_score: float,
        has_immediate_override: bool,
        active_events: dict[str, tuple[RiskLevel, str]],
    ) -> tuple[float, RiskLevel, RiskTrend, float, tuple[RiskEvent, ...]]:
        """Smooth score, apply recurrence/hysteresis, and return current temporal risk."""
        self._unavailable_since_ts = None
        self.record_active_signals(now=now, active_events=active_events)

        recurrence_bonus = 0.0
        if instantaneous_score >= 15.0 and len(self._events) >= 2:
            recurrence_bonus = min(
                self.config.max_recurrence_bonus,
                float(len(self._events) - 1) * 4.0,
            )
        target_score = min(100.0, instantaneous_score + recurrence_bonus)

        if self._smoothed_score is None:
            self._smoothed_score = target_score
        elif has_immediate_override:
            escalated = self.alpha_up * target_score + (1.0 - self.alpha_up) * self._smoothed_score
            self._smoothed_score = max(escalated, target_score)
        elif target_score >= self._smoothed_score:
            self._smoothed_score = (
                self.alpha_up * target_score + (1.0 - self.alpha_up) * self._smoothed_score
            )
        else:
            self._smoothed_score = (
                self.alpha_down * target_score + (1.0 - self.alpha_down) * self._smoothed_score
            )

        smoothed = round(max(0.0, min(100.0, self._smoothed_score)), 2)
        self._history.append((now, smoothed))
        self._prune(now)

        candidate_level = self._score_to_level(smoothed)
        if self._level is None:
            self._level = candidate_level
            self._level_started_ts = now
            self._recovery_since_ts = None
        elif _LEVEL_ORDER[candidate_level] > _LEVEL_ORDER[self._level]:
            self._level = candidate_level
            self._level_started_ts = now
            self._recovery_since_ts = None
        elif _LEVEL_ORDER[candidate_level] < _LEVEL_ORDER[self._level]:
            exit_threshold = self._lower_exit_threshold(self._level)
            if smoothed <= exit_threshold:
                if self._recovery_since_ts is None:
                    self._recovery_since_ts = now
                if (now - self._recovery_since_ts) >= self.config.recovery_confirm_sec:
                    self._level = candidate_level
                    self._level_started_ts = now
                    self._recovery_since_ts = None
            else:
                self._recovery_since_ts = None
        else:
            self._recovery_since_ts = None

        assert self._level is not None and self._level_started_ts is not None
        dur = round(max(0.0, now - self._level_started_ts), 2)
        trend = self._compute_trend(now)
        return smoothed, self._level, trend, dur, tuple(self._events)
