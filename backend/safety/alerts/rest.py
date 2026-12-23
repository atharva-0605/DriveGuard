"""Prototype rest recommendation tracking based on persistent or recurring unsafe behaviour."""

from collections import deque
from dataclasses import dataclass

from backend.safety.alerts.config import AlertConfig
from backend.safety.alerts.types import (
    RestRecommendationSnapshot,
    RestRecommendationState,
)
from backend.safety.risk.types import MonitoringAvailability, RiskAssessment, RiskLevel


@dataclass(slots=True)
class _ConditionTimerState:
    """Independent continuous-unsafe and recovery timing state per monitored condition."""

    unsafe_sec: float = 0.0
    recovery_sec: float = 0.0
    dismissed_episode_lock: bool = False
    was_unsafe: bool = False


class RestRecommendationService:
    """Tracks independent fatigue, attention, and phone unsafe timers and rest interventions."""

    def __init__(self, config: AlertConfig) -> None:
        self._config = config
        self._state = RestRecommendationState.NOT_RECOMMENDED
        self._recommended_at: float | None = None
        self._last_break_reported_at: float | None = None
        self._last_timestamp: float | None = None
        self._high_fatigue_continuous_sec: float = 0.0
        self._normal_fatigue_recovery_sec: float = 0.0
        self._timers: dict[str, _ConditionTimerState] = {
            "fatigue": _ConditionTimerState(),
            "attention": _ConditionTimerState(),
            "phone_activity": _ConditionTimerState(),
            "multi_signal": _ConditionTimerState(),
        }
        self._continuous_unsafe_sec: float = 0.0
        self._intervention_active: bool = False
        self._intervention_episode_id: int = 0
        self._intervention_triggers: tuple[str, ...] = ()
        self._prev_prolonged_active: bool = False
        self._prolonged_closure_timestamps: deque[float] = deque(maxlen=64)
        self._fatigue_incident_timestamps: deque[float] = deque(maxlen=64)
        self._reasons: tuple[str, ...] = ()

    def reset(self) -> None:
        """Clear session-specific rest recommendation and continuous-unsafe tracking."""
        self._state = RestRecommendationState.NOT_RECOMMENDED
        self._recommended_at = None
        self._last_break_reported_at = None
        self._last_timestamp = None
        self._high_fatigue_continuous_sec = 0.0
        self._normal_fatigue_recovery_sec = 0.0
        for timer in self._timers.values():
            timer.unsafe_sec = 0.0
            timer.recovery_sec = 0.0
            timer.dismissed_episode_lock = False
            timer.was_unsafe = False
        self._continuous_unsafe_sec = 0.0
        self._intervention_active = False
        self._intervention_episode_id = 0
        self._intervention_triggers = ()
        self._prev_prolonged_active = False
        self._prolonged_closure_timestamps.clear()
        self._fatigue_incident_timestamps.clear()
        self._reasons = ()

    def condition_unsafe_durations(self) -> dict[str, float]:
        """Return current continuous unsafe seconds tracked independently per condition."""
        return {
            "fatigue": self._timers["fatigue"].unsafe_sec,
            "attention": self._timers["attention"].unsafe_sec,
            "phone_activity": self._timers["phone_activity"].unsafe_sec,
            "multi_signal": self._timers["multi_signal"].unsafe_sec,
        }

    def record_fatigue_incident(self, timestamp: float) -> None:
        """Record a newly opened fatigue-related incident for recurrence evaluation."""
        self._fatigue_incident_timestamps.append(timestamp)
        self._prune_windows(timestamp)

    def dismiss_intervention(self, timestamp: float | None = None) -> RestRecommendationSnapshot:
        """Dismiss the retained rest-break intervention notification without clearing active risk."""
        _ = timestamp
        self._intervention_active = False
        threshold = self._config.rest_continuous_unsafe_sec
        for timer in self._timers.values():
            if timer.unsafe_sec >= threshold:
                timer.dismissed_episode_lock = True

        has_non_intervention_rest = (
            self._high_fatigue_continuous_sec >= self._config.rest_high_fatigue_persistence_sec
            or len(self._prolonged_closure_timestamps) >= self._config.rest_prolonged_closure_count
            or len(self._fatigue_incident_timestamps) >= self._config.rest_fatigue_incident_count
        )
        if not has_non_intervention_rest and self._state != RestRecommendationState.REST_REPORTED:
            self._state = RestRecommendationState.NOT_RECOMMENDED
            self._recommended_at = None
            self._reasons = ()
        return self.snapshot()

    def report_break_taken(self, timestamp: float) -> RestRecommendationSnapshot:
        """Record a user-reported break without clearing underlying risk or certifying fitness."""
        if (
            self._state
            not in (
                RestRecommendationState.RECOMMENDED,
                RestRecommendationState.REASSESSMENT_REQUIRED,
            )
            and not self._intervention_active
        ):
            return self.snapshot()

        self._last_break_reported_at = timestamp
        self._state = RestRecommendationState.REST_REPORTED
        if self._recommended_at is None:
            self._recommended_at = timestamp
        self._high_fatigue_continuous_sec = 0.0
        self._normal_fatigue_recovery_sec = 0.0
        for timer in self._timers.values():
            timer.unsafe_sec = 0.0
            timer.recovery_sec = 0.0
            timer.dismissed_episode_lock = False
            timer.was_unsafe = False
        self._continuous_unsafe_sec = 0.0
        self._intervention_active = False
        self._intervention_triggers = ()
        self._prev_prolonged_active = False
        self._prolonged_closure_timestamps.clear()
        self._fatigue_incident_timestamps.clear()
        self._reasons = (
            "Self-reported break logged; monitoring continues without fitness certification.",
        )
        return self.snapshot()

    def update(self, assessment: RiskAssessment) -> RestRecommendationSnapshot:
        """Update independent unsafe timers, rest prompts, and intervention state."""
        now = assessment.timestamp
        dt = 0.0
        if self._last_timestamp is not None:
            raw_dt = now - self._last_timestamp
            if 0.0 < raw_dt <= self._config.max_observation_gap_sec:
                dt = raw_dt
        self._last_timestamp = now
        self._prune_windows(now)

        fatigue_comp = assessment.fatigue_risk
        attention_comp = assessment.attention_risk
        phone_comp = assessment.phone_activity_risk
        avail_valid = assessment.availability in (
            MonitoringAvailability.AVAILABLE,
            MonitoringAvailability.PARTIAL_MONITORING,
        )

        prolonged_now = avail_valid and fatigue_comp.available and (
            any("prolonged eye closure" in o.lower() for o in assessment.applied_severity_overrides)
            or any(
                "prolonged" in r.lower() and not r.lower().startswith("prior ")
                for r in fatigue_comp.reasons
            )
        )
        if prolonged_now and not self._prev_prolonged_active:
            self._prolonged_closure_timestamps.append(now)
        self._prev_prolonged_active = prolonged_now

        if avail_valid and fatigue_comp.available:
            if fatigue_comp.status_label == "high_fatigue" or prolonged_now:
                self._high_fatigue_continuous_sec += dt
                self._normal_fatigue_recovery_sec = 0.0
            elif fatigue_comp.status_label == "normal":
                self._normal_fatigue_recovery_sec += dt
                if self._normal_fatigue_recovery_sec >= self._config.recovery_confirmation_sec:
                    self._high_fatigue_continuous_sec = 0.0
            else:
                self._normal_fatigue_recovery_sec = 0.0

        # Evaluate each condition independently: fatigue, attention, phone_activity.
        fatigue_unsafe = avail_valid and fatigue_comp.available and (
            prolonged_now
            or fatigue_comp.status_label in ("high_fatigue", "elevated_fatigue", "prolonged_closure")
        )
        fatigue_recovery_valid = (
            avail_valid
            and fatigue_comp.available
            and not prolonged_now
            and fatigue_comp.status_label == "normal"
        )

        attention_unsafe = avail_valid and attention_comp.available and (
            attention_comp.status_label in ("sustained_looking_away", "repeated_head_nodding")
        )
        attention_recovery_valid = (
            avail_valid
            and attention_comp.available
            and attention_comp.status_label == "attentive"
        )

        # Simple phone_present or stale observations never advance unsafe timer.
        phone_unsafe = (
            avail_valid
            and phone_comp.available
            and phone_comp.fresh
            and phone_comp.status_label == "sustained_suspected_usage"
        )
        phone_recovery_valid = (
            avail_valid
            and phone_comp.available
            and phone_comp.fresh
            and phone_comp.status_label in ("no_phone_detected", "phone_present")
        )

        severe_risk_override = (
            avail_valid
            and assessment.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
            and not (fatigue_unsafe or attention_unsafe or phone_unsafe)
            and (fatigue_comp.available or attention_comp.available or (phone_comp.available and phone_comp.fresh))
        )
        multi_recovery_valid = (
            avail_valid
            and not severe_risk_override
            and assessment.risk_level == RiskLevel.LOW
        )

        self._step_condition_timer("fatigue", fatigue_unsafe, fatigue_recovery_valid, dt)
        self._step_condition_timer("attention", attention_unsafe, attention_recovery_valid, dt)
        self._step_condition_timer("phone_activity", phone_unsafe, phone_recovery_valid, dt)
        self._step_condition_timer("multi_signal", severe_risk_override, multi_recovery_valid, dt)

        active_triggers: list[str] = []
        if prolonged_now:
            active_triggers.append("prolonged_eye_closure")
        elif fatigue_unsafe:
            active_triggers.append("drowsiness")
        if attention_unsafe:
            active_triggers.append(attention_comp.status_label)
        if phone_unsafe:
            active_triggers.append("unsafe_phone_activity")
        if severe_risk_override and not active_triggers:
            active_triggers.append("high_multi_signal_risk")

        self._continuous_unsafe_sec = max(t.unsafe_sec for t in self._timers.values())

        threshold = self._config.rest_continuous_unsafe_sec
        triggered_now = any(
            (cond_unsafe and self._timers[cond_key].unsafe_sec >= threshold and not self._timers[cond_key].dismissed_episode_lock)
            for cond_key, cond_unsafe in (
                ("fatigue", fatigue_unsafe),
                ("attention", attention_unsafe),
                ("phone_activity", phone_unsafe),
                ("multi_signal", severe_risk_override),
            )
        )
        if triggered_now and not self._intervention_active:
            self._intervention_active = True
            self._intervention_episode_id += 1
            self._intervention_triggers = tuple(active_triggers)
        elif self._intervention_active and active_triggers:
            # Refresh displayed trigger labels while unsafe behaviour continues without duplicating episode.
            self._intervention_triggers = tuple(active_triggers)

        reasons: list[str] = []
        if self._intervention_active:
            triggers_desc = ", ".join(self._intervention_triggers) or "unsafe driving behaviour"
            if self._continuous_unsafe_sec > 0.0:
                reasons.append(
                    f"Continuous unsafe behaviour ({self._continuous_unsafe_sec:.1f}s: {triggers_desc})"
                )
            else:
                reasons.append(
                    f"Rest-break intervention triggered ({triggers_desc}) — awaiting dismissal or break"
                )

        if self._high_fatigue_continuous_sec >= self._config.rest_high_fatigue_persistence_sec:
            reasons.append(
                f"Persistent high fatigue ({self._high_fatigue_continuous_sec:.1f}s)"
            )
        if len(self._prolonged_closure_timestamps) >= self._config.rest_prolonged_closure_count:
            reasons.append(
                f"Repeated prolonged eye closures ({len(self._prolonged_closure_timestamps)} in window)"
            )
        if len(self._fatigue_incident_timestamps) >= self._config.rest_fatigue_incident_count:
            reasons.append(
                f"Recurring fatigue incidents ({len(self._fatigue_incident_timestamps)} in window)"
            )

        if reasons:
            if self._last_break_reported_at is not None:
                self._state = RestRecommendationState.REASSESSMENT_REQUIRED
            else:
                self._state = RestRecommendationState.RECOMMENDED
            if self._recommended_at is None:
                self._recommended_at = now
            self._reasons = tuple(reasons)
        elif self._state == RestRecommendationState.REST_REPORTED:
            if not self._reasons:
                self._reasons = (
                    "Self-reported break logged; monitoring continues without fitness certification.",
                )
        elif self._state in (
            RestRecommendationState.RECOMMENDED,
            RestRecommendationState.REASSESSMENT_REQUIRED,
        ):
            if self._high_fatigue_continuous_sec > 0.0 or self._intervention_active:
                reasons.append("Recent persistent unsafe or high-fatigue indicators")
                self._reasons = tuple(reasons)
            else:
                self._state = RestRecommendationState.NOT_RECOMMENDED
                self._recommended_at = None
                self._reasons = ()
        else:
            self._reasons = ()

        return self.snapshot()

    def _step_condition_timer(
        self,
        key: str,
        unsafe_now: bool,
        recovery_valid: bool,
        dt: float,
    ) -> None:
        timer = self._timers[key]
        if unsafe_now:
            if timer.was_unsafe:
                timer.unsafe_sec += dt
            timer.was_unsafe = True
            timer.recovery_sec = 0.0
        elif recovery_valid:
            timer.was_unsafe = False
            timer.recovery_sec += dt
            if timer.recovery_sec >= self._config.recovery_confirmation_sec:
                timer.unsafe_sec = 0.0
                timer.recovery_sec = 0.0
                timer.dismissed_episode_lock = False
        else:
            # Unavailable or stale tracking freezes unsafe timer without counting as recovery.
            timer.was_unsafe = False
            timer.recovery_sec = 0.0

    def snapshot(self) -> RestRecommendationSnapshot:
        """Build an immutable RestRecommendationSnapshot."""
        active = self._state in (
            RestRecommendationState.RECOMMENDED,
            RestRecommendationState.REASSESSMENT_REQUIRED,
        ) or self._intervention_active
        threshold_sec = int(round(self._config.rest_continuous_unsafe_sec))
        if self._intervention_active:
            message = (
                f"CRITICAL: Continuous unsafe behaviour detected for {threshold_sec}s+. "
                "Pull over safely to a parked location and take a rest break."
            )
        elif self._state == RestRecommendationState.REASSESSMENT_REQUIRED:
            message = (
                "Fatigue indicators recurred after reported break. "
                "Stop safely and reassess before continuing."
            )
        elif self._state == RestRecommendationState.RECOMMENDED:
            message = (
                "Extended or recurring fatigue observed. "
                "Consider pulling over safely to take a rest break."
            )
        elif self._state == RestRecommendationState.REST_REPORTED:
            message = (
                "Rest break logged (self-reported). Continue monitoring cautiously."
            )
        else:
            message = "No rest recommendation active."

        return RestRecommendationSnapshot(
            state=self._state,
            active=active,
            recommended_at=self._recommended_at,
            last_break_reported_at=self._last_break_reported_at,
            high_fatigue_continuous_sec=round(self._high_fatigue_continuous_sec, 2),
            prolonged_closure_events_recent=len(self._prolonged_closure_timestamps),
            fatigue_incidents_recent=len(self._fatigue_incident_timestamps),
            reasons=self._reasons,
            message=message,
            continuous_unsafe_sec=round(self._continuous_unsafe_sec, 2),
            intervention_active=self._intervention_active,
            intervention_episode_id=self._intervention_episode_id,
            intervention_triggers=self._intervention_triggers,
            fatigue_unsafe_sec=round(self._timers["fatigue"].unsafe_sec, 2),
            attention_unsafe_sec=round(self._timers["attention"].unsafe_sec, 2),
            phone_unsafe_sec=round(self._timers["phone_activity"].unsafe_sec, 2),
        )

    def _prune_windows(self, now: float) -> None:
        cutoff = now - self._config.rest_recurrence_window_sec
        while self._prolonged_closure_timestamps and self._prolonged_closure_timestamps[0] < cutoff:
            self._prolonged_closure_timestamps.popleft()
        while self._fatigue_incident_timestamps and self._fatigue_incident_timestamps[0] < cutoff:
            self._fatigue_incident_timestamps.popleft()
