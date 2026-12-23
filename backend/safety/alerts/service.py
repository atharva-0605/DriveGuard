"""IntelligentSafetyAlertService orchestrating persistence, lifecycle, audio, and incidents."""

from collections import deque
from dataclasses import dataclass
import time

from backend.app.core.config import Settings
from backend.safety.alerts.audio import AudioAlertService, AudioBackend
from backend.safety.alerts.config import AlertConfig
from backend.safety.alerts.incidents import SafetyIncidentTracker
from backend.safety.alerts.policies import AlertCandidate, evaluate_alert_candidates
from backend.safety.alerts.recommendations import build_alert_copy
from backend.safety.alerts.rest import RestRecommendationService
from backend.safety.alerts.types import (
    SEVERITY_RANK,
    AlertCategory,
    AlertEngineAssessment,
    AlertLifecycleState,
    AlertSeverity,
    AudioNotificationEvent,
    RestRecommendationSnapshot,
    SafetyAlert,
    SafetyIncident,
)
from backend.safety.risk.types import MonitoringAvailability, RiskAssessment, RiskLevel

_CATEGORY_PRIORITY: dict[AlertCategory, int] = {
    AlertCategory.PROLONGED_EYE_CLOSURE: 100,
    AlertCategory.MULTIPLE_SEVERE_INDICATORS: 95,
    AlertCategory.HIGH_FATIGUE: 90,
    AlertCategory.REPEATED_HEAD_NODDING: 80,
    AlertCategory.SUSPECTED_PHONE_USAGE: 75,
    AlertCategory.SUSTAINED_LOOKING_AWAY: 70,
    AlertCategory.REST_RECOMMENDED: 60,
    AlertCategory.ELEVATED_FATIGUE: 55,
    AlertCategory.DRIVER_NOT_VISIBLE: 30,
    AlertCategory.MONITORING_UNAVAILABLE: 25,
    AlertCategory.MONITORING_DEGRADED: 15,
}

_FATIGUE_CATEGORIES = {
    AlertCategory.PROLONGED_EYE_CLOSURE,
    AlertCategory.HIGH_FATIGUE,
    AlertCategory.ELEVATED_FATIGUE,
    AlertCategory.REPEATED_HEAD_NODDING,
}


@dataclass(slots=True)
class _MutableAlert:
    alert_id: str
    category: AlertCategory
    severity: AlertSeverity
    lifecycle_state: AlertLifecycleState
    title: str
    message: str
    recommendation: str
    created_at: float
    updated_at: float
    last_notified_at: float
    escalation_count: int
    notification_count: int
    acknowledged_at: float | None
    risk_score: float | None
    risk_level: RiskLevel | None
    evidence: tuple[str, ...]
    is_integrity_alert: bool

    def to_snapshot(
        self,
        *,
        resolved_at: float | None = None,
        resolution_reason: str = "",
    ) -> SafetyAlert:
        return SafetyAlert(
            alert_id=self.alert_id,
            category=self.category,
            severity=self.severity,
            lifecycle_state=self.lifecycle_state,
            title=self.title,
            message=self.message,
            recommendation=self.recommendation,
            created_at=self.created_at,
            updated_at=self.updated_at,
            last_notified_at=self.last_notified_at,
            escalation_count=self.escalation_count,
            notification_count=self.notification_count,
            acknowledged_at=self.acknowledged_at,
            resolved_at=resolved_at,
            resolution_reason=resolution_reason,
            risk_score=self.risk_score,
            risk_level=self.risk_level,
            evidence=self.evidence,
            is_integrity_alert=self.is_integrity_alert,
        )


class IntelligentSafetyAlertService:
    """Deterministic safety alert, cooldown, escalation, audio, rest, and incident orchestrator."""

    def __init__(
        self,
        *,
        config: AlertConfig | None = None,
        settings: Settings | None = None,
        mute_alerts: bool = False,
        audio_backend: AudioBackend | None = None,
        audio_service: AudioAlertService | None = None,
        start_audio_worker: bool = True,
    ) -> None:
        self._config = config or AlertConfig.from_settings(settings, mute_alerts=mute_alerts)
        self._audio = audio_service or AudioAlertService(
            enabled=self._config.audio_enabled,
            muted=self._config.audio_muted or mute_alerts,
            max_queue_size=self._config.audio_queue_maxsize,
            backend=audio_backend,
            start_worker=start_audio_worker,
        )
        self._rest = RestRecommendationService(self._config)
        self._incidents = SafetyIncidentTracker(max_records=self._config.max_records)

        self._session_key: tuple[str, str] | None = None
        self._alert_seq = 0
        self._last_timestamp: float | None = None
        self._last_eval_wall: float | None = None
        self._active_alerts: dict[AlertCategory, _MutableAlert] = {}
        self._recent_alerts: deque[SafetyAlert] = deque(maxlen=self._config.max_records)
        self._pending_duration: dict[AlertCategory, float] = {}
        self._recovery_duration: dict[AlertCategory, float] = {}
        self._last_notified_by_category: dict[AlertCategory, float] = {}

        self._suppressed_duplicate_count = 0
        self._total_unique_alerts = 0
        self._total_escalations = 0
        self._buzzer_recovery_sec = 0.0
        self._last_buzzer_pulse_ts: float | None = None

    @property
    def config(self) -> AlertConfig:
        return self._config

    @property
    def audio_service(self) -> AudioAlertService:
        return self._audio

    def set_muted(self, muted: bool) -> None:
        """Toggle alert audio mute at runtime."""
        self._audio.set_muted(muted)

    def reset_session(self) -> None:
        """Clear session-specific alerts, timers, incidents, and rest history."""
        self._session_key = None
        self._alert_seq = 0
        self._last_timestamp = None
        self._active_alerts.clear()
        self._recent_alerts.clear()
        self._pending_duration.clear()
        self._recovery_duration.clear()
        self._last_notified_by_category.clear()
        self._suppressed_duplicate_count = 0
        self._total_unique_alerts = 0
        self._total_escalations = 0
        self._buzzer_recovery_sec = 0.0
        self._last_buzzer_pulse_ts = None
        self._rest.reset()
        self._incidents.reset()
        self._audio.stop_buzzer(reason="Session reset")

    def close(self) -> None:
        """Stop background audio worker cleanly."""
        self._audio.stop()

    def acknowledge_primary_alert(self, timestamp: float | None = None) -> SafetyAlert | None:
        """Acknowledge the current primary alert for stationary testing without clearing risk."""
        primary = self._select_primary_alert()
        if primary is None:
            return None
        return self.acknowledge_alert(primary.alert_id, timestamp=timestamp)

    def acknowledge_alert(
        self,
        alert_id: str,
        timestamp: float | None = None,
    ) -> SafetyAlert | None:
        """Acknowledge an active alert by ID without resolving incident or clearing risk."""
        ack_ts = timestamp if timestamp is not None else time.monotonic()
        for active in self._active_alerts.values():
            if active.alert_id == alert_id:
                active.acknowledged_at = ack_ts
                active.updated_at = ack_ts
                active.lifecycle_state = AlertLifecycleState.ACKNOWLEDGED
                snap = active.to_snapshot()
                self._incidents.open_or_update(
                    alert=snap,
                    driver_id=self._session_key[0] if self._session_key else "unknown",
                    session_id=self._session_key[1] if self._session_key else "unknown",
                )
                if self._select_audible_alert() is None:
                    self._audio.stop_buzzer(reason="Alert acknowledged")
                return snap
        return None

    def rest_recommendation_snapshot(self) -> RestRecommendationSnapshot:
        """Return the current rest recommendation snapshot without mutating state."""
        return self._rest.snapshot()

    def dismiss_rest_intervention(
        self, timestamp: float | None = None
    ) -> RestRecommendationSnapshot:
        """Dismiss the active rest-break intervention prompt without clearing active risk."""
        ts = timestamp if timestamp is not None else time.monotonic()
        snap = self._rest.dismiss_intervention(ts)
        if AlertCategory.REST_RECOMMENDED in self._active_alerts:
            self._close_alert(
                category=AlertCategory.REST_RECOMMENDED,
                final_state=AlertLifecycleState.ACKNOWLEDGED,
                timestamp=ts,
                reason="Rest-break intervention dismissed by user",
            )
        if self._select_audible_alert() is None:
            self._audio.stop_buzzer(reason="Rest intervention dismissed")
        return snap

    def report_break_taken(self, timestamp: float | None = None) -> RestRecommendationSnapshot:
        """Record a stationary self-reported break without certifying fitness to drive."""
        ts = timestamp if timestamp is not None else time.monotonic()
        snap = self._rest.report_break_taken(ts)
        # Resolve only the REST_RECOMMENDED advisory alert if it was active.
        if AlertCategory.REST_RECOMMENDED in self._active_alerts:
            self._close_alert(
                category=AlertCategory.REST_RECOMMENDED,
                final_state=AlertLifecycleState.RESOLVED,
                timestamp=ts,
                reason="Self-reported rest break logged (advisory prompt cleared)",
            )
        if self._select_audible_alert() is None:
            self._audio.stop_buzzer(reason="Rest break reported")
        return snap

    def evaluate(self, assessment: RiskAssessment) -> AlertEngineAssessment:
        """Evaluate active alerts, lifecycle updates, audio cues, rest, and incidents."""
        t_start = time.perf_counter()
        session_key = (assessment.driver_id, assessment.session_id)
        if self._session_key is not None and self._session_key != session_key:
            self.reset_session()
        self._session_key = session_key

        now = assessment.timestamp
        dt = 0.0
        if self._last_timestamp is not None:
            raw_dt = now - self._last_timestamp
            if 0.0 < raw_dt <= self._config.max_observation_gap_sec:
                dt = raw_dt
        self._last_timestamp = now

        rest_snapshot = self._rest.update(assessment)
        candidates = evaluate_alert_candidates(assessment, rest_snapshot)

        # Update pending persistence & active alerts for present candidates.
        for category, candidate in candidates.items():
            self._recovery_duration.pop(category, None)
            if category in self._active_alerts:
                self._handle_existing_active_alert(category, candidate, assessment, now)
            else:
                required_sec = self._required_persistence_sec(candidate)
                if candidate.immediate or required_sec <= 0.0:
                    self._open_new_alert(candidate, assessment, now)
                    self._pending_duration.pop(category, None)
                else:
                    acc = self._pending_duration.get(category, 0.0) + dt
                    self._pending_duration[category] = acc
                    if acc >= required_sec:
                        self._open_new_alert(candidate, assessment, now)
                        self._pending_duration.pop(category, None)

        # Clear pending timers for categories no longer observed as candidates.
        for cat in list(self._pending_duration.keys()):
            if cat not in candidates:
                self._pending_duration.pop(cat, None)

        # Handle recovery / tracking-loss preservation for active alerts not currently candidates.
        self._process_inactive_active_alerts(candidates, assessment, now, dt)

        # Synchronize dynamic buzzer state (active on audible unsafe alerts, stop after recovery window).
        self._update_dynamic_buzzer(candidates, assessment, now, dt)

        active_snaps = tuple(
            a.to_snapshot() for a in self._sorted_active_alerts()
        )
        primary = active_snaps[0] if active_snaps else None
        recent_snaps = self._recent_alerts_snapshot()
        active_inc = self._incidents.active_incidents()
        recent_inc = self._incidents.recent_incidents()
        inference_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        if primary is not None:
            summary_msg = f"{primary.severity.value.upper()}: {primary.title}"
        elif rest_snapshot.active:
            summary_msg = rest_snapshot.message
        else:
            summary_msg = "No active safety alerts."

        return AlertEngineAssessment(
            driver_id=assessment.driver_id,
            session_id=assessment.session_id,
            timestamp=now,
            primary_alert=primary,
            active_alerts=active_snaps,
            recent_alerts=recent_snaps,
            active_incidents=active_inc,
            recent_incidents=recent_inc,
            rest_recommendation=rest_snapshot,
            audio_enabled=self._audio.enabled,
            audio_muted=self._audio.muted,
            audio_available=self._audio.available,
            last_audio_event=self._audio.last_event,
            suppressed_duplicate_count=self._suppressed_duplicate_count,
            total_unique_alerts=self._total_unique_alerts,
            total_escalations=self._total_escalations,
            total_audio_played=self._audio.played_count,
            inference_ms=inference_ms,
            message=summary_msg,
            buzzer_active=self._audio.buzzer_active,
            buzzer_pattern=self._audio.buzzer_pattern,
            buzzer_category=(
                self._audio.buzzer_category.value
                if self._audio.buzzer_category is not None
                else None
            ),
        )

    def _required_persistence_sec(self, candidate: AlertCandidate) -> float:
        if candidate.is_integrity_alert:
            return self._config.integrity_persistence_sec
        if candidate.category == AlertCategory.PROLONGED_EYE_CLOSURE:
            return self._config.prolonged_closure_persistence_sec
        if candidate.severity == AlertSeverity.CRITICAL:
            return self._config.critical_persistence_sec
        if candidate.severity == AlertSeverity.HIGH:
            return self._config.high_persistence_sec
        return self._config.moderate_persistence_sec

    def _cooldown_sec(self, severity: AlertSeverity, *, is_integrity_alert: bool) -> float:
        if is_integrity_alert:
            return self._config.integrity_cooldown_sec
        if severity == AlertSeverity.CRITICAL:
            return self._config.critical_cooldown_sec
        if severity == AlertSeverity.HIGH:
            return self._config.high_cooldown_sec
        return self._config.moderate_cooldown_sec

    def _open_new_alert(
        self,
        candidate: AlertCandidate,
        assessment: RiskAssessment,
        now: float,
    ) -> None:
        # Higher-severity or immediate alerts bypass lower-severity cooldowns and still respect
        # per-category cooldown only if the same category was just notified very recently.
        cooldown = self._cooldown_sec(
            candidate.severity, is_integrity_alert=candidate.is_integrity_alert
        )
        last_cat_notified = self._last_notified_by_category.get(candidate.category)
        within_same_cat_cooldown = (
            last_cat_notified is not None
            and (now - last_cat_notified) < cooldown
            and not candidate.immediate
            and candidate.severity != AlertSeverity.CRITICAL
        )

        self._alert_seq += 1
        title, message, recommendation = build_alert_copy(
            candidate.category, candidate.severity, assessment
        )
        alert = _MutableAlert(
            alert_id=f"alt_{assessment.session_id}_{self._alert_seq:04d}",
            category=candidate.category,
            severity=candidate.severity,
            lifecycle_state=AlertLifecycleState.ACTIVE,
            title=title,
            message=message,
            recommendation=recommendation,
            created_at=now,
            updated_at=now,
            last_notified_at=now if not within_same_cat_cooldown else last_cat_notified,
            escalation_count=0,
            notification_count=1 if not within_same_cat_cooldown else 0,
            acknowledged_at=None,
            risk_score=assessment.risk_score,
            risk_level=assessment.risk_level,
            evidence=candidate.evidence,
            is_integrity_alert=candidate.is_integrity_alert,
        )
        self._active_alerts[candidate.category] = alert
        self._total_unique_alerts += 1

        if candidate.category in _FATIGUE_CATEGORIES:
            self._rest.record_fatigue_incident(now)

        snap = alert.to_snapshot()
        self._incidents.open_or_update(
            alert=snap,
            driver_id=assessment.driver_id,
            session_id=assessment.session_id,
        )

        if within_same_cat_cooldown:
            self._suppressed_duplicate_count += 1
        else:
            self._last_notified_by_category[candidate.category] = now
            self._maybe_play_audio(snap)

    def _handle_existing_active_alert(
        self,
        category: AlertCategory,
        candidate: AlertCandidate,
        assessment: RiskAssessment,
        now: float,
    ) -> None:
        alert = self._active_alerts[category]
        alert.updated_at = now
        alert.risk_score = assessment.risk_score
        alert.risk_level = assessment.risk_level
        alert.evidence = candidate.evidence

        escalated_now = False
        new_severity = alert.severity

        # Escalate if candidate severity increases.
        if SEVERITY_RANK[candidate.severity] > SEVERITY_RANK[alert.severity]:
            new_severity = candidate.severity
            escalated_now = True
        # Escalate persistent HIGH condition once after escalation interval -> CRITICAL.
        elif (
            not alert.is_integrity_alert
            and alert.severity == AlertSeverity.HIGH
            and (now - alert.created_at) >= self._config.high_escalation_interval_sec
            and alert.escalation_count == 0
        ):
            new_severity = AlertSeverity.CRITICAL
            escalated_now = True

        title, message, recommendation = build_alert_copy(category, new_severity, assessment)
        alert.title = title
        alert.message = message
        alert.recommendation = recommendation

        if escalated_now:
            alert.severity = new_severity
            alert.escalation_count += 1
            self._total_escalations += 1
            alert.lifecycle_state = AlertLifecycleState.ESCALATED
            alert.last_notified_at = now
            alert.notification_count += 1
            self._last_notified_by_category[category] = now
            snap = alert.to_snapshot()
            self._incidents.open_or_update(
                alert=snap,
                driver_id=assessment.driver_id,
                session_id=assessment.session_id,
            )
            self._maybe_play_audio(snap)
            return

        cooldown = self._cooldown_sec(
            alert.severity, is_integrity_alert=alert.is_integrity_alert
        )
        elapsed_since_notify = now - alert.last_notified_at

        # Unresolved CRITICAL alerts repeat at critical cooldown even if acknowledged earlier.
        # Non-critical alerts stay quiet while ACKNOWLEDGED unless escalated.
        can_re_notify = (
            alert.severity == AlertSeverity.CRITICAL
            or alert.lifecycle_state != AlertLifecycleState.ACKNOWLEDGED
        )
        if can_re_notify and elapsed_since_notify >= cooldown:
            alert.last_notified_at = now
            alert.notification_count += 1
            self._last_notified_by_category[category] = now
            snap = alert.to_snapshot()
            self._incidents.open_or_update(
                alert=snap,
                driver_id=assessment.driver_id,
                session_id=assessment.session_id,
            )
            self._maybe_play_audio(snap)
        else:
            self._suppressed_duplicate_count += 1
            snap = alert.to_snapshot()
            self._incidents.open_or_update(
                alert=snap,
                driver_id=assessment.driver_id,
                session_id=assessment.session_id,
            )

    def _process_inactive_active_alerts(
        self,
        candidates: dict[AlertCategory, AlertCandidate],
        assessment: RiskAssessment,
        now: float,
        dt: float,
    ) -> None:
        for category in list(self._active_alerts.keys()):
            if category in candidates:
                continue
            alert = self._active_alerts[category]

            if alert.is_integrity_alert:
                # Integrity alerts recover once availability improves cleanly.
                if assessment.availability == MonitoringAvailability.AVAILABLE:
                    rec = self._recovery_duration.get(category, 0.0) + dt
                    self._recovery_duration[category] = rec
                    if rec >= self._config.recovery_confirmation_sec:
                        self._close_alert(
                            category=category,
                            final_state=AlertLifecycleState.RESOLVED,
                            timestamp=now,
                            reason="Monitoring integrity restored",
                        )
                        self._recovery_duration.pop(category, None)
                else:
                    self._recovery_duration.pop(category, None)
                continue

            # Never falsely resolve an active safety incident on tracking loss!
            if not self._component_valid_for_recovery(category, assessment):
                self._recovery_duration.pop(category, None)
                if (now - alert.updated_at) >= self._config.unavailable_expiry_sec:
                    self._close_alert(
                        category=category,
                        final_state=AlertLifecycleState.EXPIRED,
                        timestamp=now,
                        reason="Expired after prolonged unavailable monitoring without recovery confirmation",
                    )
                continue

            # Valid monitoring confirmed the triggering condition is no longer present.
            rec = self._recovery_duration.get(category, 0.0) + dt
            self._recovery_duration[category] = rec
            if rec >= self._config.recovery_confirmation_sec:
                self._close_alert(
                    category=category,
                    final_state=AlertLifecycleState.RESOLVED,
                    timestamp=now,
                    reason="Confirmed valid recovery observed",
                )
                self._recovery_duration.pop(category, None)

    def _component_valid_for_recovery(
        self,
        category: AlertCategory,
        assessment: RiskAssessment,
    ) -> bool:
        if assessment.availability not in (
            MonitoringAvailability.AVAILABLE,
            MonitoringAvailability.PARTIAL_MONITORING,
        ):
            return False
        if category in (
            AlertCategory.PROLONGED_EYE_CLOSURE,
            AlertCategory.HIGH_FATIGUE,
            AlertCategory.ELEVATED_FATIGUE,
        ):
            return assessment.fatigue_risk.available
        if category == AlertCategory.REST_RECOMMENDED:
            return assessment.fatigue_risk.available or assessment.attention_risk.available
        if category in (
            AlertCategory.SUSTAINED_LOOKING_AWAY,
            AlertCategory.REPEATED_HEAD_NODDING,
        ):
            return assessment.attention_risk.available
        if category == AlertCategory.SUSPECTED_PHONE_USAGE:
            return assessment.phone_activity_risk.available and assessment.phone_activity_risk.fresh
        if category == AlertCategory.MULTIPLE_SEVERE_INDICATORS:
            return assessment.fatigue_risk.available and assessment.attention_risk.available
        return True

    def _close_alert(
        self,
        *,
        category: AlertCategory,
        final_state: AlertLifecycleState,
        timestamp: float,
        reason: str,
    ) -> None:
        alert = self._active_alerts.pop(category, None)
        if alert is None:
            return
        alert.lifecycle_state = final_state
        alert.updated_at = timestamp
        closed_snap = alert.to_snapshot(resolved_at=timestamp, resolution_reason=reason)
        self._recent_alerts.append(closed_snap)
        self._incidents.close(
            category=category,
            final_state=final_state,
            timestamp=timestamp,
            reason=reason,
        )

    @staticmethod
    def _condition_for_category(category: AlertCategory) -> str | None:
        if category in (
            AlertCategory.PROLONGED_EYE_CLOSURE,
            AlertCategory.HIGH_FATIGUE,
            AlertCategory.ELEVATED_FATIGUE,
        ):
            return "fatigue"
        if category in (
            AlertCategory.SUSTAINED_LOOKING_AWAY,
            AlertCategory.REPEATED_HEAD_NODDING,
        ):
            return "attention"
        if category == AlertCategory.SUSPECTED_PHONE_USAGE:
            return "phone_activity"
        return None

    @staticmethod
    def _is_immediate_severe_alert(alert: _MutableAlert | SafetyAlert) -> bool:
        if alert.is_integrity_alert or alert.category == AlertCategory.REST_RECOMMENDED:
            return False
        if alert.category in (
            AlertCategory.PROLONGED_EYE_CLOSURE,
            AlertCategory.MULTIPLE_SEVERE_INDICATORS,
        ):
            return True
        return alert.severity == AlertSeverity.CRITICAL

    def _is_alert_audible(self, alert: _MutableAlert | SafetyAlert) -> bool:
        # Persistent rest-break notification alone must never keep the buzzer active.
        if alert.category == AlertCategory.REST_RECOMMENDED:
            return False
        if alert.is_integrity_alert:
            return self._config.audio_on_integrity
        if alert.severity == AlertSeverity.INFO:
            return False
        if (
            alert.lifecycle_state == AlertLifecycleState.ACKNOWLEDGED
            and alert.severity != AlertSeverity.CRITICAL
        ):
            return False
        if self._is_immediate_severe_alert(alert):
            return True

        cond_key = self._condition_for_category(alert.category)
        if cond_key is not None:
            cond_sec = self._rest.condition_unsafe_durations().get(cond_key, 0.0)
            if cond_sec < self._config.buzzer_activation_delay_sec:
                return False
            return True
        if alert.severity == AlertSeverity.WARNING and not self._config.audio_on_warning:
            return False
        return True

    def _select_audible_alert(self) -> _MutableAlert | None:
        for alert in self._sorted_active_alerts():
            if self._is_alert_audible(alert):
                return alert
        return None

    def _update_dynamic_buzzer(
        self,
        candidates: dict[AlertCategory, AlertCandidate],
        assessment: RiskAssessment,
        now: float,
        dt: float,
    ) -> None:
        audible_alerts = [a for a in self._sorted_active_alerts() if self._is_alert_audible(a)]
        if not audible_alerts:
            self._buzzer_recovery_sec = 0.0
            self._audio.stop_buzzer(reason="No audible alert remains")
            return

        # Keep buzzer active whenever ANY audible warning condition remains observed in candidates.
        active_audible = [a for a in audible_alerts if a.category in candidates]
        if active_audible:
            lead = active_audible[0]
            self._buzzer_recovery_sec = 0.0
            was_active = self._audio.buzzer_active
            prev_pattern = self._audio.buzzer_pattern
            active_now = self._audio.activate_buzzer(
                severity=lead.severity,
                category=lead.category,
                is_integrity_alert=lead.is_integrity_alert,
            )
            if active_now:
                should_pulse = (
                    (not was_active)
                    or (self._audio.buzzer_pattern != prev_pattern)
                    or (
                        self._last_buzzer_pulse_ts is None
                        or (now - self._last_buzzer_pulse_ts) >= self._config.buzzer_repeat_interval_sec
                    )
                )
                if should_pulse and self._last_buzzer_pulse_ts != now:
                    self._maybe_play_audio(lead.to_snapshot())
                    self._last_buzzer_pulse_ts = now
            return

        # Condition temporarily absent while alerts await recovery confirmation.
        # Apply a short recovery window only when monitoring confirms valid non-unsafe state.
        if all(self._component_valid_for_recovery(a.category, assessment) for a in audible_alerts):
            self._buzzer_recovery_sec += dt
            if self._buzzer_recovery_sec >= self._config.buzzer_recovery_confirmation_sec:
                self._audio.stop_buzzer(reason="Confirmed recovery window elapsed")
        else:
            # Unavailable tracking must not count as confirmed recovery.
            self._buzzer_recovery_sec = 0.0

    def _maybe_play_audio(self, alert: SafetyAlert) -> AudioNotificationEvent | None:
        if not self._is_alert_audible(alert):
            return None

        self._last_buzzer_pulse_ts = alert.updated_at
        return self._audio.enqueue(
            severity=alert.severity,
            category=alert.category,
            alert_id=alert.alert_id,
            timestamp=alert.updated_at,
            is_integrity_alert=alert.is_integrity_alert,
        )

    def _sorted_active_alerts(self) -> list[_MutableAlert]:
        return sorted(
            self._active_alerts.values(),
            key=lambda a: (
                not a.is_integrity_alert,
                SEVERITY_RANK[a.severity],
                _CATEGORY_PRIORITY.get(a.category, 0),
                a.created_at,
            ),
            reverse=True,
        )

    def _select_primary_alert(self) -> _MutableAlert | None:
        ordered = self._sorted_active_alerts()
        return ordered[0] if ordered else None

    def _recent_alerts_snapshot(self, limit: int = 20) -> tuple[SafetyAlert, ...]:
        items = list(self._recent_alerts)
        items.reverse()
        return tuple(items[:limit])
