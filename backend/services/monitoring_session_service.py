"""Authenticated monitoring session lifecycle, telemetry aggregation, and crash recovery."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import threading
import time
import uuid

from backend.app.core.config import Settings, settings as default_settings
from backend.database.base import ensure_utc, utc_now
from backend.database.engine import DatabaseManager
from backend.database.models.monitoring import (
    AlertEventType,
    MonitoringSessionRecord,
    SessionStatus,
)
from backend.database.repositories.driver_repo import DriverRepository
from backend.database.repositories.monitoring_repo import MonitoringRepository
from backend.safety.alerts.service import IntelligentSafetyAlertService
from backend.safety.alerts.types import (
    AlertEngineAssessment,
    AlertLifecycleState,
    RestRecommendationState,
    SafetyAlert,
    SafetyIncident,
)
from backend.safety.risk.engine import MultiSignalRiskEngine
from backend.safety.risk.types import MonitoringAvailability, RiskAssessment, RiskLevel
from backend.security.biometric_proof import BiometricProofError, BiometricProofRegistry
from backend.services.persistence_coordinator import (
    AlertEventWrite,
    IncidentWrite,
    PersistenceCoordinator,
    PersistenceMetrics,
    RestRecordWrite,
    RiskSnapshotWrite,
    SessionSummaryWrite,
)
from backend.vision.attention.combined import CombinedDriverMonitoringService
from backend.vision.attention.types import CombinedMonitoringResult


class MonitoringSessionError(RuntimeError):
    """Base error for MonitoringSessionService lifecycle operations."""


class SessionConflictError(MonitoringSessionError):
    """Raised when attempting to start a second concurrent active session."""


class SessionAuthorizationError(PermissionError):
    """Raised when account ownership or biometric authentication validation fails."""


@dataclass(frozen=True, slots=True)
class ActiveMonitoringSessionHandle:
    """Metadata describing the currently active persistent monitoring session."""

    session_id: str
    user_id: int
    driver_pk: int
    driver_identifier: str
    driver_authentication_status: str
    started_at_utc: datetime
    started_at_monotonic: float


@dataclass(frozen=True, slots=True)
class SessionTerminationReport:
    """Summary returned when an authenticated monitoring session ends."""

    session_id: str
    driver_identifier: str
    final_status: SessionStatus
    termination_reason: str
    started_at: datetime
    ended_at: datetime
    duration_seconds: float
    persistence_metrics: PersistenceMetrics
    unflushed_warnings: tuple[str, ...]
    total_incidents: int = 0
    total_alerts: int = 0
    rest_recommendation_count: int = 0


class MonitoringSessionService:
    """Coordinates authenticated session start, live metric persistence, and clean end."""

    _session_lock = threading.Lock()
    _active_camera_sessions: dict[int, str] = {}

    def __init__(
        self,
        db: DatabaseManager,
        *,
        proof_registry: BiometricProofRegistry,
        settings: Settings | None = None,
        driver_repo: DriverRepository | None = None,
        monitoring_repo: MonitoringRepository | None = None,
        camera_index: int | None = None,
    ) -> None:
        self._db = db
        self._proof_registry = proof_registry
        self._settings = settings or default_settings
        self._driver_repo = driver_repo or DriverRepository()
        self._monitoring_repo = monitoring_repo or MonitoringRepository()
        self._camera_index = self._settings.camera_index if camera_index is None else camera_index

        self._handle: ActiveMonitoringSessionHandle | None = None
        self._coordinator: PersistenceCoordinator | None = None

        # Runtime accumulators strictly isolated from calendar datetime conversion for durations.
        self._last_eval_monotonic: float | None = None
        self._last_snapshot_monotonic: float | None = None
        self._prev_risk_level: RiskLevel | None = None
        self._prev_availability: MonitoringAvailability | None = None
        self._risk_score_sum: float = 0.0
        self._valid_risk_count: int = 0
        self._partial_risk_count: int = 0
        self._max_risk_score: float | None = None
        self._level_durations: dict[str, float] = {lvl.value: 0.0 for lvl in RiskLevel}
        self._partial_duration: float = 0.0
        self._unavailable_duration: float = 0.0

        # Deduplication tracking for alert lifecycle and incidents within active session.
        self._seen_alert_ids: set[str] = set()
        self._alert_escalations: dict[str, int] = {}
        self._alert_acknowledged: set[str] = set()
        self._alert_closed: set[str] = set()
        self._alert_audio_seq: dict[str, int] = {}
        self._last_audio_event_ts: float | None = None
        self._tracked_incidents: dict[str, IncidentWrite] = {}
        self._incident_last_sig: dict[str, tuple[Any, ...]] = {}
        self._incident_last_sync_mono: dict[str, float] = {}
        self._incident_started_utc: dict[str, datetime] = {}
        self._last_rest_key: tuple[str, float | None, float | None] | None = None
        self._rest_trigger_count: int = 0
        self._prev_rest_recommended_at: float | None = None
        self._last_availability_label: str = MonitoringAvailability.MONITORING_UNAVAILABLE.value

    @property
    def active_session(self) -> ActiveMonitoringSessionHandle | None:
        return self._handle

    def recover_interrupted_sessions(self) -> int:
        """Mark stale ACTIVE sessions from unexpected shutdowns as INTERRUPTED without fake end times."""
        recovered = 0
        with self._db.session_scope() as db:
            stale = self._monitoring_repo.get_active_sessions(db)
            now = utc_now()
            for sess in stale:
                sess.session_status = SessionStatus.INTERRUPTED.value
                sess.termination_reason = (
                    "SESSION_INTERRUPTED: Recovered stale active session after unexpected exit"
                )
                sess.ended_at = None
                sess.updated_at = now
                recovered += 1
        return recovered

    def start_authenticated_session(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        biometric_proof_token: str,
        combined_service: CombinedDriverMonitoringService | None = None,
        risk_engine: MultiSignalRiskEngine | None = None,
        alert_service: IntelligentSafetyAlertService | None = None,
        start_persistence_worker: bool = True,
    ) -> ActiveMonitoringSessionHandle:
        """Validate ownership + single-use biometric proof, reserve camera, and open session."""
        if self._handle is not None:
            raise SessionConflictError("This session service already holds an active monitoring session.")

        with self._session_lock:
            existing_cam_session = self._active_camera_sessions.get(self._camera_index)
            if existing_cam_session is not None:
                raise SessionConflictError(
                    f"Camera index {self._camera_index} already has active session '{existing_cam_session}'."
                )

            with self._db.session_scope() as db:
                driver_rec = self._driver_repo.get_owned_by_identifier(
                    db, user_id=user_id, driver_identifier=driver_identifier
                )
                if driver_rec is None or not driver_rec.is_active:
                    raise SessionAuthorizationError(
                        f"Driver profile '{driver_identifier}' is not owned by the authenticated account."
                    )

                # Validate and consume single-use fresh biometric proof AFTER ownership verification.
                try:
                    proof = self._proof_registry.consume_proof(
                        biometric_proof_token,
                        user_id=user_id,
                        driver_identifier=driver_rec.driver_identifier,
                    )
                except BiometricProofError as exc:
                    raise SessionAuthorizationError(str(exc)) from exc

                session_id = f"mon_{uuid.uuid4().hex[:20]}"
                started_utc = utc_now()
                started_mono = time.monotonic()
                auth_status = (
                    f"BIOMETRIC_LIVENESS_PASSED"
                    f"(sim={proof.similarity:.3f})"
                    if proof.similarity is not None
                    else "BIOMETRIC_LIVENESS_PASSED"
                )
                self._monitoring_repo.create_session(
                    db,
                    session_id=session_id,
                    driver_pk=driver_rec.id,
                    started_at=started_utc,
                    driver_authentication_status=auth_status,
                )

            self._active_camera_sessions[self._camera_index] = session_id

        # Reset runtime risk/alert/incident histories to use the exact new session ID,
        # rolling back DB session status to FAILED and releasing camera lock if reset fails.
        coordinator: PersistenceCoordinator | None = None
        try:
            if combined_service is not None:
                combined_service.reset_session(driver_identifier, session_id=session_id)
            if risk_engine is not None and (
                combined_service is None or combined_service.risk is not risk_engine
            ):
                risk_engine.reset_session(driver_identifier, session_id=session_id)
            if alert_service is not None and (
                combined_service is None or combined_service.alerts is not alert_service
            ):
                alert_service.reset_session()

            self._reset_runtime_accumulators()
            coordinator = PersistenceCoordinator(
                self._db,
                repo=self._monitoring_repo,
                max_queue_size=self._settings.persistence_queue_maxsize,
                batch_flush_sec=self._settings.persistence_batch_flush_sec,
                start_worker=start_persistence_worker,
            )
            self._coordinator = coordinator
            self._handle = ActiveMonitoringSessionHandle(
                session_id=session_id,
                user_id=user_id,
                driver_pk=driver_rec.id,
                driver_identifier=driver_rec.driver_identifier,
                driver_authentication_status=auth_status,
                started_at_utc=started_utc,
                started_at_monotonic=started_mono,
            )
            return self._handle
        except Exception as exc:
            if coordinator is not None:
                coordinator.stop(timeout_sec=1.0)
            self._coordinator = None
            self._handle = None
            with self._session_lock:
                if self._active_camera_sessions.get(self._camera_index) == session_id:
                    self._active_camera_sessions.pop(self._camera_index, None)
            try:
                with self._db.session_scope() as err_db:
                    rec = err_db.get(MonitoringSessionRecord, session_id)
                    if rec is not None and rec.session_status == SessionStatus.ACTIVE.value:
                        rec.session_status = SessionStatus.FAILED.value
                        rec.termination_reason = (
                            f"STARTUP_FAILED: {type(exc).__name__}: {exc}"[:250]
                        )
                        rec.ended_at = utc_now()
                        rec.updated_at = utc_now()
            except Exception:
                pass
            raise

    def _monotonic_to_utc(self, mono_ts: float) -> datetime:
        assert self._handle is not None
        delta_sec = max(0.0, mono_ts - self._handle.started_at_monotonic)
        return self._handle.started_at_utc + timedelta(seconds=delta_sec)

    def _reset_runtime_accumulators(self) -> None:
        self._last_eval_monotonic = None
        self._last_snapshot_monotonic = None
        self._prev_risk_level = None
        self._prev_availability = None
        self._risk_score_sum = 0.0
        self._valid_risk_count = 0
        self._partial_risk_count = 0
        self._max_risk_score = None
        self._level_durations = {lvl.value: 0.0 for lvl in RiskLevel}
        self._partial_duration = 0.0
        self._unavailable_duration = 0.0
        self._seen_alert_ids.clear()
        self._alert_escalations.clear()
        self._alert_acknowledged.clear()
        self._alert_closed.clear()
        self._alert_audio_seq.clear()
        self._last_audio_event_ts = None
        self._tracked_incidents.clear()
        self._incident_last_sig.clear()
        self._incident_last_sync_mono.clear()
        self._incident_started_utc.clear()
        self._last_rest_key = None
        self._rest_trigger_count = 0
        self._prev_rest_recommended_at = None
        self._last_availability_label = MonitoringAvailability.MONITORING_UNAVAILABLE.value

    def record_monitoring_update(
        self,
        result: CombinedMonitoringResult,
        *,
        monotonic_now: float | None = None,
    ) -> None:
        """Consume a combined monitoring result, update session stats, and enqueue persistence."""
        if self._handle is None or self._coordinator is None:
            raise MonitoringSessionError("No active monitoring session.")

        risk = result.risk
        alerts = result.alerts
        now_m = (
            monotonic_now
            if monotonic_now is not None
            else (risk.timestamp if risk is not None else result.timestamp)
        )
        observed_utc = self._monotonic_to_utc(now_m)

        dt = 0.0
        if self._last_eval_monotonic is not None:
            raw_dt = now_m - self._last_eval_monotonic
            if 0.0 < raw_dt <= 5.0:
                dt = raw_dt
        self._last_eval_monotonic = now_m

        if risk is not None:
            self._last_availability_label = risk.availability.value
            if risk.risk_score is not None and risk.risk_level is not None:
                self._valid_risk_count += 1
                if risk.is_partial_score:
                    self._partial_risk_count += 1
                self._risk_score_sum += risk.risk_score
                if self._max_risk_score is None or risk.risk_score > self._max_risk_score:
                    self._max_risk_score = risk.risk_score
                self._level_durations[risk.risk_level.value] += dt
            else:
                self._unavailable_duration += dt

            if risk.availability == MonitoringAvailability.PARTIAL_MONITORING:
                self._partial_duration += dt

            is_transition = (
                (self._prev_risk_level is not None and risk.risk_level != self._prev_risk_level)
                or (
                    self._prev_availability is not None
                    and risk.availability != self._prev_availability
                )
            )
            periodic_due = (
                self._last_snapshot_monotonic is None
                or (now_m - self._last_snapshot_monotonic)
                >= self._settings.risk_snapshot_interval_sec
            )
            if is_transition or periodic_due:
                self._last_snapshot_monotonic = now_m
                self._coordinator.enqueue_snapshot(
                    RiskSnapshotWrite(
                        session_id=self._handle.session_id,
                        observed_at=observed_utc,
                        risk_score=risk.risk_score,
                        risk_level=risk.risk_level.value if risk.risk_level is not None else None,
                        monitoring_availability=risk.availability.value,
                        is_partial_score=risk.is_partial_score,
                        fatigue_component_score=risk.fatigue_risk.raw_score,
                        attention_component_score=risk.attention_risk.raw_score,
                        phone_activity_component_score=risk.phone_activity_risk.raw_score,
                        risk_trend=risk.risk_trend.value,
                        dominant_risk_factors=risk.dominant_risk_factors,
                        is_transition=is_transition,
                    )
                )
            self._prev_risk_level = risk.risk_level
            self._prev_availability = risk.availability

        if alerts is not None:
            self._process_alert_and_incident_writes(alerts, risk)

        duration_sec = max(0.0, now_m - self._handle.started_at_monotonic)
        avg_risk = (
            round(self._risk_score_sum / self._valid_risk_count, 2)
            if self._valid_risk_count > 0
            else None
        )
        self._coordinator.enqueue_session_summary(
            SessionSummaryWrite(
                session_id=self._handle.session_id,
                duration_seconds=round(duration_sec, 3),
                average_risk_score=avg_risk,
                maximum_risk_score=round(self._max_risk_score, 2)
                if self._max_risk_score is not None
                else None,
                valid_risk_observation_count=self._valid_risk_count,
                partial_risk_observation_count=self._partial_risk_count,
                low_risk_duration=round(self._level_durations[RiskLevel.LOW.value], 3),
                moderate_risk_duration=round(self._level_durations[RiskLevel.MODERATE.value], 3),
                high_risk_duration=round(self._level_durations[RiskLevel.HIGH.value], 3),
                critical_risk_duration=round(self._level_durations[RiskLevel.CRITICAL.value], 3),
                partial_monitoring_duration=round(self._partial_duration, 3),
                unavailable_monitoring_duration=round(self._unavailable_duration, 3),
                total_incidents=len(self._tracked_incidents),
                total_alerts=len(self._seen_alert_ids),
                rest_recommendation_count=self._rest_trigger_count,
            )
        )

    def _process_alert_and_incident_writes(
        self, alerts: AlertEngineAssessment, risk: RiskAssessment | None
    ) -> None:
        assert self._handle is not None and self._coordinator is not None
        active_by_cat: dict[str, SafetyIncident] = {}
        all_incidents = list(alerts.active_incidents) + list(alerts.recent_incidents)

        for inc in all_incidents:
            if inc.ended_at is None:
                active_by_cat[inc.category.value] = inc
            started_utc = self._incident_started_utc.get(inc.incident_id)
            if started_utc is None:
                started_utc = self._monotonic_to_utc(inc.started_at)
                self._incident_started_utc[inc.incident_id] = started_utc
            ended_utc = (
                self._monotonic_to_utc(inc.ended_at) if inc.ended_at is not None else None
            )
            write_obj = IncidentWrite(
                incident_identifier=inc.incident_id,
                session_id=self._handle.session_id,
                driver_pk=self._handle.driver_pk,
                category=inc.category.value,
                initial_severity=inc.initial_severity.value,
                max_severity=inc.max_severity.value,
                started_at=started_utc,
                ended_at=ended_utc,
                duration_seconds=round(inc.duration_sec, 3),
                initial_risk_score=inc.initial_risk_score,
                peak_risk_score=inc.peak_risk_score,
                supporting_risk_factors=inc.evidence,
                monitoring_availability=self._last_availability_label,
                escalation_count=inc.escalation_count,
                notification_count=inc.notification_count,
                acknowledged=inc.acknowledged,
                resolution_status=inc.lifecycle_state.value,
                resolution_reason=inc.resolution_reason,
                recommendation=inc.recommendation,
                is_integrity_incident=inc.is_integrity_incident,
            )
            state_sig = (
                inc.category.value,
                inc.max_severity.value,
                inc.ended_at is not None,
                inc.escalation_count,
                inc.notification_count,
                inc.acknowledged,
                inc.lifecycle_state.value,
                inc.resolution_reason,
                self._last_availability_label,
            )
            prev_sig = self._incident_last_sig.get(inc.incident_id)
            last_sync = self._incident_last_sync_mono.get(inc.incident_id, -1e9)
            self._tracked_incidents[inc.incident_id] = write_obj

            if prev_sig != state_sig:
                self._incident_last_sig[inc.incident_id] = state_sig
                self._incident_last_sync_mono[inc.incident_id] = inc.updated_at
                self._coordinator.enqueue_incident(write_obj, immediate=True)
            elif (inc.updated_at - last_sync) >= 2.0:
                self._incident_last_sync_mono[inc.incident_id] = inc.updated_at
                self._coordinator.enqueue_incident(write_obj, immediate=False)

        all_alerts = list(alerts.active_alerts) + list(alerts.recent_alerts)
        for alt in all_alerts:
            linked_inc = active_by_cat.get(alt.category.value)
            if linked_inc is None:
                # Match recent closed incident by category and start timestamp.
                for inc in alerts.recent_incidents:
                    if inc.category == alt.category and abs(inc.started_at - alt.created_at) < 0.05:
                        linked_inc = inc
                        break
            inc_id_str = linked_inc.incident_id if linked_inc is not None else None
            notif_status = "muted" if alerts.audio_muted else ("audio+visual" if alerts.audio_enabled else "visual")

            if alt.alert_id not in self._seen_alert_ids:
                self._seen_alert_ids.add(alt.alert_id)
                self._alert_escalations[alt.alert_id] = 0
                self._coordinator.enqueue_alert_event(
                    AlertEventWrite(
                        alert_identifier=alt.alert_id,
                        session_id=self._handle.session_id,
                        incident_identifier=inc_id_str,
                        category=alt.category.value,
                        severity=alt.severity.value,
                        event_type=AlertEventType.CREATED.value,
                        sequence_number=1,
                        message=alt.message,
                        recommendation=alt.recommendation,
                        observed_risk_score=alt.risk_score,
                        notification_status=notif_status,
                        occurred_at=self._monotonic_to_utc(alt.created_at),
                    )
                )

            prev_esc = self._alert_escalations.get(alt.alert_id, 0)
            if alt.escalation_count > prev_esc:
                self._alert_escalations[alt.alert_id] = alt.escalation_count
                self._coordinator.enqueue_alert_event(
                    AlertEventWrite(
                        alert_identifier=alt.alert_id,
                        session_id=self._handle.session_id,
                        incident_identifier=inc_id_str,
                        category=alt.category.value,
                        severity=alt.severity.value,
                        event_type=AlertEventType.ESCALATED.value,
                        sequence_number=alt.escalation_count,
                        message=alt.message,
                        recommendation=alt.recommendation,
                        observed_risk_score=alt.risk_score,
                        notification_status=notif_status,
                        occurred_at=self._monotonic_to_utc(alt.updated_at),
                    )
                )

            if alt.acknowledged_at is not None and alt.alert_id not in self._alert_acknowledged:
                self._alert_acknowledged.add(alt.alert_id)
                self._coordinator.enqueue_alert_event(
                    AlertEventWrite(
                        alert_identifier=alt.alert_id,
                        session_id=self._handle.session_id,
                        incident_identifier=inc_id_str,
                        category=alt.category.value,
                        severity=alt.severity.value,
                        event_type=AlertEventType.ACKNOWLEDGED.value,
                        sequence_number=1,
                        message=alt.message,
                        recommendation=alt.recommendation,
                        observed_risk_score=alt.risk_score,
                        notification_status=notif_status,
                        occurred_at=self._monotonic_to_utc(alt.acknowledged_at),
                    )
                )

            if (
                alt.lifecycle_state in (AlertLifecycleState.RESOLVED, AlertLifecycleState.EXPIRED)
                and alt.alert_id not in self._alert_closed
            ):
                self._alert_closed.add(alt.alert_id)
                evt_type = (
                    AlertEventType.RESOLVED.value
                    if alt.lifecycle_state == AlertLifecycleState.RESOLVED
                    else AlertEventType.EXPIRED.value
                )
                self._coordinator.enqueue_alert_event(
                    AlertEventWrite(
                        alert_identifier=alt.alert_id,
                        session_id=self._handle.session_id,
                        incident_identifier=inc_id_str,
                        category=alt.category.value,
                        severity=alt.severity.value,
                        event_type=evt_type,
                        sequence_number=1,
                        message=alt.resolution_reason or alt.message,
                        recommendation=alt.recommendation,
                        observed_risk_score=alt.risk_score,
                        notification_status=notif_status,
                        occurred_at=self._monotonic_to_utc(alt.resolved_at or alt.updated_at),
                    )
                )

        # Record real audio playback event if an audible chime finished playing.
        audio_ev = alerts.last_audio_event
        if (
            audio_ev is not None
            and audio_ev.played
            and audio_ev.timestamp != self._last_audio_event_ts
        ):
            self._last_audio_event_ts = audio_ev.timestamp
            seq = self._alert_audio_seq.get(audio_ev.alert_id, 0) + 1
            self._alert_audio_seq[audio_ev.alert_id] = seq
            self._coordinator.enqueue_alert_event(
                AlertEventWrite(
                    alert_identifier=audio_ev.alert_id,
                    session_id=self._handle.session_id,
                    incident_identifier=None,
                    category=audio_ev.category.value,
                    severity=audio_ev.severity.value,
                    event_type=AlertEventType.NOTIFICATION_PLAYED.value,
                    sequence_number=seq,
                    message=f"Played {audio_ev.pattern_name} audio pattern",
                    recommendation="",
                    observed_risk_score=risk.risk_score if risk is not None else None,
                    notification_status="audio_played",
                    occurred_at=self._monotonic_to_utc(audio_ev.timestamp),
                )
            )

        rest = alerts.rest_recommendation
        if rest.recommended_at is not None and rest.recommended_at != self._prev_rest_recommended_at:
            self._prev_rest_recommended_at = rest.recommended_at
            self._rest_trigger_count += 1

        if rest.state != RestRecommendationState.NOT_RECOMMENDED:
            rest_key = (rest.state.value, rest.recommended_at, rest.last_break_reported_at)
            if rest_key != self._last_rest_key:
                self._last_rest_key = rest_key
                rec_at_mono = rest.recommended_at or alerts.timestamp
                self._coordinator.enqueue_rest_record(
                    RestRecordWrite(
                        session_id=self._handle.session_id,
                        driver_pk=self._handle.driver_pk,
                        recommendation_reason="; ".join(rest.reasons) or rest.message,
                        recommendation_status=rest.state.value,
                        recommended_at=self._monotonic_to_utc(rec_at_mono),
                        break_reported_at=(
                            self._monotonic_to_utc(rest.last_break_reported_at)
                            if rest.last_break_reported_at is not None
                            else None
                        ),
                        reassessment_required_at=(
                            self._monotonic_to_utc(alerts.timestamp)
                            if rest.state == RestRecommendationState.REASSESSMENT_REQUIRED
                            else None
                        ),
                    )
                )

    def end_session(
        self,
        *,
        status: SessionStatus = SessionStatus.COMPLETED,
        termination_reason: str = "SESSION_ENDED",
        monotonic_end: float | None = None,
    ) -> SessionTerminationReport:
        """Flush buffered writes, preserve unresolved incidents, and finalize session status."""
        if self._handle is None or self._coordinator is None:
            raise MonitoringSessionError("No active monitoring session to end.")

        handle = self._handle
        coord = self._coordinator
        end_m = time.monotonic() if monotonic_end is None else monotonic_end
        duration_sec = round(max(0.0, end_m - handle.started_at_monotonic), 3)
        ended_utc = handle.started_at_utc + timedelta(seconds=duration_sec)
        final_reason = (
            termination_reason.strip()
            or ("SESSION_ENDED" if status == SessionStatus.COMPLETED else "SESSION_INTERRUPTED")
        )

        # Preserve unresolved incidents WITHOUT marking them as confirmed recovery!
        for inc_id, inc_write in list(self._tracked_incidents.items()):
            if inc_write.ended_at is None and inc_write.resolution_status not in (
                AlertLifecycleState.RESOLVED.value,
                AlertLifecycleState.EXPIRED.value,
            ):
                updated_inc = IncidentWrite(
                    incident_identifier=inc_write.incident_identifier,
                    session_id=inc_write.session_id,
                    driver_pk=inc_write.driver_pk,
                    category=inc_write.category,
                    initial_severity=inc_write.initial_severity,
                    max_severity=inc_write.max_severity,
                    started_at=inc_write.started_at,
                    ended_at=None,
                    duration_seconds=max(
                        inc_write.duration_seconds,
                        round((ended_utc - inc_write.started_at).total_seconds(), 3),
                    ),
                    initial_risk_score=inc_write.initial_risk_score,
                    peak_risk_score=inc_write.peak_risk_score,
                    supporting_risk_factors=inc_write.supporting_risk_factors,
                    monitoring_availability=inc_write.monitoring_availability,
                    escalation_count=inc_write.escalation_count,
                    notification_count=inc_write.notification_count,
                    acknowledged=inc_write.acknowledged,
                    resolution_status=inc_write.resolution_status,
                    resolution_reason=inc_write.resolution_reason
                    or f"Unresolved when session ended ({final_reason})",
                    recommendation=inc_write.recommendation,
                    is_integrity_incident=inc_write.is_integrity_incident,
                )
                coord.enqueue_incident(updated_inc, immediate=True)
            elif inc_id in self._incident_last_sig:
                # Flush latest exact closed duration if throttled during active phase.
                coord.enqueue_incident(inc_write, immediate=True)

        avg_risk = (
            round(self._risk_score_sum / self._valid_risk_count, 2)
            if self._valid_risk_count > 0
            else None
        )
        coord.enqueue_session_summary(
            SessionSummaryWrite(
                session_id=handle.session_id,
                duration_seconds=duration_sec,
                average_risk_score=avg_risk,
                maximum_risk_score=round(self._max_risk_score, 2)
                if self._max_risk_score is not None
                else None,
                valid_risk_observation_count=self._valid_risk_count,
                partial_risk_observation_count=self._partial_risk_count,
                low_risk_duration=round(self._level_durations[RiskLevel.LOW.value], 3),
                moderate_risk_duration=round(self._level_durations[RiskLevel.MODERATE.value], 3),
                high_risk_duration=round(self._level_durations[RiskLevel.HIGH.value], 3),
                critical_risk_duration=round(self._level_durations[RiskLevel.CRITICAL.value], 3),
                partial_monitoring_duration=round(self._partial_duration, 3),
                unavailable_monitoring_duration=round(self._unavailable_duration, 3),
                total_incidents=len(self._tracked_incidents),
                total_alerts=len(self._seen_alert_ids),
                rest_recommendation_count=self._rest_trigger_count,
            )
        )

        metrics = coord.stop(timeout_sec=5.0)
        warnings: list[str] = []
        if metrics.unflushed_critical_items > 0 or metrics.unflushed_snapshots > 0:
            warnings.append(
                f"Unflushed backlog remaining on shutdown: critical={metrics.unflushed_critical_items}, "
                f"snapshots={metrics.unflushed_snapshots}"
            )
        if metrics.last_error:
            warnings.append(f"Persistence error observed: {metrics.last_error}")

        total_incidents = len(self._tracked_incidents)
        total_alerts = len(self._seen_alert_ids)
        rest_count = self._rest_trigger_count

        try:
            with self._db.session_scope() as db:
                rec = db.get(MonitoringSessionRecord, handle.session_id)
                if rec is not None:
                    rec.ended_at = ended_utc
                    rec.duration_seconds = duration_sec
                    rec.session_status = status.value
                    rec.termination_reason = final_reason
                    rec.updated_at = utc_now()
        except Exception as exc:
            warnings.append(f"Final session record update failed: {type(exc).__name__}: {exc}")
        finally:
            with self._session_lock:
                if self._active_camera_sessions.get(self._camera_index) == handle.session_id:
                    self._active_camera_sessions.pop(self._camera_index, None)
            self._handle = None
            self._coordinator = None

        return SessionTerminationReport(
            session_id=handle.session_id,
            driver_identifier=handle.driver_identifier,
            final_status=status,
            termination_reason=final_reason,
            started_at=handle.started_at_utc,
            ended_at=ended_utc,
            duration_seconds=duration_sec,
            persistence_metrics=metrics,
            unflushed_warnings=tuple(warnings),
            total_incidents=total_incidents,
            total_alerts=total_alerts,
            rest_recommendation_count=rest_count,
        )
