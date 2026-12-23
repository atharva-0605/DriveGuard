"""Bounded asynchronous persistence coordinator for non-blocking SQLite writes."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import sqlite3
import threading
import time
from typing import Any

from sqlalchemy.exc import OperationalError

from backend.database.base import ensure_utc
from backend.database.engine import DatabaseManager
from backend.database.repositories.monitoring_repo import MonitoringRepository


@dataclass(frozen=True, slots=True)
class RiskSnapshotWrite:
    """Deferred periodic or transition risk snapshot payload."""

    session_id: str
    observed_at: datetime
    risk_score: float | None
    risk_level: str | None
    monitoring_availability: str
    is_partial_score: bool
    fatigue_component_score: float | None
    attention_component_score: float | None
    phone_activity_component_score: float | None
    risk_trend: str
    dominant_risk_factors: tuple[str, ...]
    is_transition: bool = False


@dataclass(frozen=True, slots=True)
class IncidentWrite:
    """Deferred idempotent SafetyIncidentRecord upsert payload."""

    incident_identifier: str
    session_id: str
    driver_pk: int
    category: str
    initial_severity: str
    max_severity: str
    started_at: datetime
    ended_at: datetime | None
    duration_seconds: float
    initial_risk_score: float | None
    peak_risk_score: float | None
    supporting_risk_factors: tuple[str, ...]
    monitoring_availability: str
    escalation_count: int
    notification_count: int
    acknowledged: bool
    resolution_status: str
    resolution_reason: str
    recommendation: str
    is_integrity_incident: bool


@dataclass(frozen=True, slots=True)
class AlertEventWrite:
    """Deferred deduplicated AlertEventRecord payload."""

    alert_identifier: str
    session_id: str
    incident_identifier: str | None
    category: str
    severity: str
    event_type: str
    sequence_number: int
    message: str
    recommendation: str
    observed_risk_score: float | None
    notification_status: str
    occurred_at: datetime


@dataclass(frozen=True, slots=True)
class RestRecordWrite:
    """Deferred rest recommendation lifecycle upsert payload."""

    session_id: str
    driver_pk: int
    recommendation_reason: str
    recommendation_status: str
    recommended_at: datetime
    break_reported_at: datetime | None
    reassessment_required_at: datetime | None


@dataclass(frozen=True, slots=True)
class SessionSummaryWrite:
    """Deferred MonitoringSessionRecord summary metrics update."""

    session_id: str
    duration_seconds: float
    average_risk_score: float | None
    maximum_risk_score: float | None
    valid_risk_observation_count: int
    partial_risk_observation_count: int
    low_risk_duration: float
    moderate_risk_duration: float
    high_risk_duration: float
    critical_risk_duration: float
    partial_monitoring_duration: float
    unavailable_monitoring_duration: float
    total_incidents: int
    total_alerts: int
    rest_recommendation_count: int


@dataclass(frozen=True, slots=True)
class PersistenceMetrics:
    """Operational telemetry reported by PersistenceCoordinator."""

    write_batches: int
    snapshots_written: int
    incidents_written: int
    alert_events_written: int
    rest_records_written: int
    coalesced_snapshots: int
    failed_batches: int
    last_error: str | None
    unflushed_critical_items: int
    unflushed_snapshots: int
    worker_running: bool
    coalesced_incidents: int = 0


class PersistenceCoordinator:
    """Coalesces routine snapshots while reliably persisting critical safety records."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        repo: MonitoringRepository | None = None,
        max_queue_size: int = 256,
        batch_flush_sec: float = 1.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 0.05,
        start_worker: bool = True,
    ) -> None:
        self._db = db
        self._repo = repo or MonitoringRepository()
        self._max_queue_size = max(16, int(max_queue_size))
        self._batch_flush_sec = max(0.05, float(batch_flush_sec))
        self._max_retries = max(1, int(max_retries))
        self._retry_backoff_sec = max(0.01, float(retry_backoff_sec))

        self._cond = threading.Condition()
        self._critical_queue: deque[Any] = deque()
        self._transition_snapshots: deque[RiskSnapshotWrite] = deque(maxlen=64)
        self._latest_periodic_snapshot: RiskSnapshotWrite | None = None
        self._latest_session_summary: SessionSummaryWrite | None = None

        self._running = False
        self._stop_requested = False
        self._immediate_flush_pending = False
        self._worker: threading.Thread | None = None

        self._write_batches = 0
        self._snapshots_written = 0
        self._incidents_written = 0
        self._alert_events_written = 0
        self._rest_records_written = 0
        self._coalesced_snapshots = 0
        self._coalesced_incidents = 0
        self._failed_batches = 0
        self._last_error: str | None = None

        if start_worker:
            self.start()

    def start(self) -> None:
        """Start the background database writer thread if not already running."""
        with self._cond:
            if self._running and self._worker is not None and self._worker.is_alive():
                return
            self._stop_requested = False
            self._running = True
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="SafeDrivePersistenceWorker",
                daemon=True,
            )
            self._worker.start()

    def enqueue_snapshot(self, item: RiskSnapshotWrite) -> None:
        """Queue a transition or periodic snapshot without blocking the inference thread."""
        with self._cond:
            if item.is_transition:
                if len(self._transition_snapshots) == self._transition_snapshots.maxlen:
                    self._coalesced_snapshots += 1
                self._transition_snapshots.append(item)
                self._immediate_flush_pending = True
            else:
                if self._latest_periodic_snapshot is not None:
                    self._coalesced_snapshots += 1
                self._latest_periodic_snapshot = item
            self._cond.notify_all()

    def enqueue_incident(self, item: IncidentWrite, *, immediate: bool = True) -> None:
        """Queue a safety/integrity incident upsert, coalescing duplicate IDs before flush."""
        with self._cond:
            replaced = False
            for idx, existing in enumerate(self._critical_queue):
                if (
                    isinstance(existing, IncidentWrite)
                    and existing.incident_identifier == item.incident_identifier
                ):
                    self._critical_queue[idx] = item
                    self._coalesced_incidents += 1
                    replaced = True
                    break
            if not replaced:
                self._critical_queue.append(item)
            if immediate:
                self._immediate_flush_pending = True
            self._cond.notify_all()

    def enqueue_alert_event(self, item: AlertEventWrite) -> None:
        """Queue a deduplicated alert lifecycle event."""
        with self._cond:
            self._critical_queue.append(item)
            self._immediate_flush_pending = True
            self._cond.notify_all()

    def enqueue_rest_record(self, item: RestRecordWrite) -> None:
        """Queue a rest recommendation lifecycle update."""
        with self._cond:
            self._critical_queue.append(item)
            self._immediate_flush_pending = True
            self._cond.notify_all()

    def enqueue_session_summary(self, item: SessionSummaryWrite) -> None:
        """Update latest session summary metrics for the next flush cycle."""
        with self._cond:
            self._latest_session_summary = item
            self._cond.notify_all()

    def flush_once(self) -> bool:
        """Synchronously flush all currently queued writes in a single transaction."""
        critical: list[Any] = []
        transitions: list[RiskSnapshotWrite] = []
        periodic: RiskSnapshotWrite | None = None
        summary: SessionSummaryWrite | None = None

        with self._cond:
            self._immediate_flush_pending = False
            while self._critical_queue:
                critical.append(self._critical_queue.popleft())
            while self._transition_snapshots:
                transitions.append(self._transition_snapshots.popleft())
            periodic = self._latest_periodic_snapshot
            self._latest_periodic_snapshot = None
            summary = self._latest_session_summary
            self._latest_session_summary = None

        snapshots = transitions + ([periodic] if periodic is not None else [])
        if not critical and not snapshots and summary is None:
            return True

        for attempt in range(self._max_retries):
            try:
                self._write_batch(critical, snapshots, summary)
                return True
            except (OperationalError, sqlite3.OperationalError) as exc:
                if "locked" in str(exc).lower() and attempt + 1 < self._max_retries:
                    time.sleep(self._retry_backoff_sec * (attempt + 1))
                    continue
                self._record_failure(critical, snapshots, summary, exc)
                return False
            except Exception as exc:
                self._record_failure(critical, snapshots, summary, exc)
                return False
        return False

    def _record_failure(
        self,
        critical: list[Any],
        snapshots: list[RiskSnapshotWrite],
        summary: SessionSummaryWrite | None,
        exc: Exception,
    ) -> None:
        with self._cond:
            # Re-queue critical items so nothing important is silently dropped on transient outage.
            for item in reversed(critical):
                if len(self._critical_queue) < self._max_queue_size * 2:
                    self._critical_queue.appendleft(item)
            if summary is not None and self._latest_session_summary is None:
                self._latest_session_summary = summary
            self._failed_batches += 1
            self._last_error = f"{type(exc).__name__}: {exc}"

    def _write_batch(
        self,
        critical: list[Any],
        snapshots: list[RiskSnapshotWrite],
        summary: SessionSummaryWrite | None,
    ) -> None:
        from backend.database.models.monitoring import (
            MonitoringSessionRecord,
            RestRecommendationRecord,
            RiskSnapshotRecord,
            SafetyIncidentRecord,
        )
        from sqlalchemy import select
        import json

        incident_pk_map: dict[str, int] = {}
        inc_written = 0
        evt_written = 0
        rest_written = 0
        snap_written = 0

        with self._db.session_scope() as db:
            for item in critical:
                if isinstance(item, IncidentWrite):
                    inc_pk = self._repo.upsert_incident(
                        db,
                        incident_identifier=item.incident_identifier,
                        session_id=item.session_id,
                        driver_pk=item.driver_pk,
                        category=item.category,
                        initial_severity=item.initial_severity,
                        max_severity=item.max_severity,
                        started_at=item.started_at,
                        ended_at=item.ended_at,
                        duration_seconds=item.duration_seconds,
                        initial_risk_score=item.initial_risk_score,
                        peak_risk_score=item.peak_risk_score,
                        supporting_risk_factors=item.supporting_risk_factors,
                        monitoring_availability=item.monitoring_availability,
                        escalation_count=item.escalation_count,
                        notification_count=item.notification_count,
                        acknowledged=item.acknowledged,
                        resolution_status=item.resolution_status,
                        resolution_reason=item.resolution_reason,
                        recommendation=item.recommendation,
                        is_integrity_incident=item.is_integrity_incident,
                    )
                    incident_pk_map[item.incident_identifier] = inc_pk
                    inc_written += 1

            for item in critical:
                if isinstance(item, AlertEventWrite):
                    inc_pk = None
                    if item.incident_identifier is not None:
                        inc_pk = incident_pk_map.get(item.incident_identifier)
                        if inc_pk is None:
                            inc_rec = db.scalar(
                                select(SafetyIncidentRecord.id).where(
                                    SafetyIncidentRecord.incident_identifier
                                    == item.incident_identifier
                                )
                            )
                            inc_pk = int(inc_rec) if inc_rec is not None else None
                    inserted = self._repo.insert_alert_event_if_absent(
                        db,
                        alert_identifier=item.alert_identifier,
                        session_id=item.session_id,
                        incident_pk=inc_pk,
                        category=item.category,
                        severity=item.severity,
                        event_type=item.event_type,
                        sequence_number=item.sequence_number,
                        message=item.message,
                        recommendation=item.recommendation,
                        observed_risk_score=item.observed_risk_score,
                        notification_status=item.notification_status,
                        occurred_at=item.occurred_at,
                    )
                    if inserted:
                        evt_written += 1
                elif isinstance(item, RestRecordWrite):
                    existing_rest = db.scalar(
                        select(RestRecommendationRecord)
                        .where(
                            RestRecommendationRecord.monitoring_session_id == item.session_id,
                            RestRecommendationRecord.driver_id == item.driver_pk,
                        )
                        .order_by(RestRecommendationRecord.id.desc())
                    )
                    same_cycle = existing_rest is not None and (
                        ensure_utc(existing_rest.recommended_at) == ensure_utc(item.recommended_at)
                        or (
                            item.recommendation_status == "rest_reported"
                            and existing_rest.recommendation_status
                            in ("recommended", "reassessment_required", "rest_reported")
                        )
                    )
                    if same_cycle and existing_rest is not None:
                        existing_rest.recommendation_reason = item.recommendation_reason
                        existing_rest.recommendation_status = item.recommendation_status
                        existing_rest.break_reported_at = (
                            item.break_reported_at or existing_rest.break_reported_at
                        )
                        existing_rest.reassessment_required_at = item.reassessment_required_at
                    else:
                        new_rest = RestRecommendationRecord(
                            monitoring_session_id=item.session_id,
                            driver_id=item.driver_pk,
                            recommendation_reason=item.recommendation_reason,
                            recommendation_status=item.recommendation_status,
                            recommended_at=item.recommended_at,
                            break_reported_at=item.break_reported_at,
                            reassessment_required_at=item.reassessment_required_at,
                        )
                        db.add(new_rest)
                        db.flush()
                    rest_written += 1

            for snap in snapshots:
                db.add(
                    RiskSnapshotRecord(
                        monitoring_session_id=snap.session_id,
                        observed_at=snap.observed_at,
                        risk_score=snap.risk_score,
                        risk_level=snap.risk_level,
                        monitoring_availability=snap.monitoring_availability,
                        is_partial_score=snap.is_partial_score,
                        fatigue_component_score=snap.fatigue_component_score,
                        attention_component_score=snap.attention_component_score,
                        phone_activity_component_score=snap.phone_activity_component_score,
                        risk_trend=snap.risk_trend,
                        dominant_risk_factors=json.dumps(list(snap.dominant_risk_factors)),
                    )
                )
                snap_written += 1

            if summary is not None:
                sess_rec = db.get(MonitoringSessionRecord, summary.session_id)
                if sess_rec is not None:
                    sess_rec.duration_seconds = summary.duration_seconds
                    sess_rec.average_risk_score = summary.average_risk_score
                    sess_rec.maximum_risk_score = summary.maximum_risk_score
                    sess_rec.valid_risk_observation_count = summary.valid_risk_observation_count
                    sess_rec.partial_risk_observation_count = summary.partial_risk_observation_count
                    sess_rec.low_risk_duration = summary.low_risk_duration
                    sess_rec.moderate_risk_duration = summary.moderate_risk_duration
                    sess_rec.high_risk_duration = summary.high_risk_duration
                    sess_rec.critical_risk_duration = summary.critical_risk_duration
                    sess_rec.partial_monitoring_duration = summary.partial_monitoring_duration
                    sess_rec.unavailable_monitoring_duration = summary.unavailable_monitoring_duration
                    sess_rec.total_incidents = summary.total_incidents
                    sess_rec.total_alerts = summary.total_alerts
                    sess_rec.rest_recommendation_count = summary.rest_recommendation_count

        with self._cond:
            self._write_batches += 1
            self._incidents_written += inc_written
            self._alert_events_written += evt_written
            self._rest_records_written += rest_written
            self._snapshots_written += snap_written

    def _has_pending_work_locked(self) -> bool:
        return bool(
            self._critical_queue
            or self._transition_snapshots
            or self._latest_periodic_snapshot is not None
            or self._latest_session_summary is not None
        )

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop_requested and not self._has_pending_work_locked():
                    self._cond.wait(timeout=self._batch_flush_sec)
                if self._stop_requested:
                    break
                # Coalesce routine periodic/duration updates until batch_flush_sec elapses
                # or an immediate safety transition/alert event arrives.
                if not self._immediate_flush_pending:
                    self._cond.wait(timeout=self._batch_flush_sec)
                if self._stop_requested:
                    break

            self.flush_once()

    def stop(self, timeout_sec: float = 5.0) -> PersistenceMetrics:
        """Stop worker thread cleanly and flush remaining records within timeout."""
        worker: threading.Thread | None = None
        with self._cond:
            self._stop_requested = True
            self._cond.notify_all()
            worker = self._worker

        if worker is not None and worker.is_alive():
            worker.join(timeout=max(0.2, timeout_sec))

        # Perform a final synchronous flush after worker exits.
        deadline = time.monotonic() + max(0.5, timeout_sec)
        while time.monotonic() < deadline:
            with self._cond:
                if not self._has_pending_work_locked():
                    break
            if not self.flush_once():
                break

        with self._cond:
            self._running = False
            if self._worker is worker and (worker is None or not worker.is_alive()):
                self._worker = None

        return self.get_metrics()

    def get_metrics(self) -> PersistenceMetrics:
        """Return a thread-safe snapshot of write counts, errors, and unflushed backlog."""
        with self._cond:
            return PersistenceMetrics(
                write_batches=self._write_batches,
                snapshots_written=self._snapshots_written,
                incidents_written=self._incidents_written,
                alert_events_written=self._alert_events_written,
                rest_records_written=self._rest_records_written,
                coalesced_snapshots=self._coalesced_snapshots,
                coalesced_incidents=self._coalesced_incidents,
                failed_batches=self._failed_batches,
                last_error=self._last_error,
                unflushed_critical_items=len(self._critical_queue),
                unflushed_snapshots=len(self._transition_snapshots)
                + (1 if self._latest_periodic_snapshot is not None else 0),
                worker_running=self._running
                and self._worker is not None
                and self._worker.is_alive(),
            )
