"""Bounded in-memory tracking for active and historical safety incidents."""

from collections import deque
from dataclasses import dataclass

from backend.safety.alerts.types import (
    SEVERITY_RANK,
    AlertCategory,
    AlertLifecycleState,
    AlertSeverity,
    SafetyAlert,
    SafetyIncident,
)


@dataclass(slots=True)
class _ActiveIncidentRecord:
    incident_id: str
    driver_id: str
    session_id: str
    category: AlertCategory
    initial_severity: AlertSeverity
    max_severity: AlertSeverity
    lifecycle_state: AlertLifecycleState
    started_at: float
    updated_at: float
    initial_risk_score: float | None
    peak_risk_score: float | None
    escalation_count: int
    notification_count: int
    acknowledged: bool
    evidence: tuple[str, ...]
    recommendation: str
    is_integrity_incident: bool

    def to_snapshot(
        self,
        *,
        ended_at: float | None = None,
        resolution_reason: str = "",
    ) -> SafetyIncident:
        end_ref = ended_at if ended_at is not None else self.updated_at
        return SafetyIncident(
            incident_id=self.incident_id,
            driver_id=self.driver_id,
            session_id=self.session_id,
            category=self.category,
            initial_severity=self.initial_severity,
            max_severity=self.max_severity,
            lifecycle_state=self.lifecycle_state,
            started_at=self.started_at,
            updated_at=self.updated_at,
            ended_at=ended_at,
            duration_sec=max(0.0, end_ref - self.started_at),
            initial_risk_score=self.initial_risk_score,
            peak_risk_score=self.peak_risk_score,
            escalation_count=self.escalation_count,
            notification_count=self.notification_count,
            acknowledged=self.acknowledged,
            resolution_reason=resolution_reason,
            evidence=self.evidence,
            recommendation=self.recommendation,
            is_integrity_incident=self.is_integrity_incident,
        )


class SafetyIncidentTracker:
    """Tracks active and completed safety/integrity episodes without database coupling."""

    def __init__(self, *, max_records: int = 200) -> None:
        self._max_records = max(1, int(max_records))
        self._seq = 0
        self._active: dict[AlertCategory, _ActiveIncidentRecord] = {}
        self._history: deque[SafetyIncident] = deque(maxlen=self._max_records)

    def reset(self) -> None:
        """Reset active and historical incident records for a new session."""
        self._seq = 0
        self._active.clear()
        self._history.clear()

    def open_or_update(
        self,
        *,
        alert: SafetyAlert,
        driver_id: str,
        session_id: str,
    ) -> tuple[SafetyIncident, bool]:
        """Create a new active incident for the episode or update the existing one."""
        rec = self._active.get(alert.category)
        if rec is None:
            self._seq += 1
            rec = _ActiveIncidentRecord(
                incident_id=f"inc_{session_id}_{self._seq:04d}",
                driver_id=driver_id,
                session_id=session_id,
                category=alert.category,
                initial_severity=alert.severity,
                max_severity=alert.severity,
                lifecycle_state=alert.lifecycle_state,
                started_at=alert.created_at,
                updated_at=alert.updated_at,
                initial_risk_score=alert.risk_score,
                peak_risk_score=alert.risk_score,
                escalation_count=alert.escalation_count,
                notification_count=alert.notification_count,
                acknowledged=alert.acknowledged_at is not None,
                evidence=alert.evidence,
                recommendation=alert.recommendation,
                is_integrity_incident=alert.is_integrity_alert,
            )
            self._active[alert.category] = rec
            return rec.to_snapshot(), True

        if SEVERITY_RANK[alert.severity] > SEVERITY_RANK[rec.max_severity]:
            rec.max_severity = alert.severity
        if alert.risk_score is not None:
            if rec.peak_risk_score is None or alert.risk_score > rec.peak_risk_score:
                rec.peak_risk_score = alert.risk_score
        rec.lifecycle_state = alert.lifecycle_state
        rec.updated_at = alert.updated_at
        rec.escalation_count = alert.escalation_count
        rec.notification_count = alert.notification_count
        rec.acknowledged = rec.acknowledged or (alert.acknowledged_at is not None)
        if alert.evidence:
            rec.evidence = alert.evidence
        rec.recommendation = alert.recommendation
        return rec.to_snapshot(), False

    def close(
        self,
        *,
        category: AlertCategory,
        final_state: AlertLifecycleState,
        timestamp: float,
        reason: str,
    ) -> SafetyIncident | None:
        """Finalize an active incident and move it into bounded history."""
        rec = self._active.pop(category, None)
        if rec is None:
            return None
        rec.lifecycle_state = final_state
        rec.updated_at = timestamp
        snapshot = rec.to_snapshot(ended_at=timestamp, resolution_reason=reason)
        self._history.append(snapshot)
        return snapshot

    def active_incidents(self) -> tuple[SafetyIncident, ...]:
        """Return currently active incidents sorted most-recent first."""
        return tuple(
            rec.to_snapshot()
            for rec in sorted(self._active.values(), key=lambda r: r.started_at, reverse=True)
        )

    def recent_incidents(self, limit: int = 20) -> tuple[SafetyIncident, ...]:
        """Return bounded completed/resolved/expired incidents most-recent first."""
        items = list(self._history)
        items.reverse()
        return tuple(items[:limit])

    def all_history_count(self) -> int:
        return len(self._history)
