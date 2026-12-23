"""Structured alert types, lifecycle states, incidents, and rest recommendation snapshots."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from backend.safety.risk.types import RiskLevel


class AlertCategory(StrEnum):
    """Context-aware driver assistance and monitoring integrity alert categories."""

    ELEVATED_FATIGUE = "elevated_fatigue"
    PROLONGED_EYE_CLOSURE = "prolonged_eye_closure"
    HIGH_FATIGUE = "high_fatigue"
    SUSTAINED_LOOKING_AWAY = "sustained_looking_away"
    REPEATED_HEAD_NODDING = "repeated_head_nodding"
    SUSPECTED_PHONE_USAGE = "suspected_phone_usage"
    MULTIPLE_SEVERE_INDICATORS = "multiple_severe_indicators"
    DRIVER_NOT_VISIBLE = "driver_not_visible"
    MONITORING_DEGRADED = "monitoring_degraded"
    MONITORING_UNAVAILABLE = "monitoring_unavailable"
    REST_RECOMMENDED = "rest_recommended"


class AlertSeverity(StrEnum):
    """Alert urgency severity kept separate from the underlying numeric risk level."""

    INFO = "info"
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_RANK: dict[AlertSeverity, int] = {
    AlertSeverity.INFO: 0,
    AlertSeverity.WARNING: 1,
    AlertSeverity.HIGH: 2,
    AlertSeverity.CRITICAL: 3,
}


class AlertLifecycleState(StrEnum):
    """Lifecycle states for safety alerts and tracked safety incidents."""

    ACTIVE = "active"
    ESCALATED = "escalated"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    EXPIRED = "expired"


class RestRecommendationState(StrEnum):
    """Advisory rest-break tracking states (not fitness-to-drive certification)."""

    NOT_RECOMMENDED = "not_recommended"
    RECOMMENDED = "recommended"
    REST_REPORTED = "rest_reported"
    REASSESSMENT_REQUIRED = "reassessment_required"


@dataclass(frozen=True, slots=True)
class SafetyAlert:
    """Immutable snapshot of an active or historical safety/integrity alert."""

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
    escalation_count: int = 0
    notification_count: int = 1
    acknowledged_at: float | None = None
    resolved_at: float | None = None
    resolution_reason: str = ""
    risk_score: float | None = None
    risk_level: RiskLevel | None = None
    evidence: tuple[str, ...] = ()
    is_integrity_alert: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize alert details for downstream logging, API, or database integration."""
        return {
            "alert_id": self.alert_id,
            "category": self.category.value,
            "severity": self.severity.value,
            "lifecycle_state": self.lifecycle_state.value,
            "title": self.title,
            "message": self.message,
            "recommendation": self.recommendation,
            "created_at": round(self.created_at, 4),
            "updated_at": round(self.updated_at, 4),
            "last_notified_at": round(self.last_notified_at, 4),
            "escalation_count": self.escalation_count,
            "notification_count": self.notification_count,
            "acknowledged_at": round(self.acknowledged_at, 4) if self.acknowledged_at is not None else None,
            "resolved_at": round(self.resolved_at, 4) if self.resolved_at is not None else None,
            "resolution_reason": self.resolution_reason,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level.value if self.risk_level is not None else None,
            "evidence": list(self.evidence),
            "is_integrity_alert": self.is_integrity_alert,
        }


@dataclass(frozen=True, slots=True)
class SafetyIncident:
    """Structured safety incident summary bounded per monitoring episode."""

    incident_id: str
    driver_id: str
    session_id: str
    category: AlertCategory
    initial_severity: AlertSeverity
    max_severity: AlertSeverity
    lifecycle_state: AlertLifecycleState
    started_at: float
    updated_at: float
    ended_at: float | None
    duration_sec: float
    initial_risk_score: float | None
    peak_risk_score: float | None
    escalation_count: int
    notification_count: int
    acknowledged: bool
    resolution_reason: str
    evidence: tuple[str, ...]
    recommendation: str
    is_integrity_incident: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize incident record cleanly without database coupling."""
        return {
            "incident_id": self.incident_id,
            "driver_id": self.driver_id,
            "session_id": self.session_id,
            "category": self.category.value,
            "initial_severity": self.initial_severity.value,
            "max_severity": self.max_severity.value,
            "lifecycle_state": self.lifecycle_state.value,
            "started_at": round(self.started_at, 4),
            "updated_at": round(self.updated_at, 4),
            "ended_at": round(self.ended_at, 4) if self.ended_at is not None else None,
            "duration_sec": round(self.duration_sec, 3),
            "initial_risk_score": self.initial_risk_score,
            "peak_risk_score": self.peak_risk_score,
            "escalation_count": self.escalation_count,
            "notification_count": self.notification_count,
            "acknowledged": self.acknowledged,
            "resolution_reason": self.resolution_reason,
            "evidence": list(self.evidence),
            "recommendation": self.recommendation,
            "is_integrity_incident": self.is_integrity_incident,
        }


@dataclass(frozen=True, slots=True)
class RestRecommendationSnapshot:
    """Advisory rest recommendation status and supporting prototype indicators."""

    state: RestRecommendationState
    active: bool
    recommended_at: float | None
    last_break_reported_at: float | None
    high_fatigue_continuous_sec: float
    prolonged_closure_events_recent: int
    fatigue_incidents_recent: int
    reasons: tuple[str, ...]
    message: str
    disclaimer: str = (
        "Advisory rest prompt only; self-reported breaks do not verify fitness to drive."
    )
    continuous_unsafe_sec: float = 0.0
    intervention_active: bool = False
    intervention_episode_id: int = 0
    intervention_triggers: tuple[str, ...] = ()
    fatigue_unsafe_sec: float = 0.0
    attention_unsafe_sec: float = 0.0
    phone_unsafe_sec: float = 0.0


@dataclass(frozen=True, slots=True)
class AudioNotificationEvent:
    """Record of an audible notification attempt or queue decision."""

    timestamp: float
    severity: AlertSeverity
    category: AlertCategory
    alert_id: str
    pattern_name: str
    queued: bool
    played: bool
    reason: str


@dataclass(frozen=True, slots=True)
class AlertEngineAssessment:
    """Structured output of IntelligentSafetyAlertService per monitoring update."""

    driver_id: str
    session_id: str
    timestamp: float
    primary_alert: SafetyAlert | None
    active_alerts: tuple[SafetyAlert, ...]
    recent_alerts: tuple[SafetyAlert, ...]
    active_incidents: tuple[SafetyIncident, ...]
    recent_incidents: tuple[SafetyIncident, ...]
    rest_recommendation: RestRecommendationSnapshot
    audio_enabled: bool
    audio_muted: bool
    audio_available: bool
    last_audio_event: AudioNotificationEvent | None
    suppressed_duplicate_count: int
    total_unique_alerts: int
    total_escalations: int
    total_audio_played: int
    inference_ms: float
    message: str
    buzzer_active: bool = False
    buzzer_pattern: str | None = None
    buzzer_category: str | None = None
