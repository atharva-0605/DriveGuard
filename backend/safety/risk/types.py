"""Structured risk assessment types, levels, availability states, and trends."""

from dataclasses import dataclass
from enum import StrEnum


class RiskLevel(StrEnum):
    """Prototype heuristic risk severity levels."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class MonitoringAvailability(StrEnum):
    """Monitoring coverage and calibration availability states."""

    AVAILABLE = "available"
    PARTIAL_MONITORING = "partial_monitoring"
    CALIBRATING = "calibrating"
    INSUFFICIENT_DATA = "insufficient_data"
    MONITORING_UNAVAILABLE = "monitoring_unavailable"


class RiskTrend(StrEnum):
    """Short-horizon temporal trend of valid risk scores."""

    RISING = "rising"
    STABLE = "stable"
    FALLING = "falling"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ComponentRiskScore:
    """Normalized 0-100 risk score and metadata for a single monitoring component."""

    name: str
    available: bool
    fresh: bool
    raw_score: float | None
    weight: float
    weighted_contribution: float | None
    status_label: str
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RiskEvent:
    """Recorded severe or notable risk-contributing event within the session."""

    timestamp: float
    event_type: str
    level: RiskLevel
    description: str


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    """Explainable multi-signal heuristic risk assessment output."""

    driver_id: str
    session_id: str
    timestamp: float
    risk_score: float | None
    is_partial_score: bool
    risk_level: RiskLevel | None
    availability: MonitoringAvailability
    fatigue_risk: ComponentRiskScore
    attention_risk: ComponentRiskScore
    phone_activity_risk: ComponentRiskScore
    unavailable_components: tuple[str, ...]
    applied_severity_overrides: tuple[str, ...]
    interaction_adjustments: tuple[str, ...
    ]
    interaction_bonus: float
    dominant_risk_factors: tuple[str, ...]
    risk_trend: RiskTrend
    current_level_duration_sec: float
    recent_risk_events: tuple[RiskEvent, ...]
    monitoring_integrity_conditions: tuple[str, ...]
    reasons: tuple[str, ...]
    inference_ms: float
    message: str
