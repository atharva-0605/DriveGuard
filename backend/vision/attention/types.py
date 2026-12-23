"""Data types, states, and exceptions for Phase 3.2 attention monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from backend.vision.fatigue.types import FatigueAssessment
from backend.vision.landmarks import HeadOrientation

if TYPE_CHECKING:
    from backend.safety.alerts.types import AlertEngineAssessment
    from backend.safety.risk.types import RiskAssessment
    from backend.vision.activity.types import PhoneActivityAssessment
    from backend.vision.object_detection.types import ObjectDetectionResult


class AttentionError(RuntimeError):
    """Base exception for attention monitoring and calibration errors."""


class AttentionCalibrationError(AttentionError):
    """Raised when attention orientation calibration is corrupted or invalid."""


class HeadDirection(StrEnum):
    """Directional head orientation relative to calibrated neutral posture."""

    FORWARD = "forward"
    LOOKING_LEFT = "looking_left"
    LOOKING_RIGHT = "looking_right"
    LOOKING_UP = "looking_up"
    LOOKING_DOWN = "looking_down"
    HEAD_TILTED = "head_tilted"
    UNKNOWN = "unknown"


class PresenceStatus(StrEnum):
    """Camera-based face presence and tracking availability states."""

    VALID_SINGLE_FACE = "valid_single_face"
    TEMPORARY_LOSS = "temporary_loss"
    DRIVER_ABSENT = "driver_absent"
    MULTIPLE_FACES = "multiple_faces"
    INVALID_LANDMARKS = "invalid_landmarks"
    CAMERA_UNAVAILABLE = "camera_unavailable"


class AttentionState(StrEnum):
    """Explainable driver attention assessment states."""

    CALIBRATING = "calibrating"
    INSUFFICIENT_DATA = "insufficient_data"
    ATTENTIVE = "attentive"
    LOOKING_AWAY = "looking_away"
    SUSTAINED_LOOKING_AWAY = "sustained_looking_away"
    REPEATED_HEAD_NODDING = "repeated_head_nodding"
    DRIVER_ABSENT = "driver_absent"
    TRACKING_UNAVAILABLE = "tracking_unavailable"


@dataclass(frozen=True, slots=True)
class AttentionCalibrationProfile:
    """Personalized neutral head orientation baseline and measurement spread."""

    driver_id: str
    baseline_yaw: float
    baseline_pitch: float
    baseline_roll: float
    yaw_std: float
    pitch_std: float
    roll_std: float
    sample_count: int
    valid_duration_sec: float
    calibrated_at: str


@dataclass(frozen=True, slots=True)
class AttentionCalibrationProgress:
    """Status snapshot returned for each frame processed during orientation calibration."""

    accepted: bool
    completed: bool
    failed: bool
    sample_count: int
    target_samples: int
    valid_duration_sec: float
    target_duration_sec: float
    profile: AttentionCalibrationProfile | None
    message: str


@dataclass(frozen=True, slots=True)
class LookingAwayEvent:
    """Completed sustained looking-away episode."""

    direction: HeadDirection
    start_timestamp: float
    end_timestamp: float
    duration_sec: float


@dataclass(frozen=True, slots=True)
class DirectionalMetricsSnapshot:
    """Baseline-relative orientation deviations and looking-away tracking metrics."""

    direction: HeadDirection
    relative_yaw: float | None
    relative_pitch: float | None
    relative_roll_deg: float | None
    looking_away_active: bool
    sustained_looking_away: bool
    current_looking_away_sec: float
    looking_away_count: int
    looking_away_in_window: int


@dataclass(frozen=True, slots=True)
class HeadNodEvent:
    """Completed downward-then-neutral head nod event."""

    start_timestamp: float
    end_timestamp: float
    duration_sec: float
    peak_pitch_delta: float


@dataclass(frozen=True, slots=True)
class NodMetricsSnapshot:
    """Head nodding detector metrics."""

    nod_count: int
    nods_in_window: int
    smoothed_pitch_delta: float | None
    nod_in_progress: bool
    last_nod_duration_sec: float | None
    new_nod_event: HeadNodEvent | None
    recent_events: tuple[HeadNodEvent, ...]


@dataclass(frozen=True, slots=True)
class AbsenceEvent:
    """Completed sustained camera no-face event."""

    start_timestamp: float
    end_timestamp: float
    duration_sec: float


@dataclass(frozen=True, slots=True)
class PresenceMetricsSnapshot:
    """Driver face-presence and camera tracking availability metrics."""

    status: PresenceStatus
    face_count: int
    camera_available: bool
    current_absence_sec: float
    absence_count: int


@dataclass(frozen=True, slots=True)
class AttentionAssessment:
    """Structured result emitted by AttentionMonitoringService."""

    state: AttentionState
    timestamp: float
    driver_id: str | None
    calibrated: bool
    tracking_valid: bool
    direction: HeadDirection
    relative_orientation: HeadOrientation | None
    directional_metrics: DirectionalMetricsSnapshot | None
    nod_metrics: NodMetricsSnapshot | None
    presence_metrics: PresenceMetricsSnapshot | None
    calibration_progress: AttentionCalibrationProgress | None
    contributing_reasons: tuple[str, ...]
    inference_ms: float
    message: str


@dataclass(frozen=True, slots=True)
class CombinedMonitoringResult:
    """Unified single-inference monitoring result combining fatigue, attention, and objects."""

    timestamp: float
    driver_id: str
    tracking_valid: bool
    fatigue: FatigueAssessment
    attention: AttentionAssessment
    inference_ms: float
    object_detection: ObjectDetectionResult | None = None
    phone_activity: PhoneActivityAssessment | None = None
    risk: RiskAssessment | None = None
    alerts: AlertEngineAssessment | None = None
