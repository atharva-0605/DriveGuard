"""Data types, states, and exceptions for Phase 3.1 fatigue detection."""

from dataclasses import dataclass
from enum import StrEnum


class FatigueError(RuntimeError):
    """Base exception for fatigue detection and calibration errors."""


class CalibrationError(FatigueError):
    """Raised when driver calibration is missing, invalid, or unreliable."""


class EyeState(StrEnum):
    """Instantaneous eye closure state derived from EAR hysteresis."""

    OPEN = "open"
    CLOSED = "closed"
    PROLONGED_CLOSURE = "prolonged_closure"
    UNKNOWN = "unknown"


class YawnState(StrEnum):
    """Instantaneous mouth/yawn state derived from MAR temporal hysteresis."""

    CLOSED = "closed"
    OPENING = "opening"
    YAWNING = "yawning"
    UNKNOWN = "unknown"


class FatigueState(StrEnum):
    """Explainable heuristic fatigue assessment states."""

    CALIBRATING = "calibrating"
    INSUFFICIENT_DATA = "insufficient_data"
    NORMAL = "normal"
    ELEVATED_FATIGUE = "elevated_fatigue"
    HIGH_FATIGUE = "high_fatigue"
    TRACKING_UNAVAILABLE = "tracking_unavailable"


@dataclass(frozen=True, slots=True)
class DriverCalibrationProfile:
    """Personalized baseline measurements and derived heuristic thresholds."""

    driver_id: str
    baseline_ear: float
    baseline_mar: float
    ear_std: float
    mar_std: float
    ear_close_threshold: float
    ear_open_threshold: float
    mar_yawn_threshold: float
    mar_yawn_release_threshold: float
    sample_count: int
    valid_duration_sec: float
    calibrated_at: str


@dataclass(frozen=True, slots=True)
class CalibrationProgress:
    """Status snapshot returned for each frame processed during guided calibration."""

    accepted: bool
    completed: bool
    failed: bool
    sample_count: int
    target_samples: int
    valid_duration_sec: float
    target_duration_sec: float
    profile: DriverCalibrationProfile | None
    message: str


@dataclass(frozen=True, slots=True)
class BlinkEvent:
    """Completed normal blink event."""

    timestamp: float
    duration_sec: float


@dataclass(frozen=True, slots=True)
class EyeMetricsSnapshot:
    """Current eye state, blink tracking, and closure duration metrics."""

    state: EyeState
    ear: float | None
    blink_count: int
    blinks_per_min: float
    avg_blink_duration_sec: float
    last_blink_duration_sec: float | None
    current_closure_duration_sec: float
    prolonged_closure_active: bool
    prolonged_closure_count: int
    new_blink_event: BlinkEvent | None
    completed_closure_duration_sec: float | None
    recent_prolonged_closure_count: int = 0
    valid_open_since_prolonged_sec: float = 0.0


@dataclass(frozen=True, slots=True)
class YawnEvent:
    """Completed sustained yawn event."""

    start_timestamp: float
    end_timestamp: float
    duration_sec: float
    peak_mar: float


@dataclass(frozen=True, slots=True)
class YawnMetricsSnapshot:
    """Current mouth state and rolling yawn tracking metrics."""

    state: YawnState
    mar: float | None
    yawn_count: int
    yawns_in_window: int
    is_yawning: bool
    current_open_duration_sec: float
    last_yawn_duration_sec: float | None
    valid_quiet_since_yawn_sec: float = 0.0


@dataclass(frozen=True, slots=True)
class PerclosSnapshot:
    """Rolling time-weighted sustained eye-closure metric (PERCLOS-style)."""

    value: float
    window_sec: float
    valid_observation_sec: float
    sustained_closed_sec: float
    observation_coverage: float
    sufficient_data: bool
    recent_value: float | None = None


@dataclass(frozen=True, slots=True)
class FatigueAssessment:
    """Structured output of FatigueMonitoringService for each evaluated frame."""

    state: FatigueState
    timestamp: float
    driver_id: str | None
    calibrated: bool
    tracking_valid: bool
    ear: float | None
    mar: float | None
    eye_metrics: EyeMetricsSnapshot | None
    yawn_metrics: YawnMetricsSnapshot | None
    perclos: PerclosSnapshot | None
    calibration_progress: CalibrationProgress | None
    contributing_reasons: tuple[str, ...]
    inference_ms: float
    message: str
