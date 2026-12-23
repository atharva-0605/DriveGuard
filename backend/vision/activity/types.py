"""Data types, states, and subtypes for Phase 4.2 phone activity estimation."""

from dataclasses import dataclass
from enum import StrEnum

from backend.vision.object_detection.types import DetectedObject


class PhoneActivityState(StrEnum):
    """Conservative, evidence-based phone activity assessment states."""

    NO_PHONE_DETECTED = "no_phone_detected"
    PHONE_PRESENT = "phone_present"
    POSSIBLE_PHONE_USAGE = "possible_phone_usage"
    SUSTAINED_SUSPECTED_USAGE = "sustained_suspected_usage"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    TRACKING_UNAVAILABLE = "tracking_unavailable"


class PhoneActivitySubtype(StrEnum):
    """Spatial interaction subtype for associated phone detections."""

    NONE = "none"
    NEAR_EAR = "near_ear"
    LOWER_FACE_INTERACTION = "lower_face_interaction"
    AMBIGUOUS_INTERACTION = "ambiguous_interaction"


class SpatialZone(StrEnum):
    """Driver-relative spatial zones derived from facial landmarks."""

    LEFT_EAR_SIDE = "left_ear_side"
    RIGHT_EAR_SIDE = "right_ear_side"
    NEAR_FACE = "near_face"
    LOWER_FACE_INTERACTION = "lower_face_interaction"
    LOWER_APPROX_INTERACTION = "lower_approx_interaction"
    OUTSIDE_DRIVER_REGION = "outside_driver_region"


@dataclass(frozen=True, slots=True)
class DriverInteractionRegions:
    """Driver-relative bounding boxes in original unflipped frame coordinates."""

    face_bbox: tuple[int, int, int, int]
    face_width: float
    face_height: float
    left_ear_region: tuple[int, int, int, int]
    right_ear_region: tuple[int, int, int, int]
    near_face_region: tuple[int, int, int, int]
    lower_face_region: tuple[int, int, int, int]
    lower_approx_region: tuple[int, int, int, int] | None


@dataclass(frozen=True, slots=True)
class SpatialAssociation:
    """Normalized spatial relationship between one detected phone and driver regions."""

    zone: SpatialZone
    subtype: PhoneActivitySubtype
    normalized_distance_to_face: float
    normalized_distance_to_ear: float
    normalized_distance_to_lower_face: float
    ear_overlap_ratio: float
    near_face_overlap_ratio: float
    lower_region_overlap_ratio: float
    is_associated: bool


@dataclass(frozen=True, slots=True)
class TrackedPhoneEvidence:
    """Per-track movement and spatial evidence summary."""

    track_id: int
    detection: DetectedObject
    spatial: SpatialAssociation
    observation_count: int
    age_sec: float
    step_displacement_norm: float
    path_length_norm: float
    is_moving: bool
    heuristic_evidence_score: float


@dataclass(frozen=True, slots=True)
class ActivityEvent:
    """Completed sustained suspected phone activity episode."""

    track_id: int
    subtype: PhoneActivitySubtype
    start_timestamp: float
    end_timestamp: float
    duration_sec: float


@dataclass(frozen=True, slots=True)
class PhoneActivityAssessment:
    """Structured output returned by PhoneActivityMonitoringService."""

    timestamp: float
    state: PhoneActivityState
    subtype: PhoneActivitySubtype
    associated_track_id: int | None
    detection_confidence: float | None
    spatial_association: SpatialAssociation | None
    regions: DriverInteractionRegions | None
    supporting_evidence: tuple[str, ...]
    heuristic_evidence_score: float
    current_activity_duration_sec: float
    activity_event_count: int
    activities_in_window: int
    observation_fresh: bool
    tracking_available: bool
    reasons: tuple[str, ...]
    message: str
