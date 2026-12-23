"""Reusable MediaPipe facial landmark service and geometry helpers."""

from .geometry import (
    INNER_MOUTH_INDICES,
    LEFT_EYE_INDICES,
    MOUTH_INDICES,
    RIGHT_EYE_INDICES,
    compute_ear,
    compute_mar,
    estimate_head_orientation,
    extract_eye_coordinates,
    extract_mouth_coordinates,
    validate_landmarks_array,
)
from .service import FaceLandmarkService
from .types import (
    FaceLandmarkFrame,
    HeadOrientation,
    LandmarkError,
    LandmarkExtractionResult,
    LandmarkModelLoadError,
    LandmarkStatus,
)

__all__ = [
    "FaceLandmarkFrame",
    "FaceLandmarkService",
    "HeadOrientation",
    "INNER_MOUTH_INDICES",
    "LEFT_EYE_INDICES",
    "LandmarkError",
    "LandmarkExtractionResult",
    "LandmarkModelLoadError",
    "LandmarkStatus",
    "MOUTH_INDICES",
    "RIGHT_EYE_INDICES",
    "compute_ear",
    "compute_mar",
    "estimate_head_orientation",
    "extract_eye_coordinates",
    "extract_mouth_coordinates",
    "validate_landmarks_array",
]
