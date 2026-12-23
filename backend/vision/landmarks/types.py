"""Data types, statuses, and exceptions for facial landmark extraction."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class LandmarkError(RuntimeError):
    """Base exception for facial landmark extraction errors."""


class LandmarkModelLoadError(LandmarkError):
    """Raised when the Face Landmarker model is missing, invalid, or fails to load."""


class LandmarkStatus(StrEnum):
    """Outcome states for facial landmark extraction."""

    OK = "ok"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    INVALID_LANDMARKS = "invalid_landmarks"


@dataclass(frozen=True, slots=True)
class HeadOrientation:
    """Normalized head orientation metrics relative to face center."""

    yaw: float
    pitch: float
    roll: float


@dataclass(frozen=True, slots=True)
class FaceLandmarkFrame:
    """Extracted facial landmarks, eye/mouth coordinates, EAR, MAR, and head orientation."""

    landmarks: np.ndarray
    left_eye: np.ndarray
    right_eye: np.ndarray
    left_ear: float
    right_ear: float
    mean_ear: float
    head_orientation: HeadOrientation
    timestamp: float
    inference_ms: float
    mouth: np.ndarray | None = None
    mar: float = 0.0
    frame_size: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class LandmarkExtractionResult:
    """Structured result returned by FaceLandmarkService.extract()."""

    status: LandmarkStatus
    face_count: int
    data: FaceLandmarkFrame | None
    inference_ms: float
    message: str
