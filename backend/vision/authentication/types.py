"""Data types, statuses, and exceptions for facial authentication."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class AuthenticationError(RuntimeError):
    """Base exception for facial authentication errors."""


class ModelLoadError(AuthenticationError):
    """Raised when a required ONNX model is missing, invalid, or fails to load."""


class ProfileExistsError(AuthenticationError):
    """Raised when registering a driver ID that already exists without overwrite."""


class ProfileNotFoundError(AuthenticationError):
    """Raised when a requested driver profile does not exist."""


class InvalidProfileError(AuthenticationError):
    """Raised when stored profile data or biometric embeddings are invalid."""


class RecognitionStatus(StrEnum):
    """Outcome states for a single recognition evaluation."""

    MATCHED = "matched"
    CANDIDATE = "candidate"
    UNKNOWN = "unknown"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    LOW_QUALITY = "low_quality"
    NO_PROFILES = "no_profiles"
    MODEL_UNAVAILABLE = "model_unavailable"


@dataclass(frozen=True, slots=True)
class FaceDetectionResult:
    """Detected face bounding box, 5-point landmarks, and raw YuNet row."""

    bbox: tuple[int, int, int, int]
    landmarks: tuple[tuple[float, float], ...]
    confidence: float
    raw_detection: np.ndarray


@dataclass(frozen=True, slots=True)
class FaceQualityReport:
    """Basic spatial, blur, and lighting quality check for a detected face."""

    passed: bool
    face_width: int
    face_height: int
    blur_variance: float
    mean_brightness: float
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class DriverProfile:
    """Persistent driver profile containing normalized facial embeddings only."""

    driver_id: str
    display_name: str
    embeddings: tuple[np.ndarray, ...]
    centroid: np.ndarray
    created_at: str
    updated_at: str
    sample_count: int
    consent_confirmed: bool


@dataclass(frozen=True, slots=True)
class DriverSummary:
    """Lightweight driver metadata summary without raw embedding vectors."""

    driver_id: str
    display_name: str
    sample_count: int
    created_at: str
    updated_at: str
    consent_confirmed: bool


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    """Identity-matching result returned by FaceRecognitionService."""

    status: RecognitionStatus
    driver_id: str | None
    display_name: str | None
    similarity: float | None
    detection: FaceDetectionResult | None
    quality: FaceQualityReport | None
    face_count: int
    consistent_hits: int
    required_hits: int
    inference_ms: float
    message: str


@dataclass(frozen=True, slots=True)
class EnrollmentStepResult:
    """Progress update produced for each frame processed during enrollment."""

    accepted: bool
    completed: bool
    captured_samples: int
    target_samples: int
    detection: FaceDetectionResult | None
    quality: FaceQualityReport | None
    message: str
