"""Data types, statuses, and exceptions for Phase 4.1 object detection."""

from dataclasses import dataclass
from enum import StrEnum


class ObjectDetectionError(RuntimeError):
    """Base exception for object detection errors."""


class ObjectDetectionModelError(ObjectDetectionError):
    """Raised when the YOLO ONNX model is missing, invalid, or incompatible."""


class DetectionStatus(StrEnum):
    """Availability and outcome states for object detection results."""

    DETECTED = "detected"
    NO_DETECTIONS = "no_detections"
    UNAVAILABLE = "unavailable"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class DetectedObject:
    """Single detected object in original image coordinates."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class ObjectDetectionResult:
    """Timestamped object detection inference result."""

    status: DetectionStatus
    detections: tuple[DetectedObject, ...]
    frame_id: int | None
    timestamp: float
    inference_ms: float
    available: bool
    message: str

    @property
    def phone_count(self) -> int:
        """Return number of detected target objects (mobile phones in Phase 4.1)."""
        return len(self.detections)
