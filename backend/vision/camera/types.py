"""Data types, status constants, and exceptions for the camera pipeline."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class CameraStatus(StrEnum):
    """Lifecycle and health states for the camera pipeline."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    RETRYING = "retrying"
    DISCONNECTED = "disconnected"
    ERROR = "error"
    STOPPED = "stopped"


class CameraError(RuntimeError):
    """Base exception for camera pipeline failures."""


class CameraUnavailableError(CameraError):
    """Raised when the configured camera cannot be opened or accessed."""


class CameraAlreadyActiveError(CameraError):
    """Raised when attempting to start a duplicate pipeline on an active camera."""


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Immutable container for the latest captured frame and its metadata."""

    frame: np.ndarray
    frame_id: int
    timestamp: float
    width: int
    height: int
    acquisition_ms: float


@dataclass(frozen=True, slots=True)
class CameraMetrics:
    """Snapshot of camera status, negotiated properties, and runtime performance."""

    status: CameraStatus
    camera_index: int
    requested_resolution: tuple[int, int]
    actual_resolution: tuple[int, int] | None
    target_preview_fps: int
    capture_fps: float
    preview_fps: float
    avg_acquisition_ms: float
    last_acquisition_ms: float
    frame_age_ms: float | None
    frames_captured: int
    failed_reads: int
    last_error: str | None
