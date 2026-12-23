"""Reusable MediaPipe Face Landmarker service for SafeDrive Cockpit 2.0."""

from pathlib import Path
import time
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.camera import CameraPipeline, FrameSampler
from backend.vision.landmarks.geometry import (
    INNER_MOUTH_INDICES,
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    compute_ear,
    compute_mar,
    estimate_head_orientation,
    extract_eye_coordinates,
    extract_mouth_coordinates,
    validate_landmarks_array,
)
from backend.vision.landmarks.types import (
    FaceLandmarkFrame,
    LandmarkExtractionResult,
    LandmarkModelLoadError,
    LandmarkStatus,
)


class FaceLandmarkService:
    """CPU-friendly facial landmark extractor backed by MediaPipe Face Landmarker."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        num_faces: int = 2,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        settings: Settings | None = None,
        landmarker_handle: Any | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self.model_path = (model_path or app_settings.face_landmarker_model_path).resolve()

        if landmarker_handle is not None:
            self._landmarker = landmarker_handle
            return

        if not self.model_path.is_file():
            raise LandmarkModelLoadError(
                f"Face Landmarker model not found at {self.model_path}. "
                "Run `python scripts/download_models.py` first."
            )
        if self.model_path.stat().st_size < 1024:
            raise LandmarkModelLoadError(
                f"Face Landmarker model at {self.model_path} is too small to be valid."
            )

        try:
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=self.model_path.read_bytes()),
                running_mode=RunningMode.IMAGE,
                num_faces=num_faces,
                min_face_detection_confidence=min_face_detection_confidence,
                min_face_presence_confidence=min_face_presence_confidence,
            )
            self._landmarker = FaceLandmarker.create_from_options(options)
        except Exception as exc:
            raise LandmarkModelLoadError(
                f"Failed to load Face Landmarker from {self.model_path}: {exc}"
            ) from exc

        if self._landmarker is None:
            raise LandmarkModelLoadError(
                f"MediaPipe returned None for Face Landmarker at {self.model_path}."
            )

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def __enter__(self) -> "FaceLandmarkService":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def extract(
        self,
        frame: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> LandmarkExtractionResult:
        """Extract single-face landmarks, EAR, and head orientation without modifying frame."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a non-empty 3-channel BGR image array.")
        if self._landmarker is None:
            raise LandmarkModelLoadError("FaceLandmarkService has been closed.")

        t0 = time.monotonic()
        obs_timestamp = t0 if timestamp is None else timestamp

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        raw_result = self._landmarker.detect(mp_image)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        faces = getattr(raw_result, "face_landmarks", None) or []
        if len(faces) == 0:
            return LandmarkExtractionResult(
                status=LandmarkStatus.NO_FACE,
                face_count=0,
                data=None,
                inference_ms=elapsed_ms,
                message="No facial landmarks detected.",
            )

        if len(faces) > 1:
            return LandmarkExtractionResult(
                status=LandmarkStatus.MULTIPLE_FACES,
                face_count=len(faces),
                data=None,
                inference_ms=elapsed_ms,
                message=f"Multiple faces detected ({len(faces)}); single driver required.",
            )

        try:
            frame_h, frame_w = frame.shape[:2]
            frame_size = (frame_w, frame_h)
            coords = np.asarray(
                [[lm.x, lm.y, getattr(lm, "z", 0.0)] for lm in faces[0]],
                dtype=np.float32,
            )
            coords = validate_landmarks_array(coords)
            right_eye = extract_eye_coordinates(coords, RIGHT_EYE_INDICES, frame_size=frame_size)
            left_eye = extract_eye_coordinates(coords, LEFT_EYE_INDICES, frame_size=frame_size)
            mouth = extract_mouth_coordinates(coords, INNER_MOUTH_INDICES, frame_size=frame_size)
            right_ear = compute_ear(right_eye)
            left_ear = compute_ear(left_eye)
            mean_ear = round((left_ear + right_ear) * 0.5, 4)
            mar = compute_mar(mouth)
            head_orientation = estimate_head_orientation(coords, frame_size=frame_size)
        except ValueError as exc:
            return LandmarkExtractionResult(
                status=LandmarkStatus.INVALID_LANDMARKS,
                face_count=1,
                data=None,
                inference_ms=elapsed_ms,
                message=f"Invalid facial landmarks: {exc}",
            )

        return LandmarkExtractionResult(
            status=LandmarkStatus.OK,
            face_count=1,
            data=FaceLandmarkFrame(
                landmarks=coords,
                left_eye=left_eye,
                right_eye=right_eye,
                left_ear=left_ear,
                right_ear=right_ear,
                mean_ear=mean_ear,
                head_orientation=head_orientation,
                timestamp=obs_timestamp,
                inference_ms=elapsed_ms,
                mouth=mouth,
                mar=mar,
                frame_size=frame_size,
            ),
            inference_ms=elapsed_ms,
            message="Landmarks extracted successfully.",
        )

    def extract_sampled(
        self,
        pipeline: CameraPipeline,
        sampler: FrameSampler,
    ) -> LandmarkExtractionResult | None:
        """Fetch a sampled frame from CameraPipeline and run landmark extraction if selected."""
        packet = sampler.next_frame(pipeline, copy=False)
        if packet is None:
            return None
        return self.extract(packet.frame, timestamp=packet.timestamp)
