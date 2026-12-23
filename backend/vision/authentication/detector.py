"""YuNet-based face detection and basic face quality assessment."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.authentication.types import (
    FaceDetectionResult,
    FaceQualityReport,
    ModelLoadError,
)


def _validate_model_file(model_path: Path, model_label: str) -> None:
    if not model_path.is_file():
        raise ModelLoadError(
            f"{model_label} model not found at {model_path}. "
            "Run `python scripts/download_models.py` first."
        )
    if model_path.stat().st_size < 1024:
        raise ModelLoadError(
            f"{model_label} model at {model_path} is too small to be a valid ONNX binary."
        )


class YuNetFaceDetector:
    """CPU-friendly face detector and quality checker backed by OpenCV FaceDetectorYN."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        score_threshold: float | None = None,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        min_size_px: int | None = None,
        min_blur_variance: float | None = None,
        min_brightness: float | None = None,
        max_brightness: float | None = None,
        settings: Settings | None = None,
        detector_handle: Any | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self.model_path = (model_path or app_settings.yunet_model_path).resolve()
        self.score_threshold = (
            app_settings.face_detection_threshold if score_threshold is None else score_threshold
        )
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.min_size_px = app_settings.face_min_size_px if min_size_px is None else min_size_px
        self.min_blur_variance = (
            app_settings.face_min_blur_variance if min_blur_variance is None else min_blur_variance
        )
        self.min_brightness = (
            app_settings.face_min_brightness if min_brightness is None else min_brightness
        )
        self.max_brightness = (
            app_settings.face_max_brightness if max_brightness is None else max_brightness
        )
        self._input_size: tuple[int, int] | None = None

        if detector_handle is not None:
            self._detector = detector_handle
            return

        _validate_model_file(self.model_path, "YuNet")
        try:
            self._detector = cv2.FaceDetectorYN.create(
                model=str(self.model_path),
                config="",
                input_size=(app_settings.frame_width, app_settings.frame_height),
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k,
            )
            self._input_size = (app_settings.frame_width, app_settings.frame_height)
        except Exception as exc:
            raise ModelLoadError(f"Failed to load YuNet model from {self.model_path}: {exc}") from exc

        if self._detector is None:
            raise ModelLoadError(f"OpenCV returned None for YuNet model at {self.model_path}.")

    def detect(self, frame: np.ndarray) -> list[FaceDetectionResult]:
        """Detect faces and 5-point facial landmarks without modifying frame."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a non-empty 3-channel BGR image array.")

        height, width = frame.shape[:2]
        if self._input_size != (width, height):
            self._detector.setInputSize((width, height))
            self._input_size = (width, height)

        _, raw_faces = self._detector.detect(frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[FaceDetectionResult] = []
        for row in raw_faces:
            x, y, w, h = (int(round(row[0])), int(round(row[1])), int(round(row[2])), int(round(row[3])))
            landmarks = (
                (float(row[4]), float(row[5])),
                (float(row[6]), float(row[7])),
                (float(row[8]), float(row[9])),
                (float(row[10]), float(row[11])),
                (float(row[12]), float(row[13])),
            )
            confidence = float(row[14])
            results.append(
                FaceDetectionResult(
                    bbox=(x, y, w, h),
                    landmarks=landmarks,
                    confidence=confidence,
                    raw_detection=np.array(row, dtype=np.float32, copy=True),
                )
            )

        results.sort(key=lambda item: item.confidence, reverse=True)
        return results

    def assess_quality(self, frame: np.ndarray, detection: FaceDetectionResult) -> FaceQualityReport:
        """Evaluate face size, sharpness, and lighting quality for a detected face."""
        frame_h, frame_w = frame.shape[:2]
        x, y, w, h = detection.bbox
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + w)
        y2 = min(frame_h, y + h)

        clipped_w = x2 - x1
        clipped_h = y2 - y1
        if clipped_w <= 0 or clipped_h <= 0:
            return FaceQualityReport(
                passed=False,
                face_width=0,
                face_height=0,
                blur_variance=0.0,
                mean_brightness=0.0,
                reason="Face region lies outside the frame.",
            )

        if clipped_w < self.min_size_px or clipped_h < self.min_size_px:
            return FaceQualityReport(
                passed=False,
                face_width=clipped_w,
                face_height=clipped_h,
                blur_variance=0.0,
                mean_brightness=0.0,
                reason=f"Face too small ({clipped_w}x{clipped_h} < {self.min_size_px}px).",
            )

        gray_roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
        brightness = float(gray_roi.mean())

        if blur_var < self.min_blur_variance:
            return FaceQualityReport(
                passed=False,
                face_width=clipped_w,
                face_height=clipped_h,
                blur_variance=round(blur_var, 2),
                mean_brightness=round(brightness, 2),
                reason=f"Face too blurry (sharpness {blur_var:.1f} < {self.min_blur_variance:.1f}).",
            )

        if brightness < self.min_brightness:
            return FaceQualityReport(
                passed=False,
                face_width=clipped_w,
                face_height=clipped_h,
                blur_variance=round(blur_var, 2),
                mean_brightness=round(brightness, 2),
                reason=f"Lighting too dark ({brightness:.1f} < {self.min_brightness:.1f}).",
            )

        if brightness > self.max_brightness:
            return FaceQualityReport(
                passed=False,
                face_width=clipped_w,
                face_height=clipped_h,
                blur_variance=round(blur_var, 2),
                mean_brightness=round(brightness, 2),
                reason=f"Lighting too bright ({brightness:.1f} > {self.max_brightness:.1f}).",
            )

        return FaceQualityReport(
            passed=True,
            face_width=clipped_w,
            face_height=clipped_h,
            blur_variance=round(blur_var, 2),
            mean_brightness=round(brightness, 2),
            reason=None,
        )
