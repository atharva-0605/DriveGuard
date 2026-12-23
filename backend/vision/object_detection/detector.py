"""OpenCV DNN CPU inference wrapper for pretrained YOLO11n ONNX."""

import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.object_detection.postprocessing import (
    CELL_PHONE_CLASS_ID,
    decode_yolo_output,
    extract_and_validate_onnx_class_map,
)
from backend.vision.object_detection.preprocessing import letterbox_image, prepare_yolo_blob
from backend.vision.object_detection.types import (
    DetectionStatus,
    ObjectDetectionModelError,
    ObjectDetectionResult,
)


class YoloOnnxDetector:
    """Loads YOLO11n ONNX once and detects mobile phones on CPU via OpenCV DNN."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        input_size: int | None = None,
        confidence_threshold: float | None = None,
        nms_threshold: float | None = None,
        target_class_ids: tuple[int, ...] = (CELL_PHONE_CLASS_ID,),
        settings: Settings | None = None,
        net_handle: Any | None = None,
        class_names: dict[int, str] | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self.model_path = (model_path or app_settings.yolo_model_path).resolve()
        self.input_size = (
            app_settings.object_detection_input_size if input_size is None else input_size
        )
        self.confidence_threshold = (
            app_settings.object_detection_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        self.nms_threshold = (
            app_settings.object_detection_nms_threshold
            if nms_threshold is None
            else nms_threshold
        )
        self.target_class_ids = target_class_ids

        if net_handle is not None:
            self._net = net_handle
            self.class_names = class_names or extract_and_validate_onnx_class_map(self.model_path) if self.model_path.is_file() else (class_names or {})
            return

        if not self.model_path.is_file():
            raise ObjectDetectionModelError(
                f"YOLO ONNX model not found at {self.model_path}. "
                "Run `python scripts/download_models.py` first."
            )
        if self.model_path.stat().st_size < 100_000:
            raise ObjectDetectionModelError(
                f"YOLO ONNX model at {self.model_path} is too small to be a valid binary."
            )
        header = self.model_path.read_bytes()[:256]
        if b"git-lfs.github.com/spec" in header or header.lstrip().lower().startswith((b"<html", b"<!doctype")):
            raise ObjectDetectionModelError(
                f"YOLO model at {self.model_path} is an LFS pointer/HTML file instead of ONNX binary."
            )

        self.class_names = class_names or extract_and_validate_onnx_class_map(self.model_path)

        try:
            # Cap OpenCV CPU threads to reduce contention with MediaPipe and preview rendering.
            cv2.setNumThreads(min(2, os.cpu_count() or 2))
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception as exc:
            raise ObjectDetectionModelError(
                f"Failed to load YOLO ONNX model from {self.model_path}: {exc}"
            ) from exc

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_id: int | None = None,
        timestamp: float | None = None,
    ) -> ObjectDetectionResult:
        """Run object detection on a single BGR frame without modifying it in place."""
        obs_ts = time.monotonic() if timestamp is None else timestamp
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            return ObjectDetectionResult(
                status=DetectionStatus.UNAVAILABLE,
                detections=(),
                frame_id=frame_id,
                timestamp=obs_ts,
                inference_ms=0.0,
                available=False,
                message="Invalid image frame provided to object detector.",
            )

        t0 = time.monotonic()
        try:
            letterboxed, meta = letterbox_image(frame, input_size=self.input_size)
            blob = prepare_yolo_blob(letterboxed)
            self._net.setInput(blob)
            raw_out = self._net.forward()
            detections = decode_yolo_output(
                raw_out,
                meta,
                target_class_ids=self.target_class_ids,
                class_names=self.class_names,
                confidence_threshold=self.confidence_threshold,
                nms_threshold=self.nms_threshold,
            )
        except Exception as exc:
            return ObjectDetectionResult(
                status=DetectionStatus.UNAVAILABLE,
                detections=(),
                frame_id=frame_id,
                timestamp=obs_ts,
                inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                available=False,
                message=f"Object detection inference failed: {exc}",
            )

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if detections:
            return ObjectDetectionResult(
                status=DetectionStatus.DETECTED,
                detections=tuple(detections),
                frame_id=frame_id,
                timestamp=obs_ts,
                inference_ms=elapsed_ms,
                available=True,
                message=f"Detected {len(detections)} cell phone(s).",
            )

        return ObjectDetectionResult(
            status=DetectionStatus.NO_DETECTIONS,
            detections=(),
            frame_id=frame_id,
            timestamp=obs_ts,
            inference_ms=elapsed_ms,
            available=True,
            message="No cell phone detected.",
        )
