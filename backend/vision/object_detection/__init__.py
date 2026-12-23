"""Lightweight YOLO object detection module for mobile phone detection (Phase 4.1)."""

from .detector import YoloOnnxDetector
from .postprocessing import (
    CELL_PHONE_CLASS_ID,
    CELL_PHONE_CLASS_NAME,
    COCO_CLASSES,
    decode_yolo_output,
    default_coco_class_map,
    extract_and_validate_onnx_class_map,
    restore_bbox_to_frame,
)
from .preprocessing import LetterboxMetadata, letterbox_image, prepare_yolo_blob
from .types import (
    DetectedObject,
    DetectionStatus,
    ObjectDetectionError,
    ObjectDetectionModelError,
    ObjectDetectionResult,
)
from .worker import ObjectDetectionWorker

__all__ = [
    "CELL_PHONE_CLASS_ID",
    "CELL_PHONE_CLASS_NAME",
    "COCO_CLASSES",
    "DetectedObject",
    "DetectionStatus",
    "LetterboxMetadata",
    "ObjectDetectionError",
    "ObjectDetectionModelError",
    "ObjectDetectionResult",
    "ObjectDetectionWorker",
    "YoloOnnxDetector",
    "decode_yolo_output",
    "default_coco_class_map",
    "extract_and_validate_onnx_class_map",
    "letterbox_image",
    "prepare_yolo_blob",
    "restore_bbox_to_frame",
]
