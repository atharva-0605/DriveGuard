"""YOLO ONNX output decoding, COCO class validation, NMS, and bbox restoration."""

import ast
from pathlib import Path
import re

import cv2
import numpy as np

from backend.vision.object_detection.preprocessing import LetterboxMetadata
from backend.vision.object_detection.types import DetectedObject, ObjectDetectionModelError

CELL_PHONE_CLASS_ID = 67
CELL_PHONE_CLASS_NAME = "cell phone"

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


def default_coco_class_map() -> dict[int, str]:
    """Return the verified 80-class COCO index-to-name mapping."""
    return {idx: name for idx, name in enumerate(COCO_CLASSES)}


def extract_and_validate_onnx_class_map(model_path: Path) -> dict[int, str]:
    """Read embedded COCO class mapping from ONNX metadata if present and validate it."""
    raw = model_path.read_bytes().decode("utf-8", errors="ignore")
    match = re.search(r"\{0:\s*'person'.*?79:\s*'toothbrush'\}", raw, re.S)
    if match:
        parsed = ast.literal_eval(match.group(0))
        if not isinstance(parsed, dict) or len(parsed) != len(COCO_CLASSES):
            raise ObjectDetectionModelError(
                f"Model {model_path.name} has unexpected class metadata length."
            )
        if parsed.get(CELL_PHONE_CLASS_ID) != CELL_PHONE_CLASS_NAME:
            raise ObjectDetectionModelError(
                f"Model {model_path.name} class {CELL_PHONE_CLASS_ID} is "
                f"{parsed.get(CELL_PHONE_CLASS_ID)!r}, expected {CELL_PHONE_CLASS_NAME!r}."
            )
        return {int(k): str(v) for k, v in parsed.items()}

    return default_coco_class_map()


def restore_bbox_to_frame(
    cx: float,
    cy: float,
    w: float,
    h: float,
    meta: LetterboxMetadata,
) -> tuple[int, int, int, int] | None:
    """Convert letterbox-space (cx, cy, w, h) back into clipped (x, y, w, h) frame coords."""
    if not all(np.isfinite((cx, cy, w, h))) or w <= 0.0 or h <= 0.0:
        return None

    x1 = (cx - w * 0.5 - meta.pad_x) / meta.scale
    y1 = (cy - h * 0.5 - meta.pad_y) / meta.scale
    x2 = (cx + w * 0.5 - meta.pad_x) / meta.scale
    y2 = (cy + h * 0.5 - meta.pad_y) / meta.scale

    x1_c = max(0, min(meta.orig_width, int(round(x1))))
    y1_c = max(0, min(meta.orig_height, int(round(y1))))
    x2_c = max(0, min(meta.orig_width, int(round(x2))))
    y2_c = max(0, min(meta.orig_height, int(round(y2))))

    box_w = x2_c - x1_c
    box_h = y2_c - y1_c
    if box_w <= 1 or box_h <= 1:
        return None
    return (x1_c, y1_c, box_w, box_h)


def decode_yolo_output(
    raw_output: np.ndarray,
    meta: LetterboxMetadata,
    *,
    target_class_ids: tuple[int, ...] = (CELL_PHONE_CLASS_ID,),
    class_names: dict[int, str] | None = None,
    confidence_threshold: float = 0.35,
    nms_threshold: float = 0.45,
) -> list[DetectedObject]:
    """Decode Ultralytics YOLO11/YOLOv8 (1, 84, N) ONNX output into filtered detections."""
    names = class_names or default_coco_class_map()
    arr = np.asarray(raw_output, dtype=np.float32)

    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D/3D YOLO output tensor, got shape {raw_output.shape}.")

    expected_channels = 4 + len(names)
    if arr.shape[0] == expected_channels:
        preds = arr.T  # (N, 4 + num_classes)
    elif arr.shape[1] == expected_channels:
        preds = arr
    else:
        raise ValueError(
            f"YOLO output shape {raw_output.shape} does not match 4 + {len(names)} channels."
        )

    class_scores = preds[:, 4:]
    best_classes = np.argmax(class_scores, axis=1)
    best_scores = class_scores[np.arange(preds.shape[0]), best_classes]

    target_set = set(target_class_ids)
    mask = np.isin(best_classes, list(target_set)) & (best_scores >= confidence_threshold)
    indices = np.nonzero(mask)[0]
    if indices.size == 0:
        return []

    raw_boxes_by_class: dict[int, list[list[int]]] = {}
    scores_by_class: dict[int, list[float]] = {}

    for idx in indices:
        cx, cy, w, h = preds[idx, :4]
        restored = restore_bbox_to_frame(float(cx), float(cy), float(w), float(h), meta)
        if restored is None:
            continue
        cls_id = int(best_classes[idx])
        score = float(best_scores[idx])
        raw_boxes_by_class.setdefault(cls_id, []).append(list(restored))
        scores_by_class.setdefault(cls_id, []).append(score)

    detections: list[DetectedObject] = []
    for cls_id, boxes in raw_boxes_by_class.items():
        scores = scores_by_class[cls_id]
        kept = cv2.dnn.NMSBoxes(
            bboxes=boxes,
            scores=scores,
            score_threshold=confidence_threshold,
            nms_threshold=nms_threshold,
        )
        if len(kept) == 0:
            continue
        for k in np.asarray(kept).reshape(-1):
            bx, by, bw, bh = boxes[int(k)]
            detections.append(
                DetectedObject(
                    class_id=cls_id,
                    class_name=names.get(cls_id, f"class_{cls_id}"),
                    confidence=round(scores[int(k)], 4),
                    bbox=(bx, by, bw, bh),
                )
            )

    detections.sort(key=lambda item: item.confidence, reverse=True)
    return detections
