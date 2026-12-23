"""Evaluate YOLO11n ONNX mobile phone detection on COCO128 and PhoneActivityMonitor scenarios."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import load_settings
from backend.vision.activity import PhoneActivityMonitoringService, PhoneActivityState, PhoneActivitySubtype
from backend.vision.attention.types import AttentionAssessment, AttentionState, HeadDirection
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    HeadOrientation,
    LEFT_EYE_INDICES,
    LandmarkExtractionResult,
    LandmarkStatus,
    RIGHT_EYE_INDICES,
)
from backend.vision.object_detection import (
    CELL_PHONE_CLASS_ID,
    DetectedObject,
    DetectionStatus,
    ObjectDetectionResult,
    YoloOnnxDetector,
)

EVAL_CFG_PATH = ROOT_DIR / "evaluation" / "config.json"
COCO_IMG_DIR = ROOT_DIR / "evaluation" / "data" / "coco128" / "images" / "train2017"
COCO_LBL_DIR = ROOT_DIR / "evaluation" / "data" / "coco128" / "labels" / "train2017"
DRIVER_SAMPLES_DIR = ROOT_DIR / "evaluation" / "data" / "driver_phone_samples"
DRIVER_ANN_PATH = DRIVER_SAMPLES_DIR / "annotations.json"


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a[0], box_a[1], box_a[0] + box_a[2], box_a[1] + box_a[3]
    bx1, by1, bx2, by2 = box_b[0], box_b[1], box_b[0] + box_b[2], box_b[1] + box_b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, box_a[2]) * max(0, box_a[3])
    area_b = max(0, box_b[2]) * max(0, box_b[3])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _compute_ap50(
    scored_preds: list[tuple[float, str, tuple[int, int, int, int]]],
    gt_by_image: dict[str, list[tuple[int, int, int, int]]],
    iou_thresh: float = 0.50,
) -> float:
    total_gt = sum(len(v) for v in gt_by_image.values())
    if total_gt == 0:
        return 0.0
    matched: dict[str, set[int]] = {k: set() for k in gt_by_image}
    sorted_preds = sorted(scored_preds, key=lambda x: x[0], reverse=True)
    tps: list[int] = []
    fps: list[int] = []

    for _, img_name, pbox in sorted_preds:
        gt_boxes = gt_by_image.get(img_name, [])
        best_iou = 0.0
        best_idx = -1
        for gi, gbox in enumerate(gt_boxes):
            if gi in matched[img_name]:
                continue
            iou = _bbox_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = gi
        if best_idx >= 0 and best_iou >= iou_thresh:
            matched[img_name].add(best_idx)
            tps.append(1)
            fps.append(0)
        else:
            tps.append(0)
            fps.append(1)

    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1)

    # All-point VOC/COCO precision envelope integration
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _make_lm(ts: float, *, yaw: float = 0.0, pitch: float = 0.0, valid: bool = True) -> LandmarkExtractionResult:
    if not valid:
        return LandmarkExtractionResult(
            status=LandmarkStatus.NO_FACE, face_count=0, data=None, inference_ms=1.0, message="no face"
        )
    coords = np.tile(np.array([0.50, 0.50, 0.0], dtype=np.float32), (478, 1))
    coords[234, :2] = [0.35, 0.50]
    coords[454, :2] = [0.65, 0.50]
    coords[10, :2] = [0.50, 0.25]
    coords[152, :2] = [0.50, 0.75]
    coords[1, :2] = [0.50 + yaw * 0.15, 0.52 + pitch * 0.15]
    return LandmarkExtractionResult(
        status=LandmarkStatus.OK,
        face_count=1,
        data=FaceLandmarkFrame(
            landmarks=coords,
            left_eye=coords[list(LEFT_EYE_INDICES), :2],
            right_eye=coords[list(RIGHT_EYE_INDICES), :2],
            left_ear=0.30,
            right_ear=0.30,
            mean_ear=0.30,
            head_orientation=HeadOrientation(yaw=yaw, pitch=pitch, roll=0.0),
            timestamp=ts,
            inference_ms=1.0,
            frame_size=(640, 480),
        ),
        inference_ms=1.0,
        message="ok",
    )


def _make_yolo(ts: float, boxes: list[tuple[int, int, int, int]], *, available: bool = True, stale: bool = False) -> ObjectDetectionResult:
    if not available:
        return ObjectDetectionResult(
            status=DetectionStatus.UNAVAILABLE, detections=(), frame_id=1, timestamp=ts, inference_ms=0.0, available=False, message="unavailable"
        )
    if stale:
        return ObjectDetectionResult(
            status=DetectionStatus.STALE, detections=(), frame_id=1, timestamp=ts, inference_ms=0.0, available=True, message="stale"
        )
    dets = tuple(
        DetectedObject(
            class_id=CELL_PHONE_CLASS_ID,
            class_name="cell phone",
            confidence=0.72,
            bbox=b,
        )
        for b in boxes
    )
    return ObjectDetectionResult(
        status=DetectionStatus.DETECTED if dets else DetectionStatus.NO_DETECTIONS,
        detections=dets,
        frame_id=1,
        timestamp=ts,
        inference_ms=40.0,
        available=True,
        message="ok",
    )


def _make_attention(ts: float, direction: HeadDirection = HeadDirection.FORWARD, pitch: float = 0.0) -> AttentionAssessment:
    return AttentionAssessment(
        state=AttentionState.ATTENTIVE if direction == HeadDirection.FORWARD else AttentionState.LOOKING_AWAY,
        timestamp=ts,
        driver_id="eval_driver",
        calibrated=True,
        tracking_valid=True,
        direction=direction,
        relative_orientation=HeadOrientation(yaw=0.0, pitch=pitch, roll=0.0),
        directional_metrics=None,
        nod_metrics=None,
        presence_metrics=None,
        calibration_progress=None,
        contributing_reasons=(),
        inference_ms=1.0,
        message="ok",
    )


def run_activity_scenarios() -> dict[str, object]:
    """Validate PhoneActivityMonitoringService across all 8 controlled temporal/spatial scenarios."""
    settings = load_settings()
    results: dict[str, bool] = {}

    # Face covers ~x:[224..416], y:[120..360] in 640x480.
    ear_box = (180, 200, 46, 90)
    lower_box = (290, 345, 50, 75)
    far_box = (40, 380, 50, 80)

    # 1. No phone present
    svc = PhoneActivityMonitoringService(settings=settings)
    r1 = svc.update(landmarks=_make_lm(1.0), object_detection=_make_yolo(1.0, []), attention=_make_attention(1.0), timestamp=1.0)
    results["no_phone_present"] = r1.state == PhoneActivityState.NO_PHONE_DETECTED

    # 2. Stationary phone present outside driver interaction region
    svc = PhoneActivityMonitoringService(settings=settings)
    for i in range(6):
        ts = 1.0 + i * 0.45
        r2 = svc.update(landmarks=_make_lm(ts), object_detection=_make_yolo(ts, [far_box]), attention=_make_attention(ts), timestamp=ts)
    results["stationary_phone_present_not_unsafe"] = r2.state == PhoneActivityState.PHONE_PRESENT

    # 3. Mounted / stationary phone in lower approx edge (without movement or downward head pose)
    svc = PhoneActivityMonitoringService(settings=settings)
    mounted_box = (275, 415, 50, 55)
    for i in range(8):
        ts = 1.0 + i * 0.5
        r3 = svc.update(landmarks=_make_lm(ts), object_detection=_make_yolo(ts, [mounted_box]), attention=_make_attention(ts), timestamp=ts)
    results["mounted_stationary_phone_not_sustained_usage"] = r3.state == PhoneActivityState.PHONE_PRESENT

    # 4. Phone near ear -> POSSIBLE_PHONE_USAGE
    svc = PhoneActivityMonitoringService(settings=settings)
    r4 = None
    for i in range(5):
        ts = 1.0 + i * 0.45
        r4 = svc.update(landmarks=_make_lm(ts), object_detection=_make_yolo(ts, [ear_box]), attention=_make_attention(ts), timestamp=ts)
    results["phone_near_ear_possible_usage"] = bool(
        r4 and r4.state in (PhoneActivityState.POSSIBLE_PHONE_USAGE, PhoneActivityState.SUSTAINED_SUSPECTED_USAGE)
        and r4.subtype == PhoneActivitySubtype.NEAR_EAR
    )

    # 5. Moving phone in lower-face interaction + downward head pose
    svc = PhoneActivityMonitoringService(settings=settings)
    r5 = None
    for i in range(5):
        ts = 1.0 + i * 0.45
        moving = (lower_box[0] + (i % 2) * 18, lower_box[1] + (i % 2) * 12, lower_box[2], lower_box[3])
        r5 = svc.update(
            landmarks=_make_lm(ts, pitch=0.14),
            object_detection=_make_yolo(ts, [moving]),
            attention=_make_attention(ts, direction=HeadDirection.LOOKING_DOWN, pitch=0.14),
            timestamp=ts,
        )
    results["phone_lower_face_possible_usage"] = bool(
        r5 and r5.state in (PhoneActivityState.POSSIBLE_PHONE_USAGE, PhoneActivityState.SUSTAINED_SUSPECTED_USAGE)
        and r5.subtype == PhoneActivitySubtype.LOWER_FACE_INTERACTION
    )

    # 6. Brief phone appearance (~0.4s) does NOT trigger possible/sustained usage
    svc = PhoneActivityMonitoringService(settings=settings)
    svc.update(landmarks=_make_lm(1.0), object_detection=_make_yolo(1.0, [ear_box]), attention=_make_attention(1.0), timestamp=1.0)
    r6 = svc.update(landmarks=_make_lm(1.4), object_detection=_make_yolo(1.4, [ear_box]), attention=_make_attention(1.4), timestamp=1.4)
    results["brief_appearance_not_suspected_usage"] = r6.state == PhoneActivityState.PHONE_PRESENT

    # 7. Sustained suspected phone usage (>= 3.0s)
    svc = PhoneActivityMonitoringService(settings=settings)
    r7 = None
    for i in range(10):
        ts = 1.0 + i * 0.45
        r7 = svc.update(landmarks=_make_lm(ts), object_detection=_make_yolo(ts, [ear_box]), attention=_make_attention(ts), timestamp=ts)
    results["sustained_suspected_usage"] = bool(r7 and r7.state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE)

    # 8. Tracking loss & stale detection handling
    r_lost = svc.update(landmarks=_make_lm(10.0, valid=False), object_detection=_make_yolo(10.0, [ear_box]), timestamp=10.0)
    r_stale = svc.update(landmarks=_make_lm(10.5, valid=True), object_detection=_make_yolo(10.5, [], stale=True), timestamp=10.5)
    results["tracking_loss_and_stale_handled"] = (
        r_lost.state == PhoneActivityState.TRACKING_UNAVAILABLE
        and r_stale.state == PhoneActivityState.INSUFFICIENT_EVIDENCE
    )

    return {
        "total_scenarios": len(results),
        "passed_scenarios": sum(1 for v in results.values() if v),
        "scenario_results": results,
    }


def _collect_coco128_non_phone_paths() -> list[Path]:
    paths: list[Path] = []
    for img_path in sorted(COCO_IMG_DIR.glob("*.jpg")):
        lbl_path = COCO_LBL_DIR / f"{img_path.stem}.txt"
        has_phone = False
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5 and int(parts[0]) == CELL_PHONE_CLASS_ID:
                    has_phone = True
                    break
        if not has_phone:
            paths.append(img_path)
    return paths


def _score_phone_split(
    det_low: YoloOnnxDetector,
    pos_entries: list[dict[str, object]],
    neg_paths: list[Path],
    *,
    conf_thresh: float,
    iou_thresh: float,
) -> dict[str, object]:
    img_dir = DRIVER_SAMPLES_DIR / "images"
    gt_by_image: dict[str, list[tuple[int, int, int, int]]] = {}
    tp = 0
    fp = 0
    fn = 0
    neg_fp_images = 0
    latencies_ms: list[float] = []
    ap_preds: list[tuple[float, str, tuple[int, int, int, int]]] = []
    per_sample: list[dict[str, object]] = []

    for idx, entry in enumerate(pos_entries):
        fname = str(entry["filename"])
        img = cv2.imread(str(img_dir / fname))
        assert img is not None, f"Missing curated image {fname}"
        gt_boxes = [tuple(map(int, b)) for b in entry["boxes"]]  # type: ignore[arg-type]
        gt_by_image[fname] = gt_boxes

        res = det_low.detect(img, frame_id=idx + 1, timestamp=float(idx + 1))
        latencies_ms.append(res.inference_ms)
        for d in res.detections:
            ap_preds.append((d.confidence, fname, d.bbox))

        preds = [d for d in res.detections if d.confidence >= conf_thresh]
        matched_gt: set[int] = set()
        img_tp = 0
        img_fp = 0
        for pred in sorted(preds, key=lambda d: d.confidence, reverse=True):
            best_iou = 0.0
            best_gi = -1
            for gi, gbox in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = _bbox_iou(pred.bbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_gi)
                tp += 1
                img_tp += 1
            else:
                fp += 1
                img_fp += 1
        img_fn = len(gt_boxes) - len(matched_gt)
        fn += img_fn
        per_sample.append(
            {
                "filename": fname,
                "gt_boxes": len(gt_boxes),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "max_conf": round(max((d.confidence for d in res.detections), default=0.0), 4),
            }
        )

    for idx, neg_path in enumerate(neg_paths):
        img = cv2.imread(str(neg_path))
        assert img is not None, f"Missing negative image {neg_path}"
        res = det_low.detect(img, frame_id=100 + idx, timestamp=float(100 + idx))
        latencies_ms.append(res.inference_ms)
        preds = [d for d in res.detections if d.confidence >= conf_thresh]
        for d in res.detections:
            ap_preds.append((d.confidence, neg_path.name, d.bbox))
        if preds:
            neg_fp_images += 1
            fp += len(preds)

    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fp == 0 and tp == 0 else 0.0)
    if tp == 0 and fp == 0:
        prec = 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ap50 = _compute_ap50(ap_preds, gt_by_image, iou_thresh=iou_thresh)

    return {
        "input_size": det_low.input_size,
        "confidence_threshold": conf_thresh,
        "positive_images": len(pos_entries),
        "ground_truth_boxes": sum(len(v) for v in gt_by_image.values()),
        "negative_images": len(neg_paths),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "negative_fp_images": neg_fp_images,
        "negative_fpr": round(neg_fp_images / max(1, len(neg_paths)), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "ap_50": round(ap50, 4),
        "avg_inference_ms": round(statistics.mean(latencies_ms), 2),
        "median_inference_ms": round(statistics.median(latencies_ms), 2),
        "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "per_positive_sample": per_sample,
    }


def _eval_driver_phone_benchmark(
    *,
    settings: object,
    iou_thresh: float,
    baseline_size: int,
    final_size: int,
    final_conf: float,
) -> dict[str, object]:
    if not DRIVER_ANN_PATH.is_file():
        return {"available": False}

    ann = json.loads(DRIVER_ANN_PATH.read_text(encoding="utf-8"))
    coco_neg = _collect_coco128_non_phone_paths()
    img_dir = DRIVER_SAMPLES_DIR / "images"

    def _build_neg(split_cfg: dict[str, object]) -> list[Path]:
        cabin = [img_dir / str(e["filename"]) for e in split_cfg["cabin_negatives"]]  # type: ignore[index]
        s0, s1 = split_cfg["coco_negatives_slice"]  # type: ignore[misc]
        return cabin + coco_neg[int(s0):int(s1)]

    tuning_pos = ann["tuning"]["positives"]
    tuning_neg = _build_neg(ann["tuning"])
    eval_pos = ann["held_out_eval"]["positives"]
    eval_neg = _build_neg(ann["held_out_eval"])

    # Create one low-confidence detector per candidate input size so threshold curves are fast and consistent.
    det_cache = {
        sz: YoloOnnxDetector(settings=settings, input_size=sz, confidence_threshold=0.05)  # type: ignore[arg-type]
        for sz in sorted({baseline_size, final_size, 640})
    }

    tuning_sweep: list[dict[str, object]] = []
    for sz in (320, 480, 640):
        for conf in (0.25, 0.30, 0.35, 0.40):
            r = _score_phone_split(
                det_cache[sz],
                tuning_pos,
                tuning_neg,
                conf_thresh=conf,
                iou_thresh=iou_thresh,
            )
            r_compact = {k: v for k, v in r.items() if k != "per_positive_sample"}
            tuning_sweep.append(r_compact)

    baseline_eval = _score_phone_split(
        det_cache[baseline_size],
        eval_pos,
        eval_neg,
        conf_thresh=final_conf,
        iou_thresh=iou_thresh,
    )
    final_eval = _score_phone_split(
        det_cache[final_size],
        eval_pos,
        eval_neg,
        conf_thresh=final_conf,
        iou_thresh=iou_thresh,
    )
    # Also measure 640x640 on held-out eval at conf=0.35 as an upper-size latency/accuracy reference.
    ref640_eval = _score_phone_split(
        det_cache[640],
        eval_pos,
        eval_neg,
        conf_thresh=final_conf,
        iou_thresh=iou_thresh,
    )

    # Full 123 non-phone COCO128 distractor false-positive verification at final_conf
    distractor_fp: dict[str, dict[str, object]] = {}
    for label, sz in [("baseline_320", baseline_size), ("final_480", final_size)]:
        det = det_cache[sz]
        fp_imgs = 0
        fp_boxes = 0
        for idx, np_path in enumerate(coco_neg):
            img = cv2.imread(str(np_path))
            assert img is not None
            res = det.detect(img, frame_id=idx + 1, timestamp=float(idx + 1))
            hits = [d for d in res.detections if d.confidence >= final_conf]
            if hits:
                fp_imgs += 1
                fp_boxes += len(hits)
        distractor_fp[label] = {
            "input_size": sz,
            "confidence_threshold": final_conf,
            "negative_images": len(coco_neg),
            "false_positive_images": fp_imgs,
            "false_positive_boxes": fp_boxes,
            "false_positive_rate": round(fp_imgs / max(1, len(coco_neg)), 4),
        }

    return {
        "available": True,
        "tuning_split": {
            "positive_images": len(tuning_pos),
            "negative_images": len(tuning_neg),
            "sweep": tuning_sweep,
        },
        "held_out_eval_comparison": {
            "baseline": baseline_eval,
            "final": final_eval,
            "reference_640": {k: v for k, v in ref640_eval.items() if k != "per_positive_sample"},
        },
        "coco128_distractor_check_123": distractor_fp,
    }


def evaluate() -> dict[str, object]:
    cfg = json.loads(EVAL_CFG_PATH.read_text(encoding="utf-8"))
    settings = load_settings()
    iou_thresh = float(cfg["thresholds_kept_unchanged"]["eval_iou_threshold"])
    prod_conf = float(cfg["thresholds_kept_unchanged"]["yolo_conf_threshold"])

    # Standard detector at configured runtime confidence (0.35), low-conf (0.05) for AP@50,
    # diagnostic conf (0.20) sensitivity check, and all-80-class COCO128 mAP@50 detector.
    det_prod = YoloOnnxDetector(settings=settings)
    det_ap = YoloOnnxDetector(settings=settings, confidence_threshold=0.05)
    det_all = YoloOnnxDetector(settings=settings, target_class_ids=tuple(range(80)))
    det_all_ap = YoloOnnxDetector(settings=settings, target_class_ids=tuple(range(80)), confidence_threshold=0.05)

    img_paths = sorted(COCO_IMG_DIR.glob("*.jpg"))
    gt_by_image: dict[str, list[tuple[int, int, int, int]]] = {}
    all_gt_by_cls: dict[int, dict[str, list[tuple[int, int, int, int]]]] = {}
    all_preds_ap_by_cls: dict[int, list[tuple[float, str, tuple[int, int, int, int]]]] = {}
    tp = 0
    fp = 0
    fn = 0
    img_tp = 0
    img_fp = 0
    img_fn = 0
    img_tn = 0
    diag_tp = 0
    diag_fp = 0
    diag_fn = 0
    all_tp = 0
    all_fp = 0
    all_fn = 0
    neg_images = 0
    neg_fp_images = 0
    pos_images = 0
    latencies_ms: list[float] = []
    all_latencies_ms: list[float] = []
    ap_preds: list[tuple[float, str, tuple[int, int, int, int]]] = []

    for idx, img_path in enumerate(img_paths):
        img = cv2.imread(str(img_path))
        assert img is not None
        h, w = img.shape[:2]
        lbl_path = COCO_LBL_DIR / f"{img_path.stem}.txt"
        gt_boxes: list[tuple[int, int, int, int]] = []
        gt_all_boxes: list[tuple[int, tuple[int, int, int, int]]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    px = int(round((cx - bw / 2.0) * w))
                    py = int(round((cy - bh / 2.0) * h))
                    pw = max(1, int(round(bw * w)))
                    ph = max(1, int(round(bh * h)))
                    box = (px, py, pw, ph)
                    gt_all_boxes.append((cls_id, box))
                    all_gt_by_cls.setdefault(cls_id, {}).setdefault(img_path.name, []).append(box)
                    if cls_id == CELL_PHONE_CLASS_ID:
                        gt_boxes.append(box)

        gt_by_image[img_path.name] = gt_boxes
        if gt_boxes:
            pos_images += 1
        else:
            neg_images += 1

        res_prod = det_prod.detect(img, frame_id=idx + 1, timestamp=float(idx + 1))
        latencies_ms.append(res_prod.inference_ms)

        preds = list(res_prod.detections)
        if not gt_boxes and preds:
            neg_fp_images += 1
        if gt_boxes:
            if preds:
                img_tp += 1
            else:
                img_fn += 1
        else:
            if preds:
                img_fp += 1
            else:
                img_tn += 1

        matched_gt: set[int] = set()
        for pred in sorted(preds, key=lambda d: d.confidence, reverse=True):
            best_iou = 0.0
            best_gi = -1
            for gi, gbox in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = _bbox_iou(pred.bbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_gi)
                tp += 1
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

        res_ap = det_ap.detect(img, frame_id=idx + 1, timestamp=float(idx + 1))
        diag_preds = [d for d in res_ap.detections if d.confidence >= 0.20]
        matched_diag: set[int] = set()
        for pred in sorted(diag_preds, key=lambda d: d.confidence, reverse=True):
            best_iou = 0.0
            best_gi = -1
            for gi, gbox in enumerate(gt_boxes):
                if gi in matched_diag:
                    continue
                iou = _bbox_iou(pred.bbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thresh:
                matched_diag.add(best_gi)
                diag_tp += 1
            else:
                diag_fp += 1
        diag_fn += len(gt_boxes) - len(matched_diag)

        for d in res_ap.detections:
            ap_preds.append((d.confidence, img_path.name, d.bbox))

        # All-80-class COCO128 evaluation
        res_all = det_all.detect(img, frame_id=idx + 1, timestamp=float(idx + 1))
        all_latencies_ms.append(res_all.inference_ms)
        matched_all: set[int] = set()
        for pred in sorted(res_all.detections, key=lambda d: d.confidence, reverse=True):
            best_iou = 0.0
            best_gi = -1
            for gi, (g_cls, gbox) in enumerate(gt_all_boxes):
                if gi in matched_all or g_cls != pred.class_id:
                    continue
                iou = _bbox_iou(pred.bbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thresh:
                matched_all.add(best_gi)
                all_tp += 1
            else:
                all_fp += 1
        all_fn += len(gt_all_boxes) - len(matched_all)

        res_all_ap = det_all_ap.detect(img, frame_id=idx + 1, timestamp=float(idx + 1))
        for d in res_all_ap.detections:
            all_preds_ap_by_cls.setdefault(d.class_id, []).append((d.confidence, img_path.name, d.bbox))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    ap50 = _compute_ap50(ap_preds, gt_by_image, iou_thresh=iou_thresh)

    diag_prec = diag_tp / (diag_tp + diag_fp) if (diag_tp + diag_fp) > 0 else 0.0
    diag_rec = diag_tp / (diag_tp + diag_fn) if (diag_tp + diag_fn) > 0 else 0.0

    all_prec = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0.0
    all_rec = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0.0
    all_f1 = (2.0 * all_prec * all_rec / (all_prec + all_rec)) if (all_prec + all_rec) > 0 else 0.0
    cls_aps = [
        _compute_ap50(all_preds_ap_by_cls.get(cid, []), gt_map, iou_thresh=iou_thresh)
        for cid, gt_map in all_gt_by_cls.items()
    ]
    map50_all = sum(cls_aps) / len(cls_aps) if cls_aps else 0.0

    driver_phone_bench = _eval_driver_phone_benchmark(
        settings=settings,
        iou_thresh=iou_thresh,
        baseline_size=int(cfg["thresholds_kept_unchanged"].get("baseline_yolo_input_size", 320)),
        final_size=settings.object_detection_input_size,
        final_conf=prod_conf,
    )

    return {
        "yolo_coco128": {
            "dataset": "COCO128 (Ultralytics / COCO CC-BY-4.0)",
            "input_size": settings.object_detection_input_size,
            "total_images": len(img_paths),
            "positive_phone_images": pos_images,
            "negative_distractor_images": neg_images,
            "ground_truth_phone_boxes": sum(len(v) for v in gt_by_image.values()),
            "confidence_threshold": prod_conf,
            "nms_threshold": det_prod.nms_threshold,
            "iou_match_threshold": iou_thresh,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "image_level_confusion_matrix": {"tp": img_tp, "fn": img_fn, "fp": img_fp, "tn": img_tn},
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "ap_50": round(ap50, 4),
            "negative_image_false_positive_rate": round(neg_fp_images / max(1, neg_images), 4),
            "conf_020_diagnostic": {
                "tp": diag_tp,
                "fp": diag_fp,
                "fn": diag_fn,
                "precision": round(diag_prec, 4),
                "recall": round(diag_rec, 4),
            },
            "avg_inference_ms": round(statistics.mean(latencies_ms), 2),
            "median_inference_ms": round(statistics.median(latencies_ms), 2),
            "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        },
        "yolo_coco128_all_80_classes": {
            "classes_present_in_gt": len(all_gt_by_cls),
            "total_gt_boxes": sum(sum(len(b) for b in m.values()) for m in all_gt_by_cls.values()),
            "confidence_threshold": prod_conf,
            "tp": all_tp,
            "fp": all_fp,
            "fn": all_fn,
            "precision": round(all_prec, 4),
            "recall": round(all_rec, 4),
            "f1_score": round(all_f1, 4),
            "map_50": round(map50_all, 4),
            "avg_inference_ms": round(statistics.mean(all_latencies_ms), 2),
            "p95_inference_ms": round(float(np.percentile(all_latencies_ms, 95)), 2),
        },
        "driver_phone_benchmark": driver_phone_bench,
        "phone_activity_controlled_scenarios": run_activity_scenarios(),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
