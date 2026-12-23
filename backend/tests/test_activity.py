"""Focused automated tests for Phase 4.2 phone activity monitoring and integration."""

from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.vision.activity import (
    PhoneActivityMonitoringService,
    PhoneActivityState,
    PhoneActivitySubtype,
    SpatialZone,
    analyze_phone_spatial_association,
    compute_driver_interaction_regions,
)
from backend.vision.attention import (
    AttentionAssessment,
    AttentionState,
    CombinedDriverMonitoringService,
    HeadDirection,
    JsonAttentionCalibrationStore,
)
from backend.vision.fatigue import JsonCalibrationStore
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    FaceLandmarkService,
    HeadOrientation,
    INNER_MOUTH_INDICES,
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
)


def _make_face_landmarks(*, cx: float = 0.50, cy: float = 0.45, scale: float = 1.0) -> np.ndarray:
    coords = np.zeros((478, 3), dtype=np.float32)
    coords[:, 0] = cx
    coords[:, 1] = cy
    coords[234, :2] = [cx - 0.10 * scale, cy]
    coords[454, :2] = [cx + 0.10 * scale, cy]
    coords[10, :2] = [cx, cy - 0.16 * scale]
    coords[152, :2] = [cx, cy + 0.16 * scale]
    coords[1, :2] = [cx, cy + 0.02 * scale]
    return coords


def _lm_result(
    *,
    timestamp: float,
    cx: float = 0.50,
    cy: float = 0.45,
    scale: float = 1.0,
    status: LandmarkStatus = LandmarkStatus.OK,
    face_count: int = 1,
) -> LandmarkExtractionResult:
    if status != LandmarkStatus.OK:
        return LandmarkExtractionResult(
            status=status,
            face_count=face_count,
            data=None,
            inference_ms=2.0,
            message=status.value,
        )
    coords = _make_face_landmarks(cx=cx, cy=cy, scale=scale)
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
            head_orientation=HeadOrientation(0.0, 0.0, 0.0),
            timestamp=timestamp,
            inference_ms=2.0,
            mouth=coords[list(INNER_MOUTH_INDICES), :2],
            mar=0.06,
            frame_size=(640, 480),
        ),
        inference_ms=2.0,
        message="ok",
    )


def _phone_det(bbox: tuple[int, int, int, int], conf: float = 0.80) -> DetectedObject:
    return DetectedObject(
        class_id=CELL_PHONE_CLASS_ID,
        class_name="cell phone",
        confidence=conf,
        bbox=bbox,
    )


def _obj_result(
    detections: tuple[DetectedObject, ...],
    *,
    frame_id: int,
    timestamp: float,
    status: DetectionStatus | None = None,
    available: bool = True,
) -> ObjectDetectionResult:
    resolved_status = (
        status
        if status is not None
        else (DetectionStatus.DETECTED if detections else DetectionStatus.NO_DETECTIONS)
    )
    return ObjectDetectionResult(
        status=resolved_status,
        detections=detections,
        frame_id=frame_id,
        timestamp=timestamp,
        inference_ms=40.0,
        available=available,
        message="test",
    )


def _attention_snap(direction: HeadDirection = HeadDirection.FORWARD, pitch: float = 0.0) -> AttentionAssessment:
    return AttentionAssessment(
        state=AttentionState.ATTENTIVE if direction == HeadDirection.FORWARD else AttentionState.LOOKING_AWAY,
        timestamp=1.0,
        driver_id="driver_01",
        calibrated=True,
        tracking_valid=True,
        direction=direction,
        relative_orientation=HeadOrientation(0.0, pitch, 0.0),
        directional_metrics=None,
        nod_metrics=None,
        presence_metrics=None,
        calibration_progress=None,
        contributing_reasons=(),
        inference_ms=1.0,
        message="ok",
    )


def test_spatial_regions_and_normalized_distance() -> None:
    coords = _make_face_landmarks(cx=0.50, cy=0.45, scale=1.0)
    regions = compute_driver_interaction_regions(coords, (640, 480))

    # Left ear-side (around x = 0.60 * 640 = 384, y = 216)
    ear_phone = _phone_det((380, 170, 50, 90))
    ear_assoc = analyze_phone_spatial_association(ear_phone, coords, regions, (640, 480))
    assert ear_assoc.zone == SpatialZone.LEFT_EAR_SIDE
    assert ear_assoc.subtype == PhoneActivitySubtype.NEAR_EAR
    assert ear_assoc.is_associated is True

    # Lower-face interaction (below chin y = 0.61 * 480 = 293)
    lower_phone = _phone_det((295, 310, 55, 85))
    lower_assoc = analyze_phone_spatial_association(lower_phone, coords, regions, (640, 480))
    assert lower_assoc.zone == SpatialZone.LOWER_FACE_INTERACTION
    assert lower_assoc.subtype == PhoneActivitySubtype.LOWER_FACE_INTERACTION
    assert lower_assoc.is_associated is True

    # Outside driver interaction region (far left corner table)
    far_phone = _phone_det((20, 380, 50, 60))
    far_assoc = analyze_phone_spatial_association(far_phone, coords, regions, (640, 480))
    assert far_assoc.zone == SpatialZone.OUTSIDE_DRIVER_REGION
    assert far_assoc.is_associated is False


def test_near_ear_temporal_validation_and_recovery(tmp_path: Path) -> None:
    svc = PhoneActivityMonitoringService(settings=load_settings(project_root=tmp_path))
    ear_phone = _phone_det((380, 170, 50, 90))

    # Simulate 2.5 Hz YOLO updates over 3.6s -> POSSIBLE at >=1.5s, SUSTAINED at >=3.0s
    states: list[PhoneActivityState] = []
    for idx in range(10):
        t = 1.0 + idx * 0.4
        res = svc.update(
            landmarks=_lm_result(timestamp=t),
            object_detection=_obj_result((ear_phone,), frame_id=idx + 1, timestamp=t),
            attention=_attention_snap(HeadDirection.FORWARD),
            timestamp=t,
        )
        states.append(res.state)

    assert PhoneActivityState.PHONE_PRESENT in states
    assert PhoneActivityState.POSSIBLE_PHONE_USAGE in states
    assert states[-1] == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE
    assert res.subtype == PhoneActivitySubtype.NEAR_EAR
    assert res.activity_event_count == 1

    # Remove phone: recovery holds for <1.5s then transitions to NO_PHONE_DETECTED
    r_hold = svc.update(
        landmarks=_lm_result(timestamp=5.0),
        object_detection=_obj_result((), frame_id=11, timestamp=5.0),
        timestamp=5.0,
    )
    assert r_hold.state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE

    r_recovered = svc.update(
        landmarks=_lm_result(timestamp=6.6),
        object_detection=_obj_result((), frame_id=12, timestamp=6.6),
        timestamp=6.6,
    )
    assert r_recovered.state == PhoneActivityState.NO_PHONE_DETECTED
    assert r_recovered.activity_event_count == 1


def test_stationary_lower_phone_safeguard_and_moving_lower_interaction(tmp_path: Path) -> None:
    svc = PhoneActivityMonitoringService(settings=load_settings(project_root=tmp_path))
    static_lower = _phone_det((295, 315, 50, 80))

    # Stationary phone below face with FORWARD gaze -> stays conservative PHONE_PRESENT (no false usage)
    for idx in range(10):
        t = 1.0 + idx * 0.4
        res = svc.update(
            landmarks=_lm_result(timestamp=t),
            object_detection=_obj_result((static_lower,), frame_id=idx + 1, timestamp=t),
            attention=_attention_snap(HeadDirection.FORWARD),
            timestamp=t,
        )
    assert res.state == PhoneActivityState.PHONE_PRESENT
    assert res.subtype == PhoneActivitySubtype.AMBIGUOUS_INTERACTION
    assert res.activity_event_count == 0

    # With downward head pose + slight movement -> validates LOWER_FACE_INTERACTION
    svc.reset_session()
    for idx in range(10):
        t = 1.0 + idx * 0.4
        moving_lower = _phone_det((290 + (idx % 3) * 18, 310 + (idx % 2) * 14, 50, 80))
        res_active = svc.update(
            landmarks=_lm_result(timestamp=t),
            object_detection=_obj_result((moving_lower,), frame_id=100 + idx, timestamp=t),
            attention=_attention_snap(HeadDirection.LOOKING_DOWN, pitch=0.18),
            timestamp=t,
        )
    assert res_active.state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE
    assert res_active.subtype == PhoneActivitySubtype.LOWER_FACE_INTERACTION


def test_duplicate_yolo_rejection_multiphone_stale_and_unavailable(tmp_path: Path) -> None:
    svc = PhoneActivityMonitoringService(settings=load_settings(project_root=tmp_path))
    ear_phone = _phone_det((380, 170, 50, 90), conf=0.75)
    table_phone = _phone_det((20, 390, 50, 60), conf=0.95)

    # Feeding the exact same YOLO result (frame_id=1, timestamp=1.0) 8 times at 10Hz
    # must NOT accumulate 3 independent observations.
    fixed_obj = _obj_result((table_phone, ear_phone), frame_id=1, timestamp=1.0)
    for step in range(8):
        now = 1.0 + step * 0.1
        dup_res = svc.update(
            landmarks=_lm_result(timestamp=now),
            object_detection=fixed_obj,
            timestamp=now,
        )
        assert dup_res.state == PhoneActivityState.PHONE_PRESENT
        # Associated track should be the ear-side phone despite lower YOLO confidence than table phone.
        assert dup_res.detection_confidence == pytest.approx(0.75, abs=1e-3)

    # Stale YOLO detection -> INSUFFICIENT_EVIDENCE
    stale_res = svc.update(
        landmarks=_lm_result(timestamp=3.0),
        object_detection=_obj_result(
            (ear_phone,),
            frame_id=2,
            timestamp=3.0,
            status=DetectionStatus.STALE,
            available=False,
        ),
        timestamp=3.0,
    )
    assert stale_res.state == PhoneActivityState.INSUFFICIENT_EVIDENCE
    assert stale_res.observation_fresh is False

    # Missing/multiple faces -> TRACKING_UNAVAILABLE
    no_face = svc.update(
        landmarks=_lm_result(timestamp=3.2, status=LandmarkStatus.MULTIPLE_FACES, face_count=2),
        object_detection=_obj_result((ear_phone,), frame_id=3, timestamp=3.2),
        timestamp=3.2,
    )
    assert no_face.state == PhoneActivityState.TRACKING_UNAVAILABLE
    assert no_face.tracking_available is False


def test_combined_monitoring_with_activity_and_session_reset(tmp_path: Path) -> None:
    app_settings = load_settings(project_root=tmp_path)
    lm_stub = FaceLandmarkService(landmarker_handle=object())
    combined = CombinedDriverMonitoringService(
        lm_stub,
        driver_id="driver_01",
        settings=app_settings,
        fatigue_calibration_store=JsonCalibrationStore(tmp_path / "fat"),
        attention_calibration_store=JsonAttentionCalibrationStore(tmp_path / "att"),
        enable_activity_monitoring=True,
    )
    assert combined.activity is not None

    ear_phone = _phone_det((380, 170, 50, 90))
    for idx in range(9):
        t = 1.0 + idx * 0.4
        res = combined.process_landmarks(
            _lm_result(timestamp=t),
            timestamp=t,
            object_detection=_obj_result((ear_phone,), frame_id=idx + 1, timestamp=t),
        )

    assert res.phone_activity is not None
    assert res.phone_activity.state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE
    assert res.phone_activity.activity_event_count == 1
    assert res.fatigue.state is not None
    assert res.attention.state is not None

    combined.reset_session("driver_01")
    after_reset = combined.process_landmarks(
        _lm_result(timestamp=10.0),
        timestamp=10.0,
        object_detection=_obj_result((), frame_id=20, timestamp=10.0),
    )
    assert after_reset.phone_activity is not None
    assert after_reset.phone_activity.activity_event_count == 0
    assert after_reset.phone_activity.state == PhoneActivityState.NO_PHONE_DETECTED
