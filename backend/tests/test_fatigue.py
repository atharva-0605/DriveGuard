"""Focused automated unit tests for Phase 3.1 geometry, calibration, and fatigue assessment."""

from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.vision.fatigue import (
    CalibrationError,
    DriverCalibrator,
    EyeClosureMonitor,
    EyeState,
    FatigueMonitoringService,
    FatigueState,
    JsonCalibrationStore,
    PerclosCalculator,
    YawnMonitor,
    YawnState,
)
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    FaceLandmarkService,
    HeadOrientation,
    INNER_MOUTH_INDICES,
    LEFT_EYE_INDICES,
    LandmarkExtractionResult,
    LandmarkStatus,
    RIGHT_EYE_INDICES,
    compute_ear,
    compute_mar,
)


def _make_landmarks(
    *,
    ear_dy: float = 0.015,
    mar_dy: float = 0.005,
    yaw_shift: float = 0.0,
) -> np.ndarray:
    coords = np.zeros((478, 3), dtype=np.float32)
    coords[234, :2] = [0.30, 0.50]
    coords[454, :2] = [0.70, 0.50]
    coords[10, :2] = [0.50, 0.20]
    coords[152, :2] = [0.50, 0.80]
    coords[1, :2] = [0.50 + yaw_shift * 0.20, 0.52]

    for indices, base_x in ((RIGHT_EYE_INDICES, 0.38), (LEFT_EYE_INDICES, 0.56)):
        coords[indices[0], :2] = [base_x, 0.42]
        coords[indices[3], :2] = [base_x + 0.06, 0.42]
        coords[indices[1], :2] = [base_x + 0.02, 0.42 - ear_dy]
        coords[indices[2], :2] = [base_x + 0.04, 0.42 - ear_dy]
        coords[indices[5], :2] = [base_x + 0.02, 0.42 + ear_dy]
        coords[indices[4], :2] = [base_x + 0.04, 0.42 + ear_dy]

    # Inner mouth (78, 82, 13, 312, 308, 317, 14, 87)
    coords[78, :2] = [0.45, 0.66]
    coords[308, :2] = [0.55, 0.66]
    coords[82, :2] = [0.48, 0.66 - mar_dy]
    coords[87, :2] = [0.48, 0.66 + mar_dy]
    coords[13, :2] = [0.50, 0.66 - mar_dy]
    coords[14, :2] = [0.50, 0.66 + mar_dy]
    coords[312, :2] = [0.52, 0.66 - mar_dy]
    coords[317, :2] = [0.52, 0.66 + mar_dy]
    return coords


def _lm_result(
    *,
    timestamp: float,
    ear: float = 0.30,
    mar: float = 0.06,
    yaw: float = 0.0,
    pitch: float = 0.0,
    status: LandmarkStatus = LandmarkStatus.OK,
) -> LandmarkExtractionResult:
    if status != LandmarkStatus.OK:
        return LandmarkExtractionResult(
            status=status,
            face_count=0 if status == LandmarkStatus.NO_FACE else 2,
            data=None,
            inference_ms=2.0,
            message=status.value,
        )
    coords = _make_landmarks()
    return LandmarkExtractionResult(
        status=LandmarkStatus.OK,
        face_count=1,
        data=FaceLandmarkFrame(
            landmarks=coords,
            left_eye=coords[list(LEFT_EYE_INDICES), :2],
            right_eye=coords[list(RIGHT_EYE_INDICES), :2],
            left_ear=ear,
            right_ear=ear,
            mean_ear=ear,
            head_orientation=HeadOrientation(yaw=yaw, pitch=pitch, roll=0.0),
            timestamp=timestamp,
            inference_ms=2.0,
            mouth=coords[list(INNER_MOUTH_INDICES), :2],
            mar=mar,
        ),
        inference_ms=2.0,
        message="ok",
    )


class _StubLandmarkService(FaceLandmarkService):
    def __init__(self) -> None:
        super().__init__(landmarker_handle=object())


def test_ear_and_mar_geometry_with_aspect_ratio() -> None:
    coords = _make_landmarks(ear_dy=0.015, mar_dy=0.030)
    eye_pts = coords[list(RIGHT_EYE_INDICES), :2]
    mouth_pts = coords[list(INNER_MOUTH_INDICES), :2]

    # Normalized 1:1 vs 16:9 (1280x720): vertical aspect decreases by 720/1280 = 0.5625
    ear_norm = compute_ear(eye_pts)
    ear_16_9 = compute_ear(eye_pts, frame_size=(1280, 720))
    assert pytest.approx(ear_16_9, rel=1e-2) == ear_norm * (720.0 / 1280.0)

    mar_norm = compute_mar(mouth_pts)
    mar_4_3 = compute_mar(mouth_pts, frame_size=(640, 480))
    assert pytest.approx(mar_4_3, rel=1e-2) == mar_norm * (480.0 / 640.0)

    # Zero-width eye/mouth must raise cleanly instead of ZeroDivisionError.
    zero_mouth = mouth_pts.copy()
    zero_mouth[4] = zero_mouth[0]
    with pytest.raises(ValueError, match="near zero"):
        compute_mar(zero_mouth)


def test_calibration_persistence_and_invalid_calibration_rejection(tmp_path: Path) -> None:
    store = JsonCalibrationStore(tmp_path / "calibration")
    calibrator = DriverCalibrator(
        driver_id="driver_01",
        store=store,
        target_duration_sec=2.0,
        min_samples=5,
        max_gap_sec=0.75,
    )

    # Unsuitable samples (eyes closed, skewed head, missing face) must be rejected.
    p_closed = calibrator.process_landmarks(_lm_result(timestamp=1.0, ear=0.10))
    assert p_closed.accepted is False
    p_pose = calibrator.process_landmarks(_lm_result(timestamp=1.1, ear=0.30, yaw=0.45))
    assert p_pose.accepted is False

    # Valid stationary samples across >= 2.0s.
    ts = 2.0
    progress = None
    for i in range(8):
        ts += 0.35
        progress = calibrator.process_landmarks(_lm_result(timestamp=ts, ear=0.30 + (i % 2) * 0.01, mar=0.06))
    assert progress is not None and progress.completed is True
    assert progress.profile is not None
    assert progress.profile.ear_close_threshold < progress.profile.ear_open_threshold

    # Persistence check across new store instance.
    reloaded = JsonCalibrationStore(tmp_path / "calibration").load("driver_01")
    assert reloaded is not None
    assert reloaded.baseline_ear == progress.profile.baseline_ear

    # Unstable calibration rejected (excessive std).
    unstable = DriverCalibrator(driver_id="driver_02", target_duration_sec=1.0, min_samples=4)
    for idx, val in enumerate((0.18, 0.38, 0.17, 0.39)):
        res = unstable.process_landmarks(_lm_result(timestamp=1.0 + idx * 0.4, ear=val))
    assert res.failed is True
    assert res.completed is False

    # Corrupted calibration file raises CalibrationError cleanly.
    (tmp_path / "calibration" / "bad.json").write_text("{invalid", encoding="utf-8")
    with pytest.raises(CalibrationError):
        store.load("bad")


def test_blink_prolonged_closure_and_missing_landmarks() -> None:
    monitor = EyeClosureMonitor(
        ear_close_threshold=0.21,
        ear_open_threshold=0.25,
        min_blink_duration_sec=0.05,
        max_blink_duration_sec=0.50,
        prolonged_closure_sec=1.2,
        max_gap_sec=0.75,
    )

    # Normal blink (0.20s)
    monitor.update(0.30, 1.00)
    monitor.update(0.16, 1.10)
    snap = monitor.update(0.28, 1.30)
    assert snap.blink_count == 1
    assert snap.new_blink_event is not None
    assert snap.prolonged_closure_active is False

    # Missing landmarks must NOT be interpreted as closed eyes.
    monitor.update(0.15, 1.40)
    missing = monitor.update(None, 1.50)
    assert missing.state == EyeState.UNKNOWN
    assert missing.current_closure_duration_sec == 0.0

    # Prolonged closure >= 1.2s triggers active flag without counting as brief blink.
    t = 2.0
    monitor.update(0.30, t)
    for step in range(1, 8):
        t += 0.25
        snap = monitor.update(0.15, t)
    assert snap.state == EyeState.PROLONGED_CLOSURE
    assert snap.prolonged_closure_active is True
    assert snap.prolonged_closure_count == 1
    assert snap.blink_count == 1


def test_yawn_detection_filters_brief_speech() -> None:
    yawn = YawnMonitor(
        mar_yawn_threshold=0.40,
        mar_yawn_release_threshold=0.30,
        min_yawn_duration_sec=1.5,
    )

    # Brief mouth opening (0.6s) -> ignored
    yawn.update(0.06, 1.0)
    yawn.update(0.50, 1.2)
    yawn.update(0.48, 1.6)
    s_speech = yawn.update(0.08, 1.8)
    assert s_speech.yawn_count == 0

    # Sustained opening >= 1.5s -> counted once
    yawn.update(0.45, 2.0)
    yawn.update(0.52, 2.6)
    yawn.update(0.55, 3.2)
    s_yawn = yawn.update(0.53, 3.6)
    assert s_yawn.state == YawnState.YAWNING
    assert s_yawn.is_yawning is True
    assert s_yawn.yawn_count == 1

    # Staying open doesn't double-count the same yawn
    s_hold = yawn.update(0.50, 4.0)
    assert s_hold.yawn_count == 1
    s_close = yawn.update(0.08, 4.3)
    assert s_close.state == YawnState.CLOSED
    assert s_close.last_yawn_duration_sec is not None


def test_perclos_rolling_window_excludes_brief_blinks_and_gaps() -> None:
    perclos = PerclosCalculator(
        window_sec=10.0,
        min_coverage=0.40,
        max_gap_sec=0.75,
        max_blink_duration_sec=0.50,
    )

    # 3.0s open + 0.2s brief blink + 2.0s sustained closure = 5.2s valid, ~2.0s sustained closed
    t = 0.0
    for _ in range(15):  # 3.0s open
        t += 0.2
        perclos.update(is_valid=True, eyes_closed=False, timestamp=t)
    # Brief 0.2s blink
    t += 0.2
    perclos.update(is_valid=True, eyes_closed=True, timestamp=t)
    t += 0.2
    snap_after_blink = perclos.update(is_valid=True, eyes_closed=False, timestamp=t)
    assert snap_after_blink.value == 0.0

    # Gap > 0.75s should NOT be bridged
    t += 2.0
    perclos.update(is_valid=True, eyes_closed=False, timestamp=t)
    # Sustained 2.0s closure
    for _ in range(10):
        t += 0.2
        snap = perclos.update(is_valid=True, eyes_closed=True, timestamp=t)

    assert snap.sufficient_data is True
    assert snap.sustained_closed_sec == pytest.approx(2.0, abs=0.05)
    assert 0.30 <= snap.value <= 0.45


def test_fatigue_assessment_transitions_recovery_and_unavailable(tmp_path: Path) -> None:
    app_settings = load_settings(project_root=tmp_path)
    store = JsonCalibrationStore(tmp_path / "calibration")

    # Pre-calibrate driver_01 via calibrator
    cal = DriverCalibrator(
        driver_id="driver_01",
        store=store,
        settings=app_settings,
        target_duration_sec=1.0,
        min_samples=4,
    )
    for idx in range(5):
        cal.process_landmarks(_lm_result(timestamp=1.0 + idx * 0.3, ear=0.30, mar=0.06))

    svc = FatigueMonitoringService(
        _StubLandmarkService(),
        calibration_store=store,
        driver_id="driver_01",
        settings=app_settings,
        startup_min_observation_sec=1.0,
        recovery_hold_sec=1.0,
    )
    assert svc.is_calibrated is True

    # Startup -> NORMAL after >= 1.0s open eyes
    t = 10.0
    for _ in range(6):
        t += 0.25
        res = svc.process_landmarks(_lm_result(timestamp=t, ear=0.30, mar=0.06), timestamp=t)
    assert res.state == FatigueState.NORMAL

    # Tracking unavailable must never report NORMAL
    t += 0.25
    unavail = svc.process_landmarks(
        _lm_result(timestamp=t, status=LandmarkStatus.NO_FACE),
        timestamp=t,
    )
    assert unavail.state == FatigueState.TRACKING_UNAVAILABLE
    assert unavail.tracking_valid is False

    # Prolonged closure >= 1.2s triggers HIGH_FATIGUE immediately
    for _ in range(7):
        t += 0.25
        high = svc.process_landmarks(_lm_result(timestamp=t, ear=0.14, mar=0.06), timestamp=t)
    assert high.state == FatigueState.HIGH_FATIGUE

    # Reopen eyes: recovery hysteresis holds before returning to ELEVATED/NORMAL
    for _ in range(12):
        t += 0.25
        rec = svc.process_landmarks(_lm_result(timestamp=t, ear=0.30, mar=0.06), timestamp=t)
    assert rec.state in (FatigueState.ELEVATED_FATIGUE, FatigueState.NORMAL)
