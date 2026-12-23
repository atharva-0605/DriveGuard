"""Focused automated tests for Phase 3.2 attention and combined monitoring."""

from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.vision.attention import (
    AttentionCalibrationError,
    AttentionCalibrator,
    AttentionMonitoringService,
    AttentionState,
    CombinedDriverMonitoringService,
    DirectionalAttentionMonitor,
    DriverPresenceMonitor,
    HeadDirection,
    HeadNodDetector,
    JsonAttentionCalibrationStore,
    PresenceStatus,
)
from backend.vision.fatigue import (
    DriverCalibrator,
    FatigueState,
    JsonCalibrationStore,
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
)


def _lm_result(
    *,
    timestamp: float,
    ear: float = 0.30,
    mar: float = 0.06,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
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
    coords = np.zeros((478, 3), dtype=np.float32)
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
            head_orientation=HeadOrientation(yaw=yaw, pitch=pitch, roll=roll),
            timestamp=timestamp,
            inference_ms=3.0,
            mouth=coords[list(INNER_MOUTH_INDICES), :2],
            mar=mar,
        ),
        inference_ms=3.0,
        message="ok",
    )


class _CountingLandmarkService(FaceLandmarkService):
    def __init__(self, result_fn) -> None:
        super().__init__(landmarker_handle=object())
        self._result_fn = result_fn
        self.extract_calls = 0

    def extract(self, frame: np.ndarray, *, timestamp: float | None = None) -> LandmarkExtractionResult:
        self.extract_calls += 1
        return self._result_fn(self.extract_calls, timestamp or 0.0)


def test_attention_calibration_persistence_and_rejection(tmp_path: Path) -> None:
    store = JsonAttentionCalibrationStore(tmp_path / "attention_cal")
    cal = AttentionCalibrator(
        driver_id="driver_01",
        store=store,
        target_duration_sec=2.0,
        min_samples=5,
    )

    # Extreme pose rejected
    bad = cal.process_landmarks(_lm_result(timestamp=1.0, yaw=0.45))
    assert bad.accepted is False

    ts = 2.0
    for idx in range(7):
        ts += 0.35
        prog = cal.process_landmarks(
            _lm_result(timestamp=ts, yaw=0.02, pitch=-0.03, roll=1.5 + (idx % 2) * 0.2)
        )
    assert prog.completed is True
    assert prog.profile is not None
    assert prog.profile.baseline_yaw == pytest.approx(0.02, abs=1e-3)

    reloaded = JsonAttentionCalibrationStore(tmp_path / "attention_cal").load("driver_01")
    assert reloaded is not None
    assert reloaded.baseline_pitch == pytest.approx(-0.03, abs=1e-3)

    # Unstable calibration rejected
    unstable = AttentionCalibrator(driver_id="driver_02", target_duration_sec=1.0, min_samples=4)
    for idx, y in enumerate((-0.20, 0.20, -0.22, 0.22)):
        res = unstable.process_landmarks(_lm_result(timestamp=1.0 + idx * 0.4, yaw=y))
    assert res.failed is True

    (tmp_path / "attention_cal" / "broken.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(AttentionCalibrationError):
        store.load("broken")


def test_directional_classification_brief_vs_sustained_and_gaps() -> None:
    mon = DirectionalAttentionMonitor(
        baseline_yaw=0.0,
        baseline_pitch=0.0,
        baseline_roll=0.0,
        looking_away_sec=2.0,
        max_gap_sec=0.75,
    )

    assert mon.update(HeadOrientation(0.0, 0.0, 0.0), 1.0).direction == HeadDirection.FORWARD
    assert mon.update(HeadOrientation(0.26, 0.0, 0.0), 1.2).direction == HeadDirection.LOOKING_LEFT
    assert mon.update(HeadOrientation(-0.26, 0.0, 0.0), 1.4).direction == HeadDirection.LOOKING_RIGHT
    assert mon.update(HeadOrientation(0.0, -0.22, 0.0), 1.6).direction == HeadDirection.LOOKING_UP
    assert mon.update(HeadOrientation(0.0, 0.22, 0.0), 1.8).direction == HeadDirection.LOOKING_DOWN
    assert mon.update(HeadOrientation(0.0, 0.0, 22.0), 2.0).direction == HeadDirection.HEAD_TILTED

    # Brief look away (0.8s) -> NOT sustained
    mon.reset()
    mon.update(HeadOrientation(0.0, 0.0, 0.0), 1.0)
    mon.update(HeadOrientation(0.25, 0.0, 0.0), 1.2)
    brief = mon.update(HeadOrientation(0.25, 0.0, 0.0), 1.8)
    assert brief.sustained_looking_away is False
    assert brief.looking_away_count == 0
    mon.update(HeadOrientation(0.0, 0.0, 0.0), 2.0)

    # Sustained look away >= 2.0s -> counted once
    t = 3.0
    mon.update(HeadOrientation(0.0, 0.0, 0.0), t)
    for _ in range(10):
        t += 0.25
        snap = mon.update(HeadOrientation(-0.26, 0.0, 0.0), t)
    assert snap.direction == HeadDirection.LOOKING_RIGHT
    assert snap.sustained_looking_away is True
    assert snap.looking_away_count == 1

    # Gap > 0.75s resets incomplete away episode
    snap_gap = mon.update(HeadOrientation(0.25, 0.0, 0.0), t + 2.0)
    assert snap_gap.current_looking_away_sec == 0.0


def test_head_nod_detection_vs_sustained_downward_orientation() -> None:
    nod = HeadNodDetector(
        baseline_pitch=0.0,
        pitch_nod_threshold=0.14,
        pitch_return_threshold=0.07,
        min_nod_duration_sec=0.25,
        max_nod_duration_sec=1.8,
        ema_alpha=1.0,
    )

    # Valid nod cycle (0.5s): neutral -> down -> neutral
    nod.update(0.0, 1.0)
    nod.update(0.18, 1.2)
    nod.update(0.22, 1.4)
    res = nod.update(0.03, 1.7)
    assert res.nod_count == 1
    assert res.new_nod_event is not None

    # Sustained downward orientation (> 1.8s) must NOT count as a nod
    t = 2.0
    nod.update(0.0, t)
    for _ in range(10):
        t += 0.25
        sustained = nod.update(0.22, t)
    assert sustained.nod_in_progress is False
    # Returning later after sustained hold still does NOT count as a nod
    after_hold = nod.update(0.02, t + 0.2)
    assert after_hold.nod_count == 1


def test_presence_absence_recovery_multiface_and_camera_outage() -> None:
    presence = DriverPresenceMonitor(absence_sec=3.0, max_gap_sec=0.75)

    # Gap > max_gap_sec resets absence timer rather than bridging across missing observations
    assert presence.update(landmark_status=LandmarkStatus.NO_FACE, face_count=0, timestamp=1.0).status == PresenceStatus.TEMPORARY_LOSS
    assert presence.update(landmark_status=LandmarkStatus.NO_FACE, face_count=0, timestamp=2.5).current_absence_sec == 0.0

    # Continuous no-face samples (< 3s -> TEMPORARY_LOSS, >= 3s -> DRIVER_ABSENT)
    for offset in (0.5, 1.0, 1.5, 2.0, 2.5):
        snap = presence.update(landmark_status=LandmarkStatus.NO_FACE, face_count=0, timestamp=2.5 + offset)
        assert snap.status == PresenceStatus.TEMPORARY_LOSS

    absent = presence.update(landmark_status=LandmarkStatus.NO_FACE, face_count=0, timestamp=5.6)
    assert absent.status == PresenceStatus.DRIVER_ABSENT
    assert absent.absence_count == 1

    # Recovery
    ok = presence.update(landmark_status=LandmarkStatus.OK, face_count=1, timestamp=4.5)
    assert ok.status == PresenceStatus.VALID_SINGLE_FACE
    assert ok.current_absence_sec == 0.0

    # Camera unavailable must NEVER classify as DRIVER_ABSENT
    cam_off = presence.update(
        landmark_status=LandmarkStatus.NO_FACE,
        face_count=0,
        timestamp=10.0,
        camera_available=False,
    )
    assert cam_off.status == PresenceStatus.CAMERA_UNAVAILABLE
    assert cam_off.absence_count == 1


def test_attention_service_and_combined_single_landmark_pass(tmp_path: Path) -> None:
    app_settings = load_settings(project_root=tmp_path)
    fat_store = JsonCalibrationStore(tmp_path / "fat_cal")
    att_store = JsonAttentionCalibrationStore(tmp_path / "att_cal")

    # Pre-calibrate both fatigue and attention for driver_01
    fat_cal = DriverCalibrator(driver_id="driver_01", store=fat_store, settings=app_settings, target_duration_sec=1.0, min_samples=4)
    att_cal = AttentionCalibrator(driver_id="driver_01", store=att_store, settings=app_settings, target_duration_sec=1.0, min_samples=4)
    for idx in range(5):
        obs = _lm_result(timestamp=1.0 + idx * 0.3, ear=0.30, mar=0.06, yaw=0.0, pitch=0.0)
        fat_cal.process_landmarks(obs)
        att_cal.process_landmarks(obs)

    scripted = [
        _lm_result(timestamp=10.0, ear=0.30, mar=0.06, yaw=0.0, pitch=0.0),
        _lm_result(timestamp=10.5, ear=0.30, mar=0.06, yaw=0.0, pitch=0.0),
        _lm_result(timestamp=11.0, ear=0.30, mar=0.06, yaw=0.0, pitch=0.0),
        _lm_result(timestamp=11.5, ear=0.30, mar=0.06, yaw=0.0, pitch=0.0),
        _lm_result(timestamp=12.0, ear=0.30, mar=0.06, yaw=0.0, pitch=0.0),
        _lm_result(timestamp=12.5, status=LandmarkStatus.MULTIPLE_FACES, face_count=2),
    ]
    lm_svc = _CountingLandmarkService(lambda idx, _ts: scripted[min(idx - 1, len(scripted) - 1)])

    combined = CombinedDriverMonitoringService(
        lm_svc,
        driver_id="driver_01",
        settings=app_settings,
        fatigue_calibration_store=fat_store,
        attention_calibration_store=att_store,
    )
    combined.fatigue.startup_min_observation_sec = 1.0
    combined.attention.startup_min_observation_sec = 1.0

    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(5):
        res = combined.process_frame(dummy_frame, timestamp=10.0 + i * 0.5)

    # Exactly ONE FaceLandmarkService.extract() call per sampled frame
    assert lm_svc.extract_calls == 5
    assert res.fatigue.state == FatigueState.NORMAL
    assert res.attention.state == AttentionState.ATTENTIVE

    # Multiple faces -> TRACKING_UNAVAILABLE for both services
    multi = combined.process_frame(dummy_frame, timestamp=12.5)
    assert lm_svc.extract_calls == 6
    assert multi.fatigue.state == FatigueState.TRACKING_UNAVAILABLE
    assert multi.attention.state == AttentionState.TRACKING_UNAVAILABLE
