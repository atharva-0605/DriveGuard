"""Focused regression tests for Phase 8.4.4 fatigue recovery, PERCLOS decay, and adaptive risk stabilization."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.app.core.config import load_settings
from backend.safety.alerts import (
    AlertCategory,
    AlertConfig,
    AlertLifecycleState,
    IntelligentSafetyAlertService,
)
from backend.safety.risk import RiskLevel
from backend.vision.attention import CombinedDriverMonitoringService, JsonAttentionCalibrationStore
from backend.vision.attention.types import AttentionCalibrationProfile
from backend.vision.fatigue import FatigueState, JsonCalibrationStore
from backend.vision.fatigue.types import DriverCalibrationProfile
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


class _RecordingAudioBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, int], ...]] = []

    def is_available(self) -> bool:
        return True

    def play_tone_sequence(self, tones: tuple[tuple[int, int], ...]) -> bool:
        self.calls.append(tones)
        return True


def _obs(
    ts: float,
    *,
    ear: float = 0.30,
    mar: float = 0.06,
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
    coords = np.zeros((478, 3), dtype=np.float32)
    coords[234, :2] = [0.40, 0.45]
    coords[454, :2] = [0.60, 0.45]
    coords[10, :2] = [0.50, 0.29]
    coords[152, :2] = [0.50, 0.61]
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
            head_orientation=HeadOrientation(yaw=0.0, pitch=0.0, roll=0.0),
            timestamp=ts,
            inference_ms=2.0,
            mouth=coords[list(INNER_MOUTH_INDICES), :2],
            mar=mar,
            frame_size=(640, 480),
        ),
        inference_ms=2.0,
        message="ok",
    )


def _build_combined(tmp_path: Path) -> tuple[CombinedDriverMonitoringService, _RecordingAudioBackend]:
    cfg = load_settings(project_root=tmp_path)
    fat_store = JsonCalibrationStore(cfg.calibration_dir)
    att_store = JsonAttentionCalibrationStore(cfg.attention_calibration_dir)
    fat_store.save(
        DriverCalibrationProfile(
            driver_id="driver_844",
            baseline_ear=0.30,
            baseline_mar=0.06,
            ear_std=0.01,
            mar_std=0.01,
            ear_close_threshold=0.22,
            ear_open_threshold=0.25,
            mar_yawn_threshold=0.42,
            mar_yawn_release_threshold=0.30,
            sample_count=50,
            valid_duration_sec=12.0,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
    )
    att_store.save(
        AttentionCalibrationProfile(
            driver_id="driver_844",
            baseline_yaw=0.0,
            baseline_pitch=0.0,
            baseline_roll=0.0,
            yaw_std=0.01,
            pitch_std=0.01,
            roll_std=0.5,
            sample_count=40,
            valid_duration_sec=7.0,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
    )
    backend = _RecordingAudioBackend()
    alert_svc = IntelligentSafetyAlertService(
        config=AlertConfig.from_settings(cfg, mute_alerts=False),
        audio_backend=backend,
        start_audio_worker=False,
    )
    combined = CombinedDriverMonitoringService(
        FaceLandmarkService(landmarker_handle=object()),
        driver_id="driver_844",
        settings=cfg,
        fatigue_calibration_store=fat_store,
        attention_calibration_store=att_store,
        enable_activity_monitoring=False,
        enable_risk_engine=True,
        alert_service=alert_svc,
        enable_safety_alerts=True,
    )
    combined.reset_session("driver_844", session_id="sess_844")
    return combined, backend


def test_prolonged_eye_closure_recovers_to_normal_baseline_and_stops_buzzer(tmp_path: Path) -> None:
    combined, _backend = _build_combined(tmp_path)
    try:
        t = 0.0
        # Collect 26s normal baseline so rolling PERCLOS window has sufficient coverage (>= 24s).
        for _ in range(130):
            t += 0.2
            res = combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)
        assert res.fatigue.state == FatigueState.NORMAL
        assert res.risk is not None and res.risk.risk_score == 0.0
        assert res.risk.risk_level == RiskLevel.LOW

        # Prolonged eye closure for 2.4s -> immediate PROLONGED_EYE_CLOSURE & active buzzer.
        for _ in range(12):
            t += 0.2
            res_closed = combined.process_landmarks(_obs(t, ear=0.14, mar=0.06), timestamp=t)
        assert res_closed.fatigue.state == FatigueState.HIGH_FATIGUE
        assert res_closed.risk is not None and res_closed.risk.risk_score >= 60.0
        assert res_closed.alerts is not None and res_closed.alerts.buzzer_active is True

        # Return to sustained normal open-eye observations -> fatigue score & risk must decay naturally
        # rather than latching at 47/100 fatigue & 33/100 risk forever.
        fatigue_scores: list[float] = []
        for _ in range(55):  # 11.0s normal
            t += 0.2
            res_rec = combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)
            assert res_rec.risk is not None and res_rec.risk.fatigue_risk.raw_score is not None
            fatigue_scores.append(res_rec.risk.fatigue_risk.raw_score)

        assert res_rec.fatigue.state == FatigueState.NORMAL
        assert res_rec.fatigue.eye_metrics is not None
        assert res_rec.fatigue.eye_metrics.prolonged_closure_count == 1
        assert res_rec.risk is not None
        assert res_rec.risk.fatigue_risk.raw_score is not None
        assert res_rec.risk.fatigue_risk.raw_score <= 5.0
        assert fatigue_scores[0] > fatigue_scores[-1]
        assert res_rec.risk.risk_level == RiskLevel.LOW
        assert res_rec.risk.risk_score is not None and res_rec.risk.risk_score <= 5.0
        # Historical RiskEvent evidence must still be retained.
        assert len(res_rec.risk.recent_risk_events) >= 1

        assert res_rec.alerts is not None
        assert res_rec.alerts.buzzer_active is False
        assert res_rec.alerts.rest_recommendation.fatigue_unsafe_sec == 0.0
        assert all(
            a.category not in (AlertCategory.PROLONGED_EYE_CLOSURE, AlertCategory.HIGH_FATIGUE, AlertCategory.ELEVATED_FATIGUE)
            for a in res_rec.alerts.active_alerts
        )
    finally:
        combined.close()


def test_15s_fatigue_intervention_recovery_retains_notification_and_allows_repeat_cycle(
    tmp_path: Path,
) -> None:
    combined, _backend = _build_combined(tmp_path)
    try:
        t = 0.0
        # 26s normal baseline
        for _ in range(130):
            t += 0.2
            combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)

        # 17.2s continuous closure -> 1.2s prolonged onset + 15s+ continuous unsafe -> 5s buzzer & 15s intervention
        saw_buzzer_before_intervention = False
        for _ in range(86):
            t += 0.2
            res_fat = combined.process_landmarks(_obs(t, ear=0.14, mar=0.06), timestamp=t)
            assert res_fat.alerts is not None
            if (
                5.0 <= res_fat.alerts.rest_recommendation.fatigue_unsafe_sec < 15.0
                and res_fat.alerts.buzzer_active
            ):
                saw_buzzer_before_intervention = True

        assert saw_buzzer_before_intervention is True
        assert res_fat.alerts is not None
        assert res_fat.alerts.rest_recommendation.fatigue_unsafe_sec >= 15.0
        assert res_fat.alerts.rest_recommendation.intervention_active is True
        assert res_fat.alerts.rest_recommendation.intervention_episode_id == 1

        # Recover with normal open eyes for 20s -> fatigue & risk stabilize cleanly, buzzer stops,
        # timer resets to 0.0, while retained rest-break notification stays visible WITHOUT keeping buzzer active!
        for _ in range(100):  # 20.0s normal
            t += 0.2
            res_rec = combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)

        assert res_rec.fatigue.state == FatigueState.NORMAL
        assert res_rec.fatigue.perclos is not None
        # Rolling 60s PERCLOS retains historical evidence while recency-decayed PERCLOS decays naturally.
        assert res_rec.fatigue.perclos.value > 0.15
        assert res_rec.fatigue.perclos.recent_value is not None
        assert res_rec.fatigue.perclos.recent_value < 0.08
        assert res_rec.risk is not None
        assert res_rec.risk.fatigue_risk.raw_score is not None and res_rec.risk.fatigue_risk.raw_score <= 4.0
        assert res_rec.risk.risk_level == RiskLevel.LOW
        assert res_rec.risk.risk_score is not None and res_rec.risk.risk_score <= 5.0

        assert res_rec.alerts is not None
        assert res_rec.alerts.buzzer_active is False
        assert res_rec.alerts.rest_recommendation.fatigue_unsafe_sec == 0.0
        assert res_rec.alerts.rest_recommendation.intervention_active is True
        assert res_rec.alerts.rest_recommendation.intervention_episode_id == 1

        # Repeat fatigue episode (3.0s closed -> prolonged eye closure & buzzer reactivate cleanly, then recover again)
        for _ in range(15):
            t += 0.2
            res_rep = combined.process_landmarks(_obs(t, ear=0.14, mar=0.06), timestamp=t)
        assert res_rep.fatigue.state == FatigueState.HIGH_FATIGUE
        assert res_rep.alerts is not None and res_rep.alerts.buzzer_active is True

        for _ in range(65):  # 13.0s normal
            t += 0.2
            res_rep_rec = combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)
        assert res_rep_rec.fatigue.state == FatigueState.NORMAL
        assert res_rep_rec.alerts is not None and res_rep_rec.alerts.buzzer_active is False
        assert res_rep_rec.alerts.rest_recommendation.fatigue_unsafe_sec == 0.0
        assert res_rep_rec.alerts.rest_recommendation.intervention_episode_id == 1
    finally:
        combined.close()


def test_yawn_elevation_recovers_after_sustained_alert_observations(tmp_path: Path) -> None:
    combined, _backend = _build_combined(tmp_path)
    try:
        t = 0.0
        for _ in range(30):  # 6.0s normal baseline
            t += 0.2
            combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)

        # Two sustained yawns (~2.0s each) -> ELEVATED_FATIGUE
        for _ in range(2):
            for _ in range(10):
                t += 0.2
                combined.process_landmarks(_obs(t, ear=0.30, mar=0.52), timestamp=t)
            for _ in range(5):
                t += 0.2
                res_yawn = combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)

        assert res_yawn.fatigue.state == FatigueState.ELEVATED_FATIGUE
        assert res_yawn.fatigue.yawn_metrics is not None
        assert res_yawn.fatigue.yawn_metrics.yawns_in_window == 2

        # Sustained normal open eyes + closed mouth for 20s -> returns naturally to NORMAL & LOW risk
        for _ in range(100):
            t += 0.2
            res_rec = combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)

        assert res_rec.fatigue.state == FatigueState.NORMAL
        assert res_rec.fatigue.yawn_metrics is not None
        assert res_rec.fatigue.yawn_metrics.yawns_in_window == 2
        assert res_rec.risk is not None
        assert res_rec.risk.fatigue_risk.raw_score == 0.0
        assert res_rec.risk.risk_level == RiskLevel.LOW
        assert res_rec.alerts is not None and res_rec.alerts.buzzer_active is False
    finally:
        combined.close()


def test_missing_or_invalid_tracking_never_counts_as_fatigue_recovery(tmp_path: Path) -> None:
    combined, _backend = _build_combined(tmp_path)
    try:
        t = 0.0
        for _ in range(130):
            t += 0.2
            combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)

        # Trigger 7.2s fatigue closure -> active alert, 5s+ unsafe timer, and buzzer
        for _ in range(36):
            t += 0.2
            res_fat = combined.process_landmarks(_obs(t, ear=0.14, mar=0.06), timestamp=t)
        assert res_fat.fatigue.perclos is not None
        recent_before_loss = res_fat.fatigue.perclos.recent_value
        unsafe_sec_before_loss = res_fat.alerts.rest_recommendation.fatigue_unsafe_sec
        assert recent_before_loss is not None and recent_before_loss > 0.30
        assert unsafe_sec_before_loss >= 5.0

        # Face disappears (NO_FACE) for 15s -> must NOT decay recency PERCLOS or resolve incident/timer
        for _ in range(75):
            t += 0.2
            res_lost = combined.process_landmarks(
                _obs(t, status=LandmarkStatus.NO_FACE),
                timestamp=t,
            )
        assert res_lost.fatigue.state == FatigueState.TRACKING_UNAVAILABLE
        assert res_lost.fatigue.perclos is not None
        assert res_lost.fatigue.perclos.recent_value == recent_before_loss
        assert res_lost.alerts is not None
        assert res_lost.alerts.rest_recommendation.fatigue_unsafe_sec == unsafe_sec_before_loss
        assert len(res_lost.alerts.active_incidents) >= 1
        assert all(
            inc.lifecycle_state != AlertLifecycleState.RESOLVED
            for inc in res_lost.alerts.active_incidents
        )

        # Valid normal observations resume -> recovery proceeds cleanly afterward
        for _ in range(75):  # 15.0s normal
            t += 0.2
            res_after = combined.process_landmarks(_obs(t, ear=0.30, mar=0.06), timestamp=t)
        assert res_after.fatigue.state == FatigueState.NORMAL
        assert res_after.risk is not None and res_after.risk.risk_level == RiskLevel.LOW
        assert res_after.alerts is not None and res_after.alerts.buzzer_active is False
        assert res_after.alerts.rest_recommendation.fatigue_unsafe_sec == 0.0
    finally:
        combined.close()
