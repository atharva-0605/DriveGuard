"""Focused automated tests for Phase 5.1 MultiSignalRiskEngine and integration."""

from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.safety.risk import (
    MonitoringAvailability,
    MultiSignalRiskEngine,
    RiskConfig,
    RiskLevel,
    RiskTrend,
)
from backend.vision.activity import (
    PhoneActivityAssessment,
    PhoneActivityState,
    PhoneActivitySubtype,
)
from backend.vision.attention import (
    AttentionAssessment,
    AttentionState,
    CombinedDriverMonitoringService,
    DirectionalMetricsSnapshot,
    HeadDirection,
    JsonAttentionCalibrationStore,
    NodMetricsSnapshot,
    PresenceMetricsSnapshot,
    PresenceStatus,
)
from backend.vision.fatigue import (
    DriverCalibrator,
    EyeMetricsSnapshot,
    EyeState,
    FatigueAssessment,
    FatigueState,
    JsonCalibrationStore,
    PerclosSnapshot,
    YawnMetricsSnapshot,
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
)
from backend.vision.object_detection import (
    CELL_PHONE_CLASS_ID,
    DetectedObject,
    DetectionStatus,
    ObjectDetectionResult,
)


def _fatigue(
    state: FatigueState,
    *,
    timestamp: float = 1.0,
    prolonged_active: bool = False,
    closure_dur: float = 0.0,
    perclos: float = 0.0,
    perclos_ready: bool = True,
    yawns_win: int = 0,
    tracking_valid: bool = True,
) -> FatigueAssessment:
    return FatigueAssessment(
        state=state,
        timestamp=timestamp,
        driver_id="driver_01",
        calibrated=(state != FatigueState.CALIBRATING),
        tracking_valid=tracking_valid,
        ear=0.14 if prolonged_active else 0.30,
        mar=0.07,
        eye_metrics=EyeMetricsSnapshot(
            state=EyeState.PROLONGED_CLOSURE if prolonged_active else EyeState.OPEN,
            ear=0.14 if prolonged_active else 0.30,
            blink_count=2,
            blinks_per_min=12.0,
            avg_blink_duration_sec=0.18,
            last_blink_duration_sec=0.18,
            current_closure_duration_sec=closure_dur,
            prolonged_closure_active=prolonged_active,
            prolonged_closure_count=1 if prolonged_active else 0,
            new_blink_event=None,
            completed_closure_duration_sec=None,
        ),
        yawn_metrics=YawnMetricsSnapshot(
            state=YawnState.CLOSED,
            mar=0.07,
            yawn_count=yawns_win,
            yawns_in_window=yawns_win,
            is_yawning=False,
            current_open_duration_sec=0.0,
            last_yawn_duration_sec=None,
        ),
        perclos=PerclosSnapshot(
            value=perclos,
            window_sec=60.0,
            valid_observation_sec=30.0 if perclos_ready else 2.0,
            sustained_closed_sec=perclos * 30.0,
            observation_coverage=0.50 if perclos_ready else 0.03,
            sufficient_data=perclos_ready,
        ),
        calibration_progress=None,
        contributing_reasons=(state.value,),
        inference_ms=2.0,
        message=state.value,
    )


def _attention(
    state: AttentionState,
    *,
    timestamp: float = 1.0,
    away_sec: float = 0.0,
    nods_win: int = 0,
    tracking_valid: bool = True,
    presence_status: PresenceStatus = PresenceStatus.VALID_SINGLE_FACE,
) -> AttentionAssessment:
    direction = (
        HeadDirection.LOOKING_LEFT
        if state in (AttentionState.LOOKING_AWAY, AttentionState.SUSTAINED_LOOKING_AWAY)
        else HeadDirection.FORWARD
    )
    return AttentionAssessment(
        state=state,
        timestamp=timestamp,
        driver_id="driver_01",
        calibrated=(state != AttentionState.CALIBRATING),
        tracking_valid=tracking_valid,
        direction=direction,
        relative_orientation=HeadOrientation(0.0, 0.0, 0.0) if tracking_valid else None,
        directional_metrics=DirectionalMetricsSnapshot(
            direction=direction,
            relative_yaw=0.0,
            relative_pitch=0.0,
            relative_roll_deg=0.0,
            looking_away_active=(away_sec > 0.0),
            sustained_looking_away=(state == AttentionState.SUSTAINED_LOOKING_AWAY),
            current_looking_away_sec=away_sec,
            looking_away_count=1 if state == AttentionState.SUSTAINED_LOOKING_AWAY else 0,
            looking_away_in_window=1 if state == AttentionState.SUSTAINED_LOOKING_AWAY else 0,
        ),
        nod_metrics=NodMetricsSnapshot(
            nod_count=nods_win,
            nods_in_window=nods_win,
            smoothed_pitch_delta=0.0,
            nod_in_progress=False,
            last_nod_duration_sec=None,
            new_nod_event=None,
            recent_events=(),
        ),
        presence_metrics=PresenceMetricsSnapshot(
            status=presence_status,
            face_count=1 if tracking_valid else 0,
            camera_available=(presence_status != PresenceStatus.CAMERA_UNAVAILABLE),
            current_absence_sec=3.5 if presence_status == PresenceStatus.DRIVER_ABSENT else 0.0,
            absence_count=0,
        ),
        calibration_progress=None,
        contributing_reasons=(state.value,),
        inference_ms=2.0,
        message=state.value,
    )


def _activity(
    state: PhoneActivityState,
    *,
    timestamp: float = 1.0,
    subtype: PhoneActivitySubtype = PhoneActivitySubtype.NONE,
    duration_sec: float = 0.0,
    score: float = 0.0,
    fresh: bool = True,
    tracking: bool = True,
) -> PhoneActivityAssessment:
    return PhoneActivityAssessment(
        timestamp=timestamp,
        state=state,
        subtype=subtype,
        associated_track_id=1 if state != PhoneActivityState.NO_PHONE_DETECTED else None,
        detection_confidence=0.80 if state != PhoneActivityState.NO_PHONE_DETECTED else None,
        spatial_association=None,
        regions=None,
        supporting_evidence=(state.value,) if score > 0.0 else (),
        heuristic_evidence_score=score,
        current_activity_duration_sec=duration_sec,
        activity_event_count=1 if state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE else 0,
        activities_in_window=1 if state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE else 0,
        observation_fresh=fresh,
        tracking_available=tracking,
        reasons=(state.value,),
        message=state.value,
    )


def test_risk_config_weight_validation() -> None:
    cfg = RiskConfig()
    assert pytest.approx(cfg.weight_fatigue + cfg.weight_attention + cfg.weight_phone_activity) == 1.0

    with pytest.raises(ValueError, match="non-negative"):
        RiskConfig(weight_fatigue=-0.1, weight_attention=0.6, weight_phone_activity=0.5)
    with pytest.raises(ValueError, match="sum to 1.0"):
        RiskConfig(weight_fatigue=0.5, weight_attention=0.5, weight_phone_activity=0.5)


def test_normal_monitoring_and_phone_presence_produce_low_risk() -> None:
    engine = MultiSignalRiskEngine()
    res_clear = engine.assess(
        fatigue=_fatigue(FatigueState.NORMAL, timestamp=1.0),
        attention=_attention(AttentionState.ATTENTIVE, timestamp=1.0),
        phone_activity=_activity(PhoneActivityState.NO_PHONE_DETECTED, timestamp=1.0),
        timestamp=1.0,
    )
    assert res_clear.availability == MonitoringAvailability.AVAILABLE
    assert res_clear.risk_level == RiskLevel.LOW
    assert res_clear.risk_score == 0.0
    assert "Low observed risk" in res_clear.message

    # Simple phone presence must NOT increase risk independently.
    res_present = engine.assess(
        fatigue=_fatigue(FatigueState.NORMAL, timestamp=1.2),
        attention=_attention(AttentionState.ATTENTIVE, timestamp=1.2),
        phone_activity=_activity(PhoneActivityState.PHONE_PRESENT, timestamp=1.2),
        timestamp=1.2,
    )
    assert res_present.phone_activity_risk.raw_score == 0.0
    assert res_present.risk_level == RiskLevel.LOW
    assert res_present.risk_score == 0.0


def test_prolonged_closure_override_and_concurrent_critical_escalation() -> None:
    engine = MultiSignalRiskEngine()

    # Prolonged eye closure immediately overrides into HIGH even when attention/phone are normal.
    high_res = engine.assess(
        fatigue=_fatigue(FatigueState.HIGH_FATIGUE, prolonged_active=True, closure_dur=1.4, timestamp=1.0),
        attention=_attention(AttentionState.ATTENTIVE, timestamp=1.0),
        phone_activity=_activity(PhoneActivityState.NO_PHONE_DETECTED, timestamp=1.0),
        timestamp=1.0,
    )
    assert high_res.risk_level == RiskLevel.HIGH
    assert high_res.risk_score is not None and high_res.risk_score >= 60.0
    assert any("Prolonged eye closure" in o for o in high_res.applied_severity_overrides)

    # Multiple concurrent severe signals -> CRITICAL with interaction adjustment.
    crit_res = engine.assess(
        fatigue=_fatigue(FatigueState.HIGH_FATIGUE, prolonged_active=True, closure_dur=1.6, timestamp=1.5),
        attention=_attention(AttentionState.SUSTAINED_LOOKING_AWAY, away_sec=2.5, timestamp=1.5),
        phone_activity=_activity(
            PhoneActivityState.SUSTAINED_SUSPECTED_USAGE,
            subtype=PhoneActivitySubtype.NEAR_EAR,
            duration_sec=3.5,
            score=0.85,
            timestamp=1.5,
        ),
        timestamp=1.5,
    )
    assert crit_res.risk_level == RiskLevel.CRITICAL
    assert crit_res.risk_score is not None and crit_res.risk_score >= 78.0
    assert crit_res.interaction_bonus > 0.0
    assert len(crit_res.applied_severity_overrides) >= 2


def test_partial_stale_and_unavailable_monitoring_handling() -> None:
    engine = MultiSignalRiskEngine()

    # All unavailable -> MONITORING_UNAVAILABLE and risk_score=None (never LOW)
    unavail = engine.assess(
        fatigue=_fatigue(FatigueState.TRACKING_UNAVAILABLE, tracking_valid=False, timestamp=1.0),
        attention=_attention(
            AttentionState.DRIVER_ABSENT,
            tracking_valid=False,
            presence_status=PresenceStatus.DRIVER_ABSENT,
            timestamp=1.0,
        ),
        phone_activity=_activity(
            PhoneActivityState.TRACKING_UNAVAILABLE,
            fresh=False,
            tracking=False,
            timestamp=1.0,
        ),
        timestamp=1.0,
    )
    assert unavail.availability == MonitoringAvailability.MONITORING_UNAVAILABLE
    assert unavail.risk_score is None
    assert unavail.risk_level is None
    assert "Driver face absent" in " ".join(unavail.monitoring_integrity_conditions)

    # Stale phone activity -> PARTIAL_MONITORING, fatigue+attention preserved without renormalizing weights
    partial = engine.assess(
        fatigue=_fatigue(FatigueState.NORMAL, timestamp=2.0),
        attention=_attention(AttentionState.ATTENTIVE, timestamp=2.0),
        phone_activity=_activity(
            PhoneActivityState.INSUFFICIENT_EVIDENCE,
            fresh=False,
            tracking=True,
            timestamp=2.0,
        ),
        timestamp=2.0,
    )
    assert partial.availability == MonitoringAvailability.PARTIAL_MONITORING
    assert partial.is_partial_score is True
    assert "phone_activity" in partial.unavailable_components
    assert partial.risk_score == 0.0


def test_temporal_recovery_hysteresis_trend_dedup_and_reset() -> None:
    cfg = RiskConfig(recovery_confirm_sec=3.0, hysteresis_margin=5.0)
    engine = MultiSignalRiskEngine(config=cfg)

    # 1. Escalate to HIGH via prolonged eye closure across 4 frames (should log only 1 event)
    for i in range(4):
        res = engine.assess(
            fatigue=_fatigue(FatigueState.HIGH_FATIGUE, prolonged_active=True, closure_dur=1.4, timestamp=1.0 + i * 0.2),
            attention=_attention(AttentionState.ATTENTIVE, timestamp=1.0 + i * 0.2),
            phone_activity=_activity(PhoneActivityState.NO_PHONE_DETECTED, timestamp=1.0 + i * 0.2),
            timestamp=1.0 + i * 0.2,
        )
    assert res.risk_level == RiskLevel.HIGH
    assert len(res.recent_risk_events) == 1

    # 2. Return to normal indicators: recovery must hold HIGH until smoothed drops <=45 AND >=3.0s elapsed
    t = 2.0
    for _ in range(10):  # 2.0s elapsed -> still cannot drop to LOW/MODERATE before 3.0s confirm
        t += 0.2
        rec_mid = engine.assess(
            fatigue=_fatigue(FatigueState.NORMAL, timestamp=t),
            attention=_attention(AttentionState.ATTENTIVE, timestamp=t),
            phone_activity=_activity(PhoneActivityState.NO_PHONE_DETECTED, timestamp=t),
            timestamp=t,
        )
    assert rec_mid.risk_trend == RiskTrend.FALLING

    # Continue normal observations past 3.0s recovery confirmation
    for _ in range(25):
        t += 0.2
        rec_done = engine.assess(
            fatigue=_fatigue(FatigueState.NORMAL, timestamp=t),
            attention=_attention(AttentionState.ATTENTIVE, timestamp=t),
            phone_activity=_activity(PhoneActivityState.NO_PHONE_DETECTED, timestamp=t),
            timestamp=t,
        )
    assert rec_done.risk_level == RiskLevel.LOW

    # Reset clears events and assigns new session_id
    old_sid = engine.session_id
    new_sid = engine.reset_session("driver_02")
    assert new_sid != old_sid
    after = engine.assess(
        fatigue=_fatigue(FatigueState.NORMAL, timestamp=20.0),
        attention=_attention(AttentionState.ATTENTIVE, timestamp=20.0),
        phone_activity=_activity(PhoneActivityState.NO_PHONE_DETECTED, timestamp=20.0),
        timestamp=20.0,
    )
    assert after.recent_risk_events == ()
    assert after.driver_id == "driver_02"


def test_combined_monitoring_service_integrates_risk_engine(tmp_path: Path) -> None:
    app_settings = load_settings(project_root=tmp_path)
    fat_store = JsonCalibrationStore(tmp_path / "fat")
    att_store = JsonAttentionCalibrationStore(tmp_path / "att")

    coords = np.zeros((478, 3), dtype=np.float32)
    coords[234, :2] = [0.40, 0.45]
    coords[454, :2] = [0.60, 0.45]
    coords[10, :2] = [0.50, 0.29]
    coords[152, :2] = [0.50, 0.61]

    def _obs(ts: float) -> LandmarkExtractionResult:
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
                timestamp=ts,
                inference_ms=2.0,
                mouth=coords[list(INNER_MOUTH_INDICES), :2],
                mar=0.06,
                frame_size=(640, 480),
            ),
            inference_ms=2.0,
            message="ok",
        )

    fat_cal = DriverCalibrator(driver_id="driver_01", store=fat_store, settings=app_settings, target_duration_sec=1.0, min_samples=4)
    from backend.vision.attention import AttentionCalibrator
    att_cal = AttentionCalibrator(driver_id="driver_01", store=att_store, settings=app_settings, target_duration_sec=1.0, min_samples=4)
    for i in range(5):
        o = _obs(1.0 + i * 0.3)
        fat_cal.process_landmarks(o)
        att_cal.process_landmarks(o)

    combined = CombinedDriverMonitoringService(
        FaceLandmarkService(landmarker_handle=object()),
        driver_id="driver_01",
        settings=app_settings,
        fatigue_calibration_store=fat_store,
        attention_calibration_store=att_store,
        enable_activity_monitoring=True,
        enable_risk_engine=True,
    )
    combined.fatigue.startup_min_observation_sec = 1.0
    combined.attention.startup_min_observation_sec = 1.0

    for i in range(6):
        t = 10.0 + i * 0.4
        res = combined.process_landmarks(
            _obs(t),
            timestamp=t,
            object_detection=ObjectDetectionResult(
                status=DetectionStatus.NO_DETECTIONS,
                detections=(),
                frame_id=i + 1,
                timestamp=t,
                inference_ms=30.0,
                available=True,
                message="none",
            ),
        )

    assert res.risk is not None
    assert res.risk.availability == MonitoringAvailability.AVAILABLE
    assert res.risk.risk_level == RiskLevel.LOW
