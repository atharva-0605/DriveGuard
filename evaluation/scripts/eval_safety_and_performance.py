"""Evaluate Fatigue/Attention/Risk/Alert scenarios and benchmark Persistence optimization."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
import tracemalloc

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import load_settings
from backend.database import DatabaseManager, SessionStatus
from backend.safety.alerts import (
    AlertConfig,
    AlertLifecycleState,
    IntelligentSafetyAlertService,
    RestRecommendationState,
)
from backend.safety.risk import MonitoringAvailability, MultiSignalRiskEngine, RiskLevel
from backend.security.biometric_proof import BiometricProofRegistry
from backend.services.analytics_service import HistoricalAnalyticsService
from backend.services.driver_profile_service import DriverProfileManagementService
from backend.services.monitoring_session_service import MonitoringSessionService
from backend.vision.activity.types import (
    PhoneActivityAssessment,
    PhoneActivityState,
    PhoneActivitySubtype,
)
from backend.vision.attention.calibration import JsonAttentionCalibrationStore
from backend.vision.attention.combined import CombinedDriverMonitoringService
from backend.vision.attention.service import AttentionMonitoringService
from backend.vision.attention.types import (
    AttentionAssessment,
    AttentionCalibrationProfile,
    AttentionState,
    DirectionalMetricsSnapshot,
    HeadDirection,
    PresenceMetricsSnapshot,
    PresenceStatus,
)
from backend.vision.authentication.auth_service import AuthenticationResult, AuthenticationState
from backend.vision.authentication.embedder import normalize_embedding
from backend.vision.authentication.liveness import (
    LivenessChallengeType,
    LivenessProof,
    LivenessStatus,
    LivenessStepResult,
)
from backend.vision.authentication.storage import JsonBiometricProfileStore
from backend.vision.authentication.types import DriverProfile as BioDriverProfile
from backend.vision.fatigue.calibration import JsonCalibrationStore
from backend.vision.fatigue.service import FatigueMonitoringService
from backend.vision.fatigue.types import (
    DriverCalibrationProfile,
    EyeMetricsSnapshot,
    EyeState,
    FatigueAssessment,
    FatigueState,
    PerclosSnapshot,
    YawnMetricsSnapshot,
    YawnState,
)
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    FaceLandmarkService,
    HeadOrientation,
    LEFT_EYE_INDICES,
    LandmarkExtractionResult,
    LandmarkStatus,
    RIGHT_EYE_INDICES,
)
from backend.vision.object_detection.types import DetectedObject, DetectionStatus, ObjectDetectionResult


class _StubMPService(FaceLandmarkService):
    def __init__(self) -> None:
        super().__init__(landmarker_handle=object())

    def extract(self, frame: np.ndarray, *, timestamp: float | None = None) -> LandmarkExtractionResult:
        raise NotImplementedError


def _lm(
    ts: float,
    *,
    ear: float = 0.31,
    mar: float = 0.08,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    status: LandmarkStatus = LandmarkStatus.OK,
    face_count: int = 1,
) -> LandmarkExtractionResult:
    if status != LandmarkStatus.OK:
        return LandmarkExtractionResult(
            status=status, face_count=face_count, data=None, inference_ms=1.0, message=status.value
        )
    coords = np.zeros((478, 3), dtype=np.float32)
    coords[234, :2] = [0.35, 0.50]
    coords[454, :2] = [0.65, 0.50]
    coords[10, :2] = [0.50, 0.25]
    coords[152, :2] = [0.50, 0.75]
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
            mar=mar,
            head_orientation=HeadOrientation(yaw=yaw, pitch=pitch, roll=roll),
            timestamp=ts,
            inference_ms=1.0,
            frame_size=(640, 480),
        ),
        inference_ms=1.0,
        message="ok",
    )


def _make_fatigue(
    ts: float,
    *,
    state: FatigueState = FatigueState.NORMAL,
    tracking_valid: bool = True,
    prolonged: bool = False,
) -> FatigueAssessment:
    eye = (
        EyeMetricsSnapshot(
            state=EyeState.PROLONGED_CLOSURE if prolonged else EyeState.OPEN,
            ear=0.14 if prolonged else 0.31,
            blink_count=5,
            blinks_per_min=12.0,
            avg_blink_duration_sec=0.2,
            last_blink_duration_sec=0.2,
            current_closure_duration_sec=2.0 if prolonged else 0.0,
            prolonged_closure_active=prolonged,
            prolonged_closure_count=1 if (prolonged or state == FatigueState.ELEVATED_FATIGUE) else 0,
            new_blink_event=None,
            completed_closure_duration_sec=None,
        )
        if tracking_valid
        else None
    )
    elevated = state == FatigueState.ELEVATED_FATIGUE
    yawn = (
        YawnMetricsSnapshot(
            state=YawnState.CLOSED,
            mar=0.10,
            yawn_count=2 if elevated else 0,
            yawns_in_window=2 if elevated else 0,
            is_yawning=False,
            current_open_duration_sec=0.0,
            last_yawn_duration_sec=2.5 if elevated else None,
        )
        if tracking_valid
        else None
    )
    perclos = (
        PerclosSnapshot(
            value=0.30 if elevated else (0.35 if prolonged else 0.04),
            window_sec=60.0,
            valid_observation_sec=60.0,
            sustained_closed_sec=18.0 if elevated else 2.4,
            observation_coverage=1.0,
            sufficient_data=True,
        )
        if tracking_valid
        else None
    )
    return FatigueAssessment(
        state=state,
        timestamp=ts,
        driver_id="eval_drv",
        calibrated=True,
        tracking_valid=tracking_valid,
        ear=0.14 if prolonged else (0.31 if tracking_valid else None),
        mar=0.10 if tracking_valid else None,
        eye_metrics=eye,
        yawn_metrics=yawn,
        perclos=perclos,
        calibration_progress=None,
        contributing_reasons=("Prolonged eye closure",) if prolonged else (("Elevated PERCLOS / yawning",) if elevated else ()),
        inference_ms=10.0,
        message=state.value,
    )


def _make_attention(
    ts: float,
    *,
    state: AttentionState = AttentionState.ATTENTIVE,
    tracking_valid: bool = True,
    away_sec: float = 0.0,
) -> AttentionAssessment:
    dir_snap = (
        DirectionalMetricsSnapshot(
            direction=HeadDirection.LOOKING_LEFT if state != AttentionState.ATTENTIVE else HeadDirection.FORWARD,
            relative_yaw=0.25 if away_sec > 0 else 0.0,
            relative_pitch=0.0,
            relative_roll_deg=0.0,
            looking_away_active=(away_sec > 0),
            sustained_looking_away=(state == AttentionState.SUSTAINED_LOOKING_AWAY),
            current_looking_away_sec=away_sec,
            looking_away_count=1 if away_sec > 0 else 0,
            looking_away_in_window=1 if away_sec > 0 else 0,
        )
        if tracking_valid
        else None
    )
    pres = PresenceMetricsSnapshot(
        status=PresenceStatus.VALID_SINGLE_FACE if tracking_valid else PresenceStatus.DRIVER_ABSENT,
        face_count=1 if tracking_valid else 0,
        camera_available=True,
        current_absence_sec=0.0 if tracking_valid else 4.0,
        absence_count=0 if tracking_valid else 1,
    )
    return AttentionAssessment(
        state=state,
        timestamp=ts,
        driver_id="eval_drv",
        calibrated=True,
        tracking_valid=tracking_valid,
        direction=HeadDirection.LOOKING_LEFT if away_sec > 0 else (HeadDirection.FORWARD if tracking_valid else HeadDirection.UNKNOWN),
        relative_orientation=HeadOrientation(0.25 if away_sec > 0 else 0.0, 0.0, 0.0) if tracking_valid else None,
        directional_metrics=dir_snap,
        nod_metrics=None,
        presence_metrics=pres,
        calibration_progress=None,
        contributing_reasons=("Sustained looking away",) if state == AttentionState.SUSTAINED_LOOKING_AWAY else (),
        inference_ms=8.0,
        message=state.value,
    )


def _make_activity(
    ts: float,
    *,
    state: PhoneActivityState = PhoneActivityState.NO_PHONE_DETECTED,
    available: bool = True,
) -> tuple[PhoneActivityAssessment | None, ObjectDetectionResult | None]:
    if not available:
        return None, ObjectDetectionResult(
            status=DetectionStatus.UNAVAILABLE, detections=(), frame_id=1, timestamp=ts, inference_ms=0.0, available=False, message="unavailable"
        )
    has_phone = state != PhoneActivityState.NO_PHONE_DETECTED
    obj = ObjectDetectionResult(
        status=DetectionStatus.DETECTED if has_phone else DetectionStatus.NO_DETECTIONS,
        detections=(
            DetectedObject(67, "cell phone", 0.78, (180, 200, 45, 90)),
        )
        if has_phone
        else (),
        frame_id=1,
        timestamp=ts,
        inference_ms=45.0,
        available=True,
        message="ok",
    )
    act = PhoneActivityAssessment(
        timestamp=ts,
        state=state,
        subtype=PhoneActivitySubtype.NEAR_EAR if has_phone else PhoneActivitySubtype.NONE,
        associated_track_id=1 if has_phone else None,
        detection_confidence=0.78 if has_phone else None,
        spatial_association=None,
        regions=None,
        supporting_evidence=("Phone near ear",) if state in (PhoneActivityState.POSSIBLE_PHONE_USAGE, PhoneActivityState.SUSTAINED_SUSPECTED_USAGE) else (),
        heuristic_evidence_score=0.75 if state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE else 0.0,
        current_activity_duration_sec=3.5 if state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE else 0.0,
        activity_event_count=1 if state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE else 0,
        activities_in_window=1 if state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE else 0,
        observation_fresh=True,
        tracking_available=True,
        reasons=(),
        message=state.value,
    )
    return act, obj


def eval_fatigue_and_attention_controlled() -> dict[str, object]:
    """Validate FatigueMonitoringService & AttentionMonitoringService temporal events."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        f_store = JsonCalibrationStore(tmp_path / "fcal")
        a_store = JsonAttentionCalibrationStore(tmp_path / "acal")
        f_store.save(
            DriverCalibrationProfile(
                driver_id="eval_drv",
                baseline_ear=0.31,
                baseline_mar=0.09,
                ear_std=0.01,
                mar_std=0.02,
                ear_close_threshold=0.22,
                ear_open_threshold=0.25,
                mar_yawn_threshold=0.42,
                mar_yawn_release_threshold=0.32,
                sample_count=60,
                valid_duration_sec=10.0,
                calibrated_at="2026-12-13T00:00:00+00:00",
            )
        )
        a_store.save(
            AttentionCalibrationProfile(
                driver_id="eval_drv",
                baseline_yaw=0.0,
                baseline_pitch=0.0,
                baseline_roll=0.0,
                yaw_std=0.01,
                pitch_std=0.01,
                roll_std=0.5,
                sample_count=50,
                valid_duration_sec=6.0,
                calibrated_at="2026-12-13T00:00:00+00:00",
            )
        )
        settings = load_settings()
        stub_lm = _StubMPService()
        fatigue = FatigueMonitoringService(stub_lm, calibration_store=f_store, driver_id="eval_drv", settings=settings)
        attention = AttentionMonitoringService(stub_lm, calibration_store=a_store, driver_id="eval_drv", settings=settings)

        checks: dict[str, bool] = {}
        t = 1.0
        for _ in range(25):
            t += 0.2
            fatigue.process_landmarks(_lm(t, ear=0.31, mar=0.09), timestamp=t)
            attention.process_landmarks(_lm(t), timestamp=t)

        # 3 brief blinks
        for _ in range(3):
            t += 0.2
            fatigue.process_landmarks(_lm(t, ear=0.14), timestamp=t)
            t += 0.2
            fatigue.process_landmarks(_lm(t, ear=0.31), timestamp=t)
            t += 0.6
            fatigue.process_landmarks(_lm(t, ear=0.31), timestamp=t)
        checks["normal_blinks_counted_3_without_prolonged"] = (
            fatigue.process_landmarks(_lm(t + 0.2), timestamp=t + 0.2).eye_metrics.blink_count == 3
        )
        t += 0.4

        # Brief mouth open (speech filter)
        for _ in range(3):
            t += 0.2
            fatigue.process_landmarks(_lm(t, mar=0.55), timestamp=t)
        t += 0.3
        after_speech = fatigue.process_landmarks(_lm(t, mar=0.09), timestamp=t)
        checks["brief_mouth_open_rejected_as_yawn"] = after_speech.yawn_metrics.yawn_count == 0

        # Sustained yawn
        for _ in range(13):
            t += 0.2
            fatigue.process_landmarks(_lm(t, mar=0.60), timestamp=t)
        t += 0.2
        after_yawn = fatigue.process_landmarks(_lm(t, mar=0.09), timestamp=t)
        checks["sustained_yawn_detected_once"] = after_yawn.yawn_metrics.yawn_count == 1

        # Prolonged eye closure & PERCLOS
        closure_res = None
        for _ in range(12):
            t += 0.2
            closure_res = fatigue.process_landmarks(_lm(t, ear=0.13), timestamp=t)
        checks["prolonged_closure_and_perclos"] = bool(
            closure_res
            and closure_res.eye_metrics
            and closure_res.eye_metrics.prolonged_closure_active
            and closure_res.state in (FatigueState.HIGH_FATIGUE, FatigueState.ELEVATED_FATIGUE)
            and closure_res.perclos is not None
            and closure_res.perclos.value > 0.0
        )

        # Missing landmarks never falsely safe/attentive
        miss_f = fatigue.process_landmarks(_lm(t + 0.2, status=LandmarkStatus.NO_FACE, face_count=0), timestamp=t + 0.2)
        miss_a = attention.process_landmarks(_lm(t + 0.2, status=LandmarkStatus.NO_FACE, face_count=0), timestamp=t + 0.2)
        checks["missing_landmarks_never_normal_or_attentive"] = (
            miss_f.state == FatigueState.TRACKING_UNAVAILABLE
            and (miss_f.eye_metrics is None or miss_f.eye_metrics.state != EyeState.CLOSED)
            and miss_a.state != AttentionState.ATTENTIVE
        )

        # Sustained looking away, nod, absence
        t_a = 100.0
        for _ in range(15):
            t_a += 0.2
            attention.process_landmarks(_lm(t_a), timestamp=t_a)
        away_res = None
        for _ in range(13):
            t_a += 0.2
            away_res = attention.process_landmarks(_lm(t_a, yaw=0.28), timestamp=t_a)
        checks["sustained_looking_away_detected"] = bool(away_res and away_res.state == AttentionState.SUSTAINED_LOOKING_AWAY)

        for _ in range(5):
            t_a += 0.2
            attention.process_landmarks(_lm(t_a), timestamp=t_a)
        nod_res = None
        for p in (0.14, 0.20, 0.22, 0.14, 0.02, 0.0):
            t_a += 0.2
            nod_res = attention.process_landmarks(_lm(t_a, pitch=p), timestamp=t_a)
        checks["head_nod_detected"] = bool(nod_res and nod_res.nod_metrics and nod_res.nod_metrics.nod_count >= 1)

        abs_res = None
        for _ in range(18):
            t_a += 0.2
            abs_res = attention.process_landmarks(_lm(t_a, status=LandmarkStatus.NO_FACE, face_count=0), timestamp=t_a)
        checks["sustained_driver_absence_detected"] = bool(abs_res and abs_res.state == AttentionState.DRIVER_ABSENT)

    return {
        "total_checks": len(checks),
        "passed_checks": sum(1 for v in checks.values() if v),
        "checks": checks,
    }


def eval_risk_and_alerts() -> dict[str, object]:
    """Validate all 12 MultiSignalRiskEngine + IntelligentSafetyAlertService deterministic scenarios."""
    engine = MultiSignalRiskEngine()
    alerts = IntelligentSafetyAlertService(
        config=AlertConfig(
            audio_muted=True,
            moderate_persistence_sec=1.5,
            high_escalation_interval_sec=3.0,
            rest_high_fatigue_persistence_sec=2.5,
            high_cooldown_sec=4.0,
        ),
        start_audio_worker=False,
    )
    risk_latencies: list[float] = []
    alert_latencies: list[float] = []
    scenarios: dict[str, bool] = {}

    def step(ts: float, fat: FatigueAssessment, att: AttentionAssessment, act_tuple):
        act, obj = act_tuple
        t0 = time.perf_counter()
        rk = engine.assess(fatigue=fat, attention=att, phone_activity=act, object_detection=obj, timestamp=ts)
        risk_latencies.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        al = alerts.evaluate(rk)
        alert_latencies.append((time.perf_counter() - t1) * 1000.0)
        return rk, al

    # 1. Normal monitoring -> LOW risk, zero safety alerts
    engine.reset_session("eval_drv", session_id="s_eval")
    alerts.reset_session()
    r1, a1 = step(1.0, _make_fatigue(1.0), _make_attention(1.0), _make_activity(1.0))
    scenarios["normal_monitoring_low_risk_no_alerts"] = r1.risk_level == RiskLevel.LOW and a1.primary_alert is None

    # 2. Isolated elevated fatigue -> MODERATE risk + warning after persistence
    engine.reset_session("eval_drv", session_id="s_eval2")
    alerts.reset_session()
    r2 = a2 = None
    for dt in (1.0, 2.0, 3.0):
        r2, a2 = step(dt, _make_fatigue(dt, state=FatigueState.ELEVATED_FATIGUE), _make_attention(dt), _make_activity(dt))
    scenarios["isolated_elevated_fatigue"] = bool(r2 and r2.risk_level == RiskLevel.MODERATE and a2 and a2.primary_alert is not None)

    # 3. Prolonged eye closure -> immediate HIGH/CRITICAL + immediate alert bypasses delay
    engine.reset_session("eval_drv", session_id="s_eval3")
    alerts.reset_session()
    r3, a3 = step(1.0, _make_fatigue(1.0, state=FatigueState.HIGH_FATIGUE, prolonged=True), _make_attention(1.0), _make_activity(1.0))
    scenarios["prolonged_eye_closure_immediate"] = bool(
        r3.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        and a3.primary_alert is not None
        and a3.primary_alert.category.value == "prolonged_eye_closure"
    )

    # 4. Sustained looking away -> elevated/moderate+ risk
    engine.reset_session("eval_drv", session_id="s_eval4")
    alerts.reset_session()
    for dt in (1.0, 2.0, 3.0):
        r4, a4 = step(dt, _make_fatigue(dt), _make_attention(dt, state=AttentionState.SUSTAINED_LOOKING_AWAY, away_sec=2.5), _make_activity(dt))
    scenarios["sustained_looking_away"] = bool(r4.risk_level != RiskLevel.LOW and a4.primary_alert is not None)

    # 5. Phone present alone vs Sustained suspected phone usage
    engine.reset_session("eval_drv", session_id="s_eval5")
    alerts.reset_session()
    r5_pres, a5_pres = step(1.0, _make_fatigue(1.0), _make_attention(1.0), _make_activity(1.0, state=PhoneActivityState.PHONE_PRESENT))
    r5_use = a5_use = None
    for dt in (2.0, 3.0, 4.0):
        r5_use, a5_use = step(dt, _make_fatigue(dt), _make_attention(dt), _make_activity(dt, state=PhoneActivityState.SUSTAINED_SUSPECTED_USAGE))
    scenarios["phone_present_safe_vs_suspected_usage"] = bool(
        r5_pres.risk_level == RiskLevel.LOW
        and a5_pres.primary_alert is None
        and r5_use and r5_use.risk_level != RiskLevel.LOW
        and a5_use and a5_use.primary_alert is not None
    )

    # 6. Multiple simultaneous severe indicators -> CRITICAL risk
    engine.reset_session("eval_drv", session_id="s_eval6")
    alerts.reset_session()
    r6, a6 = step(
        1.0,
        _make_fatigue(1.0, state=FatigueState.HIGH_FATIGUE, prolonged=True),
        _make_attention(1.0, state=AttentionState.SUSTAINED_LOOKING_AWAY, away_sec=3.0),
        _make_activity(1.0, state=PhoneActivityState.SUSTAINED_SUSPECTED_USAGE),
    )
    scenarios["multiple_severe_indicators_critical"] = r6.risk_level == RiskLevel.CRITICAL and a6.primary_alert is not None

    # 7. Partial monitoring availability
    engine.reset_session("eval_drv", session_id="s_eval7")
    alerts.reset_session()
    r7, _ = step(1.0, _make_fatigue(1.0), _make_attention(1.0), _make_activity(1.0, available=False))
    scenarios["partial_monitoring_flagged"] = r7.availability == MonitoringAvailability.PARTIAL_MONITORING and r7.is_partial_score

    # 8. Complete tracking loss -> NEVER falsely classified LOW/safe
    r8, a8 = step(2.0, _make_fatigue(2.0, state=FatigueState.TRACKING_UNAVAILABLE, tracking_valid=False), _make_attention(2.0, state=AttentionState.DRIVER_ABSENT, tracking_valid=False), _make_activity(2.0, available=False))
    scenarios["complete_tracking_loss_never_safe"] = r8.risk_score is None and r8.risk_level is None and r8.availability != MonitoringAvailability.AVAILABLE

    # 9-12. Cooldown, escalation, acknowledgment, rest recommendation, recovery hysteresis
    engine.reset_session("eval_drv", session_id="s_eval9")
    alerts.reset_session()
    a_esc = None
    for k in range(10):
        ts = 1.0 + k * 0.5
        _, a_esc = step(ts, _make_fatigue(ts, state=FatigueState.HIGH_FATIGUE, prolonged=True), _make_attention(ts), _make_activity(ts))
    assert a_esc is not None and a_esc.primary_alert is not None
    unique_before_ack = a_esc.total_unique_alerts
    rest_triggered = a_esc.rest_recommendation.state != RestRecommendationState.NOT_RECOMMENDED
    escalated_or_repeated = a_esc.total_escalations >= 1 or a_esc.primary_alert.notification_count >= 1
    acked = alerts.acknowledge_primary_alert(timestamp=6.2)
    r_after_ack, a_after_ack = step(6.5, _make_fatigue(6.5, state=FatigueState.HIGH_FATIGUE, prolonged=True), _make_attention(6.5), _make_activity(6.5))
    ack_preserves_risk = bool(acked and r_after_ack.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL))

    # Recovery over hysteresis window
    r_rec = a_rec = None
    for j in range(16):
        ts = 7.0 + j * 0.5
        r_rec, a_rec = step(ts, _make_fatigue(ts), _make_attention(ts), _make_activity(ts))
    scenarios["cooldown_dedup_no_flooding"] = unique_before_ack <= 3
    scenarios["escalation_and_rest_triggered"] = escalated_or_repeated and rest_triggered
    scenarios["acknowledgement_does_not_clear_risk"] = ack_preserves_risk
    scenarios["recovery_hysteresis_resolves_cleanly"] = bool(
        r_rec and r_rec.risk_level == RiskLevel.LOW and a_rec and a_rec.primary_alert is None
    )

    return {
        "total_scenarios": len(scenarios),
        "passed_scenarios": sum(1 for v in scenarios.values() if v),
        "scenario_results": scenarios,
        "avg_risk_latency_ms": round(statistics.mean(risk_latencies), 4),
        "avg_alert_latency_ms": round(statistics.mean(alert_latencies), 4),
    }


def benchmark_persistence_coalescing() -> dict[str, object]:
    """Benchmark 600 ticks (60s @ 10 Hz) on isolated SQLite comparing pre- vs post-optimization."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg_isolated = load_settings(project_root=tmp_path)
        cfg_isolated.ensure_directories()
        db = DatabaseManager(db_path=cfg_isolated.database_path, settings=cfg_isolated)
        db.initialize()

        try:
            # Seed temporary benchmark user & driver
            from backend.services.account_service import AccountAuthenticationService

            acct = AccountAuthenticationService(db, settings=cfg_isolated)
            user = acct.register(full_name="Bench User", email="bench@example.com", password="bench strong passphrase 2026")
            store = JsonBiometricProfileStore(cfg_isolated.biometric_dir)
            bvec = normalize_embedding(np.ones(128, dtype=np.float32))
            store.save_profile(
                BioDriverProfile(
                    driver_id="driver_bench",
                    display_name="Bench Driver",
                    embeddings=(bvec,),
                    centroid=bvec,
                    created_at="2026-12-13T00:00:00+00:00",
                    updated_at="2026-12-13T00:00:00+00:00",
                    sample_count=5,
                    consent_confirmed=True,
                )
            )

            drv_svc = DriverProfileManagementService(db, settings=cfg_isolated)
            drv_svc.link_existing_biometric_profile(
                user_id=user.id, driver_identifier="driver_bench", explicit_owner_authorization=True
            )

            reg = BiometricProofRegistry()
            liv_step = LivenessStepResult(
                status=LivenessStatus.PASSED,
                session_id="bench_liv",
                driver_id="driver_bench",
                current_challenge=None,
                challenge_index=2,
                total_challenges=2,
                remaining_sec=0.0,
                retries_used=0,
                max_retries=1,
                ear=0.31,
                yaw=0.0,
                proof=LivenessProof(
                    session_id="bench_liv",
                    driver_id="driver_bench",
                    challenges=(LivenessChallengeType.BLINK, LivenessChallengeType.TURN_LEFT),
                    completed_at=1.0,
                ),
                message="ok",
            )
            proof = reg.issue_from_result(
                user_id=user.id,
                expected_driver_identifier="driver_bench",
                auth_result=AuthenticationResult(
                    state=AuthenticationState.AUTHENTICATED,
                    authenticated=True,
                    session_id="bench_auth",
                    driver_id="driver_bench",
                    display_name="Bench Driver",
                    similarity=0.88,
                    bbox=(100, 100, 100, 100),
                    liveness=liv_step,
                    inference_ms=20.0,
                    message="ok",
                ),
            )

            stub_lm = _StubMPService()
            combined = CombinedDriverMonitoringService(
                stub_lm,
                driver_id="driver_bench",
                settings=cfg_isolated,
                enable_risk_engine=True,
                enable_safety_alerts=True,
                mute_alerts=True,
            )
            sess_svc = MonitoringSessionService(db, proof_registry=reg, settings=cfg_isolated)
            handle = sess_svc.start_authenticated_session(
                user_id=user.id,
                driver_identifier="driver_bench",
                biometric_proof_token=proof.proof_token,
                combined_service=combined,
                start_persistence_worker=True,
            )

            # Force calibrated state in memory quickly without mutating disk files
            combined.fatigue._apply_profile(
                DriverCalibrationProfile(
                    driver_id="driver_bench",
                    baseline_ear=0.31,
                    baseline_mar=0.09,
                    ear_std=0.01,
                    mar_std=0.02,
                    ear_close_threshold=0.22,
                    ear_open_threshold=0.25,
                    mar_yawn_threshold=0.42,
                    mar_yawn_release_threshold=0.32,
                    sample_count=60,
                    valid_duration_sec=10.0,
                    calibrated_at="2026-12-13T00:00:00+00:00",
                )
            )
            combined.attention._apply_profile(
                AttentionCalibrationProfile(
                    driver_id="driver_bench",
                    baseline_yaw=0.0,
                    baseline_pitch=0.0,
                    baseline_roll=0.0,
                    yaw_std=0.01,
                    pitch_std=0.01,
                    roll_std=0.5,
                    sample_count=50,
                    valid_duration_sec=6.0,
                    calibrated_at="2026-12-13T00:00:00+00:00",
                )
            )

            t0 = handle.started_at_monotonic
            enqueue_latencies_ms: list[float] = []
            # 600 ticks @ 0.1s = 60.0s simulated session with sustained fatigue + looking away incidents
            for i in range(600):
                ts = t0 + (i + 1) * 0.1
                # Alternate between sustained risk (ticks 50..450) and normal/recovery (ticks 0..49, 451..599)
                ear_val = 0.14 if 50 <= i <= 450 else 0.31
                yaw_val = 0.28 if 100 <= i <= 350 else 0.0
                res = combined.process_landmarks(
                    _lm(ts, ear=ear_val, yaw=yaw_val), timestamp=ts
                )
                tq = time.perf_counter()
                sess_svc.record_monitoring_update(res, monotonic_now=ts)
                enqueue_latencies_ms.append((time.perf_counter() - tq) * 1000.0)

            report = sess_svc.end_session(
                status=SessionStatus.COMPLETED,
                termination_reason="BENCHMARK_END",
                monotonic_end=t0 + 60.0,
            )
            pm = report.persistence_metrics
            detail = HistoricalAnalyticsService(db).get_session_detail(
                user_id=user.id, session_id=handle.session_id
            )
            combined.close()
        finally:
            db.dispose()

        return {
            "simulated_ticks": 600,
            "simulated_duration_sec": 60.0,
            "write_batches": pm.write_batches,
            "incidents_written": pm.incidents_written,
            "coalesced_incidents": pm.coalesced_incidents,
            "snapshots_written": pm.snapshots_written,
            "coalesced_snapshots": pm.coalesced_snapshots,
            "alert_events_written": pm.alert_events_written,
            "rest_records_written": pm.rest_records_written,
            "failed_batches": pm.failed_batches,
            "persisted_unique_incidents": len(detail.incidents) if detail else 0,
            "avg_enqueue_overhead_ms": round(statistics.mean(enqueue_latencies_ms), 4),
            "phase_6_1_pre_optimization_baseline": {
                "write_batches": 544,
                "incidents_written": 1723,
                "avg_enqueue_overhead_ms": 0.267,
            },
        }


def evaluate() -> dict[str, object]:
    tracemalloc.start()
    fat_att = eval_fatigue_and_attention_controlled()
    risk_alt = eval_risk_and_alerts()
    persist_bench = benchmark_persistence_coalescing()
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "fatigue_attention_controlled": fat_att,
        "risk_alerts_controlled": risk_alt,
        "persistence_benchmark_60s": persist_bench,
        "peak_eval_python_tracemalloc_mb": round(peak_mem_bytes / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
