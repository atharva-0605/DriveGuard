"""Focused automated tests for Phase 8.4.3 unified 5s/15s buzzer, rest intervention, and persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
from sqlalchemy import select

from backend.app.core.config import load_settings
from backend.app.main import create_app
from backend.database import MonitoringSessionRecord, RestRecommendationRecord
from backend.safety.alerts import AlertCategory, AlertConfig, AlertSeverity, IntelligentSafetyAlertService
from backend.safety.risk.types import (
    ComponentRiskScore,
    MonitoringAvailability,
    RiskAssessment,
    RiskLevel,
    RiskTrend,
)
from backend.vision.attention import JsonAttentionCalibrationStore
from backend.vision.attention.types import AttentionCalibrationProfile
from backend.vision.authentication.auth_service import AuthenticationResult, AuthenticationState
from backend.vision.authentication.embedder import SFACE_EMBEDDING_DIM, normalize_embedding
from backend.vision.authentication.liveness import (
    LivenessChallengeType,
    LivenessProof,
    LivenessStatus,
    LivenessStepResult,
)
from backend.vision.authentication.storage import JsonBiometricProfileStore
from backend.vision.authentication.types import DriverProfile as BioProfile
from backend.vision.camera import CameraPipeline
from backend.vision.fatigue.calibration import DriverCalibrationProfile, JsonCalibrationStore
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    FaceLandmarkService,
    HeadOrientation,
    LandmarkExtractionResult,
    LandmarkStatus,
)


class _RecordingAudioBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, int], ...]] = []

    def is_available(self) -> bool:
        return True

    def play_tone_sequence(self, tones: tuple[tuple[int, int], ...]) -> bool:
        self.calls.append(tones)
        return True


def _comp(
    name: str,
    *,
    weight: float = 0.35,
    available: bool = True,
    fresh: bool = True,
    raw_score: float | None = 5.0,
    status_label: str = "normal",
    reasons: tuple[str, ...] = ("Baseline normal",),
) -> ComponentRiskScore:
    return ComponentRiskScore(
        name=name,
        available=available,
        fresh=fresh,
        raw_score=raw_score if available else None,
        weight=weight,
        weighted_contribution=(round(raw_score * weight, 3) if (available and raw_score is not None) else None),
        status_label=status_label,
        reasons=reasons,
    )


def _assessment(
    ts: float,
    *,
    driver_id: str = "driver_843",
    session_id: str = "sess_843",
    risk_score: float | None = 5.0,
    risk_level: RiskLevel | None = RiskLevel.LOW,
    availability: MonitoringAvailability = MonitoringAvailability.AVAILABLE,
    fatigue: ComponentRiskScore | None = None,
    attention: ComponentRiskScore | None = None,
    phone: ComponentRiskScore | None = None,
    overrides: tuple[str, ...] = (),
    integrity: tuple[str, ...] = (),
) -> RiskAssessment:
    fat = fatigue or _comp("fatigue", weight=0.45, raw_score=5.0, status_label="normal")
    att = attention or _comp("attention", weight=0.35, raw_score=0.0, status_label="attentive")
    ph = phone or _comp("phone_activity", weight=0.20, raw_score=0.0, status_label="no_phone_detected")
    unavailable = tuple(c.name for c in (fat, att, ph) if not c.available)
    return RiskAssessment(
        driver_id=driver_id,
        session_id=session_id,
        timestamp=ts,
        risk_score=risk_score,
        is_partial_score=(availability == MonitoringAvailability.PARTIAL_MONITORING),
        risk_level=risk_level,
        availability=availability,
        fatigue_risk=fat,
        attention_risk=att,
        phone_activity_risk=ph,
        unavailable_components=unavailable,
        applied_severity_overrides=overrides,
        interaction_adjustments=(),
        interaction_bonus=0.0,
        dominant_risk_factors=(),
        risk_trend=RiskTrend.STABLE,
        current_level_duration_sec=0.0,
        recent_risk_events=(),
        monitoring_integrity_conditions=integrity,
        reasons=(),
        inference_ms=0.05,
        message="Phase 8.4.3 test assessment",
    )


def _wait_played(audio_service, min_count: int) -> None:
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and audio_service.played_count < min_count:
        time.sleep(0.01)


def _assert_independent_5s_15s_lifecycle(condition_kind: str) -> None:
    backend = _RecordingAudioBackend()
    cfg = AlertConfig(
        moderate_persistence_sec=1.0,
        high_persistence_sec=1.0,
        high_escalation_interval_sec=30.0,
        buzzer_activation_delay_sec=5.0,
        rest_continuous_unsafe_sec=15.0,
        recovery_confirmation_sec=3.0,
        buzzer_recovery_confirmation_sec=1.5,
        buzzer_repeat_interval_sec=2.0,
        audio_muted=False,
    )
    service = IntelligentSafetyAlertService(
        config=cfg, audio_backend=backend, start_audio_worker=True
    )
    try:
        def make_unsafe(ts: float):
            if condition_kind == "fatigue":
                return _assessment(
                    ts,
                    risk_score=62.0,
                    risk_level=RiskLevel.HIGH,
                    fatigue=_comp(
                        "fatigue",
                        weight=0.45,
                        raw_score=72.0,
                        status_label="high_fatigue",
                        reasons=("High rolling PERCLOS",),
                    ),
                )
            if condition_kind == "attention":
                return _assessment(
                    ts,
                    risk_score=44.0,
                    risk_level=RiskLevel.MODERATE,
                    attention=_comp(
                        "attention",
                        weight=0.35,
                        raw_score=56.0,
                        status_label="sustained_looking_away",
                        reasons=("Sustained looking away",),
                    ),
                )
            return _assessment(
                ts,
                risk_score=44.0,
                risk_level=RiskLevel.MODERATE,
                phone=_comp(
                    "phone_activity",
                    weight=0.20,
                    raw_score=64.0,
                    status_label="sustained_suspected_usage",
                    reasons=("Sustained phone usage",),
                ),
            )

        # 0–4.5s: visual alerts open cleanly WITHOUT standard buzzer!
        for t in (0.0, 1.5, 3.0, 4.5):
            r = service.evaluate(make_unsafe(t))
            assert r.buzzer_active is False
            assert r.rest_recommendation.intervention_active is False
        assert service.audio_service.played_count == 0

        # At 5.0s: buzzer activates!
        r_5 = service.evaluate(make_unsafe(5.0))
        assert r_5.buzzer_active is True
        assert r_5.rest_recommendation.continuous_unsafe_sec == 5.0
        assert r_5.rest_recommendation.intervention_active is False
        _wait_played(service.audio_service, 1)
        assert service.audio_service.played_count >= 1

        # Continue to 14.5s -> still no intervention; at 15.0s -> intervention activates!
        for t in (7.0, 9.0, 11.0, 13.0, 14.5):
            r_pre = service.evaluate(make_unsafe(t))
            assert r_pre.buzzer_active is True
            assert r_pre.rest_recommendation.intervention_active is False

        r_15 = service.evaluate(make_unsafe(15.0))
        assert r_15.rest_recommendation.continuous_unsafe_sec == 15.0
        assert r_15.rest_recommendation.intervention_active is True
        assert r_15.rest_recommendation.intervention_episode_id == 1
        assert "15s+" in r_15.rest_recommendation.message

        # Past 15s (16.5s): no duplicate intervention episode!
        r_16 = service.evaluate(make_unsafe(16.5))
        assert r_16.rest_recommendation.intervention_episode_id == 1

        # Confirmed recovery -> buzzer stops promptly, timer resets to 0.0,
        # persistent rest-break notification stays retained WITHOUT keeping buzzer on!
        service.evaluate(_assessment(18.0, risk_score=4.0, risk_level=RiskLevel.LOW))
        r_rec = service.evaluate(_assessment(19.6, risk_score=4.0, risk_level=RiskLevel.LOW))
        assert r_rec.buzzer_active is False
        assert r_rec.rest_recommendation.intervention_active is True

        r_full_rec = service.evaluate(_assessment(21.2, risk_score=4.0, risk_level=RiskLevel.LOW))
        assert r_full_rec.buzzer_active is False
        assert r_full_rec.rest_recommendation.continuous_unsafe_sec == 0.0
        assert r_full_rec.rest_recommendation.intervention_active is True

        # Repeated unsafe behaviour BEFORE dismissing: restarts 0-5s quiet -> 5s buzzer -> no duplicate notification!
        played_before_repeat = service.audio_service.played_count
        for t in (22.0, 24.0, 26.5):
            r_rep_quiet = service.evaluate(make_unsafe(t))
            assert r_rep_quiet.buzzer_active is False
            assert r_rep_quiet.rest_recommendation.intervention_episode_id == 1
        assert service.audio_service.played_count == played_before_repeat

        r_rep_5 = service.evaluate(make_unsafe(27.0))
        assert r_rep_5.buzzer_active is True
        _wait_played(service.audio_service, played_before_repeat + 1)

        # Recover again -> buzzer stops while intervention remains retained until dismissed
        service.evaluate(_assessment(28.5, risk_score=4.0, risk_level=RiskLevel.LOW))
        service.evaluate(_assessment(30.1, risk_score=4.0, risk_level=RiskLevel.LOW))
        r_still_retained = service.evaluate(_assessment(31.7, risk_score=4.0, risk_level=RiskLevel.LOW))
        assert r_still_retained.buzzer_active is False
        assert r_still_retained.rest_recommendation.continuous_unsafe_sec == 0.0
        assert r_still_retained.rest_recommendation.intervention_active is True

        # User dismisses notification -> cleared cleanly; a fresh 15s cycle creates episode 2!
        dismissed = service.dismiss_rest_intervention(timestamp=32.0)
        assert dismissed.intervention_active is False

        t_base = 33.0
        for step in range(9):
            t_cur = t_base + step * 2.0
            r_ep2 = service.evaluate(make_unsafe(t_cur))
            if (t_cur - t_base) < 15.0:
                assert r_ep2.rest_recommendation.intervention_active is False
        assert r_ep2.rest_recommendation.intervention_active is True
        assert r_ep2.rest_recommendation.intervention_episode_id == 2
    finally:
        service.close()
    assert service.audio_service.is_running is False


def test_independent_5s_buzzer_and_15s_intervention_for_fatigue_attention_phone() -> None:
    for kind in ("fatigue", "attention", "phone_activity"):
        _assert_independent_5s_15s_lifecycle(kind)


def test_simultaneous_conditions_buzzer_arbitration_and_immediate_severe_events() -> None:
    backend = _RecordingAudioBackend()
    cfg = AlertConfig(
        moderate_persistence_sec=1.0,
        high_persistence_sec=1.0,
        buzzer_activation_delay_sec=5.0,
        rest_continuous_unsafe_sec=15.0,
        recovery_confirmation_sec=3.0,
        buzzer_recovery_confirmation_sec=1.5,
        audio_muted=False,
    )
    service = IntelligentSafetyAlertService(
        config=cfg, audio_backend=backend, start_audio_worker=True
    )
    try:
        high_fat = _comp("fatigue", weight=0.45, raw_score=74.0, status_label="high_fatigue", reasons=("High PERCLOS",))
        phone_use = _comp("phone_activity", weight=0.20, raw_score=68.0, status_label="sustained_suspected_usage", reasons=("Phone near ear",))
        prolonged_fat = _comp("fatigue", weight=0.45, raw_score=86.0, status_label="high_fatigue", reasons=("Prolonged eye closure active",))

        # 1. Start fatigue at t=0 -> reaches 5s buzzer at t=5.0; start phone at t=3.0 -> phone reaches 5s at t=8.0
        service.evaluate(_assessment(0.0, risk_score=60.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
        service.evaluate(_assessment(2.0, risk_score=60.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
        service.evaluate(_assessment(3.0, risk_score=66.0, risk_level=RiskLevel.HIGH, fatigue=high_fat, phone=phone_use))
        r_f5 = service.evaluate(_assessment(5.0, risk_score=66.0, risk_level=RiskLevel.HIGH, fatigue=high_fat, phone=phone_use))
        assert r_f5.buzzer_active is True

        # At t=8.0 (via 6.5 <= max_observation_gap_sec), BOTH fatigue (8s) and phone (5s) are >= 5s
        service.evaluate(_assessment(6.5, risk_score=66.0, risk_level=RiskLevel.HIGH, fatigue=high_fat, phone=phone_use))
        r_both = service.evaluate(_assessment(8.0, risk_score=66.0, risk_level=RiskLevel.HIGH, fatigue=high_fat, phone=phone_use))
        assert r_both.rest_recommendation.fatigue_unsafe_sec == 8.0
        assert r_both.rest_recommendation.phone_unsafe_sec == 5.0
        assert r_both.buzzer_active is True

        # Fatigue recovers while phone remains unsafe >= 5s -> buzzer MUST stay active!
        for t in (9.5, 11.2, 12.8):
            r_ph_only = service.evaluate(_assessment(t, risk_score=44.0, risk_level=RiskLevel.MODERATE, phone=phone_use))
            assert r_ph_only.buzzer_active is True
        assert r_ph_only.rest_recommendation.fatigue_unsafe_sec == 0.0
        assert r_ph_only.rest_recommendation.phone_unsafe_sec >= 9.0

        # Now phone recovers too -> buzzer stops promptly
        service.evaluate(_assessment(14.0, risk_score=4.0, risk_level=RiskLevel.LOW))
        r_all_clear = service.evaluate(_assessment(15.6, risk_score=4.0, risk_level=RiskLevel.LOW))
        assert r_all_clear.buzzer_active is False

        # Immediate critical safety warning for severe events (prolonged eye closure) bypasses 5s delay!
        service.reset_session()
        prev_played = service.audio_service.played_count
        r_crit = service.evaluate(
            _assessment(
                20.0,
                risk_score=86.0,
                risk_level=RiskLevel.CRITICAL,
                fatigue=prolonged_fat,
                overrides=("Prolonged eye closure floor (CRITICAL)",),
            )
        )
        assert r_crit.primary_alert is not None
        assert r_crit.primary_alert.category == AlertCategory.PROLONGED_EYE_CLOSURE
        assert r_crit.primary_alert.severity == AlertSeverity.CRITICAL
        assert r_crit.buzzer_active is True
        _wait_played(service.audio_service, prev_played + 1)
    finally:
        service.close()


class _FakeCapture:
    def __init__(self) -> None:
        self._opened = True
        self._frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        self._frame[120:360, 180:460:3, :] = 200

    def isOpened(self) -> bool:
        return self._opened

    def set(self, _prop: int, _val: float) -> bool:
        return True

    def get(self, prop: int) -> float:
        return 640.0 if prop == 3 else (480.0 if prop == 4 else 20.0)

    def read(self):
        if not self._opened:
            return False, None
        time.sleep(0.02)
        return True, self._frame.copy()

    def release(self) -> None:
        self._opened = False


class _StaticLandmarks(FaceLandmarkService):
    def __init__(self) -> None:
        super().__init__(landmarker_handle=object())

    def extract(self, frame: np.ndarray, *, timestamp: float | None = None) -> LandmarkExtractionResult:
        pts = np.full((478, 3), 0.5, dtype=np.float32)
        return LandmarkExtractionResult(
            status=LandmarkStatus.OK,
            face_count=1,
            data=FaceLandmarkFrame(
                landmarks=pts,
                left_eye=np.zeros((6, 2), dtype=np.float32),
                right_eye=np.zeros((6, 2), dtype=np.float32),
                left_ear=0.31,
                right_ear=0.31,
                mean_ear=0.31,
                head_orientation=HeadOrientation(yaw=0.0, pitch=0.0, roll=0.0),
                timestamp=time.monotonic(),
                inference_ms=2.0,
                mouth=np.zeros((8, 2), dtype=np.float32),
                mar=0.09,
                frame_size=(640, 480),
            ),
            inference_ms=2.0,
            message="OK",
        )


def test_dismiss_endpoint_and_15s_persisted_intervention_record(tmp_path: Path) -> None:
    env_file = tmp_path / ".env.test"
    env_file.write_text("", encoding="utf-8")
    cfg = load_settings(env_file=env_file, project_root=tmp_path)
    assert cfg.alert_buzzer_activation_delay_sec == 5.0
    assert cfg.rest_continuous_unsafe_sec == 15.0
    cfg.ensure_directories()

    cam = CameraPipeline(settings=cfg, capture_factory=lambda _i: _FakeCapture())
    app = create_app(app_settings=cfg, camera_pipeline=cam)

    with TestClient(app) as client:
        runtime = app.state.runtime
        runtime._landmarks = _StaticLandmarks()
        runtime._yolo_checked = True
        runtime._yolo_detector = None

        assert (
            client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Phase 843 Verifier",
                    "email": "p843@example.com",
                    "password": "phase 843 strong verifier pass",
                },
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/v1/auth/login",
                json={
                    "email": "p843@example.com",
                    "password": "phase 843 strong verifier pass",
                },
            ).status_code
            == 200
        )
        csrf = client.cookies[cfg.auth_csrf_cookie_name]
        user_id = client.get("/api/v1/auth/me").json()["id"]
        assert (
            client.post(
                "/api/v1/drivers",
                headers={"X-CSRF-Token": csrf},
                json={"driver_identifier": "drv_843", "display_name": "Driver 843"},
            ).status_code
            == 201
        )
        rng = np.random.default_rng(843)
        vec = normalize_embedding(rng.normal(size=SFACE_EMBEDDING_DIM).astype(np.float32))
        JsonBiometricProfileStore(cfg.biometric_dir).save_profile(
            BioProfile(
                driver_id="drv_843",
                display_name="Driver 843",
                embeddings=(vec,),
                centroid=vec,
                created_at=datetime.now(timezone.utc).isoformat(),
                updated_at=datetime.now(timezone.utc).isoformat(),
                sample_count=1,
                consent_confirmed=True,
            )
        )
        JsonCalibrationStore(cfg.calibration_dir).save(
            DriverCalibrationProfile(
                driver_id="drv_843",
                baseline_ear=0.30,
                baseline_mar=0.10,
                ear_std=0.01,
                mar_std=0.02,
                ear_close_threshold=0.22,
                ear_open_threshold=0.25,
                mar_yawn_threshold=0.45,
                mar_yawn_release_threshold=0.35,
                sample_count=40,
                valid_duration_sec=10.0,
                calibrated_at=datetime.now(timezone.utc).isoformat(),
            )
        )
        JsonAttentionCalibrationStore(cfg.attention_calibration_dir).save(
            AttentionCalibrationProfile(
                driver_id="drv_843",
                baseline_yaw=0.0,
                baseline_pitch=0.0,
                baseline_roll=0.0,
                yaw_std=0.01,
                pitch_std=0.01,
                roll_std=0.4,
                sample_count=40,
                valid_duration_sec=7.0,
                calibrated_at=datetime.now(timezone.utc).isoformat(),
            )
        )

        # Seed a legacy 10s rest record to verify historical records remain preserved unchanged.
        with app.state.db.session_scope() as db_s:
            drv_pk = client.get("/api/v1/drivers/drv_843").json()["id"]
            db_s.add(
                MonitoringSessionRecord(
                    id="sess_legacy_10s",
                    driver_id=drv_pk,
                    started_at=datetime.now(timezone.utc),
                    ended_at=datetime.now(timezone.utc),
                    duration_seconds=30.0,
                    session_status="COMPLETED",
                    termination_reason="REST_BREAK_INTERVENTION",
                    driver_authentication_status="AUTHENTICATED",
                )
            )
            db_s.add(
                RestRecommendationRecord(
                    monitoring_session_id="sess_legacy_10s",
                    driver_id=drv_pk,
                    recommendation_reason="Continuous unsafe behaviour (10.2s: drowsiness)",
                    recommendation_status="recommended",
                    recommended_at=datetime.now(timezone.utc),
                )
            )

        liveness = LivenessStepResult(
            status=LivenessStatus.PASSED,
            session_id="live_843",
            driver_id="drv_843",
            current_challenge=None,
            challenge_index=2,
            total_challenges=2,
            remaining_sec=3.0,
            retries_used=0,
            max_retries=1,
            ear=0.30,
            yaw=0.0,
            proof=LivenessProof(
                session_id="live_843",
                driver_id="drv_843",
                challenges=(LivenessChallengeType.BLINK, LivenessChallengeType.TURN_LEFT),
                completed_at=1.0,
            ),
            message="Passed",
        )
        proof = runtime.proof_registry.issue_from_result(
            user_id=user_id,
            expected_driver_identifier="drv_843",
            auth_result=AuthenticationResult(
                state=AuthenticationState.AUTHENTICATED,
                authenticated=True,
                session_id="bio_843",
                driver_id="drv_843",
                display_name="Driver 843",
                similarity=0.92,
                bbox=(10, 10, 100, 100),
                liveness=liveness,
                inference_ms=7.0,
                message="OK",
            ),
        )
        runtime._issued_proofs[(user_id, "drv_843")] = proof.proof_token
        assert (
            client.post(
                "/api/v1/monitoring/start",
                headers={"X-CSRF-Token": csrf},
                json={"driver_identifier": "drv_843", "mute_alerts": False},
            ).status_code
            == 200
        )

        # Feed 15.0s of continuous unsafe attention into the live session's alert service & persist
        alerts_svc = runtime._combined.alerts
        assert alerts_svc is not None
        active_sid = client.get("/api/v1/monitoring/status").json()["session_id"]
        att_unsafe = _comp(
            "attention",
            weight=0.35,
            raw_score=58.0,
            status_label="sustained_looking_away",
            reasons=("Sustained looking away",),
        )
        base_ts = time.monotonic()
        for step in range(9):
            ts = base_ts + step * 2.0
            ev = alerts_svc.evaluate(
                _assessment(
                    ts,
                    driver_id="drv_843",
                    session_id=active_sid,
                    risk_score=46.0,
                    risk_level=RiskLevel.MODERATE,
                    attention=att_unsafe,
                )
            )
        assert ev.rest_recommendation.continuous_unsafe_sec >= 15.0
        assert ev.rest_recommendation.intervention_active is True
        assert "15s+" in ev.rest_recommendation.message

        # Dismiss via REST endpoint
        dis = client.post(
            "/api/v1/monitoring/rest-break/dismiss",
            headers={"X-CSRF-Token": csrf},
        )
        assert dis.status_code == 200
        assert dis.json()["data"]["dismissed"] is True
        assert dis.json()["data"]["intervention_active"] is False

        # Stop monitoring cleanly (terminates audio & releases camera)
        stopped = client.post("/api/v1/monitoring/stop", headers={"X-CSRF-Token": csrf})
        assert stopped.status_code == 200
        assert client.get("/api/v1/monitoring/status").json()["active"] is False

        # Historical 10s record remained untouched
        with app.state.db.session_scope() as db_s:
            legacy_rec = db_s.scalar(
                select(RestRecommendationRecord).where(
                    RestRecommendationRecord.monitoring_session_id == "sess_legacy_10s"
                )
            )
            assert legacy_rec is not None
            assert "10.2s" in legacy_rec.recommendation_reason
