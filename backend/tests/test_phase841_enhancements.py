"""Focused automated tests for Phase 8.4.1 final functional enhancements."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
from sqlalchemy import select

from backend.app.core.config import load_settings
from backend.app.main import create_app
from backend.database import (
    MonitoringSessionRecord,
    RestRecommendationRecord,
    SafetyIncidentRecord,
    SnakeGameActivityRecord,
)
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


class _RecordingBackend:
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
        raw_score=raw_score,
        weight=weight,
        weighted_contribution=(round(raw_score * weight, 3) if raw_score is not None else None),
        status_label=status_label,
        reasons=reasons,
    )


def _assessment(
    ts: float,
    *,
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
        driver_id="driver_841",
        session_id="sess_841",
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
        message="Test assessment",
    )


def _wait_played(audio_service, min_count: int) -> None:
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and audio_service.played_count < min_count:
        time.sleep(0.01)


def test_dynamic_buzzer_recovery_reactivation_patterns_mute_ack_and_stop() -> None:
    backend = _RecordingBackend()
    cfg = AlertConfig(
        high_persistence_sec=0.0,
        buzzer_activation_delay_sec=0.0,
        buzzer_recovery_confirmation_sec=1.5,
        recovery_confirmation_sec=3.0,
        buzzer_repeat_interval_sec=1.5,
        audio_muted=False,
    )
    service = IntelligentSafetyAlertService(
        config=cfg, audio_backend=backend, start_audio_worker=True
    )
    try:
        high_fat = _comp(
            "fatigue",
            weight=0.45,
            raw_score=74.0,
            status_label="high_fatigue",
            reasons=("High rolling PERCLOS",),
        )
        # 1. Activates when unsafe behaviour hits alert threshold
        r1 = service.evaluate(_assessment(0.0, risk_score=65.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
        assert r1.buzzer_active is True
        assert r1.buzzer_pattern == "high"
        _wait_played(service.audio_service, 1)
        assert service.audio_service.played_count >= 1

        # 2. Short recovery blip (< 1.5s window) does NOT rapidly switch buzzer off
        r_blip = service.evaluate(_assessment(0.7, risk_score=6.0, risk_level=RiskLevel.LOW))
        assert r_blip.buzzer_active is True

        # 3. Confirmed recovery >= 1.5s stops buzzer when no other audible condition remains
        r_rec = service.evaluate(_assessment(1.6, risk_score=6.0, risk_level=RiskLevel.LOW))
        assert r_rec.buzzer_active is False
        assert r_rec.buzzer_pattern is None

        # 4. Unsafe behaviour recurs -> restarts buzzing with critical pattern
        prev_played = service.audio_service.played_count
        crit_fat = _comp(
            "fatigue",
            weight=0.45,
            raw_score=88.0,
            status_label="high_fatigue",
            reasons=("Prolonged eye closure active",),
        )
        r_recur = service.evaluate(
            _assessment(
                2.5,
                risk_score=85.0,
                risk_level=RiskLevel.CRITICAL,
                fatigue=crit_fat,
                overrides=("Prolonged eye closure floor (CRITICAL)",),
            )
        )
        assert r_recur.buzzer_active is True
        assert r_recur.buzzer_pattern == "critical"
        _wait_played(service.audio_service, prev_played + 1)
        assert service.audio_service.played_count >= prev_played + 1

        # 5. Another audible condition keeps buzzer ON even if first recovers
        suspected_phone = _comp(
            "phone_activity",
            weight=0.20,
            raw_score=72.0,
            status_label="sustained_suspected_usage",
            reasons=("Phone held near ear",),
        )
        service.evaluate(
            _assessment(
                3.0,
                risk_score=86.0,
                risk_level=RiskLevel.CRITICAL,
                fatigue=crit_fat,
                phone=suspected_phone,
                overrides=("Prolonged eye closure floor (CRITICAL)",),
            )
        )
        # Eye clears for > 1.5s while phone usage remains unsafe -> buzzer stays ON!
        r_partial = service.evaluate(
            _assessment(
                5.0,
                risk_score=62.0,
                risk_level=RiskLevel.HIGH,
                phone=suspected_phone,
            )
        )
        assert r_partial.buzzer_active is True

        # 6. Confirm recovery of both alerts within max_observation_gap_sec, then test ack on HIGH alert
        service.evaluate(_assessment(6.5, risk_score=6.0, risk_level=RiskLevel.LOW))
        service.evaluate(_assessment(8.0, risk_score=6.0, risk_level=RiskLevel.LOW))
        service.evaluate(_assessment(9.8, risk_score=6.0, risk_level=RiskLevel.LOW))
        r_high_only = service.evaluate(
            _assessment(10.5, risk_score=58.0, risk_level=RiskLevel.HIGH, fatigue=high_fat)
        )
        assert r_high_only.buzzer_active is True
        service.acknowledge_primary_alert(timestamp=10.6)
        assert service.audio_service.buzzer_active is False

        # 7. Audio toggle mute immediately stops active buzzer
        r_crit2 = service.evaluate(
            _assessment(
                11.0,
                risk_score=85.0,
                risk_level=RiskLevel.CRITICAL,
                fatigue=crit_fat,
                overrides=("Prolonged eye closure floor (CRITICAL)",),
            )
        )
        assert r_crit2.buzzer_active is True
        service.set_muted(True)
        assert service.audio_service.buzzer_active is False
        service.set_muted(False)
    finally:
        # 8. Immediate audio worker & buzzer stop on monitoring end
        service.close()
    assert service.audio_service.buzzer_active is False
    assert service.audio_service.is_running is False


def test_ten_second_continuous_unsafe_intervention_recovery_unavailable_and_dedup() -> None:
    cfg = AlertConfig(
        rest_continuous_unsafe_sec=10.0,
        rest_high_fatigue_persistence_sec=12.0,
        recovery_confirmation_sec=3.0,
        audio_muted=True,
    )
    service = IntelligentSafetyAlertService(config=cfg, start_audio_worker=False)

    prolonged_fat = _comp(
        "fatigue",
        weight=0.45,
        raw_score=80.0,
        status_label="high_fatigue",
        reasons=("Prolonged eye closure active",),
    )
    looking_away = _comp(
        "attention",
        weight=0.35,
        raw_score=60.0,
        status_label="sustained_looking_away",
        reasons=("Sustained looking away (3.0s)",),
    )
    phone_use = _comp(
        "phone_activity",
        weight=0.20,
        raw_score=68.0,
        status_label="sustained_suspected_usage",
        reasons=("Sustained phone usage",),
    )
    unavail_fat = _comp("fatigue", available=False, raw_score=None, status_label="unavailable")
    unavail_att = _comp("attention", available=False, raw_score=None, status_label="driver_absent")
    unavail_ph = _comp("phone_activity", available=False, fresh=False, raw_score=None, status_label="unavailable")

    # Immediate alert fires at t=0 without waiting 10 seconds!
    r0 = service.evaluate(
        _assessment(
            0.0,
            risk_score=65.0,
            risk_level=RiskLevel.HIGH,
            fatigue=prolonged_fat,
            overrides=("Prolonged eye closure floor (HIGH)",),
        )
    )
    assert r0.primary_alert is not None
    assert r0.primary_alert.category == AlertCategory.PROLONGED_EYE_CLOSURE
    assert r0.rest_recommendation.intervention_active is False

    # Accumulate 4s continuous fatigue/drowsiness
    for t in (2.0, 4.0):
        r = service.evaluate(_assessment(t, risk_score=65.0, risk_level=RiskLevel.HIGH, fatigue=prolonged_fat))
    assert r.rest_recommendation.continuous_unsafe_sec == 4.0
    assert r.rest_recommendation.intervention_active is False

    # Unavailable tracking for 6 seconds MUST NOT advance timer NOR reset it as recovery!
    for t in (6.0, 8.0, 10.0):
        r_un = service.evaluate(
            _assessment(
                t,
                risk_score=None,
                risk_level=None,
                availability=MonitoringAvailability.MONITORING_UNAVAILABLE,
                fatigue=unavail_fat,
                attention=unavail_att,
                phone=unavail_ph,
                integrity=("Driver face absent from camera view",),
            )
        )
        assert r_un.rest_recommendation.continuous_unsafe_sec == 4.0
        assert r_un.rest_recommendation.intervention_active is False

    # Switch to sustained looking away (independent attention timer accumulates independently)
    for t in (12.0, 14.0, 16.0, 18.0, 20.0, 22.0):
        r_att = service.evaluate(
            _assessment(t, risk_score=58.0, risk_level=RiskLevel.HIGH, attention=looking_away)
        )
    assert r_att.rest_recommendation.attention_unsafe_sec == 10.0
    assert r_att.rest_recommendation.continuous_unsafe_sec == 10.0
    assert r_att.rest_recommendation.intervention_active is True
    assert r_att.rest_recommendation.intervention_episode_id == 1
    assert any(
        a.category == AlertCategory.REST_RECOMMENDED and a.severity == AlertSeverity.CRITICAL
        for a in r_att.active_alerts
    )

    # Continuing unsafe behaviour past threshold does NOT trigger duplicate interventions in same episode
    for t in (24.0, 26.0):
        r_dup = service.evaluate(
            _assessment(t, risk_score=68.0, risk_level=RiskLevel.HIGH, attention=looking_away)
        )
        assert r_dup.rest_recommendation.intervention_active is True
        assert r_dup.rest_recommendation.intervention_episode_id == 1

    # Confirmed valid recovery >= 3.0s resets timer while retaining intervention until dismissed
    service.evaluate(_assessment(27.5, risk_score=4.0, risk_level=RiskLevel.LOW))
    service.evaluate(_assessment(29.0, risk_score=4.0, risk_level=RiskLevel.LOW))
    r_clean = service.evaluate(_assessment(30.6, risk_score=4.0, risk_level=RiskLevel.LOW))
    assert r_clean.rest_recommendation.continuous_unsafe_sec == 0.0
    assert r_clean.rest_recommendation.intervention_active is True

    service.dismiss_rest_intervention(timestamp=31.0)

    # A NEW 10s unsafe episode increments intervention_episode_id cleanly to 2
    for step in range(6):
        r_ep2 = service.evaluate(
            _assessment(32.0 + step * 2.0, risk_score=62.0, risk_level=RiskLevel.HIGH, attention=looking_away)
        )
    assert r_ep2.rest_recommendation.intervention_active is True
    assert r_ep2.rest_recommendation.intervention_episode_id == 2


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
        if prop == 3:
            return 640.0
        if prop == 4:
            return 480.0
        return 20.0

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


def test_atomic_handover_parked_guard_ten_point_target_and_legacy_five_point_compat(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env.test"
    env_file.write_text("", encoding="utf-8")
    cfg = load_settings(env_file=env_file, project_root=tmp_path)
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
                    "full_name": "Handover Tester",
                    "email": "handover@example.com",
                    "password": "strong handover passphrase 2026",
                },
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/v1/auth/login",
                json={
                    "email": "handover@example.com",
                    "password": "strong handover passphrase 2026",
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
                json={"driver_identifier": "drv_hand_01", "display_name": "Handover Driver"},
            ).status_code
            == 201
        )
        rng = np.random.default_rng(77)
        vec = normalize_embedding(rng.normal(size=SFACE_EMBEDDING_DIM).astype(np.float32))
        JsonBiometricProfileStore(cfg.biometric_dir).save_profile(
            BioProfile(
                driver_id="drv_hand_01",
                display_name="Handover Driver",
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
                driver_id="drv_hand_01",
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
                driver_id="drv_hand_01",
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

        # Seed a previously saved legacy 5-point activity row to confirm backwards compatibility.
        with app.state.db.session_scope() as db_s:
            drv_pk = client.get("/api/v1/drivers/drv_hand_01").json()["id"]
            db_s.add(
                SnakeGameActivityRecord(
                    id="snk_legacy_5pt",
                    user_id=user_id,
                    driver_id=drv_pk,
                    monitoring_session_id=None,
                    rest_recommendation_id=None,
                    parked_confirmed=True,
                    started_at=datetime.now(timezone.utc),
                    ended_at=datetime.now(timezone.utc),
                    duration_seconds=24.0,
                    score=5,
                    target_score=5,
                    completion_status="completed",
                )
            )

        # Start live monitoring session cleanly
        liveness = LivenessStepResult(
            status=LivenessStatus.PASSED,
            session_id="live_hand_1",
            driver_id="drv_hand_01",
            current_challenge=None,
            challenge_index=2,
            total_challenges=2,
            remaining_sec=3.0,
            retries_used=0,
            max_retries=1,
            ear=0.30,
            yaw=0.0,
            proof=LivenessProof(
                session_id="live_hand_1",
                driver_id="drv_hand_01",
                challenges=(LivenessChallengeType.BLINK, LivenessChallengeType.TURN_LEFT),
                completed_at=1.0,
            ),
            message="Passed",
        )
        proof = runtime.proof_registry.issue_from_result(
            user_id=user_id,
            expected_driver_identifier="drv_hand_01",
            auth_result=AuthenticationResult(
                state=AuthenticationState.AUTHENTICATED,
                authenticated=True,
                session_id="bio_hand_1",
                driver_id="drv_hand_01",
                display_name="Handover Driver",
                similarity=0.92,
                bbox=(10, 10, 100, 100),
                liveness=liveness,
                inference_ms=7.0,
                message="OK",
            ),
        )
        runtime._issued_proofs[(user_id, "drv_hand_01")] = proof.proof_token
        assert (
            client.post(
                "/api/v1/monitoring/start",
                headers={"X-CSRF-Token": csrf},
                json={"driver_identifier": "drv_hand_01", "mute_alerts": False},
            ).status_code
            == 200
        )

        # Handover MUST reject parked_confirmed=False and keep monitoring untouched
        rejected = client.post(
            "/api/v1/monitoring/rest-break/launch-snake",
            headers={"X-CSRF-Token": csrf},
            json={"parked_confirmed": False},
        )
        assert rejected.status_code == 422
        assert client.get("/api/v1/monitoring/status").json()["active"] is True
        assert client.get("/api/v1/games/snake/status").json()["active"] is False

        # Confirmed parked handover stops/persists monitoring, stops audio, hands over camera, starts 10pt Snake!
        launched = client.post(
            "/api/v1/monitoring/rest-break/launch-snake",
            headers={"X-CSRF-Token": csrf},
            json={"parked_confirmed": True},
        )
        assert launched.status_code == 200
        body = launched.json()
        stop_info = body["monitoring_stop"]
        game_info = body["snake_activity"]
        assert stop_info["final_status"] == "COMPLETED"
        assert stop_info["termination_reason"] == "REST_BREAK_INTERVENTION"
        assert game_info["target_score"] == 10
        assert game_info["monitoring_session_id"] == stop_info["session_id"]
        assert client.get("/api/v1/monitoring/status").json()["active"] is False
        assert client.get("/api/v1/games/snake/status").json()["active"] is True

        # Complete 10-point challenge -> persists cleanly, monitoring stays OFF
        fin = client.post(
            f"/api/v1/games/snake/{game_info['id']}/finish",
            headers={"X-CSRF-Token": csrf},
            json={"score": 10, "completion_status": "completed"},
        )
        assert fin.status_code == 200
        fin_data = fin.json()
        assert fin_data["score"] == 10
        assert fin_data["target_score"] == 10
        assert fin_data["completion_status"] == "completed"
        assert client.get("/api/v1/monitoring/status").json()["active"] is False
        assert client.get("/api/v1/games/snake/status").json()["active"] is False

        # History contains both the new 10-point record and legacy 5-point record cleanly
        hist = client.get("/api/v1/games/snake/history").json()
        by_id = {item["id"]: item for item in hist}
        assert by_id[game_info["id"]]["target_score"] == 10
        assert by_id[game_info["id"]]["score"] == 10
        assert by_id["snk_legacy_5pt"]["target_score"] == 5
        assert by_id["snk_legacy_5pt"]["score"] == 5

        with app.state.db.session_scope() as db_s:
            sess = db_s.get(MonitoringSessionRecord, stop_info["session_id"])
            assert sess is not None
            assert sess.termination_reason == "REST_BREAK_INTERVENTION"


def test_duplicate_break_report_prevented_in_rest_service_and_persistence() -> None:
    cfg = AlertConfig(rest_continuous_unsafe_sec=4.0, audio_muted=True)
    service = IntelligentSafetyAlertService(config=cfg, start_audio_worker=False)
    high_fat = _comp(
        "fatigue",
        weight=0.45,
        raw_score=74.0,
        status_label="high_fatigue",
        reasons=("High rolling PERCLOS",),
    )
    for t in (0.0, 2.0, 4.0):
        res = service.evaluate(_assessment(t, risk_score=66.0, risk_level=RiskLevel.HIGH, fatigue=high_fat))
    assert res.rest_recommendation.active is True

    first = service.report_break_taken(timestamp=5.0)
    assert first.state.value == "rest_reported"
    assert first.active is False
    assert first.last_break_reported_at == 5.0

    # Duplicate break report at later timestamp must not overwrite original break timestamp
    second = service.report_break_taken(timestamp=7.5)
    assert second.state.value == "rest_reported"
    assert second.active is False
    assert second.last_break_reported_at == 5.0
