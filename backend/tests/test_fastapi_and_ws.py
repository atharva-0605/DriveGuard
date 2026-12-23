"""Focused FastAPI REST and WebSocket integration tests for Phase 6.2."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import threading
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from backend.app.core.config import load_settings, settings as repo_settings
from backend.app.main import create_app
from backend.database import DatabaseManager, MonitoringSessionRecord, SessionStatus
from backend.vision.attention.calibration import JsonAttentionCalibrationStore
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
from backend.vision.authentication.types import DriverProfile as BiometricDriverProfile
from backend.vision.camera import CameraError, CameraPipeline
from backend.vision.fatigue.calibration import JsonCalibrationStore
from backend.vision.fatigue.types import DriverCalibrationProfile


class _FakeCapture:
    """Thread-safe synthetic BGR webcam capture returning deterministic sharp frames."""

    def __init__(self, *, fail_open: bool = False) -> None:
        self._opened = not fail_open
        self._frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        self._frame[100:380, 180:460:2, :] = 210

    def isOpened(self) -> bool:
        return self._opened

    def set(self, _prop: int, _val: float) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == 3:  # CAP_PROP_FRAME_WIDTH
            return 640.0
        if prop == 4:  # CAP_PROP_FRAME_HEIGHT
            return 480.0
        return 20.0

    def read(self):
        if not self._opened:
            return False, None
        time.sleep(0.02)
        return True, self._frame.copy()

    def release(self) -> None:
        self._opened = False


def _isolated_settings(tmp_path):
    cfg = replace(
        load_settings(project_root=tmp_path),
        yunet_model_path=repo_settings.yunet_model_path,
        sface_model_path=repo_settings.sface_model_path,
        face_landmarker_model_path=repo_settings.face_landmarker_model_path,
        yolo_model_path=repo_settings.yolo_model_path,
        risk_snapshot_interval_sec=1.0,
    )
    cfg.ensure_directories()
    return cfg


def _seed_local_driver(cfg, driver_id: str = "driver_api_01") -> None:
    bio = JsonBiometricProfileStore(cfg.biometric_dir)
    vec = normalize_embedding(np.ones(SFACE_EMBEDDING_DIM, dtype=np.float32))
    bio.save_profile(
        BiometricDriverProfile(
            driver_id=driver_id,
            display_name="API Test Driver",
            embeddings=(vec,),
            centroid=vec,
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat(),
            sample_count=5,
            consent_confirmed=True,
        )
    )
    JsonCalibrationStore(cfg.calibration_dir).save(
        DriverCalibrationProfile(
            driver_id=driver_id,
            baseline_ear=0.30,
            baseline_mar=0.10,
            ear_std=0.01,
            mar_std=0.01,
            ear_close_threshold=0.22,
            ear_open_threshold=0.25,
            mar_yawn_threshold=0.45,
            mar_yawn_release_threshold=0.35,
            sample_count=50,
            valid_duration_sec=10.0,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
    )
    JsonAttentionCalibrationStore(cfg.attention_calibration_dir).save(
        AttentionCalibrationProfile(
            driver_id=driver_id,
            baseline_yaw=0.0,
            baseline_pitch=0.0,
            baseline_roll=0.0,
            yaw_std=0.02,
            pitch_std=0.02,
            roll_std=1.0,
            sample_count=40,
            valid_duration_sec=8.0,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
    )


def _issue_verified_proof(app, user_id: int, driver_id: str) -> None:
    liveness = LivenessStepResult(
        status=LivenessStatus.PASSED,
        session_id="live_api_1",
        driver_id=driver_id,
        current_challenge=None,
        challenge_index=2,
        total_challenges=2,
        remaining_sec=4.0,
        retries_used=0,
        max_retries=1,
        ear=0.30,
        yaw=0.0,
        proof=LivenessProof(
            session_id="live_api_1",
            driver_id=driver_id,
            challenges=(LivenessChallengeType.BLINK, LivenessChallengeType.TURN_LEFT),
            completed_at=10.0,
        ),
        message="Passed",
    )
    auth_res = AuthenticationResult(
        state=AuthenticationState.AUTHENTICATED,
        authenticated=True,
        session_id="bio_api_1",
        driver_id=driver_id,
        display_name="API Test Driver",
        similarity=0.89,
        bbox=(10, 10, 100, 100),
        liveness=liveness,
        inference_ms=12.0,
        message="Authenticated",
    )
    proof = app.state.runtime.proof_registry.issue_from_result(
        user_id=user_id,
        expected_driver_identifier=driver_id,
        auth_result=auth_res,
    )
    app.state.runtime._issued_proofs[(user_id, driver_id)] = proof.proof_token


def test_health_auth_csrf_and_cross_account_isolation(tmp_path) -> None:
    cfg = _isolated_settings(tmp_path)
    cam = CameraPipeline(settings=cfg, capture_factory=lambda _i: _FakeCapture())
    app = create_app(app_settings=cfg, camera_pipeline=cam)

    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        ready = client.get("/api/v1/ready")
        assert ready.status_code == 200
        assert ready.json()["foreign_keys_enabled"] is True

        # Protected endpoints reject anonymous calls
        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.get("/api/v1/drivers").status_code == 401

        # Register & login User A
        r1 = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "User Alpha",
                "email": "alpha@example.com",
                "password": "alpha strong passphrase 2026",
            },
        )
        assert r1.status_code == 201
        user_a_id = r1.json()["id"]

        login_a = client.post(
            "/api/v1/auth/login",
            json={"email": "alpha@example.com", "password": "alpha strong passphrase 2026"},
        )
        assert login_a.status_code == 200
        csrf_a = login_a.json()["csrf_token"]
        assert client.get("/api/v1/auth/me").json()["email"] == "alpha@example.com"

        # Cookie-authenticated state mutation without CSRF header fails closed (403)
        no_csrf = client.post(
            "/api/v1/drivers",
            json={"driver_identifier": "driver_a1", "display_name": "Driver A1"},
        )
        assert no_csrf.status_code == 403

        # Valid CSRF creates driver & returns empty analytics safely
        drv_res = client.post(
            "/api/v1/drivers",
            headers={"X-CSRF-Token": csrf_a},
            json={"driver_identifier": "driver_a1", "display_name": "Driver A1"},
        )
        assert drv_res.status_code == 201
        ov = client.get("/api/v1/analytics/overview").json()
        assert ov["total_sessions"] == 0

        # Cannot claim pre-existing local unlinked biometric profile via plain POST /drivers
        _seed_local_driver(cfg, "driver_existing")
        claim = client.post(
            "/api/v1/drivers",
            headers={"X-CSRF-Token": csrf_a},
            json={"driver_identifier": "driver_existing", "display_name": "Claimed"},
        )
        assert claim.status_code == 403

        # Logout revokes session cookie cleanly
        out = client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf_a})
        assert out.status_code == 200
        assert client.get("/api/v1/auth/me").status_code == 401

        # Login User B in second TestClient and verify ownership isolation
        with TestClient(app) as client_b:
            r2 = client_b.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "User Beta",
                    "email": "beta@example.com",
                    "password": "beta strong passphrase 2026",
                },
            )
            assert r2.status_code == 201
            lb = client_b.post(
                "/api/v1/auth/login",
                json={"email": "beta@example.com", "password": "beta strong passphrase 2026"},
            )
            assert lb.status_code == 200
            csrf_b = lb.json()["csrf_token"]
            assert client_b.get("/api/v1/drivers").json() == []
            assert client_b.get("/api/v1/drivers/driver_a1").status_code == 404

            # Password change revokes active session
            pw = client_b.post(
                "/api/v1/auth/change-password",
                headers={"X-CSRF-Token": csrf_b},
                json={
                    "current_password": "beta strong passphrase 2026",
                    "new_password": "beta brand new passphrase 2026!",
                },
            )
            assert pw.status_code == 200
            assert client_b.get("/api/v1/auth/me").status_code == 401
        assert user_a_id >= 1


def test_monitoring_biometric_gate_ws_streams_and_analytics_lifecycle(tmp_path) -> None:
    cfg = _isolated_settings(tmp_path)
    _seed_local_driver(cfg, "driver_api_01")
    cam = CameraPipeline(settings=cfg, capture_factory=lambda _i: _FakeCapture())
    app = create_app(app_settings=cfg, camera_pipeline=cam)

    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Monitor User",
                "email": "mon@example.com",
                "password": "monitor strong passphrase 2026",
            },
        )
        user_id = reg.json()["id"]
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "mon@example.com", "password": "monitor strong passphrase 2026"},
        )
        csrf = login.json()["csrf_token"]
        session_cookie = client.cookies.get(cfg.auth_cookie_name)
        assert session_cookie

        app.state.runtime.driver_service.link_existing_biometric_profile(
            user_id=user_id,
            driver_identifier="driver_api_01",
            explicit_owner_authorization=True,
        )

        # Cannot start monitoring without fresh biometric + liveness proof
        no_proof = client.post(
            "/api/v1/monitoring/start",
            headers={"X-CSRF-Token": csrf},
            json={"driver_identifier": "driver_api_01", "mute_alerts": True},
        )
        assert no_proof.status_code == 403

        # Unauthenticated / bad-origin WebSockets rejected with 1008
        with pytest.raises(WebSocketDisconnect):
            with TestClient(app).websocket_connect("/api/v1/ws/telemetry"):
                pass
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                "/api/v1/ws/telemetry", headers={"Origin": "http://evil.example.com"}
            ):
                pass

        # Issue valid single-use proof -> start real monitoring session
        _issue_verified_proof(app, user_id, "driver_api_01")
        started = client.post(
            "/api/v1/monitoring/start",
            headers={"X-CSRF-Token": csrf},
            json={"driver_identifier": "driver_api_01", "mute_alerts": True},
        )
        assert started.status_code == 200
        session_id = started.json()["data"]["session_id"]

        # Duplicate monitoring start rejected (409)
        _issue_verified_proof(app, user_id, "driver_api_01")
        dup = client.post(
            "/api/v1/monitoring/start",
            headers={"X-CSRF-Token": csrf},
            json={"driver_identifier": "driver_api_01", "mute_alerts": True},
        )
        assert dup.status_code == 409
        app.state.runtime._issued_proofs.clear()

        # Connect WebSocket telemetry + binary JPEG preview, disconnect, reconnect without breaking session
        with client.websocket_connect("/api/v1/ws/telemetry") as ws_tel:
            hello = ws_tel.receive_json()
            assert hello["type"] == "connected"
            assert hello["session_id"] == session_id
            tel_msg = ws_tel.receive_json()
            assert tel_msg["type"] == "telemetry"
            assert tel_msg["session_id"] == session_id
            assert "fatigue" in tel_msg and "attention" in tel_msg and "risk" in tel_msg

        with client.websocket_connect("/api/v1/ws/preview") as ws_prev:
            jpg = ws_prev.receive_bytes()
            assert isinstance(jpg, bytes)
            assert jpg[:2] == b"\xff\xd8"  # Valid JPEG SOI header

        # Reconnect telemetry WS confirms monitoring still running smoothly
        with client.websocket_connect("/api/v1/ws/telemetry") as ws_tel2:
            hello2 = ws_tel2.receive_json()
            assert hello2["session_id"] == session_id

        # Control endpoints during monitoring
        assert client.post("/api/v1/monitoring/audio", headers={"X-CSRF-Token": csrf}, json={"muted": True}).status_code == 200
        assert client.post("/api/v1/monitoring/alerts/acknowledge", headers={"X-CSRF-Token": csrf}).status_code == 200
        assert client.post("/api/v1/monitoring/rest/report-break", headers={"X-CSRF-Token": csrf}).status_code == 200
        assert client.get("/api/v1/monitoring/status").json()["active"] is True

        # Stop session cleanly & confirm persistence metrics + analytics retrieval
        stopped = client.post("/api/v1/monitoring/stop", headers={"X-CSRF-Token": csrf})
        assert stopped.status_code == 200
        stop_body = stopped.json()
        assert stop_body["final_status"] == "COMPLETED"
        assert stop_body["persistence_metrics"]["failed_batches"] == 0
        assert stop_body["persistence_metrics"]["worker_running"] is False

        # Replaying monitoring start without new proof is rejected
        replay = client.post(
            "/api/v1/monitoring/start",
            headers={"X-CSRF-Token": csrf},
            json={"driver_identifier": "driver_api_01", "mute_alerts": True},
        )
        assert replay.status_code == 403

        # Historical analytics queries return real stored data
        sessions = client.get("/api/v1/analytics/sessions").json()
        assert sessions["count"] == 1
        detail = client.get(f"/api/v1/analytics/sessions/{session_id}").json()
        assert detail["session"]["id"] == session_id
        assert client.get(f"/api/v1/analytics/sessions/{session_id}/risk-history").status_code == 200
        assert client.get(f"/api/v1/analytics/sessions/{session_id}/alert-events").status_code == 200
        assert client.get("/api/v1/analytics/incidents").status_code == 200
        assert client.get("/api/v1/analytics/incidents/categories").status_code == 200
        assert client.get("/api/v1/analytics/rest-history").status_code == 200

        del_sess = client.delete(
            f"/api/v1/analytics/sessions/{session_id}", headers={"X-CSRF-Token": csrf}
        )
        assert del_sess.status_code == 200
        assert client.get(f"/api/v1/analytics/sessions/{session_id}").status_code == 404


def test_camera_startup_failure_rolls_back_session_cleanly(tmp_path) -> None:
    cfg = _isolated_settings(tmp_path)
    _seed_local_driver(cfg, "driver_fail_cam")
    failing_cam = CameraPipeline(
        settings=cfg, capture_factory=lambda _i: _FakeCapture(fail_open=True)
    )
    app = create_app(app_settings=cfg, camera_pipeline=failing_cam)

    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Fail Cam User",
                "email": "failcam@example.com",
                "password": "fail cam strong passphrase 2026",
            },
        )
        user_id = reg.json()["id"]
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "failcam@example.com", "password": "fail cam strong passphrase 2026"},
        )
        csrf = login.json()["csrf_token"]
        app.state.runtime.driver_service.link_existing_biometric_profile(
            user_id=user_id,
            driver_identifier="driver_fail_cam",
            explicit_owner_authorization=True,
        )
        _issue_verified_proof(app, user_id, "driver_fail_cam")

        res = client.post(
            "/api/v1/monitoring/start",
            headers={"X-CSRF-Token": csrf},
            json={"driver_identifier": "driver_fail_cam", "mute_alerts": True},
        )
        assert res.status_code == 503

        # Zero orphaned ACTIVE sessions in database
        from sqlalchemy import select

        with app.state.db.session_scope() as s:
            active_rows = s.scalars(
                select(MonitoringSessionRecord).where(
                    MonitoringSessionRecord.session_status == SessionStatus.ACTIVE.value
                )
            ).all()
            assert active_rows == []


def test_analytics_filters_sorting_and_pagination(tmp_path) -> None:
    """Verify server-side filtering, sorting, pagination totals, and ownership isolation."""
    cfg = _isolated_settings(tmp_path)
    cam = CameraPipeline(settings=cfg, capture_factory=lambda _i: _FakeCapture())
    app = create_app(app_settings=cfg, camera_pipeline=cam)

    with TestClient(app) as client:
        reg_a = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Analytics Owner",
                "email": "analytics@example.com",
                "password": "analytics strong passphrase 2026",
            },
        )
        assert reg_a.status_code == 201
        login_a = client.post(
            "/api/v1/auth/login",
            json={
                "email": "analytics@example.com",
                "password": "analytics strong passphrase 2026",
            },
        )
        csrf_a = login_a.json()["csrf_token"]

        drv1 = client.post(
            "/api/v1/drivers",
            headers={"X-CSRF-Token": csrf_a},
            json={"driver_identifier": "driver_ana_1", "display_name": "Alpha Driver"},
        ).json()
        drv2 = client.post(
            "/api/v1/drivers",
            headers={"X-CSRF-Token": csrf_a},
            json={"driver_identifier": "driver_ana_2", "display_name": "Beta Driver"},
        ).json()

        from backend.database.models.monitoring import RestRecommendationRecord
        from backend.database.repositories.monitoring_repo import MonitoringRepository

        repo = MonitoringRepository()
        t_old = datetime.now(timezone.utc) - timedelta(days=10)
        t_new = datetime.now(timezone.utc) - timedelta(hours=2)

        with app.state.db.session_scope() as db:
            db.add(
                MonitoringSessionRecord(
                    id="sess_old_int",
                    driver_id=drv1["id"],
                    started_at=t_old,
                    ended_at=t_old + timedelta(seconds=120),
                    duration_seconds=120.0,
                    session_status=SessionStatus.INTERRUPTED.value,
                    termination_reason="process_restart",
                    driver_authentication_status="AUTHENTICATED",
                    average_risk_score=18.5,
                    maximum_risk_score=24.0,
                    valid_risk_observation_count=10,
                    partial_risk_observation_count=0,
                    low_risk_duration=120.0,
                    moderate_risk_duration=0.0,
                    high_risk_duration=0.0,
                    critical_risk_duration=0.0,
                    partial_monitoring_duration=0.0,
                    unavailable_monitoring_duration=0.0,
                    total_incidents=1,
                    total_alerts=2,
                    rest_recommendation_count=0,
                )
            )
            db.add(
                MonitoringSessionRecord(
                    id="sess_new_comp",
                    driver_id=drv2["id"],
                    started_at=t_new,
                    ended_at=t_new + timedelta(seconds=300),
                    duration_seconds=300.0,
                    session_status=SessionStatus.COMPLETED.value,
                    termination_reason="user_stopped",
                    driver_authentication_status="AUTHENTICATED",
                    average_risk_score=62.0,
                    maximum_risk_score=84.5,
                    valid_risk_observation_count=25,
                    partial_risk_observation_count=2,
                    low_risk_duration=100.0,
                    moderate_risk_duration=100.0,
                    high_risk_duration=80.0,
                    critical_risk_duration=20.0,
                    partial_monitoring_duration=20.0,
                    unavailable_monitoring_duration=0.0,
                    total_incidents=1,
                    total_alerts=3,
                    rest_recommendation_count=1,
                )
            )
            db.flush()

            repo.upsert_incident(
                db,
                incident_identifier="inc_old_1",
                session_id="sess_old_int",
                driver_pk=drv1["id"],
                category="sustained_looking_away",
                initial_severity="warning",
                max_severity="warning",
                started_at=t_old + timedelta(seconds=15),
                ended_at=None,
                duration_seconds=10.0,
                initial_risk_score=22.0,
                peak_risk_score=24.0,
                supporting_risk_factors=["looking_away"],
                monitoring_availability="full_monitoring",
                escalation_count=0,
                notification_count=1,
                acknowledged=True,
                resolution_status="acknowledged",
                resolution_reason="user_acknowledged",
                recommendation="Keep eyes on the road.",
                is_integrity_incident=False,
            )
            repo.upsert_incident(
                db,
                incident_identifier="inc_new_1",
                session_id="sess_new_comp",
                driver_pk=drv2["id"],
                category="prolonged_eye_closure",
                initial_severity="high",
                max_severity="critical",
                started_at=t_new + timedelta(seconds=30),
                ended_at=t_new + timedelta(seconds=36),
                duration_seconds=6.0,
                initial_risk_score=74.0,
                peak_risk_score=84.5,
                supporting_risk_factors=["prolonged_eye_closure", "high_fatigue"],
                monitoring_availability="full_monitoring",
                escalation_count=1,
                notification_count=2,
                acknowledged=False,
                resolution_status="resolved",
                resolution_reason="recovered",
                recommendation="Pull over safely to rest.",
                is_integrity_incident=False,
            )
            db.add(
                RestRecommendationRecord(
                    monitoring_session_id="sess_new_comp",
                    driver_id=drv2["id"],
                    recommendation_reason="Sustained high fatigue risk",
                    recommendation_status="recommended",
                    recommended_at=t_new + timedelta(seconds=40),
                    break_reported_at=None,
                    reassessment_required_at=None,
                )
            )

        # Sessions pagination + status + search + sort
        p1 = client.get("/api/v1/analytics/sessions?limit=1&offset=0&sort_by=duration_seconds&sort_dir=asc")
        assert p1.status_code == 200
        assert p1.json()["total"] == 2
        assert p1.json()["count"] == 1
        assert p1.json()["items"][0]["id"] == "sess_old_int"

        status_filt = client.get("/api/v1/analytics/sessions?session_status=INTERRUPTED")
        assert status_filt.json()["total"] == 1
        assert status_filt.json()["items"][0]["id"] == "sess_old_int"

        search_filt = client.get("/api/v1/analytics/sessions?search=Beta")
        assert search_filt.json()["total"] == 1
        assert search_filt.json()["items"][0]["id"] == "sess_new_comp"

        # Incidents date range + severity + resolution + search + total
        inc_filt = client.get(
            "/api/v1/analytics/incidents",
            params={
                "severity": "critical",
                "resolution_status": "resolved",
                "start_from": (t_new - timedelta(hours=1)).isoformat(),
                "search": "Beta",
            },
        )
        assert inc_filt.status_code == 200
        assert inc_filt.json()["total"] == 1
        assert inc_filt.json()["items"][0]["incident_identifier"] == "inc_new_1"

        # Rest history date range filtering
        rest_recent = client.get(
            "/api/v1/analytics/rest-history",
            params={"start_from": (t_new - timedelta(hours=1)).isoformat()},
        )
        assert rest_recent.status_code == 200
        assert len(rest_recent.json()) == 1

        rest_empty = client.get(
            "/api/v1/analytics/rest-history",
            params={"start_to": (t_old + timedelta(days=1)).isoformat()},
        )
        assert rest_empty.status_code == 200
        assert rest_empty.json() == []

        # Second account cannot see any filtered analytics
        with TestClient(app) as client_b:
            client_b.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Other Owner",
                    "email": "other-ana@example.com",
                    "password": "other analytics passphrase 2026",
                },
            )
            client_b.post(
                "/api/v1/auth/login",
                json={
                    "email": "other-ana@example.com",
                    "password": "other analytics passphrase 2026",
                },
            )
            assert client_b.get("/api/v1/analytics/sessions").json()["total"] == 0
            assert client_b.get("/api/v1/analytics/incidents").json()["total"] == 0
            assert client_b.get("/api/v1/analytics/rest-history").json() == []
