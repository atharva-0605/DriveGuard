"""Focused automated tests for Phase 8.2.2 head-controlled Snake rest-break integration."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest
from sqlalchemy import select

from backend.app.core.config import load_settings
from backend.app.main import create_app
from backend.database import (
    DatabaseManager,
    MonitoringSessionRecord,
    RestRecommendationRecord,
    SafetyIncidentRecord,
    SessionStatus,
    SnakeGameActivityRecord,
)
from backend.services import AccountAuthenticationService, DriverProfileManagementService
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
from backend.vision.games import (
    HeadPoseControlConfig,
    HeadPoseGameController,
    SnakeDirection,
)
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    FaceLandmarkService,
    HeadOrientation,
    LandmarkExtractionResult,
    LandmarkStatus,
)


def _isolated_settings(tmp_path: Path):
    env_file = tmp_path / ".env.test"
    env_file.write_text("", encoding="utf-8")
    return load_settings(env_file=env_file, project_root=tmp_path)


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=SFACE_EMBEDDING_DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _lm_result(
    *,
    ts: float,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    ear: float = 0.31,
    status: LandmarkStatus = LandmarkStatus.OK,
) -> LandmarkExtractionResult:
    if status != LandmarkStatus.OK:
        return LandmarkExtractionResult(
            status=status,
            face_count=2 if status == LandmarkStatus.MULTIPLE_FACES else 0,
            data=None,
            inference_ms=3.0,
            message=status.value,
        )
    pts = np.full((478, 3), 0.5, dtype=np.float32)
    pts[:, 0] = np.linspace(0.35, 0.65, 478, dtype=np.float32)
    pts[:, 1] = np.linspace(0.30, 0.70, 478, dtype=np.float32)
    return LandmarkExtractionResult(
        status=LandmarkStatus.OK,
        face_count=1,
        data=FaceLandmarkFrame(
            landmarks=pts,
            left_eye=np.zeros((6, 2), dtype=np.float32),
            right_eye=np.zeros((6, 2), dtype=np.float32),
            left_ear=ear,
            right_ear=ear,
            mean_ear=ear,
            head_orientation=HeadOrientation(yaw=yaw, pitch=pitch, roll=roll),
            timestamp=ts,
            inference_ms=3.0,
            mouth=np.zeros((8, 2), dtype=np.float32),
            mar=0.09,
            frame_size=(640, 480),
        ),
        inference_ms=3.0,
        message="OK",
    )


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


class _SeqLandmarks(FaceLandmarkService):
    def __init__(self, seq: list[LandmarkExtractionResult]) -> None:
        super().__init__(landmarker_handle=object())
        self._seq = seq
        self._idx = 0

    def extract(self, frame: np.ndarray, *, timestamp: float | None = None) -> LandmarkExtractionResult:
        res = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        return res


def test_head_pose_controller_relative_directions_calibration_and_pause() -> None:
    profile = AttentionCalibrationProfile(
        driver_id="driver_01",
        baseline_yaw=0.20,
        baseline_pitch=0.04,
        baseline_roll=3.0,
        yaw_std=0.01,
        pitch_std=0.01,
        roll_std=0.4,
        sample_count=40,
        valid_duration_sec=7.0,
        calibrated_at=datetime.now(timezone.utc).isoformat(),
    )
    ctrl = HeadPoseGameController(
        calibration_profile=profile,
        config=HeadPoseControlConfig(smoothing_alpha=1.0, min_switch_interval_sec=0.0),
    )
    assert ctrl.calibrated is True
    assert ctrl.neutral_initialized is True

    # Absolute yaw=0.20 equals baseline -> relative yaw 0.0 -> NEUTRAL
    s_neu = ctrl.process_landmarks(_lm_result(ts=1.0, yaw=0.20, pitch=0.04))
    assert s_neu.tracking_valid is True
    assert s_neu.direction == SnakeDirection.NEUTRAL

    # Minor jitter inside dead zone stays NEUTRAL
    s_jit = ctrl.process_landmarks(_lm_result(ts=1.1, yaw=0.25, pitch=0.06))
    assert s_jit.direction == SnakeDirection.NEUTRAL

    # Turn head left (+yaw relative to 0.20 baseline) -> LEFT
    s_left = ctrl.process_landmarks(_lm_result(ts=1.2, yaw=0.38, pitch=0.04))
    assert s_left.direction == SnakeDirection.LEFT

    # Return neutral then turn right (-yaw relative to 0.20 baseline) -> RIGHT
    assert ctrl.process_landmarks(_lm_result(ts=1.3, yaw=0.21, pitch=0.04)).direction == SnakeDirection.NEUTRAL
    s_right = ctrl.process_landmarks(_lm_result(ts=1.4, yaw=0.02, pitch=0.04))
    assert s_right.direction == SnakeDirection.RIGHT

    # Raise head (-pitch relative to 0.04 baseline) -> UP; Lower head (+pitch) -> DOWN
    assert ctrl.process_landmarks(_lm_result(ts=1.5, yaw=0.20, pitch=0.04)).direction == SnakeDirection.NEUTRAL
    s_up = ctrl.process_landmarks(_lm_result(ts=1.6, yaw=0.20, pitch=-0.12))
    assert s_up.direction == SnakeDirection.UP

    assert ctrl.process_landmarks(_lm_result(ts=1.7, yaw=0.20, pitch=0.04)).direction == SnakeDirection.NEUTRAL
    s_down = ctrl.process_landmarks(_lm_result(ts=1.8, yaw=0.20, pitch=0.20))
    assert s_down.direction == SnakeDirection.DOWN

    # Simultaneous diagonal movement picks dominant normalized axis cleanly (yaw much stronger than pitch)
    assert ctrl.process_landmarks(_lm_result(ts=1.9, yaw=0.20, pitch=0.04)).direction == SnakeDirection.NEUTRAL
    s_diag = ctrl.process_landmarks(_lm_result(ts=2.0, yaw=0.45, pitch=0.16))
    assert s_diag.direction == SnakeDirection.LEFT

    # Tracking loss / multiple faces sets UNAVAILABLE without wiping calibration
    s_lost = ctrl.process_landmarks(_lm_result(ts=2.1, status=LandmarkStatus.NO_FACE))
    assert s_lost.tracking_valid is False
    assert s_lost.direction == SnakeDirection.UNAVAILABLE
    assert ctrl.calibrated is True and ctrl.neutral_initialized is True


def test_head_pose_controller_auto_neutral_initialization_without_saved_profile() -> None:
    ctrl = HeadPoseGameController(
        calibration_profile=None,
        config=HeadPoseControlConfig(init_min_samples=4, smoothing_alpha=1.0),
    )
    assert ctrl.calibrated is False
    assert ctrl.neutral_initialized is False

    for i in range(3):
        st = ctrl.process_landmarks(_lm_result(ts=1.0 + i * 0.1, yaw=0.10, pitch=0.02))
        assert st.neutral_initialized is False
        assert st.direction == SnakeDirection.NEUTRAL

    st4 = ctrl.process_landmarks(_lm_result(ts=1.4, yaw=0.10, pitch=0.02))
    assert st4.neutral_initialized is True
    assert ctrl.process_landmarks(_lm_result(ts=1.5, yaw=0.28, pitch=0.02)).direction == SnakeDirection.LEFT


def test_snake_game_api_parked_guard_monitoring_block_ws_persistence_and_safeguards(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    cfg.ensure_directories()
    cam = CameraPipeline(settings=cfg, capture_factory=lambda _i: _FakeCapture())
    app = create_app(app_settings=cfg, camera_pipeline=cam)

    with TestClient(app) as client:
        runtime = app.state.runtime
        runtime._landmarks = _SeqLandmarks(
            [
                _lm_result(ts=1.0, yaw=0.0, pitch=0.0),
                _lm_result(ts=1.1, yaw=0.22, pitch=0.0),
                _lm_result(ts=1.2, yaw=0.24, pitch=0.0),
            ]
        )
        runtime._yolo_checked = True
        runtime._yolo_detector = None

        assert (
            client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Snake Driver",
                    "email": "snake@example.com",
                    "password": "snake strong passphrase 2026",
                },
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/v1/auth/login",
                json={
                    "email": "snake@example.com",
                    "password": "snake strong passphrase 2026",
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
                json={"driver_identifier": "drv_snake_01", "display_name": "Snake Tester"},
            ).status_code
            == 201
        )

        # Seed biometric + fatigue + attention calibrations + existing unresolved incident/rest record
        JsonBiometricProfileStore(cfg.biometric_dir).save_profile(
            BioProfile(
                driver_id="drv_snake_01",
                display_name="Snake Tester",
                embeddings=(_unit_vec(17),),
                centroid=_unit_vec(17),
                created_at=datetime.now(timezone.utc).isoformat(),
                updated_at=datetime.now(timezone.utc).isoformat(),
                sample_count=1,
                consent_confirmed=True,
            )
        )
        JsonCalibrationStore(cfg.calibration_dir).save(
            DriverCalibrationProfile(
                driver_id="drv_snake_01",
                baseline_ear=0.30,
                baseline_mar=0.10,
                ear_std=0.01,
                mar_std=0.02,
                ear_close_threshold=0.22,
                ear_open_threshold=0.25,
                mar_yawn_threshold=0.45,
                mar_yawn_release_threshold=0.35,
                sample_count=50,
                valid_duration_sec=12.0,
                calibrated_at=datetime.now(timezone.utc).isoformat(),
            )
        )
        JsonAttentionCalibrationStore(cfg.attention_calibration_dir).save(
            AttentionCalibrationProfile(
                driver_id="drv_snake_01",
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

        # 1. Start rejected if parked_confirmed is False
        no_park = client.post(
            "/api/v1/games/snake/start",
            headers={"X-CSRF-Token": csrf},
            json={"driver_identifier": "drv_snake_01", "parked_confirmed": False},
        )
        assert no_park.status_code == 422

        # 2. Start active monitoring session first -> Snake game MUST be rejected while monitoring active
        liveness = LivenessStepResult(
            status=LivenessStatus.PASSED,
            session_id="live_snk_1",
            driver_id="drv_snake_01",
            current_challenge=None,
            challenge_index=2,
            total_challenges=2,
            remaining_sec=3.0,
            retries_used=0,
            max_retries=1,
            ear=0.30,
            yaw=0.0,
            proof=LivenessProof(
                session_id="live_snk_1",
                driver_id="drv_snake_01",
                challenges=(LivenessChallengeType.BLINK, LivenessChallengeType.TURN_LEFT),
                completed_at=1.0,
            ),
            message="Passed",
        )
        proof = runtime.proof_registry.issue_from_result(
            user_id=user_id,
            expected_driver_identifier="drv_snake_01",
            auth_result=AuthenticationResult(
                state=AuthenticationState.AUTHENTICATED,
                authenticated=True,
                session_id="bio_snk_1",
                driver_id="drv_snake_01",
                display_name="Snake Tester",
                similarity=0.91,
                bbox=(10, 10, 100, 100),
                liveness=liveness,
                inference_ms=8.0,
                message="OK",
            ),
        )
        runtime._issued_proofs[(user_id, "drv_snake_01")] = proof.proof_token
        assert (
            client.post(
                "/api/v1/monitoring/start",
                headers={"X-CSRF-Token": csrf},
                json={"driver_identifier": "drv_snake_01", "mute_alerts": True},
            ).status_code
            == 200
        )
        blocked_while_driving = client.post(
            "/api/v1/games/snake/start",
            headers={"X-CSRF-Token": csrf},
            json={"driver_identifier": "drv_snake_01", "parked_confirmed": True},
        )
        assert blocked_while_driving.status_code == 409

        # Stop monitoring cleanly before launching break game
        stopped_mon = client.post("/api/v1/monitoring/stop", headers={"X-CSRF-Token": csrf}).json()
        session_id = stopped_mon["session_id"]

        # Seed an unresolved fatigue incident + open rest recommendation on that completed session
        # and verify Snake completion leaves them completely untouched!
        with app.state.db.session_scope() as db_s:
            drv_pk = client.get("/api/v1/drivers/drv_snake_01").json()["id"]
            db_s.add(
                SafetyIncidentRecord(
                    incident_identifier=f"inc_{session_id}_9999",
                    monitoring_session_id=session_id,
                    driver_id=drv_pk,
                    category="high_fatigue",
                    initial_severity="high",
                    max_severity="high",
                    started_at=datetime.now(timezone.utc),
                    ended_at=None,
                    duration_seconds=12.0,
                    initial_risk_score=72.0,
                    peak_risk_score=75.0,
                    supporting_risk_factors='["High rolling PERCLOS"]',
                    monitoring_availability="available",
                    escalation_count=0,
                    notification_count=1,
                    acknowledged=False,
                    resolution_status="active",
                    resolution_reason="Unresolved when session ended (SESSION_ENDED)",
                    recommendation="Pull over safely and rest.",
                    is_integrity_incident=False,
                )
            )
            db_s.add(
                RestRecommendationRecord(
                    monitoring_session_id=session_id,
                    driver_id=drv_pk,
                    recommendation_reason="Persistent high fatigue",
                    recommendation_status="recommended",
                    recommended_at=datetime.now(timezone.utc),
                    break_reported_at=None,
                    reassessment_required_at=None,
                )
            )

        # 3. Now start Snake challenge while IDLE & parked confirmed -> streams snake_pose & JPEG preview
        started_game = client.post(
            "/api/v1/games/snake/start",
            headers={"X-CSRF-Token": csrf},
            json={
                "driver_identifier": "drv_snake_01",
                "parked_confirmed": True,
                "related_session_id": session_id,
            },
        )
        assert started_game.status_code == 200
        game_body = started_game.json()
        activity_id = game_body["id"]
        assert game_body["completion_status"] == "active"
        assert game_body["parked_confirmed"] is True
        assert game_body["monitoring_session_id"] == session_id
        assert game_body["rest_recommendation_id"] is not None

        with client.websocket_connect("/api/v1/ws/telemetry") as ws_tel:
            _hello = ws_tel.receive_json()
            pose_msg = None
            for _ in range(5):
                msg = ws_tel.receive_json()
                if msg.get("type") == "snake_pose":
                    pose_msg = msg
                    break
            assert pose_msg is not None
            assert pose_msg["activity_id"] == activity_id
            assert pose_msg["tracking_valid"] is True

        assert client.get("/api/v1/games/snake/status").json()["active"] is True

        # Reject invalid completion score (< target_score when completed)
        bad_finish = client.post(
            f"/api/v1/games/snake/{activity_id}/finish",
            headers={"X-CSRF-Token": csrf},
            json={"score": 6, "completion_status": "completed"},
        )
        assert bad_finish.status_code == 422

        # Finish cleanly at 10/10
        ok_finish = client.post(
            f"/api/v1/games/snake/{activity_id}/finish",
            headers={"X-CSRF-Token": csrf},
            json={"score": 10, "completion_status": "completed"},
        )
        assert ok_finish.status_code == 200
        finished = ok_finish.json()
        assert finished["completion_status"] == "completed"
        assert finished["score"] == 10
        assert finished["target_score"] == 10

        # Duplicate completion submission rejected cleanly
        dup_finish = client.post(
            f"/api/v1/games/snake/{activity_id}/finish",
            headers={"X-CSRF-Token": csrf},
            json={"score": 10, "completion_status": "completed"},
        )
        assert dup_finish.status_code == 409

        # Runtime is back to IDLE and shared camera is released
        assert client.get("/api/v1/games/snake/status").json()["active"] is False
        assert len(client.get("/api/v1/games/snake/history").json()) == 1

        # Verify unresolved fatigue incident & rest recommendation were NOT modified or cleared,
        # and NO distraction incidents were generated during head-turn gameplay!
        with app.state.db.session_scope() as db_s:
            incs = db_s.scalars(
                select(SafetyIncidentRecord).where(
                    SafetyIncidentRecord.monitoring_session_id == session_id
                )
            ).all()
            assert len(incs) == 1
            assert incs[0].resolution_status == "active"
            rest = db_s.scalar(
                select(RestRecommendationRecord).where(
                    RestRecommendationRecord.monitoring_session_id == session_id
                )
            )
            assert rest is not None and rest.recommendation_status == "recommended"

        # Verify normal monitoring can initialize cleanly afterwards without stale game state
        proof2 = runtime.proof_registry.issue_from_result(
            user_id=user_id,
            expected_driver_identifier="drv_snake_01",
            auth_result=AuthenticationResult(
                state=AuthenticationState.AUTHENTICATED,
                authenticated=True,
                session_id="bio_snk_2",
                driver_id="drv_snake_01",
                display_name="Snake Tester",
                similarity=0.92,
                bbox=(10, 10, 100, 100),
                liveness=liveness,
                inference_ms=8.0,
                message="OK",
            ),
        )
        runtime._issued_proofs[(user_id, "drv_snake_01")] = proof2.proof_token
        assert (
            client.post(
                "/api/v1/monitoring/start",
                headers={"X-CSRF-Token": csrf},
                json={"driver_identifier": "drv_snake_01", "mute_alerts": True},
            ).status_code
            == 200
        )
        assert client.post("/api/v1/monitoring/stop", headers={"X-CSRF-Token": csrf}).status_code == 200
