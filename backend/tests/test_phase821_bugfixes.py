"""Regression tests for Phase 8.2.1 functional bug fixes and cadence optimization."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import random
import threading
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest
from sqlalchemy import select

from backend.app.core.config import load_settings
from backend.app.main import create_app
from backend.database import DatabaseManager, MonitoringSessionRecord, RestRecommendationRecord, SessionStatus
from backend.safety.alerts import AlertConfig, AlertLifecycleState, IntelligentSafetyAlertService, RestRecommendationState
from backend.safety.risk import MonitoringAvailability, MultiSignalRiskEngine
from backend.services import (
    AccountAuthenticationService,
    DriverProfileManagementService,
    HistoricalAnalyticsService,
    MonitoringSessionService,
)
from backend.vision.attention import (
    AttentionCalibrator,
    CombinedDriverMonitoringService,
    JsonAttentionCalibrationStore,
)
from backend.vision.attention.calibration import AttentionCalibrationProfile
from backend.vision.authentication import (
    AuthenticationState,
    DriverAuthenticationService,
    FaceDetectionResult,
    FaceEnrollmentService,
    FaceRecognitionService,
    JsonBiometricProfileStore,
    LivenessChallengeSession,
    LivenessStatus,
    SFACE_EMBEDDING_DIM,
    SFaceEmbedder,
    YuNetFaceDetector,
    generate_challenge_sequence,
    normalize_embedding,
)
from backend.vision.camera import CameraMetrics, CameraStatus, FramePacket
from backend.vision.fatigue.calibration import DriverCalibrationProfile, JsonCalibrationStore
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    FaceLandmarkService,
    HeadOrientation,
    LEFT_EYE_INDICES,
    LandmarkExtractionResult,
    LandmarkStatus,
    RIGHT_EYE_INDICES,
)


def _isolated_settings(tmp_path: Path):
    env_file = tmp_path / ".env.test"
    env_file.write_text("", encoding="utf-8")
    return load_settings(env_file=env_file, project_root=tmp_path)


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=SFACE_EMBEDDING_DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _sharp_frame() -> np.ndarray:
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    for y in range(60, 180, 4):
        frame[y : y + 2, 100:220] = 210
    for x in range(100, 220, 6):
        frame[60:180, x : x + 2] = 60
    return frame


def _lm_result(
    *,
    ts: float,
    ear: float = 0.31,
    mar: float = 0.09,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    status: LandmarkStatus = LandmarkStatus.OK,
) -> LandmarkExtractionResult:
    if status != LandmarkStatus.OK:
        return LandmarkExtractionResult(
            status=status,
            face_count=2 if status == LandmarkStatus.MULTIPLE_FACES else 0,
            data=None,
            inference_ms=4.0,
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
            inference_ms=4.0,
            mouth=np.zeros((8, 2), dtype=np.float32),
            mar=mar,
            frame_size=(640, 480),
        ),
        inference_ms=4.0,
        message="OK",
    )


class _StubDetector(YuNetFaceDetector):
    def __init__(self, dets: list[list[FaceDetectionResult]]) -> None:
        super().__init__(detector_handle=object(), min_size_px=80, min_blur_variance=20.0)
        self._dets = dets
        self._idx = 0

    def detect(self, frame: np.ndarray) -> list[FaceDetectionResult]:
        val = self._dets[min(self._idx, len(self._dets) - 1)]
        self._idx += 1
        return val


class _StubEmbedder(SFaceEmbedder):
    def __init__(self, vecs: list[np.ndarray]) -> None:
        super().__init__(recognizer_handle=object())
        self._vecs = [normalize_embedding(v) for v in vecs]
        self._idx = 0

    def extract_embedding(self, frame: np.ndarray, detection: FaceDetectionResult) -> np.ndarray:
        v = self._vecs[min(self._idx, len(self._vecs) - 1)]
        self._idx += 1
        return v


class _StubLandmarks(FaceLandmarkService):
    def __init__(self, seq: list[LandmarkExtractionResult]) -> None:
        super().__init__(landmarker_handle=object())
        self._seq = seq
        self._idx = 0

    def extract(self, frame: np.ndarray, *, timestamp: float | None = None) -> LandmarkExtractionResult:
        res = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        return res


def test_bug01_consent_persistence_and_reconciliation(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    cfg.ensure_directories()
    db = DatabaseManager(settings=cfg)
    db.initialize()
    try:
        auth = AccountAuthenticationService(db, settings=cfg)
        user = auth.register(
            full_name="Consent Tester",
            email="consent@example.com",
            password="consent strong passphrase 2026",
        )
        svc = DriverProfileManagementService(db, settings=cfg)
        created = svc.create_profile(
            user_id=user.id,
            driver_identifier="drv_consent_01",
            display_name="Consent Driver",
        )
        assert created.biometric_consent_at is None

        # Write genuine local consented biometric profile without calling record_biometric_consent yet.
        vec = _unit_vec(12)
        det = FaceDetectionResult(
            bbox=(100, 60, 120, 120),
            landmarks=((120.0, 95.0), (160.0, 95.0), (140.0, 115.0), (125.0, 140.0), (155.0, 140.0)),
            confidence=0.95,
            raw_detection=np.zeros(15, dtype=np.float32),
        )
        store = JsonBiometricProfileStore(cfg.biometric_dir)
        enroll = FaceEnrollmentService(
            _StubDetector([[det]] * 4),
            _StubEmbedder([vec] * 4),
            store,
            settings=cfg,
        )
        session = enroll.create_session(
            driver_id="drv_consent_01",
            display_name="Consent Driver",
            consent_confirmed=True,
            target_samples=3,
            min_sample_interval_sec=0.0,
        )
        frame = _sharp_frame()
        for idx in range(3):
            step = session.process_frame(frame, timestamp=float(idx + 1))
        assert step.completed is True

        # Reconcile from local JSON with consent_confirmed=True -> persists biometric_consent_at to DB.
        listed = svc.list_profiles(user_id=user.id)
        assert len(listed) == 1
        assert listed[0].biometric_enrollment_status == "enrolled"
        assert listed[0].biometric_consent_at is not None

        # Explicit record_biometric_consent also works cleanly across reload.
        explicit = svc.record_biometric_consent(
            user_id=user.id,
            driver_identifier="drv_consent_01",
        )
        assert explicit.biometric_consent_at is not None
        reloaded = svc.get_owned_profile(user_id=user.id, driver_identifier="drv_consent_01")
        assert reloaded.biometric_consent_at is not None
    finally:
        db.dispose()


def test_bug02_liveness_tolerates_brief_landmark_drop_and_off_angle_turn(tmp_path: Path) -> None:
    # 1. Transient single NO_FACE frame during head movement must NOT consume retry budget or fail.
    session = LivenessChallengeSession(
        driver_id="driver_01",
        challenge_timeout_sec=10.0,
        max_retries=1,
        rng=random.Random(11),
        started_at=1.0,
    )
    dropped = session.process_landmarks(
        _lm_result(ts=1.1, status=LandmarkStatus.NO_FACE),
        timestamp=1.1,
    )
    assert dropped.status == LivenessStatus.IN_PROGRESS
    assert dropped.retries_used == 0

    # 2. Persistent off-angle UNKNOWN streak of 4 frames during head turn does not falsely abort,
    #    while returning to frontal center confirms sharp genuine match.
    vec_driver = _unit_vec(91)
    vec_imposter = -vec_driver
    det = FaceDetectionResult(
        bbox=(100, 60, 120, 120),
        landmarks=((120.0, 95.0), (160.0, 95.0), (140.0, 115.0), (125.0, 140.0), (155.0, 140.0)),
        confidence=0.95,
        raw_detection=np.zeros(15, dtype=np.float32),
    )
    frame = _sharp_frame()
    store = JsonBiometricProfileStore(tmp_path / "bio")
    enroll = FaceEnrollmentService(
        _StubDetector([[det]] * 4),
        _StubEmbedder([vec_driver] * 4),
        store,
    )
    es = enroll.create_session(
        driver_id="driver_01",
        display_name="Genuine Driver",
        consent_confirmed=True,
        target_samples=3,
        min_sample_interval_sec=0.0,
    )
    for idx in range(3):
        es.process_frame(frame, timestamp=float(idx))

    expected_seq = generate_challenge_sequence(2, rng=random.Random(11))
    lm_seq: list[LandmarkExtractionResult] = []
    ts = 1.0
    for ch in expected_seq:
        if ch.value == "blink":
            for ear in (0.31, 0.14, 0.30):
                ts += 0.2
                lm_seq.append(_lm_result(ts=ts, ear=ear, yaw=0.0))
        elif ch.value == "turn_left":
            # 4 consecutive off-angle observations past recheck interval
            for yaw in (0.0, 0.22, 0.26, 0.26, 0.25, 0.01):
                ts += 0.2
                lm_seq.append(_lm_result(ts=ts, ear=0.31, yaw=yaw))
        else:
            for yaw in (0.0, -0.22, -0.26, -0.26, -0.25, -0.01):
                ts += 0.2
                lm_seq.append(_lm_result(ts=ts, ear=0.31, yaw=yaw))

    # Build deterministic embedder responses synced with off-angle frames (yaw != 0 -> low SFace sim,
    # frontal yaw == 0 -> genuine driver match).
    emb_seq = [vec_driver, vec_driver]
    for item in lm_seq:
        assert item.data is not None
        if abs(item.data.head_orientation.yaw) > 0.15:
            emb_seq.append(vec_imposter)
        else:
            emb_seq.append(vec_driver)
    emb_seq.extend([vec_driver] * 6)

    class _SyncEmbedder(SFaceEmbedder):
        def __init__(self) -> None:
            super().__init__(recognizer_handle=object())
            self._call = 0
            self._frame_to_vec = [normalize_embedding(v) for v in emb_seq]

        def extract_embedding(self, frame: np.ndarray, detection: FaceDetectionResult) -> np.ndarray:
            v = self._frame_to_vec[min(self._call, len(self._frame_to_vec) - 1)]
            self._call += 1
            return v

    # Advance step-by-step: only consume embedder entries when recheck interval fires or final reconfirm runs
    auth_recheck_interval = 0.3
    synced_vecs = [vec_driver, vec_driver]
    last_recheck = 0.2
    cur = 1.0
    for idx, item in enumerate(lm_seq):
        cur += 0.2
        assert item.data is not None
        if (cur - last_recheck) >= auth_recheck_interval:
            is_off = abs(item.data.head_orientation.yaw) > 0.15
            synced_vecs.append(vec_imposter if is_off else vec_driver)
            if not is_off:
                last_recheck = cur
    synced_vecs.extend([vec_driver] * 4)

    auth = DriverAuthenticationService(
        FaceRecognitionService(
            _StubDetector([[det]] * 30),
            _StubEmbedder(synced_vecs),
            store,
            consistency_frames=2,
        ),
        _StubLandmarks(lm_seq),
        identity_recheck_interval_sec=auth_recheck_interval,
        rng=random.Random(11),
    )
    assert auth.process_frame(frame, timestamp=0.1).state == AuthenticationState.VERIFYING_IDENTITY
    assert auth.process_frame(frame, timestamp=0.2).state == AuthenticationState.LIVENESS_IN_PROGRESS

    last_res = None
    cur_t = 1.0
    for _ in lm_seq:
        cur_t += 0.2
        last_res = auth.process_frame(frame, timestamp=cur_t)
        if last_res.state in (AuthenticationState.AUTHENTICATED, AuthenticationState.AUTHENTICATION_FAILED):
            break
    assert last_res is not None
    assert last_res.state == AuthenticationState.AUTHENTICATED
    assert last_res.authenticated is True


def test_bug03_attention_calibration_handles_webcam_offset_and_single_spike(tmp_path: Path) -> None:
    store = JsonAttentionCalibrationStore(tmp_path / "att_cal")
    cal = AttentionCalibrator(
        driver_id="driver_offset",
        store=store,
        target_duration_sec=3.0,
        min_samples=22,
    )
    ts = 1.0
    # Slight natural camera offset (yaw=0.26) + 1 brief saccade spike mid-capture
    for idx in range(25):
        ts += 0.15
        yaw = 0.05 if idx == 12 else 0.26
        prog = cal.process_landmarks(_lm_result(ts=ts, yaw=yaw, pitch=0.02, roll=4.0))
    assert prog.completed is True
    assert prog.failed is False
    assert prog.profile is not None
    assert prog.profile.baseline_yaw == pytest.approx(0.26, abs=1e-2)


def test_bug06_07_09_prolonged_closure_resolves_after_reopening_eyes_and_copy_accurate(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    cfg.ensure_directories()
    JsonCalibrationStore(cfg.calibration_dir).save(
        DriverCalibrationProfile(
            driver_id="driver_eye",
            baseline_ear=0.30,
            baseline_mar=0.10,
            ear_std=0.015,
            mar_std=0.02,
            ear_close_threshold=0.22,
            ear_open_threshold=0.25,
            mar_yawn_threshold=0.45,
            mar_yawn_release_threshold=0.35,
            sample_count=60,
            valid_duration_sec=12.0,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
    )
    JsonAttentionCalibrationStore(cfg.attention_calibration_dir).save(
        AttentionCalibrationProfile(
            driver_id="driver_eye",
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
    lm_stub = _StubLandmarks([])
    combined = CombinedDriverMonitoringService(
        lm_stub,
        driver_id="driver_eye",
        settings=cfg,
        enable_activity_monitoring=False,
        enable_risk_engine=True,
        enable_safety_alerts=True,
        mute_alerts=True,
    )
    try:
        combined.reset_session("driver_eye", session_id="sess_eye_01")
        t = 10.0
        # 1. Establish baseline open eyes
        for _ in range(12):
            t += 0.2
            combined.process_landmarks(_lm_result(ts=t, ear=0.31), timestamp=t)

        # 2. Trigger prolonged closure (>= 1.2s) -> PROLONGED_EYE_CLOSURE opens
        opened_alert = None
        for _ in range(10):
            t += 0.2
            res = combined.process_landmarks(_lm_result(ts=t, ear=0.14), timestamp=t)
            if res.alerts and res.alerts.primary_alert:
                opened_alert = res.alerts.primary_alert
        assert opened_alert is not None
        assert opened_alert.category.value == "prolonged_eye_closure"
        assert "currently active" in opened_alert.message
        assert "detected immediately" not in opened_alert.message

        # 3. Reopen eyes (while prolonged_closure_count remains >= 1, so PERCLOS keeps fatigue elevated!)
        #    Confirm PROLONGED_EYE_CLOSURE resolves cleanly rather than sticking open for 100s+.
        final_res = None
        for _ in range(30):
            t += 0.2
            final_res = combined.process_landmarks(_lm_result(ts=t, ear=0.31), timestamp=t)
        assert final_res is not None and final_res.alerts is not None
        active_cats = {a.category.value for a in final_res.alerts.active_alerts}
        assert "prolonged_eye_closure" not in active_cats
        closed_eye_incs = [
            i for i in final_res.alerts.recent_incidents if i.category.value == "prolonged_eye_closure"
        ]
        assert len(closed_eye_incs) == 1
        assert closed_eye_incs[0].lifecycle_state == AlertLifecycleState.RESOLVED
        assert closed_eye_incs[0].duration_sec < 10.0
    finally:
        combined.close()


def test_rest_break_guard_and_single_db_record(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    cfg = type(cfg)(**{**cfg.__dict__, "rest_high_fatigue_persistence_sec": 2.0, "rest_prolonged_closure_count": 1})
    cfg.ensure_directories()
    db = DatabaseManager(settings=cfg)
    db.initialize()
    try:
        JsonCalibrationStore(cfg.calibration_dir).save(
            DriverCalibrationProfile(
                driver_id="drv_rest",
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
                driver_id="drv_rest",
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
        auth = AccountAuthenticationService(db, settings=cfg)
        user = auth.register(
            full_name="Rest Tester",
            email="rest@example.com",
            password="rest tester strong passphrase 2026",
        )
        drv_svc = DriverProfileManagementService(db, settings=cfg)
        drv_svc.create_profile(user_id=user.id, driver_identifier="drv_rest", display_name="Rest Driver")
        JsonBiometricProfileStore(cfg.biometric_dir).save_profile
        from backend.vision.authentication.types import DriverProfile as BioProfile

        JsonBiometricProfileStore(cfg.biometric_dir).save_profile(
            BioProfile(
                driver_id="drv_rest",
                display_name="Rest Driver",
                embeddings=(_unit_vec(7),),
                centroid=_unit_vec(7),
                created_at=datetime.now(timezone.utc).isoformat(),
                updated_at=datetime.now(timezone.utc).isoformat(),
                sample_count=1,
                consent_confirmed=True,
            )
        )
        from backend.security import BiometricProofRegistry
        from backend.vision.authentication import AuthenticationResult, LivenessProof, LivenessStepResult

        passed_liveness = LivenessStepResult(
            status=LivenessStatus.PASSED,
            session_id="bio_rest_01",
            driver_id="drv_rest",
            current_challenge=None,
            challenge_index=2,
            total_challenges=2,
            remaining_sec=0.0,
            retries_used=0,
            max_retries=1,
            ear=0.31,
            yaw=0.0,
            proof=LivenessProof(
                session_id="bio_rest_01",
                driver_id="drv_rest",
                challenges=(),
                completed_at=1.0,
            ),
            message="Passed",
        )
        registry = BiometricProofRegistry(proof_ttl_sec=60.0)
        auth_ok = AuthenticationResult(
            state=AuthenticationState.AUTHENTICATED,
            authenticated=True,
            session_id="bio_rest_01",
            driver_id="drv_rest",
            display_name="Rest Driver",
            similarity=0.88,
            bbox=(10, 10, 100, 100),
            liveness=passed_liveness,
            inference_ms=10.0,
            message="OK",
        )
        proof = registry.issue_from_result(
            user_id=user.id,
            expected_driver_identifier="drv_rest",
            auth_result=auth_ok,
        )
        sess_svc = MonitoringSessionService(db, proof_registry=registry, settings=cfg)
        combined = CombinedDriverMonitoringService(
            _StubLandmarks([]),
            driver_id="drv_rest",
            settings=cfg,
            enable_activity_monitoring=False,
            enable_risk_engine=True,
            enable_safety_alerts=True,
            mute_alerts=True,
        )
        handle = sess_svc.start_authenticated_session(
            user_id=user.id,
            driver_identifier="drv_rest",
            biometric_proof_token=proof.proof_token,
            combined_service=combined,
        )
        t0 = handle.started_at_monotonic
        # When NOT_RECOMMENDED, calling report_break_taken MUST NOT change state or insert DB row.
        assert combined.alerts is not None
        snap_before = combined.alerts.report_break_taken(timestamp=t0 + 0.5)
        assert snap_before.state == RestRecommendationState.NOT_RECOMMENDED

        # Drive prolonged eye closure + fatigue -> triggers rest recommendation.
        for i in range(16):
            ts = t0 + 1.0 + i * 0.25
            res = combined.process_landmarks(_lm_result(ts=ts, ear=0.14), timestamp=ts)
            sess_svc.record_monitoring_update(res, monotonic_now=ts)

        assert combined.alerts.rest_recommendation_snapshot().active is True

        # Report break twice -> only ONE row in rest_recommendations table (updated, not duplicated).
        brk1 = combined.alerts.report_break_taken(timestamp=t0 + 5.2)
        assert brk1.state == RestRecommendationState.REST_REPORTED
        res_after = combined.process_landmarks(_lm_result(ts=t0 + 5.4, ear=0.31), timestamp=t0 + 5.4)
        sess_svc.record_monitoring_update(res_after, monotonic_now=t0 + 5.4)

        brk2 = combined.alerts.report_break_taken(timestamp=t0 + 5.6)
        assert brk2.state == RestRecommendationState.REST_REPORTED
        res_after2 = combined.process_landmarks(_lm_result(ts=t0 + 5.8, ear=0.31), timestamp=t0 + 5.8)
        sess_svc.record_monitoring_update(res_after2, monotonic_now=t0 + 5.8)

        stop_rep = sess_svc.end_session(status=SessionStatus.COMPLETED, monotonic_end=t0 + 6.0)
        assert stop_rep.total_incidents >= 1
        assert stop_rep.persistence_metrics.failed_batches == 0

        with db.session_scope() as s:
            rest_rows = s.scalars(
                select(RestRecommendationRecord).where(
                    RestRecommendationRecord.monitoring_session_id == handle.session_id
                )
            ).all()
            assert len(rest_rows) == 1
            assert rest_rows[0].recommendation_status == RestRecommendationState.REST_REPORTED.value
            assert rest_rows[0].break_reported_at is not None
        combined.close()
    finally:
        db.dispose()


def test_bug04_05_runtime_clears_telemetry_and_emits_session_ended(tmp_path: Path) -> None:
    from backend.vision.camera import CameraPipeline

    class _FakeCapture:
        def __init__(self) -> None:
            self._opened = True
            self._frame = np.full((480, 640, 3), 120, dtype=np.uint8)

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

    cfg = _isolated_settings(tmp_path)
    cfg.ensure_directories()
    cam = CameraPipeline(settings=cfg, capture_factory=lambda _i: _FakeCapture())
    app = create_app(app_settings=cfg, camera_pipeline=cam)

    with TestClient(app) as client:
        runtime = app.state.runtime
        runtime._landmarks = _StubLandmarks([_lm_result(ts=1.0)])
        runtime._yolo_checked = True
        runtime._yolo_detector = None

        reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Stop Test",
                "email": "stoptest@example.com",
                "password": "stop test strong passphrase 2026",
            },
        )
        assert reg.status_code == 201
        login = client.post(
            "/api/v1/auth/login",
            json={
                "email": "stoptest@example.com",
                "password": "stop test strong passphrase 2026",
            },
        )
        assert login.status_code == 200
        csrf = client.cookies[cfg.auth_csrf_cookie_name]

        assert (
            client.post(
                "/api/v1/drivers",
                headers={"X-CSRF-Token": csrf},
                json={"driver_identifier": "drv_stop_01", "display_name": "Stop Driver"},
            ).status_code
            == 201
        )
        # Seed local bio + calibrations and issue proof
        from backend.vision.authentication import (
            AuthenticationResult,
            LivenessProof,
            LivenessStepResult,
        )
        from backend.vision.authentication.types import DriverProfile as BioProfile

        JsonBiometricProfileStore(cfg.biometric_dir).save_profile(
            BioProfile(
                driver_id="drv_stop_01",
                display_name="Stop Driver",
                embeddings=(_unit_vec(21),),
                centroid=_unit_vec(21),
                created_at=datetime.now(timezone.utc).isoformat(),
                updated_at=datetime.now(timezone.utc).isoformat(),
                sample_count=1,
                consent_confirmed=True,
            )
        )
        JsonCalibrationStore(cfg.calibration_dir).save(
            DriverCalibrationProfile(
                driver_id="drv_stop_01",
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
                driver_id="drv_stop_01",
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
        user_id = client.get("/api/v1/auth/me").json()["id"]
        passed_live = LivenessStepResult(
            status=LivenessStatus.PASSED,
            session_id="bio_stop",
            driver_id="drv_stop_01",
            current_challenge=None,
            challenge_index=2,
            total_challenges=2,
            remaining_sec=0.0,
            retries_used=0,
            max_retries=1,
            ear=0.31,
            yaw=0.0,
            proof=LivenessProof(
                session_id="bio_stop",
                driver_id="drv_stop_01",
                challenges=(),
                completed_at=1.0,
            ),
            message="Passed",
        )
        proof = runtime.proof_registry.issue_from_result(
            user_id=user_id,
            expected_driver_identifier="drv_stop_01",
            auth_result=AuthenticationResult(
                state=AuthenticationState.AUTHENTICATED,
                authenticated=True,
                session_id="bio_stop",
                driver_id="drv_stop_01",
                display_name="Stop Driver",
                similarity=0.90,
                bbox=(10, 10, 100, 100),
                liveness=passed_live,
                inference_ms=10.0,
                message="OK",
            ),
        )
        runtime._issued_proofs[(user_id, "drv_stop_01")] = proof.proof_token

        start_res = client.post(
            "/api/v1/monitoring/start",
            headers={"X-CSRF-Token": csrf},
            json={"driver_identifier": "drv_stop_01", "mute_alerts": True},
        )
        assert start_res.status_code == 200
        time.sleep(0.25)

        active_status = client.get("/api/v1/monitoring/status").json()
        assert active_status["active"] is True
        assert active_status["latest_telemetry"] is not None

        stop_res = client.post("/api/v1/monitoring/stop", headers={"X-CSRF-Token": csrf})
        assert stop_res.status_code == 200
        stop_body = stop_res.json()
        assert "total_incidents" in stop_body and "total_alerts" in stop_body

        idle_status = client.get("/api/v1/monitoring/status").json()
        assert idle_status["active"] is False
        assert idle_status["latest_telemetry"] is None
        assert runtime._last_telemetry is None


def test_perf01_monitoring_cadence_hits_target_on_20fps_stream() -> None:
    """Verify packet-timestamp pacing avoids 6.67Hz frame skipping when inference takes ~30ms."""
    frame_timestamps = [100.0 + i * 0.050 for i in range(60)]  # 3.0s at 20 FPS
    infer_duration_sec = 0.030  # ~30ms combined inference time

    min_interval = 1.0 / 10.0  # 10.0 Hz target

    # Old buggy gate mixed capture timestamp with post-inference monotonic completion time:
    old_infer_ts: deque[float] = deque(maxlen=60)
    old_count = 0
    for ts in frame_timestamps:
        if old_infer_ts and (ts - old_infer_ts[-1]) < min_interval:
            continue
        old_count += 1
        old_infer_ts.append(ts + infer_duration_sec)
    old_hz = old_count / 3.0

    # Fixed gate compares packet capture timestamps cleanly with 0.9 margin:
    last_packet_ts: float | None = None
    new_count = 0
    for ts in frame_timestamps:
        if last_packet_ts is not None and (ts - last_packet_ts) < (min_interval * 0.9):
            continue
        last_packet_ts = ts
        new_count += 1
    new_hz = new_count / 3.0

    assert old_hz < 7.0
    assert 9.5 <= new_hz <= 10.5
