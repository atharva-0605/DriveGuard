"""Focused unit and integration tests for Stage 6 Phase 6.1 database, auth, and persistence."""

from datetime import datetime, timedelta, timezone
import numpy as np
import pytest
from sqlalchemy import inspect, select

from backend.app.core.config import load_settings
from backend.database import (
    AlertEventRecord,
    AuthenticationSession,
    DatabaseManager,
    MonitoringSessionRecord,
    RiskSnapshotRecord,
    SafetyIncidentRecord,
    SessionStatus,
    UserAccount,
)
from backend.safety.alerts import (
    AlertConfig,
    IntelligentSafetyAlertService,
)
from backend.safety.risk import (
    ComponentRiskScore,
    MonitoringAvailability,
    RiskAssessment,
    RiskLevel,
    RiskTrend,
)
from backend.security import (
    BiometricProofError,
    BiometricProofRegistry,
    SecurityValidationError,
    hash_token,
)
from backend.services import (
    AccountAuthenticationService,
    AccountLockedError,
    BiometricSourceError,
    DriverLinkingAuthorizationError,
    DriverProfileConflictError,
    DriverProfileManagementService,
    DuplicateEmailError,
    HistoricalAnalyticsService,
    InactiveAccountError,
    InvalidCredentialsError,
    InvalidSessionTokenError,
    MonitoringSessionService,
    PersistenceCoordinator,
    RiskSnapshotWrite,
    SessionAuthorizationError,
    SessionConflictError,
)
from backend.vision.attention.calibration import JsonAttentionCalibrationStore
from backend.vision.attention.types import (
    AttentionAssessment,
    AttentionCalibrationProfile,
    AttentionState,
    CombinedMonitoringResult,
    HeadDirection,
)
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
from backend.vision.fatigue.calibration import JsonCalibrationStore
from backend.vision.fatigue.types import (
    DriverCalibrationProfile,
    FatigueAssessment,
    FatigueState,
)


def _setup_env(tmp_path):
    cfg = load_settings(project_root=tmp_path)
    cfg.ensure_directories()
    db = DatabaseManager(settings=cfg)
    db.initialize()
    return cfg, db


def _make_passed_auth_result(driver_id: str, session_id: str = "bio_sess_1") -> AuthenticationResult:
    proof = LivenessProof(
        session_id="live_sess_1",
        driver_id=driver_id,
        challenges=(LivenessChallengeType.BLINK, LivenessChallengeType.TURN_LEFT),
        completed_at=10.0,
    )
    liveness = LivenessStepResult(
        status=LivenessStatus.PASSED,
        session_id="live_sess_1",
        driver_id=driver_id,
        current_challenge=None,
        challenge_index=2,
        total_challenges=2,
        remaining_sec=5.0,
        retries_used=0,
        max_retries=2,
        ear=0.31,
        yaw=0.0,
        proof=proof,
        message="Liveness verified",
    )
    return AuthenticationResult(
        state=AuthenticationState.AUTHENTICATED,
        authenticated=True,
        session_id=session_id,
        driver_id=driver_id,
        display_name="Test Driver",
        similarity=0.88,
        bbox=(10, 10, 100, 100),
        liveness=liveness,
        inference_ms=15.0,
        message="Authenticated",
    )


def _seed_local_driver(cfg, driver_id: str = "driver_local_01", *, with_calibrations: bool = True) -> None:
    bio_store = JsonBiometricProfileStore(cfg.biometric_dir)
    vec = normalize_embedding(np.ones(SFACE_EMBEDDING_DIM, dtype=np.float32))
    bio_store.save_profile(
        BiometricDriverProfile(
            driver_id=driver_id,
            display_name="Local Verified Driver",
            embeddings=(vec,),
            centroid=vec,
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat(),
            sample_count=5,
            consent_confirmed=True,
        )
    )
    if with_calibrations:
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


def _combined_result(
    ts: float,
    *,
    driver_id: str,
    session_id: str,
    risk_score: float | None,
    risk_level: RiskLevel | None,
    availability: MonitoringAvailability,
    prolonged_closure: bool = False,
    fatigue_score: float | None = 10.0,
    alert_service: IntelligentSafetyAlertService | None = None,
) -> CombinedMonitoringResult:
    fat_comp = ComponentRiskScore(
        name="fatigue",
        available=(fatigue_score is not None),
        fresh=(fatigue_score is not None),
        raw_score=fatigue_score,
        weight=0.45,
        weighted_contribution=round(fatigue_score * 0.45, 2) if fatigue_score is not None else None,
        status_label="high_fatigue" if prolonged_closure else "normal",
        reasons=("Prolonged eye closure active",) if prolonged_closure else (),
    )
    att_comp = ComponentRiskScore(
        name="attention",
        available=(availability != MonitoringAvailability.MONITORING_UNAVAILABLE),
        fresh=(availability != MonitoringAvailability.MONITORING_UNAVAILABLE),
        raw_score=8.0 if availability != MonitoringAvailability.MONITORING_UNAVAILABLE else None,
        weight=0.35,
        weighted_contribution=2.8 if availability != MonitoringAvailability.MONITORING_UNAVAILABLE else None,
        status_label="attentive" if availability != MonitoringAvailability.MONITORING_UNAVAILABLE else "unavailable",
        reasons=(),
    )
    ph_avail = availability == MonitoringAvailability.AVAILABLE
    ph_comp = ComponentRiskScore(
        name="phone_activity",
        available=ph_avail,
        fresh=ph_avail,
        raw_score=0.0 if ph_avail else None,
        weight=0.20,
        weighted_contribution=0.0 if ph_avail else None,
        status_label="no_phone_detected" if ph_avail else "unavailable",
        reasons=(),
    )
    risk = RiskAssessment(
        driver_id=driver_id,
        session_id=session_id,
        timestamp=ts,
        risk_score=risk_score,
        is_partial_score=(availability == MonitoringAvailability.PARTIAL_MONITORING),
        risk_level=risk_level,
        availability=availability,
        fatigue_risk=fat_comp,
        attention_risk=att_comp,
        phone_activity_risk=ph_comp,
        unavailable_components=tuple(c.name for c in (fat_comp, att_comp, ph_comp) if not c.available),
        applied_severity_overrides=("Prolonged eye closure floor (HIGH)",) if prolonged_closure else (),
        interaction_adjustments=(),
        interaction_bonus=0.0,
        dominant_risk_factors=("fatigue (high_fatigue, 78/100)",) if prolonged_closure else (),
        risk_trend=RiskTrend.RISING if prolonged_closure else RiskTrend.STABLE,
        current_level_duration_sec=1.0,
        recent_risk_events=(),
        monitoring_integrity_conditions=("Phone activity unavailable",) if availability == MonitoringAvailability.PARTIAL_MONITORING else (),
        reasons=(),
        inference_ms=0.1,
        message="test",
    )
    alerts = alert_service.evaluate(risk) if alert_service is not None else None
    fat = FatigueAssessment(
        state=FatigueState.HIGH_FATIGUE if prolonged_closure else FatigueState.NORMAL,
        timestamp=ts,
        driver_id=driver_id,
        calibrated=True,
        tracking_valid=True,
        ear=0.18 if prolonged_closure else 0.30,
        mar=0.10,
        eye_metrics=None,
        yawn_metrics=None,
        perclos=None,
        calibration_progress=None,
        contributing_reasons=(),
        inference_ms=10.0,
        message="ok",
    )
    att = AttentionAssessment(
        state=AttentionState.ATTENTIVE,
        timestamp=ts,
        driver_id=driver_id,
        calibrated=True,
        tracking_valid=True,
        direction=HeadDirection.FORWARD,
        relative_orientation=None,
        directional_metrics=None,
        nod_metrics=None,
        presence_metrics=None,
        calibration_progress=None,
        contributing_reasons=(),
        inference_ms=10.0,
        message="ok",
    )
    return CombinedMonitoringResult(
        timestamp=ts,
        driver_id=driver_id,
        tracking_valid=(availability != MonitoringAvailability.MONITORING_UNAVAILABLE),
        fatigue=fat,
        attention=att,
        inference_ms=12.0,
        object_detection=None,
        phone_activity=None,
        risk=risk,
        alerts=alerts,
    )


def test_database_migrations_pragmas_and_constraints(tmp_path) -> None:
    cfg, db = _setup_env(tmp_path)
    try:
        assert db.db_path.is_file()
        pragmas = db.get_pragmas()
        assert pragmas["foreign_keys"] == 1
        assert pragmas["journal_mode"] == "wal"
        assert pragmas["busy_timeout"] == cfg.database_busy_timeout_ms

        tables = set(inspect(db.engine).get_table_names())
        expected = {
            "alembic_version",
            "user_accounts",
            "authentication_sessions",
            "driver_profiles",
            "monitoring_sessions",
            "safety_incidents",
            "alert_events",
            "risk_snapshots",
            "rest_recommendations",
        }
        assert expected.issubset(tables)
    finally:
        db.dispose()


def test_account_auth_argon2id_throttling_expiry_and_password_change(tmp_path) -> None:
    cfg, db = _setup_env(tmp_path)
    try:
        auth = AccountAuthenticationService(db, settings=cfg)

        with pytest.raises(SecurityValidationError):
            auth.register(full_name="Short Pw", email="a@example.com", password="short")

        user = auth.register(
            full_name="Driver Owner",
            email="  Owner@Example.COM  ",
            password="correct horse battery staple",
        )
        assert user.email == "owner@example.com"
        assert not hasattr(user, "password_hash")

        with pytest.raises(DuplicateEmailError):
            auth.register(
                full_name="Dup",
                email="owner@example.com",
                password="another strong passphrase 123",
            )

        # Verify Argon2id stored hash & generic failure + throttling
        with db.session_scope() as s:
            row = s.scalar(select(UserAccount).where(UserAccount.id == user.id))
            assert row is not None
            assert row.password_hash.startswith("$argon2id$")

        for _ in range(cfg.auth_max_failed_attempts - 1):
            with pytest.raises(InvalidCredentialsError):
                auth.login(email="owner@example.com", password="wrong password 12345")

        with pytest.raises(AccountLockedError):
            auth.login(email="owner@example.com", password="wrong password 12345")

        # Reset tracker via fresh service to verify login, token hashing, expiry, and revocation
        auth2 = AccountAuthenticationService(db, settings=cfg)
        login_res = auth2.login(
            email="owner@example.com", password="correct horse battery staple"
        )
        assert login_res.user.email == "owner@example.com"
        assert len(login_res.token) >= 32

        # Confirm raw token is NOT in DB, only SHA-256 hash
        with db.session_scope() as s:
            sess_row = s.get(AuthenticationSession, login_res.session_id)
            assert sess_row is not None
            assert sess_row.token_hash == hash_token(login_res.token)
            assert sess_row.token_hash != login_res.token

        validated = auth2.validate_session(login_res.token)
        assert validated.user.id == user.id

        # Password change revokes active sessions
        revoked = auth2.change_password(
            user_id=user.id,
            current_password="correct horse battery staple",
            new_password="new stronger passphrase 2026!",
        )
        assert revoked >= 1
        with pytest.raises(InvalidSessionTokenError):
            auth2.validate_session(login_res.token)

        # Login with new password -> logout revokes -> expiry rejection
        login2 = auth2.login(
            email="owner@example.com", password="new stronger passphrase 2026!"
        )
        assert auth2.logout(login2.token) is True
        with pytest.raises(InvalidSessionTokenError):
            auth2.validate_session(login2.token)

        # Force expired token check
        login3 = auth2.login(
            email="owner@example.com", password="new stronger passphrase 2026!"
        )
        with db.session_scope() as s:
            row3 = s.get(AuthenticationSession, login3.session_id)
            assert row3 is not None
            row3.expires_at = datetime.now(timezone.utc) - timedelta(seconds=10)
        with pytest.raises(InvalidSessionTokenError):
            auth2.validate_session(login3.token)

        # Deactivated accounts rejected
        auth2.set_account_active(user_id=user.id, is_active=False)
        with pytest.raises(InactiveAccountError):
            auth2.login(
                email="owner@example.com", password="new stronger passphrase 2026!"
            )
    finally:
        db.dispose()


def test_driver_linking_ownership_and_biometric_proof_isolation(tmp_path) -> None:
    cfg, db = _setup_env(tmp_path)
    try:
        auth = AccountAuthenticationService(db, settings=cfg)
        u1 = auth.register(
            full_name="User One", email="u1@example.com", password="passphrase one 12345"
        )
        u2 = auth.register(
            full_name="User Two", email="u2@example.com", password="passphrase two 12345"
        )

        _seed_local_driver(cfg, "driver_local_01", with_calibrations=True)
        drv_svc = DriverProfileManagementService(db, settings=cfg)

        # Cannot create or link without explicit authorization
        with pytest.raises(DriverLinkingAuthorizationError):
            drv_svc.link_existing_biometric_profile(
                user_id=u1.id,
                driver_identifier="driver_local_01",
                explicit_owner_authorization=False,
            )
        with pytest.raises(BiometricSourceError):
            drv_svc.link_existing_biometric_profile(
                user_id=u1.id,
                driver_identifier="missing_driver",
                explicit_owner_authorization=True,
            )

        linked = drv_svc.link_existing_biometric_profile(
            user_id=u1.id,
            driver_identifier="driver_local_01",
            explicit_owner_authorization=True,
        )
        assert linked.biometric_enrollment_status == "enrolled"
        assert linked.fatigue_calibration_status == "calibrated"
        assert linked.attention_calibration_status == "calibrated"

        # Duplicate / cross-account linking rejected
        with pytest.raises(DriverProfileConflictError):
            drv_svc.link_existing_biometric_profile(
                user_id=u2.id,
                driver_identifier="driver_local_01",
                explicit_owner_authorization=True,
            )

        # Ownership isolation
        assert len(drv_svc.list_profiles(user_id=u1.id)) == 1
        assert len(drv_svc.list_profiles(user_id=u2.id)) == 0

        # Biometric proof validation: failed/mismatch rejected, single-use enforced
        registry = BiometricProofRegistry(proof_ttl_sec=60.0)
        bad_auth = AuthenticationResult(
            state=AuthenticationState.AUTHENTICATION_FAILED,
            authenticated=False,
            session_id="s_bad",
            driver_id="driver_local_01",
            display_name=None,
            similarity=0.2,
            bbox=None,
            liveness=None,
            inference_ms=5.0,
            message="Failed",
        )
        with pytest.raises(BiometricProofError):
            registry.issue_from_result(
                user_id=u1.id,
                expected_driver_identifier="driver_local_01",
                auth_result=bad_auth,
            )

        good_auth = _make_passed_auth_result("driver_local_01")
        proof = registry.issue_from_result(
            user_id=u1.id,
            expected_driver_identifier="driver_local_01",
            auth_result=good_auth,
            now_monotonic=100.0,
        )

        # Expired rejected
        with pytest.raises(BiometricProofError):
            registry.consume_proof(
                proof.proof_token,
                user_id=u1.id,
                driver_identifier="driver_local_01",
                now_monotonic=200.0,
            )

        proof2 = registry.issue_from_result(
            user_id=u1.id,
            expected_driver_identifier="driver_local_01",
            auth_result=good_auth,
        )
        sess_svc = MonitoringSessionService(db, proof_registry=registry, settings=cfg)

        # Wrong account owner rejected
        with pytest.raises(SessionAuthorizationError):
            sess_svc.start_authenticated_session(
                user_id=u2.id,
                driver_identifier="driver_local_01",
                biometric_proof_token=proof2.proof_token,
                start_persistence_worker=False,
            )

        # Valid owner + proof succeeds, consumes proof, blocks concurrent session on same camera
        handle = sess_svc.start_authenticated_session(
            user_id=u1.id,
            driver_identifier="driver_local_01",
            biometric_proof_token=proof2.proof_token,
            start_persistence_worker=False,
        )
        assert handle.session_id.startswith("mon_")

        sess_svc2 = MonitoringSessionService(db, proof_registry=registry, settings=cfg)
        proof3 = registry.issue_from_result(
            user_id=u1.id,
            expected_driver_identifier="driver_local_01",
            auth_result=good_auth,
        )
        with pytest.raises(SessionConflictError):
            sess_svc2.start_authenticated_session(
                user_id=u1.id,
                driver_identifier="driver_local_01",
                biometric_proof_token=proof3.proof_token,
                start_persistence_worker=False,
            )

        sess_svc.end_session(status=SessionStatus.COMPLETED, termination_reason="SESSION_ENDED")

        # Reusing consumed proof2 is rejected
        with pytest.raises(SessionAuthorizationError):
            sess_svc.start_authenticated_session(
                user_id=u1.id,
                driver_identifier="driver_local_01",
                biometric_proof_token=proof2.proof_token,
                start_persistence_worker=False,
            )
    finally:
        db.dispose()


def test_session_persistence_snapshots_incidents_alerts_and_crash_recovery(tmp_path) -> None:
    cfg, db = _setup_env(tmp_path)
    try:
        auth = AccountAuthenticationService(db, settings=cfg)
        u1 = auth.register(
            full_name="Driver A", email="da@example.com", password="passphrase driver a 123"
        )
        u2 = auth.register(
            full_name="Driver B", email="db@example.com", password="passphrase driver b 123"
        )
        _seed_local_driver(cfg, "driver_local_01")
        drv_svc = DriverProfileManagementService(db, settings=cfg)
        drv_svc.link_existing_biometric_profile(
            user_id=u1.id, driver_identifier="driver_local_01", explicit_owner_authorization=True
        )

        registry = BiometricProofRegistry()
        proof = registry.issue_from_result(
            user_id=u1.id,
            expected_driver_identifier="driver_local_01",
            auth_result=_make_passed_auth_result("driver_local_01"),
        )
        alert_svc = IntelligentSafetyAlertService(
            config=AlertConfig(audio_muted=True, rest_high_fatigue_persistence_sec=3.0),
            start_audio_worker=False,
        )
        sess_svc = MonitoringSessionService(db, proof_registry=registry, settings=cfg)
        handle = sess_svc.start_authenticated_session(
            user_id=u1.id,
            driver_identifier="driver_local_01",
            biometric_proof_token=proof.proof_token,
            alert_service=alert_svc,
            start_persistence_worker=True,
        )

        t0 = handle.started_at_monotonic
        # Feed 15 frames over 10 seconds: periodic 5s snapshots + transition + partial + prolonged closure
        sess_svc.record_monitoring_update(
            _combined_result(
                t0 + 0.5,
                driver_id="driver_local_01",
                session_id=handle.session_id,
                risk_score=10.0,
                risk_level=RiskLevel.LOW,
                availability=MonitoringAvailability.AVAILABLE,
                alert_service=alert_svc,
            ),
            monotonic_now=t0 + 0.5,
        )
        # Transition to HIGH prolonged eye closure at t0+2.0s (unresolved when session ends!)
        for dt in (2.0, 3.0, 4.5, 6.0):
            sess_svc.record_monitoring_update(
                _combined_result(
                    t0 + dt,
                    driver_id="driver_local_01",
                    session_id=handle.session_id,
                    risk_score=66.0,
                    risk_level=RiskLevel.HIGH,
                    availability=MonitoringAvailability.PARTIAL_MONITORING if dt == 4.5 else MonitoringAvailability.AVAILABLE,
                    prolonged_closure=True,
                    fatigue_score=80.0,
                    alert_service=alert_svc,
                ),
                monotonic_now=t0 + dt,
            )
        # Unavailable tick (must NOT be counted as zero risk)
        sess_svc.record_monitoring_update(
            _combined_result(
                t0 + 8.0,
                driver_id="driver_local_01",
                session_id=handle.session_id,
                risk_score=None,
                risk_level=None,
                availability=MonitoringAvailability.MONITORING_UNAVAILABLE,
                fatigue_score=None,
                alert_service=alert_svc,
            ),
            monotonic_now=t0 + 8.0,
        )

        report = sess_svc.end_session(
            status=SessionStatus.COMPLETED,
            termination_reason="SESSION_ENDED",
            monotonic_end=t0 + 9.0,
        )
        assert report.final_status == SessionStatus.COMPLETED
        assert report.unflushed_warnings == ()
        assert report.persistence_metrics.failed_batches == 0
        assert report.persistence_metrics.worker_running is False

        analytics = HistoricalAnalyticsService(db)
        # Empty for user 2 (ownership isolation)
        assert analytics.get_session_detail(user_id=u2.id, session_id=handle.session_id) is None
        assert analytics.list_sessions(user_id=u2.id) == []

        detail = analytics.get_session_detail(user_id=u1.id, session_id=handle.session_id)
        assert detail is not None
        assert detail.session.duration_seconds == pytest.approx(9.0, abs=0.05)
        assert detail.session.valid_risk_observation_count == 5
        assert detail.session.partial_risk_observation_count == 1
        assert detail.session.unavailable_monitoring_duration > 0.0
        # Snapshots stored on transitions & ~5s cadence rather than every tick
        assert 2 <= len(detail.risk_snapshots) <= 5
        # Unresolved incident preserved WITHOUT false resolution
        assert len(detail.incidents) >= 1
        eye_inc = next(i for i in detail.incidents if i.category == "prolonged_eye_closure")
        assert eye_inc.resolution_status != "resolved"
        assert eye_inc.ended_at is None
        assert len(detail.alert_events) >= 1
        assert detail.alert_events[0].event_type == "CREATED"

        summary = analytics.get_summary_analytics(user_id=u1.id)
        assert summary.total_sessions == 1
        assert summary.incident_counts_by_category.get("prolonged_eye_closure", 0) >= 1

        # Test startup crash recovery for stale ACTIVE session without fabricating ended_at
        with db.session_scope() as s:
            stale = MonitoringSessionRecord(
                id="mon_stale_crash_1",
                driver_id=detail.session.driver_pk,
                started_at=datetime.now(timezone.utc) - timedelta(minutes=10),
                ended_at=None,
                duration_seconds=0.0,
                session_status=SessionStatus.ACTIVE.value,
                termination_reason="",
                driver_authentication_status="BIOMETRIC_LIVENESS_PASSED",
            )
            s.add(stale)
        recovered = MonitoringSessionService(db, proof_registry=registry, settings=cfg).recover_interrupted_sessions()
        assert recovered == 1
        stale_view = analytics.get_session_detail(user_id=u1.id, session_id="mon_stale_crash_1")
        assert stale_view is not None
        assert stale_view.session.session_status == SessionStatus.INTERRUPTED.value
        assert stale_view.session.ended_at is None

        # Test authorized deletion of monitoring session & driver profile + local cleanup
        assert analytics.delete_monitoring_session(user_id=u2.id, session_id=handle.session_id) is False
        assert analytics.delete_monitoring_session(user_id=u1.id, session_id=handle.session_id) is True
        assert analytics.get_session_detail(user_id=u1.id, session_id=handle.session_id) is None

        del_report = drv_svc.delete_profile(
            user_id=u1.id,
            driver_identifier="driver_local_01",
            confirm=True,
            delete_local_files=True,
        )
        assert del_report.fully_deleted is True
        assert len(del_report.deleted_files) == 3
    finally:
        db.dispose()


def test_persistence_coordinator_handles_storage_failure_gracefully(tmp_path) -> None:
    cfg, db = _setup_env(tmp_path)
    coord = PersistenceCoordinator(db, max_retries=1, start_worker=False)
    try:
        # Force an invalid foreign key / missing parent session write to simulate DB error
        coord.enqueue_snapshot(
            RiskSnapshotWrite(
                session_id="nonexistent_session",
                observed_at=datetime.now(timezone.utc),
                risk_score=50.0,
                risk_level="high",
                monitoring_availability="available",
                is_partial_score=False,
                fatigue_component_score=50.0,
                attention_component_score=20.0,
                phone_activity_component_score=0.0,
                risk_trend="rising",
                dominant_risk_factors=("fatigue",),
                is_transition=True,
            )
        )
        ok = coord.flush_once()
        assert ok is False
        metrics = coord.get_metrics()
        assert metrics.failed_batches == 1
        assert metrics.last_error is not None
    finally:
        coord.stop()
        db.dispose()


def test_authenticated_monitor_demo_real_init_and_failure_cleanup(tmp_path, monkeypatch) -> None:
    from dataclasses import replace
    from pathlib import Path
    from unittest.mock import MagicMock

    from backend.app.core.config import settings as repo_settings
    from backend.vision.camera import CameraError
    import scripts.authenticated_monitor_demo as amd

    # Use real downloaded ONNX/MediaPipe models while isolating DB and JSON stores in tmp_path.
    isolated = replace(
        load_settings(project_root=tmp_path),
        yunet_model_path=repo_settings.yunet_model_path,
        sface_model_path=repo_settings.sface_model_path,
        face_landmarker_model_path=repo_settings.face_landmarker_model_path,
        yolo_model_path=repo_settings.yolo_model_path,
    )
    isolated.ensure_directories()
    assert isolated.yunet_model_path.is_file()
    assert isolated.sface_model_path.is_file()
    assert isolated.face_landmarker_model_path.is_file()

    # Verify _initialize_auth_pipeline and _initialize_monitoring_pipeline with real models
    _seed_local_driver(isolated, "driver_local_01")
    recog, landmarks, driver_auth = amd._initialize_auth_pipeline(isolated)
    assert recog.has_profiles is True
    assert driver_auth.state == AuthenticationState.WAITING_FOR_FACE

    mock_pipeline = MagicMock()
    mock_pipeline.target_preview_fps = 20
    obj_worker, combined = amd._initialize_monitoring_pipeline(
        app_settings=isolated,
        pipeline=mock_pipeline,
        landmark_service=landmarks,
        driver_id="driver_local_01",
        mute_alerts=True,
    )
    assert combined.fatigue.is_calibrated is True
    assert combined.attention.is_calibrated is True
    combined.close()
    landmarks.close()

    # Verify run_authenticated_monitoring_demo revokes auth session and cleans up on camera failure
    db = DatabaseManager(settings=isolated)
    db.initialize()
    try:
        auth = AccountAuthenticationService(db, settings=isolated)
        user = auth.register(
            full_name="Test Runner",
            email="runner@example.com",
            password="valid strong passphrase 2026",
        )
        DriverProfileManagementService(db, settings=isolated).link_existing_biometric_profile(
            user_id=user.id,
            driver_identifier="driver_local_01",
            explicit_owner_authorization=True,
        )
    finally:
        db.dispose()

    failing_cam = MagicMock()
    failing_cam.target_preview_fps = 20
    failing_cam.start.side_effect = CameraError("Simulated camera open failure")

    monkeypatch.setattr(amd, "settings", isolated)
    monkeypatch.setattr(amd, "get_camera_pipeline", lambda _s: failing_cam)
    monkeypatch.setattr(amd, "getpass", lambda _prompt="": "valid strong passphrase 2026")

    exit_code = amd.run_authenticated_monitoring_demo(
        email="runner@example.com",
        driver_id="driver_local_01",
        duration_sec=5.0,
        mute_alerts=True,
        mirrored=True,
        headless=True,
    )
    assert exit_code == 1
    assert failing_cam.release.called

    # Verify no orphaned ACTIVE monitoring sessions and all auth sessions were revoked on exit.
    db_verify = DatabaseManager(settings=isolated)
    try:
        with db_verify.session_scope() as s:
            active_mon = s.scalars(
                select(MonitoringSessionRecord).where(
                    MonitoringSessionRecord.session_status == SessionStatus.ACTIVE.value
                )
            ).all()
            assert active_mon == []
            unrevoked_auth = s.scalars(
                select(AuthenticationSession).where(AuthenticationSession.revoked_at.is_(None))
            ).all()
            assert unrevoked_auth == []
    finally:
        db_verify.dispose()


def test_real_combined_service_end_to_end_session_lifecycle(tmp_path, monkeypatch) -> None:
    from dataclasses import replace

    from backend.app.core.config import settings as repo_settings
    from backend.vision.attention import CombinedDriverMonitoringService
    from backend.vision.landmarks import (
        FaceLandmarkFrame,
        FaceLandmarkService,
        HeadOrientation,
        LandmarkExtractionResult,
        LandmarkStatus,
    )

    isolated = replace(
        load_settings(project_root=tmp_path),
        yunet_model_path=repo_settings.yunet_model_path,
        sface_model_path=repo_settings.sface_model_path,
        face_landmarker_model_path=repo_settings.face_landmarker_model_path,
        yolo_model_path=repo_settings.yolo_model_path,
        risk_snapshot_interval_sec=1.0,
        rest_high_fatigue_persistence_sec=3.0,
        rest_prolonged_closure_count=1,
    )
    isolated.ensure_directories()
    _seed_local_driver(isolated, "driver_local_01", with_calibrations=True)

    db = DatabaseManager(settings=isolated)
    db.initialize()
    landmark_service = FaceLandmarkService(settings=isolated)
    combined = CombinedDriverMonitoringService(
        landmark_service,
        driver_id="driver_local_01",
        settings=isolated,
        enable_activity_monitoring=True,
        enable_risk_engine=True,
        enable_safety_alerts=True,
        mute_alerts=True,
    )

    def _make_landmarks(ts: float, ear: float) -> LandmarkExtractionResult:
        pts = np.full((478, 3), 0.5, dtype=np.float32)
        pts[:, 0] = np.linspace(0.35, 0.65, 478, dtype=np.float32)
        pts[:, 1] = np.linspace(0.30, 0.70, 478, dtype=np.float32)
        frame = FaceLandmarkFrame(
            landmarks=pts,
            left_eye=np.zeros((6, 2), dtype=np.float32),
            right_eye=np.zeros((6, 2), dtype=np.float32),
            left_ear=ear,
            right_ear=ear,
            mean_ear=ear,
            head_orientation=HeadOrientation(yaw=0.0, pitch=0.0, roll=0.0),
            timestamp=ts,
            inference_ms=8.0,
            mouth=np.zeros((8, 2), dtype=np.float32),
            mar=0.10,
            frame_size=(640, 480),
        )
        return LandmarkExtractionResult(
            status=LandmarkStatus.OK,
            face_count=1,
            data=frame,
            inference_ms=8.0,
            message="OK",
        )

    try:
        auth = AccountAuthenticationService(db, settings=isolated)
        user = auth.register(
            full_name="Lifecycle Tester",
            email="lifecycle@example.com",
            password="valid strong passphrase 2026",
        )
        login_res = auth.login(
            email="lifecycle@example.com", password="valid strong passphrase 2026"
        )
        DriverProfileManagementService(db, settings=isolated).link_existing_biometric_profile(
            user_id=user.id,
            driver_identifier="driver_local_01",
            explicit_owner_authorization=True,
        )

        registry = BiometricProofRegistry(proof_ttl_sec=60.0)
        sess_svc = MonitoringSessionService(db, proof_registry=registry, settings=isolated)

        # 1. Verify startup failure rollback: error inside reset_session marks row FAILED & frees camera
        proof_fail = registry.issue_from_result(
            user_id=user.id,
            expected_driver_identifier="driver_local_01",
            auth_result=_make_passed_auth_result("driver_local_01", "bio_fail"),
        )
        orig_reset = combined.reset_session
        monkeypatch.setattr(
            combined,
            "reset_session",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("Simulated reset failure")),
        )
        with pytest.raises(RuntimeError, match="Simulated reset failure"):
            sess_svc.start_authenticated_session(
                user_id=user.id,
                driver_identifier="driver_local_01",
                biometric_proof_token=proof_fail.proof_token,
                combined_service=combined,
                start_persistence_worker=False,
            )
        monkeypatch.setattr(combined, "reset_session", orig_reset)

        with db.session_scope() as s:
            failed_rows = s.scalars(
                select(MonitoringSessionRecord).where(
                    MonitoringSessionRecord.session_status == SessionStatus.FAILED.value
                )
            ).all()
            active_rows = s.scalars(
                select(MonitoringSessionRecord).where(
                    MonitoringSessionRecord.session_status == SessionStatus.ACTIVE.value
                )
            ).all()
            assert len(failed_rows) == 1
            assert active_rows == []

        # 2. Now run full real session start -> combined evaluations -> rest/incidents -> clean end
        proof_ok = registry.issue_from_result(
            user_id=user.id,
            expected_driver_identifier="driver_local_01",
            auth_result=_make_passed_auth_result("driver_local_01", "bio_ok"),
        )
        handle = sess_svc.start_authenticated_session(
            user_id=user.id,
            driver_identifier="driver_local_01",
            biometric_proof_token=proof_ok.proof_token,
            combined_service=combined,
            start_persistence_worker=True,
        )
        assert combined.risk is not None
        assert combined.risk.session_id == handle.session_id

        t0 = handle.started_at_monotonic
        # Baseline valid attentive frames
        for i in range(12):
            ts = t0 + i * 0.25
            res = combined.process_landmarks(_make_landmarks(ts, ear=0.31), timestamp=ts)
            assert res.risk is not None and res.risk.session_id == handle.session_id
            assert res.alerts is not None and res.alerts.session_id == handle.session_id
            sess_svc.record_monitoring_update(res, monotonic_now=ts)

        # Prolonged closed-eye frames -> triggers PROLONGED_EYE_CLOSURE + REST_RECOMMENDED
        for i in range(18):
            ts = t0 + 3.2 + i * 0.25
            res = combined.process_landmarks(_make_landmarks(ts, ear=0.14), timestamp=ts)
            sess_svc.record_monitoring_update(res, monotonic_now=ts)

        # Self-reported break followed by another update exercises naive/UTC RestRecommendationRecord upsert
        assert combined.alerts is not None
        combined.alerts.report_break_taken(timestamp=t0 + 7.8)
        res_after_break = combined.process_landmarks(
            _make_landmarks(t0 + 8.0, ear=0.31), timestamp=t0 + 8.0
        )
        sess_svc.record_monitoring_update(res_after_break, monotonic_now=t0 + 8.0)

        term = sess_svc.end_session(
            status=SessionStatus.COMPLETED,
            termination_reason="SESSION_ENDED",
            monotonic_end=t0 + 8.5,
        )
        assert term.persistence_metrics.failed_batches == 0
        assert term.persistence_metrics.worker_running is False

        analytics = HistoricalAnalyticsService(db)
        detail = analytics.get_session_detail(user_id=user.id, session_id=handle.session_id)
        assert detail is not None
        assert detail.session.session_status == SessionStatus.COMPLETED.value
        assert detail.session.valid_risk_observation_count > 0
        assert len(detail.risk_snapshots) >= 2
        assert any(i.category == "prolonged_eye_closure" for i in detail.incidents)
        assert len(detail.alert_events) >= 1
        assert len(detail.rest_recommendations) >= 1

        assert auth.logout(login_res.token) is True
        with pytest.raises(InvalidSessionTokenError):
            auth.validate_session(login_res.token)
    finally:
        combined.close()
        landmark_service.close()
        db.dispose()


def test_persistence_coalescing_reduces_write_batches_without_losing_events(tmp_path) -> None:
    """Verify routine duration-only incident updates coalesce without dropping transitions or events."""
    cfg, db = _setup_env(tmp_path)
    try:
        auth = AccountAuthenticationService(db, settings=cfg)
        user = auth.register(
            full_name="Coalesce Tester",
            email="coalesce@example.com",
            password="coalesce strong passphrase 2026",
        )
        _seed_local_driver(cfg, "driver_coalesce")
        drv_svc = DriverProfileManagementService(db, settings=cfg)
        drv_svc.link_existing_biometric_profile(
            user_id=user.id,
            driver_identifier="driver_coalesce",
            explicit_owner_authorization=True,
        )
        registry = BiometricProofRegistry()
        proof = registry.issue_from_result(
            user_id=user.id,
            expected_driver_identifier="driver_coalesce",
            auth_result=_make_passed_auth_result("driver_coalesce"),
        )
        alert_svc = IntelligentSafetyAlertService(
            config=AlertConfig(audio_muted=True, rest_high_fatigue_persistence_sec=2.0),
            start_audio_worker=False,
        )
        sess_svc = MonitoringSessionService(db, proof_registry=registry, settings=cfg)
        handle = sess_svc.start_authenticated_session(
            user_id=user.id,
            driver_identifier="driver_coalesce",
            biometric_proof_token=proof.proof_token,
            alert_service=alert_svc,
            start_persistence_worker=True,
        )

        t0 = handle.started_at_monotonic
        # Simulate 120 rapid monitoring ticks (12 seconds @ 10 Hz) during active prolonged closure
        for i in range(120):
            ts = t0 + (i + 1) * 0.1
            sess_svc.record_monitoring_update(
                _combined_result(
                    ts,
                    driver_id="driver_coalesce",
                    session_id=handle.session_id,
                    risk_score=74.0,
                    risk_level=RiskLevel.HIGH,
                    availability=MonitoringAvailability.AVAILABLE,
                    prolonged_closure=True,
                    fatigue_score=84.0,
                    alert_service=alert_svc,
                ),
                monotonic_now=ts,
            )

        # Recover cleanly over recovery hysteresis window -> transitions incident to resolved
        for j in range(15):
            rec_ts = t0 + 13.0 + j * 0.4
            sess_svc.record_monitoring_update(
                _combined_result(
                    rec_ts,
                    driver_id="driver_coalesce",
                    session_id=handle.session_id,
                    risk_score=12.0,
                    risk_level=RiskLevel.LOW,
                    availability=MonitoringAvailability.AVAILABLE,
                    prolonged_closure=False,
                    fatigue_score=10.0,
                    alert_service=alert_svc,
                ),
                monotonic_now=rec_ts,
            )

        report = sess_svc.end_session(
            status=SessionStatus.COMPLETED,
            termination_reason="SESSION_ENDED",
            monotonic_end=t0 + 19.5,
        )
        pm = report.persistence_metrics
        assert pm.failed_batches == 0
        # Dramatic write reduction vs 120+ per-tick incident updates & batches:
        assert pm.incidents_written <= 30
        assert pm.write_batches <= 35

        detail = HistoricalAnalyticsService(db).get_session_detail(
            user_id=user.id, session_id=handle.session_id
        )
        assert detail is not None
        eye_inc = next(i for i in detail.incidents if i.category == "prolonged_eye_closure")
        assert eye_inc.resolution_status == "resolved"
        assert eye_inc.duration_seconds >= 10.0
        assert len(detail.alert_events) >= 2  # CREATED + RESOLVED/ESCALATED preserved
        assert len(detail.rest_recommendations) >= 1
    finally:
        db.dispose()


