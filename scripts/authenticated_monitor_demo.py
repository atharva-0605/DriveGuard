"""Authenticated persistent monitoring session CLI reusing shared camera and AI pipelines."""

import argparse
from collections import deque
from getpass import getpass
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings, settings  # noqa: E402
from backend.database import DatabaseManager, SessionStatus  # noqa: E402
from backend.security import BiometricProofRegistry  # noqa: E402
from backend.services import (  # noqa: E402
    AccountAuthenticationService,
    AccountServiceError,
    DriverProfileManagementService,
    DriverProfileServiceError,
    HistoricalAnalyticsService,
    MonitoringSessionService,
    SessionAuthorizationError,
    SessionConflictError,
)
from backend.vision.attention import (  # noqa: E402
    AttentionCalibrationError,
    CombinedDriverMonitoringService,
)
from backend.vision.authentication import (  # noqa: E402
    AuthenticationError,
    AuthenticationState,
    DriverAuthenticationService,
    FaceRecognitionService,
    JsonBiometricProfileStore,
    SFaceEmbedder,
    YuNetFaceDetector,
)
from backend.vision.camera import CameraError, CameraStatus, FrameSampler, get_camera_pipeline  # noqa: E402
from backend.vision.fatigue import CalibrationError  # noqa: E402
from backend.vision.landmarks import FaceLandmarkService, LandmarkError  # noqa: E402
from backend.vision.object_detection import (  # noqa: E402
    ObjectDetectionModelError,
    ObjectDetectionWorker,
    YoloOnnxDetector,
)
from scripts.driver_monitor_demo import _compute_rate, _draw_combined_overlay  # noqa: E402
from scripts.face_auth_demo import _draw_authentication_overlay  # noqa: E402

WINDOW_NAME = "SafeDrive Cockpit 2.0 — Authenticated Persistent Monitoring"


def _initialize_auth_pipeline(
    app_settings: Settings,
) -> tuple[FaceRecognitionService, FaceLandmarkService, DriverAuthenticationService]:
    """Build YuNet + SFace + MediaPipe driver authentication components using shared config."""
    detector = YuNetFaceDetector(settings=app_settings)
    embedder = SFaceEmbedder(settings=app_settings)
    bio_store = JsonBiometricProfileStore(app_settings.biometric_dir)
    recog_service = FaceRecognitionService(detector, embedder, bio_store, settings=app_settings)
    landmark_service = FaceLandmarkService(settings=app_settings)
    driver_auth = DriverAuthenticationService(
        recog_service,
        landmark_service,
        settings=app_settings,
    )
    return recog_service, landmark_service, driver_auth


def _initialize_monitoring_pipeline(
    *,
    app_settings: Settings,
    pipeline,
    landmark_service: FaceLandmarkService,
    driver_id: str,
    mute_alerts: bool,
) -> tuple[ObjectDetectionWorker, CombinedDriverMonitoringService]:
    """Build YOLO worker + combined fatigue/attention/activity/risk/alert service cleanly."""
    try:
        yolo_detector = YoloOnnxDetector(settings=app_settings)
    except ObjectDetectionModelError as exc:
        print(f"[Object Detection Unavailable] {exc}", file=sys.stderr)
        yolo_detector = None
    object_worker = ObjectDetectionWorker(pipeline, yolo_detector, settings=app_settings)
    combined = CombinedDriverMonitoringService(
        landmark_service,
        driver_id=driver_id,
        settings=app_settings,
        object_detection_worker=object_worker,
        enable_activity_monitoring=True,
        enable_risk_engine=True,
        enable_safety_alerts=True,
        mute_alerts=mute_alerts,
    )
    return object_worker, combined


def run_authenticated_monitoring_demo(
    *,
    email: str | None,
    driver_id: str,
    duration_sec: float,
    mute_alerts: bool,
    mirrored: bool,
    headless: bool,
) -> int:
    settings.ensure_directories()
    db = DatabaseManager(settings=settings)
    db.initialize()
    proof_registry = BiometricProofRegistry(proof_ttl_sec=settings.biometric_proof_ttl_sec)
    session_service = MonitoringSessionService(db, proof_registry=proof_registry, settings=settings)
    recovered = session_service.recover_interrupted_sessions()
    if recovered:
        print(f"Recovered {recovered} stale interrupted monitoring session(s).")

    auth_service = AccountAuthenticationService(db, settings=settings)
    driver_service = DriverProfileManagementService(db, settings=settings)
    analytics = HistoricalAnalyticsService(db)

    login_res = None
    pipeline = get_camera_pipeline(settings)
    landmark_service = None
    object_worker = None
    combined = None
    session_started = False

    try:
        acct_email = email or input("Account email: ").strip()
        acct_pw = getpass("Account password (hidden): ")
        login_res = auth_service.login(email=acct_email, password=acct_pw)
        print(f"Authenticated account: {login_res.user.email}")

        driver_view = driver_service.get_owned_profile(
            user_id=login_res.user.id, driver_identifier=driver_id
        )
        if not driver_view.local_biometric_present:
            print(
                f"[Error] Driver '{driver_id}' does not have local enrolled biometrics.",
                file=sys.stderr,
            )
            return 1

        # Initialize shared models and shared CameraPipeline once.
        recog_service, landmark_service, driver_auth = _initialize_auth_pipeline(settings)
        if not recog_service.has_profiles:
            print(
                "[Error] No valid registered biometric profiles available.",
                file=sys.stderr,
            )
            return 1
        driver_auth.start_new_session()

        try:
            pipeline.start()
        except CameraError as exc:
            print(f"[Camera Error] {exc}", file=sys.stderr)
            return 1

        # Step 1: Biometric + Liveness gate on shared camera (matching verified face_auth_demo flow).
        print(f"Starting biometric + liveness verification for '{driver_id}'...")
        identity_sampler = FrameSampler(min_interval_sec=1.0 / settings.face_recognition_target_fps)
        landmark_sampler = FrameSampler(min_interval_sec=1.0 / settings.landmark_target_fps)
        auth_infer_timestamps: deque[float] = deque(maxlen=60)
        frame_interval = 1.0 / float(pipeline.target_preview_fps)
        last_frame_id: int | None = None
        last_auth_res = None
        next_tick = time.monotonic()

        if not headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            packet = pipeline.wait_for_frame(last_frame_id=last_frame_id, timeout=0.5)
            metrics = pipeline.get_metrics()
            if metrics.status in (CameraStatus.DISCONNECTED, CameraStatus.ERROR):
                print(f"[Camera Error] {metrics.last_error}", file=sys.stderr)
                return 1
            if packet is not None:
                last_frame_id = packet.frame_id
                pipeline.record_preview_frame()
                active_sampler = (
                    landmark_sampler
                    if driver_auth.state == AuthenticationState.LIVENESS_IN_PROGRESS
                    else identity_sampler
                )
                if active_sampler.should_sample(packet):
                    last_auth_res = driver_auth.process_frame(packet.frame, timestamp=packet.timestamp)
                    auth_infer_timestamps.append(time.monotonic())
                    if last_auth_res.state in (
                        AuthenticationState.AUTHENTICATED,
                        AuthenticationState.AUTHENTICATION_FAILED,
                        AuthenticationState.TIMEOUT,
                    ):
                        break
                if not headless:
                    now_disp = time.monotonic()
                    auth_metrics = pipeline.get_metrics()
                    disp = packet.frame.copy()
                    _draw_authentication_overlay(
                        disp,
                        last_auth_res,
                        preview_fps=auth_metrics.preview_fps,
                        infer_fps=_compute_rate(auth_infer_timestamps, now_disp),
                    )
                    cv2.imshow(WINDOW_NAME, disp)

            next_tick += frame_interval
            sleep_sec = next_tick - time.monotonic()
            if sleep_sec < -frame_interval:
                next_tick = time.monotonic()
                sleep_sec = 0.0
            if not headless:
                key = cv2.waitKey(max(1, int(sleep_sec * 1000))) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("Cancelled during biometric authentication.")
                    return 0
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    print("Authentication window closed.")
                    return 0
            elif sleep_sec > 0.0:
                time.sleep(sleep_sec)

        if last_auth_res is None or not last_auth_res.authenticated:
            print(
                f"[Biometric Auth Rejected] {last_auth_res.message if last_auth_res else 'Failed'}",
                file=sys.stderr,
            )
            return 1

        proof = proof_registry.issue_from_result(
            user_id=login_res.user.id,
            expected_driver_identifier=driver_id,
            auth_result=last_auth_res,
        )
        print(f"Biometric + liveness verified for '{driver_id}'. Starting persistent session...")

        # Step 2: Start combined monitoring pipeline + background persistence on the SAME camera.
        object_worker, combined = _initialize_monitoring_pipeline(
            app_settings=settings,
            pipeline=pipeline,
            landmark_service=landmark_service,
            driver_id=driver_id,
            mute_alerts=mute_alerts,
        )
        if not combined.fatigue.is_calibrated:
            combined.fatigue.start_calibration(driver_id)
        if not combined.attention.is_calibrated:
            combined.attention.start_calibration(driver_id)
        handle = session_service.start_authenticated_session(
            user_id=login_res.user.id,
            driver_identifier=driver_id,
            biometric_proof_token=proof.proof_token,
            combined_service=combined,
        )
        session_started = True
        object_worker.start()

        sampler = FrameSampler(min_interval_sec=1.0 / settings.attention_target_fps)
        infer_timestamps: deque[float] = deque(maxlen=60)
        infer_latencies_ms: list[float] = []
        preview_rates: list[float] = []
        persist_latencies_ms: list[float] = []
        last_result = None
        wall_start = time.monotonic()
        next_tick = wall_start
        end_status = SessionStatus.COMPLETED
        end_reason = "SESSION_ENDED"

        while True:
            now = time.monotonic()
            if duration_sec > 0.0 and (now - wall_start) >= duration_sec:
                break
            packet = pipeline.wait_for_frame(last_frame_id=last_frame_id, timeout=0.5)
            metrics = pipeline.get_metrics()
            if metrics.status in (CameraStatus.DISCONNECTED, CameraStatus.ERROR):
                end_status = SessionStatus.INTERRUPTED
                end_reason = f"SESSION_INTERRUPTED: {metrics.last_error}"
                break
            if packet is not None:
                last_frame_id = packet.frame_id
                pipeline.record_preview_frame()
                if sampler.should_sample(packet):
                    last_result = combined.process_frame(packet.frame, timestamp=packet.timestamp)
                    infer_timestamps.append(time.monotonic())
                    infer_latencies_ms.append(last_result.inference_ms)
                    t_p0 = time.perf_counter()
                    session_service.record_monitoring_update(
                        last_result, monotonic_now=packet.timestamp
                    )
                    persist_latencies_ms.append((time.perf_counter() - t_p0) * 1000.0)

                now = time.monotonic()
                metrics = pipeline.get_metrics()
                infer_fps = _compute_rate(infer_timestamps, now)
                if metrics.preview_fps > 0.0:
                    preview_rates.append(metrics.preview_fps)
                if not headless:
                    disp = cv2.flip(packet.frame, 1) if mirrored else packet.frame.copy()
                    _draw_combined_overlay(
                        disp,
                        last_result,
                        preview_fps=metrics.preview_fps,
                        infer_fps=infer_fps,
                        mirrored=mirrored,
                        object_metrics=object_worker.get_metrics(),
                        show_regions=False,
                    )
                    cv2.imshow(WINDOW_NAME, disp)

            next_tick += frame_interval
            sleep_sec = next_tick - time.monotonic()
            if sleep_sec < -frame_interval:
                next_tick = time.monotonic()
                sleep_sec = 0.0
            if not headless:
                key = cv2.waitKey(max(1, int(sleep_sec * 1000))) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if combined.alerts is not None:
                    if key in (ord("a"), ord("A")):
                        combined.alerts.acknowledge_primary_alert()
                    if key in (ord("b"), ord("B")):
                        combined.alerts.report_break_taken()
                    if key in (ord("m"), ord("M")):
                        combined.alerts.set_muted(not combined.alerts.audio_service.muted)
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    end_status = SessionStatus.INTERRUPTED
                    end_reason = "SESSION_INTERRUPTED: Window closed"
                    break
            elif sleep_sec > 0.0:
                time.sleep(sleep_sec)

        term = session_service.end_session(status=end_status, termination_reason=end_reason)
        session_started = False

        avg_preview = round(sum(preview_rates) / len(preview_rates), 2) if preview_rates else 0.0
        avg_infer_ms = round(sum(infer_latencies_ms) / len(infer_latencies_ms), 2) if infer_latencies_ms else 0.0
        avg_persist_ms = round(sum(persist_latencies_ms) / len(persist_latencies_ms), 3) if persist_latencies_ms else 0.0
        pm = term.persistence_metrics
        detail = analytics.get_session_detail(user_id=login_res.user.id, session_id=handle.session_id)

        print("=== SafeDrive Cockpit 2.0 — Authenticated Session Report ===")
        print(
            f"Session: {term.session_id} | Status: {term.final_status.value} ({term.termination_reason}) | "
            f"Duration: {term.duration_seconds:.2f}s"
        )
        print(
            f"Avg Preview FPS: {avg_preview:.2f} | Avg Combined Infer: {avg_infer_ms:.2f} ms | "
            f"Avg Persistence Queue Overhead: {avg_persist_ms:.3f} ms"
        )
        print(
            f"DB Writes: batches={pm.write_batches}, snapshots={pm.snapshots_written}, "
            f"incidents={pm.incidents_written}, alerts={pm.alert_events_written}, "
            f"rest={pm.rest_records_written}, failed_batches={pm.failed_batches}"
        )
        if detail is not None:
            s = detail.session
            print(
                f"Persisted Summary: valid_risk_obs={s.valid_risk_observation_count}, "
                f"partial_obs={s.partial_risk_observation_count}, avg_risk={s.average_risk_score}, "
                f"max_risk={s.maximum_risk_score}, stored_incidents={len(detail.incidents)}, "
                f"stored_alert_events={len(detail.alert_events)}, stored_snapshots={len(detail.risk_snapshots)}"
            )
        return 0

    except (
        AccountServiceError,
        AuthenticationError,
        CalibrationError,
        AttentionCalibrationError,
        DriverProfileServiceError,
        SessionAuthorizationError,
        SessionConflictError,
        LandmarkError,
        ValueError,
    ) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1
    finally:
        if session_started and session_service.active_session is not None:
            session_service.end_session(
                status=SessionStatus.INTERRUPTED,
                termination_reason="SESSION_INTERRUPTED: Cleanup",
            )
        if object_worker is not None:
            object_worker.stop()
        if combined is not None:
            combined.close()
        pipeline.release()
        if landmark_service is not None:
            landmark_service.close()
        if not headless:
            cv2.destroyAllWindows()
        if login_res is not None:
            auth_service.logout(login_res.token)
        db.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="SafeDrive Cockpit 2.0 Authenticated Persistent Monitoring Demo"
    )
    parser.add_argument("--email", default=None, help="Application account email.")
    parser.add_argument("--driver-id", required=True, help="Account-owned driver identifier.")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional monitoring duration (sec).")
    parser.add_argument("--mute-alerts", action="store_true", help="Mute audio alerts.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored preview.")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window.")
    args = parser.parse_args()
    return run_authenticated_monitoring_demo(
        email=args.email,
        driver_id=args.driver_id,
        duration_sec=args.duration,
        mute_alerts=args.mute_alerts,
        mirrored=not args.no_mirror,
        headless=args.headless,
    )


if __name__ == "__main__":
    raise SystemExit(main())
