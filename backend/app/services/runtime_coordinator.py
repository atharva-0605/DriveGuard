"""Thread-safe shared camera/vision runtime coordinator and bounded WS broadcasters."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
import logging
import threading
import time
from typing import Any, Generic, TypeVar

import cv2

from backend.app.core.config import Settings
from backend.database import DatabaseManager, SessionStatus
from backend.security import BiometricProofRegistry
from backend.services import (
    DriverProfileManagementService,
    MonitoringSessionService,
    SessionAuthorizationError,
    SessionConflictError,
    SessionTerminationReport,
    SnakeGameActivityView,
    SnakeGameService,
)
from backend.vision.attention import (
    CombinedDriverMonitoringService,
    CombinedMonitoringResult,
    JsonAttentionCalibrationStore,
)
from backend.vision.authentication import (
    AuthenticationResult,
    AuthenticationState,
    DriverAuthenticationService,
    EnrollmentSession,
    FaceEnrollmentService,
    FaceRecognitionService,
    JsonBiometricProfileStore,
    SFaceEmbedder,
    YuNetFaceDetector,
)
from backend.vision.authentication.types import EnrollmentStepResult
from backend.vision.camera import CameraPipeline, CameraStatus, FrameSampler, get_camera_pipeline
from backend.vision.games import HeadPoseGameController
from backend.vision.landmarks import FaceLandmarkService
from backend.vision.object_detection import (
    ObjectDetectionModelError,
    ObjectDetectionWorker,
    YoloOnnxDetector,
)

logger = logging.getLogger("safedrive.runtime")
T = TypeVar("T")


class RuntimeMode(StrEnum):
    """Exclusive physical camera workflow states."""

    IDLE = "idle"
    BIOMETRIC_ENROLLMENT = "biometric_enrollment"
    BIOMETRIC_AUTH = "biometric_auth"
    CALIBRATING_FATIGUE = "calibrating_fatigue"
    CALIBRATING_ATTENTION = "calibrating_attention"
    MONITORING = "monitoring"
    REST_BREAK_GAME = "rest_break_game"


class LatestValueBroadcaster(Generic[T]):
    """Thread-safe drop-oldest bounded broadcaster bridging sync workers to async WS clients."""

    def __init__(self, *, max_queue_size: int = 4) -> None:
        self._max_queue_size = max(1, int(max_queue_size))
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[T]] = set()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._loop = loop

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[T]:
        queue: asyncio.Queue[T] = asyncio.Queue(maxsize=self._max_queue_size)
        with self._lock:
            self._loop = loop
            self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[T]) -> None:
        with self._lock:
            self._subscribers.discard(queue)

    def publish(self, item: T) -> None:
        with self._lock:
            loop = self._loop
            targets = list(self._subscribers)
        if loop is None or loop.is_closed() or not targets:
            return

        def _deliver() -> None:
            for q in targets:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(item)
                except asyncio.QueueFull:
                    pass

        try:
            loop.call_soon_threadsafe(_deliver)
        except RuntimeError:
            pass


def _compute_rate(timestamps: deque[float], now: float, window_sec: float = 2.0) -> float:
    if not timestamps or (now - timestamps[-1]) > 1.5:
        return 0.0
    recent = [ts for ts in timestamps if ts >= (now - window_sec)]
    if len(recent) < 2:
        return 0.0
    elapsed = recent[-1] - recent[0]
    return round((len(recent) - 1) / elapsed, 2) if elapsed > 0.0 else 0.0


def _build_monitoring_telemetry(
    *,
    result: CombinedMonitoringResult,
    session_id: str,
    started_monotonic: float,
    preview_fps: float,
    monitoring_hz: float,
    yolo_metrics: dict[str, float | int] | None,
) -> dict[str, Any]:
    fat = result.fatigue
    att = result.attention
    obj = result.object_detection
    act = result.phone_activity
    rk = result.risk
    alt = result.alerts

    return {
        "type": "telemetry",
        "mode": RuntimeMode.MONITORING.value,
        "session_id": session_id,
        "driver_id": result.driver_id,
        "timestamp_monotonic": round(result.timestamp, 3),
        "session_duration_sec": round(max(0.0, result.timestamp - started_monotonic), 2),
        "tracking_valid": result.tracking_valid,
        "fatigue": {
            "state": fat.state.value,
            "ear": fat.ear,
            "mar": fat.mar,
            "calibrated": fat.calibrated,
            "eye_state": fat.eye_metrics.state.value if fat.eye_metrics else None,
            "blink_count": fat.eye_metrics.blink_count if fat.eye_metrics else 0,
            "blinks_per_min": fat.eye_metrics.blinks_per_min if fat.eye_metrics else 0.0,
            "prolonged_closure_active": fat.eye_metrics.prolonged_closure_active if fat.eye_metrics else False,
            "current_closure_sec": fat.eye_metrics.current_closure_duration_sec if fat.eye_metrics else 0.0,
            "yawn_count": fat.yawn_metrics.yawn_count if fat.yawn_metrics else 0,
            "perclos": fat.perclos.value if fat.perclos else None,
            "perclos_coverage": fat.perclos.observation_coverage if fat.perclos else None,
            "message": fat.message,
        },
        "attention": {
            "state": att.state.value,
            "direction": att.direction.value,
            "calibrated": att.calibrated,
            "relative_pose": (
                {
                    "yaw": att.relative_orientation.yaw,
                    "pitch": att.relative_orientation.pitch,
                    "roll": att.relative_orientation.roll,
                }
                if att.relative_orientation is not None
                else None
            ),
            "looking_away_sec": att.directional_metrics.current_looking_away_sec if att.directional_metrics else 0.0,
            "nod_count": att.nod_metrics.nod_count if att.nod_metrics else 0,
            "absence_sec": att.presence_metrics.current_absence_sec if att.presence_metrics else 0.0,
            "message": att.message,
        },
        "object_detection": (
            {
                "status": obj.status.value,
                "phone_count": obj.phone_count,
                "detections": [
                    {"class_name": d.class_name, "confidence": d.confidence, "bbox": list(d.bbox)}
                    for d in obj.detections
                ],
                "inference_ms": obj.inference_ms,
            }
            if obj is not None
            else None
        ),
        "phone_activity": (
            {
                "state": act.state.value,
                "subtype": act.subtype.value,
                "observation_fresh": act.observation_fresh,
                "current_duration_sec": act.current_activity_duration_sec,
                "event_count": act.activity_event_count,
                "evidence": list(act.supporting_evidence),
            }
            if act is not None
            else None
        ),
        "risk": (
            {
                "risk_score": rk.risk_score,
                "is_partial_score": rk.is_partial_score,
                "risk_level": rk.risk_level.value if rk.risk_level else None,
                "availability": rk.availability.value,
                "trend": rk.risk_trend.value,
                "current_level_duration_sec": rk.current_level_duration_sec,
                "dominant_factors": list(rk.dominant_risk_factors),
                "applied_overrides": list(rk.applied_severity_overrides),
                "integrity_conditions": list(rk.monitoring_integrity_conditions),
                "components": {
                    "fatigue": rk.fatigue_risk.raw_score,
                    "attention": rk.attention_risk.raw_score,
                    "phone_activity": rk.phone_activity_risk.raw_score,
                },
                "message": rk.message,
            }
            if rk is not None
            else None
        ),
        "alerts": (
            {
                "primary_alert": alt.primary_alert.to_dict() if alt.primary_alert else None,
                "active_alerts": [a.to_dict() for a in alt.active_alerts],
                "active_incidents": [i.to_dict() for i in alt.active_incidents],
                "rest_recommendation": {
                    "state": alt.rest_recommendation.state.value,
                    "active": alt.rest_recommendation.active,
                    "message": alt.rest_recommendation.message,
                    "reasons": list(alt.rest_recommendation.reasons),
                    "continuous_unsafe_sec": alt.rest_recommendation.continuous_unsafe_sec,
                    "intervention_active": alt.rest_recommendation.intervention_active,
                    "intervention_episode_id": alt.rest_recommendation.intervention_episode_id,
                    "intervention_triggers": list(alt.rest_recommendation.intervention_triggers),
                },
                "audio_muted": alt.audio_muted,
                "buzzer_active": alt.buzzer_active,
                "buzzer_pattern": alt.buzzer_pattern,
                "buzzer_category": alt.buzzer_category,
                "total_unique_alerts": alt.total_unique_alerts,
                "total_escalations": alt.total_escalations,
                "total_audio_played": alt.total_audio_played,
            }
            if alt is not None
            else None
        ),
        "performance": {
            "preview_fps": preview_fps,
            "monitoring_hz": monitoring_hz,
            "combined_inference_ms": result.inference_ms,
            "yolo_hz": float(yolo_metrics.get("inference_fps", 0.0)) if yolo_metrics else 0.0,
            "yolo_ms": float(yolo_metrics.get("avg_inference_ms", 0.0)) if yolo_metrics else 0.0,
        },
    }


@dataclass(frozen=True, slots=True)
class RuntimeSnapshot:
    """Thread-safe snapshot of current runtime state for REST endpoints."""

    mode: RuntimeMode
    owner_user_id: int | None
    driver_identifier: str | None
    session_id: str | None
    camera_status: str
    preview_fps: float
    monitoring_hz: float
    yolo_hz: float
    audio_muted: bool
    started_at: Any
    duration_seconds: float
    latest_telemetry: dict[str, Any] | None


class RuntimeCoordinator:
    """Owns the single shared CameraPipeline and coordinates live AI workflows safely."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        proof_registry: BiometricProofRegistry | None = None,
        pipeline: CameraPipeline | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.proof_registry = proof_registry or BiometricProofRegistry(
            proof_ttl_sec=settings.biometric_proof_ttl_sec
        )
        self.driver_service = DriverProfileManagementService(db, settings=settings)
        self.session_service = MonitoringSessionService(
            db, proof_registry=self.proof_registry, settings=settings
        )
        self.snake_service = SnakeGameService(db)
        self.preview_broadcaster: LatestValueBroadcaster[bytes] = LatestValueBroadcaster(
            max_queue_size=max(2, min(settings.ws_queue_maxsize, 4))
        )
        self.telemetry_broadcaster: LatestValueBroadcaster[dict[str, Any]] = (
            LatestValueBroadcaster(max_queue_size=settings.ws_queue_maxsize)
        )

        self._pipeline = pipeline or get_camera_pipeline(settings)
        self._model_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._state_lock = threading.RLock()

        # Shared lazily loaded models (one instance each per application lifetime).
        self._detector: YuNetFaceDetector | None = None
        self._embedder: SFaceEmbedder | None = None
        self._landmarks: FaceLandmarkService | None = None
        self._yolo_detector: YoloOnnxDetector | None = None
        self._yolo_checked = False

        # Active workflow state.
        self._mode = RuntimeMode.IDLE
        self._owner_user_id: int | None = None
        self._driver_id: str | None = None
        self._enrollment_session: EnrollmentSession | None = None
        self._last_enroll_step: EnrollmentStepResult | None = None
        self._auth_service: DriverAuthenticationService | None = None
        self._last_auth_result: AuthenticationResult | None = None
        self._issued_proofs: dict[tuple[int, str], str] = {}
        self._combined: CombinedDriverMonitoringService | None = None
        self._object_worker: ObjectDetectionWorker | None = None
        self._calibration_progress: dict[str, Any] | None = None
        self._last_telemetry: dict[str, Any] | None = None
        self._snake_controller: HeadPoseGameController | None = None
        self._active_game_id: str | None = None
        self._active_game_started_mono: float | None = None
        self._last_snake_pose: dict[str, Any] | None = None
        self._last_game_frame_ts: float | None = None

        self._infer_timestamps: deque[float] = deque(maxlen=60)
        self._last_monitoring_frame_ts: float | None = None
        self._stop_event = threading.Event()
        self._preview_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None

    def bind_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.preview_broadcaster.bind_loop(loop)
        self.telemetry_broadcaster.bind_loop(loop)

    def _ensure_face_models(self) -> tuple[YuNetFaceDetector, SFaceEmbedder, FaceLandmarkService]:
        with self._model_lock:
            if self._detector is None:
                self._detector = YuNetFaceDetector(settings=self.settings)
            if self._embedder is None:
                self._embedder = SFaceEmbedder(settings=self.settings)
            if self._landmarks is None:
                self._landmarks = FaceLandmarkService(settings=self.settings)
            return self._detector, self._embedder, self._landmarks

    def _ensure_landmark_service(self) -> FaceLandmarkService:
        with self._model_lock:
            if self._landmarks is None:
                self._landmarks = FaceLandmarkService(settings=self.settings)
            return self._landmarks

    def _ensure_yolo_detector(self) -> YoloOnnxDetector | None:
        with self._model_lock:
            if not self._yolo_checked:
                self._yolo_checked = True
                try:
                    self._yolo_detector = YoloOnnxDetector(settings=self.settings)
                except ObjectDetectionModelError as exc:
                    logger.warning("YOLO object detector unavailable: %s", exc)
                    self._yolo_detector = None
            return self._yolo_detector

    def _require_idle_and_owned(self, *, user_id: int, driver_identifier: str):
        driver_view = self.driver_service.get_owned_profile(
            user_id=user_id, driver_identifier=driver_identifier
        )
        if self._mode != RuntimeMode.IDLE:
            raise SessionConflictError(
                f"Camera runtime is currently busy in mode '{self._mode.value}' for '{self._driver_id}'."
            )
        return driver_view

    def _start_worker_threads(self) -> None:
        old_prev = self._preview_thread
        if old_prev is not None and old_prev.is_alive() and old_prev is not threading.current_thread():
            self._stop_event.set()
            old_prev.join(timeout=1.5)
        self._stop_event.clear()
        self._infer_timestamps.clear()
        self._last_monitoring_frame_ts = None
        self._preview_thread = threading.Thread(
            target=self._preview_loop,
            name="SafeDriveApiPreviewWorker",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="SafeDriveApiInferenceWorker",
            daemon=True,
        )
        self._preview_thread.start()
        self._inference_thread.start()

    def _stop_worker_threads_and_camera(self) -> None:
        with self._state_lock:
            self._stop_event.set()
            prev_t = self._preview_thread
            inf_t = self._inference_thread
            obj_w = self._object_worker
            comb = self._combined
            self._preview_thread = None
            self._inference_thread = None
            self._object_worker = None
            self._combined = None

        # Immediately silence active safety alert buzzer before awaiting thread joins.
        if comb is not None:
            comb.close()

        if prev_t is not None and prev_t.is_alive() and prev_t is not threading.current_thread():
            prev_t.join(timeout=2.0)
        if inf_t is not None and inf_t.is_alive() and inf_t is not threading.current_thread():
            inf_t.join(timeout=2.0)

        if obj_w is not None:
            obj_w.stop()
        self._pipeline.release()

    def start_enrollment(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        consent_confirmed: bool,
        overwrite: bool = False,
        target_samples: int | None = None,
    ) -> str:
        """Start real-camera YuNet+SFace biometric enrollment for an owned profile."""
        if not consent_confirmed:
            raise ValueError("Explicit biometric consent is required before enrollment.")

        with self._state_lock:
            driver_view = self._require_idle_and_owned(
                user_id=user_id, driver_identifier=driver_identifier
            )
            detector, embedder, _lm = self._ensure_face_models()
            store = JsonBiometricProfileStore(self.settings.biometric_dir, settings=self.settings)
            enroll_svc = FaceEnrollmentService(detector, embedder, store, settings=self.settings)
            session = enroll_svc.create_session(
                driver_id=driver_view.driver_identifier,
                display_name=driver_view.display_name,
                consent_confirmed=True,
                target_samples=target_samples,
                overwrite=overwrite,
            )
            try:
                self._pipeline.start()
            except Exception:
                self._pipeline.release()
                raise

            self._mode = RuntimeMode.BIOMETRIC_ENROLLMENT
            self._owner_user_id = user_id
            self._driver_id = driver_view.driver_identifier
            self._enrollment_session = session
            self._last_enroll_step = None
            self._last_telemetry = None
            self._start_worker_threads()
            return "Biometric enrollment started. Look at the camera with natural head variations."

    def start_biometric_authentication(
        self,
        *,
        user_id: int,
        driver_identifier: str,
    ) -> str:
        """Start real-camera face recognition + randomized liveness verification."""
        with self._state_lock:
            driver_view = self._require_idle_and_owned(
                user_id=user_id, driver_identifier=driver_identifier
            )
            if not driver_view.local_biometric_present:
                raise SessionAuthorizationError(
                    f"Driver '{driver_identifier}' does not have enrolled biometrics."
                )

            detector, embedder, landmarks = self._ensure_face_models()
            store = JsonBiometricProfileStore(self.settings.biometric_dir, settings=self.settings)
            recog = FaceRecognitionService(detector, embedder, store, settings=self.settings)
            if not recog.has_profiles:
                raise SessionAuthorizationError("No valid biometric profiles loaded.")

            driver_auth = DriverAuthenticationService(recog, landmarks, settings=self.settings)
            driver_auth.start_new_session()

            try:
                self._pipeline.start()
            except Exception:
                self._pipeline.release()
                raise

            self._mode = RuntimeMode.BIOMETRIC_AUTH
            self._owner_user_id = user_id
            self._driver_id = driver_view.driver_identifier
            self._auth_service = driver_auth
            self._last_auth_result = None
            self._issued_proofs.pop((user_id, driver_view.driver_identifier), None)
            self._last_telemetry = None
            self._start_worker_threads()
            return "Biometric and liveness authentication started."

    def start_calibration(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        kind: str,
    ) -> str:
        """Start real-camera guided fatigue or attention calibration."""
        if kind not in ("fatigue", "attention"):
            raise ValueError("Calibration kind must be 'fatigue' or 'attention'.")

        with self._state_lock:
            self._require_idle_and_owned(user_id=user_id, driver_identifier=driver_identifier)
            landmarks = self._ensure_landmark_service()
            combined = CombinedDriverMonitoringService(
                landmarks,
                driver_id=driver_identifier,
                settings=self.settings,
                enable_activity_monitoring=False,
                enable_risk_engine=False,
                enable_safety_alerts=False,
            )
            if kind == "fatigue":
                combined.fatigue.start_calibration(driver_identifier)
                target_mode = RuntimeMode.CALIBRATING_FATIGUE
            else:
                combined.attention.start_calibration(driver_identifier)
                target_mode = RuntimeMode.CALIBRATING_ATTENTION

            try:
                self._pipeline.start()
            except Exception:
                combined.close()
                self._pipeline.release()
                raise

            self._mode = target_mode
            self._owner_user_id = user_id
            self._driver_id = driver_identifier
            self._combined = combined
            self._calibration_progress = {
                "kind": kind,
                "completed": False,
                "failed": False,
                "sample_count": 0,
                "target_samples": 0,
                "valid_duration_sec": 0.0,
                "target_duration_sec": 0.0,
                "message": f"Starting {kind} calibration...",
            }
            self._start_worker_threads()
            return f"Started {kind} calibration for '{driver_identifier}'."

    def start_monitoring(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        mute_alerts: bool = False,
    ) -> dict[str, Any]:
        """Consume backend-issued biometric proof and start persistent live monitoring."""
        with self._state_lock:
            self._require_idle_and_owned(user_id=user_id, driver_identifier=driver_identifier)
            proof_token = self._issued_proofs.pop((user_id, driver_identifier), None)
            if not proof_token:
                raise SessionAuthorizationError(
                    "Fresh biometric and liveness authentication is required before starting monitoring."
                )

            landmarks = self._ensure_landmark_service()
            yolo_detector = self._ensure_yolo_detector()
            object_worker = ObjectDetectionWorker(
                self._pipeline, yolo_detector, settings=self.settings
            )
            combined = CombinedDriverMonitoringService(
                landmarks,
                driver_id=driver_identifier,
                settings=self.settings,
                object_detection_worker=object_worker,
                enable_activity_monitoring=True,
                enable_risk_engine=True,
                enable_safety_alerts=True,
                mute_alerts=mute_alerts,
            )

            try:
                handle = self.session_service.start_authenticated_session(
                    user_id=user_id,
                    driver_identifier=driver_identifier,
                    biometric_proof_token=proof_token,
                    combined_service=combined,
                )
            except Exception:
                combined.close()
                raise

            try:
                self._pipeline.start()
                object_worker.start()
            except Exception as exc:
                object_worker.stop()
                combined.close()
                self._pipeline.release()
                self.session_service.end_session(
                    status=SessionStatus.FAILED,
                    termination_reason=f"CAMERA_START_FAILED: {exc}"[:250],
                )
                raise

            self._mode = RuntimeMode.MONITORING
            self._owner_user_id = user_id
            self._driver_id = driver_identifier
            self._combined = combined
            self._object_worker = object_worker
            self._last_telemetry = None
            self._start_worker_threads()
            return {
                "session_id": handle.session_id,
                "driver_identifier": handle.driver_identifier,
                "started_at": handle.started_at_utc,
                "auth_status": handle.driver_authentication_status,
            }

    def stop_monitoring(
        self,
        *,
        user_id: int,
        status: SessionStatus = SessionStatus.COMPLETED,
        termination_reason: str = "SESSION_ENDED",
    ) -> SessionTerminationReport:
        """Stop active monitoring cleanly, flush persistence, and release shared resources."""
        with self._lifecycle_lock:
            with self._state_lock:
                if self._mode != RuntimeMode.MONITORING or self.session_service.active_session is None:
                    raise SessionConflictError("No active monitoring session is running.")
                if self._owner_user_id != user_id:
                    raise SessionAuthorizationError("Only the active session owner may stop monitoring.")
                self._stop_event.set()

            self._stop_worker_threads_and_camera()
            report = self.session_service.end_session(
                status=status, termination_reason=termination_reason
            )
            with self._state_lock:
                self._mode = RuntimeMode.IDLE
                self._owner_user_id = None
                self._driver_id = None
                self._last_telemetry = None
                self._infer_timestamps.clear()
                self._last_monitoring_frame_ts = None
            self.telemetry_broadcaster.publish(
                {
                    "type": "session_ended",
                    "session_id": report.session_id,
                    "driver_id": report.driver_identifier,
                    "final_status": report.final_status.value,
                }
            )
            return report

    def cancel_workflow(self, *, user_id: int) -> str:
        """Cancel any non-monitoring active workflow (enrollment, auth, or calibration)."""
        with self._lifecycle_lock:
            with self._state_lock:
                if self._mode == RuntimeMode.IDLE:
                    return "Runtime is already idle."
                if self._owner_user_id is not None and self._owner_user_id != user_id:
                    raise SessionAuthorizationError("Cannot cancel another account's active workflow.")
                if self._mode == RuntimeMode.MONITORING:
                    self.stop_monitoring(user_id=user_id, termination_reason="SESSION_ENDED")
                    return "Active monitoring session stopped."
                prev_mode = self._mode.value
                self._stop_event.set()

            self._stop_worker_threads_and_camera()
            with self._state_lock:
                game_id = self._active_game_id
                game_owner = self._owner_user_id
                game_started = self._active_game_started_mono
                self._enrollment_session = None
                self._auth_service = None
                self._calibration_progress = None
                self._snake_controller = None
                self._active_game_id = None
                self._active_game_started_mono = None
                self._last_snake_pose = None
                self._last_game_frame_ts = None
                self._mode = RuntimeMode.IDLE
                self._owner_user_id = None
                self._driver_id = None
                self._last_telemetry = None
                self._infer_timestamps.clear()
                self._last_monitoring_frame_ts = None
            if prev_mode == RuntimeMode.REST_BREAK_GAME.value and game_id and game_owner is not None:
                try:
                    dur = (
                        round(max(0.0, time.monotonic() - game_started), 2)
                        if game_started is not None
                        else None
                    )
                    self.snake_service.finish_activity(
                        user_id=game_owner,
                        activity_id=game_id,
                        score=0,
                        completion_status="abandoned",
                        duration_seconds=dur,
                    )
                except Exception:
                    pass
            return f"Cancelled {prev_mode}."

    def start_snake_game(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        parked_confirmed: bool,
        related_session_id: str | None = None,
    ) -> SnakeGameActivityView:
        """Start parked rest-break Snake game reusing shared camera & MediaPipe landmarks."""
        with self._lifecycle_lock:
            with self._state_lock:
                self._require_idle_and_owned(
                    user_id=user_id, driver_identifier=driver_identifier
                )
            if not parked_confirmed:
                raise ValueError(
                    "Explicit confirmation that the vehicle is safely parked is required."
                )

            landmarks = self._ensure_landmark_service()
            cal_profile = None
            try:
                cal_profile = JsonAttentionCalibrationStore(
                    self.settings.attention_calibration_dir
                ).load(driver_identifier)
            except Exception:
                cal_profile = None

            controller = HeadPoseGameController(calibration_profile=cal_profile)
            activity = self.snake_service.start_activity(
                user_id=user_id,
                driver_identifier=driver_identifier,
                parked_confirmed=parked_confirmed,
                related_session_id=related_session_id,
                abandon_stale_active=True,
            )

            try:
                self._pipeline.start()
            except Exception:
                self._pipeline.release()
                try:
                    self.snake_service.finish_activity(
                        user_id=user_id,
                        activity_id=activity.id,
                        score=0,
                        completion_status="abandoned",
                        duration_seconds=0.0,
                    )
                except Exception:
                    pass
                raise

            with self._state_lock:
                self._mode = RuntimeMode.REST_BREAK_GAME
                self._owner_user_id = user_id
                self._driver_id = driver_identifier
                self._snake_controller = controller
                self._active_game_id = activity.id
                self._active_game_started_mono = time.monotonic()
                self._last_snake_pose = None
                self._last_game_frame_ts = None
                self._last_telemetry = None
                self._start_worker_threads()
            return activity

    def finish_snake_game(
        self,
        *,
        user_id: int,
        activity_id: str,
        score: int,
        completion_status: str,
    ) -> SnakeGameActivityView:
        """Stop Snake camera runtime (if active for activity_id) and persist final score."""
        with self._lifecycle_lock:
            dur: float | None = None
            should_stop_cam = False
            with self._state_lock:
                if (
                    self._mode == RuntimeMode.REST_BREAK_GAME
                    and self._active_game_id == activity_id
                ):
                    if self._owner_user_id != user_id:
                        raise SessionAuthorizationError(
                            "Not authorized to finish this rest-break activity."
                        )
                    should_stop_cam = True
                    if self._active_game_started_mono is not None:
                        dur = round(
                            max(0.0, time.monotonic() - self._active_game_started_mono), 2
                        )
                    self._stop_event.set()

            if should_stop_cam:
                self._stop_worker_threads_and_camera()
                with self._state_lock:
                    self._snake_controller = None
                    self._active_game_id = None
                    self._active_game_started_mono = None
                    self._last_snake_pose = None
                    self._last_game_frame_ts = None
                    self._mode = RuntimeMode.IDLE
                    self._owner_user_id = None
                    self._driver_id = None
                    self._infer_timestamps.clear()

            view = self.snake_service.finish_activity(
                user_id=user_id,
                activity_id=activity_id,
                score=score,
                completion_status=completion_status,
                duration_seconds=dur,
            )
            if should_stop_cam:
                self.telemetry_broadcaster.publish(
                    {
                        "type": "snake_game_ended",
                        "activity_id": view.id,
                        "completion_status": view.completion_status,
                        "score": view.score,
                    }
                )
            return view

    def launch_snake_from_monitoring(
        self,
        *,
        user_id: int,
        parked_confirmed: bool,
    ) -> dict[str, Any]:
        """Atomically stop monitoring, persist session, release camera, and launch Snake."""
        if not parked_confirmed:
            raise ValueError(
                "Explicit confirmation that the vehicle is safely parked is required before launching the Snake challenge."
            )
        with self._lifecycle_lock:
            with self._state_lock:
                if self._mode != RuntimeMode.MONITORING or self.session_service.active_session is None:
                    raise SessionConflictError("No active monitoring session is running.")
                if self._owner_user_id != user_id:
                    raise SessionAuthorizationError("Only the active session owner may trigger rest-break handover.")
                driver_identifier = self._driver_id
                if not driver_identifier:
                    raise SessionConflictError("Active monitoring session has no associated driver.")

            report = self.stop_monitoring(
                user_id=user_id,
                status=SessionStatus.COMPLETED,
                termination_reason="REST_BREAK_INTERVENTION",
            )
            activity = self.start_snake_game(
                user_id=user_id,
                driver_identifier=driver_identifier,
                parked_confirmed=True,
                related_session_id=report.session_id,
            )
            return {
                "monitoring_stop": report,
                "snake_activity": activity,
            }

    def get_snake_status(self, *, user_id: int) -> dict[str, Any]:
        with self._state_lock:
            active = (
                self._mode == RuntimeMode.REST_BREAK_GAME
                and self._owner_user_id == user_id
            )
            return {
                "runtime_mode": self._mode.value,
                "active": active,
                "activity_id": self._active_game_id if active else None,
                "driver_identifier": self._driver_id if active else None,
                "latest_pose": self._last_snake_pose if active else None,
            }

    def acknowledge_alert(self, *, user_id: int) -> dict[str, Any]:
        with self._state_lock:
            if self._mode != RuntimeMode.MONITORING or self._combined is None or self._combined.alerts is None:
                raise SessionConflictError("No active monitoring session.")
            if self._owner_user_id != user_id:
                raise SessionAuthorizationError("Not authorized for active monitoring session.")
            ack = self._combined.alerts.acknowledge_primary_alert()
            return ack.to_dict() if ack is not None else {"acknowledged": False}

    def report_break_taken(self, *, user_id: int) -> dict[str, Any]:
        with self._state_lock:
            if self._mode != RuntimeMode.MONITORING or self._combined is None or self._combined.alerts is None:
                raise SessionConflictError("No active monitoring session.")
            if self._owner_user_id != user_id:
                raise SessionAuthorizationError("Not authorized for active monitoring session.")
            before = self._combined.alerts.rest_recommendation_snapshot()
            snap = self._combined.alerts.report_break_taken()
            accepted = before.active
            if self._last_telemetry is not None and isinstance(self._last_telemetry.get("alerts"), dict):
                updated_tel = dict(self._last_telemetry)
                updated_alerts = dict(updated_tel["alerts"])
                updated_alerts["rest_recommendation"] = {
                    "state": snap.state.value,
                    "active": snap.active,
                    "message": snap.message,
                    "reasons": list(snap.reasons),
                    "continuous_unsafe_sec": snap.continuous_unsafe_sec,
                    "intervention_active": snap.intervention_active,
                    "intervention_episode_id": snap.intervention_episode_id,
                    "intervention_triggers": list(snap.intervention_triggers),
                }
                updated_tel["alerts"] = updated_alerts
                self._last_telemetry = updated_tel
                self.telemetry_broadcaster.publish(updated_tel)
            return {"accepted": accepted, "state": snap.state.value, "message": snap.message}

    def dismiss_rest_intervention(self, *, user_id: int) -> dict[str, Any]:
        with self._state_lock:
            if self._mode != RuntimeMode.MONITORING or self._combined is None or self._combined.alerts is None:
                raise SessionConflictError("No active monitoring session.")
            if self._owner_user_id != user_id:
                raise SessionAuthorizationError("Not authorized for active monitoring session.")
            before = self._combined.alerts.rest_recommendation_snapshot()
            snap = self._combined.alerts.dismiss_rest_intervention()
            if self._last_telemetry is not None and isinstance(self._last_telemetry.get("alerts"), dict):
                updated_tel = dict(self._last_telemetry)
                updated_alerts = dict(updated_tel["alerts"])
                updated_alerts["rest_recommendation"] = {
                    "state": snap.state.value,
                    "active": snap.active,
                    "message": snap.message,
                    "reasons": list(snap.reasons),
                    "continuous_unsafe_sec": snap.continuous_unsafe_sec,
                    "intervention_active": snap.intervention_active,
                    "intervention_episode_id": snap.intervention_episode_id,
                    "intervention_triggers": list(snap.intervention_triggers),
                }
                updated_tel["alerts"] = updated_alerts
                self._last_telemetry = updated_tel
                self.telemetry_broadcaster.publish(updated_tel)
            return {
                "dismissed": before.intervention_active,
                "intervention_active": snap.intervention_active,
                "state": snap.state.value,
                "message": snap.message,
            }

    def set_audio_muted(self, *, user_id: int, muted: bool) -> bool:
        with self._state_lock:
            if self._mode != RuntimeMode.MONITORING or self._combined is None or self._combined.alerts is None:
                raise SessionConflictError("No active monitoring session.")
            if self._owner_user_id != user_id:
                raise SessionAuthorizationError("Not authorized for active monitoring session.")
            self._combined.alerts.set_muted(muted)
            return muted

    def get_enrollment_status(self, *, user_id: int, driver_identifier: str) -> dict[str, Any]:
        self.driver_service.get_owned_profile(user_id=user_id, driver_identifier=driver_identifier)
        with self._state_lock:
            step = self._last_enroll_step
            active = self._mode == RuntimeMode.BIOMETRIC_ENROLLMENT and self._driver_id == driver_identifier
            return {
                "runtime_mode": self._mode.value,
                "driver_identifier": self._driver_id,
                "active": active,
                "completed": bool(step.completed) if step else False,
                "captured_samples": step.captured_samples if step else 0,
                "target_samples": step.target_samples if step else self.settings.face_enrollment_samples,
                "quality_passed": step.quality.passed if (step and step.quality) else None,
                "message": step.message if step else ("Enrollment active..." if active else "Idle"),
            }

    def get_biometric_auth_status(self, *, user_id: int, driver_identifier: str) -> dict[str, Any]:
        self.driver_service.get_owned_profile(user_id=user_id, driver_identifier=driver_identifier)
        with self._state_lock:
            res = self._last_auth_result
            proof_ready = (user_id, driver_identifier) in self._issued_proofs
            liv = res.liveness if res is not None else None
            return {
                "runtime_mode": self._mode.value,
                "driver_identifier": driver_identifier,
                "state": res.state.value if res is not None else "idle",
                "authenticated": bool(res.authenticated) if res is not None else False,
                "similarity": res.similarity if res is not None else None,
                "challenge": liv.current_challenge.prompt_text if (liv and liv.current_challenge) else None,
                "challenge_index": liv.challenge_index if liv else None,
                "total_challenges": liv.total_challenges if liv else None,
                "remaining_sec": liv.remaining_sec if liv else None,
                "proof_ready": proof_ready,
                "message": res.message if res is not None else "No active biometric authentication.",
            }

    def get_calibration_status(self, *, user_id: int, driver_identifier: str) -> dict[str, Any]:
        view = self.driver_service.get_owned_profile(
            user_id=user_id, driver_identifier=driver_identifier
        )
        with self._state_lock:
            prog = self._calibration_progress if self._driver_id == driver_identifier else None
            return {
                "driver_identifier": driver_identifier,
                "fatigue_calibrated": view.local_fatigue_calibrated,
                "attention_calibrated": view.local_attention_calibrated,
                "active_calibration": prog["kind"] if prog else None,
                "sample_count": prog["sample_count"] if prog else 0,
                "target_samples": prog["target_samples"] if prog else 0,
                "valid_duration_sec": prog["valid_duration_sec"] if prog else 0.0,
                "target_duration_sec": prog["target_duration_sec"] if prog else 0.0,
                "completed": prog["completed"] if prog else False,
                "failed": prog["failed"] if prog else False,
                "message": prog["message"] if prog else "Idle",
            }

    def get_runtime_snapshot(self, *, user_id: int | None = None) -> RuntimeSnapshot:
        with self._state_lock:
            cam_metrics = self._pipeline.get_metrics()
            handle = self.session_service.active_session
            yolo_m = self._object_worker.get_metrics() if self._object_worker else None
            audio_muted = (
                bool(self._combined.alerts.audio_service.muted)
                if (self._combined is not None and self._combined.alerts is not None)
                else False
            )
            dur = (
                round(max(0.0, time.monotonic() - handle.started_at_monotonic), 2)
                if handle is not None
                else 0.0
            )
            telemetry = (
                self._last_telemetry
                if (user_id is None or self._owner_user_id == user_id)
                else None
            )
            return RuntimeSnapshot(
                mode=self._mode,
                owner_user_id=self._owner_user_id,
                driver_identifier=self._driver_id,
                session_id=handle.session_id if handle else None,
                camera_status=cam_metrics.status.value,
                preview_fps=cam_metrics.preview_fps,
                monitoring_hz=_compute_rate(self._infer_timestamps, time.monotonic()),
                yolo_hz=float(yolo_m.get("inference_fps", 0.0)) if yolo_m else 0.0,
                audio_muted=audio_muted,
                started_at=handle.started_at_utc if handle else None,
                duration_seconds=dur,
                latest_telemetry=telemetry,
            )

    def can_view_stream(self, *, user_id: int) -> bool:
        with self._state_lock:
            return self._owner_user_id is None or self._owner_user_id == user_id

    def shutdown(self) -> None:
        """Stop any running session/camera cleanly during application shutdown."""
        with self._lifecycle_lock:
            with self._state_lock:
                should_end = (
                    self._mode == RuntimeMode.MONITORING
                    and self.session_service.active_session is not None
                )
                game_id = (
                    self._active_game_id
                    if self._mode == RuntimeMode.REST_BREAK_GAME
                    else None
                )
                game_owner = self._owner_user_id
                game_started = self._active_game_started_mono
                self._stop_event.set()

            if should_end:
                try:
                    self._stop_worker_threads_and_camera()
                    self.session_service.end_session(
                        status=SessionStatus.INTERRUPTED,
                        termination_reason="APPLICATION_SHUTDOWN",
                    )
                except Exception as exc:
                    logger.warning("Error closing active monitoring session during shutdown: %s", exc)
            else:
                self._stop_worker_threads_and_camera()

            if game_id and game_owner is not None:
                try:
                    dur = (
                        round(max(0.0, time.monotonic() - game_started), 2)
                        if game_started is not None
                        else None
                    )
                    self.snake_service.finish_activity(
                        user_id=game_owner,
                        activity_id=game_id,
                        score=0,
                        completion_status="abandoned",
                        duration_seconds=dur,
                    )
                except Exception:
                    pass

            with self._state_lock:
                self._snake_controller = None
                self._active_game_id = None
                self._active_game_started_mono = None
                self._last_snake_pose = None
                self._last_game_frame_ts = None
                self._mode = RuntimeMode.IDLE
                self._owner_user_id = None
                self._driver_id = None
                self._last_telemetry = None
                self._infer_timestamps.clear()
                self._last_monitoring_frame_ts = None

        with self._model_lock:
            if self._landmarks is not None:
                self._landmarks.close()
                self._landmarks = None

    def _preview_loop(self) -> None:
        last_frame_id: int | None = None
        frame_interval = 1.0 / max(1.0, float(self.settings.ws_preview_fps))
        next_tick = time.monotonic()
        jpeg_quality = int(self.settings.ws_preview_jpeg_quality)

        while not self._stop_event.is_set():
            packet = self._pipeline.wait_for_frame(last_frame_id=last_frame_id, timeout=0.25)
            if packet is not None:
                last_frame_id = packet.frame_id
                self._pipeline.record_preview_frame()
                if self.preview_broadcaster.subscriber_count > 0:
                    ok, encoded = cv2.imencode(
                        ".jpg",
                        packet.frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                    )
                    if ok:
                        self.preview_broadcaster.publish(encoded.tobytes())

            next_tick += frame_interval
            sleep_sec = next_tick - time.monotonic()
            if sleep_sec < -frame_interval:
                next_tick = time.monotonic()
                sleep_sec = 0.0
            if sleep_sec > 0.0:
                self._stop_event.wait(timeout=sleep_sec)

    def _inference_loop(self) -> None:
        last_frame_id: int | None = None
        while not self._stop_event.is_set():
            with self._state_lock:
                mode = self._mode
            if mode == RuntimeMode.IDLE:
                break

            packet = self._pipeline.wait_for_frame(last_frame_id=last_frame_id, timeout=0.25)
            cam_metrics = self._pipeline.get_metrics()
            if cam_metrics.status in (CameraStatus.DISCONNECTED, CameraStatus.ERROR):
                self._handle_camera_disconnect(cam_metrics.last_error or "Camera disconnected.")
                break
            if packet is None:
                continue
            last_frame_id = packet.frame_id

            if mode == RuntimeMode.BIOMETRIC_ENROLLMENT:
                self._step_enrollment(packet)
            elif mode == RuntimeMode.BIOMETRIC_AUTH:
                self._step_biometric_auth(packet)
            elif mode in (RuntimeMode.CALIBRATING_FATIGUE, RuntimeMode.CALIBRATING_ATTENTION):
                self._step_calibration(packet, mode)
            elif mode == RuntimeMode.MONITORING:
                self._step_monitoring(packet)
            elif mode == RuntimeMode.REST_BREAK_GAME:
                self._step_rest_break_game(packet)

    def _handle_camera_disconnect(self, reason: str) -> None:
        with self._state_lock:
            if self._mode == RuntimeMode.MONITORING and self.session_service.active_session is not None:
                self._stop_event.set()
                if self._object_worker is not None:
                    self._object_worker.stop()
                    self._object_worker = None
                if self._combined is not None:
                    self._combined.close()
                    self._combined = None
                self._pipeline.release()
                self.session_service.end_session(
                    status=SessionStatus.INTERRUPTED,
                    termination_reason=f"CAMERA_DISCONNECTED: {reason}"[:250],
                )
            else:
                if self._mode == RuntimeMode.REST_BREAK_GAME and self._active_game_id and self._owner_user_id is not None:
                    try:
                        self.snake_service.finish_activity(
                            user_id=self._owner_user_id,
                            activity_id=self._active_game_id,
                            score=0,
                            completion_status="abandoned",
                        )
                    except Exception:
                        pass
                self._pipeline.release()
            self._snake_controller = None
            self._active_game_id = None
            self._active_game_started_mono = None
            self._last_snake_pose = None
            self._last_game_frame_ts = None
            self._mode = RuntimeMode.IDLE
            self._owner_user_id = None
            self._driver_id = None
            self._last_telemetry = None
            self._infer_timestamps.clear()
            self._last_monitoring_frame_ts = None
            self.telemetry_broadcaster.publish(
                {"type": "camera_error", "message": reason}
            )

    def _step_enrollment(self, packet) -> None:
        session = self._enrollment_session
        if session is None:
            return
        step = session.process_frame(packet.frame, timestamp=packet.timestamp)
        with self._state_lock:
            self._last_enroll_step = step
            driver_id = self._driver_id
            user_id = self._owner_user_id
        if step.completed:
            if user_id is not None and driver_id is not None:
                try:
                    self.driver_service.record_biometric_consent(
                        user_id=user_id, driver_identifier=driver_id
                    )
                except Exception:
                    pass

        self.telemetry_broadcaster.publish(
            {
                "type": "enrollment",
                "driver_id": driver_id,
                "completed": step.completed,
                "captured_samples": step.captured_samples,
                "target_samples": step.target_samples,
                "message": step.message,
            }
        )
        if step.completed:
            with self._state_lock:
                self._stop_event.set()
                self._enrollment_session = None
                self._mode = RuntimeMode.IDLE
                self._owner_user_id = None
                self._driver_id = None
                self._pipeline.release()

    def _step_biometric_auth(self, packet) -> None:
        auth = self._auth_service
        if auth is None:
            return
        min_interval = (
            1.0 / self.settings.landmark_target_fps
            if auth.state == AuthenticationState.LIVENESS_IN_PROGRESS
            else 1.0 / self.settings.face_recognition_target_fps
        )
        # Lightweight inline rate gate based on packet timestamps.
        if self._infer_timestamps and (packet.timestamp - self._infer_timestamps[-1]) < (
            min_interval * 0.9
        ):
            return
        res = auth.process_frame(packet.frame, timestamp=packet.timestamp)
        self._infer_timestamps.append(packet.timestamp)

        with self._state_lock:
            target_driver = self._driver_id
            owner_id = self._owner_user_id
            # Fail closed if biometric authentication matched a different driver than requested.
            if res.state == AuthenticationState.AUTHENTICATED and res.driver_id != target_driver:
                res = AuthenticationResult(
                    state=AuthenticationState.AUTHENTICATION_FAILED,
                    authenticated=False,
                    session_id=res.session_id,
                    driver_id=None,
                    display_name=None,
                    similarity=res.similarity,
                    bbox=res.bbox,
                    liveness=res.liveness,
                    inference_ms=res.inference_ms,
                    message=f"Matched unexpected driver '{res.driver_id}' instead of '{target_driver}'.",
                )
            elif (
                res.state == AuthenticationState.AUTHENTICATED
                and res.authenticated
                and owner_id is not None
                and target_driver is not None
            ):
                proof = self.proof_registry.issue_from_result(
                    user_id=owner_id,
                    expected_driver_identifier=target_driver,
                    auth_result=res,
                )
                self._issued_proofs[(owner_id, target_driver)] = proof.proof_token

            self._last_auth_result = res

        liv = res.liveness
        self.telemetry_broadcaster.publish(
            {
                "type": "biometric_auth",
                "driver_id": target_driver,
                "state": res.state.value,
                "authenticated": res.authenticated,
                "similarity": res.similarity,
                "challenge": liv.current_challenge.prompt_text if (liv and liv.current_challenge) else None,
                "remaining_sec": liv.remaining_sec if liv else None,
                "message": res.message,
            }
        )

        if res.state in (
            AuthenticationState.AUTHENTICATED,
            AuthenticationState.AUTHENTICATION_FAILED,
            AuthenticationState.TIMEOUT,
        ):
            with self._state_lock:
                self._stop_event.set()
                self._auth_service = None
                self._mode = RuntimeMode.IDLE
                self._owner_user_id = None
                self._driver_id = None
                self._pipeline.release()

    def _step_calibration(self, packet, mode: RuntimeMode) -> None:
        combined = self._combined
        if combined is None:
            return
        min_interval = 1.0 / self.settings.attention_target_fps
        if self._infer_timestamps and (packet.timestamp - self._infer_timestamps[-1]) < min_interval:
            return
        self._infer_timestamps.append(packet.timestamp)
        result = combined.process_frame(packet.frame, timestamp=packet.timestamp)

        prog = (
            result.fatigue.calibration_progress
            if mode == RuntimeMode.CALIBRATING_FATIGUE
            else result.attention.calibration_progress
        )
        completed = bool(prog.completed) if prog else False
        failed = bool(prog.failed) if prog else False
        kind = "fatigue" if mode == RuntimeMode.CALIBRATING_FATIGUE else "attention"

        payload = {
            "type": "calibration",
            "kind": kind,
            "driver_id": result.driver_id,
            "completed": completed,
            "failed": failed,
            "sample_count": prog.sample_count if prog else 0,
            "target_samples": prog.target_samples if prog else 0,
            "valid_duration_sec": prog.valid_duration_sec if prog else 0.0,
            "target_duration_sec": prog.target_duration_sec if prog else 0.0,
            "message": prog.message if prog else "Calibrating...",
        }
        with self._state_lock:
            self._calibration_progress = payload
            user_id = self._owner_user_id

        self.telemetry_broadcaster.publish(payload)
        if completed or failed:
            if user_id is not None:
                try:
                    self.driver_service.list_profiles(user_id=user_id)
                except Exception:
                    pass
            with self._state_lock:
                self._stop_event.set()
                if self._combined is not None:
                    self._combined.close()
                    self._combined = None
                self._mode = RuntimeMode.IDLE
                self._owner_user_id = None
                self._driver_id = None
                self._pipeline.release()

    def _step_monitoring(self, packet) -> None:
        combined = self._combined
        handle = self.session_service.active_session
        if combined is None or handle is None:
            return

        min_interval = 1.0 / min(
            self.settings.attention_target_fps, self.settings.ws_telemetry_hz
        )
        if (
            self._last_monitoring_frame_ts is not None
            and (packet.timestamp - self._last_monitoring_frame_ts) < (min_interval * 0.9)
        ):
            return
        self._last_monitoring_frame_ts = packet.timestamp

        result = combined.process_frame(packet.frame, timestamp=packet.timestamp)
        self._infer_timestamps.append(time.monotonic())
        self.session_service.record_monitoring_update(result, monotonic_now=packet.timestamp)

        cam_metrics = self._pipeline.get_metrics()
        yolo_m = self._object_worker.get_metrics() if self._object_worker else None
        payload = _build_monitoring_telemetry(
            result=result,
            session_id=handle.session_id,
            started_monotonic=handle.started_at_monotonic,
            preview_fps=cam_metrics.preview_fps,
            monitoring_hz=_compute_rate(self._infer_timestamps, time.monotonic()),
            yolo_metrics=yolo_m,
        )
        with self._state_lock:
            if self._stop_event.is_set() or self._mode != RuntimeMode.MONITORING:
                return
            self._last_telemetry = payload
        self.telemetry_broadcaster.publish(payload)

    def _step_rest_break_game(self, packet) -> None:
        with self._state_lock:
            controller = self._snake_controller
            activity_id = self._active_game_id
            driver_id = self._driver_id
            landmarks = self._landmarks
        if controller is None or activity_id is None or landmarks is None:
            return

        min_interval = 1.0 / max(1.0, float(self.settings.landmark_target_fps))
        if (
            self._last_game_frame_ts is not None
            and (packet.timestamp - self._last_game_frame_ts) < (min_interval * 0.9)
        ):
            return
        self._last_game_frame_ts = packet.timestamp

        extraction = landmarks.extract(packet.frame, timestamp=packet.timestamp)
        step = controller.process_landmarks(extraction, timestamp=packet.timestamp)
        payload = {
            "type": "snake_pose",
            "activity_id": activity_id,
            "driver_id": driver_id,
            "tracking_valid": step.tracking_valid,
            "tracking_status": step.tracking_status,
            "calibrated": step.calibrated,
            "neutral_initialized": step.neutral_initialized,
            "direction": step.direction.value,
            "relative_yaw": step.relative_yaw,
            "relative_pitch": step.relative_pitch,
            "timestamp_monotonic": round(step.timestamp, 3),
            "message": step.message,
        }
        with self._state_lock:
            if self._stop_event.is_set() or self._mode != RuntimeMode.REST_BREAK_GAME:
                return
            self._last_snake_pose = payload
        self.telemetry_broadcaster.publish(payload)
