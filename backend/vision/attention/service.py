"""Explainable driver attention monitoring and assessment service."""

import time

import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.attention.calibration import (
    AttentionCalibrationStore,
    AttentionCalibrator,
    JsonAttentionCalibrationStore,
)
from backend.vision.attention.directional import DirectionalAttentionMonitor
from backend.vision.attention.nod_detector import HeadNodDetector
from backend.vision.attention.presence import DriverPresenceMonitor
from backend.vision.attention.types import (
    AttentionAssessment,
    AttentionCalibrationProfile,
    AttentionState,
    HeadDirection,
    PresenceStatus,
)
from backend.vision.landmarks import (
    FaceLandmarkService,
    HeadOrientation,
    LandmarkExtractionResult,
    LandmarkStatus,
)


class AttentionMonitoringService:
    """Combines directional gaze proxy, head nodding, and face presence into attention states."""

    def __init__(
        self,
        landmark_service: FaceLandmarkService,
        *,
        calibration_store: AttentionCalibrationStore | None = None,
        driver_id: str = "default",
        settings: Settings | None = None,
        startup_min_observation_sec: float = 2.0,
    ) -> None:
        app_settings = settings or default_settings
        self._landmarks = landmark_service
        self._settings = app_settings
        self._store = calibration_store or JsonAttentionCalibrationStore(
            app_settings.attention_calibration_dir
        )
        self.driver_id = driver_id
        self.startup_min_observation_sec = startup_min_observation_sec

        self._profile: AttentionCalibrationProfile | None = None
        self._calibrator: AttentionCalibrator | None = None
        self._directional: DirectionalAttentionMonitor | None = None
        self._nod_detector: HeadNodDetector | None = None
        self._presence = DriverPresenceMonitor(
            absence_sec=app_settings.attention_absence_sec,
            max_gap_sec=app_settings.attention_max_gap_sec,
        )
        self._state = AttentionState.INSUFFICIENT_DATA
        self._valid_observation_sec = 0.0
        self._last_valid_ts: float | None = None

        saved = self._store.load(self.driver_id)
        if saved is not None:
            self._apply_profile(saved)

    @property
    def calibration_profile(self) -> AttentionCalibrationProfile | None:
        return self._profile

    @property
    def is_calibrated(self) -> bool:
        return self._profile is not None

    @property
    def is_calibrating(self) -> bool:
        return self._calibrator is not None

    def _apply_profile(self, profile: AttentionCalibrationProfile) -> None:
        self._profile = profile
        self._calibrator = None
        self._directional = DirectionalAttentionMonitor(
            baseline_yaw=profile.baseline_yaw,
            baseline_pitch=profile.baseline_pitch,
            baseline_roll=profile.baseline_roll,
            yaw_threshold=self._settings.attention_yaw_threshold,
            yaw_recovery_threshold=self._settings.attention_yaw_recovery_threshold,
            pitch_up_threshold=self._settings.attention_pitch_up_threshold,
            pitch_down_threshold=self._settings.attention_pitch_down_threshold,
            pitch_recovery_threshold=self._settings.attention_pitch_recovery_threshold,
            roll_threshold_deg=self._settings.attention_roll_threshold_deg,
            roll_recovery_deg=self._settings.attention_roll_recovery_deg,
            looking_away_sec=self._settings.attention_looking_away_sec,
            max_gap_sec=self._settings.attention_max_gap_sec,
        )
        self._nod_detector = HeadNodDetector(
            baseline_pitch=profile.baseline_pitch,
            pitch_nod_threshold=self._settings.attention_nod_pitch_threshold,
            pitch_return_threshold=self._settings.attention_nod_return_threshold,
            min_nod_duration_sec=self._settings.attention_nod_min_duration_sec,
            max_nod_duration_sec=self._settings.attention_nod_max_duration_sec,
            window_sec=self._settings.attention_nod_window_sec,
            max_gap_sec=self._settings.attention_max_gap_sec,
        )
        self._presence.reset()
        self._valid_observation_sec = 0.0
        self._last_valid_ts = None
        self._state = AttentionState.INSUFFICIENT_DATA

    def reset_session(self, driver_id: str | None = None) -> bool:
        """Reset temporal histories and reload calibration for driver_id."""
        if driver_id is not None:
            self.driver_id = driver_id
        self._presence.reset()
        self._valid_observation_sec = 0.0
        self._last_valid_ts = None
        self._calibrator = None
        loaded = self._store.load(self.driver_id)
        if loaded is None:
            self._profile = None
            self._directional = None
            self._nod_detector = None
            self._state = AttentionState.INSUFFICIENT_DATA
            return False
        self._apply_profile(loaded)
        return True

    def start_calibration(self, driver_id: str | None = None) -> None:
        """Begin guided stationary neutral head-orientation calibration."""
        if driver_id is not None:
            self.driver_id = driver_id
        self._profile = None
        self._directional = None
        self._nod_detector = None
        self._presence.reset()
        self._valid_observation_sec = 0.0
        self._last_valid_ts = None
        self._calibrator = AttentionCalibrator(
            driver_id=self.driver_id,
            store=self._store,
            settings=self._settings,
        )
        self._state = AttentionState.CALIBRATING

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> AttentionAssessment:
        """Extract landmarks once and compute attention assessment for the current frame."""
        extraction = self._landmarks.extract(frame, timestamp=timestamp)
        return self.process_landmarks(extraction, timestamp=timestamp)

    def process_camera_unavailable(self, *, timestamp: float | None = None) -> AttentionAssessment:
        """Report camera outage without misclassifying it as physical driver absence."""
        now = time.monotonic() if timestamp is None else timestamp
        dummy = LandmarkExtractionResult(
            status=LandmarkStatus.NO_FACE,
            face_count=0,
            data=None,
            inference_ms=0.0,
            message="Camera unavailable.",
        )
        return self.process_landmarks(dummy, timestamp=now, camera_available=False)

    def _assess_calibration(
        self,
        extraction: LandmarkExtractionResult,
        now: float,
    ) -> AttentionAssessment:
        assert self._calibrator is not None
        progress = self._calibrator.process_landmarks(extraction)
        tracking_valid = extraction.status == LandmarkStatus.OK

        if progress.completed and progress.profile is not None:
            self._apply_profile(progress.profile)
            return AttentionAssessment(
                state=AttentionState.INSUFFICIENT_DATA,
                timestamp=now,
                driver_id=self.driver_id,
                calibrated=True,
                tracking_valid=tracking_valid,
                direction=HeadDirection.FORWARD if tracking_valid else HeadDirection.UNKNOWN,
                relative_orientation=HeadOrientation(0.0, 0.0, 0.0) if tracking_valid else None,
                directional_metrics=None,
                nod_metrics=None,
                presence_metrics=None,
                calibration_progress=progress,
                contributing_reasons=("Orientation calibrated; collecting monitoring baseline.",),
                inference_ms=extraction.inference_ms,
                message=progress.message,
            )

        return AttentionAssessment(
            state=AttentionState.CALIBRATING,
            timestamp=now,
            driver_id=self.driver_id,
            calibrated=False,
            tracking_valid=tracking_valid,
            direction=HeadDirection.UNKNOWN,
            relative_orientation=None,
            directional_metrics=None,
            nod_metrics=None,
            presence_metrics=None,
            calibration_progress=progress,
            contributing_reasons=(progress.message,),
            inference_ms=extraction.inference_ms,
            message=progress.message,
        )

    def process_landmarks(
        self,
        extraction: LandmarkExtractionResult,
        *,
        timestamp: float | None = None,
        camera_available: bool = True,
    ) -> AttentionAssessment:
        """Advance calibration or attention assessment using one extracted landmark result."""
        now = (
            extraction.data.timestamp
            if (timestamp is None and extraction.data is not None)
            else (time.monotonic() if timestamp is None else timestamp)
        )

        if self._calibrator is not None and camera_available:
            return self._assess_calibration(extraction, now)

        if self._profile is None or self._directional is None or self._nod_detector is None:
            presence = self._presence.update(
                landmark_status=extraction.status,
                face_count=extraction.face_count,
                timestamp=now,
                camera_available=camera_available,
            )
            self._state = (
                AttentionState.TRACKING_UNAVAILABLE
                if not camera_available
                else AttentionState.INSUFFICIENT_DATA
            )
            return AttentionAssessment(
                state=self._state,
                timestamp=now,
                driver_id=self.driver_id,
                calibrated=False,
                tracking_valid=(camera_available and extraction.status == LandmarkStatus.OK),
                direction=HeadDirection.UNKNOWN,
                relative_orientation=None,
                directional_metrics=None,
                nod_metrics=None,
                presence_metrics=presence,
                calibration_progress=None,
                contributing_reasons=("Attention orientation calibration is incomplete.",),
                inference_ms=extraction.inference_ms,
                message=f"Orientation calibration required for '{self.driver_id}'.",
            )

        presence = self._presence.update(
            landmark_status=extraction.status,
            face_count=extraction.face_count,
            timestamp=now,
            camera_available=camera_available,
        )

        if (
            not camera_available
            or extraction.status != LandmarkStatus.OK
            or extraction.data is None
        ):
            self._last_valid_ts = None
            dir_snap = self._directional.update(None, now)
            nod_snap = self._nod_detector.update(None, now)

            if presence.status == PresenceStatus.DRIVER_ABSENT:
                self._state = AttentionState.DRIVER_ABSENT
                reasons = (
                    f"No face detected continuously for {presence.current_absence_sec:.1f}s "
                    f"(>= {self._settings.attention_absence_sec:.1f}s).",
                )
                msg = reasons[0]
            else:
                self._state = AttentionState.TRACKING_UNAVAILABLE
                reason_text = (
                    "Camera unavailable."
                    if not camera_available
                    else extraction.message
                )
                reasons = (reason_text,)
                msg = f"Tracking unavailable: {reason_text}"

            return AttentionAssessment(
                state=self._state,
                timestamp=now,
                driver_id=self.driver_id,
                calibrated=True,
                tracking_valid=False,
                direction=dir_snap.direction,
                relative_orientation=None,
                directional_metrics=dir_snap,
                nod_metrics=nod_snap,
                presence_metrics=presence,
                calibration_progress=None,
                contributing_reasons=reasons,
                inference_ms=extraction.inference_ms,
                message=msg,
            )

        lm = extraction.data
        if self._last_valid_ts is not None:
            dt = now - self._last_valid_ts
            if 0.0 < dt <= self._settings.attention_max_gap_sec:
                self._valid_observation_sec += dt
        self._last_valid_ts = now

        dir_snap = self._directional.update(lm.head_orientation, now)
        nod_snap = self._nod_detector.update(lm.head_orientation.pitch, now)
        rel_pose = HeadOrientation(
            yaw=dir_snap.relative_yaw or 0.0,
            pitch=dir_snap.relative_pitch or 0.0,
            roll=dir_snap.relative_roll_deg or 0.0,
        )

        reasons: list[str] = []
        if dir_snap.sustained_looking_away:
            reasons.append(
                f"Sustained {dir_snap.direction.value} ({dir_snap.current_looking_away_sec:.1f}s >= "
                f"{self._settings.attention_looking_away_sec:.1f}s)"
            )
        elif dir_snap.looking_away_active:
            reasons.append(
                f"Looking {dir_snap.direction.value} ({dir_snap.current_looking_away_sec:.1f}s)"
            )

        if nod_snap.nods_in_window >= self._settings.attention_nod_repeat_count:
            reasons.append(
                f"Repeated head nodding ({nod_snap.nods_in_window} nods in window)"
            )

        if dir_snap.sustained_looking_away:
            self._state = AttentionState.SUSTAINED_LOOKING_AWAY
            msg = reasons[0]
        elif nod_snap.nods_in_window >= self._settings.attention_nod_repeat_count:
            self._state = AttentionState.REPEATED_HEAD_NODDING
            msg = reasons[0]
        elif dir_snap.looking_away_active:
            self._state = AttentionState.LOOKING_AWAY
            msg = reasons[0]
        elif self._valid_observation_sec < self.startup_min_observation_sec:
            self._state = AttentionState.INSUFFICIENT_DATA
            reasons.append(
                f"Collecting initial orientation observations ({self._valid_observation_sec:.1f}/"
                f"{self.startup_min_observation_sec:.0f}s)."
            )
            msg = reasons[-1]
        else:
            self._state = AttentionState.ATTENTIVE
            reasons.append("Head orientation aligned with calibrated forward baseline.")
            msg = reasons[0]

        return AttentionAssessment(
            state=self._state,
            timestamp=now,
            driver_id=self.driver_id,
            calibrated=True,
            tracking_valid=True,
            direction=dir_snap.direction,
            relative_orientation=rel_pose,
            directional_metrics=dir_snap,
            nod_metrics=nod_snap,
            presence_metrics=presence,
            calibration_progress=None,
            contributing_reasons=tuple(reasons),
            inference_ms=extraction.inference_ms,
            message=msg,
        )
