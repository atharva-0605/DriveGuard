"""Explainable real-time fatigue monitoring and assessment service."""

import time

import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.fatigue.calibration import (
    CalibrationStore,
    DriverCalibrator,
    JsonCalibrationStore,
)
from backend.vision.fatigue.eye_monitor import EyeClosureMonitor
from backend.vision.fatigue.perclos import PerclosCalculator
from backend.vision.fatigue.types import (
    CalibrationProgress,
    DriverCalibrationProfile,
    EyeState,
    FatigueAssessment,
    FatigueState,
)
from backend.vision.fatigue.yawn_monitor import YawnMonitor
from backend.vision.landmarks import (
    FaceLandmarkService,
    LandmarkExtractionResult,
    LandmarkStatus,
)


class FatigueMonitoringService:
    """Combines personalized calibration, eye closure, yawning, and PERCLOS into fatigue states."""

    def __init__(
        self,
        landmark_service: FaceLandmarkService,
        *,
        calibration_store: CalibrationStore | None = None,
        driver_id: str = "default",
        settings: Settings | None = None,
        startup_min_observation_sec: float = 4.0,
        recovery_hold_sec: float = 2.5,
    ) -> None:
        app_settings = settings or default_settings
        self._landmarks = landmark_service
        self._settings = app_settings
        self._store = calibration_store or JsonCalibrationStore(app_settings.calibration_dir)
        self.driver_id = driver_id
        self.startup_min_observation_sec = startup_min_observation_sec
        self.recovery_hold_sec = recovery_hold_sec

        self._profile: DriverCalibrationProfile | None = None
        self._calibrator: DriverCalibrator | None = None
        self._eye_monitor: EyeClosureMonitor | None = None
        self._yawn_monitor: YawnMonitor | None = None
        self._perclos: PerclosCalculator | None = None

        self._state = FatigueState.INSUFFICIENT_DATA
        self._normal_recovery_since: float | None = None

        saved = self._store.load(self.driver_id)
        if saved is not None:
            self._apply_profile(saved)

    @property
    def calibration_profile(self) -> DriverCalibrationProfile | None:
        return self._profile

    @property
    def is_calibrated(self) -> bool:
        return self._profile is not None

    @property
    def is_calibrating(self) -> bool:
        return self._calibrator is not None

    def _apply_profile(self, profile: DriverCalibrationProfile) -> None:
        self._profile = profile
        self._calibrator = None
        self._eye_monitor = EyeClosureMonitor(
            ear_close_threshold=profile.ear_close_threshold,
            ear_open_threshold=profile.ear_open_threshold,
            min_blink_duration_sec=self._settings.fatigue_min_blink_duration_sec,
            max_blink_duration_sec=self._settings.fatigue_max_blink_duration_sec,
            prolonged_closure_sec=self._settings.fatigue_prolonged_closure_sec,
            blink_window_sec=self._settings.fatigue_perclos_window_sec,
            max_gap_sec=self._settings.fatigue_max_gap_sec,
        )
        self._yawn_monitor = YawnMonitor(
            mar_yawn_threshold=profile.mar_yawn_threshold,
            mar_yawn_release_threshold=profile.mar_yawn_release_threshold,
            min_yawn_duration_sec=self._settings.fatigue_yawn_min_duration_sec,
            max_gap_sec=self._settings.fatigue_max_gap_sec,
        )
        self._perclos = PerclosCalculator(
            window_sec=self._settings.fatigue_perclos_window_sec,
            min_coverage=self._settings.fatigue_perclos_min_coverage,
            max_gap_sec=self._settings.fatigue_max_gap_sec,
            max_blink_duration_sec=self._settings.fatigue_max_blink_duration_sec,
        )
        self._state = FatigueState.INSUFFICIENT_DATA
        self._normal_recovery_since = None

    def load_calibration(self, driver_id: str | None = None) -> bool:
        """Load saved calibration for driver_id; returns True if found."""
        if driver_id is not None:
            self.driver_id = driver_id
        loaded = self._store.load(self.driver_id)
        if loaded is None:
            self._profile = None
            self._eye_monitor = None
            self._yawn_monitor = None
            self._perclos = None
            self._state = FatigueState.INSUFFICIENT_DATA
            return False
        self._apply_profile(loaded)
        return True

    def start_calibration(self, driver_id: str | None = None) -> None:
        """Start guided stationary calibration (or explicit recalibration) for driver_id."""
        if driver_id is not None:
            self.driver_id = driver_id
        self._profile = None
        self._eye_monitor = None
        self._yawn_monitor = None
        self._perclos = None
        self._normal_recovery_since = None
        self._calibrator = DriverCalibrator(
            driver_id=self.driver_id,
            store=self._store,
            settings=self._settings,
        )
        self._state = FatigueState.CALIBRATING

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> FatigueAssessment:
        """Extract landmarks once and compute fatigue assessment for the current frame."""
        extraction = self._landmarks.extract(frame, timestamp=timestamp)
        return self.process_landmarks(extraction, timestamp=timestamp)

    def _assess_calibration(
        self,
        extraction: LandmarkExtractionResult,
        now: float,
    ) -> FatigueAssessment:
        assert self._calibrator is not None
        progress: CalibrationProgress = self._calibrator.process_landmarks(extraction)
        ear = extraction.data.mean_ear if extraction.data is not None else None
        mar = extraction.data.mar if extraction.data is not None else None
        tracking_valid = extraction.status == LandmarkStatus.OK

        if progress.completed and progress.profile is not None:
            self._apply_profile(progress.profile)
            return FatigueAssessment(
                state=FatigueState.INSUFFICIENT_DATA,
                timestamp=now,
                driver_id=self.driver_id,
                calibrated=True,
                tracking_valid=tracking_valid,
                ear=ear,
                mar=mar,
                eye_metrics=None,
                yawn_metrics=None,
                perclos=None,
                calibration_progress=progress,
                contributing_reasons=("Calibration completed; collecting monitoring baseline.",),
                inference_ms=extraction.inference_ms,
                message=progress.message,
            )

        return FatigueAssessment(
            state=FatigueState.CALIBRATING,
            timestamp=now,
            driver_id=self.driver_id,
            calibrated=False,
            tracking_valid=tracking_valid,
            ear=ear,
            mar=mar,
            eye_metrics=None,
            yawn_metrics=None,
            perclos=None,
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
    ) -> FatigueAssessment:
        """Advance calibration or fatigue monitoring using an extracted landmark result."""
        now = (
            extraction.data.timestamp
            if (timestamp is None and extraction.data is not None)
            else (time.monotonic() if timestamp is None else timestamp)
        )

        if self._calibrator is not None:
            return self._assess_calibration(extraction, now)

        if self._profile is None or self._eye_monitor is None or self._yawn_monitor is None or self._perclos is None:
            self._state = FatigueState.INSUFFICIENT_DATA
            return FatigueAssessment(
                state=FatigueState.INSUFFICIENT_DATA,
                timestamp=now,
                driver_id=self.driver_id,
                calibrated=False,
                tracking_valid=(extraction.status == LandmarkStatus.OK),
                ear=extraction.data.mean_ear if extraction.data is not None else None,
                mar=extraction.data.mar if extraction.data is not None else None,
                eye_metrics=None,
                yawn_metrics=None,
                perclos=None,
                calibration_progress=None,
                contributing_reasons=("Driver calibration is incomplete.",),
                inference_ms=extraction.inference_ms,
                message=f"Calibration required for driver '{self.driver_id}'.",
            )

        if extraction.status != LandmarkStatus.OK or extraction.data is None:
            eye_snap = self._eye_monitor.update(None, now)
            yawn_snap = self._yawn_monitor.update(None, now)
            perclos_snap = self._perclos.update(is_valid=False, eyes_closed=False, timestamp=now)
            self._normal_recovery_since = None
            self._state = FatigueState.TRACKING_UNAVAILABLE
            return FatigueAssessment(
                state=FatigueState.TRACKING_UNAVAILABLE,
                timestamp=now,
                driver_id=self.driver_id,
                calibrated=True,
                tracking_valid=False,
                ear=None,
                mar=None,
                eye_metrics=eye_snap,
                yawn_metrics=yawn_snap,
                perclos=perclos_snap,
                calibration_progress=None,
                contributing_reasons=(extraction.message,),
                inference_ms=extraction.inference_ms,
                message=f"Tracking unavailable: {extraction.message}",
            )

        lm = extraction.data
        eye_snap = self._eye_monitor.update(lm.mean_ear, now)
        yawn_snap = self._yawn_monitor.update(lm.mar, now)
        eyes_closed = eye_snap.state in (EyeState.CLOSED, EyeState.PROLONGED_CLOSURE)
        perclos_snap = self._perclos.update(is_valid=True, eyes_closed=eyes_closed, timestamp=now)

        high_reasons: list[str] = []
        elevated_reasons: list[str] = []

        if eye_snap.prolonged_closure_active:
            high_reasons.append(
                f"Prolonged eye closure ({eye_snap.current_closure_duration_sec:.1f}s >= "
                f"{self._settings.fatigue_prolonged_closure_sec:.1f}s)"
            )

        effective_perclos = (
            min(perclos_snap.value, perclos_snap.recent_value)
            if perclos_snap.recent_value is not None
            else perclos_snap.value
        )

        if perclos_snap.sufficient_data:
            if effective_perclos >= self._settings.fatigue_perclos_high_threshold:
                high_reasons.append(
                    f"High rolling PERCLOS ({effective_perclos * 100:.1f}% >= "
                    f"{self._settings.fatigue_perclos_high_threshold * 100:.0f}%)"
                )
            elif effective_perclos >= self._settings.fatigue_perclos_elevated_threshold:
                elevated_reasons.append(
                    f"Elevated rolling PERCLOS ({effective_perclos * 100:.1f}% >= "
                    f"{self._settings.fatigue_perclos_elevated_threshold * 100:.0f}%)"
                )

        yawn_active_or_recent = yawn_snap.is_yawning or yawn_snap.valid_quiet_since_yawn_sec < 15.0
        if yawn_active_or_recent and yawn_snap.yawns_in_window >= self._settings.fatigue_yawn_high_count and (
            effective_perclos >= self._settings.fatigue_perclos_elevated_threshold
            or eye_snap.recent_prolonged_closure_count >= 1
        ):
            high_reasons.append(
                f"Repeated yawning ({yawn_snap.yawns_in_window}) with elevated eye closure"
            )
        elif yawn_active_or_recent and yawn_snap.yawns_in_window >= self._settings.fatigue_yawn_elevated_count:
            elevated_reasons.append(f"Repeated yawning ({yawn_snap.yawns_in_window} in window)")

        prior_prolonged_hold_sec = 2.5 if eye_snap.recent_prolonged_closure_count <= 1 else 6.0
        if (
            eye_snap.recent_prolonged_closure_count >= 1
            and not eye_snap.prolonged_closure_active
            and eye_snap.valid_open_since_prolonged_sec < prior_prolonged_hold_sec
        ):
            elevated_reasons.append(
                f"Prior prolonged eye closure event ({eye_snap.recent_prolonged_closure_count})"
            )

        if (
            perclos_snap.valid_observation_sec >= 20.0
            and eye_snap.blinks_per_min >= 30.0
        ):
            elevated_reasons.append(f"Elevated blink rate ({eye_snap.blinks_per_min:.1f}/min)")

        if high_reasons:
            self._state = FatigueState.HIGH_FATIGUE
            self._normal_recovery_since = None
            reasons = tuple(high_reasons + elevated_reasons)
            msg = f"High fatigue indicators: {'; '.join(reasons)}"
        elif elevated_reasons:
            if self._state == FatigueState.HIGH_FATIGUE:
                if self._normal_recovery_since is None:
                    self._normal_recovery_since = now
                if (now - self._normal_recovery_since) >= self.recovery_hold_sec:
                    self._state = FatigueState.ELEVATED_FATIGUE
                    self._normal_recovery_since = None
            else:
                self._state = FatigueState.ELEVATED_FATIGUE
                self._normal_recovery_since = None
            reasons = tuple(elevated_reasons)
            msg = f"Elevated fatigue indicators: {'; '.join(reasons)}"
        elif perclos_snap.valid_observation_sec < self.startup_min_observation_sec:
            self._state = FatigueState.INSUFFICIENT_DATA
            self._normal_recovery_since = None
            reasons = (
                f"Collecting initial observations ({perclos_snap.valid_observation_sec:.1f}/"
                f"{self.startup_min_observation_sec:.0f}s).",
            )
            msg = reasons[0]
        else:
            if self._state in (FatigueState.HIGH_FATIGUE, FatigueState.ELEVATED_FATIGUE):
                if eye_snap.state == EyeState.OPEN:
                    if self._normal_recovery_since is None:
                        self._normal_recovery_since = now
                    if (now - self._normal_recovery_since) >= self.recovery_hold_sec:
                        self._state = FatigueState.NORMAL
                        self._normal_recovery_since = None
                else:
                    self._normal_recovery_since = None
            else:
                self._state = FatigueState.NORMAL
                self._normal_recovery_since = None

            if self._state == FatigueState.NORMAL:
                reasons = ("All fatigue indicators within calibrated baseline.",)
                msg = "Normal alertness indicators."
            else:
                reasons = ("Recovering toward normal alertness (hysteresis hold)...",)
                msg = reasons[0]

        return FatigueAssessment(
            state=self._state,
            timestamp=now,
            driver_id=self.driver_id,
            calibrated=True,
            tracking_valid=True,
            ear=lm.mean_ear,
            mar=lm.mar,
            eye_metrics=eye_snap,
            yawn_metrics=yawn_snap,
            perclos=perclos_snap,
            calibration_progress=None,
            contributing_reasons=reasons,
            inference_ms=extraction.inference_ms,
            message=msg,
        )
