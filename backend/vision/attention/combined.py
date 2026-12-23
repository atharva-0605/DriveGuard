"""Combined fatigue + attention monitoring pipeline sharing one landmark extraction."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.activity.service import PhoneActivityMonitoringService
from backend.vision.attention.calibration import AttentionCalibrationStore
from backend.vision.attention.service import AttentionMonitoringService
from backend.vision.attention.types import CombinedMonitoringResult
from backend.vision.fatigue.calibration import CalibrationStore
from backend.vision.fatigue.service import FatigueMonitoringService
from backend.vision.landmarks import (
    FaceLandmarkService,
    LandmarkExtractionResult,
    LandmarkStatus,
)
from backend.vision.object_detection.types import ObjectDetectionResult
from backend.vision.object_detection.worker import ObjectDetectionWorker

if TYPE_CHECKING:
    from backend.safety.alerts.service import IntelligentSafetyAlertService
    from backend.safety.alerts.types import AlertEngineAssessment
    from backend.safety.risk.engine import MultiSignalRiskEngine


class CombinedDriverMonitoringService:
    """Runs one MediaPipe landmark pass per sampled frame for both fatigue and attention."""

    def __init__(
        self,
        landmark_service: FaceLandmarkService,
        *,
        driver_id: str = "default",
        settings: Settings | None = None,
        fatigue_calibration_store: CalibrationStore | None = None,
        attention_calibration_store: AttentionCalibrationStore | None = None,
        fatigue_service: FatigueMonitoringService | None = None,
        attention_service: AttentionMonitoringService | None = None,
        object_detection_worker: ObjectDetectionWorker | None = None,
        activity_service: PhoneActivityMonitoringService | None = None,
        enable_activity_monitoring: bool = False,
        risk_engine: MultiSignalRiskEngine | None = None,
        enable_risk_engine: bool = False,
        alert_service: IntelligentSafetyAlertService | None = None,
        enable_safety_alerts: bool = False,
        mute_alerts: bool = False,
    ) -> None:
        app_settings = settings or default_settings
        self._landmarks = landmark_service
        self.driver_id = driver_id
        self.fatigue = fatigue_service or FatigueMonitoringService(
            landmark_service,
            calibration_store=fatigue_calibration_store,
            driver_id=driver_id,
            settings=app_settings,
        )
        self.attention = attention_service or AttentionMonitoringService(
            landmark_service,
            calibration_store=attention_calibration_store,
            driver_id=driver_id,
            settings=app_settings,
        )
        self._object_worker = object_detection_worker
        self.activity: PhoneActivityMonitoringService | None = (
            activity_service
            if activity_service is not None
            else (PhoneActivityMonitoringService(settings=app_settings) if enable_activity_monitoring else None)
        )
        self.risk: MultiSignalRiskEngine | None = risk_engine
        if self.risk is None and (
            enable_risk_engine or enable_safety_alerts or alert_service is not None
        ):
            from backend.safety.risk.engine import MultiSignalRiskEngine

            self.risk = MultiSignalRiskEngine(settings=app_settings, driver_id=driver_id)

        self.alerts: IntelligentSafetyAlertService | None = alert_service
        if self.alerts is None and enable_safety_alerts:
            from backend.safety.alerts.service import IntelligentSafetyAlertService

            self.alerts = IntelligentSafetyAlertService(
                settings=app_settings,
                mute_alerts=mute_alerts,
            )

    def reset_session(
        self,
        driver_id: str | None = None,
        *,
        session_id: str | None = None,
        recalibrate_fatigue: bool = False,
        recalibrate_attention: bool = False,
    ) -> None:
        """Reset monitoring histories centrally when driver or monitoring session changes."""
        target_id = self.driver_id if driver_id is None else driver_id
        self.driver_id = target_id

        if recalibrate_fatigue:
            self.fatigue.start_calibration(target_id)
        else:
            self.fatigue.load_calibration(target_id)

        if recalibrate_attention:
            self.attention.start_calibration(target_id)
        else:
            self.attention.reset_session(target_id)

        if self.activity is not None:
            self.activity.reset_session()
        if self.risk is not None:
            self.risk.reset_session(target_id, session_id=session_id)
        if self.alerts is not None:
            self.alerts.reset_session()

    def close(self) -> None:
        """Release optional auxiliary resources such as the alert audio worker."""
        if self.alerts is not None:
            self.alerts.close()

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> CombinedMonitoringResult:
        """Run single landmark extraction and evaluate both fatigue and attention."""
        obs_ts = time.monotonic() if timestamp is None else timestamp
        extraction = self._landmarks.extract(frame, timestamp=obs_ts)
        return self.process_landmarks(extraction, timestamp=obs_ts)

    def process_landmarks(
        self,
        extraction: LandmarkExtractionResult,
        *,
        timestamp: float | None = None,
        camera_available: bool = True,
        object_detection: ObjectDetectionResult | None = None,
    ) -> CombinedMonitoringResult:
        """Pass the shared landmark result and timestamp to both monitoring services."""
        obs_ts = (
            extraction.data.timestamp
            if (timestamp is None and extraction.data is not None)
            else (time.monotonic() if timestamp is None else timestamp)
        )
        t0 = time.monotonic()
        fatigue_res = self.fatigue.process_landmarks(extraction, timestamp=obs_ts)
        attention_res = self.attention.process_landmarks(
            extraction,
            timestamp=obs_ts,
            camera_available=camera_available,
        )
        obj_res = object_detection
        if obj_res is None and self._object_worker is not None:
            obj_res = self._object_worker.get_latest_result(now=obs_ts)

        activity_res = (
            self.activity.update(
                landmarks=extraction,
                object_detection=obj_res,
                attention=attention_res,
                timestamp=obs_ts,
            )
            if self.activity is not None
            else None
        )
        risk_res = (
            self.risk.assess(
                fatigue=fatigue_res,
                attention=attention_res,
                phone_activity=activity_res,
                object_detection=obj_res,
                driver_id=self.driver_id,
                timestamp=obs_ts,
            )
            if self.risk is not None
            else None
        )
        alert_res: AlertEngineAssessment | None = None
        if self.alerts is not None and risk_res is not None:
            try:
                alert_res = self.alerts.evaluate(risk_res)
            except Exception:
                alert_res = None

        total_ms = round(extraction.inference_ms + (time.monotonic() - t0) * 1000.0, 2)
        return CombinedMonitoringResult(
            timestamp=obs_ts,
            driver_id=self.driver_id,
            tracking_valid=(
                camera_available and extraction.status == LandmarkStatus.OK
            ),
            fatigue=fatigue_res,
            attention=attention_res,
            inference_ms=total_ms,
            object_detection=obj_res,
            phone_activity=activity_res,
            risk=risk_res,
            alerts=alert_res,
        )
