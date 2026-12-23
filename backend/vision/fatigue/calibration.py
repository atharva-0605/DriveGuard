"""Personalized stationary driver calibration and local JSON persistence."""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.authentication.storage import validate_driver_id
from backend.vision.fatigue.types import (
    CalibrationError,
    CalibrationProgress,
    DriverCalibrationProfile,
)
from backend.vision.landmarks import LandmarkExtractionResult, LandmarkStatus

_SCHEMA_VERSION = 1


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


class CalibrationStore(ABC):
    """Abstract storage interface for driver fatigue calibration profiles."""

    @abstractmethod
    def exists(self, driver_id: str) -> bool:
        """Return True if calibration exists for driver_id."""

    @abstractmethod
    def load(self, driver_id: str) -> DriverCalibrationProfile | None:
        """Load calibration profile for driver_id, or None if not calibrated."""

    @abstractmethod
    def save(self, profile: DriverCalibrationProfile) -> DriverCalibrationProfile:
        """Persist a driver calibration profile."""

    @abstractmethod
    def delete(self, driver_id: str) -> bool:
        """Delete a stored calibration profile if present."""


class JsonCalibrationStore(CalibrationStore):
    """JSON-backed local store under data/calibration/ separate from biometrics."""

    def __init__(self, calibration_dir: Path) -> None:
        self.calibration_dir = calibration_dir.resolve()
        self.calibration_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, driver_id: str) -> Path:
        safe_id = validate_driver_id(driver_id)
        return self.calibration_dir / f"{safe_id}.json"

    def exists(self, driver_id: str) -> bool:
        return self._path(driver_id).is_file()

    def load(self, driver_id: str) -> DriverCalibrationProfile | None:
        path = self._path(driver_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CalibrationError(f"Corrupted calibration JSON in {path.name}: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("schema_version") != _SCHEMA_VERSION:
            raise CalibrationError(f"Invalid calibration schema in {path.name}.")

        try:
            profile = DriverCalibrationProfile(
                driver_id=validate_driver_id(str(payload["driver_id"])),
                baseline_ear=float(payload["baseline_ear"]),
                baseline_mar=float(payload["baseline_mar"]),
                ear_std=float(payload["ear_std"]),
                mar_std=float(payload["mar_std"]),
                ear_close_threshold=float(payload["ear_close_threshold"]),
                ear_open_threshold=float(payload["ear_open_threshold"]),
                mar_yawn_threshold=float(payload["mar_yawn_threshold"]),
                mar_yawn_release_threshold=float(payload["mar_yawn_release_threshold"]),
                sample_count=int(payload["sample_count"]),
                valid_duration_sec=float(payload["valid_duration_sec"]),
                calibrated_at=str(payload["calibrated_at"]),
            )
        except Exception as exc:
            raise CalibrationError(f"Malformed calibration profile {path.name}: {exc}") from exc

        if (
            profile.ear_close_threshold <= 0.0
            or profile.ear_open_threshold <= profile.ear_close_threshold
            or profile.mar_yawn_threshold <= profile.mar_yawn_release_threshold
        ):
            raise CalibrationError(f"Invalid threshold ordering in {path.name}.")
        return profile

    def save(self, profile: DriverCalibrationProfile) -> DriverCalibrationProfile:
        path = self._path(profile.driver_id)
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "driver_id": validate_driver_id(profile.driver_id),
            "baseline_ear": round(profile.baseline_ear, 4),
            "baseline_mar": round(profile.baseline_mar, 4),
            "ear_std": round(profile.ear_std, 4),
            "mar_std": round(profile.mar_std, 4),
            "ear_close_threshold": round(profile.ear_close_threshold, 4),
            "ear_open_threshold": round(profile.ear_open_threshold, 4),
            "mar_yawn_threshold": round(profile.mar_yawn_threshold, 4),
            "mar_yawn_release_threshold": round(profile.mar_yawn_release_threshold, 4),
            "sample_count": profile.sample_count,
            "valid_duration_sec": round(profile.valid_duration_sec, 2),
            "calibrated_at": profile.calibrated_at,
        }
        tmp_path = path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp_path.replace(path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return profile

    def delete(self, driver_id: str) -> bool:
        path = self._path(driver_id)
        if not path.is_file():
            return False
        path.unlink()
        return True


class DriverCalibrator:
    """Guided 10-15 second stationary baseline calibrator using robust median statistics."""

    def __init__(
        self,
        *,
        driver_id: str,
        store: CalibrationStore | None = None,
        settings: Settings | None = None,
        target_duration_sec: float | None = None,
        min_samples: int | None = None,
        max_gap_sec: float | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self.driver_id = validate_driver_id(driver_id)
        self._store = store
        self._settings = app_settings
        self.target_duration_sec = (
            app_settings.fatigue_calibration_duration_sec
            if target_duration_sec is None
            else target_duration_sec
        )
        self.min_samples = (
            app_settings.fatigue_calibration_min_samples
            if min_samples is None
            else min_samples
        )
        self.max_gap_sec = (
            app_settings.fatigue_max_gap_sec if max_gap_sec is None else max_gap_sec
        )

        self._ear_samples: list[float] = []
        self._mar_samples: list[float] = []
        self._valid_duration_sec: float = 0.0
        self._last_valid_ts: float | None = None
        self._completed_profile: DriverCalibrationProfile | None = None
        self._failed: bool = False

    def reset(self) -> None:
        """Reset calibration collection state for explicit recalibration."""
        self._ear_samples.clear()
        self._mar_samples.clear()
        self._valid_duration_sec = 0.0
        self._last_valid_ts = None
        self._completed_profile = None
        self._failed = False

    def _progress(
        self,
        *,
        accepted: bool,
        completed: bool,
        failed: bool,
        profile: DriverCalibrationProfile | None,
        message: str,
    ) -> CalibrationProgress:
        return CalibrationProgress(
            accepted=accepted,
            completed=completed,
            failed=failed,
            sample_count=len(self._ear_samples),
            target_samples=self.min_samples,
            valid_duration_sec=round(self._valid_duration_sec, 2),
            target_duration_sec=self.target_duration_sec,
            profile=profile,
            message=message,
        )

    def process_landmarks(self, extraction: LandmarkExtractionResult) -> CalibrationProgress:
        """Validate one landmark sample toward personalized EAR/MAR calibration."""
        if self._completed_profile is not None:
            return self._progress(
                accepted=False,
                completed=True,
                failed=False,
                profile=self._completed_profile,
                message=f"Calibration complete for {self.driver_id}.",
            )

        if extraction.status != LandmarkStatus.OK or extraction.data is None:
            self._last_valid_ts = None
            return self._progress(
                accepted=False,
                completed=False,
                failed=False,
                profile=None,
                message="Look toward the camera with a single unobstructed face.",
            )

        lm = extraction.data
        if abs(lm.head_orientation.yaw) > 0.25 or abs(lm.head_orientation.pitch) > 0.35:
            self._last_valid_ts = None
            return self._progress(
                accepted=False,
                completed=False,
                failed=False,
                profile=None,
                message="Keep head centered and facing forward for calibration.",
            )

        if lm.mean_ear < 0.16:
            return self._progress(
                accepted=False,
                completed=False,
                failed=False,
                profile=None,
                message="Keep eyes naturally open during calibration.",
            )

        if lm.mar > 0.35:
            return self._progress(
                accepted=False,
                completed=False,
                failed=False,
                profile=None,
                message="Keep mouth relaxed/closed during calibration.",
            )

        if self._last_valid_ts is not None:
            dt = lm.timestamp - self._last_valid_ts
            if dt <= 0.0:
                return self._progress(
                    accepted=False,
                    completed=False,
                    failed=False,
                    profile=None,
                    message="Ignored non-monotonic calibration sample.",
                )
            if dt <= self.max_gap_sec:
                self._valid_duration_sec += dt
        self._last_valid_ts = lm.timestamp

        self._ear_samples.append(lm.mean_ear)
        self._mar_samples.append(lm.mar)

        if (
            len(self._ear_samples) < self.min_samples
            or self._valid_duration_sec < self.target_duration_sec
        ):
            return self._progress(
                accepted=True,
                completed=False,
                failed=False,
                profile=None,
                message=(
                    f"Calibrating naturally ({self._valid_duration_sec:.1f}/"
                    f"{self.target_duration_sec:.0f}s, {len(self._ear_samples)}/{self.min_samples} samples)..."
                ),
            )

        return self.finalize()

    def finalize(self) -> CalibrationProgress:
        """Compute robust baseline medians and validate calibration quality."""
        if len(self._ear_samples) < self.min_samples or self._valid_duration_sec < self.target_duration_sec:
            self._failed = True
            return self._progress(
                accepted=False,
                completed=False,
                failed=True,
                profile=None,
                message="Calibration failed: insufficient valid stationary observations.",
            )

        median_ear = float(statistics.median(self._ear_samples))
        median_mar = float(statistics.median(self._mar_samples))
        ear_std = float(statistics.pstdev(self._ear_samples))
        mar_std = float(statistics.pstdev(self._mar_samples))

        if median_ear < 0.18:
            self._failed = True
            return self._progress(
                accepted=False,
                completed=False,
                failed=True,
                profile=None,
                message=f"Calibration rejected: baseline EAR too low ({median_ear:.3f}).",
            )

        if ear_std > 0.08 or mar_std > 0.10:
            self._failed = True
            return self._progress(
                accepted=False,
                completed=False,
                failed=True,
                profile=None,
                message=(
                    f"Calibration rejected due to unstable measurements "
                    f"(EAR std={ear_std:.3f}, MAR std={mar_std:.3f})."
                ),
            )

        ear_close = round(
            _clamp(median_ear * self._settings.fatigue_ear_close_ratio, 0.15, 0.26),
            4,
        )
        ear_open = round(
            _clamp(
                median_ear * self._settings.fatigue_ear_open_ratio,
                ear_close + 0.025,
                0.32,
            ),
            4,
        )
        mar_yawn = round(_clamp(max(median_mar + 0.32, median_mar * 2.5), 0.38, 0.65), 4)
        mar_release = round(_clamp(mar_yawn - 0.10, 0.24, 0.52), 4)

        profile = DriverCalibrationProfile(
            driver_id=self.driver_id,
            baseline_ear=round(median_ear, 4),
            baseline_mar=round(median_mar, 4),
            ear_std=round(ear_std, 4),
            mar_std=round(mar_std, 4),
            ear_close_threshold=ear_close,
            ear_open_threshold=ear_open,
            mar_yawn_threshold=mar_yawn,
            mar_yawn_release_threshold=mar_release,
            sample_count=len(self._ear_samples),
            valid_duration_sec=round(self._valid_duration_sec, 2),
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
        if self._store is not None:
            profile = self._store.save(profile)

        self._completed_profile = profile
        return self._progress(
            accepted=True,
            completed=True,
            failed=False,
            profile=profile,
            message=(
                f"Calibrated {self.driver_id}: EAR={profile.baseline_ear:.3f} "
                f"(close<{profile.ear_close_threshold:.3f}), MAR={profile.baseline_mar:.3f} "
                f"(yawn>{profile.mar_yawn_threshold:.3f})."
            ),
        )
