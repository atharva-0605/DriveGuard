"""Personalized neutral head orientation calibration and JSON persistence."""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.authentication.storage import validate_driver_id
from backend.vision.attention.types import (
    AttentionCalibrationError,
    AttentionCalibrationProfile,
    AttentionCalibrationProgress,
)
from backend.vision.landmarks import LandmarkExtractionResult, LandmarkStatus

_SCHEMA_VERSION = 1


class AttentionCalibrationStore(ABC):
    """Abstract storage interface for driver neutral head-orientation baselines."""

    @abstractmethod
    def exists(self, driver_id: str) -> bool:
        """Return True if attention calibration exists for driver_id."""

    @abstractmethod
    def load(self, driver_id: str) -> AttentionCalibrationProfile | None:
        """Load attention calibration profile for driver_id, or None if missing."""

    @abstractmethod
    def save(self, profile: AttentionCalibrationProfile) -> AttentionCalibrationProfile:
        """Persist an attention calibration profile."""

    @abstractmethod
    def delete(self, driver_id: str) -> bool:
        """Delete a stored attention calibration profile if present."""


class JsonAttentionCalibrationStore(AttentionCalibrationStore):
    """JSON-backed local store under data/attention_calibration/."""

    def __init__(self, calibration_dir: Path) -> None:
        self.calibration_dir = calibration_dir.resolve()
        self.calibration_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, driver_id: str) -> Path:
        safe_id = validate_driver_id(driver_id)
        return self.calibration_dir / f"{safe_id}.json"

    def exists(self, driver_id: str) -> bool:
        return self._path(driver_id).is_file()

    def load(self, driver_id: str) -> AttentionCalibrationProfile | None:
        path = self._path(driver_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AttentionCalibrationError(
                f"Corrupted attention calibration JSON in {path.name}: {exc}"
            ) from exc

        if not isinstance(payload, dict) or payload.get("schema_version") != _SCHEMA_VERSION:
            raise AttentionCalibrationError(
                f"Invalid attention calibration schema in {path.name}."
            )

        try:
            return AttentionCalibrationProfile(
                driver_id=validate_driver_id(str(payload["driver_id"])),
                baseline_yaw=float(payload["baseline_yaw"]),
                baseline_pitch=float(payload["baseline_pitch"]),
                baseline_roll=float(payload["baseline_roll"]),
                yaw_std=float(payload["yaw_std"]),
                pitch_std=float(payload["pitch_std"]),
                roll_std=float(payload["roll_std"]),
                sample_count=int(payload["sample_count"]),
                valid_duration_sec=float(payload["valid_duration_sec"]),
                calibrated_at=str(payload["calibrated_at"]),
            )
        except Exception as exc:
            raise AttentionCalibrationError(
                f"Malformed attention calibration profile {path.name}: {exc}"
            ) from exc

    def save(self, profile: AttentionCalibrationProfile) -> AttentionCalibrationProfile:
        path = self._path(profile.driver_id)
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "driver_id": validate_driver_id(profile.driver_id),
            "baseline_yaw": round(profile.baseline_yaw, 4),
            "baseline_pitch": round(profile.baseline_pitch, 4),
            "baseline_roll": round(profile.baseline_roll, 2),
            "yaw_std": round(profile.yaw_std, 4),
            "pitch_std": round(profile.pitch_std, 4),
            "roll_std": round(profile.roll_std, 2),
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


class AttentionCalibrator:
    """Guided 5-10 second stationary neutral head-orientation calibrator."""

    def __init__(
        self,
        *,
        driver_id: str,
        store: AttentionCalibrationStore | None = None,
        settings: Settings | None = None,
        target_duration_sec: float | None = None,
        min_samples: int | None = None,
        max_gap_sec: float | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self.driver_id = validate_driver_id(driver_id)
        self._store = store
        self.target_duration_sec = (
            app_settings.attention_calibration_duration_sec
            if target_duration_sec is None
            else target_duration_sec
        )
        self.min_samples = (
            app_settings.attention_calibration_min_samples
            if min_samples is None
            else min_samples
        )
        self.max_gap_sec = (
            app_settings.attention_max_gap_sec if max_gap_sec is None else max_gap_sec
        )

        self._yaw_samples: list[float] = []
        self._pitch_samples: list[float] = []
        self._roll_samples: list[float] = []
        self._valid_duration_sec: float = 0.0
        self._last_valid_ts: float | None = None
        self._completed_profile: AttentionCalibrationProfile | None = None

    def reset(self) -> None:
        """Reset collected samples for explicit recalibration."""
        self._yaw_samples.clear()
        self._pitch_samples.clear()
        self._roll_samples.clear()
        self._valid_duration_sec = 0.0
        self._last_valid_ts = None
        self._completed_profile = None

    def _progress(
        self,
        *,
        accepted: bool,
        completed: bool,
        failed: bool,
        profile: AttentionCalibrationProfile | None,
        message: str,
    ) -> AttentionCalibrationProgress:
        return AttentionCalibrationProgress(
            accepted=accepted,
            completed=completed,
            failed=failed,
            sample_count=len(self._yaw_samples),
            target_samples=self.min_samples,
            valid_duration_sec=round(self._valid_duration_sec, 2),
            target_duration_sec=self.target_duration_sec,
            profile=profile,
            message=message,
        )

    def process_landmarks(
        self,
        extraction: LandmarkExtractionResult,
    ) -> AttentionCalibrationProgress:
        """Validate one landmark sample toward neutral head orientation calibration."""
        if self._completed_profile is not None:
            return self._progress(
                accepted=False,
                completed=True,
                failed=False,
                profile=self._completed_profile,
                message=f"Attention calibration complete for {self.driver_id}.",
            )

        if extraction.status != LandmarkStatus.OK or extraction.data is None:
            self._last_valid_ts = None
            return self._progress(
                accepted=False,
                completed=False,
                failed=False,
                profile=None,
                message="Look forward with a single unobstructed face for orientation calibration.",
            )

        lm = extraction.data
        pose = lm.head_orientation
        if abs(pose.yaw) > 0.30 or abs(pose.pitch) > 0.35 or abs(pose.roll) > 20.0:
            self._last_valid_ts = None
            return self._progress(
                accepted=False,
                completed=False,
                failed=False,
                profile=None,
                message="Face forward neutrally during orientation calibration.",
            )

        if self._last_valid_ts is not None:
            dt = lm.timestamp - self._last_valid_ts
            if dt <= 0.0:
                return self._progress(
                    accepted=False,
                    completed=False,
                    failed=False,
                    profile=None,
                    message="Ignored non-monotonic orientation calibration sample.",
                )
            if dt <= self.max_gap_sec:
                self._valid_duration_sec += dt
        self._last_valid_ts = lm.timestamp

        self._yaw_samples.append(pose.yaw)
        self._pitch_samples.append(pose.pitch)
        self._roll_samples.append(pose.roll)

        if (
            len(self._yaw_samples) < self.min_samples
            or self._valid_duration_sec < self.target_duration_sec
        ):
            return self._progress(
                accepted=True,
                completed=False,
                failed=False,
                profile=None,
                message=(
                    f"Calibrating neutral posture ({self._valid_duration_sec:.1f}/"
                    f"{self.target_duration_sec:.0f}s, {len(self._yaw_samples)}/{self.min_samples} samples)..."
                ),
            )

        return self.finalize()

    def finalize(self) -> AttentionCalibrationProgress:
        """Compute robust neutral baselines and reject unstable calibrations."""
        if (
            len(self._yaw_samples) < self.min_samples
            or self._valid_duration_sec < self.target_duration_sec
        ):
            return self._progress(
                accepted=False,
                completed=False,
                failed=True,
                profile=None,
                message="Attention calibration failed: insufficient valid forward observations.",
            )

        med_yaw = float(statistics.median(self._yaw_samples))
        med_pitch = float(statistics.median(self._pitch_samples))
        med_roll = float(statistics.median(self._roll_samples))

        def _robust_pstdev(values: list[float]) -> float:
            if len(values) < 20:
                return float(statistics.pstdev(values))
            trim = max(1, len(values) // 10)
            ordered = sorted(values)
            return float(statistics.pstdev(ordered[trim:-trim]))

        yaw_std = _robust_pstdev(self._yaw_samples)
        pitch_std = _robust_pstdev(self._pitch_samples)
        roll_std = _robust_pstdev(self._roll_samples)

        if yaw_std > 0.10 or pitch_std > 0.10 or roll_std > 8.0:
            return self._progress(
                accepted=False,
                completed=False,
                failed=True,
                profile=None,
                message=(
                    f"Attention calibration rejected due to head movement "
                    f"(yaw_std={yaw_std:.3f}, pitch_std={pitch_std:.3f}, roll_std={roll_std:.1f}deg)."
                ),
            )

        profile = AttentionCalibrationProfile(
            driver_id=self.driver_id,
            baseline_yaw=round(med_yaw, 4),
            baseline_pitch=round(med_pitch, 4),
            baseline_roll=round(med_roll, 2),
            yaw_std=round(yaw_std, 4),
            pitch_std=round(pitch_std, 4),
            roll_std=round(roll_std, 2),
            sample_count=len(self._yaw_samples),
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
                f"Orientation calibrated for {self.driver_id}: "
                f"yaw={profile.baseline_yaw:+.3f}, pitch={profile.baseline_pitch:+.3f}, "
                f"roll={profile.baseline_roll:+.1f}deg."
            ),
        )
