"""Relative head-pose controller for the parked rest-break Snake game."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import statistics

from backend.vision.attention.types import AttentionCalibrationProfile
from backend.vision.landmarks import LandmarkExtractionResult, LandmarkStatus


class SnakeDirection(StrEnum):
    """Supported head-pose control outputs for the Snake game."""

    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UP = "UP"
    DOWN = "DOWN"
    NEUTRAL = "NEUTRAL"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class HeadPoseControlConfig:
    """Configurable dead-zone, smoothing, and directional threshold parameters."""

    yaw_threshold: float = 0.14
    yaw_neutral_threshold: float = 0.08
    pitch_up_threshold: float = 0.11
    pitch_down_threshold: float = 0.11
    pitch_neutral_threshold: float = 0.06
    smoothing_alpha: float = 0.45
    init_min_samples: int = 5
    min_switch_interval_sec: float = 0.12

    def __post_init__(self) -> None:
        if not (0.0 < self.yaw_neutral_threshold < self.yaw_threshold):
            raise ValueError("yaw_neutral_threshold must be positive and < yaw_threshold.")
        if not (0.0 < self.pitch_neutral_threshold < min(self.pitch_up_threshold, self.pitch_down_threshold)):
            raise ValueError("pitch_neutral_threshold must be positive and < pitch thresholds.")
        if not (0.0 < self.smoothing_alpha <= 1.0):
            raise ValueError("smoothing_alpha must be in (0.0, 1.0].")
        if self.init_min_samples < 1:
            raise ValueError("init_min_samples must be >= 1.")


@dataclass(frozen=True, slots=True)
class HeadPoseGameStep:
    """Per-frame head-pose command state emitted during Snake break gameplay."""

    tracking_valid: bool
    tracking_status: str
    calibrated: bool
    neutral_initialized: bool
    direction: SnakeDirection
    relative_yaw: float
    relative_pitch: float
    timestamp: float
    message: str


class HeadPoseGameController:
    """Translates relative MediaPipe head orientation into smoothed 4-way Snake directions.

    Conventions (consistent with backend.vision.attention.directional):
    - Turn head left  -> rel_yaw >= +yaw_threshold       -> LEFT
    - Turn head right -> rel_yaw <= -yaw_threshold       -> RIGHT
    - Raise head      -> rel_pitch <= -pitch_up_threshold -> UP
    - Lower head      -> rel_pitch >= +pitch_down_threshold -> DOWN
    """

    def __init__(
        self,
        *,
        calibration_profile: AttentionCalibrationProfile | None = None,
        config: HeadPoseControlConfig | None = None,
    ) -> None:
        self.config = config or HeadPoseControlConfig()
        self._calibrated = calibration_profile is not None
        self._neutral_yaw: float | None = (
            float(calibration_profile.baseline_yaw) if calibration_profile is not None else None
        )
        self._neutral_pitch: float | None = (
            float(calibration_profile.baseline_pitch) if calibration_profile is not None else None
        )
        self._neutral_initialized = calibration_profile is not None

        self._init_yaw_samples: list[float] = []
        self._init_pitch_samples: list[float] = []
        self._smooth_yaw: float | None = None
        self._smooth_pitch: float | None = None
        self._active_direction: SnakeDirection = SnakeDirection.NEUTRAL
        self._last_direction_change_ts: float | None = None

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def neutral_initialized(self) -> bool:
        return self._neutral_initialized

    def reset_transient_state(self) -> None:
        """Reset smoothing filters without discarding neutral calibration baseline."""
        self._smooth_yaw = None
        self._smooth_pitch = None
        self._active_direction = SnakeDirection.NEUTRAL
        self._last_direction_change_ts = None

    def process_landmarks(
        self,
        extraction: LandmarkExtractionResult,
        *,
        timestamp: float | None = None,
    ) -> HeadPoseGameStep:
        """Evaluate one MediaPipe extraction result into a directional control command."""
        ts = (
            timestamp
            if timestamp is not None
            else (extraction.data.timestamp if extraction.data is not None else 0.0)
        )

        if extraction.status != LandmarkStatus.OK or extraction.data is None:
            self.reset_transient_state()
            msg = (
                "Multiple faces detected — game paused until a single face is visible."
                if extraction.status == LandmarkStatus.MULTIPLE_FACES
                else "Face tracking unavailable — center face in view and resume."
            )
            return HeadPoseGameStep(
                tracking_valid=False,
                tracking_status=extraction.status.value,
                calibrated=self._calibrated,
                neutral_initialized=self._neutral_initialized,
                direction=SnakeDirection.UNAVAILABLE,
                relative_yaw=0.0,
                relative_pitch=0.0,
                timestamp=ts,
                message=msg,
            )

        pose = extraction.data.head_orientation
        if not self._neutral_initialized:
            if abs(pose.yaw) > 0.35 or abs(pose.pitch) > 0.35 or abs(pose.roll) > 22.0:
                return HeadPoseGameStep(
                    tracking_valid=True,
                    tracking_status=extraction.status.value,
                    calibrated=False,
                    neutral_initialized=False,
                    direction=SnakeDirection.NEUTRAL,
                    relative_yaw=0.0,
                    relative_pitch=0.0,
                    timestamp=ts,
                    message="Look naturally forward briefly to initialize neutral posture...",
                )
            self._init_yaw_samples.append(pose.yaw)
            self._init_pitch_samples.append(pose.pitch)
            if len(self._init_yaw_samples) < self.config.init_min_samples:
                return HeadPoseGameStep(
                    tracking_valid=True,
                    tracking_status=extraction.status.value,
                    calibrated=False,
                    neutral_initialized=False,
                    direction=SnakeDirection.NEUTRAL,
                    relative_yaw=0.0,
                    relative_pitch=0.0,
                    timestamp=ts,
                    message=(
                        f"Initializing neutral posture "
                        f"({len(self._init_yaw_samples)}/{self.config.init_min_samples})..."
                    ),
                )
            self._neutral_yaw = float(statistics.median(self._init_yaw_samples))
            self._neutral_pitch = float(statistics.median(self._init_pitch_samples))
            self._neutral_initialized = True

        assert self._neutral_yaw is not None and self._neutral_pitch is not None
        raw_rel_yaw = pose.yaw - self._neutral_yaw
        raw_rel_pitch = pose.pitch - self._neutral_pitch

        alpha = self.config.smoothing_alpha
        if self._smooth_yaw is None or self._smooth_pitch is None:
            self._smooth_yaw = raw_rel_yaw
            self._smooth_pitch = raw_rel_pitch
        else:
            self._smooth_yaw = alpha * raw_rel_yaw + (1.0 - alpha) * self._smooth_yaw
            self._smooth_pitch = alpha * raw_rel_pitch + (1.0 - alpha) * self._smooth_pitch

        rel_yaw = self._smooth_yaw
        rel_pitch = self._smooth_pitch
        candidate = self._classify_direction(rel_yaw, rel_pitch)

        if candidate != self._active_direction:
            if (
                candidate != SnakeDirection.NEUTRAL
                and self._active_direction not in (SnakeDirection.NEUTRAL, SnakeDirection.UNAVAILABLE)
                and self._last_direction_change_ts is not None
                and (ts - self._last_direction_change_ts) < self.config.min_switch_interval_sec
            ):
                candidate = self._active_direction
            else:
                self._active_direction = candidate
                self._last_direction_change_ts = ts

        label_map = {
            SnakeDirection.LEFT: "Head Turn Left -> Moving LEFT",
            SnakeDirection.RIGHT: "Head Turn Right -> Moving RIGHT",
            SnakeDirection.UP: "Head Raised -> Moving UP",
            SnakeDirection.DOWN: "Head Lowered -> Moving DOWN",
            SnakeDirection.NEUTRAL: "Neutral Posture (continuing heading)",
        }
        return HeadPoseGameStep(
            tracking_valid=True,
            tracking_status=extraction.status.value,
            calibrated=self._calibrated,
            neutral_initialized=True,
            direction=self._active_direction,
            relative_yaw=round(rel_yaw, 4),
            relative_pitch=round(rel_pitch, 4),
            timestamp=ts,
            message=label_map.get(self._active_direction, "Active"),
        )

    def _classify_direction(self, rel_yaw: float, rel_pitch: float) -> SnakeDirection:
        cfg = self.config
        in_dead_zone = (
            abs(rel_yaw) <= cfg.yaw_neutral_threshold
            and abs(rel_pitch) <= cfg.pitch_neutral_threshold
        )
        if in_dead_zone:
            return SnakeDirection.NEUTRAL

        h_ratio = abs(rel_yaw) / cfg.yaw_threshold
        v_thresh = cfg.pitch_up_threshold if rel_pitch <= 0.0 else cfg.pitch_down_threshold
        v_ratio = abs(rel_pitch) / v_thresh

        if h_ratio >= 1.0 or v_ratio >= 1.0:
            if h_ratio >= v_ratio:
                return SnakeDirection.LEFT if rel_yaw >= 0.0 else SnakeDirection.RIGHT
            return SnakeDirection.UP if rel_pitch <= 0.0 else SnakeDirection.DOWN

        # Inside hysteresis zone (outside dead zone, below trigger threshold):
        if self._active_direction not in (SnakeDirection.NEUTRAL, SnakeDirection.UNAVAILABLE):
            return self._active_direction
        return SnakeDirection.NEUTRAL
