"""Centralized environment-based configuration for SafeDrive Cockpit 2.0."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys

from dotenv import dotenv_values

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_path(raw_value: str, base_dir: Path) -> Path:
    """Resolve a configured path relative to base_dir when not absolute."""
    candidate = Path(raw_value.strip())
    if candidate.is_absolute():
        return candidate.resolve()
    return (base_dir / candidate).resolve()


def _get_setting(name: str, file_values: dict[str, str | None], default: str = "") -> str:
    """Read a setting from process environment first, falling back to .env values."""
    env_val = os.getenv(name)
    if env_val is not None:
        return env_val
    file_val = file_values.get(name)
    if file_val is not None:
        return file_val
    return default


def _parse_int(
    name: str,
    default: int,
    file_values: dict[str, str | None],
    *,
    minimum: int = 0,
) -> int:
    """Parse an integer setting and validate its lower bound."""
    raw = _get_setting(name, file_values)
    if raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    return value


def _parse_bool(
    name: str,
    default: bool,
    file_values: dict[str, str | None],
) -> bool:
    """Parse a boolean setting from common truthy/falsy string representations."""
    raw = _get_setting(name, file_values).strip().lower()
    if raw == "":
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean, got {raw!r}.")


def _parse_float(
    name: str,
    default: float,
    file_values: dict[str, str | None],
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """Parse a float setting and validate optional bounds."""
    raw = _get_setting(name, file_values)
    if raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"Environment variable {name} must be <= {maximum}, got {value}.")
    return value


@dataclass(frozen=True)
class Settings:
    """Application settings resolved from environment variables and defaults."""

    app_name: str
    app_env: str
    log_level: str
    project_root: Path
    backend_dir: Path
    model_dir: Path
    data_dir: Path
    camera_index: int
    frame_width: int
    frame_height: int
    target_preview_fps: int
    yunet_model_path: Path
    sface_model_path: Path
    face_landmarker_model_path: Path
    yolo_model_path: Path
    biometric_dir: Path
    biometric_encryption_key_path: Path
    calibration_dir: Path
    attention_calibration_dir: Path
    face_detection_threshold: float
    face_recognition_threshold: float
    face_recognition_target_fps: float
    face_min_size_px: int
    face_min_blur_variance: float
    face_min_brightness: float
    face_max_brightness: float
    face_enrollment_samples: int
    face_recognition_consistency_frames: int
    landmark_target_fps: float
    liveness_blink_ear_threshold: float
    liveness_ear_open_threshold: float
    liveness_yaw_threshold: float
    liveness_yaw_neutral_threshold: float
    liveness_challenge_timeout_sec: float
    liveness_max_retries: int
    liveness_identity_recheck_interval_sec: float
    fatigue_target_fps: float
    fatigue_calibration_duration_sec: float
    fatigue_calibration_min_samples: int
    fatigue_ear_close_ratio: float
    fatigue_ear_open_ratio: float
    fatigue_min_blink_duration_sec: float
    fatigue_max_blink_duration_sec: float
    fatigue_prolonged_closure_sec: float
    fatigue_yawn_min_duration_sec: float
    fatigue_perclos_window_sec: float
    fatigue_perclos_min_coverage: float
    fatigue_max_gap_sec: float
    fatigue_perclos_elevated_threshold: float
    fatigue_perclos_high_threshold: float
    fatigue_yawn_elevated_count: int
    fatigue_yawn_high_count: int
    attention_target_fps: float
    attention_calibration_duration_sec: float
    attention_calibration_min_samples: int
    attention_yaw_threshold: float
    attention_yaw_recovery_threshold: float
    attention_pitch_up_threshold: float
    attention_pitch_down_threshold: float
    attention_pitch_recovery_threshold: float
    attention_roll_threshold_deg: float
    attention_roll_recovery_deg: float
    attention_looking_away_sec: float
    attention_nod_pitch_threshold: float
    attention_nod_return_threshold: float
    attention_nod_min_duration_sec: float
    attention_nod_max_duration_sec: float
    attention_nod_window_sec: float
    attention_nod_repeat_count: int
    attention_absence_sec: float
    attention_max_gap_sec: float
    object_detection_input_size: int
    object_detection_confidence_threshold: float
    object_detection_nms_threshold: float
    object_detection_target_fps: float
    object_detection_max_age_sec: float
    activity_min_supporting_observations: int
    activity_possible_duration_sec: float
    activity_sustained_duration_sec: float
    activity_recovery_sec: float
    activity_max_obs_gap_sec: float
    activity_face_phone_sync_sec: float
    activity_movement_threshold_norm: float
    activity_window_sec: float
    risk_weight_fatigue: float
    risk_weight_attention: float
    risk_weight_phone_activity: float
    risk_recovery_confirm_sec: float
    risk_hysteresis_margin: float
    risk_history_window_sec: float
    risk_recurrence_window_sec: float
    alert_moderate_persistence_sec: float
    alert_high_persistence_sec: float
    alert_critical_persistence_sec: float
    alert_prolonged_closure_persistence_sec: float
    alert_moderate_cooldown_sec: float
    alert_high_cooldown_sec: float
    alert_critical_cooldown_sec: float
    alert_integrity_cooldown_sec: float
    alert_high_escalation_interval_sec: float
    alert_recovery_confirmation_sec: float
    alert_buzzer_activation_delay_sec: float
    alert_buzzer_recovery_confirmation_sec: float
    alert_buzzer_repeat_interval_sec: float
    alert_audio_enabled: bool
    alert_audio_queue_maxsize: int
    alert_history_window_sec: float
    alert_max_records: int
    rest_high_fatigue_persistence_sec: float
    rest_continuous_unsafe_sec: float
    rest_prolonged_closure_count: int
    rest_fatigue_incident_count: int
    rest_recurrence_window_sec: float
    database_path: Path
    database_busy_timeout_ms: int
    database_wal_mode: bool
    auth_session_expiry_hours: int
    auth_min_password_length: int
    auth_max_password_length: int
    auth_max_failed_attempts: int
    auth_lockout_seconds: int
    biometric_proof_ttl_sec: float
    risk_snapshot_interval_sec: float
    persistence_queue_maxsize: int
    persistence_batch_flush_sec: float
    api_host: str
    api_port: int
    cors_allowed_origins: tuple[str, ...]
    auth_cookie_name: str
    auth_csrf_cookie_name: str
    auth_cookie_secure: bool
    auth_cookie_samesite: str
    ws_telemetry_hz: float
    ws_preview_fps: float
    ws_preview_jpeg_quality: int
    ws_queue_maxsize: int

    @property
    def database_url(self) -> str:
        """SQLAlchemy SQLite URL for the configured local database file."""
        return f"sqlite:///{self.database_path.resolve().as_posix()}"

    def ensure_directories(self) -> None:
        """Create configured runtime storage directories if they do not exist."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.biometric_dir.mkdir(parents=True, exist_ok=True)
        self.calibration_dir.mkdir(parents=True, exist_ok=True)
        self.attention_calibration_dir.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)


def load_settings(
    env_file: Path | None = None,
    *,
    project_root: Path | None = None,
) -> Settings:
    """Load application settings from an optional .env file and process environment."""
    root = (project_root or DEFAULT_PROJECT_ROOT).resolve()
    dotenv_path = env_file if env_file is not None else (root / ".env")
    file_values: dict[str, str | None] = (
        dotenv_values(dotenv_path=dotenv_path) if dotenv_path.is_file() else {}
    )

    backend_dir = (root / "backend").resolve()
    model_dir = _resolve_path(_get_setting("MODEL_DIR", file_values, "backend/models") or "backend/models", root)
    data_dir = _resolve_path(_get_setting("DATA_DIR", file_values, "data") or "data", root)

    raw_yunet = _get_setting("YUNET_MODEL_PATH", file_values).strip()
    yunet_model_path = (
        _resolve_path(raw_yunet, root)
        if raw_yunet
        else (model_dir / "face_detection" / "face_detection_yunet_2026may.onnx").resolve()
    )
    raw_sface = _get_setting("SFACE_MODEL_PATH", file_values).strip()
    sface_model_path = (
        _resolve_path(raw_sface, root)
        if raw_sface
        else (model_dir / "face_recognition" / "face_recognition_sface_2021dec.onnx").resolve()
    )
    raw_landmarker = _get_setting("FACE_LANDMARKER_MODEL_PATH", file_values).strip()
    face_landmarker_model_path = (
        _resolve_path(raw_landmarker, root)
        if raw_landmarker
        else (model_dir / "face_landmarks" / "face_landmarker.task").resolve()
    )
    raw_yolo = _get_setting("YOLO_MODEL_PATH", file_values).strip()
    yolo_model_path = (
        _resolve_path(raw_yolo, root)
        if raw_yolo
        else (model_dir / "object_detection" / "yolo11n.onnx").resolve()
    )
    raw_biometric = _get_setting("BIOMETRIC_DIR", file_values).strip()
    biometric_dir = (
        _resolve_path(raw_biometric, root)
        if raw_biometric
        else (data_dir / "biometrics").resolve()
    )
    raw_bio_key_path = _get_setting("BIOMETRIC_ENCRYPTION_KEY_PATH", file_values).strip()
    if raw_bio_key_path:
        biometric_encryption_key_path = _resolve_path(raw_bio_key_path, root)
    elif sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        biometric_encryption_key_path = (local_app / "DriveGuard" / "keys" / "biometric.key").resolve()
    else:
        xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
        cfg_base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
        biometric_encryption_key_path = (cfg_base / "driveguard" / "keys" / "biometric.key").resolve()
    raw_calibration = _get_setting("CALIBRATION_DIR", file_values).strip()
    calibration_dir = (
        _resolve_path(raw_calibration, root)
        if raw_calibration
        else (data_dir / "calibration").resolve()
    )
    raw_att_calibration = _get_setting("ATTENTION_CALIBRATION_DIR", file_values).strip()
    attention_calibration_dir = (
        _resolve_path(raw_att_calibration, root)
        if raw_att_calibration
        else (data_dir / "attention_calibration").resolve()
    )
    raw_db_path = _get_setting("DATABASE_PATH", file_values).strip()
    database_path = (
        _resolve_path(raw_db_path, root)
        if raw_db_path
        else (data_dir / "database" / "safedrive.db").resolve()
    )

    return Settings(
        app_name=_get_setting("APP_NAME", file_values, "SafeDrive Cockpit 2.0").strip()
        or "SafeDrive Cockpit 2.0",
        app_env=_get_setting("APP_ENV", file_values, "development").strip() or "development",
        log_level=_get_setting("LOG_LEVEL", file_values, "INFO").strip().upper() or "INFO",
        project_root=root,
        backend_dir=backend_dir,
        model_dir=model_dir,
        data_dir=data_dir,
        camera_index=_parse_int("CAMERA_INDEX", 0, file_values, minimum=0),
        frame_width=_parse_int("FRAME_WIDTH", 640, file_values, minimum=1),
        frame_height=_parse_int("FRAME_HEIGHT", 480, file_values, minimum=1),
        target_preview_fps=_parse_int("TARGET_PREVIEW_FPS", 20, file_values, minimum=1),
        yunet_model_path=yunet_model_path,
        sface_model_path=sface_model_path,
        face_landmarker_model_path=face_landmarker_model_path,
        yolo_model_path=yolo_model_path,
        biometric_dir=biometric_dir,
        biometric_encryption_key_path=biometric_encryption_key_path,
        calibration_dir=calibration_dir,
        attention_calibration_dir=attention_calibration_dir,
        face_detection_threshold=_parse_float(
            "FACE_DETECTION_THRESHOLD", 0.75, file_values, minimum=0.1, maximum=1.0
        ),
        face_recognition_threshold=_parse_float(
            "FACE_RECOGNITION_THRESHOLD", 0.363, file_values, minimum=0.0, maximum=1.0
        ),
        face_recognition_target_fps=_parse_float(
            "FACE_RECOGNITION_TARGET_FPS", 8.0, file_values, minimum=0.5, maximum=30.0
        ),
        face_min_size_px=_parse_int("FACE_MIN_SIZE_PX", 80, file_values, minimum=20),
        face_min_blur_variance=_parse_float(
            "FACE_MIN_BLUR_VARIANCE", 25.0, file_values, minimum=0.0
        ),
        face_min_brightness=_parse_float(
            "FACE_MIN_BRIGHTNESS", 40.0, file_values, minimum=0.0, maximum=255.0
        ),
        face_max_brightness=_parse_float(
            "FACE_MAX_BRIGHTNESS", 225.0, file_values, minimum=0.0, maximum=255.0
        ),
        face_enrollment_samples=_parse_int("FACE_ENROLLMENT_SAMPLES", 7, file_values, minimum=3),
        face_recognition_consistency_frames=_parse_int(
            "FACE_RECOGNITION_CONSISTENCY_FRAMES", 3, file_values, minimum=1
        ),
        landmark_target_fps=_parse_float(
            "LANDMARK_TARGET_FPS", 12.0, file_values, minimum=1.0, maximum=30.0
        ),
        liveness_blink_ear_threshold=_parse_float(
            "LIVENESS_BLINK_EAR_THRESHOLD", 0.21, file_values, minimum=0.05, maximum=0.45
        ),
        liveness_ear_open_threshold=_parse_float(
            "LIVENESS_EAR_OPEN_THRESHOLD", 0.25, file_values, minimum=0.05, maximum=0.50
        ),
        liveness_yaw_threshold=_parse_float(
            "LIVENESS_YAW_THRESHOLD", 0.18, file_values, minimum=0.05, maximum=0.80
        ),
        liveness_yaw_neutral_threshold=_parse_float(
            "LIVENESS_YAW_NEUTRAL_THRESHOLD", 0.08, file_values, minimum=0.01, maximum=0.50
        ),
        liveness_challenge_timeout_sec=_parse_float(
            "LIVENESS_CHALLENGE_TIMEOUT_SEC", 10.0, file_values, minimum=2.0, maximum=60.0
        ),
        liveness_max_retries=_parse_int("LIVENESS_MAX_RETRIES", 1, file_values, minimum=0),
        liveness_identity_recheck_interval_sec=_parse_float(
            "LIVENESS_IDENTITY_RECHECK_INTERVAL_SEC", 1.0, file_values, minimum=0.2, maximum=10.0
        ),
        fatigue_target_fps=_parse_float(
            "FATIGUE_TARGET_FPS", 12.0, file_values, minimum=1.0, maximum=30.0
        ),
        fatigue_calibration_duration_sec=_parse_float(
            "FATIGUE_CALIBRATION_DURATION_SEC", 12.0, file_values, minimum=3.0, maximum=60.0
        ),
        fatigue_calibration_min_samples=_parse_int(
            "FATIGUE_CALIBRATION_MIN_SAMPLES", 60, file_values, minimum=10
        ),
        fatigue_ear_close_ratio=_parse_float(
            "FATIGUE_EAR_CLOSE_RATIO", 0.72, file_values, minimum=0.40, maximum=0.95
        ),
        fatigue_ear_open_ratio=_parse_float(
            "FATIGUE_EAR_OPEN_RATIO", 0.84, file_values, minimum=0.50, maximum=0.98
        ),
        fatigue_min_blink_duration_sec=_parse_float(
            "FATIGUE_MIN_BLINK_DURATION_SEC", 0.05, file_values, minimum=0.01, maximum=0.50
        ),
        fatigue_max_blink_duration_sec=_parse_float(
            "FATIGUE_MAX_BLINK_DURATION_SEC", 0.50, file_values, minimum=0.15, maximum=2.0
        ),
        fatigue_prolonged_closure_sec=_parse_float(
            "FATIGUE_PROLONGED_CLOSURE_SEC", 1.2, file_values, minimum=0.5, maximum=10.0
        ),
        fatigue_yawn_min_duration_sec=_parse_float(
            "FATIGUE_YAWN_MIN_DURATION_SEC", 1.5, file_values, minimum=0.5, maximum=10.0
        ),
        fatigue_perclos_window_sec=_parse_float(
            "FATIGUE_PERCLOS_WINDOW_SEC", 60.0, file_values, minimum=10.0, maximum=300.0
        ),
        fatigue_perclos_min_coverage=_parse_float(
            "FATIGUE_PERCLOS_MIN_COVERAGE", 0.40, file_values, minimum=0.05, maximum=1.0
        ),
        fatigue_max_gap_sec=_parse_float(
            "FATIGUE_MAX_GAP_SEC", 0.75, file_values, minimum=0.1, maximum=5.0
        ),
        fatigue_perclos_elevated_threshold=_parse_float(
            "FATIGUE_PERCLOS_ELEVATED_THRESHOLD", 0.15, file_values, minimum=0.02, maximum=0.90
        ),
        fatigue_perclos_high_threshold=_parse_float(
            "FATIGUE_PERCLOS_HIGH_THRESHOLD", 0.30, file_values, minimum=0.05, maximum=0.95
        ),
        fatigue_yawn_elevated_count=_parse_int(
            "FATIGUE_YAWN_ELEVATED_COUNT", 2, file_values, minimum=1
        ),
        fatigue_yawn_high_count=_parse_int(
            "FATIGUE_YAWN_HIGH_COUNT", 4, file_values, minimum=2
        ),
        attention_target_fps=_parse_float(
            "ATTENTION_TARGET_FPS", 12.0, file_values, minimum=1.0, maximum=30.0
        ),
        attention_calibration_duration_sec=_parse_float(
            "ATTENTION_CALIBRATION_DURATION_SEC", 7.0, file_values, minimum=2.0, maximum=30.0
        ),
        attention_calibration_min_samples=_parse_int(
            "ATTENTION_CALIBRATION_MIN_SAMPLES", 35, file_values, minimum=5
        ),
        attention_yaw_threshold=_parse_float(
            "ATTENTION_YAW_THRESHOLD", 0.20, file_values, minimum=0.05, maximum=0.80
        ),
        attention_yaw_recovery_threshold=_parse_float(
            "ATTENTION_YAW_RECOVERY_THRESHOLD", 0.12, file_values, minimum=0.02, maximum=0.60
        ),
        attention_pitch_up_threshold=_parse_float(
            "ATTENTION_PITCH_UP_THRESHOLD", 0.16, file_values, minimum=0.05, maximum=0.80
        ),
        attention_pitch_down_threshold=_parse_float(
            "ATTENTION_PITCH_DOWN_THRESHOLD", 0.16, file_values, minimum=0.05, maximum=0.80
        ),
        attention_pitch_recovery_threshold=_parse_float(
            "ATTENTION_PITCH_RECOVERY_THRESHOLD", 0.09, file_values, minimum=0.02, maximum=0.60
        ),
        attention_roll_threshold_deg=_parse_float(
            "ATTENTION_ROLL_THRESHOLD_DEG", 18.0, file_values, minimum=5.0, maximum=60.0
        ),
        attention_roll_recovery_deg=_parse_float(
            "ATTENTION_ROLL_RECOVERY_DEG", 10.0, file_values, minimum=2.0, maximum=45.0
        ),
        attention_looking_away_sec=_parse_float(
            "ATTENTION_LOOKING_AWAY_SEC", 2.0, file_values, minimum=0.5, maximum=15.0
        ),
        attention_nod_pitch_threshold=_parse_float(
            "ATTENTION_NOD_PITCH_THRESHOLD", 0.14, file_values, minimum=0.05, maximum=0.60
        ),
        attention_nod_return_threshold=_parse_float(
            "ATTENTION_NOD_RETURN_THRESHOLD", 0.07, file_values, minimum=0.01, maximum=0.40
        ),
        attention_nod_min_duration_sec=_parse_float(
            "ATTENTION_NOD_MIN_DURATION_SEC", 0.25, file_values, minimum=0.05, maximum=2.0
        ),
        attention_nod_max_duration_sec=_parse_float(
            "ATTENTION_NOD_MAX_DURATION_SEC", 1.8, file_values, minimum=0.5, maximum=5.0
        ),
        attention_nod_window_sec=_parse_float(
            "ATTENTION_NOD_WINDOW_SEC", 60.0, file_values, minimum=10.0, maximum=300.0
        ),
        attention_nod_repeat_count=_parse_int(
            "ATTENTION_NOD_REPEAT_COUNT", 2, file_values, minimum=1
        ),
        attention_absence_sec=_parse_float(
            "ATTENTION_ABSENCE_SEC", 3.0, file_values, minimum=0.5, maximum=30.0
        ),
        attention_max_gap_sec=_parse_float(
            "ATTENTION_MAX_GAP_SEC", 0.75, file_values, minimum=0.1, maximum=5.0
        ),
        object_detection_input_size=_parse_int(
            "OBJECT_DETECTION_INPUT_SIZE", 480, file_values, minimum=160
        ),
        object_detection_confidence_threshold=_parse_float(
            "OBJECT_DETECTION_CONFIDENCE_THRESHOLD", 0.35, file_values, minimum=0.05, maximum=0.99
        ),
        object_detection_nms_threshold=_parse_float(
            "OBJECT_DETECTION_NMS_THRESHOLD", 0.45, file_values, minimum=0.05, maximum=0.99
        ),
        object_detection_target_fps=_parse_float(
            "OBJECT_DETECTION_TARGET_FPS", 2.5, file_values, minimum=0.2, maximum=15.0
        ),
        object_detection_max_age_sec=_parse_float(
            "OBJECT_DETECTION_MAX_AGE_SEC", 1.2, file_values, minimum=0.2, maximum=10.0
        ),
        activity_min_supporting_observations=_parse_int(
            "ACTIVITY_MIN_SUPPORTING_OBSERVATIONS", 3, file_values, minimum=1
        ),
        activity_possible_duration_sec=_parse_float(
            "ACTIVITY_POSSIBLE_DURATION_SEC", 1.5, file_values, minimum=0.2, maximum=15.0
        ),
        activity_sustained_duration_sec=_parse_float(
            "ACTIVITY_SUSTAINED_DURATION_SEC", 3.0, file_values, minimum=0.5, maximum=30.0
        ),
        activity_recovery_sec=_parse_float(
            "ACTIVITY_RECOVERY_SEC", 1.5, file_values, minimum=0.2, maximum=15.0
        ),
        activity_max_obs_gap_sec=_parse_float(
            "ACTIVITY_MAX_OBS_GAP_SEC", 0.9, file_values, minimum=0.2, maximum=5.0
        ),
        activity_face_phone_sync_sec=_parse_float(
            "ACTIVITY_FACE_PHONE_SYNC_SEC", 0.8, file_values, minimum=0.1, maximum=5.0
        ),
        activity_movement_threshold_norm=_parse_float(
            "ACTIVITY_MOVEMENT_THRESHOLD_NORM", 0.06, file_values, minimum=0.005, maximum=1.0
        ),
        activity_window_sec=_parse_float(
            "ACTIVITY_WINDOW_SEC", 180.0, file_values, minimum=10.0, maximum=1800.0
        ),
        risk_weight_fatigue=_parse_float(
            "RISK_WEIGHT_FATIGUE", 0.45, file_values, minimum=0.0, maximum=1.0
        ),
        risk_weight_attention=_parse_float(
            "RISK_WEIGHT_ATTENTION", 0.35, file_values, minimum=0.0, maximum=1.0
        ),
        risk_weight_phone_activity=_parse_float(
            "RISK_WEIGHT_PHONE_ACTIVITY", 0.20, file_values, minimum=0.0, maximum=1.0
        ),
        risk_recovery_confirm_sec=_parse_float(
            "RISK_RECOVERY_CONFIRM_SEC", 3.0, file_values, minimum=0.5, maximum=30.0
        ),
        risk_hysteresis_margin=_parse_float(
            "RISK_HYSTERESIS_MARGIN", 5.0, file_values, minimum=0.0, maximum=25.0
        ),
        risk_history_window_sec=_parse_float(
            "RISK_HISTORY_WINDOW_SEC", 60.0, file_values, minimum=10.0, maximum=600.0
        ),
        risk_recurrence_window_sec=_parse_float(
            "RISK_RECURRENCE_WINDOW_SEC", 120.0, file_values, minimum=15.0, maximum=900.0
        ),
        alert_moderate_persistence_sec=_parse_float(
            "ALERT_MODERATE_PERSISTENCE_SEC", 2.0, file_values, minimum=0.0, maximum=30.0
        ),
        alert_high_persistence_sec=_parse_float(
            "ALERT_HIGH_PERSISTENCE_SEC", 1.0, file_values, minimum=0.0, maximum=30.0
        ),
        alert_critical_persistence_sec=_parse_float(
            "ALERT_CRITICAL_PERSISTENCE_SEC", 0.0, file_values, minimum=0.0, maximum=30.0
        ),
        alert_prolonged_closure_persistence_sec=_parse_float(
            "ALERT_PROLONGED_CLOSURE_PERSISTENCE_SEC", 0.0, file_values, minimum=0.0, maximum=10.0
        ),
        alert_moderate_cooldown_sec=_parse_float(
            "ALERT_MODERATE_COOLDOWN_SEC", 15.0, file_values, minimum=0.5, maximum=120.0
        ),
        alert_high_cooldown_sec=_parse_float(
            "ALERT_HIGH_COOLDOWN_SEC", 8.0, file_values, minimum=0.5, maximum=120.0
        ),
        alert_critical_cooldown_sec=_parse_float(
            "ALERT_CRITICAL_COOLDOWN_SEC", 4.0, file_values, minimum=0.5, maximum=120.0
        ),
        alert_integrity_cooldown_sec=_parse_float(
            "ALERT_INTEGRITY_COOLDOWN_SEC", 15.0, file_values, minimum=1.0, maximum=180.0
        ),
        alert_high_escalation_interval_sec=_parse_float(
            "ALERT_HIGH_ESCALATION_INTERVAL_SEC", 10.0, file_values, minimum=1.0, maximum=120.0
        ),
        alert_recovery_confirmation_sec=_parse_float(
            "ALERT_RECOVERY_CONFIRMATION_SEC", 3.0, file_values, minimum=0.5, maximum=60.0
        ),
        alert_buzzer_activation_delay_sec=_parse_float(
            "ALERT_BUZZER_ACTIVATION_DELAY_SEC", 5.0, file_values, minimum=0.0, maximum=60.0
        ),
        alert_buzzer_recovery_confirmation_sec=_parse_float(
            "ALERT_BUZZER_RECOVERY_CONFIRMATION_SEC", 1.5, file_values, minimum=0.2, maximum=30.0
        ),
        alert_buzzer_repeat_interval_sec=_parse_float(
            "ALERT_BUZZER_REPEAT_INTERVAL_SEC", 1.8, file_values, minimum=0.3, maximum=30.0
        ),
        alert_audio_enabled=_parse_bool("ALERT_AUDIO_ENABLED", True, file_values),
        alert_audio_queue_maxsize=_parse_int(
            "ALERT_AUDIO_QUEUE_MAXSIZE", 4, file_values, minimum=1
        ),
        alert_history_window_sec=_parse_float(
            "ALERT_HISTORY_WINDOW_SEC", 300.0, file_values, minimum=15.0, maximum=3600.0
        ),
        alert_max_records=_parse_int("ALERT_MAX_RECORDS", 200, file_values, minimum=10),
        rest_high_fatigue_persistence_sec=_parse_float(
            "REST_HIGH_FATIGUE_PERSISTENCE_SEC", 12.0, file_values, minimum=2.0, maximum=300.0
        ),
        rest_continuous_unsafe_sec=_parse_float(
            "REST_CONTINUOUS_UNSAFE_SEC", 15.0, file_values, minimum=2.0, maximum=300.0
        ),
        rest_prolonged_closure_count=_parse_int(
            "REST_PROLONGED_CLOSURE_COUNT", 2, file_values, minimum=1
        ),
        rest_fatigue_incident_count=_parse_int(
            "REST_FATIGUE_INCIDENT_COUNT", 3, file_values, minimum=1
        ),
        rest_recurrence_window_sec=_parse_float(
            "REST_RECURRENCE_WINDOW_SEC", 300.0, file_values, minimum=30.0, maximum=3600.0
        ),
        database_path=database_path,
        database_busy_timeout_ms=_parse_int(
            "DATABASE_BUSY_TIMEOUT_MS", 5000, file_values, minimum=500
        ),
        database_wal_mode=_parse_bool("DATABASE_WAL_MODE", True, file_values),
        auth_session_expiry_hours=_parse_int(
            "AUTH_SESSION_EXPIRY_HOURS", 24, file_values, minimum=1
        ),
        auth_min_password_length=_parse_int(
            "AUTH_MIN_PASSWORD_LENGTH", 12, file_values, minimum=12
        ),
        auth_max_password_length=_parse_int(
            "AUTH_MAX_PASSWORD_LENGTH", 256, file_values, minimum=64
        ),
        auth_max_failed_attempts=_parse_int(
            "AUTH_MAX_FAILED_ATTEMPTS", 5, file_values, minimum=3
        ),
        auth_lockout_seconds=_parse_int(
            "AUTH_LOCKOUT_SECONDS", 300, file_values, minimum=10
        ),
        biometric_proof_ttl_sec=_parse_float(
            "BIOMETRIC_PROOF_TTL_SEC", 120.0, file_values, minimum=10.0, maximum=900.0
        ),
        risk_snapshot_interval_sec=_parse_float(
            "RISK_SNAPSHOT_INTERVAL_SEC", 5.0, file_values, minimum=1.0, maximum=120.0
        ),
        persistence_queue_maxsize=_parse_int(
            "PERSISTENCE_QUEUE_MAXSIZE", 256, file_values, minimum=16
        ),
        persistence_batch_flush_sec=_parse_float(
            "PERSISTENCE_BATCH_FLUSH_SEC", 1.0, file_values, minimum=0.1, maximum=30.0
        ),
        api_host=_get_setting("API_HOST", file_values, "127.0.0.1").strip() or "127.0.0.1",
        api_port=_parse_int("API_PORT", 8000, file_values, minimum=1),
        cors_allowed_origins=tuple(
            origin.strip().rstrip("/")
            for origin in (
                _get_setting(
                    "CORS_ALLOWED_ORIGINS",
                    file_values,
                    "http://localhost:5173,http://127.0.0.1:5173",
                )
            ).split(",")
            if origin.strip()
        ),
        auth_cookie_name=(
            _get_setting("AUTH_COOKIE_NAME", file_values, "safedrive_session").strip()
            or "safedrive_session"
        ),
        auth_csrf_cookie_name=(
            _get_setting("AUTH_CSRF_COOKIE_NAME", file_values, "safedrive_csrf").strip()
            or "safedrive_csrf"
        ),
        auth_cookie_secure=_parse_bool("AUTH_COOKIE_SECURE", False, file_values),
        auth_cookie_samesite=(
            _get_setting("AUTH_COOKIE_SAMESITE", file_values, "lax").strip().lower() or "lax"
        ),
        ws_telemetry_hz=_parse_float(
            "WS_TELEMETRY_HZ", 10.0, file_values, minimum=1.0, maximum=30.0
        ),
        ws_preview_fps=_parse_float(
            "WS_PREVIEW_FPS", 20.0, file_values, minimum=1.0, maximum=30.0
        ),
        ws_preview_jpeg_quality=_parse_int(
            "WS_PREVIEW_JPEG_QUALITY", 75, file_values, minimum=30
        ),
        ws_queue_maxsize=_parse_int("WS_QUEUE_MAXSIZE", 4, file_values, minimum=1),
    )


settings = load_settings()
