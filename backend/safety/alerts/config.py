"""Validated configuration for the Phase 5.2 intelligent safety alert system."""

from dataclasses import dataclass

from backend.app.core.config import Settings, settings as default_settings


@dataclass(frozen=True, slots=True)
class AlertConfig:
    """Persistence, cooldown, escalation, audio, and rest heuristic parameters."""

    moderate_persistence_sec: float = 2.0
    high_persistence_sec: float = 1.0
    critical_persistence_sec: float = 0.0
    prolonged_closure_persistence_sec: float = 0.0
    integrity_persistence_sec: float = 1.5
    moderate_cooldown_sec: float = 15.0
    high_cooldown_sec: float = 8.0
    critical_cooldown_sec: float = 4.0
    integrity_cooldown_sec: float = 15.0
    high_escalation_interval_sec: float = 10.0
    recovery_confirmation_sec: float = 3.0
    buzzer_activation_delay_sec: float = 5.0
    buzzer_recovery_confirmation_sec: float = 1.5
    buzzer_repeat_interval_sec: float = 1.8
    unavailable_expiry_sec: float = 45.0
    max_observation_gap_sec: float = 2.5
    audio_enabled: bool = True
    audio_muted: bool = False
    audio_on_warning: bool = False
    audio_on_integrity: bool = False
    audio_queue_maxsize: int = 4
    history_window_sec: float = 300.0
    max_records: int = 200
    rest_high_fatigue_persistence_sec: float = 12.0
    rest_continuous_unsafe_sec: float = 15.0
    rest_prolonged_closure_count: int = 2
    rest_fatigue_incident_count: int = 3
    rest_recurrence_window_sec: float = 300.0
    rest_post_break_grace_sec: float = 120.0

    def __post_init__(self) -> None:
        timers = (
            self.moderate_persistence_sec,
            self.high_persistence_sec,
            self.critical_persistence_sec,
            self.prolonged_closure_persistence_sec,
            self.integrity_persistence_sec,
            self.moderate_cooldown_sec,
            self.high_cooldown_sec,
            self.critical_cooldown_sec,
            self.integrity_cooldown_sec,
            self.high_escalation_interval_sec,
            self.recovery_confirmation_sec,
            self.buzzer_activation_delay_sec,
            self.buzzer_recovery_confirmation_sec,
            self.buzzer_repeat_interval_sec,
            self.unavailable_expiry_sec,
            self.max_observation_gap_sec,
            self.history_window_sec,
            self.rest_high_fatigue_persistence_sec,
            self.rest_continuous_unsafe_sec,
            self.rest_recurrence_window_sec,
            self.rest_post_break_grace_sec,
        )
        if any(value < 0.0 for value in timers):
            raise ValueError("Alert and rest timing settings must be non-negative.")
        if self.audio_queue_maxsize < 1:
            raise ValueError("audio_queue_maxsize must be >= 1.")
        if self.max_records < 1:
            raise ValueError("max_records must be >= 1.")
        if self.rest_prolonged_closure_count < 1 or self.rest_fatigue_incident_count < 1:
            raise ValueError("Rest recurrence thresholds must be >= 1.")

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        mute_alerts: bool = False,
    ) -> "AlertConfig":
        """Build an AlertConfig instance from centralized application settings."""
        app_settings = settings or default_settings
        return cls(
            moderate_persistence_sec=app_settings.alert_moderate_persistence_sec,
            high_persistence_sec=app_settings.alert_high_persistence_sec,
            critical_persistence_sec=app_settings.alert_critical_persistence_sec,
            prolonged_closure_persistence_sec=app_settings.alert_prolonged_closure_persistence_sec,
            moderate_cooldown_sec=app_settings.alert_moderate_cooldown_sec,
            high_cooldown_sec=app_settings.alert_high_cooldown_sec,
            critical_cooldown_sec=app_settings.alert_critical_cooldown_sec,
            integrity_cooldown_sec=app_settings.alert_integrity_cooldown_sec,
            high_escalation_interval_sec=app_settings.alert_high_escalation_interval_sec,
            recovery_confirmation_sec=app_settings.alert_recovery_confirmation_sec,
            buzzer_activation_delay_sec=app_settings.alert_buzzer_activation_delay_sec,
            buzzer_recovery_confirmation_sec=app_settings.alert_buzzer_recovery_confirmation_sec,
            buzzer_repeat_interval_sec=app_settings.alert_buzzer_repeat_interval_sec,
            audio_enabled=app_settings.alert_audio_enabled,
            audio_muted=mute_alerts,
            audio_queue_maxsize=app_settings.alert_audio_queue_maxsize,
            history_window_sec=app_settings.alert_history_window_sec,
            max_records=app_settings.alert_max_records,
            rest_high_fatigue_persistence_sec=app_settings.rest_high_fatigue_persistence_sec,
            rest_continuous_unsafe_sec=app_settings.rest_continuous_unsafe_sec,
            rest_prolonged_closure_count=app_settings.rest_prolonged_closure_count,
            rest_fatigue_incident_count=app_settings.rest_fatigue_incident_count,
            rest_recurrence_window_sec=app_settings.rest_recurrence_window_sec,
        )
