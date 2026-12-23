"""Validated configuration for the Phase 5.1 multi-signal risk engine."""

from dataclasses import dataclass

from backend.app.core.config import Settings, settings as default_settings


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Heuristic weights, thresholds, floors, and temporal parameters for risk fusion."""

    weight_fatigue: float = 0.45
    weight_attention: float = 0.35
    weight_phone_activity: float = 0.20
    moderate_threshold: float = 25.0
    high_threshold: float = 50.0
    critical_threshold: float = 75.0
    recovery_confirm_sec: float = 3.0
    hysteresis_margin: float = 5.0
    history_window_sec: float = 60.0
    recurrence_window_sec: float = 120.0
    prolonged_closure_floor: float = 60.0
    high_fatigue_floor: float = 55.0
    sustained_looking_away_floor: float = 35.0
    repeated_nodding_floor: float = 38.0
    sustained_phone_floor: float = 40.0
    concurrent_severe_floor: float = 78.0
    fatigue_attention_interaction_bonus: float = 10.0
    fatigue_phone_interaction_bonus: float = 12.0
    attention_phone_interaction_bonus: float = 12.0
    max_interaction_bonus: float = 20.0
    max_recurrence_bonus: float = 12.0

    def __post_init__(self) -> None:
        weights = (self.weight_fatigue, self.weight_attention, self.weight_phone_activity)
        if any(w < 0.0 for w in weights):
            raise ValueError(f"Risk component weights must be non-negative, got {weights}.")
        total = sum(weights)
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Risk component weights must sum to 1.0, got {total:.6f}.")
        if not (0.0 < self.moderate_threshold < self.high_threshold < self.critical_threshold <= 100.0):
            raise ValueError("Risk level thresholds must satisfy 0 < moderate < high < critical <= 100.")
        if self.recovery_confirm_sec < 0.0 or self.hysteresis_margin < 0.0:
            raise ValueError("Recovery duration and hysteresis margin must be non-negative.")

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RiskConfig":
        """Build a validated RiskConfig from centralized application settings."""
        app_settings = settings or default_settings
        return cls(
            weight_fatigue=app_settings.risk_weight_fatigue,
            weight_attention=app_settings.risk_weight_attention,
            weight_phone_activity=app_settings.risk_weight_phone_activity,
            recovery_confirm_sec=app_settings.risk_recovery_confirm_sec,
            hysteresis_margin=app_settings.risk_hysteresis_margin,
            history_window_sec=app_settings.risk_history_window_sec,
            recurrence_window_sec=app_settings.risk_recurrence_window_sec,
        )
