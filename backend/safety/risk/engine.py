"""Explainable MultiSignalRiskEngine combining fatigue, attention, and phone activity."""

import time
import uuid

from backend.app.core.config import Settings, settings as default_settings
from backend.safety.risk.config import RiskConfig
from backend.safety.risk.fusion import FusionOutcome, fuse_risk_components
from backend.safety.risk.scorers import (
    score_attention_risk,
    score_fatigue_risk,
    score_phone_activity_risk,
)
from backend.safety.risk.temporal import TemporalRiskTracker
from backend.safety.risk.types import (
    MonitoringAvailability,
    RiskAssessment,
    RiskLevel,
)
from backend.vision.activity.types import PhoneActivityAssessment, PhoneActivityState
from backend.vision.attention.types import (
    AttentionAssessment,
    AttentionState,
    CombinedMonitoringResult,
)
from backend.vision.fatigue.types import FatigueAssessment, FatigueState
from backend.vision.object_detection.types import ObjectDetectionResult


def _extract_active_events(
    *,
    fatigue: FatigueAssessment | None,
    attention: AttentionAssessment | None,
    activity: PhoneActivityAssessment | None,
    fusion: FusionOutcome,
) -> dict[str, tuple[RiskLevel, str]]:
    events: dict[str, tuple[RiskLevel, str]] = {}
    if fatigue is not None and fatigue.tracking_valid:
        if (
            fatigue.state == FatigueState.HIGH_FATIGUE
            and fatigue.eye_metrics is not None
            and fatigue.eye_metrics.prolonged_closure_active
        ):
            events["prolonged_eye_closure"] = (
                RiskLevel.HIGH,
                "Prolonged eye closure detected",
            )
        elif fatigue.state == FatigueState.HIGH_FATIGUE:
            events["high_fatigue"] = (RiskLevel.HIGH, "High fatigue indicators detected")

    if attention is not None and attention.tracking_valid:
        if attention.state == AttentionState.SUSTAINED_LOOKING_AWAY:
            events["sustained_looking_away"] = (
                RiskLevel.MODERATE,
                "Sustained looking away detected",
            )
        elif attention.state == AttentionState.REPEATED_HEAD_NODDING:
            events["repeated_head_nodding"] = (
                RiskLevel.MODERATE,
                "Repeated head nodding detected",
            )

    if activity is not None and activity.tracking_available and activity.observation_fresh:
        if activity.state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE:
            events["sustained_phone_usage"] = (
                RiskLevel.MODERATE,
                f"Sustained suspected phone activity ({activity.subtype.value})",
            )

    if len(events) >= 2 or (
        fusion.instantaneous_score is not None and fusion.instantaneous_score >= 75.0
    ):
        events["critical_risk"] = (
            RiskLevel.CRITICAL,
            "Multiple concurrent severe monitoring indicators",
        )
    return events


def _build_explanation(
    *,
    level: RiskLevel | None,
    fusion: FusionOutcome,
) -> tuple[str, tuple[str, ...]]:
    reasons: list[str] = []

    if fusion.availability in (
        MonitoringAvailability.CALIBRATING,
        MonitoringAvailability.INSUFFICIENT_DATA,
        MonitoringAvailability.MONITORING_UNAVAILABLE,
    ):
        reasons.extend(fusion.monitoring_integrity_conditions)
        if not reasons:
            reasons.append("No reliable driver tracking or baseline data available.")
        if fusion.availability == MonitoringAvailability.CALIBRATING:
            msg = f"Monitoring calibrating: {reasons[0]}."
        elif fusion.availability == MonitoringAvailability.INSUFFICIENT_DATA:
            msg = f"Insufficient monitoring data: {reasons[0]}."
        else:
            msg = "Monitoring unavailable: no reliable driver tracking."
        return msg, tuple(reasons)

    assert level is not None
    if fusion.applied_overrides:
        reasons.extend(fusion.applied_overrides)
    if fusion.interaction_adjustments:
        reasons.extend(fusion.interaction_adjustments)
    if fusion.dominant_factors:
        reasons.append(f"Dominant factors: {', '.join(fusion.dominant_factors)}")
    if fusion.availability == MonitoringAvailability.PARTIAL_MONITORING:
        reasons.append(
            f"Partial monitoring (unavailable: {', '.join(fusion.unavailable_components)})"
        )
        reasons.extend(fusion.monitoring_integrity_conditions)

    if not reasons:
        reasons.append("No elevated indicators detected during valid monitoring.")

    if level == RiskLevel.LOW and fusion.availability == MonitoringAvailability.AVAILABLE:
        msg = "Low observed risk: no elevated indicators detected during valid monitoring."
    elif level == RiskLevel.LOW:
        msg = (
            f"Partial monitoring (low observed lower bound; unavailable: "
            f"{', '.join(fusion.unavailable_components)})."
        )
    elif level == RiskLevel.CRITICAL:
        msg = f"Critical risk: {reasons[0]}."
    elif level == RiskLevel.HIGH:
        msg = f"High risk: {reasons[0]}."
    else:
        msg = f"Moderate risk: {reasons[0]}."

    return msg, tuple(dict.fromkeys(reasons))


class MultiSignalRiskEngine:
    """Deterministic, explainable heuristic risk fusion and temporal tracking engine."""

    def __init__(
        self,
        *,
        config: RiskConfig | None = None,
        settings: Settings | None = None,
        driver_id: str = "default",
    ) -> None:
        self.config = config or RiskConfig.from_settings(settings or default_settings)
        self.driver_id = driver_id
        self.session_id = uuid.uuid4().hex
        self._tracker = TemporalRiskTracker(self.config)

    def reset_session(
        self,
        driver_id: str | None = None,
        *,
        session_id: str | None = None,
    ) -> str:
        """Reset temporal risk history and bind the engine to session_id (or a new UUID)."""
        if driver_id is not None:
            self.driver_id = driver_id
        if session_id is not None and session_id.strip():
            self.session_id = session_id.strip()
        else:
            self.session_id = uuid.uuid4().hex
        self._tracker.reset()
        return self.session_id

    def assess(
        self,
        combined: CombinedMonitoringResult | None = None,
        *,
        fatigue: FatigueAssessment | None = None,
        attention: AttentionAssessment | None = None,
        phone_activity: PhoneActivityAssessment | None = None,
        object_detection: ObjectDetectionResult | None = None,
        driver_id: str | None = None,
        timestamp: float | None = None,
    ) -> RiskAssessment:
        """Evaluate combined or individual monitoring outputs into an explainable RiskAssessment."""
        t0 = time.monotonic()

        fat_res = combined.fatigue if combined is not None else fatigue
        att_res = combined.attention if combined is not None else attention
        act_res = combined.phone_activity if combined is not None else phone_activity
        obj_res = combined.object_detection if combined is not None else object_detection

        active_driver = driver_id or (combined.driver_id if combined is not None else self.driver_id)
        obs_ts = (
            timestamp
            if timestamp is not None
            else (combined.timestamp if combined is not None else time.monotonic())
        )

        fat_comp = score_fatigue_risk(fat_res, weight=self.config.weight_fatigue)
        att_comp = score_attention_risk(att_res, weight=self.config.weight_attention)
        phone_comp = score_phone_activity_risk(
            act_res,
            obj_res,
            weight=self.config.weight_phone_activity,
        )

        fusion = fuse_risk_components(
            config=self.config,
            fatigue=fat_res,
            attention=att_res,
            activity=act_res,
            fatigue_comp=fat_comp,
            attention_comp=att_comp,
            phone_comp=phone_comp,
        )

        if fusion.instantaneous_score is None:
            trend, dur, events = self._tracker.handle_unavailable(obs_ts)
            msg, reasons = _build_explanation(level=None, fusion=fusion)
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
            return RiskAssessment(
                driver_id=active_driver,
                session_id=self.session_id,
                timestamp=obs_ts,
                risk_score=None,
                is_partial_score=False,
                risk_level=None,
                availability=fusion.availability,
                fatigue_risk=fat_comp,
                attention_risk=att_comp,
                phone_activity_risk=phone_comp,
                unavailable_components=fusion.unavailable_components,
                applied_severity_overrides=(),
                interaction_adjustments=(),
                interaction_bonus=0.0,
                dominant_risk_factors=(),
                risk_trend=trend,
                current_level_duration_sec=dur,
                recent_risk_events=events,
                monitoring_integrity_conditions=fusion.monitoring_integrity_conditions,
                reasons=reasons,
                inference_ms=elapsed_ms,
                message=msg,
            )

        active_events = _extract_active_events(
            fatigue=fat_res,
            attention=att_res,
            activity=act_res,
            fusion=fusion,
        )
        score, level, trend, dur, events = self._tracker.update(
            now=obs_ts,
            instantaneous_score=fusion.instantaneous_score,
            has_immediate_override=fusion.has_immediate_override,
            active_events=active_events,
        )
        msg, reasons = _build_explanation(level=level, fusion=fusion)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)

        return RiskAssessment(
            driver_id=active_driver,
            session_id=self.session_id,
            timestamp=obs_ts,
            risk_score=score,
            is_partial_score=fusion.is_partial_score,
            risk_level=level,
            availability=fusion.availability,
            fatigue_risk=fat_comp,
            attention_risk=att_comp,
            phone_activity_risk=phone_comp,
            unavailable_components=fusion.unavailable_components,
            applied_severity_overrides=fusion.applied_overrides,
            interaction_adjustments=fusion.interaction_adjustments,
            interaction_bonus=fusion.interaction_bonus,
            dominant_risk_factors=fusion.dominant_factors,
            risk_trend=trend,
            current_level_duration_sec=dur,
            recent_risk_events=events,
            monitoring_integrity_conditions=fusion.monitoring_integrity_conditions,
            reasons=reasons,
            inference_ms=elapsed_ms,
            message=msg,
        )
