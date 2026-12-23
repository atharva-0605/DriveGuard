"""Deterministic multi-signal risk fusion, severity overrides, and partial-monitoring logic."""

from dataclasses import dataclass

from backend.safety.risk.config import RiskConfig
from backend.safety.risk.types import ComponentRiskScore, MonitoringAvailability
from backend.vision.activity.types import PhoneActivityAssessment, PhoneActivityState
from backend.vision.attention.types import AttentionAssessment, AttentionState, PresenceStatus
from backend.vision.fatigue.types import FatigueAssessment, FatigueState


@dataclass(frozen=True, slots=True)
class FusionOutcome:
    """Instantaneous fused risk score and diagnostic breakdown before temporal smoothing."""

    availability: MonitoringAvailability
    is_partial_score: bool
    base_score: float | None
    instantaneous_score: float | None
    unavailable_components: tuple[str, ...]
    applied_overrides: tuple[str, ...]
    interaction_adjustments: tuple[str, ...]
    interaction_bonus: float
    monitoring_integrity_conditions: tuple[str, ...]
    dominant_factors: tuple[str, ...]
    has_immediate_override: bool


def _collect_integrity_conditions(
    fatigue: FatigueAssessment | None,
    attention: AttentionAssessment | None,
    phone_comp: ComponentRiskScore,
) -> tuple[str, ...]:
    conditions: list[str] = []
    if fatigue is not None:
        if fatigue.state == FatigueState.CALIBRATING:
            conditions.append("Fatigue calibration in progress")
        elif fatigue.state == FatigueState.INSUFFICIENT_DATA:
            conditions.append("Fatigue baseline incomplete")
        elif fatigue.state == FatigueState.TRACKING_UNAVAILABLE:
            conditions.append("Facial landmark tracking unavailable for fatigue")

    if attention is not None:
        if attention.presence_metrics is not None:
            pstat = attention.presence_metrics.status
            if pstat == PresenceStatus.DRIVER_ABSENT:
                conditions.append("Driver face absent from camera view")
            elif pstat == PresenceStatus.MULTIPLE_FACES:
                conditions.append("Multiple faces detected in frame")
            elif pstat == PresenceStatus.CAMERA_UNAVAILABLE:
                conditions.append("Camera unavailable")
        if attention.state == AttentionState.CALIBRATING:
            conditions.append("Attention calibration in progress")
        elif attention.state == AttentionState.INSUFFICIENT_DATA:
            conditions.append("Attention baseline incomplete")
        elif attention.state == AttentionState.TRACKING_UNAVAILABLE and not any(
            "Multiple faces" in c or "Camera" in c for c in conditions
        ):
            conditions.append("Facial tracking unavailable for attention")

    if not phone_comp.available:
        if not phone_comp.fresh:
            conditions.append("Phone activity evidence unavailable or stale")
        else:
            conditions.append("Phone activity tracking unavailable")

    # Preserve order while deduplicating
    return tuple(dict.fromkeys(conditions))


def fuse_risk_components(
    *,
    config: RiskConfig,
    fatigue: FatigueAssessment | None,
    attention: AttentionAssessment | None,
    activity: PhoneActivityAssessment | None,
    fatigue_comp: ComponentRiskScore,
    attention_comp: ComponentRiskScore,
    phone_comp: ComponentRiskScore,
) -> FusionOutcome:
    """Combine available components with severity floors and bounded interaction bonuses."""
    components = (fatigue_comp, attention_comp, phone_comp)
    available_comps = [c for c in components if c.available and c.raw_score is not None]
    unavailable_names = tuple(c.name for c in components if not c.available)
    integrity = _collect_integrity_conditions(fatigue, attention, phone_comp)

    if not available_comps:
        labels = {c.status_label for c in components}
        if "calibrating" in labels:
            availability = MonitoringAvailability.CALIBRATING
        elif "insufficient_data" in labels:
            availability = MonitoringAvailability.INSUFFICIENT_DATA
        else:
            availability = MonitoringAvailability.MONITORING_UNAVAILABLE
        return FusionOutcome(
            availability=availability,
            is_partial_score=False,
            base_score=None,
            instantaneous_score=None,
            unavailable_components=unavailable_names,
            applied_overrides=(),
            interaction_adjustments=(),
            interaction_bonus=0.0,
            monitoring_integrity_conditions=integrity,
            dominant_factors=(),
            has_immediate_override=False,
        )

    is_partial = len(unavailable_names) > 0
    availability = (
        MonitoringAvailability.PARTIAL_MONITORING
        if is_partial
        else MonitoringAvailability.AVAILABLE
    )

    # Observed-risk lower bound when partial: never silently renormalize remaining weights.
    base_score = round(sum(c.weighted_contribution or 0.0 for c in available_comps), 2)

    overrides: list[str] = []
    floors: list[float] = []
    severe_signals: list[str] = []
    immediate_override = False

    fat_elevated = fatigue_comp.available and fatigue is not None and fatigue.state in (
        FatigueState.ELEVATED_FATIGUE,
        FatigueState.HIGH_FATIGUE,
    )
    fat_high = fatigue_comp.available and fatigue is not None and fatigue.state == FatigueState.HIGH_FATIGUE
    prolonged_active = (
        fat_high
        and fatigue is not None
        and fatigue.eye_metrics is not None
        and fatigue.eye_metrics.prolonged_closure_active
    )

    att_sustained_away = (
        attention_comp.available
        and attention is not None
        and attention.state == AttentionState.SUSTAINED_LOOKING_AWAY
    )
    att_nodding = (
        attention_comp.available
        and attention is not None
        and attention.state == AttentionState.REPEATED_HEAD_NODDING
    )
    att_severe = att_sustained_away or att_nodding

    phone_sustained = (
        phone_comp.available
        and activity is not None
        and activity.state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE
    )

    if prolonged_active:
        floors.append(config.prolonged_closure_floor)
        overrides.append("Prolonged eye closure floor (HIGH)")
        severe_signals.append("prolonged_eye_closure")
        immediate_override = True
    elif fat_high:
        floors.append(config.high_fatigue_floor)
        overrides.append("High fatigue indicator floor (HIGH)")
        severe_signals.append("high_fatigue")

    if att_sustained_away:
        floors.append(config.sustained_looking_away_floor)
        overrides.append("Sustained looking-away floor (MODERATE)")
        severe_signals.append("sustained_looking_away")
    if att_nodding:
        floors.append(config.repeated_nodding_floor)
        overrides.append("Repeated head nodding floor (MODERATE)")
        severe_signals.append("repeated_head_nodding")

    if phone_sustained:
        floors.append(config.sustained_phone_floor)
        overrides.append("Sustained suspected phone usage floor (MODERATE)")
        severe_signals.append("sustained_phone_usage")

    if len(severe_signals) >= 2:
        floors.append(config.concurrent_severe_floor)
        overrides.append("Multiple concurrent severe indicators floor (CRITICAL)")
        immediate_override = True

    # Interaction adjustments (bounded; avoid double counting head orientation/nodding).
    interactions: list[str] = []
    bonus = 0.0
    if fat_elevated and att_severe:
        bonus += config.fatigue_attention_interaction_bonus
        interactions.append("Fatigue + sustained attention/nodding interaction")
    if fat_elevated and phone_sustained:
        bonus += config.fatigue_phone_interaction_bonus
        interactions.append("Fatigue + sustained suspected phone usage interaction")
    if att_severe and phone_sustained:
        bonus += config.attention_phone_interaction_bonus
        interactions.append("Sustained attention deviation + sustained phone usage interaction")

    bonus = round(min(config.max_interaction_bonus, bonus), 2)
    max_floor = max(floors) if floors else 0.0
    fused = max(base_score + bonus, max_floor)
    clamped = round(max(0.0, min(100.0, fused)), 2)

    ranked = sorted(
        (c for c in available_comps if (c.raw_score or 0.0) >= 15.0),
        key=lambda c: (c.weighted_contribution or 0.0, c.raw_score or 0.0),
        reverse=True,
    )
    dominant = tuple(f"{c.name} ({c.status_label}, {c.raw_score:.0f}/100)" for c in ranked)

    return FusionOutcome(
        availability=availability,
        is_partial_score=is_partial,
        base_score=base_score,
        instantaneous_score=clamped,
        unavailable_components=unavailable_names,
        applied_overrides=tuple(overrides),
        interaction_adjustments=tuple(interactions),
        interaction_bonus=bonus,
        monitoring_integrity_conditions=integrity,
        dominant_factors=dominant,
        has_immediate_override=immediate_override,
    )
