"""Independent 0-100 risk component scorers for fatigue, attention, and phone activity."""

from backend.safety.risk.types import ComponentRiskScore
from backend.vision.activity.types import (
    PhoneActivityAssessment,
    PhoneActivityState,
    PhoneActivitySubtype,
)
from backend.vision.attention.types import AttentionAssessment, AttentionState
from backend.vision.fatigue.types import FatigueAssessment, FatigueState
from backend.vision.object_detection.types import DetectionStatus, ObjectDetectionResult


def _clamp_100(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 2)


def score_fatigue_risk(
    fatigue: FatigueAssessment | None,
    *,
    weight: float,
) -> ComponentRiskScore:
    """Score normalized 0-100 fatigue risk from FatigueAssessment without duplicating detection."""
    if fatigue is None:
        return ComponentRiskScore(
            name="fatigue",
            available=False,
            fresh=False,
            raw_score=None,
            weight=weight,
            weighted_contribution=None,
            status_label="unavailable",
            reasons=("Fatigue monitoring output unavailable.",),
        )

    if fatigue.state in (
        FatigueState.CALIBRATING,
        FatigueState.INSUFFICIENT_DATA,
        FatigueState.TRACKING_UNAVAILABLE,
    ) or not fatigue.tracking_valid:
        return ComponentRiskScore(
            name="fatigue",
            available=False,
            fresh=(fatigue.state != FatigueState.TRACKING_UNAVAILABLE),
            raw_score=None,
            weight=weight,
            weighted_contribution=None,
            status_label=fatigue.state.value,
            reasons=fatigue.contributing_reasons or (fatigue.message,),
        )

    if fatigue.perclos and fatigue.perclos.sufficient_data:
        perclos_val = (
            min(fatigue.perclos.value, fatigue.perclos.recent_value)
            if fatigue.perclos.recent_value is not None
            else fatigue.perclos.value
        )
    else:
        perclos_val = 0.0
    eye = fatigue.eye_metrics
    yawn = fatigue.yawn_metrics
    yawns_win = yawn.yawns_in_window if yawn else 0
    yawns_recent = bool(yawn and (yawn.is_yawning or yawn.valid_quiet_since_yawn_sec < 15.0))
    prior_closure_recent = bool(
        eye is not None
        and (
            eye.prolonged_closure_active
            or (
                eye.recent_prolonged_closure_count >= 1
                and eye.valid_open_since_prolonged_sec < (2.5 if eye.recent_prolonged_closure_count <= 1 else 6.0)
            )
        )
    )

    if fatigue.state == FatigueState.NORMAL:
        score = min(12.0, perclos_val * 40.0)
        reasons = ("Fatigue indicators within normal baseline.",)
    elif fatigue.state == FatigueState.ELEVATED_FATIGUE:
        score = 38.0 + min(18.0, perclos_val * 45.0)
        if yawns_win >= 2 and yawns_recent:
            score += 5.0
        if prior_closure_recent:
            score += 6.0
        reasons = fatigue.contributing_reasons or (fatigue.message,)
    else:  # FatigueState.HIGH_FATIGUE
        if eye is not None and eye.prolonged_closure_active:
            score = 70.0 + min(25.0, max(0.0, eye.current_closure_duration_sec - 1.2) * 12.0)
        else:
            score = 60.0 + min(28.0, max(0.0, perclos_val - 0.30) * 65.0 + min(8.0, yawns_win * 2.0))
        reasons = fatigue.contributing_reasons or (fatigue.message,)

    raw = _clamp_100(score)
    return ComponentRiskScore(
        name="fatigue",
        available=True,
        fresh=True,
        raw_score=raw,
        weight=weight,
        weighted_contribution=round(raw * weight, 3),
        status_label=fatigue.state.value,
        reasons=reasons,
    )


def score_attention_risk(
    attention: AttentionAssessment | None,
    *,
    weight: float,
) -> ComponentRiskScore:
    """Score normalized 0-100 attention risk from AttentionAssessment."""
    if attention is None:
        return ComponentRiskScore(
            name="attention",
            available=False,
            fresh=False,
            raw_score=None,
            weight=weight,
            weighted_contribution=None,
            status_label="unavailable",
            reasons=("Attention monitoring output unavailable.",),
        )

    if attention.state in (
        AttentionState.CALIBRATING,
        AttentionState.INSUFFICIENT_DATA,
        AttentionState.TRACKING_UNAVAILABLE,
        AttentionState.DRIVER_ABSENT,
    ) or not attention.tracking_valid:
        return ComponentRiskScore(
            name="attention",
            available=False,
            fresh=(attention.state not in (AttentionState.TRACKING_UNAVAILABLE, AttentionState.DRIVER_ABSENT)),
            raw_score=None,
            weight=weight,
            weighted_contribution=None,
            status_label=attention.state.value,
            reasons=attention.contributing_reasons or (attention.message,),
        )

    away_sec = (
        attention.directional_metrics.current_looking_away_sec
        if attention.directional_metrics is not None
        else 0.0
    )
    nods_win = attention.nod_metrics.nods_in_window if attention.nod_metrics is not None else 0

    if attention.state == AttentionState.ATTENTIVE:
        score = 4.0 if nods_win == 1 else 0.0
        reasons = ("Forward attention aligned with baseline.",)
    elif attention.state == AttentionState.LOOKING_AWAY:
        score = 15.0 + min(15.0, away_sec * 7.5)
        reasons = attention.contributing_reasons or (attention.message,)
    elif attention.state == AttentionState.SUSTAINED_LOOKING_AWAY:
        score = 48.0 + min(32.0, max(0.0, away_sec - 2.0) * 10.0)
        reasons = attention.contributing_reasons or (attention.message,)
    else:  # AttentionState.REPEATED_HEAD_NODDING
        score = 45.0 + min(30.0, max(0, nods_win - 1) * 12.0)
        if attention.directional_metrics is not None and attention.directional_metrics.looking_away_active:
            score += 8.0
        reasons = attention.contributing_reasons or (attention.message,)

    raw = _clamp_100(score)
    return ComponentRiskScore(
        name="attention",
        available=True,
        fresh=True,
        raw_score=raw,
        weight=weight,
        weighted_contribution=round(raw * weight, 3),
        status_label=attention.state.value,
        reasons=reasons,
    )


def score_phone_activity_risk(
    activity: PhoneActivityAssessment | None,
    object_detection: ObjectDetectionResult | None,
    *,
    weight: float,
) -> ComponentRiskScore:
    """Score normalized 0-100 phone activity risk without treating presence as usage."""
    if activity is None:
        fresh = (
            object_detection is not None
            and object_detection.available
            and object_detection.status not in (DetectionStatus.UNAVAILABLE, DetectionStatus.STALE)
        )
        return ComponentRiskScore(
            name="phone_activity",
            available=False,
            fresh=fresh,
            raw_score=None,
            weight=weight,
            weighted_contribution=None,
            status_label="unavailable",
            reasons=("Phone activity estimation unavailable or disabled.",),
        )

    if (
        activity.state in (PhoneActivityState.INSUFFICIENT_EVIDENCE, PhoneActivityState.TRACKING_UNAVAILABLE)
        or not activity.observation_fresh
        or not activity.tracking_available
    ):
        return ComponentRiskScore(
            name="phone_activity",
            available=False,
            fresh=activity.observation_fresh,
            raw_score=None,
            weight=weight,
            weighted_contribution=None,
            status_label=activity.state.value,
            reasons=activity.reasons or (activity.message,),
        )

    if activity.state == PhoneActivityState.NO_PHONE_DETECTED:
        raw = 0.0
        reasons: tuple[str, ...] = ("No mobile phone detected.",)
    elif activity.state == PhoneActivityState.PHONE_PRESENT:
        # Simple phone presence or unconfirmed stationary phone must not independently inflate risk.
        raw = 0.0
        reasons = activity.reasons or ("Phone visible without suspected driver interaction.",)
    elif activity.state == PhoneActivityState.POSSIBLE_PHONE_USAGE:
        raw = _clamp_100(32.0 + min(16.0, activity.heuristic_evidence_score * 16.0))
        reasons = activity.reasons or (activity.message,)
    else:  # PhoneActivityState.SUSTAINED_SUSPECTED_USAGE
        subtype_bonus = 8.0 if activity.subtype == PhoneActivitySubtype.NEAR_EAR else 4.0
        recurrence_bonus = min(10.0, max(0, activity.activities_in_window - 1) * 5.0)
        duration_bonus = min(24.0, max(0.0, activity.current_activity_duration_sec - 3.0) * 6.0)
        raw = _clamp_100(56.0 + subtype_bonus + recurrence_bonus + duration_bonus)
        reasons = activity.reasons or (activity.message,)

    return ComponentRiskScore(
        name="phone_activity",
        available=True,
        fresh=True,
        raw_score=raw,
        weight=weight,
        weighted_contribution=round(raw * weight, 3),
        status_label=activity.state.value,
        reasons=reasons,
    )
