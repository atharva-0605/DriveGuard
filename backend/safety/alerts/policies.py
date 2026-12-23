"""Deterministic policy mapping from RiskAssessment evidence to candidate alerts."""

from dataclasses import dataclass

from backend.safety.alerts.types import (
    AlertCategory,
    AlertSeverity,
    RestRecommendationSnapshot,
)
from backend.safety.risk.types import MonitoringAvailability, RiskAssessment, RiskLevel


@dataclass(frozen=True, slots=True)
class AlertCandidate:
    """Candidate safety or integrity condition derived from current risk evidence."""

    category: AlertCategory
    severity: AlertSeverity
    immediate: bool
    evidence: tuple[str, ...]
    is_integrity_alert: bool = False


def evaluate_alert_candidates(
    assessment: RiskAssessment,
    rest_snapshot: RestRecommendationSnapshot,
) -> dict[AlertCategory, AlertCandidate]:
    """Evaluate active safety and integrity alert candidates from RiskAssessment."""
    candidates: dict[AlertCategory, AlertCandidate] = {}

    integrity_set = set(assessment.monitoring_integrity_conditions)
    fat = assessment.fatigue_risk
    att = assessment.attention_risk
    phone = assessment.phone_activity_risk

    # 1. Monitoring integrity candidates (never framed as confirmed unsafe driving).
    driver_absent = (
        att.status_label == "driver_absent"
        or "Driver face absent from camera view" in integrity_set
    )
    if driver_absent:
        candidates[AlertCategory.DRIVER_NOT_VISIBLE] = AlertCandidate(
            category=AlertCategory.DRIVER_NOT_VISIBLE,
            severity=AlertSeverity.WARNING,
            immediate=False,
            evidence=("Driver face absent from camera view",),
            is_integrity_alert=True,
        )

    camera_unavailable = "Camera unavailable" in integrity_set
    if (
        assessment.availability == MonitoringAvailability.MONITORING_UNAVAILABLE
        and not driver_absent
    ) or camera_unavailable:
        candidates[AlertCategory.MONITORING_UNAVAILABLE] = AlertCandidate(
            category=AlertCategory.MONITORING_UNAVAILABLE,
            severity=AlertSeverity.WARNING,
            immediate=False,
            evidence=assessment.monitoring_integrity_conditions or ("Monitoring signals unavailable",),
            is_integrity_alert=True,
        )
    elif (
        assessment.availability == MonitoringAvailability.PARTIAL_MONITORING
        or "Multiple faces detected in frame" in integrity_set
    ):
        core_degraded = (
            "Multiple faces detected in frame" in integrity_set
            or not fat.available
            or not att.available
        )
        candidates[AlertCategory.MONITORING_DEGRADED] = AlertCandidate(
            category=AlertCategory.MONITORING_DEGRADED,
            severity=AlertSeverity.WARNING if core_degraded else AlertSeverity.INFO,
            immediate=False,
            evidence=assessment.monitoring_integrity_conditions
            or tuple(f"{c} unavailable" for c in assessment.unavailable_components),
            is_integrity_alert=True,
        )

    # If no valid monitoring evidence exists, do not generate unsafe driving alerts.
    if assessment.risk_level is None or assessment.availability not in (
        MonitoringAvailability.AVAILABLE,
        MonitoringAvailability.PARTIAL_MONITORING,
    ):
        return candidates

    # LOW risk produces no safety alerts during valid normal monitoring.
    if assessment.risk_level == RiskLevel.LOW:
        return candidates

    overrides_text = " | ".join(assessment.applied_severity_overrides).lower()

    # 2. Immediate & high-priority safety conditions.
    prolonged_eye = fat.available and (
        "prolonged eye closure" in overrides_text
        or any(
            "prolonged" in r.lower() and not r.lower().startswith("prior ")
            for r in fat.reasons
        )
    )
    if prolonged_eye:
        candidates[AlertCategory.PROLONGED_EYE_CLOSURE] = AlertCandidate(
            category=AlertCategory.PROLONGED_EYE_CLOSURE,
            severity=(
                AlertSeverity.CRITICAL
                if assessment.risk_level == RiskLevel.CRITICAL
                else AlertSeverity.HIGH
            ),
            immediate=True,
            evidence=fat.reasons or ("Prolonged eye closure active",),
        )

    multi_severe = (
        "multiple concurrent severe" in overrides_text
        or (
            assessment.risk_level == RiskLevel.CRITICAL
            and sum(
                1
                for cond in (
                    prolonged_eye or (fat.available and fat.status_label == "high_fatigue"),
                    att.available
                    and att.status_label in ("sustained_looking_away", "repeated_head_nodding"),
                    phone.available
                    and phone.fresh
                    and phone.status_label == "sustained_suspected_usage",
                )
                if cond
            )
            >= 2
        )
    )
    if multi_severe:
        candidates[AlertCategory.MULTIPLE_SEVERE_INDICATORS] = AlertCandidate(
            category=AlertCategory.MULTIPLE_SEVERE_INDICATORS,
            severity=AlertSeverity.CRITICAL,
            immediate=True,
            evidence=assessment.dominant_risk_factors or assessment.applied_severity_overrides,
        )

    if fat.available and (fat.status_label == "high_fatigue" or "high fatigue indicator" in overrides_text):
        if not prolonged_eye:
            candidates[AlertCategory.HIGH_FATIGUE] = AlertCandidate(
                category=AlertCategory.HIGH_FATIGUE,
                severity=(
                    AlertSeverity.CRITICAL
                    if assessment.risk_level == RiskLevel.CRITICAL
                    else AlertSeverity.HIGH
                ),
                immediate=(assessment.risk_level == RiskLevel.CRITICAL),
                evidence=fat.reasons or ("High fatigue assessment active",),
            )
    elif fat.available and fat.status_label == "elevated_fatigue":
        candidates[AlertCategory.ELEVATED_FATIGUE] = AlertCandidate(
            category=AlertCategory.ELEVATED_FATIGUE,
            severity=(
                AlertSeverity.HIGH
                if assessment.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
                else AlertSeverity.WARNING
            ),
            immediate=False,
            evidence=fat.reasons or ("Elevated fatigue indicators",),
        )

    if att.available and att.status_label == "repeated_head_nodding":
        candidates[AlertCategory.REPEATED_HEAD_NODDING] = AlertCandidate(
            category=AlertCategory.REPEATED_HEAD_NODDING,
            severity=(
                AlertSeverity.CRITICAL
                if assessment.risk_level == RiskLevel.CRITICAL
                else AlertSeverity.HIGH
                if assessment.risk_level == RiskLevel.HIGH
                else AlertSeverity.WARNING
            ),
            immediate=(assessment.risk_level == RiskLevel.CRITICAL),
            evidence=att.reasons or ("Repeated head nodding detected",),
        )

    if att.available and att.status_label == "sustained_looking_away":
        candidates[AlertCategory.SUSTAINED_LOOKING_AWAY] = AlertCandidate(
            category=AlertCategory.SUSTAINED_LOOKING_AWAY,
            severity=(
                AlertSeverity.CRITICAL
                if assessment.risk_level == RiskLevel.CRITICAL
                else AlertSeverity.HIGH
                if assessment.risk_level == RiskLevel.HIGH
                else AlertSeverity.WARNING
            ),
            immediate=(assessment.risk_level == RiskLevel.CRITICAL),
            evidence=att.reasons or ("Sustained looking away detected",),
        )

    # Never generate phone alerts solely from visible "phone_present" or stale YOLO observations.
    if phone.available and phone.fresh and phone.status_label == "sustained_suspected_usage":
        candidates[AlertCategory.SUSPECTED_PHONE_USAGE] = AlertCandidate(
            category=AlertCategory.SUSPECTED_PHONE_USAGE,
            severity=(
                AlertSeverity.CRITICAL
                if assessment.risk_level == RiskLevel.CRITICAL
                else AlertSeverity.HIGH
                if assessment.risk_level == RiskLevel.HIGH
                else AlertSeverity.WARNING
            ),
            immediate=(assessment.risk_level == RiskLevel.CRITICAL),
            evidence=phone.reasons or ("Sustained suspected phone usage",),
        )

    # Rest recommendation alert when active (CRITICAL & immediate on 15s unsafe intervention).
    if rest_snapshot.active or rest_snapshot.intervention_active:
        if rest_snapshot.intervention_active:
            rest_severity = AlertSeverity.CRITICAL
            rest_immediate = True
        elif assessment.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            rest_severity = AlertSeverity.HIGH
            rest_immediate = False
        else:
            rest_severity = AlertSeverity.WARNING
            rest_immediate = False
        candidates[AlertCategory.REST_RECOMMENDED] = AlertCandidate(
            category=AlertCategory.REST_RECOMMENDED,
            severity=rest_severity,
            immediate=rest_immediate,
            evidence=rest_snapshot.reasons or ("Persistent/recurring fatigue or unsafe driving observed",),
        )

    # Fallback if risk_level is MODERATE+ via combined mild signals without a specific label above.
    safety_count = sum(1 for c in candidates.values() if not c.is_integrity_alert)
    if safety_count == 0 and assessment.risk_level in (
        RiskLevel.MODERATE,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL,
    ):
        fallback = _pick_dominant_moderate_candidate(assessment)
        if fallback is not None:
            candidates[fallback.category] = fallback

    return candidates


def _pick_dominant_moderate_candidate(assessment: RiskAssessment) -> AlertCandidate | None:
    """Pick the highest-contributing valid safety component when combined score >= MODERATE."""
    sev = (
        AlertSeverity.CRITICAL
        if assessment.risk_level == RiskLevel.CRITICAL
        else AlertSeverity.HIGH
        if assessment.risk_level == RiskLevel.HIGH
        else AlertSeverity.WARNING
    )
    immediate = assessment.risk_level == RiskLevel.CRITICAL

    options: list[tuple[float, AlertCandidate]] = []
    if assessment.fatigue_risk.available and (assessment.fatigue_risk.raw_score or 0.0) >= 20.0:
        options.append(
            (
                assessment.fatigue_risk.weighted_contribution or 0.0,
                AlertCandidate(
                    category=AlertCategory.ELEVATED_FATIGUE,
                    severity=sev,
                    immediate=immediate,
                    evidence=assessment.fatigue_risk.reasons or ("Elevated fatigue score",),
                ),
            )
        )
    if assessment.attention_risk.available and (assessment.attention_risk.raw_score or 0.0) >= 20.0:
        options.append(
            (
                assessment.attention_risk.weighted_contribution or 0.0,
                AlertCandidate(
                    category=AlertCategory.SUSTAINED_LOOKING_AWAY,
                    severity=sev,
                    immediate=immediate,
                    evidence=assessment.attention_risk.reasons or ("Elevated attention deviation",),
                ),
            )
        )
    if (
        assessment.phone_activity_risk.available
        and assessment.phone_activity_risk.fresh
        and assessment.phone_activity_risk.status_label != "phone_present"
        and (assessment.phone_activity_risk.raw_score or 0.0) >= 25.0
    ):
        options.append(
            (
                assessment.phone_activity_risk.weighted_contribution or 0.0,
                AlertCandidate(
                    category=AlertCategory.SUSPECTED_PHONE_USAGE,
                    severity=sev,
                    immediate=immediate,
                    evidence=assessment.phone_activity_risk.reasons
                    or ("Elevated phone interaction evidence",),
                ),
            )
        )

    if not options:
        return None
    options.sort(key=lambda pair: pair[0], reverse=True)
    return options[0][1]
