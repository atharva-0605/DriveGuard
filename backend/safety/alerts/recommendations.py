"""Deterministic context-aware safety recommendations and alert wording."""

from backend.safety.alerts.types import AlertCategory, AlertSeverity
from backend.safety.risk.types import RiskAssessment

_CATEGORY_COPY: dict[AlertCategory, tuple[str, str, str]] = {
    AlertCategory.ELEVATED_FATIGUE: (
        "Elevated Fatigue Indicators",
        "Elevated fatigue indicators observed.",
        "Fatigue indicators detected. Consider taking a break at a safe location.",
    ),
    AlertCategory.PROLONGED_EYE_CLOSURE: (
        "Prolonged Eye Closure",
        "Sustained eye closure currently active.",
        "Severe fatigue indicators detected. Pull over safely as soon as possible and rest.",
    ),
    AlertCategory.HIGH_FATIGUE: (
        "High Fatigue Warning",
        "Persistent high fatigue indicators observed.",
        "Severe fatigue indicators detected. Pull over safely as soon as possible and rest.",
    ),
    AlertCategory.SUSTAINED_LOOKING_AWAY: (
        "Sustained Attention Deviation",
        "Sustained head deviation away from forward view detected.",
        "Attention deviation detected. Refocus on the road.",
    ),
    AlertCategory.REPEATED_HEAD_NODDING: (
        "Repeated Head Nodding",
        "Repeated downward head nodding detected.",
        "Repeated head nodding detected. Consider pulling over safely to rest.",
    ),
    AlertCategory.SUSPECTED_PHONE_USAGE: (
        "Suspected Phone Interaction",
        "Sustained suspected driver phone interaction near face.",
        "Possible phone interaction detected. Avoid using your phone while driving.",
    ),
    AlertCategory.MULTIPLE_SEVERE_INDICATORS: (
        "Multiple Severe Risk Indicators",
        "Multiple concurrent severe monitoring indicators detected.",
        "Multiple elevated risk indicators detected. Pull over safely when possible.",
    ),
    AlertCategory.DRIVER_NOT_VISIBLE: (
        "Driver Not Visible",
        "Driver face not consistently visible in camera view.",
        "Adjust seating or camera angle when stationary so monitoring can observe your face.",
    ),
    AlertCategory.MONITORING_DEGRADED: (
        "Partial Monitoring Coverage",
        "One or more monitoring components are currently unavailable.",
        "Monitoring coverage is partial. Do not rely solely on the prototype alerts.",
    ),
    AlertCategory.MONITORING_UNAVAILABLE: (
        "Monitoring Unavailable",
        "Driver monitoring signals are currently unavailable.",
        "Driver monitoring is unavailable. Do not rely on the monitoring system.",
    ),
    AlertCategory.REST_RECOMMENDED: (
        "Rest Break Recommended",
        "Persistent or recurring fatigue indicators suggest a rest stop.",
        "Extended fatigue pattern observed. Plan to stop safely and take a rest break.",
    ),
}


def build_alert_copy(
    category: AlertCategory,
    severity: AlertSeverity,
    assessment: RiskAssessment,
) -> tuple[str, str, str]:
    """Return deterministic (title, message, recommendation) for an alert category."""
    base_title, base_message, recommendation = _CATEGORY_COPY[category]

    if severity == AlertSeverity.CRITICAL and category in (
        AlertCategory.SUSTAINED_LOOKING_AWAY,
        AlertCategory.SUSPECTED_PHONE_USAGE,
        AlertCategory.REPEATED_HEAD_NODDING,
    ):
        recommendation = (
            "Multiple or critical safety risk indicators detected. "
            "Pull over safely when possible and refocus."
        )
    elif severity == AlertSeverity.CRITICAL and category == AlertCategory.REST_RECOMMENDED:
        base_title = "Critical Rest-Break Intervention"
        base_message = (
            "Continuous unsafe behaviour persisted for 15+ seconds."
        )
        recommendation = (
            "Pull over safely to a secure parked location immediately and take a rest break."
        )
    elif category == AlertCategory.MONITORING_DEGRADED and assessment.monitoring_integrity_conditions:
        cond = assessment.monitoring_integrity_conditions[0]
        base_message = f"Partial monitoring: {cond}."

    if assessment.risk_score is not None and not category.value.startswith("monitoring"):
        message = f"{base_message} (Risk {assessment.risk_score:.0f}/100)"
    else:
        message = base_message

    return base_title, message, recommendation
