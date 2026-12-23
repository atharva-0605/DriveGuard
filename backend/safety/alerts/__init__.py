"""Intelligent safety alerts, audio notifications, rest tracking, and incident package."""

from backend.safety.alerts.audio import (
    AudioAlertService,
    AudioBackend,
    NullAudioBackend,
    WinsoundAudioBackend,
)
from backend.safety.alerts.config import AlertConfig
from backend.safety.alerts.incidents import SafetyIncidentTracker
from backend.safety.alerts.recommendations import build_alert_copy
from backend.safety.alerts.rest import RestRecommendationService
from backend.safety.alerts.service import IntelligentSafetyAlertService
from backend.safety.alerts.types import (
    AlertCategory,
    AlertEngineAssessment,
    AlertLifecycleState,
    AlertSeverity,
    AudioNotificationEvent,
    RestRecommendationSnapshot,
    RestRecommendationState,
    SafetyAlert,
    SafetyIncident,
)

__all__ = [
    "AlertCategory",
    "AlertConfig",
    "AlertEngineAssessment",
    "AlertLifecycleState",
    "AlertSeverity",
    "AudioAlertService",
    "AudioBackend",
    "AudioNotificationEvent",
    "IntelligentSafetyAlertService",
    "NullAudioBackend",
    "RestRecommendationService",
    "RestRecommendationSnapshot",
    "RestRecommendationState",
    "SafetyAlert",
    "SafetyIncident",
    "SafetyIncidentTracker",
    "WinsoundAudioBackend",
    "build_alert_copy",
]
