"""Database engine, declarative base, and ORM model exports."""

from backend.database.base import Base, ensure_utc, utc_now
from backend.database.engine import DatabaseManager
from backend.database.models import (
    AlertEventRecord,
    AlertEventType,
    AuthenticationSession,
    DriverProfileRecord,
    MonitoringSessionRecord,
    RestRecommendationRecord,
    RiskSnapshotRecord,
    SafetyIncidentRecord,
    SessionStatus,
    SnakeGameActivityRecord,
    UserAccount,
)

__all__ = [
    "AlertEventRecord",
    "AlertEventType",
    "AuthenticationSession",
    "Base",
    "DatabaseManager",
    "DriverProfileRecord",
    "MonitoringSessionRecord",
    "RestRecommendationRecord",
    "RiskSnapshotRecord",
    "SafetyIncidentRecord",
    "SessionStatus",
    "SnakeGameActivityRecord",
    "UserAccount",
    "ensure_utc",
    "utc_now",
]
