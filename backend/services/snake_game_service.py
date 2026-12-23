"""Persistence and lifecycle service for parked rest-break Snake activities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import time
import uuid

from backend.database.base import ensure_utc, utc_now
from backend.database.engine import DatabaseManager
from backend.database.models.driver import DriverProfileRecord
from backend.database.repositories.driver_repo import DriverRepository
from backend.database.repositories.game_repo import SnakeGameRepository
from backend.database.repositories.monitoring_repo import MonitoringRepository
from backend.services.driver_profile_service import DriverProfileNotFoundError
from backend.services.monitoring_session_service import SessionConflictError
from backend.vision.authentication.storage import validate_driver_id

ALLOWED_TERMINAL_STATUSES = ("completed", "cancelled", "abandoned")
TARGET_SNAKE_SCORE = 10


class GameActivityError(RuntimeError):
    """Base error for parked rest-break Snake game operations."""


@dataclass(frozen=True, slots=True)
class SnakeGameActivityView:
    """Serialized rest-break Snake game activity view."""

    id: str
    user_id: int
    driver_identifier: str
    display_name: str
    monitoring_session_id: str | None
    rest_recommendation_id: int | None
    parked_confirmed: bool
    verification_note: str
    started_at: datetime
    ended_at: datetime | None
    duration_seconds: float
    score: int
    target_score: int
    completion_status: str


class SnakeGameService:
    """Manages ownership-verified, non-driving Snake game persistence without altering safety state."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        game_repo: SnakeGameRepository | None = None,
        driver_repo: DriverRepository | None = None,
        monitoring_repo: MonitoringRepository | None = None,
    ) -> None:
        self._db = db
        self._repo = game_repo or SnakeGameRepository()
        self._driver_repo = driver_repo or DriverRepository()
        self._monitoring_repo = monitoring_repo or MonitoringRepository()

    def recover_stale_activities(self) -> int:
        """Mark any unclosed active game records as abandoned on backend startup."""
        with self._db.session_scope() as db:
            return self._repo.recover_stale_active_activities(db)

    def start_activity(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        parked_confirmed: bool,
        related_session_id: str | None = None,
        target_score: int = TARGET_SNAKE_SCORE,
        abandon_stale_active: bool = False,
    ) -> SnakeGameActivityView:
        """Create a persisted rest-break Snake game record after explicit parked confirmation."""
        if not parked_confirmed:
            raise ValueError(
                "Explicit confirmation that the vehicle is safely parked is required before starting."
            )
        if target_score < 1 or target_score > 20:
            raise ValueError("target_score must be between 1 and 20.")

        safe_driver = validate_driver_id(driver_identifier)
        activity_id = f"game_{uuid.uuid4().hex[:20]}"
        started_utc = utc_now()

        with self._db.session_scope() as db:
            driver = self._driver_repo.get_owned_by_identifier(
                db, user_id=user_id, driver_identifier=safe_driver
            )
            if driver is None:
                raise DriverProfileNotFoundError(
                    f"Driver profile '{safe_driver}' was not found for this account."
                )

            existing_active = self._repo.get_active_for_user(db, user_id=user_id)
            if existing_active:
                if abandon_stale_active:
                    now_ts = utc_now()
                    for stale in existing_active:
                        stale.completion_status = "abandoned"
                        stale.ended_at = now_ts
                        stale.updated_at = now_ts
                else:
                    raise SessionConflictError(
                        f"An active rest-break game '{existing_active[0].id}' is already in progress."
                    )

            linked_session_id: str | None = None
            linked_rest_id: int | None = None
            if related_session_id:
                sess = self._monitoring_repo.get_owned_session(
                    db, user_id=user_id, session_id=related_session_id
                )
                if sess is not None and sess.driver_id == driver.id:
                    linked_session_id = sess.id
                    rest_rec = self._repo.find_latest_rest_recommendation_for_session(
                        db, session_id=sess.id, driver_pk=driver.id
                    )
                    if rest_rec is not None:
                        linked_rest_id = rest_rec.id

            rec = self._repo.create_activity(
                db,
                activity_id=activity_id,
                user_id=user_id,
                driver_pk=driver.id,
                monitoring_session_id=linked_session_id,
                rest_recommendation_id=linked_rest_id,
                parked_confirmed=True,
                target_score=target_score,
                started_at=started_utc,
            )
            return SnakeGameActivityView(
                id=rec.id,
                user_id=rec.user_id,
                driver_identifier=driver.driver_identifier,
                display_name=driver.display_name,
                monitoring_session_id=rec.monitoring_session_id,
                rest_recommendation_id=rec.rest_recommendation_id,
                parked_confirmed=rec.parked_confirmed,
                verification_note=rec.verification_note,
                started_at=ensure_utc(rec.started_at) or started_utc,
                ended_at=None,
                duration_seconds=rec.duration_seconds,
                score=rec.score,
                target_score=rec.target_score,
                completion_status=rec.completion_status,
            )

    def finish_activity(
        self,
        *,
        user_id: int,
        activity_id: str,
        score: int,
        completion_status: str,
        duration_seconds: float | None = None,
    ) -> SnakeGameActivityView:
        """Finalize an active game record cleanly without duplicate completion."""
        status_clean = completion_status.strip().lower()
        if status_clean not in ALLOWED_TERMINAL_STATUSES:
            raise ValueError(
                f"completion_status must be one of {ALLOWED_TERMINAL_STATUSES}, got {completion_status!r}."
            )

        with self._db.session_scope() as db:
            rec = self._repo.get_owned_activity(db, user_id=user_id, activity_id=activity_id)
            if rec is None:
                raise DriverProfileNotFoundError(
                    f"Game activity '{activity_id}' was not found for this account."
                )

            if rec.completion_status != "active":
                raise SessionConflictError(
                    f"Game activity '{activity_id}' is already finalized with status '{rec.completion_status}'."
                )

            if score < 0 or score > rec.target_score:
                raise ValueError(
                    f"Score must be between 0 and target_score ({rec.target_score}), got {score}."
                )
            if status_clean == "completed" and score < rec.target_score:
                raise ValueError(
                    f"Cannot mark activity completed with score {score} < target_score {rec.target_score}."
                )

            ended_utc = utc_now()
            started_utc = ensure_utc(rec.started_at) or ended_utc
            computed_dur = (
                max(0.0, float(duration_seconds))
                if duration_seconds is not None
                else max(0.0, (ended_utc - started_utc).total_seconds())
            )

            rec.score = int(score)
            rec.completion_status = status_clean
            rec.ended_at = ended_utc
            rec.duration_seconds = round(computed_dur, 2)
            rec.updated_at = ended_utc

            drv_rec = db.get(DriverProfileRecord, rec.driver_id)
            return SnakeGameActivityView(
                id=rec.id,
                user_id=rec.user_id,
                driver_identifier=drv_rec.driver_identifier if drv_rec else "unknown",
                display_name=drv_rec.display_name if drv_rec else "Unknown",
                monitoring_session_id=rec.monitoring_session_id,
                rest_recommendation_id=rec.rest_recommendation_id,
                parked_confirmed=rec.parked_confirmed,
                verification_note=rec.verification_note,
                started_at=started_utc,
                ended_at=ended_utc,
                duration_seconds=rec.duration_seconds,
                score=rec.score,
                target_score=rec.target_score,
                completion_status=rec.completion_status,
            )

    def list_activities(
        self,
        *,
        user_id: int,
        driver_identifier: str | None = None,
        limit: int = 20,
    ) -> list[SnakeGameActivityView]:
        """List recent rest-break Snake activities owned by user_id."""
        safe_drv = validate_driver_id(driver_identifier) if driver_identifier else None
        with self._db.session_scope() as db:
            rows = self._repo.list_for_user(
                db,
                user_id=user_id,
                driver_identifier=safe_drv,
                limit=limit,
            )
            return [
                SnakeGameActivityView(
                    id=rec.id,
                    user_id=rec.user_id,
                    driver_identifier=drv_id,
                    display_name=disp_name,
                    monitoring_session_id=rec.monitoring_session_id,
                    rest_recommendation_id=rec.rest_recommendation_id,
                    parked_confirmed=rec.parked_confirmed,
                    verification_note=rec.verification_note,
                    started_at=ensure_utc(rec.started_at) or rec.started_at,
                    ended_at=ensure_utc(rec.ended_at),
                    duration_seconds=rec.duration_seconds,
                    score=rec.score,
                    target_score=rec.target_score,
                    completion_status=rec.completion_status,
                )
                for rec, drv_id, disp_name in rows
            ]
