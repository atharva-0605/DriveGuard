"""Repository methods for Snake rest-break game activities."""

from datetime import datetime

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.database.base import utc_now
from backend.database.models.driver import DriverProfileRecord
from backend.database.models.monitoring import (
    RestRecommendationRecord,
    SnakeGameActivityRecord,
)


class SnakeGameRepository:
    """Data-access operations for user-owned parked Snake rest-break activities."""

    def create_activity(
        self,
        db: Session,
        *,
        activity_id: str,
        user_id: int,
        driver_pk: int,
        monitoring_session_id: str | None,
        rest_recommendation_id: int | None,
        parked_confirmed: bool,
        target_score: int,
        started_at: datetime,
    ) -> SnakeGameActivityRecord:
        now = utc_now()
        record = SnakeGameActivityRecord(
            id=activity_id,
            user_id=user_id,
            driver_id=driver_pk,
            monitoring_session_id=monitoring_session_id,
            rest_recommendation_id=rest_recommendation_id,
            parked_confirmed=parked_confirmed,
            verification_note="user_confirmed_parked",
            started_at=started_at,
            ended_at=None,
            duration_seconds=0.0,
            score=0,
            target_score=target_score,
            completion_status="active",
            created_at=now,
            updated_at=now,
        )
        db.add(record)
        db.flush()
        db.refresh(record)
        return record

    def get_owned_activity(
        self,
        db: Session,
        *,
        user_id: int,
        activity_id: str,
    ) -> SnakeGameActivityRecord | None:
        return db.scalar(
            select(SnakeGameActivityRecord).where(
                SnakeGameActivityRecord.id == activity_id,
                SnakeGameActivityRecord.user_id == user_id,
            )
        )

    def get_active_for_user(
        self,
        db: Session,
        *,
        user_id: int,
    ) -> list[SnakeGameActivityRecord]:
        return list(
            db.scalars(
                select(SnakeGameActivityRecord).where(
                    SnakeGameActivityRecord.user_id == user_id,
                    SnakeGameActivityRecord.completion_status == "active",
                )
            ).all()
        )

    def recover_stale_active_activities(self, db: Session) -> int:
        rows = list(
            db.scalars(
                select(SnakeGameActivityRecord).where(
                    SnakeGameActivityRecord.completion_status == "active"
                )
            ).all()
        )
        now = utc_now()
        for row in rows:
            row.completion_status = "abandoned"
            row.ended_at = now
            row.updated_at = now
        return len(rows)

    def find_latest_rest_recommendation_for_session(
        self,
        db: Session,
        *,
        session_id: str,
        driver_pk: int,
    ) -> RestRecommendationRecord | None:
        return db.scalar(
            select(RestRecommendationRecord)
            .where(
                RestRecommendationRecord.monitoring_session_id == session_id,
                RestRecommendationRecord.driver_id == driver_pk,
            )
            .order_by(desc(RestRecommendationRecord.id))
        )

    def list_for_user(
        self,
        db: Session,
        *,
        user_id: int,
        driver_identifier: str | None = None,
        limit: int = 20,
    ) -> list[tuple[SnakeGameActivityRecord, str, str]]:
        stmt = (
            select(
                SnakeGameActivityRecord,
                DriverProfileRecord.driver_identifier,
                DriverProfileRecord.display_name,
            )
            .join(DriverProfileRecord, SnakeGameActivityRecord.driver_id == DriverProfileRecord.id)
            .where(SnakeGameActivityRecord.user_id == user_id)
        )
        if driver_identifier:
            stmt = stmt.where(DriverProfileRecord.driver_identifier == driver_identifier)
        stmt = stmt.order_by(desc(SnakeGameActivityRecord.started_at)).limit(max(1, min(100, limit)))
        return [(row[0], row[1], row[2]) for row in db.execute(stmt).all()]
