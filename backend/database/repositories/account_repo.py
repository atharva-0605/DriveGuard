"""Repository methods for UserAccount and AuthenticationSession records."""

from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.database.base import utc_now
from backend.database.models.account import AuthenticationSession, UserAccount


class AccountRepository:
    """Data-access helpers for local application accounts and hashed token sessions."""

    def get_user_by_id(self, db: Session, user_id: int) -> UserAccount | None:
        return db.get(UserAccount, user_id)

    def get_user_by_email(self, db: Session, normalized_email: str) -> UserAccount | None:
        stmt = select(UserAccount).where(UserAccount.email == normalized_email)
        return db.scalar(stmt)

    def create_user(
        self,
        db: Session,
        *,
        full_name: str,
        normalized_email: str,
        password_hash: str,
    ) -> UserAccount:
        now = utc_now()
        user = UserAccount(
            full_name=full_name,
            email=normalized_email,
            password_hash=password_hash,
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        db.add(user)
        db.flush()
        db.refresh(user)
        return user

    def create_auth_session(
        self,
        db: Session,
        *,
        user_id: int,
        token_hash: str,
        expires_at: datetime,
    ) -> AuthenticationSession:
        now = utc_now()
        session = AuthenticationSession(
            user_id=user_id,
            token_hash=token_hash,
            created_at=now,
            expires_at=expires_at,
            last_used_at=now,
            revoked_at=None,
        )
        db.add(session)
        db.flush()
        db.refresh(session)
        return session

    def get_auth_session_by_hash(
        self, db: Session, token_hash: str
    ) -> AuthenticationSession | None:
        stmt = select(AuthenticationSession).where(
            AuthenticationSession.token_hash == token_hash
        )
        return db.scalar(stmt)

    def revoke_session_by_hash(
        self, db: Session, token_hash: str, *, revoked_at: datetime | None = None
    ) -> bool:
        ts = revoked_at or utc_now()
        stmt = (
            update(AuthenticationSession)
            .where(
                AuthenticationSession.token_hash == token_hash,
                AuthenticationSession.revoked_at.is_(None),
            )
            .values(revoked_at=ts)
        )
        result = db.execute(stmt)
        return int(result.rowcount or 0) > 0

    def revoke_all_user_sessions(
        self, db: Session, user_id: int, *, revoked_at: datetime | None = None
    ) -> int:
        ts = revoked_at or utc_now()
        stmt = (
            update(AuthenticationSession)
            .where(
                AuthenticationSession.user_id == user_id,
                AuthenticationSession.revoked_at.is_(None),
            )
            .values(revoked_at=ts)
        )
        result = db.execute(stmt)
        return int(result.rowcount or 0)
