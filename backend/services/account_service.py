"""Account registration, Argon2id login, opaque session tokens, and password management."""

from dataclasses import dataclass
from datetime import datetime, timedelta

from backend.app.core.config import Settings, settings as default_settings
from backend.database.base import ensure_utc, utc_now
from backend.database.engine import DatabaseManager
from backend.database.repositories.account_repo import AccountRepository
from backend.security import (
    LoginAttemptTracker,
    SecurityValidationError,
    generate_opaque_token,
    hash_password,
    hash_token,
    normalize_and_validate_email,
    validate_password,
    verify_password,
)


class AccountServiceError(RuntimeError):
    """Base error raised by AccountAuthenticationService."""


class DuplicateEmailError(AccountServiceError):
    """Raised when attempting to register an already-used email address."""


class InvalidCredentialsError(AccountServiceError):
    """Raised with generic messaging when email/password verification fails."""


class AccountLockedError(AccountServiceError):
    """Raised when temporary login throttling blocks repeated failed attempts."""


class InactiveAccountError(AccountServiceError):
    """Raised when an account is inactive."""


class InvalidSessionTokenError(AccountServiceError):
    """Raised when an authentication token is missing, unknown, expired, or revoked."""


@dataclass(frozen=True, slots=True)
class UserAccountSummary:
    """Public-safe account view never exposing password_hash."""

    id: int
    full_name: str
    email: str
    is_active: bool
    created_at: datetime
    updated_at: datetime
    last_login_at: datetime | None


@dataclass(frozen=True, slots=True)
class AuthLoginResult:
    """Login response carrying a raw opaque token once to the immediate caller."""

    user: UserAccountSummary
    token: str
    session_id: int
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class AuthSessionValidationResult:
    """Validated account-session state."""

    user: UserAccountSummary
    session_id: int
    expires_at: datetime
    last_used_at: datetime | None


def _to_summary(user) -> UserAccountSummary:
    return UserAccountSummary(
        id=user.id,
        full_name=user.full_name,
        email=user.email,
        is_active=user.is_active,
        created_at=ensure_utc(user.created_at) or user.created_at,
        updated_at=ensure_utc(user.updated_at) or user.updated_at,
        last_login_at=ensure_utc(user.last_login_at),
    )


class AccountAuthenticationService:
    """Framework-independent account authentication and token lifecycle service."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        settings: Settings | None = None,
        repo: AccountRepository | None = None,
        attempt_tracker: LoginAttemptTracker | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or default_settings
        self._repo = repo or AccountRepository()
        self._tracker = attempt_tracker or LoginAttemptTracker(
            max_failed_attempts=self._settings.auth_max_failed_attempts,
            lockout_seconds=self._settings.auth_lockout_seconds,
        )

    def register(
        self,
        *,
        full_name: str,
        email: str,
        password: str,
    ) -> UserAccountSummary:
        """Create a new local application account with Argon2id password hashing."""
        clean_name = full_name.strip()
        if len(clean_name) < 2 or len(clean_name) > 120:
            raise SecurityValidationError("Full name must be between 2 and 120 characters.")
        normalized_email = normalize_and_validate_email(email)
        validate_password(
            password,
            min_length=self._settings.auth_min_password_length,
            max_length=self._settings.auth_max_password_length,
        )
        pw_hash = hash_password(password)

        with self._db.session_scope() as db:
            if self._repo.get_user_by_email(db, normalized_email) is not None:
                raise DuplicateEmailError("An account with this email already exists.")
            user = self._repo.create_user(
                db,
                full_name=clean_name,
                normalized_email=normalized_email,
                password_hash=pw_hash,
            )
            return _to_summary(user)

    def login(self, *, email: str, password: str) -> AuthLoginResult:
        """Verify credentials, enforce throttling/active checks, and issue an opaque session."""
        try:
            normalized_email = normalize_and_validate_email(email)
        except SecurityValidationError as exc:
            raise InvalidCredentialsError("Invalid email or password.") from exc

        allowed, retry_after = self._tracker.check_allowed(normalized_email)
        if not allowed:
            raise AccountLockedError(
                f"Too many failed login attempts. Try again in {retry_after:.0f} seconds."
            )

        if not password or len(password) > self._settings.auth_max_password_length:
            self._tracker.record_failure(normalized_email)
            raise InvalidCredentialsError("Invalid email or password.")

        with self._db.session_scope() as db:
            user = self._repo.get_user_by_email(db, normalized_email)
            if user is None:
                self._tracker.record_failure(normalized_email)
                raise InvalidCredentialsError("Invalid email or password.")

            valid, needs_rehash = verify_password(password, user.password_hash)
            if not valid:
                _cnt, locked = self._tracker.record_failure(normalized_email)
                if locked:
                    raise AccountLockedError(
                        "Too many failed login attempts. Account sign-in temporarily throttled."
                    )
                raise InvalidCredentialsError("Invalid email or password.")

            if not user.is_active:
                raise InactiveAccountError("This user account is inactive.")

            self._tracker.record_success(normalized_email)
            if needs_rehash:
                user.password_hash = hash_password(password)
            now = utc_now()
            user.last_login_at = now
            user.updated_at = now

            raw_token = generate_opaque_token()
            token_digest = hash_token(raw_token)
            expires_at = now + timedelta(hours=self._settings.auth_session_expiry_hours)
            auth_sess = self._repo.create_auth_session(
                db,
                user_id=user.id,
                token_hash=token_digest,
                expires_at=expires_at,
            )
            db.flush()
            return AuthLoginResult(
                user=_to_summary(user),
                token=raw_token,
                session_id=auth_sess.id,
                expires_at=ensure_utc(auth_sess.expires_at) or expires_at,
            )

    def validate_session(
        self, raw_token: str, *, touch_last_used: bool = True
    ) -> AuthSessionValidationResult:
        """Validate an opaque authentication token against hashed DB sessions."""
        digest = hash_token(raw_token)
        if not digest:
            raise InvalidSessionTokenError("Invalid or missing authentication token.")

        now = utc_now()
        with self._db.session_scope() as db:
            auth_sess = self._repo.get_auth_session_by_hash(db, digest)
            if auth_sess is None or auth_sess.revoked_at is not None:
                raise InvalidSessionTokenError("Authentication session is invalid or revoked.")
            expires_at = ensure_utc(auth_sess.expires_at)
            if expires_at is None or expires_at <= now:
                raise InvalidSessionTokenError("Authentication session has expired.")
            user = self._repo.get_user_by_id(db, auth_sess.user_id)
            if user is None or not user.is_active:
                raise InvalidSessionTokenError("Associated user account is inactive or unavailable.")
            if touch_last_used:
                auth_sess.last_used_at = now
                db.flush()
            return AuthSessionValidationResult(
                user=_to_summary(user),
                session_id=auth_sess.id,
                expires_at=expires_at,
                last_used_at=ensure_utc(auth_sess.last_used_at),
            )

    def logout(self, raw_token: str) -> bool:
        """Revoke the authentication session corresponding to raw_token."""
        digest = hash_token(raw_token)
        if not digest:
            return False
        with self._db.session_scope() as db:
            return self._repo.revoke_session_by_hash(db, digest)

    def change_password(
        self,
        *,
        user_id: int,
        current_password: str,
        new_password: str,
    ) -> int:
        """Verify current password, update Argon2id hash, and revoke existing sessions."""
        validate_password(
            new_password,
            min_length=self._settings.auth_min_password_length,
            max_length=self._settings.auth_max_password_length,
        )
        if current_password == new_password:
            raise SecurityValidationError("New password must differ from the current password.")

        with self._db.session_scope() as db:
            user = self._repo.get_user_by_id(db, user_id)
            if user is None or not user.is_active:
                raise InvalidCredentialsError("Account is unavailable or inactive.")
            valid, _ = verify_password(current_password, user.password_hash)
            if not valid:
                raise InvalidCredentialsError("Current password verification failed.")
            user.password_hash = hash_password(new_password)
            user.updated_at = utc_now()
            revoked_count = self._repo.revoke_all_user_sessions(db, user.id)
            return revoked_count

    def set_account_active(self, *, user_id: int, is_active: bool) -> UserAccountSummary:
        """Enable or disable an account; disabling revokes all active auth sessions."""
        with self._db.session_scope() as db:
            user = self._repo.get_user_by_id(db, user_id)
            if user is None:
                raise AccountServiceError(f"User account id={user_id} was not found.")
            user.is_active = bool(is_active)
            user.updated_at = utc_now()
            if not is_active:
                self._repo.revoke_all_user_sessions(db, user.id)
            db.flush()
            return _to_summary(user)
