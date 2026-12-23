"""FastAPI dependency injection providers for configuration, DB, auth, and runtime."""

from dataclasses import dataclass
from datetime import datetime

from fastapi import Depends, HTTPException, Request, status

from backend.app.core.config import Settings
from backend.app.core.security import enforce_csrf_if_cookie_auth, extract_request_token
from backend.app.services import RuntimeCoordinator
from backend.database import DatabaseManager
from backend.services import (
    AccountAuthenticationService,
    DriverProfileManagementService,
    HistoricalAnalyticsService,
    UserAccountSummary,
)


@dataclass(frozen=True, slots=True)
class AuthContext:
    """Validated account authentication context for protected HTTP routes."""

    user: UserAccountSummary
    raw_token: str
    authenticated_via_cookie: bool
    session_id: int
    expires_at: datetime


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> DatabaseManager:
    return request.app.state.db


def get_runtime(request: Request) -> RuntimeCoordinator:
    return request.app.state.runtime


def get_account_service(
    request: Request,
) -> AccountAuthenticationService:
    return request.app.state.account_service


def get_driver_service(
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> DriverProfileManagementService:
    return runtime.driver_service


def get_analytics_service(
    db: DatabaseManager = Depends(get_db),
) -> HistoricalAnalyticsService:
    return HistoricalAnalyticsService(db)


def get_current_auth(
    request: Request,
    app_settings: Settings = Depends(get_app_settings),
    auth_service: AccountAuthenticationService = Depends(get_account_service),
) -> AuthContext:
    """Validate opaque session cookie/Bearer token and enforce CSRF on cookie mutations."""
    raw_token, via_cookie = extract_request_token(request, app_settings)
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    validated = auth_service.validate_session(raw_token)
    enforce_csrf_if_cookie_auth(
        request,
        authenticated_via_cookie=via_cookie,
        app_settings=app_settings,
    )
    return AuthContext(
        user=validated.user,
        raw_token=raw_token,
        authenticated_via_cookie=via_cookie,
        session_id=validated.session_id,
        expires_at=validated.expires_at,
    )
