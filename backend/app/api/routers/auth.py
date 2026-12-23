"""Account registration, login, logout, session, and password change endpoints."""

from fastapi import APIRouter, Depends, Response, status

from backend.app.api.deps import AuthContext, get_account_service, get_app_settings, get_current_auth
from backend.app.core.config import Settings
from backend.app.core.security import clear_auth_cookies, set_auth_cookies
from backend.app.schemas.auth import (
    AuthStatusResponse,
    ChangePasswordRequest,
    LoginRequest,
    LogoutResponse,
    PasswordChangeResponse,
    RegisterRequest,
    UserAccountResponse,
)
from backend.services import AccountAuthenticationService, UserAccountSummary

router = APIRouter(prefix="/api/v1/auth", tags=["Account Authentication"])


def _to_user_response(user: UserAccountSummary) -> UserAccountResponse:
    return UserAccountResponse(
        id=user.id,
        full_name=user.full_name,
        email=user.email,
        is_active=user.is_active,
        created_at=user.created_at,
        updated_at=user.updated_at,
        last_login_at=user.last_login_at,
    )


@router.post("/register", response_model=UserAccountResponse, status_code=status.HTTP_201_CREATED)
def register_account(
    payload: RegisterRequest,
    auth_service: AccountAuthenticationService = Depends(get_account_service),
) -> UserAccountResponse:
    """Create a new local application owner account using Argon2id."""
    user = auth_service.register(
        full_name=payload.full_name,
        email=payload.email,
        password=payload.password,
    )
    return _to_user_response(user)


@router.post("/login", response_model=AuthStatusResponse)
def login_account(
    payload: LoginRequest,
    response: Response,
    app_settings: Settings = Depends(get_app_settings),
    auth_service: AccountAuthenticationService = Depends(get_account_service),
) -> AuthStatusResponse:
    """Authenticate account credentials and set HttpOnly session + CSRF cookies."""
    res = auth_service.login(email=payload.email, password=payload.password)
    csrf_token = set_auth_cookies(response, raw_token=res.token, app_settings=app_settings)
    return AuthStatusResponse(
        authenticated=True,
        user=_to_user_response(res.user),
        expires_at=res.expires_at,
        csrf_token=csrf_token,
    )


@router.post("/logout", response_model=LogoutResponse)
def logout_account(
    response: Response,
    auth_ctx: AuthContext = Depends(get_current_auth),
    app_settings: Settings = Depends(get_app_settings),
    auth_service: AccountAuthenticationService = Depends(get_account_service),
) -> LogoutResponse:
    """Revoke the current authentication session and clear cookies."""
    revoked = auth_service.logout(auth_ctx.raw_token)
    clear_auth_cookies(response, app_settings=app_settings)
    return LogoutResponse(logged_out=revoked, message="Session revoked cleanly.")


@router.get("/me", response_model=UserAccountResponse)
def get_current_account(
    auth_ctx: AuthContext = Depends(get_current_auth),
) -> UserAccountResponse:
    """Return the currently authenticated account profile."""
    return _to_user_response(auth_ctx.user)


@router.post("/change-password", response_model=PasswordChangeResponse)
def change_password(
    payload: ChangePasswordRequest,
    response: Response,
    auth_ctx: AuthContext = Depends(get_current_auth),
    app_settings: Settings = Depends(get_app_settings),
    auth_service: AccountAuthenticationService = Depends(get_account_service),
) -> PasswordChangeResponse:
    """Verify current password, update Argon2id hash, and revoke all existing sessions."""
    revoked = auth_service.change_password(
        user_id=auth_ctx.user.id,
        current_password=payload.current_password,
        new_password=payload.new_password,
    )
    clear_auth_cookies(response, app_settings=app_settings)
    return PasswordChangeResponse(
        changed=True,
        revoked_sessions=revoked,
        message="Password updated; existing sessions revoked.",
    )
