"""Cookie, CSRF, and WebSocket origin/session authentication helpers."""

import hmac
import secrets
from typing import Literal

from fastapi import HTTPException, Request, Response, WebSocket, status

from backend.app.core.config import Settings


def _samesite_literal(raw: str) -> Literal["lax", "strict", "none"]:
    cleaned = raw.strip().lower()
    if cleaned in ("lax", "strict", "none"):
        return cleaned  # type: ignore[return-value]
    return "lax"


def set_auth_cookies(
    response: Response,
    *,
    raw_token: str,
    app_settings: Settings,
) -> str:
    """Set HttpOnly session token cookie and double-submit CSRF cookie."""
    csrf_token = secrets.token_urlsafe(24)
    max_age = int(app_settings.auth_session_expiry_hours) * 3600
    samesite = _samesite_literal(app_settings.auth_cookie_samesite)

    response.set_cookie(
        key=app_settings.auth_cookie_name,
        value=raw_token,
        httponly=True,
        secure=app_settings.auth_cookie_secure,
        samesite=samesite,
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=app_settings.auth_csrf_cookie_name,
        value=csrf_token,
        httponly=False,
        secure=app_settings.auth_cookie_secure,
        samesite=samesite,
        max_age=max_age,
        path="/",
    )
    return csrf_token


def clear_auth_cookies(response: Response, *, app_settings: Settings) -> None:
    """Clear session and CSRF cookies cleanly on logout or password change."""
    samesite = _samesite_literal(app_settings.auth_cookie_samesite)
    response.delete_cookie(
        key=app_settings.auth_cookie_name,
        path="/",
        httponly=True,
        secure=app_settings.auth_cookie_secure,
        samesite=samesite,
    )
    response.delete_cookie(
        key=app_settings.auth_csrf_cookie_name,
        path="/",
        httponly=False,
        secure=app_settings.auth_cookie_secure,
        samesite=samesite,
    )


def extract_request_token(request: Request, app_settings: Settings) -> tuple[str | None, bool]:
    """Extract session token from HttpOnly cookie or Authorization Bearer header.

    Returns (token, authenticated_via_cookie).
    """
    cookie_token = request.cookies.get(app_settings.auth_cookie_name)
    if cookie_token:
        return cookie_token, True

    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        bearer = auth_header[7:].strip()
        if bearer:
            return bearer, False
    return None, False


def enforce_csrf_if_cookie_auth(
    request: Request,
    *,
    authenticated_via_cookie: bool,
    app_settings: Settings,
) -> None:
    """Require matching double-submit CSRF header when authenticating with browser cookies."""
    if not authenticated_via_cookie:
        return
    if request.method.upper() in ("GET", "HEAD", "OPTIONS"):
        return
    csrf_cookie = request.cookies.get(app_settings.auth_csrf_cookie_name)
    csrf_header = request.headers.get("x-csrf-token")
    if not csrf_cookie or not csrf_header or not hmac.compare_digest(csrf_cookie, csrf_header):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF validation failed.",
        )


def is_allowed_ws_origin(websocket: WebSocket, app_settings: Settings) -> bool:
    """Validate browser Origin header against explicit configured origins when present."""
    origin = websocket.headers.get("origin")
    if origin is None or not origin.strip():
        # Non-browser clients (CLI, native test clients) omit Origin; require explicit Origin match if sent.
        return True
    normalized = origin.strip().rstrip("/")
    if normalized in app_settings.cors_allowed_origins:
        return True
    # Allow explicit same-host connection on API host/port if frontend served identically.
    host = websocket.headers.get("host", "").strip()
    if host and normalized in (f"http://{host}", f"https://{host}"):
        return True
    return False


def extract_ws_token(websocket: WebSocket, app_settings: Settings) -> str | None:
    """Extract authentication token from WebSocket HttpOnly cookie or Bearer header."""
    cookie_token = websocket.cookies.get(app_settings.auth_cookie_name)
    if cookie_token:
        return cookie_token
    auth_header = websocket.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        bearer = auth_header[7:].strip()
        if bearer:
            return bearer
    return None
