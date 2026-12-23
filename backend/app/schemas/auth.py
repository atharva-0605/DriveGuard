"""Account registration, login, session, and password schemas."""

from datetime import datetime

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=12, max_length=256)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=12, max_length=256)


class UserAccountResponse(BaseModel):
    id: int
    full_name: str
    email: str
    is_active: bool
    created_at: datetime
    updated_at: datetime
    last_login_at: datetime | None = None


class AuthStatusResponse(BaseModel):
    authenticated: bool
    user: UserAccountResponse
    expires_at: datetime
    csrf_token: str | None = None


class LogoutResponse(BaseModel):
    logged_out: bool
    message: str


class PasswordChangeResponse(BaseModel):
    changed: bool
    revoked_sessions: int
    message: str
