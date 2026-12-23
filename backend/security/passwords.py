"""Argon2id password hashing, email/password validation, and opaque token helpers."""

import hashlib
import re
import secrets

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)


class SecurityValidationError(ValueError):
    """Raised when an email address or password fails input validation."""


def normalize_and_validate_email(raw_email: str) -> str:
    """Normalize an email address to lowercase trimmed form and validate its structure."""
    if not isinstance(raw_email, str):
        raise SecurityValidationError("Email must be a string.")
    cleaned = raw_email.strip().lower()
    if not cleaned or len(cleaned) > 254 or not _EMAIL_PATTERN.fullmatch(cleaned):
        raise SecurityValidationError("Please provide a valid email address.")
    return cleaned


def validate_password(
    password: str,
    *,
    min_length: int = 12,
    max_length: int = 256,
) -> None:
    """Enforce minimum passphrase length, bounded input size, and basic sanity checks."""
    if not isinstance(password, str):
        raise SecurityValidationError("Password must be a string.")
    if "\x00" in password:
        raise SecurityValidationError("Password contains invalid characters.")
    if len(password) < min_length:
        raise SecurityValidationError(
            f"Password must be at least {min_length} characters long."
        )
    if len(password) > max_length:
        raise SecurityValidationError(
            f"Password must not exceed {max_length} characters."
        )
    if password.strip() == "":
        raise SecurityValidationError("Password cannot consist only of whitespace.")
    if len(set(password)) < 3:
        raise SecurityValidationError("Password is too repetitive; choose a stronger passphrase.")


def hash_password(password: str) -> str:
    """Hash a validated password using Argon2id."""
    return _HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> tuple[bool, bool]:
    """Verify a password against an Argon2id hash, returning (valid, needs_rehash)."""
    if not password or not password_hash:
        return False, False
    try:
        verified = _HASHER.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False, False
    if not verified:
        return False, False
    return True, _HASHER.check_needs_rehash(password_hash)


def generate_opaque_token(num_bytes: int = 32) -> str:
    """Generate a cryptographically random URL-safe opaque authentication token."""
    return secrets.token_urlsafe(max(24, int(num_bytes)))


def hash_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of an authentication token for persistent storage."""
    if not raw_token:
        return ""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
