"""Authenticated encryption and external key management for biometric profiles at rest."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

BIOMETRIC_KEY_BYTES = 32
BIOMETRIC_NONCE_BYTES = 12
BIOMETRIC_ENCRYPTION_ALGORITHM = "AES-256-GCM"
BIOMETRIC_SCHEMA_VERSION_PLAINTEXT = 1
BIOMETRIC_SCHEMA_VERSION_ENCRYPTED = 2


class BiometricKeyError(RuntimeError):
    """Raised when the biometric encryption key is missing, invalid, or unsafe."""


class BiometricEncryptionError(RuntimeError):
    """Raised when biometric encryption or authenticated decryption fails."""


def default_biometric_key_path() -> Path:
    """Return the default persistent key file path outside the repository and database."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return (base / "DriveGuard" / "keys" / "biometric.key").resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return (base / "driveguard" / "keys" / "biometric.key").resolve()


def _restrict_key_permissions(path: Path, *, is_dir: bool) -> None:
    if sys.platform != "win32":
        os.chmod(path, 0o700 if is_dir else 0o600)


def generate_biometric_key() -> bytes:
    """Generate a cryptographically random 256-bit (32-byte) AES-GCM key."""
    return secrets.token_bytes(BIOMETRIC_KEY_BYTES)


def encode_biometric_key(raw_key: bytes) -> str:
    """Encode a 32-byte raw key as URL-safe base64 ASCII text."""
    if len(raw_key) != BIOMETRIC_KEY_BYTES:
        raise BiometricKeyError(
            f"Biometric encryption key must be exactly {BIOMETRIC_KEY_BYTES} bytes."
        )
    return base64.urlsafe_b64encode(raw_key).decode("ascii")


def decode_biometric_key(value: bytes | str) -> bytes:
    """Decode and strictly validate a 256-bit biometric key from bytes, base64url, or hex."""
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        if len(raw) == BIOMETRIC_KEY_BYTES:
            return raw
        try:
            text = raw.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise BiometricKeyError("Invalid raw biometric key byte length.") from exc
    elif isinstance(value, str):
        text = value.strip()
    else:
        raise BiometricKeyError("Unsupported biometric encryption key type.")

    if not text:
        raise BiometricKeyError("Biometric encryption key is empty.")

    if len(text) == BIOMETRIC_KEY_BYTES * 2 and all(c in "0123456789abcdefABCDEF" for c in text):
        raw = bytes.fromhex(text)
    else:
        padded = text + ("=" * (-len(text) % 4))
        try:
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        except (ValueError, binascii.Error) as exc:
            raise BiometricKeyError(
                "Invalid BIOMETRIC_ENCRYPTION_KEY format; expected base64url or 64-char hex."
            ) from exc

    if len(raw) != BIOMETRIC_KEY_BYTES:
        raise BiometricKeyError(
            f"Biometric encryption key must decode to {BIOMETRIC_KEY_BYTES} bytes (got {len(raw)})."
        )
    return raw


def key_fingerprint(raw_key: bytes) -> str:
    """Return a non-reversible 12-hex-char SHA-256 fingerprint for diagnostics only."""
    if len(raw_key) != BIOMETRIC_KEY_BYTES:
        raise BiometricKeyError("Cannot fingerprint an invalid-length biometric key.")
    return hashlib.sha256(raw_key).hexdigest()[:12]


def initialize_biometric_key_file(key_path: Path | None = None) -> Path:
    """Create and persist a new key file ONLY if one does not already exist."""
    target = (key_path or default_biometric_key_path()).resolve()
    if target.exists():
        raise BiometricKeyError(
            f"Refusing to overwrite existing biometric encryption key at '{target}'."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    _restrict_key_permissions(target.parent, is_dir=True)
    encoded = encode_biometric_key(generate_biometric_key()) + "\n"
    tmp_path = target.with_suffix(".key.tmp")
    try:
        tmp_path.write_text(encoded, encoding="utf-8")
        _restrict_key_permissions(tmp_path, is_dir=False)
        tmp_path.replace(target)
        _restrict_key_permissions(target, is_dir=False)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


def _aad_for_driver(driver_id: str) -> bytes:
    return f"driveguard:biometric:v{BIOMETRIC_SCHEMA_VERSION_ENCRYPTED}:{driver_id}".encode("utf-8")


def _read_dotenv_key_overrides(project_root: Path | None = None) -> dict[str, str]:
    """Read BIOMETRIC_ENCRYPTION_* keys from .env when process env does not override them."""
    root = project_root or Path(__file__).resolve().parents[3]
    env_file = root / ".env"
    if not env_file.is_file():
        return {}
    values: dict[str, str] = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        k = k.strip()
        if k in {"BIOMETRIC_ENCRYPTION_KEY", "BIOMETRIC_ENCRYPTION_KEY_PATH"}:
            values[k] = v.strip().strip('"').strip("'")
    return values


def resolve_biometric_key(
    *,
    encryption_key: bytes | str | None = None,
    key_path: Path | None = None,
    biometric_dir: Path | None = None,
    project_root: Path | None = None,
) -> bytes:
    """Resolve and validate the 256-bit biometric key strictly without silent regeneration."""
    if encryption_key is not None:
        return decode_biometric_key(encryption_key)

    dotenv_vals = _read_dotenv_key_overrides(project_root)

    env_key = os.environ.get("BIOMETRIC_ENCRYPTION_KEY")
    if env_key is None:
        env_key = dotenv_vals.get("BIOMETRIC_ENCRYPTION_KEY", "")
    if env_key.strip():
        return decode_biometric_key(env_key)

    resolved_path: Path
    if key_path is not None:
        resolved_path = Path(key_path).resolve()
    else:
        raw_path = os.environ.get("BIOMETRIC_ENCRYPTION_KEY_PATH")
        if raw_path is None:
            raw_path = dotenv_vals.get("BIOMETRIC_ENCRYPTION_KEY_PATH", "")
        if raw_path.strip():
            cand = Path(raw_path.strip())
            resolved_path = cand.resolve() if cand.is_absolute() else ((project_root or Path(__file__).resolve().parents[3]) / cand).resolve()
        else:
            resolved_path = default_biometric_key_path()

    if biometric_dir is not None and resolved_path.parent == biometric_dir.resolve():
        raise BiometricKeyError(
            "Biometric encryption key file must not be stored inside the biometric data directory."
        )

    if not resolved_path.is_file():
        existing_profiles = (
            list(biometric_dir.resolve().glob("*.json"))
            if biometric_dir is not None and biometric_dir.resolve().is_dir()
            else []
        )
        if existing_profiles:
            raise BiometricKeyError(
                f"Biometric profiles exist in '{biometric_dir}', but the encryption key at "
                f"'{resolved_path}' is missing. Refusing to regenerate a key to prevent data loss; "
                "restore your backed-up key or set BIOMETRIC_ENCRYPTION_KEY."
            )
        raise BiometricKeyError(
            f"Biometric encryption key not found at '{resolved_path}' and BIOMETRIC_ENCRYPTION_KEY "
            "is not set. Initialize one explicitly with `python scripts/migrate_biometrics.py --init-key`."
        )

    try:
        file_content = resolved_path.read_text(encoding="utf-8")
    except Exception as exc:
        raise BiometricKeyError(f"Unable to read biometric encryption key file '{resolved_path}': {exc}") from exc

    return decode_biometric_key(file_content)


def encrypt_biometric_payload(
    *,
    driver_id: str,
    payload: dict[str, Any],
    key: bytes,
) -> dict[str, Any]:
    """Encrypt a biometric profile payload with AES-256-GCM and driver-bound AAD."""
    valid_key = decode_biometric_key(key)
    plaintext = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    nonce = os.urandom(BIOMETRIC_NONCE_BYTES)
    aad = _aad_for_driver(driver_id)
    ciphertext = AESGCM(valid_key).encrypt(nonce, plaintext, aad)
    return {
        "schema_version": BIOMETRIC_SCHEMA_VERSION_ENCRYPTED,
        "driver_id": driver_id,
        "encryption": {
            "algorithm": BIOMETRIC_ENCRYPTION_ALGORITHM,
            "key_id": key_fingerprint(valid_key),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "aad_context": aad.decode("ascii"),
        },
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
    }


def decrypt_biometric_payload(
    *,
    envelope: dict[str, Any],
    expected_driver_id: str,
    key: bytes,
) -> dict[str, Any]:
    """Verify AES-256-GCM envelope integrity and decrypt the biometric payload."""
    valid_key = decode_biometric_key(key)
    if envelope.get("schema_version") != BIOMETRIC_SCHEMA_VERSION_ENCRYPTED:
        raise BiometricEncryptionError("Unsupported encrypted biometric envelope schema version.")

    env_driver = str(envelope.get("driver_id", ""))
    if env_driver != expected_driver_id:
        raise BiometricEncryptionError(
            f"Encrypted biometric envelope driver_id mismatch ('{env_driver}' != '{expected_driver_id}')."
        )

    enc_meta = envelope.get("encryption")
    if not isinstance(enc_meta, dict) or enc_meta.get("algorithm") != BIOMETRIC_ENCRYPTION_ALGORITHM:
        raise BiometricEncryptionError("Missing or unsupported biometric encryption metadata.")

    aad_expected = _aad_for_driver(expected_driver_id)
    if str(enc_meta.get("aad_context", "")).encode("utf-8") != aad_expected:
        raise BiometricEncryptionError("Encrypted biometric envelope AAD context mismatch.")

    try:
        nonce = base64.b64decode(str(enc_meta["nonce_b64"]), validate=True)
        ciphertext = base64.b64decode(str(envelope["ciphertext_b64"]), validate=True)
    except Exception as exc:
        raise BiometricEncryptionError("Corrupted base64 nonce or ciphertext in biometric envelope.") from exc

    if len(nonce) != BIOMETRIC_NONCE_BYTES:
        raise BiometricEncryptionError("Invalid AES-GCM nonce length.")

    try:
        plaintext = AESGCM(valid_key).decrypt(nonce, ciphertext, aad_expected)
    except InvalidTag as exc:
        raise BiometricEncryptionError(
            "Biometric profile authentication tag verification failed (wrong key or tampered data)."
        ) from exc
    except Exception as exc:
        raise BiometricEncryptionError(f"Biometric profile decryption failed: {exc}") from exc

    try:
        payload = json.loads(plaintext.decode("utf-8"))
    except Exception as exc:
        raise BiometricEncryptionError("Decrypted biometric payload is not valid JSON.") from exc

    if not isinstance(payload, dict):
        raise BiometricEncryptionError("Decrypted biometric payload must be a JSON object.")
    if str(payload.get("driver_id", "")) != expected_driver_id:
        raise BiometricEncryptionError("Decrypted payload driver_id does not match expected profile.")
    return payload
