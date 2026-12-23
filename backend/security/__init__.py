"""Application security exports for password hashing, throttling, biometric crypto, and proofs."""

from backend.security.biometric_crypto import (
    BIOMETRIC_ENCRYPTION_ALGORITHM,
    BIOMETRIC_SCHEMA_VERSION_ENCRYPTED,
    BIOMETRIC_SCHEMA_VERSION_PLAINTEXT,
    BiometricEncryptionError,
    BiometricKeyError,
    decrypt_biometric_payload,
    default_biometric_key_path,
    encrypt_biometric_payload,
    generate_biometric_key,
    initialize_biometric_key_file,
    key_fingerprint,
    resolve_biometric_key,
)
from backend.security.biometric_proof import (
    BiometricAuthProof,
    BiometricProofError,
    BiometricProofRegistry,
)
from backend.security.passwords import (
    SecurityValidationError,
    generate_opaque_token,
    hash_password,
    hash_token,
    normalize_and_validate_email,
    validate_password,
    verify_password,
)
from backend.security.throttling import LoginAttemptTracker

__all__ = [
    "BIOMETRIC_ENCRYPTION_ALGORITHM",
    "BIOMETRIC_SCHEMA_VERSION_ENCRYPTED",
    "BIOMETRIC_SCHEMA_VERSION_PLAINTEXT",
    "BiometricAuthProof",
    "BiometricEncryptionError",
    "BiometricKeyError",
    "BiometricProofError",
    "BiometricProofRegistry",
    "LoginAttemptTracker",
    "SecurityValidationError",
    "decrypt_biometric_payload",
    "default_biometric_key_path",
    "encrypt_biometric_payload",
    "generate_biometric_key",
    "generate_opaque_token",
    "hash_password",
    "hash_token",
    "initialize_biometric_key_file",
    "key_fingerprint",
    "normalize_and_validate_email",
    "resolve_biometric_key",
    "validate_password",
    "verify_password",
]
