"""Re-exports biometric encryption and key management primitives for backend.security."""

from backend.vision.authentication.crypto import (
    BIOMETRIC_ENCRYPTION_ALGORITHM,
    BIOMETRIC_KEY_BYTES,
    BIOMETRIC_NONCE_BYTES,
    BIOMETRIC_SCHEMA_VERSION_ENCRYPTED,
    BIOMETRIC_SCHEMA_VERSION_PLAINTEXT,
    BiometricEncryptionError,
    BiometricKeyError,
    decode_biometric_key,
    decrypt_biometric_payload,
    default_biometric_key_path,
    encode_biometric_key,
    encrypt_biometric_payload,
    generate_biometric_key,
    initialize_biometric_key_file,
    key_fingerprint,
    resolve_biometric_key,
)

__all__ = [
    "BIOMETRIC_ENCRYPTION_ALGORITHM",
    "BIOMETRIC_KEY_BYTES",
    "BIOMETRIC_NONCE_BYTES",
    "BIOMETRIC_SCHEMA_VERSION_ENCRYPTED",
    "BIOMETRIC_SCHEMA_VERSION_PLAINTEXT",
    "BiometricEncryptionError",
    "BiometricKeyError",
    "decode_biometric_key",
    "decrypt_biometric_payload",
    "default_biometric_key_path",
    "encode_biometric_key",
    "encrypt_biometric_payload",
    "generate_biometric_key",
    "initialize_biometric_key_file",
    "key_fingerprint",
    "resolve_biometric_key",
]
