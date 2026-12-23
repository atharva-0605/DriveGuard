"""Facial detection, enrollment, and identity-matching modules (Phase 2.1)."""

from .auth_service import (
    AuthenticationResult,
    AuthenticationState,
    DriverAuthenticationService,
)
from .detector import YuNetFaceDetector
from .embedder import SFACE_EMBEDDING_DIM, SFaceEmbedder, cosine_similarity, normalize_embedding
from .liveness import (
    LivenessChallengeSession,
    LivenessChallengeType,
    LivenessProof,
    LivenessStatus,
    LivenessStepResult,
    generate_challenge_sequence,
)
from .service import EnrollmentSession, FaceEnrollmentService, FaceRecognitionService
from .storage import (
    BiometricMigrationReport,
    DriverProfileStore,
    JsonBiometricProfileStore,
    migrate_plaintext_biometric_profiles,
    validate_driver_id,
)
from .types import (
    AuthenticationError,
    DriverProfile,
    DriverSummary,
    EnrollmentStepResult,
    FaceDetectionResult,
    FaceQualityReport,
    InvalidProfileError,
    ModelLoadError,
    ProfileExistsError,
    ProfileNotFoundError,
    RecognitionResult,
    RecognitionStatus,
)

__all__ = [
    "AuthenticationError",
    "AuthenticationResult",
    "AuthenticationState",
    "BiometricMigrationReport",
    "DriverAuthenticationService",
    "DriverProfile",
    "DriverProfileStore",
    "DriverSummary",
    "EnrollmentSession",
    "EnrollmentStepResult",
    "FaceDetectionResult",
    "FaceEnrollmentService",
    "FaceQualityReport",
    "FaceRecognitionService",
    "InvalidProfileError",
    "JsonBiometricProfileStore",
    "LivenessChallengeSession",
    "LivenessChallengeType",
    "LivenessProof",
    "LivenessStatus",
    "LivenessStepResult",
    "ModelLoadError",
    "ProfileExistsError",
    "ProfileNotFoundError",
    "RecognitionResult",
    "RecognitionStatus",
    "SFACE_EMBEDDING_DIM",
    "SFaceEmbedder",
    "YuNetFaceDetector",
    "cosine_similarity",
    "migrate_plaintext_biometric_profiles",
    "generate_challenge_sequence",
    "normalize_embedding",
    "validate_driver_id",
]
