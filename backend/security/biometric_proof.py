"""Single-use driver biometric authentication proof issuance and validation."""

from dataclasses import dataclass
from datetime import datetime
import secrets
import threading
import time

from backend.database.base import utc_now
from backend.vision.authentication.auth_service import (
    AuthenticationResult,
    AuthenticationState,
)
from backend.vision.authentication.liveness import LivenessStatus


class BiometricProofError(PermissionError):
    """Raised when biometric authentication proof is missing, invalid, expired, or reused."""


@dataclass(frozen=True, slots=True)
class BiometricAuthProof:
    """Single-use, user- and driver-bound proof derived from DriverAuthenticationService."""

    proof_token: str
    user_id: int
    driver_identifier: str
    auth_session_id: str
    liveness_session_id: str
    similarity: float | None
    issued_at_monotonic: float
    expires_at_monotonic: float
    issued_at_utc: datetime


class BiometricProofRegistry:
    """Issues and consumes single-use proofs bound to account user and verified driver."""

    def __init__(self, *, proof_ttl_sec: float = 120.0, max_pending: int = 256) -> None:
        self._ttl_sec = max(5.0, float(proof_ttl_sec))
        self._max_pending = max(16, int(max_pending))
        self._lock = threading.Lock()
        self._proofs: dict[str, BiometricAuthProof] = {}

    def issue_from_result(
        self,
        *,
        user_id: int,
        expected_driver_identifier: str,
        auth_result: AuthenticationResult,
        now_monotonic: float | None = None,
    ) -> BiometricAuthProof:
        """Issue a single-use proof ONLY from a genuine passed AuthenticationResult."""
        if not isinstance(auth_result, AuthenticationResult):
            raise BiometricProofError("A valid AuthenticationResult object is required.")
        if (
            auth_result.state != AuthenticationState.AUTHENTICATED
            or not auth_result.authenticated
        ):
            raise BiometricProofError(
                f"Biometric authentication did not succeed (state={auth_result.state.value})."
            )
        if not auth_result.driver_id or auth_result.driver_id != expected_driver_identifier:
            raise BiometricProofError(
                "Authenticated biometric identity does not match the selected driver profile."
            )
        if (
            auth_result.liveness is None
            or auth_result.liveness.status != LivenessStatus.PASSED
            or auth_result.liveness.driver_id != expected_driver_identifier
        ):
            raise BiometricProofError(
                "Active liveness verification did not pass for the selected driver."
            )

        now_m = time.monotonic() if now_monotonic is None else now_monotonic
        token = secrets.token_urlsafe(24)
        proof = BiometricAuthProof(
            proof_token=token,
            user_id=user_id,
            driver_identifier=expected_driver_identifier,
            auth_session_id=auth_result.session_id,
            liveness_session_id=auth_result.liveness.session_id,
            similarity=auth_result.similarity,
            issued_at_monotonic=now_m,
            expires_at_monotonic=now_m + self._ttl_sec,
            issued_at_utc=utc_now(),
        )
        with self._lock:
            self._prune_expired_locked(now_m)
            while len(self._proofs) >= self._max_pending:
                oldest = min(self._proofs.keys(), key=lambda k: self._proofs[k].issued_at_monotonic)
                self._proofs.pop(oldest, None)
            self._proofs[token] = proof
        return proof

    def consume_proof(
        self,
        proof_token: str,
        *,
        user_id: int,
        driver_identifier: str,
        now_monotonic: float | None = None,
    ) -> BiometricAuthProof:
        """Validate ownership/expiry and consume a single-use biometric proof atomically."""
        if not proof_token:
            raise BiometricProofError("A fresh biometric authentication proof is required.")
        now_m = time.monotonic() if now_monotonic is None else now_monotonic
        with self._lock:
            self._prune_expired_locked(now_m)
            proof = self._proofs.get(proof_token)
            if proof is None:
                raise BiometricProofError(
                    "Biometric authentication proof is invalid, expired, or already used."
                )
            if proof.user_id != user_id:
                raise BiometricProofError(
                    "Biometric authentication proof does not belong to the active account."
                )
            if proof.driver_identifier != driver_identifier:
                raise BiometricProofError(
                    "Biometric authentication proof does not match the selected driver."
                )
            if now_m > proof.expires_at_monotonic:
                self._proofs.pop(proof_token, None)
                raise BiometricProofError("Biometric authentication proof has expired.")
            # Consume atomically so the proof cannot be reused across monitoring sessions.
            self._proofs.pop(proof_token, None)
            return proof

    def _prune_expired_locked(self, now_m: float) -> None:
        expired = [k for k, p in self._proofs.items() if now_m > p.expires_at_monotonic]
        for k in expired:
            self._proofs.pop(k, None)
