"""Centralized FastAPI exception handlers mapping domain errors cleanly."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from backend.security import BiometricProofError, SecurityValidationError
from backend.services import (
    AccountLockedError,
    AccountServiceError,
    BiometricSourceError,
    DriverLinkingAuthorizationError,
    DriverProfileConflictError,
    DriverProfileNotFoundError,
    DriverProfileServiceError,
    DuplicateEmailError,
    InactiveAccountError,
    InvalidCredentialsError,
    InvalidSessionTokenError,
    MonitoringSessionError,
    SessionAuthorizationError,
    SessionConflictError,
)
from backend.vision.attention import AttentionCalibrationError
from backend.vision.authentication import AuthenticationError
from backend.vision.camera import CameraError
from backend.vision.fatigue import CalibrationError
from backend.vision.landmarks import LandmarkError

logger = logging.getLogger("safedrive.api")


def register_exception_handlers(app: FastAPI) -> None:
    """Register domain-to-HTTP exception mappings without exposing internal traces."""

    @app.exception_handler(SecurityValidationError)
    async def _validation_err(_req: Request, exc: SecurityValidationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": str(exc)})

    @app.exception_handler(DuplicateEmailError)
    async def _dup_email(_req: Request, exc: DuplicateEmailError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})

    @app.exception_handler(InvalidCredentialsError)
    async def _invalid_creds(_req: Request, exc: InvalidCredentialsError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_401_UNAUTHORIZED, content={"detail": str(exc)})

    @app.exception_handler(InvalidSessionTokenError)
    async def _invalid_tok(_req: Request, exc: InvalidSessionTokenError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_401_UNAUTHORIZED, content={"detail": str(exc)})

    @app.exception_handler(InactiveAccountError)
    async def _inactive_acct(_req: Request, exc: InactiveAccountError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(AccountLockedError)
    async def _locked_acct(_req: Request, exc: AccountLockedError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_429_TOO_MANY_REQUESTS, content={"detail": str(exc)})

    @app.exception_handler(AccountServiceError)
    async def _acct_err(_req: Request, exc: AccountServiceError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(DriverProfileNotFoundError)
    async def _drv_not_found(_req: Request, exc: DriverProfileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})

    @app.exception_handler(DriverProfileConflictError)
    async def _drv_conflict(_req: Request, exc: DriverProfileConflictError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})

    @app.exception_handler(DriverLinkingAuthorizationError)
    async def _drv_link_auth(_req: Request, exc: DriverLinkingAuthorizationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(BiometricSourceError)
    async def _bio_src(_req: Request, exc: BiometricSourceError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(DriverProfileServiceError)
    async def _drv_err(_req: Request, exc: DriverProfileServiceError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(BiometricProofError)
    async def _bio_proof(_req: Request, exc: BiometricProofError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(SessionAuthorizationError)
    async def _sess_auth(_req: Request, exc: SessionAuthorizationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(SessionConflictError)
    async def _sess_conflict(_req: Request, exc: SessionConflictError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})

    @app.exception_handler(MonitoringSessionError)
    async def _sess_err(_req: Request, exc: MonitoringSessionError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(CameraError)
    async def _cam_err(_req: Request, exc: CameraError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)})

    @app.exception_handler(AuthenticationError)
    async def _face_auth_err(_req: Request, exc: AuthenticationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(LandmarkError)
    async def _landmark_err(_req: Request, exc: LandmarkError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)})

    @app.exception_handler(CalibrationError)
    async def _fat_cal_err(_req: Request, exc: CalibrationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(AttentionCalibrationError)
    async def _att_cal_err(_req: Request, exc: AttentionCalibrationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def _val_err(_req: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def _unhandled_err(_req: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )
