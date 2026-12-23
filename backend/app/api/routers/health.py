"""Health and readiness endpoints."""

from fastapi import APIRouter, Depends

from backend.app.api.deps import get_app_settings, get_db, get_runtime
from backend.app.core.config import Settings
from backend.app.schemas.health import HealthResponse, ReadinessResponse
from backend.app.services import RuntimeCoordinator
from backend.database import DatabaseManager

router = APIRouter(prefix="/api/v1", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    app_settings: Settings = Depends(get_app_settings),
) -> HealthResponse:
    """Lightweight liveness probe."""
    return HealthResponse(
        status="ok",
        app_name=app_settings.app_name,
        environment=app_settings.app_env,
    )


@router.get("/ready", response_model=ReadinessResponse)
def readiness_check(
    db: DatabaseManager = Depends(get_db),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> ReadinessResponse:
    """Check SQLite connection/PRAGMAs and shared runtime availability."""
    pragmas = db.get_pragmas()
    snap = runtime.get_runtime_snapshot()
    return ReadinessResponse(
        ready=True,
        database_connected=True,
        foreign_keys_enabled=(int(pragmas["foreign_keys"]) == 1),
        journal_mode=str(pragmas["journal_mode"]),
        runtime_mode=snap.mode.value,
        camera_status=snap.camera_status,
    )
