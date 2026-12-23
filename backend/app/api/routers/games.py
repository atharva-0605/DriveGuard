"""Authenticated API endpoints for the parked rest-break head-controlled Snake game."""

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import AuthContext, get_current_auth, get_runtime
from backend.app.schemas.game import (
    FinishSnakeGameRequest,
    SnakeGameActivityResponse,
    SnakeGameRuntimeStatusResponse,
    StartSnakeGameRequest,
)
from backend.app.services import RuntimeCoordinator
from backend.services import SnakeGameActivityView

router = APIRouter(prefix="/api/v1/games/snake", tags=["Rest Break Activity"])


def _to_game_response(view: SnakeGameActivityView) -> SnakeGameActivityResponse:
    return SnakeGameActivityResponse(
        id=view.id,
        driver_identifier=view.driver_identifier,
        display_name=view.display_name,
        monitoring_session_id=view.monitoring_session_id,
        rest_recommendation_id=view.rest_recommendation_id,
        parked_confirmed=view.parked_confirmed,
        verification_note=view.verification_note,
        started_at=view.started_at,
        ended_at=view.ended_at,
        duration_seconds=view.duration_seconds,
        score=view.score,
        target_score=view.target_score,
        completion_status=view.completion_status,
    )


@router.post("/start", response_model=SnakeGameActivityResponse)
def start_snake_challenge(
    payload: StartSnakeGameRequest,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> SnakeGameActivityResponse:
    """Start the parked rest-break Snake game using shared camera & MediaPipe head pose."""
    view = runtime.start_snake_game(
        user_id=auth_ctx.user.id,
        driver_identifier=payload.driver_identifier,
        parked_confirmed=payload.parked_confirmed,
        related_session_id=payload.related_session_id,
    )
    return _to_game_response(view)


@router.post("/{activity_id}/finish", response_model=SnakeGameActivityResponse)
def finish_snake_challenge(
    activity_id: str,
    payload: FinishSnakeGameRequest,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> SnakeGameActivityResponse:
    """Finalize the Snake rest-break activity, persist result, and release shared camera."""
    view = runtime.finish_snake_game(
        user_id=auth_ctx.user.id,
        activity_id=activity_id,
        score=payload.score,
        completion_status=payload.completion_status,
    )
    return _to_game_response(view)


@router.get("/status", response_model=SnakeGameRuntimeStatusResponse)
def get_snake_runtime_status(
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> SnakeGameRuntimeStatusResponse:
    """Inspect active Snake rest-break game status and latest head-pose state."""
    return SnakeGameRuntimeStatusResponse(**runtime.get_snake_status(user_id=auth_ctx.user.id))


@router.get("/history", response_model=list[SnakeGameActivityResponse])
def list_snake_history(
    driver_id: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> list[SnakeGameActivityResponse]:
    """List persisted parked rest-break Snake game activities for the authenticated account."""
    rows = runtime.snake_service.list_activities(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        limit=limit,
    )
    return [_to_game_response(r) for r in rows]
