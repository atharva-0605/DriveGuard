"""API and WebSocket router exports."""

from backend.app.api.routers.analytics import router as analytics_router
from backend.app.api.routers.auth import router as auth_router
from backend.app.api.routers.drivers import router as drivers_router
from backend.app.api.routers.games import router as games_router
from backend.app.api.routers.health import router as health_router
from backend.app.api.routers.monitoring import router as monitoring_router
from backend.app.api.routers.ws import router as ws_router

__all__ = [
    "analytics_router",
    "auth_router",
    "drivers_router",
    "games_router",
    "health_router",
    "monitoring_router",
    "ws_router",
]
