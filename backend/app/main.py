"""FastAPI application entry point with lifespan DB/session initialization and CORS."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routers import (
    analytics_router,
    auth_router,
    drivers_router,
    games_router,
    health_router,
    monitoring_router,
    ws_router,
)
from backend.app.core.config import Settings, settings as default_settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging import configure_logging
from backend.app.services import RuntimeCoordinator
from backend.database import DatabaseManager
from backend.security import BiometricProofRegistry
from backend.services import AccountAuthenticationService
from backend.vision.camera import CameraPipeline


def create_app(
    *,
    app_settings: Settings | None = None,
    camera_pipeline: CameraPipeline | None = None,
) -> FastAPI:
    """Construct the FastAPI application with explicit lifespan and dependency wiring."""
    cfg = app_settings or default_settings
    logger = configure_logging(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg.ensure_directories()
        db = DatabaseManager(settings=cfg)
        db.initialize()
        proof_registry = BiometricProofRegistry(proof_ttl_sec=cfg.biometric_proof_ttl_sec)
        runtime = RuntimeCoordinator(
            settings=cfg,
            db=db,
            proof_registry=proof_registry,
            pipeline=camera_pipeline,
        )
        recovered = runtime.session_service.recover_interrupted_sessions()
        if recovered:
            logger.info("Recovered %d stale interrupted monitoring session(s) on startup.", recovered)
        recovered_games = runtime.snake_service.recover_stale_activities()
        if recovered_games:
            logger.info("Marked %d unclosed Snake game activity record(s) abandoned on startup.", recovered_games)

        app.state.settings = cfg
        app.state.db = db
        app.state.account_service = AccountAuthenticationService(db, settings=cfg)
        app.state.runtime = runtime

        try:
            yield
        finally:
            logger.info("Shutting down SafeDrive backend runtime and database cleanly...")
            runtime.shutdown()
            db.dispose()

    app = FastAPI(
        title=cfg.app_name,
        version="2.0.0",
        description="SafeDrive Cockpit 2.0 real-time AI driver monitoring and analytics API.",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allowed_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-CSRF-Token"],
    )

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(drivers_router)
    app.include_router(monitoring_router)
    app.include_router(analytics_router)
    app.include_router(games_router)
    app.include_router(ws_router)
    return app


app = create_app()
