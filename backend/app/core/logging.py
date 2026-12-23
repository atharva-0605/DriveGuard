"""Structured application logging configuration for the FastAPI backend."""

import logging

from backend.app.core.config import Settings


def configure_logging(app_settings: Settings) -> logging.Logger:
    """Configure root/app logger level and clean structured format."""
    level = getattr(logging, app_settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("safedrive.api")
    logger.setLevel(level)
    return logger
