"""Loads the trained hybrid model for the API.

The artifact is built by ``python -m src.inference.artifact`` and located via the
``MODEL_PATH`` setting. Loading happens once, at application start-up.
"""

from __future__ import annotations

import logging
from pathlib import Path

from src import config
from src.inference.artifact import load_service
from src.inference.pipeline import RecommendationService

logger = logging.getLogger(__name__)


def load_model_service(path: Path | None = None) -> RecommendationService:
    path = Path(path) if path is not None else config.MODEL_PATH
    logger.info("Loading model artifact from %s", path)
    service = load_service(path)
    logger.info("Model ready: %s", service.info())
    return service
