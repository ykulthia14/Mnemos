"""FastAPI dependencies shared by the routes."""

from __future__ import annotations

from fastapi import HTTPException, Request

from src.inference.pipeline import RecommendationService


def get_service(request: Request) -> RecommendationService:
    """The loaded model, or a 503 if start-up couldn't load one."""
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Build the artifact with `python -m src.inference.artifact` "
            "and check MODEL_PATH.",
        )
    return service
