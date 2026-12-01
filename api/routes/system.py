"""Health and model-information endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from api.dependencies import get_service
from api.schemas import HealthResponse, ModelInfo, ReadyResponse
from src.inference.pipeline import RecommendationService

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
def health():
    """The process is up. Says nothing about the model; see /ready for that."""
    return HealthResponse()


@router.get("/ready", response_model=ReadyResponse, summary="Readiness check")
def ready(request: Request, response: Response):
    """200 once the model is loaded, 503 otherwise (use this for container health checks)."""
    loaded = getattr(request.app.state, "service", None) is not None
    if not loaded:
        response.status_code = 503
    return ReadyResponse(status="ready" if loaded else "not_ready", model_loaded=loaded)


@router.get("/model", response_model=ModelInfo, summary="Which model is being served")
def model_info(service: RecommendationService = Depends(get_service)):
    return service.info()
