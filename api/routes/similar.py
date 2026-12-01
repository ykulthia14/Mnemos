"""Content-based similar movie endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_service
from api.schemas import SimilarResponse
from src.inference.pipeline import RecommendationService

router = APIRouter(
    prefix="/similar",
    tags=["similarity"],
)


@router.get(
    "/{movie_id}",
    response_model=SimilarResponse,
    summary="Find movies with similar content",
    responses={
        404: {"description": "Movie not found."},
        503: {"description": "Model is not ready."},
    },
)
def similar_movies(
    movie_id: int,
    k: int = Query(
        default=10,
        ge=1,
        le=100,
        description="Number of similar movies.",
    ),
    service: RecommendationService = Depends(get_service),
):
    """Return similar movies, including movies with no ratings."""

    movie = service.get_movie(movie_id)
    similar = service.similar_movies(movie_id, k)

    return {
        "movie": movie,
        "k": k,
        "similar": similar,
    }
