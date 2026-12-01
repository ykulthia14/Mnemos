"""Movie catalogue endpoints (used to look up ids before asking for recommendations)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_service
from api.schemas import Movie, SearchResponse
from src.inference.pipeline import RecommendationService

router = APIRouter(prefix="/movies", tags=["movies"])


# Declared before "/{movie_id}" so "search" isn't parsed as a movie id.
@router.get("/search", response_model=SearchResponse, summary="Search movies by title")
def search_movies(
    q: str = Query(..., min_length=1, max_length=100, description="Part of a title."),
    limit: int = Query(10, ge=1, le=50),
    service: RecommendationService = Depends(get_service),
):
    """Case-insensitive title search; titles starting with the query come first, then by popularity."""
    return {"query": q, "results": service.search_movies(q, limit)}


@router.get(
    "/{movie_id}",
    response_model=Movie,
    summary="Get one movie",
    responses={404: {"description": "Movie is not in the catalogue."}},
)
def get_movie(movie_id: int, service: RecommendationService = Depends(get_service)):
    return service.get_movie(movie_id)
