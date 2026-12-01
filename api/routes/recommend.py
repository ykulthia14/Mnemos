"""Recommendation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_service
from api.schemas import FromMoviesRequest, FromMoviesResponse, RecommendationsResponse
from src.inference.pipeline import RecommendationService

router = APIRouter(prefix="/recommend", tags=["recommendations"])


@router.get(
    "/{user_id}",
    response_model=RecommendationsResponse,
    summary="Recommendations for an existing user",
    responses={404: {"description": "User has no ratings in the training data."}},
)
def recommend_for_user(
    user_id: int,
    k: int = Query(10, ge=1, le=100, description="Number of recommendations."),
    exclude_seen: bool = Query(True, description="Leave out movies the user already rated."),
    service: RecommendationService = Depends(get_service),
):
    """Personalised top-k from the hybrid model (collaborative + content-based).

    Each recommendation includes the two component scores it was built from.
    For people who aren't in the training data, use `POST /recommend/from-movies`.
    """
    return {
        "user_id": user_id,
        "k": k,
        "exclude_seen": exclude_seen,
        "recommendations": service.recommend_for_user(user_id, k, exclude_seen),
    }


@router.post(
    "/from-movies",
    response_model=FromMoviesResponse,
    summary="Recommendations for a new user from movies they like",
)
def recommend_from_movies(body: FromMoviesRequest, service: RecommendationService = Depends(get_service)):
    """Cold-start recommendations: no account or history needed.

    Send a few movies the person likes and get a top-k list, blended the same way
    as for existing users. Movie ids the model doesn't know are returned in
    `unknown_movie_ids` and ignored.
    """
    result = service.recommend_from_movies(body.movie_ids, body.k)
    return {"k": body.k, **result}
