"""Request and response models for the API (these also drive the OpenAPI docs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

class Movie(BaseModel):
    movie_id: int
    title: str
    year: int | None = None
    genres: list[str] = []
    overview: str | None = Field(None, description="Plot summary, truncated to ~280 characters.")
    rating_count: int = Field(0, description="Ratings in the training data. 0 means a brand-new movie.")


class Recommendation(Movie):
    score: float | None = Field(
        None, description="Hybrid score: alpha * collaborative_score + (1 - alpha) * content_score."
    )
    collaborative_score: float | None = Field(
        None, description="Normalised score from users with similar taste."
    )
    content_score: float | None = Field(
        None, description="Normalised score from similarity in plot, genres, director and cast."
    )
    main_signal: Literal["collaborative", "content"] | None = Field(
        None, description="Which signal contributed more to this recommendation."
    )


class RecommendationsResponse(BaseModel):
    user_id: int
    k: int
    exclude_seen: bool
    recommendations: list[Recommendation]


class FromMoviesRequest(BaseModel):
    movie_ids: list[int] = Field(
        ..., min_length=1, max_length=100, description="Movies the person likes."
    )
    k: int = Field(10, ge=1, le=100)

    model_config = {"json_schema_extra": {"examples": [{"movie_ids": [1, 260, 1196], "k": 10}]}}


class FromMoviesResponse(BaseModel):
    k: int
    strategy: Literal["hybrid", "popularity_fallback"] = Field(
        description="'popularity_fallback' means none of the movies were known to the model."
    )
    unknown_movie_ids: list[int] = Field(
        description="Requested movies the model doesn't know; they were ignored."
    )
    recommendations: list[Recommendation]


class SimilarMovie(Movie):
    similarity: float = Field(description="Cosine similarity of the content vectors (0-1).")


class SimilarResponse(BaseModel):
    movie: Movie
    k: int
    similar: list[SimilarMovie]


class SearchResponse(BaseModel):
    query: str
    results: list[Movie]


class ModelInfo(BaseModel):
    model: str
    alpha: float = Field(description="Weight on the collaborative score.")
    normalization: str
    n_movies: int
    n_users: int
    built_at: str | None = None
    dataset: str | None = None
    n_ratings: int | None = None
    hybrid_params: dict = {}
    libraries: dict[str, str] = {}


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    model_loaded: bool
