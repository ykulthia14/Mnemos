"""The inference pipeline: everything the API (or any other front end) can ask of the model.

``RecommendationService`` wraps a trained ``HybridRecommender`` plus a movie
metadata table and turns model output into plain, JSON-ready dictionaries with
titles, years, genres and an explanation of each recommendation. It knows
nothing about HTTP, so the FastAPI layer, the Streamlit app and the tests all
use it the same way.

Three ways to get recommendations, matching three kinds of caller:

    recommend_for_user    a user the model was trained on        (personalised)
    recommend_from_movies someone new who names movies they like (cold-start user)
    similar_movies        "more like this" for a single movie     (content-based, so
                          it also works for movies nobody has rated yet)

Every recommendation carries the normalised collaborative and content scores it
was built from, and ``score = alpha * collaborative + (1 - alpha) * content``,
so a response can always explain itself.

The service only reads the model, never changes it, so one instance can safely
serve many requests concurrently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import top_k_allowed
from src.models.hybrid import HybridRecommender, normalize_scores

OVERVIEW_MAX_CHARS = 280


class UnknownUserError(KeyError):
    """The user has no ratings in the training data."""


class UnknownMovieError(KeyError):
    """The movie is not in the model's catalogue."""


class RecommendationService:
    """Serves recommendations from a trained hybrid model.

    Args:
        hybrid: a fitted ``HybridRecommender``.
        movies: metadata with columns ``movieId, title, year, genres, overview,
            rating_count`` (one row per movie).
        metadata: free-form description of the model (shown by ``info()``).
    """

    def __init__(self, hybrid: HybridRecommender, movies: pd.DataFrame, metadata: dict | None = None):
        hybrid._check_fitted()
        self.hybrid = hybrid
        self.metadata = dict(metadata or {})
        self._records = self._build_records(movies)
        self._titles = pd.Series({mid: rec["title"] for mid, rec in self._records.items()})
        self._lower_titles = self._titles.str.lower()


    # Movie metadata
    @staticmethod
    def _build_records(movies: pd.DataFrame) -> dict[int, dict]:
        records = {}
        for row in movies.itertuples(index=False):
            overview = None if pd.isna(row.overview) else str(row.overview)
            if overview and len(overview) > OVERVIEW_MAX_CHARS:
                overview = overview[: OVERVIEW_MAX_CHARS - 1].rstrip() + "…"
            records[int(row.movieId)] = {
                "movie_id": int(row.movieId),
                "title": str(row.title),
                "year": None if pd.isna(row.year) else int(row.year),
                "genres": [str(g) for g in (row.genres if row.genres is not None else [])],
                "overview": overview,
                "rating_count": int(row.rating_count),
            }
        return records

    def _movie(self, movie_id: int) -> dict:
        """Metadata for a movie, tolerating ids that have none."""
        record = self._records.get(int(movie_id))
        if record is not None:
            return dict(record)
        return {
            "movie_id": int(movie_id), "title": f"Movie {movie_id}", "year": None,
            "genres": [], "overview": None, "rating_count": 0,
        }

    def get_movie(self, movie_id: int) -> dict:
        if int(movie_id) not in self._records:
            raise UnknownMovieError(movie_id)
        return self._movie(movie_id)

    def search_movies(self, query: str, limit: int = 10) -> list[dict]:
        """Case-insensitive title search. Prefix matches first, then by popularity."""
        query = query.strip().lower()
        if not query:
            return []
        hits = self._lower_titles[self._lower_titles.str.contains(query, regex=False)]
        ranked = sorted(
            hits.index,
            key=lambda mid: (not self._lower_titles[mid].startswith(query), -self._records[mid]["rating_count"]),
        )
        return [self._movie(mid) for mid in ranked[:limit]]

    # Recommendations
    def _blend(self, collab, content, valid):
        """Normalise and fuse the component scores exactly as the hybrid model does.

        Either component may be None (it couldn't score the request); the other is
        then used alone, mirroring ``HybridRecommender.recommend_from_items``.
        Returns (fused, collaborative_normalised, content_normalised).
        """
        h = self.hybrid
        a = None if collab is None else normalize_scores(collab, h.normalization, valid)
        b = None if content is None else normalize_scores(content, h.normalization, valid)
        if a is None:
            fused = b
        elif b is None:
            fused = a
        else:
            fused = h.alpha * a + (1.0 - h.alpha) * b
        return fused, a, b

    def _rank(self, collab, content, valid, allowed, k: int) -> list[dict]:
        fused, a, b = self._blend(collab, content, valid)
        h = self.hybrid
        results = []
        for pos in top_k_allowed(fused, allowed, k):
            record = self._movie(int(h.item_ids[pos]))
            record["score"] = round(float(fused[pos]), 4)
            record["collaborative_score"] = None if a is None else round(float(a[pos]), 4)
            record["content_score"] = None if b is None else round(float(b[pos]), 4)
            if a is not None and b is not None:
                record["main_signal"] = "collaborative" if h.alpha * a[pos] >= (1 - h.alpha) * b[pos] else "content"
            else:
                record["main_signal"] = "collaborative" if b is None else "content"
            results.append(record)
        return results

    def recommend_for_user(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list[dict]:
        """Top-k movies for a user the model was trained on.

        Movies the user already rated are excluded unless ``exclude_seen`` is
        False. Raises ``UnknownUserError`` for users with no training ratings;
        use ``recommend_from_movies`` for those.
        """
        h = self.hybrid
        if len(h.seen_items(user_id)) == 0:
            raise UnknownUserError(user_id)
        collab, content, valid = h.component_scores(user_id)
        allowed = valid if exclude_seen else np.ones(len(valid), dtype=bool)
        return self._rank(collab, content, valid, allowed, k)

    def recommend_from_movies(self, movie_ids, k: int = 10) -> dict:
        """Top-k movies for someone *not* in the training data, from movies they like.

        Returns ``{"strategy", "unknown_movie_ids", "recommendations"}``. Movies
        the model doesn't know are reported back and ignored; if none are known,
        the popularity ranking is returned with ``strategy="popularity_fallback"``.
        """
        h = self.hybrid
        requested = list(dict.fromkeys(int(m) for m in movie_ids))  # de-duplicate, keep order
        known_mask = np.isin(np.asarray(requested, dtype="int64"), h.item_ids)
        unknown = [m for m, known in zip(requested, known_mask, strict=True) if not known]

        collab, content, valid = h.component_scores_from_items(requested)
        if collab is None and content is None:
            ids = h.recommend_from_items(requested, k)
            recs = []
            for movie_id in ids:
                record = self._movie(movie_id)
                record.update(score=None, collaborative_score=None, content_score=None, main_signal=None)
                recs.append(record)
            return {"strategy": "popularity_fallback", "unknown_movie_ids": unknown, "recommendations": recs}

        return {
            "strategy": "hybrid",
            "unknown_movie_ids": unknown,
            "recommendations": self._rank(collab, content, valid, valid, k),
        }

    def similar_movies(self, movie_id: int, k: int = 10) -> list[dict]:
        """Movies most similar in content (plot, genres, director, cast).

        Works for any movie in the catalogue, including ones with no ratings.
        Raises ``UnknownMovieError`` for movies with no content features.
        """
        try:
            pairs = self.hybrid.similar_items(int(movie_id), k)
        except KeyError:
            raise UnknownMovieError(movie_id) from None
        results = []
        for similar_id, similarity in pairs:
            record = self._movie(similar_id)
            record["similarity"] = round(float(similarity), 4)
            results.append(record)
        return results


    # Introspection
    def info(self) -> dict:
        h = self.hybrid
        return {
            **self.metadata,
            "model": h.name,
            "alpha": h.alpha,
            "normalization": h.normalization,
            "n_movies": int(len(h.item_ids)),
            "n_users": int(len(h._seen)),
        }
