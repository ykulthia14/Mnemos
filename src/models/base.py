"""Common interface that every recommender in this project implements.

Baselines, collaborative filtering, content-based and hybrid models all share
this API, so ``train.py`` can loop over them, ``metrics.py`` can evaluate any of
them, and the FastAPI service can serve whichever one wins.

Subclasses implement three things:
    fit(train)              learn from a ratings DataFrame
    predict(users, movies)  predicted ratings (for RMSE / MAE)
    score_items(user_id)    a relevance score for every known movie (for ranking)

``recommend`` (top-k lists, used for precision@k / NDCG@k and the API) is built
on top of ``score_items`` and is inherited for free.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MIN_RATING = 0.5
MAX_RATING = 5.0


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores, best first. ``-inf`` entries are dropped."""
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int)
    top = np.argpartition(-scores, k - 1)[:k]  # O(n) instead of a full sort
    top = top[np.argsort(-scores[top], kind="stable")]
    return top[np.isfinite(scores[top])]


class Recommender(ABC):
    name: str = "recommender"
    # False for ranking-only models (e.g. implicit ALS) whose predict() is not a rating.
    predicts_ratings: bool = True

    def __init__(self) -> None:
        # Movie IDs the model can score. score_items() returns an array aligned to this.
        self.item_ids: np.ndarray = np.array([], dtype="int32")
        self._seen: dict[int, np.ndarray] = {}  # userId -> movieIds in the training data
        self.is_fitted = False

    # ----- to implement
    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "Recommender":
        """Learn from ``train`` (columns: userId, movieId, rating). Returns self."""

    @abstractmethod
    def predict(self, user_ids, movie_ids) -> np.ndarray:
        """Predicted ratings for paired (user, movie) arrays, clipped to [0.5, 5]."""

    @abstractmethod
    def score_items(self, user_id: int) -> np.ndarray:
        """Relevance score for every movie in ``self.item_ids`` (higher = better)."""

    # ----- provided
    def get_params(self) -> dict:
        """Hyperparameters to log to MLflow. Override in subclasses."""
        return {}

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list[int]:
        """Top-k movie IDs for a user, best first.

        Movies the user rated in the training data are excluded by default,
        since recommending something they've already watched is useless. Users
        the model has never seen simply get the non-personalised ranking.
        """
        self._check_fitted()
        scores = np.asarray(self.score_items(user_id), dtype="float64").copy()

        if exclude_seen:
            seen = self._seen.get(int(user_id))
            if seen is not None and len(seen):
                scores[np.isin(self.item_ids, seen)] = -np.inf

        return [int(m) for m in self.item_ids[top_k_indices(scores, k)]]

    def seen_items(self, user_id: int) -> np.ndarray:
        """Movie IDs the user rated in the data this model was fit on (empty if unknown)."""
        return self._seen.get(int(user_id), np.array([], dtype="int32"))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Recommender":
        return joblib.load(path)

    # ----- helpers for subclasses
    def _remember_seen(self, train: pd.DataFrame) -> None:
        self._seen = {
            int(u): g.to_numpy() for u, g in train.groupby("userId", sort=False)["movieId"]
        }

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(f"{self.__class__.__name__} must be fit() before use.")

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in self.get_params().items())
        return f"{self.__class__.__name__}({params})"
