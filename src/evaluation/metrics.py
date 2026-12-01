"""Evaluation metrics and the shared ranking-evaluation protocol.

Two kinds of metric:

    rating prediction   RMSE, MAE                          (rating models only)
    top-N ranking       Precision@k, Recall@k, NDCG@k       (every model)

Comparing recommenders fairly means every model must be judged on *exactly* the
same terms. ``build_ranking_eval_set`` fixes those terms once:

    * the same users      (those with at least one relevant held-out movie)
    * the same candidates (the movies every model is allowed to recommend)
    * the same relevance  (a held-out rating >= RELEVANCE_THRESHOLD)

and ``evaluate_ranking`` then scores any ``Recommender`` against it. Movies a
user already rated in the data the model was fit on are never recommended.

Metric definitions (binary relevance, averaged over users):
    Precision@k = relevant movies in the top k / k
    Recall@k    = relevant movies in the top k / all relevant movies for the user
    NDCG@k      = DCG@k / ideal DCG@k, where a hit at rank r is worth 1/log2(r+1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.models.base import Recommender, top_k_indices

RELEVANCE_THRESHOLD = 4.0
DEFAULT_K = 10

# Rating metrics
def rmse(y_true, y_pred) -> float:
    diff = np.asarray(y_true, dtype="float64") - np.asarray(y_pred, dtype="float64")
    return float(np.sqrt(np.mean(diff**2)))

def mae(y_true, y_pred) -> float:
    diff = np.asarray(y_true, dtype="float64") - np.asarray(y_pred, dtype="float64")
    return float(np.mean(np.abs(diff)))

def evaluate_rating(model: Recommender, target: pd.DataFrame) -> dict[str, float | int]:
    """Evaluate a fitted rating predictor on held-out (userId, movieId, rating) rows.

    Return the metric keys expected by src.train. Ranking-only models must not
    be passed here; their evaluation uses evaluate_ranking instead.
    """
    if not model.predicts_ratings:
        raise ValueError(f"{model.name} does not predict ratings")
    if target.empty:
        raise ValueError("Cannot evaluate rating predictions on an empty target set")

    actual = target["rating"].to_numpy(dtype="float64")
    predicted = np.asarray(
        model.predict(target["userId"].to_numpy(), target["movieId"].to_numpy()),
        dtype="float64",
    )
    if predicted.shape != actual.shape:
        raise ValueError(f"Prediction shape {predicted.shape} does not match ratings {actual.shape}")
    if not np.all(np.isfinite(predicted)):
        raise ValueError("Rating predictions must all be finite")
    return {"rmse": rmse(actual, predicted), "mae": mae(actual, predicted), "n_rated": len(actual)}


# Ranking metrics for a single user
def ranking_metrics(ranked_ids, relevant_ids, k: int = DEFAULT_K) -> tuple[float, float, float]:
    """(precision@k, recall@k, ndcg@k) for one user's ranked list."""
    relevant = np.asarray(relevant_ids)
    if len(relevant) == 0:
        return 0.0, 0.0, 0.0


    hits = np.isin(np.asarray(ranked_ids)[:k], relevant)
    n_hits = int(hits.sum())

    discounts = 1.0 / np.log2(np.arange(2, k + 2))  # rank 1 -> 1/log2(2), rank 2 -> 1/log2(3), ...
    dcg = float((hits * discounts[: len(hits)]).sum())
    ideal_dcg = float(discounts[: min(len(relevant), k)].sum())
    return n_hits / k, n_hits / len(relevant), dcg / ideal_dcg

def top_k_allowed(scores, allowed: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k best-scoring entries among those where ``allowed`` is True."""
    s = np.where(allowed, np.asarray(scores, dtype="float64"), -np.inf)
    s[np.isnan(s)] = -np.inf
    return top_k_indices(s, k)


# The shared evaluation set
@dataclass
class RankingEvalSet:
    """Everything that must be identical across models for a fair comparison."""
    candidate_ids: np.ndarray  # movies any model may recommend
    users: np.ndarray  # eligible users, sorted
    relevant: dict[int, np.ndarray]  # userId -> held-out movies they liked
    relevance_threshold: float

    def __len__(self) -> int:
        return len(self.users)

    def candidate_mask(self, item_ids: np.ndarray) -> np.ndarray:
        """Boolean mask over a model's ``item_ids`` marking the allowed candidates."""
        return np.isin(item_ids, self.candidate_ids)

    def describe(self) -> str:
        return (
            f"{len(self.users)} eligible users | {len(self.candidate_ids)} candidate movies | "
            f"relevant = held-out rating >= {self.relevance_threshold}"
        )



def build_ranking_eval_set(
    train: pd.DataFrame,
    target: pd.DataFrame,
    candidate_ids,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
    max_users: int | None = None,
    seed: int = 42,
) -> RankingEvalSet:
    """Define who is evaluated, what can be recommended, and what counts as a hit.

    Args:
        train: the ratings the models are fit on (users must appear here).
        target: held-out ratings to evaluate against (validation or test).
        candidate_ids: movies that every compared model is able to recommend.
        max_users: optionally evaluate a random sample of users. Leave as None to
            use every eligible user; small samples make differences between
            models noisy. The sample is seeded, so all models see the same users.
    """
    candidates = np.unique(np.asarray(candidate_ids))
    known_users = train["userId"].unique()

    liked = target[
        (target["rating"] >= relevance_threshold)
        & target["movieId"].isin(candidates)
        & target["userId"].isin(known_users)
    ]
    users = np.sort(liked["userId"].unique())
    if max_users is not None and len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, size=max_users, replace=False))

    grouped = liked[liked["userId"].isin(users)].groupby("userId")["movieId"]
    relevant = {int(u): g.to_numpy() for u, g in grouped}
    return RankingEvalSet(candidates, users, relevant, relevance_threshold)

# Evaluating a model
@dataclass
class RankingResult:
    metrics: dict[str, float]  # averages over users
    per_user: pd.DataFrame  # one row per user (for significance tests)


def evaluate_ranking(
    model: Recommender,
    eval_set: RankingEvalSet,
    k: int = DEFAULT_K,
    extra_metrics: Callable[[int, np.ndarray], dict[str, float]] | None = None,
) -> RankingResult:
    """Score a fitted model on the shared evaluation set.

    ``extra_metrics(user_id, recommended_movie_ids)`` may return additional
    per-user numbers (e.g. diagnostics) to be averaged alongside the standard ones.
    """
    candidate_mask = eval_set.candidate_mask(model.item_ids)
    rows = []
    for user in eval_set.users:
        user = int(user)
        seen = np.isin(model.item_ids, model.seen_items(user))
        top = top_k_allowed(model.score_items(user), candidate_mask & ~seen, k)
        ranked = model.item_ids[top]

        precision, recall, ndcg = ranking_metrics(ranked, eval_set.relevant[user], k)
        row = {"userId": user, "precision": precision, "recall": recall, "ndcg": ndcg}
        if extra_metrics is not None:
            row.update(extra_metrics(user, ranked))
        rows.append(row)

    per_user = pd.DataFrame(rows)
    metrics = {
        f"precision@{k}": per_user["precision"].mean(),
        f"recall@{k}": per_user["recall"].mean(),
        f"ndcg@{k}": per_user["ndcg"].mean(),
    }
    for col in per_user.columns.difference(["userId", "precision", "recall", "ndcg"]):
        metrics[col] = per_user[col].mean()
    metrics["n_users"] = len(per_user)
    return RankingResult(metrics, per_user)


# Is a difference real?
def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Mean of (a - b) over users with a 95% bootstrap confidence interval.

    ``a`` and ``b`` are per-user scores of two models on the *same* users. If the
    interval contains 0, the models can't be told apart on this evaluation set.
    """
    diff = np.asarray(a, dtype="float64") - np.asarray(b, dtype="float64")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(0, n_boot, 100):  # chunked so huge user counts don't exhaust memory
        idx = rng.integers(0, len(diff), size=(min(100, n_boot), len(diff)))
        means.append(diff[idx].mean(axis=1))
    means = np.concatenate(means)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
