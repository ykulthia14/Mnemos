"""Collaborative filtering via matrix factorization, trained with ALS.

Both models learn a short vector ("latent factors") for every user and every
movie, so that the dot product of a user's and a movie's vectors says how well
they match. They differ in what they're trained to do:

    ExplicitALS   Predict the star rating. Learns on the residuals left over after
                  the BiasModel baseline, so factors only have to explain what
                  biases can't. Best for RMSE.
    ImplicitALS   Predict *which movies a user watches* (Hu, Koren & Volinsky 2008).
                  Treats every rating as "this user watched this", ignoring the
                  stars. Best for top-N ranking, which is what a recommender is
                  actually judged on.

Why two? A model optimised for RMSE tends to recommend obscure movies a few
people loved, which scores badly on precision@k. A model optimised for ranking
can't predict ratings. Having both lets you show that trade-off in your results.

ALS (alternating least squares) fixes the movie vectors and solves exactly for
every user vector, then fixes the users and solves for every movie, and repeats.
Each solve is a small ridge regression, so it needs only numpy and scipy.

Quick sanity check on your real data (random 80/20 split):

    python -m src.models.collaborative
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse

from src.models.base import MAX_RATING, MIN_RATING, Recommender, top_k_indices
from src.models.baseline import BiasModel

logger = logging.getLogger(__name__)

DEFAULT_JOBS = min(4, os.cpu_count() or 1)


# ALS building blocks
def _run_chunks(work, n_rows: int, n_jobs: int) -> None:
    """Call ``work(lo, hi)`` over row ranges, in parallel threads when n_jobs > 1.

    numpy releases the GIL inside its linear-algebra routines, so threads give a
    real speed-up here. Each chunk writes to its own rows, so no locking is needed.
    """
    if n_jobs <= 1 or n_rows < 1000:
        work(0, n_rows)
        return
    bounds = np.linspace(0, n_rows, n_jobs * 4 + 1, dtype=int)
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        list(pool.map(lambda lo_hi: work(*lo_hi), zip(bounds[:-1], bounds[1:], strict=True)))


def _als_step_explicit(
    matrix: sparse.csr_matrix, other: np.ndarray, reg: float, n_jobs: int
) -> np.ndarray:
    """Solve for every row's factor vector, holding ``other`` fixed (explicit ratings).

    For a row with n observed entries this is ridge regression
    ``(Y'Y + reg * n * I) x = Y'r`` (the "weighted-lambda" regularisation of
    Zhou et al. 2008, which stops heavy users/movies from being under-regularised).
    Rows with no observations stay at zero.
    """
    k = other.shape[1]
    out = np.zeros((matrix.shape[0], k))
    eye = np.eye(k)
    indptr, indices, data = matrix.indptr, matrix.indices, matrix.data

    def work(lo: int, hi: int) -> None:
        for row in range(lo, hi):
            start, end = indptr[row], indptr[row + 1]
            if start == end:
                continue
            y = other[indices[start:end]]
            a = y.T @ y + reg * (end - start) * eye
            out[row] = np.linalg.solve(a, y.T @ data[start:end])

    _run_chunks(work, matrix.shape[0], n_jobs)
    return out


def _implicit_system(
    y: np.ndarray, gram: np.ndarray, reg_eye: np.ndarray, alpha: float
) -> np.ndarray:
    """Solve one implicit-feedback ridge system for a row whose items have factors ``y``.

    Every unobserved pair counts as a weak negative (confidence 1), every observed
    one as a strong positive (confidence 1 + alpha). The trick from the paper:
    the sum over *all* items is precomputed as ``gram = Y'Y``, so each solve only
    touches the user's own items.
    """
    a = gram + alpha * (y.T @ y) + reg_eye
    b = (1.0 + alpha) * y.sum(axis=0)
    return np.linalg.solve(a, b)


def _als_step_implicit(
    matrix: sparse.csr_matrix, other: np.ndarray, reg: float, alpha: float, n_jobs: int
) -> np.ndarray:
    k = other.shape[1]
    out = np.zeros((matrix.shape[0], k))
    gram = other.T @ other
    reg_eye = reg * np.eye(k)
    indptr, indices = matrix.indptr, matrix.indices

    def work(lo: int, hi: int) -> None:
        for row in range(lo, hi):
            start, end = indptr[row], indptr[row + 1]
            if start == end:
                continue
            out[row] = _implicit_system(other[indices[start:end]], gram, reg_eye, alpha)

    _run_chunks(work, matrix.shape[0], n_jobs)
    return out


def _dot_pairs(
    users: np.ndarray, items: np.ndarray, rows: np.ndarray, cols: np.ndarray, chunk: int = 500_000
) -> np.ndarray:
    """Row-wise dot products users[rows[n]] . items[cols[n]], in chunks to bound memory."""
    out = np.empty(len(rows), dtype="float64")
    for start in range(0, len(rows), chunk):
        sl = slice(start, start + chunk)
        out[sl] = np.einsum("ij,ij->i", users[rows[sl]], items[cols[sl]])
    return out


def _rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


# Shared machinery
class _FactorModel(Recommender):
    """Common code for models that learn user and movie factor matrices."""

    def __init__(
        self,
        n_factors: int,
        reg: float,
        n_iter: int,
        seed: int = 42,
        n_jobs: int = DEFAULT_JOBS,
    ) -> None:
        super().__init__()
        self.n_factors = n_factors
        self.reg = reg
        self.n_iter = n_iter
        self.seed = seed
        self.n_jobs = n_jobs
        self.history: list[dict] = []  # per-iteration metrics, for MLflow curves

    def _index_ids(self, train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Map raw userId / movieId values to 0..n-1 positions (sorted by ID)."""
        self.user_ids = np.sort(train["userId"].unique())
        self.item_ids = np.sort(train["movieId"].unique())
        self._user_index = pd.Index(self.user_ids)
        self._item_index = pd.Index(self.item_ids)
        return (
            self._user_index.get_indexer(train["userId"]),
            self._item_index.get_indexer(train["movieId"]),
        )

    def _random_item_factors(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.normal(0.0, 0.1, (len(self.item_ids), self.n_factors))

    def _finalise(self) -> None:
        """Store compact float32 factors and the unit-length item vectors used for similarity."""
        self.user_factors = self.user_factors.astype("float32")
        self.item_factors = self.item_factors.astype("float32")
        norms = np.linalg.norm(self.item_factors, axis=1, keepdims=True)
        self._item_unit = self.item_factors / np.maximum(norms, 1e-9)
        self.is_fitted = True

    def similar_items(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """The k movies whose factor vectors point most in the same direction.

        Returns (movieId, cosine similarity) pairs, most similar first. Raises
        KeyError for a movie that wasn't in the training data.
        """
        self._check_fitted()
        idx = self._item_index.get_indexer([movie_id])[0]
        if idx < 0:
            raise KeyError(f"Movie {movie_id} is not in the training data.")
        sims = (self._item_unit @ self._item_unit[idx]).astype("float64")
        sims[idx] = -np.inf  # a movie isn't "similar to itself"
        top = top_k_indices(sims, k)
        return [(int(self.item_ids[j]), float(sims[j])) for j in top]

    def get_params(self) -> dict:
        return {"n_factors": self.n_factors, "reg": self.reg, "n_iter": self.n_iter, "seed": self.seed}



# Explicit ratings: ALS on the residuals of the bias baseline
class ExplicitALS(_FactorModel):
    """Rating = mu + b_u + b_i + (user factors . movie factors).

    The bias terms come from ``BiasModel``; ALS then learns factors for what's
    left over. Starting from a strong baseline means the factors only need to
    capture taste (e.g. "likes slow-burn sci-fi"), not general popularity.

    Hyperparameters are sensible starting points, not tuned values. Tune
    ``n_factors`` and ``reg`` against a validation set (that's what MLflow is for).
    """

    name = "als_explicit"

    def __init__(
        self,
        n_factors: int = 32,
        reg: float = 0.1,
        n_iter: int = 15,
        seed: int = 42,
        n_jobs: int = DEFAULT_JOBS,
    ) -> None:
        super().__init__(n_factors, reg, n_iter, seed, n_jobs)

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame | None = None) -> "ExplicitALS":
        """Fit on ``train``. If ``validation`` is given, its RMSE is tracked each
        iteration in ``self.history`` (never used to train)."""
        self.bias_model = BiasModel().fit(train)
        u, i = self._index_ids(train)

        base = self.bias_model.predict_raw(train["userId"], train["movieId"])
        residual = train["rating"].to_numpy(dtype="float64") - base
        shape = (len(self.user_ids), len(self.item_ids))
        by_user = sparse.csr_matrix((residual, (u, i)), shape=shape)  # keeps explicit zeros
        by_item = by_user.T.tocsr()

        self.item_factors = self._random_item_factors()
        self.user_factors = np.zeros((shape[0], self.n_factors))
        self.history = []

        for iteration in range(1, self.n_iter + 1):
            start = time.perf_counter()
            self.user_factors = _als_step_explicit(by_user, self.item_factors, self.reg, self.n_jobs)
            self.item_factors = _als_step_explicit(by_item, self.user_factors, self.reg, self.n_jobs)

            record = {
                "iteration": iteration,
                "train_rmse": _rmse(residual - _dot_pairs(self.user_factors, self.item_factors, u, i)),
            }
            if validation is not None:
                preds = self._predict_raw(validation["userId"], validation["movieId"])
                record["val_rmse"] = _rmse(validation["rating"].to_numpy() - preds)
            self.history.append(record)
            logger.info(
                "ALS iter %2d/%d  %s  (%.1fs)",
                iteration,
                self.n_iter,
                "  ".join(f"{k}={v:.4f}" for k, v in record.items() if k != "iteration"),
                time.perf_counter() - start,
            )

        self._remember_seen(train)
        self._finalise()
        return self

    def _predict_raw(self, user_ids, movie_ids) -> np.ndarray:
        user_ids, movie_ids = np.asarray(user_ids), np.asarray(movie_ids)
        out = self.bias_model.predict_raw(user_ids, movie_ids)
        u = self._user_index.get_indexer(user_ids)
        i = self._item_index.get_indexer(movie_ids)
        known = (u >= 0) & (i >= 0)  # unknown users/movies just keep their bias-only prediction
        out[known] += _dot_pairs(self.user_factors, self.item_factors, u[known], i[known])
        return np.clip(out, MIN_RATING, MAX_RATING)

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        self._check_fitted()
        return self._predict_raw(user_ids, movie_ids).astype("float32")

    def score_items(self, user_id: int) -> np.ndarray:
        """Predicted rating (unclipped, so top movies stay distinguishable) for every movie."""
        self._check_fitted()
        scores = self.bias_model.score_items(user_id)  # aligned with item_ids (both sorted)
        u = self._user_index.get_indexer([user_id])[0]
        if u >= 0:
            scores = scores + self.item_factors @ self.user_factors[u]
        return scores


# Implicit feedback: ALS for ranking
class ImplicitALS(_FactorModel):
    """Learns which movies a user is likely to watch, ignoring the star values.

    Every (user, movie) rating is treated as a positive interaction with
    confidence ``1 + alpha``; unrated pairs are weak negatives. Because it never
    predicts a rating, ``predict`` is unavailable and ``predicts_ratings`` is False.

    ``positive_threshold`` optionally counts only ratings >= that value as
    interactions (e.g. 3.5 = "movies they liked"); None counts every rating.
    Users the model has never seen get the popularity ranking.
    """

    name = "als_implicit"
    predicts_ratings = False

    def __init__(
        self,
        n_factors: int = 64,
        reg: float = 0.1,
        n_iter: int = 15,
        alpha: float = 15.0,
        positive_threshold: float | None = None,
        seed: int = 42,
        n_jobs: int = DEFAULT_JOBS,
    ) -> None:
        super().__init__(n_factors, reg, n_iter, seed, n_jobs)
        self.alpha = alpha
        self.positive_threshold = positive_threshold

    def fit(self, train: pd.DataFrame) -> "ImplicitALS":
        u, i = self._index_ids(train)  # index everyone, so the movie universe stays complete
        if self.positive_threshold is not None:
            keep = train["rating"].to_numpy() >= self.positive_threshold
            u, i = u[keep], i[keep]

        shape = (len(self.user_ids), len(self.item_ids))
        by_user = sparse.csr_matrix((np.ones(len(u)), (u, i)), shape=shape)
        by_item = by_user.T.tocsr()
        self._popularity = np.bincount(i, minlength=shape[1]).astype("float64")

        self.item_factors = self._random_item_factors()
        self.user_factors = np.zeros((shape[0], self.n_factors))
        self.history = []

        for iteration in range(1, self.n_iter + 1):
            start = time.perf_counter()
            self.user_factors = _als_step_implicit(
                by_user, self.item_factors, self.reg, self.alpha, self.n_jobs
            )
            self.item_factors = _als_step_implicit(
                by_item, self.user_factors, self.reg, self.alpha, self.n_jobs
            )
            logger.info(
                "Implicit ALS iter %2d/%d  (%.1fs)", iteration, self.n_iter, time.perf_counter() - start
            )

        self._gram = self.item_factors.T @ self.item_factors  # kept for fold-in of new users
        self._remember_seen(train)
        self._finalise()
        return self

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        raise NotImplementedError(
            "ImplicitALS ranks movies but does not predict star ratings. "
            "Use ExplicitALS (or BiasModel) for rating prediction."
        )

    def score_items(self, user_id: int) -> np.ndarray:
        self._check_fitted()
        u = self._user_index.get_indexer([user_id])[0]
        if u < 0:
            return self._popularity  # cold-start user
        return self.item_factors @ self.user_factors[u]

    def _known_rows(self, movie_ids) -> np.ndarray:
        """Positions in ``item_ids`` of the given movies, ignoring unknown ones."""
        idx = self._item_index.get_indexer(np.asarray(list(movie_ids)))
        return np.unique(idx[idx >= 0])

    def score_from_items(self, movie_ids) -> np.ndarray | None:
        """Scores for every movie (aligned with ``item_ids``) for someone who likes ``movie_ids``.

        Builds a temporary user vector from those movies with the same solve ALS
        uses for real users, so no retraining is needed. Returns None if none of
        the movies are known.
        """
        self._check_fitted()
        idx = self._known_rows(movie_ids)
        if len(idx) == 0:
            return None
        y = self.item_factors[idx].astype("float64")
        reg_eye = self.reg * np.eye(self.n_factors)
        user_vector = _implicit_system(y, self._gram, reg_eye, self.alpha)
        return (self.item_factors @ user_vector).astype("float64")

    def recommend_from_items(self, movie_ids, k: int = 10) -> list[int]:
        """Recommendations for someone who isn't in the training data.

        Uses ``score_from_items`` (the "pick a few favourites" box in the Streamlit
        app). Unknown movie IDs are ignored; if none are known, falls back to the
        popularity ranking.
        """
        idx = self._known_rows(movie_ids)
        scores = self.score_from_items(movie_ids)
        if scores is None:
            scores = self._popularity.copy()
        scores[idx] = -np.inf  # don't recommend what they just told us they like
        return [int(m) for m in self.item_ids[top_k_indices(scores, k)]]

    def get_params(self) -> dict:
        return {
            **super().get_params(),
            "alpha": self.alpha,
            "positive_threshold": self.positive_threshold,
        }



# Registry + quick check
def build_collaborative_models() -> list[Recommender]:
    """Fresh, unfitted instances of every collaborative model (used by train.py)."""
    return [ExplicitALS(), ImplicitALS()]


def _demo() -> None:
    """Fit both models on a random 80/20 split of the real ratings and eyeball the results."""
    from src import config

    ratings_path = config.PROCESSED_DIR / "ratings.parquet"
    if not ratings_path.exists():
        raise FileNotFoundError(f"{ratings_path} not found. Run `python -m src.data.clean` first.")

    ratings = pd.read_parquet(ratings_path)
    rng = np.random.default_rng(config.RANDOM_SEED)
    is_train = rng.random(len(ratings)) < 0.8
    train, test = ratings[is_train], ratings[~is_train]

    def test_rmse(model: Recommender) -> float:
        return _rmse(test["rating"].to_numpy() - model.predict(test["userId"], test["movieId"]))

    bias = BiasModel().fit(train)
    als = ExplicitALS().fit(train, validation=test)
    print(f"\nRMSE  BiasModel: {test_rmse(bias):.4f}   ExplicitALS: {test_rmse(als):.4f}")

    implicit = ImplicitALS().fit(train)

    titles = None
    movies_path = config.PROCESSED_DIR / "movies.parquet"
    if movies_path.exists():
        titles = pd.read_parquet(movies_path).set_index("movieId")["title"]

    def label(movie_id: int) -> str:
        return titles.get(movie_id, str(movie_id)) if titles is not None else str(movie_id)

    anchor = int(train["movieId"].value_counts().index[0])
    print(f"\nMovies similar to '{label(anchor)}' (ImplicitALS):")
    for movie_id, sim in implicit.similar_items(anchor, k=8):
        print(f"  {sim:.3f}  {label(movie_id)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _demo()
