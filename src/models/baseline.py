"""Baseline recommenders: the numbers every fancier model has to beat.

Four models, from dumbest to smartest:

    GlobalMean   predicts the average rating for everything
    Popularity   recommends the most-rated movies (the classic ranking baseline)
    MovieMean    each movie's smoothed average rating
    BiasModel    global mean + user bias + movie bias (a surprisingly strong baseline)

If matrix factorization can't clearly beat BiasModel on RMSE, or Popularity on
NDCG@10, something is wrong - which is exactly why we measure them first.

Quick sanity check on your real data (random 80/20 split, RMSE only):

    python -m src.models.baseline
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from src.data.features import compute_movie_stats
from src.models.base import MAX_RATING, MIN_RATING, Recommender

logger = logging.getLogger(__name__)


def _lookup(values: pd.Series, keys, default: float) -> np.ndarray:
    """Vectorised dict-style lookup: values[key], or ``default`` for unknown keys."""
    return pd.Series(np.asarray(keys)).map(values).fillna(default).to_numpy(dtype="float64")


# --------------------------------------------------------------------------- #
# 1. Global mean
# --------------------------------------------------------------------------- #
class GlobalMean(Recommender):
    """Predicts the training-set average rating for every (user, movie) pair.

    The floor for RMSE. It has no notion of preference, so its ranking is
    arbitrary - don't read anything into its precision@k.
    """

    name = "global_mean"

    def fit(self, train: pd.DataFrame) -> "GlobalMean":
        self.global_mean = float(train["rating"].mean())
        self.item_ids = np.sort(train["movieId"].unique())
        self._remember_seen(train)
        self.is_fitted = True
        return self

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        self._check_fitted()
        return np.full(len(np.asarray(movie_ids)), self.global_mean, dtype="float32")

    def score_items(self, user_id: int) -> np.ndarray:
        self._check_fitted()
        return np.zeros(len(self.item_ids))


# --------------------------------------------------------------------------- #
# 2. Popularity
# --------------------------------------------------------------------------- #
class Popularity(Recommender):
    """Ranks movies by how many ratings they received in the training data.

    The standard non-personalised ranking baseline: surprisingly hard to beat
    on precision@k, because popular movies are popular for a reason. Ratings
    are predicted as the global mean.
    """

    name = "popularity"

    def fit(self, train: pd.DataFrame) -> "Popularity":
        self.global_mean = float(train["rating"].mean())
        counts = train["movieId"].value_counts().sort_index()
        self.item_ids = counts.index.to_numpy()
        self._counts = counts.to_numpy(dtype="float64")
        self._remember_seen(train)
        self.is_fitted = True
        return self

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        self._check_fitted()
        return np.full(len(np.asarray(movie_ids)), self.global_mean, dtype="float32")

    def score_items(self, user_id: int) -> np.ndarray:
        self._check_fitted()
        return self._counts


# --------------------------------------------------------------------------- #
# 3. Movie mean (Bayesian-smoothed)
# --------------------------------------------------------------------------- #
class MovieMean(Recommender):
    """Each movie's average rating, shrunk towards the global mean.

    Without smoothing, a movie with one 5-star rating would outrank a classic
    averaging 4.6 over 10,000 ratings. ``prior_weight`` is the number of
    "virtual" average ratings every movie starts with. Unseen movies fall back
    to the global mean.
    """

    name = "movie_mean"

    def __init__(self, prior_weight: int = 10) -> None:
        super().__init__()
        self.prior_weight = prior_weight

    def fit(self, train: pd.DataFrame) -> "MovieMean":
        self.global_mean = float(train["rating"].mean())
        stats = compute_movie_stats(train, prior_weight=self.prior_weight).sort_values("movieId")
        self._item_score = stats.set_index("movieId")["bayes_rating"]
        self.item_ids = self._item_score.index.to_numpy()
        self._remember_seen(train)
        self.is_fitted = True
        return self

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        self._check_fitted()
        return _lookup(self._item_score, movie_ids, self.global_mean).astype("float32")

    def score_items(self, user_id: int) -> np.ndarray:
        self._check_fitted()
        return self._item_score.to_numpy()

    def get_params(self) -> dict:
        return {"prior_weight": self.prior_weight}


# --------------------------------------------------------------------------- #
# 4. User + movie biases
# --------------------------------------------------------------------------- #
class BiasModel(Recommender):
    """Predicts  r(u, i) = mu + b_u + b_i.

    mu is the global mean, b_u captures that some users rate generously and
    others harshly, and b_i that some movies are simply better liked. The
    biases are fit by alternating regularised least squares, a few passes of
    which converge quickly. This is the "baseline predictor" from the Netflix
    Prize literature and the first thing collaborative filtering must beat.

    Because b_u is the same for every movie, the *ranking* for a user is just
    the movie biases; personalisation only shows up in the rating predictions.
    """

    name = "bias_model"

    def __init__(self, reg_user: float = 15.0, reg_item: float = 10.0, n_iter: int = 10) -> None:
        super().__init__()
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.n_iter = n_iter

    def fit(self, train: pd.DataFrame) -> "BiasModel":
        self.global_mean = float(train["rating"].mean())
        u_codes, u_ids = pd.factorize(train["userId"].to_numpy())
        i_codes, i_ids = pd.factorize(train["movieId"].to_numpy())
        n_users, n_items = len(u_ids), len(i_ids)

        residual = train["rating"].to_numpy(dtype="float64") - self.global_mean
        user_counts = np.bincount(u_codes, minlength=n_users)
        item_counts = np.bincount(i_codes, minlength=n_items)

        b_user = np.zeros(n_users)
        b_item = np.zeros(n_items)
        for _ in range(self.n_iter):
            b_item = np.bincount(
                i_codes, weights=residual - b_user[u_codes], minlength=n_items
            ) / (self.reg_item + item_counts)
            b_user = np.bincount(
                u_codes, weights=residual - b_item[i_codes], minlength=n_users
            ) / (self.reg_user + user_counts)

        order = np.argsort(i_ids)  # keep item_ids sorted, like the other models
        self.item_ids = i_ids[order]
        self._item_bias = pd.Series(b_item[order], index=self.item_ids)
        self._user_bias = pd.Series(b_user, index=u_ids)
        self._remember_seen(train)
        self.is_fitted = True
        return self

    def predict_raw(self, user_ids, movie_ids) -> np.ndarray:
        """mu + b_u + b_i, *not* clipped to the rating scale (used by models built on top)."""
        self._check_fitted()
        # Unknown users / movies get a bias of 0, i.e. fall back to the global mean.
        b_u = _lookup(self._user_bias, user_ids, 0.0)
        b_i = _lookup(self._item_bias, movie_ids, 0.0)
        return self.global_mean + b_u + b_i

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        return np.clip(self.predict_raw(user_ids, movie_ids), MIN_RATING, MAX_RATING).astype("float32")

    def score_items(self, user_id: int) -> np.ndarray:
        self._check_fitted()
        b_u = float(self._user_bias.get(int(user_id), 0.0))
        return self.global_mean + b_u + self._item_bias.to_numpy()

    def get_params(self) -> dict:
        return {"reg_user": self.reg_user, "reg_item": self.reg_item, "n_iter": self.n_iter}


# --------------------------------------------------------------------------- #
# Registry + quick check
# --------------------------------------------------------------------------- #
def build_baselines() -> list[Recommender]:
    """Fresh, unfitted instances of every baseline (used by train.py)."""
    return [GlobalMean(), Popularity(), MovieMean(), BiasModel()]


def _rmse(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def _demo() -> None:
    """Fit every baseline on a random 80/20 split of the real ratings and print RMSE.

    This is only a smoke test. The proper train/test protocol (and ranking
    metrics) belong in train.py and evaluation/metrics.py.
    """
    from src import config

    path = config.PROCESSED_DIR / "ratings.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data.clean` first.")

    ratings = pd.read_parquet(path)
    rng = np.random.default_rng(config.RANDOM_SEED)
    is_train = rng.random(len(ratings)) < 0.8
    train, test = ratings[is_train], ratings[~is_train]
    logger.info("Train: %d ratings | Test: %d ratings", len(train), len(test))

    print(f"\n{'model':<14}{'RMSE':>8}{'fit (s)':>10}")
    print("-" * 32)
    for model in build_baselines():
        start = time.perf_counter()
        model.fit(train)
        elapsed = time.perf_counter() - start
        preds = model.predict(test["userId"], test["movieId"])
        print(f"{model.name:<14}{_rmse(test['rating'].to_numpy(), preds):>8.4f}{elapsed:>10.2f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _demo()




