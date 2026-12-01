"""Train / validation / test split for ratings.

Each user's ratings are sorted by time. Their oldest ratings go to train, the
next slice to validation and the most recent to test, so a model is always asked
to predict a user's *future* from their *past*. A random split would instead let
the model peek at ratings made after the ones it is tested on.

Why three sets: hyperparameters (ALS settings, hybrid weights, ...) are tuned on
validation. Test is touched once, at the end, to report the final numbers, so
it isn't contaminated by the tuning.

Caveat: the split is chronological *per user*, not global. A user's test ratings
can be older than another user's training ratings, so a small amount of "future"
collaborative information is available at training time. A global cut-off avoids
that but leaves many users with no history, which makes comparisons noisier.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def chronological_split(
    ratings: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    min_ratings: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ratings into (train, val, test), per user, by time.

    Users with fewer than ``min_ratings`` ratings go entirely to train: there is
    too little history to both learn from and be tested on. Every other user has
    at least one rating in each of val and test, and every user appears in train.
    """
    if val_frac + test_frac >= 1:
        raise ValueError("val_frac + test_frac must be below 1.")

    df = ratings.sort_values(["userId", "timestamp", "movieId"], kind="stable").reset_index(drop=True)
    by_user = df.groupby("userId")["movieId"]
    n_ratings = by_user.transform("size").to_numpy()
    from_end = by_user.cumcount(ascending=False).to_numpy()  # 0 = the user's latest rating

    eligible = n_ratings >= min_ratings
    n_test = np.where(eligible, np.maximum(1, np.floor(n_ratings * test_frac)), 0)
    n_val = np.where(eligible, np.maximum(1, np.floor(n_ratings * val_frac)), 0)

    is_test = from_end < n_test
    is_val = ~is_test & (from_end < n_test + n_val)

    train = df[~is_test & ~is_val].reset_index(drop=True)
    val = df[is_val].reset_index(drop=True)
    test = df[is_test].reset_index(drop=True)

    logger.info(
        "Split: train %d | val %d | test %d ratings (%d users have val/test data)",
        len(train),
        len(val),
        len(test),
        val["userId"].nunique(),
    )
    return train, val, test
