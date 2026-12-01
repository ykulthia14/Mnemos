"""Content-based filtering: recommend movies that *look like* ones the user liked.

Collaborative filtering only knows which users rated which movies. This model
instead looks at what movies are made of - plot, tagline, genres, director,
cast (see ``features.py``) - so it needs no other users' data. That gives it two
strengths collaborative models lack:

    * New movies can be recommended immediately, even with zero ratings.
    * Recommendations come with a reason ("similar plot and director").

How it works:
    1. Every movie is a unit-length vector (TF-IDF of its text, or a sentence
       embedding), so the dot product of two movies is their cosine similarity.
    2. A user's *profile* is the weighted sum of the vectors of movies they
       rated. By default weights are rating minus the user's own average, so
       movies they loved pull the profile towards them and movies they disliked
       push it away.
    3. A movie's score is its similarity to that profile.

Profiles are computed on demand rather than stored, which keeps memory small
even on the 25M dataset. The model ranks movies but does not predict ratings
(``predicts_ratings`` is False); use it for precision@k / NDCG@k, and blend it
with a collaborative model in ``hybrid.py``.

Quick sanity check on your real data (random 80/20 split):

    python -m src.models.content_based
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from src.data.features import FeatureSet
from src.models.base import Recommender, top_k_indices

logger = logging.getLogger(__name__)

REPRESENTATIONS = ("tfidf", "embeddings")
WEIGHTINGS = ("centered", "uniform", "rating")


class ContentBased(Recommender):
    """Profile-based content recommender.

    Args:
        features: the ``FeatureSet`` from ``features.load_features()``.
        representation: ``"tfidf"`` (always available) or ``"embeddings"``
            (needs ``python -m src.data.features --embeddings``).
        weighting: how each rated movie contributes to a user's profile:
            ``"centered"``  rating minus the user's mean (loved vs disliked),
            ``"uniform"``   every rated movie counts equally ("watched it"),
            ``"rating"``    the raw star rating.

    The movie universe is every movie in ``features``, not just those seen in
    training, which is what lets it recommend brand-new movies.
    """

    name = "content_based"
    predicts_ratings = False

    def __init__(
        self, features: FeatureSet, representation: str = "tfidf", weighting: str = "centered"
    ) -> None:
        super().__init__()
        if representation not in REPRESENTATIONS:
            raise ValueError(f"representation must be one of {REPRESENTATIONS}, got '{representation}'")
        if weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}, got '{weighting}'")

        if representation == "tfidf":
            matrix = features.tfidf
        elif features.embeddings is None:
            raise ValueError(
                "No embeddings found. Run `python -m src.data.features --embeddings` first."
            )
        else:
            matrix = features.embeddings

        self.representation = representation
        self.weighting = weighting
        self.X = normalize(matrix)  # unit-length rows; works for sparse and dense input
        self.item_ids = features.movies["movieId"].to_numpy()
        self._item_index = pd.Index(self.item_ids)

    # Training: just record who rated what, and with what weight
    def fit(self, train: pd.DataFrame) -> "ContentBased":
        self.user_ids = np.sort(train["userId"].unique())
        self._user_index = pd.Index(self.user_ids)
        u = self._user_index.get_indexer(train["userId"])
        i = self._item_index.get_indexer(train["movieId"])  # -1 if the movie has no features

        ratings = train["rating"].to_numpy(dtype="float64")
        if self.weighting == "centered":
            weights = ratings - train.groupby("userId")["rating"].transform("mean").to_numpy()
        elif self.weighting == "rating":
            weights = ratings
        else:
            weights = np.ones(len(ratings))

        keep = i >= 0
        shape = (len(self.user_ids), len(self.item_ids))
        self._weights = sparse.csr_matrix((weights[keep], (u[keep], i[keep])), shape=shape)
        self._popularity = np.bincount(i[keep], minlength=shape[1]).astype("float64")

        self._remember_seen(train)
        self.is_fitted = True
        return self


    # Scoring
    def _matvec(self, vector) -> np.ndarray:
        """X @ vector as a flat float array, for sparse or dense X."""
        if sparse.issparse(self.X):
            return (self.X @ vector.T).toarray().ravel()
        return self.X @ np.asarray(vector).ravel()

    def _scores_from_weights(self, weights: sparse.csr_matrix) -> np.ndarray | None:
        """Score every movie against the profile built from a (1 x n_items) weight row.

        Returns None when the profile is empty (no usable ratings, or weights that
        cancel out exactly), so callers can fall back to popularity.
        """
        profile = weights @ self.X
        if sparse.issparse(profile):
            norm = np.sqrt(profile.multiply(profile).sum())
        else:
            norm = np.linalg.norm(profile)
        if norm < 1e-9:
            return None
        return self._matvec(profile)

    def score_items(self, user_id: int) -> np.ndarray:
        self._check_fitted()
        u = self._user_index.get_indexer([user_id])[0]
        if u < 0:
            return self._popularity  # user we know nothing about
        scores = self._scores_from_weights(self._weights[u])
        return self._popularity if scores is None else scores

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        raise NotImplementedError(
            "ContentBased ranks movies but does not predict star ratings. "
            "Use ExplicitALS (or BiasModel) for rating prediction."
        )


    # What the API and the Streamlit app call
    def similar_items(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """The k movies most similar in content, as (movieId, cosine similarity) pairs.

        Works for any movie that has features - including ones with no ratings.
        Raises KeyError for an unknown movie.
        """
        self._check_fitted()
        idx = self._item_index.get_indexer([movie_id])[0]
        if idx < 0:
            raise KeyError(f"Movie {movie_id} has no content features.")
        sims = self._matvec(self.X[idx]).astype("float64")
        sims[idx] = -np.inf  # a movie isn't "similar to itself"
        top = top_k_indices(sims, k)
        return [(int(self.item_ids[j]), float(sims[j])) for j in top]

    def _known_rows(self, movie_ids) -> np.ndarray:
        """Positions in ``item_ids`` of the given movies, ignoring unknown ones."""
        idx = self._item_index.get_indexer(np.asarray(list(movie_ids)))
        return np.unique(idx[idx >= 0])

    def score_from_items(self, movie_ids) -> np.ndarray | None:
        """Scores for every movie (aligned with ``item_ids``) for someone who likes ``movie_ids``.

        Their profile is the average of those movies' vectors. Returns None if none
        of the movies are known (or the profile is empty).
        """
        self._check_fitted()
        idx = self._known_rows(movie_ids)
        if len(idx) == 0:
            return None
        weights = sparse.csr_matrix(
            (np.ones(len(idx)), (np.zeros(len(idx), dtype=int), idx)),
            shape=(1, len(self.item_ids)),
        )
        return self._scores_from_weights(weights)

    def recommend_from_items(self, movie_ids, k: int = 10) -> list[int]:
        """Recommendations for someone not in the training data, from movies they like.

        Unknown movie IDs are ignored; if none are known, falls back to popularity.
        """
        idx = self._known_rows(movie_ids)
        scores = self.score_from_items(movie_ids)
        scores = (self._popularity if scores is None else scores).astype("float64", copy=True)
        scores[idx] = -np.inf  # never recommend what they just told us they like
        return [int(m) for m in self.item_ids[top_k_indices(scores, k)]]

    def get_params(self) -> dict:
        return {
            "representation": self.representation,
            "weighting": self.weighting,
            "n_items": len(self.item_ids),
        }


# Registry + quick check
def build_content_models(features: FeatureSet) -> list[Recommender]:
    """Fresh, unfitted content models for every representation that's available."""
    models: list[Recommender] = [ContentBased(features, representation="tfidf")]
    if features.embeddings is not None:
        models.append(ContentBased(features, representation="embeddings"))
    return models


def _demo() -> None:
    """Compare content-based against popularity and implicit ALS on a random split."""
    from src import config
    from src.data.features import load_features
    from src.models.baseline import Popularity
    from src.models.collaborative import ImplicitALS

    ratings_path = config.PROCESSED_DIR / "ratings.parquet"
    if not ratings_path.exists():
        raise FileNotFoundError(f"{ratings_path} not found. Run `python -m src.data.clean` first.")

    features = load_features()
    ratings = pd.read_parquet(ratings_path)
    rng = np.random.default_rng(config.RANDOM_SEED)
    is_train = rng.random(len(ratings)) < 0.8
    train, test = ratings[is_train], ratings[~is_train]

    models = [Popularity(), ImplicitALS(), *build_content_models(features)]
    for model in models:
        model.fit(train)

    # Rough precision@10: of the top 10 recommendations, how many did the user
    # go on to rate >= 4 in the test set? (Proper metrics come in metrics.py.)
    liked = test[test["rating"] >= 4.0].groupby("userId")["movieId"].apply(set)
    users = liked.index.to_numpy()
    users = rng.choice(users, size=min(300, len(users)), replace=False)

    print(f"\n{'model':<26}{'precision@10':>14}   (sample of {len(users)} users)")
    print("-" * 42)
    for model in models:
        hits = sum(len(liked[u] & set(model.recommend(int(u), 10))) for u in users)
        label = model.name + (f" ({model.representation})" if hasattr(model, "representation") else "")
        print(f"{label:<26}{hits / (10 * len(users)):>14.4f}")

    titles = None
    movies_path = config.PROCESSED_DIR / "movies.parquet"
    if movies_path.exists():
        titles = pd.read_parquet(movies_path).set_index("movieId")["title"]

    def label(movie_id: int) -> str:
        return str(titles.get(movie_id, movie_id)) if titles is not None else str(movie_id)

    content = next(m for m in models if isinstance(m, ContentBased))
    anchor = int(train["movieId"].value_counts().index[0])
    print(f"\nMovies similar in content to '{label(anchor)}':")
    for movie_id, sim in content.similar_items(anchor, k=8):
        print(f"  {sim:.3f}  {label(movie_id)}")

    user = int(users[0])
    favourites = train[train["userId"] == user].nlargest(5, "rating")["movieId"]
    print(f"\nUser {user} rated highly: {', '.join(label(m) for m in favourites)}")
    print("Content-based picks:      " + ", ".join(label(m) for m in content.recommend(user, 5)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _demo()



