"""Build movie features for the content-based and hybrid models.

Usage (from the project root, after running clean.py):

    python -m src.data.features                  # tabular features + TF-IDF
    python -m src.data.features --embeddings     # also sentence embeddings

Outputs (in data/processed/), all row-aligned with ``movie_features.parquet``:
    movie_features.parquet   : movieId, year, decade, runtime, TMDB stats,
                               genre_* multi-hot columns, content_text
    tfidf_matrix.npz         : sparse TF-IDF matrix of the content text
    tfidf_vectorizer.joblib  : the fitted vectorizer (to embed new text later)
    embeddings.npy           : dense sentence embeddings (only with --embeddings)

Row i of every matrix describes the movie in row i of movie_features.parquet.

NOTE ON LEAKAGE: everything here uses only movie *content*, never ratings, so
it is safe to build once before splitting data. Rating-derived features (mean
rating, popularity, ...) must be computed on the training split only; use
``compute_movie_stats`` from the training code for that.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config

logger = logging.getLogger(__name__)

FEATURES_PATH = config.PROCESSED_DIR / "movie_features.parquet"
TFIDF_MATRIX_PATH = config.PROCESSED_DIR / "tfidf_matrix.npz"
TFIDF_VECTORIZER_PATH = config.PROCESSED_DIR / "tfidf_vectorizer.joblib"
EMBEDDINGS_PATH = config.PROCESSED_DIR / "embeddings.npy"

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _as_list(value) -> list:
    """Normalise list-like cells (lists, numpy arrays, None, NaN) to a plain list.

    Parquet returns list columns as numpy arrays, and missing values as None/NaN.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return []
    return [str(value)]


def _slug(text: str) -> str:
    """'Christopher Nolan' -> 'christopher_nolan' (keeps names as one token).

    Letters from any script are kept ('宮崎駿', 'Amélie'), so people with non-Latin or
    accented names don't collapse into an empty token. Returns '' only if the text has no
    letters or digits at all; callers skip those.
    """
    return re.sub(r"\W+", "_", str(text).lower()).strip("_")


def _tokens(prefix: str, values) -> str:
    """Space-separated ``prefix_slug`` tokens, skipping values that have no usable slug."""
    return " ".join(f"{prefix}_{slug}" for slug in (_slug(v) for v in values) if slug)


def _numeric_col(df: pd.DataFrame, name: str) -> pd.Series:
    """Return a column as float, or all-NaN if it doesn't exist (e.g. no TMDB data)."""
    if name not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[name], errors="coerce").astype("float64")


# --------------------------------------------------------------------------- #
# Tabular features
# --------------------------------------------------------------------------- #
def build_genre_features(movies: pd.DataFrame) -> pd.DataFrame:
    """Multi-hot encode genres: one int8 column per genre, named ``genre_<slug>``."""
    genre_lists = movies["genres"].apply(_as_list)
    all_genres = sorted({g for genres in genre_lists for g in genres})

    data = {
        f"genre_{_slug(g)}": genre_lists.apply(lambda gs, g=g: int(g in gs)).astype("int8")
        for g in all_genres
    }
    return pd.DataFrame(data, index=movies.index)


def build_basic_features(movies: pd.DataFrame) -> pd.DataFrame:
    """Year, decade, runtime, and TMDB's own popularity statistics."""
    year = _numeric_col(movies, "year")
    out = pd.DataFrame(index=movies.index)
    out["movieId"] = movies["movieId"].astype("int32")
    out["year"] = year.astype("Int16")
    out["decade"] = ((year // 10) * 10).astype("Int16")
    out["runtime"] = _numeric_col(movies, "runtime")
    out["tmdb_vote_average"] = _numeric_col(movies, "vote_average")
    out["tmdb_vote_count"] = _numeric_col(movies, "vote_count")
    return out


# --------------------------------------------------------------------------- #
# Text features
# --------------------------------------------------------------------------- #
def build_content_text(movies: pd.DataFrame) -> pd.Series:
    """Combine everything descriptive about a movie into one text string.

    Names (directors, actors) and genres become single tokens such as
    ``dir_christopher_nolan`` so "Christopher" and "Nolan" aren't split up, and
    so the model can tell a director apart from a plot word.
    """

    def _text(value) -> str:
        return "" if value is None or (not isinstance(value, str) and pd.isna(value)) else str(value)

    def _row(row: pd.Series) -> str:
        parts = [
            _text(row.get("title_clean")),
            _text(row.get("tagline")),
            _text(row.get("overview")),
            _tokens("genre", _as_list(row.get("genres"))),
            _tokens("dir", _as_list(row.get("directors"))),
            _tokens("cast", _as_list(row.get("cast"))[:5]),
        ]
        return " ".join(p for p in parts if p).strip()

    return movies.apply(_row, axis=1)


def build_tfidf(
    texts: pd.Series, max_features: int = 50_000, ngram_range: tuple[int, int] = (1, 2)
) -> tuple[TfidfVectorizer, sparse.csr_matrix]:
    """Fit a TF-IDF vectorizer on the content text. Rows are L2-normalised, so a
    dot product between two rows is their cosine similarity."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,  # ignore terms that appear in only one movie
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix.tocsr()


def build_embeddings(
    texts: pd.Series, model_name: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 64
) -> np.ndarray:
    """Encode content text with a sentence-transformers model (L2-normalised).

    Requires ``pip install sentence-transformers`` (a large install, so it is
    imported lazily and only needed when --embeddings is used).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for --embeddings. "
            "Install it with: pip install sentence-transformers"
        ) from exc

    logger.info("Encoding %d movies with %s", len(texts), model_name)
    model = SentenceTransformer(model_name)
    return model.encode(
        texts.tolist(),
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")


# --------------------------------------------------------------------------- #
# Rating-derived features (call on the TRAINING split only)
# --------------------------------------------------------------------------- #
def compute_movie_stats(train_ratings: pd.DataFrame, prior_weight: int = 10) -> pd.DataFrame:
    """Per-movie rating count, mean, and Bayesian-smoothed mean.

    The smoothed mean pulls movies with few ratings towards the global mean, so
    a movie with a single 5-star rating doesn't outrank a classic with 10,000
    ratings averaging 4.5. ``prior_weight`` is how many "virtual" average
    ratings each movie starts with.

    Pass ONLY training ratings; using the full dataset leaks test information.
    """
    global_mean = train_ratings["rating"].mean()
    stats = train_ratings.groupby("movieId")["rating"].agg(n_ratings="count", mean_rating="mean")
    stats["bayes_rating"] = (stats["n_ratings"] * stats["mean_rating"] + prior_weight * global_mean) / (
        stats["n_ratings"] + prior_weight
    )
    return stats.reset_index()


# --------------------------------------------------------------------------- #
# Pipeline and loading
# --------------------------------------------------------------------------- #
def run(use_embeddings: bool = False, embedding_model: str = DEFAULT_EMBEDDING_MODEL) -> None:
    movies_path = config.PROCESSED_DIR / "movies.parquet"
    if not movies_path.exists():
        raise FileNotFoundError(
            f"{movies_path} not found. Run `python -m src.data.clean` first."
        )

    movies = pd.read_parquet(movies_path).reset_index(drop=True)
    logger.info("Building features for %d movies", len(movies))

    basic = build_basic_features(movies)
    genres = build_genre_features(movies)
    texts = build_content_text(movies)

    features = pd.concat([basic, genres], axis=1)
    features["content_text"] = texts
    features.to_parquet(FEATURES_PATH, index=False)
    logger.info("Saved %d columns (%d genres) to %s", features.shape[1], genres.shape[1], FEATURES_PATH)

    vectorizer, tfidf = build_tfidf(texts)
    sparse.save_npz(TFIDF_MATRIX_PATH, tfidf)
    joblib.dump(vectorizer, TFIDF_VECTORIZER_PATH)
    logger.info("TF-IDF matrix: %s, %d non-zero entries", tfidf.shape, tfidf.nnz)

    if use_embeddings:
        embeddings = build_embeddings(texts, model_name=embedding_model)
        np.save(EMBEDDINGS_PATH, embeddings)
        logger.info("Embeddings: %s saved to %s", embeddings.shape, EMBEDDINGS_PATH)

    with_overview = movies["overview"].notna().mean() if "overview" in movies.columns else 0.0
    logger.info("Movies with a plot summary: %.1f%%", with_overview * 100)


@dataclass
class FeatureSet:
    """Everything the models need, loaded from disk and row-aligned."""

    movies: pd.DataFrame  # movie_features.parquet
    tfidf: sparse.csr_matrix  # (n_movies, n_terms)
    embeddings: np.ndarray | None  # (n_movies, dim) or None if not built

    @property
    def movie_id_to_row(self) -> dict[int, int]:
        return {int(mid): i for i, mid in enumerate(self.movies["movieId"])}

    @property
    def genre_columns(self) -> list[str]:
        return [c for c in self.movies.columns if c.startswith("genre_")]


def load_features() -> FeatureSet:
    """Load the files written by ``run()``."""
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"{FEATURES_PATH} not found. Run `python -m src.data.features` first."
        )
    movies = pd.read_parquet(FEATURES_PATH)
    tfidf = sparse.load_npz(TFIDF_MATRIX_PATH).tocsr()
    embeddings = np.load(EMBEDDINGS_PATH) if EMBEDDINGS_PATH.exists() else None
    return FeatureSet(movies=movies, tfidf=tfidf, embeddings=embeddings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build movie features.")
    parser.add_argument(
        "--embeddings", action="store_true", help="Also compute sentence embeddings."
    )
    parser.add_argument(
        "--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="sentence-transformers model."
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(use_embeddings=args.embeddings, embedding_model=args.embedding_model)


if __name__ == "__main__":
    main()




