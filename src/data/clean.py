"""Clean and merge the raw MovieLens + TMDB data into analysis-ready Parquet files.

Usage (from the project root):

    python -m src.data.clean

Outputs (in data/processed/):
    ratings.parquet : userId, movieId, rating, timestamp
    movies.parquet  : one row per movie with MovieLens fields, parsed year,
                      genre list, and TMDB metadata (if it was downloaded)
"""

from __future__ import annotations

import json
import logging
import re

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# MovieLens titles look like "Toy Story (1995)"; the year is always at the end.
YEAR_PATTERN = re.compile(r"\s*\((\d{4})\)\s*$")


# --------------------------------------------------------------------------- #
# Ratings
# --------------------------------------------------------------------------- #
def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Validate, deduplicate, and type-optimise the ratings table."""
    df = ratings.dropna(subset=["userId", "movieId", "rating"]).copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")

    # Keep only valid ratings (MovieLens uses 0.5 - 5.0 in half-star steps).
    df = df[df["rating"].between(0.5, 5.0)]

    # If a user rated the same movie twice, keep the most recent rating.
    df = df.sort_values("timestamp").drop_duplicates(["userId", "movieId"], keep="last")

    # Smaller dtypes matter a lot for the 25M version (~2 GB -> ~600 MB).
    df = df.astype({"userId": "int32", "movieId": "int32", "rating": "float32"})
    return df.reset_index(drop=True)


def filter_sparse(ratings: pd.DataFrame, min_user: int, min_movie: int) -> pd.DataFrame:
    """Iteratively drop users/movies with too few ratings.

    Removing a movie can push a user below the threshold (and vice versa), so we
    repeat until nothing changes.
    """
    while True:
        before = len(ratings)

        movie_counts = ratings["movieId"].value_counts()
        ratings = ratings[ratings["movieId"].map(movie_counts) >= min_movie]

        user_counts = ratings["userId"].value_counts()
        ratings = ratings[ratings["userId"].map(user_counts) >= min_user]

        if len(ratings) == before:
            return ratings.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Movies
# --------------------------------------------------------------------------- #
def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """Extract the release year, tidy the title, and split genres into a list."""
    df = movies.copy()

    df["year"] = pd.to_numeric(df["title"].str.extract(YEAR_PATTERN)[0], errors="coerce").astype(
        "Int16"
    )
    df["title_clean"] = df["title"].str.replace(YEAR_PATTERN, "", regex=True).str.strip()

    # "Action|Adventure" -> ["Action", "Adventure"]; "(no genres listed)" -> []
    df["genres"] = df["genres"].replace("(no genres listed)", "")
    df["genres"] = df["genres"].apply(lambda s: [g for g in s.split("|") if g])

    return df


# --------------------------------------------------------------------------- #
# TMDB
# --------------------------------------------------------------------------- #
def load_tmdb() -> pd.DataFrame | None:
    """Load the TMDB JSONL cache, or return None if it hasn't been downloaded."""
    if not config.TMDB_CACHE_FILE.exists():
        logger.warning("No TMDB cache found - movies will have MovieLens fields only.")
        return None

    with open(config.TMDB_CACHE_FILE, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(records)

    if "not_found" in df.columns:
        df = df[df["not_found"].isna()].drop(columns="not_found")
    df = df.drop_duplicates("tmdb_id")

    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    # TMDB uses 0 for "unknown" in these fields; treat that as missing.
    for col in ("budget", "revenue", "runtime"):
        df[col] = df[col].replace(0, pd.NA)
    df["overview"] = df["overview"].replace("", pd.NA)
    df["tagline"] = df["tagline"].replace("", pd.NA)

    return df


def build_movies_table(
    movies: pd.DataFrame, links: pd.DataFrame, tmdb: pd.DataFrame | None
) -> pd.DataFrame:
    """Join MovieLens movies with their external IDs and TMDB metadata."""
    links = links.rename(columns={"tmdbId": "tmdb_id", "imdbId": "imdb_id"})
    links["tmdb_id"] = links["tmdb_id"].astype("Int64")

    merged = movies.merge(links, on="movieId", how="left")
    if tmdb is not None:
        tmdb = tmdb.copy()
        tmdb["tmdb_id"] = tmdb["tmdb_id"].astype("Int64")
        merged = merged.merge(tmdb, on="tmdb_id", how="left")
    return merged


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run() -> None:
    config.ensure_dirs()
    raw = config.MOVIELENS_DIR
    if not (raw / "ratings.csv").exists():
        raise FileNotFoundError(
            f"No MovieLens data in {raw}. Run `python -m src.data.download` first."
        )

    logger.info("Reading raw MovieLens files from %s", raw)
    ratings = pd.read_csv(raw / "ratings.csv")
    movies = pd.read_csv(raw / "movies.csv")
    links = pd.read_csv(raw / "links.csv")
    logger.info("Raw: %d ratings, %d movies", len(ratings), len(movies))

    ratings = clean_ratings(ratings)
    ratings = filter_sparse(ratings, config.MIN_USER_RATINGS, config.MIN_MOVIE_RATINGS)

    movies = clean_movies(movies)
    movies = build_movies_table(movies, links, load_tmdb())
    # Only keep movies that still have ratings after filtering.
    movies = movies[movies["movieId"].isin(ratings["movieId"].unique())].reset_index(drop=True)

    ratings.to_parquet(config.PROCESSED_DIR / "ratings.parquet", index=False)
    movies.to_parquet(config.PROCESSED_DIR / "movies.parquet", index=False)

    # Quick summary - handy for the README and for sanity checks.
    n_users, n_movies = ratings["userId"].nunique(), ratings["movieId"].nunique()
    sparsity = 1 - len(ratings) / (n_users * n_movies)
    logger.info("Clean: %d ratings, %d users, %d movies", len(ratings), n_users, n_movies)
    logger.info("Rating matrix sparsity: %.2f%%", sparsity * 100)
    if "overview" in movies.columns:
        logger.info("Movies with a plot summary: %.1f%%", movies["overview"].notna().mean() * 100)
    logger.info("Saved Parquet files to %s", config.PROCESSED_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
