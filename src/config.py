"""Central configuration for the movie recommender project.

Everything that might change between your laptop and a Docker container
(paths, database credentials, API keys) is read from environment variables
here, with sensible defaults for local development. Other modules should
import from this file instead of hard-coding values.
"""

from __future__ import annotations

import os
from pathlib import Path

# Load variables from a local .env file if python-dotenv is installed.
# Inside Docker, docker-compose injects them directly, so this is optional.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

# Paths
# DATA_DIR can be overridden so a Docker volume can be mounted at e.g. /data.
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TMDB_DIR = RAW_DIR / "tmdb"
TMDB_CACHE_FILE = TMDB_DIR / "movies.jsonl"


def ensure_dirs() -> None:
    """Create the data directories if they don't exist yet."""
    for directory in (RAW_DIR, PROCESSED_DIR, TMDB_DIR):
        directory.mkdir(parents=True, exist_ok=True)



# MovieLens
# "small" is ~100K ratings (great for development); "25m" is the full 25M.
MOVIELENS_VERSION = os.getenv("MOVIELENS_VERSION", "small")

MOVIELENS_DATASETS = {
    "small": {
        "url": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
        "folder": "ml-latest-small",
    },
    "25m": {
        "url": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
        "folder": "ml-25m",
    },
}

if MOVIELENS_VERSION not in MOVIELENS_DATASETS:
    raise ValueError(
        f"MOVIELENS_VERSION must be one of {list(MOVIELENS_DATASETS)}, "
        f"got '{MOVIELENS_VERSION}'"
    )

MOVIELENS_URL = MOVIELENS_DATASETS[MOVIELENS_VERSION]["url"]
MOVIELENS_DIR = RAW_DIR / MOVIELENS_DATASETS[MOVIELENS_VERSION]["folder"]



# TMDB (movie metadata: plot summaries, cast, director, ...)
# Free API key: https://www.themoviedb.org/settings/api
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")
TMDB_WORKERS = int(os.getenv("TMDB_WORKERS", "8"))  # parallel requests



# Cleaning thresholds
# Users / movies with fewer ratings than this are dropped (too sparse to learn from).
MIN_USER_RATINGS = int(os.getenv("MIN_USER_RATINGS", "5"))
MIN_MOVIE_RATINGS = int(os.getenv("MIN_MOVIE_RATINGS", "5"))



# Database (PostgreSQL)
POSTGRES_USER = os.getenv("POSTGRES_USER", "movies")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "movies")
POSTGRES_DB = os.getenv("POSTGRES_DB", "movies")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")  # "db" inside docker-compose
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
    f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
)


# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "movie-recommender")


# Serving (inference artifact and hybrid settings)
# Where the trained hybrid model is saved by src.inference.artifact and loaded by the API.
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "hybrid.joblib"))
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.5"))  # weight on the collaborative score
HYBRID_NORMALIZATION = os.getenv("HYBRID_NORMALIZATION", "minmax")  # minmax | zscore | rank

# Misc
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
