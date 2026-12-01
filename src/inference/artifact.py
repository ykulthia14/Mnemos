"""Package the trained hybrid model into a single file the API can load.

    python -m src.inference.artifact                    # alpha=0.5, minmax (from config)
    python -m src.inference.artifact --alpha 0.75 --normalization zscore

The artifact (``models/hybrid.joblib`` by default) is a joblib bundle holding:
    hybrid     the fitted HybridRecommender (ImplicitALS + ContentBased)
    movies     metadata table for titles/years/genres/rating counts
    metadata   how and when it was built, with library versions

Training choices:
    * The hybrid settings (alpha, normalisation) come from ``src.config`` /
      the command line; this script does not tune them. Pick them with
      ``python -m src.models.hybrid`` first.
    * The final model is fit on ALL ratings (train + validation + test). Those
      splits exist for choosing settings and reporting honest numbers; once the
      settings are fixed, the extra data only helps a deployed model.

Security: the bundle is a pickle. Only load artifacts you built yourself;
unpickling a file from an untrusted source can run arbitrary code.
"""

from __future__ import annotations

import argparse
import logging
import platform
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.data.features import FeatureSet, load_features
from src.inference.pipeline import RecommendationService
from src.models.collaborative import ImplicitALS
from src.models.content_based import ContentBased
from src.models.hybrid import NORMALIZATIONS, HybridRecommender

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
TRACKED_LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "joblib")


def library_versions() -> dict[str, str]:
    """Versions of the libraries whose pickled objects must match at load time."""
    versions = {"python": platform.python_version()}
    for name in TRACKED_LIBRARIES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return versions


def build_movie_table(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """The slim metadata table the API needs: one row per movie."""
    table = movies[["movieId", "title_clean", "year", "genres", "overview"]].rename(
        columns={"title_clean": "title"}
    )
    counts = ratings["movieId"].value_counts()
    table["rating_count"] = table["movieId"].map(counts).fillna(0).astype(int)
    return table.reset_index(drop=True)


def build_bundle(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    features: FeatureSet,
    alpha: float = config.HYBRID_ALPHA,
    normalization: str = config.HYBRID_NORMALIZATION,
    seed: int = config.RANDOM_SEED,
    collaborative_params: dict | None = None,
    representation: str = "tfidf",
    extra_metadata: dict | None = None,
) -> dict:
    """Fit the selected components and assemble a backward-compatible artifact.

    Optional tuning settings and run metadata are supplied by ``src.train``.
    The standalone artifact CLI can continue to call this with defaults.
    """
    collab_kwargs = dict(collaborative_params or {})
    collab_kwargs["seed"] = seed
    logger.info("Fitting ImplicitALS on %d ratings with %s", len(ratings), collab_kwargs)
    collaborative = ImplicitALS(**collab_kwargs).fit(ratings)
    logger.info("Fitting ContentBased using %s", representation)
    content = ContentBased(features, representation=representation).fit(ratings)
    hybrid = HybridRecommender.from_fitted(collaborative, content, alpha, normalization)

    return {
        "format_version": FORMAT_VERSION,
        "hybrid": hybrid,
        "movies": build_movie_table(movies, ratings),
        "metadata": {
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset": config.MOVIELENS_VERSION,
            "n_ratings": int(len(ratings)),
            "hybrid_params": hybrid.get_params(),
            "libraries": library_versions(),
            **(extra_metadata or {}),
        },
    }


def save_bundle(bundle: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: str | Path) -> dict:
    """Load and sanity-check an artifact. Warns if library versions differ from build time."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No model artifact at {path}. Build one with `python -m src.inference.artifact`."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{path} is not a format-version-{FORMAT_VERSION} artifact; rebuild it with "
            "`python -m src.inference.artifact`."
        )

    built, current = bundle["metadata"].get("libraries", {}), library_versions()
    mismatched = {k: (built[k], current.get(k)) for k in built if built[k] != current.get(k)}
    if mismatched:
        logger.warning(
            "Library versions differ from when the artifact was built %s; results may be "
            "wrong or loading may fail. Rebuild the artifact in this environment.",
            {k: f"built={b} now={n}" for k, (b, n) in mismatched.items()},
        )
    return bundle


def service_from_bundle(bundle: dict) -> RecommendationService:
    return RecommendationService(bundle["hybrid"], bundle["movies"], bundle["metadata"])


def load_service(path: str | Path = config.MODEL_PATH) -> RecommendationService:
    return service_from_bundle(load_bundle(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the final hybrid model and save it for serving.")
    parser.add_argument("--alpha", type=float, default=config.HYBRID_ALPHA,
                        help="Weight on the collaborative score (content weight = 1 - alpha).")
    parser.add_argument("--normalization", default=config.HYBRID_NORMALIZATION, choices=NORMALIZATIONS)
    parser.add_argument("--output", type=Path, default=config.MODEL_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("src.models.collaborative").setLevel(logging.WARNING)

    ratings_path = config.PROCESSED_DIR / "ratings.parquet"
    movies_path = config.PROCESSED_DIR / "movies.parquet"
    for path in (ratings_path, movies_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m src.data.clean` first.")

    bundle = build_bundle(
        pd.read_parquet(ratings_path), pd.read_parquet(movies_path), load_features(),
        alpha=args.alpha, normalization=args.normalization,
    )
    saved = save_bundle(bundle, args.output)
    logger.info("Saved artifact to %s (%.1f MB)", saved, saved.stat().st_size / 1e6)

    service = service_from_bundle(bundle)
    logger.info("Smoke test: %s", service.info())


if __name__ == "__main__":
    main()
