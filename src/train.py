"""Train, evaluate and track every model in MLflow.

    python -m src.train                          # full experiment -> MLFLOW_TRACKING_URI
    python -m src.train --no-tune --max-users 300   # quick run: default hyperparameters, 300 users
    python -m src.train --export                 # also write the serving artifact (models/hybrid.joblib)
    python -m src.train --register               # ...and register it as a new model version

Needs a tracking server (``docker compose up mlflow``, or ``mlflow server``); the default
address is http://localhost:5000. MLflow no longer supports a bare ``file:`` folder unless
you set MLFLOW_ALLOW_FILE_STORE=true.

What one invocation records (one *parent* run, many *child* runs):

    validation phase   models are fit on the train split and compared on the validation split
        baselines      GlobalMean, Popularity, MovieMean, BiasModel
        ALS grids      ExplicitALS (tuned on validation RMSE), ImplicitALS (tuned on the
                       selection metric); one child run per setting, with learning curves
        content        ContentBased for each available representation
        hybrid sweep   every (alpha, normalization) pair, with content-retention diagnostics;
                       the best one is selected
    test phase         the selected settings are refit on train+validation and compared ONCE
                       on the held-out test split, with a paired bootstrap against ImplicitALS
    export (optional)  the selected hybrid is fit on all ratings, saved as the serving artifact,
                       attached to the parent run and (with --register) registered as a model version

Selection only ever looks at the validation split, so the test numbers stay honest. Every run
carries the same evaluation protocol as ``src.models.hybrid`` (same users, candidates, relevance).

Metric names: MLflow rejects '@', so ``precision@10`` is logged as ``val_precision_at_10``
(or ``test_precision_at_10``).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import requests
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src import config
from src.data.features import FeatureSet, load_features
from src.evaluation.metrics import (
    DEFAULT_K,
    RELEVANCE_THRESHOLD,
    build_ranking_eval_set,
    evaluate_ranking,
    evaluate_rating,
    paired_bootstrap,
)
from src.evaluation.split import chronological_split
from src.inference.artifact import build_bundle, library_versions, save_bundle
from src.models.base import Recommender
from src.models.baseline import BiasModel, GlobalMean, MovieMean, Popularity
from src.models.collaborative import ExplicitALS, ImplicitALS
from src.models.content_based import ContentBased, build_content_models
from src.models.hybrid import DEFAULT_ALPHAS, NORMALIZATIONS, HybridRecommender, reference_rows, sweep_weights

logger = logging.getLogger(__name__)

SELECT_METRICS = ("precision", "recall", "ndcg")
DEFAULT_MODEL_NAME = "movie-recommender-hybrid"
CANDIDATE_ALIAS = "candidate"

DEFAULT_EXPLICIT_GRID = {"n_factors": [16, 32, 64], "reg": [0.05, 0.1, 0.2]}
DEFAULT_IMPLICIT_GRID = {"n_factors": [32, 64], "alpha": [10.0, 40.0]}

def _copy_grid(grid: dict[str, list]) -> dict[str, list]:
    return {key: list(values) for key, values in grid.items()}


# (label, model class, predicts a rating?, ranks sensibly?)  GlobalMean has no notion of
# preference, and Popularity predicts no ratings, so each is only judged on what it can do.
BASELINES = (
    ("global_mean", GlobalMean, True, False),
    ("popularity", Popularity, False, True),
    ("movie_mean", MovieMean, True, True),
    ("bias_model", BiasModel, True, True),
)


class TrackingServerError(RuntimeError):
    """The MLflow tracking server can't be used; the message says what to do."""


# =========================================================================== #
# Configuration and results
# =========================================================================== #
@dataclass
class TrainConfig:
    tracking_uri: str = config.MLFLOW_TRACKING_URI
    experiment_name: str = config.MLFLOW_EXPERIMENT_NAME
    run_name: str | None = None
    k: int = DEFAULT_K
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    normalizations: tuple[str, ...] = NORMALIZATIONS
    select_by: str = "precision"
    max_users: int | None = None
    representation: str = "tfidf"
    explicit_grid: dict[str, list] = field(default_factory=lambda: _copy_grid(DEFAULT_EXPLICIT_GRID))
    implicit_grid: dict[str, list] = field(default_factory=lambda: _copy_grid(DEFAULT_IMPLICIT_GRID))
    run_test: bool = True
    export: bool = False
    register: bool = False
    model_name: str = DEFAULT_MODEL_NAME
    output: Path = config.MODEL_PATH
    seed: int = config.RANDOM_SEED

    def __post_init__(self) -> None:
        if self.select_by not in SELECT_METRICS:
            raise ValueError(f"select_by must be one of {SELECT_METRICS}, got '{self.select_by}'")
        if self.register:
            self.export = True  # a registered version needs the artifact

    @property
    def select_column(self) -> str:
        return f"{self.select_by}@{self.k}"


@dataclass
class Selection:
    """The settings chosen on the validation split."""

    explicit_params: dict
    implicit_params: dict
    alpha: float
    normalization: str
    representation: str

    @property
    def hybrid_label(self) -> str:
        return f"hybrid[a={self.alpha:.2f},{self.normalization}]"


@dataclass
class TrainingData:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    features: FeatureSet
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


@dataclass
class TrainingResult:
    run_id: str
    run_url: str | None
    selection: Selection
    validation_models: pd.DataFrame
    hybrid_sweep: pd.DataFrame
    test_results: pd.DataFrame | None = None
    test_comparison: dict | None = None
    bundle_path: Path | None = None
    model_version: str | None = None


# =========================================================================== #
# MLflow helpers (all tracking calls go through these)
# =========================================================================== #
def mlflow_name(name: str) -> str:
    """MLflow only allows letters, digits and ``_ - . / space`` in metric names: 'ndcg@10' -> 'ndcg_at_10'."""
    return name.replace("@", "_at_")


def log_metrics(metrics: dict, prefix: str, step: int | None = None) -> None:
    """Log the finite numeric entries of ``metrics`` as ``<prefix><safe name>``."""
    clean = {
        f"{prefix}{mlflow_name(key)}": float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value)
    }
    if clean:
        mlflow.log_metrics(clean, step=step)


def _param(value) -> str:
    return str(value)[:500]


@contextmanager
def tracked_run(name: str, *, family: str, phase: str, params: dict | None = None):
    """A child run of the active parent run, tagged so runs are easy to filter in the UI."""
    with mlflow.start_run(run_name=name, nested=True, tags={"family": family, "phase": phase}) as run:
        if params:
            mlflow.log_params({key: _param(value) for key, value in params.items()})
        yield run


def log_model_run(
    label: str,
    family: str,
    phase: str,
    model: Recommender,
    metrics: dict,
    *,
    params: dict | None = None,
    history: list[dict] | None = None,
    fit_seconds: float | None = None,
) -> None:
    prefix = "val_" if phase == "validation" else "test_"
    run_params = {"model_class": type(model).__name__, **model.get_params(), **(params or {})}
    with tracked_run(label, family=family, phase=phase, params=run_params):
        log_metrics(metrics, prefix)
        if fit_seconds is not None:
            mlflow.log_metric("fit_seconds", float(fit_seconds))
        for record in history or []:  # learning curve: one point per ALS iteration
            log_metrics({f"curve_{k}": v for k, v in record.items() if k != "iteration"}, "", step=record["iteration"])


def check_tracking_uri(uri: str) -> None:
    """Fail fast, with advice, instead of letting MLflow retry a dead server for minutes."""
    if uri.startswith(("http://", "https://")):
        try:
            response = requests.get(
                f"{uri.rstrip('/')}/api/2.0/mlflow/experiments/search", params={"max_results": 1}, timeout=5
            )
        except requests.RequestException:
            raise TrackingServerError(
                f"Can't reach the MLflow server at {uri}. Start one with `docker compose up mlflow` or "
                "`mlflow server`, or pass --tracking-uri to point at a different one."
            ) from None
        if response.status_code == 403:
            raise TrackingServerError(
                f"The MLflow server at {uri} rejected the request (403). It validates the Host header: start it "
                "with --allowed-hosts including the name you connect with (the provided mlflow/Dockerfile does)."
            )
        if not response.ok:
            raise TrackingServerError(f"The MLflow server at {uri} answered HTTP {response.status_code}.")
        return
    try:
        MlflowClient(tracking_uri=uri).search_experiments(max_results=1)
    except MlflowException as exc:
        raise TrackingServerError(f"MLflow can't use tracking URI '{uri}': {exc}") from None


def file_fingerprint(path: Path) -> str:
    """Short SHA-256 of a file, so a run records exactly which data it saw."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


# =========================================================================== #
# Data
# =========================================================================== #
def load_training_data() -> TrainingData:
    ratings_path = config.PROCESSED_DIR / "ratings.parquet"
    movies_path = config.PROCESSED_DIR / "movies.parquet"
    for path in (ratings_path, movies_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m src.data.clean` first.")
    features = load_features()  # raises a clear error if features.py hasn't been run
    ratings = pd.read_parquet(ratings_path)
    train, val, test = chronological_split(ratings)
    return TrainingData(ratings, pd.read_parquet(movies_path), features, train, val, test)


def grid_combinations(grid: dict[str, list]) -> list[dict]:
    """{'a': [1, 2], 'b': [3]} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]. An empty grid is one default setting."""
    if not grid:
        return [{}]
    return [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]


def describe_params(params: dict) -> str:
    return ",".join(f"{key}={value}" for key, value in params.items()) or "defaults"


def fit_timed(model: Recommender, train: pd.DataFrame, **fit_kwargs) -> tuple[Recommender, float]:
    start = time.perf_counter()
    model.fit(train, **fit_kwargs)
    return model, time.perf_counter() - start


def print_table(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# =========================================================================== #
# Validation phase
# =========================================================================== #
def run_validation(data: TrainingData, cfg: TrainConfig) -> tuple[Selection, pd.DataFrame, pd.DataFrame]:
    """Fit on train, compare on validation, choose the settings. Returns (selection, models, sweep)."""
    k, select_col = cfg.k, cfg.select_column
    candidates = np.intersect1d(data.train["movieId"].unique(), data.features.movies["movieId"].to_numpy())
    eval_set = build_ranking_eval_set(
        data.train, data.val, candidates, RELEVANCE_THRESHOLD, cfg.max_users, cfg.seed
    )
    print(f"\n=== VALIDATION (models fit on train) ===\n{eval_set.describe()}")
    mlflow.log_params({"val_eval_users": len(eval_set), "val_candidate_movies": len(candidates)})

    records: list[dict] = []

    def evaluate(model, *, rating: bool, ranking: bool) -> dict:
        metrics: dict = {}
        if rating and model.predicts_ratings:
            metrics.update(evaluate_rating(model, data.val))
        if ranking:
            metrics.update(evaluate_ranking(model, eval_set, k).metrics)
        return metrics

    def record(label, family, model, metrics, seconds, params_text="", history=None) -> None:
        log_model_run(label, family, "validation", model, metrics, history=history, fit_seconds=seconds)
        records.append({"model": label, "family": family, "params": params_text, **metrics, "fit_seconds": seconds})

    # ---- baselines ---------------------------------------------------------
    for label, factory, rating, ranking in BASELINES:
        model, seconds = fit_timed(factory(), data.train)
        record(label, "baseline", model, evaluate(model, rating=rating, ranking=ranking), seconds)

    # ---- ExplicitALS grid: tuned on validation RMSE ------------------------
    best_explicit: tuple[float, dict] = (np.inf, {})
    for params in grid_combinations(cfg.explicit_grid):
        model, seconds = fit_timed(ExplicitALS(seed=cfg.seed, **params), data.train, validation=data.val)
        metrics = evaluate(model, rating=True, ranking=True)
        record(f"als_explicit[{describe_params(params)}]", "collaborative", model, metrics, seconds,
               describe_params(params), history=model.history)
        if metrics["rmse"] < best_explicit[0]:
            best_explicit = (metrics["rmse"], params)

    # ---- ImplicitALS grid: tuned on the selection metric -------------------
    best_implicit: tuple[float, dict, ImplicitALS | None] = (-np.inf, {}, None)
    for params in grid_combinations(cfg.implicit_grid):
        model, seconds = fit_timed(ImplicitALS(seed=cfg.seed, **params), data.train)
        metrics = evaluate(model, rating=False, ranking=True)
        record(f"als_implicit[{describe_params(params)}]", "collaborative", model, metrics, seconds,
               describe_params(params))
        if metrics[select_col] > best_implicit[0]:
            best_implicit = (metrics[select_col], params, model)
    implicit_model = best_implicit[2]

    # ---- content-based -----------------------------------------------------
    content_models = build_content_models(data.features)
    for model in content_models:
        model, seconds = fit_timed(model, data.train)
        record(f"content_based/{model.representation}", "content", model, evaluate(model, rating=False, ranking=True),
               seconds, f"representation={model.representation}")
    content_model = next((m for m in content_models if m.representation == cfg.representation), None)
    if content_model is None:
        raise ValueError(
            f"Representation '{cfg.representation}' isn't available. For 'embeddings', run "
            "`python -m src.data.features --embeddings` first."
        )

    # ---- hybrid sweep ------------------------------------------------------
    hybrid = HybridRecommender.from_fitted(implicit_model, content_model)
    sweep = sweep_weights(hybrid, eval_set, cfg.alphas, cfg.normalizations, k)
    metric_columns = [c for c in sweep.columns if c not in ("normalization", "collab_weight", "content_weight")]
    for row in sweep.to_dict("records"):
        alpha, norm = row["collab_weight"], row["normalization"]
        variant = hybrid.with_alpha(alpha, norm)
        log_model_run(
            f"hybrid[a={alpha:.2f},{norm}]", "hybrid", "validation", variant,
            {c: row[c] for c in metric_columns}, params={"collab_weight": alpha},
        )

    best_row = sweep.sort_values([select_col, f"ndcg@{k}"], ascending=False).iloc[0]
    selection = Selection(
        explicit_params=best_explicit[1],
        implicit_params=best_implicit[1],
        alpha=float(best_row["collab_weight"]),
        normalization=str(best_row["normalization"]),
        representation=cfg.representation,
    )

    models_table = pd.DataFrame(records)
    print_table("Validation: every model", models_table.drop(columns=["family", "n_users", "n_rated"], errors="ignore"))
    print_table("Validation: hybrid weight sweep (collab_weight = alpha)", sweep)
    print(
        f"\nSelected on validation by {select_col}: {selection.hybrid_label} "
        f"({best_row[select_col]:.4f} vs ImplicitALS alone {best_implicit[0]:.4f}); "
        f"ExplicitALS {describe_params(selection.explicit_params)}; "
        f"ImplicitALS {describe_params(selection.implicit_params)}"
    )

    mlflow.log_text(models_table.to_csv(index=False), "validation/models.csv")
    mlflow.log_text(sweep.to_csv(index=False), "validation/hybrid_sweep.csv")
    return selection, models_table, sweep


# =========================================================================== #
# Test phase
# =========================================================================== #
def run_test(data: TrainingData, cfg: TrainConfig, selection: Selection) -> tuple[pd.DataFrame, dict]:
    """Refit the selected settings on train+validation and compare once on the test split."""
    k = cfg.k
    train_val = pd.concat([data.train, data.val], ignore_index=True)
    candidates = np.intersect1d(train_val["movieId"].unique(), data.features.movies["movieId"].to_numpy())
    eval_set = build_ranking_eval_set(train_val, data.test, candidates, RELEVANCE_THRESHOLD, cfg.max_users, cfg.seed)
    print(f"\n=== TEST (refit on train+validation; settings chosen on validation) ===\n{eval_set.describe()}")
    mlflow.log_params({"test_eval_users": len(eval_set), "test_candidate_movies": len(candidates)})

    global_mean, _ = fit_timed(GlobalMean(), train_val)
    popularity, _ = fit_timed(Popularity(), train_val)
    movie_mean, _ = fit_timed(MovieMean(), train_val)
    bias_model, _ = fit_timed(BiasModel(), train_val)
    explicit, _ = fit_timed(ExplicitALS(seed=cfg.seed, **selection.explicit_params), train_val)
    implicit, _ = fit_timed(ImplicitALS(seed=cfg.seed, **selection.implicit_params), train_val)
    content, _ = fit_timed(ContentBased(data.features, representation=selection.representation), train_val)
    hybrid = HybridRecommender.from_fitted(implicit, content, selection.alpha, selection.normalization)

    content_label = f"content_based/{selection.representation}"
    # (label, family, model, predicts ratings?, ranks sensibly?)
    lineup = [
        ("global_mean", "baseline", global_mean, True, False),
        ("popularity", "baseline", popularity, False, True),
        ("movie_mean", "baseline", movie_mean, True, True),
        ("bias_model", "baseline", bias_model, True, True),
        ("als_explicit", "collaborative", explicit, True, True),
        ("als_implicit", "collaborative", implicit, False, True),
        (content_label, "content", content, False, True),
        (selection.hybrid_label, "hybrid", hybrid, False, True),
    ]

    ranking_table, per_user = reference_rows([(lbl, m) for lbl, _, m, _, ranks in lineup if ranks], hybrid, eval_set, k)
    ranking_metrics = {
        row["model"]: {c: v for c, v in row.items() if c != "model"} for row in ranking_table.to_dict("records")
    }

    rows = []
    for label, family, model, rating, ranking in lineup:
        metrics = dict(ranking_metrics.get(label, {})) if ranking else {}
        if rating:
            metrics.update(evaluate_rating(model, data.test))
        log_model_run(label, family, "test", model, metrics)
        rows.append({"model": label, **metrics})
    table = pd.DataFrame(rows)
    print_table("Test: every model", table.drop(columns=["n_users", "n_rated"], errors="ignore"))

    diff, low, high = paired_bootstrap(
        per_user[selection.hybrid_label]["precision"], per_user["als_implicit"]["precision"], seed=cfg.seed
    )
    verdict = "better than" if low > 0 else "worse than" if high < 0 else "not distinguishable from"
    comparison = {"difference": diff, "ci_low": low, "ci_high": high, "verdict": verdict}
    log_metrics(
        {f"hybrid_minus_als_implicit_precision@{k}": diff,
         f"hybrid_minus_als_implicit_precision@{k}_ci_low": low,
         f"hybrid_minus_als_implicit_precision@{k}_ci_high": high},
        "test_",
    )
    mlflow.set_tag("test_verdict", f"hybrid is {verdict} ImplicitALS on precision@{k}")
    print(
        f"\nHybrid minus ImplicitALS, precision@{k}: {diff:+.4f} (95% CI {low:+.4f} to {high:+.4f}) "
        f"-> the hybrid is {verdict} ImplicitALS on this test set."
    )
    mlflow.log_text(table.to_csv(index=False), "test/results.csv")
    return table, comparison


# =========================================================================== #
# Export and registration
# =========================================================================== #
def register_model_version(run_id: str, artifact_path: str, name: str, description: str) -> str:
    """Register the run's artifact as a new version of ``name`` and point the 'candidate' alias at it."""
    client = MlflowClient()
    try:
        client.create_registered_model(name)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    source = f"{client.get_run(run_id).info.artifact_uri}/{artifact_path}"
    version = client.create_model_version(name, source, run_id=run_id, description=description)
    client.set_registered_model_alias(name, CANDIDATE_ALIAS, version.version)
    return str(version.version)


def export_model(data: TrainingData, cfg: TrainConfig, selection: Selection, run_id: str) -> tuple[Path, str | None]:
    """Fit the selected hybrid on ALL ratings, save the serving artifact, attach it to the run."""
    bundle = build_bundle(
        data.ratings, data.movies, data.features,
        alpha=selection.alpha, normalization=selection.normalization, seed=cfg.seed,
        collaborative_params=selection.implicit_params, representation=selection.representation,
        extra_metadata={
            "training_run_id": run_id,
            "mlflow_experiment": cfg.experiment_name,
            "selection": asdict(selection),
        },
    )
    path = save_bundle(bundle, cfg.output)
    mlflow.log_artifact(str(path), artifact_path="model")
    print(f"\nSaved serving artifact to {path} and attached it to run {run_id}")

    version = None
    if cfg.register:
        version = register_model_version(
            run_id, "model", cfg.model_name,
            f"Hybrid recommender: {selection.hybrid_label}, trained {datetime.now(timezone.utc):%Y-%m-%d}.",
        )
        print(f"Registered {cfg.model_name} version {version} (alias '{CANDIDATE_ALIAS}')")
    return path, version


# =========================================================================== #
# Orchestration
# =========================================================================== #
def log_run_context(data: TrainingData, cfg: TrainConfig) -> None:
    """Parameters and tags that make a run reproducible and comparable."""
    mlflow.log_params(
        {
            "split": "chronological per-user",
            "k": cfg.k,
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "select_by": cfg.select_column,
            "seed": cfg.seed,
            "max_users": cfg.max_users,
            "alphas": list(cfg.alphas),
            "normalizations": list(cfg.normalizations),
            "representation": cfg.representation,
            "explicit_grid": json.dumps(cfg.explicit_grid),
            "implicit_grid": json.dumps(cfg.implicit_grid),
            "n_train_ratings": len(data.train),
            "n_val_ratings": len(data.val),
            "n_test_ratings": len(data.test),
            "n_movies": data.ratings["movieId"].nunique(),
            "n_users": data.ratings["userId"].nunique(),
        }
    )
    tags = {"stage": "experiment", "data.dataset": config.MOVIELENS_VERSION}
    ratings_path = config.PROCESSED_DIR / "ratings.parquet"
    if ratings_path.exists():
        tags["data.ratings_sha256"] = file_fingerprint(ratings_path)
    tags.update({f"lib.{name}": version for name, version in library_versions().items()})
    mlflow.set_tags(tags)


def run_training(cfg: TrainConfig) -> TrainingResult:
    check_tracking_uri(cfg.tracking_uri)
    data = load_training_data()
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    run_name = cfg.run_name or f"train-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    with mlflow.start_run(run_name=run_name) as parent:
        log_run_context(data, cfg)
        selection, models_table, sweep = run_validation(data, cfg)

        mlflow.log_params(
            {
                "selected_alpha": selection.alpha,
                "selected_normalization": selection.normalization,
                "selected_explicit_params": describe_params(selection.explicit_params),
                "selected_implicit_params": describe_params(selection.implicit_params),
            }
        )
        run_url = None
        if cfg.tracking_uri.startswith(("http://", "https://")):
            base = cfg.tracking_uri.rstrip("/")
            run_url = f"{base}/#/experiments/{parent.info.experiment_id}/runs/{parent.info.run_id}"
        result = TrainingResult(parent.info.run_id, run_url, selection, models_table, sweep)

        if cfg.run_test:
            result.test_results, result.test_comparison = run_test(data, cfg, selection)
        if cfg.export:
            result.bundle_path, result.model_version = export_model(data, cfg, selection, parent.info.run_id)
        mlflow.log_dict(
            {"selection": asdict(selection), "test_comparison": result.test_comparison,
             "model_version": result.model_version},
            "summary.json",
        )

    print(f"\nDone. Run {result.run_id} in experiment '{cfg.experiment_name}'.")
    if result.run_url:
        print(f"Open it: {result.run_url}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate and track all models in MLflow.")
    parser.add_argument("--tracking-uri", default=config.MLFLOW_TRACKING_URI)
    parser.add_argument("--experiment", default=config.MLFLOW_EXPERIMENT_NAME)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS),
                        help="Collaborative weights to try for the hybrid (content weight = 1 - alpha).")
    parser.add_argument("--normalizations", nargs="+", default=list(NORMALIZATIONS), choices=NORMALIZATIONS)
    parser.add_argument("--select-by", default="precision", choices=SELECT_METRICS,
                        help="Validation metric used to choose settings (always @k).")
    parser.add_argument("--representation", default="tfidf", choices=("tfidf", "embeddings"))
    parser.add_argument("--max-users", type=int, default=None, help="Evaluate a seeded sample of users.")
    parser.add_argument("--no-tune", action="store_true", help="Skip the ALS grids; use default hyperparameters.")
    parser.add_argument("--skip-test", action="store_true",
                        help="Stop after validation (never touches the test split).")
    parser.add_argument("--export", action="store_true", help="Write the serving artifact to --output.")
    parser.add_argument("--register", action="store_true",
                        help=f"Register the artifact as a model version (alias '{CANDIDATE_ALIAS}'); implies --export.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output", type=Path, default=config.MODEL_PATH)
    args = parser.parse_args()

    # MLflow prints a "View run" line for every child run (~60 of them); we print one link at the end.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("src.models.collaborative", "mlflow"):  # per-iteration and per-run chatter
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = TrainConfig(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment, run_name=args.run_name, k=args.k,
        alphas=tuple(args.alphas), normalizations=tuple(args.normalizations), select_by=args.select_by,
        max_users=args.max_users, representation=args.representation, run_test=not args.skip_test,
        export=args.export, register=args.register, model_name=args.model_name, output=args.output,
    )
    if args.no_tune:
        cfg.explicit_grid, cfg.implicit_grid = {}, {}
    try:
        run_training(cfg)
    except TrackingServerError as exc:
        raise SystemExit(f"\nERROR: {exc}") from None


if __name__ == "__main__":
    main()
