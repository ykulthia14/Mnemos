"""Tests for the training / experiment-tracking pipeline (src/train.py).

They run the real pipeline end to end on a small synthetic catalogue and read the results
back out of MLflow, using its file backend (enabled with MLFLOW_ALLOW_FILE_STORE) so no server
is needed. The checks are about what makes an experiment log trustworthy: the right runs exist,
metric names are valid, the selection is consistent with the recorded validation numbers, the
test split never influences selection, and the same seed gives the same answer.
"""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src import config
from src.data import features
from src.evaluation.split import chronological_split
from src.inference.artifact import load_bundle, service_from_bundle
from src.train import (
    TrackingServerError,
    TrainConfig,
    check_tracking_uri,
    describe_params,
    file_fingerprint,
    grid_combinations,
    log_metrics,
    mlflow_name,
    register_model_version,
    run_training,
)
from tests.conftest import make_catalogue

ALPHAS = (0.25, 0.75)
NORMALIZATIONS = ("minmax", "zscore")
EXPLICIT_GRID = {"n_factors": [8, 16], "reg": [0.1]}
IMPLICIT_GRID = {"n_factors": [8], "alpha": [10.0, 20.0]}


# =========================================================================== #
# Fixtures
# =========================================================================== #
def _prepare_data(root, monkeypatch):
    """Write ratings (with timestamps), movies and features into `root` and point the project at it."""
    processed = root / "processed"
    processed.mkdir()
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    for attribute, filename in {
        "FEATURES_PATH": "movie_features.parquet",
        "TFIDF_MATRIX_PATH": "tfidf_matrix.npz",
        "TFIDF_VECTORIZER_PATH": "tfidf_vectorizer.joblib",
        "EMBEDDINGS_PATH": "embeddings.npy",
    }.items():
        monkeypatch.setattr(features, attribute, processed / filename)

    ratings, movies, _ = make_catalogue()
    stamps = np.random.default_rng(0).integers(1_000_000_000, 1_600_000_000, len(ratings))
    ratings["timestamp"] = pd.to_datetime(stamps, unit="s")
    ratings.to_parquet(processed / "ratings.parquet", index=False)
    movies.to_parquet(processed / "movies.parquet", index=False)
    features.run()


def _config(root, **overrides) -> TrainConfig:
    settings = {
        "tracking_uri": (root / "mlruns").as_uri(),
        "experiment_name": "test-experiment",
        "alphas": ALPHAS,
        "normalizations": NORMALIZATIONS,
        "explicit_grid": dict(EXPLICIT_GRID),
        "implicit_grid": dict(IMPLICIT_GRID),
        "output": root / "models" / "hybrid.joblib",
        "model_name": "test-hybrid",
        "run_name": "pytest-run",
    }
    settings.update(overrides)
    return TrainConfig(**settings)


def _is_validation(run) -> bool:
    return run.data.tags["phase"] == "validation"


def _runs(cfg):
    client = MlflowClient(tracking_uri=cfg.tracking_uri)
    experiment = client.get_experiment_by_name(cfg.experiment_name)
    runs = client.search_runs([experiment.experiment_id], max_results=1000)
    parents = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    children = [r for r in runs if "mlflow.parentRunId" in r.data.tags]
    return client, parents, children


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One full run (validation + test + export + register) shared by the structure tests."""
    root = tmp_path_factory.mktemp("training")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    _prepare_data(root, monkeypatch)
    cfg = _config(root, register=True)
    result = run_training(cfg)
    client, parents, children = _runs(cfg)
    yield {"cfg": cfg, "result": result, "client": client, "parents": parents, "children": children}
    mlflow.end_run()
    monkeypatch.undo()


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """A fresh data directory and file-based MLflow store for tests that run their own training."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    _prepare_data(tmp_path, monkeypatch)
    yield tmp_path
    mlflow.end_run()


# =========================================================================== #
# Small helpers
# =========================================================================== #
@pytest.mark.parametrize(
    "name, expected",
    [
        ("precision@10", "precision_at_10"),
        ("ndcg@5", "ndcg_at_5"),
        ("rmse", "rmse"),
        ("content_overlap@10", "content_overlap_at_10"),
    ],
)
def test_metric_names_are_made_safe_for_mlflow(name, expected):
    assert mlflow_name(name) == expected


def test_mlflow_really_rejects_the_at_sign(tmp_path, monkeypatch):
    """The reason mlflow_name exists: confirm MLflow itself refuses the raw name."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    with mlflow.start_run():
        with pytest.raises(MlflowException, match="Names may only contain"):
            mlflow.log_metric("precision@10", 0.1)


def test_log_metrics_prefixes_names_and_skips_values_that_are_not_finite_numbers(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    with mlflow.start_run() as run:
        log_metrics(
            {
                "precision@10": 0.25,
                "rmse": np.float32(0.5),
                "n_users": 7,
                "bad": float("nan"),
                "inf": float("inf"),
                "text": "x",
            },
            "val_",
        )
    logged = MlflowClient(tracking_uri=(tmp_path / "mlruns").as_uri()).get_run(run.info.run_id).data.metrics
    assert logged == pytest.approx({"val_precision_at_10": 0.25, "val_rmse": 0.5, "val_n_users": 7.0})


def test_grid_combinations():
    assert grid_combinations({}) == [{}]  # an empty grid means "one default setting"
    combos = grid_combinations({"n_factors": [16, 32], "reg": [0.1, 0.2, 0.3]})
    assert len(combos) == 6 and {"n_factors": 32, "reg": 0.2} in combos
    assert grid_combinations({"a": [1]}) == [{"a": 1}]


def test_describe_params():
    assert describe_params({"n_factors": 32, "reg": 0.1}) == "n_factors=32,reg=0.1"
    assert describe_params({}) == "defaults"


def test_file_fingerprint_identifies_file_contents(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    a.write_bytes(b"same"), b.write_bytes(b"same"), c.write_bytes(b"different")
    assert file_fingerprint(a) == file_fingerprint(b) != file_fingerprint(c)
    assert len(file_fingerprint(a)) == 16


def test_config_validation_and_defaults():
    with pytest.raises(ValueError, match="select_by"):
        TrainConfig(select_by="banana")
    assert TrainConfig(register=True).export is True  # a registered version needs the artifact
    assert TrainConfig(k=5, select_by="ndcg").select_column == "ndcg@5"
    a, b = TrainConfig(), TrainConfig()
    a.explicit_grid["n_factors"].append(999)
    assert 999 not in b.explicit_grid["n_factors"]  # default grids are not shared between configs


# =========================================================================== #
# Tracking-server checks
# =========================================================================== #
def test_unreachable_server_fails_fast_with_advice():
    with pytest.raises(TrackingServerError, match="Can't reach the MLflow server"):
        check_tracking_uri("http://127.0.0.1:9")


def test_host_header_rejection_is_explained(monkeypatch):
    """A 403 from MLflow means its Host-header check refused us; say how to fix it."""

    class Forbidden:
        status_code, ok = 403, False

    monkeypatch.setattr("src.train.requests.get", lambda *a, **k: Forbidden())
    with pytest.raises(TrackingServerError, match="--allowed-hosts"):
        check_tracking_uri("http://mlflow:5000")


def test_a_file_store_without_the_opt_in_is_reported_clearly(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    with pytest.raises(TrackingServerError, match="can't use tracking URI"):
        check_tracking_uri((tmp_path / "mlruns").as_uri())


# =========================================================================== #
# The recorded experiment
# =========================================================================== #
def test_one_parent_run_and_the_expected_child_runs(trained):
    assert len(trained["parents"]) == 1
    parent = trained["parents"][0]
    assert parent.info.status == "FINISHED" and parent.info.run_name == "pytest-run"

    phases = {}
    for run in trained["children"]:
        phases.setdefault((run.data.tags["phase"], run.data.tags["family"]), []).append(run.info.run_name)
    assert {key: len(names) for key, names in phases.items()} == {
        ("validation", "baseline"): 4,
        ("validation", "collaborative"): 2 + 2,  # explicit grid (2) + implicit grid (2)
        ("validation", "content"): 1,
        ("validation", "hybrid"): len(ALPHAS) * len(NORMALIZATIONS),
        ("test", "baseline"): 4,
        ("test", "collaborative"): 2,
        ("test", "content"): 1,
        ("test", "hybrid"): 1,
    }


def test_the_parent_run_records_how_to_reproduce_it(trained):
    tags, params = trained["parents"][0].data.tags, trained["parents"][0].data.params
    assert tags["stage"] == "experiment" and len(tags["data.ratings_sha256"]) == 16
    assert {"lib.numpy", "lib.pandas", "lib.scikit-learn", "lib.python"} <= set(tags)
    assert params["seed"] == "42" and params["split"] == "chronological per-user" and params["k"] == "10"
    assert int(params["n_train_ratings"]) + int(params["n_val_ratings"]) + int(params["n_test_ratings"]) == 3600


def test_every_metric_name_is_valid_and_prefixed_by_phase(trained):
    runs = trained["parents"] + trained["children"]
    names = {metric for run in runs for metric in run.data.metrics}
    assert not any("@" in name for name in names)
    for run in trained["children"]:
        prefix = "val_" if run.data.tags["phase"] == "validation" else "test_"
        for metric in run.data.metrics:
            assert metric.startswith((prefix, "curve_", "fit_seconds")), (run.info.run_name, metric)


def test_each_model_is_judged_only_on_what_it_can_do(trained):
    by_phase = {
        (r.data.tags["phase"], r.info.run_name): r.data.metrics for r in trained["children"]
    }
    for phase, prefix in (("validation", "val_"), ("test", "test_")):
        assert f"{prefix}rmse" in by_phase[(phase, "global_mean")]  # rates...
        assert f"{prefix}precision_at_10" not in by_phase[(phase, "global_mean")]  # ...but its ranking means nothing
        assert f"{prefix}precision_at_10" in by_phase[(phase, "popularity")]
        assert f"{prefix}rmse" not in by_phase[(phase, "popularity")]  # ranks but doesn't predict ratings
        bias = by_phase[(phase, "bias_model")]  # does both jobs
        assert f"{prefix}rmse" in bias and f"{prefix}ndcg_at_10" in bias


def test_hybrid_runs_record_their_settings_and_content_diagnostics(trained):
    hybrids = [r for r in trained["children"] if r.data.tags["family"] == "hybrid" and _is_validation(r)]
    assert {(float(r.data.params["alpha"]), r.data.params["normalization"]) for r in hybrids} == {
        (a, n) for a in ALPHAS for n in NORMALIZATIONS
    }
    for run in hybrids:
        expected = {"val_precision_at_10", "val_recall_at_10", "val_ndcg_at_10", "val_content_affinity"}
        assert expected <= set(run.data.metrics)


def test_als_learning_curves_are_logged_per_iteration(trained):
    client = trained["client"]
    explicit = next(
        r for r in trained["children"] if r.info.run_name.startswith("als_explicit[") and _is_validation(r)
    )
    for curve in ("curve_train_rmse", "curve_val_rmse"):
        history = client.get_metric_history(explicit.info.run_id, curve)
        assert [m.step for m in history] == list(range(1, 16))  # 15 ALS iterations
    val = [m.value for m in client.get_metric_history(explicit.info.run_id, "curve_val_rmse")]
    assert val[-1] < val[0]  # it actually learned


def test_the_selection_is_consistent_with_the_recorded_validation_numbers(trained):
    result, parent = trained["result"], trained["parents"][0]
    sweep, models = result.hybrid_sweep, result.validation_models

    best = sweep.sort_values(["precision@10", "ndcg@10"], ascending=False).iloc[0]
    assert (result.selection.alpha, result.selection.normalization) == (best["collab_weight"], best["normalization"])

    explicit = models[models["model"].str.startswith("als_explicit[")]
    assert describe_params(result.selection.explicit_params) == explicit.loc[explicit["rmse"].idxmin(), "params"]
    implicit = models[models["model"].str.startswith("als_implicit[")]
    best_implicit = implicit.loc[implicit["precision@10"].idxmax(), "params"]
    assert describe_params(result.selection.implicit_params) == best_implicit

    assert float(parent.data.params["selected_alpha"]) == result.selection.alpha
    assert parent.data.params["selected_normalization"] == result.selection.normalization


def test_test_phase_results_and_significance_are_recorded(trained):
    result, parent = trained["result"], trained["parents"][0]
    assert list(result.test_results["model"]) == [
        "global_mean", "popularity", "movie_mean", "bias_model", "als_explicit", "als_implicit",
        "content_based/tfidf", result.selection.hybrid_label,
    ]
    metrics = parent.data.metrics
    low, high = (metrics[f"test_hybrid_minus_als_implicit_precision_at_10_ci_{end}"] for end in ("low", "high"))
    assert low <= metrics["test_hybrid_minus_als_implicit_precision_at_10"] <= high
    assert parent.data.tags["test_verdict"].startswith("hybrid is ")
    # the recorded difference really is hybrid minus ImplicitALS (same users, so mean gap = gap of means)
    table = result.test_results.set_index("model")["precision@10"]
    assert metrics["test_hybrid_minus_als_implicit_precision_at_10"] == pytest.approx(
        table[result.selection.hybrid_label] - table["als_implicit"]
    )
    assert result.test_comparison["verdict"] in parent.data.tags["test_verdict"]


def test_the_expected_artifacts_are_attached_to_the_parent_run(trained):
    client, run_id = trained["client"], trained["parents"][0].info.run_id
    top = {a.path for a in client.list_artifacts(run_id)}
    assert {"validation", "test", "model", "summary.json"} <= top
    validation_files = {a.path for a in client.list_artifacts(run_id, "validation")}
    assert validation_files == {"validation/models.csv", "validation/hybrid_sweep.csv"}
    assert [a.path for a in client.list_artifacts(run_id, "model")] == ["model/hybrid.joblib"]


# =========================================================================== #
# Export and registry
# =========================================================================== #
def test_the_exported_artifact_serves_and_knows_which_run_made_it(trained):
    result, cfg = trained["result"], trained["cfg"]
    assert result.bundle_path == cfg.output and cfg.output.exists()

    bundle = load_bundle(cfg.output)
    service = service_from_bundle(bundle)
    info = service.info()
    assert (info["alpha"], info["normalization"]) == (result.selection.alpha, result.selection.normalization)
    assert bundle["metadata"]["training_run_id"] == result.run_id  # lineage: artifact -> experiment run
    assert bundle["metadata"]["n_ratings"] == 3600  # the deployed model is fit on ALL ratings
    assert len(service.recommend_for_user(1, k=5)) == 5


def test_registered_version_points_at_the_training_run_and_new_versions_move_the_alias(trained):
    client, cfg, result = trained["client"], trained["cfg"], trained["result"]
    assert result.model_version == "1"
    version = client.get_model_version_by_alias("test-hybrid", "candidate")
    assert str(version.version) == "1" and version.run_id == result.run_id  # backends differ: int vs str

    mlflow.set_tracking_uri(cfg.tracking_uri)  # other tests may have pointed MLflow elsewhere
    second = register_model_version(result.run_id, "model", "test-hybrid", "second try")
    assert second == "2"
    assert str(client.get_model_version_by_alias("test-hybrid", "candidate").version) == "2"


# =========================================================================== #
# Honest behaviour
# =========================================================================== #
def test_skipping_the_test_phase_never_touches_the_test_split(project):
    cfg = _config(project, run_test=False, explicit_grid={}, implicit_grid={})
    result = run_training(cfg)
    _, parents, children = _runs(cfg)
    assert result.test_results is None and result.test_comparison is None
    assert {r.data.tags["phase"] for r in children} == {"validation"}
    assert not any(key.startswith("test_") for key in parents[0].data.params)
    assert not any(key.startswith("test_") for key in parents[0].data.metrics)
    client = MlflowClient(tracking_uri=cfg.tracking_uri)
    assert "model" not in {a.path for a in client.list_artifacts(parents[0].info.run_id)}  # nothing exported


def test_selection_ignores_the_test_split(project):
    """Corrupt every rating in the test split: if selection depended on it, the choice would change."""
    baseline = run_training(_config(project, run_test=False, experiment_name="clean"))

    path = config.PROCESSED_DIR / "ratings.parquet"
    ratings = pd.read_parquet(path)
    _, _, test = chronological_split(ratings)  # the project's own split decides which rows are "test"
    in_test = pd.MultiIndex.from_frame(ratings[["userId", "movieId"]]).isin(
        pd.MultiIndex.from_frame(test[["userId", "movieId"]])
    )
    assert in_test.sum() == len(test) > 0
    ratings.loc[in_test, "rating"] = 0.5
    ratings.to_parquet(path, index=False)
    corrupted = run_training(_config(project, run_test=False, experiment_name="corrupted"))

    # Not just the final choice (which could stay the same by luck): every validation number must be
    # unchanged, because nothing in the validation phase may depend on test-split ratings.
    columns = [c for c in baseline.validation_models.columns if c != "fit_seconds"]
    pd.testing.assert_frame_equal(baseline.validation_models[columns], corrupted.validation_models[columns])
    pd.testing.assert_frame_equal(baseline.hybrid_sweep, corrupted.hybrid_sweep)
    assert corrupted.selection == baseline.selection


def test_each_phase_trains_on_the_right_data(project, monkeypatch):
    """Validation fits on train only; the test phase refits on train+validation; never on test rows."""
    import src.train as train_module

    sizes = []
    real_fit = train_module.fit_timed

    def spy(model, train, **kwargs):
        sizes.append(len(train))
        return real_fit(model, train, **kwargs)

    monkeypatch.setattr(train_module, "fit_timed", spy)
    run_training(_config(project, explicit_grid={}, implicit_grid={}))

    n_train, n_val, n_test = 2640, 480, 480  # chronological split of the 3,600 synthetic ratings
    validation_fits, test_fits = sizes[: len(sizes) - 7], sizes[len(sizes) - 7 :]
    assert set(validation_fits) == {n_train}
    assert set(test_fits) == {n_train + n_val}
    assert n_train + n_val + n_test not in sizes  # nothing is ever fit on the test rows


def test_the_same_seed_gives_the_same_results(project):
    first = run_training(_config(project, experiment_name="one", explicit_grid={}, implicit_grid={}))
    second = run_training(_config(project, experiment_name="two", explicit_grid={}, implicit_grid={}))
    columns = [c for c in first.validation_models.columns if c != "fit_seconds"]
    pd.testing.assert_frame_equal(first.validation_models[columns], second.validation_models[columns])
    pd.testing.assert_frame_equal(first.hybrid_sweep, second.hybrid_sweep)
    assert first.selection == second.selection


def test_missing_data_fails_with_the_command_to_run(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="src.data.clean"):
        run_training(_config(tmp_path))


def test_an_unavailable_representation_fails_and_the_run_is_marked_failed(project):
    cfg = _config(project, representation="embeddings", explicit_grid={}, implicit_grid={})
    with pytest.raises(ValueError, match="src.data.features --embeddings"):
        run_training(cfg)
    _, parents, _ = _runs(cfg)
    assert [p.info.status for p in parents] == ["FAILED"]  # a half-finished experiment must not look successful
