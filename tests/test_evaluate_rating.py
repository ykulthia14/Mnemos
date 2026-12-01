"""Regression tests for the src.train rating-evaluation interface."""
import pandas as pd
import pytest

from src.evaluation.metrics import evaluate_rating
from src.models.baseline import GlobalMean


def test_evaluate_rating_reports_expected_keys_and_values():
    train = pd.DataFrame({"userId": [1, 1], "movieId": [10, 11], "rating": [2.0, 4.0]})
    target = pd.DataFrame({"userId": [1, 2], "movieId": [10, 11], "rating": [2.0, 4.0]})
    metrics = evaluate_rating(GlobalMean().fit(train), target)
    assert metrics["n_rated"] == 2
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(1.0)


def test_evaluate_rating_rejects_empty_target():
    model = GlobalMean().fit(pd.DataFrame({"userId": [1], "movieId": [10], "rating": [4.0]}))
    with pytest.raises(ValueError, match="empty"):
        evaluate_rating(model, pd.DataFrame(columns=["userId", "movieId", "rating"]))


def test_evaluate_rating_rejects_ranking_only_model():
    from src.models.baseline import Popularity
    class RankingOnly(Popularity):
        predicts_ratings = False

    model = RankingOnly().fit(pd.DataFrame({"userId": [1], "movieId": [10], "rating": [4.0]}))
    with pytest.raises(ValueError, match="does not predict"):
        evaluate_rating(model, pd.DataFrame({"userId": [1], "movieId": [10], "rating": [4.0]}))
