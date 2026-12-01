"""Unit tests for the evaluation code: metrics, the shared evaluation set, the evaluator, the split.

The evaluation code decides which model "wins", so a silent bug here would corrupt every
result in the project. These tests pin each metric to a hand calculation and check the
protocol guarantees (same users, same candidates, no leakage) directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    RankingEvalSet,
    build_ranking_eval_set,
    evaluate_ranking,
    mae,
    paired_bootstrap,
    ranking_metrics,
    rmse,
    top_k_allowed,
)
from src.evaluation.split import chronological_split
from src.models.base import Recommender


# =========================================================================== #
# Rating metrics
# =========================================================================== #
def test_rmse_and_mae_known_values():
    true, pred = [3.0, 4.0, 5.0], [2.0, 4.0, 7.0]  # errors: 1, 0, -2
    assert rmse(true, pred) == pytest.approx(np.sqrt((1 + 0 + 4) / 3))
    assert mae(true, pred) == pytest.approx(1.0)


def test_rmse_and_mae_are_zero_for_perfect_predictions_and_accept_float32():
    values = np.array([1.5, 2.5, 4.0], dtype="float32")
    assert rmse(values, values) == 0.0 and mae(values, values) == 0.0


def test_rmse_penalises_large_errors_more_than_mae_does():
    true, pred = [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0]
    assert rmse(true, pred) == pytest.approx(2.0)
    assert mae(true, pred) == pytest.approx(1.0)


# =========================================================================== #
# Ranking metrics for one user
# =========================================================================== #
def test_ranking_metrics_match_a_hand_calculation():
    # Hits at ranks 2 and 4; the third relevant movie (20) is never recommended.
    precision, recall, ndcg = ranking_metrics(range(1, 11), [2, 4, 20], k=10)
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    ideal_dcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)  # three relevant items, all at the top
    assert precision == pytest.approx(2 / 10)
    assert recall == pytest.approx(2 / 3)
    assert ndcg == pytest.approx(dcg / ideal_dcg)


def test_perfect_ranking_scores_one():
    assert ranking_metrics([5, 6, 7], [5, 6, 7], k=3) == pytest.approx((1.0, 1.0, 1.0))


def test_no_hits_scores_zero():
    assert ranking_metrics([1, 2, 3], [9], k=3) == (0.0, 0.0, 0.0)


def test_empty_relevant_set_scores_zero_without_dividing_by_zero():
    assert ranking_metrics([1, 2, 3], [], k=3) == (0.0, 0.0, 0.0)


def test_precision_is_divided_by_k_even_when_fewer_than_k_items_are_ranked():
    precision, recall, ndcg = ranking_metrics([1], [1], k=10)
    assert precision == pytest.approx(0.1) and recall == 1.0 and ndcg == 1.0


def test_ndcg_ideal_uses_min_of_relevant_count_and_k():
    # 3 relevant movies all found at the top of a k=10 list: NDCG is exactly 1, not penalised
    # for k being bigger than the number of relevant items.
    precision, recall, ndcg = ranking_metrics([1, 2, 3, 90, 91, 92, 93, 94, 95, 96], [1, 2, 3], k=10)
    assert (precision, recall) == pytest.approx((0.3, 1.0)) and ndcg == pytest.approx(1.0)


def test_recall_is_relative_to_all_relevant_movies_even_when_there_are_more_than_k():
    relevant = list(range(20))
    precision, recall, ndcg = ranking_metrics(list(range(10)), relevant, k=10)
    assert precision == 1.0 and recall == pytest.approx(0.5) and ndcg == pytest.approx(1.0)


def test_only_the_top_k_are_counted():
    ranked = [*range(100, 110), 7]  # the relevant movie is at rank 11
    assert ranking_metrics(ranked, [7], k=10) == (0.0, 0.0, 0.0)
    assert ranking_metrics(ranked, [7], k=11)[0] == pytest.approx(1 / 11)


def test_ndcg_rewards_ranking_a_hit_earlier():
    _, _, early = ranking_metrics([1, 9, 9], [1], k=3)
    _, _, late = ranking_metrics([9, 9, 1], [1], k=3)
    assert early == pytest.approx(1.0) and late == pytest.approx(1 / np.log2(4))
    assert early > late


def test_metrics_always_lie_between_zero_and_one():
    rng = np.random.default_rng(0)
    for _ in range(200):
        ranked = rng.choice(60, size=rng.integers(1, 30), replace=False)
        relevant = rng.choice(60, size=rng.integers(1, 40), replace=False)
        for value in ranking_metrics(ranked, relevant, k=int(rng.integers(1, 25))):
            assert 0.0 <= value <= 1.0 + 1e-12


# =========================================================================== #
# top_k_allowed
# =========================================================================== #
def test_top_k_allowed_respects_the_mask_and_orders_by_score():
    scores = [5.0, 4.0, 3.0, 2.0, 1.0]
    allowed = np.array([False, True, True, False, True])
    assert list(top_k_allowed(scores, allowed, k=2)) == [1, 2]


def test_top_k_allowed_ranks_nan_scores_last_and_never_selects_them_over_real_scores():
    assert list(top_k_allowed([np.nan, 1.0, 2.0], np.ones(3, dtype=bool), k=2)) == [2, 1]


def test_top_k_allowed_returns_fewer_than_k_when_few_are_allowed():
    scores, allowed = [9.0, 8.0, 7.0, 6.0], np.array([True, False, False, True])
    assert list(top_k_allowed(scores, allowed, k=10)) == [0, 3]
    assert len(top_k_allowed(scores, np.zeros(4, dtype=bool), k=3)) == 0


# =========================================================================== #
# The shared evaluation set
# =========================================================================== #
@pytest.fixture()
def train_and_target():
    train = pd.DataFrame({"userId": [1, 1, 2, 3], "movieId": [1, 2, 1, 5], "rating": [4.0, 3.0, 5.0, 2.0]})
    target = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 4],
            "movieId": [10, 11, 12, 13, 10, 10],
            "rating": [5.0, 3.0, 4.0, 4.5, 2.0, 5.0],
        }
    )
    # user 1: 10 (5.0) and 12 (4.0, exactly at the threshold) are relevant; 11 (3.0) is not
    # user 2: 13 is liked but not a candidate; 10 is a candidate but disliked  -> not eligible
    # user 4: likes movie 10 but never appears in train                         -> not eligible
    return train, target


def test_eval_set_applies_relevance_candidates_and_known_user_rules(train_and_target):
    train, target = train_and_target
    eval_set = build_ranking_eval_set(train, target, candidate_ids=[10, 11, 12])
    assert list(eval_set.users) == [1]
    assert set(eval_set.relevant[1]) == {10, 12}  # threshold is inclusive (>= 4.0)
    assert len(eval_set) == 1


def test_eval_set_threshold_is_configurable(train_and_target):
    train, target = train_and_target
    eval_set = build_ranking_eval_set(train, target, [10, 11, 12], relevance_threshold=4.5)
    assert set(eval_set.relevant[1]) == {10}


def test_eval_set_candidate_ids_are_deduplicated_and_masks_line_up(train_and_target):
    train, target = train_and_target
    eval_set = build_ranking_eval_set(train, target, [12, 10, 10, 11])
    assert list(eval_set.candidate_ids) == [10, 11, 12]
    mask = eval_set.candidate_mask(np.array([9, 10, 11, 12, 13]))
    assert list(mask) == [False, True, True, True, False]


def test_eval_set_user_sampling_is_seeded_sorted_and_a_subset():
    n_users = 60
    train = pd.DataFrame({"userId": range(n_users), "movieId": 1, "rating": 3.0})
    target = pd.DataFrame({"userId": range(n_users), "movieId": 2, "rating": 5.0})

    everyone = build_ranking_eval_set(train, target, [2])
    a = build_ranking_eval_set(train, target, [2], max_users=10, seed=3)
    b = build_ranking_eval_set(train, target, [2], max_users=10, seed=3)
    c = build_ranking_eval_set(train, target, [2], max_users=10, seed=4)

    assert len(everyone) == n_users  # no sampling unless asked: every eligible user counts
    assert len(a) == 10 and list(a.users) == sorted(a.users)
    assert list(a.users) == list(b.users)  # same seed -> every model sees identical users
    assert list(a.users) != list(c.users)
    assert set(a.users) <= set(everyone.users) and set(a.relevant) == {int(u) for u in a.users}


def test_eval_set_describe_mentions_the_protocol(train_and_target):
    train, target = train_and_target
    text = build_ranking_eval_set(train, target, [10, 11, 12]).describe()
    assert "1 eligible users" in text and "3 candidate movies" in text and "4.0" in text


# =========================================================================== #
# The evaluator
# =========================================================================== #
class ScoreTable(Recommender):
    """A 'model' whose scores are given directly, so the expected output is known."""

    name = "score_table"

    def __init__(self, item_ids, scores, seen):
        super().__init__()
        self.item_ids = np.asarray(item_ids)
        self._scores = scores
        self._seen = {u: np.asarray(s) for u, s in seen.items()}
        self.is_fitted = True

    def fit(self, train):
        return self

    def predict(self, user_ids, movie_ids):
        raise NotImplementedError

    def score_items(self, user_id):
        return np.asarray(self._scores[user_id], dtype="float64")


@pytest.fixture()
def scored_model_and_eval_set():
    items = [1, 2, 3, 4, 5, 6]
    model = ScoreTable(
        items,
        scores={
            7: [10, 9, 8, 7, 6, 5],  # best-to-worst: 1, 2, 3, 4, 5, 6
            8: [1, 2, 9, 3, 4, 5],  # best: 3 first
        },
        seen={7: [2], 8: []},
    )
    eval_set = RankingEvalSet(
        candidate_ids=np.array([2, 3, 4, 5, 6]),  # movie 1 is NOT a candidate
        users=np.array([7, 8]),
        relevant={7: np.array([4, 6]), 8: np.array([3])},
        relevance_threshold=4.0,
    )
    return model, eval_set


def test_evaluator_skips_non_candidates_and_already_seen_movies(scored_model_and_eval_set):
    model, eval_set = scored_model_and_eval_set
    result = evaluate_ranking(model, eval_set, k=2)
    row7 = result.per_user.set_index("userId").loc[7]
    # User 7's raw top-2 are movies 1 (not a candidate) and 2 (already seen); the evaluator must
    # skip both and recommend [3, 4]. Only movie 4 is relevant, at rank 2.
    assert row7["precision"] == pytest.approx(1 / 2)
    assert row7["recall"] == pytest.approx(1 / 2)
    assert row7["ndcg"] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))


def test_evaluator_averages_over_users_and_reports_the_user_count(scored_model_and_eval_set):
    model, eval_set = scored_model_and_eval_set
    metrics = evaluate_ranking(model, eval_set, k=2).metrics
    ndcg_user7 = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
    assert metrics["precision@2"] == pytest.approx((0.5 + 0.5) / 2)
    assert metrics["recall@2"] == pytest.approx((0.5 + 1.0) / 2)  # user 8 finds their only relevant movie
    assert metrics["ndcg@2"] == pytest.approx((ndcg_user7 + 1.0) / 2)
    assert metrics["n_users"] == 2


def test_evaluator_extra_metrics_are_averaged_alongside_the_standard_ones(scored_model_and_eval_set):
    model, eval_set = scored_model_and_eval_set
    seen_args = []

    def extra(user, ranked_ids):
        seen_args.append((user, list(ranked_ids)))
        return {"first_id": float(ranked_ids[0])}

    result = evaluate_ranking(model, eval_set, k=2, extra_metrics=extra)
    assert seen_args == [(7, [3, 4]), (8, [3, 6])]  # user 8: scores 9 (movie 3) then 5 (movie 6)
    assert result.metrics["first_id"] == pytest.approx(3.0)
    assert "first_id" in result.per_user.columns


def test_evaluator_uses_the_same_users_and_candidates_for_every_model(scored_model_and_eval_set):
    """Two different models evaluated on one eval set are scored on identical users."""
    model, eval_set = scored_model_and_eval_set
    reversed_model = ScoreTable(
        model.item_ids,
        scores={u: list(reversed(model._scores[u])) for u in (7, 8)},
        seen={7: [2], 8: []},
    )
    first = evaluate_ranking(model, eval_set, k=2).per_user["userId"]
    second = evaluate_ranking(reversed_model, eval_set, k=2).per_user["userId"]
    assert list(first) == list(second) == [7, 8]


# =========================================================================== #
# Bootstrap significance test
# =========================================================================== #
def test_bootstrap_detects_a_consistent_improvement():
    diff, low, high = paired_bootstrap(np.full(200, 0.20), np.full(200, 0.10))
    assert diff == pytest.approx(0.10) and low > 0


def test_bootstrap_interval_contains_zero_when_models_are_indistinguishable():
    rng = np.random.default_rng(0)
    a = rng.normal(0.1, 0.05, 300)
    _, low, high = paired_bootstrap(a, a + rng.normal(0, 0.01, 300))
    assert low < 0 < high


def test_bootstrap_is_reproducible_and_the_interval_brackets_the_mean():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.2, 0.1, 150), rng.normal(0.18, 0.1, 150)
    first, second = paired_bootstrap(a, b, seed=5), paired_bootstrap(a, b, seed=5)
    assert first == second
    mean, low, high = first
    assert low <= mean <= high


def test_bootstrap_is_antisymmetric():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.3, 0.1, 100), rng.normal(0.25, 0.1, 100)
    mean_ab, low_ab, high_ab = paired_bootstrap(a, b)
    mean_ba, low_ba, high_ba = paired_bootstrap(b, a)
    assert mean_ab == pytest.approx(-mean_ba)
    assert low_ab == pytest.approx(-high_ba) and high_ab == pytest.approx(-low_ba)


# =========================================================================== #
# Chronological split
# =========================================================================== #
def make_ratings(counts: dict[int, int]) -> pd.DataFrame:
    """Each user rates `n` movies; a higher movieId always means a later timestamp."""
    rows = []
    for user, n in counts.items():
        for i in range(n):
            rows.append((user, 1000 * user + i, 3.0, pd.Timestamp("2020-01-01") + pd.Timedelta(days=i)))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_split_partitions_every_rating_exactly_once():
    ratings = make_ratings({1: 20, 2: 10, 3: 9})
    train, val, test = chronological_split(ratings)
    parts = pd.concat([train, val, test])
    assert len(parts) == len(ratings)
    assert not parts.duplicated(["userId", "movieId"]).any()
    assert set(parts["movieId"]) == set(ratings["movieId"])


def test_split_sizes_follow_the_fractions_with_at_least_one_rating_each():
    train, val, test = chronological_split(make_ratings({1: 20, 2: 10}))
    sizes = lambda df, user: int((df["userId"] == user).sum())  # noqa: E731
    assert (sizes(train, 1), sizes(val, 1), sizes(test, 1)) == (14, 3, 3)  # floor(20 * 0.15) = 3
    assert (sizes(train, 2), sizes(val, 2), sizes(test, 2)) == (8, 1, 1)  # floor(1.5) = 1


def test_split_puts_the_most_recent_ratings_in_test_so_models_predict_the_future():
    train, val, test = chronological_split(make_ratings({1: 20}))
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert sorted(test["movieId"]) == [1017, 1018, 1019]  # the user's three latest ratings


def test_split_keeps_users_with_too_little_history_entirely_in_train():
    train, val, test = chronological_split(make_ratings({1: 20, 3: 9}))
    assert (train["userId"] == 3).sum() == 9
    assert 3 not in set(val["userId"]) and 3 not in set(test["userId"])


def test_split_guarantees_hold_for_reasonable_settings():
    """Every user is in train; every eligible user has data in val and test too."""
    for val_frac, test_frac in [(0.1, 0.1), (0.15, 0.15), (0.2, 0.3), (0.3, 0.2)]:
        ratings = make_ratings({u: n for u, n in enumerate(range(3, 60), start=1)})
        train, val, test = chronological_split(ratings, val_frac, test_frac, min_ratings=10)
        assert set(train["userId"]) == set(ratings["userId"]), (val_frac, test_frac)
        eligible = {u for u, n in ratings.groupby("userId").size().items() if n >= 10}
        assert set(val["userId"]) == eligible == set(test["userId"]), (val_frac, test_frac)


def test_split_is_independent_of_input_row_order_and_breaks_timestamp_ties_by_movie_id():
    ratings = make_ratings({1: 20, 2: 15})
    ratings["timestamp"] = pd.Timestamp("2020-01-01")  # every rating has the same timestamp
    shuffled = ratings.sample(frac=1, random_state=0)
    for original, other in zip(chronological_split(ratings), chronological_split(shuffled), strict=True):
        pd.testing.assert_frame_equal(original, other)


def test_split_does_not_modify_its_input():
    ratings = make_ratings({1: 20}).sample(frac=1, random_state=1)
    before = ratings.copy()
    chronological_split(ratings)
    pd.testing.assert_frame_equal(ratings, before)


@pytest.mark.parametrize("val_frac,test_frac", [(0.5, 0.5), (0.7, 0.4)])
def test_split_rejects_fractions_that_leave_nothing_for_training(val_frac, test_frac):
    with pytest.raises(ValueError, match="below 1"):
        chronological_split(make_ratings({1: 20}), val_frac, test_frac)
