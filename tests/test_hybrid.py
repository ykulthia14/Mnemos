"""Unit tests for the hybrid recommender (src/models/hybrid.py).

The API tests run the hybrid at alpha = 0.5, which is symmetric: swapping the two models
would still pass them. These tests use asymmetric weights and hand-checkable score vectors
so every part of the fusion formula

    S = alpha * normalise(S_collab) + (1 - alpha) * normalise(S_content)

is pinned down on its own.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import top_k_allowed
from src.models.base import Recommender
from src.models.hybrid import NORMALIZATIONS, HybridRecommender, fuse_scores, normalize_scores
from tests.conftest import COLD_MOVIE_IDS


@pytest.fixture(scope="module")
def hybrid(bundle) -> HybridRecommender:
    return bundle["hybrid"]


# =========================================================================== #
# normalize_scores
# =========================================================================== #
def test_minmax_maps_to_zero_one_and_zscore_to_zero_mean_unit_variance():
    x = np.array([2.0, 4.0, 6.0, 10.0])
    assert normalize_scores(x, "minmax") == pytest.approx([0.0, 0.25, 0.5, 1.0])
    z = normalize_scores(x, "zscore")
    assert z.mean() == pytest.approx(0.0) and z.std() == pytest.approx(1.0)


def test_rank_normalisation_is_a_percentile_that_treats_ties_equally():
    ranked = normalize_scores([1.0, 2.0, 2.0, 3.0], "rank")
    assert ranked[1] == pytest.approx(ranked[2])  # tied scores get the same value
    assert ranked[0] < ranked[1] < ranked[3]
    assert ranked.min() >= 0.0 and ranked.max() <= 1.0


@pytest.mark.parametrize("method", NORMALIZATIONS)
def test_normalisation_ignores_the_scale_of_the_scores(method):
    """The reason to normalise at all: ALS and cosine scores live on different scales."""
    scores = np.random.default_rng(1).normal(size=50)
    assert normalize_scores(scores, method) == pytest.approx(normalize_scores(scores * 1000 + 7, method))


def test_statistics_come_only_from_the_movies_marked_valid():
    """A rated movie with a huge score must not squash everything else (it is never recommended)."""
    scores = np.array([10.0, 20.0, 30.0, 1000.0])
    unseen = np.array([True, True, True, False])
    out = normalize_scores(scores, "minmax", valid=unseen)
    assert out[:3] == pytest.approx([0.0, 0.5, 1.0])  # scale set by the unseen movies only
    assert out[3] > 1.0  # the excluded movie is still transformed, just not used for the scale
    assert normalize_scores(scores, "minmax")[:3].max() < 0.1  # without the mask it would be squashed


def test_missing_scores_get_the_neutral_average_not_zero():
    scores = np.array([1.0, 2.0, 3.0, np.nan])
    for method in NORMALIZATIONS:
        out = normalize_scores(scores, method)
        assert out[3] == pytest.approx(out[:3].mean()), method  # 'no evidence' sits in the middle
    assert normalize_scores(scores, "minmax")[3] == pytest.approx(0.5)


@pytest.mark.parametrize("method", ["minmax", "zscore"])
def test_constant_scores_normalise_to_zero_instead_of_dividing_by_zero(method):
    assert normalize_scores([3.0, 3.0, 3.0], method) == pytest.approx([0.0, 0.0, 0.0])


def test_all_missing_scores_normalise_to_zeros():
    assert normalize_scores([np.nan, np.nan]) == pytest.approx([0.0, 0.0])


def test_unknown_normalisation_is_rejected():
    with pytest.raises(ValueError, match="normalization"):
        normalize_scores([1.0, 2.0], "banana")


# =========================================================================== #
# fuse_scores
# =========================================================================== #
def test_alpha_is_the_weight_on_the_collaborative_scores():
    collab, content = np.array([0.0, 1.0]), np.array([1.0, 0.0])  # opposite opinions
    assert fuse_scores(collab, content, alpha=0.75) == pytest.approx([0.25, 0.75])
    assert fuse_scores(collab, content, alpha=0.25) == pytest.approx([0.75, 0.25])
    assert fuse_scores(collab, content, alpha=1.0) == pytest.approx([0.0, 1.0])  # collaborative only
    assert fuse_scores(collab, content, alpha=0.0) == pytest.approx([1.0, 0.0])  # content only


def test_fusion_normalises_each_side_before_blending():
    collab = np.array([100.0, 300.0])  # huge scale
    content = np.array([0.2, 0.1])  # tiny scale, opposite opinion
    assert fuse_scores(collab, content, alpha=0.5) == pytest.approx([0.5, 0.5])  # equal say despite scales


# =========================================================================== #
# The model
# =========================================================================== #
def test_alpha_and_normalization_are_validated(hybrid):
    for bad_alpha in (-0.1, 1.1):
        with pytest.raises(ValueError, match="alpha"):
            HybridRecommender(hybrid.collaborative, hybrid.content, alpha=bad_alpha)
    with pytest.raises(ValueError, match="normalization"):
        HybridRecommender(hybrid.collaborative, hybrid.content, normalization="banana")


@pytest.mark.parametrize("normalization", ["minmax", "zscore"])
def test_alpha_one_and_zero_reproduce_the_two_component_models(hybrid, normalization):
    only_collab = hybrid.with_alpha(1.0, normalization)
    only_content = hybrid.with_alpha(0.0, normalization)
    for user in (1, 17, 60, 100):
        assert only_collab.recommend(user, 10) == hybrid.collaborative.recommend(user, 10)
        assert only_content.recommend(user, 10) == hybrid.content.recommend(user, 10)


def test_recommendations_follow_the_documented_formula(hybrid):
    user, alpha = 12, 0.5
    collab, content, valid = hybrid.component_scores(user)
    expected = alpha * normalize_scores(collab, "minmax", valid) + (1 - alpha) * normalize_scores(
        content, "minmax", valid
    )
    expected_ids = hybrid.item_ids[top_k_allowed(expected, valid, 10)]
    assert hybrid.recommend(user, 10) == [int(m) for m in expected_ids]


def test_with_alpha_shares_the_trained_components_and_leaves_the_original_alone(hybrid):
    clone = hybrid.with_alpha(0.9)
    assert clone.collaborative is hybrid.collaborative and clone.content is hybrid.content
    assert (clone.alpha, hybrid.alpha) == (0.9, 0.5)
    assert clone.normalization == hybrid.normalization


def test_recommendations_never_include_movies_the_user_already_rated(hybrid):
    for user in (1, 5, 30):
        seen = set(hybrid.seen_items(user).tolist())
        assert seen and not seen & set(hybrid.recommend(user, 20))
    assert set(hybrid.recommend(5, 100, exclude_seen=False)) & set(hybrid.seen_items(5).tolist())


# ----------------------------- cold start ---------------------------------- #
def test_the_movie_universe_is_the_union_of_both_models(hybrid):
    cold = set(COLD_MOVIE_IDS)
    assert cold <= set(hybrid.item_ids) and not cold & set(hybrid.collaborative.item_ids)
    assert cold <= set(hybrid.content.item_ids)


def test_never_rated_movies_have_no_collaborative_score_but_a_finite_blended_one(hybrid):
    collab, content, valid = hybrid.component_scores(3)
    # "never rated" = unknown to the collaborative model (the five designated cold movies, plus any
    # others the random catalogue left unrated)
    unrated = ~np.isin(hybrid.item_ids, hybrid.collaborative.item_ids)
    assert set(COLD_MOVIE_IDS) <= set(hybrid.item_ids[unrated])
    assert np.isnan(collab[unrated]).all() and np.isfinite(collab[~unrated]).all()
    assert np.isfinite(content).all()  # the content model can score every movie, rated or not

    fused = hybrid.score_items(3)
    assert np.isfinite(fused).all()  # nothing is dropped or turned into NaN
    normalised = normalize_scores(collab, "minmax", valid)
    assert normalised[unrated] == pytest.approx(np.full(unrated.sum(), normalised[~unrated & valid].mean()))


# ------------------------------ similar / fold-in --------------------------- #
def test_similar_items_come_from_the_content_model_even_for_unrated_movies(hybrid):
    for movie in (10, COLD_MOVIE_IDS[0]):
        assert hybrid.similar_items(movie, 5) == hybrid.content.similar_items(movie, 5)
    with pytest.raises(KeyError):
        hybrid.similar_items(424242)


def test_fold_in_recommendations_follow_the_formula_and_exclude_the_liked_movies(hybrid):
    liked = [int(m) for m in hybrid.collaborative.item_ids[:3]]
    collab, content, valid = hybrid.component_scores_from_items(liked)
    assert collab is not None and content is not None
    assert not valid[np.isin(hybrid.item_ids, liked)].any() and valid.sum() == len(valid) - 3

    expected = fuse_scores(collab, content, hybrid.alpha, hybrid.normalization, valid)
    expected_ids = hybrid.item_ids[top_k_allowed(expected, valid, 10)]
    assert hybrid.recommend_from_items(liked, 10) == [int(m) for m in expected_ids]


def test_fold_in_with_only_unknown_movies_falls_back_to_popularity(hybrid):
    collab, content, valid = hybrid.component_scores_from_items([424242, 424243])
    assert collab is None and content is None and valid.all()
    recs = hybrid.recommend_from_items([424242], 5)
    assert len(recs) == 5 and set(recs) <= set(hybrid.item_ids)


# --------------------------------- misc ------------------------------------ #
def test_it_ranks_but_does_not_predict_ratings(hybrid):
    assert hybrid.predicts_ratings is False
    with pytest.raises(NotImplementedError):
        hybrid.predict([1], [1])


def test_params_describe_the_blend_and_both_components(hybrid):
    params = hybrid.get_params()
    assert params["alpha"] == 0.5 and params["normalization"] == "minmax"
    assert params["collaborative"] == "als_implicit" and params["content"] == "content_based"
    assert "collab_n_factors" in params and "content_representation" in params


def test_a_saved_hybrid_gives_identical_recommendations(hybrid, tmp_path):
    hybrid.save(tmp_path / "hybrid.joblib")
    loaded = Recommender.load(tmp_path / "hybrid.joblib")
    for user in (1, 40, 90):
        assert loaded.recommend(user, 10) == hybrid.recommend(user, 10)
