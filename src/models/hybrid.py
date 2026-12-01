"""Hybrid recommender: weighted fusion of collaborative and content-based scores.

    S_hybrid(u, i) = alpha * S_collab(u, i) + (1 - alpha) * S_content(u, i)

The two models score on completely different scales (ALS gives unbounded dot
products, content-based gives cosine similarities), so adding raw scores would
let whichever has bigger numbers win regardless of alpha. Each user's scores are
therefore normalised *per user* before they are blended:

    minmax   (x - min) / (max - min)            -> [0, 1], keeps the score gaps
    zscore   (x - mean) / std                   -> robust to differing spreads
    rank     percentile rank in [0, 1]          -> ignores magnitudes entirely

Statistics are computed over the movies the user hasn't rated, because rated
movies are never recommended and their extreme scores would distort the scale.

Cold-start movies (content features but no ratings) have no collaborative score.
Instead of dropping them, they receive the *average* normalised collaborative
score - "no evidence either way" - so the content side decides where they land.
That, plus delegating ``similar_items`` to the content model, is how the hybrid
keeps the content model's ability to surface semantically related and brand-new
movies.

Run the full experiment (weight sweep on validation, one final test run):

    python -m src.models.hybrid
    python -m src.models.hybrid --alphas 0.5 0.9 0.95 0.98 --normalizations minmax
"""

from __future__ import annotations

import argparse
import copy
import logging

import numpy as np
import pandas as pd

from src import config
from src.data.features import FeatureSet, load_features
from src.evaluation.metrics import (
    DEFAULT_K,
    RELEVANCE_THRESHOLD,
    RankingEvalSet,
    build_ranking_eval_set,
    evaluate_ranking,
    paired_bootstrap,
    ranking_metrics,
    top_k_allowed,
)
from src.evaluation.split import chronological_split
from src.models.base import Recommender, top_k_indices
from src.models.baseline import Popularity
from src.models.collaborative import ImplicitALS
from src.models.content_based import ContentBased

logger = logging.getLogger(__name__)

NORMALIZATIONS = ("minmax", "zscore", "rank")
DEFAULT_ALPHAS = (0.25, 0.50, 0.75, 0.90)  # weight on the collaborative model


# Normalisation and fusion
def normalize_scores(scores, method: str = "minmax", valid: np.ndarray | None = None) -> np.ndarray:
    """Rescale one user's scores to a common scale.

    Args:
        scores: raw scores; NaN marks "this model has no score for this movie".
        method: one of ``NORMALIZATIONS``.
        valid: boolean mask of the movies used to compute the statistics (e.g.
            the movies the user hasn't rated). All finite scores are still
            transformed; NaN entries get the mean normalised value.
    """
    if method not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got '{method}'")

    scores = np.asarray(scores, dtype="float64")
    finite = np.isfinite(scores)
    use = finite if valid is None else finite & np.asarray(valid, dtype=bool)
    if not use.any():
        return np.zeros(scores.shape)

    reference = scores[use]
    out = np.full(scores.shape, np.nan)
    if method == "minmax":
        lo, hi = reference.min(), reference.max()
        out[finite] = (scores[finite] - lo) / (hi - lo) if hi > lo else 0.0
    elif method == "zscore":
        mean, std = reference.mean(), reference.std()
        out[finite] = (scores[finite] - mean) / std if std > 0 else 0.0
    else:  # rank: fraction of reference scores below, counting ties as half
        ordered = np.sort(reference)
        below = np.searchsorted(ordered, scores[finite], side="left")
        at_or_below = np.searchsorted(ordered, scores[finite], side="right")
        out[finite] = (below + at_or_below) / (2.0 * len(ordered))

    out[~finite] = out[use].mean()  # no score from this model -> neutral
    return out


def fuse_scores(
    collab, content, alpha: float, normalization: str = "minmax", valid: np.ndarray | None = None
) -> np.ndarray:
    """alpha * normalised(collab) + (1 - alpha) * normalised(content)."""
    return alpha * normalize_scores(collab, normalization, valid) + (1.0 - alpha) * normalize_scores(
        content, normalization, valid
    )


# The model
class HybridRecommender(Recommender):
    """Blend of a collaborative and a content-based recommender.

    Args:
        collaborative: any ranking model with ``score_items`` (e.g. ``ImplicitALS``).
        content: a ``ContentBased`` model.
        alpha: weight on the collaborative score, in [0, 1]. 1 = collaborative only,
            0 = content only.
        normalization: ``"minmax"``, ``"zscore"`` or ``"rank"``.

    The movie universe is the union of both models' movies. Use ``fit`` to train
    both components, or ``from_fitted`` to wrap components that are already
    trained (so a sweep over alpha doesn't retrain anything).
    """

    name = "hybrid"
    predicts_ratings = False

    def __init__(
        self,
        collaborative: Recommender,
        content: Recommender,
        alpha: float = 0.5,
        normalization: str = "minmax",
    ) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got '{normalization}'")
        self.collaborative = collaborative
        self.content = content
        self.alpha = alpha
        self.normalization = normalization

    # ----- construction ---------------------------------------------------- #
    @classmethod
    def from_fitted(
        cls, collaborative: Recommender, content: Recommender, alpha: float = 0.5,
        normalization: str = "minmax",
    ) -> "HybridRecommender":
        """Wrap two already-trained components without retraining them."""
        for model in (collaborative, content):
            model._check_fitted()
        hybrid = cls(collaborative, content, alpha, normalization)
        hybrid._setup()
        return hybrid

    def with_alpha(self, alpha: float, normalization: str | None = None) -> "HybridRecommender":
        """A copy with different blending settings that shares the trained components."""
        clone = copy.copy(self)
        clone.__init__(self.collaborative, self.content, alpha, normalization or self.normalization)
        clone._setup()
        return clone

    def fit(self, train: pd.DataFrame) -> "HybridRecommender":
        self.collaborative.fit(train)
        self.content.fit(train)
        self._setup()
        return self

    def _setup(self) -> None:
        c, t = self.collaborative, self.content
        self.item_ids = np.union1d(c.item_ids, t.item_ids)
        self._index = pd.Index(self.item_ids)
        self._collab_rows = self._index.get_indexer(c.item_ids)
        self._content_rows = self._index.get_indexer(t.item_ids)
        self._seen = c._seen
        self.is_fitted = True

    # ----- scoring --------------------------------------------------------- #
    def component_scores(self, user_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Raw collaborative scores, raw content scores, and the unseen-movie mask.

        Both score vectors are aligned to ``item_ids``; NaN marks movies a
        component can't score (e.g. cold-start movies for the collaborative side).
        """
        self._check_fitted()
        n = len(self.item_ids)
        collab = np.full(n, np.nan)
        collab[self._collab_rows] = self.collaborative.score_items(user_id)
        content = np.full(n, np.nan)
        content[self._content_rows] = self.content.score_items(user_id)
        valid = ~np.isin(self.item_ids, self.seen_items(user_id))
        return collab, content, valid

    def score_items(self, user_id: int) -> np.ndarray:
        collab, content, valid = self.component_scores(user_id)
        return fuse_scores(collab, content, self.alpha, self.normalization, valid)

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        raise NotImplementedError(
            "HybridRecommender ranks movies but does not predict star ratings. "
            "Use ExplicitALS (or BiasModel) for rating prediction."
        )

    # ----- what the API and the Streamlit app call ------------------------- #
    def similar_items(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Semantically similar movies, from the content model.

        Delegated on purpose: content similarity works for any movie with
        features (including ones nobody has rated) and is explainable.
        """
        return self.content.similar_items(movie_id, k)

    def _fold_in(self, model: Recommender, rows: np.ndarray, movie_ids) -> np.ndarray | None:
        scorer = getattr(model, "score_from_items", None)
        raw = scorer(movie_ids) if scorer is not None else None
        if raw is None:
            return None
        aligned = np.full(len(self.item_ids), np.nan)
        aligned[rows] = raw
        return aligned

    def component_scores_from_items(
        self, movie_ids
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
        """Raw fold-in scores for someone who likes ``movie_ids`` (not in the training data).

        Returns (collaborative, content, valid). Each score vector is aligned to
        ``item_ids`` and is None if that model can't score the request (e.g. none
        of the movies are known to it). ``valid`` is False for the movies in the
        request, which should not be recommended back.
        """
        self._check_fitted()
        movie_ids = list(movie_ids)
        collab = self._fold_in(self.collaborative, self._collab_rows, movie_ids)
        content = self._fold_in(self.content, self._content_rows, movie_ids)

        liked = self._index.get_indexer(np.asarray(movie_ids))
        valid = np.ones(len(self.item_ids), dtype=bool)
        valid[liked[liked >= 0]] = False
        return collab, content, valid

    def recommend_from_items(self, movie_ids, k: int = 10) -> list[int]:
        """Recommendations for someone not in the training data, from movies they like.

        Blends both models' fold-in scores with the same weights as for real users.
        If one model can't score the request, the other is used alone.
        """
        movie_ids = list(movie_ids)
        collab, content, valid = self.component_scores_from_items(movie_ids)
        if collab is None and content is None:
            return self.content.recommend_from_items(movie_ids, k)  # popularity fallback

        if collab is None:
            scores = normalize_scores(content, self.normalization, valid)
        elif content is None:
            scores = normalize_scores(collab, self.normalization, valid)
        else:
            scores = fuse_scores(collab, content, self.alpha, self.normalization, valid)
        scores[~valid] = -np.inf
        return [int(m) for m in self.item_ids[top_k_indices(scores, k)]]

    def get_params(self) -> dict:
        params = {
            "alpha": self.alpha,
            "normalization": self.normalization,
            "collaborative": self.collaborative.name,
            "content": self.content.name,
        }
        params.update({f"collab_{k}": v for k, v in self.collaborative.get_params().items()})
        params.update({f"content_{k}": v for k, v in self.content.get_params().items()})
        return params


# Content-retention diagnostics
def _content_alignment(
    content_raw: np.ndarray, allowed: np.ndarray, top_pos: np.ndarray, content_top: np.ndarray, k: int
) -> tuple[float, float]:
    """How much do a model's top-k look like what the content model would pick?

    affinity: average percentile (0-1) of the recommended movies in the content
              model's own ranking of this user's candidates (1 = its best picks).
    overlap:  share of the top-k that the content model also has in its top-k.
    """
    percentile = normalize_scores(content_raw, "rank", allowed)
    affinity = float(percentile[top_pos].mean()) if len(top_pos) else 0.0
    overlap = len(np.intersect1d(top_pos, content_top)) / k
    return affinity, overlap


def content_alignment_metrics(hybrid: HybridRecommender, eval_set: RankingEvalSet, k: int):
    """An ``extra_metrics`` callback for ``evaluate_ranking`` (works for any model)."""
    cand_mask = eval_set.candidate_mask(hybrid.item_ids)

    def extra(user: int, ranked_ids: np.ndarray) -> dict[str, float]:
        _, content_raw, valid = hybrid.component_scores(user)
        allowed = cand_mask & valid
        content_top = top_k_allowed(content_raw, allowed, k)
        top_pos = hybrid._index.get_indexer(ranked_ids)
        affinity, overlap = _content_alignment(content_raw, allowed, top_pos, content_top, k)
        return {"content_affinity": affinity, f"content_overlap@{k}": overlap}

    return extra

# Weight sweep
def sweep_weights(
    hybrid: HybridRecommender,
    eval_set: RankingEvalSet,
    alphas=DEFAULT_ALPHAS,
    normalizations=NORMALIZATIONS,
    k: int = DEFAULT_K,
) -> pd.DataFrame:
    """Evaluate every (normalization, alpha) pair on the same users and candidates.

    Each user's raw component scores are computed once and re-blended for every
    setting, so the sweep costs little more than a single evaluation.
    """
    cand_mask = eval_set.candidate_mask(hybrid.item_ids)
    configs = [(norm, float(a)) for norm in normalizations for a in alphas]
    totals = {cfg: np.zeros(5) for cfg in configs}  # precision, recall, ndcg, affinity, overlap

    for user in eval_set.users:
        user = int(user)
        collab, content, valid = hybrid.component_scores(user)
        allowed = cand_mask & valid
        relevant = eval_set.relevant[user]
        content_top = top_k_allowed(content, allowed, k)

        for norm in normalizations:
            collab_n = normalize_scores(collab, norm, valid)
            content_n = normalize_scores(content, norm, valid)
            for alpha in alphas:
                top = top_k_allowed(alpha * collab_n + (1.0 - alpha) * content_n, allowed, k)
                p, r, n = ranking_metrics(hybrid.item_ids[top], relevant, k)
                aff, ov = _content_alignment(content, allowed, top, content_top, k)
                totals[(norm, float(alpha))] += (p, r, n, aff, ov)

    rows = []
    for (norm, alpha), total in totals.items():
        p, r, n, aff, ov = total / len(eval_set)
        rows.append(
            {
                "normalization": norm,
                "collab_weight": alpha,
                "content_weight": round(1.0 - alpha, 4),
                f"precision@{k}": p,
                f"recall@{k}": r,
                f"ndcg@{k}": n,
                "content_affinity": aff,
                f"content_overlap@{k}": ov,
            }
        )
    return pd.DataFrame(rows)

# The experiment
def _fit_components(
    train: pd.DataFrame, features: FeatureSet, representation: str, seed: int
) -> tuple[Popularity, ImplicitALS, ContentBased]:
    return (
        Popularity().fit(train),
        ImplicitALS(seed=seed).fit(train),
        ContentBased(features, representation=representation).fit(train),
    )


def _reference_rows(models, hybrid, eval_set, k) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate standalone models with the same protocol (and diagnostics) as the hybrids."""
    extra = content_alignment_metrics(hybrid, eval_set, k)
    rows, per_user = [], {}
    for label, model in models:
        result = evaluate_ranking(model, eval_set, k, extra_metrics=extra)
        rows.append({"model": label, **result.metrics})
        per_user[label] = result.per_user
    return pd.DataFrame(rows), per_user



def reference_rows(models, hybrid, eval_set, k) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Public evaluation helper used by the training pipeline.

    Keep the standalone hybrid experiment and MLflow training evaluation
    consistent by delegating to the same implementation.
    """
    return _reference_rows(models, hybrid, eval_set, k)


def run_experiment(
    k: int = DEFAULT_K,
    alphas=DEFAULT_ALPHAS,
    normalizations=NORMALIZATIONS,
    max_users: int | None = None,
    representation: str = "tfidf",
    target: float | None = None,
    run_test: bool = True,
    seed: int = config.RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Tune the blend on validation, then report once on a held-out test set."""
    features = load_features()
    ratings = pd.read_parquet(config.PROCESSED_DIR / "ratings.parquet")
    train, val, test = chronological_split(ratings)
    feature_ids = features.movies["movieId"].to_numpy()
    fmt = {"float_format": lambda x: f"{x:.4f}"}

    # ------------------------- validation: tune ------------------------- #
    candidates = np.intersect1d(train["movieId"].unique(), feature_ids)
    val_set = build_ranking_eval_set(train, val, candidates, RELEVANCE_THRESHOLD, max_users, seed)
    print(f"\n=== VALIDATION (models fit on train) ===\n{val_set.describe()}")

    pop, als, content = _fit_components(train, features, representation, seed)
    hybrid = HybridRecommender.from_fitted(als, content)
    refs, _ = _reference_rows(
        [("popularity", pop), ("als_implicit", als), (f"content_{representation}", content)],
        hybrid, val_set, k,
    )
    sweep = sweep_weights(hybrid, val_set, alphas, normalizations, k)

    print("\nStandalone models:")
    print(refs.to_string(index=False, **fmt))
    print("\nHybrid weight sweep (collab_weight = alpha):")
    print(sweep.to_string(index=False, **fmt))

    best = sweep.sort_values([f"precision@{k}", f"ndcg@{k}"], ascending=False).iloc[0]
    best_alpha, best_norm = float(best["collab_weight"]), str(best["normalization"])
    als_val = float(refs.loc[refs["model"] == "als_implicit", f"precision@{k}"].iloc[0])
    print(
        f"\nBest on validation: alpha={best_alpha}, normalization={best_norm} "
        f"-> precision@{k} {best[f'precision@{k}']:.4f} (ImplicitALS: {als_val:.4f})"
    )

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(config.PROCESSED_DIR / "hybrid_validation_sweep.csv", index=False)
    results = {"validation_models": refs, "validation_sweep": sweep}
    if not run_test:
        return results

    # --------------------- test: one final comparison -------------------- #
    train_val = pd.concat([train, val], ignore_index=True)
    candidates = np.intersect1d(train_val["movieId"].unique(), feature_ids)
    test_set = build_ranking_eval_set(train_val, test, candidates, RELEVANCE_THRESHOLD, max_users, seed)
    print(f"\n=== TEST (models refit on train+val; settings chosen on validation) ===\n{test_set.describe()}")

    pop, als, content = _fit_components(train_val, features, representation, seed)
    hybrid = HybridRecommender.from_fitted(als, content, best_alpha, best_norm)
    final, per_user = _reference_rows(
        [
            ("popularity", pop),
            ("als_implicit", als),
            (f"content_{representation}", content),
            (f"hybrid(a={best_alpha},{best_norm})", hybrid),
        ],
        hybrid, test_set, k,
    )
    print(final.to_string(index=False, **fmt))
    final.to_csv(config.PROCESSED_DIR / "hybrid_test_results.csv", index=False)
    results["test"] = final

    hybrid_label = final["model"].iloc[-1]
    diff, lo, hi = paired_bootstrap(per_user[hybrid_label]["precision"], per_user["als_implicit"]["precision"])
    verdict = "better than" if lo > 0 else "worse than" if hi < 0 else "not distinguishable from"
    print(
        f"\nHybrid minus ImplicitALS, precision@{k}: {diff:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}) "
        f"-> hybrid is {verdict} ImplicitALS on this test set."
    )
    if target is not None:
        als_test = final.loc[final["model"] == "als_implicit", f"precision@{k}"].iloc[0]
        print(
            f"Reference target {target:.4f}: ImplicitALS scores {als_test:.4f} under this protocol, "
            "so compare the hybrid with that number, not with the old one (different split/users)."
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and evaluate the hybrid recommender.")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS),
                        help="Collaborative weights to try (content weight = 1 - alpha).")
    parser.add_argument("--normalizations", nargs="+", default=list(NORMALIZATIONS), choices=NORMALIZATIONS)
    parser.add_argument("--representation", default="tfidf", choices=("tfidf", "embeddings"))
    parser.add_argument("--max-users", type=int, default=None,
                        help="Evaluate a seeded sample of users (default: all eligible users).")
    parser.add_argument("--target", type=float, default=None,
                        help="A previously reported ImplicitALS precision@k, for reference.")
    parser.add_argument("--skip-test", action="store_true", help="Only tune on validation.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("src.models.collaborative").setLevel(logging.WARNING)  # quiet per-iteration logs

    run_experiment(
        k=args.k,
        alphas=args.alphas,
        normalizations=args.normalizations,
        max_users=args.max_users,
        representation=args.representation,
        target=args.target,
        run_test=not args.skip_test,
    )


if __name__ == "__main__":
    main()
