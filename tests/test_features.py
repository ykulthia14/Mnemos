"""Unit tests for feature engineering (src/data/features.py).

Content-based and hybrid recommendations are only as good as these features, and mistakes
here are silent: a wrong token or a misaligned row still produces plausible-looking
recommendations. These tests check each builder on small, hand-checkable inputs, then the
file round trip that every downstream model depends on (row i of every file = the same movie).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src import config
from src.data import features
from src.data.features import (
    FeatureSet,
    _as_list,
    _slug,
    build_basic_features,
    build_content_text,
    build_embeddings,
    build_genre_features,
    build_tfidf,
    compute_movie_stats,
    load_features,
)
from tests.conftest import make_catalogue


def movies_frame(**columns) -> pd.DataFrame:
    """A movies table with only the columns a test cares about."""
    return pd.DataFrame(columns)


# =========================================================================== #
# Helpers
# =========================================================================== #
@pytest.mark.parametrize(
    "value, expected",
    [
        (["a", "b"], ["a", "b"]),
        (("a", "b"), ["a", "b"]),
        (np.array(["a", "b"]), ["a", "b"]),  # parquet hands list columns back as numpy arrays
        (None, []),
        (float("nan"), []),
        (pd.NA, []),
        ("Drama", ["Drama"]),
        ([], []),
    ],
)
def test_as_list_normalises_every_kind_of_cell(value, expected):
    assert _as_list(value) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Christopher Nolan", "christopher_nolan"),
        ("Sci-Fi", "sci_fi"),
        ("Children's", "children_s"),
        ("  Al  Pacino ", "al_pacino"),
        ("R.E.M.", "r_e_m"),
    ],
)
def test_slug_turns_names_into_single_tokens(name, expected):
    assert _slug(name) == expected


def test_slug_keeps_letters_from_any_script():
    """A name in Japanese, Korean or accented Latin must not collapse to an empty token."""
    for name in ("宮崎駿", "봉준호", "Amélie Poulain", "Pedro Almodóvar"):
        assert _slug(name), f"{name!r} became an empty token"
    assert _slug("宮崎駿") != _slug("봉준호")  # and different names stay different


# =========================================================================== #
# Genre features
# =========================================================================== #
def test_genre_features_are_a_correct_multi_hot_encoding():
    movies = movies_frame(genres=[["Action", "Sci-Fi"], ["Drama"], [], ["Action"]])
    out = build_genre_features(movies)
    assert list(out.columns) == ["genre_action", "genre_drama", "genre_sci_fi"]  # sorted, slugged
    assert out.to_dict("list") == {
        "genre_action": [1, 0, 0, 1],
        "genre_drama": [0, 1, 0, 0],
        "genre_sci_fi": [1, 0, 0, 0],
    }
    assert (out.dtypes == "int8").all()


def test_genre_features_handle_numpy_arrays_and_keep_the_index():
    movies = movies_frame(genres=[np.array(["Comedy"]), np.array(["Comedy", "Drama"])])
    movies.index = [10, 20]
    out = build_genre_features(movies)
    assert list(out.index) == [10, 20]
    assert out.loc[20].to_dict() == {"genre_comedy": 1, "genre_drama": 1}


def test_a_movie_with_no_genres_gets_all_zeros():
    out = build_genre_features(movies_frame(genres=[["Action"], []]))
    assert out.loc[1].sum() == 0


# =========================================================================== #
# Basic features
# =========================================================================== #
def test_basic_features_compute_decade_and_types():
    movies = movies_frame(
        movieId=[1, 2, 3],
        year=pd.array([1995, 2000, None], dtype="Int16"),
        runtime=[100.0, None, 90.0],
        vote_average=[7.5, 8.0, None],
        vote_count=[10.0, 20.0, 30.0],
    )
    out = build_basic_features(movies)
    assert out["decade"].tolist()[:2] == [1990, 2000] and pd.isna(out["decade"].iloc[2])
    assert str(out["movieId"].dtype) == "int32" and str(out["year"].dtype) == "Int16"
    assert pd.isna(out["runtime"].iloc[1]) and out["tmdb_vote_average"].iloc[0] == 7.5


def test_basic_features_do_not_invent_values_for_missing_data():
    out = build_basic_features(movies_frame(movieId=[1], year=pd.array([None], dtype="Int16")))
    assert pd.isna(out.loc[0, ["year", "decade", "runtime", "tmdb_vote_average", "tmdb_vote_count"]]).all()


def test_basic_features_work_without_any_tmdb_columns():
    out = build_basic_features(movies_frame(movieId=[1, 2], year=pd.array([1999, 2001], dtype="Int16")))
    assert out["runtime"].isna().all() and out["tmdb_vote_count"].isna().all()


def test_basic_features_coerce_object_columns_holding_pd_na():
    """clean.py replaces 0 with pd.NA, which can leave an object column behind."""
    movies = movies_frame(
        movieId=[1, 2],
        year=pd.array([2000, 2001], dtype="Int16"),
        runtime=pd.Series([pd.NA, 95.0], dtype="object"),
    )
    runtime = build_basic_features(movies)["runtime"]
    assert str(runtime.dtype) == "float64" and pd.isna(runtime.iloc[0]) and runtime.iloc[1] == 95.0


# =========================================================================== #
# Content text
# =========================================================================== #
def full_movie(**overrides):
    row = {
        "title_clean": ["Inception"],
        "tagline": ["Your mind is the scene of the crime."],
        "overview": ["A thief steals secrets through dreams."],
        "genres": [["Sci-Fi", "Thriller"]],
        "directors": [["Christopher Nolan"]],
        "cast": [["Leonardo DiCaprio", "Elliot Page"]],
    }
    row.update({k: [v] for k, v in overrides.items()})
    return movies_frame(**row)


def test_content_text_combines_every_descriptive_field():
    text = build_content_text(full_movie()).iloc[0]
    for expected in (
        "Inception",
        "scene of the crime",
        "thief steals secrets",
        "genre_sci_fi",
        "genre_thriller",
        "dir_christopher_nolan",
        "cast_leonardo_dicaprio",
        "cast_elliot_page",
    ):
        assert expected in text


def test_names_stay_whole_so_a_director_is_not_confused_with_a_plot_word():
    tokens = build_content_text(full_movie()).iloc[0].split()
    assert "dir_christopher_nolan" in tokens
    assert "christopher" not in tokens and "nolan" not in tokens


def test_only_the_top_five_billed_actors_are_used():
    cast = [f"Actor{i}" for i in range(8)]
    text = build_content_text(full_movie(cast=cast)).iloc[0]
    assert "cast_actor4" in text and "cast_actor5" not in text


def test_content_text_survives_missing_fields_and_missing_columns():
    sparse_movie = movies_frame(title_clean=["Only Title"], tagline=[None], overview=[np.nan])
    assert build_content_text(sparse_movie).iloc[0] == "Only Title"  # no columns for genres/cast at all
    assert build_content_text(full_movie(tagline=None, overview=None, cast=None)).iloc[0].count("cast_") == 0


def test_blank_names_do_not_create_bare_prefix_tokens():
    """A name made only of punctuation has no usable token; it must not become 'dir_' for everyone."""
    tokens = build_content_text(full_movie(directors=["???"], cast=["-"])).iloc[0].split()
    assert "dir_" not in tokens and "cast_" not in tokens


def test_people_with_names_in_other_scripts_get_their_own_distinct_tokens():
    movies = movies_frame(
        title_clean=["Spirited Away", "Parasite"],
        directors=[["宮崎駿"], ["봉준호"]],
        cast=[["柊瑠美"], ["송강호"]],
    )
    first, second = (set(t.split()) for t in build_content_text(movies))
    assert f"dir_{_slug('宮崎駿')}" in first and f"dir_{_slug('봉준호')}" in second
    assert not {t for t in first & second if t.startswith(("dir_", "cast_"))}  # nothing shared by accident


# =========================================================================== #
# TF-IDF
# =========================================================================== #
def test_tfidf_rows_are_unit_length_so_dot_product_is_cosine_similarity():
    texts = pd.Series(["space alien war", "space alien heist", "romance paris love", "romance love story"])
    _, matrix = build_tfidf(texts, ngram_range=(1, 1))
    norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
    assert norms == pytest.approx(np.ones(4))
    assert isinstance(matrix, sparse.csr_matrix) and matrix.shape[0] == 4


def test_tfidf_similarity_is_higher_within_a_topic_than_across_topics():
    texts = pd.Series(
        ["space alien war ship", "space alien ship crew", "romance paris love wedding", "romance love wedding dress"]
    )
    _, matrix = build_tfidf(texts, ngram_range=(1, 1))
    sim = (matrix @ matrix.T).toarray()
    assert sim[0, 1] > sim[0, 2] and sim[2, 3] > sim[2, 0]


def test_tfidf_ignores_terms_that_appear_in_only_one_movie():
    vectorizer, _ = build_tfidf(pd.Series(["shared common word", "shared common thing"]), ngram_range=(1, 1))
    vocabulary = set(vectorizer.vocabulary_)
    assert {"shared", "common"} <= vocabulary and not {"word", "thing"} & vocabulary  # min_df=2


def test_tfidf_drops_english_stop_words_and_respects_max_features():
    texts = pd.Series(["the alien and the ship", "the alien and the crew", "the ship and the crew"])
    vectorizer, _ = build_tfidf(texts, max_features=2, ngram_range=(1, 1))
    assert "the" not in vectorizer.vocabulary_ and len(vectorizer.vocabulary_) == 2


def test_shared_director_makes_two_movies_more_similar_even_in_other_scripts():
    movies = movies_frame(
        title_clean=["Film A", "Film B", "Film C"],
        directors=[["宮崎駿"], ["宮崎駿"], ["봉준호"]],
    )
    _, matrix = build_tfidf(build_content_text(movies), ngram_range=(1, 1))
    sim = (matrix @ matrix.T).toarray()
    assert sim[0, 1] > sim[0, 2]


def test_embeddings_give_a_clear_install_hint_when_the_library_is_missing():
    if importlib.util.find_spec("sentence_transformers") is not None:
        pytest.skip("sentence-transformers is installed")
    with pytest.raises(ImportError, match="pip install sentence-transformers"):
        build_embeddings(pd.Series(["a movie"]))


# =========================================================================== #
# Rating-derived features
# =========================================================================== #
def stats_ratings():
    """Movie 1: a single 5-star rating. Movie 2: 500 ratings averaging 4.6. Movie 3: pulls the global mean down."""
    return pd.concat(
        [
            pd.DataFrame({"movieId": 1, "rating": [5.0]}),
            pd.DataFrame({"movieId": 2, "rating": [5.0] * 300 + [4.0] * 200}),
            pd.DataFrame({"movieId": 3, "rating": [2.0] * 800}),
        ],
        ignore_index=True,
    )


def test_movie_stats_counts_and_raw_means():
    stats = compute_movie_stats(stats_ratings()).set_index("movieId")
    assert stats["n_ratings"].to_dict() == {1: 1, 2: 500, 3: 800}
    assert stats["mean_rating"].to_dict() == pytest.approx({1: 5.0, 2: 4.6, 3: 2.0})


def test_bayesian_rating_matches_the_formula():
    ratings = stats_ratings()
    global_mean = ratings["rating"].mean()
    stats = compute_movie_stats(ratings, prior_weight=10).set_index("movieId")
    for movie, (n, mean) in {1: (1, 5.0), 2: (500, 4.6), 3: (800, 2.0)}.items():
        assert stats.loc[movie, "bayes_rating"] == pytest.approx((n * mean + 10 * global_mean) / (n + 10))


def test_smoothing_stops_one_lucky_rating_from_beating_a_well_established_movie():
    stats = compute_movie_stats(stats_ratings(), prior_weight=10).set_index("movieId")
    assert stats.loc[1, "mean_rating"] > stats.loc[2, "mean_rating"]  # raw means are fooled...
    assert stats.loc[2, "bayes_rating"] > stats.loc[1, "bayes_rating"]  # ...smoothed ones are not


def test_prior_weight_zero_gives_raw_means_and_a_huge_prior_gives_the_global_mean():
    ratings = stats_ratings()
    raw = compute_movie_stats(ratings, prior_weight=0)
    assert raw["bayes_rating"].to_numpy() == pytest.approx(raw["mean_rating"].to_numpy())
    heavy = compute_movie_stats(ratings, prior_weight=10**9)
    assert heavy["bayes_rating"].to_numpy() == pytest.approx(ratings["rating"].mean(), abs=1e-3)


# =========================================================================== #
# End to end: run() writes files, load_features() reads them back aligned
# =========================================================================== #
@pytest.fixture()
def feature_dir(tmp_path, monkeypatch):
    """Point every features path at a temp folder and write a movies table into it."""
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    for attribute, filename in {
        "FEATURES_PATH": "movie_features.parquet",
        "TFIDF_MATRIX_PATH": "tfidf_matrix.npz",
        "TFIDF_VECTORIZER_PATH": "tfidf_vectorizer.joblib",
        "EMBEDDINGS_PATH": "embeddings.npy",
    }.items():
        monkeypatch.setattr(features, attribute, tmp_path / filename)
    _, movies, _ = make_catalogue()
    movies.to_parquet(tmp_path / "movies.parquet", index=False)
    return tmp_path, movies


def test_run_writes_aligned_files_that_load_back(feature_dir):
    tmp_path, movies = feature_dir
    features.run()
    for name in ("movie_features.parquet", "tfidf_matrix.npz", "tfidf_vectorizer.joblib"):
        assert (tmp_path / name).exists(), name

    loaded = load_features()
    assert isinstance(loaded, FeatureSet) and loaded.embeddings is None
    # Row i of the table and row i of the TF-IDF matrix describe the same movie, in input order.
    assert len(loaded.movies) == loaded.tfidf.shape[0] == len(movies)
    assert loaded.movies["movieId"].tolist() == movies["movieId"].tolist()
    assert loaded.movie_id_to_row == {int(m): i for i, m in enumerate(movies["movieId"])}


def test_loaded_features_have_expected_columns_and_unit_rows(feature_dir):
    features.run()
    loaded = load_features()
    assert {"movieId", "year", "decade", "content_text"} <= set(loaded.movies.columns)
    assert set(loaded.genre_columns) == {"genre_action", "genre_comedy", "genre_drama", "genre_sci_fi"}
    norms = np.sqrt(loaded.tfidf.multiply(loaded.tfidf).sum(axis=1)).A1
    assert norms == pytest.approx(np.ones(len(norms)))


def test_saved_vectorizer_matches_the_saved_matrix(feature_dir):
    import joblib

    tmp_path, _ = feature_dir
    features.run()
    loaded = load_features()
    vectorizer = joblib.load(tmp_path / "tfidf_vectorizer.joblib")
    assert len(vectorizer.vocabulary_) == loaded.tfidf.shape[1]
    rebuilt = vectorizer.transform(loaded.movies["content_text"].iloc[:5])  # same text -> same vectors
    assert abs(rebuilt - loaded.tfidf[:5]).max() < 1e-9


def test_run_fails_clearly_when_clean_has_not_been_run(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="clean"):
        features.run()


def test_load_features_fails_clearly_before_features_are_built(tmp_path, monkeypatch):
    monkeypatch.setattr(features, "FEATURES_PATH", tmp_path / "missing.parquet")
    with pytest.raises(FileNotFoundError, match="features"):
        load_features()
