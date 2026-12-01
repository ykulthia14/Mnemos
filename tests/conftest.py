"""Shared fixtures: a small synthetic catalogue and a trained hybrid service.

The data has movies in four "text" clusters and users who prefer particular
clusters, so the models learn something real. Five movies are removed from the
ratings (but kept in the catalogue) to act as brand-new, never-rated movies.
"""

from __future__ import annotations

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.data.features import (
    FeatureSet,
    build_basic_features,
    build_content_text,
    build_genre_features,
    build_tfidf,
)
from src.inference.artifact import build_bundle, service_from_bundle

N_USERS, N_MOVIES, N_CLUSTERS = 120, 100, 4
COLD_MOVIE_IDS = [96, 97, 98, 99, 100]  # in the catalogue, never rated
GENRES = ["Action", "Drama", "Comedy", "Sci-Fi"]

def make_catalogue(seed: int = 7):
    rng = np.random.default_rng(seed)
    movie_ids = np.arange(1, N_MOVIES + 1)
    cluster = rng.integers(0, N_CLUSTERS, N_MOVIES)
    titles = [f"{['Alien', 'Heist', 'Romance', 'War'][c]} Story {i}" for i, c in zip(movie_ids, cluster, strict=True)]

    movies = pd.DataFrame(
        {
            "movieId": movie_ids,
            "title_clean": titles,
            "year": pd.array([1990 + i % 30 for i in range(N_MOVIES)], dtype="Int16"),
            "genres": [[GENRES[c]] for c in cluster],
            "overview": [" ".join(rng.choice([f"plot{c}_{j}" for j in range(8)], 8)) for c in cluster],
            "tagline": [None] * N_MOVIES,
            "directors": [[f"Director {c}_{rng.integers(0, 3)}"] for c in cluster],
            "cast": [[f"Actor {rng.integers(0, 25)}"] for _ in cluster],
            "runtime": 100.0,
            "vote_average": 7.0,
            "vote_count": 5.0,
        }
    )

    user_cluster = rng.integers(0, N_CLUSTERS, N_USERS)
    popularity = rng.dirichlet(np.ones(N_MOVIES) * 0.8)
    rated = ~np.isin(movie_ids, COLD_MOVIE_IDS)
    rows = []
    for u in range(N_USERS):
        p = popularity * np.where(cluster == user_cluster[u], 4.0, 1.0) * rated
        p /= p.sum()
        picks = rng.choice(N_MOVIES, size=30, replace=False, p=p)
        stars = np.where(cluster[picks] == user_cluster[u], 4.5, 2.5) + rng.normal(0, 0.4, len(picks))
        rows.append(
            pd.DataFrame(
                {"userId": u + 1, "movieId": movie_ids[picks], "rating": np.clip(np.round(stars * 2) / 2, 0.5, 5.0)}
            )
        )
    ratings = pd.concat(rows, ignore_index=True).astype(
        {"userId": "int32", "movieId": "int32", "rating": "float32"}
    )

    text = build_content_text(movies.assign(title_clean=movies["title_clean"]))
    _, tfidf = build_tfidf(text)
    features = FeatureSet(
        movies=pd.concat([build_basic_features(movies), build_genre_features(movies)], axis=1),
        tfidf=tfidf,
        embeddings=None,
    )
    return ratings, movies, features


@pytest.fixture(scope="session")
def bundle():
    ratings, movies, features = make_catalogue()
    return build_bundle(ratings, movies, features, alpha=0.5, normalization="minmax", seed=1)


@pytest.fixture(scope="session")
def service(bundle):
    return service_from_bundle(bundle)


@pytest.fixture(scope="session")
def ratings():
    return make_catalogue()[0]


@pytest.fixture(scope="session")
def popular(ratings):
    """Movie ids with the most ratings, most-rated first (so tests never pick an unrated movie)."""
    return [int(m) for m in ratings["movieId"].value_counts().index[:10]]


@pytest.fixture()
def client(service):
    with TestClient(create_app(service=service)) as test_client:
        yield test_client

