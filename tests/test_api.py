"""End-to-end tests of the HTTP API against a real (small) trained hybrid model."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.inference.artifact import load_service, save_bundle
from tests.conftest import COLD_MOVIE_IDS


# ----------------------------- system ----------------------------------- #
def test_health_ready_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready", "model_loaded": True}

    info = client.get("/model").json()
    assert info["model"] == "hybrid" and info["alpha"] == 0.5 and info["normalization"] == "minmax"
    assert info["n_movies"] == 100 and info["n_users"] == 120
    assert info["hybrid_params"]["collaborative"] == "als_implicit"


def test_timing_header_present(client):
    assert float(client.get("/health").headers["X-Process-Time-ms"]) >= 0


def test_server_starts_without_a_model_but_reports_not_ready(tmp_path):
    with TestClient(create_app(model_path=tmp_path / "missing.joblib")) as c:
        assert c.get("/health").status_code == 200
        ready = c.get("/ready")
        assert ready.status_code == 503 and ready.json() == {"status": "not_ready", "model_loaded": False}
        for url in ("/recommend/1", "/similar/1", "/movies/1", "/movies/search?q=a", "/model"):
            assert c.get(url).status_code == 503, url
        assert c.post("/recommend/from-movies", json={"movie_ids": [1]}).status_code == 503


# ----------------------- recommend for a user ---------------------------- #
def test_recommend_for_user(client, service, ratings):
    user = 5
    body = client.get(f"/recommend/{user}", params={"k": 8}).json()
    recs = body["recommendations"]
    assert body["user_id"] == user and body["k"] == 8 and body["exclude_seen"] is True
    assert len(recs) == 8

    seen = set(ratings.loc[ratings.userId == user, "movieId"])
    assert not {r["movie_id"] for r in recs} & seen  # never recommends what the user already rated

    # the API returns exactly what the model recommends
    assert [r["movie_id"] for r in recs] == service.hybrid.recommend(user, 8)

    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    for r in recs:  # response is self-explanatory: score = alpha*collab + (1-alpha)*content
        assert abs(r["score"] - (0.5 * r["collaborative_score"] + 0.5 * r["content_score"])) < 2e-4
        assert r["main_signal"] in ("collaborative", "content")
        assert r["title"] and r["genres"] and r["year"] is not None


def test_exclude_seen_false_can_return_rated_movies(client, ratings):
    user = 5
    seen = set(ratings.loc[ratings.userId == user, "movieId"])
    recs = client.get(f"/recommend/{user}", params={"k": 30, "exclude_seen": "false"}).json()["recommendations"]
    assert {r["movie_id"] for r in recs} & seen


def test_unknown_user_is_404_with_helpful_message(client):
    response = client.get("/recommend/999999")
    assert response.status_code == 404 and "from-movies" in response.json()["detail"]


@pytest.mark.parametrize("k", [0, 101, -3])
def test_k_is_validated(client, k):
    assert client.get("/recommend/5", params={"k": k}).status_code == 422
    assert client.get("/similar/1", params={"k": k}).status_code == 422


# ----------------------- recommend from movies --------------------------- #
def test_recommend_from_movies(client, popular):
    liked = popular[:3]
    body = client.post(
        "/recommend/from-movies",
        json={"movie_ids": liked, "k": 10},
        ).json()
    ids = [r["movie_id"] for r in body["recommendations"]]
    assert body["strategy"] == "hybrid" and body["unknown_movie_ids"] == []
    assert len(ids) == 10 and not set(ids) & set(liked)  # never hands back the movies they named
    for r in body["recommendations"]:
        assert r["collaborative_score"] is not None and r["content_score"] is not None


def test_from_movies_matches_the_model_for_several_request_shapes(client, service, popular):
    for liked in (popular[:3], popular[:1], popular[:5] + [424242]):
        ids = [r["movie_id"] for r in client.post(
            "/recommend/from-movies",
            json={"movie_ids": liked, "k": 10},
            ).json()["recommendations"]]
        assert ids == service.hybrid.recommend_from_items(liked, 10)


def test_from_movies_reports_unknown_ids_and_ignores_duplicates(client, popular):
    a, b = popular[:2]
    body = client.post(
        "/recommend/from-movies",
        json={"movie_ids": [a, a, 424242, b], "k": 5},
        ).json()
    assert body["strategy"] == "hybrid" and body["unknown_movie_ids"] == [424242]
    assert len(body["recommendations"]) == 5


def test_from_movies_with_no_known_movies_falls_back_to_popularity(client):
    body = client.post(
        "/recommend/from-movies",
        json={"movie_ids": [424242, 424243], "k": 5},
        ).json()
    assert body["strategy"] == "popularity_fallback"
    assert sorted(body["unknown_movie_ids"]) == [424242, 424243]
    assert len(body["recommendations"]) == 5
    assert all(r["score"] is None for r in body["recommendations"])
    counts = [r["rating_count"] for r in body["recommendations"]]
    assert counts == sorted(counts, reverse=True)  # most-rated first


@pytest.mark.parametrize(
    "payload",
    [{"movie_ids": []}, {"movie_ids": [1], "k": 0}, {"movie_ids": list(range(101))}, {"movie_ids": ["x"]}, {}],
)
def test_from_movies_validates_input(client, payload):
    assert client.post(
        "/recommend/from-movies",
        json=payload).status_code == 422


def test_from_movies_prefers_the_taste_of_the_liked_movies(client, service):
    """Liking movies of one genre should pull recommendations towards that genre."""
    comedies = [m for m, r in service._records.items() if r["genres"] == ["Comedy"] and r["rating_count"] > 0][:4]
    recs = client.post(
        "/recommend/from-movies",
        json={"movie_ids": comedies, "k": 10}
    ).json()["recommendations"]
    share = np.mean([r["genres"] == ["Comedy"] for r in recs])
    assert share > 0.5, f"only {share:.0%} of recommendations were comedies"


# ------------------------------ similar ---------------------------------- #
def test_similar_movies(client):
    body = client.get("/similar/10", params={"k": 6}).json()
    assert body["movie"]["movie_id"] == 10 and len(body["similar"]) == 6
    assert 10 not in [s["movie_id"] for s in body["similar"]]
    sims = [s["similarity"] for s in body["similar"]]
    assert sims == sorted(sims, reverse=True) and all(0 <= s <= 1 for s in sims)
    # content similarity should find movies from the same genre cluster
    genre = body["movie"]["genres"]
    assert np.mean([s["genres"] == genre for s in body["similar"]]) > 0.5


@pytest.mark.parametrize("movie_id", COLD_MOVIE_IDS)
def test_similar_works_for_never_rated_movies(client, movie_id):
    body = client.get(f"/similar/{movie_id}").json()
    assert body["movie"]["rating_count"] == 0 and len(body["similar"]) == 10


def test_similar_unknown_movie_is_404(client):
    assert client.get("/similar/424242").status_code == 404


# ------------------------------ catalogue -------------------------------- #
def test_search_is_case_insensitive_and_ranks_prefix_matches_first(client):
    results = client.get("/movies/search", params={"q": "aLiEn", "limit": 5}).json()["results"]
    assert 0 < len(results) <= 5 and all("alien" in r["title"].lower() for r in results)
    # a mid-title query returns non-prefix matches, but prefix matches never come after them
    story = client.get("/movies/search", params={"q": "story 1", "limit": 50}).json()["results"]
    flags = [r["title"].lower().startswith("story 1") for r in story]
    assert flags == sorted(flags, reverse=True)


def test_search_edge_cases(client):
    assert client.get("/movies/search", params={"q": "zzzz-no-such-title"}).json()["results"] == []
    assert client.get("/movies/search").status_code == 422
    assert client.get("/movies/search", params={"q": "a", "limit": 0}).status_code == 422


def test_get_movie(client, popular):
    movie = client.get(f"/movies/{popular[0]}").json()
    assert movie["movie_id"] == popular[0] and movie["title"] and movie["rating_count"] > 0
    assert client.get("/movies/424242").status_code == 404
    assert client.get("/movies/search", params={"q": "story"}).status_code == 200  # not parsed as an id


# --------------------------- artifact round trip -------------------------- #
def test_saved_artifact_serves_identical_recommendations(bundle, service, tmp_path):
    path = save_bundle(bundle, tmp_path / "model.joblib")
    reloaded = load_service(path)
    for user in (1, 17, 60):
        assert reloaded.hybrid.recommend(user, 10) == service.hybrid.recommend(user, 10)
    with TestClient(create_app(model_path=path)) as c:  # and the app can load it from disk itself
        assert c.get("/ready").status_code == 200
        assert c.get("/recommend/17").status_code == 200
