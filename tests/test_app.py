"""Tests of the Streamlit app, run headlessly against the real API code (no server needed).

``requests`` is patched to route to an in-process copy of the FastAPI app, so these
tests click real widgets in the real script and exercise the real model end to end.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import requests
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import create_app

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
BASE = "http://localhost:8000"


@pytest.fixture()
def run_app(service, monkeypatch):
    """Returns a function that starts the app with `requests` wired to the in-process API."""
    with TestClient(create_app(service=service), base_url=BASE) as api:

        def fake_request(method, url, **kwargs):
            if not url.startswith(BASE):
                raise requests.ConnectionError(f"nothing is listening at {url}")
            kwargs.pop("timeout", None)
            return api.request(method, url[len(BASE):], **kwargs)

        monkeypatch.setattr(requests, "request", fake_request)
        monkeypatch.setattr(requests, "get", lambda url, **kw: fake_request("GET", url, **kw))
        st.cache_data.clear()
        yield lambda: AppTest.from_file(APP_PATH, default_timeout=30).run()
        st.cache_data.clear()


def keys(at, prefix):
    return [b.key for b in at.button if b.key and b.key.startswith(prefix)]


def add_favorites(at, n=3, query="alien"):
    at.text_input(key="search_q").input(query).run()
    for key in keys(at, "search_q_pick_")[:n]:
        at.button(key=key).click().run()
    return at


def test_page_loads_and_shows_model_info(run_app):
    at = run_app()
    assert not at.exception
    assert any("Connected to the API" in s.value for s in at.sidebar.success)
    assert "50% similar users + 50% similar content" in " ".join(c.value for c in at.sidebar.caption)
    assert at.button(key="get_recs").disabled  # nothing to recommend from yet


def test_search_add_and_remove_favorites(run_app):
    at = run_app()
    at.text_input(key="search_q").input("alien").run()
    assert len(keys(at, "search_q_pick_")) == 8
    at.text_input(key="search_q").input("zzzz-nothing").run()
    assert any("No movies match" in i.value for i in at.info)

    add_favorites(at, 3)
    favorites = at.session_state["favorites"]
    assert len(favorites) == 3 and not at.button(key="get_recs").disabled
    assert sum(b.disabled for b in at.button if b.key and b.key.startswith("search_q_pick_")) == 3

    at.button(key=f"rm_{next(iter(favorites))}").click().run()
    assert len(at.session_state["favorites"]) == 2


def test_recommendations_from_favorites(run_app):
    at = add_favorites(run_app(), 3)
    liked = set(at.session_state["favorites"])
    at.button(key="get_recs").click().run()
    assert not at.exception and not at.error

    response = at.session_state["recs"]
    ids = [r["movie_id"] for r in response["recommendations"]]
    assert response["strategy"] == "hybrid" and len(ids) == 10 and not set(ids) & liked
    assert any("Based on:" in c.value for c in at.caption)

    at.slider(key="k").set_value(5).run()
    at.button(key="get_recs").click().run()
    assert len(at.session_state["recs"]["recommendations"]) == 5


def test_never_rated_movies_are_flagged_and_show_no_placeholder_score(run_app):
    at = add_favorites(run_app(), 3)
    at.slider(key="k").set_value(20).run()
    at.button(key="get_recs").click().run()
    text = " ".join(m.value for m in at.caption)
    new = [r for r in at.session_state["recs"]["recommendations"] if r["rating_count"] == 0]
    assert new, "expected the never-rated movies to appear in a top-20"
    assert text.count("nobody has rated this yet") == len(new)
    assert text.count("Similar users: no data yet") == len(new)  # not the API's neutral placeholder


def test_refine_with_more_like_this_and_chain(run_app):
    at = add_favorites(run_app(), 2)
    at.button(key="get_recs").click().run()

    before = len(at.session_state["favorites"])
    at.button(key=keys(at, "rec_fav_")[0]).click().run()
    assert len(at.session_state["favorites"]) == before + 1  # a recommendation can become a favorite

    at.button(key=keys(at, "rec_sim_")[0]).click().run()
    assert at.radio(key="mode").value == "More like this"
    assert any(s.value.startswith("Because you picked:") for s in at.subheader)
    assert len(keys(at, "sim_fav_")) == 10

    at.button(key=keys(at, "sim_sim_")[0]).click().run()  # explore onwards from a similar movie
    assert not at.exception
    at.button(key="clear_similar").click().run()
    assert at.session_state["similar_for"] is None


def test_existing_user_flow(run_app):
    at = run_app()
    at.radio(key="mode").set_value("I have a user ID").run()
    assert any("120 users" in c.value for c in at.caption)

    at.number_input(key="user_id").set_value(5).run()
    at.button(key="go_user").click().run()
    result = at.session_state["user_recs"]
    assert result["user_id"] == 5 and len(result["recommendations"]) == 10
    assert any("Top 10 for user 5" in s.value for s in at.subheader)


def test_unknown_user_gets_plain_language_and_a_way_forward(run_app):
    at = run_app()
    at.radio(key="mode").set_value("I have a user ID").run()
    at.number_input(key="user_id").set_value(999999).run()
    at.button(key="go_user").click().run()

    warning = " ".join(w.value for w in at.warning)
    assert "999999 isn't in the model's data" in warning
    assert "POST" not in warning and "/recommend" not in warning  # no API jargon for end users

    at.button(key="to_favorites").click().run()  # one click to the path that works for them
    assert at.radio(key="mode").value == "Pick favorites"


def test_unreachable_api_shows_instructions_not_a_crash(run_app):
    at = run_app()
    at.sidebar.text_input(key="api_url").set_value("http://localhost:9999").run()
    assert not at.exception
    assert any("isn't ready" in e.value for e in at.error)
    assert any("uvicorn api.main:app" in m.value for m in at.markdown)
