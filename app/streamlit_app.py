"""Streamlit front end for the hybrid movie recommender.

Start the API first, then from the project root:

    streamlit run app/streamlit_app.py

The API address defaults to http://localhost:8000; set API_URL (or edit it in the
sidebar) to point elsewhere, e.g. API_URL=http://api:8000 inside docker-compose.

Three ways to use it:
    Pick favorites     search for movies you like, get recommendations (no account needed)
    I have a user ID   personalised picks for someone the model was trained on
    More like this     movies similar in plot, genre, director and cast to one you choose

Every recommendation shows where it came from: users with similar taste
("collaborative") or similarity in what the movie is about ("content").
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_client import ApiError, RecommenderClient  # noqa: E402

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
MODE_FAVORITES, MODE_USER, MODE_SIMILAR = "Pick favorites", "I have a user ID", "More like this"
MODES = (MODE_FAVORITES, MODE_USER, MODE_SIMILAR)

st.set_page_config(page_title="Mnemos | Movie Recommendations", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------------- #
# State and callbacks (callbacks run before the next rerun, so the UI never lags a click)
# --------------------------------------------------------------------------- #
def init_state() -> None:
    st.session_state.setdefault("favorites", {})  # movie_id -> movie
    st.session_state.setdefault("recs", None)  # last "from favorites" response
    st.session_state.setdefault("user_recs", None)  # last "for user" response
    st.session_state.setdefault("similar_for", None)  # movie currently explored
    st.session_state.setdefault("mode", MODE_FAVORITES)


def add_favorite(movie: dict) -> None:
    st.session_state.favorites[movie["movie_id"]] = movie


def remove_favorite(movie_id: int) -> None:
    st.session_state.favorites.pop(movie_id, None)


def clear_favorites() -> None:
    st.session_state.favorites.clear()
    st.session_state.recs = None


def show_similar(movie: dict) -> None:
    st.session_state.similar_for = movie
    st.session_state.mode = MODE_SIMILAR


def clear_similar() -> None:
    st.session_state.similar_for = None


def go_to_mode(mode: str) -> None:
    st.session_state.mode = mode


# --------------------------------------------------------------------------- #
# Cached API calls (an error is raised, not cached, so a retry hits the API again)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=5, show_spinner=False)
def cached_ready(base_url: str) -> bool:
    return RecommenderClient(base_url).ready()


@st.cache_data(ttl=60, show_spinner=False)
def cached_model_info(base_url: str) -> dict:
    return RecommenderClient(base_url).model_info()


@st.cache_data(ttl=60, show_spinner=False)
def cached_search(base_url: str, query: str, limit: int) -> list[dict]:
    return RecommenderClient(base_url).search(query, limit)


@st.cache_data(ttl=300, show_spinner=False)
def cached_similar(base_url: str, movie_id: int, k: int) -> dict:
    return RecommenderClient(base_url).similar(movie_id, k)


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def title_line(movie: dict) -> str:
    year = f" ({movie['year']})" if movie.get("year") else ""
    return f"{movie['title']}{year}"


def score_bar(label: str, value: float | None, as_bar: bool) -> None:
    if value is None:
        return
    if as_bar:
        st.progress(min(max(value, 0.0), 1.0), text=f"{label}: {value:.2f}")
    else:
        st.caption(f"{label}: {value:+.2f}")


SIGNAL_TEXT = {
    "collaborative": "Mostly because people with similar taste liked it.",
    "content": "Mostly because it's similar in plot, genre, cast or director.",
}


def movie_card(movie: dict, prefix: str, normalization: str = "minmax") -> None:
    """One movie with its scores and the two follow-up actions."""
    movie_id = movie["movie_id"]
    as_bar = normalization == "minmax"
    is_new = movie.get("rating_count", 1) == 0  # no ratings -> no "similar users" evidence
    with st.container(border=True):
        left, right = st.columns([3, 2], gap="large")
        with left:
            badge = "  🆕" if is_new else ""
            st.markdown(f"**{title_line(movie)}**{badge}")
            if is_new:
                st.caption("New - nobody has rated this yet, so it's judged on its content only.")
            if movie.get("genres"):
                st.caption(" · ".join(movie["genres"]))
            if movie.get("overview"):
                st.write(movie["overview"])
            fav_col, sim_col = st.columns(2)
            fav_col.button(
                "➕ Favorite" if movie_id not in st.session_state.favorites else "✓ In favorites",
                key=f"{prefix}_fav_{movie_id}",
                disabled=movie_id in st.session_state.favorites,
                on_click=add_favorite,
                args=(movie,),
            )
            sim_col.button(
                "🔎 More like this", key=f"{prefix}_sim_{movie_id}", on_click=show_similar, args=(movie,)
            )
        with right:
            if movie.get("similarity") is not None:
                score_bar("Content similarity", movie["similarity"], True)
            if movie.get("score") is not None:
                score_bar("Overall match", movie["score"], as_bar)
                if is_new:  # the API's value is just a neutral placeholder; don't present it as a score
                    st.caption("Similar users: no data yet")
                else:
                    score_bar("Similar users", movie.get("collaborative_score"), as_bar)
                score_bar("Similar content", movie.get("content_score"), as_bar)
                if movie.get("main_signal"):
                    st.caption(SIGNAL_TEXT[movie["main_signal"]])


def render_cards(movies: list[dict], prefix: str, normalization: str) -> None:
    for movie in movies:
        movie_card(movie, prefix, normalization)


def search_box(base_url: str, key: str, label: str, button_label: str, on_pick, disabled_ids=()) -> None:
    """A title search with one action button per result."""
    query = st.text_input(label, key=key, placeholder="e.g. alien").strip()
    if not query:
        return
    try:
        results = cached_search(base_url, query, 8)
    except ApiError as exc:
        st.error(str(exc))
        return
    if not results:
        st.info("No movies match that title.")
    for movie in results:
        text_col, button_col = st.columns([5, 2])
        text_col.markdown(f"{title_line(movie)}  \n:gray[{' · '.join(movie['genres'])}]")
        button_col.button(
            button_label,
            key=f"{key}_pick_{movie['movie_id']}",
            disabled=movie["movie_id"] in disabled_ids,
            on_click=on_pick,
            args=(movie,),
        )


# --------------------------------------------------------------------------- #
# The three modes
# --------------------------------------------------------------------------- #
def render_favorites_mode(client: RecommenderClient, k: int, normalization: str) -> None:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("1 · Find movies you like")
        search_box(client.base_url, "search_q", "Search by title", "➕ Add", add_favorite,
                   disabled_ids=st.session_state.favorites)
    with right:
        st.subheader("2 · Your favorites")
        favorites = st.session_state.favorites
        if not favorites:
            st.caption("Nothing yet. Search for a few movies and add them.")
        for movie_id, movie in list(favorites.items()):
            row = st.columns([6, 1])
            row[0].write(title_line(movie))
            row[1].button("✕", key=f"rm_{movie_id}", on_click=remove_favorite, args=(movie_id,),
                          help="Remove from favorites")
        go = st.button("Get recommendations", type="primary", key="get_recs",
                       disabled=not favorites, width="stretch")
        st.button("Clear favorites", key="clear_favs", disabled=not favorites, on_click=clear_favorites)

    if go:
        with st.spinner("Finding movies you might like..."):
            try:
                response = client.recommend_from_movies(list(favorites), k)
                response["based_on"] = [title_line(m) for m in favorites.values()]
                st.session_state.recs = response
            except ApiError as exc:
                st.session_state.recs = None
                st.error(str(exc))

    response = st.session_state.recs
    if response:
        st.divider()
        st.subheader("Recommended for you")
        st.caption("Based on: " + ", ".join(response["based_on"]))
        if response["strategy"] == "popularity_fallback":
            st.warning("None of those movies are known to the model, so these are simply the most popular movies.")
        elif response["unknown_movie_ids"]:
            st.info(f"Ignored {len(response['unknown_movie_ids'])} movie(s) the model doesn't know.")
        render_cards(response["recommendations"], "rec", normalization)


def render_user_mode(client: RecommenderClient, k: int, normalization: str, n_users: int) -> None:
    st.subheader("Recommendations for an existing user")
    st.caption(f"The model was trained on {n_users:,} users. IDs are the MovieLens user IDs.")
    id_col, hide_col = st.columns([1, 2])
    user_id = id_col.number_input("User ID", min_value=0, value=1, step=1, key="user_id")
    exclude_seen = hide_col.checkbox("Hide movies this user already rated", value=True, key="exclude_seen")

    if st.button("Recommend", type="primary", key="go_user"):
        with st.spinner("Finding recommendations..."):
            try:
                recs = client.recommend_user(int(user_id), k, exclude_seen)
                st.session_state.user_recs = {"user_id": int(user_id), "recommendations": recs}
            except ApiError as exc:
                st.session_state.user_recs = None
                if exc.status == 404:  # say it in plain language, not API terms
                    st.warning(
                        f"User {int(user_id)} isn't in the model's data. If you're new here, "
                        "tell us a few movies you like and we'll recommend more."
                    )
                    st.button("Pick favorites instead", key="to_favorites", on_click=go_to_mode,
                              args=(MODE_FAVORITES,))
                else:
                    st.error(str(exc))

    result = st.session_state.user_recs
    if result:
        st.divider()
        st.subheader(f"Top {len(result['recommendations'])} for user {result['user_id']}")
        render_cards(result["recommendations"], "user", normalization)


def render_similar_mode(client: RecommenderClient, k: int) -> None:
    st.subheader("Movies like...")
    search_box(client.base_url, "sim_q", "Search by title", "Show similar", show_similar)

    movie = st.session_state.similar_for
    if movie is None:
        st.caption("Pick a movie to see others with a similar plot, genre, director and cast.")
        return

    st.divider()
    head, button = st.columns([5, 1])
    head.subheader(f"Because you picked: {title_line(movie)}")
    button.button("Clear", key="clear_similar", on_click=clear_similar)
    try:
        response = cached_similar(client.base_url, movie["movie_id"], k)
    except ApiError as exc:
        st.error(str(exc))
        return
    render_cards(response["similar"], "sim", "minmax")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()

    with st.sidebar:
        st.title("🎬 Mnemos")
        base_url = st.text_input("API URL", DEFAULT_API_URL, key="api_url").rstrip("/")
        k = st.slider("How many results", 3, 20, 10, key="k")

        info = None
        if cached_ready(base_url):
            try:
                info = cached_model_info(base_url)
            except ApiError as exc:
                st.error(str(exc))
        if info:
            st.success("Connected to the API")
            alpha = info["alpha"]
            st.caption(
                f"Hybrid model: {alpha:.0%} similar users + {1 - alpha:.0%} similar content "
                f"({info['normalization']} scores). {info['n_movies']:,} movies, {info['n_users']:,} users."
            )
        with st.expander("How does it work?"):
            st.write(
                "Two models score every movie. **Collaborative filtering** looks at what people with "
                "similar taste watched. **Content-based filtering** compares plots, genres, directors "
                "and cast. The scores are normalised and blended, and each result shows both."
            )

    if info is None:
        st.error(f"The recommender API at **{base_url}** isn't ready.")
        st.markdown(
            "Start it from the project root, then reload this page:\n\n"
            "```bash\npython -m src.inference.artifact   # once: builds the model\n"
            "uvicorn api.main:app\n```"
        )
        st.stop()

    client = RecommenderClient(base_url)
    normalization = info["normalization"]

    st.title("What should you watch next?")
    st.radio("What would you like to do?", MODES, key="mode", horizontal=True)

    mode = st.session_state.mode
    if mode == MODE_FAVORITES:
        render_favorites_mode(client, k, normalization)
    elif mode == MODE_USER:
        render_user_mode(client, k, normalization, info["n_users"])
    else:
        render_similar_mode(client, k)

    st.divider()
    st.caption(
        "Ratings: MovieLens, GroupLens Research. Movie metadata: this product uses the TMDB API "
        "but is not endorsed or certified by TMDB."
    )


main()
