"""FastAPI application: movie recommendations from the hybrid model.

Run from the project root:

    python -m src.inference.artifact          # once, to build models/hybrid.joblib
    uvicorn api.main:app --reload             # then browse http://localhost:8000/docs

The model is loaded once at start-up. If the artifact is missing or unreadable the
server still starts (so you can see the error and /health works), but /ready and
every model endpoint answer 503 until it is fixed.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


from api.model_loader import load_model_service
from api.routes import movies, recommend, similar, system
from src.inference.pipeline import RecommendationService, UnknownMovieError, UnknownUserError

logger = logging.getLogger("api")

DESCRIPTION = """
Hybrid movie recommender: a weighted blend of **collaborative filtering** (what similar
users watched) and **content-based filtering** (plot, genres, director, cast).

* `GET /recommend/{user_id}` - personalised picks for a known user
* `POST /recommend/from-movies` - picks for a new user from a few movies they like
* `GET /similar/{movie_id}` - "more like this", also for movies nobody has rated yet
* `GET /movies/search` - find a movie id by title
"""

def create_app(service: RecommendationService | None = None, model_path: Path | None = None) -> FastAPI:
    """Build the app. Pass ``service`` to inject a ready model (used by tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service
        if service is None:
            try:
                app.state.service = load_model_service(model_path)
            except Exception:  # keep the server up so /health and the error are visible
                logger.exception("Could not load the model; model endpoints will return 503.")
        yield

    app = FastAPI(
        title="Mnemos API",
        description=DESCRIPTION,
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.exception_handler(UnknownUserError)
    async def unknown_user(_: Request, exc: UnknownUserError):
        return JSONResponse(
            status_code=404,
            content={
                "detail": f"User {exc.args[0]} has no ratings in the training data. "
                "Use POST /recommend/from-movies to get recommendations from a few liked movies."
            },
        )

    @app.exception_handler(UnknownMovieError)
    async def unknown_movie(_: Request, exc: UnknownMovieError):
        return JSONResponse(
            status_code=404,
            content={"detail": f"Movie {exc.args[0]} is not in the catalogue. Try GET /movies/search?q=..."},
        )

    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
        return response

    for module in (system, recommend, similar, movies):
        app.include_router(module.router)
    return app


app = create_app()

