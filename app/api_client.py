"""A small client for the recommender API, with errors the UI can show to people.

Every failure (server down, timeout, 404, 503, bad input) becomes an ``ApiError``
whose message is safe to display, so the Streamlit code never handles raw
``requests`` exceptions.
"""

from __future__ import annotations

import requests


class ApiError(Exception):
    """Something went wrong talking to the API. ``status`` is None for network problems."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class RecommenderClient:
    def __init__(self, base_url: str, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs):
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(method, url, timeout=self.timeout, **kwargs)
        except requests.ConnectionError:
            raise ApiError(f"Can't reach the API at {self.base_url}. Is it running?") from None
        except requests.Timeout:
            raise ApiError("The API took too long to respond. Please try again.") from None
        except requests.RequestException as exc:
            raise ApiError(f"Request failed: {exc}") from None

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            if isinstance(detail, list):  # FastAPI validation errors come back as a list
                detail = "; ".join(str(item.get("msg", item)) for item in detail)
            raise ApiError(str(detail), response.status_code)
        return response.json()

    # ------------------------------------------------------------------ #
    def ready(self) -> bool:
        """True once the API is up *and* has loaded its model. Never raises."""
        try:
            requests.get(f"{self.base_url}/ready", timeout=3).raise_for_status()
            return True
        except requests.RequestException:
            return False

    def model_info(self) -> dict:
        return self._request("GET", "/model")

    def search(self, query: str, limit: int = 8) -> list[dict]:
        return self._request("GET", "/movies/search", params={"q": query, "limit": limit})["results"]

    def recommend_user(self, user_id: int, k: int, exclude_seen: bool = True) -> list[dict]:
        body = self._request(
            "GET", f"/recommend/{user_id}", params={"k": k, "exclude_seen": str(exclude_seen).lower()}
        )
        return body["recommendations"]

    def recommend_from_movies(self, movie_ids: list[int], k: int) -> dict:
        return self._request("POST", "/recommend/from-movies", json={"movie_ids": movie_ids, "k": k})

    def similar(self, movie_id: int, k: int) -> dict:
        return self._request("GET", f"/similar/{movie_id}", params={"k": k})
