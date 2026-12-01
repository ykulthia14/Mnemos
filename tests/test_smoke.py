"""Smoke tests: every module in the project can be imported.

Cheap, and it catches the failures that otherwise only show up at run time: a syntax error,
a circular import, or a library that code imports but requirements.txt forgot to list.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest


def _module_names() -> list[str]:
    names = []
    for package in ("src", "api"):
        pkg = importlib.import_module(package)
        names += [m.name for m in pkgutil.walk_packages(pkg.__path__, f"{package}.")]
    return sorted(names)


@pytest.mark.parametrize("module", _module_names())
def test_module_imports(module):
    importlib.import_module(module)


def test_streamlit_api_client_imports():
    importlib.import_module("app.api_client")  # the Streamlit script itself runs the UI on import


def test_the_api_app_object_can_be_created_without_a_model():
    from api.main import app

    paths = set(app.openapi()["paths"])  # the public schema, rather than FastAPI's internal route objects
    expected = {"/health", "/ready", "/model", "/recommend/{user_id}", "/recommend/from-movies"}
    assert expected | {"/similar/{movie_id}", "/movies/search", "/movies/{movie_id}"} <= paths
