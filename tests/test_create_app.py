"""create_app() factory (#967): the module-level `app` is one instance built by it, behaviour unchanged."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from academic_paper.config import get_settings


def _route_paths(app: FastAPI) -> set[str]:
    return {getattr(r, "path", "") for r in app.routes}


def test_create_app_respects_enable_docs():
    """enable_docs comes from the settings passed in, not only from the process-wide singleton."""
    from academic_paper.server import create_app

    base = get_settings()
    off = create_app(base.model_copy(update={"enable_docs": False}))
    on = create_app(base.model_copy(update={"enable_docs": True}))

    assert off.docs_url is None and off.redoc_url is None and off.openapi_url is None
    assert on.docs_url == "/docs" and on.redoc_url == "/redoc" and on.openapi_url == "/openapi.json"
    assert TestClient(off).get("/openapi.json").status_code == 404
    assert TestClient(on).get("/openapi.json").status_code == 200


def test_create_app_instances_do_not_share_state():
    """Each call returns a new app with its own state, route table, overrides and middleware stack."""
    from academic_paper.server import create_app

    a, b = create_app(), create_app()

    assert a is not b
    assert a.router is not b.router
    assert a.router.routes is not b.router.routes
    assert a.dependency_overrides is not b.dependency_overrides
    assert a.user_middleware is not b.user_middleware
    assert _route_paths(a) == _route_paths(b)

    a.state.marker = "a"
    a.dependency_overrides[get_settings] = lambda: None
    assert not hasattr(b.state, "marker")
    assert b.dependency_overrides == {}

    # A route added to one instance must not leak into the other.
    a.get("/only-in-a")(lambda: {})
    assert "/only-in-a" in _route_paths(a)
    assert "/only-in-a" not in _route_paths(b)


def test_module_app_still_importable():
    """The ASGI entrypoint `academic_paper.server:app` (Dockerfile / uvicorn) is a FastAPI instance with the routes."""
    from academic_paper.server import app, create_app

    assert isinstance(app, FastAPI)
    assert app.title == "Academic Paper System"
    assert _route_paths(app) == _route_paths(create_app())
    assert {"/search", "/health", "/stats", "/metrics"} <= _route_paths(app)
