"""papers router extraction (#617): routes live in routers/papers.py, API surface unchanged."""

from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from academic_paper.config import get_settings
from academic_paper.routers.papers import router
from academic_paper.server import app


def test_papers_routes_registered_on_router_and_in_openapi():
    paths = app.openapi()["paths"]
    assert "post" in paths["/papers/ingest"]
    assert "get" in paths["/papers"]
    assert "get" in paths["/papers/{paper_id}"]
    assert {r.path for r in router.routes} == {"/papers/ingest", "/papers", "/papers/{paper_id}"}


# --- POST /papers/ingest: Form max_length boundaries (#946) ---

_INGEST_FORM_MAX_LENGTHS = {
    "title": 1000,
    "authors": 10000,
    "categories": 2000,
    "published_date": 10,
    "source": 100,
}

_PDF = b"%PDF-1.4\n%%EOF\n"


@pytest.fixture
def client(temp_db):
    with patch.object(get_settings(), "academic_db", temp_db):
        mock_embedder = MagicMock()
        mock_qdrant = MagicMock()
        with (
            patch("academic_paper.server.EmbedderClient", return_value=mock_embedder),
            patch("academic_paper.server.QdrantStore", return_value=mock_qdrant),
        ):
            c = TestClient(app)
            c.app.state.embedder = mock_embedder
            c.app.state.vector_store = mock_qdrant
            yield c


def _form_value(field: str, length: int) -> str:
    # published_date must stay a valid past ISO date at exactly 10 chars; the others are free text.
    if field == "published_date":
        assert length == 10
        return "2020-01-15"
    return "a" * length


def _post_ingest(client, field: str, value: str):
    return client.post(
        "/papers/ingest?wait=true",
        files={"file": ("p.pdf", BytesIO(_PDF), "application/pdf")},
        data={field: value},
    )


@pytest.mark.parametrize(("field", "limit"), list(_INGEST_FORM_MAX_LENGTHS.items()))
def test_ingest_form_field_over_max_length_is_422(client, field, limit):
    """limit+1 chars is rejected by Form(max_length=...) itself (string_too_long), before any ingest work."""
    with patch(
        "academic_paper.routers.papers.ingest_service.ingest_pipeline", new=AsyncMock(return_value=1)
    ) as pipeline:
        resp = _post_ingest(client, field, "x" * (limit + 1))
    assert resp.status_code == 422
    errors = resp.json()["detail"]
    # A list (pydantic error) rather than a string: for published_date the handler's own date check would
    # also 422 on "xxxxxxxxxxx", so the type/loc assertion is what pins the Form length limit.
    assert isinstance(errors, list)
    assert [(e["type"], e["loc"]) for e in errors] == [("string_too_long", ["body", field])]
    assert errors[0]["ctx"]["max_length"] == limit
    pipeline.assert_not_called()


@pytest.mark.parametrize(("field", "limit"), list(_INGEST_FORM_MAX_LENGTHS.items()))
def test_ingest_form_field_at_max_length_passes_validation(client, field, limit):
    """Exactly limit chars passes validation and the (stubbed) ingest completes with 200."""
    with patch(
        "academic_paper.routers.papers.ingest_service.ingest_pipeline", new=AsyncMock(return_value=1)
    ) as pipeline:
        resp = _post_ingest(client, field, _form_value(field, limit))
    assert resp.status_code == 200
    assert resp.json()["status"] == "indexed"
    pipeline.assert_awaited_once()
