"""PDF_MAX_PAGES: reject an over-long PDF before reading any page text (#1032)."""

from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import anyio.from_thread
import pytest
from fastapi.testclient import TestClient

from academic_paper.config import get_settings
from academic_paper.errors import _safe_error_message, classify_error
from academic_paper.extractor import PageLimitExceededError, extract_text
from academic_paper.jobs import job_store
from academic_paper.server import app
from tests.conftest import _wait_for_job, _wait_until


def make_pdf(n_pages: int, marker: str = "") -> bytes:
    """Build an n-page text PDF with a valid xref table. ``marker`` varies the hash."""
    objs: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    for i in range(n_pages):
        content_id = 4 + 2 * i
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents {content_id} 0 R "
            "/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 20 100 Td (page {i + 1} {marker}) Tj ET".encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % num + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref_at)
    return bytes(out)


@pytest.fixture
def client(temp_db):
    with (
        patch.object(get_settings(), "academic_db", temp_db),
        patch.object(get_settings(), "api_key", ""),
    ):
        mock_embedder = MagicMock()
        mock_embedder.embed = AsyncMock(return_value=[[0.1] * 768])
        mock_qdrant = MagicMock()
        mock_qdrant.aupsert = AsyncMock(return_value=None)
        mock_qdrant.aensure_collection = AsyncMock(return_value=None)
        mock_qdrant.adelete_by_paper_id = AsyncMock(return_value=None)
        with (
            patch("academic_paper.server.EmbedderClient", return_value=mock_embedder),
            patch("academic_paper.server.QdrantStore", return_value=mock_qdrant),
            anyio.from_thread.start_blocking_portal() as portal,
        ):
            c = TestClient(app)
            c.portal = portal
            c.app.state.embedder = mock_embedder
            c.app.state.vector_store = mock_qdrant
            job_store._db_path = temp_db
            yield c


def _post(client, pdf: bytes, wait: bool):
    return client.post(
        "/papers/ingest" + ("?wait=true" if wait else ""),
        files={"file": ("p.pdf", BytesIO(pdf), "application/pdf")},
    )


def test_extract_text_over_limit_raises_before_reading_text(tmp_path, override_settings):
    path = tmp_path / "p.pdf"
    path.write_bytes(make_pdf(3))
    override_settings(pdf_max_pages=2)
    with patch("pdfplumber.page.Page.extract_words", side_effect=AssertionError("page text was read")):
        with pytest.raises(PageLimitExceededError) as ei:
            extract_text(str(path))
    assert (ei.value.pages, ei.value.limit) == (3, 2)


@pytest.mark.parametrize("limit", [0, 3])
def test_extract_text_unlimited_or_exact_passes(tmp_path, override_settings, limit):
    path = tmp_path / "p.pdf"
    path.write_bytes(make_pdf(3))
    override_settings(pdf_max_pages=limit)
    assert [p["page"] for p in extract_text(str(path))] == [1, 2, 3]


def test_default_is_unlimited():
    assert get_settings().pdf_max_pages == 0


def test_error_classification_is_413_without_leaking_detail():
    exc = PageLimitExceededError(pages=300, limit=200)
    info = classify_error(exc)
    assert (info.kind, info.status) == ("pdf_too_large", 413)
    assert "200" in info.public_message
    assert _safe_error_message(exc) == info.public_message


def test_wait_true_over_limit_is_413_and_compensates_once(client, override_settings):
    override_settings(pdf_max_pages=2)
    delete = client.app.state.vector_store.adelete_by_paper_id
    resp = _post(client, make_pdf(3, "wait-over"), wait=True)
    assert resp.status_code == 413, resp.text
    assert "limit" in resp.json()["detail"]
    assert delete.await_count == 1
    paper_id = delete.await_args.args[0]
    assert client.get(f"/papers/{paper_id}").json()["status"] == "failed"
    client.app.state.embedder.embed.assert_not_awaited()


def test_async_over_limit_fails_job_with_reason_and_compensates_once(client, override_settings):
    override_settings(pdf_max_pages=2)
    delete = client.app.state.vector_store.adelete_by_paper_id
    resp = _post(client, make_pdf(3, "async-over"), wait=False)
    assert resp.status_code == 202
    body = resp.json()
    job = _wait_for_job(client, body["job_id"])
    assert job["status"] == "failed"
    assert job["errors"][0] == f"paper_id={body['paper_id']}: PDF exceeds the page limit (2 pages)"
    assert _wait_until(
        lambda: delete.await_count >= 1 and client.get(f"/papers/{body['paper_id']}").json()["status"] == "failed"
    )
    assert delete.await_count == 1


def test_wait_true_unlimited_is_unchanged(client, override_settings):
    override_settings(pdf_max_pages=0)
    assert _post(client, make_pdf(5, "unlimited"), wait=True).status_code == 200


def test_wait_true_exactly_at_limit_passes(client, override_settings):
    override_settings(pdf_max_pages=3)
    resp = _post(client, make_pdf(3, "exact"), wait=True)
    assert resp.status_code == 200, resp.text
    assert client.app.state.vector_store.adelete_by_paper_id.await_count == 0
