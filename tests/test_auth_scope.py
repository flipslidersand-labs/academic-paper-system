"""require_scope dependency on a minimal app (#602)."""

from unittest.mock import patch

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from academic_paper.auth import ALL_SCOPES, Scope, require_scope, resolve_scopes
from academic_paper.config import get_settings

_app = FastAPI()


@_app.get("/read", dependencies=[Depends(require_scope(Scope.READ))])
def _read():
    return {"ok": True}


@_app.get("/any", dependencies=[Depends(require_scope())])
def _any():
    return {"ok": True}


@pytest.fixture
def c():
    return TestClient(_app)


def _h(key):
    return {"X-API-Key": key}


def test_missing_key_401(c):
    with patch.object(get_settings(), "api_key", "k"), patch.object(get_settings(), "api_keys", ""):
        assert c.get("/read").status_code == 401


def test_invalid_key_401(c):
    with patch.object(get_settings(), "api_key", "k"), patch.object(get_settings(), "api_keys", ""):
        assert c.get("/read", headers=_h("bad")).status_code == 401


def test_valid_key_passes_both_keys(c):
    with patch.object(get_settings(), "api_key", "k"), patch.object(get_settings(), "api_keys", "k2"):
        assert c.get("/read", headers=_h("k")).status_code == 200
        assert c.get("/any", headers=_h("k2")).status_code == 200


def test_auth_disabled_passes_through(c):
    with patch.object(get_settings(), "api_key", ""), patch.object(get_settings(), "api_keys", ""):
        assert c.get("/read").status_code == 200


def test_insufficient_scope_403(c):
    with (
        patch.object(get_settings(), "api_key", "k"),
        patch.object(get_settings(), "api_keys", ""),
        patch("academic_paper.auth.resolve_scopes", return_value=frozenset({Scope.INGEST})),
    ):
        assert c.get("/read", headers=_h("k")).status_code == 403
        # no scope required: still allowed
        assert c.get("/any", headers=_h("k")).status_code == 200


def test_resolve_scopes_read_key_gets_read_only():
    assert resolve_scopes("r", ["k"], (), ["r"]) == frozenset({Scope.READ})
    assert resolve_scopes("k", ["k"], (), ["r"]) == ALL_SCOPES
    assert resolve_scopes("x", ["k"], (), ["r"]) is None


def test_resolve_scopes_widest_wins_when_key_is_shared():
    assert resolve_scopes("same", ["same"], (), ["same"]) == ALL_SCOPES
    assert resolve_scopes("same", [], ["same"], ["same"]) == frozenset({Scope.INGEST})


def test_non_ascii_header_401_not_500(c):
    with patch.object(get_settings(), "api_key", "k"), patch.object(get_settings(), "api_keys", ""):
        r = c.get("/read", headers={b"x-api-key": "caf\xe9".encode("latin-1")})
        assert r.status_code == 401


def test_resolve_scopes_all_for_valid_key_none_otherwise():
    assert resolve_scopes("a", ["a", "b"]) == ALL_SCOPES
    assert resolve_scopes("c", ["a", "b"]) is None
    assert resolve_scopes(None, ["a"]) is None


# --- ingest_api_key (#626) ---


def test_resolve_scopes_ingest_key_only_ingest():
    assert resolve_scopes("ing", ["full"], ["ing"]) == frozenset({Scope.INGEST})


def test_resolve_scopes_full_key_all_scopes():
    assert resolve_scopes("full", ["full"], ["ing"]) == ALL_SCOPES


def test_resolve_scopes_mismatch_none():
    assert resolve_scopes("bad", ["full"], ["ing"]) is None
    assert resolve_scopes(None, [], []) is None


def test_ingest_key_alone_enables_auth(c):
    with (
        patch.object(get_settings(), "api_key", ""),
        patch.object(get_settings(), "api_keys", ""),
        patch.object(get_settings(), "ingest_api_key", "ing"),
    ):
        assert get_settings().auth_enabled
        assert c.get("/any").status_code == 401
        assert c.get("/any", headers=_h("bad")).status_code == 401


def test_ingest_key_lacks_read_scope_403(c):
    with (
        patch.object(get_settings(), "api_key", ""),
        patch.object(get_settings(), "api_keys", ""),
        patch.object(get_settings(), "ingest_api_key", "ing"),
    ):
        assert c.get("/any", headers=_h("ing")).status_code == 200
        assert c.get("/read", headers=_h("ing")).status_code == 403


def test_auth_disabled_when_nothing_set():
    with (
        patch.object(get_settings(), "api_key", ""),
        patch.object(get_settings(), "api_keys", ""),
        patch.object(get_settings(), "ingest_api_key", ""),
    ):
        assert not get_settings().auth_enabled


def test_legacy_auth_aliases_removed():
    """#822: only require_scope() is the public dependency; old aliases must not return."""
    import academic_paper.auth as auth

    assert not hasattr(auth, "verify_api_key")
    assert not hasattr(auth, "_require_authenticated")
