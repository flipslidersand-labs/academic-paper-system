"""Tests for academic_paper/config.py — placeholder URL rejection (#200)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from academic_paper.config import Settings, get_settings


def test_placeholder_embedding_url_rejected():
    with pytest.raises(ValidationError, match="placeholder"):
        Settings(embedding_svc_url="http://<internal-host>:9092", qdrant_url="http://localhost:6333")


def test_placeholder_qdrant_url_rejected():
    with pytest.raises(ValidationError, match="placeholder"):
        Settings(embedding_svc_url="http://localhost:9092", qdrant_url="http://<internal-host>:6333")


def test_valid_urls_accepted():
    s = Settings(embedding_svc_url="http://localhost:9092", qdrant_url="http://localhost:6333")
    assert s.embedding_svc_url == "http://localhost:9092"
    assert s.qdrant_url == "http://localhost:6333"


def test_placeholder_api_key_rejected():
    with pytest.raises(ValidationError, match="placeholder"):
        Settings(
            embedding_svc_url="http://localhost:9092",
            qdrant_url="http://localhost:6333",
            api_key="<your-api-key>",
        )


def test_placeholder_embedding_api_key_rejected():
    with pytest.raises(ValidationError, match="placeholder"):
        Settings(
            embedding_svc_url="http://localhost:9092",
            qdrant_url="http://localhost:6333",
            embedding_api_key="<placeholder>",
        )


def test_placeholder_qdrant_api_key_rejected():
    with pytest.raises(ValidationError, match="placeholder"):
        Settings(
            embedding_svc_url="http://localhost:9092",
            qdrant_url="http://localhost:6333",
            qdrant_api_key="<placeholder>",
        )


def test_placeholder_google_api_key_rejected():
    with pytest.raises(ValidationError, match="placeholder"):
        Settings(
            embedding_svc_url="http://localhost:9092",
            qdrant_url="http://localhost:6333",
            google_api_key="<placeholder>",
        )


def test_legitimate_secret_containing_angle_bracket_accepted():
    # Regression test for #331: a randomly generated API key that happens to contain
    # "<" as one character among many must not be rejected as a placeholder.
    s = Settings(
        embedding_svc_url="http://localhost:9092",
        qdrant_url="http://localhost:6333",
        api_key="a1b2<c3d4e5f6g7h8",
        embedding_api_key="foo<bar-baz",
        qdrant_api_key="x<y",
        google_api_key="key123<456",
    )
    assert s.api_key == "a1b2<c3d4e5f6g7h8"
    assert s.embedding_api_key == "foo<bar-baz"
    assert s.qdrant_api_key == "x<y"
    assert s.google_api_key == "key123<456"


_URLS = {"embedding_svc_url": "http://localhost:9092", "qdrant_url": "http://localhost:6333"}
_KEY16 = "k" * 16


@pytest.mark.parametrize("field", ["api_key", "ingest_api_key"])
def test_api_key_shorter_than_min_is_rejected(field):
    with pytest.raises(ValidationError, match="at least 16"):
        Settings(**_URLS, **{field: "k" * 15})


@pytest.mark.parametrize("field", ["api_key", "ingest_api_key"])
@pytest.mark.parametrize("bad", [" ", " " * 20, "k" * 8 + " " + "k" * 8, " " + _KEY16])
def test_api_key_whitespace_is_rejected(field, bad):
    with pytest.raises(ValidationError):
        Settings(**_URLS, **{field: bad})


def test_api_keys_each_element_checked():
    with pytest.raises(ValidationError, match="at least 16"):
        Settings(**_URLS, api_keys=f"{_KEY16},short")
    with pytest.raises(ValidationError):
        Settings(**_URLS, api_keys=f"{_KEY16},{'k' * 8} {'k' * 8}")
    s = Settings(**_URLS, api_keys=f"{_KEY16}, {_KEY16}x ,")
    assert s.api_keys_list == [_KEY16, _KEY16 + "x"]


def test_api_key_at_min_length_is_accepted():
    s = Settings(**_URLS, api_key=_KEY16, ingest_api_key=_KEY16, api_keys=_KEY16)
    assert s.accepted_api_keys == [_KEY16, _KEY16]


def test_empty_api_keys_accepted():
    s = Settings(embedding_svc_url="http://localhost:9092", qdrant_url="http://localhost:6333")
    assert s.api_key == ""
    assert s.embedding_api_key == ""
    assert s.qdrant_api_key == ""
    assert s.google_api_key == ""


def test_chunk_overlap_greater_equal_chunk_size_rejected():
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(
            embedding_svc_url="http://localhost:9092",
            qdrant_url="http://localhost:6333",
            chunk_size=100,
            chunk_overlap=100,
        )


def test_chunk_overlap_negative_rejected():
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(
            embedding_svc_url="http://localhost:9092",
            qdrant_url="http://localhost:6333",
            chunk_size=100,
            chunk_overlap=-10,
        )


def test_chunk_overlap_smaller_than_chunk_size_accepted():
    s = Settings(
        embedding_svc_url="http://localhost:9092",
        qdrant_url="http://localhost:6333",
        chunk_size=512,
        chunk_overlap=64,
    )
    assert s.chunk_size == 512
    assert s.chunk_overlap == 64


@pytest.mark.parametrize(
    "field",
    [
        "embedding_timeout",
        "qdrant_timeout",
        "ollama_timeout",
        "gemini_timeout_ms",
        "max_upload_mb",
        "port",
        "chunk_size",
    ],
)
def test_non_positive_numeric_fields_rejected(field):
    with pytest.raises(ValidationError):
        Settings(
            embedding_svc_url="http://localhost:9092",
            qdrant_url="http://localhost:6333",
            **{field: 0},
        )


def test_env_example_documents_every_settings_field():
    # Regression test for #433: .env.example is documented as the source of truth for
    # env vars ("See .env.example for the full list" in README.md), so every
    # Settings field must have a corresponding KEY= line there or the docs are a lie.
    env_example_path = Path(__file__).parent.parent / ".env.example"
    content = env_example_path.read_text()
    documented_keys = {
        line.split("=", 1)[0] for line in content.splitlines() if "=" in line and not line.startswith("#")
    }
    missing = [name for name in Settings.model_fields if name.upper() not in documented_keys]
    assert not missing, f"Settings fields missing from .env.example: {missing}"


def test_get_settings_returns_cached_instance():
    assert get_settings() is get_settings()


def test_get_settings_cache_clear_rebuilds():
    first = get_settings()
    get_settings.cache_clear()
    assert get_settings() is not first


def test_override_settings_fixture_restores(override_settings):
    original = get_settings().max_upload_mb
    override_settings(max_upload_mb=original + 1)
    assert get_settings().max_upload_mb == original + 1


def test_placeholder_ingest_api_key_rejected():
    with pytest.raises(ValidationError, match="placeholder"):
        Settings(
            embedding_svc_url="http://localhost:9092",
            qdrant_url="http://localhost:6333",
            ingest_api_key="<your-ingest-key>",
        )


_OK = {"embedding_svc_url": "http://localhost:9092", "qdrant_url": "http://localhost:6333"}


@pytest.mark.parametrize("field", ["pdf_extract_timeout", "llm_generate_timeout", "summarize_total_timeout"])
@pytest.mark.parametrize("bad", [0, -1])
def test_timeouts_reject_non_positive(field, bad):
    with pytest.raises(ValidationError):
        Settings(**_OK, **{field: bad})


def test_timeouts_derived_defaults_match_previous_constants():
    s = Settings(**_OK)
    assert s.llm_generate_timeout == 903
    assert s.summarize_total_timeout == 1063


def test_timeouts_derived_follow_ollama_timeout():
    s = Settings(**_OK, ollama_timeout=100, embedding_timeout=10, qdrant_timeout=5)
    assert s.llm_generate_timeout == 303
    assert s.summarize_total_timeout == 10 + 5 + 303 + 10


def test_llm_floor_follows_retry_constants(monkeypatch):
    """The derived floor is ollama_timeout * attempts + total backoff, from the shared constants (#960)."""
    from academic_paper import retry

    monkeypatch.setattr(retry, "LLM_ATTEMPTS", 4)
    monkeypatch.setattr(retry, "LLM_BASE_DELAY", 2.0)
    # waits between 4 attempts: 2 + 4 + 8 = 14
    s = Settings(**_OK, ollama_timeout=100)
    assert s.llm_generate_timeout == 100 * 4 + 14
    with pytest.raises(ValidationError, match="llm_generate_timeout"):
        Settings(**_OK, ollama_timeout=100, llm_generate_timeout=413)
    assert Settings(**_OK, ollama_timeout=100, llm_generate_timeout=414).llm_generate_timeout == 414


def test_llm_floor_default_value_unchanged():
    from academic_paper import retry

    assert (retry.LLM_ATTEMPTS, retry.LLM_BASE_DELAY) == (3, 1.0)
    assert Settings(**_OK, ollama_timeout=300).llm_generate_timeout == 300 * 3 + 3


def test_llm_generate_timeout_below_floor_rejected():
    with pytest.raises(ValidationError, match="llm_generate_timeout"):
        Settings(**_OK, ollama_timeout=300, llm_generate_timeout=902)


def test_summarize_total_timeout_below_floor_rejected():
    with pytest.raises(ValidationError, match="summarize_total_timeout"):
        Settings(**_OK, summarize_total_timeout=1062)


def test_explicit_timeouts_at_or_above_floor_accepted():
    s = Settings(**_OK, llm_generate_timeout=1000, summarize_total_timeout=2000)
    assert (s.llm_generate_timeout, s.summarize_total_timeout) == (1000, 2000)


def test_placeholder_helper_whole_vs_partial():
    from academic_paper.config import _reject_placeholder

    assert _reject_placeholder("abc<def", whole=True) == "abc<def"
    with pytest.raises(ValueError, match="placeholder"):
        _reject_placeholder("abc<def", whole=False)
    with pytest.raises(ValueError, match="placeholder"):
        _reject_placeholder("<key>", whole=True)


def test_unused_port_setting_is_documented_or_removed():
    # #953: Settings.port is read nowhere (listening port = uvicorn --port / Dockerfile).
    # The field stays so a PORT line in an existing env file still loads (extra=forbid);
    # its description must say it is unused.
    assert "未使用" in Settings.model_fields["port"].description


def test_port_in_env_file_still_loads(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("PORT=9999\n")
    monkeypatch.delenv("PORT", raising=False)
    # conftest disables model_config["env_file"], so pass the file explicitly.
    settings = Settings(
        _env_file=str(env_file), embedding_svc_url="http://localhost:9092", qdrant_url="http://localhost:6333"
    )
    assert settings.port == 9999


@pytest.mark.parametrize(
    ("field", "stale"),
    [
        ("api_key", "empty = no auth"),
        ("api_keys", "empty = no auth"),
        ("ingest_api_key", "once scopes are"),
    ],
)
def test_auth_field_descriptions_not_stale(field, stale):
    # #953: empty keys alone no longer mean no-auth (AUTH_DISABLED=true is required, #646),
    # and scopes are already enforced (#355).
    assert stale not in Settings.model_fields[field].description


def test_auth_docstring_does_not_claim_scopes_unrequested():
    import academic_paper.auth as auth

    assert "do not yet request scopes" not in auth.__doc__
