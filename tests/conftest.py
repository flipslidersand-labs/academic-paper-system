"""Shared fixtures for the test suite."""

import os
import sys
import tempfile
import time
from pathlib import Path

# Set valid URLs before any module-level Settings() instantiation (#200).
os.environ.setdefault("EMBEDDING_SVC_URL", "http://localhost:9092")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")

# scripts/ is not a package; add it once here so any test module can import
# from it directly, instead of each one repeating this sys.path.insert (#272).
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import pytest

# Settings reads ".env" relative to the cwd (#505). Import the package from an
# empty cwd so a developer's local .env cannot leak into the module-level
# cached Settings singleton, then disable env_file for any later Settings() calls.
_orig_cwd = os.getcwd()
with tempfile.TemporaryDirectory() as _empty_dir:
    os.chdir(_empty_dir)
    try:
        from academic_paper import config as _config
        from academic_paper.config import Settings, get_settings

        _baseline_settings = get_settings()
        Settings.model_config["env_file"] = None
        from academic_paper.db import init_db
        from academic_paper.jobs import job_store
    finally:
        os.chdir(_orig_cwd)


@pytest.fixture
def temp_db():
    """Initialized temporary database, removed after the test (#151).

    WAL mode creates -wal/-shm sidecar files, so all three are unlinked —
    previously each test module defined its own fixture and most leaked
    the files into /tmp on self-hosted runners.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".db") as f:
        db_path = f.name
    init_db(db_path)
    yield db_path
    for suffix in ("", "-wal", "-shm"):
        Path(db_path + suffix).unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def _reset_job_store():
    """Reset the global JobStore singleton around every test (#151).

    Without this, module execution order leaks jobs/db-path between test
    modules, and xdist parallelisation would race on shared state.
    """
    job_store._jobs.clear()
    job_store._db_path = None
    yield
    job_store._jobs.clear()
    job_store._db_path = None


@pytest.fixture(autouse=True)
def _restore_settings_cache(monkeypatch):
    """Keep ``get_settings()`` returning the import-time instance after cache_clear() (#604).

    After ``get_settings.cache_clear()`` the next call would build a fresh
    Settings, so re-prime the cache with the original instance on teardown.
    """
    original = _baseline_settings
    yield
    if get_settings() is not original:
        get_settings.cache_clear()
        with monkeypatch.context() as m:
            m.setattr(_config, "Settings", lambda: original)
            get_settings()


@pytest.fixture
def override_settings(monkeypatch):
    """Temporarily override Settings fields; restored automatically.

    Usage: ``override_settings(max_upload_mb=1)``. Patches the shared instance
    returned by get_settings() ; no test assigns
    ``settings.x = ...`` directly.
    """

    def _override(**values):
        target = get_settings()
        for name, value in values.items():
            monkeypatch.setattr(target, name, value)
        return target

    return _override


def _wait_until(predicate, timeout=5.0, interval=0.01):
    """Poll ``predicate`` until it returns truthy or ``timeout`` seconds pass (#911).

    Returns the last predicate value, so callers keep their own ``assert`` (and its
    failure message) after waiting. Use it to wait for side effects that happen after
    a job already reports ``failed``: run_ingest terminalizes the job before the
    mark_paper_failed / compensate_qdrant awaits (#903).
    """
    deadline = time.monotonic() + timeout
    while True:
        result = predicate()
        if result or time.monotonic() >= deadline:
            return result
        time.sleep(interval)


def _wait_for_job(client, job_id, timeout=5.0):
    """Poll GET /jobs/{job_id} until it leaves pending/running.

    A ``failed`` job does not mean compensation (paper status, Qdrant delete) is done:
    wait for those side effects with ``_wait_until`` before asserting on them (#911).
    """
    job = {}

    def _left_running():
        nonlocal job
        job = client.get(f"/jobs/{job_id}").json()
        return job["status"] not in ("pending", "running")

    _wait_until(_left_running, timeout)
    return job
