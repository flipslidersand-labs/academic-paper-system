"""Import smoke test: errors/validators are importable standalone (no circular import) (#614)."""

import subprocess
import sys


def test_errors_validators_import_standalone():
    code = "import academic_paper.errors, academic_paper.validators"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_server_does_not_reexport_helpers():
    """#952: tests import helpers from their defining modules; server.py keeps no re-exports."""
    from academic_paper import server

    for name in (
        "_http_exc_for",
        "_safe_error_message",
        "_summary_response",
        "_sanitize_text",
        "_parse_list_field",
        "_validate_published_date",
    ):
        assert not hasattr(server, name), name
