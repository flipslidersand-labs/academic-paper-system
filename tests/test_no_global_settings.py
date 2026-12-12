"""Guard against re-introducing the module-level ``settings`` alias (#634, #389)."""

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = ("academic_paper", "scripts", "tests")


def _offending_imports(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "academic_paper.config"
        and any(alias.name == "settings" for alias in node.names)
    ]


def test_no_module_imports_the_settings_alias():
    offenders = [
        f"{path.relative_to(ROOT)}:{line}"
        for d in SCAN_DIRS
        for path in (ROOT / d).rglob("*.py")
        for line in _offending_imports(path)
    ]
    assert offenders == [], f"use get_settings() instead of the settings alias: {offenders}"


def test_config_module_has_no_settings_alias():
    from academic_paper import config

    assert not hasattr(config, "settings")


def test_importing_server_does_not_call_get_settings():
    # A fresh interpreter: re-importing server in-process would leave two server modules behind
    # and make later patch("academic_paper.server.X") order-dependent (#968).
    code = (
        "import academic_paper.config as c\n"
        "def boom():\n"
        "    raise RuntimeError('get_settings at import')\n"
        "c.get_settings = boom\n"
        "import academic_paper.server as s\n"
        "try:\n"
        "    s.app\n"
        "except RuntimeError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('app access did not build lazily')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_server_app_is_built_once_and_cached():
    from academic_paper import server

    assert server.app is server.app
    assert "app" in vars(server)
