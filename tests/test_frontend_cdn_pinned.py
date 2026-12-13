"""Guard against #488/#1037: the UI loads no third-party script; Alpine is the vendored CSP build."""

import base64
import hashlib
import re
from pathlib import Path

FRONTEND = Path(__file__).parent.parent / "frontend"
INDEX = FRONTEND / "index.html"
# sha384 of @alpinejs/csp@3.17.4 dist/cdn.min.js (npm tarball == jsDelivr copy); update together with the file.
ALPINE_CSP_SHA384 = "sha384-DQd2BgbtOQrdt/JbxcM+wSb8poOHwsG5W2jbbXskj85r7SWPwqpBFgGGR1devM/D"


def test_no_tailwind_play_cdn():
    assert "cdn.tailwindcss.com" not in INDEX.read_text()


def test_no_external_scripts_and_alpine_is_vendored_csp_build():
    srcs = re.findall(r"<script\b[^>]*\bsrc=\"([^\"]+)\"", INDEX.read_text())
    assert srcs == ["vendor/alpine-csp.min.js"], srcs
    vendored = FRONTEND / srcs[0]
    assert vendored.is_file()
    digest = "sha384-" + base64.b64encode(hashlib.sha384(vendored.read_bytes()).digest()).decode()
    assert digest == ALPINE_CSP_SHA384
    assert b'version:"3.17.4"' in vendored.read_bytes()
    readme = (FRONTEND / "vendor" / "README.md").read_text()
    assert "3.17.4" in readme and "MIT" in readme


def test_index_html_has_no_eval_style_alpine_expressions():
    """The CSP build cannot evaluate arbitrary JS: no optional chaining, ??, template literals or typeof."""
    html = INDEX.read_text()
    for attr in re.findall(r"(?:\sx-[\w:.-]+|\s[@:][\w:.-]+)=\"([^\"]*)\"", html):
        assert not re.search(r"\?\.|\?\?|`|\btypeof\b|\bMath\.|\.slice\(|\.join\(|\.toFixed\(", attr), attr


def test_portfolio_has_no_runtime_cdn_script():
    """#649: generate_portfolio must inline prebuilt CSS instead of loading the Tailwind play CDN."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import generate_portfolio

    out = generate_portfolio.build_html([], {}, "2026-08-31")
    assert "cdn.tailwindcss.com" not in out
    assert "<script" not in out
    assert ".max-w-3xl" in out
