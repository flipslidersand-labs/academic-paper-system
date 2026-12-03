"""External images used by workflows must be pinned by digest (#966)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_trivy_image_is_digest_pinned():
    text = (ROOT / ".github/workflows/vuln-scan.yml").read_text(encoding="utf-8")
    m = re.search(r"^\s*TRIVY_IMAGE:\s*(\S+)\s*$", text, re.MULTILINE)
    assert m, "TRIVY_IMAGE not found in vuln-scan.yml"
    # Keep the tag for readers, add the digest for immutability: name:tag@sha256:<64 hex>.
    assert re.fullmatch(r"[\w./-]+:[\w.-]+@sha256:[0-9a-f]{64}", m.group(1)), (
        f"TRIVY_IMAGE must be name:tag@sha256:<64 hex digits>, got {m.group(1)!r}"
    )
