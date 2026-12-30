"""ワークフローのピン検査: Trivy イメージの digest 固定 (#966) と ci.yml の SHA コメントの一致 (#958)。"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"

_USES_PIN = re.compile(r"^\s*(?:-\s+)?uses:\s*\S+@([0-9a-f]{40})\b")
# 短縮 SHA らしきトークン (7-40 桁の 16 進で、数字と英字の両方を含む)。
_SHA_TOKEN = re.compile(r"\b[0-9a-f]{7,40}\b")


def _comment_shas(text: str) -> list[str]:
    return [t for t in _SHA_TOKEN.findall(text) if re.search(r"\d", t) and re.search(r"[a-f]", t)]


def _preceding_comment_block(lines: list[str], idx: int) -> str:
    block: list[str] = []
    i = idx - 1
    while i >= 0 and lines[i].lstrip().startswith("#"):
        block.append(lines[i].lstrip().lstrip("#"))
        i -= 1
    return "\n".join(reversed(block))


def test_comment_shas_extraction_ignores_words_and_issue_numbers():
    assert _comment_shas("Bumped (#341): fcccf3f5 -> 7669aed3 and decade, 12345678") == ["fcccf3f5", "7669aed3"]


def test_pin_comment_matches_uses_sha():
    lines = CI_YML.read_text(encoding="utf-8").splitlines()
    pinned = 0
    for idx, line in enumerate(lines):
        m = _USES_PIN.match(line)
        if not m:
            continue
        pinned += 1
        shas = _comment_shas(_preceding_comment_block(lines, idx))
        if not shas:
            continue
        pin = m.group(1)
        latest = shas[-1]
        assert pin.startswith(latest), (
            f"ci.yml:{idx + 1}: コメントの最新 SHA {latest} が uses のピン {pin[:8]} と一致しない。"
            "再固定したらコメントに最新の SHA を足すこと"
        )
    # 空振りの検知: SHA で固定した uses(外部の action)が 1 件も読めなければ、正規表現が壊れている。
    # qa-workflows の reusable は @main で参照するので、SHA コメント付きのピンが 0 件でもよい。
    assert pinned, "SHA で固定した uses が 1 件も見つからない (テストが空振り)"


def test_trivy_image_is_digest_pinned():
    text = (ROOT / ".github/workflows/vuln-scan.yml").read_text(encoding="utf-8")
    m = re.search(r"^\s*TRIVY_IMAGE:\s*(\S+)\s*$", text, re.MULTILINE)
    assert m, "TRIVY_IMAGE not found in vuln-scan.yml"
    # Keep the tag for readers, add the digest for immutability: name:tag@sha256:<64 hex>.
    assert re.fullmatch(r"[\w./-]+:[\w.-]+@sha256:[0-9a-f]{64}", m.group(1)), (
        f"TRIVY_IMAGE must be name:tag@sha256:<64 hex digits>, got {m.group(1)!r}"
    )
