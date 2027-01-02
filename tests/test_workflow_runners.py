"""runs-on と、その上のコメント・README の記述が食い違わないことの検査 (#956)。

ADR-010: このリポの workflow の runs-on は `${{ vars.GATE_RUNNER }}` を既定値なしで参照する。
docker を使う job (ci.yml の docker-build, vuln-scan.yml の trivy-image) も同じ。
コメントや README が「ubuntu-latest 固定」「GitHub-hosted だけ」と書くと実態と食い違うので書かせない。
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
README = ROOT / "README.md"

# 外部 fork の PR だけ GitHub-hosted、それ以外は vars.GATE_RUNNER。この式と完全一致するものだけ許す。
GATE_RUNNER_EXPR = (
    "${{ github.event.pull_request && github.event.pull_request.head.repo.full_name != github.repository"
    " && 'ubuntu-latest' || vars.GATE_RUNNER }}"
)
_RUNS_ON = re.compile(r"^\s*runs-on:\s*(.+?)\s*$")


def _runs_on_entries(path: Path) -> list[tuple[int, str, str]]:
    """(行番号, runs-on の値, 直前のコメントブロック) を返す。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for idx, line in enumerate(lines):
        m = _RUNS_ON.match(line)
        if not m:
            continue
        block: list[str] = []
        i = idx - 1
        while i >= 0 and lines[i].lstrip().startswith("#"):
            block.append(lines[i].lstrip().lstrip("#").strip())
            i -= 1
        out.append((idx + 1, m.group(1), " ".join(reversed(block))))
    return out


def _contradicting_claims(comment: str) -> list[str]:
    """GATE_RUNNER を参照する runs-on と矛盾する、runner の固定・フォールバックの主張を返す。"""
    # 「ubuntu-latest へのフォールバックは無い」型の否定は許す。それ以外の言及は固定の主張とみなす。
    stripped = re.sub(r"no ubuntu-latest fallback", "", comment)
    found = [w for w in ("ubuntu-latest", "linux-general", "ARC") if w in stripped]
    if "same resolution as" in stripped:
        found.append("same resolution as (このリポの job に他 repo と同じ解決は無い)")
    return found


def _docker_jobs(path: Path) -> list[str]:
    jobs = yaml.safe_load(path.read_text(encoding="utf-8")).get("jobs", {})
    return [
        name
        for name, job in jobs.items()
        if any("docker " in str(step.get("run", "")) for step in job.get("steps", []) or [])
    ]


def test_claim_detector_flags_pin_claims_only():
    assert _contradicting_claims("keep ubuntu-latest, same constraint")
    assert _contradicting_claims("ubuntu-latest 固定のままにする")
    assert _contradicting_claims("linux-general (ARC self-hosted) には docker socket が無い")
    assert _contradicting_claims("follow the org runner var, same resolution as python-test.yml")
    assert not _contradicting_claims("there is no ubuntu-latest fallback.")
    assert not _contradicting_claims("follow vars.GATE_RUNNER as-is")


def test_docker_jobs_runs_on_matches_comment():
    # docker を使う job は ci.yml の docker-build と vuln-scan.yml の trivy-image。検出できなければ空振り。
    found = {(p.name, j) for p in WORKFLOWS for j in _docker_jobs(p)}
    assert found == {("ci.yml", "docker-build"), ("vuln-scan.yml", "trivy-image")}, found

    for path in WORKFLOWS:
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        for name in _docker_jobs(path):
            assert jobs[name]["runs-on"] == GATE_RUNNER_EXPR, f"{path.name}:{name} の runs-on"


def test_every_runs_on_uses_gate_runner_and_comment_agrees():
    checked = 0
    for path in WORKFLOWS:
        for lineno, value, comment in _runs_on_entries(path):
            checked += 1
            where = f"{path.name}:{lineno}"
            assert value == GATE_RUNNER_EXPR, f"{where}: runs-on は {GATE_RUNNER_EXPR} のみ (got {value!r})"
            bad = _contradicting_claims(comment)
            assert not bad, f"{where}: runs-on は {GATE_RUNNER_EXPR} なのに、直前のコメントが矛盾する語を含む: {bad}"
    assert checked, "runs-on が 1 件も見つからない (テストが空振り)"


def test_readme_does_not_claim_github_hosted_only():
    text = README.read_text(encoding="utf-8")
    assert not re.search(r"GitHub-hosted\s+runners?\s+only", text, re.IGNORECASE)
    assert "GitHub-hosted ランナーだけ" not in text
    assert not re.search(r"no\s+self-hosted\s+runner", text, re.IGNORECASE)
    assert "GATE_RUNNER" in text, "README が runs-on の実態 (vars.GATE_RUNNER) に触れていない"
