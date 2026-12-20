"""vuln-scan.yml の失敗通知 job の検査 (#954)。

schedule / push の失敗時だけ Issue を起票する。PR では動かさず、issues: write は
その job だけに付け、workflow 全体は contents: read のままにする。
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "vuln-scan.yml"
SCAN_JOBS = {"pip-audit", "trivy-image"}


def _data() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _notify_job() -> dict:
    jobs = _data()["jobs"]
    notify = [j for name, j in jobs.items() if name not in SCAN_JOBS]
    assert len(notify) == 1, "scan job 以外の通知 job がちょうど 1 つ必要"
    return notify[0]


def test_notify_runs_only_on_failure_outside_pull_request():
    # lock-update が PR ブランチへ dispatch した run でも起票しないよう、main に限る。
    cond = " ".join(str(_notify_job()["if"]).split())
    assert cond == "failure() && github.event_name != 'pull_request' && github.ref == 'refs/heads/main'"


def test_notify_needs_both_scan_jobs():
    assert set(_notify_job()["needs"]) == SCAN_JOBS


def test_issues_write_is_job_level_only():
    data = _data()
    assert data["permissions"] == {"contents": "read"}
    for name, job in data["jobs"].items():
        perms = job.get("permissions", {})
        if name in SCAN_JOBS:
            assert "issues" not in perms
    assert _notify_job()["permissions"] == {"contents": "read", "issues": "write"}


def test_notify_comments_on_existing_open_issue_else_creates():
    steps = _notify_job()["steps"]
    script = "\n".join(s.get("run", "") for s in steps)
    assert "gh issue list" in script
    assert "--state open" in script
    assert "gh issue comment" in script
    assert "gh issue create" in script


def test_notify_runner_is_gate_runner():
    assert _notify_job()["runs-on"] == "${{ vars.GATE_RUNNER }}"
