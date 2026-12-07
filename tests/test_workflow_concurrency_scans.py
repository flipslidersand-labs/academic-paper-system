"""vuln-scan.yml / license-check.yml の concurrency group 検査 (#951)。

push では group が commit ごとに異なること (github.ref だと main の全コミットが同じ group になり、
連続マージの中間コミットの結果が待機枠から落ちる)、PR は従来どおり PR 番号で束ねて古い run を
取り消すことを確かめる。ci.yml は別 PR (#1017) の担当なので読まない。
"""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
SCAN_WORKFLOWS = ["vuln-scan.yml", "license-check.yml"]


def _concurrency(name: str) -> dict:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return data["concurrency"]


@pytest.mark.parametrize("name", SCAN_WORKFLOWS)
def test_group_is_per_commit_on_push(name):
    group = _concurrency(name)["group"]
    assert "github.sha" in group


@pytest.mark.parametrize("name", SCAN_WORKFLOWS)
def test_group_keeps_pull_request_number(name):
    group = _concurrency(name)["group"]
    assert "github.event.pull_request.number" in group


@pytest.mark.parametrize("name", SCAN_WORKFLOWS)
def test_group_does_not_use_ref(name):
    group = _concurrency(name)["group"]
    assert "github.ref" not in group


@pytest.mark.parametrize("name", SCAN_WORKFLOWS)
def test_cancel_in_progress_only_for_pull_request(name):
    cancel = _concurrency(name)["cancel-in-progress"]
    assert cancel == "${{ github.event_name == 'pull_request' }}"
