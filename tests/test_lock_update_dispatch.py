"""lock-update.yml が作る PR でも、lock を検査するワークフローが走ること。

lock-update は GITHUB_TOKEN で PR を作るため、各ワークフローの pull_request は起動しない
(PR #1094 では CI・License Check が action_required のまま止まった)。pull_request で
requirements.lock を検査するワークフローは workflow_dispatch を持ち、lock-update から
`gh workflow run` で起動されていなければならない。
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def _on(data: dict) -> dict:
    # PyYAML は `on:` を真偽値 True のキーとして読む。
    on = data.get("on", data.get(True)) or {}
    if isinstance(on, str):
        on = [on]
    return on if isinstance(on, dict) else dict.fromkeys(on)


def _checks_lock_on_pull_request(on: dict) -> bool:
    if "pull_request" not in on:
        return False
    paths = (on["pull_request"] or {}).get("paths")
    return paths is None or any("requirements" in p for p in paths)


def _lock_checking_workflows() -> list[str]:
    names = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        if path.name == "lock-update.yml":
            continue
        on = _on(yaml.safe_load(path.read_text(encoding="utf-8")))
        if _checks_lock_on_pull_request(on):
            names.append(path.name)
    return names


def _dispatched_by_lock_update() -> set[str]:
    text = (WORKFLOWS / "lock-update.yml").read_text(encoding="utf-8")
    # PR のブランチを起動すること(--ref "$BRANCH")。--ref main などに変わると PR の lock を検査しない。
    loop = re.search(r"for wf in ([^;]+); do\s+gh workflow run \"\$wf\" --ref \"\$BRANCH\"", text)
    names = set(loop.group(1).split()) if loop else set()
    names |= set(re.findall(r"gh workflow run ([\w.-]+\.yml) --ref \"\$BRANCH\"", text))
    return names


def test_lock_checking_workflows_are_found():
    assert {"ci.yml", "license-check.yml", "vuln-scan.yml"} <= set(_lock_checking_workflows())


def test_lock_checking_workflows_accept_workflow_dispatch():
    missing = [
        name
        for name in _lock_checking_workflows()
        if "workflow_dispatch" not in _on(yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8")))
    ]
    assert missing == []


def test_lock_update_dispatches_every_lock_checking_workflow():
    assert set(_lock_checking_workflows()) - _dispatched_by_lock_update() == set()


def test_lock_update_dispatch_loop_tries_every_workflow():
    # set -e の下で 1 本目の起動が失敗しても、残りを起動してから失敗を返すこと。
    text = (WORKFLOWS / "lock-update.yml").read_text(encoding="utf-8")
    assert re.search(r'gh workflow run "\$wf" --ref "\$BRANCH" \|\| \{[^}]*rc=1; \}', text)
    assert 'exit "$rc"' in text


def test_vuln_scan_failure_issue_is_filed_only_for_main():
    # lock-update が PR ブランチで起動した Vuln Scan の失敗を「main で失敗」として起票しないこと。
    data = yaml.safe_load((WORKFLOWS / "vuln-scan.yml").read_text(encoding="utf-8"))
    cond = data["jobs"]["notify-failure"]["if"]
    assert "github.ref == 'refs/heads/main'" in cond
