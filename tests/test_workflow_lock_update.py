"""lock-update.yml が依存解決と書き込みトークンを別ジョブに分けていることの検査 (#1036)。

`scripts/update-lock.sh` の pip-compile は、sdist しか無い依存のメタデータを得るためにビルドバックエンドを
実行する (実行するコードは PyPI 由来)。同じジョブに書き込みトークンがあると、そのコードが
`.git/hooks/pre-commit` を仕込み、後の `git commit` 経由で `GH_TOKEN` を読める。
依存解決のジョブは contents: read だけにし、書き込みジョブは lock だけをアーティファクトで受け取る。
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "lock-update.yml"

LOCKS = {"requirements.lock", "requirements-dev.lock"}
# 行頭のコマンドとして実行するものだけを数える (PR 本文の文言中の言及は数えない)。
_UNTRUSTED_RUN = re.compile(r"^\s*(?:scripts/update-lock\.sh|pip-compile|pip\s+install|python3?\s)", re.MULTILINE)
_USES_SHA = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")


def _load() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _runs(job: dict) -> str:
    return "\n".join(str(s.get("run", "")) for s in job["steps"])


def _uses(job: dict, action: str) -> list[dict]:
    return [s for s in job["steps"] if str(s.get("uses", "")).startswith(f"{action}@")]


def _is_write(perms: object) -> bool:
    return isinstance(perms, dict) and any(v == "write" for v in perms.values())


def _resolve_and_publish() -> tuple[tuple[str, dict], tuple[str, dict]]:
    jobs = _load()["jobs"]
    resolve = [(n, j) for n, j in jobs.items() if _UNTRUSTED_RUN.search(_runs(j))]
    assert len(resolve) == 1, "update-lock.sh を実行するジョブが 1 つではない (テストが空振り)"
    publish = [(n, j) for n, j in jobs.items() if "git push" in _runs(j)]
    assert len(publish) == 1, "git push するジョブが 1 つではない (テストが空振り)"
    return resolve[0], publish[0]


def test_resolve_and_publish_are_separate_jobs():
    (resolve_name, _), (publish_name, _) = _resolve_and_publish()
    assert resolve_name != publish_name, "依存解決と push が同じジョブにある"


def test_workflow_level_permissions_grant_no_write():
    perms = _load().get("permissions")
    assert perms is not None, "workflow 直下の permissions が無い (既定の権限が付く)"
    assert not _is_write(perms), f"workflow 直下に write 権限がある: {perms}"


def test_dependency_resolution_job_is_read_only():
    (_, resolve), _ = _resolve_and_publish()
    assert resolve.get("permissions") == {"contents": "read"}, resolve.get("permissions")


def test_write_job_does_not_run_dependency_resolution():
    _, (_, publish) = _resolve_and_publish()
    assert _is_write(publish.get("permissions")), "書き込みジョブに write 権限が無い (テストが空振り)"
    found = _UNTRUSTED_RUN.findall(_runs(publish))
    assert not found, f"書き込みジョブが依存解決・パッケージのインストールを実行している: {found}"
    assert not _uses(publish, "actions/setup-python"), "書き込みジョブで Python を用意している"


def test_write_job_needs_resolve_job():
    (resolve_name, _), (_, publish) = _resolve_and_publish()
    needs = publish.get("needs")
    needs = [needs] if isinstance(needs, str) else (needs or [])
    assert resolve_name in needs


def test_only_lock_files_cross_the_artifact_boundary():
    (_, resolve), (_, publish) = _resolve_and_publish()
    uploads = _uses(resolve, "actions/upload-artifact")
    assert len(uploads) == 1, "依存解決のジョブに upload-artifact が 1 つ無い"
    paths = set(str(uploads[0]["with"]["path"]).split())
    assert paths == LOCKS, f"アーティファクトに lock 以外が含まれる: {paths}"
    assert len(_uses(publish, "actions/download-artifact")) == 1
    # 書き込みジョブが受け取った lock 以外をコミットしない。
    assert "git add requirements.lock requirements-dev.lock" in _runs(publish)


def test_checkouts_do_not_persist_credentials():
    jobs = _load()["jobs"]
    checked = 0
    for name, job in jobs.items():
        for step in _uses(job, "actions/checkout"):
            checked += 1
            assert step.get("with", {}).get("persist-credentials") is False, (
                f"{name}: persist-credentials: false が無い"
            )
    assert checked >= 2, "checkout が 2 つ以上見つからない (テストが空振り)"


def test_every_action_is_sha_pinned():
    jobs = _load()["jobs"]
    for name, job in jobs.items():
        for step in job["steps"]:
            if "uses" in step:
                assert _USES_SHA.match(step["uses"]), f"{name}: SHA 固定でない uses: {step['uses']}"
