"""ci.yml の concurrency group の検査 (#951)。

GitHub の concurrency は同じ group に実行中 1 件と待機中 1 件までしか持てず、
cancel-in-progress が false でも 3 件目が来ると待機中の古い run が取り消される。
main への連続 push で中間コミットの CI 結果が消えないよう、push の group はコミットごとに分ける。
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"

_EXPR = re.compile(r"\$\{\{\s*(.+?)\s*\}\}")

PUSH_CONTEXT = {
    "github.workflow": "CI",
    "github.ref": "refs/heads/main",
    "github.sha": "a" * 40,
    "github.event.pull_request.number": "",
}


def _eval_term(term: str, ctx: dict[str, str]) -> str:
    # `a || b || c` の各項。ctx に無いキーは空文字 (GitHub の未定義プロパティと同じ) として扱う。
    return ctx.get(term.strip(), "")


def _render(template: str, ctx: dict[str, str]) -> str:
    """`${{ a || b }}` だけを解く最小の評価器。最初に空でない項を採る。"""

    def repl(m: re.Match[str]) -> str:
        for term in m.group(1).split("||"):
            value = _eval_term(term, ctx)
            if value:
                return value
        return ""

    return _EXPR.sub(repl, template)


def _group_template() -> str:
    data = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))
    return data["concurrency"]["group"]


def test_render_picks_first_non_empty_term():
    ctx = {"a": "", "b": "B", "c": "C"}
    assert _render("x-${{ a || b || c }}", ctx) == "x-B"
    assert _render("x-${{ a || z }}", ctx) == "x-"


def test_push_runs_have_unique_concurrency_group():
    template = _group_template()
    first = _render(template, PUSH_CONTEXT)
    second = _render(template, {**PUSH_CONTEXT, "github.sha": "b" * 40})
    assert PUSH_CONTEXT["github.sha"] in first, f"push の group にコミット SHA が入っていない: {first}"
    assert first != second, "別コミットの push が同じ group になる (待機中の run が置き換わる)"


def test_pull_request_runs_share_group_per_pr_number():
    template = _group_template()
    pr_ctx = {**PUSH_CONTEXT, "github.ref": "refs/pull/7/merge", "github.event.pull_request.number": "7"}
    first = _render(template, pr_ctx)
    second = _render(template, {**pr_ctx, "github.sha": "c" * 40})
    assert first == second, "同じ PR の run が別 group になる (古い run が取り消されない)"
    assert first.endswith("-7")
    other = _render(template, {**pr_ctx, "github.event.pull_request.number": "8"})
    assert other != first


def test_cancel_in_progress_only_for_pull_request():
    data = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))
    assert data["concurrency"]["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
