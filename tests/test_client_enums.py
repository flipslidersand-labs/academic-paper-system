"""The accepted mode / sort / limit values live in academic_paper_client; the CLI, MCP and API must agree."""

import re

import pytest

import academic_paper_cli
from academic_paper_client import LIMIT_MAX, LIMIT_MIN, LIST_SORTS, SEARCH_MODES


def _api_params() -> dict[tuple[str, str], dict]:
    from academic_paper.server import create_app

    spec = create_app().openapi()
    return {
        (path, p["name"]): p["schema"]
        for path in ("/search", "/papers")
        for p in spec["paths"][path]["get"]["parameters"]
    }


def test_cli_uses_client_values():
    assert academic_paper_cli.MODES == SEARCH_MODES
    parser = academic_paper_cli.build_parser()
    subparsers = next(a for a in parser._actions if hasattr(a, "choices") and a.choices and "list" in a.choices)
    sort_action = next(a for a in subparsers.choices["list"]._actions if a.dest == "sort")
    assert tuple(sort_action.choices) == LIST_SORTS
    assert academic_paper_cli._valid_setting("limit", LIMIT_MIN)
    assert academic_paper_cli._valid_setting("limit", LIMIT_MAX)
    assert not academic_paper_cli._valid_setting("limit", LIMIT_MIN - 1)
    assert not academic_paper_cli._valid_setting("limit", LIMIT_MAX + 1)


@pytest.mark.anyio
async def test_mcp_literals_match_client_values():
    pytest.importorskip("mcp", reason="install the mcp extra: pip install -e '.[mcp]'")
    from mcp.client import Client

    from academic_paper_mcp.server import build_server, make_client

    async with Client(build_server(make_client("http://paper-api.test", "k"))) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools["search_papers"].input_schema["properties"]["mode"]["enum"]) == set(SEARCH_MODES)
    assert set(tools["list_papers"].input_schema["properties"]["sort"]["enum"]) == set(LIST_SORTS)


def test_api_matches_client_values():
    params = _api_params()
    match = re.fullmatch(r"\^\((.*)\)\$", params[("/search", "mode")]["pattern"])
    assert match is not None
    assert set(match.group(1).split("|")) == set(SEARCH_MODES)
    assert set(params[("/papers", "sort")]["enum"]) == set(LIST_SORTS)
    for key in (("/search", "limit"), ("/papers", "limit")):
        assert (params[key]["minimum"], params[key]["maximum"]) == (LIMIT_MIN, LIMIT_MAX)
