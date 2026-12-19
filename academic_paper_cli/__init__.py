"""paper-kb: read-only (GET only) command line client for the academic-paper-system REST API.

The URL and key come from ``PAPER_API_URL`` / ``PAPER_API_KEY``, never from arguments. Stdout carries the
result only, stderr the diagnostics. Request building and error classification live in
``academic_paper_client``; this module adds the ``httpx.Client`` call, exit codes, formats and profiles.
It never imports the MCP SDK, and error text never contains the key, the response body or exception text.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NoReturn

import httpx

from academic_paper_client import (
    LIMIT_MAX,
    LIMIT_MIN,
    LIST_SORTS,
    REQUEST_TIMEOUT,
    SEARCH_MODES,
    ErrorKind,
    Request,
    classify_exception,
    classify_status,
    error_message,
    list_request,
    paper_request,
    resolve_connection,
    search_request,
    stats_request,
    summary_request,
)

# 0 success, 2 bad arguments, 3 auth, 4 not found, 5 unreachable / timeout, 1 anything else.
EXIT_CODES = {
    ErrorKind.AUTH: 3,
    ErrorKind.FORBIDDEN: 3,
    ErrorKind.NOT_FOUND: 4,
    ErrorKind.BAD_REQUEST: 2,
    ErrorKind.UNREACHABLE: 5,
    ErrorKind.TIMEOUT: 5,
    ErrorKind.SERVER: 1,
}

# Precedence: argument > profile (chosen by --profile, else PAPER_PROFILE) > these base defaults.
# ``limit`` is the default of ``search`` only; ``list`` keeps its own default of 20.
BASE_DEFAULTS: dict[str, Any] = {"mode": "nugget", "limit": 5, "format": "json", "max_chars": None}
PROFILES: dict[str, dict[str, Any]] = {
    "agent": {"mode": "nugget", "limit": 5, "format": "json"},
    "pipe": {"mode": "nugget", "limit": 3, "format": "text", "max_chars": 3000},
}
# A user file (see ``profiles_path``) may override these keys, per key, in ``[agent]`` / ``[pipe]`` or add tables.
SETTING_KEYS = tuple(BASE_DEFAULTS)
MODES = SEARCH_MODES
FORMATS = ("json", "text")


class CliError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse echoes the offending value (e.g. "unrecognized arguments: --api-key=..."): print fixed text
        self.exit(2, f"{self.prog}: invalid arguments (see --help)\n")


def _int_at_least(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)  # argparse turns ValueError into a usage error
        if value < minimum:
            raise ValueError(minimum)
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--format", choices=FORMATS, help="output format (default: json)")
    common.add_argument("--max-chars", type=_int_at_least(1), help="text format only: drop whole lines beyond N chars")
    common.add_argument("--profile", help=f"defaults bundle: {', '.join(PROFILES)} (env: PAPER_PROFILE)")

    parser = _Parser(prog="paper-kb", description="Read-only paper API client (env: PAPER_API_URL, PAPER_API_KEY)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("search", parents=[common], help="search the papers")
    p.add_argument("query")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--limit", type=_int_at_least(1))
    p.add_argument("--paper-id", type=_int_at_least(1))
    p.set_defaults(request=lambda a, s: search_request(a.query, s["mode"], s["limit"], a.paper_id))

    for name, make in (("paper", paper_request), ("summary", summary_request)):
        p = sub.add_parser(name, parents=[common], help=f"show the {name} of one paper")
        p.add_argument("id", type=_int_at_least(1))
        p.set_defaults(request=lambda a, s, make=make: make(a.id))

    p = sub.add_parser("stats", parents=[common], help="library statistics")
    p.set_defaults(request=lambda a, s: stats_request())

    p = sub.add_parser("list", parents=[common], help="list papers")
    p.add_argument("--limit", type=_int_at_least(1), default=20)
    p.add_argument("--offset", type=_int_at_least(0), default=0)
    p.add_argument("--author")
    p.add_argument("--category")
    p.add_argument("--sort", choices=LIST_SORTS, default="ingested_at")
    p.set_defaults(request=lambda a, s: list_request(a.limit, a.offset, a.author, a.category, a.sort))
    return parser


def profiles_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "")
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".config"  # XDG: relative means unset
    return base / "paper-kb" / "profiles.toml"


def _valid_setting(key: str, value: Any) -> bool:
    if key in ("limit", "max_chars"):
        low, high = (LIMIT_MIN, LIMIT_MAX) if key == "limit" else (0, None)
        return type(value) is int and value >= low and (high is None or value <= high)
    return value in (MODES if key == "mode" else FORMATS) and isinstance(value, str)


def load_user_profiles() -> dict[str, dict[str, Any]]:
    """The user's profile tables. A missing file is normal (``{}``); anything else wrong exits 2 with fixed text
    that names the path, table and key but never a value (the file is user input; values could be pasted keys)."""
    path = profiles_path()

    def bad(reason: str) -> CliError:
        return CliError(2, f"profiles file {path}: {reason}")

    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError:
        raise bad("invalid TOML") from None
    except (OSError, ValueError):  # unreadable (permissions, a directory) or not UTF-8
        raise bad("cannot be read") from None
    for name, table in data.items():
        if not isinstance(table, dict):
            raise bad(f"{name!r} is not a table")
        for key, value in table.items():
            if key not in SETTING_KEYS:
                raise bad(f"table {name!r}: unknown key {key!r} (allowed: {', '.join(SETTING_KEYS)})")
            if not _valid_setting(key, value):
                raise bad(f"table {name!r}: invalid value for {key}")
    return data


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    name = args.profile or os.environ.get("PAPER_PROFILE") or None
    profiles = PROFILES
    if name is not None:  # the file is read only when a profile is chosen; a user table updates a bundled one per key
        user = load_user_profiles()
        profiles = {n: {**PROFILES.get(n, {}), **user.get(n, {})} for n in (*PROFILES, *user)}
    if name is not None and name not in profiles:
        raise CliError(2, f"unknown profile (known: {', '.join(profiles)})")
    profile = profiles.get(name, {}) if name else {}
    settings = dict(BASE_DEFAULTS)
    for key in settings:
        value = getattr(args, key, None)
        settings[key] = value if value is not None else profile.get(key, BASE_DEFAULTS[key])
    return settings


def fetch(request: Request, what: str, transport: httpx.BaseTransport | None) -> Any:
    base_url, headers = resolve_connection()
    try:
        with httpx.Client(
            base_url=base_url, headers=headers, timeout=REQUEST_TIMEOUT, trust_env=False, transport=transport
        ) as client:
            response = client.get(request.path, params=request.params)
    except httpx.HTTPError as exc:
        kind = classify_exception(exc)
        raise CliError(EXIT_CODES[kind], error_message(what, kind)) from None
    kind = classify_status(response.status_code)
    if kind is not None:
        raise CliError(EXIT_CODES[kind], error_message(what, kind, response.status_code))
    try:
        return response.json()
    except ValueError:
        raise CliError(1, f"{what}: the paper API returned an unreadable response") from None


def _line(*parts: Any) -> str:
    """Join ``parts`` into one line. Paper text is external: non-printable characters (ESC, NUL, newlines, format
    characters, odd spaces) become spaces, so it cannot inject terminal escapes or break one-line-per-item."""
    text = "".join(p if isinstance(p, str) else json.dumps(p, ensure_ascii=False) for p in parts)
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def text_lines(command: str, body: Any) -> list[str]:
    """``[paper_id p.page] text`` per search result; ``key: value`` per field for everything else."""
    if command == "search":
        return [
            _line(
                "[", r["paper_id"], "" if r.get("page_start") is None else f" p.{r['page_start']}", "] ", r["snippet"]
            )
            for r in body["results"]
        ]
    lines = []
    for key, value in (body if isinstance(body, dict) else {"value": body}).items():
        if isinstance(value, list) and value:
            lines.extend(_line(f"{key}[{i}]: ", item) for i, item in enumerate(value))
        else:
            lines.append(_line(f"{key}: ", value))
    return lines


def fit(lines: list[str], max_chars: int | None) -> list[str]:
    """Keep leading lines within ``max_chars`` (newlines included); the first line is always kept whole."""
    if max_chars is None:
        return lines
    kept, used = [], 0
    for line in lines:
        used += len(line) + 1
        if used > max_chars and kept:
            break
        kept.append(line)
    return kept


def main(argv: Sequence[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:  # argparse: 2 on a bad argument, 0 after --help
        return exc.code if isinstance(exc.code, int) else 2
    try:
        settings = resolve_settings(args)
        body = fetch(args.request(args, settings), args.command, transport)
        if settings["format"] == "json":
            print(json.dumps(body, ensure_ascii=False))
            return 0
        lines = text_lines(args.command, body)
        kept = fit(lines, settings["max_chars"])
        if kept:
            print("\n".join(kept))
        if len(kept) < len(lines):
            print(f"paper-kb: --max-chars omitted {len(lines) - len(kept)} of {len(lines)} lines", file=sys.stderr)
        return 0
    except CliError as exc:
        print(f"paper-kb: {exc}", file=sys.stderr)
        return exc.code
    except Exception:  # never show a traceback: it can carry the key or the response body
        print(f"paper-kb: {args.command} failed unexpectedly", file=sys.stderr)
        return 1
