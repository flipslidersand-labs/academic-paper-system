"""Shared helpers for paper collector scripts.

Provides:
  - download_pdf   : stream a PDF URL into a temp file (avoid full-content memory)
  - ingest_pdf     : call submit_and_wait and surface server detail on HTTP error
  - run_collect    : canonical ingest loop — counts, summary print, JSON write, exit
  - add_common_args / format_date_range : shared CLI flags and date-range display
  - write_summary  : single writer for the summary JSON (workflow contract)
  - ingest_downloaded : download_pdf + ingest_pdf with shared metadata assembly
"""

import argparse
import contextlib
import email.utils
import ipaddress
import json
import math
import re
import socket
import sys
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
from cli_utils import iso_date
from ingest_client import submit_and_wait

from academic_paper.config import get_settings

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_ALLOWED_SCHEMES = {"http", "https"}
_ALLOWED_PDF_CONTENT_TYPES = {"application/pdf", "application/x-pdf"}
_PDF_MAGIC = b"%PDF-"
_MAX_REDIRECTS = 5
RETRY_AFTER_MAX = 30.0  # cap on honoring a Retry-After header (seconds)


def parse_retry_after(value: str | None, default: float = 15.0, max_wait: float = RETRY_AFTER_MAX) -> float:
    """Seconds to wait for a Retry-After header: integer seconds or HTTP-date, clamped to [0, max_wait].

    Missing / unparseable / non-finite values yield `default` (also clamped), so a bad header never
    aborts a collector and a huge one never stalls a cron job (#819).
    """
    wait = default
    if value is not None:
        try:
            parsed = float(value)
        except ValueError:
            try:
                dt = email.utils.parsedate_to_datetime(value)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                parsed = (dt - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError):
                parsed = default
        wait = parsed if math.isfinite(parsed) else default
    return max(0.0, min(wait, max_wait))


# IPv6 ranges that ipaddress reports as is_global although their low 32 bits carry the IPv4
# address a translator delivers the packet to: the NAT64 well-known prefix (RFC 6052),
# IPv4-translated (RFC 7915) and the deprecated IPv4-compatible form (RFC 4291).
_IPV4_IN_LOW_32_BITS = tuple(ipaddress.ip_network(net) for net in ("64:ff9b::/96", "::ffff:0:0:0/96", "::/96"))


def _embedded_ipv4(addr) -> ipaddress.IPv4Address | None:
    """Return the IPv4 address carried inside IPv6 *addr*, or None when there is none."""
    if addr.version != 6:
        return None
    if addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    if any(addr in net for net in _IPV4_IN_LOW_32_BITS):
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return None


def _is_public(addr) -> bool:
    """True when *addr*, and the IPv4 address embedded in it if any, is globally routable."""
    # ipaddress reports multicast (224.0.0.0/4, ff00::/8) as is_global, so refuse it explicitly (#1073).
    if not addr.is_global or addr.is_multicast:
        return False
    # An IPv6 form that wraps an IPv4 address reaches that IPv4 host, so it is only as public as
    # the address it wraps. ipaddress does not unwrap the ranges above, and whether it unwraps
    # IPv4-mapped for is_multicast depends on the Python patch release, so unwrap here (#892).
    embedded = _embedded_ipv4(addr)
    return embedded is None or _is_public(embedded)


def _resolve_safe(host: str, port: int) -> list:
    """Resolve *host* and return only the globally-routable addrinfo results.

    Raise ValueError when the host doesn't resolve or resolves to nothing
    but private/loopback/link-local/multicast addresses (e.g. the 169.254.169.254
    cloud metadata endpoint). *port* must match the port that will actually
    be connected to, so the returned addrinfo tuples are directly reusable
    by ``_pin_resolution`` for the real connection (#278) instead of
    triggering a second, independent DNS lookup that a DNS-rebinding attack
    could answer differently.
    """
    try:
        addrinfos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host {host!r}: {exc}") from exc
    safe = [info for info in addrinfos if _is_public(ipaddress.ip_address(info[4][0]))]
    if not safe:
        raise ValueError(f"Refusing to fetch URL resolving to non-public address(es): {host}")
    return safe


def assert_safe_url(url: str) -> None:
    """Raise ValueError if *url* is not a safe http(s) URL to fetch (SSRF guard).

    Third-party indexes (e.g. OpenAlex) return arbitrary externally-supplied
    URLs. Reject anything but http(s), and reject hosts that resolve to a
    private, loopback, link-local, or otherwise non-public address (e.g. the
    169.254.169.254 cloud metadata endpoint) so a malicious record can't make
    the collector reach into internal infrastructure.

    This only performs the one-off check used by tests and callers that
    don't need the pinned-connection guarantee; ``download_pdf`` re-validates
    every hop itself (including redirects) via ``_resolve_safe``.
    """
    host, _port = _split_safe_url(url)
    _resolve_safe(host, _port)


def _split_safe_url(url: str) -> tuple[str, int]:
    """Validate scheme/host and return (host, port) for *url*, or raise ValueError.

    *host* is the name the HTTP client will look up, not the one written in the URL: httpx
    IDNA-encodes a non-ASCII host before resolving it, so validating and pinning the Unicode
    form would check one name while the connection resolves another, unpinned (#892).
    """
    parts = urlsplit(url)
    if parts.scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"Refusing to fetch URL with disallowed scheme {parts.scheme!r}: {url}")
    try:
        host = httpx.URL(url).raw_host.decode("ascii")
    except httpx.InvalidURL as exc:
        raise ValueError(f"Refusing to fetch URL the HTTP client cannot parse ({exc}): {url}") from exc
    if not host:
        raise ValueError(f"Refusing to fetch URL with no host: {url}")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return host, port


# Guards the process-wide socket.getaddrinfo patch: only one pin may be active at a
# time. A nested or concurrent entry raises instead of silently cross-polluting (#314).
_pin_lock = threading.Lock()


@contextlib.contextmanager
def _pin_resolution(host: str, addrinfos: list):
    """Force ``socket.getaddrinfo(host, ...)`` to return the already-validated
    *addrinfos* for the duration of the block.

    Without this, the SSRF check in ``_resolve_safe`` and the actual TCP
    connect made by the HTTP client perform two independent DNS lookups; a
    malicious domain with a short TTL can answer the first with a public IP
    and the second with a private one (DNS rebinding, #278). Pinning makes
    both steps consume the exact same resolution.

    Collector scripts process papers strictly sequentially in a single
    thread (see ``run_collect``), so process-wide monkeypatching here is
    safe; this must not be used from concurrent/async code paths. That
    contract is enforced: a nested or concurrent entry raises RuntimeError (#314).

    A lookup for *host* on a port other than the validated one is refused
    (RuntimeError) rather than answered with the wrong addresses (#314).
    """
    if not _pin_lock.acquire(blocking=False):
        raise RuntimeError("_pin_resolution is already active; nested/concurrent use is not supported")
    real_getaddrinfo = socket.getaddrinfo
    pinned_ports = {int(info[4][1]) for info in addrinfos}

    def _patched(node, *args, **kwargs):
        if node == host:
            port = args[0] if args else kwargs.get("port")
            try:
                port_ok = port is not None and int(port) in pinned_ports
            except (TypeError, ValueError):
                port_ok = False
            if not port_ok:
                raise RuntimeError(f"getaddrinfo({host!r}, port={port!r}) does not match the pinned resolution")
            return addrinfos
        return real_getaddrinfo(node, *args, **kwargs)

    socket.getaddrinfo = _patched
    try:
        yield
    finally:
        socket.getaddrinfo = real_getaddrinfo
        _pin_lock.release()


@contextlib.contextmanager
def download_pdf(client: httpx.Client, url: str, timeout: int = 60, max_mb: int | None = None):
    """Stream a PDF from *url* using *client* into a named temp file.

    Yields the temp-file path.  The file is deleted on exit.
    Raises ValueError when the URL (or any redirect hop) fails the SSRF
    safety check, when more than ``_MAX_REDIRECTS`` redirects occur, when
    the response content-type is not exactly "application/pdf" or
    "application/x-pdf" (falling back to the URL ending in ".pdf" only when
    the content-type doesn't match), when the downloaded body doesn't start
    with the "%PDF-" magic number (guards against a server that spoofs the
    content-type header) or is empty (0 bytes), or when the cumulative downloaded size exceeds
    *max_mb* (defaults to ``get_settings().max_upload_mb``, the same limit the
    server enforces on ``/papers/ingest``), aborting the stream immediately
    to avoid exhausting disk on an oversized or unbounded response.

    Redirects are followed manually (``follow_redirects=False``) so each
    hop is re-validated against the SSRF guard before being fetched —
    httpx's built-in redirect following never re-checks a Location header,
    which previously let a third-party API's URL redirect straight past the
    guard into internal infrastructure (#278).

    *client* must be created with ``trust_env=False``; a client that honours
    the environment is rejected (ValueError), because a proxy would resolve the
    host itself and bypass ``_pin_resolution`` / ``_resolve_safe`` (#857, #864).
    Trade-off: ``trust_env=False`` also ignores SSL_CERT_FILE / SSL_CERT_DIR and
    ``~/.netrc``, so in an environment relying on a corporate CA bundle via those
    variables, TLS verification of the PDF host can fail (#864).

    The ``trust_env`` check is the only thing verified: a client built with
    ``trust_env=False`` but an explicit ``proxy=``, ``mounts=`` or ``transport=``
    still passes it, and its requests would then be resolved by the proxy
    rather than by ``_pin_resolution``. The caller must therefore build the
    client with none of those. The only caller is ``ingest_downloaded``, which
    uses a bare ``httpx.Client(trust_env=False)`` (#879).
    """
    if client.trust_env:
        raise ValueError("download_pdf requires an httpx.Client created with trust_env=False")
    max_bytes = (max_mb if max_mb is not None else get_settings().max_upload_mb) * 1024 * 1024
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        current_url = url
        for _hop in range(_MAX_REDIRECTS + 1):
            host, port = _split_safe_url(current_url)
            addrinfos = _resolve_safe(host, port)
            with _pin_resolution(host, addrinfos):
                with client.stream("GET", current_url, timeout=timeout, follow_redirects=False) as resp:
                    if getattr(resp, "is_redirect", False):
                        location = resp.headers.get("location")
                        if not location:
                            raise ValueError(f"Redirect response missing Location header: {current_url}")
                        current_url = urljoin(current_url, location)
                        continue
                    resp.raise_for_status()
                    ct = resp.headers.get("content-type", "").lower()
                    ct_base = ct.split(";")[0].strip()
                    if ct_base not in _ALLOWED_PDF_CONTENT_TYPES and not current_url.lower().endswith(".pdf"):
                        raise ValueError(f"Not a PDF (content-type: {ct})")
                    written = 0
                    checked_magic = False
                    with open(tmp_path, "wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            if not checked_magic:
                                checked_magic = True
                                if not chunk.startswith(_PDF_MAGIC):
                                    raise ValueError(f"Not a PDF (missing %PDF- magic number): {current_url}")
                            written += len(chunk)
                            if written > max_bytes:
                                raise ValueError(
                                    f"PDF exceeds max size ({max_bytes // (1024 * 1024)} MB): {current_url}"
                                )
                            fh.write(chunk)
                    if not checked_magic:
                        # 0-byte body: iter_bytes yielded nothing, so the magic check above never ran (#936).
                        raise ValueError(f"Not a PDF (empty body): {current_url}")
                    yield tmp_path
                    return
        raise ValueError(f"Too many redirects (>{_MAX_REDIRECTS}) fetching {url}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def ingest_pdf(
    client: httpx.Client,
    api_url: str,
    file_name: str,
    tmp_path: str,
    metadata: dict,
    poll_timeout: int = 300,
) -> dict:
    """Read *tmp_path* and submit it via submit_and_wait.

    On HTTP error, extracts ``{"detail": ...}`` from the response body so the
    error message shown in cron logs is the server reason, not just the status.
    """
    try:
        with open(tmp_path, "rb") as fh:
            return submit_and_wait(client, api_url, file_name, fh, metadata, poll_timeout=poll_timeout)
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text[:200])
        except Exception:
            detail = exc.response.text[:200]
        raise RuntimeError(f"HTTP {exc.response.status_code}: {detail}") from exc


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Register the CLI flags shared by every collector script."""
    parser.add_argument(
        "--api-url",
        default="http://localhost:8020",
        help="academic-paper-system API base URL (default: http://localhost:8020)",
    )
    parser.add_argument(
        "--poll-timeout",
        type=int,
        default=300,
        metavar="SEC",
        help="Max seconds to wait for each ingest job to finish (default: 300)",
    )
    parser.add_argument(
        "--summary-file",
        default=None,
        help="Write run summary JSON to this path (optional)",
    )
    parser.add_argument(
        "--from-date",
        type=iso_date,
        default="",
        metavar="YYYY-MM-DD",
        help="Only include papers published on or after this date (inclusive)",
    )
    parser.add_argument(
        "--until-date",
        type=iso_date,
        default="",
        metavar="YYYY-MM-DD",
        help="Only include papers published on or before this date (inclusive)",
    )


def format_date_range(from_date: str, until_date: str) -> str:
    """Return ``" [from → until]"`` for log lines, or ``""`` when neither is set."""
    if from_date or until_date:
        return f" [{from_date or '*'} → {until_date or '*'}]"
    return ""


def write_summary(
    path: str | None,
    *,
    fetched: int,
    counts: dict[str, int] | None = None,
    detail: list[dict] | None = None,
    fetch_error: str | None = None,
) -> None:
    """Write the run-summary JSON read by the workflows; no-op when *path* is None."""
    if not path:
        return
    payload: dict = {
        **(counts if counts is not None else {"ingested": 0, "duplicate": 0, "failed": 0}),
        "fetched": fetched,
        "detail": detail if detail is not None else [],
    }
    if fetch_error is not None:
        payload["fetch_error"] = fetch_error
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def ingest_downloaded(
    client: httpx.Client,
    api_url: str,
    *,
    pdf_url: str,
    file_name: str,
    title: str,
    authors: list,
    categories: list,
    published_date: str | None,
    source: str,
    pdf_timeout: int = 60,
    poll_timeout: int = 300,
    pre_ingest=None,
) -> dict:
    """Download *pdf_url* and ingest it with the standard metadata shape.

    ``authors``/``categories`` are JSON-encoded, a missing ``published_date``
    becomes ``""`` and *source* is attached. ``pre_ingest(tmp_path)``, when
    given, runs after download and before the ingest call (e.g. arXiv ID check).
    """
    # The PDF host is untrusted: fetch it with a dedicated client that ignores
    # HTTP(S)_PROXY / ALL_PROXY. Through a proxy the proxy resolves the host
    # itself, so _pin_resolution / _resolve_safe would not protect the fetch
    # (#857). The shared *client* (ingest API) keeps its default proxy handling.
    # The client is only needed while download_pdf fetches, so close it as soon
    # as the file is on disk; the ExitStack keeps the temp file alive (#864).
    with contextlib.ExitStack() as stack:
        with httpx.Client(trust_env=False) as download_client:
            tmp_path = stack.enter_context(download_pdf(download_client, pdf_url, pdf_timeout))
        if pre_ingest is not None:
            pre_ingest(tmp_path)
        return ingest_pdf(
            client,
            api_url,
            file_name,
            tmp_path,
            {
                "title": title,
                "authors": json.dumps(authors),
                "categories": json.dumps(categories),
                "published_date": published_date or "",
                "source": source,
            },
            poll_timeout,
        )


def run_collect(
    source_label: str,
    papers: list[dict],
    ingest_fn,
    summary_file: str | None,
    *,
    fetch_error: str | None = None,
    label_keys: tuple[str, ...] = (),
) -> None:
    """Run the ingest loop for *papers* and handle summary / exit-code.

    ``ingest_fn(client, paper) -> dict`` must return a dict containing at
    minimum ``"status"`` (``"ingested"`` or ``"duplicate"``) and ``"label"``
    (string used for per-paper log output).  Any additional keys are stored
    verbatim in the detail list inside the summary JSON.

    When ``ingest_fn`` raises, the failure log labels the paper with the first
    non-empty value among *label_keys* (cut to 16 chars), or ``"?"`` when none
    matches.  Each collector passes its own ID keys.

    Exits with code 1 when any paper failed.
    """
    counts: dict[str, int] = {"ingested": 0, "duplicate": 0, "failed": 0}
    detail: list[dict] = []

    with httpx.Client() as client:
        for paper in papers:
            try:
                result = ingest_fn(client, paper)
                label = result.pop("label", "?")
                status = result["status"]
                counts[status] = counts.get(status, 0) + 1
                tag = "OK  " if status == "ingested" else "SKIP"
                title = _one_line((paper.get("title") or "")[:50] if isinstance(paper, dict) else "")
                print(f"  {tag} [{_one_line(label)}] {title}")
                detail.append({"label": label, "status": status, **result})
            except Exception as exc:
                label = _paper_label(paper, label_keys)
                counts["failed"] += 1
                print(f"  ERR  [{_one_line(label)}] {_one_line(exc)}", file=sys.stderr)
                detail.append({"label": label, "status": "failed", "error": str(exc)})

    tag_lower = source_label.lower().replace(" ", "-")
    print(f"\n## {source_label} Summary")
    print(f"- Found    : {len(papers)}")
    print(f"- Ingested : {counts['ingested']}")
    print(f"- Duplicate: {counts['duplicate']}")
    print(f"- Failed   : {counts['failed']}")

    if summary_file:
        write_summary(summary_file, fetched=len(papers), counts=counts, detail=detail, fetch_error=fetch_error)
        print(f"[{tag_lower}] summary written to {summary_file}")

    if counts["failed"] > 0:
        sys.exit(1)


def _one_line(value: object) -> str:
    """Strip control chars (incl. newlines/ESC) so externally sourced text cannot forge or inject log lines (#233)."""
    return _CONTROL_CHARS_RE.sub(" ", str(value))


def _paper_label(paper: dict, label_keys: tuple[str, ...]) -> str:
    """Best-effort identifier for a paper dict, used in error logs.

    Looks only at *label_keys* (in order); the caller owns the source-specific key names.
    """
    for key in label_keys:
        val = paper.get(key)
        if val:
            return str(val)[:16]
    return "?"
