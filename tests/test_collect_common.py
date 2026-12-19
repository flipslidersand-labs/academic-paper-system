"""Tests for scripts/_collect_common.py helpers."""

import argparse
import contextlib
import ipaddress
import json
import socket
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

# scripts/ is added to sys.path in tests/conftest.py (#272).
from _collect_common import (  # noqa: E402
    _paper_label,
    _pin_lock,
    add_common_args,
    assert_safe_url,
    download_pdf,
    format_date_range,
    ingest_downloaded,
    ingest_pdf,
    run_collect,
    write_summary,
)

# Hosts the tests below use; they resolve to _STUB_PUBLIC_IP instead of hitting real DNS (#879).
_STUB_HOSTS = frozenset({"example.com", "example.org", "arxiv.org"})
_STUB_PUBLIC_IP = "8.8.8.8"  # globally routable, so it passes _resolve_safe's is_global filter


@pytest.fixture(autouse=True)
def _offline_dns_and_pin_lock_guard(monkeypatch):
    """Keep this module independent of real DNS and detect a leaked ``_pin_lock`` (#879).

    * ``socket.getaddrinfo`` is replaced for the whole module: the hosts in
      ``_STUB_HOSTS`` resolve to a public address, IP literals go to the real
      implementation (numeric parsing only, no DNS, so loopback / metadata
      literals are still refused by the real ``is_global`` filter), and any
      other name raises ``gaierror``, so an unexpected lookup fails loudly
      instead of silently using the network.
    * After each test ``_pin_lock`` must be free. A leaked lock makes every
      later ``_pin_resolution`` fail with "already active", so report the
      leaking test here. The lock is deliberately not force-released: a
      generator finalised later would otherwise release a lock another test holds.
    """
    real_getaddrinfo = socket.getaddrinfo

    def _stub_getaddrinfo(host, port, *args, **kwargs):
        if host in _STUB_HOSTS:
            return real_getaddrinfo(_STUB_PUBLIC_IP, port, *args, **kwargs)
        try:
            ipaddress.ip_address(host)
        except (TypeError, ValueError):
            raise socket.gaierror(socket.EAI_NONAME, f"unexpected real DNS lookup in test: {host!r}") from None
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _stub_getaddrinfo)
    yield
    assert not _pin_lock.locked(), "_pin_lock was left held by this test (leaked download_pdf / _pin_resolution)"


# ---------------------------------------------------------------------------
# download_pdf
# ---------------------------------------------------------------------------


def _mock_stream_response(content: bytes, content_type: str = "application/pdf"):
    """Return a mock that behaves like httpx streaming context manager."""

    class _FakeStreamResp:
        headers = {"content-type": content_type}

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size=65536):
            yield content

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            return _FakeStreamResp()

    return _FakeClient()


# ---------------------------------------------------------------------------
# assert_safe_url / SSRF guard (#230)
# ---------------------------------------------------------------------------


def test_assert_safe_url_rejects_non_http_scheme():
    with pytest.raises(ValueError, match="disallowed scheme"):
        assert_safe_url("file:///etc/passwd")


def test_assert_safe_url_rejects_loopback_host():
    with pytest.raises(ValueError, match="non-public address"):
        assert_safe_url("http://127.0.0.1/paper.pdf")


def test_assert_safe_url_rejects_cloud_metadata_ip():
    with pytest.raises(ValueError, match="non-public address"):
        assert_safe_url("http://169.254.169.254/latest/meta-data/")


def test_assert_safe_url_rejects_private_ip():
    with pytest.raises(ValueError, match="non-public address"):
        assert_safe_url("http://10.0.0.5/paper.pdf")


def test_assert_safe_url_allows_public_host():
    assert_safe_url("https://arxiv.org/pdf/2001.00001.pdf")


def test_download_pdf_rejects_unsafe_url_before_streaming():
    """download_pdf must refuse an SSRF-unsafe URL without ever calling client.stream."""

    class _ExplodingClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            raise AssertionError("client.stream() must not be called for an unsafe URL")

    with pytest.raises(ValueError, match="non-public address"):
        with download_pdf(_ExplodingClient(), "http://169.254.169.254/latest/meta-data/") as _:
            pass


def test_download_pdf_writes_tempfile():
    client = _mock_stream_response(b"%PDF-test")
    with download_pdf(client, "http://example.com/paper.pdf") as path:
        assert Path(path).exists()
        assert Path(path).read_bytes() == b"%PDF-test"
    assert not Path(path).exists()


def test_download_pdf_raises_on_non_pdf_content_type():
    client = _mock_stream_response(b"not a pdf", "text/html")
    with pytest.raises(ValueError, match="Not a PDF"):
        with download_pdf(client, "http://example.com/some-page") as _:
            pass


def test_download_pdf_allows_pdf_url_extension_without_content_type():
    """URL ending in .pdf is accepted even when content-type is octet-stream."""
    client = _mock_stream_response(b"%PDF-1.4", "application/octet-stream")
    with download_pdf(client, "http://example.com/paper.pdf") as path:
        assert Path(path).read_bytes() == b"%PDF-1.4"


def test_download_pdf_rejects_content_type_with_pdf_as_substring():
    """A spoofed content-type merely containing 'pdf' (e.g. text/pdfxml) must not
    pass on substring matching alone (#275)."""
    client = _mock_stream_response(b"<html>not a pdf</html>", "text/pdfxml")
    with pytest.raises(ValueError, match="Not a PDF"):
        with download_pdf(client, "http://example.com/some-page") as _:
            pass


def test_download_pdf_rejects_body_without_pdf_magic_number():
    """Even when Content-Type is spoofed as application/pdf and the URL ends in
    .pdf, a body that doesn't start with the %PDF- magic number is rejected (#275)."""
    client = _mock_stream_response(b"<html>fake pdf</html>", "application/pdf")
    with pytest.raises(ValueError, match="magic number"):
        with download_pdf(client, "http://example.com/paper.pdf") as _:
            pass


def test_download_pdf_rejects_empty_body(tmp_path, monkeypatch):
    """A 200 response with Content-Type application/pdf and a 0-byte body yields no
    chunk from iter_bytes, so the %PDF- check inside the loop never ran. It must be
    rejected with a clear message and leave no temp file behind (#936)."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    class _EmptyBodyResp:
        headers = {"content-type": "application/pdf"}

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size=65536):
            return iter(())

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            return _EmptyBodyResp()

    with pytest.raises(ValueError, match="empty body"):
        with download_pdf(_FakeClient(), "http://example.com/paper.pdf") as _:
            pytest.fail("download_pdf must not yield a path for an empty body")
    assert list(tmp_path.iterdir()) == []


def test_download_pdf_raises_when_size_exceeds_limit():
    """Streaming aborts as soon as cumulative bytes exceed max_mb, without buffering the rest."""

    class _FakeOversizedResp:
        headers = {"content-type": "application/pdf"}

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size=65536):
            # Each chunk is 1 MB; limit below is 1 MB so the 2nd chunk trips it.
            # First chunk starts with the PDF magic number so it passes that check.
            yield b"%PDF-" + b"x" * (1024 * 1024 - 5)
            for _ in range(4):
                yield b"x" * (1024 * 1024)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            return _FakeOversizedResp()

    client = _FakeClient()
    with pytest.raises(ValueError, match="exceeds max size"):
        with download_pdf(client, "http://example.com/huge.pdf", max_mb=1) as _:
            pass


def test_download_pdf_cleanup_on_exception():
    """Temp file is deleted even when an exception occurs inside the with block."""

    class _FailStream:
        headers = {"content-type": "application/pdf"}

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size=65536):
            yield b"%PDF-"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    class _FailClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            return _FailStream()

    client = _FailClient()
    saved_path = None
    with pytest.raises(RuntimeError):
        with download_pdf(client, "http://example.com/p.pdf") as path:
            saved_path = path
            raise RuntimeError("deliberate")
    assert saved_path is not None
    assert not Path(saved_path).exists()


# ---------------------------------------------------------------------------
# download_pdf redirect handling (#278: httpx follow_redirects=True never
# re-validated the Location header against the SSRF guard)
# ---------------------------------------------------------------------------


def _fake_redirect_resp(location: str | None):
    """A 3xx response; ``location=None`` omits the Location header entirely."""

    class _FakeRedirectResp:
        is_redirect = True
        headers = {} if location is None else {"location": location}

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size=65536):
            return iter(())

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    return _FakeRedirectResp()


def _fake_final_resp(content: bytes, content_type: str = "application/pdf"):
    class _FakeFinalResp:
        is_redirect = False
        headers = {"content-type": content_type}

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size=65536):
            yield content

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    return _FakeFinalResp()


def test_download_pdf_rejects_redirect_to_unsafe_host():
    """A redirect Location pointing at cloud metadata must be rejected before it is fetched (#278)."""

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            assert url == "http://example.com/redirect"
            return _fake_redirect_resp("http://169.254.169.254/latest/meta-data/")

    with pytest.raises(ValueError, match="non-public address"):
        with download_pdf(_FakeClient(), "http://example.com/redirect") as _:
            pass


def test_download_pdf_follows_safe_redirect_to_final_pdf():
    """A redirect to another public host is followed and re-validated per hop (#278)."""

    calls = []

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            calls.append(url)
            if url == "http://example.com/redirect":
                return _fake_redirect_resp("http://example.org/final.pdf")
            return _fake_final_resp(b"%PDF-final")

    with download_pdf(_FakeClient(), "http://example.com/redirect") as path:
        assert Path(path).read_bytes() == b"%PDF-final"
    assert calls == ["http://example.com/redirect", "http://example.org/final.pdf"]


def test_download_pdf_rejects_redirect_without_location(tmp_path, monkeypatch):
    """A 3xx with no Location header is rejected, not followed, and leaves no temp file."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    calls = []

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            calls.append(url)
            return _fake_redirect_resp(None)

    with pytest.raises(ValueError, match="missing Location"):
        with download_pdf(_FakeClient(), "http://example.com/redirect") as _:
            pytest.fail("download_pdf must not yield a path for a Location-less redirect")
    assert calls == ["http://example.com/redirect"]
    assert list(tmp_path.iterdir()) == []


def test_download_pdf_rejects_redirect_with_empty_location(tmp_path, monkeypatch):
    """A 3xx with an empty ``Location:`` value is rejected the same way as a missing one."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    calls = []

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            calls.append(url)
            return _fake_redirect_resp("")

    with pytest.raises(ValueError, match="missing Location"):
        with download_pdf(_FakeClient(), "http://example.com/redirect") as _:
            pytest.fail("download_pdf must not yield a path for an empty-Location redirect")
    assert calls == ["http://example.com/redirect"]
    assert list(tmp_path.iterdir()) == []


def test_download_pdf_raises_on_too_many_redirects():
    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            return _fake_redirect_resp("http://example.com/redirect")

    with pytest.raises(ValueError, match="Too many redirects"):
        with download_pdf(_FakeClient(), "http://example.com/redirect") as _:
            pass


# ---------------------------------------------------------------------------
# DNS rebinding: the resolution used for the SSRF check must be the exact
# resolution used for the connection (#278)
# ---------------------------------------------------------------------------


def test_pin_resolution_forces_getaddrinfo_to_validated_result():
    import socket

    from _collect_common import _pin_resolution

    real_getaddrinfo = socket.getaddrinfo
    fake_addrinfos = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.1", 443))]
    with _pin_resolution("example.com", fake_addrinfos):
        # Even though example.com really resolves elsewhere, the pin must win.
        assert socket.getaddrinfo("example.com", 443) == fake_addrinfos
        # A different host must still resolve normally (pin is host-scoped).
        assert socket.getaddrinfo is not real_getaddrinfo
    # Pin must not leak past the context manager.
    assert socket.getaddrinfo is real_getaddrinfo


def test_pin_resolution_rejects_nested_use_and_releases_afterwards():
    """#314: a second pin while one is active raises, and the state is restored."""
    import socket

    from _collect_common import _pin_resolution

    real_getaddrinfo = socket.getaddrinfo
    ai = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.1", 443))]
    with _pin_resolution("a.example", ai):
        patched = socket.getaddrinfo
        with pytest.raises(RuntimeError, match="already active"):
            with _pin_resolution("b.example", ai):
                pass
        # The failed inner entry must not have disturbed the outer pin.
        assert socket.getaddrinfo is patched
    assert socket.getaddrinfo is real_getaddrinfo
    # Lock released: a fresh pin works again.
    with _pin_resolution("a.example", ai):
        pass


def test_pin_resolution_rejects_mismatched_port():
    """#314: the pinned addrinfos are only valid for the validated port."""
    import socket

    from _collect_common import _pin_resolution

    ai = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.1", 443))]
    with _pin_resolution("example.com", ai):
        assert socket.getaddrinfo("example.com", 443) == ai
        assert socket.getaddrinfo("example.com", "443") == ai
        assert socket.getaddrinfo("example.com", port=443) == ai
        with pytest.raises(RuntimeError, match="pinned"):
            socket.getaddrinfo("example.com", 8080)
        with pytest.raises(RuntimeError, match="pinned"):
            socket.getaddrinfo("example.com", None)


def test_pin_resolution_rejects_non_numeric_port():
    """#833: a non-numeric port ('abc') is refused as a mismatch, not a ValueError leak."""
    import socket

    from _collect_common import _pin_resolution

    ai = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.1", 443))]
    with _pin_resolution("example.com", ai):
        with pytest.raises(RuntimeError, match="pinned"):
            socket.getaddrinfo("example.com", "abc")
        with pytest.raises(RuntimeError, match="pinned"):
            socket.getaddrinfo("example.com", port=[443])  # TypeError path


def test_pin_resolution_delegates_other_hosts_to_real_getaddrinfo(monkeypatch):
    """#833: the pin is host-scoped; other hosts go to the original getaddrinfo."""
    import socket

    from _collect_common import _pin_resolution

    calls = []
    other = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.51.100.7", 80))]

    def fake_real(node, *args, **kwargs):
        calls.append((node, args, kwargs))
        return other

    monkeypatch.setattr(socket, "getaddrinfo", fake_real)
    ai = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.1", 443))]
    with _pin_resolution("example.com", ai):
        assert socket.getaddrinfo("other.example", 80, type=socket.SOCK_STREAM) == other
        assert calls == [("other.example", (80,), {"type": socket.SOCK_STREAM})]
    assert socket.getaddrinfo is fake_real


def test_resolve_safe_raises_value_error_on_dns_failure(monkeypatch):
    """#833: DNS failure (gaierror) is surfaced as ValueError, never a raw gaierror."""
    import socket

    from _collect_common import _resolve_safe

    def boom(*args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", boom)
    with pytest.raises(ValueError, match="Could not resolve host 'nx.example'"):
        _resolve_safe("nx.example", 443)
    with pytest.raises(ValueError, match="Could not resolve host"):
        assert_safe_url("https://nx.example/paper.pdf")


def test_resolve_safe_rejects_only_non_global_and_filters_mixed(monkeypatch):
    """#833: all-private results are refused; mixed results keep only global addrs."""
    import socket

    from _collect_common import _resolve_safe

    def ai(ip):
        return (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))

    private_only = [ai("10.0.0.5"), ai("127.0.0.1"), ai("169.254.169.254")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: private_only)
    with pytest.raises(ValueError, match="non-public address"):
        _resolve_safe("internal.example", 443)

    mixed = [ai("10.0.0.5"), ai("203.0.113.1".replace("203.0.113.1", "8.8.8.8"))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: mixed)
    assert _resolve_safe("mixed.example", 443) == [ai("8.8.8.8")]


def _addrinfo(ip):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sockaddr = (ip, 443, 0, 0) if family == socket.AF_INET6 else (ip, 443)
    return (family, socket.SOCK_STREAM, 6, "", sockaddr)


@pytest.mark.parametrize(
    "ip",
    [
        "::1",
        "::ffff:127.0.0.1",
        "100.64.0.1",
        "0.0.0.0",
        # Multicast is is_global=True in ipaddress, so the guard must refuse it explicitly.
        "224.0.0.1",
        "ff02::1",
        "::ffff:224.0.0.1",
        "fe80::1%lo",
    ],
)
def test_resolve_safe_rejects_non_global_address_forms(monkeypatch, ip):
    """#1073: IPv6 loopback, IPv4-mapped, CGNAT, unspecified, multicast and scoped link-local are refused."""
    from _collect_common import _resolve_safe

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [_addrinfo(ip)])
    with pytest.raises(ValueError, match="non-public address"):
        _resolve_safe("internal.example", 443)


@pytest.mark.parametrize(
    "ip",
    [
        "::127.0.0.1",  # IPv4-compatible (::/96) -> 127.0.0.1
        "::ffff:0:127.0.0.1",  # IPv4-translated (::ffff:0:0:0/96) -> 127.0.0.1
        "64:ff9b::7f00:1",  # NAT64 well-known prefix (64:ff9b::/96) -> 127.0.0.1
        "64:ff9b::a9fe:a9fe",  # NAT64 -> 169.254.169.254 (cloud metadata)
        "64:ff9b::a00:1",  # NAT64 -> 10.0.0.1
    ],
)
def test_resolve_safe_rejects_ipv6_embedding_non_public_ipv4(monkeypatch, ip):
    """#892: an IPv6 address embedding a non-public IPv4 one is refused, although ipaddress reports is_global."""
    from _collect_common import _resolve_safe

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [_addrinfo(ip)])
    with pytest.raises(ValueError, match="non-public address"):
        _resolve_safe("internal.example", 443)


@pytest.mark.parametrize(
    "ip",
    [
        "::ffff:93.184.216.34",  # IPv4-mapped public address
        "64:ff9b::5db8:d822",  # NAT64 -> 93.184.216.34; behind DNS64 every IPv4-only host resolves like this
    ],
)
def test_resolve_safe_allows_ipv6_embedding_public_ipv4(monkeypatch, ip):
    """#892: the embedded-IPv4 check must not over-block; a public embedded address is returned unchanged."""
    from _collect_common import _resolve_safe

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [_addrinfo(ip)])
    assert _resolve_safe("dns64.example", 443) == [_addrinfo(ip)]


def test_resolve_safe_mixed_public_and_non_global_keeps_only_public(monkeypatch):
    """#1073: a response mixing public and non-global addresses returns only the public ones."""
    from _collect_common import _resolve_safe

    public = [_addrinfo("93.184.216.34"), _addrinfo("2606:2800:220:1:248:1893:25c8:1946")]
    bad = [_addrinfo(ip) for ip in ("::1", "::ffff:127.0.0.1", "100.64.0.1", "0.0.0.0", "fe80::1%lo")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [bad[0], public[0], *bad[1:], public[1]])
    assert _resolve_safe("mixed.example", 443) == public


def test_resolve_safe_allows_public_ipv6(monkeypatch):
    """#1073: a globally routable IPv6 address passes the guard."""
    from _collect_common import _resolve_safe

    v6 = [_addrinfo("2606:2800:220:1:248:1893:25c8:1946")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: v6)
    assert _resolve_safe("v6.example", 443) == v6


def test_download_pdf_pins_resolution_during_fetch():
    """download_pdf must pin socket.getaddrinfo so the client's own connect
    can't re-resolve a rebinding domain to a different (private) address."""
    import socket

    seen_during_stream = {}

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            # Simulate the HTTP client's own DNS resolution happening inside stream().
            seen_during_stream["addrinfo"] = socket.getaddrinfo("example.com", 80, type=socket.SOCK_STREAM)
            return _fake_final_resp(b"%PDF-ok")

    with download_pdf(_FakeClient(), "http://example.com/paper.pdf") as _:
        pass

    for _family, _type, _proto, _canon, sockaddr in seen_during_stream["addrinfo"]:
        assert ipaddress_is_global(sockaddr[0])


def ipaddress_is_global(ip: str) -> bool:
    import ipaddress

    return ipaddress.ip_address(ip).is_global


# ---------------------------------------------------------------------------
# #892: the host that is validated and pinned must be the name httpx resolves.
# httpx IDNA-encodes a non-ASCII host before the lookup, while
# urlsplit().hostname keeps it in Unicode, so the two can name different things.
# ---------------------------------------------------------------------------


def _closed_loopback_port() -> int:
    """A loopback TCP port with no listener (bound, then closed), so a connect is refused at once."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_download_pdf_validates_the_name_httpx_resolves_for_idn_host(monkeypatch):
    """#892: with a real httpx client, the name vetted by _resolve_safe is the one httpx looks up.

    ``faß.example`` is the sharp case: the stdlib resolver maps it to ``fass.example`` while
    httpx connects to ``xn--fa-hia.example``. Vetting the Unicode host therefore vets another
    domain, and httpx's own lookup misses the pin and reaches the resolver unvalidated.
    """
    port = _closed_loopback_port()
    url = f"http://faß.example:{port}/p.pdf"
    connect_name = httpx.URL(url).raw_host.decode("ascii")  # the name httpx hands to the resolver
    validated = []
    unpinned_lookups = []

    def _recording_resolve_safe(host, checked_port):
        # Validation "passes", and the connection is aimed at the closed port.
        validated.append((host, checked_port))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    def _recording_resolver(node, *args, **kwargs):
        # The resolver _pin_resolution falls through to for any name it did not pin.
        unpinned_lookups.append(node)
        raise socket.gaierror(socket.EAI_NONAME, f"lookup escaped the pin: {node!r}")

    monkeypatch.setattr("_collect_common._resolve_safe", _recording_resolve_safe)
    monkeypatch.setattr(socket, "getaddrinfo", _recording_resolver)

    with httpx.Client(trust_env=False) as client:
        # A refused connection and a failed lookup both surface as ConnectError, so the
        # assertion below is what tells a pinned connect from an escaped lookup.
        with pytest.raises(httpx.ConnectError):
            with download_pdf(client, url):
                pytest.fail("nothing listens on the port, so no PDF can be yielded")

    assert {"validated": validated, "unpinned_lookups": unpinned_lookups} == {
        "validated": [(connect_name, port)],
        "unpinned_lookups": [],
    }


def test_download_pdf_pins_the_name_httpx_resolves_on_idn_redirect_hop(monkeypatch):
    """#892: a redirect hop to an IDN host is validated and pinned under the name httpx resolves.

    ``test_download_pdf_pins_resolution_during_fetch`` hard-codes the name its fake client looks
    up; this one derives it from the URL the way httpx does, so a mismatch cannot hide.
    """
    public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))]
    resolver_calls = []
    streamed = []
    in_stream = {}

    def _recording_resolver(node, *args, **kwargs):
        resolver_calls.append(node)
        return list(public)

    monkeypatch.setattr(socket, "getaddrinfo", _recording_resolver)

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            streamed.append(url)
            if len(streamed) == 1:
                return _fake_redirect_resp("http://bücher.example/next.pdf")
            # The lookup httpx makes on connect: the IDNA-encoded raw_host, not urlsplit().hostname.
            name = httpx.URL(url).raw_host.decode("ascii")
            in_stream["name"] = name
            in_stream["addrinfo"] = socket.getaddrinfo(name, 80, type=socket.SOCK_STREAM)
            return _fake_final_resp(b"%PDF-ok")

    with download_pdf(_FakeClient(), "http://example.com/start") as path:
        assert Path(path).read_bytes() == b"%PDF-ok"

    # One validating lookup per hop, the second under httpx's name. The lookup made inside
    # stream() is answered by the pin, so a third call never reaches the resolver.
    assert resolver_calls == ["example.com", "xn--bcher-kva.example"]
    assert in_stream == {"name": "xn--bcher-kva.example", "addrinfo": public}


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/a.pdf",
        "http://EXAMPLE.com/a.pdf",
        "http://example.com./a.pdf",
        "http://bücher.example/a.pdf",
        "http://faß.example/a.pdf",
        "http://xn--bcher-kva.example/a.pdf",
        "http://93.184.216.34/a.pdf",
        "http://[2606:2800:220:1:248:1893:25c8:1946]/a.pdf",
    ],
    ids=["ascii", "uppercase", "trailing-dot", "idn-umlaut", "idn-eszett", "punycode", "ipv4-literal", "ipv6-literal"],
)
def test_split_safe_url_host_is_the_name_httpx_resolves(url):
    """#892 invariant: _split_safe_url returns exactly the host string httpx resolves on connect."""
    from _collect_common import _split_safe_url

    assert _split_safe_url(url)[0] == httpx.URL(url).raw_host.decode("ascii")


@pytest.mark.parametrize(
    ("url", "port"),
    [
        ("http://example.com/a.pdf", 80),
        ("https://example.com/a.pdf", 443),
        ("http://example.com:8080/a.pdf", 8080),
        ("https://example.com:8443/a.pdf", 8443),
        ("https://bücher.example/a.pdf", 443),
        ("http://bücher.example:8080/a.pdf", 8080),
        ("http://[2606:2800:220:1:248:1893:25c8:1946]:8080/a.pdf", 8080),
    ],
)
def test_split_safe_url_port_defaults_are_unchanged(url, port):
    """#892: the port stays the scheme default (http 80, https 443) unless the URL names one."""
    from _collect_common import _split_safe_url

    assert _split_safe_url(url)[1] == port


def test_download_pdf_host_idna_cannot_encode_is_value_error(monkeypatch):
    """#892: a host IDNA cannot encode ends in ValueError (httpx.InvalidURL must not leak) and is never fetched."""
    url = "http://" + "ü" * 64 + ".example/p.pdf"  # one 64-character label, over the 63-octet limit

    def _stdlib_like_resolver(node, *args, **kwargs):
        # socket.getaddrinfo IDNA-encodes a str name before any lookup, which is where an
        # over-long label fails (UnicodeError, a ValueError). Do the same without real DNS.
        node.encode("idna")
        raise socket.gaierror(socket.EAI_NONAME, f"unexpected lookup in test: {node!r}")

    monkeypatch.setattr(socket, "getaddrinfo", _stdlib_like_resolver)

    class _FakeClient:
        trust_env = False

        def stream(self, method, url, **kwargs):
            pytest.fail("a host that cannot be encoded must be refused before any request")

    with pytest.raises(ValueError):
        with download_pdf(_FakeClient(), url):
            pytest.fail("download_pdf must not yield a path for a host that cannot be encoded")


# ---------------------------------------------------------------------------
# ingest_pdf
# ---------------------------------------------------------------------------


def test_ingest_pdf_calls_submit_and_wait(tmp_path):
    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    mock_client = MagicMock()
    with patch("_collect_common.submit_and_wait", return_value={"status": "ingested"}) as mock_saw:
        result = ingest_pdf(mock_client, "http://api/", "test.pdf", str(pdf), {}, poll_timeout=60)
    mock_saw.assert_called_once()
    assert result["status"] == "ingested"


def test_ingest_pdf_surfaces_server_detail_on_http_error(tmp_path):
    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    mock_client = MagicMock()

    # Build a realistic HTTPStatusError
    req = httpx.Request("POST", "http://api/papers/ingest")
    resp = httpx.Response(400, json={"detail": "invalid authors"}, request=req)
    http_err = httpx.HTTPStatusError("400", request=req, response=resp)

    with patch("_collect_common.submit_and_wait", side_effect=http_err):
        with pytest.raises(RuntimeError, match="invalid authors"):
            ingest_pdf(mock_client, "http://api/", "test.pdf", str(pdf), {})


def test_ingest_pdf_falls_back_to_text_when_no_json(tmp_path):
    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    mock_client = MagicMock()

    req = httpx.Request("POST", "http://api/papers/ingest")
    resp = httpx.Response(500, text="Internal Server Error", request=req)
    http_err = httpx.HTTPStatusError("500", request=req, response=resp)

    with patch("_collect_common.submit_and_wait", side_effect=http_err):
        with pytest.raises(RuntimeError, match="HTTP 500"):
            ingest_pdf(mock_client, "http://api/", "test.pdf", str(pdf), {})


# ---------------------------------------------------------------------------
# run_collect
# ---------------------------------------------------------------------------


def test_run_collect_counts_and_prints(capsys):
    papers = [{"title": "Paper A"}, {"title": "Paper B"}]

    def _ingest(client, paper):
        return {"status": "ingested", "label": paper["title"][:7], "paper_id": 1}

    with patch("_collect_common.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__ = lambda s: s
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        run_collect("Test", papers, _ingest, None)

    out = capsys.readouterr().out
    assert "Ingested : 2" in out
    assert "Failed   : 0" in out


def test_run_collect_exits_1_on_failure(tmp_path):
    papers = [{"title": "Bad"}]

    def _fail(client, paper):
        raise RuntimeError("download failed")

    with patch("_collect_common.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__ = lambda s: s
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        with pytest.raises(SystemExit) as exc_info:
            run_collect("Test", papers, _fail, None)
    assert exc_info.value.code == 1


def test_run_collect_writes_summary_file(tmp_path):
    summary = tmp_path / "summary.json"
    papers = [{"title": "P1", "arxiv_id": "2001.00001"}]

    def _ingest(client, paper):
        return {"status": "duplicate", "label": "2001.00001"}

    with patch("_collect_common.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__ = lambda s: s
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        run_collect("Test", papers, _ingest, str(summary))

    data = json.loads(summary.read_text())
    assert data["duplicate"] == 1
    assert data["fetched"] == 1
    assert data["detail"][0]["status"] == "duplicate"


def test_run_collect_includes_fetch_error_in_summary(tmp_path):
    summary = tmp_path / "summary.json"

    with patch("_collect_common.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__ = lambda s: s
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        run_collect("Test", [], lambda c, p: {}, str(summary), fetch_error="timeout")

    data = json.loads(summary.read_text())
    assert data["fetch_error"] == "timeout"


# ---------------------------------------------------------------------------
# _paper_label
# ---------------------------------------------------------------------------


def test_paper_label_prefers_first_key():
    assert _paper_label({"k1": "2001.12345", "k2": "other"}, ("k1", "k2")) == "2001.12345"


def test_paper_label_falls_back_to_next_key():
    assert _paper_label({"k2": "W123"}, ("k1", "k2")) == "W123"


def test_paper_label_unknown():
    assert _paper_label({}, ("k1",)) == "?"


def test_paper_label_ignores_keys_not_given():
    assert _paper_label({"arxiv_id": "2001.12345", "id": "x"}, ()) == "?"


def test_paper_label_truncates_to_16_chars():
    assert _paper_label({"k": "0123456789abcdefXYZ"}, ("k",)) == "0123456789abcdef"


# ---------------------------------------------------------------------------
# add_common_args / format_date_range / write_summary / ingest_downloaded (#525)
# ---------------------------------------------------------------------------


def test_add_common_args_defaults():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args([])
    assert args.api_url == "http://localhost:8020"
    assert args.poll_timeout == 300
    assert args.summary_file is None
    assert args.from_date == ""
    assert args.until_date == ""


def test_add_common_args_parses_values_and_validates_dates():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args(
        ["--api-url", "http://x:1", "--poll-timeout", "5", "--summary-file", "s.json",
         "--from-date", "2025-01-02", "--until-date", "2025-02-03"]
    )  # fmt: skip
    assert (args.api_url, args.poll_timeout, args.summary_file) == ("http://x:1", 5, "s.json")
    assert (args.from_date, args.until_date) == ("2025-01-02", "2025-02-03")
    with pytest.raises(SystemExit):
        parser.parse_args(["--from-date", "not-a-date"])


def test_format_date_range():
    assert format_date_range("", "") == ""
    assert format_date_range("2025-01-01", "") == " [2025-01-01 → *]"
    assert format_date_range("", "2025-02-01") == " [* → 2025-02-01]"


def test_write_summary_path_none_is_noop(tmp_path):
    write_summary(None, fetched=3)
    assert list(tmp_path.iterdir()) == []


def test_write_summary_defaults_when_counts_omitted(tmp_path):
    out = tmp_path / "s.json"
    write_summary(str(out), fetched=0)
    assert json.loads(out.read_text()) == {"ingested": 0, "duplicate": 0, "failed": 0, "fetched": 0, "detail": []}


def test_write_summary_with_fetch_error(tmp_path):
    out = tmp_path / "s.json"
    write_summary(str(out), fetched=0, fetch_error="boom")
    data = json.loads(out.read_text())
    assert data["fetch_error"] == "boom"
    assert data["fetched"] == 0


def test_write_summary_with_counts_and_detail_no_fetch_error_key(tmp_path):
    out = tmp_path / "s.json"
    counts = {"ingested": 1, "duplicate": 0, "failed": 1}
    detail = [{"label": "a", "status": "ingested"}]
    write_summary(str(out), fetched=2, counts=counts, detail=detail)
    data = json.loads(out.read_text())
    assert data == {**counts, "fetched": 2, "detail": detail}


def test_ingest_downloaded_builds_metadata_and_calls_pre_ingest():
    seen = {}

    def _pre(tmp_path):
        seen["pre"] = tmp_path

    # download_pdf builds its own proxy-ignoring client (#857); stub it out so
    # no real network access happens.
    @contextlib.contextmanager
    def _fake_download(client, url, timeout=60, max_mb=None):
        yield "/tmp/fake.pdf"

    with (
        patch("_collect_common.download_pdf", _fake_download),
        patch("_collect_common.ingest_pdf", return_value={"status": "ingested"}) as mock_ingest,
    ):
        result = ingest_downloaded(
            MagicMock(),
            "http://api",
            pdf_url="https://example.com/a.pdf",
            file_name="a.pdf",
            title="T",
            authors=["A", "B"],
            categories=["c"],
            published_date=None,
            source="arxiv",
            poll_timeout=7,
            pre_ingest=_pre,
        )
    assert result == {"status": "ingested"}
    assert seen["pre"].endswith(".pdf")
    args = mock_ingest.call_args.args
    assert args[1:3] == ("http://api", "a.pdf")
    assert args[4] == {
        "title": "T",
        "authors": json.dumps(["A", "B"]),
        "categories": json.dumps(["c"]),
        "published_date": "",
        "source": "arxiv",
    }
    assert args[5] == 7


# ---------------------------------------------------------------- parse_retry_after (#819)


def test_parse_retry_after_integer_seconds():
    from _collect_common import parse_retry_after

    assert parse_retry_after("7") == 7


def test_parse_retry_after_missing_or_garbage_uses_default():
    from _collect_common import parse_retry_after

    assert parse_retry_after(None, default=15) == 15
    assert parse_retry_after("soon", default=15) == 15
    assert parse_retry_after("nan", default=15) == 15
    assert parse_retry_after("-5", default=15) == 0


def test_parse_retry_after_caps_large_values():
    from _collect_common import parse_retry_after

    assert parse_retry_after("86400", max_wait=30) == 30
    assert parse_retry_after("inf", default=15, max_wait=30) == 15


def test_parse_retry_after_http_date():
    import email.utils
    from datetime import UTC, datetime, timedelta

    from _collect_common import parse_retry_after

    future = email.utils.format_datetime(datetime.now(UTC) + timedelta(seconds=20), usegmt=True)
    assert 0 < parse_retry_after(future) <= 20
    far = email.utils.format_datetime(datetime.now(UTC) + timedelta(days=2), usegmt=True)
    assert parse_retry_after(far, max_wait=30) == 30
    past = email.utils.format_datetime(datetime.now(UTC) - timedelta(hours=1), usegmt=True)
    assert parse_retry_after(past) == 0


def test_ingest_downloaded_pdf_client_ignores_proxy_env(monkeypatch):
    """#857: with HTTPS_PROXY set, the client used for download_pdf must not route
    through the proxy (trust_env=False), otherwise _pin_resolution is bypassed
    because the proxy resolves the target host itself. The API client is untouched."""
    import _collect_common

    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")

    seen = {}

    @contextlib.contextmanager
    def _fake_download(client, url, timeout=60, max_mb=None):
        seen["dl_client"] = client
        yield "/tmp/unused.pdf"

    monkeypatch.setattr(_collect_common, "download_pdf", _fake_download)
    monkeypatch.setattr(_collect_common, "ingest_pdf", lambda client, *a, **k: {"status": "ingested"})

    api_client = MagicMock()
    ingest_downloaded(
        api_client,
        "http://api.invalid",
        pdf_url="https://example.com/p.pdf",
        file_name="p.pdf",
        title="t",
        authors=[],
        categories=[],
        published_date=None,
        source="test",
    )

    dl_client = seen["dl_client"]
    assert dl_client is not api_client
    assert isinstance(dl_client, httpx.Client)
    assert dl_client.trust_env is False
    assert not dl_client._mounts  # no proxy transport mounted from env


# ---------------------------------------------------------------- #864 minors


def test_download_pdf_rejects_trust_env_client():
    """#864-2: the SSRF guard assumes a trust_env=False client; refuse anything else."""
    with httpx.Client(trust_env=True) as env_client:
        with pytest.raises(ValueError, match="trust_env=False"):
            with download_pdf(env_client, "https://example.com/a.pdf"):
                pass


def _set_proxy_env(monkeypatch, proxy_url):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, proxy_url)
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")


def _ingest_kwargs(url):
    return {
        "pdf_url": url,
        "file_name": "p.pdf",
        "title": "t",
        "authors": [],
        "categories": [],
        "published_date": None,
        "source": "test",
    }


def test_ingest_downloaded_loopback_rejected_by_resolve_safe_with_proxy_env(monkeypatch):
    """#864-3: with proxy env vars set, a loopback PDF URL is still refused by the
    SSRF guard (``_resolve_safe``, before any connection is made).

    This only covers the guard. It does NOT show that the client ignores the proxy
    env: a proxy-using client would be rejected here too. That is checked by
    ``test_ingest_downloaded_real_download_pdf_bypasses_proxy_and_uses_pin`` (#879)."""
    _set_proxy_env(monkeypatch, "http://127.0.0.1:9")
    with patch("_collect_common.ingest_pdf") as mock_ingest:
        with pytest.raises(ValueError, match="non-public"):
            ingest_downloaded(MagicMock(), "http://api.invalid", **_ingest_kwargs("http://127.0.0.1:8/a.pdf"))
    mock_ingest.assert_not_called()


def test_ingest_downloaded_real_download_pdf_bypasses_proxy_and_uses_pin(monkeypatch):
    """#864-3/4: real download_pdf + real httpx client. Proxy env points at a dead
    port; the fetch of a validated host must still succeed by connecting to the
    pinned address directly (a proxied request would fail to connect)."""
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    body = b"%PDF-1.4 test"

    class _H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), _H)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _set_proxy_env(monkeypatch, "http://127.0.0.1:9")
        pinned = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]
        monkeypatch.setattr("_collect_common._resolve_safe", lambda host, p: pinned)
        seen = {}

        def _fake_ingest(client, api_url, file_name, path, meta, timeout):
            seen["bytes"] = Path(path).read_bytes()
            return {"status": "ingested"}

        monkeypatch.setattr("_collect_common.ingest_pdf", _fake_ingest)
        result = ingest_downloaded(
            MagicMock(), "http://api.invalid", **_ingest_kwargs(f"http://pdf.example:{port}/a.pdf")
        )
    finally:
        server.shutdown()
        server.server_close()
    assert result == {"status": "ingested"}
    assert seen["bytes"] == body


def test_ingest_downloaded_closes_download_client_before_ingest(monkeypatch):
    """#864-5: the download client is closed once the PDF is on disk, before ingest."""
    import _collect_common

    seen = {}

    @contextlib.contextmanager
    def _fake_download(client, url, timeout=60, max_mb=None):
        seen["client"] = client
        yield "/tmp/unused.pdf"

    def _fake_ingest(client, *a, **k):
        seen["closed_at_ingest"] = seen["client"].is_closed
        return {"status": "ingested"}

    monkeypatch.setattr(_collect_common, "download_pdf", _fake_download)
    monkeypatch.setattr(_collect_common, "ingest_pdf", _fake_ingest)
    ingest_downloaded(MagicMock(), "http://api.invalid", **_ingest_kwargs("https://example.com/p.pdf"))
    assert seen["closed_at_ingest"] is True


# ---------------------------------------------------------------------------
# run_collect: control characters in label / exception text (#233 follow-up)
# ---------------------------------------------------------------------------


def _run_collect_capture(papers, ingest_fn, capsys, **kwargs):
    with patch("_collect_common.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__ = lambda s: s
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        try:
            run_collect("Test", papers, ingest_fn, None, **kwargs)
        except SystemExit:
            pass
    return capsys.readouterr()


def test_run_collect_strips_control_chars_from_label(capsys):
    def _ingest(client, paper):
        return {"status": "ingested", "label": "id1\n  OK   [forged] injected\x1b[31m", "paper_id": 1}

    out = _run_collect_capture([{"title": "t"}], _ingest, capsys).out
    ok_lines = [ln for ln in out.splitlines() if ln.startswith("  OK")]
    assert len(ok_lines) == 1  # the newline in label cannot forge a second OK line
    assert "\x1b" not in out


def test_run_collect_strips_control_chars_from_exception_and_paper_label(capsys):
    def _fail(client, paper):
        raise RuntimeError("boom\n  OK   [forged] injected\r\x1b[2J")

    err = _run_collect_capture(
        [{"arxiv_id": "2401.0001\nX", "title": "t"}], _fail, capsys, label_keys=("arxiv_id",)
    ).err
    err_lines = err.splitlines()
    assert len(err_lines) == 1  # exception text and label stay on one line
    assert err_lines[0].startswith("  ERR")
    assert "\x1b" not in err and "\r" not in err


def test_run_collect_failure_label_uses_label_keys(capsys):
    def _fail(client, paper):
        raise RuntimeError("boom")

    paper = {"arxiv_id": "should-not-show", "id": "nor-this", "pmc_id": "1234567", "title": "t"}
    err = _run_collect_capture([paper], _fail, capsys, label_keys=("pmc_id",)).err
    assert "  ERR  [1234567] boom" in err
    assert "should-not-show" not in err and "nor-this" not in err


def test_run_collect_failure_label_respects_key_order_and_16_char_cut(capsys):
    def _fail(client, paper):
        raise RuntimeError("boom")

    paper = {"b": "0123456789abcdefXYZ", "title": "t"}
    err = _run_collect_capture([paper], _fail, capsys, label_keys=("a", "b")).err
    assert "  ERR  [0123456789abcdef] boom" in err


def test_run_collect_failure_label_default_is_question_mark(capsys):
    def _fail(client, paper):
        raise RuntimeError("boom")

    err = _run_collect_capture([{"arxiv_id": "2401.0001", "id": "W1", "title": "t"}], _fail, capsys).err
    assert "  ERR  [?] boom" in err


def test_run_collect_plain_output_unchanged(capsys):
    def _ingest(client, paper):
        return {"status": "ingested", "label": "2401.0001", "paper_id": 1}

    out = _run_collect_capture([{"title": "Plain title"}], _ingest, capsys).out
    assert "  OK   [2401.0001] Plain title" in out


def test_run_collect_summary_detail_keeps_raw_label_and_error(tmp_path):
    """Only the printed lines are sanitized; the summary JSON (detail) keeps the raw values."""
    summary = tmp_path / "summary.json"
    raw_label = "id1\nX\x1b[0m"

    def _ingest(client, paper):
        if paper["n"] == 0:
            return {"status": "ingested", "label": raw_label, "paper_id": 1}
        raise RuntimeError("boom\nX")

    with patch("_collect_common.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__ = lambda s: s
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        with pytest.raises(SystemExit):
            run_collect(
                "Test",
                [{"n": 0, "title": "a"}, {"n": 1, "title": "b", "arxiv_id": "9\n9"}],
                _ingest,
                str(summary),
                label_keys=("arxiv_id",),
            )
    detail = json.loads(summary.read_text())["detail"]
    assert detail[0]["label"] == raw_label
    assert detail[1]["label"] == "9\n9"
    assert detail[1]["error"] == "boom\nX"
