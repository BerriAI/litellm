import asyncio
import socket
import threading
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

import httpx
import pytest

import litellm
from litellm.litellm_core_utils import url_utils
from litellm.constants import REDACTED_HEADER_VALUE
from litellm.litellm_core_utils.url_utils import (
    OutboundDNSResolutionError,
    SSRFError,
    assert_same_origin,
    encode_url_path_segment,
    encode_url_path_segments,
    ensure_api_route,
    is_blocked_ip,
    is_https_url_with_host,
    is_local_host,
    is_loopback_host,
    join_api_base,
    redact_key_params_anywhere,
    redact_key_query,
    redact_key_query_suffix,
    validate_url,
)


@pytest.mark.parametrize(
    ("url", "expected"),
    (
        ("https://example.com/path", True),
        ("http://example.com/path", False),
        ("https:///path", False),
        ("https://[", False),
    ),
)
def test_is_https_url_with_host(url: str, expected: bool) -> None:
    assert is_https_url_with_host(url) is expected


@pytest.mark.parametrize(
    ("host", "local", "loopback"),
    (
        ("localhost", True, True),
        ("LOCALHOST.", True, True),
        ("app.localhost", True, False),
        ("127.0.0.1", True, True),
        ("127.8.9.10", True, True),
        ("[::1]", True, True),
        ("::ffff:127.0.0.1", True, True),
        ("0.0.0.0", True, True),
        ("::", True, True),
        ("10.20.30.40", False, False),
        ("::ffff:10.20.30.40", False, False),
        ("localhost.example.com", False, False),
        ("proxy.example.com", False, False),
        ("", False, False),
    ),
)
def test_is_local_host_and_is_loopback_host(host: str, local: bool, loopback: bool) -> None:
    assert (is_local_host(host), is_loopback_host(host)) == (local, loopback)


@pytest.fixture
def mock_dns_public(monkeypatch):
    """Resolve any hostname to 93.184.216.34 (public)."""

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 80))]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake_getaddrinfo)


@pytest.fixture
def mock_dns_failure(monkeypatch):
    """Make every DNS lookup raise gaierror."""

    def fake_getaddrinfo(host, port, *args, **kwargs):
        raise socket.gaierror("Name or service not known")

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake_getaddrinfo)


class TestIsBlockedIp:
    def test_blocks_private(self):
        assert is_blocked_ip("10.0.0.1") is True

    def test_allows_public(self):
        assert is_blocked_ip("8.8.8.8") is False

    def test_unparseable_is_blocked(self):
        assert is_blocked_ip("not-an-ip") is True

    # Coverage delta picked up by switching to `not ip.is_global` (RFC 6890)
    # over the old hand-maintained CIDR list.
    def test_blocks_cgnat_alibaba_metadata(self):
        """100.100.100.200 is Alibaba Cloud metadata; lives in CGNAT."""
        assert is_blocked_ip("100.100.100.200") is True

    def test_blocks_ietf_protocol_assignments_old_oracle_metadata(self):
        """192.0.0.192 was the legacy Oracle Cloud metadata IP."""
        assert is_blocked_ip("192.0.0.192") is True

    def test_blocks_documentation_ranges(self):
        assert is_blocked_ip("192.0.2.1") is True
        assert is_blocked_ip("198.51.100.1") is True
        assert is_blocked_ip("203.0.113.1") is True

    def test_blocks_multicast(self):
        assert is_blocked_ip("224.0.0.1") is True

    def test_blocks_reserved_future_use(self):
        assert is_blocked_ip("240.0.0.1") is True

    def test_blocks_broadcast(self):
        assert is_blocked_ip("255.255.255.255") is True

    def test_blocks_azure_wire_server(self):
        """168.63.129.16 is globally routable but cloud-internal — explicit exception."""
        assert is_blocked_ip("168.63.129.16") is True

    def test_blocks_aws_ipv6_imds(self):
        """fd00:ec2::254 is AWS's IPv6 IMDS, in IPv6 ULA (fc00::/7)."""
        assert is_blocked_ip("fd00:ec2::254") is True

    def test_blocks_ipv4_mapped_private(self):
        """::ffff:10.0.0.1 must be unwrapped and blocked as 10.0.0.1."""
        assert is_blocked_ip("::ffff:10.0.0.1") is True

    def test_blocks_ipv4_mapped_azure_wire_server(self):
        """::ffff:168.63.129.16 must be unwrapped and blocked via the exception list."""
        assert is_blocked_ip("::ffff:168.63.129.16") is True


class TestEncodeUrlPathSegment:
    def test_encodes_path_delimiters_and_query_markers(self):
        encoded = encode_url_path_segment("../../v1/files?limit=1#frag")

        assert encoded == "..%2F..%2Fv1%2Ffiles%3Flimit%3D1%23frag"

    def test_encodes_path_segments_without_collapsing_valid_model_paths(self):
        encoded = encode_url_path_segments("@cf/meta/model?debug=1")

        assert encoded == "%40cf/meta/model%3Fdebug%3D1"

    @pytest.mark.parametrize("value", ["", ".", "..", None])
    def test_rejects_empty_and_dot_segments(self, value):
        with pytest.raises(ValueError, match=r"resource_id (is required|cannot be a dot path segment)"):
            encode_url_path_segment(value, field_name="resource_id")

    @pytest.mark.parametrize("value", ["../model", "model/../other", "/model"])
    def test_rejects_dot_segments_in_multi_segment_paths(self, value):
        with pytest.raises(ValueError, match=r"model (is required|cannot be a dot path segment)"):
            encode_url_path_segments(value, field_name="model")


class TestValidateUrl:
    def test_blocks_loopback(self):
        with pytest.raises(SSRFError):
            validate_url("http://127.0.0.1/test")

    def test_blocks_imds(self):
        with pytest.raises(SSRFError):
            validate_url("http://169.254.169.254/latest/meta-data/")

    def test_blocks_rfc1918_class_a(self):
        with pytest.raises(SSRFError):
            validate_url("http://10.0.1.5:8080/v1/completions")

    def test_blocks_rfc1918_class_b(self):
        with pytest.raises(SSRFError):
            validate_url("http://172.16.0.1/")

    def test_blocks_rfc1918_class_c(self):
        with pytest.raises(SSRFError):
            validate_url("http://192.168.1.1/")

    def test_blocks_file_scheme(self):
        with pytest.raises(SSRFError):
            validate_url("file:///etc/passwd")

    def test_blocks_ftp_scheme(self):
        with pytest.raises(SSRFError):
            validate_url("ftp://internal.host/data")

    def test_blocks_no_hostname(self):
        with pytest.raises(SSRFError):
            validate_url("http:///path")

    def test_allows_public_https(self, mock_dns_public):
        rewritten, host = validate_url("https://example.com/image.png")
        assert host == "example.com"
        assert rewritten == "https://example.com/image.png"

    def test_rewrites_public_http_to_ip(self, mock_dns_public):
        rewritten, host = validate_url("http://example.com/image.png")
        assert host == "example.com"
        assert "example.com" not in rewritten

    def test_preserves_path_and_query(self, mock_dns_public):
        rewritten, host = validate_url("http://example.com/path?key=value")
        assert "/path" in rewritten
        assert "key=value" in rewritten

    def test_dns_failure_raises(self, mock_dns_failure):
        with pytest.raises(OutboundDNSResolutionError, match="DNS resolution failed"):
            validate_url("http://this-domain-does-not-exist-xyz123.invalid/test")

    def test_blocks_localhost_hostname(self, monkeypatch):
        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port or 80))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        with pytest.raises(SSRFError):
            validate_url("http://localhost/")

    @pytest.mark.parametrize(
        ("family", "sockaddr"),
        [
            (socket.AF_INET, ("10.0.0.25", 443)),
            (socket.AF_INET, ("169.254.169.254", 443)),
            (socket.AF_INET6, ("fd00::25", 443, 0, 0)),
        ],
    )
    @pytest.mark.parametrize("validate", [validate_url, url_utils.validate_outbound_url])
    def test_blocked_hostname_error_keeps_the_resolved_address_server_side(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        validate: Callable[[str], tuple[str, ...]],
        family: socket.AddressFamily,
        sockaddr: tuple[str, int] | tuple[str, int, int, int],
    ) -> None:
        monkeypatch.setattr(litellm, "user_url_validation", True)
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
        monkeypatch.setattr(
            url_utils.socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [(family, socket.SOCK_STREAM, 6, "", sockaddr)],
        )

        with caplog.at_level("DEBUG", logger="LiteLLM"), pytest.raises(SSRFError) as blocked:
            validate("https://private-name.example.invalid/document.txt")

        assert str(blocked.value) == (
            "URL targets a blocked address. If this is a legitimate internal service, "
            "add the host to `user_url_allowed_hosts` in general_settings."
        )
        assert f"URL validation blocked resolved address {sockaddr[0]}" in caplog.messages

    def test_blocks_ipv6_loopback(self):
        with pytest.raises(SSRFError):
            validate_url("http://[::1]/")

    def test_https_rewrites_when_ssl_verify_disabled(self, monkeypatch, mock_dns_public):
        monkeypatch.setattr(litellm, "ssl_verify", False)
        rewritten, host = validate_url("https://example.com/image.png")
        assert host == "example.com"
        assert "example.com" not in rewritten  # rewritten to IP

    def test_https_not_rewritten_when_ssl_verify_enabled(self, monkeypatch, mock_dns_public):
        monkeypatch.setattr(litellm, "ssl_verify", True)
        rewritten, host = validate_url("https://example.com/image.png")
        assert rewritten == "https://example.com/image.png"


class TestHostHeaderFormatting:
    """RFC 7230 §5.4: IPv6 literals must be bracketed in the Host header."""

    def test_ipv4_no_port(self, monkeypatch):
        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.2.3.4", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        _, host = validate_url("http://example.com/")
        assert host == "example.com"

    def test_ipv4_with_explicit_nondefault_port(self, monkeypatch):
        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.2.3.4", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        _, host = validate_url("http://example.com:8080/")
        assert host == "example.com:8080"

    def test_ipv4_with_explicit_default_port_strips_port(self, monkeypatch):
        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.2.3.4", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        _, host = validate_url("http://example.com:80/")
        assert host == "example.com"

    def test_ipv6_literal_is_bracketed_with_port(self, monkeypatch):
        """Regression: IPv6 + port produced ambiguous `Host: 2001:db8::1:8080`."""
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["[2001:db8::1]"])

        def fake(host, port, *a, **kw):
            return [
                (
                    socket.AF_INET6,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("2001:db8::1", port, 0, 0),
                )
            ]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        _, host = validate_url("http://[2001:db8::1]:8080/")
        assert host == "[2001:db8::1]:8080"

    def test_ipv6_literal_is_bracketed_without_port(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["[2001:db8::1]"])

        def fake(host, port, *a, **kw):
            return [
                (
                    socket.AF_INET6,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("2001:db8::1", port, 0, 0),
                )
            ]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        _, host = validate_url("http://[2001:db8::1]/")
        assert host == "[2001:db8::1]"


class TestRedirectHostnamePreservation:
    """Relative-location redirects must keep the original hostname, not the
    rewritten IP, so the next hop's Host header still identifies the site."""

    def test_relative_redirect_preserves_hostname_for_next_hop(self, monkeypatch):
        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)

        class FakeResponse:
            def __init__(self, status, location=None):
                self.status_code = status
                self.headers = {"location": location} if location else {}
                self.is_redirect = 300 <= status < 400

        hops = []

        class FakeClient:
            def __init__(self):
                self._n = 0

            def get(self, url, headers=None, follow_redirects=False, **kw):
                hops.append({"url": url, "host": (headers or {}).get("Host")})
                self._n += 1
                if self._n == 1:
                    return FakeResponse(302, "/redirected")
                return FakeResponse(200)

        url_utils.safe_get(FakeClient(), "http://example.com/initial")
        assert len(hops) == 2
        # Both hops must carry the ORIGINAL hostname in the Host header.
        assert hops[0]["host"] == "example.com"
        assert hops[1]["host"] == "example.com"
        # Both outbound URLs go to the resolved IP (rewritten), not the hostname.
        assert "93.184.216.34" in hops[0]["url"]
        assert "93.184.216.34" in hops[1]["url"]
        # The second hop resolved /redirected relative to the original, not the IP.
        assert hops[1]["url"].endswith("/redirected")


class TestValidationMasterSwitch:
    def test_disabled_bypasses_fetch_in_safe_get(self, monkeypatch):
        """When user_url_validation is False, safe_get delegates to client.get without validation."""
        monkeypatch.setattr(litellm, "user_url_validation", False)

        calls = []

        class FakeClient:
            def get(self, url, **kwargs):
                calls.append((url, kwargs))

                class R:
                    is_redirect = False

                return R()

        url_utils.safe_get(FakeClient(), "http://127.0.0.1/internal")
        assert calls and calls[0][0] == "http://127.0.0.1/internal"
        assert calls[0][1].get("follow_redirects") is True

    def test_enabled_still_blocks(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_validation", True)
        with pytest.raises(SSRFError):
            validate_url("http://127.0.0.1/")


class TestHostAllowlist:
    def test_allowlisted_hostname_permits_private_ip(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["internal.corp"])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.5", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        rewritten, host = validate_url("http://internal.corp/path")
        assert host == "internal.corp"
        assert "10.0.1.5" in rewritten

    def test_non_allowlisted_hostname_still_blocked(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["internal.corp"])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.5", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        with pytest.raises(SSRFError):
            validate_url("http://other.corp/")

    def test_allowlist_case_insensitive(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["Internal.Corp"])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.5", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        rewritten, _ = validate_url("http://internal.corp/")
        assert "10.0.1.5" in rewritten

    def test_allowlist_with_port_matches_explicit_port(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["internal.corp:8080"])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.5", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        rewritten, host = validate_url("http://internal.corp:8080/")
        assert host == "internal.corp:8080"
        assert "10.0.1.5" in rewritten

    def test_allowlist_with_port_matches_default_port(self, monkeypatch):
        """Admin entry `host:443` matches `https://host/` (port=None, default 443)."""
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["internal.corp:443"])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.5", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        # Should succeed — no SSRFError raised
        validate_url("https://internal.corp/")

    def test_allowlist_port_specific_does_not_match_other_port(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["internal.corp:8080"])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.5", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        with pytest.raises(SSRFError):
            validate_url("http://internal.corp:9090/")

    def test_allowlist_host_entry_matches_any_port(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["internal.corp"])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.5", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        validate_url("http://internal.corp:9090/")
        validate_url("https://internal.corp:8443/")

    def test_allowlist_permits_loopback(self, monkeypatch):
        """Admin may opt into loopback if they explicitly configure it."""
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["localhost"])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        rewritten, host = validate_url("http://localhost:8080/")
        assert host == "localhost:8080"

    def test_empty_allowlist_retains_default_deny(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
        with pytest.raises(SSRFError):
            validate_url("http://127.0.0.1/")

    def test_allowlist_strips_trailing_dot(self, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["internal.corp."])

        def fake(host, port, *a, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.5", port))]

        monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake)
        validate_url("http://internal.corp/")


class TestProviderUrlDestinationAllowlist:
    def test_host_entry_matches_any_scheme_and_port(self):
        assert url_utils.is_url_destination_allowed_by_host(
            "https://trusted.example/v1/chat/completions",
            ["trusted.example"],
        )
        assert url_utils.is_url_destination_allowed_by_host(
            "http://trusted.example:8080/v1/chat/completions",
            ["trusted.example"],
        )

    def test_origin_entry_matches_scheme_and_default_port(self):
        assert url_utils.is_url_destination_allowed_by_host(
            "https://trusted.example/v1/chat/completions",
            ["https://trusted.example"],
        )
        assert not url_utils.is_url_destination_allowed_by_host(
            "http://trusted.example/v1/chat/completions",
            ["https://trusted.example"],
        )

    def test_port_entry_only_matches_same_effective_port(self):
        assert url_utils.is_url_destination_allowed_by_host(
            "https://trusted.example/v1/chat/completions",
            ["trusted.example:443"],
        )
        assert not url_utils.is_url_destination_allowed_by_host(
            "https://trusted.example:8443/v1/chat/completions",
            ["trusted.example:443"],
        )

    def test_rejects_userinfo_and_invalid_port(self):
        assert not url_utils.is_url_destination_allowed_by_host(
            "https://user:pass@trusted.example/v1/chat/completions",
            ["trusted.example"],
        )
        assert not url_utils.is_url_destination_allowed_by_host(
            "https://trusted.example:99999/v1/chat/completions",
            ["trusted.example"],
        )


# ── assert_same_origin ────────────────────────────────────────────────────────


def test_assert_same_origin_matches_scheme_host_port():
    """A polling URL on the same scheme + host + port as the api_base
    passes — the upstream is trusted; the URL it returned points back at
    the same upstream."""
    assert_same_origin(
        "https://api.example.com/v1/operations/abc",
        "https://api.example.com/v1/generate",
    )


def test_assert_same_origin_treats_default_ports_as_explicit():
    """``https://x/`` and ``https://x:443/`` are the same origin."""
    assert_same_origin("https://api.example.com/poll", "https://api.example.com:443/")
    assert_same_origin("https://api.example.com:443/poll", "https://api.example.com/")
    assert_same_origin("http://api.example.com/poll", "http://api.example.com:80/")


def test_assert_same_origin_rejects_different_host():
    with pytest.raises(SSRFError, match="host"):
        assert_same_origin(
            "https://attacker.example.com/poll",
            "https://api.example.com/generate",
        )


def test_assert_same_origin_rejects_different_scheme():
    with pytest.raises(SSRFError, match="scheme"):
        assert_same_origin("http://api.example.com/poll", "https://api.example.com/generate")


def test_assert_same_origin_rejects_different_port():
    with pytest.raises(SSRFError, match="port"):
        assert_same_origin("https://api.example.com:8443/poll", "https://api.example.com/generate")


def test_assert_same_origin_rejects_non_http_scheme():
    """``file://`` polling URLs are rejected outright — the upstream
    should never return a non-HTTP scheme."""
    with pytest.raises(SSRFError, match="scheme"):
        assert_same_origin("file:///etc/passwd", "https://api.example.com/")


def test_assert_same_origin_case_insensitive_host():
    assert_same_origin("https://API.example.com/poll", "https://api.example.com/generate")


def test_assert_same_origin_error_message_does_not_leak_hostnames():
    """Greptile P2: in the SSRF threat model the caller is the attacker.
    The error message must not echo the operator's expected host or the
    attacker-supplied candidate host back to the caller — only identify
    *which* component mismatched."""
    with pytest.raises(SSRFError) as exc:
        assert_same_origin(
            "https://attacker.example.com:1234/poll",
            "https://api.internal-corp.example/generate",
        )
    detail = str(exc.value)
    assert "attacker.example.com" not in detail
    assert "api.internal-corp.example" not in detail


async def test_async_safe_get_resolves_dns_off_the_event_loop(monkeypatch):
    loop = asyncio.get_running_loop()
    loop_thread = threading.current_thread()
    resolver_threads = []
    resolver_blocked = asyncio.Event()
    loop_ran_while_resolver_blocked = threading.Event()
    released_by_the_loop = []

    def blocking_getaddrinfo(host, port, *args, **kwargs):
        resolver_threads.append(threading.current_thread())
        loop.call_soon_threadsafe(resolver_blocked.set)
        released_by_the_loop.append(loop_ran_while_resolver_blocked.wait(timeout=5))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", blocking_getaddrinfo)

    class FakeClient:
        async def get(self, url, **kwargs):
            return httpx.Response(200, request=httpx.Request("GET", url))

    async def release_resolver_from_the_loop() -> None:
        await resolver_blocked.wait()
        loop_ran_while_resolver_blocked.set()

    releaser = asyncio.create_task(release_resolver_from_the_loop())
    response = await url_utils.async_safe_get(FakeClient(), "https://img.example/a.png")
    await asyncio.wait_for(releaser, timeout=5)

    assert response.status_code == 200
    assert resolver_threads and all(thread is not loop_thread for thread in resolver_threads)
    assert released_by_the_loop and all(released_by_the_loop)


@pytest.mark.parametrize(
    ("api_base", "route", "expected"),
    [
        ("https://gw.test/p/", "v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/p//", "v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/p", "v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/p", "/v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/p/", "/v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/p/v1/messages", "v1/messages", "https://gw.test/p/v1/messages/v1/messages"),
        ("https://api.test/v1/evals/cancel", "cancel", "https://api.test/v1/evals/cancel/cancel"),
        ("http://embeddings", "embeddings", "http://embeddings/embeddings"),
        ("http:/", "v1/files", "http://v1/files"),
        ("https://gw.test/p/?x=1", "v1/messages", "https://gw.test/p?x=1/v1/messages"),
    ],
    ids=(
        "trailing-slash-base",
        "repeated-trailing-slashes",
        "base-without-slash",
        "route-with-leading-slash",
        "slashes-on-both-sides",
        "base-already-ends-in-route",
        "id-equal-to-the-route",
        "host-named-like-the-route",
        "host-stripped-as-a-suffix-leaves-only-the-scheme",
        "slash-before-the-query-matches-the-base-without-it",
    ),
)
def test_join_api_base_always_appends_the_route_after_exactly_one_slash(
    api_base: str, route: str, expected: str
) -> None:
    assert join_api_base(api_base, route) == expected


@pytest.mark.parametrize("api_base", ["https://", "http://", "https:///"])
@pytest.mark.parametrize("route", ["v1/messages", "models/gemini-flash:generateContent"])
@pytest.mark.parametrize("join", [join_api_base, ensure_api_route], ids=["join_api_base", "ensure_api_route"])
def test_a_base_that_is_only_a_scheme_never_turns_the_route_into_the_host(
    api_base: str, route: str, join: Callable[[str, str], str]
) -> None:
    assert urlsplit(join(api_base, route)).netloc == ""


@pytest.mark.parametrize(
    ("api_base", "route", "expected"),
    [
        ("https://gw.test/p/v1/messages", "v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/p/v1/messages/", "/v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/x/listen", "listen", "https://gw.test/x/listen"),
        ("https://gw.test/p/", "v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/p", "/v1/messages", "https://gw.test/p/v1/messages"),
        ("https://gw.test/research", "search", "https://gw.test/research/search"),
        ("http://embeddings", "embeddings", "http://embeddings/embeddings"),
        ("http://embeddings:8080/", "embeddings", "http://embeddings:8080/embeddings"),
        ("http:/", "anthropic/v1/messages", "http://anthropic/v1/messages"),
        ("https://gw.test/p/v1/messages/?beta=true", "v1/messages", "https://gw.test/p/v1/messages?beta=true"),
        ("https://gw.test/p/v1/messages?beta=true", "v1/messages", "https://gw.test/p/v1/messages?beta=true"),
    ],
    ids=(
        "path-already-ends-in-route",
        "path-ends-in-route-before-trailing-slash",
        "last-segment-is-the-route",
        "trailing-slash-base",
        "route-with-leading-slash",
        "path-ends-in-lookalike-suffix",
        "host-named-like-the-route",
        "host-with-port-named-like-the-route",
        "host-stripped-as-a-suffix-leaves-only-the-scheme",
        "route-path-with-a-slash-before-the-query",
        "route-path-before-the-query",
    ),
)
def test_ensure_api_route_appends_the_route_only_when_the_url_path_lacks_it(
    api_base: str, route: str, expected: str
) -> None:
    assert ensure_api_route(api_base, route) == expected


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8080/token",
        "http://[::1]:8080/token",
        "http://[::ffff:127.0.0.1]/token",
        "http://[64:ff9b::a9fe:a9fe]/latest/meta-data/",
        "http://0.0.0.0/token",
        "http://[::]/token",
        "http://localhost/token",
        "http://10.0.0.1/token",
        "http://172.16.0.1/token",
        "http://192.168.1.1/token",
        "http://240.0.0.1/token",
        "http://224.0.0.1/token",
        "file:///etc/passwd",
        "ftp://idp.example.com/token",
        "gopher://127.0.0.1:6379/",
        "http:///token",
        "",
        "http://public.example@127.0.0.1/token",
        "https://user:pass@idp.example.com/token",
    ],
)
def test_validate_outbound_url_blocks_ssrf_vectors(blocked_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])

    def fake_getaddrinfo(host: str, port: int, *args, **kwargs):
        normalized = host.lower().rstrip(".")
        if normalized == "localhost":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]
        return [
            (socket.AF_INET6 if ":" in normalized else socket.AF_INET, socket.SOCK_STREAM, 6, "", (normalized, port))
        ]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(SSRFError):
        url_utils.validate_outbound_url(blocked_url)


def test_validate_outbound_url_blocks_hostname_resolving_to_private_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.20.30.40", port))],
    )
    with pytest.raises(SSRFError):
        url_utils.validate_outbound_url("https://rebind.attacker.example/oauth/token")


def test_validate_outbound_url_allows_public_idp_and_opt_outs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )
    assert url_utils.validate_outbound_url("https://api.notion.com/v1/oauth/token") == ("93.184.216.34",)

    monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["keycloak.internal:8443"])
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))],
    )
    assert (
        url_utils.validate_outbound_url("https://keycloak.internal:8443/realms/main/protocol/openid-connect/token")
        == ()
    )

    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(litellm, "user_url_validation", False)
    assert url_utils.validate_outbound_url("http://169.254.169.254/latest/meta-data/") == ()


@pytest.mark.asyncio
async def test_async_validate_outbound_url_blocks_private_and_allows_public(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    with pytest.raises(SSRFError):
        await url_utils.async_validate_outbound_url("http://169.254.169.254/latest/meta-data/")

    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )
    await url_utils.async_validate_outbound_url("https://login.microsoftonline.com/common/oauth2/v2.0/token")


@pytest.mark.parametrize("bad_url", ["https://" + "a" * 64 + ".example/token", "https://a..b/token"])
def test_malformed_hostname_labels_raise_ssrf_error(monkeypatch: pytest.MonkeyPatch, bad_url: str) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    with pytest.raises(SSRFError):
        url_utils.validate_outbound_url(bad_url)
    with pytest.raises(SSRFError):
        validate_url(bad_url)


@pytest.mark.parametrize(
    ("nat64_ip", "blocked"),
    [
        ("64:ff9b::93.184.216.34", False),  # public IPv4 via DNS64/NAT64
        ("64:ff9b::169.254.169.254", True),  # IMDS
        ("64:ff9b::127.0.0.1", True),  # loopback
        ("64:ff9b::10.0.0.1", True),  # RFC1918
        ("64:ff9b::168.63.129.16", True),  # Azure Wire Server
        ("64:ff9b:1::93.184.216.34", True),  # RFC 8215 local-use NAT64
    ],
)
def test_nat64_unwraps_embedded_ipv4_address(
    monkeypatch: pytest.MonkeyPatch,
    nat64_ip: str,
    blocked: bool,
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (nat64_ip, port, 0, 0))],
    )
    if blocked:
        with pytest.raises(SSRFError):
            url_utils.validate_outbound_url("https://idp.example/oauth/token")
    else:
        url_utils.validate_outbound_url("https://idp.example/oauth/token")


async def test_async_safe_get_sets_sni_hostname_when_ssl_verify_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(litellm, "ssl_verify", False)
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))],
    )

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True}, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as raw_client:
        client = AsyncHTTPHandler(client=raw_client)
        response = await url_utils.async_safe_get(client, "https://mcp.example/.well-known/oauth-protected-resource")

    assert response.status_code == 200
    assert len(captured) == 1
    assert str(captured[0].url) == "https://93.184.216.34/.well-known/oauth-protected-resource"
    assert captured[0].headers["host"] == "mcp.example"
    assert captured[0].headers["connection"] == "close"
    assert captured[0].extensions["sni_hostname"] == "mcp.example"


def test_safe_get_sets_sni_hostname_when_ssl_verify_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(litellm, "ssl_verify", False)
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))],
    )

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True}, request=request)

    client = HTTPHandler()
    client.client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        response = url_utils.safe_get(client, "https://mcp.example/meta")
    finally:
        client.client.close()

    assert response.status_code == 200
    assert len(captured) == 1
    assert str(captured[0].url) == "https://93.184.216.34/meta"
    assert captured[0].headers["host"] == "mcp.example"
    assert captured[0].headers["connection"] == "close"
    assert captured[0].extensions["sni_hostname"] == "mcp.example"


async def test_image_body_readers_accept_sni_extensions_when_ssl_verify_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.prompt_templates.image_handling import (
        _AsyncBodyPrefixReader,
        _BodyPrefixReader,
        _ImageBodyReader,
    )

    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(litellm, "ssl_verify", False)
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))],
    )

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, content=b"pngbytes", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as sync_client:
        sync_resp = url_utils.safe_get(_ImageBodyReader(sync_client, max_bytes=16), "https://cdn.example/a.png")
        probe_resp = url_utils.safe_get(
            _BodyPrefixReader(sync_client, deadline=float("inf")), "https://cdn.example/c.pdf"
        )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as async_client:
        async_resp = await url_utils.async_safe_get(
            _AsyncBodyPrefixReader(async_client), "https://cdn.example/b.png", max_response_bytes=16
        )

    assert sync_resp.content == b"pngbytes"
    assert probe_resp.content == b"pngbytes"
    assert async_resp.content == b"pngbytes"
    assert [req.extensions.get("sni_hostname") for req in captured] == ["cdn.example"] * 3


def test_sni_hop_options_skips_sni_when_client_uses_https_proxy() -> None:
    with httpx.Client(proxy="https://proxy.example:8443") as proxied:
        extensions, rewritten = url_utils.pinned_sni_hop_options(
            proxied,
            "https://mcp.example/meta",
            "https://93.184.216.34/meta",
            None,
        )
    assert extensions is None
    assert rewritten is False


@pytest.mark.parametrize("setting,rewritten", [("False", True), ("false", True), ("True", False)])
def test_https_url_matches_client_verify_setting(
    monkeypatch: pytest.MonkeyPatch, mock_dns_public: None, setting: str, rewritten: bool
) -> None:
    monkeypatch.setenv("SSL_VERIFY", setting)
    monkeypatch.setattr(litellm, "ssl_verify", True)
    assert validate_url("https://example.com/resource") == (
        "https://93.184.216.34/resource" if rewritten else "https://example.com/resource",
        "example.com",
    )


def _redirecting_upstream(seen: list[str]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/start":
            return httpx.Response(307, headers={"Location": "http://10.0.0.5/target"})
        if request.url.path == "/mcp":
            return httpx.Response(307, headers={"Location": "/mcp/"})
        if request.url.path == "/moved":
            return httpx.Response(302, headers={"Location": "http://10.0.0.6/moved"})
        return httpx.Response(200, json={"path": request.url.path})

    return httpx.MockTransport(respond)


@pytest.mark.parametrize(
    "path,validation,expected_paths,refused",
    [
        ("/plain", True, ["http://10.0.0.4/plain"], False),
        ("/start", True, ["http://10.0.0.4/start"], True),
        ("/start", False, ["http://10.0.0.4/start", "http://10.0.0.5/target"], False),
        ("/mcp", True, ["http://10.0.0.4/mcp", "http://10.0.0.4/mcp/"], False),
        ("/moved", True, ["http://10.0.0.4/moved"], True),
    ],
    ids=[
        "configured-internal-url",
        "redirect-to-blocked-address",
        "url-checks-off",
        "same-origin-redirect",
        "redirect-to-other-internal-host",
    ],
)
async def test_configured_url_is_sent_as_typed_and_redirects_are_checked(
    monkeypatch: pytest.MonkeyPatch, path: str, validation: bool, expected_paths: list[str], refused: bool
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", validation)
    seen: list[str] = []
    async with httpx.AsyncClient(transport=_redirecting_upstream(seen), follow_redirects=True) as client:
        if refused:
            with pytest.raises(SSRFError):
                await url_utils.async_get_configured_url(client, f"http://10.0.0.4{path}")
        else:
            response = await url_utils.async_get_configured_url(client, f"http://10.0.0.4{path}")
            assert response.status_code == 200
    assert seen == expected_paths


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://idp.internal/mcp", {("http", "idp.internal", 80), ("https", "idp.internal", 443)}),
        ("http://idp.internal:8080/mcp", {("http", "idp.internal", 8080), ("https", "idp.internal", 8080)}),
        ("https://idp.internal/mcp", {("https", "idp.internal", 443)}),
        ("not a url", set()),
    ],
    ids=["http-default-port", "http-custom-port", "https", "unparseable"],
)
def test_origins_kept_by_redirect(url: str, expected: set[tuple[str, str, int]]) -> None:
    assert url_utils.origins_kept_by_redirect(url) == expected


def test_malformed_dns_answer_preserves_transport_and_credential_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (1, b""))])
    with pytest.raises(OutboundDNSResolutionError):
        validate_url("https://service.test")
    with pytest.raises(SSRFError) as refusal:
        url_utils.validate_outbound_url("https://service.test")
    assert not isinstance(refusal.value, OutboundDNSResolutionError)


_SEND_HOST_ADDRESSES: Final = MappingProxyType(
    {"a.test": "93.184.216.34", "b.test": "93.184.216.35", "lan.test": "10.0.0.5", "corp.test": "10.0.0.5"}
)
_A: Final = ("https://a.test/start", None, ())
_S: Final = "POST a.test a.test/start k"


class _TrackedBody(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False  # mutable-ok: records that the client released the response

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"body"

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def send_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(
        host: str, port: int | None, *, proto: int = socket.IPPROTO_TCP
    ) -> Sequence[tuple[int, int, int, str, tuple[str, int]]]:
        if host == "missing.test":
            raise socket.gaierror("Name or service not known")
        if host == "empty.test":
            return []
        address: Final = _SEND_HOST_ADDRESSES.get(host, host)
        family: Final = socket.AF_INET6 if ":" in address else socket.AF_INET
        return [(family, socket.SOCK_STREAM, proto, "", (address, port or 0))]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(litellm, "ssl_verify", True)
    monkeypatch.setattr(litellm, "user_url_validation", True, raising=False)


def _to(status: int, location: str, at: str = "a.test/start") -> Mapping[str, tuple[int, str]]:
    return {at: (status, location)}


@pytest.mark.parametrize(
    ("hops", "outcome", "seen", "start"),
    [
        (_to(302, "http://10.0.0.5/x"), SSRFError, [_S], _A),
        (_to(301, "http://lan.test/x"), SSRFError, [_S], _A),
        (_to(307, "http://[::1]/x"), SSRFError, [_S], _A),
        (_to(308, "http://127.0.0.1:3000/x"), SSRFError, [_S], _A),
        (
            {**_to(307, "http://b.test/hop"), **_to(302, "http://lan.test/x", at="b.test/hop")},
            SSRFError,
            [_S, "POST 93.184.216.35 b.test/hop -"],
            _A,
        ),
        (_to(301, "/final"), 200, [_S, "GET a.test a.test/final k"], _A),
        (_to(302, "/final"), 200, [_S, "GET a.test a.test/final k"], _A),
        (_to(303, "/final"), 200, [_S, "GET a.test a.test/final k"], _A),
        (_to(308, "/final"), 200, [_S, "POST a.test a.test/final k"], _A),
        (_to(302, "https://a.test/final"), 200, [_S, "GET a.test a.test/final k"], _A),
        (_to(302, "https://b.test/final"), 200, [_S, "GET b.test b.test/final -"], _A),
        (_to(302, "https://user:pass@a.test/final"), 200, [_S, "GET a.test a.test/final k"], _A),
        (_to(302, "https:///final"), 200, [_S, "GET a.test a.test/final k"], _A),
        (
            _to(302, "/final#section"),
            200,
            ["POST 93.184.216.34 a.test/start k", "GET 93.184.216.34 a.test/final k"],
            ("http://93.184.216.34/start", "a.test", ()),
        ),
        (
            _to(302, "/final", at="corp.test:3000/start"),
            200,
            ["POST 10.0.0.5 corp.test:3000/start k", "GET 10.0.0.5 corp.test:3000/final k"],
            ("http://10.0.0.5:3000/start", "corp.test:3000", ("corp.test:3000",)),
        ),
        (
            _to(302, "http://lan.test/x"),
            200,
            [_S, "GET 10.0.0.5 lan.test/x -"],
            ("https://a.test/start", None, ("lan.test",)),
        ),
        (_to(302, "https://missing.test/x"), httpx.ConnectError, [_S], _A),
        (_to(302, "https://empty.test/x"), httpx.ConnectError, [_S], _A),
        (_to(302, "ftp://a.test/x"), httpx.UnsupportedProtocol, [_S], _A),
        (_to(302, "http://[::1"), httpx.RemoteProtocolError, [_S], _A),
        (_to(302, "/start"), httpx.TooManyRedirects, [_S] + ["GET a.test a.test/start k"] * 20, _A),
        (
            {f"a.test/hop{n}": (302, f"/hop{n + 1}") for n in range(20)},
            200,
            ["POST a.test a.test/hop0 k"] + [f"GET a.test a.test/hop{n} k" for n in range(1, 21)],
            ("https://a.test/hop0", None, ()),
        ),
    ],
    ids=[
        "ipv4-literal",
        "private-hostname",
        "ipv6-loopback",
        "loopback-port",
        "later-hop",
        "relative-301",
        "relative-302",
        "relative-303",
        "relative-308",
        "absolute-same-origin",
        "other-origin",
        "location-userinfo",
        "hostless-location",
        "ip-url-with-host-header",
        "allowlisted-internal-origin",
        "allowlisted-internal-target",
        "name-does-not-resolve",
        "no-dns-addresses",
        "non-http-scheme",
        "malformed-location",
        "redirect-loop",
        "exactly-the-redirect-limit",
    ],
)
async def test_async_safe_send_checks_each_redirect_hop_like_the_first_request(
    send_hosts: None,
    monkeypatch: pytest.MonkeyPatch,
    hops: Mapping[str, tuple[int, str]],
    outcome: int | type[Exception],
    seen: Sequence[str],
    start: tuple[str, str | None, Sequence[str]],
) -> None:
    url, host, allowed = start
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", list(allowed), raising=False)
    requests: Final[list[httpx.Request]] = []  # mutable-ok: records what the fake upstream received
    bodies: Final[list[_TrackedBody]] = []  # mutable-ok: records each response body the client must release

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        status, location = hops.get(f"{request.headers['host']}{request.url.path}", (200, ""))
        bodies.append(body := _TrackedBody())
        return httpx.Response(status, headers={"Location": location} if location else {}, stream=body, request=request)

    headers: Final = {"Authorization": "k"} | ({"Host": host} if host else {})
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        try:
            response: Final = await url_utils.async_safe_send(
                client, client.build_request("POST", url, headers=headers, json={"q": 1})
            )
            result: int | type[Exception] = response.status_code
            unreleased_on_return = sum(not body.closed for body in bodies)
            await response.aclose()
        except (SSRFError, httpx.HTTPError) as error:
            result = SSRFError if isinstance(error, SSRFError) else type(error)
            unreleased_on_return = sum(not body.closed for body in bodies)

    assert result == outcome
    assert unreleased_on_return == (1 if isinstance(outcome, int) else 0)
    assert all(body.closed for body in bodies)
    assert [
        f"{r.method} {r.url.host} {r.headers['host']}{r.url.path} {r.headers.get('authorization', '-')}"
        for r in requests
    ] == seen
    assert all(r.content == requests[0].content for r in requests if r.method == "POST")
    assert all(r.content == b"" for r in requests if r.method == "GET")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ssl_verify", "first_extensions", "redirect_to", "hop_sni", "hop_connection"),
    [
        (False, {}, "https://cdn.example/out", "cdn.example", "close"),
        (False, {"sni_hostname": "first.example"}, "https://cdn.example/out", "cdn.example", "close"),
        (False, {}, "http://cdn.example/out", None, "keep-alive"),
        (True, {}, "https://cdn.example/out", None, "keep-alive"),
    ],
    ids=[
        "https-hop-gets-its-own-sni",
        "first-request-sni-not-carried",
        "http-hop-has-no-sni",
        "verified-https-hop-keeps-its-hostname",
    ],
)
async def test_async_safe_send_names_the_hop_host_for_tls_when_ssl_verify_disabled(
    monkeypatch: pytest.MonkeyPatch,
    ssl_verify: bool,
    first_extensions: Mapping[str, str],
    redirect_to: str,
    hop_sni: str | None,
    hop_connection: str,
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(litellm, "ssl_verify", ssl_verify)
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))],
    )
    requests: Final[list[httpx.Request]] = []  # mutable-ok: records what the fake upstream received

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(302, headers={"Location": redirect_to}, request=request)
        return httpx.Response(200, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        first: Final = client.build_request("GET", "http://93.184.216.34/start", headers={"Host": "langfuse.example"})
        first.extensions.update(first_extensions)
        response: Final = await url_utils.async_safe_send(client, first)
        await response.aclose()

    assert response.status_code == 200
    hop: Final = requests[1]
    assert hop.url.host == ("cdn.example" if ssl_verify and redirect_to.startswith("https") else "93.184.216.34")
    assert hop.headers["host"] == "cdn.example"
    assert hop.extensions.get("sni_hostname") == hop_sni
    assert hop.headers.get("connection") == hop_connection


@pytest.mark.parametrize(
    ("redirect_to", "caller_headers_kept"),
    [
        ("http://cdn.example/out", False),
        ("https://langfuse.example:8443/out", False),
        ("/out", True),
        ("http://langfuse.example/out", True),
        ("http://langfuse.example:8443/out", False),
        ("https://langfuse.example/out", True),
    ],
    ids=[
        "other-host",
        "upgrade-other-port",
        "relative",
        "same-name",
        "same-name-other-port",
        "same-name-https-upgrade",
    ],
)
async def test_async_safe_send_keeps_caller_headers_only_on_the_same_host(
    monkeypatch: pytest.MonkeyPatch, redirect_to: str, caller_headers_kept: bool
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 80))],
    )
    requests: Final[list[httpx.Request]] = []  # mutable-ok: records what the fake upstream received

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(307, headers={"Location": redirect_to}, request=request)
        return httpx.Response(200, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        first: Final = client.build_request(
            "POST",
            "http://93.184.216.34/start",
            headers={
                "Host": "langfuse.example",
                "x-tenant": "t-1",
                "proxy-authorization": "Basic c3R1Yjpz",
                "authorization": "Basic YXV0aDpzdHVi",
            },
            json={"q": 1},
        )
        response: Final = await url_utils.async_safe_send(client, first)
        await response.aclose()

    hop: Final = requests[1]
    assert hop.method == "POST"
    assert hop.headers["content-type"] == "application/json"
    assert hop.content == requests[0].content
    assert ("x-tenant" in hop.headers) is caller_headers_kept
    assert ("proxy-authorization" in hop.headers) is caller_headers_kept
    assert ("authorization" in hop.headers) is caller_headers_kept


@pytest.mark.parametrize(
    ("force_ipv4", "pinned"), [(True, "http://93.184.216.34/x"), (False, "http://[2606:2800::1]/x")]
)
def test_validate_url_pins_an_ipv4_address_under_force_ipv4(
    monkeypatch: pytest.MonkeyPatch, force_ipv4: bool, pinned: str
) -> None:
    monkeypatch.setattr(litellm, "force_ipv4", force_ipv4)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:2800::1", port, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
        ],
    )

    assert url_utils.validate_url("http://dual.example/x") == (pinned, "dual.example")


_QUERY_KEY: Final = "query-key-of-the-caller"


@pytest.mark.parametrize(
    "url, logged",
    [
        (
            f"http://localhost:4000/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse&key={_QUERY_KEY}",
            f"http://localhost:4000/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse&key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://localhost:4000/gemini/v1beta/models?key={_QUERY_KEY}&key={_QUERY_KEY}-2",
            f"http://localhost:4000/gemini/v1beta/models?key={REDACTED_HEADER_VALUE}&key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://localhost:4000/v1beta/models/m:generateContent?k%65y={_QUERY_KEY}",
            f"http://localhost:4000/v1beta/models/m:generateContent?k%65y={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://localhost:4000/v1beta/models/m:generateContent?q=a%20b&path=a%3Ab&key={_QUERY_KEY}&flag",
            f"http://localhost:4000/v1beta/models/m:generateContent?q=a%20b&path=a%3Ab&key={REDACTED_HEADER_VALUE}&flag",
        ),
        (
            "http://localhost:4000/v1beta/models/m:generateContent?alt=sse&apikey=kept&q=a%20b",
            "http://localhost:4000/v1beta/models/m:generateContent?alt=sse&apikey=kept&q=a%20b",
        ),
        (
            f"http://[x/v1beta/models/m:generateContent?key={_QUERY_KEY}",
            f"http://[x/v1beta/models/m:generateContent?key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://localhost:4000/v1beta/models?key={_QUERY_KEY}#frag",
            f"http://localhost:4000/v1beta/models?key={REDACTED_HEADER_VALUE}#frag",
        ),
        (
            f"http://localhost:4000/v1beta/models#key={_QUERY_KEY}",
            f"http://localhost:4000/v1beta/models#key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"https://upstream.test/v1beta/models/m&key={_QUERY_KEY}:generateContent",
            f"https://upstream.test/v1beta/models/m&key={REDACTED_HEADER_VALUE}",
        ),
    ],
)
def test_redact_key_params_anywhere_masks_every_key_value_and_leaves_urls_without_one_untouched(
    url: str, logged: str
) -> None:
    assert redact_key_params_anywhere(url) == logged


@pytest.mark.parametrize(
    "query, logged",
    [
        (f"alt=sse&key={_QUERY_KEY}", f"alt=sse&key={REDACTED_HEADER_VALUE}"),
        ("alt=sse&apikey=kept", "alt=sse&apikey=kept"),
        (f"start_date=2026-12-01&api_key={_QUERY_KEY}", f"start_date=2026-12-01&api_key={REDACTED_HEADER_VALUE}"),
        (f"alt=sse?key={_QUERY_KEY}", f"alt={REDACTED_HEADER_VALUE}"),
        (f"alt=sse%3Fkey%3D{_QUERY_KEY}&key={_QUERY_KEY}-2", f"alt={REDACTED_HEADER_VALUE}&key={REDACTED_HEADER_VALUE}"),
        (f"ref%3Fkey={_QUERY_KEY}", f"ref%3Fkey={REDACTED_HEADER_VALUE}"),
        (f"alt=sse?key%3D{_QUERY_KEY}&key={_QUERY_KEY}-2", f"alt={REDACTED_HEADER_VALUE}&key={REDACTED_HEADER_VALUE}"),
        (f"ref?key%3D{_QUERY_KEY}", REDACTED_HEADER_VALUE),
        (f"ref%3Fkey%3D{_QUERY_KEY}=1", REDACTED_HEADER_VALUE),
        ("q=a%3Fmonkey%3Dkept", "q=a%3Fmonkey%3Dkept"),
        (f"ref?key={_QUERY_KEY}&alt=sse", f"ref?key={REDACTED_HEADER_VALUE}&alt=sse"),
        (f"key={_QUERY_KEY}?tail", f"key={REDACTED_HEADER_VALUE}"),
        ("alt=sse?monkey=kept", "alt=sse?monkey=kept"),
    ],
)
def test_redact_key_query_masks_a_bare_query_string(query: str, logged: str) -> None:
    assert redact_key_query(query) == logged


@pytest.mark.parametrize(
    "url, query, logged",
    [
        (
            f"http://localhost:4000/v1beta/models/gemini?x:generateContent?key={_QUERY_KEY}",
            f"key={_QUERY_KEY}",
            f"http://localhost:4000/v1beta/models/gemini?x:generateContent?key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://localhost:4000/v1beta/models/gemini#x:generateContent?alt=sse&key={_QUERY_KEY}",
            f"alt=sse&key={_QUERY_KEY}",
            f"http://localhost:4000/v1beta/models/gemini#x:generateContent?alt=sse&key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://localhost:4000/v1beta/models?key={_QUERY_KEY}",
            "pageSize=5",
            f"http://localhost:4000/v1beta/models?key={REDACTED_HEADER_VALUE}",
        ),
        ("http://localhost:4000/v1beta/models", "", "http://localhost:4000/v1beta/models"),
        (
            f"http://localhost:4000/v1beta/models/m:generateContent#key={_QUERY_KEY}",
            "",
            f"http://localhost:4000/v1beta/models/m:generateContent#key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://localhost:4000/v1beta/models/m:generateContent?key={_QUERY_KEY}?alt=sse",
            "alt=sse",
            f"http://localhost:4000/v1beta/models/m:generateContent?key={REDACTED_HEADER_VALUE}?alt=sse",
        ),
    ],
)
def test_redact_key_query_suffix_masks_the_sent_query_whatever_the_path_holds(
    url: str, query: str, logged: str
) -> None:
    assert redact_key_query_suffix(url, query) == logged


@pytest.mark.parametrize(
    "url, logged",
    [
        (
            f"http://proxy.test/v1beta/models/m:generateContent#ref?key={_QUERY_KEY}",
            f"http://proxy.test/v1beta/models/m:generateContent#ref?key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://proxy.test/v1beta/models/m:generateContent?ref?alt=sse&k%65y={_QUERY_KEY}",
            f"http://proxy.test/v1beta/models/m:generateContent?ref?alt=sse&k%65y={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://proxy.test/spend/logs?start=1&api_key={_QUERY_KEY}#x",
            f"http://proxy.test/spend/logs?start=1&api_key={REDACTED_HEADER_VALUE}#x",
        ),
        ("http://proxy.test/key=kept/v1?apikey=kept&monkey=kept", "http://proxy.test/key=kept/v1?apikey=kept&monkey=kept"),
        (
            f"http://proxy.test/v1beta/models/m:generateContent?ref=1?key={_QUERY_KEY}",
            f"http://proxy.test/v1beta/models/m:generateContent?ref=1?key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://proxy.test/v1beta/models/m:generateContent#ref=1?key={_QUERY_KEY}",
            f"http://proxy.test/v1beta/models/m:generateContent#ref=1?key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"http://proxy.test/v1beta/models/m:generateContent&ref=1?key={_QUERY_KEY}",
            f"http://proxy.test/v1beta/models/m:generateContent&ref=1?key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"https://upstream.test/v1beta/models/m:streamGenerateContent?alt=sse%3Fkey%3D{_QUERY_KEY}&key={_QUERY_KEY}-2",
            f"https://upstream.test/v1beta/models/m:streamGenerateContent?alt={REDACTED_HEADER_VALUE}&key={REDACTED_HEADER_VALUE}",
        ),
        (
            f"https://upstream.test/v1beta/models/m:streamGenerateContent?alt=sse?key%3D{_QUERY_KEY}&key={_QUERY_KEY}-2",
            f"https://upstream.test/v1beta/models/m:streamGenerateContent?alt=sse?{REDACTED_HEADER_VALUE}&key={REDACTED_HEADER_VALUE}",
        ),
    ],
)
def test_redact_key_params_anywhere_masks_key_params_after_any_delimiter(url: str, logged: str) -> None:
    assert redact_key_params_anywhere(url) == logged

