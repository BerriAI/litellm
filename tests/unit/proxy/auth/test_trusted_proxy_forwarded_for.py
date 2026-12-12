"""Unit tests for trusted-proxy X-Forwarded-For resolution and startup warnings."""

import logging
from typing import Final

import pytest
from fastapi import Request
from starlette.types import Scope

from litellm._logging import verbose_proxy_logger
from litellm.proxy.auth.auth_utils import _check_valid_ip, get_request_ip_address
from litellm.proxy.auth.login_throttle import declared_proxy_ranges
from litellm.proxy.auth.trusted_proxy_utils import (
    get_trusted_proxy_cidrs,
    warn_forwarded_for_without_trusted_proxies,
)


def _peer_request(peer_host: str | None, *forwarded_for_lines: str) -> Request:
    scope: Final[Scope] = {
        "type": "http",
        "method": "GET",
        "path": "/v1/models",
        "query_string": b"",
        "headers": [(b"x-forwarded-for", line.encode()) for line in forwarded_for_lines],
        "client": None if peer_host is None else (peer_host, 51234),
    }
    return Request(scope)


_ANY_PEER: Final = {"x_forwarded_for_from_any_peer": True}
_PROXIES: Final = {"trusted_proxy_ranges": ["10.0.0.0/8"]}


@pytest.mark.parametrize(
    "peer, forwarded_for, general_settings, use_x_forwarded_for, expected",
    [
        pytest.param("198.51.100.99", ("192.0.2.10",), {}, True, "198.51.100.99", id="public_peer_no_ranges"),
        *(
            pytest.param(peer, ("192.0.2.10",), {}, True, peer, id=f"local_peer_no_ranges_{peer}")
            for peer in ("10.0.0.9", "172.16.4.2", "192.168.1.5", "127.0.0.1", "169.254.1.1", "::1", "fd00::5")
        ),
        pytest.param("10.0.0.9", ("192.0.2.10",), {"trusted_proxy_ranges": []}, True, "10.0.0.9", id="empty_ranges"),
        pytest.param("198.51.100.99", ("192.0.2.10",), _PROXIES, True, "198.51.100.99", id="peer_outside_range"),
        pytest.param(
            "198.51.100.99",
            ("192.0.2.10",),
            {"mcp_trusted_proxy_ranges": ["10.0.0.0/8"]},
            True,
            "198.51.100.99",
            id="peer_outside_mcp_range",
        ),
        *(
            pytest.param("10.0.0.9", (forwarded_for,), {key: ["10.0.0.0/8"]}, True, "192.0.2.10", id=f"{key}_{case}")
            for key in ("trusted_proxy_ranges", "mcp_trusted_proxy_ranges")
            for case, forwarded_for in (("one_hop", "192.0.2.10"), ("trusted_hop_skipped", "192.0.2.10, 10.0.0.7"))
        ),
        pytest.param(
            "10.0.0.9", ("203.0.113.66, 192.0.2.10",), _PROXIES, True, "192.0.2.10", id="entries_left_of_client_unread"
        ),
        pytest.param(
            "10.0.0.9",
            ("192.0.2.10, 100.64.0.5",),
            {**_PROXIES, "mcp_trusted_proxy_ranges": ["100.64.0.0/10"]},
            True,
            "192.0.2.10",
            id="both_range_settings_trusted",
        ),
        pytest.param("10.0.0.9", ("10.0.0.7",), _PROXIES, True, "10.0.0.9", id="every_hop_trusted_is_peer"),
        pytest.param("10.0.0.9", ("192.0.2.10, unknown",), _PROXIES, True, "unknown", id="non_address_hop_stops"),
        pytest.param("10.0.0.9", ("192.0.2.10, garbage%x",), _PROXIES, True, "garbage%x", id="percent_hop_stops"),
        pytest.param(
            "10.0.0.9",
            ("192.0.2.10, 1.2.3.4%3",),
            {"trusted_proxy_ranges": ["10.0.0.0/8", "1.2.3.4/32"]},
            True,
            "1.2.3.4%3",
            id="scoped_ipv4_hop_stops",
        ),
        pytest.param(
            "10.0.0.9",
            ("192.0.2.10, 10.0.0.2%3",),
            _PROXIES,
            True,
            "10.0.0.2%3",
            id="scoped_trusted_ipv4_hop_stops",
        ),
        pytest.param(
            "fe80::1%3",
            ("192.0.2.10",),
            {"trusted_proxy_ranges": ["fe80::/10"]},
            True,
            "192.0.2.10",
            id="scoped_ipv6_peer_trusted",
        ),
        pytest.param(
            "fe80::1%3",
            ("192.0.2.10",),
            _PROXIES,
            True,
            "fe80::1%3",
            id="scoped_ipv6_peer_outside_range_keeps_scope",
        ),
        pytest.param(
            "fe80::1%",
            ("192.0.2.10",),
            {"trusted_proxy_ranges": ["fe80::/10"]},
            True,
            "fe80::1%",
            id="scoped_ipv6_peer_empty_scope_untrusted",
        ),
        pytest.param(
            "10.0.0.1%3",
            ("192.0.2.10",),
            _PROXIES,
            True,
            "10.0.0.1%3",
            id="scoped_ipv4_peer_untrusted",
        ),
        pytest.param(
            "fe80::1%3",
            ("192.0.2.10, fe80::2%3",),
            {"trusted_proxy_ranges": ["fe80::/10"]},
            True,
            "fe80::2%3",
            id="scoped_ipv6_hop_stops",
        ),
        pytest.param(
            "10.0.0.9",
            ("192.0.2.10, fe80::1%3",),
            {"trusted_proxy_ranges": ["10.0.0.0/8", "fe80::/10"]},
            True,
            "fe80::1%3",
            id="scoped_ipv6_hop_from_ipv4_peer_stops",
        ),
        pytest.param(
            "10.0.0.9",
            ("192.0.2.10, ::ffff:10.0.0.2%3",),
            _PROXIES,
            True,
            "::ffff:10.0.0.2%3",
            id="scoped_mapped_ipv6_hop_stops",
        ),
        pytest.param("10.0.0.9", ("",), _PROXIES, True, "10.0.0.9", id="empty_header_is_peer"),
        pytest.param("10.0.0.9", ("192.0.2.10, ",), _PROXIES, True, "192.0.2.10", id="trailing_empty_hop_skipped"),
        pytest.param(
            "10.0.0.9", ("203.0.113.66", "192.0.2.10"), _PROXIES, True, "192.0.2.10", id="repeated_lines_one_chain"
        ),
        pytest.param(
            "10.0.0.9",
            ("192.0.2.10",),
            {"trusted_proxy_ranges": ["10.0.0.9"]},
            True,
            "192.0.2.10",
            id="single_address_range",
        ),
        pytest.param(
            "100.64.0.5",
            ("192.0.2.10",),
            {"trusted_proxy_ranges": "10.0.0.0/8, 100.64.0.0/10"},
            True,
            "192.0.2.10",
            id="ranges_as_text",
        ),
        pytest.param(
            "10.0.0.9",
            ("192.0.2.10",),
            {"trusted_proxy_ranges": ["proxy", "10.0.0.0/8"]},
            True,
            "192.0.2.10",
            id="unparsable_range_skipped",
        ),
        pytest.param("::ffff:10.0.0.9", ("192.0.2.10",), _PROXIES, True, "192.0.2.10", id="mapped_peer"),
        pytest.param("198.51.100.99", ("192.0.2.10",), _ANY_PEER, True, "192.0.2.10", id="any_peer_public"),
        pytest.param(
            "198.51.100.99",
            ("192.0.2.10, 10.0.0.9",),
            _ANY_PEER,
            True,
            "192.0.2.10, 10.0.0.9",
            id="any_peer_multi_hop",
        ),
        pytest.param(
            "198.51.100.99",
            ("192.0.2.10", "198.51.100.7"),
            {**_ANY_PEER, **_PROXIES},
            True,
            "192.0.2.10",
            id="any_peer_first_line_over_ranges",
        ),
        pytest.param(
            "198.51.100.99",
            ("192.0.2.10",),
            {"x_forwarded_for_from_any_peer": "true"},
            True,
            "198.51.100.99",
            id="any_peer_needs_boolean_true",
        ),
        pytest.param("10.0.0.9", ("192.0.2.10",), {**_ANY_PEER, **_PROXIES}, False, "10.0.0.9", id="forwarded_for_off"),
        pytest.param("10.0.0.9", ("192.0.2.10",), _PROXIES, None, "10.0.0.9", id="forwarded_for_unset"),
        pytest.param("10.0.0.9", (), _PROXIES, True, "10.0.0.9", id="no_header"),
        pytest.param(None, (), _PROXIES, True, "", id="no_client"),
        pytest.param(None, ("192.0.2.10",), _PROXIES, True, "", id="no_client_with_header"),
    ],
)
def test_the_client_address_is_the_rightmost_forwarded_entry_outside_the_declared_proxies(
    monkeypatch: pytest.MonkeyPatch,
    peer: str | None,
    forwarded_for: tuple[str, ...],
    general_settings: dict[str, object],
    use_x_forwarded_for: bool | None,
    expected: str,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", general_settings)
    request: Final = _peer_request(peer, *forwarded_for)

    assert get_request_ip_address(request, use_x_forwarded_for=use_x_forwarded_for) == expected
    assert _check_valid_ip(["192.0.2.10"], request, use_x_forwarded_for=use_x_forwarded_for) == (
        expected == "192.0.2.10",
        expected,
    )


def test_the_any_peer_setting_leaves_the_declared_proxy_ranges_unset() -> None:
    settings: Final[dict[str, object]] = {"use_x_forwarded_for": True, **_ANY_PEER}

    assert declared_proxy_ranges(settings) is None
    assert get_trusted_proxy_cidrs(settings) == []


@pytest.mark.parametrize(
    "general_settings, expected_warnings",
    [
        pytest.param({"use_x_forwarded_for": True}, 1, id="enabled_without_ranges"),
        pytest.param({"use_x_forwarded_for": True, "trusted_proxy_ranges": []}, 1, id="enabled_with_empty_ranges"),
        pytest.param({"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": []}, 1, id="enabled_with_empty_mcp"),
        pytest.param(
            {"use_x_forwarded_for": True, "trusted_proxy_ranges": ["not-a-cidr"]},
            1,
            id="enabled_with_only_unparsable_ranges",
        ),
        pytest.param({"use_x_forwarded_for": True, "trusted_proxy_ranges": ["10.0.0.0/8"]}, 0, id="ranges_declared"),
        pytest.param({"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["10.0.0.0/8"]}, 0, id="mcp_ranges"),
        pytest.param({"use_x_forwarded_for": True, **_ANY_PEER}, 0, id="any_peer"),
        pytest.param({}, 0, id="not_enabled"),
    ],
)
def test_start_up_names_the_settings_a_public_load_balancer_needs_once_forwarded_for_is_enabled(
    caplog: pytest.LogCaptureFixture, general_settings: dict[str, object], expected_warnings: int
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        warn_forwarded_for_without_trusted_proxies(general_settings)

    messages: Final = [
        record.getMessage() for record in caplog.records if "trusted_proxy_ranges" in record.getMessage()
    ]
    assert len(messages) == expected_warnings
    assert all("trusted_proxy_ranges" in m and "x_forwarded_for_from_any_peer" in m for m in messages)
