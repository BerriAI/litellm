"""
Unit tests for MCP IP-based access control.

Tests that internal callers see all MCP servers while
external callers only see servers with available_on_public_internet=True.
"""

import logging
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from fastapi import Request
from pydantic import ValidationError

import litellm.proxy.auth.ip_address_utils as ip_mod
from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import ConfigGeneralSettings
from litellm.proxy.auth.ip_address_utils import (
    IPAddressUtils,
    _HopCount,
    _HopCountInvalid,
    _HopCountUnset,
)
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _make_server(server_id, available_on_public_internet=False):
    return MCPServer(
        server_id=server_id,
        name=server_id,
        server_name=server_id,
        transport="http",
        available_on_public_internet=available_on_public_internet,
    )


def _make_manager(servers):
    from litellm.proxy.mcp_server.mcp_server_manager import (
        MCPServerManager,
    )

    manager = MCPServerManager()
    for s in servers:
        manager.config_mcp_servers[s.server_id] = s
    return manager


class TestIsInternalIp:
    """Tests that IP classification works for private, public, and edge cases."""

    def test_private_ranges_are_internal(self):
        assert IPAddressUtils.is_internal_ip("127.0.0.1") is True
        assert IPAddressUtils.is_internal_ip("10.0.0.1") is True
        assert IPAddressUtils.is_internal_ip("172.16.0.1") is True
        assert IPAddressUtils.is_internal_ip("192.168.1.1") is True
        assert IPAddressUtils.is_internal_ip("::1") is True

    def test_public_ips_are_external(self):
        assert IPAddressUtils.is_internal_ip("8.8.8.8") is False
        assert IPAddressUtils.is_internal_ip("1.1.1.1") is False
        assert IPAddressUtils.is_internal_ip("172.32.0.1") is False

    def test_xff_chain_uses_leftmost_ip(self):
        assert IPAddressUtils.is_internal_ip("8.8.8.8, 10.0.0.1") is False
        assert IPAddressUtils.is_internal_ip("10.0.0.1, 8.8.8.8") is True

    def test_fails_closed_on_bad_input(self):
        assert IPAddressUtils.is_internal_ip("") is False
        assert IPAddressUtils.is_internal_ip(None) is False
        assert IPAddressUtils.is_internal_ip("not-an-ip") is False


class TestMCPClientIPExtraction:
    def test_fails_closed_when_xff_enabled_without_trusted_proxy_ranges(self):
        request = MagicMock(spec=Request)
        request.client = MagicMock()
        request.client.host = "203.0.113.5"
        request.headers = {"x-forwarded-for": "10.0.0.1"}

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={"use_x_forwarded_for": True},
        )

        # XFF is untrusted (no mcp_trusted_proxy_ranges) so it must be ignored,
        # and we must not trust the direct peer either: fail closed so the caller
        # is classified as external and is_internal_ip("") is False.
        assert result == ""
        assert IPAddressUtils.is_internal_ip(result) is False

    def test_no_trusted_ranges_warning_matches_fail_closed_behavior(self, caplog):
        ip_mod._warned_xff_without_trusted_ranges = False

        request = MagicMock(spec=Request)
        request.client = MagicMock()
        request.client.host = "203.0.113.5"
        request.headers = {"x-forwarded-for": "1.2.3.4, 10.0.0.1"}
        general_settings = {"use_x_forwarded_for": True}

        with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
            assert (
                IPAddressUtils.is_request_from_trusted_proxy(
                    request, general_settings=general_settings
                )
                is False
            )

        warning = next(
            (
                record.getMessage()
                for record in caplog.records
                if "mcp_trusted_proxy_ranges" in record.getMessage()
            ),
            None,
        )
        assert (
            warning is not None
        ), "Expected a warning containing 'mcp_trusted_proxy_ranges' but none was logged"

        assert "fails closed" in warning
        assert "treated as external" in warning
        assert "client IPs will use the proxy's literal request values" not in warning

        assert (
            IPAddressUtils.get_mcp_client_ip(request, general_settings=general_settings)
            == ""
        )

    def test_private_proxy_peer_does_not_grant_internal_access(self):
        # Regression: behind an internal reverse proxy with use_x_forwarded_for
        # enabled but mcp_trusted_proxy_ranges unset, the direct peer is the
        # proxy's private IP. Returning it would mis-classify an external caller
        # as internal and expose available_on_public_internet=false servers.
        request = MagicMock(spec=Request)
        request.client = MagicMock()
        request.client.host = "10.0.0.7"
        request.headers = {"x-forwarded-for": "8.8.8.8"}

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={"use_x_forwarded_for": True},
        )

        assert result == ""
        assert IPAddressUtils.is_internal_ip(result) is False

    def test_honours_xff_from_trusted_proxy(self):
        request: Final = _make_request("10.0.0.5", "192.168.1.10")

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": True,
                "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
            },
        )

        assert result == "192.168.1.10"

    def test_ignores_xff_from_untrusted_direct_caller(self):
        request = MagicMock(spec=Request)
        request.client = MagicMock()
        request.client.host = "203.0.113.5"
        request.headers = {"x-forwarded-for": "10.0.0.1"}

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": True,
                "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
            },
        )

        assert result == "203.0.113.5"

    def test_non_boolean_use_x_forwarded_for_never_trusts_xff(self):
        request: Final = _make_request("10.0.0.5", "203.0.113.9, 10.0.0.5")

        result: Final = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": "false",
                "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
            },
        )

        assert result == "10.0.0.5"


def _make_request(client_host: str, *xff_lines: str) -> Request:
    return Request(
        {
            "type": "http",
            "client": (client_host, 0),
            "headers": [(b"x-forwarded-for", line.encode()) for line in xff_lines],
        }
    )


class TestExtractClientIpFromXffHops:
    def test_single_hop_picks_rightmost(self):
        assert (
            IPAddressUtils.extract_client_ip_from_xff_hops(
                "10.0.0.99, 203.0.113.9", num_trusted_hops=1
            )
            == "203.0.113.9"
        )

    def test_two_hops_picks_second_from_right(self):
        assert (
            IPAddressUtils.extract_client_ip_from_xff_hops(
                "10.0.0.99, 203.0.113.9, 172.16.0.1", num_trusted_hops=2
            )
            == "203.0.113.9"
        )

    def test_whitespace_and_empty_entries_are_ignored(self):
        assert (
            IPAddressUtils.extract_client_ip_from_xff_hops(
                " 1.1.1.1 ,  , 203.0.113.9 ", num_trusted_hops=1
            )
            == "203.0.113.9"
        )

    def test_chain_shorter_than_hops_returns_none(self):
        assert (
            IPAddressUtils.extract_client_ip_from_xff_hops(
                "203.0.113.9", num_trusted_hops=2
            )
            is None
        )

    def test_zero_or_negative_hops_returns_none(self):
        assert (
            IPAddressUtils.extract_client_ip_from_xff_hops(
                "203.0.113.9", num_trusted_hops=0
            )
            is None
        )

    def test_invalid_selected_entry_returns_none(self):
        assert (
            IPAddressUtils.extract_client_ip_from_xff_hops(
                "not-an-ip, 10.0.0.1", num_trusted_hops=2
            )
            is None
        )


class TestResolveNumTrustedHops:
    def test_unset_is_unset(self):
        assert IPAddressUtils._resolve_num_trusted_hops(None) == _HopCountUnset()

    def test_int_value(self):
        assert IPAddressUtils._resolve_num_trusted_hops(2) == _HopCount(2)

    def test_numeric_string_is_coerced(self):
        assert IPAddressUtils._resolve_num_trusted_hops("3") == _HopCount(3)

    def test_zero_is_invalid_not_disabled(self):
        assert IPAddressUtils._resolve_num_trusted_hops(0) == _HopCountInvalid()

    def test_non_numeric_value_is_invalid(self):
        assert IPAddressUtils._resolve_num_trusted_hops("abc") == _HopCountInvalid()

    def test_below_minimum_warns_so_misconfig_is_visible(self):
        with patch(
            "litellm.proxy.auth.ip_address_utils.verbose_proxy_logger"
        ) as mock_logger:
            assert IPAddressUtils._resolve_num_trusted_hops(0) == _HopCountInvalid()
            assert IPAddressUtils._resolve_num_trusted_hops(-3) == _HopCountInvalid()
        assert mock_logger.warning.call_count == 2

    def test_unset_does_not_warn(self):
        with patch(
            "litellm.proxy.auth.ip_address_utils.verbose_proxy_logger"
        ) as mock_logger:
            assert IPAddressUtils._resolve_num_trusted_hops(None) == _HopCountUnset()
        mock_logger.warning.assert_not_called()

    def test_valid_value_does_not_warn(self):
        with patch(
            "litellm.proxy.auth.ip_address_utils.verbose_proxy_logger"
        ) as mock_logger:
            assert IPAddressUtils._resolve_num_trusted_hops(2) == _HopCount(2)
        mock_logger.warning.assert_not_called()


class TestConfigGeneralSettingsHopsValidation:
    """mcp_xff_num_trusted_hops must reject sub-minimum values at config-parse time."""

    @pytest.mark.parametrize("bad_value", [0, -1])
    def test_below_minimum_is_rejected(self, bad_value):
        with pytest.raises(ValidationError):
            ConfigGeneralSettings(mcp_xff_num_trusted_hops=bad_value)

    def test_valid_value_and_unset_are_accepted(self):
        assert (
            ConfigGeneralSettings(mcp_xff_num_trusted_hops=1).mcp_xff_num_trusted_hops
            == 1
        )
        assert ConfigGeneralSettings().mcp_xff_num_trusted_hops is None


class TestXffTrustedHopsAccessControl:
    def test_spoofed_internal_leftmost_is_defeated(self):
        request = _make_request("10.0.0.5", "10.0.0.99, 203.0.113.9")

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": True,
                "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
                "mcp_xff_num_trusted_hops": 1,
            },
        )

        assert result == "203.0.113.9"
        assert IPAddressUtils.is_internal_ip(result) is False

    def test_genuine_internal_client_is_preserved(self):
        request = _make_request("10.0.0.5", "10.0.0.50")

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": True,
                "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
                "mcp_xff_num_trusted_hops": 1,
            },
        )

        assert result == "10.0.0.50"
        assert IPAddressUtils.is_internal_ip(result) is True

    def test_two_hops_skips_proxy_appended_addresses(self):
        request = _make_request("10.0.0.5", "10.0.0.99, 203.0.113.9, 172.16.0.1")

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": True,
                "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
                "mcp_xff_num_trusted_hops": 2,
            },
        )

        assert result == "203.0.113.9"

    def test_short_chain_fails_closed(self):
        request = _make_request("10.0.0.5", "203.0.113.9")

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": True,
                "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
                "mcp_xff_num_trusted_hops": 2,
            },
        )

        assert result == ""
        assert IPAddressUtils.is_internal_ip(result) is False

    def test_hops_without_trusted_ranges_still_fails_closed(self):
        request = _make_request("203.0.113.5", "10.0.0.99, 8.8.8.8")

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": True,
                "mcp_xff_num_trusted_hops": 1,
            },
        )

        assert result == ""

    @pytest.mark.parametrize("bad_value", [0, -1, "abc", 1.5])
    def test_invalid_hops_config_fails_closed_not_legacy(self, bad_value):
        request = _make_request("10.0.0.5", "10.0.0.99, 203.0.113.9")

        result = IPAddressUtils.get_mcp_client_ip(
            request,
            general_settings={
                "use_x_forwarded_for": True,
                "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
                "mcp_xff_num_trusted_hops": bad_value,
            },
        )

        assert result == ""
        assert IPAddressUtils.is_internal_ip(result) is False


class TestXffHopsUnset:
    """With no hop count, an internal first address counts only when every later hop is internal or a trusted proxy."""

    @pytest.mark.parametrize(
        ("forwarded", "settings", "expected_ip", "internal"),
        [
            pytest.param("10.1.2.3", {}, "10.1.2.3", True, id="internal"),
            pytest.param("10.1.2.3, 10.0.1.5", {}, "10.1.2.3, 10.0.1.5", True, id="internal-two-private-proxies"),
            pytest.param("10.1.2.3,", {}, "10.1.2.3,", True, id="internal-trailing-comma"),
            pytest.param(
                "10.1.2.3, 104.16.0.1",
                {"mcp_trusted_proxy_ranges": ["10.99.1.0/24", "104.16.0.0/13"]},
                "10.1.2.3, 104.16.0.1",
                True,
                id="internal-listed-public-proxy",
            ),
            pytest.param(
                "198.51.100.7, 10.99.1.6",
                {"mcp_internal_ip_ranges": ["198.51.100.0/24"]},
                "198.51.100.7, 10.99.1.6",
                True,
                id="custom-internal-range-listed-private-proxy",
            ),
            pytest.param(
                "198.51.100.7, 10.0.9.5",
                {"mcp_internal_ip_ranges": ["198.51.100.0/24"]},
                "10.0.9.5",
                False,
                id="custom-internal-range-unlisted-private-proxy",
            ),
            pytest.param("203.0.113.9", {}, "203.0.113.9", False, id="external"),
            pytest.param("203.0.113.9, 10.0.1.5", {}, "203.0.113.9, 10.0.1.5", False, id="external-two-proxies"),
            pytest.param("10.1.2.3, 203.0.113.9", {}, "203.0.113.9", False, id="external-internal-address-prepended"),
            pytest.param(
                "10.1.2.3, 203.0.113.9, 10.0.1.5",
                {},
                "203.0.113.9",
                False,
                id="external-internal-address-prepended-two-proxies",
            ),
            pytest.param(
                "10.1.2.3, 198.51.100.1, 203.0.113.9", {}, "203.0.113.9", False, id="reports-the-hop-a-proxy-wrote"
            ),
            pytest.param("10.1.2.3, 104.16.0.1", {}, "104.16.0.1", False, id="internal-unlisted-public-proxy"),
            pytest.param("10.1.2.3, unknown", {}, "unknown", False, id="unreadable-hop"),
        ],
    )
    def test_internal_first_address_counts_only_when_every_later_hop_is_known(
        self, forwarded: str, settings: dict[str, object], expected_ip: str, internal: bool
    ) -> None:
        general_settings: Final = {
            "use_x_forwarded_for": True,
            "mcp_trusted_proxy_ranges": ["10.99.1.0/24"],
            **settings,
        }

        resolved: Final = IPAddressUtils.get_mcp_client_ip(
            _make_request("10.99.1.5", forwarded), general_settings=general_settings
        )

        assert resolved == expected_ip
        networks: Final = IPAddressUtils.parse_internal_networks(general_settings.get("mcp_internal_ip_ranges"))
        assert IPAddressUtils.is_internal_ip(resolved, networks) is internal

    @pytest.mark.parametrize(
        ("lines", "expected_ip"),
        [
            pytest.param(("10.1.2.3", "203.0.113.9"), "203.0.113.9", id="proxy-adds-its-own-line"),
            pytest.param(("10.1.2.3", "203.0.113.9", "10.0.1.5"), "203.0.113.9", id="two-proxies-add-lines"),
            pytest.param(("10.1.2.3", "10.0.1.5"), "10.1.2.3", id="every-line-known"),
            pytest.param(("203.0.113.9", "10.0.1.5"), "203.0.113.9", id="external-first-line"),
        ],
    )
    def test_reads_every_forwarded_header_line(self, lines: tuple[str, ...], expected_ip: str) -> None:
        general_settings: Final = {"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["10.99.1.0/24"]}

        assert (
            IPAddressUtils.get_mcp_client_ip(_make_request("10.99.1.5", *lines), general_settings=general_settings)
            == expected_ip
        )

    def test_warns_once_per_unlisted_hop_and_never_for_a_known_chain(self, caplog: pytest.LogCaptureFixture) -> None:
        ip_mod._warn_unlisted_hop.cache_clear()
        general_settings: Final = {"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["10.99.1.0/24"]}

        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            for forwarded in (
                "10.1.2.3, 10.0.1.5",
                "203.0.113.9",
                "10.1.2.3, 104.16.0.1",
                "10.1.2.4, 104.16.0.1",
                "10.1.2.3, 203.0.113.9",
            ):
                IPAddressUtils.get_mcp_client_ip(
                    _make_request("10.99.1.5", forwarded), general_settings=general_settings
                )

        warnings: Final = [
            (record.levelno, record.getMessage().split(" later in it")[0].rsplit(" ", 1)[-1])
            for record in caplog.records
            if "Treating an MCP caller as external" in record.getMessage()
        ]
        assert warnings == [(logging.WARNING, "'104.16.0.1'"), (logging.WARNING, "'203.0.113.9'")]


class TestXffPresentButDisabledWarning:
    """When an XFF header arrives but use_x_forwarded_for is off, the proxy must
    warn (the internal-only check is silently trusting the load balancer's IP)
    yet still serve the request, so a crafted header can't DoS a no-LB deploy."""

    def _reset_warning_flag(self):
        ip_mod._warned_xff_present_but_disabled = False

    def _request_with_xff(self):
        return _make_request("10.0.0.7", "8.8.8.8")

    def _advisories(self, caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
        return [
            record
            for record in caplog.records
            if "X-Forwarded-For header but use_x_forwarded_for is not enabled"
            in record.getMessage()
        ]

    def test_warns_and_does_not_fail_when_xff_present_but_disabled(self, caplog: pytest.LogCaptureFixture):
        self._reset_warning_flag()

        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            result = IPAddressUtils.get_mcp_client_ip(
                self._request_with_xff(),
                general_settings={"use_x_forwarded_for": False},
            )

        assert result == "10.0.0.7"
        assert [record.levelno for record in self._advisories(caplog)] == [
            logging.WARNING
        ]

    def test_warning_is_one_shot(self, caplog: pytest.LogCaptureFixture):
        self._reset_warning_flag()

        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            IPAddressUtils.get_mcp_client_ip(
                self._request_with_xff(),
                general_settings={"use_x_forwarded_for": False},
            )
            IPAddressUtils.get_mcp_client_ip(
                self._request_with_xff(),
                general_settings={"use_x_forwarded_for": False},
            )

        assert len(self._advisories(caplog)) == 1

    def test_re_arms_after_xff_is_enabled_then_disabled_again(self, caplog: pytest.LogCaptureFixture):
        self._reset_warning_flag()

        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            IPAddressUtils.get_mcp_client_ip(
                self._request_with_xff(),
                general_settings={"use_x_forwarded_for": False},
            )
            IPAddressUtils.get_mcp_client_ip(
                self._request_with_xff(),
                general_settings={
                    "use_x_forwarded_for": True,
                    "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
                },
            )
            IPAddressUtils.get_mcp_client_ip(
                self._request_with_xff(),
                general_settings={"use_x_forwarded_for": False},
            )

        assert [record.levelno for record in self._advisories(caplog)] == [
            logging.WARNING,
            logging.WARNING,
        ]

    def test_no_warning_without_xff_header(self, caplog: pytest.LogCaptureFixture):
        self._reset_warning_flag()
        request = MagicMock(spec=Request)
        request.client = MagicMock()
        request.client.host = "10.0.0.7"
        request.headers = {}

        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            IPAddressUtils.get_mcp_client_ip(
                request, general_settings={"use_x_forwarded_for": False}
            )

        assert self._advisories(caplog) == []

    def test_no_warning_when_xff_enabled(self, caplog: pytest.LogCaptureFixture):
        self._reset_warning_flag()

        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            IPAddressUtils.get_mcp_client_ip(
                self._request_with_xff(),
                general_settings={
                    "use_x_forwarded_for": True,
                    "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
                },
            )

        assert self._advisories(caplog) == []


class TestMCPServerIPFiltering:
    """Tests that external callers only see public MCP servers."""

    @patch("litellm.public_mcp_servers", [])
    @patch("litellm.proxy.proxy_server.general_settings", {})
    def test_external_ip_only_sees_public_servers(self):
        pub = _make_server("pub", available_on_public_internet=True)
        priv = _make_server("priv", available_on_public_internet=False)
        manager = _make_manager([pub, priv])

        result = manager.filter_server_ids_by_ip(["pub", "priv"], client_ip="8.8.8.8")
        assert result == ["pub"]

    @patch("litellm.public_mcp_servers", [])
    @patch("litellm.proxy.proxy_server.general_settings", {})
    def test_internal_ip_sees_all_servers(self):
        pub = _make_server("pub", available_on_public_internet=True)
        priv = _make_server("priv", available_on_public_internet=False)
        manager = _make_manager([pub, priv])

        result = manager.filter_server_ids_by_ip(
            ["pub", "priv"], client_ip="192.168.1.1"
        )
        assert result == ["pub", "priv"]

    @patch("litellm.public_mcp_servers", [])
    @patch("litellm.proxy.proxy_server.general_settings", {})
    def test_no_ip_means_no_filtering(self):
        priv = _make_server("priv", available_on_public_internet=False)
        manager = _make_manager([priv])

        result = manager.filter_server_ids_by_ip(["priv"], client_ip=None)
        assert result == ["priv"]


class TestFilterServerIdsByIpWithInfo:
    """Tests that filter_server_ids_by_ip_with_info returns accurate block counts."""

    @patch("litellm.public_mcp_servers", [])
    @patch("litellm.proxy.proxy_server.general_settings", {})
    def test_external_ip_reports_blocked_count(self):
        pub = _make_server("pub", available_on_public_internet=True)
        priv = _make_server("priv", available_on_public_internet=False)
        manager = _make_manager([pub, priv])

        allowed, blocked = manager.filter_server_ids_by_ip_with_info(
            ["pub", "priv"], client_ip="8.8.8.8"
        )
        assert allowed == ["pub"]
        assert blocked == 1

    @patch("litellm.public_mcp_servers", [])
    @patch("litellm.proxy.proxy_server.general_settings", {})
    def test_internal_ip_reports_zero_blocked(self):
        pub = _make_server("pub", available_on_public_internet=True)
        priv = _make_server("priv", available_on_public_internet=False)
        manager = _make_manager([pub, priv])

        allowed, blocked = manager.filter_server_ids_by_ip_with_info(
            ["pub", "priv"], client_ip="192.168.1.1"
        )
        assert allowed == ["pub", "priv"]
        assert blocked == 0

    @patch("litellm.public_mcp_servers", [])
    @patch("litellm.proxy.proxy_server.general_settings", {})
    def test_no_ip_returns_all_with_zero_blocked(self):
        priv = _make_server("priv", available_on_public_internet=False)
        manager = _make_manager([priv])

        allowed, blocked = manager.filter_server_ids_by_ip_with_info(
            ["priv"], client_ip=None
        )
        assert allowed == ["priv"]
        assert blocked == 0

    @patch("litellm.public_mcp_servers", [])
    @patch("litellm.proxy.proxy_server.general_settings", {})
    def test_all_private_external_ip_reports_all_blocked(self):
        priv1 = _make_server("priv1", available_on_public_internet=False)
        priv2 = _make_server("priv2", available_on_public_internet=False)
        manager = _make_manager([priv1, priv2])

        allowed, blocked = manager.filter_server_ids_by_ip_with_info(
            ["priv1", "priv2"], client_ip="1.2.3.4"
        )
        assert allowed == []
        assert blocked == 2


def _make_scheme_request(
    scheme: str, client_host: str = "203.0.113.5", headers: dict[str, str] | None = None
) -> Request:
    request = MagicMock(spec=Request)
    request.client = MagicMock()
    request.client.host = client_host
    request.headers = headers or {}
    request.url = MagicMock()
    request.url.scheme = scheme
    return request


class TestIsRequestHttps:
    """Regression tests for the cookie Secure trust-boundary resolution.

    litellm only sees a plain-HTTP hop when TLS terminates at a reverse
    proxy, so a cookie's Secure attribute must not be derived from the
    literal request scheme alone. It must also not blindly trust a
    client-spoofable X-Forwarded-Proto header with no trust boundary.
    """

    def test_direct_https_is_secure(self, monkeypatch):
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        request = _make_scheme_request("https")
        assert IPAddressUtils.is_request_https(request, general_settings={}) is True

    def test_direct_http_is_not_secure(self, monkeypatch):
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        request = _make_scheme_request("http")
        assert IPAddressUtils.is_request_https(request, general_settings={}) is False

    def test_spoofed_forwarded_proto_without_trusted_proxy_config_is_ignored(
        self, monkeypatch
    ):
        # Regression: an internal HTTP hop with an attacker-supplied
        # X-Forwarded-Proto: https must NOT flip Secure on, because no
        # trust boundary (use_x_forwarded_for + mcp_trusted_proxy_ranges)
        # is configured. Blindly trusting this header is itself a
        # vulnerability.
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        request = _make_scheme_request(
            "http", headers={"X-Forwarded-Proto": "https"}
        )
        assert IPAddressUtils.is_request_https(request, general_settings={}) is False

    def test_forwarded_proto_honored_only_from_trusted_proxy(self, monkeypatch):
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        request = _make_scheme_request(
            "http",
            client_host="10.0.0.5",
            headers={"X-Forwarded-Proto": "https"},
        )
        general_settings = {
            "use_x_forwarded_for": True,
            "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
        }
        assert IPAddressUtils.is_request_https(request, general_settings=general_settings) is True

    def test_forwarded_proto_http_from_trusted_proxy_is_not_secure(self, monkeypatch):
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        request = _make_scheme_request(
            "https",
            client_host="10.0.0.5",
            headers={"X-Forwarded-Proto": "http"},
        )
        general_settings = {
            "use_x_forwarded_for": True,
            "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
        }
        assert IPAddressUtils.is_request_https(request, general_settings=general_settings) is False

    def test_untrusted_direct_peer_falls_back_to_literal_scheme(self, monkeypatch):
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
        request = _make_scheme_request(
            "http",
            client_host="203.0.113.5",
            headers={"X-Forwarded-Proto": "https"},
        )
        general_settings = {
            "use_x_forwarded_for": True,
            "mcp_trusted_proxy_ranges": ["10.0.0.0/8"],
        }
        assert IPAddressUtils.is_request_https(request, general_settings=general_settings) is False

    def test_proxy_base_url_https_overrides_literal_http_scheme(self, monkeypatch):
        monkeypatch.setenv("PROXY_BASE_URL", "https://litellm.example.com")
        request = _make_scheme_request("http")
        assert IPAddressUtils.is_request_https(request, general_settings={}) is True

    def test_proxy_base_url_http_overrides_literal_https_scheme(self, monkeypatch):
        # An explicit operator-configured plain-http public origin wins over
        # the literal connection scheme, same as the https direction above.
        monkeypatch.setenv("PROXY_BASE_URL", "http://litellm.internal")
        request = _make_scheme_request("https")
        assert IPAddressUtils.is_request_https(request, general_settings={}) is False
