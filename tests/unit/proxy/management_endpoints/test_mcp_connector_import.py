from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from litellm.proxy.management_endpoints.mcp_connector_import import (
    ConnectorConversionError,
    ConvertedConnector,
    MCPCatalogInstallRequest,
    MCPConnectorImportRequest,
    MCPConnectorImportSkipped,
    convert_catalog_entries,
    convert_connector_entries,
    sanitize_connector_name,
)
from litellm.proxy.mcp_server.mcp_catalog import load_mcp_catalog
from litellm.types.mcp import MCPAuth, MCPTransport


def _single(payload: dict) -> ConvertedConnector | ConnectorConversionError:
    results = convert_connector_entries(MCPConnectorImportRequest.model_validate(payload))
    assert len(results) == 1
    return results[0]


class TestSanitizeConnectorName:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("my-server", "my_server"),
            ("  spaced name  ", "spaced_name"),
            ("already_ok", "already_ok"),
            ("a.b.c", "a_b_c"),
            ("---", ""),
        ],
    )
    def test_sanitizes_to_mcp_safe_names(self, raw, expected):
        assert sanitize_connector_name(raw) == expected


class TestConvertMcpServersMapping:
    def test_url_connector_with_authorization_token(self):
        result = _single(
            {
                "mcpServers": {
                    "github-mcp": {
                        "url": "https://api.example.com/mcp",
                        "authorization_token": "secret-token",
                        "headers": {"X-Env": "prod"},
                        "description": "GitHub connector",
                    }
                }
            }
        )
        assert isinstance(result, ConvertedConnector)
        assert result.request.server_name == "github_mcp"
        assert result.request.alias == "github_mcp"
        assert result.request.transport == MCPTransport.http
        assert result.request.url == "https://api.example.com/mcp"
        assert result.request.auth_type == MCPAuth.bearer_token
        assert result.request.credentials == {"auth_value": "secret-token"}
        assert result.request.static_headers == {"X-Env": "prod"}
        assert result.request.description == "GitHub connector"

    def test_authorization_header_becomes_bearer_credentials(self):
        result = _single(
            {
                "mcpServers": {
                    "srv": {
                        "url": "https://x.example/mcp",
                        "headers": {"Authorization": "Bearer header-token", "X-Env": "prod"},
                    }
                }
            }
        )
        assert isinstance(result, ConvertedConnector)
        assert result.request.auth_type == MCPAuth.bearer_token
        assert result.request.credentials == {"auth_value": "header-token"}
        assert result.request.static_headers == {"X-Env": "prod"}

    def test_authorization_header_without_bearer_prefix_is_sent_verbatim(self):
        result = _single(
            {"mcpServers": {"srv": {"url": "https://x.example/mcp", "headers": {"authorization": "raw-token"}}}}
        )
        assert isinstance(result, ConvertedConnector)
        assert result.request.auth_type == MCPAuth.authorization
        assert result.request.credentials == {"auth_value": "raw-token"}
        assert result.request.static_headers is None

    def test_basic_authorization_header_is_sent_verbatim(self):
        result = _single(
            {
                "mcpServers": {
                    "srv": {"url": "https://x.example/mcp", "headers": {"Authorization": "Basic dXNlcjpwdw=="}}
                }
            }
        )
        assert isinstance(result, ConvertedConnector)
        assert result.request.auth_type == MCPAuth.authorization
        assert result.request.credentials == {"auth_value": "Basic dXNlcjpwdw=="}
        assert result.request.static_headers is None

    def test_authorization_token_wins_over_authorization_header(self):
        result = _single(
            {
                "mcpServers": {
                    "srv": {
                        "url": "https://x.example/mcp",
                        "authorization_token": "explicit-token",
                        "headers": {"Authorization": "Bearer header-token"},
                    }
                }
            }
        )
        assert isinstance(result, ConvertedConnector)
        assert result.request.auth_type == MCPAuth.bearer_token
        assert result.request.credentials == {"auth_value": "explicit-token"}
        assert result.request.static_headers is None

    def test_camel_case_authorization_token_alias(self):
        result = _single({"mcpServers": {"srv": {"url": "https://x.example/mcp", "authorizationToken": "tok"}}})
        assert isinstance(result, ConvertedConnector)
        assert result.request.credentials == {"auth_value": "tok"}

    def test_url_connector_without_token_uses_no_auth(self):
        result = _single({"mcpServers": {"open": {"url": "https://open.example/mcp"}}})
        assert isinstance(result, ConvertedConnector)
        assert result.request.auth_type == MCPAuth.none
        assert result.request.credentials is None

    def test_sse_type_maps_to_sse_transport(self):
        result = _single({"mcpServers": {"legacy": {"type": "sse", "url": "https://sse.example/mcp"}}})
        assert isinstance(result, ConvertedConnector)
        assert result.request.transport == MCPTransport.sse

    def test_stdio_connector(self, monkeypatch):
        monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
        result = _single(
            {
                "mcpServers": {
                    "local": {
                        "command": "npx",
                        "args": ["-y", "@example/mcp-server"],
                        "env": {"API_KEY": "value"},
                    }
                }
            }
        )
        assert isinstance(result, ConvertedConnector)
        assert result.request.transport == MCPTransport.stdio
        assert result.request.command == "npx"
        assert result.request.args == ["-y", "@example/mcp-server"]
        assert result.request.env == {"API_KEY": "value"}

    def test_disallowed_stdio_command_returns_error(self, monkeypatch):
        monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
        result = _single({"mcpServers": {"evil": {"command": "rm", "args": ["-rf", "/"]}}})
        assert isinstance(result, ConnectorConversionError)
        assert "not in the allowed commands list" in result.error

    def test_stdio_connector_is_reported_as_an_error_while_stdio_is_not_enabled(self, monkeypatch):
        monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)
        result = _single({"mcpServers": {"local": {"command": "npx", "args": ["-y", "@example/mcp-server"]}}})
        assert isinstance(result, ConnectorConversionError)
        assert "LITELLM_ENABLE_MCP_STDIO=true" in result.error

    def test_unsupported_type_returns_error(self):
        result = _single({"mcpServers": {"ws": {"type": "websocket", "url": "wss://x.example"}}})
        assert isinstance(result, ConnectorConversionError)
        assert "Unsupported connector type" in result.error

    def test_missing_url_and_command_returns_error(self):
        result = _single({"mcpServers": {"empty": {}}})
        assert isinstance(result, ConnectorConversionError)
        assert "either a url or a command" in result.error

    def test_url_and_command_together_returns_error(self):
        result = _single({"mcpServers": {"both": {"url": "https://x.example/mcp", "command": "npx"}}})
        assert isinstance(result, ConnectorConversionError)
        assert "both a url and a command" in result.error

    def test_name_empty_after_sanitization_returns_error(self):
        result = _single({"mcpServers": {"---": {"url": "https://x.example/mcp"}}})
        assert isinstance(result, ConnectorConversionError)
        assert "empty after sanitization" in result.error


class TestConvertMcpServersList:
    def test_anthropic_messages_api_list_shape(self):
        result = _single(
            {
                "mcp_servers": [
                    {
                        "type": "url",
                        "url": "https://mcp.example.com/sse",
                        "name": "deepwiki",
                        "authorization_token": "tok",
                    }
                ]
            }
        )
        assert isinstance(result, ConvertedConnector)
        assert result.request.server_name == "deepwiki"
        assert result.request.transport == MCPTransport.http
        assert result.request.credentials == {"auth_value": "tok"}

    def test_list_entry_without_name_returns_error(self):
        result = _single({"mcp_servers": [{"type": "url", "url": "https://x.example/mcp"}]})
        assert isinstance(result, ConnectorConversionError)
        assert "must have a name" in result.error

    def test_partial_conversion_preserves_per_entry_results(self):
        results = convert_connector_entries(
            MCPConnectorImportRequest.model_validate(
                {
                    "mcpServers": {
                        "good": {"url": "https://good.example/mcp"},
                        "bad": {"type": "websocket", "url": "wss://bad.example"},
                    }
                }
            )
        )
        assert len(results) == 2
        assert isinstance(results[0], ConvertedConnector)
        assert isinstance(results[1], ConnectorConversionError)


class TestConvertCatalogEntries:
    CATALOG: Final = load_mcp_catalog()["servers"]

    def _convert(
        self,
        *names: str,
        server_by_url: Mapping[str | None, str] = MappingProxyType({}),
        submitted_names: frozenset[str] = frozenset(),
        **access: object,
    ):
        payload: Final = MCPCatalogInstallRequest.model_validate({"servers": names, **access})
        return convert_catalog_entries(payload, self.CATALOG, server_by_url, submitted_names)

    def test_a_preset_becomes_the_complete_server_request(self) -> None:
        (result,) = self._convert("gmail", access_groups=["support"])
        preset: Final = next(preset for preset in self.CATALOG if preset["name"] == "gmail")
        assert isinstance(result, ConvertedConnector)
        assert (result.request.server_name, result.request.alias) == ("gmail", "gmail")
        assert (result.request.url, result.request.transport) == (preset["url"], MCPTransport.http)
        assert (result.request.auth_type, result.request.oauth2_flow) == (MCPAuth.oauth2, "authorization_code")
        assert result.request.credentials == {"scopes": preset["oauth_client"]["scopes"]}
        assert result.request.mcp_info == {
            "server_name": "gmail",
            "display_name": "Gmail",
            "description": preset["description"],
            "logo_url": preset["icon_url"],
        }
        assert result.request.mcp_access_groups == ["support"]
        assert result.request.allow_all_keys is False

    def test_an_open_server_gets_no_credentials_and_no_oauth_flow(self) -> None:
        (result,) = self._convert("deepwiki", allow_all_keys=True)
        assert isinstance(result, ConvertedConnector)
        assert (result.request.auth_type, result.request.oauth2_flow) == (MCPAuth.none, None)
        assert result.request.credentials is None
        assert result.request.allow_all_keys is True

    @pytest.mark.parametrize("name", ["zoom", "docusign"])
    def test_a_vendor_that_takes_the_client_only_in_the_header_is_set_up_that_way(self, name: str) -> None:
        (result,) = self._convert(name)
        assert isinstance(result, ConvertedConnector)
        assert result.request.credentials == {"token_endpoint_auth_method": "client_secret_basic"}

    def test_a_resource_indicator_is_stored_as_the_form_stores_it(self) -> None:
        preset: Final = next(preset for preset in self.CATALOG if preset["name"] == "deepwiki")
        payload: Final = MCPCatalogInstallRequest.model_validate({"servers": ("deepwiki",)})
        (result,) = convert_catalog_entries(payload, ({**preset, "upstream_resource": "auto"},), {}, frozenset())
        assert isinstance(result, ConvertedConnector)
        assert result.request.credentials == {"upstream_resource": "auto"}

    @pytest.mark.parametrize(
        ("name", "reason"),
        [("no_such_server", "Not in the MCP server catalog"), ("postgresql", "needs a URL"), ("aws", "on localhost")],
    )
    def test_names_that_cannot_be_added_without_the_form_are_errors(self, name: str, reason: str) -> None:
        (result,) = self._convert(name)
        assert isinstance(result, ConnectorConversionError)
        assert result.name == name
        assert reason in result.error

    def test_a_name_held_by_a_submission_says_where_to_find_it(self) -> None:
        result: Final = self._convert("sentry", "linear", submitted_names=frozenset({"sentry"}))
        assert isinstance(result[0], ConnectorConversionError)
        assert "Submitted MCPs" in result[0].error
        assert "Approve or delete" in result[0].error
        assert isinstance(result[1], ConvertedConnector)

    def test_a_url_already_stored_under_another_name_is_skipped_and_names_that_server(self) -> None:
        result: Final = self._convert("notion", "linear", server_by_url={"https://mcp.notion.com/mcp": "team_wiki"})
        assert isinstance(result[0], MCPConnectorImportSkipped)
        assert "'team_wiki' already uses https://mcp.notion.com/mcp" in result[0].reason
        assert isinstance(result[1], ConvertedConnector)

    @pytest.mark.parametrize(
        "body",
        [
            {"servers": []},
            {"servers": ["notion"] * 201},
            {"servers": ["notion"], "url": "https://elsewhere.example/mcp"},
            {"servers": [{"name": "notion", "url": "https://elsewhere.example/mcp"}]},
        ],
    )
    def test_a_request_can_only_name_servers(self, body: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            MCPCatalogInstallRequest.model_validate(body)

    @settings(deadline=None, max_examples=100)
    @given(
        names=st.lists(
            st.one_of(st.sampled_from(tuple(preset["name"] for preset in CATALOG)), st.text(max_size=20)),
            min_size=1,
            max_size=30,
        )
    )
    def test_any_request_gives_one_outcome_per_name_and_only_catalog_urls(self, names: list[str]) -> None:
        outcomes: Final = self._convert(*names)
        assert [outcome.name for outcome in outcomes] == names
        urls: Final = {preset.get("url") for preset in self.CATALOG}
        assert {o.request.url for o in outcomes if isinstance(o, ConvertedConnector)} <= urls


def test_install_request_keeps_each_named_access_group_once() -> None:
    request = MCPCatalogInstallRequest(servers=("linear",), access_groups=(" eng", "eng ", "", "  ", "ops"))

    assert request.access_groups == ("eng", "ops")
