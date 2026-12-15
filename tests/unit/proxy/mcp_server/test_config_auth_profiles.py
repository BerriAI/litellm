import logging
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

import pytest

from litellm.proxy._types import MCPTransport
from litellm.proxy.mcp_server.auth_profile_selection import (
    MissingProfile,
    resolve_effective_server,
    resolve_usable_server,
)
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager


class TestConfigAuthProfiles:
    _SECRET: Final = "yaml-bots-secret"

    @classmethod
    def _profile(cls, authentication_token: str = _SECRET) -> Mapping[str, object]:
        return {"id": "bots", "auth_type": "bearer_token", "authentication_token": authentication_token}

    @classmethod
    def _config(cls, overrides: Mapping[str, object] = MappingProxyType({})) -> Mapping[str, Mapping[str, object]]:
        return {
            "tickets": {
                "server_id": "tickets-prod",
                "url": "https://tickets.example.com/mcp",
                "transport": MCPTransport.http,
                "additional_auth": [cls._profile()],
                **overrides,
            }
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {
                "auth_type": "oauth2",
                "oauth2_flow": "client_credentials",
                "delegate_auth_to_upstream": True,
                "client_id": "bot",
                "client_secret": "fixture",
                "token_url": "https://issuer.example/token",
            },
        ],
        ids=["plain", "machine-with-legacy-flag"],
    )
    async def test_declared_profiles_are_loaded_with_their_secrets_for_selection(
        self, config_only_mcp_manager_factory: Callable[[], MCPServerManager], overrides: Mapping[str, object]
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()

        await manager.load_servers_from_config(self._config(overrides))

        server: Final = manager.config_mcp_servers["tickets-prod"]
        (bots,) = server.additional_auth or ()
        assert bots.id == "bots" and bots.authentication_token.get_secret_value() == self._SECRET
        selected: Final = await resolve_usable_server(server, None, lambda _caller: _grants({"tickets-prod": "BOTS"}))
        assert selected.authentication_token == self._SECRET

    @pytest.mark.asyncio
    @pytest.mark.parametrize("clear", [True, False], ids=["empty", "omitted"])
    async def test_removing_the_last_profile_never_changes_a_named_grant_to_default(
        self, config_only_mcp_manager_factory: Callable[[], MCPServerManager], clear: bool
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()
        await manager.load_servers_from_config(self._config())
        plain: Final = {name: value for name, value in self._config()["tickets"].items() if name != "additional_auth"}
        await manager.load_servers_from_config({"tickets": {**plain, "additional_auth": []} if clear else plain})

        server: Final = manager.config_mcp_servers["tickets-prod"]
        result: Final = await resolve_effective_server(server, None, lambda _caller: _grants({"tickets-prod": "bots"}))
        assert result == MissingProfile("tickets-prod", "bots")
        assert await resolve_usable_server(server, None, lambda _caller: _grants({})) is server

    @pytest.mark.asyncio
    async def test_an_empty_declaration_leaves_the_server_without_profiles(
        self, config_only_mcp_manager_factory: Callable[[], MCPServerManager]
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()

        await manager.load_servers_from_config(self._config({"additional_auth": []}))

        server: Final = manager.config_mcp_servers["tickets-prod"]
        assert server.additional_auth is None
        assert await resolve_usable_server(server, None, lambda _caller: _grants({})) is server

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("overrides", "complaint"),
        [
            ({"additional_auth": {"id": "bots"}}, "must be a list"),
            ({"additional_auth": [{"id": "bots", "auth_type": "bearer_token"}]}, "requires authentication_token"),
            (
                {"additional_auth": [{"id": "bots", "auth_type": "bearer_token", "authentication_token": "   "}]},
                "requires authentication_token",
            ),
            ({"additional_auth": [{"id": "default", "auth_type": "bearer_token", "auth_value": "x"}]}, "default"),
            (
                {
                    "additional_auth": [
                        {"id": "bots", "auth_type": "bearer_token", "authentication_token": "x"},
                        {"id": "BOTS", "auth_type": "bearer_token", "authentication_token": "x"},
                    ]
                },
                "repeats",
            ),
            ({"server_id": "   "}, "non-empty string"),
            ({"additional_auth": [], "auth_type": "oauth_delegate"}, "client-managed"),
            ({"transport": MCPTransport.stdio, "command": "run"}, "stdio, BYOK or OpenAPI"),
            ({"spec_path": "/spec.json"}, "stdio, BYOK or OpenAPI"),
            ({"auth_type": "true_passthrough"}, "client-managed"),
            ({"auth_type": "none", "oauth_passthrough": True, "extra_headers": ["authorization"]}, "client-managed"),
            ({"auth_type": "none", "oauth_passthrough": "true", "extra_headers": ["Authorization"]}, "client-managed"),
            ({"auth_type": "oauth_delegate"}, "client-managed"),
            ({"auth_type": "oauth2", "delegate_auth_to_upstream": True}, "client-managed"),
        ],
        ids=[
            "not-a-list",
            "no-credential",
            "blank-token",
            "reserved-id",
            "repeated-id",
            "blank-server-id",
            "empty-on-delegated-host",
            "stdio",
            "openapi",
            "passthrough",
            "legacy-passthrough",
            "quoted-passthrough",
            "delegated",
            "legacy-delegated",
        ],
    )
    async def test_an_invalid_declaration_is_refused_without_the_secret(
        self,
        config_only_mcp_manager_factory: Callable[[], MCPServerManager],
        overrides: Mapping[str, object],
        complaint: str,
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()

        with pytest.raises(ValueError, match="tickets") as refused:
            await manager.load_servers_from_config(self._config(overrides))

        assert complaint in str(refused.value)
        assert self._SECRET not in str(refused.value)

    @pytest.mark.asyncio
    async def test_omitting_profiles_still_allows_an_unpinned_server(
        self, config_only_mcp_manager_factory: Callable[[], MCPServerManager]
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()

        await manager.load_servers_from_config({"tickets": {"url": "https://tickets.example.com/mcp"}})

        (server,) = manager.config_mcp_servers.values()
        assert server.additional_auth is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("empty", [True, False])
    async def test_a_server_without_a_pinned_id_cannot_declare_profiles(
        self, config_only_mcp_manager_factory: Callable[[], MCPServerManager], empty: bool
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()
        unpinned: Final = {
            "url": "https://tickets.example.com/mcp",
            "additional_auth": [] if empty else [self._profile()],
        }

        with pytest.raises(ValueError, match="pinned server_id") as refused:
            await manager.load_servers_from_config({"tickets": unpinned})

        assert self._SECRET not in str(refused.value)

    @pytest.mark.asyncio
    async def test_a_bad_server_after_a_good_one_publishes_nothing(
        self, config_only_mcp_manager_factory: Callable[[], MCPServerManager]
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()
        config: Final = {
            "plain": {"url": "https://plain.example.com/mcp", "transport": MCPTransport.http},
            "broken": {**self._config()["tickets"], "additional_auth": [{"id": "bots"}]},
        }

        with pytest.raises(ValueError, match="broken"):
            await manager.load_servers_from_config(config)

        assert manager.config_mcp_servers == {}
        assert manager.tool_name_to_mcp_server_name_mapping == {}

    @pytest.mark.asyncio
    async def test_a_rejected_reload_keeps_the_previous_servers_and_an_accepted_one_replaces_them(
        self, config_only_mcp_manager_factory: Callable[[], MCPServerManager]
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()
        await manager.load_servers_from_config(self._config())
        before: Final = manager.config_mcp_servers["tickets-prod"]
        manager._upstream_initialize_instructions_by_server_id["tickets-prod"] = "kept"

        with pytest.raises(ValueError, match="tickets"):
            await manager.load_servers_from_config(self._config({"additional_auth": [{"id": "bots"}]}))

        assert manager.config_mcp_servers["tickets-prod"] is before
        assert manager._upstream_initialize_instructions_by_server_id == {"tickets-prod": "kept"}

        await manager.load_servers_from_config(
            self._config({"additional_auth": [self._profile(authentication_token="new")]})
        )

        (bots,) = manager.config_mcp_servers["tickets-prod"].additional_auth or ()
        assert bots.authentication_token.get_secret_value() == "new"

    @pytest.mark.asyncio
    async def test_profiles_are_never_logged(
        self,
        config_only_mcp_manager_factory: Callable[[], MCPServerManager],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()

        with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
            await manager.load_servers_from_config(self._config())

        dump: Final = next(m for m in caplog.messages if "Loaded MCP Servers" in m)
        assert "tickets-prod" in dump
        assert self._SECRET not in caplog.text and "bots" not in dump


async def _grants(grants: Mapping[str, str]) -> tuple[Mapping[str, str], ...]:
    return (grants,)
