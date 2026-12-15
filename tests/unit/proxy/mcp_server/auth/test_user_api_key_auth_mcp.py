import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Callable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final, Literal, TypeAlias
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st
from starlette.datastructures import Headers

import litellm
from litellm.caching.caching import DualCache
from litellm.constants import MCP_ALL_TOOLS_WILDCARD
from litellm.models.access_group import LiteLLM_AccessGroupTable
from litellm.proxy._types import (
    UI_TEAM_ID,
    LiteLLM_ObjectPermissionTable,
    LiteLLM_OrganizationTable,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    LitellmUserRoles,
    ProxyException,
    SpecialHeaders,
    SpecialMCPServerNames,
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
    CatalogEntitlements,
    MCPRequestHandler,
    UnloadableEntitlementError,
    _agent_capped_servers,
    is_mcp_admitted_user_subject,
)
from litellm.proxy.utils import InternalUsageCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.access_group import AccessGroupResponse
from litellm.types.agents import AgentCaller
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.mcp_server.mcp_toolset import MCPToolset
from tests.unit.proxy.rust_auth_stores import RustAuthStores, install_rust_auth_stores


@pytest.mark.asyncio
@pytest.mark.parametrize("server_count", [1, 10])
async def test_catalog_teams_are_read_once_and_still_restrict_every_servers_tools(
    monkeypatch: pytest.MonkeyPatch, server_count: int
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    server_ids: Final = tuple(f"server-{i}" for i in range(server_count))
    policy: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="policy", mcp_tool_permissions={server: ["allowed"] for server in server_ids}
    )
    team: Final = LiteLLM_TeamTable(team_id="team", object_permission=policy)
    read: Final = AsyncMock(return_value=team)
    monkeypatch.setattr(auth_checks, "get_team_object", read)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    auth: Final = UserAPIKeyAuth(team_id="team").model_copy(update={"requires_fresh_policy": True})

    with CatalogEntitlements().bind():
        grants: Final = await asyncio.gather(
            *(MCPRequestHandler.get_allowed_tools_for_server(server, auth) for server in server_ids)
        )

    assert grants == [["allowed"]] * server_count
    read.assert_awaited_once()
    assert read.await_args.kwargs["check_db_only"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("readable", [True, False])
async def test_catalog_reads_one_named_user_permission_and_preserves_denials(
    monkeypatch: pytest.MonkeyPatch, readable: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    servers: Final = ("allowed-server", "denied-server")
    user: Final = AsyncMock(return_value=LiteLLM_UserTable(user_id="user", object_permission_id="policy"))
    policy: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="policy", mcp_tool_permissions={servers[0]: ["allowed"], servers[1]: []}
    )
    permission: Final = AsyncMock(return_value=policy if readable else None)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(auth_checks, "get_user_object", user)
    monkeypatch.setattr(auth_checks, "get_object_permission", permission)
    auth: Final = UserAPIKeyAuth(user_id="user").model_copy(update={"requires_fresh_policy": True})

    with CatalogEntitlements().bind():
        grants: Final = await asyncio.gather(
            *(MCPRequestHandler.get_allowed_tools_for_server(server, auth) for server in servers)
        )

    assert grants == ([["allowed"], []] if readable else [[], []])
    user.assert_awaited_once()
    permission.assert_awaited_once()
    assert permission.await_args.kwargs["check_db_only"] is True


@pytest.mark.asyncio
async def test_catalog_entitlement_transient_failure_recovers_for_next_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    policy: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="policy", mcp_tool_permissions={"server-a": ["allowed"]}
    )
    team: Final = LiteLLM_TeamTable(team_id="team", object_permission=policy)
    read: Final = AsyncMock(side_effect=[RuntimeError("transient db error"), team])
    monkeypatch.setattr(auth_checks, "get_team_object", read)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    auth: Final = UserAPIKeyAuth(team_id="team").model_copy(update={"requires_fresh_policy": True})

    with CatalogEntitlements().bind():
        failed: Final = await MCPRequestHandler.get_allowed_tools_for_server("server-a", auth)
        recovered: Final = await MCPRequestHandler.get_allowed_tools_for_server("server-a", auth)

    assert failed is None
    assert recovered == ["allowed"]
    assert read.await_count == 2


@pytest.mark.asyncio
async def test_catalog_entitlement_waiter_cancellation_preserves_shared_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    started: Final = asyncio.Event()
    release: Final = asyncio.Event()
    policy: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="policy", mcp_tool_permissions={"server-a": ["allowed"]}
    )
    team: Final = LiteLLM_TeamTable(team_id="team", object_permission=policy)
    calls: int = 0

    async def slow_team_read(**_: object) -> LiteLLM_TeamTable:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return team

    monkeypatch.setattr(auth_checks, "get_team_object", slow_team_read)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    auth: Final = UserAPIKeyAuth(team_id="team").model_copy(update={"requires_fresh_policy": True})

    with CatalogEntitlements().bind():
        waiter1: Final = asyncio.create_task(MCPRequestHandler.get_allowed_tools_for_server("server-a", auth))
        waiter2: Final = asyncio.create_task(MCPRequestHandler.get_allowed_tools_for_server("server-a", auth))
        await started.wait()
        await asyncio.sleep(0)
        waiter1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter1
        release.set()
        second: Final = await waiter2
        third: Final = await MCPRequestHandler.get_allowed_tools_for_server("server-a", auth)

    assert second == ["allowed"]
    assert third == ["allowed"]
    assert calls == 1


@pytest.mark.asyncio
async def test_catalog_entitlement_scope_exit_cancels_pending_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    started: Final = asyncio.Event()
    cancelled: Final = asyncio.Event()

    async def blocked_team_read(**_: object) -> LiteLLM_TeamTable:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("unreachable")

    monkeypatch.setattr(auth_checks, "get_team_object", blocked_team_read)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    auth: Final = UserAPIKeyAuth(team_id="team").model_copy(update={"requires_fresh_policy": True})

    async def run_listing() -> list[str] | None:
        with CatalogEntitlements().bind():
            return await MCPRequestHandler.get_allowed_tools_for_server("server-a", auth)

    listing: Final = asyncio.create_task(run_listing())
    await started.wait()
    listing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await listing
    await asyncio.wait_for(cancelled.wait(), timeout=1.0)
    assert cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_two_team_transient_user_read_retains_second_team(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    owner: Final = LiteLLM_UserTable(user_id="alice", teams=["team-a", "team-b"])
    read_user: Final = AsyncMock(side_effect=[owner, RuntimeError("transient user read"), owner])
    monkeypatch.setattr(auth_checks, "get_user_object", read_user)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "user_api_key_cache", DualCache())
    auth: Final = personal_key_owner_teams.model_copy(update={"requires_fresh_policy": True})

    with CatalogEntitlements().bind():
        grants: Final = await MCPRequestHandler.personal_key_team_server_grants(auth)

    server_sets: Final = [set(access.server_ids) for _, access in grants]
    assert server_sets == [set(), {"srv-b"}]
    assert read_user.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b", "team-c")], indirect=True)
async def test_personal_key_multi_team_persistent_user_outage_bounds_retries(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            organization_id=f"org-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                mcp_servers=[f"srv-{team_id[-1]}"],
            ),
        )

    owner: Final = LiteLLM_UserTable(user_id="alice", teams=["team-a", "team-b", "team-c"])
    read_user: Final = AsyncMock(
        side_effect=[
            owner,
            RuntimeError("outage 1"),
            RuntimeError("outage 2"),
            RuntimeError("unexpected extra retry"),
        ]
    )
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_user_object", read_user)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "user_api_key_cache", DualCache())
    auth: Final = personal_key_owner_teams.model_copy(update={"requires_fresh_policy": True})

    with CatalogEntitlements().bind():
        grants: Final = await MCPRequestHandler.personal_key_team_server_grants(auth)

    assert [set(access.server_ids) for _, access in grants] == [set(), set(), set()]
    assert read_user.await_count == 3


@pytest.mark.parametrize(
    "headers,expected",
    [
        ({"Authorization": "Bearer caller.jwt.signature"}, "caller.jwt.signature"),
        ({"AUTHORIZATION": "bEaReR caller.jwt.signature"}, "caller.jwt.signature"),
        ({"authorization": "Bearer "}, ""),
        ({"authorization": "Basic credentials"}, None),
        ({"authorization-extra": "Bearer wrong.jwt.signature"}, None),
        ({"x-litellm-api-key": "sk-key"}, None),
        ({}, None),
    ],
)
def test_incoming_guardrail_bearer_requires_exact_authorization_header(
    headers: dict[str, str],
    expected: str | None,
) -> None:
    token: Final = MCPRequestHandler.get_incoming_bearer_token(headers)
    assert (token.get_secret_value() if token is not None else None) == expected
    if expected:
        assert expected not in repr(token)


@pytest.mark.asyncio
class TestMCPRequestHandler:
    @pytest.mark.parametrize(
        "key_servers,team_servers,expected_result,scenario",
        [
            # Test case 1: No key servers, no team servers
            ([], [], [], "no_permissions"),
            # Test case 2: Key has servers, no team servers
            (["server1", "server2"], [], ["server1", "server2"], "key_only"),
            # Test case 3: No key servers, team has servers (inherit from team)
            (
                [],
                ["team_server1", "team_server2"],
                ["team_server1", "team_server2"],
                "inherit_from_team",
            ),
            # Test case 4: Key and team both have servers (intersection)
            (
                ["server1", "server2"],
                ["server1", "team_server"],
                ["server1"],
                "intersection",
            ),
            # Test case 5: Key and team have no overlap (empty result)
            (
                ["server1", "server2"],
                ["team_server1", "team_server2"],
                [],
                "no_overlap",
            ),
            # Test case 6: Key and team have complete overlap
            (
                ["server1", "server2"],
                ["server1", "server2"],
                ["server1", "server2"],
                "complete_overlap",
            ),
        ],
    )
    async def test_get_allowed_mcp_servers(
        self,
        key_servers,
        team_servers,
        expected_result,
        scenario,
    ):
        """Test get_allowed_mcp_servers with various key/team permission scenarios"""

        # Create a mock user
        mock_user_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="test-team",
        )

        # Mock the helper methods instead of database calls
        with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_key") as mock_key_servers:
            with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team") as mock_team_servers:
                # Set up return values
                mock_key_servers.return_value = key_servers
                mock_team_servers.return_value = team_servers

                # Call the method
                result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth=mock_user_auth)

                # Assert the result (order-independent comparison)
                assert sorted(result) == sorted(expected_result)

                # Verify helper methods were called
                mock_key_servers.assert_called_once_with(mock_user_auth, require_readable=False)
                mock_team_servers.assert_called_once_with(mock_user_auth)

    @pytest.mark.parametrize(
        "team_servers,key_servers,expected_servers,scenario",
        [
            # Test case 1: Key has no permissions, should inherit from team
            (["server1", "server2"], [], ["server1", "server2"], "inherit_from_team"),
            # Test case 2: Key has permissions, should use intersection with team
            (
                ["server1", "server2", "server3"],
                ["server2", "server4"],
                ["server2"],
                "intersection_logic",
            ),
            # Test case 3: Key has permissions but no overlap with team
            (["server1", "server2"], ["server3", "server4"], [], "no_overlap"),
            # Test case 4: Team has no permissions, use key permissions
            ([], ["server1", "server2"], ["server1", "server2"], "no_team_permissions"),
            # Test case 5: Both team and key have no permissions
            ([], [], [], "no_permissions"),
            # Test case 6: Team has permissions, key has subset
            (
                ["server1", "server2", "server3"],
                ["server1", "server3"],
                ["server1", "server3"],
                "key_subset",
            ),
            # Test case 7: Team has permissions, key has superset (intersection should limit)
            (
                ["server1", "server2"],
                ["server1", "server2", "server3"],
                ["server1", "server2"],
                "key_superset",
            ),
        ],
    )
    async def test_get_allowed_mcp_servers_inheritance_logic(
        self, team_servers, key_servers, expected_servers, scenario
    ):
        """Test the inheritance and intersection logic in get_allowed_mcp_servers"""

        # Create mock user_api_key_auth
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="test-team" if team_servers else None,
            object_permission_id="test-permission" if key_servers else None,
        )

        # Mock the helper functions
        with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_key") as mock_key_servers:
            with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team") as mock_team_servers:
                # Configure mocks to return the test data
                mock_key_servers.return_value = key_servers
                mock_team_servers.return_value = team_servers

                # Call the method
                result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

                # Assert the result (order-independent comparison)
                assert sorted(result) == sorted(expected_servers)

                # Verify the mock functions were called correctly
                mock_key_servers.assert_called_once_with(user_api_key_auth, require_readable=False)
                mock_team_servers.assert_called_once_with(user_api_key_auth)

    @pytest.mark.parametrize(
        "require_key_mcp_access_defined,expected",
        [
            # Default (flag off): a key with no MCP scope of its own inherits
            # the team's servers.
            (False, ["team_server1", "team_server2"]),
            # Flag on: the team is a ceiling, not a default — the key inherits
            # nothing and must grant servers explicitly.
            (True, []),
        ],
    )
    async def test_require_key_mcp_access_defined_gates_team_inheritance(
        self, require_key_mcp_access_defined, expected
    ):
        """The require_key_mcp_access_defined general setting flips an empty key
        from inheriting its team's MCP servers (default) to inheriting none."""
        auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")
        with (
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_key",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_team",
                new_callable=AsyncMock,
                return_value=["team_server1", "team_server2"],
            ),
            patch.object(
                MCPRequestHandler,
                "_get_key_access_group_mcp_server_extras",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "litellm.proxy.proxy_server.general_settings",
                {"require_key_mcp_access_defined": require_key_mcp_access_defined},
            ),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)

        assert sorted(result) == sorted(expected)

    async def test_admitted_subject_not_zeroed_by_require_key_mcp_access_defined(self):
        """10x-flow regression: with require_key_mcp_access_defined ON (team = ceiling for keys), a
        keyless gateway/bridge-admitted subject whose ONLY access path is team membership must still
        inherit the team's servers. The flag zeros empty *virtual keys* that must declare their own
        access; a keyless admitted user has no key to declare it on, so it must not be zeroed."""
        auth = UserAPIKeyAuth(api_key=None, user_id="sso-user")
        auth.mcp_admitted_user_subject = True
        with (
            patch.object(
                MCPRequestHandler, "_get_allowed_mcp_servers_for_key", new_callable=AsyncMock, return_value=[]
            ),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_team",
                new_callable=AsyncMock,
                return_value=["team_server1", "team_server2"],
            ),
            patch.object(
                MCPRequestHandler, "_get_key_access_group_mcp_server_extras", new_callable=AsyncMock, return_value=[]
            ),
            patch("litellm.proxy.proxy_server.general_settings", {"require_key_mcp_access_defined": True}),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert sorted(result) == ["team_server1", "team_server2"]

    @pytest.mark.parametrize(
        "key_servers,grants,expected,scenario",
        [
            # Explicit key subset is still honored under the flag (intersected
            # with the team ceiling) — the flag only removes empty-key inheritance.
            (["team_server1"], [], ["team_server1"], "explicit_subset_survives"),
            # An access-group grant is the escape hatch: it surfaces even though
            # the key inherits nothing from the team.
            ([], ["granted_server"], ["granted_server"], "access_group_grant_survives"),
        ],
    )
    async def test_require_key_mcp_access_defined_preserves_explicit_grants(
        self, key_servers, grants, expected, scenario
    ):
        """With require_key_mcp_access_defined on, a key still reaches servers it
        grants explicitly or via an access group — only blanket team inheritance
        is removed."""
        auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="test-team",
            access_group_ids=["grp"] if grants else [],
        )
        with (
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_key",
                new_callable=AsyncMock,
                return_value=key_servers,
            ),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_team",
                new_callable=AsyncMock,
                return_value=["team_server1", "team_server2"],
            ),
            patch.object(
                MCPRequestHandler,
                "_get_key_access_group_mcp_server_extras",
                new_callable=AsyncMock,
                return_value=grants,
            ),
            patch(
                "litellm.proxy.proxy_server.general_settings",
                {"require_key_mcp_access_defined": True},
            ),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)

        assert sorted(result) == sorted(expected)

    @pytest.mark.parametrize("team_servers", [[], ["team_server1", "team_server2"]])
    async def test_no_mcp_servers_sentinel_returns_empty(self, team_servers):
        """A key scoped to the no-mcp-servers sentinel resolves to zero servers,
        overriding team inheritance and never leaking the sentinel marker."""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")
        key_object_permission = MagicMock()
        key_object_permission.mcp_servers = [SpecialMCPServerNames.no_mcp_servers.value]

        with (
            patch.object(
                MCPRequestHandler,
                "_get_key_object_permission",
                return_value=key_object_permission,
            ),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_team",
                new_callable=AsyncMock,
                return_value=team_servers,
            ),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

        assert result == []

    async def test_get_allowed_mcp_servers_for_key_returns_sentinel_marker(self):
        """_get_allowed_mcp_servers_for_key surfaces the sentinel unexpanded so the
        caller can short-circuit, ignoring any other entries on the key."""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        key_object_permission = MagicMock()
        key_object_permission.mcp_servers = [
            SpecialMCPServerNames.no_mcp_servers.value,
            "some-other-server",
        ]

        with patch.object(
            MCPRequestHandler,
            "_get_key_object_permission",
            return_value=key_object_permission,
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(user_api_key_auth)

        assert result == [SpecialMCPServerNames.no_mcp_servers.value]

    def _toolset_only_object_permission(self, toolset_ids):
        key_object_permission = MagicMock()
        key_object_permission.mcp_servers = []
        key_object_permission.mcp_access_groups = []
        key_object_permission.mcp_tool_permissions = None
        key_object_permission.mcp_toolsets = toolset_ids
        return key_object_permission

    def _mock_manager_with_toolsets(self, toolset_perms):
        mock_manager = MagicMock()
        mock_manager.expand_permission_list = MagicMock(side_effect=lambda servers: servers)
        mock_manager.expand_tool_permissions = MagicMock(side_effect=lambda perms: perms or {})
        mock_manager.resolve_toolset_tool_permissions = AsyncMock(return_value=toolset_perms)
        return mock_manager

    def _real_manager_with_toolsets(self, toolset_perms):
        """A real MCPServerManager so the real expand_tool_permissions runs;
        only the DB-backed toolset lookup is stubbed"""
        from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

        manager = MCPServerManager()
        manager.resolve_toolset_tool_permissions = AsyncMock(return_value=toolset_perms)
        return manager

    async def test_get_allowed_mcp_servers_for_key_includes_toolset_servers(self):
        """A key granted only mcp_toolsets must reach the toolset's servers on
        every path (list, call, REST); regression for the list-ok/call-403 bug"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        key_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["lookup_status"]})

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission),
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])),
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(user_api_key_auth)

        assert result == ["server-a"]
        mock_manager.resolve_toolset_tool_permissions.assert_awaited_once_with(
            toolset_ids=["toolset-1"], requires_fresh_policy=False, require_all_toolsets=False
        )

    async def test_get_allowed_mcp_servers_for_key_skips_toolset_resolution_when_none_granted(self):
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        key_object_permission = self._toolset_only_object_permission([])
        key_object_permission.mcp_servers = ["server-direct"]
        mock_manager = self._mock_manager_with_toolsets({})

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission),
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])),
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(user_api_key_auth)

        assert result == ["server-direct"]
        mock_manager.resolve_toolset_tool_permissions.assert_not_awaited()

    async def test_get_allowed_mcp_servers_toolset_only_key_end_to_end_inheritance(self):
        """The full get_allowed_mcp_servers flow (key/team inheritance, no team
        restriction) surfaces toolset-granted servers for a toolset-only key"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        key_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["lookup_status"]})

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission),
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])),
            patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team", AsyncMock(return_value=[])),
            patch.object(MCPRequestHandler, "_get_key_access_group_mcp_server_extras", AsyncMock(return_value=[])),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

        assert result == ["server-a"]

    async def test_toolset_servers_stay_capped_by_team_ceiling(self):
        """Toolset grants expand the KEY's scope, which the team ceiling still
        intersects; a toolset must never grant a server the team does not allow.
        Pins that toolset expansion lives in the intersected key scope, not the
        additive access-group path"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")
        key_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets(
            {"server-in-team": ["lookup_status"], "server-outside-team": ["other_tool"]}
        )

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission),
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_team",
                AsyncMock(return_value=["server-in-team", "server-unrelated"]),
            ),
            patch.object(MCPRequestHandler, "_get_key_access_group_mcp_server_extras", AsyncMock(return_value=[])),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

        assert result == ["server-in-team"]

    async def test_get_allowed_tools_for_server_unions_toolset_and_direct_tools(self):
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        key_object_permission = self._toolset_only_object_permission(["toolset-1"])
        key_object_permission.mcp_tool_permissions = {"server-a": ["direct_tool"]}
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["lookup_status"]})

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission),
            patch.object(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)),
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            result = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a",
                user_api_key_auth=user_api_key_auth,
            )

        assert result is not None
        assert set(result) == {"direct_tool", "lookup_status"}

    async def test_get_allowed_tools_for_server_toolset_only_key_restricts_to_toolset_tools(self):
        """A toolset grant must RESTRICT the server's tools, not fall through to
        the allow-all default; otherwise merging servers alone would over-grant
        every tool on a toolset-referenced server"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        key_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["lookup_status"]})

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission),
            patch.object(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)),
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            allowed = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a",
                user_api_key_auth=user_api_key_auth,
            )
            is_granted_tool_allowed = await MCPRequestHandler.is_tool_allowed_for_server(
                tool_name="lookup_status",
                server_id="server-a",
                user_api_key_auth=user_api_key_auth,
            )
            is_other_tool_allowed = await MCPRequestHandler.is_tool_allowed_for_server(
                tool_name="delete_everything",
                server_id="server-a",
                user_api_key_auth=user_api_key_auth,
            )

        assert allowed == ["lookup_status"]
        assert is_granted_tool_allowed is True
        assert is_other_tool_allowed is False

    async def test_get_allowed_tools_for_server_without_restrictions_stays_allow_all(self):
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="test-user")
        key_object_permission = self._toolset_only_object_permission([])
        mock_manager = self._mock_manager_with_toolsets({})

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission),
            patch.object(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)),
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            result = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a",
                user_api_key_auth=user_api_key_auth,
            )

        assert result is None

    @pytest.mark.parametrize(
        "direct,via_toolsets,expected",
        [
            (["*"], None, None),
            (["*"], ["read_file"], None),
            (None, None, None),
            ([], None, ()),
            (None, ["read_file"], ("read_file",)),
        ],
    )
    def test_union_tool_grants_wildcard_and_union_cases(self, direct, via_toolsets, expected):
        """A direct ["*"] makes the level unrestricted even beside a toolset
        list (regression: mapping ["*"] to None in expand_tool_permissions let
        a same-level toolset list deny every other tool)"""
        result = MCPRequestHandler._union_tool_grants(direct, via_toolsets)

        if expected is None:
            assert result is None
        else:
            assert result is not None
            assert set(result) == set(expected)

    def test_union_tool_grants_unions_two_concrete_lists(self):
        result = MCPRequestHandler._union_tool_grants(["read_file"], ["write_file"])

        assert result is not None
        assert set(result) == {"read_file", "write_file"}

    async def test_key_wildcard_allows_a_tool_never_enumerated(self):
        """End to end at the key level: object_permission sits on the auth
        object already, no team named, so no patching is needed; the real
        global manager expands ["*"] and the level reads unrestricted"""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="perm-1",
                mcp_tool_permissions={"server-a": ["*"]},
            ),
        )

        allowed = await MCPRequestHandler.get_allowed_tools_for_server(
            server_id="server-a", user_api_key_auth=user_api_key_auth
        )
        brand_new_tool_allowed = await MCPRequestHandler.is_tool_allowed_for_server(
            tool_name="brand_new_tool", server_id="server-a", user_api_key_auth=user_api_key_auth
        )

        assert allowed is None
        assert brand_new_tool_allowed is True

    async def test_key_wildcard_stays_capped_by_team_allowlist(self):
        """A wildcard on the key must never widen a team's enumerated ceiling:
        the intersection keeps only the team's named tools"""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            team_id="team-1",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="perm-1",
                mcp_tool_permissions={"server-a": ["*"]},
            ),
        )
        team_object_permission = self._toolset_only_object_permission([])
        team_object_permission.mcp_tool_permissions = {"server-a": ["read_file"]}
        manager = self._real_manager_with_toolsets({})

        with (
            patch.object(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=team_object_permission)
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                manager,
            ),
        ):
            allowed = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a", user_api_key_auth=user_api_key_auth
            )
            brand_new_tool_allowed = await MCPRequestHandler.is_tool_allowed_for_server(
                tool_name="brand_new_tool", server_id="server-a", user_api_key_auth=user_api_key_auth
            )

        assert allowed == ["read_file"]
        assert brand_new_tool_allowed is False

    async def test_team_wildcard_stays_capped_by_key_allowlist(self):
        """A wildcard on the team leaves the key's enumerated list as the
        effective ceiling"""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            team_id="team-1",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="perm-1",
                mcp_tool_permissions={"server-a": ["read_file"]},
            ),
        )
        team_object_permission = self._toolset_only_object_permission([])
        team_object_permission.mcp_tool_permissions = {"server-a": ["*"]}
        manager = self._real_manager_with_toolsets({})

        with (
            patch.object(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=team_object_permission)
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                manager,
            ),
        ):
            allowed = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a", user_api_key_auth=user_api_key_auth
            )

        assert allowed == ["read_file"]

    async def test_key_empty_tool_list_stays_deny_all(self):
        """[] on the key is deny-all, distinct from the wildcard: it must not
        be widened into allow-all"""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="perm-1",
                mcp_tool_permissions={"server-a": []},
            ),
        )

        allowed = await MCPRequestHandler.get_allowed_tools_for_server(
            server_id="server-a", user_api_key_auth=user_api_key_auth
        )
        read_file_allowed = await MCPRequestHandler.is_tool_allowed_for_server(
            tool_name="read_file", server_id="server-a", user_api_key_auth=user_api_key_auth
        )

        assert allowed == []
        assert read_file_allowed is False

    # ------------------------------------------------------------------
    # LIT-5749: toolsets attached to a TEAM, ORG, or internal USER must be
    # enforced exactly like inline tool allowlists, on both axes
    # ------------------------------------------------------------------

    async def test_team_toolset_restricts_tools_on_granted_server(self):
        """A team's toolset must narrow the server's tools on list and on call,
        unioned with the team's direct tool grants, mirroring the key path"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", team_id="team-1")
        team_object_permission = self._toolset_only_object_permission(["toolset-1"])
        team_object_permission.mcp_tool_permissions = {"server-a": ["direct_tool"]}
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["search_channels", "read_thread"]})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch.object(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=team_object_permission)
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            allowed = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a", user_api_key_auth=user_api_key_auth
            )
            send_message_allowed = await MCPRequestHandler.is_tool_allowed_for_server(
                tool_name="send_message", server_id="server-a", user_api_key_auth=user_api_key_auth
            )
            toolset_tool_allowed = await MCPRequestHandler.is_tool_allowed_for_server(
                tool_name="read_thread", server_id="server-a", user_api_key_auth=user_api_key_auth
            )

        assert allowed is not None
        assert set(allowed) == {"direct_tool", "search_channels", "read_thread"}
        assert send_message_allowed is False
        assert toolset_tool_allowed is True

    async def test_team_toolset_only_restricts_tools_without_direct_grants(self):
        """A team whose ONLY tool grant is a toolset must not fall through to
        allow-all; every tool the toolset does not name is refused"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", team_id="team-1")
        team_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["search_channels"]})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch.object(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=team_object_permission)
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            allowed = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a", user_api_key_auth=user_api_key_auth
            )

        assert allowed == ["search_channels"]

    async def test_team_granted_servers_include_toolset_servers(self):
        """The team's raw server grant must include servers reached only through
        its toolsets, so a toolset-only team still lists its server"""
        team_object_permission = self._toolset_only_object_permission(["toolset-1"])
        team_obj = MagicMock()
        team_obj.object_permission = team_object_permission
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["search_channels"], "server-b": ["get_doc"]})

        with (
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])
            ),
        ):
            servers = await MCPRequestHandler._team_granted_servers(team_obj, [])

        assert servers == {"server-a", "server-b"}

    async def test_team_toolset_only_does_not_inherit_org_full_server_list(self):
        """The reported amplifier: a team whose only MCP grant is a toolset must
        CAP the org list to the toolset's server, never inherit the org's full list"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", team_id="team-1", org_id="org-1")
        team_object_permission = self._toolset_only_object_permission(["toolset-1"])
        team_obj = MagicMock()
        team_obj.blocked = False
        team_obj.object_permission = team_object_permission
        team_obj.access_group_ids = []
        team_obj.organization_id = "org-1"
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["search_channels"]})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch(  # test-quality-ok: team-server resolution requires the proxy's module-global prisma client
                "litellm.proxy.proxy_server.prisma_client", MagicMock()
            ),
            patch(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                "litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team_obj)
            ),
            patch(  # test-quality-ok: access-group lookup hits the DB, not under test here
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                AsyncMock(return_value=[]),
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "_get_key_access_group_mcp_server_extras", AsyncMock(return_value=[])
            ),
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_org",
                AsyncMock(return_value=["server-a", "server-x"]),
            ),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

        assert result == ["server-a"]

    async def test_declared_toolset_resolving_empty_still_blocks_org_substitution(self):
        """A DECLARED toolset that resolves to nothing (deleted/unknown ids) is
        still a lower-level restriction: the org list may cap it, never replace it"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", org_id="org-1")
        key_object_permission = self._toolset_only_object_permission(["toolset-gone"])
        mock_manager = self._mock_manager_with_toolsets({})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission
            ),
            patch.object(  # test-quality-ok: team resolution has its own tests; pin it empty here
                MCPRequestHandler, "_get_allowed_mcp_servers_for_team", AsyncMock(return_value=[])
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "_get_key_access_group_mcp_server_extras", AsyncMock(return_value=[])
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_org",
                AsyncMock(return_value=["server-x", "server-y"]),
            ),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

        assert result == []

    async def test_db_default_empty_key_scope_keeps_org_substitution(self):
        """A key whose object_permission row carries only the DB-default empty mcp_servers
        list (e.g. a vector-stores-only key) places no lower-level MCP restriction: the org
        list still substitutes with the flag off, while the access result stays scoped so
        the opt-in allow-all ceiling can still bind"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", org_id="org-1")
        key_object_permission = self._toolset_only_object_permission([])
        key_object_permission.mcp_toolsets = None
        mock_manager = self._mock_manager_with_toolsets({})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission
            ),
            patch.object(  # test-quality-ok: team resolution has its own tests; pin it empty here
                MCPRequestHandler, "_get_allowed_mcp_servers_for_team", AsyncMock(return_value=[])
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "_get_key_access_group_mcp_server_extras", AsyncMock(return_value=[])
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_org",
                AsyncMock(return_value=["server-x", "server-y"]),
            ),
        ):
            access = await MCPRequestHandler.get_mcp_server_access(user_api_key_auth)

        assert sorted(access.server_ids) == ["server-x", "server-y"]
        assert access.scope == "scoped"

    async def test_team_dangling_toolset_denies_key_own_grants(self):
        """A team toolset that cannot be resolved must deny on the SERVER axis too,
        not silently drop the team ceiling and pass the key's own grants through"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", team_id="team-1")
        key_object_permission = self._toolset_only_object_permission([])
        key_object_permission.mcp_toolsets = None
        key_object_permission.mcp_servers = ["server-key-own"]
        team_obj = MagicMock()
        team_obj.blocked = False
        team_obj.object_permission = self._toolset_only_object_permission(["toolset-gone"])
        team_obj.access_group_ids = []
        team_obj.organization_id = None
        mock_manager = self._mock_manager_with_toolsets({})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=key_object_permission
            ),
            patch(  # test-quality-ok: team-server resolution requires the proxy's module-global prisma client
                "litellm.proxy.proxy_server.prisma_client", MagicMock()
            ),
            patch(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                "litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team_obj)
            ),
            patch(  # test-quality-ok: access-group lookup hits the DB, not under test here
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                AsyncMock(return_value=[]),
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "_get_key_access_group_mcp_server_extras", AsyncMock(return_value=[])
            ),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

        assert result == []

    async def test_org_toolset_restricts_tools_on_granted_server(self):
        """An org's toolset must act as the org tool ceiling, unioned with the
        org's direct tool permissions"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", org_id="org-1")
        org_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["read_tool_1", "read_tool_2"]})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch.object(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)
            ),
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_org_object_permission", AsyncMock(return_value=org_object_permission)
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            allowed = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a", user_api_key_auth=user_api_key_auth
            )
            write_tool_allowed = await MCPRequestHandler.is_tool_allowed_for_server(
                tool_name="write_tool", server_id="server-a", user_api_key_auth=user_api_key_auth
            )

        assert allowed is not None
        assert set(allowed) == {"read_tool_1", "read_tool_2"}
        assert write_tool_allowed is False

    async def test_org_toolset_servers_join_org_ceiling(self):
        """Servers reached only through the org's toolsets are part of the org
        ceiling, exactly as servers named by its inline tool permissions"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", org_id="org-1")
        org_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["search_channels"]})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_org_object_permission", AsyncMock(return_value=org_object_permission)
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_org(user_api_key_auth)

        assert result == ["server-a"]

    async def test_user_toolset_restricts_tools(self):
        """An internal user's toolset must narrow tools like their inline
        mcp_tool_permissions: intersecting a lower-level list, or becoming the
        allowlist when no lower level restricts"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="user-1")
        user_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["tool_1", "tool_2"]})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_user_object_permission", AsyncMock(return_value=user_object_permission)
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            becomes_allowlist = await MCPRequestHandler._apply_user_tool_ceiling(None, "server-a", user_api_key_auth)
            intersected = await MCPRequestHandler._apply_user_tool_ceiling(
                ["tool_1", "other_tool"], "server-a", user_api_key_auth
            )
            untouched_server = await MCPRequestHandler._apply_user_tool_ceiling(
                ["any_tool"], "server-without-toolset", user_api_key_auth
            )

        assert becomes_allowlist is not None and set(becomes_allowlist) == {"tool_1", "tool_2"}
        assert intersected == ["tool_1"]
        assert untouched_server == ["any_tool"]

    async def test_user_toolset_servers_count_as_entitled(self):
        """Servers reached only through the user's toolsets count toward the
        user's entitlement, so a toolset-only user ceiling caps to that server"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="user-1")
        user_object_permission = self._toolset_only_object_permission(["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["tool_1"]})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_user_object_permission", AsyncMock(return_value=user_object_permission)
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            entitled = await MCPRequestHandler._get_allowed_mcp_servers_for_user(user_api_key_auth)
            capped, restricts = await MCPRequestHandler._apply_user_server_ceiling(
                ["server-a", "server-b"], user_api_key_auth
            )

        assert list(entitled) == ["server-a"]
        assert capped == ("server-a",)
        assert restricts is True

    async def test_team_declared_toolset_resolving_empty_denies_tools(self):
        """A team toolset whose ids resolve to nothing (deleted/unknown) is a KNOWN restriction
        with unknown contents: tools on the granted server deny instead of falling open"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", team_id="team-1")
        team_object_permission = self._toolset_only_object_permission(["toolset-deleted"])
        mock_manager = self._mock_manager_with_toolsets({})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch.object(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=team_object_permission)
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            allowed = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server-a", user_api_key_auth=user_api_key_auth
            )

        assert allowed == []

    async def test_org_declared_toolset_resolving_empty_denies_servers(self):
        """An org whose only MCP grant is an unresolvable toolset must deny, never read as
        'org places no restriction' and leave the caller uncapped"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", org_id="org-1")
        org_object_permission = self._toolset_only_object_permission(["toolset-deleted"])
        mock_manager = self._mock_manager_with_toolsets({})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_org_object_permission", AsyncMock(return_value=org_object_permission)
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            with pytest.raises(Exception, match="resolved to no grants"):
                await MCPRequestHandler._get_allowed_mcp_servers_for_org(user_api_key_auth)

    async def test_user_declared_toolset_resolving_empty_still_places_ceiling(self):
        """An admin (or any user) whose row declares an unresolvable toolset keeps a ceiling:
        the entitlement reads UNRESOLVED (deny), never 'no restriction'"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", user_id="user-1")
        user_object_permission = self._toolset_only_object_permission(["toolset-deleted"])
        mock_manager = self._mock_manager_with_toolsets({})

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_user_object_permission", AsyncMock(return_value=user_object_permission)
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
        ):
            entitled = await MCPRequestHandler._get_allowed_mcp_servers_for_user(user_api_key_auth)
            places_ceiling = await MCPRequestHandler._user_places_mcp_ceiling(user_api_key_auth)

        assert entitled is None
        assert places_ceiling is True

    async def test_declares_toolsets_gate_falls_back_to_db_for_unhydrated_key(self):
        """The main auth flow can cache a key with object_permission_id set but object_permission
        unloaded; the declared-toolsets gate must fetch the row rather than answer False"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", object_permission_id="op-1")
        key_object_permission = self._toolset_only_object_permission(["toolset-1"])

        with (
            patch(  # test-quality-ok: team-server resolution requires the proxy's module-global prisma client
                "litellm.proxy.proxy_server.prisma_client", MagicMock()
            ),
            patch(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                "litellm.proxy.auth.auth_checks.get_object_permission",
                AsyncMock(return_value=key_object_permission),
            ),
        ):
            declares = await MCPRequestHandler._key_or_team_declares_toolsets(user_api_key_auth)

        assert declares is True

    async def test_declares_toolsets_gate_swallows_team_lookup_fault(self):
        """An indeterminate fault while checking the team must answer False (org substitution
        unchanged, matching base fault behavior), never escape as deny-all"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", team_id="team-gone")

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch.object(  # test-quality-ok: stub the DB team loader to drive the real team-server resolution path
                MCPRequestHandler,
                "_get_team_object_permission",
                AsyncMock(side_effect=Exception("team lookup blew up")),
            ),
        ):
            declares = await MCPRequestHandler._key_or_team_declares_toolsets(user_api_key_auth)

        assert declares is False

    async def test_declares_toolsets_gate_skips_team_lookup_for_teamless_key(self):
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key")

        with (
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch.object(  # test-quality-ok: stub the level's perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_team_object_permission", AsyncMock()
            ) as team_lookup,
        ):
            declares = await MCPRequestHandler._key_or_team_declares_toolsets(user_api_key_auth)

        assert declares is False
        team_lookup.assert_not_awaited()

    async def test_permission_inheritance_edge_cases(self):
        """Test edge cases in permission inheritance"""

        # Test case: None values in database
        mock_prisma_client = MagicMock()
        mock_prisma_client.db.litellm_objectpermissiontable.find_unique.return_value = None
        mock_prisma_client.db.litellm_teamtable.find_unique.return_value = None

        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="test-team",
            object_permission_id="test-permission",
        )

        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client):
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)
            assert result == []

        # Test case: Exception handling
        mock_prisma_client.db.litellm_objectpermissiontable.find_unique.side_effect = Exception("DB Error")

        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client):
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)
            assert result == []  # Should handle exception gracefully

    @pytest.mark.parametrize(
        "key_servers,team_servers,grant_servers,expected,scenario",
        [
            # Key has no own scope, restrictive team ceiling {test}, server
            # granted only via key.access_group_ids → caller sees team's server
            # AND the grant (grant is added on top of the ceiling).
            (
                [],
                ["test"],
                ["context7"],
                ["context7", "test"],
                "grant_over_team_ceiling",
            ),
            # key {a} ∩ team {b} = {} ; the grant still surfaces, proving grants
            # are unioned with the ceiling, not intersected against it.
            (
                ["a"],
                ["b"],
                ["context7"],
                ["context7"],
                "grant_survives_empty_intersection",
            ),
            # No grant → ceiling behavior is unchanged (no additive leakage).
            (["x", "y"], ["x"], [], ["x"], "no_grant_keeps_intersection"),
        ],
    )
    async def test_access_group_grants_are_additive_over_ceiling(
        self, key_servers, team_servers, grant_servers, expected, scenario
    ):
        """Regression: key.access_group_ids grants are unioned on top of the
        key/team MCP ceiling, so a grant reaches the caller even when the team
        ceiling does not include it (and even when key ∩ team is empty)."""
        mock_user_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="test-team",
            access_group_ids=["grp-mcp"],
        )
        with (
            patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_key") as mock_key,
            patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team") as mock_team,
            patch.object(MCPRequestHandler, "_get_key_access_group_mcp_server_extras") as mock_grants,
        ):
            mock_key.return_value = key_servers
            mock_team.return_value = team_servers
            mock_grants.return_value = grant_servers
            result = await MCPRequestHandler.get_allowed_mcp_servers(mock_user_auth)
        assert sorted(result) == sorted(expected)

    async def test_access_group_extras_returns_empty_when_no_auth(self):
        """No auth object → no additive grants."""
        result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(None)
        assert result == []

    async def test_access_group_extras_returns_empty_without_access_group_ids(self):
        """A key with no resolvable access groups yields no additive grants
        (the `if not raw_server_ids: return []` branch)."""
        auth = UserAPIKeyAuth(api_key="k", access_group_ids=[])
        with (
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                new=AsyncMock(return_value=[]),
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(auth)
        assert result == []
        # expand_permission_list must not be reached when there are no raw ids.
        mock_mgr.expand_permission_list.assert_not_called()

    async def test_access_group_extras_expands_resolved_server_ids(self):
        """Resolved access-group server ids/names are expanded to server ids."""
        auth = UserAPIKeyAuth(api_key="k", access_group_ids=["grp-mcp"])
        with (
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                new=AsyncMock(return_value=["alias-a", "srv-b"]),
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.expand_permission_list.return_value = ["srv-a", "srv-b"]
            result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(auth)
        assert result is not None and sorted(result) == ["srv-a", "srv-b"]
        mock_mgr.expand_permission_list.assert_called_once_with(["alias-a", "srv-b"])

    async def test_access_group_extras_swallows_errors(self):
        """Resolution failures degrade to no grants rather than raising."""
        auth = UserAPIKeyAuth(api_key="k", access_group_ids=["grp-mcp"])
        with patch(
            "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
            new=AsyncMock(side_effect=Exception("db down")),
        ):
            result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(auth)
        assert result == []

    @pytest.mark.parametrize(
        "headers,expected_api_key,expected_mcp_auth_header,expected_server_auth_headers",
        [
            # Test case 1: x-litellm-api-key header present
            (
                [(b"x-litellm-api-key", b"test-api-key-123")],
                "test-api-key-123",
                None,
                {},
            ),
            # Test case 2: Authorization header present (fallback)
            (
                [(b"authorization", b"Bearer test-auth-token")],
                "test-auth-token",
                None,
                {},
            ),
            # Test case 3: Both headers present (primary should win)
            (
                [
                    (b"x-litellm-api-key", b"primary-key"),
                    (b"authorization", b"Bearer fallback-token"),
                ],
                "primary-key",
                None,
                {},
            ),
            # Test case 4: Case insensitive headers
            (
                [(b"X-LITELLM-API-KEY", b"case-insensitive-key")],
                "case-insensitive-key",
                None,
                {},
            ),
            # Test case 5: No relevant headers
            (
                [(b"content-type", b"application/json")],
                "",
                None,
                {},
            ),
            # Test case 6: Empty headers
            ([], "", None, {}),
            # Test case 7: Legacy MCP auth header present
            (
                [
                    (b"x-litellm-api-key", b"test-api-key-123"),
                    (b"x-mcp-auth", b"mcp-auth-token"),
                ],
                "test-api-key-123",
                "mcp-auth-token",
                {},
            ),
            # Test case 8: Only legacy MCP auth header present (no API key)
            (
                [(b"x-mcp-auth", b"mcp-auth-token")],
                "",
                "mcp-auth-token",
                {},
            ),
            # Test case 9: Server-specific auth headers present
            (
                [
                    (b"x-litellm-api-key", b"test-api-key-123"),
                    (b"x-mcp-github-authorization", b"Bearer github-token"),
                    (b"x-mcp-zapier_x_api-key", b"zapier-api-key"),
                ],
                "test-api-key-123",
                None,
                {
                    "github": {"Authorization": "Bearer github-token"},
                    "zapier_x_api": {"key": "zapier-api-key"},
                },
            ),
            # Test case 10: Both legacy and server-specific auth headers
            (
                [
                    (b"x-litellm-api-key", b"test-api-key-123"),
                    (b"x-mcp-auth", b"legacy-token"),
                    (b"x-mcp-github-authorization", b"Bearer github-token"),
                ],
                "test-api-key-123",
                "legacy-token",
                {"github": {"Authorization": "Bearer github-token"}},
            ),
            # Test case 11: Server-specific auth headers with different header types
            (
                [
                    (b"x-litellm-api-key", b"test-api-key-123"),
                    (b"x-mcp-deepwiki-authorization", b"Basic base64-encoded"),
                    (b"x-mcp-custom_x_custom-header", b"custom-value"),
                ],
                "test-api-key-123",
                None,
                {
                    "deepwiki": {"Authorization": "Basic base64-encoded"},
                    "custom_x_custom": {"header": "custom-value"},
                },
            ),
            # Test case 12: Case insensitive server-specific headers
            (
                [
                    (b"x-litellm-api-key", b"test-api-key-123"),
                    (b"X-MCP-GITHUB-AUTHORIZATION", b"Bearer github-token"),
                ],
                "test-api-key-123",
                None,
                {"github": {"Authorization": "Bearer github-token"}},
            ),
        ],
    )
    async def test_process_mcp_request_with_server_auth_headers(
        self,
        headers,
        expected_api_key,
        expected_mcp_auth_header,
        expected_server_auth_headers,
    ):
        """Test process_mcp_request method with server-specific auth headers"""

        # Create ASGI scope with headers
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/test",
            "headers": headers,
        }

        # Create an async mock for user_api_key_auth
        async def mock_user_api_key_auth(api_key, request):
            return UserAPIKeyAuth(
                token=("test-token-sha256-empty-hash" if api_key else None),
                api_key=api_key,
                user_id="test-user-id" if api_key else None,
                team_id="test-team-id" if api_key else None,
                user_role=None,
                request_route=None,
            )

        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
            side_effect=mock_user_api_key_auth,
        ):
            # Call the method
            (
                auth_result,
                mcp_auth_header,
                mcp_servers,
                mcp_server_auth_headers,
                oauth2_headers,
                raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)

            # Assert the results
            assert auth_result.api_key == expected_api_key
            assert auth_result.user_id == ("test-user-id" if expected_api_key else None)
            assert auth_result.team_id == ("test-team-id" if expected_api_key else None)
            assert mcp_auth_header == expected_mcp_auth_header
            assert mcp_server_auth_headers == expected_server_auth_headers
            # For these tests, mcp_servers should be None
            assert mcp_servers is None

    @pytest.mark.parametrize(
        "headers,expected_result",
        [
            # Test case 1: All headers present
            (
                [
                    (b"x-litellm-api-key", b"test-api-key"),
                    (b"x-mcp-auth", b"test-mcp-auth"),
                    (b"x-mcp-servers", b"server1,server2"),
                ],
                {
                    "api_key": "test-api-key",
                    "mcp_auth": "test-mcp-auth",
                    "mcp_servers": ["server1", "server2"],
                },
            ),
            # Test case 2: Only API key present
            (
                [(b"x-litellm-api-key", b"test-api-key")],
                {
                    "api_key": "test-api-key",
                    "mcp_auth": None,
                    "mcp_servers": None,
                },
            ),
            # Test case 3: Invalid format in mcp_servers
            (
                [
                    (b"x-litellm-api-key", b"test-api-key"),
                    (b"x-mcp-servers", b"[invalid,format]"),
                ],
                {
                    "api_key": "test-api-key",
                    "mcp_auth": None,
                    "mcp_servers": ["[invalid", "format]"],
                },
            ),
            # Test case 4: Single server
            (
                [
                    (b"x-litellm-api-key", b"test-api-key"),
                    (b"x-mcp-servers", b"server1"),
                ],
                {
                    "api_key": "test-api-key",
                    "mcp_auth": None,
                    "mcp_servers": ["server1"],
                },
            ),
            # Test case 5: Empty server string
            (
                [
                    (b"x-litellm-api-key", b"test-api-key"),
                    (b"x-mcp-servers", b""),
                ],
                {
                    "api_key": "test-api-key",
                    "mcp_auth": None,
                    "mcp_servers": [],
                },
            ),
            # Test case 6: Using Authorization header instead of x-litellm-api-key
            (
                [
                    (b"authorization", b"Bearer test-api-key"),
                    (b"x-mcp-servers", b"server1"),
                ],
                {
                    "api_key": "Bearer test-api-key",
                    "mcp_auth": None,
                    "mcp_servers": ["server1"],
                },
            ),
            # Test case 7: Case insensitive header names
            (
                [
                    (b"X-LITELLM-API-KEY", b"test-api-key"),
                    (b"X-MCP-AUTH", b"test-mcp-auth"),
                    (b"X-MCP-SERVERS", b"server1"),
                ],
                {
                    "api_key": "test-api-key",
                    "mcp_auth": "test-mcp-auth",
                    "mcp_servers": ["server1"],
                },
            ),
            # Test case 8: Multiple servers with spaces
            (
                [
                    (b"x-litellm-api-key", b"test-api-key"),
                    (b"x-mcp-servers", b"server1, server2,  server3"),
                ],
                {
                    "api_key": "test-api-key",
                    "mcp_auth": None,
                    "mcp_servers": ["server1", "server2", "server3"],
                },
            ),
        ],
    )
    async def test_header_extraction(self, headers, expected_result):
        """Test header extraction and processing from ASGI scope"""

        # Create ASGI scope with headers
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/test",
            "headers": headers,
        }

        # Get headers using the internal method
        extracted_headers = MCPRequestHandler._safe_get_headers_from_scope(scope)

        # Verify API key extraction
        api_key = MCPRequestHandler.get_litellm_api_key_from_headers(extracted_headers)
        assert api_key == expected_result["api_key"]

        # Verify MCP auth header
        mcp_auth = extracted_headers.get(SpecialHeaders.mcp_auth.value)
        assert mcp_auth == expected_result["mcp_auth"]

        # Verify MCP servers
        mcp_servers_header = extracted_headers.get(SpecialHeaders.mcp_servers.value)
        mcp_servers = None
        if mcp_servers_header is not None:  # Changed from 'if mcp_servers_header:' to handle empty strings
            try:
                # First try to parse as JSON array for backward compatibility
                try:
                    mcp_servers = json.loads(mcp_servers_header)
                    if not isinstance(mcp_servers, list):
                        mcp_servers = None
                except (json.JSONDecodeError, TypeError, ValueError):
                    # If JSON parsing fails, treat as comma-separated list
                    mcp_servers = [s.strip() for s in mcp_servers_header.split(",") if s.strip()]
            except Exception:
                mcp_servers = None

            # If we got an empty string or parsing resulted in no servers, return empty list
            if mcp_servers_header == "" or (mcp_servers is not None and len(mcp_servers) == 0):
                mcp_servers = []

        assert mcp_servers == expected_result["mcp_servers"]

        # Test the full process_mcp_request method
        mock_auth_result = UserAPIKeyAuth(
            api_key=expected_result["api_key"],
            user_id="test-user-id",
            team_id="test-team-id",
        )

        with patch("litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth") as mock_user_api_key_auth:
            mock_user_api_key_auth.return_value = mock_auth_result

            # Call the method
            (
                auth_result,
                mcp_auth_header,
                mcp_servers_result,
                mcp_server_auth_headers,
                oauth2_headers,
                raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)
            assert auth_result == mock_auth_result
            assert mcp_auth_header == expected_result["mcp_auth"]
            assert mcp_servers_result == expected_result["mcp_servers"]
            # For these tests, mcp_server_auth_headers should be empty
            assert mcp_server_auth_headers == {}

    def test_duplicate_authorization_header_is_rejected(self):
        """A request carrying more than one Authorization header is malformed for bearer auth and,
        for the client-forwarded token modes, would make which upstream token is forwarded ambiguous.
        The ingress header converter must reject it with a 400 rather than silently keeping one."""
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/tp_server",
            "headers": [
                (b"authorization", b"Bearer upstream-token-a"),
                (b"authorization", b"Bearer upstream-token-b"),
                (b"content-type", b"application/json"),
            ],
        }
        with pytest.raises(HTTPException) as exc_info:
            MCPRequestHandler._safe_get_headers_from_scope(scope)
        assert exc_info.value.status_code == 400
        assert "Authorization" in str(exc_info.value.detail)

    def test_single_authorization_header_is_forwarded_verbatim(self):
        """The rejection must not disturb the normal single-Authorization case: the value passes
        through unchanged (guards against the duplicate check over-matching)."""
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/tp_server",
            "headers": [
                (b"authorization", b"Bearer upstream-token"),
                (b"content-type", b"application/json"),
            ],
        }
        headers = MCPRequestHandler._safe_get_headers_from_scope(scope)
        assert headers.get("authorization") == "Bearer upstream-token"


@pytest.mark.asyncio
class TestMCPOAuth2AuthFlow:
    """Test suite for OAuth2 authentication flow in MCP requests.

    Tests the fix for the 'Capabilities: none' bug where OAuth2 tokens
    from upstream MCP providers (e.g., Atlassian) were mistakenly validated
    as LiteLLM API keys, causing auth failures and empty tool listings.
    """

    async def test_oauth2_upstream_token_on_legacy_delegate_is_admitted_anonymously(self) -> None:
        """
        A bare upstream OAuth token on the legacy delegated mode is admitted
        anonymously without LiteLLM key validation and kept for egress.
        """
        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/atlassian_mcp",
            "headers": [
                (b"authorization", b"Bearer atlassian-oauth2-access-token-xyz"),
            ],
        }

        oauth2_server = MagicMock()
        oauth2_server.auth_type = MCPAuth.oauth2
        oauth2_server.delegate_auth_to_upstream = True
        oauth2_server.has_client_credentials = False

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=UserAPIKeyAuth(user_id="admitted-user"),
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = oauth2_server
            (
                auth_result,
                mcp_auth_header,
                mcp_servers,
                mcp_server_auth_headers,
                oauth2_headers,
                raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)

            assert auth_result.user_id is None
            assert auth_result.api_key is None
            assert auth_result.mcp_forwards_caller_authorization is True
            mock_auth.assert_not_awaited()
            assert oauth2_headers == {"Authorization": "Bearer atlassian-oauth2-access-token-xyz"}

    async def test_explicit_litellm_key_with_oauth2_authorization(self):
        """
        When both x-litellm-api-key AND Authorization header are present,
        LiteLLM key should be used for auth and Authorization preserved for OAuth2.
        """
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/atlassian_mcp",
            "headers": [
                (b"x-litellm-api-key", b"sk-litellm-valid-key"),
                (b"authorization", b"Bearer atlassian-oauth2-token"),
            ],
        }

        async def mock_user_api_key_auth(api_key, request):
            return UserAPIKeyAuth(api_key=api_key, user_id="test-user")

        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
            side_effect=mock_user_api_key_auth,
        ) as mock_auth:
            (
                auth_result,
                mcp_auth_header,
                mcp_servers,
                mcp_server_auth_headers,
                oauth2_headers,
                raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)

            # LiteLLM key should be used for auth
            mock_auth.assert_called_once()
            call_args = mock_auth.call_args
            assert call_args.kwargs["api_key"] == "Bearer sk-litellm-valid-key"

            # OAuth2 headers should still contain the Authorization token
            assert oauth2_headers.get("Authorization") == "Bearer atlassian-oauth2-token"

    @pytest.mark.parametrize(
        "header_value",
        [b"sk-litellm-valid-key", b"Bearer sk-litellm-valid-key", b"bearer sk-litellm-valid-key"],
    )
    async def test_x_litellm_api_key_survives_bearer_only_strip(self, header_value):
        from litellm.proxy.auth.user_api_key_auth import get_bearer_token

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/some_server",
            "headers": [(b"x-litellm-api-key", header_value)],
        }

        async def mock_user_api_key_auth(api_key, request):
            return UserAPIKeyAuth(api_key=api_key, user_id="test-user")

        with (
            patch(  # test-quality-ok: capturing the exact api_key handed to key validation is the regression under test
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth,
            ) as mock_auth
        ):
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope)

        mock_auth.assert_called_once()
        assert get_bearer_token(api_key=mock_auth.call_args.kwargs["api_key"]) == "sk-litellm-valid-key"
        assert auth_result.user_id == "test-user"

    async def test_litellm_key_in_authorization_backward_compat(self):
        """
        Backward compatibility: when only Authorization header is present
        with a valid LiteLLM key (not OAuth2), auth should succeed normally.
        """
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/some_server",
            "headers": [
                (b"authorization", b"Bearer sk-litellm-valid-key"),
            ],
        }

        async def mock_user_api_key_auth(api_key, request):
            return UserAPIKeyAuth(api_key=api_key, user_id="test-user")

        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
            side_effect=mock_user_api_key_auth,
        ) as mock_auth:
            (
                auth_result,
                _,
                _,
                _,
                _,
                _,
            ) = await MCPRequestHandler.process_mcp_request(scope)

            # Should succeed with the LiteLLM key from Authorization header
            from litellm.proxy.utils import hash_token

            assert auth_result.api_key == hash_token("sk-litellm-valid-key")
            mock_auth.assert_called_once()

    async def test_non_auth_http_exception_still_raises(self):
        """
        If user_api_key_auth raises a non-401/403 HTTPException (e.g., 500),
        it should NOT be caught by the OAuth2 fallback.
        """
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/some_server",
            "headers": [
                (b"authorization", b"Bearer some-token"),
            ],
        }

        async def mock_user_api_key_auth_server_error(api_key, request):
            raise HTTPException(status_code=500, detail="Internal server error")

        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
            side_effect=mock_user_api_key_auth_server_error,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 500

    async def test_proxy_exception_non_delegate_oauth2_challenges_with_per_server_metadata(self):
        """
        Production raises ProxyException (not HTTPException) on auth failure. For
        a gateway-managed oauth2 server the bearer is treated as a LiteLLM
        credential and its failure stays a 401, never an anonymous
        upstream-passthrough session. The 401 now carries the RFC 9728
        invalid_token challenge with the per-server resource metadata (LIT-4864):
        a keyless client holding a stale upstream token (the relayed gho_ shape)
        re-discovers the gateway as this resource's authorization server instead
        of dead-ending on a bare 401.
        """
        from litellm.proxy._types import ProxyException
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/atlassian_mcp",
            "headers": [
                (b"host", b"testserver"),
                (b"authorization", b"Bearer atlassian-oauth2-access-token-xyz"),
            ],
        }

        async def mock_user_api_key_auth_proxy_exception(api_key, request):
            raise ProxyException(
                message="Authentication Error: Invalid API key",
                type="auth_error",
                param="api_key",
                code=401,
            )

        oauth2_server = MCPServer(
            server_id="atlassian-id",
            name="atlassian_mcp",
            server_name="atlassian_mcp",
            url="https://upstream.example/mcp",
            transport="http",
            auth_type=MCPAuth.oauth2,
        )

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_proxy_exception,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = oauth2_server
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401
            www_authenticate = (exc_info.value.headers or {})["WWW-Authenticate"]
            assert www_authenticate == (
                'Bearer error="invalid_token", '
                'resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp/atlassian_mcp"'
            )

    async def test_proxy_exception_non_auth_still_raises(self):
        """
        ProxyException with non-401/403 code should NOT be caught.
        """
        from litellm.proxy._types import ProxyException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/some_server",
            "headers": [
                (b"authorization", b"Bearer some-token"),
            ],
        }

        async def mock_user_api_key_auth_500(api_key, request):
            raise ProxyException(
                message="Internal error",
                type="server_error",
                param=None,
                code=500,
            )

        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
            side_effect=mock_user_api_key_auth_500,
        ):
            with pytest.raises(ProxyException):
                await MCPRequestHandler.process_mcp_request(scope)


@pytest.mark.asyncio
class TestMCPPublicRouteGuard:
    """
    Regression tests for GHSA-7cwm-3279-qf3c / HW6xR21d:
    the public-route bypass at the top of process_mcp_request must match
    the exact `/.well-known/` path prefix, not a substring of the URL.
    """

    async def test_well_known_substring_in_query_does_not_bypass_auth(self):
        """
        URL with `.well-known` smuggled into the query string must still
        require valid LiteLLM auth.
        """
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/private_server",
            "query_string": b"redirect=.well-known/oauth-protected-resource",
            "headers": [(b"authorization", b"Bearer sk-bogus")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            # Explicit unresolvable target — proves auth still fails even
            # when the registry has no info to fall back to.
            mock_mgr.get_mcp_server_by_name.return_value = None
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_well_known_segment_in_middle_of_path_does_not_bypass_auth(self):
        """
        Path containing `.well-known` as a non-prefix component (e.g. a server
        name or sub-path) must still require auth.
        """
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/.well-known-fake/tools",
            "headers": [(b"authorization", b"Bearer sk-bogus")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = None
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_legitimate_well_known_path_still_bypasses_auth(self):
        """
        Real OAuth discovery routes registered under /.well-known/ must remain
        public so unauthenticated clients can fetch them per RFC 8414/9728.
        """
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/.well-known/oauth-protected-resource",
            "headers": [],
        }

        # No mock needed — public path should not call user_api_key_auth at all
        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
        ) as mock_auth:
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope)
            mock_auth.assert_not_called()
            assert isinstance(auth_result, UserAPIKeyAuth)


@pytest.mark.asyncio
class TestMCPPassthroughColdStartAdmission:
    @staticmethod
    def _make_passthrough_server():
        server = MagicMock()
        server.is_oauth_passthrough = True
        return server

    async def test_cold_start_ignores_header_without_path_target(self):
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [(b"x-mcp-servers", b"passthrough_server")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp._is_mcp_passthrough_cold_start"
            ) as mock_cold_start,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = (
                TestMCPPassthroughColdStartAdmission._make_passthrough_server()
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

            assert exc_info.value.status_code == 401
            # Cold-start admission must not fire for the aggregate ``/mcp``
            # route — only path-targeted routes are eligible for OAuth
            # discovery admission.
            mock_cold_start.assert_not_called()

    async def test_cold_start_rejects_server_specific_authorization_header(self):
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [
                (
                    b"x-mcp-passthrough_server-authorization",
                    b"Bearer upstream-token",
                )
            ],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = (
                TestMCPPassthroughColdStartAdmission._make_passthrough_server()
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

            assert exc_info.value.status_code == 401

    async def test_cold_start_rejects_legacy_mcp_auth_header(self):
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [(b"x-mcp-auth", b"Bearer upstream-token")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = (
                TestMCPPassthroughColdStartAdmission._make_passthrough_server()
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

            assert exc_info.value.status_code == 401

    async def test_cold_start_fails_closed_when_client_ip_hides_server(self):
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.IPAddressUtils.get_mcp_client_ip",
                return_value="203.0.113.10",
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = None
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

            assert exc_info.value.status_code == 401
            mock_mgr.get_mcp_server_by_name.assert_any_call("passthrough_server", client_ip="203.0.113.10")

    async def test_cold_start_propagates_non_401_http_error(self):
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [],
        }

        async def mock_user_api_key_auth_forbidden(api_key, request):
            raise HTTPException(status_code=403, detail="Forbidden")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_forbidden,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = (
                TestMCPPassthroughColdStartAdmission._make_passthrough_server()
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

            assert exc_info.value.status_code == 403

    async def test_cold_start_propagates_non_auth_proxy_exception(self):
        from litellm.proxy._types import ProxyException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [],
        }

        async def mock_user_api_key_auth_server_error(api_key, request):
            raise ProxyException(
                message="Internal error",
                type="server_error",
                param=None,
                code=500,
            )

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_server_error,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = (
                TestMCPPassthroughColdStartAdmission._make_passthrough_server()
            )
            with pytest.raises(ProxyException):
                await MCPRequestHandler.process_mcp_request(scope)

    async def test_cold_start_allows_401_for_path_passthrough_target(self):
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = (
                TestMCPPassthroughColdStartAdmission._make_passthrough_server()
            )
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope)

            assert isinstance(auth_result, UserAPIKeyAuth)
            mock_mgr.get_mcp_server_by_name.assert_any_call("passthrough_server", client_ip="")

    async def test_cold_start_allows_proxy_exception_401_for_path_target(self):
        from litellm.proxy._types import ProxyException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise ProxyException(
                message="Authentication Error",
                type="auth_error",
                param="api_key",
                code=401,
            )

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = (
                TestMCPPassthroughColdStartAdmission._make_passthrough_server()
            )
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope)

            assert isinstance(auth_result, UserAPIKeyAuth)
            mock_mgr.get_mcp_server_by_name.assert_any_call("passthrough_server", client_ip="")


@pytest.mark.asyncio
class TestMCPOAuth2FallbackTargetGating:
    """
    Regression tests for GHSA-h8fm-g6wc-j228 / HW6xR21d:
    The OAuth2 passthrough fallback must only fire when the target MCP server
    is operator-configured for ``auth_type=oauth2``. A failed LiteLLM-auth
    against a non-OAuth2 server (api_key, bearer_token, basic, etc.) must
    propagate as a real auth error, not be exchanged for an anonymous session.
    """

    @staticmethod
    def _make_server(auth_type, is_oauth_passthrough=False):
        server = MagicMock()
        server.auth_type = auth_type
        # MagicMock would otherwise auto-create truthy stand-ins for any
        # attribute access (including ``is_oauth_passthrough``), which
        # would silently flip the passthrough fallback gate on. Pin the
        # boolean explicitly so non-passthrough fixtures stay non-passthrough.
        server.is_oauth_passthrough = is_oauth_passthrough
        return server

    async def test_fallback_blocked_when_target_is_not_oauth2(self):
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/api_key_server",
            "headers": [(b"authorization", b"Bearer anything-at-all")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPOAuth2FallbackTargetGating._make_server(
                MCPAuth.api_key
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_fallback_blocked_when_target_unresolvable(self):
        """
        If the target server cannot be resolved from path or x-mcp-servers,
        we cannot prove it is OAuth2-mode, so we must fail closed.
        """
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/never_registered_server",
            "headers": [(b"authorization", b"Bearer anything")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = None
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_non_delegate_oauth2_does_not_fall_back_to_anonymous(self):
        """
        An ``auth_type=oauth2`` server that has NOT opted into
        ``delegate_auth_to_upstream`` must not exchange a failed LiteLLM auth for
        an anonymous session: forwarding an arbitrary bearer upstream is only
        allowed once the operator explicitly delegates auth. A failed validation
        here is a genuine 401 and propagates (which is also what keeps the
        success-path trace free of a phantom 401, since no doomed validation runs
        for a delegated server).
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/atlassian_mcp",
            "headers": [
                (b"authorization", b"Bearer atlassian-oauth2-access-token-xyz"),
            ],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPOAuth2FallbackTargetGating._make_server(
                MCPAuth.oauth2
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_fallback_allowed_when_target_is_passthrough(self):
        """
        Cold-start return per RFC 9728 / MCP Authorization spec: client
        discovered the upstream IdP via the gateway's protected-resource
        metadata, completed OAuth, and is returning with
        ``Authorization: Bearer <upstream-token>``. The bearer is not a
        LiteLLM key but the target is a pass-through server, so admission
        falls back to anonymous and forwards the bearer upstream.
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [(b"authorization", b"Bearer upstream-token-xyz")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPOAuth2FallbackTargetGating._make_server(
                auth_type=MCPAuth.none,
                is_oauth_passthrough=True,
            )
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope)
            assert isinstance(auth_result, UserAPIKeyAuth)
            assert auth_result.api_key is None

    async def test_fallback_blocked_when_client_ip_hides_oauth2_target(self):
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/hidden_oauth2_server",
            "headers": [(b"authorization", b"Bearer upstream-token")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.IPAddressUtils.get_mcp_client_ip",
                return_value="203.0.113.10",
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = None
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

            assert exc_info.value.status_code == 401
            # Lookup may run twice — once for the oauth2-target fallback gate
            # and once for the passthrough-target fallback gate. Both must
            # resolve to ``None`` (hidden by client IP) so neither bypass
            # opens. Use ``assert_any_call`` to assert the IP-scoped lookup
            # happened without locking the count.
            mock_mgr.get_mcp_server_by_name.assert_any_call("hidden_oauth2_server", client_ip="203.0.113.10")

    async def test_fallback_blocked_when_any_target_in_header_is_not_oauth2(self):
        """
        x-mcp-servers can list multiple targets. If ANY of them is non-OAuth2,
        the fallback must be blocked — otherwise an attacker can mix one
        OAuth2-mode server in to enable bypass against the others.
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [
                (b"authorization", b"Bearer anything"),
                (b"x-mcp-servers", b"oauth2_server,api_key_server"),
            ],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        def mock_lookup(name, client_ip=None):
            if name == "oauth2_server":
                return TestMCPOAuth2FallbackTargetGating._make_server(MCPAuth.oauth2)
            return TestMCPOAuth2FallbackTargetGating._make_server(MCPAuth.api_key)

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.side_effect = mock_lookup
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_proxy_exception_with_non_numeric_code_propagates(self):
        """
        ``ProxyException`` normalises ``code`` via ``str()`` in its __init__,
        so callers may produce ``"None"`` or any non-numeric string when no
        explicit code was supplied. The exception handler must not coerce
        with ``int(...)`` (which would raise ``ValueError`` and rewrite the
        auth error as an unhandled 500); it must simply re-raise.
        """
        from litellm.proxy._types import ProxyException

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/atlassian_mcp",
            "headers": [(b"authorization", b"Bearer anything")],
        }

        async def mock_user_api_key_auth_no_code(api_key, request):
            raise ProxyException(
                message="Authentication Error",
                type="auth_error",
                param="api_key",
                code=None,
            )

        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
            side_effect=mock_user_api_key_auth_no_code,
        ):
            with pytest.raises(ProxyException):
                await MCPRequestHandler.process_mcp_request(scope)


@pytest.mark.asyncio
class TestMCPDelegateAuthToUpstream:
    """
    Tests for the ``delegate_auth_to_upstream`` per-server flag.

    A bare bearer that is a LiteLLM credential takes normal admission and is
    never forwarded. Any other bearer is the upstream token: it is forwarded,
    and the caller is admitted as the JWT or custom-auth user it also proves
    when that user is granted the server, else anonymously.
    """

    @staticmethod
    def _make_server(auth_type, delegate_auth_to_upstream=False):
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        return MCPServer(
            server_id="test-server-id",
            name="test-server",
            transport="http",
            auth_type=auth_type,
            delegate_auth_to_upstream=delegate_auth_to_upstream,
        )

    def test_legacy_delegate_cold_start_fails_closed_without_targets(self):
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            _is_legacy_delegate_cold_start,
        )

        assert _is_legacy_delegate_cold_start(None, client_ip=None) is False

    def test_build_mcp_server_table_preserves_delegate_auth_to_upstream(self):
        """Registry → API list rows must expose delegate_auth_to_upstream for the UI."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        manager = MCPServerManager()
        delegated = MCPServer(
            server_id="delegated-1",
            name="delegated",
            transport="http",
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
            available_on_public_internet=True,
        )
        assert manager._build_mcp_server_table(delegated).delegate_auth_to_upstream is True

        not_delegated = delegated.model_copy(update={"delegate_auth_to_upstream": False})
        assert manager._build_mcp_server_table(not_delegated).delegate_auth_to_upstream is False

    def test_build_mcp_server_table_preserves_oauth_passthrough(self):
        """Registry → API list rows must expose oauth_passthrough for the UI.

        ``oauth_passthrough`` is the dedicated non-oauth2 pass-through opt-in,
        distinct from ``delegate_auth_to_upstream`` (oauth2-only). Both must
        round-trip independently so neither flag silently implies the other.
        """
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        manager = MCPServerManager()
        passthrough = MCPServer(
            server_id="passthrough-1",
            name="passthrough",
            transport="http",
            auth_type=MCPAuth.none,
            extra_headers=["Authorization"],
            oauth_passthrough=True,
            available_on_public_internet=True,
        )
        row = manager._build_mcp_server_table(passthrough)
        assert row.oauth_passthrough is True
        # The oauth2-only flag must remain independent and default off.
        assert row.delegate_auth_to_upstream is False

        not_passthrough = passthrough.model_copy(update={"oauth_passthrough": False})
        assert manager._build_mcp_server_table(not_passthrough).oauth_passthrough is False

    async def test_delegate_without_authorization_attempts_litellm_auth_before_cold_start(self):
        """
        A credential-free discovery request attempts LiteLLM admission before
        the route emits its RFC 9728 challenge.
        """
        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/delegated_oauth_server",
            "headers": [],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=401, detail="No key provided"),
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.oauth2,
                delegate_auth_to_upstream=True,
            )
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope)
            assert isinstance(auth_result, UserAPIKeyAuth)
            mock_auth.assert_awaited_once()

    @staticmethod
    def _bearer_scope(token: str) -> dict[str, object]:
        return {
            "type": "http",
            "method": "POST",
            "path": "/mcp/delegated_oauth_server",
            "headers": [(b"authorization", f"Bearer {token}".encode())],
        }

    @staticmethod
    def _jwt(issuer: str = "https://idp.example") -> str:
        import jwt

        return jwt.encode({"iss": issuer, "sub": "jwt-user"}, "test-signing-secret", algorithm="HS256")

    @staticmethod
    @contextlib.contextmanager
    def _delegate_admission(
        admission: AsyncMock, allowed_server_ids: Sequence[str] = ("test-server-id",)
    ) -> Iterator[None]:
        from litellm.types.mcp import MCPAuth

        with (
            patch("litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth", admission),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.oauth2,
                delegate_auth_to_upstream=True,
            )
            mock_mgr.get_allowed_mcp_servers = AsyncMock(return_value=list(allowed_server_ids))
            yield

    @staticmethod
    @contextlib.contextmanager
    def _jwt_auth_enabled(auth_jwt: AsyncMock) -> Iterator[None]:
        from litellm.proxy import proxy_server
        from litellm.proxy._types import LiteLLM_JWTAuth

        with (
            patch.dict(proxy_server.general_settings, {"enable_jwt_auth": True}),
            patch.object(proxy_server, "premium_user", True),
            patch.object(proxy_server, "user_custom_auth", None),
            patch.object(proxy_server, "litellm_jwtauth", LiteLLM_JWTAuth()),
            patch("litellm.proxy.auth.jwt.verify", auth_jwt),
            patch.dict(os.environ),
        ):
            os.environ.pop("JWT_ISSUER", None)
            yield

    async def test_delegate_forwards_unknown_sk_token_after_key_table_miss(self) -> None:
        """An sk- token the key table does not hold, such as a provider API key, belongs to the upstream:
        it is forwarded anonymously rather than rejected for its prefix."""
        from litellm.proxy.auth.resolvers.exceptions import KeyNotFoundError

        admission: Final = AsyncMock()
        with (
            TestMCPDelegateAuthToUpstream._delegate_admission(admission),
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore.resolve",
                new_callable=AsyncMock,
                side_effect=KeyNotFoundError("hashed-token"),
            ),
        ):
            auth_result, _, _, _, oauth2_headers, _ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope("sk-proj-upstream-provider-key")
            )

        assert auth_result.api_key is None
        assert auth_result.mcp_forwards_caller_authorization is True
        assert oauth2_headers == {"Authorization": "Bearer sk-proj-upstream-provider-key"}
        admission.assert_not_awaited()

    @pytest.mark.parametrize(
        "lookup_effect",
        [None, RuntimeError("key table unreachable")],
        ids=["key-held", "lookup-fault"],
    )
    async def test_delegate_litellm_key_refusal_propagates(self, lookup_effect: Exception | None) -> None:
        """A key the table holds, or one the lookup could not check, takes normal admission, so its
        refusal reaches the caller instead of becoming an anonymous request that forwards the key."""
        refusal: Final = ProxyException(
            message="Budget has been exceeded", type="budget_exceeded", param=None, code=400
        )
        with (
            TestMCPDelegateAuthToUpstream._delegate_admission(AsyncMock(side_effect=refusal)),
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore.resolve",
                new_callable=AsyncMock,
                side_effect=lookup_effect,
            ),
        ):
            with pytest.raises(ProxyException) as exc_info:
                await MCPRequestHandler.process_mcp_request(TestMCPDelegateAuthToUpstream._bearer_scope("sk-held-key"))

        assert exc_info.value is refusal

    async def test_delegate_master_key_is_admitted_and_never_forwarded(self) -> None:
        """The master key is not in the key table, so only recognizing it directly stops it from being
        treated as the upstream's token and sent to the upstream server."""
        from litellm.proxy import proxy_server
        from litellm.proxy.auth.resolvers.exceptions import KeyNotFoundError

        admission: Final = AsyncMock(return_value=UserAPIKeyAuth(api_key="sk-master-secret", user_role="proxy_admin"))
        with (
            patch.object(proxy_server, "master_key", "sk-master-secret"),
            TestMCPDelegateAuthToUpstream._delegate_admission(admission),
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore.resolve",
                new_callable=AsyncMock,
                side_effect=KeyNotFoundError("hashed-master-key"),
            ),
        ):
            auth_result, _, _, _, oauth2_headers, _ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope("sk-master-secret")
            )

        admission.assert_awaited_once()
        assert auth_result.mcp_forwards_caller_authorization is False
        assert oauth2_headers is None

    @pytest.mark.parametrize(
        "signing_secret, expires_in, forwarded",
        [
            ("sk-master-secret", timedelta(hours=1), False),
            ("sk-master-secret", timedelta(hours=-1), False),
            ("upstream-idp-signing-secret", timedelta(hours=1), True),
        ],
        ids=["master-key-signed", "master-key-signed-expired", "signed-elsewhere"],
    )
    async def test_delegate_master_key_signed_jwt_is_never_forwarded(
        self, signing_secret: str, expires_in: timedelta, forwarded: bool
    ) -> None:
        """LiteLLM signs dashboard and OAuth tokens with the master key, so such a JWT is LiteLLM's own even
        once expired: it takes normal admission and never reaches the upstream. A JWT signed by anyone
        else is the upstream's token."""
        import jwt

        from litellm.proxy import proxy_server

        token: Final = jwt.encode(
            {"sub": "dashboard-user", "exp": datetime.now(timezone.utc) + expires_in}, signing_secret, algorithm="HS256"
        )
        admission: Final = AsyncMock(return_value=UserAPIKeyAuth(user_id="dashboard-user"))
        with (
            patch.object(proxy_server, "master_key", "sk-master-secret"),
            TestMCPDelegateAuthToUpstream._delegate_admission(admission),
        ):
            auth_result, *_ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope(token)
            )

        assert auth_result.mcp_forwards_caller_authorization is forwarded
        assert admission.await_count == (0 if forwarded else 1)

    @pytest.mark.parametrize(
        "token, ui_token_lookup",
        [
            ("llm_env_sealed-bridge-envelope", None),
            ("llm_refresh_sealed-refresh-envelope", None),
            ("v2:gcm:sealed-credential-blob", None),
            ("dashboard-login-token", lambda: MagicMock(return_value=UserAPIKeyAuth(user_id="dashboard-user"))),
            ("unreadable-dashboard-token", lambda: MagicMock(side_effect=ValueError("Invalid hash key"))),
        ],
        ids=["bridge-envelope", "refresh-envelope", "gcm-blob", "dashboard-token", "unreadable-dashboard-token"],
    )
    async def test_delegate_sealed_litellm_token_takes_normal_admission(
        self, token: str, ui_token_lookup: Callable[[], MagicMock] | None
    ) -> None:
        """A token only LiteLLM issues is LiteLLM's own, even one it fails to read, so it goes through
        normal admission and is never marked for forwarding upstream."""
        from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

        admission: Final = AsyncMock(return_value=UserAPIKeyAuth(user_id="litellm-user"))
        ui_lookup: Final = (
            patch.object(ExperimentalUIJWTToken, "get_key_object_from_ui_hash_key", ui_token_lookup())
            if ui_token_lookup is not None
            else contextlib.nullcontext()
        )
        with TestMCPDelegateAuthToUpstream._delegate_admission(admission), ui_lookup:
            auth_result, *_ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope(token)
            )

        admission.assert_awaited_once()
        assert auth_result.mcp_forwards_caller_authorization is False

    @staticmethod
    def _unknown_user_refusal() -> ProxyException:
        from litellm.types.proxy.auth.auth_checks import UserNotFoundError

        refusal: Final = ProxyException(message="User doesn't exist in db", type="auth_error", param=None, code=401)
        refusal.__cause__ = UserNotFoundError(user_id="jwt-user")
        return refusal

    @pytest.mark.parametrize(
        "auth_jwt_effect, admission, allowed_server_ids, expected_user_id",
        [
            (
                None,
                lambda: AsyncMock(return_value=UserAPIKeyAuth(user_id="jwt-user", jwt_claims={"sub": "jwt-user"})),
                ["test-server-id"],
                "jwt-user",
            ),
            (
                None,
                lambda: AsyncMock(return_value=UserAPIKeyAuth(user_id="jwt-user", jwt_claims={"sub": "jwt-user"})),
                [],
                None,
            ),
            (
                None,
                lambda: AsyncMock(side_effect=TestMCPDelegateAuthToUpstream._unknown_user_refusal()),
                ["test-server-id"],
                None,
            ),
            (
                ValueError("Signature verification failed"),
                lambda: AsyncMock(return_value=UserAPIKeyAuth(user_id="jwt-user")),
                ["test-server-id"],
                None,
            ),
        ],
        ids=["granted-user", "user-not-granted", "user-unknown-to-litellm", "signature-rejected"],
    )
    async def test_delegate_jwt_is_forwarded_as_granted_user_or_anonymously(
        self,
        auth_jwt_effect: Exception | None,
        admission: Callable[[], AsyncMock],
        allowed_server_ids: Sequence[str],
        expected_user_id: str | None,
    ) -> None:
        """A JWT LiteLLM also accepts admits that user when granted the server; a user who is not
        granted, unknown to LiteLLM, or whose signature fails is admitted anonymously. The JWT is always
        forwarded, because on this server it is the upstream's token."""
        token: Final = TestMCPDelegateAuthToUpstream._jwt()
        with (
            TestMCPDelegateAuthToUpstream._jwt_auth_enabled(AsyncMock(side_effect=auth_jwt_effect)),
            TestMCPDelegateAuthToUpstream._delegate_admission(admission(), allowed_server_ids),
        ):
            auth_result, _, _, _, oauth2_headers, _ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope(token)
            )

        assert auth_result.user_id == expected_user_id
        assert auth_result.mcp_forwards_caller_authorization is True
        assert oauth2_headers == {"Authorization": f"Bearer {token}"}

    @pytest.mark.parametrize(
        "refusal",
        [
            ProxyException(message="Budget has been exceeded", type="budget_exceeded", param=None, code=400),
            ProxyException(message="Team=t1 is blocked", type="auth_error", param=None, code=401),
        ],
        ids=["over-budget", "blocked-team"],
    )
    async def test_delegate_jwt_refusal_after_valid_signature_propagates(self, refusal: ProxyException) -> None:
        """Once the signature verifies, LiteLLM knows who the caller is, so a budget or an explicit
        disallowment is enforced and the request fails instead of continuing anonymously."""
        with (
            TestMCPDelegateAuthToUpstream._jwt_auth_enabled(AsyncMock(return_value={"sub": "jwt-user"})),
            TestMCPDelegateAuthToUpstream._delegate_admission(AsyncMock(side_effect=refusal)),
        ):
            with pytest.raises(ProxyException) as exc_info:
                await MCPRequestHandler.process_mcp_request(
                    TestMCPDelegateAuthToUpstream._bearer_scope(TestMCPDelegateAuthToUpstream._jwt())
                )

        assert exc_info.value is refusal

    @staticmethod
    @contextlib.contextmanager
    def _idp_auth_enabled(
        mechanism: Literal["oauth2", "oauth2_proxy"],
        verify: AsyncMock,
        premium: bool = True,
    ) -> Iterator[None]:
        from litellm.proxy import proxy_server
        from litellm.proxy.auth.oauth2_check import Oauth2Handler

        settings: Final = {"enable_oauth2_auth": True} if mechanism == "oauth2" else {"enable_oauth2_proxy_auth": True}
        verifier: Final = (
            patch.object(Oauth2Handler, "check_oauth2_token", verify)
            if mechanism == "oauth2"
            else patch("litellm.proxy.auth.oauth2_proxy_hook.handle_oauth2_proxy_request", verify)
        )
        with (
            patch.dict(proxy_server.general_settings, settings),
            patch.object(proxy_server, "premium_user", premium),
            patch.object(proxy_server, "user_custom_auth", None),
            verifier,
        ):
            yield

    @pytest.mark.parametrize(
        "verify_effect, allowed_server_ids, expected_user_id",
        [
            (None, ["test-server-id"], "idp-user"),
            (None, [], None),
            (ValueError("Missing trusted proxy header"), ["test-server-id"], None),
        ],
        ids=["granted-user", "user-not-granted", "identity-rejected"],
    )
    async def test_delegate_proxy_header_identity_follows_the_jwt_rules(
        self,
        verify_effect: Exception | None,
        allowed_server_ids: Sequence[str],
        expected_user_id: str | None,
    ) -> None:
        """Trusted reverse-proxy headers admit a granted user by name, and a user who is not granted or not
        vouched for anonymously. The bearer is forwarded either way."""
        admission: Final = AsyncMock(return_value=UserAPIKeyAuth(user_id="idp-user"))
        with (
            TestMCPDelegateAuthToUpstream._idp_auth_enabled("oauth2_proxy", AsyncMock(side_effect=verify_effect)),
            TestMCPDelegateAuthToUpstream._delegate_admission(admission, allowed_server_ids),
        ):
            auth_result, _, _, _, oauth2_headers, _ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope("opaque-idp-token")
            )

        assert auth_result.user_id == expected_user_id
        assert auth_result.mcp_forwards_caller_authorization is True
        assert oauth2_headers == {"Authorization": "Bearer opaque-idp-token"}

    @pytest.mark.parametrize(
        "provider_status, active, allowed_server_ids, expected_user_id",
        [
            (200, True, ["test-server-id"], "idp-user"),
            (200, True, [], None),
            (200, False, ["test-server-id"], None),
            (401, True, ["test-server-id"], None),
        ],
        ids=["granted-user", "user-not-granted", "token-inactive", "provider-rejects-token"],
    )
    async def test_delegate_oauth2_introspects_once_and_follows_the_jwt_rules(
        self,
        provider_status: int,
        active: bool,
        allowed_server_ids: Sequence[str],
        expected_user_id: str | None,
    ) -> None:
        """The provider is asked about the token once per request. A token it vouches for admits a granted
        user by name, and one it reports inactive or rejects outright is forwarded anonymously instead of
        failing the request."""
        import httpx

        from litellm.proxy import proxy_server
        from litellm.types.mcp import MCPAuth

        async def introspect(outbound: httpx.Request, **kwargs: object) -> httpx.Response:
            return httpx.Response(provider_status, request=outbound, json={"active": active, "sub": "idp-user"})

        with (
            patch.dict(proxy_server.general_settings, {"enable_oauth2_auth": True}),
            patch.object(proxy_server, "premium_user", True),
            patch.object(proxy_server, "user_custom_auth", None),
            patch.object(proxy_server, "master_key", "sk-fixture-master"),
            patch.object(proxy_server, "prisma_client", None),
            patch.object(proxy_server, "user_api_key_cache", UserApiKeyCache()),
            patch.dict(
                os.environ,
                {
                    "OAUTH_TOKEN_INFO_ENDPOINT": "https://idp.fixture.test/introspect",
                    "OAUTH_CLIENT_ID": "fixture-client",
                    "OAUTH_CLIENT_SECRET": "fixture-client-secret",
                },
            ),
            patch("httpx.AsyncClient.send", side_effect=introspect) as network,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.oauth2, delegate_auth_to_upstream=True
            )
            mock_mgr.get_allowed_mcp_servers = AsyncMock(return_value=list(allowed_server_ids))
            auth_result, _, _, _, oauth2_headers, _ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope("opaque-idp-token")
            )

        assert network.call_count == 1
        assert auth_result.user_id == expected_user_id
        assert auth_result.mcp_forwards_caller_authorization is True
        assert oauth2_headers == {"Authorization": "Bearer opaque-idp-token"}

    async def test_delegate_oauth2_rejection_admits_anonymously_whether_or_not_auth_wraps_it(self) -> None:
        """A provider rejection is the provider declining to vouch, so the bearer is forwarded anonymously
        even when it reaches admission as the bare validation error rather than a wrapped auth error."""
        from litellm.proxy.auth.oauth2_check import OAuth2TokenValidationError

        with (
            TestMCPDelegateAuthToUpstream._idp_auth_enabled("oauth2", AsyncMock()),
            TestMCPDelegateAuthToUpstream._delegate_admission(
                AsyncMock(side_effect=OAuth2TokenValidationError("Token is not active"))
            ),
        ):
            auth_result, _, _, _, oauth2_headers, _ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope("opaque-idp-token")
            )

        assert auth_result.user_id is None
        assert auth_result.mcp_forwards_caller_authorization is True
        assert oauth2_headers == {"Authorization": "Bearer opaque-idp-token"}

    @pytest.mark.parametrize("mechanism", ["oauth2", "oauth2_proxy"])
    async def test_delegate_idp_user_refusal_propagates(self, mechanism: Literal["oauth2", "oauth2_proxy"]) -> None:
        """Once the provider vouches for the caller, LiteLLM's budget and permission refusals apply."""
        refusal: Final = ProxyException(
            message="Budget has been exceeded", type="budget_exceeded", param=None, code=400
        )
        with (
            TestMCPDelegateAuthToUpstream._idp_auth_enabled(mechanism, AsyncMock()),
            TestMCPDelegateAuthToUpstream._delegate_admission(AsyncMock(side_effect=refusal)),
        ):
            with pytest.raises(ProxyException) as exc_info:
                await MCPRequestHandler.process_mcp_request(
                    TestMCPDelegateAuthToUpstream._bearer_scope("opaque-idp-token")
                )

        assert exc_info.value is refusal

    async def test_delegate_oauth2_without_premium_never_calls_the_provider(self) -> None:
        """OAuth2 introspection is enterprise-only, so without a license the bearer is the upstream's alone."""
        introspect: Final = AsyncMock()
        with (
            TestMCPDelegateAuthToUpstream._idp_auth_enabled("oauth2", introspect, premium=False),
            TestMCPDelegateAuthToUpstream._delegate_admission(
                AsyncMock(return_value=UserAPIKeyAuth(user_id="idp-user"))
            ),
        ):
            auth_result, *_ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope("opaque-idp-token")
            )

        assert auth_result.user_id is None
        assert auth_result.mcp_forwards_caller_authorization is True
        introspect.assert_not_awaited()

    async def test_delegate_jwt_from_unconfigured_issuer_is_forwarded_without_jwt_auth(self) -> None:
        """A JWT from an issuer LiteLLM's JWT auth is not configured for never reaches JWT auth."""
        auth_jwt: Final = AsyncMock(return_value={"sub": "jwt-user"})
        admission: Final = AsyncMock(return_value=UserAPIKeyAuth(user_id="jwt-user"))
        with (
            TestMCPDelegateAuthToUpstream._jwt_auth_enabled(auth_jwt),
            patch.dict(os.environ, {"JWT_ISSUER": "https://litellm-idp.example"}),
            TestMCPDelegateAuthToUpstream._delegate_admission(admission),
        ):
            auth_result, *_ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope(
                    TestMCPDelegateAuthToUpstream._jwt(issuer="https://upstream-idp.example")
                )
            )

        assert auth_result.user_id is None
        assert auth_result.mcp_forwards_caller_authorization is True
        auth_jwt.assert_not_awaited()

    @pytest.mark.parametrize(
        "admission, expected_user_id",
        [
            (
                lambda: AsyncMock(return_value=UserAPIKeyAuth(user_id="custom-user", api_key="upstream-custom-token")),
                "custom-user",
            ),
            (
                lambda: AsyncMock(
                    side_effect=ProxyException(message="custom auth rejected", type="auth_error", param=None, code=401)
                ),
                None,
            ),
        ],
        ids=["accepted", "rejected"],
    )
    async def test_delegate_custom_auth_decides_alone(
        self, admission: Callable[[], AsyncMock], expected_user_id: str | None
    ) -> None:
        """With custom auth configured, its answer alone decides: accepted admits that user, any failure
        admits anonymously. The bearer is forwarded either way."""
        from litellm.proxy import proxy_server

        with (
            patch.object(proxy_server, "user_custom_auth", AsyncMock()),
            TestMCPDelegateAuthToUpstream._delegate_admission(admission()),
        ):
            auth_result, _, _, _, oauth2_headers, _ = await MCPRequestHandler.process_mcp_request(
                TestMCPDelegateAuthToUpstream._bearer_scope("upstream-custom-token")
            )

        assert auth_result.user_id == expected_user_id
        assert auth_result.mcp_forwards_caller_authorization is True
        assert oauth2_headers == {"Authorization": "Bearer upstream-custom-token"}

    def test_forwarding_marker_cannot_be_forged_from_input(self) -> None:
        """Only admission may mark a caller's Authorization for forwarding; caller-shaped input never can."""
        assert UserAPIKeyAuth(mcp_forwards_caller_authorization=True).mcp_forwards_caller_authorization is False
        assert (
            UserAPIKeyAuth.model_validate({"mcp_forwards_caller_authorization": True}).mcp_forwards_caller_authorization
            is False
        )

    async def test_delegate_off_still_requires_litellm_auth(self):
        """
        oauth2 server but delegate flag is OFF → existing behaviour: a missing
        / invalid LiteLLM key still 401s (no anonymous fast-path).
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/non_delegated_oauth_server",
            "headers": [],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.oauth2,
                delegate_auth_to_upstream=False,
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_delegate_ignored_for_non_oauth2_server(self):
        """
        Defense in depth: even if an operator turns on delegate_auth_to_upstream
        for a non-oauth2 server (api_key, bearer_token, etc.), the gate must
        not fire — only oauth2 servers may delegate.
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/api_key_server",
            "headers": [],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.api_key,
                delegate_auth_to_upstream=True,
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    @pytest.mark.parametrize(
        "bearer_headers",
        [[], [(b"authorization", b"Bearer upstream-pkce-token")]],
        ids=["no-bearer", "upstream-bearer"],
    )
    async def test_delegate_mixed_targets_fail_closed(self, bearer_headers: list[tuple[bytes, bytes]]) -> None:
        """
        x-mcp-servers can list multiple targets. If ANY of them does not opt in
        to delegate_auth_to_upstream, the bypass must NOT fire — otherwise an
        attacker could mix one delegated server in to skip auth on the others.
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [
                (b"x-mcp-servers", b"delegated_oauth,plain_oauth"),
                *bearer_headers,
            ],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        def mock_lookup(name, client_ip=None):
            if name == "delegated_oauth":
                return TestMCPDelegateAuthToUpstream._make_server(
                    auth_type=MCPAuth.oauth2,
                    delegate_auth_to_upstream=True,
                )
            return TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.oauth2,
                delegate_auth_to_upstream=False,
            )

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.side_effect = mock_lookup
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_delegate_no_resolvable_target_fail_closed(self):
        """
        If the target server cannot be resolved at all (e.g. admin/REST path
        that isn't ``/mcp/{name}`` or ``/{name}/mcp``), we cannot prove the
        gate's preconditions, so we must fail closed and run normal auth.
        """
        from fastapi import HTTPException

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/admin/whatever",
            "headers": [],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = None
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_explicit_litellm_key_takes_precedence_over_delegate(self):
        """
        When ``x-litellm-api-key`` is present, normal auth runs even for a
        delegate server, so ``user_id`` is resolved and any stored upstream
        OAuth credentials can be looked up and forwarded. The bypass only
        fires when no LiteLLM key is supplied.
        """
        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/delegated_oauth_server",
            "headers": [(b"x-litellm-api-key", b"Bearer sk-9876")],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=UserAPIKeyAuth(user_id="real-user"),
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.oauth2,
                delegate_auth_to_upstream=True,
            )
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope)
            assert isinstance(auth_result, UserAPIKeyAuth)
            assert auth_result.user_id == "real-user"
            mock_auth.assert_called_once()

    async def test_authorization_bearer_on_delegate_server_establishes_litellm_principal(self):
        """
        A bare sk- bearer the key table may hold takes normal LiteLLM admission
        and is never marked for forwarding upstream.
        """
        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/delegated_oauth_server",
            "headers": [(b"authorization", b"Bearer sk-9876")],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=UserAPIKeyAuth(user_id="real-user"),
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.oauth2,
                delegate_auth_to_upstream=True,
            )
            (
                auth_result,
                _,
                _,
                _,
                oauth2_headers,
                _,
            ) = await MCPRequestHandler.process_mcp_request(scope)
            assert isinstance(auth_result, UserAPIKeyAuth)
            assert auth_result.user_id == "real-user"
            assert auth_result.mcp_forwards_caller_authorization is False
            assert oauth2_headers.get("Authorization") == "Bearer sk-9876"
            mock_auth.assert_awaited_once()

    async def test_delegate_ignored_for_client_credentials_server(self):
        """
        oauth2 + delegate_auth_to_upstream=True but oauth2_flow=client_credentials
        → bypass must NOT fire; normal LiteLLM auth must be attempted.

        M2M servers fetch the upstream token automatically using stored
        credentials, so allowing anonymous bypass would let any external
        caller invoke tools as LiteLLM's service account.
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/m2m_server",
            "headers": [],
        }

        m2m_server = MCPServer(
            server_id="m2m-server-id",
            name="m2m_server",
            transport="http",
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
            oauth2_flow="client_credentials",
        )

        async def mock_auth_raises(*_args, **_kwargs):
            raise HTTPException(status_code=401, detail="No key provided")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_auth_raises,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = m2m_server
            # No delegate bypass → normal auth is attempted → 401 raised
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401
            mock_auth.assert_called_once()

    async def test_delegate_ignored_for_unstamped_m2m_shaped_server(self):
        """
        oauth2 + delegate + oauth2_flow=None but the M2M credential shape
        (client_id/secret + token_url, no authorization_url) → bypass must NOT
        fire. A legacy row that was never stamped still resolves to
        client_credentials by shape, and reading the bare column here would
        reopen the anonymous bypass to a server that runs upstream as LiteLLM's
        service account. Fails closed like the client_credentials case above.
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/legacy_m2m_server",
            "headers": [],
        }

        legacy_m2m_server = MCPServer(
            server_id="legacy-m2m-id",
            name="legacy_m2m_server",
            transport="http",
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
            oauth2_flow=None,
            client_id="cid",
            client_secret="csecret",
            token_url="https://idp.example.com/token",
        )
        assert legacy_m2m_server.has_client_credentials is False

        async def mock_auth_raises(*_args, **_kwargs):
            raise HTTPException(status_code=401, detail="No key provided")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_auth_raises,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = legacy_m2m_server
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401
            mock_auth.assert_called_once()

    async def test_delegate_pkce_cold_start_attempts_litellm_auth(self):
        """
        A pure PKCE server may defer a credential-free request to the route's
        challenge, but normal LiteLLM admission still runs first.
        """
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/pkce_server",
            "headers": [],
        }

        pkce_server = MCPServer(
            server_id="pkce-server-id",
            name="pkce_server",
            transport="http",
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
            oauth2_flow=None,
        )

        async def mock_auth_raises(*_args, **_kwargs):
            from fastapi import HTTPException

            raise HTTPException(status_code=401, detail="No key provided")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_auth_raises,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = pkce_server
            auth, *_rest = await MCPRequestHandler.process_mcp_request(scope)
            mock_auth.assert_awaited_once()
            assert auth.api_key is None

    async def test_internal_delegate_cold_start_attempts_litellm_auth(self):
        """
        Internal delegated servers follow the same admission contract.
        """
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/internal_server",
            "headers": [],
        }

        internal_server = MCPServer(
            server_id="internal-server-id",
            name="internal_server",
            transport="http",
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
            available_on_public_internet=False,
        )

        async def mock_auth_raises(*_args, **_kwargs):
            from fastapi import HTTPException

            raise HTTPException(status_code=401, detail="No key provided")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_auth_raises,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = internal_server
            auth, *_rest = await MCPRequestHandler.process_mcp_request(scope)
            mock_auth.assert_awaited_once()
            assert auth.api_key is None

    async def test_get_allowed_servers_includes_interactive_legacy_delegates_for_anonymous(self) -> None:
        """Anonymous callers reach interactive legacy delegates, never an M2M server whose stored
        client credentials would let them act as LiteLLM's service account."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        manager = MCPServerManager()
        pkce_server = MCPServer(
            server_id="pkce-server",
            name="pkce_server",
            transport="http",
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
            available_on_public_internet=True,
        )
        m2m_server = MCPServer(
            server_id="m2m-server",
            name="m2m_server",
            transport="http",
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
            oauth2_flow="client_credentials",
            available_on_public_internet=True,
        )
        manager.registry = {
            pkce_server.server_id: pkce_server,
            m2m_server.server_id: m2m_server,
        }

        with patch.object(
            MCPRequestHandler,
            "get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[],
        ):
            result = await manager.get_allowed_mcp_servers(None)

        assert result == ["pkce-server"]

    async def test_true_passthrough_skips_litellm_auth_anonymously(self):
        """auth_type=true_passthrough performs no admission auth: the caller's Authorization is an
        upstream token forwarded unchanged and user_api_key_auth is never called."""
        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/true_passthrough_server",
            "headers": [(b"authorization", b"Bearer upstream-token")],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = TestMCPDelegateAuthToUpstream._make_server(
                auth_type=MCPAuth.true_passthrough,
            )
            (
                auth_result,
                _,
                _,
                _,
                oauth2_headers,
                _,
            ) = await MCPRequestHandler.process_mcp_request(scope)
            assert isinstance(auth_result, UserAPIKeyAuth)
            assert auth_result.api_key is None
            assert oauth2_headers.get("Authorization") == "Bearer upstream-token"
            mock_auth.assert_not_called()

    async def test_true_passthrough_mixed_targets_fail_closed(self):
        """One true_passthrough target mixed with a non-passthrough target must NOT skip admission."""
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [(b"x-mcp-servers", b"tp_server,plain_server")],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        def mock_lookup(name, client_ip=None):
            if name == "tp_server":
                return TestMCPDelegateAuthToUpstream._make_server(
                    auth_type=MCPAuth.true_passthrough,
                )
            return TestMCPDelegateAuthToUpstream._make_server(auth_type=MCPAuth.api_key)

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.side_effect = mock_lookup
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401

    async def test_get_allowed_servers_includes_true_passthrough(self):
        """Anonymous callers can reach true_passthrough servers; admission is delegated upstream."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            MCPServerManager,
        )
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        manager = MCPServerManager()
        tp_server = MCPServer(
            server_id="tp-server",
            name="tp_server",
            transport="http",
            auth_type=MCPAuth.true_passthrough,
            available_on_public_internet=True,
        )
        manager.registry = {tp_server.server_id: tp_server}

        with patch.object(
            MCPRequestHandler,
            "get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[],
        ):
            result = await manager.get_allowed_mcp_servers(None)

        assert "tp-server" in result

    def test_extract_target_server_names_matches_routing_parser(self):
        """
        Regression: extract_target_server_names_from_path must match the
        downstream regex parser in server.py::_get_mcp_servers_in_path.

        Previously, a request to ``/mcp/<delegated>/garbage`` was parsed as
        targeting ``<delegated>`` by the auth gate (bypassing LiteLLM auth)
        while the routing layer parsed it as ``<delegated>/garbage`` — when
        that name did not resolve, the request fell back to the anonymous
        allow-list which can include ``allow_all_keys`` servers that normally
        require a LiteLLM key.
        """
        from litellm.proxy.mcp_server.server import (
            _get_mcp_servers_in_path,
        )

        cases = [
            ("/mcp/sse", []),
            ("/mcp/sse/", []),
            ("/mcp/sse/messages", []),
            ("/mcp/sse/messages/", []),
            ("/sse/mcp", ["sse"]),
            # Single server, single segment.
            ("/mcp/foo", ["foo"]),
            # Server name with one embedded slash (two segments).
            ("/mcp/foo/bar", ["foo/bar"]),
            # Server name with embedded slash + extra path → name stays at two segments.
            ("/mcp/foo/bar/tools", ["foo/bar"]),
            # Comma-separated servers, no trailing path.
            ("/mcp/foo,bar", ["foo", "bar"]),
            # Comma-separated servers with trailing path.
            ("/mcp/foo,bar/tools", ["foo", "bar"]),
            # Alternative form ``/<server>/mcp`` is also parsed (both auth
            # parser and routing parser handle it for defense-in-depth — some
            # entry points may not be rewritten by ``dynamic_mcp_route``).
            ("/foo/mcp", ["foo"]),
            ("/foo/mcp/tools", ["foo"]),
            # Non-MCP paths → empty (fail closed).
            ("/.well-known/oauth-authorization-server", []),
            ("/v1/keys", []),
            ("/", []),
        ]
        for path_input, expected in cases:
            assert MCPRequestHandler.extract_target_server_names_from_path(path_input) == expected, (
                f"path={path_input!r} → expected {expected!r}"
            )
            assert (_get_mcp_servers_in_path(path_input) or []) == expected, (
                f"path={path_input!r} → routing expected {expected!r}"
            )

    async def test_delegate_does_not_bypass_on_extra_path_segment(self):
        """
        Regression: ``/mcp/<delegated>/<garbage>`` must NOT bypass auth.

        The bypass key check is now performed against the same parsed target
        as downstream routing — ``<delegated>/<garbage>`` — which will not
        resolve to a delegate-enabled server, so normal LiteLLM auth runs.
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/delegated_server/extra",
            "headers": [],
        }

        delegate_server = TestMCPDelegateAuthToUpstream._make_server(
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
        )

        def lookup_by_name(name, **_kwargs):
            # Only the *exact* delegated name resolves. Anything else (e.g.
            # ``delegated_server/extra``) returns None so the bypass fails.
            # ``**_kwargs`` accepts the ``client_ip`` kwarg the cold-start
            # admission path now forwards (real signature:
            # ``get_mcp_server_by_name(name, client_ip=None)``).
            if name == "delegated_server":
                return delegate_server
            return None

        async def mock_auth_raises(*_args, **_kwargs):
            raise HTTPException(status_code=401, detail="No key provided")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_auth_raises,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.side_effect = lookup_by_name
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401
            # Auth was attempted (not bypassed) because the parsed target
            # name does not match any registered delegate server.
            mock_auth.assert_called_once()

    async def test_delegate_ignores_x_mcp_servers_header_for_mcp_paths(self):
        """
        Regression (header/path TOCTOU): For ``/mcp/...`` routes, downstream
        routing overrides ``x-mcp-servers`` with the path-derived names.
        The auth bypass must do the same — otherwise an attacker could send
        ``x-mcp-servers: <delegated>`` while the URL path targets a
        non-delegate server, flipping the auth gate on a server that should
        require a LiteLLM key.
        """
        from fastapi import HTTPException

        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/non_delegate_server",
            "headers": [(b"x-mcp-servers", b"delegated_server")],
        }

        delegate_server = MCPServer(
            server_id="delegate-id",
            name="delegated_server",
            transport="http",
            auth_type=MCPAuth.oauth2,
            delegate_auth_to_upstream=True,
            available_on_public_internet=True,
        )
        non_delegate = MCPServer(
            server_id="non-delegate-id",
            name="non_delegate_server",
            transport="http",
            auth_type=MCPAuth.api_key,
        )

        def lookup_by_name(name, **_kwargs):
            # ``**_kwargs`` accepts the ``client_ip`` kwarg the cold-start
            # admission path now forwards (real signature:
            # ``get_mcp_server_by_name(name, client_ip=None)``).
            return {
                "delegated_server": delegate_server,
                "non_delegate_server": non_delegate,
            }.get(name)

        async def mock_auth_raises(*_args, **_kwargs):
            raise HTTPException(status_code=401, detail="No key provided")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_auth_raises,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.side_effect = lookup_by_name
            # Bypass MUST NOT fire — path-derived target is the non-delegate
            # server. Normal auth runs and 401s.
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401
            mock_auth.assert_called_once()

    async def test_resolve_target_server_names_prefers_path_over_header(self):
        """
        ``_resolve_target_server_names`` must:

        - For ``/mcp/<name>`` paths, return the path-derived list and ignore
          the header (mirrors downstream routing).
        - For non-MCP paths, fall back to the header (including the explicit
          empty-list case, which fails closed).
        """
        # Path matches /mcp/... — header is ignored.
        assert MCPRequestHandler._resolve_target_server_names(path="/mcp/foo", mcp_servers_header=["evil"]) == ["foo"]
        assert MCPRequestHandler._resolve_target_server_names(path="/mcp/foo,bar", mcp_servers_header=["evil"]) == [
            "foo",
            "bar",
        ]
        assert MCPRequestHandler._resolve_target_server_names(path="/foo/mcp", mcp_servers_header=["evil"]) == ["foo"]
        # Path does not match — header is trusted.
        assert MCPRequestHandler._resolve_target_server_names(
            path="/.well-known/oauth-authorization-server",
            mcp_servers_header=["foo"],
        ) == ["foo"]
        # Explicit empty list on a non-MCP path → empty (fail closed).
        assert (
            MCPRequestHandler._resolve_target_server_names(
                path="/.well-known/oauth-authorization-server",
                mcp_servers_header=[],
            )
            == []
        )
        # No header on a non-MCP path → empty.
        assert (
            MCPRequestHandler._resolve_target_server_names(
                path="/.well-known/oauth-authorization-server",
                mcp_servers_header=None,
            )
            == []
        )


class TestMCPCustomHeaderName:
    """Test suite for custom MCP authentication header name functionality"""

    @pytest.mark.parametrize(
        "env_var,general_setting,expected_header_name",
        [
            # Test case 1: Default behavior (no custom settings)
            (None, None, "x-mcp-auth"),
            # Test case 2: Environment variable set
            ("custom-mcp-header", None, "custom-mcp-header"),
            # Test case 3: General setting set (env var takes precedence)
            (None, "settings-mcp-header", "settings-mcp-header"),
            # Test case 4: Both set (env var takes precedence)
            ("env-mcp-header", "settings-mcp-header", "env-mcp-header"),
            # Test case 5: Empty env var (should fallback to default due to 'or' logic)
            ("", "settings-mcp-header", "x-mcp-auth"),
            # Test case 6: Empty general setting (should fallback to default)
            (None, "", "x-mcp-auth"),
        ],
    )
    def test_get_mcp_client_side_auth_header_name(self, env_var, general_setting, expected_header_name):
        """Test that custom header name configuration works correctly"""

        # Mock the secret manager and general settings
        with patch("litellm.secret_managers.main.get_secret_str") as mock_get_secret:
            with patch("litellm.proxy.proxy_server.general_settings") as mock_general_settings:
                # Configure mocks
                mock_get_secret.return_value = env_var
                mock_general_settings.get.return_value = general_setting

                # Call the method
                result = MCPRequestHandler.get_mcp_client_side_auth_header_name()

                # Assert the result
                assert result == expected_header_name

                # Verify secret manager was called (the function calls it twice)
                expected_secret_calls = 2 if env_var is not None else 1
                assert mock_get_secret.call_count == expected_secret_calls

                # Verify all calls were with the correct parameter
                for call in mock_get_secret.call_args_list:
                    assert call.args == ("LITELLM_MCP_CLIENT_SIDE_AUTH_HEADER_NAME",)

                # Verify general settings was called based on env var value
                if env_var is None:
                    # When env var is None, general settings should be checked (twice if not None)
                    expected_general_calls = 2 if general_setting is not None else 1
                    assert mock_general_settings.get.call_count == expected_general_calls
                    for call in mock_general_settings.get.call_args_list:
                        assert call.args == ("mcp_client_side_auth_header_name",)
                else:
                    # If env var is set (even empty string), general settings shouldn't be checked
                    mock_general_settings.get.assert_not_called()

    @pytest.mark.parametrize(
        "custom_header_name,headers,expected_auth_header",
        [
            # Test case 1: Default header name
            (
                "x-mcp-auth",
                [(b"x-mcp-auth", b"default-auth-token")],
                "default-auth-token",
            ),
            # Test case 2: Custom header name
            (
                "custom-auth-header",
                [(b"custom-auth-header", b"custom-auth-token")],
                "custom-auth-token",
            ),
            # Test case 3: Custom header name with case insensitive
            (
                "Custom-Auth-Header",
                [(b"custom-auth-header", b"case-insensitive-token")],
                "case-insensitive-token",
            ),
            # Test case 4: Header not present
            ("missing-header", [(b"x-mcp-auth", b"wrong-header-token")], None),
            # Test case 5: Multiple headers, only custom one should be used
            (
                "my-custom-auth",
                [
                    (b"x-mcp-auth", b"default-token"),
                    (b"my-custom-auth", b"custom-token"),
                ],
                "custom-token",
            ),
        ],
    )
    def test_get_mcp_auth_header_from_headers_with_custom_name(self, custom_header_name, headers, expected_auth_header):
        """Test that MCP auth header extraction uses custom header name"""

        # Mock the header name method
        with patch.object(
            MCPRequestHandler,
            "get_mcp_client_side_auth_header_name",
            return_value=custom_header_name,
        ):
            # Create headers from the test data
            scope = {
                "type": "http",
                "method": "POST",
                "path": "/test",
                "headers": headers,
            }
            extracted_headers = MCPRequestHandler._safe_get_headers_from_scope(scope)

            # Call the method
            result = MCPRequestHandler._get_mcp_auth_header_from_headers(extracted_headers)

            # Assert the result
            assert result == expected_auth_header

    @pytest.mark.asyncio
    async def test_process_mcp_request_with_custom_auth_header(self):
        """Test process_mcp_request with custom auth header name"""

        # Mock the custom header name
        with patch.object(
            MCPRequestHandler,
            "get_mcp_client_side_auth_header_name",
            return_value="custom-auth-header",
        ):
            # Create ASGI scope with custom header
            scope = {
                "type": "http",
                "method": "POST",
                "path": "/test",
                "headers": [
                    (b"x-litellm-api-key", b"test-api-key"),
                    (b"custom-auth-header", b"custom-auth-token"),
                ],
            }

            # Create an async mock for user_api_key_auth
            async def mock_user_api_key_auth(api_key, request):
                return UserAPIKeyAuth(
                    token="test-token-sha256-empty-hash",
                    api_key=api_key,
                    user_id="test-user-id",
                    team_id="test-team-id",
                    user_role=None,
                    request_route=None,
                )

            with patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth,
            ) as mock_auth:
                # Call the method
                (
                    auth_result,
                    mcp_auth_header,
                    mcp_servers,
                    mcp_server_auth_headers,
                    oauth2_headers,
                    raw_headers,
                ) = await MCPRequestHandler.process_mcp_request(scope)

                # Assert the results
                assert auth_result.api_key == "test-api-key"
                assert mcp_auth_header == "custom-auth-token"
                assert mcp_servers is None
                assert mcp_server_auth_headers == {}

                # Verify the mock was called
                mock_auth.assert_called_once()
                call_args = mock_auth.call_args
                assert call_args.kwargs["api_key"] == "Bearer test-api-key"

    def test_get_mcp_server_auth_headers_from_headers(self):
        """Test _get_mcp_server_auth_headers_from_headers method"""
        from starlette.datastructures import Headers

        # Test case 1: No server-specific headers
        headers = Headers({"x-litellm-api-key": "test-key", "content-type": "application/json"})
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        assert result == {}

        # Test case 2: Single server-specific header
        headers = Headers(
            {
                "x-litellm-api-key": "test-key",
                "x-mcp-github-authorization": "Bearer github-token",
            }
        )
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        assert result == {"github": {"Authorization": "Bearer github-token"}}

        # Test case 3: Multiple server-specific headers
        headers = Headers(
            {
                "x-litellm-api-key": "test-key",
                "x-mcp-github-authorization": "Bearer github-token",
                "x-mcp-zapier_x_api-key": "zapier-api-key",
                "x-mcp-deepwiki-authorization": "Basic base64-encoded",
            }
        )
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        expected = {
            "github": {"Authorization": "Bearer github-token"},
            "zapier_x_api": {"key": "zapier-api-key"},
            "deepwiki": {"Authorization": "Basic base64-encoded"},
        }
        assert result == expected

        # Test case 4: Case insensitive headers
        headers = Headers(
            {
                "x-litellm-api-key": "test-key",
                "X-MCP-GITHUB-AUTHORIZATION": "Bearer github-token",
                "x-mcp-ZAPIER-x-api-key": "zapier-api-key",
            }
        )
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        expected = {
            "github": {"Authorization": "Bearer github-token"},
            "zapier": {"x-api-key": "zapier-api-key"},
        }
        assert result == expected

        # Test case 5: Invalid format headers (should be ignored)
        headers = Headers(
            {
                "x-litellm-api-key": "test-key",
                "x-mcp-invalid": "should-be-ignored",
                "x-mcp-github": "should-be-ignored",
                "x-mcp-github-authorization": "Bearer github-token",
            }
        )
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        assert result == {"github": {"Authorization": "Bearer github-token"}}

        # Test case 6: Edge case - header with multiple hyphens in server alias
        headers = Headers(
            {
                "x-litellm-api-key": "test-key",
                "x-mcp-github_mcp-authorization": "Bearer github-mcp-token",
                "x-mcp-gh_mcp2-authorization": "Bearer gh-mcp2-token",
            }
        )
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        expected = {
            "github_mcp": {"Authorization": "Bearer github-mcp-token"},
            "gh_mcp2": {"Authorization": "Bearer gh-mcp2-token"},
        }
        assert result == expected

        # Test case 7: Edge case - header with underscore in server alias
        headers = Headers(
            {
                "x-litellm-api-key": "test-key",
                "x-mcp-github_mcp-authorization": "Bearer github-mcp-token",
            }
        )
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        assert result == {"github_mcp": {"Authorization": "Bearer github-mcp-token"}}

        # Test case 8: Edge case - empty header value
        headers = Headers({"x-litellm-api-key": "test-key", "x-mcp-github-authorization": ""})
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        assert result == {"github": {"Authorization": ""}}

        # Test case 9: Edge case - very long header value
        long_token = "Bearer " + "x" * 1000
        headers = Headers({"x-litellm-api-key": "test-key", "x-mcp-github-authorization": long_token})
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        assert result == {"github": {"Authorization": long_token}}

        # Test case 10: Edge case - special characters in server alias
        headers = Headers(
            {
                "x-litellm-api-key": "test-key",
                "x-mcp-github-123-authorization": "Bearer github-123-token",
                "x-mcp-github_test-authorization": "Bearer github-test-token",
            }
        )
        result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
        expected = {
            "github": {"123-authorization": "Bearer github-123-token"},
            "github_test": {"Authorization": "Bearer github-test-token"},
        }
        assert result == expected


class TestMCPAccessGroupsE2E:
    """Simple e2e tests for MCP access groups functionality"""

    @pytest.mark.asyncio
    async def test_mcp_access_group_resolution_e2e(self):
        """Test that MCP access groups are properly resolved from headers"""

        # Create ASGI scope with access groups header
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/test",
            "headers": [
                (b"x-litellm-api-key", b"test-api-key"),
                (b"x-mcp-access-groups", b"dev_group,prod_group"),
            ],
        }

        # Create an async mock for user_api_key_auth
        async def mock_user_api_key_auth(api_key, request):
            return UserAPIKeyAuth(
                token="test-token-sha256-empty-hash",
                api_key=api_key,
                user_id="test-user-id",
                team_id="test-team-id",
                user_role=None,
                request_route=None,
            )

        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
            side_effect=mock_user_api_key_auth,
        ) as mock_auth:
            # Call the method
            (
                auth_result,
                mcp_auth_header,
                mcp_servers,
                mcp_server_auth_headers,
                oauth2_headers,
                raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)

            # Assert the results
            assert auth_result.api_key == "test-api-key"
            assert mcp_auth_header is None
            assert mcp_servers is None  # x-mcp-access-groups is not parsed as mcp_servers
            assert mcp_server_auth_headers == {}

            # Verify the mock was called
            mock_auth.assert_called_once()

    @pytest.mark.asyncio
    async def test_mcp_header_with_mixed_servers_and_groups(self):
        """Test that MCP headers work with mixed servers and access groups"""

        # Create ASGI scope with mixed servers and groups
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/test",
            "headers": [
                (b"x-litellm-api-key", b"test-api-key"),
                (b"x-mcp-servers", b"server1,dev_group,server2"),
            ],
        }

        # Create an async mock for user_api_key_auth
        async def mock_user_api_key_auth(api_key, request):
            return UserAPIKeyAuth(
                token="test-token-sha256-empty-hash",
                api_key=api_key,
                user_id="test-user-id",
                team_id="test-team-id",
                user_role=None,
                request_route=None,
            )

        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
            side_effect=mock_user_api_key_auth,
        ) as mock_auth:
            # Call the method
            (
                auth_result,
                mcp_auth_header,
                mcp_servers,
                mcp_server_auth_headers,
                oauth2_headers,
                raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)

            # Assert the results
            assert auth_result.api_key == "test-api-key"
            assert mcp_auth_header is None
            assert mcp_servers == ["server1", "dev_group", "server2"]
            assert mcp_server_auth_headers == {}

            # Verify the mock was called
            mock_auth.assert_called_once()


def test_mcp_path_based_server_segregation(monkeypatch):
    # Import the MCP server FastAPI app and context getter
    from litellm.proxy.mcp_server.server import app, get_auth_context

    captured_mcp_servers = {}

    # Patch the session manager to send a dummy response and capture context
    async def dummy_handle_request(scope, receive, send):
        """Dummy handler for testing"""
        # Get auth context (includes client_ip as 7th value)
        (
            user_api_key_auth,
            mcp_auth_header,
            mcp_servers,
            mcp_server_auth_headers,
            oauth2_headers,
            raw_headers,
            client_ip,
        ) = get_auth_context()

        # Capture the MCP servers for testing
        captured_mcp_servers["servers"] = mcp_servers

        # Send response
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b'{"status": "ok"}',
            }
        )

    monkeypatch.setattr(
        "litellm.proxy.mcp_server.server.session_manager_stateless",
        MagicMock(handle_request=dummy_handle_request),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.server.session_manager_stateful",
        MagicMock(handle_request=dummy_handle_request),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.server.initialize_session_managers",
        AsyncMock(),
    )

    # Patch user_api_key_auth to always return a dummy user
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
        AsyncMock(return_value=UserAPIKeyAuth(api_key="test", user_id="user")),
    )

    # Use TestClient to make a request to /mcp/zapier,group1/tools
    client = TestClient(app)
    response = client.get("/mcp/zapier,group1/tools", headers={"x-litellm-api-key": "test"})
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

    # The context should have mcp_servers set to ["zapier", "group1"]
    assert list(captured_mcp_servers.values())[0] == ["zapier", "group1"]


@pytest.mark.parametrize(
    "headers,expected_result",
    [
        (
            Headers(
                {
                    "x-litellm-api-key": "test-key",
                    "x-mcp-github-authorization": "Bearer github-token",
                }
            ),
            {"github": {"Authorization": "Bearer github-token"}},
        ),
        (
            Headers(
                {
                    "x-litellm-api-key": "test-key",
                    "x-mcp-github-x-api-key": "Basic base64-encoded-creds",
                }
            ),
            {"github": {"x-api-key": "Basic base64-encoded-creds"}},
        ),
    ],
)
def test_get_mcp_server_auth_headers_from_headers(headers, expected_result):
    """Test _get_mcp_server_auth_headers_from_headers method"""
    from starlette.datastructures import Headers

    headers = Headers(headers)
    result = MCPRequestHandler._get_mcp_server_auth_headers_from_headers(headers)
    assert result == expected_result


@pytest.mark.asyncio
async def test_get_team_object_permission_with_already_loaded_permission():
    """
    Test that _get_team_object_permission returns the already loaded object_permission
    from the team object without making an additional DB call.
    """
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable

    # Create mock object permission
    mock_object_permission = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm-123",
        mcp_servers=["server1", "server2"],
        mcp_access_groups=["group1"],
        vector_stores=["store1"],
    )

    # Create mock team object with object_permission already loaded
    mock_team_obj = LiteLLM_TeamTable(
        team_id="team-123",
        object_permission=mock_object_permission,
        object_permission_id="perm-123",
    )

    # Create mock user auth
    mock_user_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="team-123",
    )

    # Mock get_team_object to return our team with loaded permission
    # Also need to mock prisma_client from proxy_server
    mock_prisma = MagicMock()
    with patch(
        "litellm.proxy.proxy_server.prisma_client",
        mock_prisma,
    ):
        with patch("litellm.proxy.auth.auth_checks.get_team_object") as mock_get_team:
            with patch("litellm.proxy.auth.auth_checks.get_object_permission") as mock_get_perm:
                mock_get_team.return_value = mock_team_obj

                # Call the method
                result = await MCPRequestHandler._get_team_object_permission(mock_user_auth)

                # Assert we got the object permission
                assert result == mock_object_permission
                assert result.mcp_servers == ["server1", "server2"]

                # Verify get_team_object was called
                mock_get_team.assert_called_once()

                # Verify get_object_permission was NOT called (since it was already loaded)
                mock_get_perm.assert_not_called()


@pytest.mark.asyncio
async def test_get_team_object_permission_with_core_auth_auto_loading():
    """
    Test that _get_team_object_permission returns the object_permission that was
    automatically loaded by get_team_object() in the core auth flow.

    Note: After migrating permission loading to core auth (get_team_object in auth_checks.py),
    the team object returned by get_team_object() should already have object_permission loaded
    when an object_permission_id exists.
    """
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable

    # Create mock object permission
    mock_object_permission = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm-456",
        mcp_servers=["server3", "server4"],
        mcp_access_groups=["group2"],
        vector_stores=["store2"],
    )

    # Create mock team object WITH object_permission already loaded
    # (This is what get_team_object() returns after the core auth migration)
    mock_team_obj = LiteLLM_TeamTable(
        team_id="team-456",
        object_permission=mock_object_permission,  # Already loaded by core auth
        object_permission_id="perm-456",
    )

    # Create mock user auth
    mock_user_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="team-456",
    )

    # Mock the methods
    mock_prisma = MagicMock()
    with patch(
        "litellm.proxy.proxy_server.prisma_client",
        mock_prisma,
    ):
        with patch("litellm.proxy.auth.auth_checks.get_team_object") as mock_get_team:
            mock_get_team.return_value = mock_team_obj

            # Call the method
            result = await MCPRequestHandler._get_team_object_permission(mock_user_auth)

            # Assert we got the object permission (already loaded by core auth)
            assert result == mock_object_permission
            assert result.mcp_servers == ["server3", "server4"]

            # Verify get_team_object was called
            mock_get_team.assert_called_once()


@pytest.mark.asyncio
async def test_get_team_object_permission_ui_session_team_skips_db_lookup():
    """
    UI session tokens carry the virtual team_id "litellm-dashboard" (UI_TEAM_ID),
    which is never persisted. The lookup must short-circuit to None without
    calling get_team_object; otherwise every MCP tools listing from the
    dashboard logs a "Team doesn't exist in db" warning per server.
    """
    from litellm.proxy._types import UI_TEAM_ID

    mock_user_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id=UI_TEAM_ID,
    )

    mock_prisma = MagicMock()
    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
        with patch("litellm.proxy.auth.auth_checks.get_team_object") as mock_get_team:
            result = await MCPRequestHandler._get_team_object_permission(mock_user_auth)

            assert result is None
            mock_get_team.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "helper_name,expected",
    [
        ("_get_allowed_mcp_servers_for_team", []),
        ("_get_mcp_access_groups_for_team", []),
    ],
)
async def test_team_mcp_helpers_ui_session_team_skip_db_lookup(helper_name, expected):
    """
    The server-permission and access-group helpers hit get_team_object with the
    session's team_id too; for the virtual UI team each used to 404 into its
    own swallowed warning per MCP listing. They must short-circuit without a
    DB lookup.
    """
    from litellm.proxy._types import UI_TEAM_ID

    mock_user_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id=UI_TEAM_ID,
    )

    mock_prisma = MagicMock()
    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
        with patch("litellm.proxy.auth.auth_checks.get_team_object") as mock_get_team:
            helper = getattr(MCPRequestHandler, helper_name)
            result = await helper(mock_user_auth)

            assert result == expected
            mock_get_team.assert_not_called()


@pytest.mark.asyncio
async def test_get_allowed_tools_for_server_ui_session_team_keeps_key_restrictions():
    """
    Regression: the 404 raised by get_team_object for the virtual UI team used
    to escape into get_allowed_tools_for_server's blanket except, dropping
    key-level tool restrictions (fail-open) and logging a warning. With the
    short-circuit, key restrictions still apply for UI sessions.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import UI_TEAM_ID

    user_api_key_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id=UI_TEAM_ID,
    )
    key_perm = MagicMock()
    key_perm.mcp_tool_permissions = {"server_1": ["tool_a"]}

    mock_prisma = MagicMock()
    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
        with patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            side_effect=HTTPException(
                status_code=404,
                detail={"error": "Team doesn't exist in db. Team=litellm-dashboard."},
            ),
        ):
            with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_perm):
                result = await MCPRequestHandler.get_allowed_tools_for_server(
                    server_id="server_1",
                    user_api_key_auth=user_api_key_auth,
                )

                assert result == ["tool_a"]


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_for_team_uses_helper():
    """
    Test that _get_allowed_mcp_servers_for_team resolves both legacy
    object_permission fields (mcp_servers, mcp_access_groups) and the unified
    team.access_group_ids → access_mcp_server_ids path.
    """
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    # Register placeholder ids in the manager so expand_permission_list resolves them.
    for sid in ("direct-server1", "direct-server2"):
        global_mcp_server_manager.registry[sid] = MCPServer(
            server_id=sid,
            name=sid,
            server_name=sid,
            url=f"https://{sid}.example.com",
            transport=MCPTransport.http,
        )
    try:
        mock_object_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-789",
            mcp_servers=["direct-server1", "direct-server2"],
            mcp_access_groups=["dev-group"],
            vector_stores=[],
        )
        mock_team = LiteLLM_TeamTable(
            team_id="team-789",
            access_group_ids=[],
            object_permission_id="perm-789",
        )
        mock_team.object_permission = mock_object_permission

        mock_user_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="team-789",
        )

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                new_callable=AsyncMock,
                return_value=mock_team,
            ),
            patch.object(
                MCPRequestHandler,
                "get_mcp_servers_from_access_groups",
                new_callable=AsyncMock,
                return_value=["group-server1", "group-server2"],
            ) as mock_get_access_group_servers,
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(mock_user_auth)

            assert set(result) == {
                "direct-server1",
                "direct-server2",
                "group-server1",
                "group-server2",
            }

            mock_get_access_group_servers.assert_called_once_with(["dev-group"], requires_fresh_policy=False)
    finally:
        for sid in ("direct-server1", "direct-server2"):
            global_mcp_server_manager.registry.pop(sid, None)


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_for_team_with_no_object_permission():
    """
    Test that _get_allowed_mcp_servers_for_team returns empty list when
    the team has no object_permission and no access_group_ids.
    """
    from litellm.proxy._types import LiteLLM_TeamTable

    mock_team = LiteLLM_TeamTable(
        team_id="team-no-perm",
        access_group_ids=[],
        object_permission_id=None,
    )

    mock_user_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="team-no-perm",
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team,
        ),
    ):
        result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(mock_user_auth)

        assert result == []


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_for_team_without_user_auth_returns_empty():
    """Ensure helper returns empty list when no user auth is provided."""

    result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(None)

    assert result == []


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_for_team_without_team_id_returns_empty():
    """Ensure helper returns empty list when user lacks a team_id."""

    mock_user_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id=None,
    )

    result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(mock_user_auth)

    assert result == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_api_key_auth, prisma_client_value, scenario",
    [
        (None, object(), "no_user"),
        (
            UserAPIKeyAuth(api_key="test-key", user_id="test-user"),
            object(),
            "no_object_permission_id",
        ),
        (
            UserAPIKeyAuth(
                api_key="test-key",
                user_id="test-user",
                object_permission_id="perm-123",
            ),
            None,
            "no_prisma_client",
        ),
    ],
)
async def test_get_allowed_mcp_servers_for_key_guard_conditions(user_api_key_auth, prisma_client_value, scenario):
    """Ensure guard clauses return [] before hitting get_object_permission."""

    with patch(
        "litellm.proxy.auth.auth_checks.get_object_permission",
        new_callable=AsyncMock,
    ) as mock_get_perm:
        with patch("litellm.proxy.proxy_server.prisma_client", prisma_client_value):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(user_api_key_auth)

    assert result == []
    mock_get_perm.assert_not_called()


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_for_key_returns_empty_when_db_returns_none():
    """Ensure [] is returned when get_object_permission yields None."""

    user_api_key_auth = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        object_permission_id="perm-123",
    )

    mock_prisma = object()

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.auth.auth_checks.get_object_permission",
            new_callable=AsyncMock,
        ) as mock_get_perm,
    ):
        mock_get_perm.return_value = None

        result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(user_api_key_auth)

    assert result == []
    mock_get_perm.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_for_key_prefers_in_memory_permission():
    """Ensure in-memory object_permission is used without hitting the DB."""

    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    # Register "direct-server" in the manager so permission expansion resolves it.
    # Without this, expand_permission_list drops unknown ids as stale — which is
    # the correct production behavior but unrelated to what this test asserts.
    global_mcp_server_manager.registry["direct-server"] = MCPServer(
        server_id="direct-server",
        name="direct-server",
        server_name="direct-server",
        url="https://direct-server.example.com",
        transport=MCPTransport.http,
    )
    try:
        perms = LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-in-memory",
            mcp_servers=["direct-server"],
            mcp_access_groups=["grp-alpha"],
        )
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            object_permission=perms,
        )

        with patch(
            "litellm.proxy.auth.auth_checks.get_object_permission",
            new_callable=AsyncMock,
        ) as mock_get_perm:
            with patch.object(MCPRequestHandler, "get_mcp_servers_from_access_groups") as mock_access_groups:
                mock_access_groups.return_value = ["group-server"]

                result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(user_api_key_auth)

        assert set(result) == {"direct-server", "group-server"}
        mock_get_perm.assert_not_called()
        mock_access_groups.assert_called_once_with(["grp-alpha"], requires_fresh_policy=False)
    finally:
        global_mcp_server_manager.registry.pop("direct-server", None)


@pytest.mark.parametrize(
    ("agent_servers", "group_ceiling", "expected"),
    [
        ([], frozenset({"server_1"}), ("server_1",)),
        ([], frozenset({"server_1", "server_2", "server_3"}), ("server_1", "server_2")),
        ([], frozenset(), ()),
        (["server_2"], frozenset({"server_1", "server_2"}), ("server_2",)),
        (["server_1"], frozenset({"server_2"}), ()),
        (["server_1"], None, ("server_1",)),
    ],
)
def test_agent_capped_servers_intersects_agent_config_and_access_groups(agent_servers, group_ceiling, expected):
    """The agent's attached access groups cap the key/team servers alongside its own
    object_permission; groups naming no server deny all."""
    assert _agent_capped_servers(["server_1", "server_2"], agent_servers, group_ceiling) == expected


def test_agent_capped_servers_without_agent_restrictions_is_uncapped():
    assert _agent_capped_servers(["server_1", "server_2"], [], None) is None


@pytest.mark.asyncio
class TestAgentMCPPermissions:
    """Test agent-level MCP server and tool permission intersection."""

    @staticmethod
    def _agent_key_acting_for(user_id: str, team_id: str | None) -> UserAPIKeyAuth:
        agent_key = UserAPIKeyAuth(api_key="agent-key", user_id="agent-owner", team_id="agent-team", agent_id="agent-1")
        agent_key.agent_caller = AgentCaller(user_id=user_id, team_id=team_id)
        return agent_key

    @staticmethod
    def _team_servers(grants: dict[str, list[str]]) -> AsyncMock:
        async def by_team(user_api_key_auth: UserAPIKeyAuth | None = None) -> list[str]:
            assert user_api_key_auth is not None
            return grants.get(user_api_key_auth.team_id or "", [])

        return AsyncMock(side_effect=by_team)

    @staticmethod
    def _user_servers(grants: dict[str, list[str] | None]) -> AsyncMock:
        async def by_user(user_api_key_auth: UserAPIKeyAuth | None = None) -> list[str] | None:
            assert user_api_key_auth is not None
            return grants.get(user_api_key_auth.user_id or "", [])

        return AsyncMock(side_effect=by_user)

    async def test_agent_key_acting_for_a_user_is_capped_at_the_invoking_teams_servers(self):
        """LIT-8014: the agent's own key reaches server_1 and server_2, but the human who invoked it
        belongs to a team granted only server_2, so on their behalf the agent reaches only server_2."""
        agent_key = self._agent_key_acting_for(user_id="alice", team_id="callers")

        with (
            patch.object(  # test-quality-ok: the level resolvers read proxy_server globals with no injection seam
                MCPRequestHandler, "_get_allowed_mcp_servers_for_key", AsyncMock(return_value=["server_1", "server_2"])
            ),
            patch.object(  # test-quality-ok: same seam, keyed by which team is being asked about
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_team",
                self._team_servers({"callers": ["server_2", "server_3"]}),
            ),
            patch.object(  # test-quality-ok: agent object_permission lookup hits the DB, not under test here
                MCPRequestHandler, "get_allowed_mcp_servers_for_agent", AsyncMock(return_value=[])
            ),
            patch.object(  # test-quality-ok: neither the agent's owner nor the caller has a personal grant
                MCPRequestHandler, "_get_allowed_mcp_servers_for_user", self._user_servers({})
            ),
        ):
            assert await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth=agent_key) == ["server_2"]

    async def test_agent_key_acting_for_a_teamless_user_is_capped_at_that_users_servers(self):
        agent_key = self._agent_key_acting_for(user_id="alice", team_id=None)

        with (
            patch.object(  # test-quality-ok: the level resolvers read proxy_server globals with no injection seam
                MCPRequestHandler, "_get_allowed_mcp_servers_for_key", AsyncMock(return_value=["server_1", "server_2"])
            ),
            patch.object(  # test-quality-ok: same seam
                MCPRequestHandler, "_get_allowed_mcp_servers_for_team", self._team_servers({})
            ),
            patch.object(  # test-quality-ok: agent object_permission lookup hits the DB, not under test here
                MCPRequestHandler, "get_allowed_mcp_servers_for_agent", AsyncMock(return_value=[])
            ),
            patch.object(  # test-quality-ok: same seam, keyed by which user is being asked about
                MCPRequestHandler, "_get_allowed_mcp_servers_for_user", self._user_servers({"alice": ["server_1"]})
            ),
        ):
            assert await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth=agent_key) == ["server_1"]

    async def test_agent_key_acting_for_a_caller_whose_entitlement_is_unreadable_reaches_nothing(self):
        agent_key = self._agent_key_acting_for(user_id="alice", team_id=None)

        with (
            patch.object(  # test-quality-ok: the level resolvers read proxy_server globals with no injection seam
                MCPRequestHandler, "_get_allowed_mcp_servers_for_key", AsyncMock(return_value=["server_1"])
            ),
            patch.object(  # test-quality-ok: same seam
                MCPRequestHandler, "_get_allowed_mcp_servers_for_team", self._team_servers({})
            ),
            patch.object(  # test-quality-ok: agent object_permission lookup hits the DB, not under test here
                MCPRequestHandler, "get_allowed_mcp_servers_for_agent", AsyncMock(return_value=[])
            ),
            patch.object(  # test-quality-ok: None is the resolver's own "entitlement unresolvable" signal
                MCPRequestHandler, "_get_allowed_mcp_servers_for_user", self._user_servers({"alice": None})
            ),
        ):
            assert await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth=agent_key) == []

    @staticmethod
    def _tool_grants(grants: dict[str, dict[str, list[str]]], keyed_by: Literal["team_id", "user_id"]) -> AsyncMock:
        """Object permissions keyed by the ``team_id`` or ``user_id`` being asked about; anyone else has none."""

        async def by_principal(user_api_key_auth: UserAPIKeyAuth | None = None) -> LiteLLM_ObjectPermissionTable | None:
            assert user_api_key_auth is not None
            principal = (user_api_key_auth.team_id if keyed_by == "team_id" else user_api_key_auth.user_id) or ""
            tools = grants.get(principal)
            if tools is None:
                return None
            return LiteLLM_ObjectPermissionTable(object_permission_id=f"perm-{principal}", mcp_tool_permissions=tools)

        return AsyncMock(side_effect=by_principal)

    @contextlib.contextmanager
    def _caller_tool_levels(
        self, team_grants: dict[str, dict[str, list[str]]], user_grants: dict[str, dict[str, list[str]]]
    ):
        with (
            patch.object(  # test-quality-ok: the level loaders read proxy_server globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch.object(  # test-quality-ok: same seam, keyed by which team is being asked about
                MCPRequestHandler, "_get_team_object_permission", self._tool_grants(team_grants, keyed_by="team_id")
            ),
            patch.object(  # test-quality-ok: same seam, keyed by which user is being asked about
                MCPRequestHandler, "_get_user_object_permission", self._tool_grants(user_grants, keyed_by="user_id")
            ),
            patch.object(  # test-quality-ok: agent object_permission lookup hits the DB, not under test here
                MCPRequestHandler, "_get_agent_object_permission", AsyncMock(return_value=None)
            ),
        ):
            yield

    async def test_agent_key_acting_for_a_user_only_sees_the_tools_that_user_may_call(self):
        """The agent's key may call every tool on server-a, the invoking team grants two of them and the
        invoking user only one, so on that user's behalf the agent sees exactly that one tool."""
        agent_key = self._agent_key_acting_for(user_id="alice", team_id="callers")

        with self._caller_tool_levels(
            team_grants={"callers": {"server-a": ["read_wiki_structure", "ask_wiki_question"]}},
            user_grants={"alice": {"server-a": ["read_wiki_structure", "read_wiki_contents"]}},
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("server-a", agent_key) == [
                "read_wiki_structure"
            ]

    async def test_agent_key_acting_for_a_user_without_tool_grants_keeps_its_own_tools(self):
        agent_key = self._agent_key_acting_for(user_id="alice", team_id="callers")

        with self._caller_tool_levels(team_grants={}, user_grants={}):
            assert await MCPRequestHandler.get_allowed_tools_for_server("server-a", agent_key) is None

    async def test_agent_key_acting_for_a_team_is_capped_at_that_teams_tools_on_the_server(self):
        agent_key = self._agent_key_acting_for(user_id="alice", team_id="callers")

        with self._caller_tool_levels(
            team_grants={"callers": {"server-a": ["ask_wiki_question"], "server-b": ["other"]}}, user_grants={}
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("server-a", agent_key) == ["ask_wiki_question"]
            assert await MCPRequestHandler.get_allowed_tools_for_server("server-c", agent_key) is None

    async def test_agent_key_not_acting_for_anyone_ignores_the_caller_tool_ceiling(self):
        agent_key = UserAPIKeyAuth(api_key="agent-key", user_id="agent-owner", team_id="agent-team", agent_id="agent-1")

        with self._caller_tool_levels(
            team_grants={"callers": {"server-a": ["ask_wiki_question"]}},
            user_grants={"alice": {"server-a": ["read_wiki_structure"]}},
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("server-a", agent_key) is None

    async def test_agent_key_acting_for_a_caller_whose_team_is_unreadable_gets_no_tools(self):
        agent_key = self._agent_key_acting_for(user_id="alice", team_id="callers")

        async def only_the_callers_team_is_unreadable(
            user_api_key_auth: UserAPIKeyAuth | None = None,
        ) -> LiteLLM_ObjectPermissionTable | None:
            if user_api_key_auth is not None and user_api_key_auth.team_id == "callers":
                raise RuntimeError("db down")
            return None

        with (
            patch.object(  # test-quality-ok: the level loaders read proxy_server globals with no injection seam
                MCPRequestHandler, "_get_key_object_permission", return_value=None
            ),
            patch.object(  # test-quality-ok: same seam; the agent's own team resolves, the caller's team does not
                MCPRequestHandler,
                "_get_team_object_permission",
                AsyncMock(side_effect=only_the_callers_team_is_unreadable),
            ),
            patch.object(  # test-quality-ok: same seam
                MCPRequestHandler, "_get_user_object_permission", AsyncMock(return_value=None)
            ),
            patch.object(  # test-quality-ok: agent object_permission lookup hits the DB, not under test here
                MCPRequestHandler, "_get_agent_object_permission", AsyncMock(return_value=None)
            ),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("server-a", agent_key) == []

    async def test_get_allowed_mcp_servers_agent_intersection(self):
        """Key/team allow [server_1, server_2]; agent allows [server_1]. Result = [server_1]."""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id="test-team",
            agent_id="agent-123",
        )
        with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_key") as mock_key:
            with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team") as mock_team:
                with patch.object(MCPRequestHandler, "get_allowed_mcp_servers_for_agent") as mock_agent:
                    mock_key.return_value = ["server_1", "server_2"]
                    mock_team.return_value = []
                    mock_agent.return_value = ["server_1"]
                    result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth=user_api_key_auth)
                    assert sorted(result) == ["server_1"]
                    mock_agent.assert_called_once_with(user_api_key_auth, grant_links=None)

    async def test_get_allowed_mcp_servers_agent_no_restriction(self):
        """Agent with no object_permission returns []; no intersection applied (inherit key/team)."""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            agent_id="agent-456",
        )
        with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_key") as mock_key:
            with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team") as mock_team:
                with patch.object(MCPRequestHandler, "get_allowed_mcp_servers_for_agent") as mock_agent:
                    mock_key.return_value = ["server_1", "server_2"]
                    mock_team.return_value = []
                    mock_agent.return_value = []  # no agent-level restriction
                    result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth=user_api_key_auth)
                    assert sorted(result) == ["server_1", "server_2"]
                    mock_agent.assert_called_once_with(user_api_key_auth, grant_links=None)

    async def test_agent_access_group_server_ceiling_expands_group_servers(self):
        from litellm.proxy.agent_endpoints.auth.agent_access_groups import AgentAccessGroupCeiling
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
        from litellm.types.mcp import MCPTransport
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        asked: list[str] = []

        async def resolve(agent_id: str) -> AgentAccessGroupCeiling | None:
            asked.append(agent_id)
            return AgentAccessGroupCeiling(
                access_group_ids=("ag-1",),
                models=frozenset(),
                mcp_server_ids=frozenset({"aliased-server"}),
                agent_ids=frozenset(),
            )

        global_mcp_server_manager.registry["ag-server-id"] = MCPServer(
            server_id="ag-server-id",
            name="ag-server",
            server_name="ag-server",
            alias="aliased-server",
            url="https://ag-server.example.com",
            transport=MCPTransport.http,
        )
        try:
            result = await MCPRequestHandler._get_agent_access_group_server_ceiling(
                UserAPIKeyAuth(api_key="test-key", agent_id="agent-ag"), resolve
            )
        finally:
            global_mcp_server_manager.registry.pop("ag-server-id", None)

        assert result == frozenset({"ag-server-id"})
        assert asked == ["agent-ag"]
        assert (
            await MCPRequestHandler._get_agent_access_group_server_ceiling(UserAPIKeyAuth(api_key="k"), resolve) is None
        )
        assert asked == ["agent-ag"]

    async def test_get_allowed_mcp_servers_key_team_agent_intersection(self):
        """Key allows [1, 2], agent allows [2, 3]. Result = [2]."""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            agent_id="agent-789",
        )
        with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_key") as mock_key:
            with patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_team") as mock_team:
                with patch.object(MCPRequestHandler, "get_allowed_mcp_servers_for_agent") as mock_agent:
                    mock_key.return_value = ["server_1", "server_2"]
                    mock_team.return_value = []
                    mock_agent.return_value = ["server_2", "server_3"]
                    result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth=user_api_key_auth)
                    assert sorted(result) == ["server_2"]

    async def test_get_allowed_tools_for_server_agent_intersection(self):
        """Key allows [tool_a, tool_b], agent allows [tool_a]. Result = [tool_a]."""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            agent_id="agent-tools",
        )
        key_perm = MagicMock()
        key_perm.mcp_tool_permissions = {"server_1": ["tool_a", "tool_b"]}
        team_perm = None
        with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_perm):
            with patch.object(
                MCPRequestHandler,
                "_get_team_object_permission",
                new_callable=AsyncMock,
                return_value=team_perm,
            ):
                with patch.object(
                    MCPRequestHandler,
                    "get_agent_tool_permissions_for_server",
                    new_callable=AsyncMock,
                    return_value=["tool_a"],
                ) as mock_agent_tools:
                    result = await MCPRequestHandler.get_allowed_tools_for_server(
                        server_id="server_1",
                        user_api_key_auth=user_api_key_auth,
                    )
                    assert result == ["tool_a"]
                    mock_agent_tools.assert_called_once()
                    call_kwargs = mock_agent_tools.call_args.kwargs
                    assert call_kwargs["server_id"] == "server_1"
                    assert call_kwargs["user_api_key_auth"] == user_api_key_auth

    async def test_get_allowed_tools_for_server_agent_no_restriction(self):
        """Agent has no tool permissions for server; key/team result is unchanged."""
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            agent_id="agent-no-tools",
        )
        key_perm = MagicMock()
        key_perm.mcp_tool_permissions = {"server_1": ["tool_a", "tool_b"]}
        with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_perm):
            with patch.object(
                MCPRequestHandler,
                "_get_team_object_permission",
                new_callable=AsyncMock,
                return_value=None,
            ):
                with patch.object(
                    MCPRequestHandler,
                    "get_agent_tool_permissions_for_server",
                    new_callable=AsyncMock,
                    return_value=None,
                ):
                    result = await MCPRequestHandler.get_allowed_tools_for_server(
                        server_id="server_1",
                        user_api_key_auth=user_api_key_auth,
                    )
                    assert sorted(result) == ["tool_a", "tool_b"]

    def _agent_object_permission(self, *, toolset_ids, servers=(), tool_permissions=None):
        agent_object_permission = MagicMock()
        agent_object_permission.mcp_servers = list(servers)
        agent_object_permission.mcp_access_groups = []
        agent_object_permission.mcp_tool_permissions = tool_permissions
        agent_object_permission.mcp_toolsets = list(toolset_ids)
        return agent_object_permission

    def _mock_manager_with_toolsets(self, toolset_perms):
        mock_manager = MagicMock()
        mock_manager.expand_permission_list = MagicMock(side_effect=lambda servers: list(servers))
        mock_manager.expand_tool_permissions = MagicMock(side_effect=lambda perms: perms or {})
        mock_manager.resolve_toolset_tool_permissions = AsyncMock(return_value=toolset_perms)
        return mock_manager

    def _agent_toolset_patches(self, agent_object_permission, mock_manager):
        return (
            patch.object(  # test-quality-ok: stub the agent perm loader; the resolver reads module globals with no injection seam
                MCPRequestHandler, "_get_agent_object_permission", AsyncMock(return_value=agent_object_permission)
            ),
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling toolset tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                mock_manager,
            ),
            patch.object(  # test-quality-ok: access-group lookup hits the DB, not under test here
                MCPRequestHandler, "get_mcp_servers_from_access_groups", AsyncMock(return_value=[])
            ),
        )

    async def test_get_allowed_mcp_servers_for_agent_includes_toolset_servers(self):
        """An agent granted only mcp_toolsets reaches the toolset's servers, exactly as a
        key, team, or org granted only toolsets does"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", agent_id="agent-toolsets")
        agent_object_permission = self._agent_object_permission(toolset_ids=["toolset-1"], servers=["server-direct"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["lookup_status"]})

        with contextlib.ExitStack() as stack:
            for patcher in self._agent_toolset_patches(agent_object_permission, mock_manager):
                stack.enter_context(patcher)
            result = await MCPRequestHandler.get_allowed_mcp_servers_for_agent(user_api_key_auth)

        assert sorted(result) == ["server-a", "server-direct"]
        mock_manager.resolve_toolset_tool_permissions.assert_awaited_once_with(
            toolset_ids=["toolset-1"], requires_fresh_policy=False
        )

    async def test_get_allowed_mcp_servers_toolset_only_agent_caps_key_servers(self):
        """Regression: an agent whose only grant is a toolset used to resolve to [] and place
        no ceiling at all, so a key bound to it kept every server the key itself granted"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", agent_id="agent-toolsets")
        agent_object_permission = self._agent_object_permission(toolset_ids=["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["lookup_status"]})

        with contextlib.ExitStack() as stack:
            for patcher in self._agent_toolset_patches(agent_object_permission, mock_manager):
                stack.enter_context(patcher)
            stack.enter_context(
                patch.object(  # test-quality-ok: key resolution has its own tests; pin its grants here
                    MCPRequestHandler,
                    "_get_allowed_mcp_servers_for_key",
                    AsyncMock(return_value=["server-a", "server-b"]),
                )
            )
            stack.enter_context(
                patch.object(  # test-quality-ok: team resolution has its own tests; pin it empty here
                    MCPRequestHandler, "_get_allowed_mcp_servers_for_team", AsyncMock(return_value=[])
                )
            )
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

        assert result == ["server-a"]

    async def test_get_allowed_mcp_servers_agent_dangling_toolset_denies(self):
        """An agent toolset that resolves to nothing is a known restriction with unknown
        contents: deny, never fall through to the key's own servers"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", agent_id="agent-toolsets")
        agent_object_permission = self._agent_object_permission(toolset_ids=["toolset-gone"])
        mock_manager = self._mock_manager_with_toolsets({})

        with contextlib.ExitStack() as stack:
            for patcher in self._agent_toolset_patches(agent_object_permission, mock_manager):
                stack.enter_context(patcher)
            with pytest.raises(UnloadableEntitlementError):
                await MCPRequestHandler.get_allowed_mcp_servers_for_agent(user_api_key_auth)
            stack.enter_context(
                patch.object(  # test-quality-ok: key resolution has its own tests; pin its grants here
                    MCPRequestHandler,
                    "_get_allowed_mcp_servers_for_key",
                    AsyncMock(return_value=["server-a", "server-b"]),
                )
            )
            stack.enter_context(
                patch.object(  # test-quality-ok: team resolution has its own tests; pin it empty here
                    MCPRequestHandler, "_get_allowed_mcp_servers_for_team", AsyncMock(return_value=[])
                )
            )
            result = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)

        assert result == []

    async def test_get_agent_tool_permissions_for_server_unions_direct_and_toolset_tools(self):
        """The agent's tool ceiling on a server is its direct tool grants plus the tools its
        toolsets grant there, and None only when neither names the server"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", agent_id="agent-toolsets")
        agent_object_permission = self._agent_object_permission(
            toolset_ids=["toolset-1"], tool_permissions={"server-a": ["tool_direct"]}
        )
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["tool_via_toolset"], "server-b": ["tool_b"]})

        with contextlib.ExitStack() as stack:
            for patcher in self._agent_toolset_patches(agent_object_permission, mock_manager):
                stack.enter_context(patcher)
            server_a_tools = await MCPRequestHandler.get_agent_tool_permissions_for_server(
                "server-a", user_api_key_auth
            )
            server_b_tools = await MCPRequestHandler.get_agent_tool_permissions_for_server(
                "server-b", user_api_key_auth
            )
            server_c_tools = await MCPRequestHandler.get_agent_tool_permissions_for_server(
                "server-c", user_api_key_auth
            )

        assert sorted(server_a_tools) == ["tool_direct", "tool_via_toolset"]
        assert server_b_tools == ["tool_b"]
        assert server_c_tools is None

    async def test_get_allowed_tools_for_server_toolset_only_agent_caps_key_tools(self):
        """Regression: a key allowing [tool_a, tool_b] bound to an agent whose toolset grants
        only tool_a on the server ends with [tool_a]; the toolset used to be ignored"""
        user_api_key_auth = UserAPIKeyAuth(api_key="test-key", agent_id="agent-toolsets")
        agent_object_permission = self._agent_object_permission(toolset_ids=["toolset-1"])
        mock_manager = self._mock_manager_with_toolsets({"server-a": ["tool_a"]})
        key_perm = MagicMock()
        key_perm.mcp_tool_permissions = {"server-a": ["tool_a", "tool_b"]}
        key_perm.mcp_toolsets = []

        with contextlib.ExitStack() as stack:
            for patcher in self._agent_toolset_patches(agent_object_permission, mock_manager):
                stack.enter_context(patcher)
            stack.enter_context(
                patch.object(  # test-quality-ok: stub the key perm loader; the resolver reads module globals with no injection seam
                    MCPRequestHandler, "_get_key_object_permission", return_value=key_perm
                )
            )
            stack.enter_context(
                patch.object(  # test-quality-ok: team resolution has its own tests; pin it absent here
                    MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)
                )
            )
            result = await MCPRequestHandler.get_allowed_tools_for_server("server-a", user_api_key_auth)

        assert result == ["tool_a"]

    async def test_get_agent_object_permission_uses_shared_helper(self):
        """``_get_agent_object_permission`` must resolve the agent's
        ``object_permission_id`` and then defer to the shared
        ``get_object_permission`` helper so cache entries are shared with the
        org / team / key paths."""

        cache = UserApiKeyCache()
        agent_row = MagicMock()
        agent_row.object_permission_id = "perm-xyz"
        prisma_client = MagicMock()
        prisma_client.db.litellm_agentstable.find_unique = AsyncMock(return_value=agent_row)
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            agent_id="agent-shared",
        )
        expected_perm = MagicMock()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
            patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
            patch(
                "litellm.proxy.auth.auth_checks.get_object_permission",
                new_callable=AsyncMock,
                return_value=expected_perm,
            ) as mock_get_perm,
        ):
            result = await MCPRequestHandler._get_agent_object_permission(user_api_key_auth)
            assert result is expected_perm
            mock_get_perm.assert_awaited_once()
            assert mock_get_perm.await_args.kwargs["object_permission_id"] == "perm-xyz"

            # Second call: the agent_id -> object_permission_id mapping is
            # cached, so the agent row is not re-fetched.
            prisma_client.db.litellm_agentstable.find_unique.reset_mock()
            await MCPRequestHandler._get_agent_object_permission(user_api_key_auth)
            prisma_client.db.litellm_agentstable.find_unique.assert_not_called()

    async def test_get_agent_object_permission_caches_missing_permission(self):
        """When the agent has no ``object_permission_id`` the sentinel must be
        cached so subsequent requests do not hit the DB again."""

        cache = UserApiKeyCache()
        agent_row = MagicMock()
        agent_row.object_permission_id = None
        prisma_client = MagicMock()
        prisma_client.db.litellm_agentstable.find_unique = AsyncMock(return_value=agent_row)
        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            agent_id="agent-no-perm",
        )

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
            patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
            patch(
                "litellm.proxy.auth.auth_checks.get_object_permission",
                new_callable=AsyncMock,
            ) as mock_get_perm,
        ):
            assert await MCPRequestHandler._get_agent_object_permission(user_api_key_auth) is None
            assert await MCPRequestHandler._get_agent_object_permission(user_api_key_auth) is None

            mock_get_perm.assert_not_awaited()
            prisma_client.db.litellm_agentstable.find_unique.assert_awaited_once()


@pytest.mark.asyncio
async def test_tool_permission_servers_included_in_allowed_servers():
    """
    Servers listed only in mcp_tool_permissions (not in mcp_servers)
    should still be accessible.

    Regression test for https://github.com/BerriAI/litellm/issues/21954
    """
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    # Register the server id so expand_permission_list resolves it rather than
    # dropping it as stale.
    global_mcp_server_manager.registry["server_id_123"] = MCPServer(
        server_id="server_id_123",
        name="server_id_123",
        server_name="server_id_123",
        url="https://server-id-123.example.com",
        transport=MCPTransport.http,
    )
    try:
        perm = MagicMock()
        perm.mcp_servers = []
        perm.mcp_access_groups = []
        perm.mcp_tool_permissions = {"server_id_123": ["tool_a", "tool_b"]}

        user_api_key_auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
        )

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=perm),
            patch.object(
                MCPRequestHandler,
                "get_mcp_servers_from_access_groups",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(
                user_api_key_auth=user_api_key_auth,
            )
            assert "server_id_123" in result
    finally:
        global_mcp_server_manager.registry.pop("server_id_123", None)


# ---------------------------------------------------------------------------
# Org-level MCP permission tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestOrgMCPPermissions:
    """Tests for org-level MCP server permission enforcement."""

    def _make_auth(self, org_id=None, team_id=None) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id=team_id,
            org_id=org_id,
        )

    @pytest.mark.parametrize(
        "key_servers,team_servers,org_servers,expected,scenario",
        [
            (
                ["s1", "s2"],
                [],
                None,
                ["s1", "s2"],
                "no_org_id",
            ),
            (
                ["s1", "s2"],
                [],
                [],
                ["s1", "s2"],
                "org_empty_no_restriction",
            ),
            (
                [],
                [],
                ["org_s1", "org_s2"],
                ["org_s1", "org_s2"],
                "org_only_ceiling",
            ),
            (
                ["s1", "s2"],
                [],
                ["s1", "org_only"],
                ["s1"],
                "org_intersection",
            ),
            (
                ["s1", "s2"],
                [],
                ["org_s1"],
                [],
                "no_overlap_denied",
            ),
            (
                ["s1", "s2"],
                ["s1", "s2", "s3"],
                ["s1"],
                ["s1"],
                "team_then_org",
            ),
            (
                ["s1"],
                ["s2"],
                ["s1", "s2", "org_s1"],
                [],
                "key_team_conflict_not_expanded_by_org",
            ),
        ],
    )
    async def test_get_allowed_mcp_servers_with_org(
        self,
        key_servers,
        team_servers,
        org_servers,
        expected,
        scenario,
    ):
        org_id = "org-123" if org_servers is not None else None
        auth = self._make_auth(org_id=org_id)

        with (
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_key",
                new_callable=AsyncMock,
                return_value=key_servers,
            ),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_team",
                new_callable=AsyncMock,
                return_value=team_servers,
            ),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_org",
                new_callable=AsyncMock,
                return_value=org_servers if org_servers is not None else [],
            ),
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
            assert sorted(result) == sorted(expected), f"scenario={scenario}"

    async def test_get_org_object_permission_no_org_id(self):
        auth = self._make_auth(org_id=None)
        result = await MCPRequestHandler._get_org_object_permission(auth)
        assert result is None

    async def test_get_org_object_permission_no_prisma(self):
        auth = self._make_auth(org_id="org-123")
        with patch(
            "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.MCPRequestHandler._get_org_object_permission",
            new_callable=AsyncMock,
            return_value=None,
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_org(auth)
            assert result == []

    async def test_get_allowed_mcp_servers_for_org_direct_servers(self):
        auth = self._make_auth(org_id="org-123")

        mock_perm = MagicMock()
        mock_perm.mcp_toolsets = None  # a bare MagicMock attr reads as a DECLARED toolset and now denies
        mock_perm.mcp_servers = ["org_server_1", "org_server_2"]
        mock_perm.mcp_access_groups = []
        mock_perm.mcp_tool_permissions = {}

        with (
            patch.object(
                MCPRequestHandler,
                "_get_org_object_permission",
                new_callable=AsyncMock,
                return_value=mock_perm,
            ),
            patch.object(
                MCPRequestHandler,
                "get_mcp_servers_from_access_groups",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_org(auth)
            assert sorted(result) == ["org_server_1", "org_server_2"]

    async def test_get_allowed_mcp_servers_for_org_access_groups(self):
        auth = self._make_auth(org_id="org-123")

        mock_perm = MagicMock()
        mock_perm.mcp_toolsets = None  # a bare MagicMock attr reads as a DECLARED toolset and now denies
        mock_perm.mcp_servers = []
        mock_perm.mcp_access_groups = ["group-a"]
        mock_perm.mcp_tool_permissions = {}

        with (
            patch.object(
                MCPRequestHandler,
                "_get_org_object_permission",
                new_callable=AsyncMock,
                return_value=mock_perm,
            ),
            patch.object(
                MCPRequestHandler,
                "get_mcp_servers_from_access_groups",
                new_callable=AsyncMock,
                return_value=["group_server_1"],
            ),
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_org(auth)
            assert "group_server_1" in result

    async def test_get_allowed_mcp_servers_for_org_tool_permissions_only(self):
        auth = self._make_auth(org_id="org-123")

        mock_perm = MagicMock()
        mock_perm.mcp_toolsets = None  # a bare MagicMock attr reads as a DECLARED toolset and now denies
        mock_perm.mcp_servers = []
        mock_perm.mcp_access_groups = []
        mock_perm.mcp_tool_permissions = {"tool_only_server": ["tool_x"]}

        with (
            patch.object(
                MCPRequestHandler,
                "_get_org_object_permission",
                new_callable=AsyncMock,
                return_value=mock_perm,
            ),
            patch.object(
                MCPRequestHandler,
                "get_mcp_servers_from_access_groups",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_org(auth)
            assert "tool_only_server" in result

    async def test_get_allowed_mcp_servers_for_org_no_object_permission(self):
        auth = self._make_auth(org_id="org-123")

        with patch.object(
            MCPRequestHandler,
            "_get_org_object_permission",
            new_callable=AsyncMock,
            return_value=None,
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_org(auth)
            assert result == []

    async def test_get_allowed_tools_for_server_org_ceiling(self):
        auth = self._make_auth(org_id="org-123")

        key_perm = MagicMock()
        key_perm.mcp_tool_permissions = {"server_1": ["tool_a", "tool_b", "tool_c"]}

        org_perm = MagicMock()
        org_perm.mcp_toolsets = None  # a bare MagicMock attr reads as a DECLARED toolset and now denies
        org_perm.mcp_tool_permissions = {"server_1": ["tool_a", "tool_b"]}

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_perm),
            patch.object(
                MCPRequestHandler,
                "_get_team_object_permission",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch.object(
                MCPRequestHandler,
                "_get_org_object_permission",
                new_callable=AsyncMock,
                return_value=org_perm,
            ),
        ):
            result = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server_1",
                user_api_key_auth=auth,
            )
            assert sorted(result) == ["tool_a", "tool_b"]

    async def test_get_allowed_tools_for_server_org_no_restriction(self):
        auth = self._make_auth(org_id="org-123")

        key_perm = MagicMock()
        key_perm.mcp_tool_permissions = {"server_1": ["tool_a", "tool_b"]}

        org_perm = MagicMock()
        org_perm.mcp_toolsets = None  # a bare MagicMock attr reads as a DECLARED toolset and now denies
        org_perm.mcp_tool_permissions = {}

        with (
            patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_perm),
            patch.object(
                MCPRequestHandler,
                "_get_team_object_permission",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch.object(
                MCPRequestHandler,
                "_get_org_object_permission",
                new_callable=AsyncMock,
                return_value=org_perm,
            ),
        ):
            result = await MCPRequestHandler.get_allowed_tools_for_server(
                server_id="server_1",
                user_api_key_auth=auth,
            )
            assert sorted(result) == ["tool_a", "tool_b"]


# ---------------------------------------------------------------------------
# LIT-3189: key unified access_group_ids extend team MCP scope
# ---------------------------------------------------------------------------


def _patch_proxy_server_globals_for_mcp():
    """Non-None mocks so the helper's None-guard doesn't short-circuit."""
    return [
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
    ]


def _fake_mcp_access_group(
    access_group_id,
    access_mcp_server_ids=None,
    assigned_team_ids=None,
    assigned_key_ids=None,
):
    from litellm.proxy._types import LiteLLM_AccessGroupTable

    return LiteLLM_AccessGroupTable(
        access_group_id=access_group_id,
        access_group_name=access_group_id,
        access_mcp_server_ids=access_mcp_server_ids or [],
        assigned_team_ids=assigned_team_ids or [],
        assigned_key_ids=assigned_key_ids or [],
    )


def _start_patches(patches):
    for p in patches:
        p.start()


def _stop_patches(patches):
    for p in patches:
        p.stop()


@pytest.mark.asyncio
async def test_mcp_key_access_group_extras_when_team_authorized():
    """Group's assigned_team_ids includes key's team and grants an MCP server → server returned."""
    valid_token = UserAPIKeyAuth(
        token="test-token",
        access_group_ids=["mcp-premium"],
        team_id="team-a",
    )
    fake_ag = _fake_mcp_access_group(
        access_group_id="mcp-premium",
        access_mcp_server_ids=["srv-stripe"],
        assigned_team_ids=["team-a"],
    )

    mock_mgr = MagicMock()
    mock_mgr.expand_permission_list.side_effect = lambda x: list(x)

    patches = _patch_proxy_server_globals_for_mcp() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            return_value=fake_ag,
        ),
        patch(
            "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
            mock_mgr,
        ),
    ]
    _start_patches(patches)
    try:
        result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(valid_token)
        assert result == ["srv-stripe"]
    finally:
        _stop_patches(patches)


@pytest.mark.asyncio
async def test_mcp_key_access_group_extras_when_key_directly_authorized():
    """Group's assigned_key_ids includes the key's token → server returned (per-key auth)."""
    valid_token = UserAPIKeyAuth(
        token="test-token-hashed",
        access_group_ids=["mcp-per-key"],
        team_id="team-a",
    )
    fake_ag = _fake_mcp_access_group(
        access_group_id="mcp-per-key",
        access_mcp_server_ids=["srv-stripe"],
        assigned_team_ids=[],
        assigned_key_ids=["test-token-hashed"],
    )

    mock_mgr = MagicMock()
    mock_mgr.expand_permission_list.side_effect = lambda x: list(x)

    patches = _patch_proxy_server_globals_for_mcp() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            return_value=fake_ag,
        ),
        patch(
            "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
            mock_mgr,
        ),
    ]
    _start_patches(patches)
    try:
        result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(valid_token)
        assert result == ["srv-stripe"]
    finally:
        _stop_patches(patches)


@pytest.mark.asyncio
async def test_mcp_key_access_group_extras_when_key_has_no_groups():
    """Empty access_group_ids → no extras, no DB read."""
    valid_token = UserAPIKeyAuth(
        token="test-token",
        access_group_ids=[],
        team_id="team-a",
    )
    result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(valid_token)
    assert result == []


@pytest.mark.asyncio
async def test_mcp_key_access_group_extras_when_group_has_no_servers():
    """Group authorizes the team but its access_mcp_server_ids is empty → no extras."""
    valid_token = UserAPIKeyAuth(
        token="test-token",
        access_group_ids=["mcp-empty"],
        team_id="team-a",
    )
    fake_ag = _fake_mcp_access_group(
        access_group_id="mcp-empty",
        access_mcp_server_ids=[],
        assigned_team_ids=["team-a"],
    )

    patches = _patch_proxy_server_globals_for_mcp() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            return_value=fake_ag,
        ),
    ]
    _start_patches(patches)
    try:
        result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(valid_token)
        assert result == []
    finally:
        _stop_patches(patches)


@pytest.mark.asyncio
async def test_mcp_key_access_group_extras_granted_even_when_group_authorizes_neither():
    """Grants are ungated: attaching the group to the key is itself the grant, so its
    servers are contributed even when assigned_team_ids/assigned_key_ids exclude this
    caller. (A team member self-assigning a foreign group to reach past the team
    ceiling is a known, accepted-for-now tradeoff; restricting who may set
    key.access_group_ids is a separate concern.)"""
    valid_token = UserAPIKeyAuth(
        token="team-a-token",
        access_group_ids=["team-b-mcp-group"],
        team_id="team-a",
    )
    fake_ag = _fake_mcp_access_group(
        access_group_id="team-b-mcp-group",
        access_mcp_server_ids=["srv-finance-only"],
        assigned_team_ids=["team-b"],
        assigned_key_ids=["team-b-token"],
    )

    patches = _patch_proxy_server_globals_for_mcp() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            return_value=fake_ag,
        ),
    ]
    _start_patches(patches)
    try:
        result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(valid_token)
        assert result == ["srv-finance-only"]
    finally:
        _stop_patches(patches)


@pytest.mark.asyncio
async def test_mcp_key_access_group_extras_when_get_access_object_raises():
    """Group lookup failure is treated as no authorization (does not crash)."""
    valid_token = UserAPIKeyAuth(
        token="test-token",
        access_group_ids=["missing-mcp-group"],
        team_id="team-a",
    )
    patches = _patch_proxy_server_globals_for_mcp() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            side_effect=Exception("not found"),
        ),
    ]
    _start_patches(patches)
    try:
        result = await MCPRequestHandler._get_key_access_group_mcp_server_extras(valid_token)
        assert result == []
    finally:
        _stop_patches(patches)


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_unions_key_access_group_extras():
    """End-to-end: team has [srv-team], key access group grants [srv-extra] → both in final list.

    Without this fix [srv-extra] would be intersected away because the team doesn't list it.
    """
    auth = UserAPIKeyAuth(
        token="test-token",
        api_key="test-key",
        team_id="team-a",
        access_group_ids=["mcp-extra-group"],
    )

    with (
        patch.object(
            MCPRequestHandler,
            "_get_allowed_mcp_servers_for_key",
            new_callable=AsyncMock,
            return_value=[],
        ),
        patch.object(
            MCPRequestHandler,
            "_get_allowed_mcp_servers_for_team",
            new_callable=AsyncMock,
            return_value=["srv-team"],
        ),
        patch.object(
            MCPRequestHandler,
            "_get_key_access_group_mcp_server_extras",
            new_callable=AsyncMock,
            return_value=["srv-extra"],
        ),
    ):
        result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert sorted(result) == ["srv-extra", "srv-team"]


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_no_union_when_no_authorized_extras():
    """End-to-end: no authorized extras → behavior identical to today (team ceiling enforced)."""
    auth = UserAPIKeyAuth(
        token="test-token",
        api_key="test-key",
        team_id="team-a",
        access_group_ids=["mcp-foreign-group"],
    )

    with (
        patch.object(
            MCPRequestHandler,
            "_get_allowed_mcp_servers_for_key",
            new_callable=AsyncMock,
            return_value=["srv-key-only"],
        ),
        patch.object(
            MCPRequestHandler,
            "_get_allowed_mcp_servers_for_team",
            new_callable=AsyncMock,
            return_value=["srv-team"],
        ),
        patch.object(
            MCPRequestHandler,
            "_get_key_access_group_mcp_server_extras",
            new_callable=AsyncMock,
            return_value=[],
        ),
    ):
        # key ∩ team = {} (no overlap), extras = [] → final = []
        result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert result == []


# ---------------------------------------------------------------------------
# Issue #27657: team unified access_group_ids resolve to MCP servers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_team_access_group_ids_resolve_to_mcp_servers():
    """A virtual key with empty access_group_ids inherits MCP servers from
    its team's access_group_ids (mirror of the model-side resolution).

    Reproduction of https://github.com/BerriAI/litellm/issues/27657:
    the runtime used to ignore team.access_group_ids when computing the
    MCP scope, so virtual keys saw empty server lists even when their
    team had an MCP-granting access group attached.
    """
    from litellm.proxy._types import LiteLLM_TeamTable

    mock_team = LiteLLM_TeamTable(
        team_id="team-a",
        access_group_ids=["mcp-premium"],
        object_permission_id=None,
    )

    auth = UserAPIKeyAuth(
        token="test-token-hash",
        api_key="sk-test",
        team_id="team-a",
        access_group_ids=[],
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team,
        ),
        patch(
            "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
            new_callable=AsyncMock,
            return_value=["srv-stripe"],
        ) as mock_resolver,
    ):
        result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)

    assert result == ["srv-stripe"]
    mock_resolver.assert_called_once()
    assert mock_resolver.call_args.kwargs["access_group_ids"] == ["mcp-premium"]


@pytest.mark.asyncio
async def test_team_access_group_ids_union_with_object_permission():
    """When both legacy object_permission and unified team.access_group_ids
    grant MCP servers, the final list is their union."""
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    for sid in ("srv-direct",):
        global_mcp_server_manager.registry[sid] = MCPServer(
            server_id=sid,
            name=sid,
            server_name=sid,
            url=f"https://{sid}.example.com",
            transport=MCPTransport.http,
        )
    try:
        mock_object_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-1",
            mcp_servers=["srv-direct"],
            mcp_access_groups=[],
            vector_stores=[],
        )
        mock_team = LiteLLM_TeamTable(
            team_id="team-a",
            access_group_ids=["mcp-premium"],
            object_permission_id="perm-1",
        )
        mock_team.object_permission = mock_object_permission

        auth = UserAPIKeyAuth(
            token="test-token-hash",
            api_key="sk-test",
            team_id="team-a",
        )

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                new_callable=AsyncMock,
                return_value=mock_team,
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                new_callable=AsyncMock,
                return_value=["srv-stripe"],
            ),
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)

        assert set(result) == {"srv-direct", "srv-stripe"}
    finally:
        global_mcp_server_manager.registry.pop("srv-direct", None)


@pytest.mark.asyncio
async def test_team_access_group_ids_empty_returns_no_extras():
    """Empty team.access_group_ids → resolver called with [], short-circuits
    without DB access, no extras added."""
    from litellm.proxy._types import LiteLLM_TeamTable

    mock_team = LiteLLM_TeamTable(
        team_id="team-a",
        access_group_ids=[],
        object_permission_id=None,
    )

    auth = UserAPIKeyAuth(
        token="test-token-hash",
        api_key="sk-test",
        team_id="team-a",
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team,
        ),
        patch(
            "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
            new_callable=AsyncMock,
            return_value=[],
        ) as mock_resolver,
    ):
        result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)

    assert result == []
    mock_resolver.assert_called_once()
    assert mock_resolver.call_args.kwargs["access_group_ids"] == []


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_includes_team_access_group_extras_end_to_end():
    """End-to-end: virtual key has nothing of its own, team has an MCP
    access group → key sees the granted server through get_allowed_mcp_servers."""
    auth = UserAPIKeyAuth(
        token="test-token",
        api_key="sk-test",
        team_id="team-a",
        access_group_ids=[],
    )

    with (
        patch.object(
            MCPRequestHandler,
            "_get_allowed_mcp_servers_for_key",
            new_callable=AsyncMock,
            return_value=[],
        ),
        patch.object(
            MCPRequestHandler,
            "_get_allowed_mcp_servers_for_team",
            new_callable=AsyncMock,
            return_value=["srv-stripe"],
        ),
        patch.object(
            MCPRequestHandler,
            "_get_key_access_group_mcp_server_extras",
            new_callable=AsyncMock,
            return_value=[],
        ),
    ):
        result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert result == ["srv-stripe"]


@pytest.mark.asyncio
async def test_allowed_mcp_servers_for_key_excludes_access_group_ids():
    """The key's own ceiling (which is intersected against the team) must NOT resolve
    access_group_ids — those are additive grants handled separately, so folding them
    in here is exactly the bug this fix removes. A key with only access_group_ids and
    no object_permission yields an empty ceiling, and the group resolver is never
    called from this path."""
    auth = UserAPIKeyAuth(
        token="test-token-hash",
        api_key="sk-test",
        access_group_ids=["mcp-premium"],
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch(
            "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
            new_callable=AsyncMock,
            return_value=["srv-stripe"],
        ) as mock_resolver,
    ):
        result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(auth)

    assert result == []
    mock_resolver.assert_not_called()


@pytest.mark.asyncio
async def test_allowed_mcp_servers_for_key_uses_object_permission_not_access_groups():
    """The key's own ceiling is built from object_permission alone. Even when the key
    also carries access_group_ids that would resolve to other servers, those grants do
    NOT enter this (intersected) scope — only the object_permission server comes back.
    """
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    global_mcp_server_manager.registry["srv-direct"] = MCPServer(
        server_id="srv-direct",
        name="srv-direct",
        server_name="srv-direct",
        url="https://srv-direct.example.com",
        transport=MCPTransport.http,
    )
    try:
        perms = LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-1",
            mcp_servers=["srv-direct"],
            mcp_access_groups=[],
            vector_stores=[],
        )
        auth = UserAPIKeyAuth(
            token="test-token-hash",
            api_key="sk-test",
            access_group_ids=["mcp-premium"],
            object_permission=perms,
        )

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                new_callable=AsyncMock,
                return_value=["srv-stripe"],
            ) as mock_resolver,
        ):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_key(auth)

        assert set(result) == {"srv-direct"}
        mock_resolver.assert_not_called()
    finally:
        global_mcp_server_manager.registry.pop("srv-direct", None)


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_surfaces_ungated_key_access_group_grant_end_to_end():
    """End-to-end: a teamless key has an MCP-granting access group on its
    access_group_ids. The grant is resolved ungated by the additive extras path and
    surfaces through get_allowed_mcp_servers, even though the key's own ceiling
    (object_permission) is empty."""
    auth = UserAPIKeyAuth(
        token="test-token",
        api_key="sk-test",
        access_group_ids=["mcp-group"],
    )

    patches = _patch_proxy_server_globals_for_mcp() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
            new_callable=AsyncMock,
            return_value=["srv-deepwiki"],
        ),
    ]
    _start_patches(patches)
    try:
        extras = await MCPRequestHandler._get_key_access_group_mcp_server_extras(auth)
        assert extras == ["srv-deepwiki"]

        result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert result == ["srv-deepwiki"]
    finally:
        _stop_patches(patches)


def test_expand_permission_list_does_not_honor_all_proxy_sentinel():
    """The all-proxy sentinel is a team-only grant. The shared expand_permission_list
    also feeds the key/org/end_user/agent resolvers, so it must NOT expand the
    sentinel to the full registry; it passes through as an inert literal (denied
    downstream). Concrete ids still resolve normally. If the sentinel were expanded
    here, any stored key/org/end_user permission holding it would silently gain every
    server."""
    from litellm.proxy._types import SpecialMCPServerName
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    sentinel = SpecialMCPServerName.all_proxy_servers.value
    for sid in ("srv-x", "srv-y"):
        global_mcp_server_manager.registry[sid] = MCPServer(
            server_id=sid,
            name=sid,
            server_name=sid,
            url=f"https://{sid}.example.com",
            transport=MCPTransport.http,
        )
    try:
        result = global_mcp_server_manager.expand_permission_list([sentinel])
        assert set(result).isdisjoint({"srv-x", "srv-y"})
        assert result == [sentinel]
        assert global_mcp_server_manager.expand_permission_list(["srv-x"]) == ["srv-x"]
    finally:
        for sid in ("srv-x", "srv-y"):
            global_mcp_server_manager.registry.pop(sid, None)


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_for_team_expands_all_proxy_sentinel_dynamically(monkeypatch):
    """The TEAM resolver expands the all-proxy sentinel to every registered server and
    picks up a server registered later, so a team scoped to all-proxy tracks the live
    registry without any change to its stored permission. Reverting the team-side
    expansion collapses this to the inert literal and the result no longer contains the
    real servers."""
    from litellm.proxy import proxy_server
    from litellm.proxy._types import (
        LiteLLM_ObjectPermissionTable,
        LiteLLM_TeamTable,
        SpecialMCPServerName,
    )
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)
    monkeypatch.setattr(global_mcp_server_manager, "registry", {})
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {})

    for sid in ("srv-x", "srv-y"):
        global_mcp_server_manager.registry[sid] = MCPServer(
            server_id=sid,
            name=sid,
            server_name=sid,
            url=f"https://{sid}.example.com",
            transport=MCPTransport.http,
        )
    try:
        team_perm = LiteLLM_ObjectPermissionTable(
            object_permission_id="team-perm",
            mcp_servers=[SpecialMCPServerName.all_proxy_servers.value],
            mcp_access_groups=[],
            vector_stores=[],
        )
        team_obj = LiteLLM_TeamTable(
            team_id="team-1",
            access_group_ids=[],
            object_permission_id="team-perm",
        )
        team_obj.object_permission = team_perm
        auth = UserAPIKeyAuth(token="test-token", api_key="sk-test", team_id="team-1")

        patches = _patch_proxy_server_globals_for_mcp() + [
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                new_callable=AsyncMock,
                return_value=team_obj,
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ]
        _start_patches(patches)
        try:
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)
            assert set(result) == {"srv-x", "srv-y", ARTIFACTS_MCP_ID}

            global_mcp_server_manager.registry["srv-z"] = MCPServer(
                server_id="srv-z",
                name="srv-z",
                server_name="srv-z",
                url="https://srv-z.example.com",
                transport=MCPTransport.http,
            )
            result_after = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)
            assert "srv-z" in result_after
        finally:
            _stop_patches(patches)
    finally:
        for sid in ("srv-x", "srv-y", "srv-z"):
            global_mcp_server_manager.registry.pop(sid, None)


@pytest.mark.asyncio
async def test_key_with_all_proxy_sentinel_does_not_grant_all_servers():
    """Security regression: the all-proxy sentinel is a team-only grant. A KEY whose
    stored object_permission holds the sentinel (via a stale write, a configured
    default, or a bug) must NOT be silently widened to every server at runtime. A
    teamless key with the sentinel resolves to no real server — never srv-secret or the
    full registry. On the pre-hardening code the key path expanded the sentinel and
    this key would reach srv-secret."""
    from litellm.proxy._types import (
        LiteLLM_ObjectPermissionTable,
        SpecialMCPServerName,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    for sid in ("srv-x", "srv-y", "srv-secret"):
        global_mcp_server_manager.registry[sid] = MCPServer(
            server_id=sid,
            name=sid,
            server_name=sid,
            url=f"https://{sid}.example.com",
            transport=MCPTransport.http,
        )
    try:
        key_perm = LiteLLM_ObjectPermissionTable(
            object_permission_id="key-perm",
            mcp_servers=[SpecialMCPServerName.all_proxy_servers.value],
            mcp_access_groups=[],
            vector_stores=[],
        )
        auth = UserAPIKeyAuth(token="test-token", api_key="sk-test", object_permission=key_perm)

        patches = _patch_proxy_server_globals_for_mcp()
        _start_patches(patches)
        try:
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        finally:
            _stop_patches(patches)

        assert "srv-secret" not in result
        assert set(result).isdisjoint(global_mcp_server_manager.get_registry().keys())
    finally:
        for sid in ("srv-x", "srv-y", "srv-secret"):
            global_mcp_server_manager.registry.pop(sid, None)


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_team_all_proxy_key_scoped_to_one_end_to_end():
    """End-to-end: a team scoped to the all-proxy sentinel is a ceiling of every
    registered server, so a key scoped to a single server (srv-x) resolves to
    exactly that server (key ∩ all-servers == key). If the sentinel branch is
    reverted the team ceiling collapses to the literal marker, the intersection
    empties, and the result is [] instead of ["srv-x"]."""
    from litellm.proxy._types import (
        LiteLLM_ObjectPermissionTable,
        LiteLLM_TeamTable,
        SpecialMCPServerName,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    for sid in ("srv-x", "srv-y"):
        global_mcp_server_manager.registry[sid] = MCPServer(
            server_id=sid,
            name=sid,
            server_name=sid,
            url=f"https://{sid}.example.com",
            transport=MCPTransport.http,
        )
    try:
        key_perm = LiteLLM_ObjectPermissionTable(
            object_permission_id="key-perm",
            mcp_servers=["srv-x"],
            mcp_access_groups=[],
            vector_stores=[],
        )
        team_perm = LiteLLM_ObjectPermissionTable(
            object_permission_id="team-perm",
            mcp_servers=[SpecialMCPServerName.all_proxy_servers.value],
            mcp_access_groups=[],
            vector_stores=[],
        )
        team_obj = LiteLLM_TeamTable(
            team_id="team-1",
            access_group_ids=[],
            object_permission_id="team-perm",
        )
        team_obj.object_permission = team_perm

        auth = UserAPIKeyAuth(
            token="test-token",
            api_key="sk-test",
            team_id="team-1",
            object_permission=key_perm,
        )

        patches = _patch_proxy_server_globals_for_mcp() + [
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                new_callable=AsyncMock,
                return_value=team_obj,
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch.object(
                MCPRequestHandler,
                "get_mcp_servers_from_access_groups",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ]
        _start_patches(patches)
        try:
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        finally:
            _stop_patches(patches)

        assert result == ["srv-x"]
    finally:
        for sid in ("srv-x", "srv-y"):
            global_mcp_server_manager.registry.pop(sid, None)


@pytest.mark.asyncio
class TestMCPDcrBridgeDelegateAdmission:
    """Admission-side arm for a DCR-bridge ``oauth_delegate`` client that authenticates with
    a single envelope bearer (LIT-4338).

    A credential-free request reaches the named MCP handler so it can issue the initial OAuth
    challenge. Every bearer on that same route enters envelope resolution. A valid envelope opens
    under its live authorization context, while invalid envelopes and non-envelope bearers receive
    a named ``invalid_token`` challenge. Everything else stays on its existing admission path.
    """

    _MASTER_KEY = "sk-bridge-master-key-for-envelope-derivation"

    @staticmethod
    def _bridge_delegate_server(server_name="bridge_delegate_server", dcr_bridge=True, alias=None):
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        return MCPServer(
            server_id="bridge-server-id",
            name=server_name or "bridge-fallback-name",
            server_name=server_name,
            alias=alias,
            transport="http",
            auth_type=MCPAuth.oauth_delegate,
            dcr_bridge=dcr_bridge,
        )

    _KEY_HASH = "hashed-litellm-key-abc123"

    @classmethod
    def _mint_bridge_envelope(
        cls,
        *,
        key_hash=None,
        user_id=None,
        server_id="bridge-server-id",
        access_token="inner-upstream-access-token",
        token_type="Bearer",
        expires_in=1800,
        minted_at=None,
        master_key=None,
    ):
        from pydantic import SecretStr

        from litellm.proxy.mcp_server.outbound_credentials.bridge_credentials import (
            envelope_keys_from_master_key,
        )
        from litellm.proxy.mcp_server.outbound_credentials.envelope import (
            SealedEnvelope,
            UpstreamTokenGrant,
            key_hash_identity,
            mint_envelope,
            user_identity,
        )

        identity = (
            user_identity(server_id=server_id, user_id=user_id)
            if user_id is not None
            else key_hash_identity(server_id=server_id, key_hash=key_hash or cls._KEY_HASH)
        )
        keys = envelope_keys_from_master_key(master_key or cls._MASTER_KEY)
        now = minted_at or datetime.now(timezone.utc)
        sealed = mint_envelope(
            identity=identity,
            grant=UpstreamTokenGrant(
                access_token=SecretStr(access_token),
                token_type=token_type,
                expires_in=expires_in,
            ),
            keys=keys,
            now=now,
        )
        assert isinstance(sealed, SealedEnvelope), sealed
        return sealed.token.get_secret_value()

    @staticmethod
    def _reloaded_key(**overrides):
        """A live key record as ``get_key_object`` would return it: carries real authorization
        context (key identity, team, org, and an object-permission restricting MCP servers) so a
        test can prove admission admits under THAT context rather than a blank identity."""
        defaults = dict(
            user_id="envelope-user-42",
            api_key=TestMCPDcrBridgeDelegateAdmission._KEY_HASH,
            team_id="team-restricted",
            org_id="org-restricted",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-1", mcp_servers=["only-this-server"]
            ),
        )
        defaults.update(overrides)
        return UserAPIKeyAuth(**defaults)

    @staticmethod
    @contextlib.contextmanager
    def _patch_key_reload(*, return_value=None, side_effect=None, team_blocked=False, owner=None, project_object=None):
        """Patch the live-policy dependencies of the admission arm: the ``get_key_object`` reload,
        the ``prisma_client`` / ``user_api_key_cache`` globals, and optionally the live objects the
        policy gates re-check. ``team_blocked=True`` patches the centralized gate's
        ``get_team_object`` at the ``user_api_key_auth`` namespace it actually calls; ``owner``
        patches the SCIM gate's ``get_user_object`` (``auth_checks`` namespace); ``project_object``
        patches the centralized gate's ``get_project_object``. The team-membership lookup is
        patched to "no membership row". Unpatched lookups hit the MagicMock
        prisma and are swallowed (``_safe_fetch`` / the SCIM gate's fail-open), so their checks
        skip. Yields the ``get_key_object`` mock so callers can assert the sealed ``key_hash`` was
        the reload key."""
        from litellm.proxy.auth.auth_checks import OrganizationNotFoundError

        get_key_object = AsyncMock(return_value=return_value, side_effect=side_effect)
        get_org_object = AsyncMock(side_effect=OrganizationNotFoundError("Organization doesn't exist in db."))
        patchers = [
            patch("litellm.proxy.auth.auth_checks.get_key_object", get_key_object),
            patch(  # test-quality-ok: central auth now resolves org limits; this fixture models a missing org row
                "litellm.proxy.auth.auth_checks.get_org_object", get_org_object
            ),
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_membership",
                AsyncMock(return_value=None),
            ),
        ]
        if team_blocked:
            patchers.append(
                patch(
                    "litellm.proxy.auth.user_api_key_auth.get_team_object",
                    AsyncMock(return_value=MagicMock(blocked=True)),
                )
            )
        if owner is not None:
            patchers.append(patch("litellm.proxy.auth.auth_checks.get_user_object", AsyncMock(return_value=owner)))
        if project_object is not None:
            patchers.append(
                patch(
                    "litellm.proxy.auth.user_api_key_auth.get_project_object",
                    AsyncMock(return_value=project_object),
                )
            )
        with contextlib.ExitStack() as stack:
            for patcher in patchers:
                stack.enter_context(patcher)
            yield get_key_object

    @staticmethod
    @contextlib.contextmanager
    def _patch_user_reload(*, return_value=None, side_effect=None):
        """Patch the user-subject reload path an interactively-minted envelope takes: the
        ``get_user_object`` lookup ``reload_admitted_user`` runs (which also drives the SCIM gate),
        plus the ``prisma_client`` / ``user_api_key_cache`` globals. The team-membership lookup is
        patched to "no membership row". The centralized gate's own
        fetches fail-safe to None under the MagicMock prisma, so an unblocked user admits. Yields the
        ``get_user_object`` mock so a caller can assert the sealed user_id was the reload key."""
        get_user_object = AsyncMock(return_value=return_value, side_effect=side_effect)
        with (
            patch("litellm.proxy.auth.auth_checks.get_user_object", get_user_object),
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_membership",
                AsyncMock(return_value=None),
            ),
        ):
            yield get_user_object

    @staticmethod
    def _wrapped_user_lookup_error(original: BaseException) -> ValueError:
        """Reproduce get_user_object's exception contract (litellm/proxy/auth/auth_checks.py): a read
        failure that is not a database outage is re-raised as a bare ``ValueError`` with the original
        error only as ``__context__``, while an outage propagates raw (pinned by
        test_get_user_object_surfaces_a_db_outage_as_503_not_as_a_missing_user and
        test_get_user_object_still_reports_a_non_outage_read_failure_as_a_missing_user in
        test_auth_checks). The wrapped shape is the harder one for the outage classifier, so injecting
        it here keeps a chain-blind classifier from passing."""
        try:
            raise original
        except BaseException:
            try:
                raise ValueError(f"User doesn't exist in db. Got error - {original}")
            except ValueError as wrapped:
                return wrapped

    @staticmethod
    def _mcp_request(path="/mcp/bridge_delegate_server"):
        """A minimal ``Request`` for direct ``_admit_dcr_bridge_delegate`` calls, mirroring how
        ``process_mcp_request`` builds one from the ASGI scope with a stubbed empty JSON body."""
        from starlette.requests import Request

        request = Request(scope={"type": "http", "method": "POST", "path": path, "headers": [], "query_string": b""})

        async def mock_body():
            return b"{}"

        request.body = mock_body
        return request

    async def test_bridge_target_requires_literal_boolean_opt_ins(self):
        """Truthy proxy values must not opt an unresolved server into bridge admission."""
        for delegate_value, bridge_value in ((MagicMock(), True), (True, MagicMock())):
            server = MagicMock()
            server.is_oauth_delegate = delegate_value
            server.is_dcr_bridge = bridge_value
            server.server_name = "bridge_delegate_server"
            server.alias = None

            with patch(  # test-quality-ok: isolate the MCP registry when testing target selection
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager"
            ) as mock_mgr:
                mock_mgr.get_mcp_server_by_name.return_value = server
                assert (
                    MCPRequestHandler._single_dcr_bridge_delegate_target(
                        path="/mcp/bridge_delegate_server",
                        mcp_servers=None,
                        client_ip=None,
                    )
                    is None
                )

    async def test_credential_free_named_bridge_request_reaches_mcp_handler(self):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [],
        }

        with (
            patch(  # test-quality-ok: observe the auth boundary while testing admission orchestration
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch(  # test-quality-ok: isolate the MCP registry used by request admission
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager"
            ) as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            (
                auth_result,
                _mcp_auth_header,
                _mcp_servers,
                mcp_server_auth_headers,
                _oauth2_headers,
                _raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)

        mock_auth.assert_not_called()
        assert auth_result == UserAPIKeyAuth()
        assert mcp_server_auth_headers == {}

    @pytest.mark.parametrize(
        "headers",
        (
            [(b"x-mcp-auth", b"Bearer upstream-token")],
            [(b"x-mcp-bridge_delegate_server-authorization", b"Bearer upstream-token")],
        ),
        ids=("deprecated-mcp-auth", "per-server-auth"),
    )
    async def test_client_mcp_credentials_do_not_receive_keyless_bridge_admission(self, headers):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": headers,
        }

        with (
            patch(  # test-quality-ok: force credential rejection through request admission
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=401, detail="Invalid key"),
            ) as mock_auth,
            patch(  # test-quality-ok: isolate the MCP registry used by request admission
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager"
            ) as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_awaited_once()

    async def test_valid_envelope_reloads_live_key_and_admits_its_authorization_context(self):
        """A valid envelope admits under the LIVE key record the sealed key_hash references, not a
        blank identity: the reload is keyed by that exact hash, and the admitted auth carries the
        key's current team/org/object-permission (the MCP tool/server restrictions the finding was
        about). The heavyweight ``user_api_key_auth`` pipeline is still never invoked. The inner
        upstream token is injected under the per-server key for egress."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key()) as get_key_object,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            (
                auth_result,
                _mcp_auth_header,
                _mcp_servers,
                mcp_server_auth_headers,
                _oauth2_headers,
                _raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)

        # The live key was reloaded by the exact hash the envelope sealed.
        assert get_key_object.await_args.kwargs["hashed_token"] == self._KEY_HASH
        # Admission carries the reloaded key's authorization context, not a blank UserAPIKeyAuth.
        assert auth_result.user_id == "envelope-user-42"
        assert auth_result.team_id == "team-restricted"
        assert auth_result.org_id == "org-restricted"
        assert auth_result.object_permission is not None
        assert auth_result.object_permission.mcp_servers == ["only-this-server"]
        # The full raw-key auth pipeline is still bypassed for the envelope arm.
        mock_auth.assert_not_called()
        # Inner upstream token injected under the per-server key so egress forwards it.
        assert mcp_server_auth_headers == {
            "bridge_delegate_server": {"Authorization": "Bearer inner-upstream-access-token"}
        }

    async def test_user_subject_envelope_admits_under_the_reloaded_user(self):
        """An interactively-minted (user_id) envelope admits under the reloaded USER, not a key: the
        reload is keyed by the sealed user_id, the admitted auth carries that user_id, the raw-key
        pipeline is never invoked, and the inner upstream token is injected for egress. This is the
        interactive-DCR admission the whole flow exists for."""
        envelope = self._mint_bridge_envelope(user_id="sso-user-7")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_user_reload(
                return_value=MagicMock(
                    user_id="sso-user-7",
                    organization_id=None,
                    metadata={"scim_active": True},
                    user_role=None,
                    object_permission=None,
                    object_permission_id=None,
                )
            ) as get_user_object,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            (auth_result, _h, _s, mcp_server_auth_headers, _o, _r) = await MCPRequestHandler.process_mcp_request(scope)

        assert get_user_object.await_args.kwargs["user_id"] == "sso-user-7"
        assert auth_result.user_id == "sso-user-7"
        mock_auth.assert_not_called()
        assert mcp_server_auth_headers == {
            "bridge_delegate_server": {"Authorization": "Bearer inner-upstream-access-token"}
        }

    async def test_user_subject_envelope_carries_the_users_mcp_object_permission(self):
        """The admitted user's own MCP object permission rides on the returned auth so the shared
        get_allowed_mcp_servers grants the user their litellm-granted servers, rather than admitting a
        bare user with no MCP access. Regression for the signed-in SSO client getting zero tools because
        the reload dropped the user's object permission."""
        object_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="op-user-7", mcp_servers=["bridge_delegate_server"]
        )
        envelope = self._mint_bridge_envelope(user_id="sso-user-7")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_user_reload(
                return_value=MagicMock(
                    user_id="sso-user-7",
                    organization_id=None,
                    metadata={"scim_active": True},
                    user_role=None,
                    object_permission=object_permission,
                    object_permission_id="op-user-7",
                )
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            (auth_result, _h, _s, _headers, _o, _r) = await MCPRequestHandler.process_mcp_request(scope)

        assert auth_result.object_permission is not None
        assert auth_result.object_permission.mcp_servers == ["bridge_delegate_server"]

    async def test_user_subject_envelope_missing_user_fails_closed_401(self):
        """A user_id envelope whose user has since been deleted must fail closed with a 401, not a 500.
        get_user_object catches the missing row and re-raises a bare ValueError (it does not return None
        on the production path), so the reload must fail closed rather than let it propagate as an opaque
        500, and must not mistake the wrapped ValueError for a DB outage. Regression for the missing-user
        path surfacing as a 500."""
        envelope = self._mint_bridge_envelope(user_id="ghost-user")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_user_reload(side_effect=self._wrapped_user_lookup_error(Exception())),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401

    async def test_user_subject_envelope_db_outage_is_retryable_503(self):
        """A transient database outage while reloading the envelope's user is a retryable 503, not an
        opaque 500, matching the key path's contract so an interactive DCR client retries instead of
        treating a live identity as invalid. get_user_object wraps the outage in a bare ValueError, so this
        exercises the chain-aware classifier; a raw ConnectionError would falsely pass even the old
        chain-blind check because it is an OSError. Regression for the user reload dropping the 503 arm."""
        envelope = self._mint_bridge_envelope(user_id="sso-user-7")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_user_reload(
                side_effect=self._wrapped_user_lookup_error(ConnectionError("auth database unreachable"))
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 503
        assert exc_info.value.detail == (
            "Service Unavailable, the authentication database is temporarily unreachable. Please retry shortly."
        )

    async def test_user_subject_envelope_permanent_db_fault_is_503_not_worded_as_transient(self):
        """A query engine fault that never heals (a missing engine binary) still fails admission with 503,
        but the detail must not call the database "temporarily unreachable" or ask the client to retry: the
        DCR client would loop on a retry that can never succeed. The fault reaches the handler wrapped in
        get_user_object's bare ValueError, so the wording has to be picked off the wrapped cause."""
        from prisma.engine.errors import BinaryNotFoundError

        envelope = self._mint_bridge_envelope(user_id="sso-user-7")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling admission tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager"
            ) as mock_mgr,
            patch(  # test-quality-ok: the envelope opener reads master_key off the proxy module, no injection seam
                "litellm.proxy.proxy_server.master_key", self._MASTER_KEY
            ),
            self._patch_user_reload(
                side_effect=self._wrapped_user_lookup_error(BinaryNotFoundError("query engine binary not found"))
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 503
        assert "temporarily unreachable" not in exc_info.value.detail
        assert "retry shortly" not in exc_info.value.detail.lower()
        assert "BinaryNotFoundError" in exc_info.value.detail
        assert "will not clear by retrying" in exc_info.value.detail

    async def test_user_subject_envelope_scim_deactivated_user_fails_closed_401(self):
        """SCIM-deactivating the envelope's user revokes it immediately: the reloaded user carries
        scim_active False, so admission 401s rather than letting an offboarded user keep tool access
        until the envelope expires."""
        envelope = self._mint_bridge_envelope(user_id="offboarded-user")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_user_reload(
                return_value=MagicMock(user_id="offboarded-user", organization_id=None, metadata={"scim_active": False})
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401

    async def test_revoked_key_envelope_fails_closed_401(self):
        """An envelope whose key has since been deleted must fail closed: ``get_key_object`` raises
        for the missing row, so admission 401s instead of admitting the caller as an unrestricted
        identity. This is the core regression for the dropped-authorization-context finding."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        revoked = self._patch_key_reload(
            side_effect=ProxyException(
                message="Authentication Error, Invalid proxy server token passed.",
                type="token_not_found_in_db",
                param="key",
                code=401,
            )
        )

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            revoked,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_not_called()

    async def test_blocked_key_envelope_fails_closed_401(self):
        """A reloaded key that is blocked must fail closed with a 401, so revoking a key by blocking
        it takes effect immediately for any envelope still holding its hash."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key(blocked=True)),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401

    async def test_expired_key_record_fails_closed_401(self):
        """A reloaded key past its expiry must fail closed with a 401, distinct from an expired
        envelope: even a still-valid envelope cannot outlive the key it was minted under."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        expired_at = datetime.now(timezone.utc) - timedelta(hours=1)

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key(expires=expired_at)),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401

    async def test_blocked_team_envelope_fails_closed_401(self):
        """Blocking the key's TEAM must revoke its envelopes immediately: the reloaded key is active
        but its team is blocked, so admission 401s. Without the live team re-check, a caller could
        keep executing tools after an admin blocked the team, until the envelope expired."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key(), team_blocked=True),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401

    async def test_scim_deactivated_owner_envelope_fails_closed_401(self):
        """SCIM-deactivating the key's OWNER must revoke the user's envelopes immediately: the
        standard pipeline rejects every key of a deactivated user inline in the builder, so the
        admission arm mirrors that gate. Without it, IdP offboarding would leave the offboarded
        user's already-minted envelopes executing tools until they expired."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(
                return_value=self._reloaded_key(),
                owner=MagicMock(metadata={"scim_active": False}),
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401

    async def test_scim_active_owner_envelope_admits(self):
        """A SCIM-ACTIVE owner must still be admitted: the gate rejects only an explicit
        ``scim_active: False``, so SCIM-managed users whose accounts are in good standing keep
        working (and non-SCIM deployments, which never set the flag, are untouched)."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(
                return_value=self._reloaded_key(),
                owner=MagicMock(metadata={"scim_active": True}),
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            (auth_result, _, _, _, _, _) = await MCPRequestHandler.process_mcp_request(scope)

        assert auth_result.user_id == "envelope-user-42"

    async def test_blocked_project_envelope_fails_closed_401(self):
        """Blocking the key's PROJECT must revoke its envelopes immediately: the admitted identity
        runs through the standard pipeline's centralized policy gate, which rejects a blocked
        project exactly as it would for the same key presented directly. This is the regression for
        the project half of the revocation finding; the gate also covers future policy dimensions
        without the admission arm mirroring them one by one."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(
                return_value=self._reloaded_key(project_id="project-restricted"),
                project_object=MagicMock(blocked=True),
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401

    _POLICY_GATE = "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.run_centralized_common_checks"

    async def _enforce_with_gate_error(self, error):
        """Drive _enforce_admitted_live_policy with the centralized gate raising ``error`` and return
        the HTTPException the arm maps it to."""
        with patch(self._POLICY_GATE, new=AsyncMock(side_effect=error)):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler._enforce_admitted_live_policy(
                    admitted=UserAPIKeyAuth(user_id="envelope-user-42"),
                    request=self._mcp_request(),
                    route="/mcp/bridge_delegate_server",
                )
        return exc_info.value

    async def test_over_budget_admission_surfaces_422_not_401(self):
        """A validly-authenticated but over-budget identity surfaces the standard pipeline's 422, not
        a misleading 401. Flattening budget to 401 told the caller their credential was invalid, which
        on a DCR client reads as broken auth and triggers a re-authorize that cannot fix a budget
        problem. Regression for the status-flattening finding on the live-policy gate."""

        mapped = await self._enforce_with_gate_error(litellm.BudgetExceededError(current_cost=10.0, max_budget=1.0))
        assert mapped.status_code == 422

    async def test_db_outage_during_policy_surfaces_503_not_401(self):
        """A transient database outage during the live-policy gate surfaces a retryable 503, not a 401
        that masks the outage as an auth failure and tells a valid caller to re-authenticate."""
        mapped = await self._enforce_with_gate_error(ConnectionError("could not reach database server"))
        assert mapped.status_code == 503

    async def test_db_outage_during_key_reload_surfaces_503_not_500(self):
        """A DB outage while reloading the admitted key surfaces a retryable 503, not the opaque 500 a
        raw get_key_object transport error would otherwise propagate as, and not a 401 that masks the
        outage as an auth failure. Regression for the reload-path exception gap."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(side_effect=ConnectionError("could not reach database server")),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 503

    async def test_key_envelope_retains_verified_key_identity_for_catalog_reauthorization(self):
        from litellm.proxy._types import hash_token

        key_hash = hash_token("sk-owned-envelope-key")
        record = UserAPIKeyAuth(token=key_hash)
        with self._patch_key_reload(return_value=record):
            admitted = await MCPRequestHandler._reload_admitted_key(key_hash)
        assert admitted.api_key == key_hash
        assert admitted.via_virtual_key is True

    async def test_reload_admitted_key_returns_admin_for_master_key_hash(self):
        """An envelope sealed under the master key has no DB row to reload; the reload resolves it
        to the PROXY_ADMIN auth context (api_key is the alias, never the hash) rather than failing.
        A hash that is NOT the master key's still reaches the prisma gate and fails the same as
        before (500 with no database connection)."""
        from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
        from litellm.proxy._types import LitellmUserRoles, hash_token

        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch("litellm.proxy.proxy_server.prisma_client", None),
        ):
            admitted = await MCPRequestHandler._reload_admitted_key(hash_token(self._MASTER_KEY))
            assert admitted.user_role == LitellmUserRoles.PROXY_ADMIN
            assert admitted.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler._reload_admitted_key("not-the-master-hash")
        assert exc_info.value.status_code == 500

    @pytest.mark.parametrize(
        "flag_enabled, scope, expected",
        [(True, "scoped", []), (False, "scoped", ["public"]), (True, "unscoped", ["public"])],
    )
    async def test_master_envelope_respects_allow_all_scope(self, flag_enabled, scope, expected):
        from litellm.proxy._types import hash_token
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPServerAccess
        from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

        manager = MCPServerManager()
        with patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY):
            admitted = await MCPRequestHandler._reload_admitted_key(hash_token(self._MASTER_KEY))
        with (
            patch.object(manager, "get_allow_all_keys_server_ids", return_value=["public"]),
            patch.object(manager, "_get_active_submitted_mcp_server_ids_for_user", new=AsyncMock(return_value=[])),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_user",
                new=AsyncMock(return_value=["granted"] if scope == "scoped" else []),
            ),
        ):
            servers = await manager.get_allowed_mcp_servers(
                admitted,
                access=MCPServerAccess(server_ids=(), scope=scope),
                general_settings={"mcp_allow_all_keys_respects_mcp_scope": flag_enabled},
            )
        assert servers == expected

    async def test_envelope_for_key_barred_from_mcp_routes_is_rejected_403(self):
        """A key whose allowed_routes exclude MCP must not reach tools via an envelope: the arm runs
        RouteChecks.should_call_route before admitting, exactly as the standard pipeline does between
        the builder and common_checks. A route-restricted key can mint an envelope at the token
        endpoint (not itself an MCP route) and would otherwise replay it against MCP, because the
        centralized checks treat MCP as an inference route and never re-check allowed_routes; the
        route gate rejects it with its own 403."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key(allowed_routes=["/chat/completions"])),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 403

    async def test_envelope_rejected_by_proxy_wide_pre_db_gates_403(self):
        """The envelope arm runs the same proxy-wide pre-DB gates user_api_key_auth applies before any
        key lookup (request size, body safety, IP allowlist, general_settings route allowlist). Here
        the proxy route allowlist forbids MCP, so the envelope is turned away with a 403 before the
        identity is even reloaded, closing the gap where an envelope bypassed the IP/route allowlists
        the normal MCP admission path enforces."""
        envelope = self._mint_bridge_envelope(key_hash=self._KEY_HASH)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch("litellm.proxy.proxy_server.general_settings", {"allowed_routes": ["/chat/completions"]}),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 403

    async def test_blocked_state_bare_exception_stays_401(self):
        """A blocked team/project raises a bare Exception (no status) in common_checks, which the
        standard pipeline renders as 401; the arm keeps failing those closed as 401, never a 500."""
        mapped = await self._enforce_with_gate_error(Exception("Team=team-x is blocked."))
        assert mapped.status_code == 401

    async def test_subcheck_httpexception_status_preserved(self):
        """A sub-check that raises its own HTTPException (e.g. a 403 model-access denial) keeps that
        status through the arm rather than being flattened to 401."""
        mapped = await self._enforce_with_gate_error(HTTPException(status_code=403, detail="model not allowed"))
        assert mapped.status_code == 403

    async def test_alias_only_server_injects_under_alias_egress_can_resolve(self):
        """When server_name is None, the inner token must be keyed under the alias (which egress
        resolves), never under server.name (which egress never looks up), so the forwarded token is
        not silently dropped."""
        envelope = self._mint_bridge_envelope()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key()),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server(
                server_name=None, alias="bridge_alias"
            )
            (_auth, _h, _s, mcp_server_auth_headers, _o, _r) = await MCPRequestHandler.process_mcp_request(scope)

        assert mcp_server_auth_headers == {"bridge_alias": {"Authorization": "Bearer inner-upstream-access-token"}}

    async def test_sealed_token_wins_over_caller_forwarded_alias_header(self):
        """When a bridge server has both a server_name and a distinct alias, the sealed inner token
        must occupy the alias slot, the identifier egress resolves first. Otherwise a caller who
        forwards x-mcp-{alias}-authorization keeps that entry at the higher-priority slot and pairs
        the admitted identity with an attacker-chosen upstream credential."""
        envelope = self._mint_bridge_envelope()
        attacker_forwarded = {"bridge_alias": {"Authorization": "Bearer ATTACKER-UPSTREAM-TOKEN"}}

        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key()),
        ):
            _auth, new_headers = await MCPRequestHandler._admit_dcr_bridge_delegate(
                server=self._bridge_delegate_server(server_name="bridge_name", alias="bridge_alias"),
                requested_name="bridge_name",
                authorization_value=f"Bearer {envelope}",
                mcp_server_auth_headers=attacker_forwarded,
                request=self._mcp_request(),
                route="/mcp/bridge_name",
            )

        # The sealed token owns the alias slot, overwriting the caller's value; the attacker token
        # survives nowhere egress would resolve.
        assert new_headers == {"bridge_alias": {"Authorization": "Bearer inner-upstream-access-token"}}

    @pytest.mark.parametrize(
        "server_name,alias",
        [
            (None, "bridge_alias"),
            ("bridge_delegate_server", None),
            ("bridge_name", "bridge_alias"),
        ],
        ids=["alias_only", "server_name_only", "both"],
    )
    async def test_injection_key_agrees_with_egress_lookup(self, server_name, alias):
        """Round-trip the injected headers through the REAL egress resolver for every admissible
        server shape: whatever identifier the admission arm keys the sealed token under,
        ``lookup_mcp_server_auth_in_headers`` called the way egress calls it (alias first, then
        server_name) must recover exactly that token. This pins the agreement between the two key
        hierarchies so neither side can drift and silently drop the forwarded token."""
        from litellm.proxy.mcp_server.utils import lookup_mcp_server_auth_in_headers

        envelope = self._mint_bridge_envelope()
        server = self._bridge_delegate_server(server_name=server_name, alias=alias)

        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key()),
        ):
            _auth, new_headers = await MCPRequestHandler._admit_dcr_bridge_delegate(
                server=server,
                requested_name="bridge_delegate_server",
                authorization_value=f"Bearer {envelope}",
                mcp_server_auth_headers=None,
                request=self._mcp_request(),
                route="/mcp/bridge_delegate_server",
            )

        resolved = lookup_mcp_server_auth_in_headers(
            new_headers,
            alias=server.alias,
            server_name=server.server_name,
        )
        assert resolved == {"Authorization": "Bearer inner-upstream-access-token"}

    async def test_server_with_no_alias_or_server_name_is_not_admitted_via_bridge_arm(self):
        """A bridge server egress cannot route to (no alias and no server_name) must not take the
        envelope arm; it fails closed to normal oauth2 admission rather than admitting and dropping
        the inner token under an unresolvable key."""
        envelope = self._mint_bridge_envelope()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=401, detail="Invalid key"),
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server(server_name=None, alias=None)
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_called_once()

    async def test_expired_envelope_fails_closed_401(self):
        """An expired envelope fails closed and tells the client where to reauthorize."""
        expired = self._mint_bridge_envelope(
            expires_in=60,
            minted_at=datetime.now(timezone.utc) - timedelta(hours=2),
        )
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [
                (b"host", b"testserver"),
                (b"authorization", f"Bearer {expired}".encode("latin-1")),
            ],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_not_called()
        assert exc_info.value.headers == {
            "www-authenticate": (
                'Bearer error="invalid_token", '
                'resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp/bridge_delegate_server"'
            )
        }

    async def test_envelope_minted_for_a_different_server_fails_closed_401(self):
        """An envelope sealed for another server_id must be rejected when presented to this server,
        so a captured or misrouted envelope cannot forward one server's upstream credential to
        another. The signature verifies, but the server binding does not."""
        wrong_server = self._mint_bridge_envelope(server_id="some-other-server-id")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [
                (b"host", b"testserver"),
                (b"authorization", f"Bearer {wrong_server}".encode("latin-1")),
            ],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_not_called()
        assert exc_info.value.headers == {
            "www-authenticate": (
                'Bearer error="invalid_token", '
                'resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp/bridge_delegate_server"'
            )
        }

    async def test_envelope_under_wrong_master_key_fails_closed_401(self):
        """An envelope-shaped bearer whose signature does not verify under the proxy's derived keys
        (e.g. minted against a different master_key, or tampered) must fail closed with a 401."""
        foreign = self._mint_bridge_envelope(master_key="a-different-master-key-entirely")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [
                (b"host", b"testserver"),
                (b"authorization", f"Bearer {foreign}".encode("latin-1")),
            ],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_not_called()
        assert exc_info.value.headers == {
            "www-authenticate": (
                'Bearer error="invalid_token", '
                'resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp/bridge_delegate_server"'
            )
        }

    @pytest.mark.parametrize("requested_name", ["bridge_name", "bridge_alias"])
    async def test_invalid_envelope_challenge_names_the_requested_spelling(self, requested_name):
        """A server reachable under both its server_name and a distinct alias must challenge with
        metadata for the exact spelling the caller used, matching the per-server well-known
        document, so the client rediscovers against the resource it actually asked for."""
        foreign = self._mint_bridge_envelope(master_key="a-different-master-key-entirely")
        scope = {
            "type": "http",
            "method": "POST",
            "path": f"/mcp/{requested_name}",
            "headers": [
                (b"host", b"testserver"),
                (b"authorization", f"Bearer {foreign}".encode("latin-1")),
            ],
        }

        with (
            patch(  # test-quality-ok: prove standard admission is never consulted for an envelope bearer
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch(  # test-quality-ok: isolate the MCP registry, same seam as the sibling challenge tests
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager"
            ) as mock_mgr,
            patch(  # test-quality-ok: envelope keys derive from the proxy master_key module global
                "litellm.proxy.proxy_server.master_key", self._MASTER_KEY
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server(
                server_name="bridge_name", alias="bridge_alias"
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_not_called()
        assert exc_info.value.headers == {
            "www-authenticate": (
                'Bearer error="invalid_token", '
                f'resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp/{requested_name}"'
            )
        }

    async def test_non_envelope_bearer_on_bridge_server_returns_named_challenge(self):
        """A raw provider bearer cannot authorize a bridge route and triggers reauthorization."""
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [
                (b"host", b"testserver"),
                (b"authorization", b"Bearer plain-upstream-bearer-not-an-envelope"),
            ],
        }

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=401, detail="Invalid key"),
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_awaited_once()
        assert exc_info.value.headers == {
            "www-authenticate": (
                'Bearer error="invalid_token", '
                'resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp/bridge_delegate_server"'
            )
        }

    async def test_valid_litellm_authorization_key_uses_standard_admission(self):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", b"Bearer sk-valid-litellm-key")],
        }
        admitted = UserAPIKeyAuth(api_key="hashed-key", user_id="litellm-key-user")

        with (
            patch(  # test-quality-ok: supply standard key admission through the auth boundary
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=admitted,
            ) as mock_auth,
            patch(  # test-quality-ok: isolate the MCP registry used by request admission
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager"
            ) as mock_mgr,
            patch(  # test-quality-ok: configure key classification for the orchestration test
                "litellm.proxy.proxy_server.master_key", self._MASTER_KEY
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            (
                auth_result,
                _mcp_auth,
                _servers,
                mcp_server_auth_headers,
                _oauth,
                _raw,
            ) = await MCPRequestHandler.process_mcp_request(scope)

        assert auth_result is admitted
        assert mcp_server_auth_headers == {}
        assert mock_auth.await_args.kwargs["api_key"] == "Bearer sk-valid-litellm-key"

    async def test_non_401_litellm_key_failure_is_not_converted_to_oauth_challenge(self):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [(b"authorization", b"Bearer sk-blocked-litellm-key")],
        }

        with (
            patch(  # test-quality-ok: force a non-401 auth result through request admission
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=403, detail="Key blocked"),
            ),
            patch(  # test-quality-ok: isolate the MCP registry used by request admission
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager"
            ) as mock_mgr,
            patch(  # test-quality-ok: configure key classification for the orchestration test
                "litellm.proxy.proxy_server.master_key", self._MASTER_KEY
            ),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 403
        assert not exc_info.value.headers

    async def test_explicit_litellm_key_matching_envelope_admits_under_explicit_key(self):
        """The dual-credential arm: an explicit x-litellm-api-key paired with an envelope sealing the
        SAME key hash admits under the explicit key's auth context AND injects the sealed upstream
        token for egress. When the envelope seals a different principal the request is a 403 instead
        (covered by the mismatch tests), and the explicit key never silently drops the envelope the
        way the pre-fix ordering did."""
        envelope = self._mint_bridge_envelope()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [
                (b"x-litellm-api-key", b"sk-explicit-litellm-key"),
                (b"authorization", f"Bearer {envelope}".encode("latin-1")),
            ],
        }

        async def mock_user_api_key_auth(api_key, request):
            return UserAPIKeyAuth(api_key=self._KEY_HASH, user_id="litellm-key-user")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server()
            (
                auth_result,
                _mcp_auth_header,
                _mcp_servers,
                mcp_server_auth_headers,
                _oauth2_headers,
                _raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(scope)

        mock_auth.assert_called_once()
        assert mock_auth.call_args.kwargs["api_key"] == "Bearer sk-explicit-litellm-key"
        assert auth_result.user_id == "litellm-key-user"
        assert mcp_server_auth_headers == {
            "bridge_delegate_server": {"Authorization": "Bearer inner-upstream-access-token"}
        }

    async def test_non_bridge_oauth_delegate_server_does_not_take_envelope_arm(self):
        """An oauth_delegate server that is NOT a DCR bridge (``dcr_bridge`` unset) must not take the
        envelope arm even for an envelope-shaped bearer: is_dcr_bridge is False, so the gate returns
        None and admission falls through to the oauth2 arm (which 401s here)."""
        envelope = self._mint_bridge_envelope()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/plain_delegate_server",
            "headers": [(b"authorization", f"Bearer {envelope}".encode("latin-1"))],
        }

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._bridge_delegate_server(
                server_name="plain_delegate_server", dcr_bridge=False
            )
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        # Not admitted by the envelope arm — the oauth2 arm ran instead.
        mock_auth.assert_called_once()

    async def test_multi_target_including_bridge_server_does_not_take_envelope_arm(self):
        """A multi-target request that includes the bridge server must not take the envelope arm:
        the gate requires exactly one target, so it returns None and admission falls through."""
        from litellm.types.mcp import MCPAuth

        envelope = self._mint_bridge_envelope()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [
                (b"authorization", f"Bearer {envelope}".encode("latin-1")),
                (b"x-mcp-servers", b"bridge_delegate_server,other_server"),
            ],
        }

        def mock_lookup(name, client_ip=None):
            if name == "bridge_delegate_server":
                return self._bridge_delegate_server()
            return TestMCPDelegateAuthToUpstream._make_server(auth_type=MCPAuth.api_key)

        async def mock_user_api_key_auth_fails(api_key, request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                side_effect=mock_user_api_key_auth_fails,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
        ):
            mock_mgr.get_mcp_server_by_name.side_effect = mock_lookup
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)

        assert exc_info.value.status_code == 401
        mock_auth.assert_called_once()

    async def test_admit_helper_returns_new_headers_without_mutating_input(self):
        """Unit: ``_admit_dcr_bridge_delegate`` must return a NEW headers dict that preserves the
        caller's existing per-server entries and adds the injected inner token, never mutating the
        input dict."""
        envelope = self._mint_bridge_envelope()
        existing = {"other_server": {"Authorization": "Bearer someone-elses-token"}}

        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._patch_key_reload(return_value=self._reloaded_key(user_id="unit-user")),
        ):
            auth_result, new_headers = await MCPRequestHandler._admit_dcr_bridge_delegate(
                server=self._bridge_delegate_server(),
                requested_name="bridge_delegate_server",
                authorization_value=f"Bearer {envelope}",
                mcp_server_auth_headers=existing,
                request=self._mcp_request(),
                route="/mcp/bridge_delegate_server",
            )

        assert auth_result.user_id == "unit-user"
        # Input untouched.
        assert existing == {"other_server": {"Authorization": "Bearer someone-elses-token"}}
        # New dict carries both the pre-existing entry and the injected inner token.
        assert new_headers is not existing
        assert new_headers == {
            "other_server": {"Authorization": "Bearer someone-elses-token"},
            "bridge_delegate_server": {"Authorization": "Bearer inner-upstream-access-token"},
        }

    async def test_admit_helper_raises_500_when_master_key_missing(self):
        """Unit: without a configured master_key the gateway cannot derive envelope keys, so
        admission raises a 500 rather than silently admitting."""
        envelope = self._mint_bridge_envelope()
        with patch("litellm.proxy.proxy_server.master_key", None):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler._admit_dcr_bridge_delegate(
                    server=self._bridge_delegate_server(),
                    requested_name="bridge_delegate_server",
                    authorization_value=f"Bearer {envelope}",
                    mcp_server_auth_headers=None,
                    request=self._mcp_request(),
                    route="/mcp/bridge_delegate_server",
                )
        assert exc_info.value.status_code == 500

    async def test_admit_helper_raises_500_when_no_db_connection(self):
        """Unit: with a valid envelope but no database to reload the key from, admission raises a 500
        rather than admitting on unresolved authorization."""
        envelope = self._mint_bridge_envelope()
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch("litellm.proxy.proxy_server.prisma_client", None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler._admit_dcr_bridge_delegate(
                    server=self._bridge_delegate_server(),
                    requested_name="bridge_delegate_server",
                    authorization_value=f"Bearer {envelope}",
                    mcp_server_auth_headers=None,
                    request=self._mcp_request(),
                    route="/mcp/bridge_delegate_server",
                )
        assert exc_info.value.status_code == 500


@pytest.mark.asyncio
class TestMCPDcrBridgeDualCredential:
    """Dual-credential arm: ``x-litellm-api-key`` alongside an ``llm_env_`` bearer on a
    DCR-bridge ``oauth_delegate`` route (issue #38208).

    Real MCP clients send their litellm key on every request, so the envelope minted at
    ``/{server}/token`` arrives paired with the key rather than alone. The explicit credential
    is the admission context and the envelope supplies the upstream token, but only when both
    name the same principal; a mismatch is a 403, an invalid envelope is the scope's
    ``invalid_token`` challenge, and the envelope itself never reaches egress.
    """

    _DELEGATE = TestMCPDcrBridgeDelegateAdmission
    _MASTER_KEY = TestMCPDcrBridgeDelegateAdmission._MASTER_KEY
    _KEY_HASH = TestMCPDcrBridgeDelegateAdmission._KEY_HASH

    @staticmethod
    def _dual_scope(envelope: str, explicit_key: str):
        return {
            "type": "http",
            "method": "POST",
            "path": "/mcp/bridge_delegate_server",
            "headers": [
                (b"authorization", f"Bearer {envelope}".encode("latin-1")),
                (b"x-litellm-api-key", explicit_key.encode("latin-1")),
            ],
        }

    @pytest.mark.parametrize("dual_credential", [False, True])
    async def test_admission_rejects_server_without_routable_name(self, dual_credential):
        envelope = self._DELEGATE._mint_bridge_envelope()
        server = self._DELEGATE._bridge_delegate_server(server_name=None)
        admission = (
            MCPRequestHandler._admit_dcr_bridge_dual_credential(
                server=server,
                requested_name="bridge_delegate_server",
                authorization_value=f"Bearer {envelope}",
                litellm_api_key="sk-explicit-key",
                mcp_server_auth_headers=None,
                request=self._DELEGATE._mcp_request(),
                route="/mcp/bridge_delegate_server",
            )
            if dual_credential
            else MCPRequestHandler._admit_dcr_bridge_delegate(
                server=server,
                requested_name="bridge_delegate_server",
                authorization_value=f"Bearer {envelope}",
                mcp_server_auth_headers=None,
                request=self._DELEGATE._mcp_request(),
                route="/mcp/bridge_delegate_server",
            )
        )
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new=AsyncMock(return_value=self._DELEGATE._reloaded_key()),
            ),
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._DELEGATE._patch_key_reload() as reload_key,
            pytest.raises(HTTPException) as exc_info,
        ):
            await admission

        assert exc_info.value.status_code == 500
        assert exc_info.value.detail == "Server misconfigured: MCP server has no routable name"
        reload_key.assert_not_awaited()

    @pytest.mark.parametrize("mapped_jwt", [False, True])
    async def test_dual_credential_matching_key_admits_under_explicit_key_and_forwards_upstream_token(self, mapped_jwt):
        """The reported bug: before the fix this request validated the key and dropped the
        envelope, so egress forwarded no upstream credential and the upstream 401 yielded
        ``tools: []``. Now the explicit key's auth context wins admission AND the sealed
        upstream token is injected per-server, while the envelope bearer is scrubbed from
        every egress header context."""
        envelope = self._DELEGATE._mint_bridge_envelope(key_hash=self._KEY_HASH)
        explicit_auth = self._DELEGATE._reloaded_key(
            api_key=None if mapped_jwt else self._KEY_HASH,
            token=self._KEY_HASH,
            user_id=None if mapped_jwt else "explicit-key-user",
        )
        presented_token = "aaa.bbb.ccc" if mapped_jwt else "sk-explicit-key"
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=explicit_auth,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._DELEGATE._patch_key_reload() as get_key_object,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._DELEGATE._bridge_delegate_server()
            (
                auth_result,
                _mcp_auth_header,
                _mcp_servers,
                mcp_server_auth_headers,
                oauth2_headers,
                raw_headers,
            ) = await MCPRequestHandler.process_mcp_request(self._dual_scope(envelope, presented_token))

        mock_auth.assert_awaited_once()
        assert mock_auth.await_args.kwargs["api_key"] == f"Bearer {presented_token}"
        assert auth_result is explicit_auth
        get_key_object.assert_not_awaited()
        assert mcp_server_auth_headers == {
            "bridge_delegate_server": {"Authorization": "Bearer inner-upstream-access-token"}
        }
        assert oauth2_headers is None
        assert all("llm_env_" not in str(v) for v in raw_headers.values())

    async def test_dual_credential_principal_mismatch_is_403(self):
        """An envelope minted under one key presented alongside a different key must not admit:
        the request names two different principals, so it fails closed with
        ``oauth_principal_mismatch`` rather than falling back onto either credential."""
        envelope = self._DELEGATE._mint_bridge_envelope(key_hash=self._KEY_HASH)
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=self._DELEGATE._reloaded_key(api_key="a-different-key-hash"),
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._DELEGATE._patch_key_reload(),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._DELEGATE._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._dual_scope(envelope, "sk-other-key"))

        assert exc_info.value.status_code == 403
        assert exc_info.value.detail == {"error": "oauth_principal_mismatch"}

    async def test_dual_credential_user_subject_envelope_matches_on_user_id(self):
        """An interactive (user_id) envelope pairs with an explicit credential whose resolved
        user_id is the same user; a different user is a 403, never a silent admit."""
        for presented_user, expected_status in (("sso-user-7", None), ("sso-user-9", 403)):
            envelope = self._DELEGATE._mint_bridge_envelope(user_id="sso-user-7")
            with (
                patch(
                    "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                    new_callable=AsyncMock,
                    return_value=UserAPIKeyAuth(user_id=presented_user, api_key="any-hash"),
                ),
                patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
                patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            ):
                mock_mgr.get_mcp_server_by_name.return_value = self._DELEGATE._bridge_delegate_server()
                if expected_status is not None:
                    with pytest.raises(HTTPException) as exc_info:
                        await MCPRequestHandler.process_mcp_request(self._dual_scope(envelope, "sk-key"))
                    assert exc_info.value.status_code == expected_status
                    assert exc_info.value.detail == {"error": "oauth_principal_mismatch"}
                else:
                    (
                        auth_result,
                        _h,
                        _s,
                        mcp_server_auth_headers,
                        _o,
                        _r,
                    ) = await MCPRequestHandler.process_mcp_request(self._dual_scope(envelope, "sk-key"))
                    assert auth_result.user_id == "sso-user-7"
                    assert mcp_server_auth_headers == {
                        "bridge_delegate_server": {"Authorization": "Bearer inner-upstream-access-token"}
                    }

    async def test_dual_credential_invalid_envelope_is_401_challenge_not_silent_admit(self):
        """A tampered envelope next to a perfectly valid key must still fail closed with the
        scope's ``invalid_token`` challenge; the explicit key alone never unlocks a bridge
        server's upstream token."""
        envelope = self._DELEGATE._mint_bridge_envelope(key_hash=self._KEY_HASH)
        tampered = envelope[:-4] + "AAAA"
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=self._DELEGATE._reloaded_key(),
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            self._DELEGATE._patch_key_reload(),
        ):
            mock_mgr.get_mcp_server_by_name.return_value = self._DELEGATE._bridge_delegate_server()
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._dual_scope(tampered, "sk-explicit-key"))

        assert exc_info.value.status_code == 401
        assert "invalid_token" in str(exc_info.value.headers)


@pytest.mark.parametrize("public_path", ["/toolset/analysis/mcp", "/analysis/mcp", "/mcp", "/mcp/", "/mcp/proxy"])
@pytest.mark.parametrize("root_path", ["", "/litellm"])
@pytest.mark.parametrize("invalid_token", [False, True])
def test_gateway_challenge_metadata_contains_the_public_resource(
    public_path: str,
    root_path: str,
    invalid_token: bool,
) -> None:
    from mcp.shared.auth_utils import check_resource_allowed
    from starlette.requests import Request
    from starlette.types import Scope

    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import _gateway_dcr_challenge
    from litellm.proxy.mcp_server.discoverable_endpoints import (
        _build_aggregate_protected_resource_response,
        oauth_protected_resource_root,
    )

    scope: Final[Scope] = {
        "type": "http",
        "method": "POST",
        "scheme": "https",
        "path": "/mcp",
        "root_path": root_path,
        "_original_path": f"{root_path}{public_path}",
        "headers": [(b"host", b"gateway.example.com")],
    }
    request: Final = Request(scope)
    challenge: Final = _gateway_dcr_challenge(request, "/mcp", None, invalid_token)
    header: Final = (challenge.headers or {})["WWW-Authenticate"]
    metadata_url: Final = header.split('resource_metadata="', 1)[1].split('"', 1)[0]
    toolset: Final = public_path in ("/toolset/analysis/mcp", "/analysis/mcp")
    assert metadata_url == (
        f"https://gateway.example.com{root_path}/.well-known/oauth-protected-resource" + ("" if toolset else "/mcp")
    )
    metadata: Final = (
        oauth_protected_resource_root(request) if toolset else _build_aggregate_protected_resource_response(request)
    )
    assert check_resource_allowed(
        requested_resource=f"https://gateway.example.com{root_path}{public_path}",
        configured_resource=metadata["resource"],
    )
    assert challenge.status_code == 401
    assert ('error="invalid_token"' in header) is invalid_token


@pytest.mark.asyncio
class TestAggregateGatewayDcrChallenge:
    """The mcp_gateway_dcr front door: a 401 on the aggregate /mcp scope must
    carry the RFC 9728 resource_metadata challenge pointing at the gateway's
    own protected-resource metadata, and must NOT fire for named-server
    targets, explicit litellm keys, or non-401 failures."""

    _AUTH_PATCH_TARGET = "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth"
    _EXPECTED_RESOURCE_METADATA = 'resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp"'

    def _scope(self, path="/mcp", extra_headers=()):
        return {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [(b"host", b"testserver"), *extra_headers],
        }

    def _auth_401(self):
        async def _raise(api_key, request):
            raise ProxyException(
                message="Authentication Error: Invalid API key",
                type="auth_error",
                param="api_key",
                code=401,
            )

        return _raise

    async def test_challenge_on_anonymous_aggregate_mcp(self):
        """Anonymous request to the aggregate /mcp: 401 plus
        the bare bearer challenge (no error attribute, RFC 6750 section 3.1)."""
        with (
            patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._scope())
        assert exc_info.value.status_code == 401
        www_authenticate = (exc_info.value.headers or {})["WWW-Authenticate"]
        assert www_authenticate == f"Bearer {self._EXPECTED_RESOURCE_METADATA}"

    async def test_challenge_invalid_token_on_failed_bearer(self):
        """A bearer that fails LiteLLM admission at aggregate scope (an expired
        gateway session, a revoked key) re-challenges with error=invalid_token
        so a spec client re-authorizes instead of retrying the dead token."""
        with (
            patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(
                    self._scope(extra_headers=((b"authorization", b"Bearer expired-session-token"),))
                )
        assert exc_info.value.status_code == 401
        www_authenticate = (exc_info.value.headers or {})["WWW-Authenticate"]
        assert www_authenticate == f'Bearer error="invalid_token", {self._EXPECTED_RESOURCE_METADATA}'

    async def test_challenge_inserts_server_root_path(self):
        """With SERVER_ROOT_PATH set the resource_metadata URL must carry the same path-inserted
        root segment the aggregate PRM route is registered with (both derive it from
        well_known_root_suffix), so a DCR client behind a sub-path is pointed at a route that
        exists instead of a 404. Regression: the challenge used to hard-code /mcp and omit the
        root path the route inserts."""

        with (
            patch.dict(os.environ, {"SERVER_ROOT_PATH": "/litellm"}),
            patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._scope())
        www_authenticate = (exc_info.value.headers or {})["WWW-Authenticate"]
        assert (
            'resource_metadata="http://testserver/.well-known/oauth-protected-resource/litellm/mcp"' in www_authenticate
        )

    async def test_no_challenge_for_explicit_litellm_key(self):
        """An explicit x-litellm-api-key declares a litellm-key client; a typo
        there must surface the real auth error, never a DCR challenge that
        would send SDKs into a sign-in flow."""
        with (
            patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
        ):
            with pytest.raises(ProxyException):
                await MCPRequestHandler.process_mcp_request(
                    self._scope(extra_headers=((b"x-litellm-api-key", b"sk-typo"),))
                )

    async def test_challenge_for_named_servers_header(self):
        """x-mcp-servers scopes the fan-out but the resource the client configured is still
        the aggregate /mcp URL, so an unauthenticated request gets the aggregate challenge
        and completes the same keyless flow; the header names then narrow (never broaden)
        the admitted subject's servers downstream (LIT-4864)."""
        with (
            patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._scope(extra_headers=((b"x-mcp-servers", b"github"),)))
        assert exc_info.value.status_code == 401
        www_authenticate = (exc_info.value.headers or {})["WWW-Authenticate"]
        assert www_authenticate == f"Bearer {self._EXPECTED_RESOURCE_METADATA}"

    @pytest.mark.parametrize(
        ("header", "expected_scope"),
        [
            ("alpha,beta", 'scope="litellm:mcp_server:alpha litellm:mcp_server:beta"'),
            ("ALPHA", 'scope="litellm:mcp_server:ALPHA"'),
            ("alpha-id", 'scope="litellm:mcp_server:alpha-id"'),
            ("alpha,unknown", None),
            ("access-group", None),
            ("token-exchange", None),
        ],
    )
    async def test_aggregate_header_challenge_scopes_resolved_gateway_servers(
        self, header: str, expected_scope: str | None
    ) -> None:
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        alpha: Final = MCPServer(
            server_id="alpha-id",
            name="alpha",
            server_name="alpha",
            alias="alpha",
            url="https://upstream.example/mcp",
            transport="http",
            auth_type=MCPAuth("oauth2"),
        )
        beta: Final = MCPServer(
            server_id="beta-id",
            name="beta",
            server_name="beta",
            alias="beta",
            url="https://upstream.example/mcp",
            transport="http",
            auth_type=MCPAuth("oauth2"),
        )
        token_exchange: Final = MCPServer(
            server_id="token-exchange-id",
            name="token-exchange",
            server_name="token-exchange",
            alias="token-exchange",
            url="https://upstream.example/mcp",
            transport="http",
            auth_type=MCPAuth("oauth2_token_exchange"),
        )
        with (
            patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as manager,
        ):
            manager.get_mcp_server_by_identifier.side_effect = lambda identifier, client_ip=None: {
                "alpha": alpha,
                "alpha-id": alpha,
                "beta": beta,
                "token-exchange": token_exchange,
            }.get(identifier.lower())
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(
                    self._scope(extra_headers=((b"x-mcp-servers", header.encode()),))
                )

        expected: Final = (
            f"Bearer {self._EXPECTED_RESOURCE_METADATA}"
            if expected_scope is None
            else f"Bearer {self._EXPECTED_RESOURCE_METADATA}, {expected_scope}"
        )
        assert (exc_info.value.headers or {})["WWW-Authenticate"] == expected
        assert exc_info.value.status_code == 401

    @pytest.mark.parametrize(
        "auth_type",
        (None, "none", "api_key", "bearer_token", "basic", "aws_sigv4", "authorization", "token", "oauth2"),
    )
    @pytest.mark.parametrize("bearer_presented", (False, True))
    async def test_per_server_challenge_for_gateway_owned_auth(self, auth_type, bearer_presented):
        """Gateway admission challenges are independent of upstream authentication."""
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        server = MCPServer(
            server_id="gh-id",
            name="github",
            server_name="github",
            url="https://upstream.example/mcp",
            transport="http",
            auth_type=auth_type,
        )
        for path, expected_metadata_path in (
            ("/mcp/github", "/.well-known/oauth-protected-resource/mcp/github"),
            ("/github/mcp", "/.well-known/oauth-protected-resource/github/mcp"),
        ):
            with (
                patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
                patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            ):
                mock_mgr.get_mcp_server_by_name.return_value = server
                with pytest.raises(HTTPException) as exc_info:
                    await MCPRequestHandler.process_mcp_request(
                        self._scope(
                            path=path,
                            extra_headers=((b"authorization", b"Bearer invalid-key"),) if bearer_presented else (),
                        )
                    )
            assert exc_info.value.status_code == 401
            www_authenticate = (exc_info.value.headers or {})["WWW-Authenticate"]
            error = 'error="invalid_token", ' if bearer_presented else ""
            assert www_authenticate == f'Bearer {error}resource_metadata="http://testserver{expected_metadata_path}"'

    async def test_per_server_challenge_keeps_spelling_under_server_root_path(self):
        """On a sub-path deployment the challenge must still advertise the spelling the client
        used. ``_original_path`` is a raw request-line path, so under SERVER_ROOT_PATH it reads
        ``/litellm/{server}/mcp``; matching that against the root-relative ``/{server}/mcp`` shape
        used to fail, silently pointing a legacy-spelling client at the standard-pattern document
        whose ``resource`` is ``{base}/mcp/{server}`` rather than the ``{base}/{server}/mcp`` URL it
        called, which a strict RFC 9728 section 3 client rejects."""

        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        server = MCPServer(
            server_id="gh-id",
            name="github",
            server_name="github",
            url="https://upstream.example/mcp",
            transport="http",
            auth_type=MCPAuth.oauth2,
        )
        for original_path, expected_metadata_path in (
            ("/litellm/mcp/github", "/litellm/.well-known/oauth-protected-resource/litellm/mcp/github"),
            ("/litellm/github/mcp", "/litellm/.well-known/oauth-protected-resource/litellm/github/mcp"),
        ):
            scope = {
                **self._scope(path="/mcp/github"),
                "root_path": "/litellm",
                "_original_path": original_path,
            }
            with (
                patch.dict(os.environ, {"SERVER_ROOT_PATH": "/litellm"}),
                patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
                patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            ):
                mock_mgr.get_mcp_server_by_name.return_value = server
                with pytest.raises(HTTPException) as exc_info:
                    await MCPRequestHandler.process_mcp_request(scope)
            assert exc_info.value.status_code == 401
            www_authenticate = (exc_info.value.headers or {})["WWW-Authenticate"]
            assert www_authenticate == f'Bearer resource_metadata="http://testserver{expected_metadata_path}"'

    async def test_no_per_server_challenge_for_non_gateway_managed_targets(self):
        """The per-server challenge fires only for the server set the gateway's keyless flow
        serves: an OBO server and a multi-server CSV path keep the original admission error
        through the full pipeline, so no client-forwarded mode is redirected into the gateway
        sign-in flow and no cell broadens (LIT-4864)."""
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        obo_server = MCPServer(
            server_id="o-id",
            name="obo",
            server_name="obo",
            url="https://upstream.example/mcp",
            transport="http",
            auth_type=MCPAuth.oauth2_token_exchange,
        )
        for path, resolved in (
            ("/mcp/obo", obo_server),
            ("/mcp/github,linear", None),
        ):
            with (
                patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
                patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
            ):
                mock_mgr.get_mcp_server_by_name.return_value = resolved
                mock_mgr.get_mcp_server_by_identifier.return_value = resolved
                with pytest.raises(ProxyException):
                    await MCPRequestHandler.process_mcp_request(
                        self._scope(path=path, extra_headers=((b"authorization", b"Bearer not-a-key"),))
                    )

    def test_challenge_target_excludes_every_non_gateway_managed_mode(self):
        """Gateway challenges exclude unresolved, delegated, and client-forwarded targets."""
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            _gateway_dcr_challenge_target,
        )
        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        def _server(auth_type, **kw):
            return MCPServer(
                server_id="s-id",
                name="srv",
                server_name="srv",
                url="https://upstream.example/mcp",
                transport="http",
                auth_type=auth_type,
                **kw,
            )

        cases = [
            (_server(MCPAuth.oauth2), "srv"),
            (_server(MCPAuth.oauth2, per_server_oauth_discovery=True), None),
            (_server(MCPAuth.oauth2, oauth2_flow="client_credentials"), "srv"),
            (_server(MCPAuth.oauth2, delegate_auth_to_upstream=True), None),
            (_server(MCPAuth.oauth2_token_exchange), None),
            (_server(MCPAuth.true_passthrough), None),
            (_server(MCPAuth.oauth_delegate), None),
            (_server(MCPAuth.oauth_delegate, dcr_bridge=True), None),
            (_server(MCPAuth.api_key), "srv"),
            (_server(MCPAuth.none, extra_headers=["Authorization"]), None),
            (_server(None, extra_headers=["X-API-Key"]), None),
            (_server(MCPAuth.none, extra_headers=["Authorization"], oauth_passthrough=True), None),
            (_server(MCPAuth.oauth2_id_jag), None),
            (None, None),
        ]
        for resolved, expected in cases:
            with patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr:
                mock_mgr.get_mcp_server_by_identifier.return_value = resolved
                assert _gateway_dcr_challenge_target("/mcp/srv", None, None) == expected, resolved
        assert _gateway_dcr_challenge_target("/mcp/a,b", None, None) is None
        assert _gateway_dcr_challenge_target("/mcp", None, None) is None
        with patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr:
            mock_mgr.get_mcp_server_by_identifier.return_value = _server(MCPAuth.oauth2)
            assert _gateway_dcr_challenge_target("/mcp/srv", ["other"], None) is None

    async def test_no_challenge_for_path_named_server(self):
        """/mcp/{server} targets one server; the aggregate challenge must not
        fire even when that server does not resolve."""
        with (
            patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
        ):
            with pytest.raises(ProxyException):
                await MCPRequestHandler.process_mcp_request(self._scope(path="/mcp/github"))

    async def test_no_challenge_for_client_supplied_mcp_auth(self):
        """Per-server x-mcp-{alias}-authorization headers mean the caller is
        not a cold-start DCR client; keep the original error."""
        with (
            patch(self._AUTH_PATCH_TARGET, side_effect=self._auth_401()),
        ):
            with pytest.raises(ProxyException):
                await MCPRequestHandler.process_mcp_request(
                    self._scope(extra_headers=((b"x-mcp-github-authorization", b"Bearer upstream"),))
                )

    async def test_no_challenge_for_non_401_failure(self):
        """Only genuine 401s convert to a challenge; a 500 stays a 500."""

        async def _raise_500(api_key, request):
            raise ProxyException(message="boom", type="server_error", param=None, code=500)

        with (
            patch(self._AUTH_PATCH_TARGET, side_effect=_raise_500),
        ):
            with pytest.raises(ProxyException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._scope())
        assert str(exc_info.value.code) == "500"


@pytest.mark.asyncio
class TestGatewaySessionAdmission:
    """The session-bearer admission arm (mcp_gateway_dcr). A valid session token admits under
    the LIVE litellm user it references at any MCP scope (aggregate, per-server path, or
    x-mcp-servers scoped; LIT-4864) with downstream grant resolution narrowing to the
    requested servers; an invalid/expired/refresh/foreign token fails closed with the
    requested scope's invalid_token challenge."""

    _MASTER_KEY = "sk-gateway-session-admission-master-key"

    def _session_bearer(self, user_id="sso-user-42", client_id="llm_dcrc_abc"):
        from litellm.proxy.mcp_server.outbound_credentials.session_credentials import (
            session_keys_from_master_key,
        )
        from litellm.proxy.mcp_server.outbound_credentials.session_token import (
            SessionPrincipal,
            mint_session_refresh_token,
            mint_session_token,
        )

        keys = session_keys_from_master_key(self._MASTER_KEY)
        principal = SessionPrincipal(user_id=user_id, client_id=client_id)
        return mint_session_token, mint_session_refresh_token, principal, keys

    def _access_token(self, **kw):
        from datetime import datetime, timezone

        mint, _refresh, principal, keys = self._session_bearer(**kw)
        return mint(principal, keys, datetime(2030, 1, 1, tzinfo=timezone.utc)).token.get_secret_value()

    def _scope(self, bearer, path="/mcp", extra_headers=()):
        return {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [(b"host", b"testserver"), (b"authorization", f"Bearer {bearer}".encode()), *extra_headers],
        }

    @staticmethod
    @contextlib.contextmanager
    def _patch_user_reload(*, user_id, active=True, organization_id=None, tpm_limit=None, rpm_limit=None):
        get_user_object = AsyncMock(
            return_value=MagicMock(
                user_id=user_id,
                organization_id=organization_id,
                metadata={"scim_active": active} if not active else {"scim_active": True},
                user_role=None,
                object_permission=None,
                object_permission_id=None,
                tpm_limit=tpm_limit,
                rpm_limit=rpm_limit,
            )
        )
        prisma = MagicMock()
        prisma.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[])
        prisma.db.litellm_config.find_unique = AsyncMock(return_value=None)
        with (
            patch("litellm.proxy.auth.auth_checks.get_user_object", get_user_object),
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.should_load_db_object", return_value=False),
            patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        ):
            yield get_user_object

    async def test_session_admission_binds_org_id_so_the_org_ceiling_applies(self):
        """The admitted auth carries the user's org_id, so get_allowed_mcp_servers keeps the
        org-level MCP ceiling in force for a gateway session instead of skipping it."""
        token = self._access_token(user_id="org-user")
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ),
            self._patch_user_reload(user_id="org-user", organization_id="org-123"),
        ):
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(self._scope(token))
        assert auth_result.org_id == "org-123"

    async def test_session_admission_copies_user_rate_limits(self):
        """Security regression: the reconstructed auth must carry the live user's RPM/TPM, exactly as
        the standard user-subject path does. The parallel limiter reads these off the auth object and
        treats None as unlimited, so a keyless subject with them unset would invoke tools past their
        configured user rate limits."""
        token = self._access_token(user_id="rl-user")
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ),
            self._patch_user_reload(user_id="rl-user", tpm_limit=1000, rpm_limit=50),
        ):
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(self._scope(token))
        assert auth_result.user_tpm_limit == 1000
        assert auth_result.user_rpm_limit == 50

    async def test_valid_session_admits_under_live_user_at_aggregate_scope(self):
        token = self._access_token(user_id="sso-user-42")
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            self._patch_user_reload(user_id="sso-user-42") as get_user_object,
        ):
            auth_result, _h, _servers, mcp_server_auth_headers, _o, _r = await MCPRequestHandler.process_mcp_request(
                self._scope(token)
            )
        assert get_user_object.await_args.kwargs["user_id"] == "sso-user-42"
        assert auth_result.user_id == "sso-user-42"
        mock_auth.assert_not_called()
        # Identity-only admission injects no per-server upstream credential (unlike the
        # bridge envelope arm); the headers dict is whatever the request carried, here empty.
        assert not mcp_server_auth_headers

    @pytest.mark.parametrize(
        "scenario, expect_challenge",
        [("expired", True), ("tampered", False), ("refresh_at_tool_edge", False), ("foreign_key", False)],
    )
    async def test_bad_session_bearer_fails_closed(self, scenario, expect_challenge):
        # Every non-admissible session-shaped bearer fails closed with 401; a valid-but-unusable one
        # (expired) additionally carries the invalid_token challenge so the DCR client re-authorizes.
        from datetime import datetime, timezone

        if scenario == "expired":
            mint, _refresh, principal, keys = self._session_bearer()
            bearer = mint(principal, keys, datetime(2020, 1, 1, tzinfo=timezone.utc)).token.get_secret_value()
        elif scenario == "tampered":
            token = self._access_token()
            bearer = token[:-3] + ("aaa" if not token.endswith("aaa") else "bbb")
        elif scenario == "refresh_at_tool_edge":
            _mint, refresh, principal, keys = self._session_bearer()
            bearer = refresh(principal, keys, datetime(2030, 1, 1, tzinfo=timezone.utc)).token.get_secret_value()
        else:  # foreign_key: minted under the real master key, presented while the proxy uses another
            bearer = self._access_token()
        master_key = "sk-a-totally-different-master-key" if scenario == "foreign_key" else self._MASTER_KEY
        with patch("litellm.proxy.proxy_server.master_key", master_key):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._scope(bearer))
        assert exc_info.value.status_code == 401
        if expect_challenge:
            assert 'error="invalid_token"' in (exc_info.value.headers or {})["WWW-Authenticate"]

    async def test_deactivated_user_fails_with_invalid_token_challenge(self):
        """A cryptographically valid bearer whose referenced user is SCIM-deactivated must fail with
        the aggregate invalid_token challenge (WWW-Authenticate), matching the expired/tampered arms,
        so the DCR client re-authorizes instead of getting a bare 401 with no challenge."""
        token = self._access_token(user_id="offboarded-user")
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ),
            self._patch_user_reload(user_id="offboarded-user", active=False),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._scope(token))
        assert exc_info.value.status_code == 401
        assert 'error="invalid_token"' in (exc_info.value.headers or {})["WWW-Authenticate"]

    async def test_session_bearer_scrubbed_from_egress_header_contexts(self):
        """Security regression (credential leak): after a keyless session admission, the session
        bearer must be removed from BOTH returned egress header contexts (oauth2_headers and the raw
        headers) so no passthrough/OBO egress can forward it upstream for replay as this user."""
        token = self._access_token(user_id="sso-user-42")
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ),
            self._patch_user_reload(user_id="sso-user-42"),
        ):
            _auth, _h, _servers, _msah, oauth2_headers, raw_headers = await MCPRequestHandler.process_mcp_request(
                self._scope(token)
            )
        # the request carried "Authorization: Bearer <session>"; both egress contexts must be scrubbed
        assert oauth2_headers is None
        assert not any(k.lower() == "authorization" for k in (raw_headers or {}))

    @pytest.mark.parametrize(
        "path, original_path, extra_headers",
        [
            ("/mcp/github", None, ()),
            ("/mcp/github", "/github/mcp", ()),
            ("/mcp", None, ((b"x-mcp-servers", b"github"),)),
        ],
    )
    async def test_arm_admits_session_bearer_on_per_server_scopes(self, path, original_path, extra_headers):
        """A valid session bearer admits the live user on per-server paths (the standard
        spelling and the legacy /{server}/mcp spelling as dynamic_mcp_route rewrites it) and
        x-mcp-servers scoped requests, never touching user_api_key_auth; downstream grant
        resolution then intersects the named servers against the admitted subject's grants,
        so the narrower scope can never broaden access (LIT-4864)."""
        token = self._access_token(user_id="sso-user-42")
        scope = self._scope(token, path=path, extra_headers=extra_headers)
        if original_path is not None:
            scope["_original_path"] = original_path
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            self._patch_user_reload(user_id="sso-user-42"),
        ):
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope)
        assert auth_result.user_id == "sso-user-42"
        assert auth_result.mcp_admitted_user_subject is True
        mock_auth.assert_not_called()

    async def test_expired_session_bearer_on_per_server_path_gets_per_server_challenge(self):
        """An expired session bearer on a per-server path targeting a gateway-managed oauth2
        server re-challenges with the PER-SERVER resource metadata (matching the resource the
        client configured), so a spec client re-authorizes against the right document instead
        of a bare 401 or the aggregate metadata (LIT-4864)."""
        from datetime import datetime, timezone

        from litellm.types.mcp import MCPAuth
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        mint, _refresh, principal, keys = self._session_bearer()
        bearer = mint(principal, keys, datetime(2020, 1, 1, tzinfo=timezone.utc)).token.get_secret_value()
        server = MCPServer(
            server_id="gh-id",
            name="github",
            server_name="github",
            url="https://upstream.example/mcp",
            transport="http",
            auth_type=MCPAuth.oauth2,
        )
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = server
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(self._scope(bearer, path="/mcp/github"))
        assert exc_info.value.status_code == 401
        www_authenticate = (exc_info.value.headers or {})["WWW-Authenticate"]
        assert www_authenticate == (
            'Bearer error="invalid_token", '
            'resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp/github"'
        )

    async def test_session_bearer_scrubbed_from_egress_on_per_server_path(self):
        """After a per-server keyless admission the session bearer must be scrubbed from every
        egress header context exactly as at the aggregate scope, so no per-server passthrough
        egress can forward it upstream for replay (LIT-4864)."""
        token = self._access_token(user_id="sso-user-42")
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ),
            self._patch_user_reload(user_id="sso-user-42"),
        ):
            _auth, _h, _servers, _msah, oauth2_headers, raw_headers = await MCPRequestHandler.process_mcp_request(
                self._scope(token, path="/mcp/github")
            )
        assert oauth2_headers is None
        assert not any(k.lower() == "authorization" for k in (raw_headers or {}))


def _make_team(team_id, mcp_servers, *, org_id=None, tool_perms=None, members=("sso-user",), toolsets=None):
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable, Member

    return LiteLLM_TeamTable(
        team_id=team_id,
        organization_id=org_id,
        members_with_roles=[Member(user_id=u, role="user") for u in members],
        access_group_ids=[],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id=f"op-{team_id}",
            mcp_servers=mcp_servers,
            mcp_tool_permissions=tool_perms,
            mcp_toolsets=toolsets,
        ),
    )


def _make_admitted_subject(user_id, *, org_id=None, own_servers=None, own_tool_perms=None):
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable

    op = None
    if own_servers is not None or own_tool_perms is not None:
        op = LiteLLM_ObjectPermissionTable(
            object_permission_id=f"userop-{user_id}",
            mcp_servers=own_servers or [],
            mcp_tool_permissions=own_tool_perms,
        )
    auth = UserAPIKeyAuth(user_id=user_id, api_key=None, org_id=org_id, object_permission=op)
    auth.mcp_admitted_user_subject = True
    return auth


@pytest.mark.asyncio
class TestUserSubjectTeamUnion:
    """_get_allowed_mcp_servers_for_team unions across ALL a user's teams for a keyless
    user-subject caller (the gateway DCR session bearer and bridge user-envelope), while a
    key-based caller keeps its single-team behavior byte-identically."""

    @contextlib.contextmanager
    def _patch(self, *, teams_by_id, user_teams=None, orgs_by_id=None):
        async def _get_team_object(team_id, **kw):
            return teams_by_id.get(team_id)

        async def _get_user_object(user_id, **kw):
            return MagicMock(user_id=user_id, teams=user_teams or [])

        async def _get_org_object(org_id, **kw):
            return (orgs_by_id or {}).get(org_id)

        async def _spend_from_fallback(counter_key, fallback_spend, max_budget=None, **kw):
            # The budget owners read cross-pod spend Redis-first with the row's spend as fallback;
            # unit tests have no Redis, so the fallback IS the spend.
            return fallback_spend

        with (
            patch("litellm.proxy.auth.auth_checks.get_team_object", _get_team_object),
            patch("litellm.proxy.auth.auth_checks.get_user_object", _get_user_object),
            patch("litellm.proxy.auth.auth_checks.get_org_object", _get_org_object),
            patch("litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups", AsyncMock(return_value=[])),
            patch("litellm.proxy.proxy_server.get_current_spend", _spend_from_fallback),
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
            patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
        ):
            yield

    async def test_keyless_user_unions_servers_across_all_their_teams(self):
        teams = {"team-a": _make_team("team-a", ["srv1", "srv2"]), "team-b": _make_team("team-b", ["srv2", "srv3"])}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a", "team-b"]):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(result) == {"srv1", "srv2", "srv3"}

    async def test_toolsets_of_a_team_that_dropped_the_user_from_its_roster_are_not_granted(self):
        """The user's cached team list still names team-revoked, but its live roster no longer lists
        the user, so its toolset is withheld exactly as its servers are on the aggregate /mcp."""
        from litellm.proxy.mcp_server.ui_session_utils import granted_toolset_ids

        teams = {
            "team-kept": _make_team("team-kept", [], toolsets=["ts-kept"]),
            "team-revoked": _make_team("team-revoked", [], toolsets=["ts-revoked"], members=("someone-else",)),
        }
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-kept", "team-revoked"]):
            granted = await granted_toolset_ids(auth)
        assert granted == {"ts-kept"}

    async def test_a_pinned_toolset_narrows_every_source_to_the_toolset_servers_and_tools(self):
        """On /toolset/{name}/mcp the admitted subject carries mcp_toolset_id; team-a's grant on srv1 and
        srv2 with every tool collapses to the toolset's srv1 and its one tool, and team-b's srv3 drops."""
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

        teams = {"team-a": _make_team("team-a", ["srv1", "srv2"]), "team-b": _make_team("team-b", ["srv3"])}
        auth = _make_admitted_subject("sso-user")
        pinned = auth.model_copy(update={"mcp_toolset_id": "ts-1"})
        resolve = AsyncMock(return_value={"srv1": ["add"]})
        with (
            self._patch(teams_by_id=teams, user_teams=["team-a", "team-b"]),
            patch.object(global_mcp_server_manager, "resolve_toolset_tool_permissions", resolve),
        ):
            servers = await MCPRequestHandler.resolve_admitted_subject_servers(pinned)
            tools = await MCPRequestHandler.resolve_admitted_subject_tools("srv1", pinned)
            unpinned_servers = await MCPRequestHandler.resolve_admitted_subject_servers(auth)
            unpinned_tools = await MCPRequestHandler.resolve_admitted_subject_tools("srv1", auth)
        assert servers == ["srv1"]
        assert tools == ["add"]
        assert set(unpinned_servers) == {"srv1", "srv2", "srv3"}
        assert unpinned_tools is None
        assert {call.kwargs["toolset_ids"][0] for call in resolve.await_args_list} == {"ts-1"}

    async def test_a_fresh_policy_pinned_toolset_bypasses_the_toolset_permission_cache(self):
        """A session admitted under requires_fresh_policy reads the pinned toolset from the writer, so a
        tool revoked from the toolset is gone on the very next request (Devin Review 4150024092)."""
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

        teams = {"team-a": _make_team("team-a", ["srv1", "srv2"])}
        auth = _make_admitted_subject("sso-user")
        auth.requires_fresh_policy = True
        pinned = auth.model_copy(update={"mcp_toolset_id": "ts-1"})
        resolve = AsyncMock(return_value={"srv1": ["add"]})
        with (
            self._patch(teams_by_id=teams, user_teams=["team-a"]),
            patch.object(global_mcp_server_manager, "resolve_toolset_tool_permissions", resolve),
        ):
            servers = await MCPRequestHandler.resolve_admitted_subject_servers(pinned)
            tools = await MCPRequestHandler.resolve_admitted_subject_tools("srv1", pinned)
        assert servers == ["srv1"]
        assert tools == ["add"]
        assert resolve.await_args_list
        assert all(
            call.kwargs == {"toolset_ids": ["ts-1"], "requires_fresh_policy": True} for call in resolve.await_args_list
        )

    async def test_key_based_caller_uses_single_team_only(self):
        """A key-based caller (api_key set) with a team_id sees ONLY that team, even though the
        same user belongs to other teams: key auth must be byte-identical to before."""
        teams = {"team-a": _make_team("team-a", ["srv1"]), "team-b": _make_team("team-b", ["srv2", "srv3"])}
        auth = UserAPIKeyAuth(user_id="sso-user", api_key="sk-hash", team_id="team-a")
        with self._patch(teams_by_id=teams, user_teams=["team-a", "team-b"]):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)
        assert set(result) == {"srv1"}

    async def test_keyless_user_with_explicit_team_id_uses_that_team_only(self):
        """A keyless caller that already pins a team_id (not the user-subject fan-out shape)
        resolves only that team; the union is strictly for the no-team-id user-subject case."""
        teams = {"team-a": _make_team("team-a", ["srv1"]), "team-b": _make_team("team-b", ["srv2"])}
        auth = UserAPIKeyAuth(user_id="sso-user", api_key=None, team_id="team-a")
        with self._patch(teams_by_id=teams, user_teams=["team-a", "team-b"]):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)
        assert set(result) == {"srv1"}

    async def test_keyless_user_with_no_teams_gets_nothing_from_teams(self):
        auth = _make_admitted_subject("lonely-user")
        with self._patch(teams_by_id={}, user_teams=[]):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)
        assert result == []

    async def test_ui_session_team_id_still_resolves_to_nothing(self):
        from litellm.proxy._types import UI_TEAM_ID

        auth = UserAPIKeyAuth(user_id="dash-user", api_key="sk-hash", team_id=UI_TEAM_ID)
        with self._patch(teams_by_id={}, user_teams=["team-a"]):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)
        assert result == []

    async def test_team_ids_helper_gates_on_shape(self):
        from litellm.proxy._types import UI_TEAM_ID

        # key-based with team -> that team
        assert await MCPRequestHandler._team_ids_for_mcp_grant(
            UserAPIKeyAuth(api_key="sk", team_id="t1", user_id="u")
        ) == ["t1"]
        # An admitted subject never fans out HERE: it resolves one source per team first, and each of
        # those pins a team_id, so this helper only ever answers the single-team question. The fan-out
        # itself is admitted_subject_sources' job, asserted below.
        with self._patch(teams_by_id={}, user_teams=["t2", "t3"]):
            assert await MCPRequestHandler._team_ids_for_mcp_grant(_make_admitted_subject("u")) == []
        # keyless, no user_id -> nothing
        assert await MCPRequestHandler._team_ids_for_mcp_grant(UserAPIKeyAuth(api_key=None)) == []
        # keyless with a user_id but NOT admission-marked (JWT auth) -> nothing (unchanged behavior)
        with self._patch(teams_by_id={}, user_teams=["t2", "t3"]):
            assert (
                await MCPRequestHandler._team_ids_for_mcp_grant(UserAPIKeyAuth(api_key=None, user_id="jwt-user")) == []
            )
        # UI sentinel -> nothing
        assert (
            await MCPRequestHandler._team_ids_for_mcp_grant(
                UserAPIKeyAuth(api_key="sk", team_id=UI_TEAM_ID, user_id="u")
            )
            == []
        )

    async def test_org_outage_is_not_treated_as_a_missing_org(self):
        """A CONFIRMED-absent org places no ceiling; a FAILED lookup must not be read as the same
        fact. get_org_object used to relabel every error as "doesn't exist", so a DB outage silently
        dropped a real org's ceiling for as long as it lasted. Absent -> the team's grant stands;
        outage -> the keyless source denies."""
        from litellm.proxy.auth.auth_checks import OrganizationNotFoundError

        teams = {"t1": _make_team("t1", ["srv1"])}
        teams["t1"].organization_id = "org-a"
        auth = _make_admitted_subject("sso-user")

        absent = AsyncMock(side_effect=OrganizationNotFoundError("Organization doesn't exist in db."))
        with self._patch(teams_by_id=teams, user_teams=["t1"]):
            with patch("litellm.proxy.auth.auth_checks.get_org_object", absent):
                reachable = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(reachable) == {"srv1"}, "a deleted org places no ceiling"

        outage = AsyncMock(side_effect=RuntimeError("connection reset by peer"))
        with self._patch(teams_by_id=teams, user_teams=["t1"]):
            with patch("litellm.proxy.auth.auth_checks.get_org_object", outage):
                reachable = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert reachable == [], "an unresolvable ceiling must deny a keyless source, not be skipped"

    async def test_org_ceiling_fault_fails_closed_for_admitted_but_open_for_keys(self):
        """An unresolvable org ceiling is NOT the same fact as "this org places no restriction".

        For a virtual key the ceiling is one of several bounds and a DB blip must not lock working
        keys out, so it stays fail-open. For a keyless admitted subject the per-source org ceiling is
        the ONLY org bound, so dropping it on a fault would widen a cross-org user to servers their
        team's org forbids. That is escalation, not an availability blip, so it fails closed."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        boom = AsyncMock(side_effect=RuntimeError("org lookup exploded"))
        # The subject must actually REACH something, or the assertion passes either way and pins
        # nothing (a fail-open mutant survived an earlier version of this test for exactly that).
        auth = _make_admitted_subject("sso-user")
        auth.org_id = "org-a"
        auth.object_permission = LiteLLM_ObjectPermissionTable(object_permission_id="op-u", mcp_servers=["srv1"])
        with self._patch(teams_by_id={}, user_teams=[]):
            assert set(await MCPRequestHandler.get_allowed_mcp_servers(auth)) == {"srv1"}  # control
            with patch.object(MCPRequestHandler, "_get_org_object_permission", boom):
                admitted = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert admitted == [], "admitted subject must fail CLOSED when its org ceiling cannot resolve"

        key_auth = UserAPIKeyAuth(user_id="u", api_key="sk-hash", team_id="t1", org_id="org-a")
        with self._patch(teams_by_id={"t1": _make_team("t1", ["srv1"])}, user_teams=[]):
            with patch.object(MCPRequestHandler, "_get_org_object_permission", boom):
                keyed = await MCPRequestHandler.get_allowed_mcp_servers(key_auth)
        assert set(keyed) == {"srv1"}, "key auth must keep its long-standing fail-open behavior"

    async def test_only_the_attributing_team_bucket_is_charged(self):
        """A team's mcp_rpm_limit bounds that team's SHARED bucket. Charging every granting team let
        one cross-team user drain several teams' buckets on a single call, blocking their other
        members for access those teams did not provide. Exactly one source is charged, and it is the
        SAME source billing picks — one owner for both, so they cannot disagree."""
        from litellm.proxy.hooks.parallel_request_limiter_v3 import (
            PROXY_MaxParallelRequestsHandler_v3,
            _mcp_scope,
            run_scoped,
        )
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        t1 = _make_team("t1", ["srv1"])
        t1.metadata = {"mcp_rpm_limit": {"srv1": 5}}
        t2 = _make_team("t2", ["srv1"])
        t2.metadata = {"mcp_rpm_limit": {"srv1": 9}}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id={"t1": t1, "t2": t2}, user_teams=["t1", "t2"]):
            auth.mcp_source_team_rpm_limits = await MCPRequestHandler._admitted_subject_team_rpm_limits(auth)
            billed = await MCPRequestHandler.attributing_source_for_server(auth, "srv1")
        assert auth.mcp_source_team_rpm_limits == {"t1": {"srv1": 5}}, "t2's shared bucket is untouched"
        assert billed is not None and billed.team_id == "t1", "throttling and billing pick the same source"

        server = MCPServer(server_id="srv1", name="srv1", server_name="srv1", transport="http")
        limiter = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(DualCache()))
        scoped = await run_scoped(
            limiter, auth, {}, {"kind": "mcp", **_mcp_scope(auth, server)}, {"kind": "build"}, lookups=False
        )
        charged = {
            d["value"]: d["rate_limit"]["requests_per_unit"] for d in scoped.descriptors if d["key"] == "mcp_per_team"
        }
        assert charged == {"t1:srv1": 5}, "only the attributing team's bucket is charged"

    async def test_direct_user_grant_charges_no_team_bucket(self):
        """When the user's OWN grant reaches the server, no team provided the access, so no team
        bucket may be charged — the user's own rpm/tpm is what bounds them. Mirrors billing, which
        bills the user and their own org for exactly this case."""
        t1 = _make_team("t1", ["srv1"])
        t1.metadata = {"mcp_rpm_limit": {"srv1": 5}}
        auth = _make_admitted_subject("sso-user")
        auth.object_permission = LiteLLM_ObjectPermissionTable(object_permission_id="op-u", mcp_servers=["srv1"])
        with self._patch(teams_by_id={"t1": t1}, user_teams=["t1"]):
            limits = await MCPRequestHandler._admitted_subject_team_rpm_limits(auth)
            billed = await MCPRequestHandler.attributing_source_for_server(auth, "srv1")
        assert limits is None, "a direct user grant must not charge any team's shared bucket"
        assert billed is None, "and billing agrees: the user is billed, not a team"

    def _manager_with(self, server_ids, allow_all=()):
        from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
        from litellm.types.mcp import MCPTransport
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        manager = MCPServerManager()
        for sid in server_ids:
            manager.registry[sid] = MCPServer(
                server_id=sid,
                name=sid,
                server_name=sid,
                url="https://example.com/mcp",
                transport=MCPTransport.http,
                allow_all_keys=sid in allow_all,
            )
        manager._get_active_submitted_mcp_server_ids_for_user = AsyncMock(return_value=[])
        return manager

    async def test_team_derived_call_bills_the_granting_team_and_its_org(self):
        """ACCOUNTING half of team budgets. Without attribution the admitted auth kept team_id=None,
        so spend skipped team updates (the team's budget never accumulated, so it could never begin
        to block) and charged the user's PRIMARY org rather than the org owning the granting team."""
        t_grant = _make_team("t-grant", ["srv1"])
        t_grant.organization_id = "org-team"
        auth = _make_admitted_subject("sso-user")
        auth.org_id = "org-user-primary"
        with self._patch(teams_by_id={"t-grant": t_grant}, user_teams=["t-grant"]):
            source = await MCPRequestHandler.attributing_source_for_server(auth, "srv1")
        assert source is not None and source.team_id == "t-grant"
        assert source.org_id == "org-team", "the granting team's org is charged, not the user's primary"
        assert auth.team_id is None and auth.org_id == "org-user-primary", "authz object untouched"

    async def test_billing_auth_carries_team_and_org_onto_the_spend_object(self):
        """Asserted on billing_auth_for_tool_call itself, not on the source it picks: the source
        already carries the team's org by construction, so asserting there leaves the copy step
        unpinned (a mutant dropping org_id survived exactly that). This is the object spend reads."""
        t_grant = _make_team("t-grant", ["srv1"])
        t_grant.organization_id = "org-team"
        auth = _make_admitted_subject("sso-user")
        auth.org_id = "org-user-primary"
        server = MagicMock(server_id="srv1")
        with self._patch(teams_by_id={"t-grant": t_grant}, user_teams=["t-grant"]):
            with patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager.get_mcp_server_from_tool_name",
                MagicMock(return_value=server),
            ):
                billed = await MCPRequestHandler.billing_auth_for_tool_call(
                    auth,
                    tool_name="t-grant/tool_a",
                    allowed_mcp_servers=(),
                )
        assert (billed.team_id, billed.org_id) == ("t-grant", "org-team")
        assert (auth.team_id, auth.org_id) == (None, "org-user-primary"), "authz object must be untouched"

    async def test_own_grant_bills_the_user_not_a_team(self):
        """A server the user's OWN grant reaches is not reached "through a team", so it bills the
        user and their own org — attributing it to an unrelated team the user happens to belong to
        would charge that team for access it never provided."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        t_other = _make_team("t-other", ["srv1"])
        auth = _make_admitted_subject("sso-user")
        auth.object_permission = LiteLLM_ObjectPermissionTable(object_permission_id="op-u", mcp_servers=["srv1"])
        with self._patch(teams_by_id={"t-other": t_other}, user_teams=["t-other"]):
            assert await MCPRequestHandler.attributing_source_for_server(auth, "srv1") is None

    async def test_billing_attribution_is_deterministic_across_several_granting_teams(self):
        """When several teams grant the same server the pick must be stable and reproducible rather
        than dependent on dict/roster ordering, or the same call bills different teams run to run."""
        teams = {"t-b": _make_team("t-b", ["srv1"]), "t-a": _make_team("t-a", ["srv1"])}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["t-b", "t-a"]):
            first = await MCPRequestHandler.attributing_source_for_server(auth, "srv1")
        with self._patch(teams_by_id=teams, user_teams=["t-a", "t-b"]):
            second = await MCPRequestHandler.attributing_source_for_server(auth, "srv1")
        assert first is not None and first.team_id == "t-a"
        assert second is not None and second.team_id == "t-a", "roster order must not change who is billed"

    async def test_billing_auth_leaves_non_admitted_callers_untouched(self):
        """Key and JWT billing must be byte-identical: the attribution wrapper returns the very same
        object for anything that is not a keyless admitted subject."""
        key_auth = UserAPIKeyAuth(user_id="u", api_key="sk-hash", team_id="t1", org_id="org-a")
        assert await MCPRequestHandler.billing_auth_for_tool_call(key_auth, tool_name="srv1-tool") is key_auth

    async def test_admitted_tools_never_run_the_single_credential_prelude(self):
        """ORDERING is the invariant: the admitted branch is the FIRST statement of the tools
        resolver, exactly as in the servers resolver. A fault in a lookup the subject never uses
        (its own mcp_toolsets) must not reach it at all — when this branch sat after the prelude,
        such a fault hit the fail-closed handler and denied tools its teams did grant."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        teams = {"t1": _make_team("t1", ["srv1"], tool_perms={"srv1": ["read"]})}
        auth = _make_admitted_subject("sso-user")
        # The subject must carry a toolset, or the prelude never resolves one and the fault below is
        # unreachable — the branch could sit anywhere and the test would still pass (it did).
        auth.object_permission = LiteLLM_ObjectPermissionTable(object_permission_id="op-u", mcp_toolsets=["ts-1"])
        boom = AsyncMock(side_effect=RuntimeError("toolset resolution exploded"))
        with self._patch(teams_by_id=teams, user_teams=["t1"]):
            with patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager.resolve_toolset_tool_permissions",
                boom,
            ):
                tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        # The fault DOES fire, correctly, inside the subject's own source (which carries its
        # toolsets) — that source contributes nothing. What must not happen is the top-level
        # prelude running it first and denying the team's grant through the fail-closed handler.
        assert tools == ["read"], "a fault in the subject's own toolsets must not deny its team's tools"

    async def test_admitted_own_byom_servers_stay_open(self):
        """BYOM suppression-by-explicit-scope is a rule about a CREDENTIAL carrying its own
        mcp_servers list. An admitted subject's object_permission is the user's own row, whose
        mcp_servers column is [] by DB default — applying the rule would hide almost every admitted
        user's OWN submitted servers. A key with an explicit scope still gets no BYOM widening."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        manager = self._manager_with(["srv-byom"])
        manager._get_active_submitted_mcp_server_ids_for_user = AsyncMock(return_value=["srv-byom"])
        db_default_perm = LiteLLM_ObjectPermissionTable(object_permission_id="op-u", mcp_servers=[])

        admitted = _make_admitted_subject("sso-user")
        admitted.object_permission = db_default_perm
        scoped_key = UserAPIKeyAuth(user_id="u", api_key="sk-hash", object_permission=db_default_perm)

        assert await manager.operator_open_server_ids(admitted) == {"srv-byom"}
        assert await manager.operator_open_server_ids(scoped_key) == set(), "explicit key scope still suppresses BYOM"

    @pytest.mark.parametrize(
        "role", ["PROXY_ADMIN", "PROXY_ADMIN_VIEW_ONLY"], ids=["proxy_admin", "proxy_admin_view_only"]
    )
    async def test_admitted_admin_gets_registry_like_an_admin_key(self, role):
        """Connect-page parity: admin view rides the HUMAN, not the credential. An admitted session
        subject with an admin-view role resolves the same full registry an admin KEY does, so the
        servers the dashboard shows an admin are the servers their OAuth session serves. Regression
        pin for the customer report where an admin's Claude Code session showed zero tools."""
        from litellm.proxy._types import LitellmUserRoles

        manager = self._manager_with(["srv-granted", "srv-secret"])
        admitted = _make_admitted_subject("admin-user")
        admitted.user_role = LitellmUserRoles[role]
        key_admin = UserAPIKeyAuth(user_id="admin-user", api_key="sk-hash", user_role=LitellmUserRoles[role])
        with patch.object(MCPRequestHandler, "get_allowed_mcp_servers", AsyncMock(return_value=["srv-granted"])):
            admitted_view = set(await manager.get_allowed_mcp_servers(admitted))
            key_admin_view = set(await manager.get_allowed_mcp_servers(key_admin))
        assert admitted_view == {"srv-granted", "srv-secret"}, "an admitted admin resolves the registry"
        assert key_admin_view == admitted_view, "session and key admin views must be identical"

    async def test_admitted_admin_explicit_scope_still_wins(self):
        """An admin whose own user row names servers is entitlement-bound whatever their role: the
        row binds through the ceiling for an admitted subject (a user row's mcp_servers is the
        human's grant list, not a credential scope), so the registry seed must not fire. A KEY
        carrying an explicit scope disqualifies directly, empty list included."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LitellmUserRoles

        manager = self._manager_with(["srv-granted", "srv-secret"])
        admitted = _make_admitted_subject("admin-user", own_servers=["srv-granted"])
        admitted.user_role = LitellmUserRoles.PROXY_ADMIN
        with (
            patch.object(
                MCPRequestHandler, "_get_allowed_mcp_servers_for_user", AsyncMock(return_value=["srv-granted"])
            ),
            patch.object(MCPRequestHandler, "get_allowed_mcp_servers", AsyncMock(return_value=["srv-granted"])),
        ):
            assert set(await manager.get_allowed_mcp_servers(admitted)) == {"srv-granted"}

        scoped_key = UserAPIKeyAuth(
            user_id="admin-user",
            api_key="sk-hash",
            user_role=LitellmUserRoles.PROXY_ADMIN,
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-k", mcp_servers=[]),
        )
        with patch.object(MCPRequestHandler, "get_allowed_mcp_servers", AsyncMock(return_value=[])):
            assert await manager.get_allowed_mcp_servers(scoped_key) == []

    async def test_admitted_admin_db_default_empty_scope_still_gets_registry(self):
        """The admitted subject's object_permission is the user's own row, whose mcp_servers column
        is [] by DB default whenever the row exists for any other field: default noise, never an
        explicit scope. The registry seed must fire through it, or every admin with a shared
        permission row keeps resolving zero servers while their dashboard shows all of them."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LitellmUserRoles

        manager = self._manager_with(["srv-granted", "srv-secret"])
        admitted = _make_admitted_subject("admin-user")
        admitted.user_role = LitellmUserRoles.PROXY_ADMIN
        admitted.object_permission = LiteLLM_ObjectPermissionTable(object_permission_id="op-u", mcp_servers=[])
        with patch.object(MCPRequestHandler, "get_allowed_mcp_servers", AsyncMock(return_value=[])):
            assert set(await manager.get_allowed_mcp_servers(admitted)) == {"srv-granted", "srv-secret"}

    async def test_non_admin_admitted_subject_never_gets_registry(self):
        """The negative control for the registry seed: a plain admitted subject with no admin-view
        role resolves only their grant union, however many servers the registry holds."""
        manager = self._manager_with(["srv-granted", "srv-secret"])
        plain = _make_admitted_subject("plain-user")
        with patch.object(MCPRequestHandler, "get_allowed_mcp_servers", AsyncMock(return_value=["srv-granted"])):
            assert set(await manager.get_allowed_mcp_servers(plain)) == {"srv-granted"}

    async def test_admitted_admin_entitlement_ceiling_disables_registry(self):
        """An entitlement ceiling, including an UNRESOLVED one, binds the human whatever their role:
        the registry seed must not fire on a transient fault, and the grant union answers instead."""
        from litellm.proxy._types import LitellmUserRoles

        manager = self._manager_with(["srv-granted", "srv-secret"])
        admitted = _make_admitted_subject("admin-user")
        admitted.user_role = LitellmUserRoles.PROXY_ADMIN
        with (
            patch.object(MCPRequestHandler, "_get_allowed_mcp_servers_for_user", AsyncMock(return_value=None)),
            patch.object(MCPRequestHandler, "get_allowed_mcp_servers", AsyncMock(return_value=["srv-granted"])),
        ):
            assert set(await manager.get_allowed_mcp_servers(admitted)) == {"srv-granted"}

    async def test_admitted_admin_tools_ride_own_source_on_ungranted_server(self):
        """Admin view is an open channel on the tools axis too: the user's OWN source resolves the
        tools for a server no grant names, so an admin session's registry-wide servers are invokable
        rather than listable-but-uninvokable. A non-admin subject on the same server stays denied.
        An admin whose row carries any entitlement never reaches this channel: the ceiling clause
        disqualifies the predicate first, so their own tool permissions keep binding on the grants path."""
        from litellm.proxy._types import LitellmUserRoles

        admin = _make_admitted_subject("admin-user")
        admin.user_role = LitellmUserRoles.PROXY_ADMIN
        plain = _make_admitted_subject("plain-user")
        with self._patch(teams_by_id={}, user_teams=[]):
            with patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager.operator_open_server_ids",
                AsyncMock(return_value=set()),
            ):
                admin_tools = await MCPRequestHandler.get_allowed_tools_for_server("srv-any", admin)
                plain_tools = await MCPRequestHandler.get_allowed_tools_for_server("srv-any", plain)
        assert admin_tools is None, "admin channel resolves allow-all through the user's own source"
        assert plain_tools == [], "a non-admin subject with no granting source stays denied"

    async def test_admitted_opt_out_via_wrapper_keeps_team_servers(self):
        """The wrapper's no_mcp_servers early-return is a KEY rule (a scoped credential's opt-out is
        absolute). The admitted subject's opt-out silences only its own source, which the resolver
        enforces per source — the wrapper must defer to it, or the resolver-level rule is dead code
        on the production path."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, SpecialMCPServerNames

        manager = self._manager_with(["srv-team"])
        opt_out = LiteLLM_ObjectPermissionTable(
            object_permission_id="op-u", mcp_servers=[SpecialMCPServerNames.no_mcp_servers.value]
        )
        admitted = _make_admitted_subject("sso-user")
        admitted.object_permission = opt_out
        with patch.object(MCPRequestHandler, "get_allowed_mcp_servers", AsyncMock(return_value=["srv-team"])):
            admitted_view = set(await manager.get_allowed_mcp_servers(admitted))
            key_view = await manager.get_allowed_mcp_servers(
                UserAPIKeyAuth(user_id="u", api_key="sk-hash", object_permission=opt_out)
            )
        assert "srv-team" in admitted_view, "user opt-out must not zero team grants on the wrapper path"
        assert key_view == [], "a key's opt-out stays absolute"

    async def test_open_channel_confers_reachability_not_a_ceiling_waiver(self):
        """An open channel (allow_all_keys / own BYOM) makes a server REACHABLE. It is not a waiver
        of the ceilings that bound it: the user's own mcp_tool_permissions still apply, exactly as a
        virtual key's key_tools do on the same allow_all server. Returning None outright let a
        session holder invoke tools their own policy excludes."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        auth = _make_admitted_subject("sso-user")
        # The user is restricted to `read` on srv-open, and NO grant source names that server —
        # it is reachable only through the open channel, which is exactly the bypass path.
        auth.object_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="op-u", mcp_servers=[], mcp_tool_permissions={"srv-open": ["read"]}
        )
        open_ids = AsyncMock(return_value={"srv-open"})
        with self._patch(teams_by_id={}, user_teams=[]):
            with patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager.operator_open_server_ids",
                open_ids,
            ):
                tools = await MCPRequestHandler.get_allowed_tools_for_server("srv-open", auth)
        assert tools == ["read"], "the user's own tool policy must still bind on an open-channel server"

    async def test_open_channel_server_gets_default_open_tools_for_admitted(self):
        """A server reachable through an open channel (allow_all_keys / own BYOM) is granted by NO
        source, so the source union alone returns [] — listable but uninvokable. The tools axis asks
        the same open-channel owner the server union uses, so the server is default-open for tools
        exactly as a virtual key experiences it."""
        auth = _make_admitted_subject("sso-user")
        open_ids = AsyncMock(return_value={"srv-open"})
        with self._patch(teams_by_id={}, user_teams=[]):
            with patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager.operator_open_server_ids",
                open_ids,
            ):
                open_tools = await MCPRequestHandler.get_allowed_tools_for_server("srv-open", auth)
                closed_tools = await MCPRequestHandler.get_allowed_tools_for_server("srv-ungranted", auth)
        assert open_tools is None, "open-channel server must be default-open for tools"
        assert closed_tools == [], "a server no source or channel grants stays deny-all"

    async def test_over_budget_team_grants_nothing_and_healthy_team_stands(self):
        """Budget ENFORCEMENT is the sibling of blocked: a team that has already exceeded its
        max_budget is rejected outright for a virtual key pinned to it (common_checks), so it must
        not keep granting servers, tools or throttle scope to a keyless union subject either.
        Enforced through the SAME owner the key path uses (_team_max_budget_check). Distinct from
        budget ATTRIBUTION of new spend, which stays with the user (documented deferral)."""
        t_over = _make_team("t-over", ["srv1"])
        t_over.max_budget = 10.0
        t_over.spend = 11.0
        t_ok = _make_team("t-ok", ["srv2"])
        t_ok.max_budget = 10.0
        t_ok.spend = 1.0
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id={"t-over": t_over, "t-ok": t_ok}, user_teams=["t-over", "t-ok"]):
            servers = set(await MCPRequestHandler.get_allowed_mcp_servers(auth))
            limits = await MCPRequestHandler._admitted_subject_team_rpm_limits(auth)
        assert servers == {"srv2"}, "an over-budget team must stop granting; the healthy team stands"
        assert limits is None, "an over-budget team is not a source, so it stamps no throttle either"

    async def test_team_in_over_budget_org_grants_nothing(self):
        """The org axis of the same rule, judged against the TEAM's own org (not the caller's
        primary): a team owned by an org over its budget grants nothing, exactly as a key in that
        org is rejected by _organization_max_budget_check."""
        t_in_broke_org = _make_team("t-b", ["srv1"])
        t_in_broke_org.organization_id = "org-broke"
        # object_permission_id=None: the org has NO MCP ceiling, so the source is denied by the
        # budget gate alone. A truthy auto-Mock id here made an earlier version of this test pass
        # through the org-CEILING fault path with the budget gate deleted — vacuous.
        org = MagicMock(object_permission_id=None, litellm_budget_table=MagicMock(max_budget=5.0), spend=9.0)
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id={"t-b": t_in_broke_org}, user_teams=["t-b"], orgs_by_id={"org-broke": org}):
            servers = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert servers == [], "a team in an over-budget org must not grant through the union"

    async def test_one_faulting_team_does_not_deny_the_other_sources(self):
        """The unit of fault isolation is the SOURCE. One team's row being momentarily unreadable
        contributes nothing for THAT team (access only narrows) while the user's own grants and every
        other resolvable team stand — it must not collapse the whole union to deny-all on either
        axis."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        t_ok = _make_team("t-ok", ["srv1"], tool_perms={"srv1": ["read"]})
        auth = _make_admitted_subject("sso-user")
        auth.object_permission = LiteLLM_ObjectPermissionTable(object_permission_id="op-u", mcp_servers=["srv-own"])
        teams = {"t-ok": t_ok}  # t-boom absent from the map -> our patched get_team_object RAISES for it

        async def _team_or_boom(team_id, **kw):
            if team_id not in teams:
                raise RuntimeError(f"transient DB blip loading {team_id}")
            return teams[team_id]

        with self._patch(teams_by_id=teams, user_teams=["t-boom", "t-ok"]):
            with patch("litellm.proxy.auth.auth_checks.get_team_object", _team_or_boom):
                servers = set(await MCPRequestHandler.get_allowed_mcp_servers(auth))
                tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert servers == {"srv-own", "srv1"}, "healthy sources must stand when one team faults"
        assert tools == ["read"], "the healthy team's tool grant must survive the other team's fault"

    async def test_key_org_tool_ceiling_fault_keeps_key_restrictions(self):
        """Virtual-key tools axis mirrors its servers axis on an unresolvable org ceiling: the org
        intersect is SKIPPED and the key's own tool restrictions stand. Letting the fault escape
        collapsed the whole resolution to None (allow-all), which is fail-open WIDER than before the
        fault — key restrictions must never be dropped by an org lookup blip."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        key_auth = UserAPIKeyAuth(user_id="u", api_key="sk-hash", org_id="org-a")
        key_auth.object_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="op-k", mcp_servers=["srv1"], mcp_tool_permissions={"srv1": ["read"]}
        )
        boom = AsyncMock(side_effect=RuntimeError("org permission load exploded"))
        with self._patch(teams_by_id={}, user_teams=[]):
            with patch.object(MCPRequestHandler, "_get_org_object_permission", boom):
                tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", key_auth)
        assert tools == ["read"], "key tool restrictions must survive an unresolvable org ceiling"

    async def test_team_rpm_limit_binds_only_within_that_teams_grant_scope(self):
        """A limit rides the same scope as the access it bounds. A roster team is charged ONLY for
        servers its own grant reaches: not for a server the user reaches through a DIFFERENT team
        (else this user's calls drain a bucket shared by that team's keys for access the team never
        provided), not for map entries beyond its grant, and never when the team is blocked."""
        # t-granting grants srv1 and limits it; also names srv9 in its map, which it does NOT grant.
        t_granting = _make_team("t-granting", ["srv1"])
        t_granting.metadata = {"mcp_rpm_limit": {"srv1": 5, "srv9": 7}}
        # t-other grants only srv2 but retains limit metadata for srv1 -> must not be charged for it.
        t_other = _make_team("t-other", ["srv2"])
        t_other.metadata = {"mcp_rpm_limit": {"srv1": 3}}
        # t-blocked grants srv1 and limits it, but is blocked -> grants nothing, charges nothing.
        t_blocked = _make_team("t-blocked", ["srv1"])
        t_blocked.metadata = {"mcp_rpm_limit": {"srv1": 2}}
        t_blocked.blocked = True

        auth = _make_admitted_subject("sso-user")
        teams = {"t-granting": t_granting, "t-other": t_other, "t-blocked": t_blocked}
        with self._patch(teams_by_id=teams, user_teams=["t-granting", "t-other", "t-blocked"]):
            limits = await MCPRequestHandler._admitted_subject_team_rpm_limits(auth)

        assert limits == {"t-granting": {"srv1": 5}}, (
            "only the granting team's bucket, and only for the server it grants"
        )

    async def test_non_roster_team_rpm_limit_does_not_apply(self):
        """The roster gates grants and throttles through one owner, so a team the user was removed
        from neither grants servers nor gets charged for their calls."""
        stale = _make_team("t-stale", ["srv1"], members=("someone-else",))
        stale.metadata = {"mcp_rpm_limit": {"srv1": 1}}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id={"t-stale": stale}, user_teams=["t-stale"]):
            limits = await MCPRequestHandler._admitted_subject_team_rpm_limits(auth)
        assert limits is None

    async def test_org_list_caps_a_source_but_never_becomes_a_grant(self):
        """The admitted model is a union of GRANTS, so an org allowlist may only narrow what a source
        already grants. For a virtual key with no lower-level restriction the org list legitimately
        BECOMES the allowed set, and inheriting that arm would hand every admitted user with an
        org_id their whole org's server list with no direct or team grant behind it."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        auth = _make_admitted_subject("sso-user")
        auth.org_id = "org-a"  # org allows srv1+srv2; the user and their teams grant NOTHING
        org_perm = AsyncMock(
            return_value=LiteLLM_ObjectPermissionTable(object_permission_id="op-org-a", mcp_servers=["srv1", "srv2"])
        )
        with self._patch(teams_by_id={}, user_teams=[]):
            with patch.object(MCPRequestHandler, "_get_org_object_permission", org_perm):
                result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert result == [], "an org ceiling must not grant servers the user was never granted"

    async def test_tool_ceiling_fails_closed_when_a_SOURCE_faults(self):
        """Each source is resolved through an UNMARKED auth, so a fault under a source must still
        deny. Returning None there would win the union as allow-all and drop every team/org tool
        ceiling on a DB blip -- the marker alone only covers faults raised before the fan-out."""
        auth = _make_admitted_subject("sso-user")
        teams = {"t1": _make_team("t1", ["srv1"])}
        # Fault INSIDE the tool resolution only. Faulting something the server path also uses would
        # make the source grant nothing, so the union would return [] without the tool path ever
        # running -- the test would pass while pinning nothing (an earlier version did exactly that).
        boom = AsyncMock(side_effect=RuntimeError("org tool ceiling exploded"))
        with self._patch(teams_by_id=teams, user_teams=["t1"]):
            assert await MCPRequestHandler.get_allowed_mcp_servers(auth) == ["srv1"]  # control: granted
            with patch.object(MCPRequestHandler, "_apply_agent_and_org_tool_ceilings", boom):
                tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == [], "a source-level fault must deny tools, never collapse to allow-all"

    async def test_own_opt_out_silences_only_that_source_not_the_teams(self):
        """no_mcp_servers on the USER's own grants opts that source out. It must not zero the teams:
        the sources are independent, so an opt-out on one silences one. (The same sentinel on a
        virtual KEY still overrides team inheritance -- that is the key ceiling model, unchanged.)"""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, SpecialMCPServerNames

        auth = _make_admitted_subject("sso-user")
        auth.object_permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="op-user", mcp_servers=[SpecialMCPServerNames.no_mcp_servers.value]
        )
        with self._patch(teams_by_id={"t1": _make_team("t1", ["srv1"])}, user_teams=["t1"]):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(result) == {"srv1"}, "the user's own opt-out must not zero their team's grants"

    async def test_sources_fan_out_per_team_and_drop_non_roster_teams(self):
        """The fan-out lives here now. One source per grant source: the user's own grants (no team_id,
        carrying their object_permission) plus each team they are a LIVE roster member of. A team that
        lingers in the user's cached `teams` array but no longer lists them in members_with_roles is
        dropped, which is what revokes access after a team_member_delete the user row hasn't caught up
        on. Each team source carries that team's own org, which is what makes the shared resolver apply
        the team's owning-org ceiling rather than the caller's home org."""
        teams = {
            "t-member": _make_team("t-member", ["srv1"], members=("sso-user",)),
            "t-stale": _make_team("t-stale", ["srv2"], members=("someone-else",)),
        }
        teams["t-member"].organization_id = "org-a"
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["t-member", "t-stale"]):
            sources = await MCPRequestHandler.admitted_subject_sources(auth)

        assert [(s.team_id, s.org_id) for s in sources] == [(None, None), ("t-member", "org-a")]
        # The user's own source carries their grants; a team source must NOT, or the team would be
        # widened by grants the team never made.
        assert sources[0].object_permission is auth.object_permission
        assert sources[1].object_permission is None
        # Every source is an ordinary caller, so it cannot re-enter the admitted fan-out.
        assert all(not s.mcp_admitted_user_subject for s in sources)
        # Nothing that meters or elevates the request may ride along onto a per-source clone.
        assert all(s.api_key is None and s.user_role is None for s in sources)

    async def test_jwt_keyless_user_without_team_claim_does_not_union(self):
        """Regression for the review finding: a JWT-authenticated caller is also keyless with a
        user_id and (with no team claim) no team_id, but it is NOT admission-marked, so it must
        keep its prior behavior of inheriting no team grants rather than silently gaining the
        union across every team the user belongs to."""
        teams = {"team-a": _make_team("team-a", ["srv1"]), "team-b": _make_team("team-b", ["srv2"])}
        jwt_auth = UserAPIKeyAuth(user_id="jwt-user", api_key=None)  # no admission marker
        with self._patch(teams_by_id=teams, user_teams=["team-a", "team-b"]):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(jwt_auth)
        assert result == []

    async def test_forged_metadata_marker_on_a_real_key_grants_no_union(self):
        """Security regression (forged admission marker): the admitted-subject marker is a
        server-only ``UserAPIKeyAuth`` field, NOT a metadata key, precisely because virtual-key
        metadata is caller-controlled at key creation. A user who sets
        ``mcp_admitted_user_subject: true`` in their own key's metadata (api_key present, no
        team_id) must NOT be treated as an admitted subject and must gain no cross-team union."""
        teams = {"team-a": _make_team("team-a", ["srv1"]), "team-b": _make_team("team-b", ["srv2"])}
        forged = UserAPIKeyAuth(
            user_id="attacker",
            api_key="sk-real-key",
            metadata={"mcp_admitted_user_subject": True},  # caller-forged marker in key metadata
        )
        assert is_mcp_admitted_user_subject(forged) is False
        with self._patch(teams_by_id=teams, user_teams=["team-a", "team-b"]):
            assert await MCPRequestHandler._team_ids_for_mcp_grant(forged) == []
            assert await MCPRequestHandler._get_allowed_mcp_servers_for_team(forged) == []

    async def test_admitted_subject_team_tool_restriction_binds(self):
        """Security regression (team tool restrictions bypassed): a keyless admitted subject whose
        granting team restricts ``srv1`` to ``{tool_a}`` must NOT receive allow-all on srv1. The
        single-team-id tool lookup returns None (allow-all) for a keyless multi-team user, dropping
        the exclusion; the union across granting teams restores it."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable, Member

        team = LiteLLM_TeamTable(
            team_id="team-a",
            members_with_roles=[Member(user_id="sso-user", role="user")],
            access_group_ids=[],
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-team-a",
                mcp_servers=["srv1"],
                mcp_tool_permissions={"srv1": ["tool_a"]},
            ),
        )
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id={"team-a": team}, user_teams=["team-a"]):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == ["tool_a"]

    async def test_blocked_team_grants_no_servers_to_admitted_subject(self):
        """Security regression: a blocked team grants nothing. The central policy gate enforces this
        for a key pinned to a single team_id, but a keyless admitted subject unions across ALL its
        teams (no team_id), so a blocked team's MCP grants must be dropped at the per-team resolver."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable, Member

        blocked = LiteLLM_TeamTable(
            team_id="team-blocked",
            blocked=True,
            members_with_roles=[Member(user_id="sso-user", role="user")],
            access_group_ids=[],
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-blk", mcp_servers=["srv-secret"]),
        )
        teams = {"team-ok": _make_team("team-ok", ["srv-ok"]), "team-blocked": blocked}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-ok", "team-blocked"]):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(result) == {"srv-ok"}

    async def test_admitted_subject_not_on_team_roster_gets_no_grant(self):
        """Security regression (membership containment): a keyless subject whose user_id is NOT on a
        team's roster inherits nothing from it, even when the team id lingers in the user's (stale or
        cached) teams array. The team roster is the source of truth, so a removed or foreign
        membership revokes access at the union rather than granting it."""
        teams = {"team-x": _make_team("team-x", ["srv-x"], members=("someone-else",))}
        auth = _make_admitted_subject("sso-user")  # in user.teams for team-x, but NOT on its roster
        with self._patch(teams_by_id=teams, user_teams=["team-x"]):
            result = await MCPRequestHandler._get_allowed_mcp_servers_for_team(auth)
        assert result == []

    async def test_tool_resolution_fails_closed_on_db_error(self):
        """Security regression: ANY error resolving the tool allowlist for a keyless admitted subject
        must DENY the server's tools ([]) rather than collapse to allow-all (None). Patches an await
        OUTSIDE the multi-team fan-out (the team-object lookup) to prove the whole function fails
        closed, not just the one helper — mirroring the fail-closed server path."""
        auth = _make_admitted_subject("sso-user")
        with patch.object(
            MCPRequestHandler,
            "_get_team_object_permission",
            new=AsyncMock(side_effect=RuntimeError("db blip")),
        ):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == []

    async def test_admission_marker_cannot_be_set_from_validated_input(self):
        """Defense-in-depth: the mcp_admitted_user_subject marker is server-only. Supplying it in any
        validated input (constructor kwargs OR model_validate, e.g. a future JWT/key claim splat) is
        stripped by the before-validator, so ONLY the admission path's post-construction assignment
        can set it."""
        via_kwarg = UserAPIKeyAuth(user_id="u", api_key=None, mcp_admitted_user_subject=True)
        via_validate = UserAPIKeyAuth.model_validate({"user_id": "u", "mcp_admitted_user_subject": True})
        assert via_kwarg.mcp_admitted_user_subject is False
        assert via_validate.mcp_admitted_user_subject is False
        assert is_mcp_admitted_user_subject(via_kwarg) is False
        assert is_mcp_admitted_user_subject(via_validate) is False


@pytest.mark.asyncio
class TestAdmittedSubjectPerTeamOrgCap:
    """A keyless admitted subject unions grants across teams that may span organizations. Each team's
    grant (servers AND tools) is capped by that team's OWN org, and the user's direct grants by the
    user's own org — never the caller's primary org applied over the whole cross-org union. Guards the
    Veria 'team grants bypass their owning policies' finding."""

    #: sentinel for org_perms: org has an object_permission_id but its load returns None (a swallowed
    #: DB error / dangling id), which _object_permission_for_org must treat as fail-closed.
    LOAD_FAILS = "__load_fails__"

    @contextlib.contextmanager
    def _patch(self, *, teams_by_id, user_teams, org_perms=None, registry=None):
        """org_perms: {org_id: LiteLLM_ObjectPermissionTable | None | LOAD_FAILS}.
        - table  → org exists, ceiling = that permission.
        - None   → org exists but carries no object_permission (no ceiling).
        - LOAD_FAILS → org exists with an object_permission_id, but the permission load returns None.
        - org_id ABSENT from the map → org row missing: get_org_object RAISES a bare Exception, exactly
          as production does (it does NOT return None or raise HTTPException)."""
        org_perms = org_perms or {}

        async def _get_team_object(team_id, **kw):
            return teams_by_id.get(team_id)

        async def _get_user_object(user_id, **kw):
            return MagicMock(user_id=user_id, teams=user_teams)

        async def _get_org_object(org_id, **kw):
            if org_id not in org_perms:
                from litellm.proxy.auth.auth_checks import OrganizationNotFoundError

                # matches production: a CONFIRMED-absent org raises this specific type, so callers
                # can tell it apart from an outage (a bare Exception now means "lookup failed").
                raise OrganizationNotFoundError(f"Organization doesn't exist. Org={org_id}.")
            op = org_perms[org_id]
            has_permission_id = op is not None  # a table OR LOAD_FAILS carries an id; None does not
            return MagicMock(
                organization_id=org_id,
                object_permission_id=(f"orgop-{org_id}" if has_permission_id else None),
                # Real typed values: the budget owners compare these, and a bare MagicMock attribute
                # would explode the comparison and silently drop the source (bare-Mock rule).
                litellm_budget_table=None,
                spend=0.0,
            )

        async def _get_object_permission(object_permission_id, **kw):
            for oid, op in org_perms.items():
                if op is not None and op != self.LOAD_FAILS and object_permission_id == f"orgop-{oid}":
                    return op
            return None  # LOAD_FAILS (or an unknown id) → None, simulating get_object_permission's swallow

        cms = [
            patch("litellm.proxy.auth.auth_checks.get_team_object", _get_team_object),
            patch("litellm.proxy.auth.auth_checks.get_user_object", _get_user_object),
            patch("litellm.proxy.auth.auth_checks.get_org_object", _get_org_object),
            patch("litellm.proxy.auth.auth_checks.get_object_permission", _get_object_permission),
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups",
                AsyncMock(return_value=[]),
            ),
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
            patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
        ]
        if registry is not None:
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )

            # registry may be a list of bare server_ids (MagicMock servers) OR a dict of
            # {server_id: server_obj} for tests that need real alias/name resolution (config servers).
            reg = registry if isinstance(registry, dict) else {s: MagicMock() for s in registry}
            cms.append(patch.object(global_mcp_server_manager, "get_registry", return_value=reg))
        with contextlib.ExitStack() as es:
            for cm in cms:
                es.enter_context(cm)
            yield

    # ---- server axis ----

    async def test_team_grant_capped_by_its_own_org(self):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        teams = {"team-a": _make_team("team-a", ["srv1", "srv2"], org_id="org-a")}
        org_perms = {"org-a": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-a", mcp_servers=["srv1"])}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms=org_perms):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(result) == {"srv1"}  # srv2 capped out by org-a's ceiling

    async def test_cross_org_teams_each_capped_by_own_org(self):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        teams = {
            "team-a": _make_team("team-a", ["srv1", "srv2"], org_id="org-a"),
            "team-b": _make_team("team-b", ["srv3", "srv4"], org_id="org-b"),
        }
        org_perms = {
            "org-a": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-a", mcp_servers=["srv1"]),
            "org-b": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-b", mcp_servers=["srv3"]),
        }
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a", "team-b"], org_perms=org_perms):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(result) == {"srv1", "srv3"}  # each team clipped by its OWN org, then unioned

    async def test_all_proxy_grant_capped_by_org(self):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable, SpecialMCPServerName

        teams = {"team-a": _make_team("team-a", [SpecialMCPServerName.all_proxy_servers.value], org_id="org-a")}
        org_perms = {"org-a": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-a", mcp_servers=["srv1"])}
        auth = _make_admitted_subject("sso-user")
        with self._patch(
            teams_by_id=teams, user_teams=["team-a"], org_perms=org_perms, registry=["srv1", "srv2", "srv3"]
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        # all_proxy expands to the whole registry, then org-a caps to {srv1} — the cell the old partial
        # patch missed (it returned the full registry before capping).
        assert set(result) == {"srv1"}

    async def test_fresh_org_ceiling_is_read_once_per_snapshot_across_team_checks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy.auth import auth_checks

        teams: Final = {
            "team-a": _make_team("team-a", ["srv1"], org_id="org-a"),
            "team-b": _make_team("team-b", ["srv2"], org_id="org-a"),
        }
        ceiling: Final = LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-a", mcp_servers=["srv1"])
        auth: Final = _make_admitted_subject("sso-user")
        auth.requires_fresh_policy = True
        read_org_permission: Final = AsyncMock(return_value=ceiling)

        with (
            self._patch(teams_by_id=teams, user_teams=list(teams), org_perms={"org-a": ceiling}),
            monkeypatch.context() as permission_patch,
        ):
            permission_patch.setattr(auth_checks, "get_object_permission", read_org_permission)
            with CatalogEntitlements().bind():
                result: Final = await MCPRequestHandler.get_allowed_mcp_servers(auth)

        assert result == ["srv1"]
        read_org_permission.assert_awaited_once()
        assert read_org_permission.await_args.kwargs["check_db_only"] is True

    async def test_org_row_without_object_permission_does_not_cap(self):
        teams = {"team-a": _make_team("team-a", ["srv1", "srv2"], org_id="org-a")}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms={"org-a": None}):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(result) == {"srv1", "srv2"}  # empty ceiling = no restriction

    async def test_direct_grants_unioned_with_team_and_capped_by_user_org(self):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        teams = {"team-a": _make_team("team-a", ["srv1"], org_id="org-a")}
        org_perms = {
            "org-a": None,  # the team's org imposes no ceiling
            "org-u": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-u", mcp_servers=["srvD", "srv1"]),
        }
        auth = _make_admitted_subject("sso-user", org_id="org-u", own_servers=["srvD", "srvX"])
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms=org_perms):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        # direct {srvD,srvX} ∩ user-org {srvD,srv1} = {srvD}; UNIONed with team {srv1} (not intersected).
        # srvX capped out by the user's org; team's srv1 NOT clipped by the user's primary org.
        assert set(result) == {"srvD", "srv1"}

    async def test_single_team_key_uses_primary_org_cap_not_per_team(self):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        # A KEY (not admitted): the per-team org cap must NOT fire; the top-level primary-org cap applies,
        # byte-identical to before. team-a (org-a) grants {srv1,srv2}; the key's primary org is org-k.
        teams = {"team-a": _make_team("team-a", ["srv1", "srv2"], org_id="org-a")}
        org_perms = {
            "org-a": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-a", mcp_servers=["srv2"]),
            "org-k": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-k", mcp_servers=["srv1"]),
        }
        key_auth = UserAPIKeyAuth(user_id="u", api_key="sk-hash", team_id="team-a", org_id="org-k")
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms=org_perms):
            result = await MCPRequestHandler.get_allowed_mcp_servers(key_auth)
        # If the per-team (org-a) cap wrongly fired, team-a would clip to {srv2} then org-k → {} (empty).
        # Correct key behavior: no per-team cap; primary-org (org-k) cap → {srv1}.
        assert set(result) == {"srv1"}

    # ---- tool axis ----

    async def test_org_tool_ceiling_binds_when_team_places_no_tool_restriction(self):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        # team grants srv1 with NO tool restriction; org-a restricts srv1's tools to {tool_a}.
        teams = {"team-a": _make_team("team-a", ["srv1"], org_id="org-a")}
        org_perms = {
            "org-a": LiteLLM_ObjectPermissionTable(
                object_permission_id="orgop-org-a",
                mcp_servers=["srv1"],
                mcp_tool_permissions={"srv1": ["tool_a"]},
            )
        }
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms=org_perms):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        # Without the per-team org tool ceiling this would be None (all tools) — org-a's tool ceiling
        # would be bypassed exactly like the server case.
        assert tools == ["tool_a"]

    async def test_tool_union_across_cross_org_teams(self):
        teams = {
            "team-a": _make_team("team-a", ["srv1"], org_id="org-a", tool_perms={"srv1": ["t1"]}),
            "team-b": _make_team("team-b", ["srv1"], org_id="org-b", tool_perms={"srv1": ["t2"]}),
        }
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a", "team-b"], org_perms={"org-a": None, "org-b": None}):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert set(tools) == {"t1", "t2"}

    async def test_tool_deny_all_when_team_grant_and_org_tool_ceiling_disjoint(self):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        teams = {"team-a": _make_team("team-a", ["srv1"], org_id="org-a", tool_perms={"srv1": ["t1"]})}
        org_perms = {
            "org-a": LiteLLM_ObjectPermissionTable(
                object_permission_id="orgop-org-a",
                mcp_servers=["srv1"],
                mcp_tool_permissions={"srv1": ["t2"]},
            )
        }
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms=org_perms):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        # team {t1} ∩ org {t2} = {} → deny every tool ([]), NOT allow-all (None).
        assert tools == []

    # ---- error contract (adversarial-review findings) ----

    async def test_missing_org_row_is_treated_as_no_ceiling_not_lockout(self):
        """A team's organization_id may point to an org row that no longer exists (deleted / not yet
        synced). get_org_object RAISES a bare Exception for that; it must be treated as 'no ceiling' and
        must NOT lock the admitted subject out of the team's grants (parity with the key path, which
        tolerates a deleted org)."""
        teams = {"team-a": _make_team("team-a", ["srv1", "srv2"], org_id="org-gone")}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms={}):  # org-gone absent → raises
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(result) == {"srv1", "srv2"}

    async def test_org_permission_load_failure_fails_closed(self):
        """The org carries an object_permission_id but the permission load returns None (a swallowed DB
        error / dangling id). The ceiling cannot be verified, so the admitted subject must fail CLOSED
        for that team — NOT skip the ceiling, which would leak org-forbidden servers."""
        teams = {"team-a": _make_team("team-a", ["srv1", "srv2"], org_id="org-a")}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms={"org-a": self.LOAD_FAILS}):
            # Asserted through the PUBLIC resolver: the per-source org ceiling is applied there now,
            # so calling the single-team helper would return [] for an admitted subject either way
            # and pin nothing.
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert result == []  # fail closed, not {srv1, srv2}

    # ---- open bot-thread findings (2026-07-21 re-review) ----

    async def test_org_less_team_grant_capped_by_user_primary_org(self):
        """HIGH (cursor): a team with NO organization_id must still be bounded by the user's PRIMARY
        org — otherwise, since admitted subjects skip the top-level primary-org cap, an org-less team's
        grant would bypass every org ceiling and reach servers the user's home org forbids."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        teams = {"team-noorg": _make_team("team-noorg", ["srv1", "srv2"], org_id=None)}
        org_perms = {"org-U": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-U", mcp_servers=["srv1"])}
        auth = _make_admitted_subject("sso-user", org_id="org-U")
        with self._patch(teams_by_id=teams, user_teams=["team-noorg"], org_perms=org_perms):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        # org-less team falls back to the user's primary org (org-U → {srv1}); srv2 capped out.
        assert set(result) == {"srv1"}

    async def test_tool_empty_contributions_fails_closed(self):
        """MEDIUM (greptile/cursor): when no source in the tool-resolution view grants the server (a
        TOCTOU/cache-lag inconsistency on a server that passed the server gate), the admitted path must
        fail CLOSED (deny all tools = []), NOT allow-all (None)."""
        teams = {"team-a": _make_team("team-a", ["srv1"], org_id="org-a")}
        auth = _make_admitted_subject("sso-user")
        with self._patch(teams_by_id=teams, user_teams=["team-a"], org_perms={"org-a": None}):
            # 'srv-nobody' is granted by neither the team nor the user directly → empty contributions.
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv-nobody", auth)
        assert tools == []

    async def test_tool_no_db_honors_in_memory_direct_restriction(self):
        """MEDIUM (cursor): with no DB, the tool path must still honor the user's OWN in-memory
        object_permission tool restriction (resolvable without a DB) rather than blanket-allow (None)."""
        auth = _make_admitted_subject(
            "sso-user", own_servers=["srv1"], own_tool_perms={"srv1": ["t1"]}
        )  # no org_id, direct grant of srv1 restricted to {t1}
        with patch("litellm.proxy.proxy_server.prisma_client", None):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == ["t1"]  # in-memory restriction honored, not widened to all tools

    # ---- config.yaml-defined servers (incl. OAuth) ----

    async def test_config_defined_oauth_server_by_alias_reached_and_org_capped(self):
        """A config.yaml-defined MCP OAuth server flows through the SAME resolution as a DB server:
        the team grant (and the org ceiling) reference it by ALIAS, expand_permission_list resolves it
        via the config+DB registry union to its server_id, and the per-team org cap applies identically.
        (The config server's OAuth *client* persistence is #33768 — an orthogonal egress concern; this
        pins the grant/reachability side of the 10x flow for config-defined servers.)"""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        cfg_server = MagicMock()
        cfg_server.server_id = "cfg-oauth-1"
        cfg_server.alias = "linear_cfg"
        cfg_server.server_name = "linear_cfg"
        cfg_server.name = "linear_cfg"

        # team grants the config server BY ALIAS alongside a DB-style bare id; org-a's ceiling lists
        # ONLY the config server (also by alias).
        teams = {"team-a": _make_team("team-a", ["linear_cfg", "srv-db"], org_id="org-a")}
        org_perms = {
            "org-a": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-a", mcp_servers=["linear_cfg"])
        }
        auth = _make_admitted_subject("sso-user")
        with self._patch(
            teams_by_id=teams,
            user_teams=["team-a"],
            org_perms=org_perms,
            registry={"cfg-oauth-1": cfg_server},
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        # 'linear_cfg' alias resolves to the config server_id and survives org-a's ceiling; 'srv-db'
        # (not in org-a's allowlist) is capped out — same per-team org cap, config server included.
        assert set(result) == {"cfg-oauth-1"}

    async def test_config_oauth_server_alias_resolution_feeds_the_org_cap(self):
        """A config-defined OAuth server granted BY ALIAS whose OWN org forbids it is capped out — AND the
        cap is proven to run on RESOLVED server_ids, not raw strings. A control config server, granted by
        alias and allowed by the org via its RESOLVED id, must survive: that inclusion is impossible unless
        expand_permission_list resolved the grant alias to the id the ceiling lists, so a broken alias path
        yields {} and FAILS this test — whereas a bare `assert empty` would pass even if resolution never
        ran (the weakness Cursor flagged)."""
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable

        forbidden = MagicMock()  # granted by alias, but its org forbids it → must be capped out
        forbidden.server_id = "cfg-oauth-1"
        forbidden.alias = forbidden.server_name = forbidden.name = "linear_cfg"
        control = MagicMock()  # granted by alias, allowed by the org via its RESOLVED id → must survive
        control.server_id = "control-id"
        control.alias = control.server_name = control.name = "control_alias"

        teams = {"team-b": _make_team("team-b", ["linear_cfg", "control_alias"], org_id="org-b")}
        # org-b's ceiling allows ONLY the control server, referenced by its RESOLVED server_id.
        org_perms = {
            "org-b": LiteLLM_ObjectPermissionTable(object_permission_id="orgop-org-b", mcp_servers=["control-id"])
        }
        auth = _make_admitted_subject("sso-user")
        with self._patch(
            teams_by_id=teams,
            user_teams=["team-b"],
            org_perms=org_perms,
            registry={"cfg-oauth-1": forbidden, "control-id": control},
        ):
            result = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        # control survives ('control_alias' resolved to 'control-id', matching the id-based ceiling); the
        # forbidden config server ('cfg-oauth-1') is capped out. A broken alias path → {} → fails here.
        assert set(result) == {"control-id"}


@pytest.mark.asyncio
class TestSessionBearerEgressScrub:
    """The gateway session bearer / bridge envelope is an admission credential, never an upstream token.
    The leak-defense scrub is anchored to the credential SHAPE, so a session-shaped Authorization is
    stripped from every egress context even when it reaches a non-aggregate scope that never set the
    admission marker (design-review finding: a session bearer misdirected to a per-server true_passthrough
    path would otherwise be forwarded upstream verbatim and replayed against the aggregate endpoint)."""

    async def test_session_bearer_misdirected_to_passthrough_is_scrubbed(self):
        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [(b"authorization", b"Bearer llm_session_synthetic-shaped-token")],
        }
        ttp_server = MagicMock()
        ttp_server.auth_type = MCPAuth.true_passthrough

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_auth,
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = ttp_server
            (_auth, _mah, _srv, _sah, oauth2_headers, raw_headers) = await MCPRequestHandler.process_mcp_request(scope)

        mock_auth.assert_not_called()  # true_passthrough → LiteLLM auth skipped (anonymous arm, no marker)
        assert oauth2_headers is None  # session-shaped bearer scrubbed from oauth2 egress
        assert all(k.lower() != "authorization" for k in raw_headers)  # ...and from raw egress headers

    async def test_legitimate_upstream_token_is_not_scrubbed(self):
        """A genuine upstream/passthrough token is never session- or envelope-shaped, so the shape-anchored
        scrub must leave it intact for forwarding (guards against over-stripping)."""
        from litellm.types.mcp import MCPAuth

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/passthrough_server",
            "headers": [(b"authorization", b"Bearer real-upstream-opaque-token-xyz")],
        }
        ttp_server = MagicMock()
        ttp_server.auth_type = MCPAuth.true_passthrough

        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ),
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager") as mock_mgr,
        ):
            mock_mgr.get_mcp_server_by_name.return_value = ttp_server
            (_auth, _mah, _srv, _sah, oauth2_headers, _raw) = await MCPRequestHandler.process_mcp_request(scope)

        assert oauth2_headers.get("Authorization") == "Bearer real-upstream-opaque-token-xyz"

    async def test_scrub_removes_gateway_credential_from_every_egress_context(self):
        """The scrub is anchored to the credential SHAPE and covers ALL egress contexts, not just
        Authorization: a session bearer placed in x-mcp-auth OR a per-server x-mcp-{alias}-authorization
        header is stripped too (the High-severity gap: those were forwarded upstream before)."""
        sess = "Bearer llm_session_abc"
        oauth2, raw, mcp_auth, per_server = MCPRequestHandler.scrub_gateway_admission_credentials(
            admitted=False,
            oauth2_headers={"Authorization": sess},
            raw_headers={
                "authorization": sess,
                "x-mcp-auth": "llm_session_xyz",
                "x-mcp-github-authorization": "llm_session_ghi",
            },
            mcp_auth_header="llm_session_xyz",
            mcp_server_auth_headers={"github": {"Authorization": "llm_session_ghi"}},
            admitted_credential=None,
        )
        assert oauth2 is None
        assert "authorization" not in {k.lower() for k in raw}
        assert all("llm_session_" not in v for v in raw.values())  # x-mcp-auth + per-server raw values gone
        assert mcp_auth is None  # deprecated x-mcp-auth value scrubbed
        assert per_server == {}  # per-server session bearer removed → now-empty server dict dropped

    async def test_scrub_keeps_real_upstream_tokens(self):
        """A legitimate upstream token is never session-/envelope-shaped, so every context is forwarded
        unchanged — guards against over-stripping a real credential the caller meant for the upstream."""
        oauth2, raw, mcp_auth, per_server = MCPRequestHandler.scrub_gateway_admission_credentials(
            admitted=False,
            oauth2_headers={"Authorization": "Bearer real-upstream-xyz"},
            raw_headers={"authorization": "Bearer real-upstream-xyz", "x-mcp-github-authorization": "Bearer gh_real"},
            mcp_auth_header="some-api-key-123",
            mcp_server_auth_headers={"github": {"Authorization": "Bearer gh_real"}},
            admitted_credential=None,
        )
        assert oauth2 == {"Authorization": "Bearer real-upstream-xyz"}
        assert raw["authorization"] == "Bearer real-upstream-xyz"
        assert mcp_auth == "some-api-key-123"
        assert per_server == {"github": {"Authorization": "Bearer gh_real"}}

    async def test_scrub_admitted_drops_authorization_but_keeps_injected_upstream_token(self):
        """An admitted subject's top-level Authorization is dropped unconditionally, while the real
        upstream token the bridge arm INJECTS into a per-server header (not gateway-shaped) survives."""
        oauth2, raw, mcp_auth, per_server = MCPRequestHandler.scrub_gateway_admission_credentials(
            admitted=True,
            oauth2_headers={"Authorization": "Bearer llm_session_abc"},
            raw_headers={"authorization": "Bearer llm_session_abc"},
            mcp_auth_header=None,
            mcp_server_auth_headers={"github": {"Authorization": "Bearer gh_injected_upstream"}},
            admitted_credential=None,
        )
        assert oauth2 is None
        assert "authorization" not in {k.lower() for k in raw}
        assert per_server == {"github": {"Authorization": "Bearer gh_injected_upstream"}}

    @pytest.mark.parametrize(
        "caller_value",
        [
            "sk-caller-admission-key-123",
            "Bearer sk-caller-admission-key-123",
            "BEARER sk-caller-admission-key-123",
            "Bearer  sk-caller-admission-key-123",
            "Basic sk-caller-admission-key-123",
        ],
    )
    async def test_scrub_drops_caller_key_only_from_implicit_authorization(self, caller_value: str) -> None:
        caller_key: Final = "sk-caller-admission-key-123"
        raw_headers: Final = {
            "x-litellm-api-key": f"Bearer {caller_key}",
            "authorization": caller_value,
            "x-tenant": caller_value,
        }

        oauth2, raw, mcp_auth, per_server = MCPRequestHandler.scrub_gateway_admission_credentials(
            admitted=False,
            oauth2_headers={"Authorization": caller_value},
            raw_headers=raw_headers,
            mcp_auth_header=caller_value,
            mcp_server_auth_headers={"echo_srv": {"Authorization": caller_value}},
            admitted_credential=caller_key,
        )

        assert oauth2 is None
        assert raw == raw_headers
        assert mcp_auth == caller_value
        assert per_server == {"echo_srv": {"Authorization": caller_value}}

    async def test_scrub_keeps_distinct_upstream_authorization(self) -> None:
        upstream_token: Final = "Bearer real-upstream-token"
        oauth2, _raw, _mcp_auth, _per_server = MCPRequestHandler.scrub_gateway_admission_credentials(
            admitted=False,
            oauth2_headers={"Authorization": upstream_token},
            raw_headers={},
            mcp_auth_header=None,
            mcp_server_auth_headers=None,
            admitted_credential="sk-caller-admission-key-123",
        )

        assert oauth2 == {"Authorization": upstream_token}

    @pytest.mark.parametrize(
        ("headers", "custom_key_header_name", "expected"),
        [
            (
                {
                    "x-litellm-api-key": "Bearer sk-caller",
                    "authorization": "Bearer upstream",
                    SpecialHeaders.azure_authorization.value: "provider",
                },
                None,
                "sk-caller",
            ),
            (
                {"authorization": "Bearer sk-caller", SpecialHeaders.azure_authorization.value: "provider"},
                None,
                "sk-caller",
            ),
            (
                {"x-custom-api-key": "Bearer sk-caller", "x-litellm-api-key": "Bearer standard"},
                "x-custom-api-key",
                "sk-caller",
            ),
            ({"x-litellm-api-key": "", "authorization": "sk-caller"}, None, "sk-caller"),
            ({"authorization": "", "api-key": "sk-caller"}, None, "sk-caller"),
            (
                {
                    SpecialHeaders.azure_authorization.value: "azure-key",
                    SpecialHeaders.anthropic_authorization.value: "anthropic-key",
                    SpecialHeaders.google_ai_studio_authorization.value: "google-key",
                    SpecialHeaders.azure_apim_authorization.value: "apim-key",
                },
                None,
                "azure-key",
            ),
            ({SpecialHeaders.anthropic_authorization.value: "anthropic-key"}, None, "anthropic-key"),
            ({SpecialHeaders.google_ai_studio_authorization.value: "google-key"}, None, "google-key"),
            ({SpecialHeaders.azure_apim_authorization.value: "apim-key"}, None, "apim-key"),
        ],
    )
    async def test_caller_admission_credential_matches_admission_header_precedence(
        self, headers: dict[str, str], custom_key_header_name: str | None, expected: str
    ) -> None:
        admitted_credential: Final = MCPRequestHandler.caller_admission_credential(
            Headers(headers),
            UserAPIKeyAuth(api_key="stored-key-hash"),
            custom_key_header_name=custom_key_header_name,
        )

        assert admitted_credential == expected

    async def test_caller_admission_credential_returns_none_without_admitted_api_key(self) -> None:
        caller_value: Final = "Bearer sk-caller-admission-key-123"
        headers: Final = Headers(
            {
                "x-litellm-api-key": caller_value,
                "authorization": caller_value,
                "x-mcp-auth": caller_value,
                "x-mcp-echo_srv-authorization": caller_value,
            }
        )
        admitted_credential: Final = MCPRequestHandler.caller_admission_credential(
            headers,
            UserAPIKeyAuth(api_key=None),
            custom_key_header_name=None,
        )
        result: Final = MCPRequestHandler.scrub_gateway_admission_credentials(
            admitted=False,
            oauth2_headers={"Authorization": caller_value},
            raw_headers=dict(headers),
            mcp_auth_header=caller_value,
            mcp_server_auth_headers={"echo_srv": {"Authorization": caller_value}},
            admitted_credential=admitted_credential,
        )

        assert result == (
            {"Authorization": caller_value},
            {
                "x-litellm-api-key": caller_value,
                "authorization": caller_value,
                "x-mcp-auth": caller_value,
                "x-mcp-echo_srv-authorization": caller_value,
            },
            caller_value,
            {"echo_srv": {"Authorization": caller_value}},
        )


# ---------------------------------------------------------------------------
# Internal-user (human) MCP entitlement tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestUserMCPEntitlement:
    """The entitlement attached to the HUMAN, read at both list time and tool-call time.

    A key's object_permission scopes the credential and a team's scopes the group; the user's own
    scopes the person, so it must cap every key they hold and every tool those keys may invoke.
    """

    def _auth(self, user_id: str = "human-1", **kwargs) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key="sk-test", user_id=user_id, **kwargs)

    def _perm(self, *, servers=None, access_groups=None, tool_permissions=None) -> LiteLLM_ObjectPermissionTable:
        return LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-human-1",
            mcp_servers=servers if servers is not None else [],
            mcp_access_groups=access_groups if access_groups is not None else [],
            mcp_tool_permissions=tool_permissions,
        )

    @contextlib.contextmanager
    def _entitled(self, perm):
        """Patch the human's entitlement lookup. ``perm`` may be a permission row, None, or an
        exception instance to raise (an entitlement that cannot be resolved)."""
        side_effect = perm if isinstance(perm, Exception) else None
        with patch.object(
            MCPRequestHandler,
            "_get_user_object_permission",
            new_callable=AsyncMock,
            return_value=None if side_effect else perm,
            side_effect=side_effect,
        ) as patched:
            yield patched

    @contextlib.contextmanager
    def _key_and_team_servers(self, key_servers, team_servers):
        with (
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_key",
                new_callable=AsyncMock,
                return_value=key_servers,
            ),
            patch.object(
                MCPRequestHandler,
                "_get_allowed_mcp_servers_for_team",
                new_callable=AsyncMock,
                return_value=team_servers,
            ),
            patch.object(
                MCPRequestHandler,
                "get_mcp_servers_from_access_groups",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch.object(
                MCPRequestHandler,
                "_get_key_access_group_mcp_server_extras",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            yield

    async def test_entitlement_caps_the_servers_the_key_reaches(self):
        """The key grants two servers; the human is entitled to one, so only that one resolves."""
        with self._key_and_team_servers(["srv-a", "srv-b"], []):
            with self._entitled(self._perm(servers=["srv-a"])):
                result = await MCPRequestHandler.get_allowed_mcp_servers(self._auth())
        assert result == ["srv-a"]

    async def test_entitlement_never_widens_the_key(self):
        """A human entitled to a server their key does not grant still cannot reach it: the level is a
        ceiling, so it intersects rather than unions."""
        with self._key_and_team_servers(["srv-a"], []):
            with self._entitled(self._perm(servers=["srv-a", "srv-elsewhere"])):
                result = await MCPRequestHandler.get_allowed_mcp_servers(self._auth())
        assert result == ["srv-a"]

    async def test_no_entitlement_places_no_ceiling(self):
        """A human with no entitlement row leaves the key/team result untouched."""
        with self._key_and_team_servers(["srv-a", "srv-b"], []):
            with self._entitled(None):
                result = await MCPRequestHandler.get_allowed_mcp_servers(self._auth())
        assert sorted(result) == ["srv-a", "srv-b"]

    async def test_unresolvable_entitlement_denies_every_server(self):
        """A KNOWN entitlement whose contents cannot be read must deny, not fall back to the key's
        wider scope."""
        with self._key_and_team_servers(["srv-a", "srv-b"], []):
            with self._entitled(ValueError("permission row unreadable")):
                result = await MCPRequestHandler.get_allowed_mcp_servers(self._auth())
        assert result == []

    async def test_entitlement_caps_the_tools_the_key_reaches(self):
        """Tool-level: the key allows three tools on the server, the human is entitled to one."""
        key_perm = self._perm(tool_permissions={"srv-a": ["read", "write", "delete"]})
        with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=key_perm):
            with patch.object(
                MCPRequestHandler, "_get_team_object_permission", new_callable=AsyncMock, return_value=None
            ):
                with self._entitled(self._perm(tool_permissions={"srv-a": ["read"]})):
                    result = await MCPRequestHandler.get_allowed_tools_for_server("srv-a", self._auth())
        assert result == ["read"]

    async def test_entitlement_alone_restricts_tools_on_an_otherwise_unrestricted_key(self):
        """An unrestricted key (no tool permissions of its own) is still bound by the human's tools."""
        with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=None):
            with patch.object(
                MCPRequestHandler, "_get_team_object_permission", new_callable=AsyncMock, return_value=None
            ):
                with self._entitled(self._perm(tool_permissions={"srv-a": ["read"]})):
                    result = await MCPRequestHandler.get_allowed_tools_for_server("srv-a", self._auth())
        assert result == ["read"]

    async def test_entitlement_on_another_server_does_not_restrict_this_one(self):
        """Tool grants are per server: naming tools on srv-b places no bound on srv-a."""
        with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=None):
            with patch.object(
                MCPRequestHandler, "_get_team_object_permission", new_callable=AsyncMock, return_value=None
            ):
                with self._entitled(self._perm(tool_permissions={"srv-b": ["read"]})):
                    result = await MCPRequestHandler.get_allowed_tools_for_server("srv-a", self._auth())
        assert result is None

    async def test_unresolvable_entitlement_denies_every_tool(self):
        """Fail closed on the tool axis too. The caller's own except-handler treats a raise as
        allow-all for key auth, so the ceiling must return the empty allowlist itself."""
        with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=None):
            with patch.object(
                MCPRequestHandler, "_get_team_object_permission", new_callable=AsyncMock, return_value=None
            ):
                with self._entitled(ValueError("permission row unreadable")):
                    result = await MCPRequestHandler.get_allowed_tools_for_server("srv-a", self._auth())
        assert result == []

    async def test_tool_call_is_rejected_at_call_time(self):
        """The end-to-end contract: a tool the human is not entitled to is refused when INVOKED, not
        merely hidden from the advertised list."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )
        from litellm.types.mcp import MCPTransport
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        server = MCPServer(
            server_id="srv-a",
            name="srv-a",
            server_name="srv-a",
            url="https://srv-a.example.com",
            transport=MCPTransport.http,
        )
        with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=None):
            with patch.object(
                MCPRequestHandler, "_get_team_object_permission", new_callable=AsyncMock, return_value=None
            ):
                with self._entitled(self._perm(tool_permissions={"srv-a": ["read"]})):
                    await global_mcp_server_manager.check_tool_permission_for_key_team(
                        tool_name="read", server=server, user_api_key_auth=self._auth()
                    )
                    with pytest.raises(HTTPException) as exc:
                        await global_mcp_server_manager.check_tool_permission_for_key_team(
                            tool_name="delete", server=server, user_api_key_auth=self._auth()
                        )
        assert exc.value.status_code == 403

    async def test_keyless_admitted_source_is_not_capped_by_the_user_level(self):
        """A gateway-admitted human resolves as a UNION over their own grants plus their teams', and
        their own grants ARE the user source there. Re-applying them as a ceiling per source would
        make one team's narrower scope silently bound another's, so the level is skipped."""
        with self._key_and_team_servers(["srv-a", "srv-b"], []):
            with self._entitled(self._perm(servers=["srv-a"])) as lookup:
                result = await MCPRequestHandler.get_allowed_mcp_servers(self._auth(), keyless_source=True)
        assert sorted(result) == ["srv-a", "srv-b"]
        lookup.assert_not_awaited()

    async def test_keyless_admitted_source_tools_are_not_capped_by_the_user_level(self):
        with patch.object(MCPRequestHandler, "_get_key_object_permission", return_value=None):
            with patch.object(
                MCPRequestHandler, "_get_team_object_permission", new_callable=AsyncMock, return_value=None
            ):
                with self._entitled(self._perm(tool_permissions={"srv-a": ["read"]})) as lookup:
                    result = await MCPRequestHandler.get_allowed_tools_for_server(
                        "srv-a", self._auth(), keyless_source=True
                    )
        assert result is None
        lookup.assert_not_awaited()

    async def test_servers_named_only_under_tool_permissions_are_entitled(self):
        """Granting one tool on a server entitles the human to that server, so an admin never has to
        name it twice."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )
        from litellm.types.mcp import MCPTransport
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        global_mcp_server_manager.registry["srv-a"] = MCPServer(
            server_id="srv-a",
            name="srv-a",
            server_name="srv-a",
            url="https://srv-a.example.com",
            transport=MCPTransport.http,
        )
        try:
            with self._entitled(self._perm(tool_permissions={"srv-a": ["read"]})):
                with patch.object(
                    MCPRequestHandler,
                    "get_mcp_servers_from_access_groups",
                    new_callable=AsyncMock,
                    return_value=[],
                ):
                    result = await MCPRequestHandler._get_allowed_mcp_servers_for_user(self._auth())
        finally:
            global_mcp_server_manager.registry.pop("srv-a", None)
        assert list(result) == ["srv-a"]

    async def test_places_ceiling_is_true_when_unresolvable(self):
        """``_user_places_mcp_ceiling`` gates the admin shortcut that hands over the whole registry, so
        an entitlement it cannot resolve must still count as a ceiling."""
        with self._entitled(ValueError("boom")):
            assert await MCPRequestHandler._user_places_mcp_ceiling(self._auth()) is True
        with self._entitled(None):
            assert await MCPRequestHandler._user_places_mcp_ceiling(self._auth()) is False


@pytest.mark.asyncio
class TestGetUserObjectPermission:
    """Resolution of the ``user_id -> object_permission_id -> grants`` chain."""

    def _prisma_with_user(self, stores: RustAuthStores, user_row, user_id: str):
        prisma_client = MagicMock()
        from litellm.proxy._types import LiteLLM_UserTable

        if user_row is not None:
            stores.user.rows[user_id] = LiteLLM_UserTable(
                user_id=user_id, object_permission_id=user_row.object_permission_id
            ).model_dump()
        return prisma_client

    async def test_resolves_through_the_shared_permission_cache(self, rust_auth_stores: RustAuthStores):

        user_row = MagicMock()
        user_row.object_permission_id = "perm-1"
        prisma_client = self._prisma_with_user(rust_auth_stores, user_row, "human-shared")
        auth = UserAPIKeyAuth(api_key="sk-test", user_id="human-shared")
        expected = MagicMock()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()),
            patch(
                "litellm.proxy.proxy_server.proxy_logging_obj",
                MagicMock(service_logging_obj=MagicMock(async_service_success_hook=AsyncMock())),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_object_permission",
                new_callable=AsyncMock,
                return_value=expected,
            ) as mock_get_perm,
        ):
            assert await MCPRequestHandler._get_user_object_permission(auth) is expected
            assert mock_get_perm.await_args.kwargs["object_permission_id"] == "perm-1"

            # The user_id -> object_permission_id link is cached, so the user row is read once.
            reads = len(rust_auth_stores.user.sign_ins)
            await MCPRequestHandler._get_user_object_permission(auth)
            assert len(rust_auth_stores.user.sign_ins) == reads

    async def test_caches_a_sentinel_for_a_human_with_no_entitlement(self, rust_auth_stores: RustAuthStores):
        """A human without an entitlement is the common case and must cost no DB read per request."""

        user_row = MagicMock()
        user_row.object_permission_id = None
        prisma_client = self._prisma_with_user(rust_auth_stores, user_row, "human-no-perm")
        auth = UserAPIKeyAuth(api_key="sk-test", user_id="human-no-perm")

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()),
            patch(
                "litellm.proxy.proxy_server.proxy_logging_obj",
                MagicMock(service_logging_obj=MagicMock(async_service_success_hook=AsyncMock())),
            ),
            patch("litellm.proxy.auth.auth_checks.get_object_permission", new_callable=AsyncMock) as mock_get_perm,
        ):
            assert await MCPRequestHandler._get_user_object_permission(auth) is None
            assert await MCPRequestHandler._get_user_object_permission(auth) is None
            mock_get_perm.assert_not_awaited()
            assert len(rust_auth_stores.user.sign_ins) == 1

    @pytest.mark.parametrize("fresh_policy", [False, True])
    async def test_missing_user_row_places_no_ceiling(self, rust_auth_stores: RustAuthStores, fresh_policy):
        """Whether this human is entitled at all is unknown when their row is absent, which is the
        state before the level existed, so it must not deny."""

        prisma_client = self._prisma_with_user(rust_auth_stores, None, "ghost")
        auth = UserAPIKeyAuth(api_key="sk-test", user_id="ghost")
        auth.requires_fresh_policy = fresh_policy
        prisma_client.writer_db = prisma_client.db

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()),
            patch(
                "litellm.proxy.proxy_server.proxy_logging_obj",
                MagicMock(service_logging_obj=MagicMock(async_service_success_hook=AsyncMock())),
            ),
        ):
            assert await MCPRequestHandler._get_user_object_permission(auth) is None

    async def test_unreadable_user_row_places_no_ceiling(self, rust_auth_stores: RustAuthStores):

        prisma_client = MagicMock()
        rust_auth_stores.user.error = Exception("db down")
        auth = UserAPIKeyAuth(api_key="sk-test", user_id="human-db-down")

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()),
            patch(
                "litellm.proxy.proxy_server.proxy_logging_obj",
                MagicMock(service_logging_obj=MagicMock(async_service_success_hook=AsyncMock())),
            ),
        ):
            assert await MCPRequestHandler._get_user_object_permission(auth) is None

    async def test_named_but_unreadable_permission_raises(self, rust_auth_stores: RustAuthStores):
        """A KNOWN entitlement with unknown contents is indeterminate: it must surface so the callers
        can deny rather than serve the wider key scope."""

        user_row = MagicMock()
        user_row.object_permission_id = "perm-gone"
        prisma_client = self._prisma_with_user(rust_auth_stores, user_row, "human-dangling")
        auth = UserAPIKeyAuth(api_key="sk-test", user_id="human-dangling")

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()),
            patch(
                "litellm.proxy.proxy_server.proxy_logging_obj",
                MagicMock(service_logging_obj=MagicMock(async_service_success_hook=AsyncMock())),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_object_permission",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            with pytest.raises(ValueError, match="user 'human-dangling' names object_permission_id"):
                await MCPRequestHandler._get_user_object_permission(auth)

    async def test_no_user_id_places_no_ceiling(self):
        assert await MCPRequestHandler._get_user_object_permission(UserAPIKeyAuth(api_key="sk-test")) is None
        assert await MCPRequestHandler._get_user_object_permission(None) is None


def _key_auth_reaching(server, *, tools=None, **fields):
    """A key-authenticated caller whose OWN key grant reaches ``server`` (and optionally its ``tools``).

    The key grant is the thing an upper-level entitlement fault must not silently hand back: every
    test below asserts against what this key reaches when the level under test cannot be resolved.
    """
    return UserAPIKeyAuth(
        api_key="sk-hash",
        user_id="u1",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key",
            mcp_servers=[server],
            mcp_tool_permissions={server: tools} if tools else None,
        ),
        **fields,
    )


def _agent_prisma(object_permission_id=None, side_effect=None):
    prisma_client = MagicMock()
    prisma_client.db.litellm_agentstable.find_unique = AsyncMock(
        return_value=MagicMock(object_permission_id=object_permission_id),
        side_effect=side_effect,
    )
    return prisma_client


@contextlib.contextmanager
def _entitlement_fault_globals(prisma_client=None, user_api_key_cache=None):

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_client or MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache or UserApiKeyCache()),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", _proxy_logging_with_awaitable_hooks()),
    ):
        yield


def _proxy_logging_with_awaitable_hooks():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    proxy_logging_obj.service_logging_obj.async_service_failure_hook = AsyncMock()
    return proxy_logging_obj


@pytest.mark.asyncio
class TestEntitlementFaultSemantics:
    """Each entitlement level distinguishes two fault classes for a KEY-authenticated caller.

    A principal row that NAMES an object_permission we cannot load is a known entitlement with
    unknown contents, so the level denies rather than handing back the wider key scope. A lookup
    that fails before we can tell whether the principal is entitled at all leaves no ceiling, which
    is the state that existed before the level did; denying there would refuse MCP to the majority
    of callers, who have no such entitlement configured, for the duration of a cold-cache fault.
    """

    async def test_end_user_named_but_unloadable_permission_denies(self):
        end_user = MagicMock(object_permission=None, object_permission_id="op-eu")
        auth = _key_auth_reaching("srv1", end_user_id="eu-1")
        with _entitlement_fault_globals():
            with (
                patch("litellm.proxy.auth.auth_checks.get_end_user_object", AsyncMock(return_value=end_user)),
                patch("litellm.proxy.auth.auth_checks.get_object_permission", AsyncMock(return_value=None)),
            ):
                allowed = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert allowed == [], "an end-user entitlement we know exists but cannot read must deny"

    async def test_end_user_without_an_entitlement_places_no_ceiling(self):
        """The three shapes that are NOT evidence of an entitlement: an end user row linking no
        permission, no end user row at all, and a lookup that blew up before answering either."""
        auth = _key_auth_reaching("srv1", end_user_id="eu-1")
        linked_none = MagicMock(object_permission=None, object_permission_id=None)
        for lookup, shape in (
            (AsyncMock(return_value=linked_none), "row links no permission"),
            (AsyncMock(return_value=None), "no end user row"),
            (AsyncMock(side_effect=RuntimeError("connection reset by peer")), "lookup failed"),
        ):
            with _entitlement_fault_globals():
                with patch("litellm.proxy.auth.auth_checks.get_end_user_object", lookup):
                    allowed = await MCPRequestHandler.get_allowed_mcp_servers(auth)
            assert set(allowed) == {"srv1"}, f"{shape}: no evidence of an entitlement, so no ceiling"

    async def test_agent_named_but_unloadable_permission_denies(self):
        auth = _key_auth_reaching("srv1", agent_id="agent-unloadable")
        with _entitlement_fault_globals(_agent_prisma(object_permission_id="op-agent")):
            with patch("litellm.proxy.auth.auth_checks.get_object_permission", AsyncMock(return_value=None)):
                allowed = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert allowed == [], "an agent entitlement we know exists but cannot read must deny"

    async def test_agent_without_an_entitlement_places_no_ceiling(self):
        """An agent row linking no permission, and an agent row we could not read at all."""
        for prisma_client, agent_id, shape in (
            (_agent_prisma(object_permission_id=None), "agent-unlinked", "agent links no permission"),
            (_agent_prisma(side_effect=RuntimeError("connection reset by peer")), "agent-unread", "row read failed"),
        ):
            auth = _key_auth_reaching("srv1", agent_id=agent_id)
            with _entitlement_fault_globals(prisma_client):
                allowed = await MCPRequestHandler.get_allowed_mcp_servers(auth)
            assert set(allowed) == {"srv1"}, f"{shape}: no evidence of an entitlement, so no ceiling"

    async def test_agent_named_but_unloadable_permission_denies_tools(self):
        """The tools axis denies with [] rather than the None (allow-all) key auth gets for an
        indeterminate fault, so an unreadable agent entitlement cannot widen the key's tool scope."""
        auth = _key_auth_reaching("srv1", tools=["tool_a"], agent_id="agent-tools-unloadable")
        with _entitlement_fault_globals(_agent_prisma(object_permission_id="op-agent")):
            with patch("litellm.proxy.auth.auth_checks.get_object_permission", AsyncMock(return_value=None)):
                tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == [], "an agent entitlement we know exists but cannot read must deny its tools"

    async def test_org_named_but_unloadable_ceiling_denies(self):
        auth = _key_auth_reaching("srv1", org_id="org-a")
        org = MagicMock(object_permission_id="op-org")
        with _entitlement_fault_globals():
            with (
                patch("litellm.proxy.auth.auth_checks.get_org_object", AsyncMock(return_value=org)),
                patch("litellm.proxy.auth.auth_checks.get_object_permission", AsyncMock(return_value=None)),
            ):
                allowed = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert allowed == [], "an org ceiling we know exists but cannot read must deny, key auth included"

    async def test_org_named_but_unloadable_ceiling_denies_tools(self):
        auth = _key_auth_reaching("srv1", tools=["tool_a"], org_id="org-a")
        org = MagicMock(object_permission_id="op-org")
        with _entitlement_fault_globals():
            with (
                patch("litellm.proxy.auth.auth_checks.get_org_object", AsyncMock(return_value=org)),
                patch("litellm.proxy.auth.auth_checks.get_object_permission", AsyncMock(return_value=None)),
            ):
                tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == [], "an org tool ceiling we know exists but cannot read must deny its tools"

    async def test_org_without_a_resolvable_entitlement_places_no_ceiling(self):
        """A deleted org and an org lookup that failed are both cases where we cannot point at a
        ceiling; key auth keeps its long-standing fail-open behavior for them."""
        from litellm.proxy.auth.auth_checks import OrganizationNotFoundError

        auth = _key_auth_reaching("srv1", org_id="org-a")
        for lookup, shape in (
            (AsyncMock(return_value=MagicMock(object_permission_id=None)), "org names no permission"),
            (AsyncMock(side_effect=OrganizationNotFoundError("Organization doesn't exist in db.")), "org deleted"),
            (AsyncMock(side_effect=RuntimeError("connection reset by peer")), "org lookup failed"),
        ):
            with _entitlement_fault_globals():
                with patch("litellm.proxy.auth.auth_checks.get_org_object", lookup):
                    allowed = await MCPRequestHandler.get_allowed_mcp_servers(auth)
            assert set(allowed) == {"srv1"}, f"{shape}: no ceiling we can point at, so key auth stays open"

    async def test_keyless_org_ceiling_denies_on_either_fault_class(self):
        """The keyless gateway-admitted path is untouched: it already denied on ANY org-ceiling
        fault, and still denies on both classes, because a per-source org ceiling is the only org
        bound a keyless subject has and an unbounded source would win the union."""
        auth = _make_admitted_subject("sso-user", org_id="org-a", own_servers=["srv1"])
        org = MagicMock(object_permission_id="op-org")
        with _entitlement_fault_globals():
            with patch("litellm.proxy.auth.auth_checks.get_org_object", AsyncMock(return_value=org)):
                with patch("litellm.proxy.auth.auth_checks.get_object_permission", AsyncMock(return_value=None)):
                    named_unloadable = await MCPRequestHandler.get_allowed_mcp_servers(auth)
            with patch(
                "litellm.proxy.auth.auth_checks.get_org_object",
                AsyncMock(side_effect=RuntimeError("connection reset by peer")),
            ):
                indeterminate = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert named_unloadable == [] and indeterminate == []

    async def test_keyless_source_never_consults_the_end_user_or_agent_levels(self):
        """A keyless subject's grant sources carry neither end_user_id nor agent_id, so neither
        level runs for it and neither new deny can reach its union. Pinned because a source that
        DID consult them would fail closed on a fault and silently drop a team's grants."""
        auth = _make_admitted_subject("sso-user", own_servers=["srv1"])
        auth.end_user_id = "eu-1"
        auth.agent_id = "agent-unloadable"
        with _entitlement_fault_globals(_agent_prisma(object_permission_id="op-agent")):
            with (
                patch("litellm.proxy.auth.auth_checks.get_end_user_object", AsyncMock(side_effect=AssertionError)),
                patch("litellm.proxy.auth.auth_checks.get_object_permission", AsyncMock(return_value=None)),
            ):
                allowed = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        assert set(allowed) == {"srv1"}


async def _cache_with_end_user(end_user_id, *, mcp_tool_permissions=None, object_permission_id=None):
    """A real UserApiKeyCache already holding the end user row, so ``get_end_user_object`` answers from
    cache and no ``litellm.`` internal has to be patched. ``object_permission_id`` without a
    permission body models a row that NAMES an entitlement the DB then fails to serve."""
    from litellm.models.end_user import LiteLLM_EndUserTable

    cache = UserApiKeyCache()
    await cache.async_set_cache(
        AuthObject.end_user(end_user_id),
        LiteLLM_EndUserTable(
            user_id=end_user_id,
            blocked=False,
            object_permission_id=object_permission_id or ("op-eu" if mcp_tool_permissions else None),
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-eu", mcp_tool_permissions=mcp_tool_permissions
            )
            if mcp_tool_permissions
            else None,
        ),
    )
    return cache


@pytest.mark.asyncio
class TestEndUserToolCeiling:
    """The end user (customer) level narrows the TOOLS axis exactly as it narrows the servers axis,
    so `object_permission.mcp_tool_permissions` on `/customer/new` is enforced, not just stored."""

    async def test_end_user_tool_permissions_intersect_key_tools(self):
        auth = _key_auth_reaching("srv1", tools=["tool_a", "tool_b"], end_user_id="eu-1")
        cache = await _cache_with_end_user("eu-1", mcp_tool_permissions={"srv1": ["tool_a"]})
        with _entitlement_fault_globals(user_api_key_cache=cache):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == ["tool_a"]

    async def test_end_user_tool_permissions_become_allowlist_when_key_is_unrestricted(self):
        auth = _key_auth_reaching("srv1", end_user_id="eu-1")
        cache = await _cache_with_end_user("eu-1", mcp_tool_permissions={"srv1": ["tool_a"]})
        with _entitlement_fault_globals(user_api_key_cache=cache):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == ["tool_a"]

    async def test_end_user_tool_permissions_on_another_server_place_no_ceiling(self):
        auth = _key_auth_reaching("srv1", tools=["tool_a", "tool_b"], end_user_id="eu-1")
        cache = await _cache_with_end_user("eu-1", mcp_tool_permissions={"srv2": ["tool_z"]})
        with _entitlement_fault_globals(user_api_key_cache=cache):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert sorted(tools) == ["tool_a", "tool_b"]

    async def test_end_user_named_but_unloadable_permission_denies_tools(self):
        auth = _key_auth_reaching("srv1", tools=["tool_a"], end_user_id="eu-1")
        cache = await _cache_with_end_user("eu-1", object_permission_id="op-eu")
        with _entitlement_fault_globals(user_api_key_cache=cache):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == [], "an end-user entitlement we know exists but cannot read must deny its tools"

    async def test_no_end_user_row_places_no_tool_ceiling(self):
        auth = _key_auth_reaching("srv1", tools=["tool_a"], end_user_id="eu-1")
        with _entitlement_fault_globals(user_api_key_cache=await _cache_with_end_user("someone-else")):
            tools = await MCPRequestHandler.get_allowed_tools_for_server("srv1", auth)
        assert tools == ["tool_a"]


@pytest.mark.asyncio
class TestScopedSessionAdmission:
    """LIT-4917: a session bearer sealed to one server (RFC 8707 resource at authorize)
    carries that scope onto the admitted auth object, where the grant resolution intersects
    it fail closed; an unscoped bearer carries None and is byte-identical to before."""

    _MASTER_KEY = "sk-scoped-session-admission-master-key"

    def _bearer(self, resource_server_ids):
        from datetime import datetime, timezone

        from litellm.proxy.mcp_server.outbound_credentials.session_credentials import (
            session_keys_from_master_key,
        )
        from litellm.proxy.mcp_server.outbound_credentials.session_token import (
            SessionPrincipal,
            mint_session_token,
        )

        keys = session_keys_from_master_key(self._MASTER_KEY)
        principal = SessionPrincipal(
            user_id="scoped-user", client_id="llm_dcrc_abc", resource_server_ids=resource_server_ids
        )
        return mint_session_token(principal, keys, datetime(2030, 1, 1, tzinfo=timezone.utc)).token.get_secret_value()

    @pytest.mark.parametrize("scope", [("github-server-id",), None])
    async def test_admission_carries_sealed_resource_scope(self, scope):
        token = self._bearer(scope)
        scope_dict = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/github",
            "headers": [(b"host", b"testserver"), (b"authorization", f"Bearer {token}".encode())],
        }
        get_user_object = AsyncMock(
            return_value=MagicMock(
                user_id="scoped-user",
                organization_id=None,
                metadata={"scim_active": True},
                user_role=None,
                object_permission=None,
                object_permission_id=None,
                tpm_limit=None,
                rpm_limit=None,
            )
        )
        prisma = MagicMock()
        prisma.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[])
        prisma.db.litellm_config.find_unique = AsyncMock(return_value=None)
        with (
            patch("litellm.proxy.proxy_server.master_key", self._MASTER_KEY),
            patch("litellm.proxy.auth.auth_checks.get_user_object", get_user_object),
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.should_load_db_object", return_value=False),
            patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        ):
            auth_result, *_rest = await MCPRequestHandler.process_mcp_request(scope_dict)
        assert auth_result.mcp_admitted_user_subject is True
        assert auth_result.mcp_session_resource_server_ids == scope

    def test_scope_field_cannot_be_forged_through_construction(self):
        forged = UserAPIKeyAuth(user_id="u1", mcp_session_resource_server_ids=("any-server",))
        assert forged.mcp_session_resource_server_ids is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("unavailable"), ValueError("User doesn't exist in db")])
async def test_fresh_mcp_user_permission_link_ignores_cached_and_replica_grants(
    monkeypatch, rust_auth_stores: RustAuthStores, failure
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_UserTable

    cached = LiteLLM_UserTable(user_id="fresh-human", object_permission_id="revoked")
    current = LiteLLM_UserTable(user_id="fresh-human", object_permission_id="current")
    cache = UserApiKeyCache()
    await cache.async_set_cache(AuthObject.user("fresh-human"), cached)
    database = MagicMock()
    users = rust_auth_stores.user
    users.writer = {"fresh-human": current.model_dump()}
    users.rows = {"fresh-human": cached.model_dump()}
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    assert await MCPRequestHandler._user_object_permission_id("fresh-human", database, check_db_only=True) == "current"
    assert all(writer for _, writer in users.sign_ins)
    users.writer["fresh-human"] = failure
    with pytest.raises(HTTPException) as denied:
        await MCPRequestHandler._user_object_permission_id("fresh-human", database, check_db_only=True)
    assert denied.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["servers", "tools"])
async def test_managed_agent_permission_resolution_outage_is_not_an_unrestricted_grant(monkeypatch, operation):
    from litellm.proxy.mcp_server import mcp_server_manager
    from litellm.types.agents import AgentResponse

    auth = UserAPIKeyAuth(agent_id="managed")
    auth.managed_agent_policy = AgentResponse(agent_id="managed", agent_name="Managed", agent_card_params={})
    permission = LiteLLM_ObjectPermissionTable(object_permission_id="policy", mcp_toolsets=["unavailable"])
    manager = MagicMock()
    manager.expand_permission_list.return_value = []
    manager.resolve_toolset_tool_permissions = AsyncMock(side_effect=RuntimeError("policy unavailable"))
    monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
    resolution = (
        MCPRequestHandler.get_allowed_mcp_servers_for_agent(auth, permission)
        if operation == "servers"
        else MCPRequestHandler.get_agent_tool_permissions_for_server("slack", auth, permission)
    )
    with pytest.raises(RuntimeError, match="policy unavailable"):
        await resolution


@pytest.mark.asyncio
async def test_unreadable_empty_key_scope_cannot_gain_additive_grants(monkeypatch):
    auth = UserAPIKeyAuth(api_key="test-key", object_permission_id="key-scope")
    monkeypatch.setattr(
        MCPRequestHandler,
        "_get_allowed_mcp_servers_for_key",
        AsyncMock(return_value=[SpecialMCPServerNames.no_mcp_servers.value]),
    )
    monkeypatch.setattr(MCPRequestHandler, "_key_object_permission_hydrated", AsyncMock(return_value=None))
    monkeypatch.setattr(MCPRequestHandler, "_get_allowed_mcp_servers_for_team", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        MCPRequestHandler, "_get_key_access_group_mcp_server_extras", AsyncMock(return_value=["unrelated-server"])
    )
    access = await MCPRequestHandler.get_mcp_server_access(auth)
    assert access.server_ids == ()
    assert access.scope == "scoped"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["anonymous", "master", "custom"])
async def test_catalog_refresh_preserves_non_database_admission_and_resource_scope(kind):
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

    if kind == "anonymous":
        assert await MCPRequestHandler.refresh_catalog_authority(None) is None
        return
    caller = UserAPIKeyAuth(api_key=LITELLM_PROXY_MASTER_KEY_ALIAS if kind == "master" else "custom-subject")
    caller.via_virtual_key = kind == "master"
    caller.authenticated_by_custom_auth = kind == "custom"
    caller.mcp_session_resource_server_ids = ("only-this-server",)
    caller.mcp_toolset_id = "only-this-toolset"
    refreshed = await MCPRequestHandler.refresh_catalog_authority(caller)
    assert refreshed is not caller
    assert refreshed.api_key == caller.api_key
    assert refreshed.authenticated_by_custom_auth == caller.authenticated_by_custom_auth
    assert refreshed.mcp_session_resource_server_ids == ("only-this-server",)
    assert refreshed.mcp_toolset_id == "only-this-toolset"
    assert refreshed.requires_fresh_policy is True
    assert caller.requires_fresh_policy is False


@pytest.mark.asyncio
async def test_catalog_refresh_reads_current_user_org_without_losing_resource_scope(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    from types import SimpleNamespace

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_UserTable

    current = LiteLLM_UserTable(
        user_id="catalog-user", organization_id="current-org", user_role="internal_user", teams=[]
    )
    rust_auth_stores.user.rows = {"catalog-user": current.model_dump()}
    database = SimpleNamespace(writer_db=SimpleNamespace())
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    caller = UserAPIKeyAuth(user_id="catalog-user", org_id="previous-org", user_role="proxy_admin")
    caller.mcp_admitted_user_subject = True
    caller.mcp_session_resource_server_ids = ("scoped-server",)
    refreshed = await MCPRequestHandler.refresh_catalog_authority(caller)
    assert refreshed.org_id == "current-org"
    assert refreshed.user_role == "internal_user"
    assert refreshed.mcp_session_resource_server_ids == ("scoped-server",)
    assert refreshed.mcp_admitted_user_subject is True
    assert caller.org_id == "previous-org"


@pytest.mark.asyncio
@pytest.mark.parametrize("current_groups", [[], ["replacement-group"]])
async def test_catalog_refresh_uses_current_virtual_key_policy_and_keeps_session_scope(monkeypatch, current_groups):
    from litellm.proxy import proxy_server
    from litellm.types.mcp_server.mcp_toolset import MCPToolset

    permission = LiteLLM_ObjectPermissionTable(object_permission_id="current-policy", mcp_toolsets=["session-toolset"])
    toolset: Final = MCPToolset(
        toolset_id="session-toolset",
        toolset_name="session-toolset",
        tools=[{"server_id": "current-server", "tool_name": "read"}],
    )
    tables: Final = SimpleNamespace(
        litellm_mcptoolsettable=SimpleNamespace(find_many=AsyncMock(return_value=[toolset]))
    )
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=tables, writer_db=tables))
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    current = UserAPIKeyAuth(
        object_permission=permission,
        object_permission_id="current-policy",
        team_id="new-team",
        org_id="new-org",
        project_id="new-project",
        user_id="new-owner",
        access_group_ids=current_groups,
    )
    reload_key = AsyncMock(return_value=current)
    monkeypatch.setattr(MCPRequestHandler, "_reload_admitted_key", reload_key)
    caller = UserAPIKeyAuth(
        api_key="owned-key-hash",
        team_id="old-team",
        org_id="old-org",
        project_id="old-project",
        user_id="old-owner",
        access_group_ids=["original-group"],
    )
    caller.via_virtual_key = True
    caller.mcp_session_resource_server_ids = ("session-server",)
    caller.mcp_toolset_id = "session-toolset"
    refreshed = await MCPRequestHandler.refresh_catalog_authority(caller)
    reload_key.assert_awaited_once_with("owned-key-hash", check_db_only=True)
    assert refreshed.object_permission == permission.model_copy(
        update={
            "mcp_servers": ["current-server"],
            "mcp_toolsets": [],
            "mcp_tool_permissions": {"current-server": ["read"]},
        }
    )
    assert refreshed.object_permission_id == "current-policy"
    assert (refreshed.team_id, refreshed.org_id, refreshed.project_id, refreshed.user_id) == (
        "new-team",
        "new-org",
        "new-project",
        "new-owner",
    )
    assert refreshed.mcp_session_resource_server_ids == ("session-server",)
    assert refreshed.mcp_toolset_id == "session-toolset"
    assert refreshed.via_virtual_key and refreshed.requires_fresh_policy
    assert caller.team_id == "old-team" and not caller.requires_fresh_policy
    assert refreshed.access_group_ids == current_groups
    assert caller.access_group_ids == ["original-group"]


def _agent_caller(case: str) -> UserAPIKeyAuth:
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import ManagedAgentContext

    policy: Final = AgentResponse(agent_id="runner", agent_name="Runner", agent_card_params={}, identity_managed=True)
    mode: Final = "delegated" if case == "managed-delegated" else "autonomous"
    context: Final = ManagedAgentContext(
        agent_id="runner", binding_revision="current", mode=mode, user_id="reader" if mode == "delegated" else None
    )
    caller: Final = UserAPIKeyAuth(api_key="fixture", agent_id="runner")
    caller.via_virtual_key = case in ("key-bound", "key-rebound")
    if case.startswith("managed"):
        return caller.model_copy(update={"managed_agent_policy": policy, "managed_agent_context": context})
    return caller.model_copy(update={"jwt_claims": {"agent": "runner"}}) if case == "jwt" else caller


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "key-bound",
        "key-rebound",
        "jwt",
        "managed-autonomous",
        "managed-delegated",
        "no-database",
        "managed-no-database",
    ],
)
async def test_catalog_refresh_of_an_agent_caller_reads_no_agent_policy(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, case: str
) -> None:
    from litellm.proxy import proxy_server

    database: Final = None if case.endswith("no-database") else MagicMock()
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    bound: Final = "other" if case == "key-rebound" else "runner"
    rust_auth_stores.key.writer = {"fixture": {"token": "fixture", "agent_id": bound}}
    caller: Final = _agent_caller(case)

    refreshed: Final = await MCPRequestHandler.refresh_catalog_authority(caller)

    assert refreshed is not None and refreshed.requires_fresh_policy
    assert (refreshed.agent_id, refreshed.managed_agent_policy) == (caller.agent_id, caller.managed_agent_policy)
    assert database is None or database.mock_calls == []
    assert rust_auth_stores.user.sign_ins == []


@pytest.mark.asyncio
async def test_admission_request_body_serves_stashed_peek_callable():
    from litellm.constants import MCP_PEEKED_BODY_SCOPE_KEY
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import _admission_request

    admission_body: Final = b'{"method":"tools/list"}'

    async def peek() -> bytes:
        return admission_body

    with_peek: Final = _admission_request(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [],
            MCP_PEEKED_BODY_SCOPE_KEY: peek,
        }
    )
    assert await with_peek.body() == admission_body

    without_peek: Final = _admission_request({"type": "http", "method": "POST", "path": "/mcp", "headers": []})
    assert await without_peek.body() == b"{}"


@pytest.mark.parametrize(
    "bearer,api_key,claims,explicit_key,expected",
    [
        (None, "sk-key", None, None, None),
        ("sk-key", "sk-key", None, None, None),
        ("sk-key", "sk-key", {"sub": "previous-jwt"}, "sk-key", None),
        ("caller.jwt.assertion", "sk-key", {"sub": "caller"}, None, "caller.jwt.assertion"),
        ("caller.jwt.assertion", None, {"sub": "caller"}, None, "caller.jwt.assertion"),
        ("upstream", "sk-key", None, "sk-key", "upstream"),
        ("llm_session_test", None, {"sub": "caller"}, None, None),
        ("llm_srefresh_test", None, {"sub": "caller"}, None, None),
        ("opaque-master", "litellm_proxy_master_key", None, None, None),
    ],
)
def test_guardrail_bearer_preserves_identity_without_exposing_gateway_credentials(
    bearer: str | None,
    api_key: str | None,
    claims: dict[str, str] | None,
    explicit_key: str | None,
    expected: str | None,
) -> None:
    headers: Final = Headers(
        {
            **({"Authorization": f"Bearer {bearer}"} if bearer is not None else {}),
            **({"x-litellm-api-key": explicit_key} if explicit_key else {}),
        }
    )
    token: Final = MCPRequestHandler.get_guardrail_bearer_token(
        headers,
        UserAPIKeyAuth(api_key=api_key, jwt_claims=claims),
    )
    assert (token.get_secret_value() if token is not None else None) == expected


def test_guardrail_bearer_respects_custom_admission_header(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.proxy_server import general_settings

    monkeypatch.setitem(general_settings, "litellm_key_header_name", "x-gateway-key")
    token: Final = MCPRequestHandler.get_guardrail_bearer_token(
        Headers({"x-gateway-key": "opaque-master", "authorization": "Bearer opaque-master"}),
        UserAPIKeyAuth(api_key="litellm_proxy_master_key"),
    )
    assert token is None


def _access_group(group_id, servers, tool_permissions=None, **owners):
    from litellm.models.access_group import LiteLLM_AccessGroupTable

    return LiteLLM_AccessGroupTable(
        access_group_id=group_id,
        access_group_name=group_id,
        access_mcp_server_ids=list(servers),
        mcp_tool_permissions=tool_permissions,
        **owners,
    )


class TestAccessGroupToolsForServer:
    """Tool grants of unified access groups on one server, before they meet the key/team ceilings."""

    def test_no_group_grants_the_server_is_no_restriction(self):
        groups = [_access_group("g", ["other"], {"other": ["x"], "srv": ["leak"]})]
        assert MCPRequestHandler.access_group_tools_for_server(groups, "srv") is None

    def test_granting_group_without_entry_allows_every_tool(self):
        groups = [_access_group("g", ["srv"])]
        assert MCPRequestHandler.access_group_tools_for_server(groups, "srv") is None

    def test_granting_group_with_explicit_empty_list_grants_no_tools(self):
        groups = [_access_group("g", ["srv"], {"srv": []})]
        assert MCPRequestHandler.access_group_tools_for_server(groups, "srv") == ()

    def test_tools_union_across_granting_groups(self):
        groups = [_access_group("a", ["srv"], {"srv": ["read"]}), _access_group("b", ["srv"], {"srv": ["write"]})]
        assert sorted(MCPRequestHandler.access_group_tools_for_server(groups, "srv")) == ["read", "write"]

    def test_unrestricted_granting_group_wins_the_union(self):
        groups = [_access_group("a", ["srv"], {"srv": ["read"]}), _access_group("b", ["srv"])]
        assert MCPRequestHandler.access_group_tools_for_server(groups, "srv") is None

    def test_non_granting_group_entry_does_not_widen(self):
        groups = [_access_group("a", ["srv"], {"srv": []}), _access_group("b", ["other"], {"srv": ["write"]})]
        assert MCPRequestHandler.access_group_tools_for_server(groups, "srv") == ()


@pytest.mark.asyncio
class TestAccessGroupToolPermissionsInheritance:
    """Group tool allowlists reach the key, team and agent levels of get_allowed_tools_for_server."""

    @staticmethod
    def _team(access_group_ids):
        from litellm.proxy._types import LiteLLM_TeamTable

        return LiteLLM_TeamTable(team_id="team-1", access_group_ids=access_group_ids)

    @staticmethod
    def _groups_loader(groups):
        by_id = {group.access_group_id: group for group in groups}

        async def load(*, access_group_id, **_):
            return by_id[access_group_id]

        return AsyncMock(side_effect=load)

    async def test_key_access_group_tool_allowlist_restricts_the_server(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", access_group_ids=["g"])
        groups = [_access_group("g", ["srv"], {"srv": ["read"]}, assigned_key_ids=[auth.token])]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._groups_loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    async def test_key_access_group_explicit_empty_list_denies_every_tool(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", access_group_ids=["g"])
        groups = [_access_group("g", ["srv"], {"srv": []}, assigned_key_ids=[auth.token])]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._groups_loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_key_server_only_access_group_stays_unrestricted(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", access_group_ids=["g"])
        groups = [_access_group("g", ["srv"], assigned_key_ids=[auth.token])]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._groups_loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) is None

    async def test_key_object_permission_tools_intersect_with_group_tools(self):
        auth = _key_auth_reaching("srv", tools=["read", "delete"], access_group_ids=["g"])
        groups = [_access_group("g", ["srv"], {"srv": ["read", "write"]}, assigned_key_ids=[auth.token])]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._groups_loader(groups)),
        ):
            allowed = await MCPRequestHandler.get_allowed_tools_for_server("srv", auth)
        assert sorted(allowed) == ["delete", "read", "write"]

    async def test_team_access_group_tool_allowlist_caps_the_key(self):
        auth = _key_auth_reaching("srv", team_id="team-1")
        team = self._team(["g"])
        groups = [_access_group("g", ["srv"], {"srv": ["read"]})]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._groups_loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    async def test_team_access_group_explicit_empty_list_denies_even_with_key_tools(self):
        auth = _key_auth_reaching("srv", tools=["read"], team_id="team-1")
        team = self._team(["g"])
        groups = [_access_group("g", ["srv"], {"srv": []})]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._groups_loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_team_and_key_group_tools_intersect(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", team_id="team-1", access_group_ids=["kg"])
        team = self._team(["tg"])
        groups = [
            _access_group("kg", ["srv"], {"srv": ["read", "write"]}, assigned_team_ids=["team-1"]),
            _access_group("tg", ["srv"], {"srv": ["write", "delete"]}),
        ]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._groups_loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["write"]

    async def test_agent_access_group_tool_allowlist_caps_an_agent_key(self):
        auth = _key_auth_reaching("srv", agent_id="agent-1")
        groups = [_access_group("g", ["srv"], {"srv": ["read"]})]
        agent = MagicMock(access_group_ids=["g"])
        with (
            _entitlement_fault_globals(_agent_prisma()),
            patch(
                "litellm.proxy.common_utils.registry_read_through.get_agent_with_read_through",
                AsyncMock(return_value=agent),
            ),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._groups_loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]


class TestAccessGroupToolOwnershipAndFaults:
    """Group tool grants bind only through groups that own the caller, fail closed when a named group
    cannot be read, and cap rather than widen an agent's own grants. Every case runs the real
    ``get_allowed_tools_for_server`` resolver with ``get_access_object`` as the only patched boundary."""

    @staticmethod
    def _loader(
        groups: Sequence[LiteLLM_AccessGroupTable],
        unreadable: AbstractSet[str] = frozenset(),
        missing: AbstractSet[str] = frozenset(),
    ) -> AsyncMock:
        from fastapi import HTTPException

        from litellm.proxy.auth.auth_checks import AccessGroupNotFoundError

        by_id = {group.access_group_id: group for group in groups}

        async def load(*, access_group_id: str, **_: object) -> LiteLLM_AccessGroupTable:
            if access_group_id in unreadable:
                raise HTTPException(status_code=404, detail={"error": "Access group lookup failed. Error: db down"})
            if access_group_id in missing:
                raise AccessGroupNotFoundError(access_group_id=access_group_id)
            return by_id[access_group_id]

        return AsyncMock(side_effect=load)

    async def test_unowned_key_group_contributes_no_tools(self):
        auth = _key_auth_reaching("srv", tools=["read"], access_group_ids=["g"])
        groups = [_access_group("g", ["srv"], {"srv": ["write"]})]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    async def test_key_group_owned_through_the_team_binds(self):
        auth = _key_auth_reaching("srv", tools=["read"], team_id="team-1", access_group_ids=["g"])
        groups = [_access_group("g", ["srv"], {"srv": ["write"]}, assigned_team_ids=["team-1"])]
        team = LiteLLM_TeamTable(team_id="team-1")
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert sorted(await MCPRequestHandler.get_allowed_tools_for_server("srv", auth)) == ["read", "write"]

    async def test_unreadable_key_group_denies_the_server_tools(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", access_group_ids=["g"])
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader([], unreadable={"g"})),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_unreadable_key_group_denies_even_when_the_team_grants_the_server(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", team_id="team-1", access_group_ids=["g"])
        team = LiteLLM_TeamTable(
            team_id="team-1",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-team", mcp_servers=["srv"], mcp_tool_permissions={"srv": ["read", "write"]}
            ),
        )
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader([], unreadable={"g"})),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_unreadable_key_group_keeps_the_direct_allowlist(self):
        auth = _key_auth_reaching("srv", tools=["read"], access_group_ids=["g"])
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader([], unreadable={"g"})),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    async def test_unreadable_team_group_denies_the_server_tools(self):
        auth = _key_auth_reaching("srv", team_id="team-1")
        team = LiteLLM_TeamTable(team_id="team-1", access_group_ids=["tg"])
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader([], unreadable={"tg"})),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_nonexistent_key_group_leaves_the_team_grant_alone(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", team_id="team-1", access_group_ids=["typo-group"])
        team = LiteLLM_TeamTable(
            team_id="team-1",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-team", mcp_servers=["srv"], mcp_tool_permissions={"srv": ["read", "write"]}
            ),
        )
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader([], missing={"typo-group"})),
        ):
            assert sorted(await MCPRequestHandler.get_allowed_tools_for_server("srv", auth)) == ["read", "write"]

    @pytest.mark.parametrize("requires_fresh_policy", [False, True])
    async def test_nonexistent_key_group_resolves_like_no_group_at_all(self, requires_fresh_policy):
        without_group = _key_auth_reaching("srv", requires_fresh_policy=requires_fresh_policy)
        with_typo = _key_auth_reaching(
            "srv", requires_fresh_policy=requires_fresh_policy, access_group_ids=["typo-group"]
        )
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader([], missing={"typo-group"})),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server(
                "srv", with_typo
            ) == await MCPRequestHandler.get_allowed_tools_for_server("srv", without_group)

    async def test_nonexistent_key_group_does_not_lift_a_real_attached_bound(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", access_group_ids=["typo-group", "g"])
        groups = [_access_group("g", ["srv"], {"srv": ["read"]})]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups, missing={"typo-group"})),
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups", AsyncMock(return_value=["srv"])
            ),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    async def test_nonexistent_team_group_resolves_like_a_team_without_groups(self):
        auth = _key_auth_reaching("srv", team_id="team-1")
        with_typo = LiteLLM_TeamTable(team_id="team-1", access_group_ids=["typo-group"])
        without_group = LiteLLM_TeamTable(team_id="team-1")
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader([], missing={"typo-group"})),
        ):
            with patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=with_typo)):
                typo_tools = await MCPRequestHandler.get_allowed_tools_for_server("srv", auth)
            with patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=without_group)):
                assert typo_tools == await MCPRequestHandler.get_allowed_tools_for_server("srv", auth)

    @pytest.mark.parametrize("group_tools, expected", [(["read"], ["read"]), ([], [])])
    async def test_unowned_group_only_key_is_bounded_by_the_group_it_is_admitted_through(self, group_tools, expected):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", access_group_ids=["g"])
        groups = [_access_group("g", ["srv"], {"srv": group_tools})]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
            patch(
                "litellm.proxy.auth.auth_checks.get_mcp_server_ids_from_access_groups", AsyncMock(return_value=["srv"])
            ),
        ):
            assert await MCPRequestHandler.get_allowed_mcp_servers(auth) == ["srv"]
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == expected

    @pytest.mark.parametrize("key_owns_group", [True, False], ids=["owned-group", "attached-only-group"])
    async def test_explicit_key_wildcard_is_not_narrowed_by_a_group_bound(self, key_owns_group):
        auth = _key_auth_reaching("srv", tools=[MCP_ALL_TOOLS_WILDCARD], access_group_ids=["g"])
        owners = {"assigned_key_ids": [auth.token]} if key_owns_group else {}
        groups = [_access_group("g", ["srv"], {"srv": ["read"]}, **owners)]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) is None

    async def test_owned_group_without_tool_entry_keeps_the_key_unrestricted(self):
        auth = UserAPIKeyAuth(api_key="sk-hash", user_id="u1", access_group_ids=["g", "h"])
        groups = [
            _access_group("g", ["srv"], assigned_key_ids=[auth.token]),
            _access_group("h", ["srv"], {"srv": ["read"]}),
        ]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) is None

    async def test_direct_server_grant_without_tool_entry_is_not_narrowed_by_an_attached_group(self):
        auth = _key_auth_reaching("srv", access_group_ids=["g"])
        groups = [_access_group("g", ["srv"], {"srv": ["read"]})]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) is None

    async def test_legacy_tag_colliding_with_the_server_name_is_not_a_direct_grant(self):
        auth = UserAPIKeyAuth(
            api_key="sk-hash",
            user_id="u1",
            access_group_ids=["g"],
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-key", mcp_access_groups=["srv"]),
        )
        groups = [_access_group("g", ["srv"], {"srv": ["read"]})]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    async def test_legacy_tag_carried_by_the_server_keeps_the_key_unrestricted(self):
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
        from litellm.types.mcp import MCPTransport
        from litellm.types.mcp_server.mcp_server_manager import MCPServer

        auth = UserAPIKeyAuth(
            api_key="sk-hash",
            user_id="u1",
            access_group_ids=["g"],
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-key", mcp_access_groups=["tag"]),
        )
        srv = MCPServer(
            server_id="srv",
            name="srv",
            url="https://srv.example.com",
            transport=MCPTransport.http,
            access_groups=["tag"],
        )
        groups = [_access_group("g", ["srv"], {"srv": ["read"]})]
        with (
            _entitlement_fault_globals(),
            patch.object(global_mcp_server_manager, "config_mcp_servers", {"srv": srv}),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) is None

    async def test_duplicate_key_group_ids_do_not_deny(self):
        auth = _key_auth_reaching("srv", tools=["read"], access_group_ids=["g", "g"])
        groups = [_access_group("g", ["srv"], {"srv": ["write"]}, assigned_key_ids=[auth.token])]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert sorted(await MCPRequestHandler.get_allowed_tools_for_server("srv", auth)) == ["read", "write"]

    async def test_duplicate_team_group_ids_do_not_deny(self):
        auth = _key_auth_reaching("srv", team_id="team-1")
        team = LiteLLM_TeamTable(team_id="team-1", access_group_ids=["tg", "tg"])
        groups = [_access_group("tg", ["srv"], {"srv": ["read"]})]
        with (
            _entitlement_fault_globals(),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    async def test_duplicate_agent_group_ids_do_not_deny(self, rust_auth_stores: RustAuthStores):
        auth = _key_auth_reaching("srv", agent_id="agent-1")
        groups = [_access_group("g", ["srv"], {"srv": ["read"]})]
        agent = MagicMock(access_group_ids=["g", "g"])
        with (
            _entitlement_fault_globals(self._agent_prisma_with_own_tools(rust_auth_stores, ["read", "write"])),
            patch(
                "litellm.proxy.common_utils.registry_read_through.get_agent_with_read_through",
                AsyncMock(return_value=agent),
            ),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    @staticmethod
    def _writer_down(*_: object, **__: object) -> None:
        raise RuntimeError("writer down")

    async def test_fresh_key_group_fault_denies_the_server_tools(self):
        auth = _key_auth_reaching("srv", tools=["read"], access_group_ids=["g"]).model_copy(
            update={"requires_fresh_policy": True}
        )
        assert auth.requires_fresh_policy is True
        with (
            _entitlement_fault_globals(),
            patch.object(MCPRequestHandler, "_get_user_object_permission", AsyncMock(return_value=None)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", AsyncMock(side_effect=self._writer_down)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_fresh_team_group_fault_denies_the_server_tools(self):
        auth = _key_auth_reaching("srv", tools=["read"], team_id="team-1").model_copy(
            update={"requires_fresh_policy": True}
        )
        assert auth.requires_fresh_policy is True
        team = LiteLLM_TeamTable(team_id="team-1", access_group_ids=["tg"])
        with (
            _entitlement_fault_globals(),
            patch.object(MCPRequestHandler, "_get_user_object_permission", AsyncMock(return_value=None)),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", AsyncMock(side_effect=self._writer_down)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_team_lookup_fault_in_group_resolution_denies_the_server_tools(self):
        auth = _key_auth_reaching("srv", tools=["read"], team_id="team-1")
        with (
            _entitlement_fault_globals(),
            patch.object(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(side_effect=self._writer_down)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_agent_group_fault_denies_rather_than_shedding_the_agents_own_allowlist(
        self, rust_auth_stores: RustAuthStores
    ):
        auth = _key_auth_reaching("srv", agent_id="agent-1")
        agent = MagicMock(access_group_ids=["g"])
        with (
            _entitlement_fault_globals(self._agent_prisma_with_own_tools(rust_auth_stores, ["read"])),
            patch(
                "litellm.proxy.common_utils.registry_read_through.get_agent_with_read_through",
                AsyncMock(return_value=agent),
            ),
            patch("litellm.proxy.auth.auth_checks.get_access_object", AsyncMock(side_effect=self._writer_down)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_echoed_caller_team_group_tools_cap_the_agent_key(self):
        from litellm.types.agents import AgentCaller

        auth = _key_auth_reaching("srv", tools=["read", "write"], agent_id="agent-1")
        auth.agent_caller = AgentCaller(team_id="team-1")
        team = LiteLLM_TeamTable(team_id="team-1", access_group_ids=["tg"])
        groups = [_access_group("tg", ["srv"], {"srv": ["read"]})]
        with (
            _entitlement_fault_globals(),
            patch.object(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=None)),
            patch("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team)),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            capped = await MCPRequestHandler.apply_agent_caller_tool_ceiling(["read", "write"], "srv", auth)
        assert sorted(capped) == ["read"]

    @staticmethod
    def _agent_prisma_with_own_tools(stores: RustAuthStores, tools: Sequence[str]) -> MagicMock:
        stores.object_permission.reader["op-agent"] = LiteLLM_ObjectPermissionTable(
            object_permission_id="op-agent", mcp_servers=["srv"], mcp_tool_permissions={"srv": tools}
        )
        return _agent_prisma(object_permission_id="op-agent")

    async def test_agent_group_ceiling_caps_the_agents_own_tools(self, rust_auth_stores: RustAuthStores):
        auth = _key_auth_reaching("srv", agent_id="agent-1")
        groups = [_access_group("g", ["srv"], {"srv": ["read"]})]
        agent = MagicMock(access_group_ids=["g"])
        with (
            _entitlement_fault_globals(self._agent_prisma_with_own_tools(rust_auth_stores, ["read", "write"])),
            patch(
                "litellm.proxy.common_utils.registry_read_through.get_agent_with_read_through",
                AsyncMock(return_value=agent),
            ),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]

    async def test_agent_group_tools_outside_the_agents_own_grant_are_denied(self, rust_auth_stores: RustAuthStores):
        auth = _key_auth_reaching("srv", agent_id="agent-1")
        groups = [_access_group("g", ["srv"], {"srv": ["write"]})]
        agent = MagicMock(access_group_ids=["g"])
        with (
            _entitlement_fault_globals(self._agent_prisma_with_own_tools(rust_auth_stores, ["read"])),
            patch(
                "litellm.proxy.common_utils.registry_read_through.get_agent_with_read_through",
                AsyncMock(return_value=agent),
            ),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups)),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_unreadable_agent_group_denies_the_server_tools(self):
        auth = _key_auth_reaching("srv", agent_id="agent-1")
        agent = MagicMock(access_group_ids=["g"])
        with (
            _entitlement_fault_globals(_agent_prisma()),
            patch(
                "litellm.proxy.common_utils.registry_read_through.get_agent_with_read_through",
                AsyncMock(return_value=agent),
            ),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader([], unreadable={"g"})),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == []

    async def test_nonexistent_agent_group_leaves_the_real_groups_tools_alone(self):
        auth = _key_auth_reaching("srv", agent_id="agent-1")
        agent = MagicMock(access_group_ids=["real", "typo-group"])
        groups = [_access_group("real", ["srv"], {"srv": ["read"]})]
        with (
            _entitlement_fault_globals(_agent_prisma()),
            patch(
                "litellm.proxy.common_utils.registry_read_through.get_agent_with_read_through",
                AsyncMock(return_value=agent),
            ),
            patch("litellm.proxy.auth.auth_checks.get_access_object", self._loader(groups, missing={"typo-group"})),
        ):
            assert await MCPRequestHandler.get_allowed_tools_for_server("srv", auth) == ["read"]


class _EmptyTables:
    """Storage edge for a session credential's catalog refresh: the user row the real
    ``reload_admitted_user`` reads, and every other table (keys, MCP servers, config) empty, so the
    real ``_reload_admitted_key`` fails closed, since a session credential has no key row."""

    def __getattr__(self, table: str) -> SimpleNamespace:
        empty: Final = SimpleNamespace(
            find_unique=AsyncMock(return_value=None),
            find_first=AsyncMock(return_value=None),
            find_many=AsyncMock(return_value=[]),
            count=AsyncMock(return_value=0),
        )
        setattr(self, table, empty)
        return empty


def _session_credential_storage(stores: RustAuthStores, live_user: LiteLLM_UserTable) -> SimpleNamespace:
    stores.user.rows[live_user.user_id] = live_user.model_dump()
    tables: Final = _EmptyTables()
    return SimpleNamespace(db=tables, writer_db=tables)


@pytest.mark.asyncio
async def test_catalog_refresh_reloads_session_credential_through_its_user_and_keeps_token_grants(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    """A ``/token``-minted or ``lite login`` credential has no key row: the catalog refresh must read the live
    user policy, never the key table, and keep the team, routes and models sealed in the token."""
    from litellm.proxy import proxy_server

    database = _session_credential_storage(
        rust_auth_stores,
        LiteLLM_UserTable(user_id="session-user", organization_id="live-org", user_role="internal_user", teams=[]),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    caller = UserAPIKeyAuth(
        api_key="session-token-hash",
        user_id="session-user",
        team_id="token-team",
        org_id="stale-org",
        user_role="proxy_admin",
        models=["token-model"],
        allowed_routes=["mcp_inference_routes"],
        is_session_token=True,
    )
    caller.via_virtual_key = True
    refreshed = await MCPRequestHandler.refresh_catalog_authority(caller)
    assert rust_auth_stores.user.sign_ins
    database.writer_db.litellm_verificationtoken.find_unique.assert_not_awaited()
    assert (refreshed.object_permission, refreshed.object_permission_id) == (None, None)
    assert (refreshed.user_role, refreshed.org_id) == ("internal_user", "live-org")
    assert (refreshed.team_id, refreshed.models, refreshed.allowed_routes) == (
        "token-team",
        ["token-model"],
        ["mcp_inference_routes"],
    )
    assert refreshed.is_session_token and refreshed.requires_fresh_policy
    assert caller.org_id == "stale-org" and not caller.requires_fresh_policy


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["litellm:mcp litellm:llm", "litellm:mcp", None])
async def test_token_minted_credential_lists_tools_for_every_scope_shape(
    monkeypatch, rust_auth_stores: RustAuthStores, scope
):
    """``tools/list`` with the credential ``/token`` mints (a session token the shared auth marks
    ``via_virtual_key`` at the key-cache boundary) returns the tool list instead of the JSON-RPC
    credential error, for the combined, MCP-only and unscoped ID-JAG shapes."""
    from mcp.types import ListToolsRequest, ListToolsResult, Tool

    from litellm.proxy import proxy_server
    from litellm.proxy._types import MCPTransport
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.id_jag_grant import SubjectTokenRefusal, granted_scope
    from litellm.proxy.mcp_server.operations import GatewayOperations, prepare_context
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-session-credential-tools-list")
    granted = granted_scope(scope, mcp_resource=False)
    assert not isinstance(granted, SubjectTokenRefusal)
    user = LiteLLM_UserTable(user_id="okta-user-1", user_email="okta@example.com", user_role="internal_user")
    minted = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user, team_id="team-eng", team_alias="eng", allowed_routes=granted.allowed_routes
    )
    credential = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(minted)
    assert credential is not None and credential.is_session_token
    credential.api_key = "hash-of-" + minted[:16]
    credential.via_virtual_key = True
    server = MCPServer(
        server_id="eng-server",
        name="eng_server",
        server_name="eng_server",
        alias="eng_server",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
    )
    database = _session_credential_storage(rust_auth_stores, user)
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    tool = Tool(name="eng_server-list_repos", description="list repos", inputSchema={"type": "object"})
    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])),
        patch.object(
            operations.global_mcp_server_manager,
            "get_tools_page",
            AsyncMock(return_value=ListToolsResult(tools=[tool])),
        ),
    ):
        result = await GatewayOperations().execute(ListToolsRequest(), prepare_context(user_api_key_auth=credential))
    assert [listed.name for listed in result.tools] == ["eng_server-list_repos"]
    assert rust_auth_stores.user.sign_ins
    database.writer_db.litellm_verificationtoken.find_unique.assert_not_awaited()
    assert credential.team_id == "team-eng" and credential.allowed_routes == list(granted.allowed_routes or ())


_PERSONAL_KEY_TEAMS: Final = {
    "team-a": ("srv-a", {"srv-a": ["add"]}),
    "team-b": ("srv-b", None),
}


def _personal_key_team(team_id: str) -> LiteLLM_TeamTable:
    server_id, tool_permissions = _PERSONAL_KEY_TEAMS[team_id]
    return LiteLLM_TeamTable(
        team_id=team_id,
        object_permission_id=f"perm-{team_id}",
        organization_id=f"org-{team_id}",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id=f"perm-{team_id}",
            mcp_servers=[server_id],
            mcp_tool_permissions=tool_permissions,
        ),
    )


def _personal_key_team_granting_tools(team_id: str, tools: tuple[str, ...]) -> LiteLLM_TeamTable:
    return _personal_key_team(team_id).model_copy(
        update={
            "object_permission": LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                mcp_servers=["srv-b"],
                mcp_tool_permissions={"srv-b": list(tools)},
            )
        }
    )


@pytest.fixture
def personal_key_owner_teams(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """A personal key whose owner is on ``request.param`` teams, resolved against a registry of
    srv-a (team-a, tool ``add`` only), srv-b (team-b, every tool), srv-c (granted to no team) and
    srv-open (``allow_all_keys``, granted to no team)."""
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team(team_id)

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: False)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock())
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "_check_team_member_budget", AsyncMock(return_value=None))
    monkeypatch.setattr(
        auth_checks,
        "get_user_object",
        AsyncMock(return_value=LiteLLM_UserTable(user_id="alice", teams=list(request.param))),
    )
    for server_id in ("srv-a", "srv-b", "srv-c", "srv-open"):
        global_mcp_server_manager.registry[server_id] = MCPServer(
            server_id=server_id,
            name=server_id,
            server_name=server_id,
            url=f"https://{server_id}.example.com",
            transport=MCPTransport.http,
            allow_all_keys=server_id == "srv-open",
        )
    yield UserAPIKeyAuth(api_key="sk-personal", user_id="alice", team_id=None)
    for server_id in ("srv-a", "srv-b", "srv-c", "srv-open"):
        global_mcp_server_manager.registry.pop(server_id, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "personal_key_owner_teams, expected_servers",
    [(("team-a", "team-b"), {"srv-a", "srv-b"}), (("team-b",), {"srv-b"}), ((), set())],
    indirect=["personal_key_owner_teams"],
)
async def test_personal_key_mcp_servers_are_the_union_of_its_owner_team_grants(
    personal_key_owner_teams: UserAPIKeyAuth, expected_servers: set[str]
) -> None:
    assert set(await MCPRequestHandler.get_allowed_mcp_servers(personal_key_owner_teams)) == expected_servers


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_mcp_listing_applies_agent_caller_ceiling(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy.agent_endpoints.auth.agent_caller import agent_caller_from_headers
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPServerAccess

    auth: Final = personal_key_owner_teams.model_copy(update={"agent_id": "agent-1"})
    caller: Final = agent_caller_from_headers(
        {"x-litellm-team-id": "team-b"},
        auth,
    )
    auth_with_caller: Final = auth.model_copy(update={"agent_caller": caller})

    capped: Final = await MCPRequestHandler.get_mcp_server_access(auth_with_caller)
    uncapped: Final = await MCPRequestHandler.get_mcp_server_access(auth)

    assert capped == MCPServerAccess(server_ids=("srv-b",), scope="scoped")
    assert uncapped == MCPServerAccess(server_ids=("srv-a", "srv-b"), scope="scoped")


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", UI_TEAM_ID)], indirect=True)
async def test_personal_key_ui_team_does_not_expand_mcp_access(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if team_id == UI_TEAM_ID:
            return LiteLLM_TeamTable(team_id=team_id)
        return _personal_key_team(team_id)

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    assert await MCPRequestHandler.get_allowed_mcp_servers(personal_key_owner_teams) == ["srv-a"]
    assert (await MCPRequestHandler.get_mcp_server_access(personal_key_owner_teams)).scope == "scoped"
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-c", personal_key_owner_teams) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_tool_call_bills_granting_team(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.models.budget import LiteLLM_BudgetTable
    from litellm.models.team_membership import LiteLLM_TeamMembership
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.utils import MCP_TOOL_PREFIX_SEPARATOR, get_server_prefix

    team_membership: Final = LiteLLM_TeamMembership(
        user_id=personal_key_owner_teams.user_id,
        team_id="team-a",
        litellm_budget_table=LiteLLM_BudgetTable(rpm_limit=3),
    )

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        team: Final = _personal_key_team_granting_tools(team_id, ("divide",) if team_id == "team-a" else ("multiply",))
        return team.model_copy(
            update={
                "metadata": {"guardrails": ["team-guardrail"]} if team_id == "team-b" else team.metadata,
                "rpm_limit": 7 if team_id == "team-a" else team.rpm_limit,
            }
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=team_membership))
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    server_b: Final = global_mcp_server_manager.registry["srv-b"]
    server_open: Final = global_mcp_server_manager.registry["srv-open"]
    tool_name: Final = f"{get_server_prefix(server_b)}{MCP_TOOL_PREFIX_SEPARATOR}multiply"
    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server_b):
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(personal_key_owner_teams, tool_name)
    assert billed is not personal_key_owner_teams
    assert (billed.team_id, billed.org_id) == ("team-b", "org-team-b")
    assert billed.team_metadata == {"guardrails": ["team-guardrail"]}
    assert personal_key_owner_teams.team_id is None

    team_a_tool_name: Final = f"{get_server_prefix(server_b)}{MCP_TOOL_PREFIX_SEPARATOR}divide"
    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server_b):
        team_a_billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            personal_key_owner_teams, team_a_tool_name
        )
    assert team_a_billed.team_id == "team-a"
    assert team_a_billed.team_rpm_limit == 7
    assert team_a_billed.team_member_rpm_limit == 3

    open_tool_name: Final = f"{get_server_prefix(server_open)}{MCP_TOOL_PREFIX_SEPARATOR}tool"
    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server_open):
        unbilled: Final = await MCPRequestHandler.billing_auth_for_tool_call(personal_key_owner_teams, open_tool_name)
    assert unbilled is personal_key_owner_teams


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_org_id,team_org_id,expected_org_id",
    [("org-1", None, "org-1"), (None, "org-2", "org-2")],
)
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_mcp_billing_preserves_key_organization(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
    key_org_id: str | None,
    team_org_id: str | None,
    expected_org_id: str,
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.utils import MCP_TOOL_PREFIX_SEPARATOR, get_server_prefix

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=team_org_id,
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                mcp_servers=["srv-a"],
                mcp_tool_permissions={"srv-a": ["add"]},
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    auth: Final = personal_key_owner_teams.model_copy(update={"org_id": key_org_id})
    server: Final = global_mcp_server_manager.registry["srv-a"]
    tool_name: Final = f"{get_server_prefix(server)}{MCP_TOOL_PREFIX_SEPARATOR}add"

    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server):
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(auth, tool_name)

    assert billed.team_id == "team-a"
    assert billed.org_id == expected_org_id


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_display_name_billing_uses_original_tool_grant(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    server: Final = global_mcp_server_manager.registry["srv-a"].model_copy(
        update={
            "name": "math_a",
            "server_name": "math_a",
            "tool_name_to_display_name": {"add": "Add Numbers"},
        }
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, "srv-a", server)
    monkeypatch.setitem(global_mcp_server_manager.tool_name_to_mcp_server_name_mapping, "math_a-add", "math_a")
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))

    billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        personal_key_owner_teams,
        tool_name="Add Numbers",
    )

    assert billed.team_id == "team-a"


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_display_name_billing_uses_allowed_servers(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    hidden_server: Final = MCPServer(
        server_id="srv_hidden",
        name="srv_hidden",
        server_name="srv_hidden",
        transport=MCPTransport.http,
        tool_name_to_display_name={"foo": "Shared"},
    )
    allowed_server: Final = MCPServer(
        server_id="srv_a",
        name="srv_a",
        server_name="srv_a",
        transport=MCPTransport.http,
        tool_name_to_display_name={"bar": "Shared"},
    )

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team(team_id).model_copy(
            update={
                "object_permission": LiteLLM_ObjectPermissionTable(
                    object_permission_id=f"perm-{team_id}",
                    mcp_servers=["srv_a"],
                    mcp_tool_permissions={"srv_a": ["bar"]},
                )
            }
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setitem(global_mcp_server_manager.registry, hidden_server.server_id, hidden_server)
    monkeypatch.setitem(global_mcp_server_manager.registry, allowed_server.server_id, allowed_server)

    billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        personal_key_owner_teams,
        tool_name="Shared",
    )

    assert billed.team_id == "team-a"


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_tool_call_bills_lowest_team_when_both_allow(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.utils import MCP_TOOL_PREFIX_SEPARATOR, get_server_prefix

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team_granting_tools(team_id, ("multiply",))

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    server_b: Final = global_mcp_server_manager.registry["srv-b"]
    tool_name: Final = f"{get_server_prefix(server_b)}{MCP_TOOL_PREFIX_SEPARATOR}multiply"
    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server_b):
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(personal_key_owner_teams, tool_name)
    assert (billed.team_id, billed.org_id) == ("team-a", "org-team-a")


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_attribution_preserves_hyphenated_native_tool_names(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team_granting_tools(
            team_id, ("math-divide",) if team_id == "team-a" else ("math-multiply",)
        ).model_copy(update={"metadata": {"mcp_rpm_limit": {"srv-b": 3 if team_id == "team-b" else 9}}})

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    server: Final = global_mcp_server_manager.registry["srv-b"].model_copy(update={"alias": "math"})
    with (
        patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server),
        patch.object(global_mcp_server_manager, "get_mcp_server_by_id", return_value=server),
    ):
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            personal_key_owner_teams, "math-math-multiply"
        )
    assert (billed.team_id, billed.org_id) == ("team-b", "org-team-b")
    assert personal_key_owner_teams.team_id is None
    assert await MCPRequestHandler.personal_key_team_rpm_limits(personal_key_owner_teams, server, "math-multiply") == {
        "team-b": {"srv-b": 3}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_guardrail_auth_preserves_native_tool_name_matching_server_alias(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team_granting_tools(team_id, ("math-multiply",) if team_id == "team-b" else ("other",))

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    server: Final = global_mcp_server_manager.registry["srv-b"].model_copy(update={"alias": "math"})

    billed: Final = await MCPRequestHandler.guardrail_auth_for_call(
        None,
        personal_key_owner_teams,
        server,
        "math-multiply",
        allowed_mcp_servers=[server],
    )

    assert billed is not None
    assert billed.team_id == "team-b"


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_mcp_billing_inherits_adopted_organization_limits(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.models.budget import LiteLLM_BudgetTable
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    organization: Final = LiteLLM_OrganizationTable(
        organization_id="org-1",
        organization_alias="org-one",
        budget_id="budget-1",
        created_by="test",
        updated_by="test",
        metadata={"k": "v"},
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=100, rpm_limit=5, tpm_limit=50),
    )

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team_granting_tools(team_id, ("divide",)).model_copy(update={"organization_id": "org-1"})

    org_loader: Final = AsyncMock(return_value=organization)
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object_for_request", org_loader)
    server: Final = global_mcp_server_manager.registry["srv-b"]
    tool_name: Final = "srv-b-divide"

    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server):
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(personal_key_owner_teams, tool_name)

    assert (
        billed.org_id,
        billed.organization_rpm_limit,
        billed.organization_tpm_limit,
        billed.organization_metadata,
    ) == ("org-1", 5, 50, {"k": "v"})
    assert billed.organization_max_budget == 100
    assert (
        personal_key_owner_teams.org_id,
        personal_key_owner_teams.organization_rpm_limit,
        personal_key_owner_teams.organization_tpm_limit,
        personal_key_owner_teams.organization_metadata,
    ) == (None, None, None, None)
    org_loader.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_mcp_billing_keeps_key_organization_limits(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.models.budget import LiteLLM_BudgetTable
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    organization: Final = LiteLLM_OrganizationTable(
        organization_id="org-1",
        budget_id="budget-1",
        created_by="test",
        updated_by="test",
        litellm_budget_table=LiteLLM_BudgetTable(rpm_limit=5),
    )

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team_granting_tools(team_id, ("divide",)).model_copy(update={"organization_id": "org-1"})

    org_loader: Final = AsyncMock(return_value=organization)
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object_for_request", org_loader)
    auth: Final = personal_key_owner_teams.model_copy(update={"org_id": "org-k", "organization_rpm_limit": 9})
    server: Final = global_mcp_server_manager.registry["srv-b"]

    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server):
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(auth, "srv-b-divide")

    assert (billed.org_id, billed.organization_rpm_limit) == ("org-k", 9)
    org_loader.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_mcp_billing_keeps_team_controls_when_org_lookup_fails(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team_granting_tools(team_id, ("divide",)).model_copy(
            update={
                "organization_id": "org-1",
                "rpm_limit": 5,
                "max_budget": 40,
                "metadata": {"team_private": True},
            }
        )

    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    org_loader: Final = AsyncMock(side_effect=RuntimeError("org lookup failed"))
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object_for_request", org_loader)
    server: Final = global_mcp_server_manager.registry["srv-b"]

    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server):
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            personal_key_owner_teams,
            "srv-b-divide",
            scoped_server=server,
            native_tool_name="divide",
            allowed_mcp_servers=[server],
        )

    assert billed is not personal_key_owner_teams
    assert billed.team_id == "team-a"
    assert billed.team_rpm_limit == 5
    assert billed.team_metadata == {"team_private": True}
    assert billed.team_max_budget == 40
    assert billed.org_id == "org-1"
    assert personal_key_owner_teams.team_id is None
    assert personal_key_owner_teams.team_rpm_limit is None
    org_loader.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_mcp_billing_keeps_team_id_when_membership_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team_granting_tools(team_id, ("divide",))

    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    membership_loader: Final = AsyncMock(side_effect=RuntimeError("membership lookup failed"))
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(
        auth_checks,
        "get_team_membership",
        membership_loader,
    )
    server: Final = global_mcp_server_manager.registry["srv-b"]

    billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        personal_key_owner_teams,
        "srv-b-divide",
        scoped_server=server,
        native_tool_name="divide",
        allowed_mcp_servers=[server],
    )

    membership_loader.assert_awaited_once()
    assert billed is not personal_key_owner_teams
    assert billed.team_id == "team-a"
    assert billed.org_id == "org-team-a"
    assert personal_key_owner_teams.team_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requires_fresh_policy, expected_team_rpm, expected_member_rpm, expected_metadata",
    [
        pytest.param(False, 2, 3, {"policy_source": "cache"}, id="default-uses-cache"),
        pytest.param(True, 7, 8, {"policy_source": "database"}, id="strict-uses-database"),
    ],
)
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_mcp_billing_uses_fresh_team_and_membership_for_strict_policy(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
    requires_fresh_policy: bool,
    expected_team_rpm: int,
    expected_member_rpm: int,
    expected_metadata: dict[str, str],
) -> None:
    from litellm.models.budget import LiteLLM_BudgetTable
    from litellm.models.team_membership import LiteLLM_TeamMembership
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **kwargs: object) -> LiteLLM_TeamTable:
        database_value: Final = bool(kwargs.get("check_db_only"))
        return _personal_key_team_granting_tools(team_id, ("divide",)).model_copy(
            update={
                "organization_id": None,
                "rpm_limit": 7 if database_value else 2,
                "metadata": {"policy_source": "database" if database_value else "cache"},
            }
        )

    async def _get_team_membership(user_id: str, team_id: str, **kwargs: object) -> LiteLLM_TeamMembership:
        database_value: Final = bool(kwargs.get("check_db_only"))
        return LiteLLM_TeamMembership(
            user_id=user_id,
            team_id=team_id,
            litellm_budget_table=LiteLLM_BudgetTable(rpm_limit=8 if database_value else 3),
        )

    team_loader: Final = AsyncMock(side_effect=_get_team_object)
    membership_loader: Final = AsyncMock(side_effect=_get_team_membership)
    monkeypatch.setattr(auth_checks, "get_team_object", team_loader)
    monkeypatch.setattr(auth_checks, "get_team_membership", membership_loader)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    auth: Final = personal_key_owner_teams.model_copy(update={"requires_fresh_policy": requires_fresh_policy})
    server: Final = global_mcp_server_manager.registry["srv-b"]

    with patch.object(global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server):
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            auth,
            "srv-b-divide",
            scoped_server=server,
            native_tool_name="divide",
            allowed_mcp_servers=[server],
        )

    assert (billed.team_rpm_limit, billed.team_member_rpm_limit, billed.team_metadata) == (
        expected_team_rpm,
        expected_member_rpm,
        expected_metadata,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_team_mcp_rpm_limit_charges_granting_team(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.hooks.parallel_request_limiter_v3 import (
        PROXY_MaxParallelRequestsHandler_v3,
        _mcp_scope,
        run_scoped,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        team: Final = _personal_key_team_granting_tools(team_id, ("divide",) if team_id == "team-a" else ("multiply",))
        return team.model_copy(
            update={
                "metadata": (
                    {"mcp_rpm_limit": {"srv-b": 3, "srv-a": 9}}
                    if team_id == "team-b"
                    else {"mcp_rpm_limit": {"srv-b": 9}}
                )
            }
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    server_b: Final = global_mcp_server_manager.registry["srv-b"]
    limits: Final = await MCPRequestHandler.personal_key_team_rpm_limits(personal_key_owner_teams, server_b, "multiply")
    assert limits == {"team-b": {"srv-b": 3}}

    stamped: Final = personal_key_owner_teams.model_copy(update={"mcp_source_team_rpm_limits": limits})
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(DualCache()))
    scoped: Final = await run_scoped(
        limiter, stamped, {}, {"kind": "mcp", **_mcp_scope(stamped, server_b)}, {"kind": "build"}, lookups=False
    )
    descriptors: Final = [d for d in scoped.descriptors if d["key"] == "mcp_per_team"]
    assert len(descriptors) == 1
    assert descriptors[0]["key"] == "mcp_per_team"
    assert descriptors[0]["value"] == f"team-b:{server_b.name}"
    assert descriptors[0]["rate_limit"]["requests_per_unit"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_over_budget_team_grants_no_mcp_access(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        team: Final = _personal_key_team(team_id)
        return team.model_copy(update={"max_budget": 1, "spend": 5}) if team_id == "team-b" else team

    async def _spend_from_fallback(*, fallback_spend: float, **_: object) -> float:
        return fallback_spend

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "get_current_spend", _spend_from_fallback)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "budget_alerts", AsyncMock())
    assert await MCPRequestHandler.get_allowed_mcp_servers(personal_key_owner_teams) == ["srv-a"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-b", personal_key_owner_teams) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_mcp_tools_follow_the_rule_of_the_team_granting_the_server(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", personal_key_owner_teams) == ["add"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-b", personal_key_owner_teams) is None
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-c", personal_key_owner_teams) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [()], indirect=True)
async def test_personal_key_without_teams_reaches_no_mcp_tool(personal_key_owner_teams: UserAPIKeyAuth) -> None:
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", personal_key_owner_teams) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_mcp_access_is_unchanged_when_flag_off(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)
    assert await MCPRequestHandler.get_allowed_mcp_servers(personal_key_owner_teams) == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", personal_key_owner_teams) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_team_key_mcp_access_ignores_its_owner_other_teams(personal_key_owner_teams: UserAPIKeyAuth) -> None:
    from litellm.proxy.auth import auth_checks

    team_key: Final = personal_key_owner_teams.model_copy(update={"team_id": "team-b"})
    assert await MCPRequestHandler.get_allowed_mcp_servers(team_key) == ["srv-b"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", team_key) is None
    auth_checks.get_user_object.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [(), ("team-a",)], indirect=True)
async def test_personal_key_keeps_its_own_tool_rule_on_an_allow_all_server(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-open", personal_key_owner_teams) is None
    scoped_key: Final = personal_key_owner_teams.model_copy(
        update={
            "object_permission": LiteLLM_ObjectPermissionTable(
                object_permission_id="perm-key", mcp_tool_permissions={"srv-open": ["add"]}
            )
        }
    )
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-open", scoped_key) == ["add"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-c", scoped_key) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_mcp_tools_are_denied_when_a_granting_team_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    """team-b grants srv-b, but the tool-rule read behind the source pinned to team-b fails. The fault
    must deny the server's tools, not become the allow-all ``None`` of a team without a tool rule."""

    from litellm.proxy.auth import auth_checks

    team_object_reads: Final = AsyncMock()

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        team_b_reads: Final = tuple(
            call for call in team_object_reads.await_args_list if call.kwargs.get("team_id") == "team-b"
        )
        if team_id == "team-b" and len(team_b_reads) == 3:
            raise RuntimeError("connection reset by peer")
        return _personal_key_team(team_id)

    team_object_reads.side_effect = _get_team_object
    monkeypatch.setattr(auth_checks, "get_team_object", team_object_reads)
    srv_b_tools: Final = await MCPRequestHandler.get_allowed_tools_for_server("srv-b", personal_key_owner_teams)
    team_b_reads: Final = tuple(
        call for call in team_object_reads.await_args_list if call.kwargs.get("team_id") == "team-b"
    )
    assert len(team_b_reads) == 3
    assert srv_b_tools == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", personal_key_owner_teams) == ["add"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "personal_key_owner_teams, key_org, expected_orgs",
    [
        (("team-a", "team-b"), None, ("org-team-a", "org-team-b")),
        (("team-a", "team-b"), "org-team-a", ("org-team-a",)),
        (("team-a", "team-b"), "org-key", ()),
    ],
    indirect=["personal_key_owner_teams"],
)
async def test_personal_key_sources_keep_the_key_own_org_scope(
    personal_key_owner_teams: UserAPIKeyAuth, key_org: str | None, expected_orgs: tuple[str, ...]
) -> None:
    """A key without an org takes each team's org. A key issued under an org keeps it and only its own org's
    teams become sources, a team of another org grants nothing, so neither org ceiling is dropped."""
    key: Final = personal_key_owner_teams.model_copy(update={"org_id": key_org})
    sources: Final = await MCPRequestHandler.personal_key_team_sources(key)
    assert tuple(source.org_id for source in sources) == expected_orgs


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_unreadable_team_permission_is_not_a_server_or_billing_source(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPServerAccess

    async def _unreadable_team(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(
            team_id=team_id,
            organization_id="org-team-a",
            object_permission_id="permission-that-cannot-be-loaded",
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _unreadable_team)

    assert await MCPRequestHandler.personal_key_team_sources(personal_key_owner_teams) == ()
    assert await MCPRequestHandler.resolve_personal_key_team_servers(personal_key_owner_teams) == MCPServerAccess(
        server_ids=(), scope="scoped"
    )
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", personal_key_owner_teams) == []
    assert await MCPRequestHandler.personal_key_attributing_source(personal_key_owner_teams, "srv-a", "add") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_team_server_access_group_read_fault_stays_scoped(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPServerAccess

    async def _team_with_access_group(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(team_id=team_id, access_group_ids=["unreadable-group"])

    monkeypatch.setattr(auth_checks, "get_team_object", _team_with_access_group)
    get_access_object: Final = AsyncMock(side_effect=RuntimeError("access group read failed"))
    monkeypatch.setattr(auth_checks, "get_access_object", get_access_object)

    team_grants: Final = await MCPRequestHandler.personal_key_team_server_grants(personal_key_owner_teams)
    assert len(team_grants) == 1
    assert team_grants[0][1] == MCPServerAccess(server_ids=(), scope="scoped")
    assert await MCPRequestHandler.resolve_personal_key_team_servers(personal_key_owner_teams) == MCPServerAccess(
        server_ids=(), scope="scoped"
    )
    get_access_object.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_scoped_bare_tool_name_bills_granting_team(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team(team_id).model_copy(
            update={
                "object_permission": LiteLLM_ObjectPermissionTable(
                    object_permission_id=f"perm-{team_id}",
                    mcp_servers=["srv-a"],
                    mcp_tool_permissions={"srv-a": ["add"]},
                )
            }
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: False)

    async with global_mcp_server_manager.catalog.operation():
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            personal_key_owner_teams,
            tool_name="add",
            mcp_servers=("srv-a",),
        )
        unscoped: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            personal_key_owner_teams,
            tool_name="add",
        )

    assert billed.team_id == "team-a"
    assert unscoped is personal_key_owner_teams


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_personal_key_prefixed_tool_billing_resolves_server_without_loaded_tools(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server: Final = MCPServer(
        server_id="math_a",
        name="math_a",
        server_name="math_a",
        transport=MCPTransport.http,
    )

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team(team_id).model_copy(
            update={
                "object_permission": LiteLLM_ObjectPermissionTable(
                    object_permission_id=f"perm-{team_id}",
                    mcp_servers=["math_a"],
                    mcp_tool_permissions={"math_a": ["add"]},
                )
            }
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: False)
    monkeypatch.setitem(global_mcp_server_manager.registry, server.server_id, server)

    assert global_mcp_server_manager.tool_name_to_mcp_server_name_mapping == {}

    billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        personal_key_owner_teams,
        tool_name="math_a-add",
    )
    unknown_prefix: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        personal_key_owner_teams,
        tool_name="unknown-add",
    )

    assert billed.team_id == "team-a"
    assert unknown_prefix is personal_key_owner_teams


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_scoped_tool_billing_prefers_scoped_server(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        server_id: Final = "srv-a" if team_id == "team-a" else "srv-b"
        return LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=f"org-{team_id}",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                mcp_servers=[server_id],
                mcp_tool_permissions={server_id: ["search"]},
            ),
        )

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: False)
    monkeypatch.setitem(global_mcp_server_manager.tool_name_to_mcp_server_name_mapping, "search", "srv-a")

    billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        personal_key_owner_teams,
        tool_name="search",
        mcp_servers=("srv-b",),
    )

    assert billed.team_id == "team-b"


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [()], indirect=True)
async def test_admin_view_personal_key_keeps_its_own_tools_on_every_server(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    """The admin-view role lists every registry server for a personal key, so its tools resolve from the
    key's own rules (none here, so unrestricted) instead of being denied for lack of a team grant."""
    from litellm.proxy._types import LitellmUserRoles

    viewer: Final = personal_key_owner_teams.model_copy(update={"user_role": LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY})
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-c", viewer) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_keyless_grant_source_of_the_owner_does_not_inherit_its_teams(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    """A source auth of an admitted subject has the owner's user_id, no team and no api_key. It must
    resolve as the plain caller it is, or a token scoped to one team reaches every team's servers."""
    source: Final = UserAPIKeyAuth(user_id=personal_key_owner_teams.user_id, team_id=None)
    assert await MCPRequestHandler.get_allowed_mcp_servers(source) == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", source) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
async def test_personal_key_mcp_access_is_denied_when_owner_teams_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(auth_checks, "personal_key_owner_teams", AsyncMock(side_effect=RuntimeError("db down")))
    assert await MCPRequestHandler.get_allowed_mcp_servers(personal_key_owner_teams) == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", personal_key_owner_teams) == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-open", personal_key_owner_teams) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
@pytest.mark.parametrize(
    "owner_role",
    [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY],
    ids=["proxy_admin", "proxy_admin_viewer"],
)
@pytest.mark.parametrize(
    ("key_team_id", "expected_servers"),
    [("team-a", {"srv-a", "srv-open"}), ("team-without-mcp", {"srv-open"})],
    ids=["team_grants_one_server", "team_grants_no_server"],
)
@pytest.mark.parametrize(
    "credential_shape",
    [{"is_session_token": False}, {"is_session_token": True}, {"api_key": None, "jwt_claims": {"sub": "admin"}}],
    ids=["virtual_key", "cli_session", "jwt"],
)
async def test_admin_owned_team_key_reaches_only_its_team_mcp_servers(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
    owner_role: LitellmUserRoles,
    key_team_id: str,
    expected_servers: set[str],
    credential_shape: dict[str, object],
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return _personal_key_team(team_id) if team_id in _PERSONAL_KEY_TEAMS else LiteLLM_TeamTable(team_id=team_id)

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    team_key: Final = personal_key_owner_teams.model_copy(
        update={"team_id": key_team_id, "user_role": owner_role, **credential_shape}
    )

    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID

    assert set(await global_mcp_server_manager.get_allowed_mcp_servers(team_key)) == expected_servers | {
        ARTIFACTS_MCP_ID
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_admin_dashboard_session_keeps_the_whole_mcp_registry(
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    dashboard_session: Final = personal_key_owner_teams.model_copy(
        update={"team_id": UI_TEAM_ID, "user_role": LitellmUserRoles.PROXY_ADMIN}
    )

    assert set(await global_mcp_server_manager.get_allowed_mcp_servers(dashboard_session)) == set(
        global_mcp_server_manager.get_registry()
    )


def _passthrough_server(name: str, *, auth_type: str = "true_passthrough", dcr_bridge: bool = False) -> MCPServer:
    from litellm.types.mcp import MCPAuth

    return MCPServer(
        server_id=f"{name}-id",
        name=name,
        url=f"https://mcp.example/{name}",
        transport="http",
        auth_type=MCPAuth(auth_type),
        dcr_bridge=dcr_bridge,
        available_on_public_internet=True,
    )


def _mcp_http_scope(path: str, headers: list[tuple[bytes, bytes]]) -> dict[str, object]:
    return {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": headers,
        "client": ("127.0.0.1", 12345),
    }


def _auth_header_value(token: str) -> str:
    return " ".join(("Bearer", token))


@pytest.mark.asyncio
async def test_passthrough_team_header_ignored_when_flag_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    server: Final = _passthrough_server("network")
    upstream_auth: Final = _auth_header_value("upstream-token")
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setitem(global_mcp_server_manager.registry, server.server_id, server)

    auth, _, _, _, oauth_headers, _ = await MCPRequestHandler.process_mcp_request(
        _mcp_http_scope(
            "/mcp/network",
            [(b"authorization", upstream_auth.encode()), (b"x-litellm-team-id", b"network-team")],
        )
    )

    assert auth.team_id is None
    assert auth.mcp_passthrough_team_id is None
    assert oauth_headers == {"Authorization": upstream_auth}
    metadata: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(auth)
    assert metadata["user_api_key_team_id"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "extra_headers", "servers"),
    [
        ("/mcp/network", (), (_passthrough_server("network"),)),
        (
            "/mcp",
            ((b"x-mcp-servers", b"net-a,net-b"),),
            (_passthrough_server("net-a"), _passthrough_server("net-b")),
        ),
        (
            "/mcp/delegated",
            (),
            (_passthrough_server("delegated", auth_type="oauth_delegate", dcr_bridge=True),),
        ),
    ],
)
async def test_passthrough_team_header_plumbs_to_spend_metadata_when_flag_enabled(
    path: str,
    extra_headers: tuple[tuple[bytes, bytes], ...],
    servers: tuple[MCPServer, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_passthrough_trust_team_header": True})
    for server in servers:
        monkeypatch.setitem(global_mcp_server_manager.registry, server.server_id, server)

    is_all_passthrough: Final = all(s.is_true_passthrough for s in servers)
    upstream_auth: Final = _auth_header_value("upstream-token")
    auth_headers: Final[tuple[tuple[bytes, bytes], ...]] = (
        ((b"authorization", upstream_auth.encode()),) if is_all_passthrough else ()
    )
    headers: Final[list[tuple[bytes, bytes]]] = [
        (b"x-litellm-team-id", b"  network-team  "),
        *extra_headers,
        *auth_headers,
    ]

    auth, _, _, _, oauth_headers, _ = await MCPRequestHandler.process_mcp_request(_mcp_http_scope(path, headers))

    assert auth.team_id is None
    assert auth.mcp_passthrough_team_id == "network-team"
    if is_all_passthrough:
        assert oauth_headers == {"Authorization": upstream_auth}
    metadata: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(auth)
    assert metadata["user_api_key_team_id"] == "network-team"


@pytest.mark.asyncio
async def test_passthrough_team_header_does_not_override_authenticated_team_or_apply_to_non_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    passthrough: Final = _passthrough_server("network")
    static_server: Final = _passthrough_server("static", auth_type="bearer_token")
    gateway_auth: Final = _auth_header_value("fake-key").encode()
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_passthrough_trust_team_header": True})
    monkeypatch.setitem(global_mcp_server_manager.registry, passthrough.server_id, passthrough)
    monkeypatch.setitem(global_mcp_server_manager.registry, static_server.server_id, static_server)
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
        AsyncMock(return_value=UserAPIKeyAuth(api_key="fake-key", team_id="real-team")),
    )

    key_auth, *_ = await MCPRequestHandler.process_mcp_request(
        _mcp_http_scope(
            "/mcp/network",
            [(b"x-litellm-api-key", gateway_auth), (b"x-litellm-team-id", b"spoofed-team")],
        )
    )
    assert key_auth.team_id == "real-team"
    assert key_auth.mcp_passthrough_team_id is None

    monkeypatch.setattr(
        "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
        AsyncMock(return_value=UserAPIKeyAuth(api_key="fake-key")),
    )
    non_pt_auth, *_ = await MCPRequestHandler.process_mcp_request(
        _mcp_http_scope(
            "/mcp/static",
            [(b"x-litellm-api-key", gateway_auth), (b"x-litellm-team-id", b"spoofed-team")],
        )
    )
    assert non_pt_auth.mcp_passthrough_team_id is None

    blank_auth, *_ = await MCPRequestHandler.process_mcp_request(
        _mcp_http_scope("/mcp/network", [(b"x-litellm-team-id", b"   ")])
    )
    assert blank_auth.mcp_passthrough_team_id is None

    dup_auth, *_ = await MCPRequestHandler.process_mcp_request(
        _mcp_http_scope(
            "/mcp/network",
            [(b"x-litellm-team-id", b"team-a"), (b"x-litellm-team-id", b"team-b")],
        )
    )
    assert dup_auth.mcp_passthrough_team_id == "team-b"

    forged: Final = UserAPIKeyAuth.model_validate({"mcp_passthrough_team_id": "forged-team"})
    assert forged.mcp_passthrough_team_id is None


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("550e8400-e29b-41d4-a716-446655440000", "550e8400-e29b-41d4-a716-446655440000"),
        ("  att.network_team-01  ", "att.network_team-01"),
        ("a" * 255, "a" * 255),
        ("a" * 256, None),
        ("team:window:2026-12-08", None),
        ("team with space", None),
        ("-leading-dash", None),
        (".leading-dot", None),
        ("team/slash", None),
        ("team\nnewline", None),
        ("team-\u00e9", None),
        ("", None),
        ("   ", None),
    ],
)
def test_passthrough_team_header_allowlist_and_length_bounds(raw_value: str, expected: str | None) -> None:
    assert MCPRequestHandler.parse_trusted_passthrough_team_id({"x-litellm-team-id": raw_value}) == expected


_NO_SERVERS: Final = SpecialMCPServerNames.no_mcp_servers.value


@pytest.mark.asyncio
async def test_a_holder_that_opts_out_of_mcp_reaches_no_open_server(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    open_server: Final = MCPServer(
        server_id="open-srv",
        name="open-srv",
        url="https://open.example/mcp",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, "open-srv", open_server)
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-none", mcp_servers=[_NO_SERVERS])

    assert await MCPRequestHandler.grant_reach(perm) == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("direct", "tools", "expected"),
    [
        pytest.param(["alpha"], [], ["alpha"], id="empty-keeps-direct-server"),
        pytest.param(["other"], [], [], id="team-still-limits-direct-server"),
        pytest.param(["alpha"], [{"server_id": "beta", "tool_name": "read"}], ["alpha", "beta"], id="union"),
    ],
)
async def test_grant_check_preserves_the_keys_own_servers_beside_a_readable_toolset(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    direct: list[str],
    tools: list[dict[str, str]],
    expected: list[str],
) -> None:
    from litellm.proxy import proxy_server
    from litellm.types.mcp_server.mcp_toolset import MCPToolset

    monkeypatch.setattr(proxy_server, "mcp_state_cache", DualCache())
    toolset: Final = MCPToolset.model_validate({"toolset_id": "ts", "toolset_name": "selection", "tools": tools})
    db: Final = SimpleNamespace(litellm_mcptoolsettable=SimpleNamespace(find_many=AsyncMock(return_value=[toolset])))
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db, writer_db=db))
    team: Final = LiteLLM_ObjectPermissionTable(object_permission_id="team-policy", mcp_servers=["alpha", "beta"])
    rust_auth_stores.team.rows["tools-team"] = LiteLLM_TeamTable(team_id="tools-team", object_permission=team)
    key: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="key-policy", mcp_servers=direct, mcp_toolsets=["ts"]
    )
    caller: Final = UserAPIKeyAuth(team_id="tools-team", object_permission=key)
    runtime: Final = await MCPRequestHandler.get_mcp_server_access(caller)
    grant: Final = await MCPRequestHandler.get_mcp_server_access(
        caller.model_copy(update={"requires_fresh_policy": True}),
        require_readable_team_policy=True,
        require_readable_ceilings=True,
    )

    assert sorted(runtime.server_ids) == sorted(grant.server_ids) == expected
    assert runtime.scope == grant.scope == "scoped"


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["empty-only", "missing", "partial", "unreadable", "no-database"])
async def test_grant_check_rejects_an_empty_only_or_unreadable_key_toolset(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    from litellm.proxy import proxy_server
    from litellm.types.mcp_server.mcp_toolset import MCPToolset

    monkeypatch.setattr(proxy_server, "mcp_state_cache", DualCache())
    toolset: Final = MCPToolset(toolset_id="ts", toolset_name="selection", tools=[])
    find_many: Final = AsyncMock(
        return_value=[] if scenario == "missing" else [toolset],
        side_effect=RuntimeError("toolset read failed") if scenario == "unreadable" else None,
    )
    writer: Final = SimpleNamespace(litellm_mcptoolsettable=SimpleNamespace(find_many=find_many))
    prisma: Final = SimpleNamespace(writer_db=writer)
    monkeypatch.setattr(proxy_server, "prisma_client", None if scenario == "no-database" else prisma)
    key: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="key-policy",
        mcp_servers=[] if scenario == "empty-only" else ["alpha"],
        mcp_toolsets=["ts", "absent"] if scenario == "partial" else ["ts"],
    )
    caller: Final = UserAPIKeyAuth(object_permission=key).model_copy(update={"requires_fresh_policy": True})

    with pytest.raises(RuntimeError if scenario == "unreadable" else UnloadableEntitlementError):
        await MCPRequestHandler.get_mcp_server_access(
            caller, require_readable_team_policy=True, require_readable_ceilings=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("group_ids", "runtime", "strict"),
    [
        pytest.param(["present"], ["alpha", "beta"], ["alpha", "beta"], id="present"),
        pytest.param(["absent"], ["alpha"], None, id="missing"),
        pytest.param(["present", "absent"], ["alpha", "beta"], None, id="partial"),
        pytest.param(["failed"], ["alpha"], None, id="unreadable"),
    ],
)
async def test_grant_check_requires_every_key_group_even_with_direct_access(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    group_ids: list[str],
    runtime: list[str],
    strict: list[str] | None,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    rust_auth_stores.access_group.writer["present"] = LiteLLM_AccessGroupTable(
        access_group_id="present", access_group_name="present", access_mcp_server_ids=["beta"]
    )
    rust_auth_stores.access_group.writer["failed"] = RuntimeError("group unavailable")
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="policy", mcp_servers=["alpha"])
    caller: Final = UserAPIKeyAuth(object_permission=permission, access_group_ids=group_ids).model_copy(
        update={"requires_fresh_policy": True}
    )

    ordinary: Final = await MCPRequestHandler.get_mcp_server_access(caller)
    grant: Final = await MCPRequestHandler.get_mcp_server_access(
        caller, require_readable_team_policy=True, require_readable_ceilings=True
    )

    assert (ordinary.scope, sorted(ordinary.server_ids)) == ("scoped", runtime)
    assert (grant.scope, sorted(grant.server_ids)) == (("scoped", strict) if strict is not None else ("unresolved", []))


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
async def test_strict_key_group_requires_writer_without_a_fresh_policy_hint(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, offline: bool
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None if offline else MagicMock())
    rust_auth_stores.access_group.reader["group"] = LiteLLM_AccessGroupTable(
        access_group_id="group", access_group_name="group", access_mcp_server_ids=["stale"]
    )
    rust_auth_stores.access_group.writer["group"] = LiteLLM_AccessGroupTable(
        access_group_id="group", access_group_name="group", access_mcp_server_ids=["current"]
    )
    caller: Final = UserAPIKeyAuth(access_group_ids=["group"])

    grant: Final = await MCPRequestHandler.get_mcp_server_access(
        caller, require_readable_team_policy=True, require_readable_ceilings=True
    )

    assert (grant.scope, grant.server_ids) == (("unresolved", ()) if offline else ("scoped", ("current",)))


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, "tools-team"])
async def test_grant_check_only_keeps_the_independent_group_beside_an_empty_toolset(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    team_id: str | None,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.types.mcp_server.mcp_toolset import MCPToolset

    toolset: Final = MCPToolset(toolset_id="empty", toolset_name="selection", tools=[])
    db: Final = SimpleNamespace(litellm_mcptoolsettable=SimpleNamespace(find_many=AsyncMock(return_value=[toolset])))
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db, writer_db=db))
    rust_auth_stores.access_group.writer["group"] = LiteLLM_AccessGroupTable(
        access_group_id="group", access_group_name="group", access_mcp_server_ids=["beta"]
    )
    team: Final = LiteLLM_ObjectPermissionTable(object_permission_id="team-policy", mcp_servers=["alpha"])
    rust_auth_stores.team.rows["tools-team"] = LiteLLM_TeamTable(team_id="tools-team", object_permission=team)
    key: Final = LiteLLM_ObjectPermissionTable(object_permission_id="key-policy", mcp_toolsets=["empty"])
    caller: Final = UserAPIKeyAuth(team_id=team_id, object_permission=key, access_group_ids=["group"]).model_copy(
        update={"requires_fresh_policy": True}
    )

    ordinary: Final = await MCPRequestHandler.get_mcp_server_access(caller)
    grant: Final = await MCPRequestHandler.get_mcp_server_access(
        caller, require_readable_team_policy=True, require_readable_ceilings=True
    )

    assert sorted(ordinary.server_ids) == (["alpha", "beta"] if team_id else ["beta"])
    assert (grant.scope, grant.server_ids) == ("scoped", ("beta",))


@pytest.mark.asyncio
async def test_grant_check_opt_out_precedes_group_reads(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    permission: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="key-policy", mcp_servers=[SpecialMCPServerNames.no_mcp_servers.value]
    )
    caller: Final = UserAPIKeyAuth(object_permission=permission, access_group_ids=["missing"]).model_copy(
        update={"requires_fresh_policy": True}
    )
    grant: Final = await MCPRequestHandler.get_mcp_server_access(
        caller, require_readable_team_policy=True, require_readable_ceilings=True
    )
    assert (grant.scope, grant.server_ids) == ("scoped", ())
    assert rust_auth_stores.access_group.lookups == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["none", "permission", "group"])
async def test_grant_check_intersects_stable_agent_links_and_rejects_changes(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, change: str
) -> None:
    from litellm.proxy import proxy_server

    original: Final = SimpleNamespace(object_permission_id="agent-policy", access_group_ids=["group"])
    reread: Final = SimpleNamespace(
        object_permission_id=None if change == "permission" else "agent-policy",
        access_group_ids=[] if change == "group" else ["group"],
    )
    table: Final = SimpleNamespace(find_unique=AsyncMock(side_effect=[original, reread]))
    writer: Final = SimpleNamespace(litellm_agentstable=table)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=writer))
    rust_auth_stores.object_permission.writer["agent-policy"] = LiteLLM_ObjectPermissionTable(
        object_permission_id="agent-policy", mcp_servers=["alpha", "beta"]
    )
    rust_auth_stores.access_group.writer["group"] = LiteLLM_AccessGroupTable(
        access_group_id="group", access_group_name="group", access_mcp_server_ids=["beta", "gamma"]
    )
    key: Final = LiteLLM_ObjectPermissionTable(object_permission_id="key", mcp_servers=["alpha", "beta", "gamma"])
    caller: Final = UserAPIKeyAuth(object_permission=key, agent_id="agent").model_copy(
        update={"requires_fresh_policy": True}
    )

    access: Final = await MCPRequestHandler.get_mcp_server_access(
        caller, require_readable_team_policy=True, require_readable_ceilings=True
    )

    assert (access.scope, access.server_ids) == (("scoped", ("beta",)) if change == "none" else ("unresolved", ()))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("require_readable_ceilings", "expected"),
    [
        pytest.param(False, ["alpha", "beta"], id="runtime-keeps-the-cached-org"),
        pytest.param(True, ["alpha"], id="grant-check-reads-the-writer"),
    ],
)
async def test_only_a_grant_check_reads_the_org_ceiling_from_the_writer(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    require_readable_ceilings: bool,
    expected: Sequence[str],
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_OrganizationTable

    cached_org: Final = LiteLLM_OrganizationTable(
        organization_id="org-1",
        organization_alias="org-1",
        budget_id="b-1",
        models=[],
        created_by="u",
        updated_by="u",
        object_permission_id=None,
    )
    current_org: Final = cached_org.model_copy(update={"object_permission_id": "op-org"})
    table: Final = SimpleNamespace(find_unique=AsyncMock(return_value=current_org))
    db: Final = SimpleNamespace(litellm_organizationtable=table)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db, writer_db=db))
    await proxy_server.user_api_key_cache.async_set_cache(
        key=AuthObject.org("org-1"), value=cached_org, model_type=LiteLLM_OrganizationTable
    )
    monkeypatch.setitem(rust_auth_stores.organization.rows, "org-1", cached_org)
    monkeypatch.setitem(
        rust_auth_stores.object_permission.writer,
        "op-org",
        LiteLLM_ObjectPermissionTable(object_permission_id="op-org", mcp_servers=["alpha"]),
    )
    key: Final = LiteLLM_ObjectPermissionTable(object_permission_id="key", mcp_servers=["alpha", "beta"])
    fresh_caller: Final = UserAPIKeyAuth(org_id="org-1", object_permission=key).model_copy(
        update={"requires_fresh_policy": True}
    )

    access: Final = await MCPRequestHandler.get_mcp_server_access(
        fresh_caller, require_readable_ceilings=require_readable_ceilings
    )

    assert (access.scope, sorted(access.server_ids)) == ("scoped", expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_fails_closed_when_org_ceiling_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    failing_prisma: Final = MagicMock()
    failing_prisma.db.litellm_organizationtable.find_unique = AsyncMock(side_effect=RuntimeError("org db down"))
    failing_prisma.writer_db = failing_prisma.db
    monkeypatch.setattr(proxy_server, "prisma_client", failing_prisma)
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-1", mcp_servers=["tickets"])
    reach: Final = await MCPRequestHandler.grant_reach(perm, org_id="org-1")
    assert reach == frozenset()
    failing_prisma.db.litellm_organizationtable.find_unique.assert_awaited()


@pytest.mark.asyncio
async def test_grant_reach_fails_closed_when_team_org_lookup_fails(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.setitem(rust_auth_stores.team.rows, "team-1", RuntimeError("team db down"))
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-1", mcp_servers=["tickets"])
    reach: Final = await MCPRequestHandler.grant_reach(perm, team_id="team-1")
    assert reach == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("respects_scope", "expected"),
    [
        pytest.param(False, frozenset({"tickets", "open-srv"}), id="includes-allow-all-keys"),
        pytest.param(None, frozenset({"tickets", "open-srv"}), id="default-includes-allow-all-keys"),
        pytest.param(True, frozenset({"tickets"}), id="excludes-allow-all-keys-when-scoped"),
    ],
)
async def test_grant_reach_handles_allow_all_keys_open_servers(
    monkeypatch: pytest.MonkeyPatch,
    respects_scope: bool | None,
    expected: frozenset[str],
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.proxy_server import general_settings
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    open_server: Final = MCPServer(
        server_id="open-srv",
        name="open-srv",
        url="https://open.example/mcp",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, "open-srv", open_server)
    if respects_scope is None:
        monkeypatch.delitem(general_settings, "mcp_allow_all_keys_respects_mcp_scope", raising=False)
    else:
        monkeypatch.setitem(general_settings, "mcp_allow_all_keys_respects_mcp_scope", respects_scope)
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-1", mcp_servers=["tickets"])
    reach: Final = await MCPRequestHandler.grant_reach(perm)
    assert reach == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_id", "reaches_artifacts"),
    [
        pytest.param(None, False, id="holder-without-a-user"),
        pytest.param("alice", True, id="holder-with-a-user"),
    ],
)
async def test_grant_reach_follows_runtime_for_the_builtin_artifacts_server(
    monkeypatch: pytest.MonkeyPatch, user_id: str | None, reaches_artifacts: bool
) -> None:
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID, BuiltinArtifactsServer
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.proxy_server import general_settings
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    builtin: Final = BuiltinArtifactsServer(
        server_id=ARTIFACTS_MCP_ID,
        name="artifacts",
        url=None,
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    open_server: Final = MCPServer(
        server_id="open-srv",
        name="open-srv",
        url="https://open.example/mcp",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, ARTIFACTS_MCP_ID, builtin)
    monkeypatch.setitem(global_mcp_server_manager.registry, "open-srv", open_server)
    monkeypatch.setitem(general_settings, "mcp_allow_all_keys_respects_mcp_scope", False)
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-1", mcp_servers=["tickets"])

    reach: Final = await MCPRequestHandler.grant_reach(perm, user_id=user_id)

    assert reach == (
        frozenset({"tickets", "open-srv", ARTIFACTS_MCP_ID})
        if reaches_artifacts
        else frozenset({"tickets", "open-srv"})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("respects_scope", [False, True])
async def test_grant_reach_limits_unscoped_key_to_open_servers(
    monkeypatch: pytest.MonkeyPatch, respects_scope: bool
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.proxy_server import general_settings
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    open_server: Final = MCPServer(
        server_id="open-srv",
        name="open-srv",
        url="https://open.example/mcp",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, "open-srv", open_server)
    monkeypatch.setitem(general_settings, "mcp_allow_all_keys_respects_mcp_scope", respects_scope)
    unscoped: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-unscoped", mcp_servers=None)
    assert await MCPRequestHandler.grant_reach(unscoped) == frozenset({"open-srv"})
    scoped_empty: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-empty", mcp_servers=[])
    assert await MCPRequestHandler.grant_reach(scoped_empty) == (
        frozenset() if respects_scope else frozenset({"open-srv"})
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_reads_fresh_writer_policy_over_stale_reader(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.types.access_group import AccessGroupResponse

    monkeypatch.setitem(
        rust_auth_stores.access_group.reader,
        "ag-1",
        AccessGroupResponse.model_construct(
            access_group_id="ag-1",
            access_group_name="ag-1",
            access_mcp_server_ids=["stale-srv"],
        ),
    )
    monkeypatch.setitem(
        rust_auth_stores.access_group.writer,
        "ag-1",
        AccessGroupResponse.model_construct(
            access_group_id="ag-1",
            access_group_name="ag-1",
            access_mcp_server_ids=["tickets"],
        ),
    )
    fake_prisma: Final = MagicMock()
    fake_prisma.db.litellm_mcptoolsettable.find_many = AsyncMock(return_value=[])
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-fresh", mcp_servers=None)
    reach: Final = await MCPRequestHandler.grant_reach(perm, access_group_ids=("ag-1",))
    assert reach == frozenset({"tickets"})


@pytest.mark.asyncio
@pytest.mark.parametrize("respects_scope", [False, True])
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_fails_closed_when_a_key_access_group_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    respects_scope: bool,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport

    monkeypatch.setitem(rust_auth_stores.access_group.writer, "ag-1", RuntimeError("access group db down"))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    open_server: Final = MCPServer(
        server_id="open-srv",
        name="open-srv",
        url="https://open.example/mcp",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, "open-srv", open_server)
    monkeypatch.setitem(proxy_server.general_settings, "mcp_allow_all_keys_respects_mcp_scope", respects_scope)
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-groups-only", mcp_servers=None)
    reach: Final = await MCPRequestHandler.grant_reach(perm, access_group_ids=("ag-1",))
    assert reach == frozenset()
    assert rust_auth_stores.access_group.lookups == [("ag-1", True)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_fails_closed_for_personal_key_when_org_ceiling_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport

    team: Final = LiteLLM_TeamTable(
        team_id="team-org",
        organization_id="org-1",
        object_permission_id="op-team",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-team",
            mcp_servers=["tickets"],
        ),
    )
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    monkeypatch.setattr(
        auth_checks,
        "configured_personal_key_teams",
        AsyncMock(return_value=auth_checks.PersonalKeyOwnerTeams(teams=(team,), unreadable=False, withheld=())),
    )
    monkeypatch.setitem(rust_auth_stores.team.rows, "team-org", team)
    writer_prisma: Final = MagicMock()
    writer_prisma.db.litellm_organizationtable.find_unique = AsyncMock(side_effect=RuntimeError("org db down"))
    writer_prisma.writer_db = writer_prisma.db
    monkeypatch.setattr(proxy_server, "prisma_client", writer_prisma)

    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-pk", mcp_servers=["tickets"])
    assert await MCPRequestHandler.grant_reach(perm, user_id="user-1") == frozenset()
    writer_prisma.db.litellm_organizationtable.find_unique.assert_awaited()

    open_server: Final = MCPServer(
        server_id="open-srv",
        name="open-srv",
        url="https://open.example/mcp",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    monkeypatch.setitem(global_mcp_server_manager.registry, "open-srv", open_server)
    org: Final = LiteLLM_OrganizationTable(
        organization_id="org-1",
        organization_alias="org-1",
        budget_id="b-1",
        models=[],
        created_by="u",
        updated_by="u",
        object_permission_id="op-org-broken",
    )
    writer_prisma.db.litellm_organizationtable.find_unique = AsyncMock(return_value=org)
    monkeypatch.setitem(rust_auth_stores.object_permission.reader, "op-org-broken", RuntimeError("perm db down"))
    monkeypatch.setitem(rust_auth_stores.object_permission.writer, "op-org-broken", RuntimeError("perm db down"))
    assert await MCPRequestHandler.grant_reach(perm, user_id="user-1") == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_grant_reach_fails_closed_for_personal_key_when_an_owner_team_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
    personal_key_owner_teams: UserAPIKeyAuth,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.proxy_server import general_settings

    monkeypatch.setitem(general_settings, "mcp_allow_all_keys_respects_mcp_scope", False)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", DualCache())
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-pk", mcp_servers=["srv-a"])
    assert {"srv-a", "srv-open"} <= await MCPRequestHandler.grant_reach(perm, user_id="alice")

    monkeypatch.setattr(auth_checks, "get_team_object", AsyncMock(side_effect=RuntimeError("team db down")))
    assert await MCPRequestHandler.grant_reach(perm, user_id="alice") == frozenset()


def _prepare_personal_key_grant_reach(monkeypatch: pytest.MonkeyPatch) -> LiteLLM_ObjectPermissionTable:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.proxy_server import general_settings

    monkeypatch.setitem(general_settings, "mcp_allow_all_keys_respects_mcp_scope", False)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", DualCache())
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    return LiteLLM_ObjectPermissionTable(object_permission_id="op-pk", mcp_servers=["srv-a"])


def _open_servers() -> frozenset[str]:
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID

    return frozenset({"srv-open", ARTIFACTS_MCP_ID})


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_grant_reach_reads_a_personal_key_owner_chain_from_the_writer(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.auth import auth_checks

    owner_lookup: Final = AsyncMock(return_value=LiteLLM_UserTable(user_id="alice", teams=["team-a"]))
    monkeypatch.setattr(auth_checks, "get_user_object", owner_lookup)
    perm: Final = _prepare_personal_key_grant_reach(monkeypatch)

    assert await MCPRequestHandler.grant_reach(perm, user_id="alice") == frozenset({"srv-a"}) | _open_servers()
    assert owner_lookup.await_args.kwargs["check_db_only"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_grant_reach_reaches_only_open_servers_when_the_personal_key_owner_does_not_exist(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks
    from litellm.types.proxy.auth.auth_checks import UserNotFoundError

    monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(side_effect=UserNotFoundError(user_id="alice")))
    perm: Final = _prepare_personal_key_grant_reach(monkeypatch)

    assert await MCPRequestHandler.grant_reach(perm, user_id="alice") == _open_servers()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_staging_a_profile_does_not_run_team_budget_checks(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks

    perm: Final = _prepare_personal_key_grant_reach(monkeypatch)
    budget: Final = AsyncMock(return_value=False)
    monkeypatch.setattr(auth_checks, "_personal_key_team_within_budget", budget)

    assert await MCPRequestHandler.grant_reach(perm, user_id="alice") == frozenset({"srv-a"}) | _open_servers()
    budget.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
@pytest.mark.parametrize(
    "failing_read",
    ["owner-lookup", "team-load", "team-object-permission", "source-access"],
)
async def test_grant_reach_fails_closed_for_personal_key_when_any_read_in_the_owner_chain_fails(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth, failing_read: str
) -> None:
    from litellm.proxy.auth import auth_checks

    perm: Final = _prepare_personal_key_grant_reach(monkeypatch)
    assert await MCPRequestHandler.grant_reach(perm, user_id="alice") == frozenset({"srv-a"}) | _open_servers()

    if failing_read == "owner-lookup":
        monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(side_effect=RuntimeError("user db down")))
    elif failing_read == "team-load":
        monkeypatch.setattr(auth_checks, "get_team_object", AsyncMock(side_effect=RuntimeError("team db down")))
    elif failing_read == "team-object-permission":
        monkeypatch.setattr(
            auth_checks,
            "get_team_object",
            AsyncMock(return_value=_personal_key_team("team-a").model_copy(update={"object_permission": None})),
        )
    else:
        monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(side_effect=RuntimeError("org db down")))

    assert await MCPRequestHandler.grant_reach(perm, user_id="alice") == frozenset()


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_bypasses_stale_cached_org_row(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.redis.stores.auth_cache import AuthObject

    stale_org: Final = LiteLLM_OrganizationTable(
        organization_id="org-fresh",
        organization_alias="org-fresh",
        budget_id="b-1",
        models=[],
        created_by="u",
        updated_by="u",
        object_permission_id=None,
    )
    fresh_org: Final = stale_org.model_copy(update={"object_permission_id": "op-org-new"})
    fresh_perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="op-org-new",
        mcp_servers=["alpha"],
    )
    writer_prisma: Final = MagicMock()
    writer_prisma.db.litellm_organizationtable.find_unique = AsyncMock(return_value=fresh_org)
    writer_prisma.writer_db = writer_prisma.db
    monkeypatch.setattr(proxy_server, "prisma_client", writer_prisma)
    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)

    await proxy_server.user_api_key_cache.async_set_cache(
        key=AuthObject.org("org-fresh"),
        value=stale_org,
        model_type=LiteLLM_OrganizationTable,
    )
    monkeypatch.setitem(rust_auth_stores.organization.rows, "org-fresh", stale_org)
    monkeypatch.setitem(rust_auth_stores.object_permission.writer, "op-org-new", fresh_perm)

    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-k", mcp_servers=["alpha", "beta"])
    assert await MCPRequestHandler.grant_reach(perm, org_id="org-fresh") == frozenset({"alpha"})


def _grant_reach_prisma(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    from litellm.proxy import proxy_server

    prisma: Final = MagicMock()
    prisma.writer_db = prisma.db
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)
    return prisma


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_caps_a_team_key_by_the_teams_org_ceiling(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.proxy._types import LiteLLM_OrganizationTable

    monkeypatch.setitem(
        rust_auth_stores.team.rows, "team-cov", LiteLLM_TeamTable(team_id="team-cov", organization_id="org-cov")
    )
    _grant_reach_prisma(monkeypatch).db.litellm_organizationtable.find_unique = AsyncMock(
        return_value=LiteLLM_OrganizationTable(
            organization_id="org-cov",
            organization_alias="org-cov",
            budget_id="b-1",
            models=[],
            created_by="u",
            updated_by="u",
            object_permission_id="op-org-cov",
        )
    )
    monkeypatch.setitem(
        rust_auth_stores.object_permission.writer,
        "op-org-cov",
        LiteLLM_ObjectPermissionTable(object_permission_id="op-org-cov", mcp_servers=["alpha"]),
    )
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-key-cov", mcp_servers=["alpha", "beta"])

    assert await MCPRequestHandler.grant_reach(perm, team_id="team-cov") == frozenset({"alpha"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_fails_closed_when_a_key_toolset_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    team_perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-team-w1", mcp_servers=["alpha", "beta"])
    monkeypatch.setitem(
        rust_auth_stores.team.rows,
        "team-w1",
        LiteLLM_TeamTable(team_id="team-w1", object_permission_id="op-team-w1", object_permission=team_perm),
    )
    rust_auth_stores.object_permission.seed("op-team-w1", team_perm)
    _grant_reach_prisma(monkeypatch).db.litellm_mcptoolsettable.find_many = AsyncMock(
        side_effect=RuntimeError("toolset db down")
    )
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-key-w1", mcp_toolsets=["ts-w1"])

    assert await MCPRequestHandler.grant_reach(perm, team_id="team-w1") == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize("unreadable", ["team-organization", "key-toolset"])
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_logs_the_holder_when_it_fails_closed_on_an_unreadable_read(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    caplog: pytest.LogCaptureFixture,
    unreadable: str,
) -> None:
    if unreadable == "team-organization":
        monkeypatch.setitem(rust_auth_stores.team.rows, "team-log", RuntimeError("team db down"))
    else:
        team_perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-team-log", mcp_servers=["alpha"])
        monkeypatch.setitem(
            rust_auth_stores.team.rows,
            "team-log",
            LiteLLM_TeamTable(team_id="team-log", object_permission_id="op-team-log", object_permission=team_perm),
        )
        rust_auth_stores.object_permission.seed("op-team-log", team_perm)
        _grant_reach_prisma(monkeypatch).db.litellm_mcptoolsettable.find_many = AsyncMock(
            side_effect=RuntimeError("toolset db down")
        )
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-key-log", mcp_toolsets=["ts-log"])

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        reach: Final = await MCPRequestHandler.grant_reach(perm, team_id="team-log")

    assert reach == frozenset()
    failed_closed: Final = [r.getMessage() for r in caplog.records if "MCP grant reach failed closed" in r.getMessage()]
    assert len(failed_closed) == 1
    assert "team_id='team-log'" in failed_closed[0]
    assert "db down" not in failed_closed[0]


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_reads_the_agent_permission_link_from_the_writer(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.proxy import proxy_server

    prisma: Final = _grant_reach_prisma(monkeypatch)
    prisma.db.litellm_agentstable.find_unique = AsyncMock(
        return_value=SimpleNamespace(object_permission_id=None, access_group_ids=[])
    )
    prisma.writer_db = MagicMock()
    prisma.writer_db.litellm_agentstable.find_unique = AsyncMock(
        return_value=SimpleNamespace(object_permission_id="op-agent-w2", access_group_ids=[])
    )
    await proxy_server.user_api_key_cache.async_set_cache(
        key=AuthObject.agent_object_permission("agent-w2"), value=MCPRequestHandler.AGENT_NO_PERMISSION_SENTINEL
    )
    rust_auth_stores.object_permission.seed(
        "op-agent-w2", LiteLLM_ObjectPermissionTable(object_permission_id="op-agent-w2", mcp_servers=["alpha"])
    )
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-key-w2", mcp_servers=["alpha", "beta"])

    assert await MCPRequestHandler.grant_reach(perm, agent_id="agent-w2") == frozenset({"alpha"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_access_groups", "expected"),
    [
        pytest.param(None, frozenset({"alpha"}), id="config-agent-without-a-row-keeps-its-registry-groups"),
        pytest.param(["ag-w5"], frozenset({"alpha"}), id="row-with-the-group"),
        pytest.param([], frozenset({"alpha", "beta"}), id="row-without-groups-wins-over-the-registry"),
    ],
)
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_reads_a_config_agents_access_groups_from_the_registry(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    row_access_groups: Sequence[str] | None,
    expected: frozenset[str],
) -> None:
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.types.access_group import AccessGroupResponse
    from litellm.types.agents import AgentResponse

    registry: Final = agent_registry.AgentRegistry()
    registry.register_agent(
        AgentResponse(agent_id="agent-w5", agent_name="agent-w5", agent_card_params={}, access_group_ids=["ag-w5"])
    )
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    _grant_reach_prisma(monkeypatch).db.litellm_agentstable.find_unique = AsyncMock(
        return_value=None
        if row_access_groups is None
        else SimpleNamespace(object_permission_id=None, access_group_ids=row_access_groups)
    )
    rust_auth_stores.access_group.seed(
        "ag-w5",
        AccessGroupResponse.model_construct(
            access_group_id="ag-w5", access_group_name="ag-w5", access_mcp_server_ids=["alpha"]
        ),
    )
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-key-w5", mcp_servers=["alpha", "beta"])

    assert await MCPRequestHandler.grant_reach(perm, agent_id="agent-w5") == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_resolves_an_agents_legacy_access_group_tags_from_the_catalog_snapshot(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    prisma: Final = _grant_reach_prisma(monkeypatch)
    prisma.db.litellm_agentstable.find_unique = AsyncMock(
        return_value=SimpleNamespace(object_permission_id="op-agent-w3", access_group_ids=[])
    )
    prisma.db.litellm_mcpservertable.find_many = AsyncMock(side_effect=RuntimeError("mcp server db down"))
    monkeypatch.setitem(
        global_mcp_server_manager.registry,
        "tagged-srv",
        MCPServer(
            server_id="tagged-srv",
            name="tagged-srv",
            url="https://tagged.example/mcp",
            transport=MCPTransport.http,
            access_groups=["grp-w3"],
        ),
    )
    rust_auth_stores.object_permission.seed(
        "op-agent-w3",
        LiteLLM_ObjectPermissionTable(object_permission_id="op-agent-w3", mcp_access_groups=["grp-w3"]),
    )
    perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="op-key-w3", mcp_servers=["alpha", "beta", "tagged-srv"]
    )

    assert await MCPRequestHandler.grant_reach(perm, agent_id="agent-w3") == frozenset({"tagged-srv"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("catalog_without_database")
async def test_grant_reach_caps_an_agent_missing_from_the_registry_by_its_rows_access_groups(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.types.access_group import AccessGroupResponse

    _grant_reach_prisma(monkeypatch).db.litellm_agentstable.find_unique = AsyncMock(
        return_value=SimpleNamespace(object_permission_id=None, access_group_ids=["ag-w4"])
    )
    rust_auth_stores.access_group.seed(
        "ag-w4",
        AccessGroupResponse.model_construct(
            access_group_id="ag-w4", access_group_name="ag-w4", access_mcp_server_ids=["alpha"]
        ),
    )
    perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-key-w4", mcp_servers=["alpha", "beta"])

    assert await MCPRequestHandler.grant_reach(perm, agent_id="agent-w4") == frozenset({"alpha"})


@pytest.fixture
def catalog_without_database(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: False)


@dataclass(frozen=True)
class _Holder:
    permission: LiteLLM_ObjectPermissionTable
    team_id: str | None = None
    org_id: str | None = None
    user_id: str | None = None
    agent_id: str | None = None


@dataclass(frozen=True)
class _ReachWorld:
    monkeypatch: pytest.MonkeyPatch
    stores: RustAuthStores
    prisma: MagicMock

    def server(self, server_id: str, *, access_groups: Sequence[str] = ()) -> None:
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

        self.monkeypatch.setitem(
            global_mcp_server_manager.registry,
            server_id,
            MCPServer(
                server_id=server_id,
                name=server_id,
                url=f"https://{server_id}.example/mcp",
                transport=MCPTransport.http,
                access_groups=list(access_groups),
            ),
        )

    def toolsets(self, outcome: Sequence[MCPToolset] | Exception) -> None:
        self.prisma.db.litellm_mcptoolsettable.find_many = (
            AsyncMock(side_effect=outcome) if isinstance(outcome, Exception) else AsyncMock(return_value=list(outcome))
        )

    def permission(self, permission_id: str, outcome: LiteLLM_ObjectPermissionTable | Exception | None) -> None:
        if outcome is not None:
            self.stores.object_permission.writer[permission_id] = outcome

    def access_group(self, group_id: str, outcome: Sequence[str] | Exception | None) -> None:
        if outcome is None:
            return
        self.stores.access_group.writer[group_id] = (
            outcome
            if isinstance(outcome, Exception)
            else AccessGroupResponse.model_construct(
                access_group_id=group_id, access_group_name=group_id, access_mcp_server_ids=list(outcome)
            )
        )

    def team(self, row: LiteLLM_TeamTable | Exception, team_id: str = "team-t") -> None:
        self.stores.team.rows[team_id] = row

    def organization(self, permission_id: str | None) -> None:
        self.prisma.db.litellm_organizationtable.find_unique = AsyncMock(
            return_value=None
            if permission_id is None
            else LiteLLM_OrganizationTable(
                organization_id="org-g",
                organization_alias="org-g",
                budget_id="b-1",
                models=[],
                created_by="u",
                updated_by="u",
                object_permission_id=permission_id,
            )
        )

    def user(self, outcome: LiteLLM_UserTable | Exception | None) -> None:
        self.stores.user.writer = (
            {} if outcome is None else {"user-g": outcome if isinstance(outcome, Exception) else outcome.model_dump()}
        )

    def mcp_server_table_fails(self) -> None:
        self.prisma.db.litellm_mcpservertable.find_many = AsyncMock(side_effect=RuntimeError("mcp server db down"))

    def agent_rows(self, link: SimpleNamespace | Exception, groups: SimpleNamespace | Exception) -> None:
        self.prisma.db.litellm_agentstable.find_unique = AsyncMock(side_effect=[link, groups])


Arrange: TypeAlias = Callable[[_ReachWorld], _Holder]


@pytest.fixture
def reach_world(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, catalog_without_database: None
) -> _ReachWorld:
    from litellm.proxy.proxy_server import general_settings

    monkeypatch.setitem(general_settings, "mcp_allow_all_keys_respects_mcp_scope", True)
    prisma: Final = _grant_reach_prisma(monkeypatch)
    prisma.db.litellm_organizationtable.find_unique = AsyncMock(return_value=None)
    prisma.db.litellm_mcptoolsettable.find_many = AsyncMock(return_value=[])
    return _ReachWorld(monkeypatch, rust_auth_stores, prisma)


def _key(
    *,
    mcp_servers: Sequence[str] | None = None,
    mcp_access_groups: Sequence[str] | None = None,
    mcp_toolsets: Sequence[str] | None = None,
) -> LiteLLM_ObjectPermissionTable:
    return LiteLLM_ObjectPermissionTable(
        object_permission_id="op-key",
        mcp_servers=mcp_servers,
        mcp_access_groups=mcp_access_groups,
        mcp_toolsets=mcp_toolsets,
    )


def _alpha_beta_key() -> LiteLLM_ObjectPermissionTable:
    return _key(mcp_servers=["alpha", "beta"])


def _toolset_naming(server_id: str, *, toolset_id: str = "ts-1") -> MCPToolset:
    return MCPToolset(
        toolset_id=toolset_id, toolset_name=toolset_id, tools=[{"server_id": server_id, "tool_name": "read"}]
    )


def _empty_toolset(toolset_id: str = "ts-1") -> MCPToolset:
    return MCPToolset(toolset_id=toolset_id, toolset_name=toolset_id, tools=[])


def _team_holder(world: _ReachWorld, row: LiteLLM_TeamTable | Exception, key: LiteLLM_ObjectPermissionTable) -> _Holder:
    world.team(row)
    return _Holder(key, team_id="team-t", org_id="org-1")


def _team_row(
    *,
    object_permission_id: str | None = None,
    object_permission: LiteLLM_ObjectPermissionTable | None = None,
    access_group_ids: Sequence[str] | None = None,
) -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(
        team_id="team-t",
        object_permission_id=object_permission_id,
        object_permission=object_permission,
        access_group_ids=access_group_ids,
    )


def _team_granting_alpha() -> LiteLLM_TeamTable:
    return _team_row(
        object_permission_id="op-team",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-team", mcp_servers=["alpha"]),
    )


_SERVER_LISTS: Final = st.lists(st.sampled_from(("alpha", "beta", "tickets", "docs")), min_size=1, max_size=6)


@pytest.mark.asyncio
@given(key=_SERVER_LISTS, team=_SERVER_LISTS, org=_SERVER_LISTS, group=_SERVER_LISTS, blocked=st.booleans())
async def test_grant_reach_caps_team_and_additive_group_grants_by_the_org(
    key: list[str], team: list[str], org: list[str], group: list[str], blocked: bool
) -> None:
    from litellm.proxy import proxy_server

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(proxy_server, "should_load_db_object", lambda _: False)
        patcher.setitem(proxy_server.general_settings, "mcp_allow_all_keys_respects_mcp_scope", True)
        world: Final = _ReachWorld(patcher, install_rust_auth_stores(patcher), _grant_reach_prisma(patcher))
        world.team(
            _team_row(
                object_permission_id="op-team",
                object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-team", mcp_servers=team),
            ).model_copy(update={"blocked": blocked})
        )
        world.organization("op-org")
        world.permission("op-org", LiteLLM_ObjectPermissionTable(object_permission_id="op-org", mcp_servers=org))
        world.access_group("extra", group)

        reach: Final = await MCPRequestHandler.grant_reach(
            _key(mcp_servers=key), team_id="team-t", org_id="org-g", access_group_ids=("extra",)
        )

    assert reach == {server for server in org if server in group or (server in key and server in team)}


def _team_row_is(row: LiteLLM_TeamTable | Exception) -> Arrange:
    return lambda world: _team_holder(world, row, _alpha_beta_key())


def _team_access_group_is(outcome: Sequence[str] | Exception | None) -> Arrange:
    def arrange(world: _ReachWorld) -> _Holder:
        world.access_group("ag-t", outcome)
        return _team_holder(world, _team_row(access_group_ids=["ag-t"]), _alpha_beta_key())

    return arrange


def _team_permission_row_is(outcome: LiteLLM_ObjectPermissionTable | Exception | None) -> Arrange:
    def arrange(world: _ReachWorld) -> _Holder:
        world.permission("op-team", outcome)
        return _team_holder(world, _team_row(object_permission_id="op-team"), _alpha_beta_key())

    return arrange


def _team_toolsets_are(outcome: Sequence[MCPToolset] | Exception) -> Arrange:
    def arrange(world: _ReachWorld) -> _Holder:
        world.toolsets(outcome)
        declaring: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-team", mcp_toolsets=["ts-1"])
        return _team_holder(
            world, _team_row(object_permission_id="op-team", object_permission=declaring), _alpha_beta_key()
        )

    return arrange


def _alpha_grant() -> LiteLLM_ObjectPermissionTable:
    return LiteLLM_ObjectPermissionTable(object_permission_id="op-1", mcp_servers=["alpha"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arrange", "expected"),
    [
        pytest.param(_team_row_is(_team_granting_alpha()), frozenset({"alpha"}), id="team-row-readable"),
        pytest.param(_team_row_is(RuntimeError("team db down")), frozenset(), id="team-row-unreadable"),
        pytest.param(_team_access_group_is(["alpha"]), frozenset({"alpha"}), id="team-access-group-readable"),
        pytest.param(
            _team_access_group_is(RuntimeError("access group db down")), frozenset(), id="team-access-group-unreadable"
        ),
        pytest.param(_team_access_group_is(None), frozenset(), id="team-access-group-deleted"),
        pytest.param(
            _team_permission_row_is(
                LiteLLM_ObjectPermissionTable(object_permission_id="op-team", mcp_servers=["alpha"])
            ),
            frozenset({"alpha"}),
            id="team-permission-row-readable",
        ),
        pytest.param(
            _team_permission_row_is(RuntimeError("permission db down")),
            frozenset(),
            id="team-permission-row-unreadable",
        ),
        pytest.param(_team_permission_row_is(None), frozenset(), id="team-permission-row-deleted"),
        pytest.param(_team_toolsets_are([_toolset_naming("alpha")]), frozenset({"alpha"}), id="team-toolset-readable"),
        pytest.param(_team_toolsets_are(RuntimeError("toolset db down")), frozenset(), id="team-toolset-unreadable"),
        pytest.param(_team_toolsets_are([]), frozenset(), id="team-toolset-deleted"),
        pytest.param(_team_toolsets_are([_empty_toolset()]), frozenset(), id="team-toolset-has-no-tools"),
    ],
)
async def test_grant_reach_caps_a_key_by_its_teams_grant_and_denies_when_a_team_read_fails(
    reach_world: _ReachWorld, arrange: Arrange, expected: frozenset[str]
) -> None:
    holder: Final = arrange(reach_world)

    reach: Final = await MCPRequestHandler.grant_reach(holder.permission, team_id=holder.team_id, org_id=holder.org_id)

    assert reach == expected


def _agent_with_permission(
    permission: LiteLLM_ObjectPermissionTable | Exception | None, *, toolsets: Sequence[MCPToolset] | Exception = ()
) -> Arrange:
    def arrange(world: _ReachWorld) -> _Holder:
        world.toolsets(toolsets)
        world.permission("op-agent", permission)
        link: Final = SimpleNamespace(object_permission_id="op-agent", access_group_ids=[])
        world.agent_rows(link, link)
        return _Holder(_alpha_beta_key(), agent_id="agent-g")

    return arrange


def _agent_declaring_toolsets(toolsets: Sequence[MCPToolset] | Exception) -> Arrange:
    return _agent_with_permission(
        LiteLLM_ObjectPermissionTable(object_permission_id="op-agent", mcp_toolsets=["ts-1"]), toolsets=toolsets
    )


def _agent_rows_are(link: SimpleNamespace | Exception, groups: SimpleNamespace | Exception) -> Arrange:
    def arrange(world: _ReachWorld) -> _Holder:
        world.permission(
            "op-agent", LiteLLM_ObjectPermissionTable(object_permission_id="op-agent", mcp_servers=["alpha"])
        )
        world.agent_rows(link, groups)
        return _Holder(_alpha_beta_key(), agent_id="agent-g")

    return arrange


def _agent_access_group_is(outcome: Sequence[str] | Exception | None) -> Arrange:
    def arrange(world: _ReachWorld) -> _Holder:
        world.access_group("ag-a", outcome)
        row: Final = SimpleNamespace(object_permission_id=None, access_group_ids=["ag-a"])
        world.agent_rows(row, row)
        return _Holder(_alpha_beta_key(), agent_id="agent-g")

    return arrange


_LINKED_AGENT: Final = SimpleNamespace(object_permission_id="op-agent", access_group_ids=[])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("original_group", "permission_id"),
    [
        pytest.param("ag-beta", "op-new", id="both-links"),
        pytest.param("ag-beta", "op-agent", id="groups-only"),
        pytest.param("ag-alpha", "op-new", id="permission-only"),
    ],
)
async def test_grant_reach_denies_when_an_agent_edit_changes_either_link(
    reach_world: _ReachWorld, original_group: str, permission_id: str
) -> None:
    reach_world.permission(
        "op-agent", LiteLLM_ObjectPermissionTable(object_permission_id="op-agent", mcp_servers=["alpha"])
    )
    reach_world.permission("op-new", LiteLLM_ObjectPermissionTable(object_permission_id="op-new", mcp_servers=["beta"]))
    reach_world.access_group("ag-alpha", ["alpha"])
    reach_world.access_group("ag-beta", ["beta"])
    reach_world.agent_rows(
        SimpleNamespace(object_permission_id="op-agent", access_group_ids=[original_group]),
        SimpleNamespace(object_permission_id=permission_id, access_group_ids=["ag-alpha"]),
    )

    assert await MCPRequestHandler.grant_reach(_alpha_beta_key(), agent_id="agent-g") == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arrange", "expected"),
    [
        pytest.param(
            _agent_with_permission(
                LiteLLM_ObjectPermissionTable(object_permission_id="op-agent", mcp_servers=["alpha"])
            ),
            frozenset({"alpha"}),
            id="agent-permission-readable",
        ),
        pytest.param(
            _agent_rows_are(RuntimeError("agent db down"), _LINKED_AGENT), frozenset(), id="agent-link-unreadable"
        ),
        pytest.param(
            _agent_with_permission(RuntimeError("permission db down")), frozenset(), id="agent-permission-unreadable"
        ),
        pytest.param(_agent_with_permission(None), frozenset(), id="agent-permission-deleted"),
        pytest.param(
            _agent_declaring_toolsets([_toolset_naming("alpha")]), frozenset({"alpha"}), id="agent-toolset-readable"
        ),
        pytest.param(
            _agent_declaring_toolsets(RuntimeError("toolset db down")), frozenset(), id="agent-toolset-unreadable"
        ),
        pytest.param(_agent_declaring_toolsets([]), frozenset(), id="agent-toolset-deleted"),
        pytest.param(
            _agent_rows_are(_LINKED_AGENT, RuntimeError("agent db down")),
            frozenset(),
            id="agent-access-group-ids-unreadable",
        ),
        pytest.param(_agent_access_group_is(["alpha"]), frozenset({"alpha"}), id="agent-access-group-readable"),
        pytest.param(
            _agent_access_group_is(RuntimeError("access group db down")),
            frozenset(),
            id="agent-access-group-unreadable",
        ),
        pytest.param(_agent_access_group_is(None), frozenset(), id="agent-access-group-deleted-caps-to-nothing"),
    ],
)
async def test_grant_reach_caps_a_key_by_its_agent_and_denies_when_an_agent_read_fails(
    reach_world: _ReachWorld, arrange: Arrange, expected: frozenset[str]
) -> None:
    holder: Final = arrange(reach_world)

    assert await MCPRequestHandler.grant_reach(holder.permission, agent_id=holder.agent_id) == expected


def _user_entitlement_is(
    row: LiteLLM_UserTable | Exception | None,
    permission: LiteLLM_ObjectPermissionTable | Exception | None = None,
    *,
    toolsets: Sequence[MCPToolset] | Exception = (),
) -> Arrange:
    def arrange(world: _ReachWorld) -> _Holder:
        world.user(row)
        world.permission("op-user", permission)
        world.toolsets(toolsets)
        return _Holder(_alpha_beta_key(), user_id="user-g")

    return arrange


def _user_linking_permission() -> LiteLLM_UserTable:
    return LiteLLM_UserTable(user_id="user-g", object_permission_id="op-user")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arrange", "expected"),
    [
        pytest.param(
            _user_entitlement_is(
                _user_linking_permission(),
                LiteLLM_ObjectPermissionTable(object_permission_id="op-user", mcp_servers=["alpha"]),
            ),
            frozenset({"alpha"}),
            id="user-entitlement-readable",
        ),
        pytest.param(_user_entitlement_is(RuntimeError("user db down")), frozenset(), id="user-row-unreadable"),
        pytest.param(_user_entitlement_is(None), frozenset({"alpha", "beta"}), id="user-row-absent-places-no-ceiling"),
        pytest.param(
            _user_entitlement_is(_user_linking_permission(), RuntimeError("permission db down")),
            frozenset(),
            id="user-permission-unreadable",
        ),
        pytest.param(_user_entitlement_is(_user_linking_permission()), frozenset(), id="user-permission-deleted"),
        pytest.param(
            _user_entitlement_is(
                _user_linking_permission(),
                LiteLLM_ObjectPermissionTable(object_permission_id="op-user", mcp_toolsets=["ts-1"]),
                toolsets=[_toolset_naming("alpha")],
            ),
            frozenset({"alpha"}),
            id="user-toolset-readable",
        ),
        pytest.param(
            _user_entitlement_is(
                _user_linking_permission(),
                LiteLLM_ObjectPermissionTable(object_permission_id="op-user", mcp_toolsets=["ts-1"]),
                toolsets=RuntimeError("toolset db down"),
            ),
            frozenset(),
            id="user-toolset-unreadable",
        ),
        pytest.param(
            _user_entitlement_is(
                _user_linking_permission(),
                LiteLLM_ObjectPermissionTable(object_permission_id="op-user", mcp_toolsets=["ts-1"]),
                toolsets=[],
            ),
            frozenset(),
            id="user-toolset-deleted",
        ),
    ],
)
async def test_grant_reach_caps_a_key_by_its_users_entitlement_and_denies_when_a_user_read_fails(
    reach_world: _ReachWorld, arrange: Arrange, expected: frozenset[str]
) -> None:
    holder: Final = arrange(reach_world)

    assert await MCPRequestHandler.grant_reach(holder.permission, user_id=holder.user_id) == expected


def _org_ceiling_is(
    permission_id: str | None,
    permission: LiteLLM_ObjectPermissionTable | Exception | None = None,
    *,
    toolsets: Sequence[MCPToolset] | Exception = (),
) -> Arrange:
    def arrange(world: _ReachWorld) -> _Holder:
        world.organization(permission_id)
        world.permission("op-org", permission)
        world.toolsets(toolsets)
        return _Holder(_alpha_beta_key(), org_id="org-g")

    return arrange


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arrange", "expected"),
    [
        pytest.param(
            _org_ceiling_is(
                "op-org", LiteLLM_ObjectPermissionTable(object_permission_id="op-org", mcp_servers=["alpha"])
            ),
            frozenset({"alpha"}),
            id="org-permission-readable",
        ),
        pytest.param(_org_ceiling_is(None), frozenset({"alpha", "beta"}), id="org-row-absent-places-no-ceiling"),
        pytest.param(
            _org_ceiling_is("op-org", RuntimeError("permission db down")), frozenset(), id="org-permission-unreadable"
        ),
        pytest.param(
            _org_ceiling_is(
                "op-org",
                LiteLLM_ObjectPermissionTable(object_permission_id="op-org", mcp_toolsets=["ts-1"]),
                toolsets=[_toolset_naming("alpha")],
            ),
            frozenset({"alpha"}),
            id="org-toolset-readable",
        ),
        pytest.param(
            _org_ceiling_is(
                "op-org",
                LiteLLM_ObjectPermissionTable(object_permission_id="op-org", mcp_toolsets=["ts-1"]),
                toolsets=RuntimeError("toolset db down"),
            ),
            frozenset(),
            id="org-toolset-unreadable",
        ),
        pytest.param(
            _org_ceiling_is(
                "op-org",
                LiteLLM_ObjectPermissionTable(object_permission_id="op-org", mcp_toolsets=["ts-1"]),
                toolsets=[],
            ),
            frozenset(),
            id="org-toolset-deleted",
        ),
    ],
)
async def test_grant_reach_caps_a_key_by_its_orgs_ceiling_and_denies_when_an_org_read_fails(
    reach_world: _ReachWorld, arrange: Arrange, expected: frozenset[str]
) -> None:
    holder: Final = arrange(reach_world)

    assert await MCPRequestHandler.grant_reach(holder.permission, org_id=holder.org_id) == expected


def _tagged_key(world: _ReachWorld) -> _Holder:
    return _Holder(_key(mcp_access_groups=["grp"]))


def _tagged_team(world: _ReachWorld) -> _Holder:
    tags: Final = LiteLLM_ObjectPermissionTable(object_permission_id="op-team", mcp_access_groups=["grp"])
    return _team_holder(
        world,
        _team_row(object_permission_id="op-team", object_permission=tags),
        _key(mcp_servers=["tagged-srv", "other-srv"]),
    )


def _tagged_user(world: _ReachWorld) -> _Holder:
    world.user(_user_linking_permission())
    world.permission(
        "op-user", LiteLLM_ObjectPermissionTable(object_permission_id="op-user", mcp_access_groups=["grp"])
    )
    return _Holder(_key(mcp_servers=["tagged-srv", "other-srv"]), user_id="user-g")


def _tagged_org(world: _ReachWorld) -> _Holder:
    world.organization("op-org")
    world.permission("op-org", LiteLLM_ObjectPermissionTable(object_permission_id="op-org", mcp_access_groups=["grp"]))
    return _Holder(_key(mcp_servers=["tagged-srv", "other-srv"]), org_id="org-g")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_tagged_key, id="key-tag"),
        pytest.param(_tagged_team, id="team-tag"),
        pytest.param(_tagged_user, id="user-tag"),
        pytest.param(_tagged_org, id="org-tag"),
    ],
)
async def test_grant_reach_resolves_a_levels_access_group_tags_from_the_catalog_snapshot(
    reach_world: _ReachWorld, arrange: Arrange
) -> None:
    reach_world.server("tagged-srv", access_groups=["grp"])
    reach_world.server("other-srv")
    reach_world.mcp_server_table_fails()
    holder: Final = arrange(reach_world)

    reach: Final = await MCPRequestHandler.grant_reach(
        holder.permission, team_id=holder.team_id, org_id=holder.org_id, user_id=holder.user_id
    )

    assert reach == frozenset({"tagged-srv"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toolset_rows", "expected"),
    [
        pytest.param([_toolset_naming("alpha")], frozenset({"alpha"}), id="key-toolset-names-a-server-the-team-grants"),
        pytest.param([], frozenset(), id="key-toolset-was-deleted"),
        pytest.param([_empty_toolset()], frozenset(), id="key-toolset-has-no-tools"),
    ],
)
async def test_grant_reach_denies_a_key_whose_toolset_resolves_to_no_tools_instead_of_inheriting_the_team(
    reach_world: _ReachWorld, toolset_rows: Sequence[MCPToolset], expected: frozenset[str]
) -> None:
    reach_world.toolsets(toolset_rows)
    holder: Final = _team_holder(
        reach_world,
        _team_row(
            object_permission_id="op-team",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-team", mcp_servers=["alpha", "beta"]
            ),
        ),
        _key(mcp_toolsets=["ts-1"]),
    )

    assert await MCPRequestHandler.grant_reach(holder.permission, team_id="team-t", org_id="org-1") == expected


@pytest.fixture
def personal_key_world(reach_world: _ReachWorld) -> _ReachWorld:
    reach_world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    reach_world.user(LiteLLM_UserTable(user_id="user-g", teams=["team-t"]))
    return reach_world


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("direct", "toolsets", "expected"),
    [
        pytest.param([], [_toolset_naming("alpha")], {"alpha"}, id="toolset-grants-alpha"),
        pytest.param([], [_empty_toolset()], set(), id="empty-does-not-inherit"),
        pytest.param(["alpha"], [_empty_toolset()], {"alpha"}, id="empty-keeps-direct"),
        pytest.param(["alpha"], [], set(), id="missing-denies"),
    ],
)
async def test_personal_key_grant_reach_applies_toolset_limits_to_owner_team_sources(
    personal_key_world: _ReachWorld, direct: list[str], toolsets: list[MCPToolset], expected: set[str]
) -> None:
    personal_key_world.team(_team_granting_alpha())
    personal_key_world.toolsets(toolsets)
    key: Final = _key(mcp_servers=direct, mcp_toolsets=["ts-1"])

    assert await MCPRequestHandler.grant_reach(key, user_id="user-g") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toolsets", "group_ids", "group", "expected"),
    [
        pytest.param([_empty_toolset()], ("group",), ["beta"], {"beta"}, id="only-independent-group"),
        pytest.param([_empty_toolset()], ("group",), [], set(), id="empty-group"),
        pytest.param([], ("group",), ["beta"], set(), id="missing-toolset"),
        pytest.param(RuntimeError("toolsets unavailable"), ("group",), ["beta"], set(), id="failed-toolset"),
        pytest.param([_toolset_naming("alpha")], ("missing",), ["beta"], set(), id="missing-group"),
        pytest.param([_empty_toolset()], ("group", "missing"), ["beta"], set(), id="partial-group"),
        pytest.param([_toolset_naming("alpha")], ("group",), RuntimeError("group down"), set(), id="failed-group"),
    ],
)
async def test_personal_key_grant_reach_keeps_independent_groups_only_when_both_reads_succeed(
    personal_key_world: _ReachWorld,
    toolsets: Sequence[MCPToolset] | Exception,
    group_ids: tuple[str, ...],
    group: Sequence[str] | Exception,
    expected: set[str],
) -> None:
    personal_key_world.team(_team_granting_alpha())
    personal_key_world.toolsets(toolsets)
    personal_key_world.access_group("group", group)

    reach: Final = await MCPRequestHandler.grant_reach(
        _key(mcp_toolsets=["ts-1"]), user_id="user-g", access_group_ids=group_ids
    )

    assert reach == expected


@pytest.mark.asyncio
async def test_strict_personal_key_propagates_a_missing_toolset(personal_key_world: _ReachWorld) -> None:
    personal_key_world.team(_team_granting_alpha())
    caller: Final = UserAPIKeyAuth(
        api_key="fake-personal", user_id="user-g", object_permission=_key(mcp_toolsets=["missing"])
    ).model_copy(update={"requires_fresh_policy": True})

    with pytest.raises(UnloadableEntitlementError):
        await MCPRequestHandler.get_mcp_server_access(
            caller, require_readable_team_policy=True, require_readable_ceilings=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("groups", [["missing"], ["group", "missing"]], ids=["missing", "partial"])
@pytest.mark.parametrize("agent_team", [None, "team-t"])
async def test_strict_personal_key_keeps_unresolved_groups_across_owner_teams_and_agent_limits(
    personal_key_world: _ReachWorld, groups: list[str], agent_team: str | None
) -> None:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPServerAccess

    personal_key_world.user(LiteLLM_UserTable(user_id="user-g", teams=["team-t", "team-b"]))
    personal_key_world.team(_team_granting_alpha())
    personal_key_world.team(LiteLLM_TeamTable(team_id="team-b", object_permission=_alpha_beta_key()), "team-b")
    personal_key_world.access_group("group", ["beta"])
    caller: Final = UserAPIKeyAuth(
        api_key="fake-personal", user_id="user-g", object_permission=_alpha_beta_key(), access_group_ids=groups
    ).model_copy(
        update={"requires_fresh_policy": True, "agent_caller": AgentCaller(team_id=agent_team) if agent_team else None}
    )

    access: Final = await MCPRequestHandler.get_mcp_server_access(
        caller, require_readable_team_policy=True, require_readable_ceilings=True
    )

    assert access == MCPServerAccess(server_ids=(), scope="unresolved")


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a", "team-b")], indirect=True)
@pytest.mark.parametrize("groups", [("missing",), ("group", "missing")], ids=["missing", "partial"])
async def test_unresolved_personal_key_groups_exclude_even_open_servers(
    personal_key_owner_teams: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    groups: tuple[str, ...],
) -> None:
    rust_auth_stores.access_group.writer["group"] = LiteLLM_AccessGroupTable(
        access_group_id="group", access_group_name="group", access_mcp_server_ids=["srv-c"]
    )
    permission: Final = _prepare_personal_key_grant_reach(monkeypatch)
    assert await MCPRequestHandler.grant_reach(permission, user_id=personal_key_owner_teams.user_id) == (
        {"srv-a"} | _open_servers()
    )

    reach: Final = await MCPRequestHandler.grant_reach(
        permission, user_id=personal_key_owner_teams.user_id, access_group_ids=groups
    )

    assert reach == frozenset()


@pytest.mark.asyncio
async def test_one_unresolved_team_prevents_the_other_teams_grant(personal_key_world: _ReachWorld) -> None:
    personal_key_world.user(LiteLLM_UserTable(user_id="user-g", teams=["team-t", "team-b"]))
    personal_key_world.team(_team_granting_alpha())
    personal_key_world.team(LiteLLM_TeamTable(team_id="team-b", object_permission=_alpha_beta_key()), "team-b")
    personal_key_world.permission("op-agent", _alpha_beta_key())
    reads: Final = personal_key_world.prisma.db.litellm_agentstable
    reads.find_unique = AsyncMock(return_value=_LINKED_AGENT)
    assert await MCPRequestHandler.grant_reach(_alpha_beta_key(), user_id="user-g", agent_id="agent-g") == {
        "alpha",
        "beta",
    }

    changed: Final = SimpleNamespace(object_permission_id=None, access_group_ids=[])
    reads.find_unique = AsyncMock(side_effect=[_LINKED_AGENT, changed, _LINKED_AGENT, _LINKED_AGENT])
    assert await MCPRequestHandler.grant_reach(_alpha_beta_key(), user_id="user-g", agent_id="agent-g") == frozenset()


@pytest.mark.asyncio
async def test_personal_key_grant_reach_uses_the_owner_teams_current_org_limit(personal_key_world: _ReachWorld) -> None:
    personal_key_world.team(
        _team_row(object_permission_id="op-key", object_permission=_alpha_beta_key()).model_copy(
            update={"organization_id": "org-g"}
        )
    )
    personal_key_world.organization("op-org")
    personal_key_world.permission(
        "op-org", LiteLLM_ObjectPermissionTable(object_permission_id="op-org", mcp_servers=["beta"])
    )

    assert await MCPRequestHandler.grant_reach(_alpha_beta_key(), user_id="user-g") == {"beta"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocked", "second_link", "expected"),
    [
        pytest.param(False, _LINKED_AGENT, {"alpha"}, id="stable"),
        pytest.param(True, _LINKED_AGENT, {"alpha"}, id="blocked-team-still-caps"),
        pytest.param(False, SimpleNamespace(object_permission_id="op-new", access_group_ids=[]), set(), id="changed"),
    ],
)
async def test_personal_key_grant_reach_rechecks_agent_links_and_respects_owner_team_limits(
    personal_key_world: _ReachWorld, blocked: bool, second_link: SimpleNamespace, expected: set[str]
) -> None:
    personal_key_world.team(_team_granting_alpha().model_copy(update={"blocked": blocked}))
    personal_key_world.permission(
        "op-agent", LiteLLM_ObjectPermissionTable(object_permission_id="op-agent", mcp_servers=["alpha", "beta"])
    )
    personal_key_world.agent_rows(_LINKED_AGENT, second_link)

    reach: Final = await MCPRequestHandler.grant_reach(_alpha_beta_key(), user_id="user-g", agent_id="agent-g")

    assert reach == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True])
async def test_grant_reach_applies_a_teams_ceiling_whether_or_not_the_team_is_blocked(
    reach_world: _ReachWorld, blocked: bool
) -> None:
    holder: Final = _team_holder(
        reach_world, _team_granting_alpha().model_copy(update={"blocked": blocked}), _alpha_beta_key()
    )

    assert await MCPRequestHandler.grant_reach(holder.permission, team_id="team-t", org_id="org-1") == frozenset(
        {"alpha"}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_key_owner_teams", [("team-a",)], indirect=True)
async def test_grant_reach_keeps_a_blocked_owner_teams_servers(
    monkeypatch: pytest.MonkeyPatch, personal_key_owner_teams: UserAPIKeyAuth
) -> None:
    from litellm.proxy.auth import auth_checks

    perm: Final = _prepare_personal_key_grant_reach(monkeypatch)
    monkeypatch.setattr(
        auth_checks,
        "get_team_object",
        AsyncMock(return_value=_personal_key_team("team-a").model_copy(update={"blocked": True})),
    )

    assert await MCPRequestHandler.grant_reach(perm, user_id="alice") == frozenset({"srv-a"}) | _open_servers()


@pytest.mark.asyncio
async def test_a_blocked_team_still_grants_nothing_to_a_runtime_caller(reach_world: _ReachWorld) -> None:
    reach_world.team(_team_granting_alpha().model_copy(update={"blocked": True}))
    caller: Final = UserAPIKeyAuth(team_id="team-t")

    assert await MCPRequestHandler._allowed_mcp_servers_for_single_team("team-t", caller) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("database_catalog", "expected"),
    [
        pytest.param(False, frozenset({"alpha"}), id="catalog-without-a-database-is-the-registry"),
        pytest.param(True, frozenset(), id="catalog-revision-unreadable-denies"),
    ],
)
async def test_grant_reach_denies_when_the_catalog_revision_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, database_catalog: bool, expected: frozenset[str]
) -> None:
    from litellm.proxy import proxy_server

    prisma: Final = _grant_reach_prisma(monkeypatch)
    prisma.db.litellm_config.find_unique = AsyncMock(side_effect=RuntimeError("config db down"))
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: database_catalog)

    assert await MCPRequestHandler.grant_reach(_alpha_grant()) == expected


@pytest.mark.asyncio
async def test_grant_reach_sees_an_allow_all_keys_flip_made_on_another_replica(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_MCPServerTable
    from litellm.proxy.mcp_server import db, mcp_server_manager
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    manager: Final = MCPServerManager()
    manager.registry["open-srv"] = MCPServer(
        server_id="open-srv",
        name="open-srv",
        url="https://open.example/mcp",
        transport=MCPTransport.http,
        allow_all_keys=False,
    )
    flipped: Final = LiteLLM_MCPServerTable(
        server_id="open-srv",
        server_name="open-srv",
        url="https://open.example/mcp",
        transport=MCPTransport.http,
        auth_type="none",
        allow_all_keys=True,
    )
    monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
    monkeypatch.setattr(db, "get_mcp_catalog_revision", AsyncMock(return_value=2))
    monkeypatch.setattr(db, "get_runtime_mcp_server_rows", AsyncMock(return_value=[flipped]))
    _grant_reach_prisma(monkeypatch)

    assert await MCPRequestHandler.grant_reach(_key(mcp_servers=["tickets"])) == frozenset({"tickets", "open-srv"})
