"""Tests for MCP toolset scope enforcement."""

from collections.abc import Awaitable, Callable
from typing import Dict, Final, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LitellmUserRoles,
    UserAPIKeyAuth,
)


def _make_auth(
    mcp_servers: Optional[List[str]] = None,
    mcp_tool_permissions: Optional[Dict[str, List[str]]] = None,
    mcp_toolsets: Optional[List[str]] = None,
) -> UserAPIKeyAuth:
    op = LiteLLM_ObjectPermissionTable(
        object_permission_id="test",
        mcp_servers=mcp_servers,
        mcp_tool_permissions=mcp_tool_permissions or {},
        mcp_toolsets=mcp_toolsets,
    )
    return UserAPIKeyAuth(
        api_key="sk-test",
        object_permission=op,
    )


def _granted_through_team(*team_toolset_ids: str) -> Callable[[UserAPIKeyAuth], Awaitable[frozenset[str]]]:
    """The real grant resolver over a team that holds ``team_toolset_ids``, with no key access rule."""
    from litellm.proxy.mcp_server.ui_session_utils import granted_toolset_ids

    async def team_permission(context: UserAPIKeyAuth) -> LiteLLM_ObjectPermissionTable:
        return LiteLLM_ObjectPermissionTable(object_permission_id="team-op", mcp_toolsets=list(team_toolset_ids))

    async def granted(context: UserAPIKeyAuth) -> frozenset[str]:
        return await granted_toolset_ids(context, team_object_permission=team_permission, require_key_access=False)

    return granted


class TestApplyToolsetScope:
    """Tests for _apply_toolset_scope helper."""

    @pytest.mark.asyncio
    async def test_restricts_to_toolset_servers_and_tools(self):
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        toolset_perms = {
            "server-a": ["tool1", "tool2"],
            "server-b": ["tool3"],
        }
        with patch(
            "litellm.proxy.mcp_server.server.global_mcp_server_manager.resolve_toolset_tool_permissions",
            new=AsyncMock(return_value=toolset_perms),
        ):
            # Key has been explicitly granted toolset-123 — access check passes.
            auth = _make_auth(
                mcp_servers=["server-a", "server-b", "server-c"],
                mcp_toolsets=["toolset-123"],
            )
            result = await apply_toolset_scope(auth, "toolset-123")

        op = result.object_permission
        assert op is not None
        assert set(op.mcp_servers or []) == {"server-a", "server-b"}
        assert op.mcp_tool_permissions == toolset_perms

        from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
        from litellm.proxy.mcp_server.operations import prepare_context

        manager = MCPServerManager()
        unscoped_open = await manager.operator_open_server_ids(
            auth, allow_all_server_ids=["operator-open-outside-toolset"], submitted_server_ids=[]
        )
        scoped_open = await manager.operator_open_server_ids(
            prepare_context(result).user_api_key_auth,
            allow_all_server_ids=["operator-open-outside-toolset"],
            submitted_server_ids=[],
        )
        assert unscoped_open == {"operator-open-outside-toolset"}
        assert scoped_open == set()
        assert auth.mcp_toolset_id is None

    @pytest.mark.asyncio
    async def test_admin_creates_object_permission_when_none(self):
        """Admin key with object_permission=None can access any toolset."""
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        toolset_perms = {"server-a": ["tool1"]}
        with patch(
            "litellm.proxy.mcp_server.server.global_mcp_server_manager.resolve_toolset_tool_permissions",
            new=AsyncMock(return_value=toolset_perms),
        ):
            auth = UserAPIKeyAuth(
                api_key="sk-test",
                user_role=LitellmUserRoles.PROXY_ADMIN,
                object_permission=None,
            )
            result = await apply_toolset_scope(auth, "toolset-123")

        op = result.object_permission
        assert op is not None
        assert op.mcp_servers == ["server-a"]
        assert op.mcp_tool_permissions == toolset_perms

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "owner_role",
        [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY],
        ids=["proxy_admin", "proxy_admin_viewer"],
    )
    async def test_admin_owned_team_key_without_the_toolset_grant_is_denied(self, owner_role: LitellmUserRoles):
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        team_key: Final = UserAPIKeyAuth(
            api_key="sk-test", team_id="team-a", user_role=owner_role, object_permission=None
        )
        with pytest.raises(HTTPException) as exc_info:
            await apply_toolset_scope(team_key, "toolset-123", granted=_granted_through_team("toolset-other"))

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_team_granted_toolset_is_served_to_a_key_without_its_own_grant(self):
        """A team key whose own row carries no toolset grant is admitted to the toolset its team
        holds (LIT-6029), scoped to that toolset's servers and tools."""
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        toolset_perms = {"server-a": ["tool1"]}
        auth = UserAPIKeyAuth(api_key="sk-test", team_id="team-a", object_permission=None)
        with patch(
            "litellm.proxy.mcp_server.server.global_mcp_server_manager.resolve_toolset_tool_permissions",
            new=AsyncMock(return_value=toolset_perms),
        ):
            result = await apply_toolset_scope(auth, "toolset-123", granted=_granted_through_team("toolset-123"))

        assert result.mcp_toolset_id == "toolset-123"
        assert result.object_permission is not None
        assert result.object_permission.mcp_servers == ["server-a"]
        assert result.object_permission.mcp_tool_permissions == toolset_perms

    @pytest.mark.asyncio
    async def test_a_non_admin_dashboard_session_is_pinned_as_its_admitted_user_instead_of_rewritten(self):
        """The dashboard session acts as its admitted user, whose team grants resolve per source, so a
        team-granted toolset is not capped by the user's own row: the row stays intact and the toolset
        rides along as mcp_toolset_id (LIT-6029)."""
        from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        session = UserAPIKeyAuth(team_id=UI_SESSION_TOKEN_TEAM_ID, user_id="user-1")
        own_row = LiteLLM_ObjectPermissionTable(object_permission_id="user-op", mcp_servers=["server-own"])
        admitted = UserAPIKeyAuth(user_id="user-1", object_permission=own_row)
        admitted.mcp_admitted_user_subject = True
        granted = AsyncMock(return_value=frozenset({"toolset-123"}))
        resolve = AsyncMock(return_value={"server-team": ["tool1"]})
        with patch(
            "litellm.proxy.mcp_server.server.global_mcp_server_manager.resolve_toolset_tool_permissions",
            new=resolve,
        ):
            result = await apply_toolset_scope(
                session, "toolset-123", acting_user=AsyncMock(return_value=admitted), granted=granted
            )

        assert granted.await_args is not None and granted.await_args.args[0].mcp_admitted_user_subject is True
        assert result.mcp_admitted_user_subject is True
        assert result.mcp_toolset_id == "toolset-123"
        assert result.object_permission == own_row
        resolve.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_gateway_admitted_user_without_the_toolset_in_any_source_is_denied(self):
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        admitted = UserAPIKeyAuth(user_id="user-1", object_permission=None)
        admitted.mcp_admitted_user_subject = True
        granted = AsyncMock(return_value=frozenset({"toolset-other"}))
        with pytest.raises(HTTPException) as exc_info:
            await apply_toolset_scope(admitted, "toolset-123", granted=granted)

        assert exc_info.value.status_code == 403
        granted.assert_awaited_once_with(admitted)

    @pytest.mark.asyncio
    async def test_a_resource_scoped_admitted_user_is_denied_a_team_toolset_on_another_server(self):
        """A gateway bearer scoped to server-own (RFC 8707 resource) cannot open a team toolset whose
        servers lie outside that resource, even though the team grants it (Devin Review 4150024267)."""
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        admitted = UserAPIKeyAuth(user_id="user-1", object_permission=None)
        admitted.mcp_admitted_user_subject = True
        admitted.mcp_session_resource_server_ids = ("server-own", "server-own-other")
        admitted.requires_fresh_policy = True
        granted = AsyncMock(return_value=frozenset({"toolset-123"}))
        resolve = AsyncMock(return_value={"server-team": ["tool1"]})
        with patch(
            "litellm.proxy.mcp_server.server.global_mcp_server_manager.resolve_toolset_tool_permissions",
            new=resolve,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await apply_toolset_scope(admitted, "toolset-123", granted=granted)

        assert exc_info.value.status_code == 403
        resolve.assert_awaited_once_with(toolset_ids=["toolset-123"], requires_fresh_policy=True)

    @pytest.mark.asyncio
    async def test_a_resource_scoped_admitted_user_opens_a_toolset_inside_its_resource(self):
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        admitted = UserAPIKeyAuth(user_id="user-1", object_permission=None)
        admitted.mcp_admitted_user_subject = True
        admitted.mcp_session_resource_server_ids = ("server-team",)
        granted = AsyncMock(return_value=frozenset({"toolset-123"}))
        resolve = AsyncMock(return_value={"server-team": ["tool1"], "server-other": ["tool2"]})
        with patch(
            "litellm.proxy.mcp_server.server.global_mcp_server_manager.resolve_toolset_tool_permissions",
            new=resolve,
        ):
            result = await apply_toolset_scope(admitted, "toolset-123", granted=granted)

        assert result.mcp_toolset_id == "toolset-123"
        assert result.mcp_session_resource_server_ids == ("server-team",)
        resolve.assert_awaited_once_with(toolset_ids=["toolset-123"], requires_fresh_policy=False)

    @pytest.mark.asyncio
    async def test_team_grant_for_another_toolset_does_not_admit_a_key_to_this_one(self):
        from litellm.proxy.mcp_server.server import apply_toolset_scope

        auth = _make_auth(mcp_toolsets=[])
        auth.team_id = "team-a"
        with pytest.raises(HTTPException) as exc_info:
            await apply_toolset_scope(auth, "toolset-123", granted=_granted_through_team("toolset-other"))

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_non_admin_no_object_permission_raises_403(self):
        """Non-admin key with object_permission=None is denied (no grants configured)."""
        from starlette.exceptions import HTTPException

        from litellm.proxy.mcp_server.server import apply_toolset_scope

        auth = UserAPIKeyAuth(api_key="sk-test", object_permission=None)
        with pytest.raises(HTTPException) as exc_info:
            await apply_toolset_scope(auth, "toolset-123")
        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    @pytest.mark.parametrize("user_role", [None, LitellmUserRoles.PROXY_ADMIN.value])
    async def test_no_mcp_servers_sentinel_denies_toolset_access(self, user_role):
        """A key scoped to the no-mcp-servers sentinel cannot reach a toolset it
        would otherwise be granted (even as admin); the opt-out covers the
        toolset path, which replaces mcp_servers and would drop the sentinel."""
        from starlette.exceptions import HTTPException

        from litellm.proxy.mcp_server.server import apply_toolset_scope

        op = LiteLLM_ObjectPermissionTable(
            object_permission_id="test",
            mcp_servers=["no-mcp-servers"],
            mcp_toolsets=["toolset-123"],
        )
        auth = UserAPIKeyAuth(api_key="sk-test", object_permission=op, user_role=user_role)

        resolve = AsyncMock(return_value={"server-a": ["tool1"]})
        with patch(
            "litellm.proxy.mcp_server.server.global_mcp_server_manager.resolve_toolset_tool_permissions",
            new=resolve,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await apply_toolset_scope(auth, "toolset-123")

        assert exc_info.value.status_code == 403
        resolve.assert_not_awaited()


class TestFetchMCPToolsetsAccess:
    """Tests for GET /v1/mcp/toolset access control."""

    @pytest.mark.asyncio
    async def test_non_admin_empty_grants_returns_empty(self):
        """Non-admin key with mcp_toolsets=[] must not see any toolsets."""
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            fetch_mcp_toolsets,
        )

        auth = _make_auth(mcp_toolsets=[])
        mock_client = MagicMock()

        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_client,
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.list_mcp_toolsets",
                new=AsyncMock(return_value=[]),
            ) as mock_list,
        ):
            result = await fetch_mcp_toolsets(user_api_key_dict=auth)

        assert result == []
        mock_list.assert_not_called()

    @pytest.mark.asyncio
    async def test_admin_unrestricted_returns_all(self):
        """Admin key with mcp_toolsets absent (None) gets all toolsets."""
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            fetch_mcp_toolsets,
        )

        auth = UserAPIKeyAuth(
            api_key="sk-test",
            user_role=LitellmUserRoles.PROXY_ADMIN,
            object_permission=None,
        )
        fake_toolsets = [MagicMock(), MagicMock()]
        mock_client = MagicMock()

        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_client,
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.list_mcp_toolsets",
                new=AsyncMock(return_value=fake_toolsets),
            ) as mock_list,
        ):
            result = await fetch_mcp_toolsets(user_api_key_dict=auth)

        assert result == fake_toolsets
        mock_list.assert_called_once_with(mock_client)

    @pytest.mark.asyncio
    async def test_non_admin_none_grants_returns_empty(self):
        """Non-admin key with no object_permission (field absent) gets no toolsets."""
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            fetch_mcp_toolsets,
        )

        auth = UserAPIKeyAuth(api_key="sk-test", object_permission=None)
        mock_client = MagicMock()

        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_client,
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.list_mcp_toolsets",
                new=AsyncMock(return_value=[]),
            ) as mock_list,
        ):
            result = await fetch_mcp_toolsets(user_api_key_dict=auth)

        assert result == []
        mock_list.assert_not_called()

    @pytest.mark.asyncio
    async def test_populated_grants_filters_toolsets(self):
        """Key with explicit toolset IDs fetches only those IDs from the DB."""
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            fetch_mcp_toolsets,
        )

        auth = _make_auth(mcp_toolsets=["ts-1", "ts-2"])
        fake_toolsets = [MagicMock(toolset_id="ts-1"), MagicMock(toolset_id="ts-2")]
        mock_client = MagicMock()

        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_client,
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.list_mcp_toolsets",
                new=AsyncMock(return_value=fake_toolsets),
            ) as mock_list,
        ):
            result = await fetch_mcp_toolsets(user_api_key_dict=auth)

        assert len(result) == 2
        mock_list.assert_called_once_with(mock_client, toolset_ids=["ts-1", "ts-2"])

    @pytest.mark.asyncio
    async def test_team_granted_toolsets_are_listed_for_a_key_without_its_own_grant(self):
        """GET /v1/mcp/toolset for a team key lists the team's toolsets (LIT-6029)."""
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            fetch_mcp_toolsets,
        )
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )

        auth = UserAPIKeyAuth(api_key="sk-test", team_id="team-a", object_permission=None)
        team_permission = LiteLLM_ObjectPermissionTable(object_permission_id="team-op", mcp_toolsets=["ts-team"])
        fake_toolsets = [MagicMock(toolset_id="ts-team")]
        mock_client = MagicMock()

        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_client,
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.list_mcp_toolsets",
                new=AsyncMock(return_value=fake_toolsets),
            ) as mock_list,
            patch.object(
                MCPRequestHandler,
                "_get_team_object_permission",
                new=AsyncMock(return_value=team_permission),
            ),
        ):
            result = await fetch_mcp_toolsets(user_api_key_dict=auth)

        assert result == fake_toolsets
        mock_list.assert_called_once_with(mock_client, toolset_ids=["ts-team"])

    @pytest.mark.asyncio
    async def test_admin_with_own_grants_is_not_narrowed_by_a_team_lookup(self):
        """An admin's own grant list is the only filter; no team lookup runs for admins."""
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            fetch_mcp_toolsets,
        )
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )

        auth = _make_auth(mcp_toolsets=["ts-1"])
        auth.user_role = LitellmUserRoles.PROXY_ADMIN
        mock_client = MagicMock()
        own_toolsets = [{"toolset_id": "ts-1", "toolset_name": "own"}]

        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=mock_client,
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.list_mcp_toolsets",
                new=AsyncMock(return_value=own_toolsets),
            ) as mock_list,
            patch.object(
                MCPRequestHandler, "_get_team_object_permission", new=AsyncMock(return_value=None)
            ) as team_lookup,
        ):
            result = await fetch_mcp_toolsets(user_api_key_dict=auth)

        assert result == own_toolsets
        mock_list.assert_called_once_with(mock_client, toolset_ids=["ts-1"])
        team_lookup.assert_not_awaited()


class TestFetchMCPToolsetAccess:
    """Tests for GET /v1/mcp/toolset/{toolset_id} access control."""

    @staticmethod
    async def _fetch(auth: UserAPIKeyAuth, toolset_id: str, team_toolsets: list[str] | None):
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            fetch_mcp_toolset,
        )
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )

        team_permission = (
            LiteLLM_ObjectPermissionTable(object_permission_id="team-op", mcp_toolsets=team_toolsets)
            if team_toolsets is not None
            else None
        )
        toolset = MagicMock(toolset_id=toolset_id)
        with (
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_prisma_client_or_throw",
                return_value=MagicMock(),
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_mcp_toolset",
                new=AsyncMock(return_value=toolset),
            ),
            patch.object(
                MCPRequestHandler,
                "_get_team_object_permission",
                new=AsyncMock(return_value=team_permission),
            ),
        ):
            return await fetch_mcp_toolset(toolset_id=toolset_id, user_api_key_dict=auth)

    @pytest.mark.asyncio
    async def test_team_granted_toolset_detail_is_served_to_a_key_without_its_own_grant(self):
        auth = UserAPIKeyAuth(api_key="sk-test", team_id="team-a", object_permission=None)

        toolset = await self._fetch(auth, "ts-team", team_toolsets=["ts-team"])

        assert toolset.toolset_id == "ts-team"

    @pytest.mark.asyncio
    async def test_toolset_detail_stays_forbidden_when_neither_key_nor_team_holds_it(self):
        from fastapi import HTTPException

        auth = _make_auth(mcp_toolsets=["ts-own"])
        auth.team_id = "team-a"

        with pytest.raises(HTTPException) as exc_info:
            await self._fetch(auth, "ts-withheld", team_toolsets=["ts-team"])

        assert exc_info.value.status_code == 403


class TestToolsetPrefixResolution:
    """Regression for LIT-3419.

    A toolset row names a tool on the server given by its ``server_id``, so the
    stored name is the tool's own name. The live tools come back carrying the
    server's wire prefix, so reconciling them strips that prefix from the LIVE
    name only; the stored name is matched as written. Reducing the stored name
    too renames the tool whenever a native name begins with its own server's
    prefix, which resolves the row to a different tool on the same server.
    """

    # alias, server_name, server_id; the clean-alias row worked before the fix,
    # the hyphenated-alias and no-alias (UUID prefix) rows did not.
    PREFIX_CASES = [
        ("deepwiki", None, "srv-clean"),
        ("deep-wiki", None, "srv-hyphen"),
        (None, None, "117c814c-1a2b-3c4d-9e8f"),
    ]

    @staticmethod
    def _server(alias, server_name, server_id):
        from types import SimpleNamespace

        return SimpleNamespace(
            alias=alias,
            server_name=server_name,
            server_id=server_id,
            short_prefix=None,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("alias, server_name, server_id", PREFIX_CASES)
    async def test_filter_keeps_tools_when_prefix_contains_separator(self, alias, server_name, server_id):
        from mcp.types import Tool as MCPTool

        from litellm.proxy.mcp_server.server import (
            filter_tools_by_key_team_permissions,
        )
        from litellm.proxy.mcp_server.utils import (
            add_server_prefix_to_name,
            get_server_prefix,
        )

        server = self._server(alias, server_name, server_id)
        prefix = get_server_prefix(server)
        live_tools = [
            MCPTool(
                name=add_server_prefix_to_name(name, prefix),
                inputSchema={"type": "object"},
            )
            for name in ("read_wiki_contents", "read_wiki_structure", "not_granted")
        ]
        # Bare names as stored in the toolset / resolved into the permission dict.
        allowed = ["read_wiki_contents", "read_wiki_structure"]

        with (
            patch(
                "litellm.proxy.mcp_server.server.MCPRequestHandler.get_allowed_tools_for_server",
                new=AsyncMock(return_value=allowed),
            ),
            patch(
                "litellm.proxy.mcp_server.operations.global_mcp_server_manager.get_mcp_server_by_id",
                return_value=server,
            ),
        ):
            result = await filter_tools_by_key_team_permissions(
                tools=live_tools,
                server_id=server_id,
                user_api_key_auth=_make_auth(),
            )

        assert sorted(t.name for t in result) == sorted(
            add_server_prefix_to_name(name, prefix) for name in ("read_wiki_contents", "read_wiki_structure")
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("alias, server_name, server_id", PREFIX_CASES)
    async def test_resolve_uses_the_stored_name_as_written(self, alias, server_name, server_id):
        """The row names a tool; resolution must not rewrite that name.

        A name that merely looks prefixed is still the tool's own name, and the
        server is already identified by ``server_id``, so there is nothing for a
        prefix to disambiguate.
        """
        server = self._server(alias, server_name, server_id)
        stored = "read_wiki_contents"

        assert await self._resolve(server, server_id, stored) == {server_id: [stored]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("alias, server_name, server_id", PREFIX_CASES)
    async def test_resolve_keeps_a_name_that_looks_like_its_own_server_prefix(self, alias, server_name, server_id):
        from litellm.proxy.mcp_server.utils import (
            add_server_prefix_to_name,
            get_server_prefix,
        )

        server = self._server(alias, server_name, server_id)
        # A native tool whose own name begins with what the gateway would use as
        # this server's wire prefix.
        stored = add_server_prefix_to_name("read_wiki_contents", get_server_prefix(server))

        assert await self._resolve(server, server_id, stored) == {server_id: [stored]}

    @staticmethod
    async def _resolve(server, server_id, stored):
        from types import SimpleNamespace

        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        toolset = SimpleNamespace(tools=[{"server_id": server_id, "tool_name": stored}])
        cache = MagicMock(
            async_get_cache=AsyncMock(return_value=None),
            async_set_cache=AsyncMock(),
        )
        with (
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager.get_mcp_server_by_id",
                return_value=server,
            ),
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.mcp_state_cache", cache),
            patch(
                "litellm.proxy.mcp_server.toolset_db.list_mcp_toolsets",
                new=AsyncMock(return_value=[toolset]),
            ),
        ):
            return await global_mcp_server_manager.resolve_toolset_tool_permissions(toolset_ids=["ts-1"])

    @pytest.mark.asyncio
    async def test_bare_stored_name_starting_with_server_prefix_stays_granted(self):
        """A native tool whose own name starts with ``{prefix}{separator}``.

        The dashboard persists the bare native name, so resolution must not read
        that leading segment as the server prefix and strip it. Doing so resolves
        the row to a different tool on the same server: the granted tool vanishes
        from the toolset and an ungranted sibling is served under its wire name.
        """
        from mcp.types import Tool as MCPTool

        from litellm.proxy.mcp_server.server import (
            filter_tools_by_key_team_permissions,
        )
        from litellm.proxy.mcp_server.utils import (
            add_server_prefix_to_name,
            get_server_prefix,
            strip_known_server_prefix,
        )

        server = self._server("deepwiki", None, "srv-collide")
        prefix = get_server_prefix(server)
        granted = add_server_prefix_to_name("contents", prefix)
        assert strip_known_server_prefix(granted, server) != granted, (
            "fixture must exercise the collision: the bare native name has to "
            "start with the server's own prefix plus the separator"
        )

        resolved = await self._resolve(server, "srv-collide", granted)

        sibling = "contents"
        live_tools = [
            MCPTool(
                name=add_server_prefix_to_name(name, prefix),
                inputSchema={"type": "object"},
            )
            for name in (granted, sibling)
        ]

        with (
            patch(
                "litellm.proxy.mcp_server.server.MCPRequestHandler.get_allowed_tools_for_server",
                new=AsyncMock(return_value=resolved["srv-collide"]),
            ),
            patch(
                "litellm.proxy.mcp_server.server.global_mcp_server_manager.get_mcp_server_by_id",
                return_value=server,
            ),
        ):
            kept = await filter_tools_by_key_team_permissions(
                tools=live_tools,
                server_id="srv-collide",
                user_api_key_auth=_make_auth(),
            )

        # Exactly the granted tool. ``sibling`` is a different tool on the same
        # server and was never selected, so it must not be reachable through
        # this row even though the stored name is its wire name.
        assert [t.name for t in kept] == [add_server_prefix_to_name(granted, prefix)]

    @pytest.mark.asyncio
    async def test_collision_row_grants_only_the_named_tool_when_no_sibling_exists(
        self,
    ):
        """Without the stripped sibling in the catalog there is nothing to widen.

        Resolution emits both readings of an ambiguous row, but a reading only
        grants a tool that actually exists on the server. A server exposing only
        the self-named tool therefore yields exactly that tool, which is the case
        that used to resolve to nothing at all.
        """
        from mcp.types import Tool as MCPTool

        from litellm.proxy.mcp_server.server import (
            filter_tools_by_key_team_permissions,
        )
        from litellm.proxy.mcp_server.utils import (
            add_server_prefix_to_name,
            get_server_prefix,
        )

        server = self._server("deepwiki", None, "srv-lonely")
        prefix = get_server_prefix(server)
        granted = add_server_prefix_to_name("contents", prefix)

        resolved = await self._resolve(server, "srv-lonely", granted)

        live_tools = [
            MCPTool(
                name=add_server_prefix_to_name(granted, prefix),
                inputSchema={"type": "object"},
            )
        ]

        with (
            patch(
                "litellm.proxy.mcp_server.server.MCPRequestHandler.get_allowed_tools_for_server",
                new=AsyncMock(return_value=resolved["srv-lonely"]),
            ),
            patch(
                "litellm.proxy.mcp_server.server.global_mcp_server_manager.get_mcp_server_by_id",
                return_value=server,
            ),
        ):
            kept = await filter_tools_by_key_team_permissions(
                tools=live_tools,
                server_id="srv-lonely",
                user_api_key_auth=_make_auth(),
            )

        assert [t.name for t in kept] == [add_server_prefix_to_name(granted, prefix)]

    @pytest.mark.asyncio
    async def test_bare_stored_name_without_collision_grants_only_that_tool(self):
        """The ordinary row must stay exact; accepting both readings of an
        ambiguous row must not widen an unambiguous one."""
        from litellm.proxy.mcp_server.utils import get_server_prefix

        server = self._server("deepwiki", None, "srv-clean")
        assert get_server_prefix(server) == "deepwiki"

        resolved = await self._resolve(server, "srv-clean", "read_wiki_contents")

        assert resolved == {"srv-clean": ["read_wiki_contents"]}


class TestMCPActiveToolsetContextVar:
    """Tests for _mcp_active_toolset_id ContextVar — clients cannot inject it."""

    def test_contextvar_default_is_none(self):
        from litellm.proxy.mcp_server.server import mcp_active_toolset_id

        assert mcp_active_toolset_id.get() is None

    def test_contextvar_set_and_reset(self):
        from litellm.proxy.mcp_server.server import mcp_active_toolset_id

        token = mcp_active_toolset_id.set("toolset-abc")
        assert mcp_active_toolset_id.get() == "toolset-abc"
        mcp_active_toolset_id.reset(token)
        assert mcp_active_toolset_id.get() is None

    @pytest.mark.asyncio
    async def test_client_header_is_stripped_in_scope(self):
        """handle_streamable_http_mcp strips x-mcp-toolset-id from scope before passing to session manager."""
        from litellm.proxy.mcp_server.server import (
            handle_streamable_http_mcp,
        )

        scope = {
            "type": "http",
            "path": "/mcp",
            "method": "GET",
            "query_string": b"",
            "headers": [
                (b"authorization", b"Bearer sk-test"),
                (b"x-mcp-toolset-id", b"evil-toolset"),
                (b"content-type", b"application/json"),
            ],
        }
        mock_auth = UserAPIKeyAuth(api_key="sk-test")

        async def fake_receive():
            return {"type": "http.disconnect"}

        async def fake_send(msg):
            pass

        with (
            patch(
                "litellm.proxy.mcp_server.server.extract_mcp_auth_context",
                new=AsyncMock(return_value=(mock_auth, None, [], {}, {}, scope["headers"])),
            ),
            patch(
                "litellm.proxy.mcp_server.server.IPAddressUtils",
                MagicMock(get_mcp_client_ip=MagicMock(return_value="127.0.0.1")),
            ),
            patch(
                "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
                MagicMock(get_mcp_server_by_name=MagicMock(return_value=None)),
            ),
            patch(
                "litellm.proxy.mcp_server.server.MCPDebug",
                MagicMock(
                    maybe_build_debug_headers=MagicMock(return_value=None),
                ),
            ),
            patch(
                "litellm.proxy.mcp_server.server.set_auth_context",
                MagicMock(),
            ),
            patch(
                "litellm.proxy.mcp_server.server._SESSION_MANAGERS_INITIALIZED",
                True,
            ),
            patch(
                "litellm.proxy.mcp_server.server._handle_stale_mcp_session",
                new=AsyncMock(return_value=True),
            ),
        ):
            await handle_streamable_http_mcp(scope, fake_receive, fake_send)

        header_keys = [k for k, _ in scope["headers"]]
        assert b"x-mcp-toolset-id" not in header_keys
        assert b"authorization" in header_keys
        assert b"content-type" in header_keys


@pytest.mark.asyncio
@pytest.mark.usefixtures("grants_database")
@pytest.mark.parametrize(
    ("granted", "permission_loaded", "profile"),
    [
        pytest.param("bots", False, "bots", id="a-key-whose-permission-was-not-loaded-keeps-its-grant"),
        pytest.param("bots", True, "bots", id="a-key-whose-permission-was-loaded-keeps-its-grant"),
        pytest.param(None, False, None, id="a-key-with-no-grant-keeps-the-default-credential"),
    ],
)
async def test_a_toolset_scope_keeps_the_keys_auth_profile_grant(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, permission_loaded: bool, profile: str | None
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.auth_profile_selection import resolve_effective_server
    from litellm.proxy.mcp_server.server import apply_toolset_scope
    from tests._support.mcp_auth_profiles import stored_caller_granted, tickets_server

    async def acting_as_itself(caller: UserAPIKeyAuth) -> UserAPIKeyAuth:
        return caller

    async def granted_the_toolset(caller: UserAPIKeyAuth) -> frozenset[str]:
        return frozenset({"tickets-toolset"})

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    loaded: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id=f"perm-{granted}", mcp_auth_profiles=None if granted is None else {"tickets": granted}
    )
    caller: Final = stored_caller_granted(granted).model_copy(
        update={"object_permission": loaded if permission_loaded else None}
    )
    with patch(
        "litellm.proxy.mcp_server.server.global_mcp_server_manager.resolve_toolset_tool_permissions",
        new=AsyncMock(return_value={"tickets": ["add"]}),
    ):
        scoped: Final = await apply_toolset_scope(
            caller, "tickets-toolset", acting_user=acting_as_itself, granted=granted_the_toolset
        )

    effective: Final = await resolve_effective_server(tickets_server(), scoped)

    assert getattr(effective, "auth_profile_id", type(effective).__name__) == profile


@pytest.mark.asyncio
@pytest.mark.usefixtures("grants_database")
@pytest.mark.parametrize(
    ("cached_without_grants", "carried"),
    [
        pytest.param(False, ({"tickets": "bots"}, True), id="grants-read-with-the-key-are-carried"),
        pytest.param(True, (None, False), id="grants-not-read-with-the-key-are-left-for-the-grant-reader"),
    ],
)
async def test_a_toolset_scope_carries_the_keys_grants_only_when_they_were_read(
    monkeypatch: pytest.MonkeyPatch, cached_without_grants: bool, carried: tuple[dict[str, str] | None, bool]
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.auth.auth_profile_grants import toolset_scope_permission
    from litellm.proxy.mcp_server.auth_profile_selection import resolve_effective_server
    from litellm.redis.stores.auth_cache import AuthObject
    from tests._support.mcp_auth_profiles import (
        ProfileUpstream,
        install_profile_manager,
        profile_manager,
        stored_caller_granted,
        tickets_server,
    )

    install_profile_manager(monkeypatch, profile_manager(tickets_server(), ProfileUpstream()))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    if cached_without_grants:
        await proxy_server.user_api_key_cache.async_set_cache(
            key=AuthObject.object_permission("perm-bots"),
            value=LiteLLM_ObjectPermissionTable(object_permission_id="perm-bots"),
            model_type=LiteLLM_ObjectPermissionTable,
        )
    caller: Final = stored_caller_granted("bots")

    scoped: Final = await toolset_scope_permission(caller, ["tickets"], {"tickets": ["add"]})
    effective: Final = await resolve_effective_server(
        tickets_server(), caller.model_copy(update={"object_permission": scoped})
    )

    assert (scoped.object_permission_id, scoped.mcp_auth_profiles, "mcp_auth_profiles" in scoped.model_fields_set) == (
        "perm-bots",
        *carried,
    )
    assert getattr(effective, "auth_profile_id", None) == "bots"


@pytest.mark.asyncio
@pytest.mark.usefixtures("grants_database")
async def test_a_toolset_scope_still_applies_when_the_keys_permission_row_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.auth.auth_profile_grants import toolset_scope_permission
    from tests._support.mcp_auth_profiles import (
        ProfileUpstream,
        install_profile_manager,
        profile_manager,
        tickets_server,
    )

    install_profile_manager(monkeypatch, profile_manager(tickets_server(), ProfileUpstream()))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    fresh_caller_with_a_missing_row: Final = UserAPIKeyAuth(
        api_key="hashed-key", object_permission_id="perm-missing"
    ).model_copy(update={"requires_fresh_policy": True})

    scoped: Final = await toolset_scope_permission(fresh_caller_with_a_missing_row, ["tickets"], {"tickets": ["add"]})

    assert (scoped.object_permission_id, scoped.mcp_servers, scoped.mcp_tool_permissions) == (
        "toolset-scope",
        ["tickets"],
        {"tickets": ["add"]},
    )


@pytest.mark.asyncio
async def test_a_toolset_scope_hydrates_key_grants_via_injected_reader() -> None:
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server.auth.auth_profile_grants import toolset_scope_permission

    hydrated_read: Final = AsyncMock(
        return_value=LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-key",
            mcp_auth_profiles={"tickets": "ci-bot"},
        )
    )
    caller: Final = UserAPIKeyAuth(api_key="hashed-key", object_permission_id="perm-key")

    scoped: Final = await toolset_scope_permission(
        caller,
        ["tickets"],
        {"tickets": ["add"]},
        read_key_permission=hydrated_read,
    )

    assert (scoped.object_permission_id, scoped.mcp_servers, scoped.mcp_tool_permissions, scoped.mcp_auth_profiles) == (
        "perm-key",
        ["tickets"],
        {"tickets": ["add"]},
        {"tickets": "ci-bot"},
    )
    hydrated_read.assert_awaited_once_with(caller)


@pytest.mark.asyncio
async def test_standard_mcp_toolset_route_sets_toolset_id_and_name_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_context import mcp_active_toolset_id, mcp_active_toolset_name
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.server import handle_streamable_http_mcp
    from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetTool

    toolset: Final = MCPToolset(
        toolset_id="ts-focused-1",
        toolset_name="statsig-readonly",
        tools=[MCPToolsetTool(server_id="srv-statsig", tool_name="get_gate")],
    )
    observed: list[tuple[str | None, str | None, str | None]] = []

    async def fake_streamable_http(scope, receive, send) -> None:
        observed.append((mcp_active_toolset_id.get(), mcp_active_toolset_name.get(), scope.get("_original_path")))
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b'{"ok":true}'})

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(global_mcp_server_manager, "get_toolset_by_name_cached", AsyncMock(return_value=toolset))
    monkeypatch.setattr("litellm.proxy.mcp_server.server.handle_streamable_http_mcp", fake_streamable_http)

    client: Final = TestClient(proxy_server.app)
    response: Final = client.post("/mcp/toolset/statsig-readonly", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})

    assert response.status_code == 200, response.text
    assert observed == [("ts-focused-1", "statsig-readonly", "/mcp/toolset/statsig-readonly")]
    assert mcp_active_toolset_id.get() is None
    assert mcp_active_toolset_name.get() is None
    assert handle_streamable_http_mcp is not None


@pytest.mark.asyncio
async def test_path_toolset_resolution_prefers_registered_server_and_falls_back_to_toolset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import operations, server
    from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetTool

    toolset: Final = MCPToolset(
        toolset_id="ts-focused-2",
        toolset_name="devtooling",
        tools=[MCPToolsetTool(server_id="srv-1", tool_name="get_gate")],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(
        operations.global_mcp_server_manager,
        "get_toolset_by_name_cached",
        AsyncMock(return_value=toolset),
    )

    monkeypatch.setattr(
        operations.global_mcp_server_manager, "get_mcp_server_by_name", lambda name, client_ip=None: None
    )
    assert await server._resolve_path_toolset("/mcp/devtooling", None) == ("ts-focused-2", "devtooling")
    assert await server._resolve_path_toolset("/mcp/a,b", None) is None

    monkeypatch.setattr(
        operations.global_mcp_server_manager,
        "get_mcp_server_by_name",
        lambda name, client_ip=None: MagicMock() if name == "devtooling" else None,
    )
    assert await server._resolve_path_toolset("/mcp/devtooling", None) is None


@pytest.mark.asyncio
async def test_toolset_initialize_scope_advertises_toolset_name_across_multiple_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server import operations, server
    from litellm.proxy.mcp_server.mcp_context import mcp_active_toolset_name, mcp_gateway_server_name
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    servers: Final = [
        MCPServer(
            server_id="srv-a",
            name="statsig",
            url="https://statsig.example.com/mcp",
            transport=MCPTransport.http,
            spec_version="2025-03-26",
            auth_type=MCPAuth.none,
        ),
        MCPServer(
            server_id="srv-b",
            name="datadog",
            url="https://datadog.example.com/mcp",
            transport=MCPTransport.http,
            spec_version="2025-03-26",
            auth_type=MCPAuth.none,
        ),
    ]
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers_from_mcp_server_names", AsyncMock(return_value=servers))
    monkeypatch.setattr(operations, "_merge_gateway_initialize_instructions", lambda allowed_mcp_servers: None)

    token: Final = mcp_active_toolset_name.set("oncall-readonly")
    try:
        async with server._gateway_initialize_instructions_request_scope(
            is_initialize=True,
            user_api_key_auth=None,
            mcp_servers=None,
            client_ip=None,
            scoped_server_endpoint=False,
        ):
            assert mcp_gateway_server_name.get() == "oncall-readonly"
    finally:
        mcp_active_toolset_name.reset(token)

    assert mcp_gateway_server_name.get() is None


def test_parse_mcp_tools_header_and_matching() -> None:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
    from litellm.proxy.mcp_server.utils import parse_mcp_tools_header, tool_matches_requested_allowlist
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    assert parse_mcp_tools_header(None) is None
    assert parse_mcp_tools_header({"X-MCP-Tools": "  "}) is None
    assert parse_mcp_tools_header({"X-MCP-Tools": " get_gate , list_gates "}) == ("get_gate", "list_gates")
    assert MCPRequestHandler.get_mcp_server_auth_headers_from_headers({"x-mcp-tools": "get_gate"}) == {}

    srv: Final = MCPServer(
        server_id="srv-statsig",
        name="statsig",
        alias="statsig",
        url="https://statsig.example.com/mcp",
        transport=MCPTransport.http,
        spec_version="2025-03-26",
        auth_type=MCPAuth.none,
        tool_name_to_display_name={"get_gate": "read_gate"},
    )
    assert tool_matches_requested_allowlist("statsig-get_gate", ("get_gate",), srv) is True
    assert tool_matches_requested_allowlist("statsig-get_gate", ("read_gate",), srv) is True
    assert tool_matches_requested_allowlist("statsig-delete_gate", ("get_gate", "read_gate"), srv) is False


@pytest.mark.asyncio
async def test_x_mcp_tools_narrows_listing_without_widening_permissions(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp.types import Tool

    from litellm.proxy.mcp_server import catalog
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.operations import prepare_context
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    srv: Final = MCPServer(
        server_id="srv-statsig",
        name="statsig",
        alias="statsig",
        url="https://statsig.example.com/mcp",
        transport=MCPTransport.http,
        spec_version="2025-03-26",
        auth_type=MCPAuth.none,
        allowed_tools=["get_gate", "list_gates"],
    )
    upstream_tools: Final = [
        Tool(name="statsig-get_gate", description="Get gate", inputSchema={"type": "object"}),
        Tool(name="statsig-list_gates", description="List gates", inputSchema={"type": "object"}),
        Tool(name="statsig-delete_gate", description="Delete gate", inputSchema={"type": "object"}),
    ]
    monkeypatch.setattr(
        global_mcp_server_manager,
        "get_tools_from_server",
        AsyncMock(return_value=upstream_tools),
    )
    monkeypatch.setattr(global_mcp_server_manager, "record_listed_tools", lambda *args, **kwargs: None)

    context: Final = prepare_context(raw_headers={"x-mcp-tools": "get_gate, delete_gate"})
    result, _outcome = await catalog.get_filtered_server_tools(
        server=srv,
        context=context,
        allowed_mcp_servers=[srv],
        prefetched_oauth_creds={},
    )

    assert [tool.name for tool in result.tools] == ["statsig-get_gate"]
    assert catalog._caller_scope(context, [srv]) != catalog._caller_scope(prepare_context(), [srv])


@pytest.mark.asyncio
async def test_x_mcp_tools_blocks_unlisted_tool_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime, timezone

    from litellm.proxy.mcp_server import operations
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    srv: Final = MCPServer(
        server_id="srv-statsig",
        name="statsig",
        alias="statsig",
        url="https://statsig.example.com/mcp",
        transport=MCPTransport.http,
        spec_version="2025-03-26",
        auth_type=MCPAuth.none,
    )
    monkeypatch.setattr(operations, "resolve_usable_server", AsyncMock(return_value=srv))

    with pytest.raises(HTTPException) as exc_info:
        await operations._execute_mcp_tool(
            name="statsig-delete_gate",
            arguments={},
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            user_api_key_auth=None,
            mcp_auth_header=None,
            mcp_server_auth_headers=None,
            oauth2_headers=None,
            raw_headers={"x-mcp-tools": "get_gate"},
            allowed_mcp_servers=[srv],
            mcp_server=srv,
        )

    assert exc_info.value.status_code == 403
    assert "x-mcp-tools" in str(exc_info.value.detail)


def test_toolset_oauth_protected_resource_discovery() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from litellm.proxy.mcp_server.discoverable_endpoints import router

    test_app: Final = FastAPI()
    test_app.include_router(router)
    client: Final = TestClient(test_app, base_url="https://gateway.example.com")

    standard: Final = client.get("/.well-known/oauth-protected-resource/mcp/toolset/devtooling")
    assert standard.status_code == 200, standard.text
    assert standard.json() == {
        "authorization_servers": ["https://gateway.example.com/mcp"],
        "resource": "https://gateway.example.com/mcp/toolset/devtooling",
    }

    legacy: Final = client.get("/.well-known/oauth-protected-resource/toolset/devtooling/mcp")
    assert legacy.status_code == 200, legacy.text
    assert legacy.json() == {
        "authorization_servers": ["https://gateway.example.com/mcp"],
        "resource": "https://gateway.example.com/toolset/devtooling/mcp",
    }
