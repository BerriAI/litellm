import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import groupby
from typing import TYPE_CHECKING, Final
from uuid import uuid4

import anyio
from cachetools import TTLCache
from fastapi import HTTPException

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.management.teams.authz import is_team_admin, is_team_member
from litellm.proxy.management_helpers.object_permission_utils import (
    _resolve_team_allowed_mcp_servers,  # pyright: ignore[reportPrivateUsage]  # shared object-permission resolver
    get_team_allowed_mcp_servers,
    invalidate_cached_object_permissions,
)
from litellm.proxy.mcp_server.access_request_models import (
    CreateMCPAccessRequestBody,
    MCPAccessRequestListResponse,
    MCPAccessRequestRecord,
    MCPAccessRequestStatus,
    MCPCatalogAccessStatus,
    MCPCatalogResponse,
    MCPCatalogServerItem,
    ReviewMCPAccessRequestBody,
)
from litellm.proxy.mcp_server.exceptions import MCPServerListError, MCPUpstreamAuthError
from litellm.proxy.mcp_server.ui_session_utils import build_effective_auth_contexts, is_ui_session_credential
from litellm.proxy.mcp_server.utils import (
    is_tool_allowed_for_server,
    server_applies_tool_allowlist,
    strip_known_server_prefix,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.chunked_in import find_many_in

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy._types import LiteLLM_TeamTableCachedObj
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
    from litellm.proxy.utils import PrismaClient, ProxyLogging
    from litellm.repositories.prisma_protocols import TableActions
    from litellm.types.mcp_server.mcp_server_manager import MCPServer
    from litellm.types.mcp_server.tool_registry import MCPTool


_MAX_CONCURRENT_TOOL_PROBES: Final = 8
_TOOL_PROBE_CACHE_TTL_SECONDS: Final = 5
_TOOL_PROBE_CACHE_MAX_SERVERS: Final = 1024
_MAX_REQUEST_LIST_LIMIT: Final = 200


@dataclass(frozen=True, slots=True)
class _Grant:
    old_permission_id: str | None
    permission_id: str
    target: "prisma_models.LiteLLM_TeamTable | prisma_models.LiteLLM_UserTable"


def _is_admin(caller: UserAPIKeyAuth) -> bool:
    return caller.user_role == LitellmUserRoles.PROXY_ADMIN


def _has_mcp_access_request_approval_capability(_caller: UserAPIKeyAuth, _server: "MCPServer | None") -> bool:
    return False


def _metadata_owner(server: "MCPServer") -> str | None:
    owner: Final[object] = (server.mcp_info or {}).get("owner")
    return owner if isinstance(owner, str) and owner else None


def _can_review(caller: UserAPIKeyAuth, server: "MCPServer | None") -> bool:
    return (
        _is_admin(caller)
        or _has_mcp_access_request_approval_capability(caller, server)
        or bool(
            server is not None and caller.user_id and caller.user_id in (server.created_by, _metadata_owner(server))
        )
    )


def authorize_mcp_access_request_approver(user_api_key_dict: UserAPIKeyAuth, server: "MCPServer | None") -> None:
    if not _can_review(user_api_key_dict, server):
        raise HTTPException(status_code=403, detail="Only the server owner or a proxy admin can decide this request.")


def _actor(caller: UserAPIKeyAuth) -> str:
    if caller.user_id is not None:
        return caller.user_id
    if _is_admin(caller):
        return "proxy_admin"
    raise HTTPException(status_code=403, detail="An identified user is required to request MCP access.")


def _can_see_team(caller: UserAPIKeyAuth, team_id: str) -> bool:
    return _is_admin(caller) or is_ui_session_credential(caller) or caller.team_id in (None, team_id)


async def _team_for_caller(
    db: "PrismaTransaction", caller: UserAPIKeyAuth, team_id: str, *, require_admin: bool = False
) -> "LiteLLM_TeamTableCachedObj":
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    if not _can_see_team(caller, team_id):
        raise HTTPException(status_code=403, detail="This key cannot act for the requested team.")
    row: Final = await db.litellm_teamtable.find_unique(where={"team_id": team_id}, include={"object_permission": True})
    if row is None:
        raise HTTPException(status_code=404, detail="Team not found.")
    team: Final = LiteLLM_TeamTableCachedObj.model_validate(row.model_dump())
    _validate_team_membership(caller, team, require_admin=require_admin)
    return team


def _validate_team_membership(
    caller: UserAPIKeyAuth, team: "LiteLLM_TeamTableCachedObj", *, require_admin: bool
) -> None:
    if require_admin and not (_is_admin(caller) or is_team_admin(caller, team)):
        raise HTTPException(status_code=403, detail="Only a team admin can request access for this team.")
    if not (_is_admin(caller) or is_team_member(caller, team)):
        raise HTTPException(status_code=403, detail="You are not a member of the requested team.")


async def _catalog_member_teams(
    db: "PrismaTransaction", caller: UserAPIKeyAuth, user: "prisma_models.LiteLLM_UserTable | None"
) -> tuple["LiteLLM_TeamTableCachedObj", ...]:
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    if user is None:
        return ()
    rows: Final = (
        await db.litellm_teamtable.find_unique(where={"team_id": team_id}, include={"object_permission": True})
        for team_id in dict.fromkeys(user.teams)
        if _can_see_team(caller, team_id)
    )
    teams: Final = tuple([LiteLLM_TeamTableCachedObj.model_validate(row.model_dump()) async for row in rows if row])
    return tuple(team for team in teams if is_team_member(caller, team))


def _server_label(server: "MCPServer") -> str:
    return server.server_name or server.name


def _description(server: "MCPServer") -> str | None:
    description: Final[object] = (server.mcp_info or {}).get("description")
    return description if isinstance(description, str) else None


def _matches(server: "MCPServer", search: str) -> bool:
    return any(
        search in value.casefold()
        for value in (server.server_id, _server_label(server), server.alias, _description(server))
        if value
    )


def _catalog_item(
    server: "MCPServer",
    granted: bool,
    pending: tuple["prisma_models.LiteLLM_MCPAccessRequest", ...],
    tool_names: tuple[str, ...],
) -> MCPCatalogServerItem:
    status: Final[MCPCatalogAccessStatus] = "granted" if granted else "pending" if pending else "not_granted"
    return MCPCatalogServerItem(
        server_id=server.server_id,
        server_name=_server_label(server),
        alias=server.alias,
        description=_description(server),
        owner=server.created_by or _metadata_owner(server),
        tool_names=tool_names,
        transport=server.transport,
        auth_type=server.auth_type,
        access_status=status,
        pending_request_id=pending[0].request_id if pending and not granted else None,
        personal_request_pending=any(row.target_type == "user" for row in pending),
        pending_request_team_ids=tuple(sorted({row.team_id for row in pending if row.team_id is not None})),
    )


async def _claim(
    db: "PrismaTransaction",
    request_id: str,
    caller: UserAPIKeyAuth,
    servers: Mapping[str, "MCPServer"],
    status: MCPAccessRequestStatus,
    body: ReviewMCPAccessRequestBody,
) -> "prisma_models.LiteLLM_MCPAccessRequest":
    table: Final = db.litellm_mcpaccessrequest
    initial: Final = await table.find_unique(where={"request_id": request_id})
    if initial is None:
        raise HTTPException(status_code=404, detail="MCP access request not found.")
    authorize_mcp_access_request_approver(caller, servers.get(initial.server_id))
    changed: Final = await table.update_many(
        where={"request_id": request_id, "status": "pending"},
        data={
            "status": status,
            "reviewed_by": _actor(caller),
            "reviewed_at": datetime.now(UTC),
            "review_notes": body.review_notes,
        },
    )
    if changed != 1:
        raise HTTPException(status_code=409, detail="MCP access request has already been decided.")
    row: Final = await table.find_unique(where={"request_id": request_id})
    if row is None:
        raise HTTPException(status_code=404, detail="MCP access request not found.")
    return row


async def _copy_shared_permission(db: "PrismaTransaction", permission_id: str) -> str:
    await db.query_raw(
        'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE "object_permission_id" = $1 FOR UPDATE',
        permission_id,
    )
    references: Final = await db.query_raw(
        """
        SELECT EXISTS (
            SELECT 1 FROM "LiteLLM_VerificationToken" WHERE "object_permission_id" = $1
        ) OR EXISTS (
            SELECT 1 FROM "LiteLLM_UserTable" WHERE "object_permission_id" = $1
            UNION ALL
            SELECT 1 FROM "LiteLLM_TeamTable" WHERE "object_permission_id" = $1
            UNION ALL
            SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE "object_permission_id" = $1
            UNION ALL
            SELECT 1 FROM "LiteLLM_AgentsTable" WHERE "object_permission_id" = $1
            UNION ALL
            SELECT 1 FROM "LiteLLM_ProjectTable" WHERE "object_permission_id" = $1
            UNION ALL
            SELECT 1 FROM "LiteLLM_EndUserTable" WHERE "object_permission_id" = $1
            OFFSET 1
        ) AS shared
        """,
        permission_id,
    )
    if references[0]["shared"] is not True:
        return permission_id
    new_permission_id: Final = str(uuid4())
    copied: Final = await db.execute_raw(
        """
        INSERT INTO "LiteLLM_ObjectPermissionTable"
        SELECT (jsonb_populate_record(source, jsonb_build_object('object_permission_id', $2::text))).*
        FROM "LiteLLM_ObjectPermissionTable" AS source
        WHERE source."object_permission_id" = $1
        """,
        permission_id,
        new_permission_id,
    )
    if copied != 1:
        raise HTTPException(status_code=409, detail="The target's permissions changed. Retry the approval.")
    return new_permission_id


async def _merge_permission(db: "PrismaTransaction", permission_id: str | None, server_id: str) -> str:
    if permission_id is None:
        created: Final = await db.litellm_objectpermissiontable.create(data={"mcp_servers": [server_id]})
        return created.object_permission_id
    target_permission_id: Final = await _copy_shared_permission(db, permission_id)
    changed: Final = await db.execute_raw(
        """
        UPDATE "LiteLLM_ObjectPermissionTable"
        SET "mcp_servers" = CASE
            WHEN 'no-mcp-servers' = ANY("mcp_servers") THEN ARRAY[$2]
            WHEN $2 = ANY("mcp_servers") THEN "mcp_servers"
            ELSE array_append("mcp_servers", $2)
        END
        WHERE "object_permission_id" = $1
        """,
        target_permission_id,
        server_id,
    )
    if changed != 1:
        raise HTTPException(status_code=409, detail="The target's permissions changed. Retry the approval.")
    return target_permission_id


async def _grant_team(db: "PrismaTransaction", team_id: str, server_id: str) -> _Grant:
    await db.query_raw('SELECT 1 FROM "LiteLLM_TeamTable" WHERE "team_id" = $1 FOR UPDATE', team_id)
    table: Final = db.litellm_teamtable
    team: Final = await table.find_unique(where={"team_id": team_id}, include={"object_permission": True})
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found.")
    permission_id: Final = await _merge_permission(db, team.object_permission_id, server_id)
    updated: Final = (
        await table.update(
            where={"team_id": team_id},
            data={"object_permission_id": permission_id},
            include={"object_permission": True},
        )
        if team.object_permission_id != permission_id
        else await table.find_unique(where={"team_id": team_id}, include={"object_permission": True})
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Team not found.")
    return _Grant(team.object_permission_id, permission_id, updated)


async def _grant_user(db: "PrismaTransaction", user_id: str, server_id: str) -> _Grant:
    await db.query_raw('SELECT 1 FROM "LiteLLM_UserTable" WHERE "user_id" = $1 FOR UPDATE', user_id)
    table: Final = db.litellm_usertable
    user: Final = await table.find_unique(where={"user_id": user_id})
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    permission_id: Final = await _merge_permission(db, user.object_permission_id, server_id)
    if user.object_permission_id != permission_id:
        await table.update(where={"user_id": user_id}, data={"object_permission_id": permission_id})
    return _Grant(user.object_permission_id, permission_id, user)


async def _grant_request(db: "PrismaTransaction", row: "prisma_models.LiteLLM_MCPAccessRequest") -> _Grant:
    if row.target_type == "user" and row.target_user_id:
        return await _grant_user(db, row.target_user_id, row.server_id)
    if row.target_type == "team" and row.team_id:
        return await _grant_team(db, row.team_id, row.server_id)
    raise HTTPException(status_code=409, detail="MCP access request has no valid grant target.")


async def _refresh_grant(
    grant: _Grant, user_api_key_cache: "UserApiKeyCache", proxy_logging_obj: "ProxyLogging"
) -> None:
    from prisma.models import LiteLLM_UserTable

    from litellm.proxy.management_endpoints.team_endpoints import refresh_cached_team

    await invalidate_cached_object_permissions((grant.old_permission_id, grant.permission_id), user_api_key_cache)
    if isinstance(grant.target, LiteLLM_UserTable):
        user_id: Final = grant.target.user_id
        await evict_and_broadcast((AuthObject.user_object_permission(user_id).key, user_id), user_api_key_cache)
    else:
        await refresh_cached_team(grant.target, user_api_key_cache, proxy_logging_obj)


async def _find_user(db: "PrismaTransaction", user_id: str | None) -> "prisma_models.LiteLLM_UserTable | None":
    if user_id is None:
        return None
    return await db.litellm_usertable.find_unique(where={"user_id": user_id}, include={"object_permission": True})


class MCPAccessRequestService:
    def __init__(self, manager: "MCPServerManager") -> None:
        self.manager = manager
        self._tool_probe_slots: Final = asyncio.Semaphore(_MAX_CONCURRENT_TOOL_PROBES)
        self._tool_probe_cache: Final = TTLCache[tuple[str, str], tuple[str, ...]](
            maxsize=_TOOL_PROBE_CACHE_MAX_SERVERS, ttl=_TOOL_PROBE_CACHE_TTL_SECONDS
        )

    async def _permission_grants(
        self, permission: LiteLLM_ObjectPermissionTable | None, client: "PrismaClient"
    ) -> frozenset[str]:
        if permission is None:
            return frozenset()
        direct: Final = await _resolve_team_allowed_mcp_servers(permission, prisma_client=client)
        toolsets: Final = (
            await self.manager.resolve_toolset_tool_permissions(toolset_ids=permission.mcp_toolsets)
            if permission.mcp_toolsets
            else {}
        )
        return frozenset(direct).union(toolsets)

    async def _granted(
        self,
        client: "PrismaClient",
        *,
        team: "LiteLLM_TeamTableCachedObj | None" = None,
        user: "prisma_models.LiteLLM_UserTable | None" = None,
    ) -> frozenset[str]:
        open_servers: Final = frozenset(self.manager.get_allow_all_keys_server_ids())
        if team is not None:
            base: Final = await get_team_allowed_mcp_servers(team, prisma_client=client)
            toolsets: Final = team.object_permission.mcp_toolsets if team.object_permission is not None else None
            extra: Final = await self.manager.resolve_toolset_tool_permissions(toolset_ids=toolsets) if toolsets else {}
            return open_servers.union(base, extra)
        permission: Final = (
            LiteLLM_ObjectPermissionTable.model_validate(user.object_permission.model_dump())
            if user is not None and user.object_permission is not None
            else None
        )
        return open_servers.union(await self._permission_grants(permission, client))

    async def _catalog_tool_names(
        self, server: "MCPServer", registered_tools: Mapping[str, "MCPTool"], catalog_identity: str
    ) -> tuple[str, ...]:
        if server_applies_tool_allowlist(server):
            return tuple(
                sorted({name for name in server.allowed_tools or () if is_tool_allowed_for_server(name, server)})
            )

        registered_names: Final = tuple(
            strip_known_server_prefix(tool.name, server)
            for tool in registered_tools.values()
            if tool.server_id == server.server_id
        )
        if registered_names:
            return tuple(sorted({name for name in registered_names if is_tool_allowed_for_server(name, server)}))

        upstream_names: Final = await self._probe_tool_names(server, catalog_identity)
        return tuple(sorted({name for name in upstream_names if is_tool_allowed_for_server(name, server)}))

    async def _probe_tool_names(self, server: "MCPServer", catalog_identity: str) -> tuple[str, ...]:
        key: Final = (catalog_identity, server.server_id)
        if (cached := self._tool_probe_cache.get(key)) is not None:
            return cached
        async with self._tool_probe_slots:
            if (queued_result := self._tool_probe_cache.get(key)) is not None:
                return queued_result
            try:
                with anyio.fail_after(2):
                    tools: Final = await self.manager.get_tools_from_server(server, add_prefix=False)
                names: Final = tuple(tool.name for tool in tools)
            except (MCPServerListError, MCPUpstreamAuthError, TimeoutError):
                self._tool_probe_cache[key] = ()
                return ()
            self._tool_probe_cache[key] = names
            return names

    async def list_catalog(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: "PrismaClient",
        team_id: str | None = None,
        search: str | None = None,
        only_ungranted: bool = False,
    ) -> MCPCatalogResponse:
        caller: Final = user_api_key_dict
        async with prisma_client.db.tx() as db:
            team: Final = await _team_for_caller(db, caller, team_id) if team_id is not None else None
            user: Final = await _find_user(db, caller.user_id) if team is None else None
            member_teams: Final = await _catalog_member_teams(db, caller, user)
            pending_where: Final = (
                {"target_type": "team", "team_id": team_id}
                if team_id is not None
                else {"target_type": "user", "target_user_id": user.user_id}
                if user is not None
                else None
            )
            pending: Final = (
                await db.litellm_mcpaccessrequest.find_many(
                    where={**pending_where, "status": "pending"}, order={"created_at": "desc"}
                )
                if pending_where is not None
                else ()
            )
            team_pending: Final = await find_many_in(
                db.litellm_mcpaccessrequest,
                "team_id",
                (member_team.team_id for member_team in member_teams),
                where={"target_type": "team", "status": "pending"},
            )
        pending_by_server: Final = {
            server_id: tuple(rows)
            for server_id, rows in groupby(
                sorted((*pending, *team_pending), key=lambda row: (row.server_id, row.created_at), reverse=True),
                key=lambda row: row.server_id,
            )
        }
        async with self.manager.catalog.operation() as snapshot:
            target_grants: Final = await self._granted(prisma_client, team=team, user=user)
            team_grants: Final = await asyncio.gather(
                *(self._granted(prisma_client, team=member_team) for member_team in member_teams)
            )
            live_team_ids: Final = frozenset(member_team.team_id for member_team in member_teams)
            context_grants: Final = (
                await asyncio.gather(
                    *(
                        self.manager.get_allowed_mcp_servers(context)
                        for context in await build_effective_auth_contexts(caller)
                        if context.team_id is None or context.team_id in live_team_ids or _is_admin(caller)
                    )
                )
                if team is None
                else ()
            )
            granted: Final = target_grants.union(*team_grants, *context_grants)
            visible_servers: Final = tuple(
                server
                for server in sorted(
                    snapshot.servers.values(), key=lambda server: (_server_label(server).casefold(), server.server_id)
                )
                if server.discoverable
                and (not only_ungranted or server.server_id not in granted)
                and _matches(server, (search or "").casefold())
            )
            tool_names: Final = await asyncio.gather(
                *(self._catalog_tool_names(server, snapshot.tools, snapshot.identity) for server in visible_servers)
            )
            servers: Final = tuple(
                _catalog_item(server, server.server_id in granted, pending_by_server.get(server.server_id, ()), names)
                for server, names in zip(visible_servers, tool_names, strict=True)
            )
        return MCPCatalogResponse(servers=servers, team_id=team_id, total=len(servers))

    async def create_request(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: "PrismaClient",
        body: CreateMCPAccessRequestBody,
    ) -> MCPAccessRequestRecord:
        from prisma.errors import UniqueViolationError

        caller: Final = user_api_key_dict
        team_id: Final = body.team_id
        async with self.manager.catalog.operation() as snapshot:
            server: Final = snapshot.servers.get(body.server_id)
            if server is None or not server.discoverable:
                raise HTTPException(status_code=404, detail="MCP server not found.")
            try:
                async with prisma_client.db.tx() as db:
                    team: Final = (
                        await _team_for_caller(db, caller, team_id, require_admin=True) if team_id is not None else None
                    )
                    user: Final = await _find_user(db, caller.user_id) if team is None else None
                    if team is None and user is None:
                        raise HTTPException(
                            status_code=400, detail="A proxy user account is required for this request."
                        )
                    if server.server_id in await self._granted(prisma_client, team=team, user=user):
                        raise HTTPException(status_code=409, detail="The target already has access to this MCP server.")
                    target: Final = (
                        {"target_type": "team", "team_id": team.team_id}
                        if team is not None
                        else {"target_type": "user", "target_user_id": caller.user_id}
                    )
                    pending: Final = await db.litellm_mcpaccessrequest.find_first(
                        where={
                            **target,
                            "server_id": server.server_id,
                            "status": "pending",
                        }
                    )
                    if pending is not None:
                        raise HTTPException(
                            status_code=409, detail="An access request for this target and server is already pending."
                        )
                    row: Final = await db.litellm_mcpaccessrequest.create(
                        data={
                            "request_id": str(uuid4()),
                            "server_id": server.server_id,
                            "server_name": _server_label(server),
                            "target_type": "team" if team is not None else "user",
                            "target_user_id": user.user_id if user is not None else None,
                            "team_id": team_id,
                            "team_alias": team.team_alias if team is not None else None,
                            "requested_by": _actor(caller),
                            "reason": body.reason,
                            "status": "pending",
                            "requested_by_email": caller.user_email or (user.user_email if user is not None else None),
                        }
                    )
            except UniqueViolationError as exc:
                raise HTTPException(
                    status_code=409, detail="An access request for this target and server is already pending."
                ) from exc
        return _record(row, caller, server)

    async def list_requests(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: "PrismaClient",
        status: MCPAccessRequestStatus | None = None,
        team_id: str | None = None,
        server_id: str | None = None,
    ) -> MCPAccessRequestListResponse:
        caller: Final = user_api_key_dict
        async with self.manager.catalog.operation() as snapshot, prisma_client.db.tx() as db:
            rows: Final = await _visible_requests(caller, db, snapshot.servers, team_id, server_id)
            selected_rows: Final = (
                await _visible_requests(caller, db, snapshot.servers, team_id, server_id, status)
                if status is not None and len(rows) == _MAX_REQUEST_LIST_LIMIT
                else tuple(row for row in rows if status is None or row.status == status)
            )
        records: Final = tuple(_record(row, caller, snapshot.servers.get(row.server_id)) for row in selected_rows)
        return MCPAccessRequestListResponse(
            requests=records,
            total=len(records),
            pending_count=sum(row.status == "pending" for row in rows),
            approved_count=sum(row.status == "approved" for row in rows),
            denied_count=sum(row.status == "denied" for row in rows),
        )

    async def approve_request(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: "PrismaClient",
        request_id: str,
        body: ReviewMCPAccessRequestBody,
        user_api_key_cache: "UserApiKeyCache",
        proxy_logging_obj: "ProxyLogging",
    ) -> MCPAccessRequestRecord:
        async with self.manager.catalog.operation() as snapshot, prisma_client.db.tx() as db:
            row: Final = await _claim(db, request_id, user_api_key_dict, snapshot.servers, "approved", body)
            server: Final = snapshot.servers.get(row.server_id)
            if server is None:
                raise HTTPException(status_code=404, detail="MCP server not found.")
            grant: Final = await _grant_request(db, row)
        await _refresh_grant(grant, user_api_key_cache, proxy_logging_obj)
        return _record(row, user_api_key_dict, server)

    async def deny_request(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: "PrismaClient",
        request_id: str,
        body: ReviewMCPAccessRequestBody,
    ) -> MCPAccessRequestRecord:
        async with self.manager.catalog.operation() as snapshot, prisma_client.db.tx() as db:
            row: Final = await _claim(db, request_id, user_api_key_dict, snapshot.servers, "denied", body)
        return _record(row, user_api_key_dict, snapshot.servers.get(row.server_id))


def _record(
    row: "prisma_models.LiteLLM_MCPAccessRequest", caller: UserAPIKeyAuth, server: "MCPServer | None"
) -> MCPAccessRequestRecord:
    return MCPAccessRequestRecord.model_validate(row).model_copy(
        update={"can_review": row.status == "pending" and _can_review(caller, server)}
    )


@dataclass(frozen=True, slots=True)
class _RecentRequests:
    table: "TableActions[prisma_models.LiteLLM_MCPAccessRequest]"

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence["prisma_models.LiteLLM_MCPAccessRequest"]:
        return await self.table.find_many(where=where, order={"created_at": "desc"}, take=_MAX_REQUEST_LIST_LIMIT)


async def _visible_requests(
    caller: UserAPIKeyAuth,
    db: "PrismaTransaction",
    servers: Mapping[str, "MCPServer"],
    team_id: str | None,
    server_id: str | None,
    status: MCPAccessRequestStatus | None = None,
) -> tuple["prisma_models.LiteLLM_MCPAccessRequest", ...]:
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    table: Final = _RecentRequests(db.litellm_mcpaccessrequest)
    status_where: Final = {"status": status} if status is not None else {}
    where: Final = {
        **status_where,
        **({"team_id": team_id} if team_id is not None else {}),
        **({"server_id": server_id} if server_id is not None else {}),
    }
    if _is_admin(caller):
        return tuple(await table.find_many(where=where))
    if caller.user_id is None:
        return ()
    user: Final = await db.litellm_usertable.find_unique(where={"user_id": caller.user_id})
    own_rows: Final = await table.find_many(where={**where, "requested_by": caller.user_id})
    candidate_teams: Final = await find_many_in(
        db.litellm_teamtable,
        "team_id",
        (
            candidate
            for candidate in (user.teams if user is not None else ())
            if _can_see_team(caller, candidate) and (team_id is None or candidate == team_id)
        ),
    )
    team_rows: Final = await find_many_in(
        table,
        "team_id",
        (
            team.team_id
            for team in candidate_teams
            if is_team_member(caller, LiteLLM_TeamTableCachedObj.model_validate(team.model_dump()))
        ),
        where={**status_where, **({"server_id": server_id} if server_id is not None else {})} or None,
    )
    review_rows: Final = await find_many_in(
        table,
        "server_id",
        (
            server.server_id
            for server in servers.values()
            if _can_review(caller, server) and (server_id is None or server.server_id == server_id)
        ),
        where={**status_where, **({"team_id": team_id} if team_id is not None else {})} or None,
    )
    unique: Final = {row.request_id: row for row in (*own_rows, *team_rows, *review_rows)}
    return tuple(sorted(unique.values(), key=lambda row: row.created_at, reverse=True)[:_MAX_REQUEST_LIST_LIMIT])
