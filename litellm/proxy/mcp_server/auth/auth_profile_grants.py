from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, SpecialMCPServerNames, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    TeamNotFoundError,
    get_object_permission,
    personal_key_inherits_team_grants,
    personal_key_owner_teams_with_status,
)
from litellm.proxy.auth.jwt import ClaimReading
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler, is_mcp_admitted_user_subject
from litellm.proxy.mcp_server.mcp_context import get_active_mcp_request_ctx
from litellm.types.mcp_server.auth_profile import RESERVED_PROFILE_ID, profile_id_key
from litellm.types.mcp_server.auth_profile_grants import ConflictingProfileGrant, ProfileGrants, UnreadableGrants


def _is_unreadable(link: str | None, permission: LiteLLM_ObjectPermissionTable | None) -> bool:
    return bool(link) and (permission is None or link != permission.object_permission_id)


async def _agent_permission(caller: UserAPIKeyAuth) -> LiteLLM_ObjectPermissionTable | None:
    if caller.agent_id is None:
        return None
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        return None
    object_permission_id: Final = await MCPRequestHandler.agent_object_permission_id_strict(
        caller.agent_id, prisma_client, user_api_key_cache, fresh=caller.requires_fresh_policy
    )
    if object_permission_id is None:
        return None
    return LiteLLM_ObjectPermissionTable(object_permission_id=object_permission_id)


def _inherits_one_team(caller: UserAPIKeyAuth) -> bool:
    if caller.team_id in (None, "", UI_TEAM_ID):
        return False
    if not caller.jwt_claims:
        return True
    from litellm.proxy.proxy_server import litellm_jwtauth

    teams: Final = ClaimReading(litellm_jwtauth).get_all_jwt_team_ids(caller.jwt_claims)
    return len(frozenset(teams)) <= 1


async def _optional_permission_team(caller: UserAPIKeyAuth) -> LiteLLM_TeamTable | None:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None or getattr(prisma_client, "db", None) is None:
        return None
    try:
        return await MCPRequestHandler.permission_team(caller)
    except TeamNotFoundError:
        return None


def _team_permission(team: LiteLLM_TeamTable) -> LiteLLM_ObjectPermissionTable | None:
    if team.object_permission is not None or not team.object_permission_id:
        return team.object_permission
    return LiteLLM_ObjectPermissionTable(object_permission_id=team.object_permission_id)


_EMPTY_GRANTS: Final[ProfileGrants] = MappingProxyType({})
_TeamGrantEntry: TypeAlias = tuple[LiteLLM_TeamTable, LiteLLM_ObjectPermissionTable | None, ProfileGrants]


def is_non_tool_operation() -> bool:
    ctx: Final = get_active_mcp_request_ctx()
    return ctx is not None and ctx.method.startswith(("prompts/", "resources/", "subscriptions/"))


async def _server_level_servers(
    perm: LiteLLM_ObjectPermissionTable | None, groups: Sequence[str] | None, *, fresh: bool, scoped: bool = False
) -> frozenset[str] | None:
    if scoped and (perm is None or not (perm.mcp_tool_permissions or perm.mcp_toolsets)):
        return None
    from litellm.proxy._types import SpecialMCPServerName
    from litellm.proxy.auth.auth_checks import get_mcp_server_ids_from_access_groups
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if perm is not None and SpecialMCPServerName.all_proxy_servers.value in (perm.mcp_servers or ()):
        return None
    expand: Final = global_mcp_server_manager.expand_permission_list
    servers: Final[set[str]] = set(expand(perm.mcp_servers or [])) if perm else set()  # mutable-ok: frozen on return
    if perm and perm.mcp_access_groups:
        legacy: Final = await MCPRequestHandler.get_mcp_servers_from_access_groups(
            perm.mcp_access_groups, requires_fresh_policy=fresh
        )
        servers.update(legacy)
    if groups:
        raw: Final = await get_mcp_server_ids_from_access_groups(
            access_group_ids=list(groups),
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=fresh,
            strict_errors=True,
            missing="skip",
        )
        servers.update(expand(raw) if raw else ())
    return frozenset(servers)


async def _load_team_grants(
    teams: Sequence[LiteLLM_TeamTable], org_id: str | None, *, fresh: bool
) -> tuple[tuple[_TeamGrantEntry, ...], frozenset[str]] | UnreadableGrants:
    entries: Final[list[_TeamGrantEntry]] = []  # mutable-ok: frozen immediately on return
    candidates: Final[set[str]] = set()  # mutable-ok: frozen immediately on return
    for team in teams:
        if org_id is not None and team.organization_id not in (None, org_id):
            continue
        perm = _team_permission(team)
        if _is_unreadable(team.object_permission_id, perm):
            return UnreadableGrants()
        if perm is not None and "mcp_auth_profiles" not in perm.model_fields_set:
            perm = await _with_grant_column(perm.object_permission_id, fresh=fresh)
            if perm is None:
                return UnreadableGrants()
        stored = await _stored_grants(perm, fresh=fresh) if perm is not None else _EMPTY_GRANTS
        if isinstance(stored, UnreadableGrants):
            return stored
        entries.append((team, perm, stored))
        candidates.update(stored.keys())
    return tuple(entries), frozenset(candidates)


def _merge_peer_team_grants(team_grants: Sequence[ProfileGrants]) -> ProfileGrants:
    by_server: Final[dict[str, dict[str, str]]] = {}  # mutable-ok: accumulates per-server profile ids
    for grant_map in team_grants:
        for server_id, grant in grant_map.items():
            seen = by_server.setdefault(server_id, {})
            for pid in grant.profile_ids if isinstance(grant, ConflictingProfileGrant) else (grant,):
                seen.setdefault(profile_id_key(pid), pid)
    return MappingProxyType(
        {
            sid: next(iter(p.values()))
            if len(p) == 1
            else ConflictingProfileGrant(tuple(sorted(p.values(), key=profile_id_key)))
            for sid, p in by_server.items()
        }
    )


async def _personal_key_team_grants(
    caller: UserAPIKeyAuth, key: LiteLLM_ObjectPermissionTable | None = None
) -> ProfileGrants | None | UnreadableGrants:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if prisma_client is None or getattr(prisma_client, "db", None) is None:
        return None
    fresh: Final = bool(caller.requires_fresh_policy)
    status: Final = await personal_key_owner_teams_with_status(
        caller, prisma_client, user_api_key_cache, proxy_logging_obj, check_db_only=fresh
    )
    if status.unreadable:
        return UnreadableGrants()
    loaded: Final = await _load_team_grants(status.teams, caller.org_id, fresh=fresh)
    if isinstance(loaded, UnreadableGrants):
        return loaded
    per_team_grants, candidate_servers = loaded
    if not candidate_servers:
        return None
    non_tool: Final = is_non_tool_operation()
    key_servers: Final = (
        await _server_level_servers(key, caller.access_group_ids, fresh=fresh, scoped=True) if non_tool else None
    )
    team_grants: Final[list[ProfileGrants]] = []  # mutable-ok: collects per-team effective grants
    admitted_by_teams: Final[set[str]] = set()  # mutable-ok: team-admitted servers
    other_source_admitted: Final[set[str]] = set()  # mutable-ok: servers admitted without team's own grant
    for team, perm, grant in per_team_grants:
        meta = TypeAdapter(Mapping[str, object]).validate_python(team.model_dump().get("metadata") or {})
        source = caller.model_copy(
            update={
                "team_id": team.team_id,
                "org_id": caller.org_id or team.organization_id,
                "access_group_ids": None,
                "team_metadata": meta,
            }
        )
        team_own = await MCPRequestHandler._get_allowed_mcp_servers_for_policy(source, require_readable_policy=True)  # pyright: ignore[reportPrivateUsage]  # reuse team-only server grant lookup
        access = await MCPRequestHandler.get_mcp_server_access(source, require_readable_team_policy=True)
        effective = frozenset(candidate_servers.intersection(access.server_ids))
        if not effective:
            continue
        admitted = effective.intersection(team_own)
        other_source_admitted.update(effective.difference(admitted))
        if key_servers is not None:
            admitted = admitted.intersection(key_servers)
        if non_tool and admitted:
            team_servers = await _server_level_servers(perm, team.access_group_ids, fresh=fresh, scoped=True)
            if team_servers is not None:
                admitted = admitted.intersection(team_servers)
        if not admitted:
            continue
        admitted_by_teams.update(admitted)
        team_grants.append(MappingProxyType({sid: grant.get(sid, RESERVED_PROFILE_ID) for sid in admitted}))
    if not team_grants:
        return None
    conflicts: Final = admitted_by_teams.intersection(other_source_admitted)
    key_groups: Final = (
        await _server_level_servers(None, caller.access_group_ids, fresh=fresh) if caller.access_group_ids else None
    )
    if key_groups:
        conflicts.update(admitted_by_teams.intersection(key_groups))
    if conflicts:
        team_grants.append(MappingProxyType({sid: RESERVED_PROFILE_ID for sid in conflicts}))
    return _merge_peer_team_grants(team_grants) or None


async def _with_grant_column(permission_id: str, *, fresh: bool) -> LiteLLM_ObjectPermissionTable | None:
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        return None
    return await get_object_permission(
        permission_id, prisma_client, user_api_key_cache, check_db_only=fresh, require_profile_grants=True
    )


async def _stored_grants(permission: LiteLLM_ObjectPermissionTable, *, fresh: bool) -> ProfileGrants | UnreadableGrants:
    read: Final = (
        permission
        if "mcp_auth_profiles" in permission.model_fields_set
        else await _with_grant_column(permission.object_permission_id, fresh=fresh)
    )
    if read is None or isinstance(read.mcp_auth_profiles, StoredProfileGrantError):
        return UnreadableGrants()
    return MappingProxyType(dict(read.mcp_auth_profiles or {}))


async def caller_auth_profile_grants(caller: UserAPIKeyAuth | None) -> tuple[ProfileGrants, ...] | UnreadableGrants:
    if caller is None or (
        caller.managed_agent_context is not None and caller.managed_agent_context.mode == "delegated"
    ):
        return ()
    if caller.catalog_key_agent_changed:
        return UnreadableGrants()
    try:
        admitted_subject: Final = is_mcp_admitted_user_subject(caller)
        key_id: Final = None if admitted_subject or caller.is_session_token else caller.object_permission_id
        key: Final = (
            await MCPRequestHandler.key_object_permission_hydrated(caller.take_catalog_key_permission())
            if key_id
            else None
        )
        if _is_unreadable(key_id, key):
            return UnreadableGrants()
        team: Final = (
            await _optional_permission_team(caller) if not admitted_subject and _inherits_one_team(caller) else None
        )
        team_permission: Final = _team_permission(team) if team is not None else None
        if team is not None and _is_unreadable(team.object_permission_id, team_permission):
            return UnreadableGrants()
        inherited_team_grants: Final = (
            await _personal_key_team_grants(caller, key)
            if not admitted_subject
            and not caller.is_session_token
            and not _inherits_one_team(caller)
            and personal_key_inherits_team_grants(caller)
            else None
        )
        if isinstance(inherited_team_grants, UnreadableGrants):
            return UnreadableGrants()
        carriers: Final = tuple(found for found in (await _agent_permission(caller), key, team_permission) if found)
        grants: Final = [await _stored_grants(carrier, fresh=caller.requires_fresh_policy) for carrier in carriers]
        readable: Final = tuple(grant for grant in grants if not isinstance(grant, UnreadableGrants))
        all_grants: Final = (*readable, inherited_team_grants) if inherited_team_grants is not None else readable
        return all_grants if len(readable) == len(grants) else UnreadableGrants()
    except Exception as exc:  # noqa: BLE001  # store and cache backends can raise different read failures
        verbose_proxy_logger.warning("Could not read MCP auth profile grants (%s)", type(exc).__name__)
        verbose_proxy_logger.debug("MCP auth profile grant read failure", exc_info=True)
        return UnreadableGrants()


KeyPermissionReader: TypeAlias = Callable[[UserAPIKeyAuth], Awaitable[LiteLLM_ObjectPermissionTable | None]]


async def _readable_key_permission(
    caller: UserAPIKeyAuth, read_key_permission: KeyPermissionReader
) -> LiteLLM_ObjectPermissionTable | None:
    try:
        return await read_key_permission(caller)
    except Exception as exc:  # noqa: BLE001  # store and cache backends can raise different read failures
        verbose_proxy_logger.warning("Could not read the key permission for a toolset scope (%s)", type(exc).__name__)
        return None


async def toolset_scope_permission(
    caller: UserAPIKeyAuth,
    mcp_servers: Sequence[str],
    mcp_tool_permissions: Mapping[str, list[str]],
    *,
    read_key_permission: KeyPermissionReader = MCPRequestHandler.key_object_permission_hydrated,
) -> LiteLLM_ObjectPermissionTable:
    """The permission that pins a key with no loaded permission row to a toolset, keeping the key's profile grants."""
    key: Final = await _readable_key_permission(caller, read_key_permission) if caller.object_permission_id else None
    if key is not None and SpecialMCPServerNames.no_mcp_servers.value in (key.mcp_servers or ()):
        return key
    grants: Final = (
        {"mcp_auth_profiles": key.mcp_auth_profiles}
        if key is not None and "mcp_auth_profiles" in key.model_fields_set
        else {}
    )
    return LiteLLM_ObjectPermissionTable.model_validate(
        {
            "object_permission_id": "toolset-scope" if key is None else key.object_permission_id,
            "mcp_servers": list(mcp_servers),
            "mcp_tool_permissions": dict(mcp_tool_permissions),
            **grants,
        }
    )
