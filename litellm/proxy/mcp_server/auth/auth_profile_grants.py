from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, SpecialMCPServerNames, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import ObjectPermissionNotFoundError, TeamNotFoundError, get_object_permission
from litellm.proxy.auth.jwt import ClaimReading
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler, is_mcp_admitted_user_subject
from litellm.types.mcp_server.auth_profile_grants import ProfileGrants, UnreadableGrants


@dataclass(frozen=True, slots=True)
class OmittedCustomAuthGrants(UnreadableGrants):
    """A custom auth handler supplied a permission with no stored row and no profile field."""

    other_carriers: tuple[ProfileGrants, ...]


def _supplied_permission(caller: UserAPIKeyAuth) -> LiteLLM_ObjectPermissionTable | None:
    if not caller.authenticated_by_custom_auth or caller.via_virtual_key:
        return None
    permission: Final = caller.object_permission
    return None if _is_unreadable(caller.object_permission_id, permission) else permission


def _is_database_free() -> bool:
    from litellm.proxy.proxy_server import database_url_configured, prisma_client

    return not database_url_configured and prisma_client is None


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


async def _with_grant_column(permission_id: str, *, fresh: bool) -> LiteLLM_ObjectPermissionTable | None:
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        return None
    return await get_object_permission(
        permission_id, prisma_client, user_api_key_cache, check_db_only=fresh, require_profile_grants=True
    )


async def _stored_or_supplied(
    supplied: LiteLLM_ObjectPermissionTable, *, fresh: bool
) -> LiteLLM_ObjectPermissionTable | None:
    if _is_database_free() or (not fresh and "mcp_auth_profiles" in supplied.model_fields_set):
        return supplied
    try:
        return await _with_grant_column(supplied.object_permission_id, fresh=fresh)
    except ObjectPermissionNotFoundError:
        return supplied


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
        supplied: Final = _supplied_permission(caller) if key_id else None
        key: Final = (
            await _stored_or_supplied(supplied, fresh=caller.requires_fresh_policy)
            if supplied is not None
            else await MCPRequestHandler.key_object_permission_hydrated(caller.take_catalog_key_permission())
            if key_id
            else None
        )
        if _is_unreadable(key_id, key):
            return UnreadableGrants()
        omitted: Final = key is not None and key is supplied and "mcp_auth_profiles" not in key.model_fields_set
        team: Final = (
            await _optional_permission_team(caller) if not admitted_subject and _inherits_one_team(caller) else None
        )
        team_permission: Final = _team_permission(team) if team is not None else None
        if team is not None and _is_unreadable(team.object_permission_id, team_permission):
            return UnreadableGrants()
        key_carrier: Final = None if omitted else key
        carriers: Final = tuple(
            found for found in (await _agent_permission(caller), key_carrier, team_permission) if found
        )
        grants: Final = [await _stored_grants(carrier, fresh=caller.requires_fresh_policy) for carrier in carriers]
        readable: Final = tuple(grant for grant in grants if not isinstance(grant, UnreadableGrants))
        if len(readable) != len(grants):
            return UnreadableGrants()
        return OmittedCustomAuthGrants(other_carriers=readable) if omitted else readable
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
