from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias
from uuid import uuid4

from fastapi import HTTPException, status
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.call_kwargs import optional_str
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.object_permission import (
    DecodedProfileGrants,
    LiteLLM_ObjectPermissionTable,
    StoredProfileGrantError,
)
from litellm.proxy._types import CommonProxyErrors
from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import requested_grants
from litellm.proxy.management_helpers.mcp_auth_profile_grants import (
    AmbiguousProfile,
    TooManyGrants,
    UnknownProfile,
    UnknownServer,
    UnreachableServer,
    describe_grant_error,
    describe_stranded_grant,
)
from litellm.proxy.management_helpers.object_permission_utils import (
    ObjectPermissionUpsert,
    new_permission_row,
    validated_new_permission,
)
from litellm.repositories.mcp_auth_profile_grant_repository import (
    GRANT_LOCK_WAIT,
    GRANT_TX_MARGIN,
    GrantOwner,
    GrantPermissionChanged,
    GrantsWritten,
    NewOwner,
    NothingWritten,
    OwnerMissing,
    PermissionGrantWrite,
    RawQueries,
    bounded_lock_wait,
    is_lock_contention,
    stored_grants,
    write_grants_in,
)
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.types.mcp_server.auth_profile import MCPAuthProfile
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.management_endpoints.key_requests import GenerateKeyRequest, UpdateKeyRequest

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.models.verification_token import LiteLLM_VerificationToken
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import KeyWriter, PrismaClient

GRANT_LOCK_BUSY: Final = "Another request is changing this MCP server. Retry in a few seconds."
DUPLICATE_KEY: Final = "A key with this value already exists."
KEY_CHANGED: Final = "The key changed while this update was running. Retry the request."
GRANTS_UNREADABLE: Final = (
    "This key's MCP auth profile grants could not be read. Retry, or send mcp_auth_profiles to replace them."
)
_WRITTEN_ELSEWHERE: Final = ("soft_budget", "project_id", "access_group_ids")
REACH_CHANGE_NOT_YET: Final = (
    "A key with MCP auth profile grants cannot change its MCP reach together with soft_budget or project_id yet."
)
REGENERATE_REACH_CHANGE: Final = (
    "A key with MCP auth profile grants cannot change its MCP reach on /key/regenerate yet. Change it on /key/update."
)
_KEY_OWNER_FIELDS: Final = frozenset({"team_id", "user_id", "agent_id", "organization_id", "access_group_ids"})
_MCP_REACH_FIELDS: Final = frozenset({"mcp_servers", "mcp_access_groups", "mcp_tool_permissions", "mcp_toolsets"})


def _refused(status_code: int, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"error": message})


def _refuse_grants_with(field: str | None) -> None:
    if field is not None:
        raise _refused(status.HTTP_400_BAD_REQUEST, f"mcp_auth_profiles cannot be set together with {field} yet.")


def requested_new_key_grants(data: GenerateKeyRequest, caller: UserAPIKeyAuth) -> Mapping[str, str] | None:
    grants: Final = requested_grants(data.object_permission, caller)
    if not grants:
        return None
    written_elsewhere: Final = {
        "soft_budget": data.soft_budget,
        "project_id": data.project_id,
        "access_group_ids": data.access_group_ids,
    }
    _refuse_grants_with(next((name for name, value in written_elsewhere.items() if value is not None), None))
    return grants


def requested_key_update_grants(data: UpdateKeyRequest, caller: UserAPIKeyAuth) -> Mapping[str, str] | None:
    grants: Final = requested_grants(data.object_permission, caller)
    if grants is not None:
        _refuse_grants_with(next((name for name in _WRITTEN_ELSEWHERE if name in data.model_fields_set), None))
    return grants


def _config_profiles() -> Mapping[str, Sequence[MCPAuthProfile]]:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    return {
        server_id: server.additional_auth or ()
        for server_id, server in global_mcp_server_manager.config_mcp_servers.items()
    }


async def granted_key_writer(
    prisma_client: "PrismaClient | None",
    grants: Mapping[str, str],
    permission: object,
    *,
    team_id: str | None,
    org_id: str | None,
    user_id: str | None,
    agent_id: str | None,
) -> "KeyWriter":
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )
    fields: Final = await validated_new_permission(as_str_mapping(permission) or {}, prisma_client)
    object_permission_id: Final = str(uuid4())
    reach: Final = await MCPRequestHandler.grant_reach(
        LiteLLM_ObjectPermissionTable.model_validate({**fields, "object_permission_id": object_permission_id}),
        team_id=team_id,
        org_id=org_id,
        user_id=user_id,
        agent_id=agent_id,
    )
    intent: Final = PermissionGrantWrite(
        permission=new_permission_row(fields), grants=grants, reachable=reach, config_profiles=_config_profiles()
    )
    return _GrantedKeyWriter(prisma_client, intent, NewOwner(object_permission_id))


async def key_update_grant_write(
    prisma_client: "PrismaClient",
    grants: Mapping[str, str] | None,
    key: "LiteLLM_VerificationToken",
    sent: Mapping[str, object],
    permission: ObjectPermissionUpsert | None,
) -> PermissionGrantWrite | None:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    if not grants and key.object_permission_id is None:
        return None
    sent_permission: Final = as_str_mapping(sent.get("object_permission")) or {}
    owners: Final = key.model_copy(update={field: sent[field] for field in _KEY_OWNER_FIELDS & sent.keys()})
    current: Final[Mapping[str, object]] = key.model_dump(include=set(_KEY_OWNER_FIELDS))
    moves: Final = _sends_change(current, sent, _KEY_OWNER_FIELDS)
    may_change_reach: Final = moves or not _MCP_REACH_FIELDS.isdisjoint(sent_permission)
    if grants is None and not (may_change_reach and await _profiles_in_use()):
        return None
    stored: Final = await _stored_permission(prisma_client, key.object_permission_id)
    if grants is None and (
        stored.mcp_auth_profiles is None
        or not (
            moves
            or _sends_change(stored.model_dump(include=set(_MCP_REACH_FIELDS)), sent_permission, _MCP_REACH_FIELDS)
        )
    ):
        return None
    reach: Final = await MCPRequestHandler.grant_reach(
        stored.model_copy(update=sent_permission),
        team_id=owners.team_id,
        org_id=optional_str(sent.get("organization_id", current.get("organization_id"))),
        user_id=owners.user_id,
        agent_id=owners.agent_id,
        access_group_ids=owners.access_group_ids or (),
    )
    record: Final = {} if permission is None else permission.record
    return PermissionGrantWrite(
        permission={field: value for field, value in record.items() if field != "object_permission_id"},
        grants=grants or {},
        reachable=reach,
        config_profiles=_config_profiles(),
        keep_stored=grants is None,
    )


def _sends_change(current: Mapping[str, object], sent: Mapping[str, object], fields: frozenset[str]) -> bool:
    return any(_as_reach(sent[field]) != _as_reach(current.get(field)) for field in fields & sent.keys())


async def refuse_regenerate_reach_change(
    prisma_client: "PrismaClient",
    key: "LiteLLM_VerificationToken",
    sent: Mapping[str, object],
    permission: ObjectPermissionUpsert | None,
) -> None:
    if await key_update_grant_write(prisma_client, None, key, sent, permission) is not None:
        raise _refused(status.HTTP_400_BAD_REQUEST, REGENERATE_REACH_CHANGE)


def _as_reach(value: object) -> object:
    by_server: Final = as_str_mapping(value)
    if by_server is None:
        return _tool_set(value)
    return {server: _tool_set(tools) for server, tools in by_server.items()} or None


def _tool_set(value: object) -> object:
    if isinstance(value, (list, tuple)):
        entries: Final[Sequence[object]] = value
        return frozenset(entries) or None
    return value or None


async def _profiles_in_use() -> bool:
    from litellm.proxy.mcp_server.auth_profile_selection import has_auth_profiles
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    servers: Final = await global_mcp_server_manager.catalog.list()
    return any(has_auth_profiles(server) for server in servers.values())


async def _stored_permission(
    prisma_client: "PrismaClient", object_permission_id: str | None
) -> LiteLLM_ObjectPermissionTable:
    stored: Final = (
        await ObjectPermissionRepository(prisma_client).find_by_object_permission_id(
            object_permission_id, use_writer=True
        )
        if object_permission_id
        else None
    )
    return stored or LiteLLM_ObjectPermissionTable(object_permission_id=object_permission_id or str(uuid4()))


StoredKeyGrants: TypeAlias = Mapping[str, DecodedProfileGrants]


# interface-ok: the one read key responses show stored grants from
async def shown_key_grants(database: RawQueries, object_permission_ids: Iterable[str | None]) -> StoredKeyGrants:
    """The stored grants of these permission rows, in one read; none and no read while no server has auth profiles."""
    permission_ids: Final = tuple(pid for pid in object_permission_ids if pid)
    if not permission_ids or not await _profiles_in_use():
        return {}
    return await stored_grants(database, permission_ids)


def granted_profiles(grants: StoredKeyGrants, object_permission_id: str | None) -> DecodedProfileGrants | None:
    return None if object_permission_id is None else grants.get(object_permission_id)


class _LockContended(Exception):
    pass


@asynccontextmanager
async def grant_transaction(prisma_client: "PrismaClient") -> AsyncGenerator["PrismaTransaction"]:
    try:
        async with prisma_client.writer_db.tx(timeout=GRANT_LOCK_WAIT + GRANT_TX_MARGIN) as tx:
            await bounded_lock_wait(tx, GRANT_LOCK_WAIT)
            yield tx
    except Exception as error:
        if not is_lock_contention(error):
            raise
        verbose_proxy_logger.info("MCP auth profile grant write lock contended: %s", type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail={"error": GRANT_LOCK_BUSY}
        ) from _LockContended()  # the driver's own lock timeout reads as a database outage to an error chain walk


async def write_key_grants(
    tx: "PrismaTransaction", intent: PermissionGrantWrite, owner: GrantOwner | NewOwner
) -> str | None:
    written: Final = await write_grants_in(tx, intent, owner)
    match written:
        case GrantsWritten(object_permission_id=object_permission_id):
            return object_permission_id
        case NothingWritten():
            return None
        case UnreachableServer() if intent.keep_stored:
            raise _refused(status.HTTP_400_BAD_REQUEST, describe_stranded_grant(written))
        case TooManyGrants() | UnreachableServer() | UnknownServer() | UnknownProfile() | AmbiguousProfile():
            raise _refused(status.HTTP_400_BAD_REQUEST, describe_grant_error(written))
        case StoredProfileGrantError():
            raise _refused(status.HTTP_503_SERVICE_UNAVAILABLE, GRANTS_UNREADABLE)
        case OwnerMissing():
            raise _refused(status.HTTP_404_NOT_FOUND, "Key not found.")
        case GrantPermissionChanged():
            raise _refused(status.HTTP_409_CONFLICT, KEY_CHANGED)
        case _:
            assert_never(written)


@dataclass(frozen=True, slots=True)
class _GrantedKeyWriter:
    prisma_client: "PrismaClient"
    intent: PermissionGrantWrite
    owner: NewOwner

    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken":
        from prisma.errors import UniqueViolationError

        try:
            async with grant_transaction(self.prisma_client) as tx:
                object_permission_id: Final = await write_key_grants(tx, self.intent, self.owner)
                return await tx.litellm_verificationtoken.create(
                    data={**data, "object_permission_id": object_permission_id},
                    include={"litellm_budget_table": True},
                )
        except UniqueViolationError as error:
            raise _refused(status.HTTP_409_CONFLICT, DUPLICATE_KEY) from error
