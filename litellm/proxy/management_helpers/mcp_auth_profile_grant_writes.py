from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException, status

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import GRANTS_FIELD
from litellm.proxy.management_helpers.mcp_auth_profile_grants import describe_grant_error
from litellm.repositories.mcp_auth_profile_grant_repository import (
    GRANT_LOCK_WAIT,
    GRANT_TX_MARGIN,
    GrantOwner,
    GrantsWritten,
    NewOwner,
    OwnerMissing,
    PermissionGrantWrite,
    bounded_lock_wait,
    is_lock_contention,
    write_grants_in,
)
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.types.mcp_server.auth_profile import MCPAuthProfile

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

GRANT_LOCK_BUSY: Final = "Another request is changing this MCP server or these grants. Retry in a few seconds."
_PLACEHOLDER_ID: Final = "pending"


class LockContended(Exception):
    """The cause a busy-lock 409 carries, so the engine's lock-timeout error under it does not read as an outage."""


def grant_transaction_timeout() -> timedelta:
    """Longer than a grant's lock wait, so a held lock answers 409 before the transaction itself expires."""
    return GRANT_LOCK_WAIT + GRANT_TX_MARGIN


@asynccontextmanager
async def grant_transaction(prisma_client: "PrismaClient") -> AsyncGenerator["PrismaTransaction", None]:
    """One transaction whose lock waits are bounded, so a held server lock answers 409 instead of hanging."""
    try:
        async with prisma_client.tx(timeout=grant_transaction_timeout()) as tx:
            await bounded_lock_wait(
                tx,  # pyright: ignore[reportArgumentType]  # prisma_client.tx() yields PrismaTransaction at runtime
                GRANT_LOCK_WAIT,
            )
            yield tx  # pyright: ignore[reportReturnType]  # prisma_client.tx() yields PrismaTransaction at runtime
    except Exception as error:
        if not is_lock_contention(error):
            raise
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail={"error": GRANT_LOCK_BUSY}
        ) from LockContended()


async def write_grants_or_refuse(
    tx: "PrismaTransaction", intent: PermissionGrantWrite, owner: GrantOwner | NewOwner
) -> GrantsWritten:
    """The one grant write. A refusal raises, so the caller's transaction rolls back every other write."""
    result: Final = await write_grants_in(tx, intent, owner)
    if isinstance(result, GrantsWritten):
        return result
    if isinstance(result, OwnerMissing):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail={"error": "The grant holder was not found."})
    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": describe_grant_error(result)})


async def write_grants_bounded(
    tx: "PrismaTransaction", intent: PermissionGrantWrite, owner: GrantOwner | NewOwner
) -> GrantsWritten:
    """The grant write inside a transaction the route already opened: lock waits bounded, a busy lock a 409."""
    try:
        await bounded_lock_wait(tx, GRANT_LOCK_WAIT)
        return await write_grants_or_refuse(tx, intent, owner)
    except HTTPException:
        raise
    except Exception as error:
        if not is_lock_contention(error):
            raise
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail={"error": GRANT_LOCK_BUSY}
        ) from LockContended()


def config_profiles() -> Mapping[str, Sequence[MCPAuthProfile]]:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    return {
        server_id: server.additional_auth or ()
        for server_id, server in global_mcp_server_manager.config_mcp_servers.items()
    }


async def effective_permission(
    prisma_client: "PrismaClient", existing_object_permission_id: str | None, sent: Mapping[str, object]
) -> LiteLLM_ObjectPermissionTable:
    """The permission the holder will have once this request is written, for working out what it may reach."""
    stored: Final = (
        await ObjectPermissionRepository(prisma_client).find_by_object_permission_id(
            existing_object_permission_id, use_writer=True
        )
        if existing_object_permission_id
        else None
    )
    base: Final = stored or LiteLLM_ObjectPermissionTable(object_permission_id=_PLACEHOLDER_ID)
    changes: Final = {
        field: value
        for field, value in sent.items()
        if (value is not None or field in MCP_REACH_FIELDS)
        and field in LiteLLM_ObjectPermissionTable.model_fields
        and field not in _KEPT_FIELDS
    }
    return base.model_copy(update=changes)


_KEPT_FIELDS: Final = frozenset({"object_permission_id", GRANTS_FIELD})
MCP_REACH_FIELDS: Final = frozenset({"mcp_servers", "mcp_access_groups", "mcp_tool_permissions", "mcp_toolsets"})


def changes_mcp_reach(permission: object) -> bool:
    """True when an object_permission payload touches any field that determines reachable MCP servers."""
    if permission is None:
        return False
    if isinstance(permission, Mapping):
        return any(field in permission for field in MCP_REACH_FIELDS)
    return any(getattr(permission, field, None) is not None for field in MCP_REACH_FIELDS)


async def grant_write_intent(
    grants: Mapping[str, str],
    permission_fields: Mapping[str, object],
    effective: LiteLLM_ObjectPermissionTable,
    *,
    team_id: str | None = None,
    org_id: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
    access_group_ids: Sequence[str] = (),
    agent_access_group_ids: Sequence[str] = (),
) -> PermissionGrantWrite:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    reachable: Final = await MCPRequestHandler.grant_reach(
        effective,
        frozenset(grants),
        team_id=team_id,
        org_id=org_id,
        user_id=user_id,
        agent_id=agent_id,
        access_group_ids=access_group_ids,
        agent_access_group_ids=agent_access_group_ids,
    )
    return PermissionGrantWrite(
        permission=permission_fields,
        grants=grants,
        reachable=reachable,
        config_profiles=config_profiles(),
    )
