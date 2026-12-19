from collections.abc import Iterator, Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException, status

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LitellmUserRoles, NewMCPServerRequest, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.management.roles.authorize import CallerRoles, NeedsPermissions, NeedsProxyAdmin, require
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management.roles.untyped import general_setting
from litellm.proxy.mcp_server.db import get_mcp_server, mcp_identifier_is_granted
from litellm.proxy.mcp_server.oauth_utils import strip_admin_oauth_url_trust
from litellm.proxy.mcp_server.role_view import HIDDEN, names_hidden_value
from litellm.proxy.mcp_server.role_write_rules import EDIT_PERMISSION, add_needs, edit_needs, gateway_only

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

_CHANGED_MEANWHILE: Final = "This server changed while you were editing it. Reload it and try again."


def _key_header() -> str | None:
    configured: Final = general_setting("litellm_key_header_name")
    return configured if isinstance(configured, str) else None


def _refuse_hidden_values(payload: NewMCPServerRequest | UpdateMCPServerRequest) -> None:
    if names_hidden_value(payload.model_dump(exclude_unset=True).values()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": f"'{HIDDEN}' stands for a value you cannot see. Send the real value or leave the field out."
            },
        )


def _names_of(server: "MCPServer") -> Iterator[str]:
    return (name.lower() for name in (server.server_id, server.name, server.alias, server.server_name) if name)


async def _identifier_is_claimed(prisma_client: "PrismaClient", identifiers: Sequence[str]) -> bool:
    """A key or team may already be granted this name, so a server that takes it is reachable at once."""
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    registered: Final = global_mcp_server_manager.get_registry().values()
    live: Final = frozenset(chain.from_iterable(map(_names_of, registered)))
    return any(name.lower() in live for name in identifiers) or await mcp_identifier_is_granted(
        prisma_client, identifiers
    )


async def require_to_add(
    prisma_client: "PrismaClient",
    server: NewMCPServerRequest | LiteLLM_MCPServerTable,
    caller: UserAPIKeyAuth,
    roles: CallerRoles,
    refusal: HTTPException,
    permission: Permission = Permission.MCP_SERVER_CREATE,
) -> None:
    """For a server about to serve calls: created, imported or approved."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    await require_to_reach(server, caller, roles, refusal, permission)
    identifiers: Final = tuple(
        name for name in (server.server_id, server.server_name, server.alias) if name is not None and name
    )
    if identifiers and await _identifier_is_claimed(prisma_client, identifiers):
        await require(caller, roles, NeedsPermissions(frozenset({Permission.MCP_SERVER_CONNECTION_UPDATE})), refusal)


async def require_to_reach(
    server: NewMCPServerRequest | LiteLLM_MCPServerTable,
    caller: UserAPIKeyAuth,
    roles: CallerRoles,
    refusal: HTTPException,
    permission: Permission,
) -> None:
    """For a server the gateway is about to connect to, saved or not."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    info_set: Final = frozenset(key for key, value in (server.mcp_info or {}).items() if value is not None)
    needs: Final = add_needs(server, info_set, permission=permission, key_header=_key_header())
    await require(caller, roles, needs, refusal)
    if isinstance(server, NewMCPServerRequest):
        _refuse_hidden_values(server)


async def require_to_borrow_credentials(
    server_id: str, caller: UserAPIKeyAuth, roles: CallerRoles, refusal: HTTPException
) -> None:
    """A test under a saved server's id uses its credentials, so it is open only where a role may edit that server."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    from litellm.proxy.proxy_server import prisma_client

    stored: Final = await get_mcp_server(prisma_client, server_id, use_writer=True) if prisma_client else None
    if stored is None or gateway_only(stored, _key_header()):
        await require(caller, roles, NeedsProxyAdmin(), refusal)


async def require_to_create(
    prisma_client: "PrismaClient",
    payload: NewMCPServerRequest,
    caller: UserAPIKeyAuth,
    roles: CallerRoles,
    refusal: HTTPException,
) -> None:
    """Only a proxy admin picks a new server's id: grants outlive the server they were written for."""
    if payload.server_id is not None:
        await require(caller, roles, NeedsProxyAdmin(), refusal)
    await require_to_add(prisma_client, payload, caller, roles, refusal)


async def require_to_edit(
    prisma_client: "PrismaClient",
    payload: UpdateMCPServerRequest,
    fields: frozenset[str],
    caller: UserAPIKeyAuth,
    roles: CallerRoles,
    refusal: HTTPException,
) -> LiteLLM_MCPServerTable:
    """The stored server the check was made on. The write must be conditional on its ``updated_at``."""
    if (await roles.held()).isdisjoint(EDIT_PERMISSION.values()):
        raise refusal
    stored: Final = await get_mcp_server(prisma_client, payload.server_id, use_writer=True)
    if stored is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": f"MCP Server not found, passed server_id={payload.server_id}"},
        )
    clears_info: Final = "mcp_info" in fields and payload.mcp_info is None
    needs: Final = (
        NeedsProxyAdmin()
        if clears_info or stored.approval_status not in (None, "active", "approved")
        else edit_needs(
            fields,
            frozenset(payload.mcp_info or {}),
            stored=stored,
            merged=stored.model_copy(update={name: getattr(payload, name) for name in fields - {"mcp_info"}}),
            key_header=_key_header(),
        )
    )
    await require(caller, roles, needs, refusal)
    _refuse_hidden_values(payload)
    if stored.updated_at is None:
        raise changed_meanwhile()
    return stored


def merged_info(payload: UpdateMCPServerRequest, stored: LiteLLM_MCPServerTable) -> Mapping[str, object]:
    """A role changes single keys, so the rest of the stored info stays, including which OAuth URLs an admin trusted."""
    return {**(stored.mcp_info or {}), **(strip_admin_oauth_url_trust(payload.mcp_info) or {})}


def changed_meanwhile() -> HTTPException:
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"error": _CHANGED_MEANWHILE})


async def require_to_decide(
    server: LiteLLM_MCPServerTable, caller: UserAPIKeyAuth, roles: CallerRoles, refusal: HTTPException
) -> None:
    """Nobody decides their own submission, and an unknown submitter could be the reviewer."""
    own: Final = server.submitted_by is None or server.submitted_by == caller.user_id
    await require(
        caller,
        roles,
        NeedsProxyAdmin() if own else NeedsPermissions(frozenset({Permission.MCP_SUBMISSION_DECIDE})),
        refusal,
    )
