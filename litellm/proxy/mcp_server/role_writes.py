"""What a role may do to an MCP server: the stored row the decision is made on, and what the save must still pass."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException, status

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LitellmUserRoles, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.management.roles.authorize import held, require
from litellm.proxy.management.roles.permissions import NeedsPermissions, NeedsProxyAdmin
from litellm.proxy.mcp_server.db import changed_meanwhile, get_mcp_server
from litellm.proxy.mcp_server.oauth_utils import strip_admin_oauth_url_trust
from litellm.proxy.mcp_server.role_write_rules import (
    EDIT_PERMISSION,
    SERVER_MANAGED,
    edit_needs,
    info_needs,
    not_text,
    written_as,
)

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


@dataclass(frozen=True, slots=True)
class RoleEdit:
    stored: LiteLLM_MCPServerTable  # the row the decision is made on; the save must still find it
    writes: bool  # False when nothing sent differs from what the caller read
    payload: UpdateMCPServerRequest  # what to save: the caller's changes over what is stored
    check: Callable[[LiteLLM_MCPServerTable, LiteLLM_MCPServerTable], None]


def _check_info(caller: UserAPIKeyAuth, changes: Mapping[str, object]) -> None:
    """403 or 400 for changes to ``mcp_info`` that no role, or not these roles, may make."""
    if changes:
        require(caller, info_needs(frozenset(changes)))
    wrong: Final = not_text(changes)
    if wrong:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"mcp_info.{', mcp_info.'.join(wrong)} must be text or null."},
        )


async def prepare_role_edit(
    prisma_client: "PrismaClient",
    payload: UpdateMCPServerRequest,
    fields: frozenset[str],
    caller: UserAPIKeyAuth,
    read: Callable[[LiteLLM_MCPServerTable], Awaitable[Mapping[str, object]]],
) -> RoleEdit | None:
    """None when no role is involved, so the caller applies today's rule.

    ``read`` gives the ``mcp_info`` a GET shows this caller. A key sent back as read is not a change.
    """
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN or held(caller).isdisjoint(EDIT_PERMISSION.values()):
        return None
    sent_info: Final = strip_admin_oauth_url_trust(payload.mcp_info) or {}
    # Names alone decide these, before anything stored is read, so no answer says anything about a stored value.
    admins_only: Final = sorted(fields - SERVER_MANAGED - {"mcp_info"} - EDIT_PERMISSION.keys())
    if admins_only:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": f"Only a proxy admin can change {', '.join(admins_only)}. No role includes it."},
        )
    by_name: Final = frozenset(EDIT_PERMISSION[name] for name in fields & EDIT_PERMISSION.keys())
    if by_name:
        require(caller, NeedsPermissions(by_name))
    stored: Final = await get_mcp_server(prisma_client, payload.server_id, use_writer=True)
    if stored is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": f"MCP Server not found, passed server_id={payload.server_id}"},
        )
    clears_info: Final = "mcp_info" in fields and payload.mcp_info is None
    if clears_info or stored.approval_status not in (None, "active", "approved"):
        require(caller, NeedsProxyAdmin())
    if stored.updated_at is None:
        raise changed_meanwhile()
    shown: Final[Mapping[str, object]] = await read(stored) if sent_info else {}
    changes: Final = {
        key: value for key, value in sent_info.items() if written_as(shown, key) != written_as(sent_info, key)
    }
    _check_info(caller, changes)

    def judge(before: LiteLLM_MCPServerTable, after: LiteLLM_MCPServerTable) -> None:
        needs: Final = edit_needs(fields, stored=before, merged=after, sent=frozenset(changes))
        if needs is not None:
            require(caller, needs)

    judge(stored, stored)
    merged: Final = (
        payload.model_copy(update={"mcp_info": {**(stored.mcp_info or {}), **changes}})
        if "mcp_info" in fields
        else payload
    )

    def check(before: LiteLLM_MCPServerTable, after: LiteLLM_MCPServerTable) -> None:
        # A save that landed since the read would otherwise look like this caller undoing it.
        if before.updated_at != stored.updated_at:
            raise changed_meanwhile()
        judge(before, after)

    return RoleEdit(
        stored=stored,
        writes=bool(changes) or not fields <= SERVER_MANAGED | {"mcp_info"},
        payload=merged,
        check=check,
    )
