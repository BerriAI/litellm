from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException, status

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import NewMCPServerRequest, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.management.roles.authorize import CallerRoles, NeedsProxyAdmin, require
from litellm.proxy.management.roles.untyped import general_setting
from litellm.proxy.mcp_server.db import get_mcp_server
from litellm.proxy.mcp_server.oauth_utils import strip_admin_oauth_url_trust
from litellm.proxy.mcp_server.role_view import HIDDEN, names_hidden_value
from litellm.proxy.mcp_server.role_write_rules import EDIT_PERMISSION, edit_needs

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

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
