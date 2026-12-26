"""What a role may name a toolset and put in it."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException, status

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.mcp_server.db import readable_mcp_server, servers_with_accounts
from litellm.proxy.mcp_server.role_write_rules import gateway_only, in_service
from litellm.proxy.mcp_server.toolset_db import list_mcp_toolsets
from litellm.repositories.table_repositories import MCPServerRepository
from litellm.types.mcp import DEFAULT_SUBJECT_TOKEN_TYPE
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetTool

if TYPE_CHECKING:
    from prisma import models as prisma_db_models

    from litellm.proxy.utils import PrismaClient

# What a server reads as when nobody set its token exchange.
_DEFAULT_PROFILE: Final = "rfc8693"


def _entries(tools: Iterable[MCPToolsetTool]) -> frozenset[tuple[str, str]]:
    return frozenset((tool["server_id"], tool["tool_name"]) for tool in tools)


def _as_saved(server: MCPServer) -> LiteLLM_MCPServerTable:
    """What ``gateway_only`` reads of a config file server, without the token exchange defaults it fills in."""
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    profile: Final = server.token_exchange_profile
    subject: Final = server.subject_token_type
    return global_mcp_server_manager.build_mcp_server_table(server).model_copy(
        update={
            "credentials": {"client_id": server.client_id, "client_secret": server.client_secret},
            "authorization_url": server.authorization_url,
            "token_url": server.token_url,
            "token_exchange_profile": None if profile == _DEFAULT_PROFILE else profile,
            "subject_token_type": None if subject == DEFAULT_SUBJECT_TOKEN_TYPE else subject,
        }
    )


def _may_be_added(
    server_id: str, saved: Mapping[str, LiteLLM_MCPServerTable | None], configured: Mapping[str, MCPServer]
) -> bool:
    from_config: Final = configured.get(server_id)
    if from_config is not None and (from_config.additional_auth or gateway_only(_as_saved(from_config))):
        return False
    if server_id not in saved:
        return from_config is not None
    row: Final = saved[server_id]
    return row is not None and not gateway_only(row) and in_service(row.approval_status)


def _refuse_group_name(
    name: str, rows: "Sequence[prisma_db_models.LiteLLM_MCPServerTable]", configured: Mapping[str, MCPServer]
) -> None:
    """A toolset is resolved before an access group of the same name."""
    groups: Final = chain(
        chain.from_iterable(server.access_groups or () for server in configured.values()),
        chain.from_iterable(row.mcp_access_groups or () for row in rows),
    )
    if name in groups:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail={"error": "An MCP access group already uses this name."}
        )


def _refuse_closed_server(
    added: Sequence[MCPToolsetTool],
    rows: "Sequence[prisma_db_models.LiteLLM_MCPServerTable]",
    configured: Mapping[str, MCPServer],
    with_accounts: frozenset[str],
) -> None:
    """A tool in a toolset is usable by whoever is given the toolset, so a server that only a proxy admin may hand
    out stays out of it."""
    server_ids: Final = tuple(dict.fromkeys(tool["server_id"] for tool in added))
    named: Final = frozenset(server_ids)
    saved: Final = {row.server_id: readable_mcp_server(row) for row in rows if row.server_id in named}
    closed: Final = next(
        (each for each in server_ids if each in with_accounts or not _may_be_added(each, saved, configured)), None
    )
    if closed is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": f"Only a proxy admin can add a tool of MCP server '{closed}' to a toolset."},
        )


async def servers_open_to_roles(prisma_client: "PrismaClient", server_ids: Sequence[str]) -> tuple[str, ...]:
    """Which of these servers a role may add a tool of, by the rules the save follows, so a picker lists no tool the
    save refuses."""
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    configured: Final = global_mcp_server_manager.config_mcp_servers
    named: Final = tuple(dict.fromkeys(server_ids))
    asked: Final = frozenset(named)
    rows: Final = await MCPServerRepository(prisma_client, use_writer=True).table.find_many()
    saved: Final = {row.server_id: readable_mcp_server(row) for row in rows if row.server_id in asked}
    with_accounts: Final = await servers_with_accounts(prisma_client.writer_db, named)
    return tuple(each for each in named if each not in with_accounts and _may_be_added(each, saved, configured))


async def check_role_toolset(
    prisma_client: "PrismaClient",
    caller: UserAPIKeyAuth,
    *,
    name: str | None,
    tools: Sequence[MCPToolsetTool] | None,
    toolset_id: str | None = None,
) -> Callable[[MCPToolset], None] | None:
    """Refuses a name or an added tool that no role may use. What the stored toolset already has is not checked again.
    For an edit, pass the result to the write, which runs it on the locked row."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return None
    stored: Final = (
        await list_mcp_toolsets(prisma_client, toolset_ids=[toolset_id], use_writer=True)
        if toolset_id and (tools or name)
        else ()
    )
    kept: Final = _entries(stored[0].tools if stored else ())
    added: Final = tuple(tool for tool in tools or () if (tool["server_id"], tool["tool_name"]) not in kept)
    unchanged: Final = name if stored and stored[0].toolset_name == name else None
    new_name: Final = None if unchanged else name
    if added or new_name:
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

        configured: Final = global_mcp_server_manager.config_mcp_servers
        # Every row, as the request decides how many servers it names and one query binds only so many.
        rows: Final = await MCPServerRepository(prisma_client, use_writer=True).table.find_many()
        if new_name:
            _refuse_group_name(new_name, rows, configured)
        named: Final = tuple(tool["server_id"] for tool in added)
        with_accounts: Final = await servers_with_accounts(prisma_client.writer_db, named)
        _refuse_closed_server(added, rows, configured, with_accounts)
    if toolset_id is None or not (tools or unchanged):
        return None
    sent: Final = _entries(tools or ())
    checked: Final = _entries(added)

    def adds_nothing_unchecked(current: MCPToolset) -> None:
        renamed: Final = unchanged is not None and current.toolset_name != unchanged
        if renamed or not sent - _entries(current.tools) <= checked:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"error": "This toolset was changed while you were editing it. Reload it and try again."},
            )

    return adds_nothing_unchecked
