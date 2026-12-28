"""Which MCP servers a session reaches, among those LiteLLM's shared checks already allow its key."""

from collections.abc import Sequence
from typing import Final, Protocol

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_access_groups import resolve_agent_access_group_ceiling
from litellm.proxy.agent_sessions.permissions import session_grant
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler


class McpServers(Protocol):
    def expand_permission_list(self, identifiers: list[str]) -> Sequence[str]: ...  # mutable-ok: matches the manager

    def get_allow_all_keys_server_ids(self) -> Sequence[str]: ...


async def session_mcp_servers(
    session_auth: UserAPIKeyAuth, allowed: Sequence[str], servers: McpServers
) -> Sequence[str]:
    """What the session asked for and the agent was given by name, since an agent with no list is otherwise free."""
    grant: Final = session_grant(session_auth)
    if grant is None or not grant.mcp_servers:
        return ()
    ceiling: Final = await resolve_agent_access_group_ceiling(grant.agent_id)
    agent_servers: Final = frozenset(
        (
            *await MCPRequestHandler.get_allowed_mcp_servers_for_agent(session_auth),
            *(ceiling.mcp_server_ids if ceiling is not None else ()),
            *servers.get_allow_all_keys_server_ids(),
        )
    )
    asked_for: Final = frozenset(servers.expand_permission_list(list(grant.mcp_servers)))
    return tuple(server for server in allowed if server in asked_for and server in agent_servers)
