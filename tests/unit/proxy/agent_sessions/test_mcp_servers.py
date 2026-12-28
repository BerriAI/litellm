from collections.abc import Sequence
from typing import Final

import pytest

from litellm.proxy._types import MCPTransport, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_access_groups import AgentAccessGroupCeiling
from litellm.proxy.agent_sessions import mcp_servers
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler, MCPServerAccess
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp_server.mcp_server_manager import MCPServer

NAMES: Final = ("linear", "notion", "open")


def _session(asked_for: Sequence[str], *, user_id: str = "alice") -> UserAPIKeyAuth:
    grant: Final = {
        "session_id": "as_1",
        "agent_id": "moyai",
        "team_id": "team-b",
        "user_id": "alice",
        "models": [],
        "mcp_servers": list(asked_for),
    }
    return UserAPIKeyAuth(
        api_key="k",
        key_type="agent_session",
        agent_id="moyai",
        team_id="team-b",
        user_id=user_id,
        permissions={"agent_session": grant},
    )


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> MCPServerManager:
    """The key, team, and person may use linear and notion. ``open`` is an allow-all server."""
    servers: Final = MCPServerManager()
    for name in NAMES:
        servers.registry[f"{name}-id"] = MCPServer(
            server_id=f"{name}-id",
            name=name,
            server_name=name,
            url=f"http://{name}.test",
            transport=MCPTransport.http,
            allow_all_keys=name == "open",
        )

    async def shared_checks(*_: object, **__: object) -> MCPServerAccess:
        return MCPServerAccess(server_ids=("linear-id", "notion-id"))

    monkeypatch.setattr(MCPRequestHandler, "get_mcp_server_access", shared_checks)
    return servers


def _agent_has(monkeypatch: pytest.MonkeyPatch, own: Sequence[str], groups: Sequence[str] | None = None) -> None:
    async def agent_servers(*_: object, **__: object) -> list[str]:
        return list(own)

    async def ceiling(_: str) -> AgentAccessGroupCeiling | None:
        return None if groups is None else AgentAccessGroupCeiling(("g",), frozenset(), frozenset(groups), frozenset())

    monkeypatch.setattr(MCPRequestHandler, "get_allowed_mcp_servers_for_agent", agent_servers)
    monkeypatch.setattr(mcp_servers, "resolve_agent_access_group_ceiling", ceiling)


@pytest.mark.parametrize(
    ("asked_for", "own", "groups", "given"),
    [
        pytest.param(["linear"], ["linear-id", "notion-id"], None, ["linear-id"], id="only what it asked for"),
        pytest.param(["linear-id"], ["linear-id"], None, ["linear-id"], id="asked for by id"),
        pytest.param([], ["linear-id", "notion-id"], None, [], id="asked for nothing, not even allow-all servers"),
        pytest.param(["linear", "notion"], ["notion-id"], None, ["notion-id"], id="agent lacks one"),
        pytest.param(["linear"], [], None, [], id="agent was given none"),
        pytest.param(["linear"], [], ["linear-id"], ["linear-id"], id="agent has it from an access group"),
        pytest.param(["open"], [], None, ["open-id"], id="allow-all server it asked for"),
        pytest.param(["unknown"], ["linear-id"], None, [], id="a server that does not exist"),
    ],
)
async def test_a_session_reaches_the_servers_asked_for_that_the_agent_also_has(
    manager: MCPServerManager,
    monkeypatch: pytest.MonkeyPatch,
    asked_for: Sequence[str],
    own: Sequence[str],
    groups: Sequence[str] | None,
    given: Sequence[str],
) -> None:
    _agent_has(monkeypatch, own, groups)

    assert await manager.get_allowed_mcp_servers(_session(asked_for)) == given


async def test_a_session_whose_grant_does_not_match_its_key_reaches_no_server(
    manager: MCPServerManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    _agent_has(monkeypatch, ["linear-id"])

    assert await manager.get_allowed_mcp_servers(_session(["linear"], user_id="bob")) == []
