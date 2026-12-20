"""An agent acting for a user and a team lists and calls only the tools that the agent, the user, and the team may all
use, whether the agent signs in with a LiteLLM key or with its own Entra token."""

import os
import uuid
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from itertools import chain, product
from types import MappingProxyType
from typing import Final, Literal

import pytest
import yaml
from integration._support.client import Gateway, Scenario
from integration._support.database import scratch_database
from integration._support.entra_agents import Signer, entra_agent_token, entra_signer
from integration._support.mcp import (
    EntryPoint,
    McpCaller,
    McpPeer,
    echo_tool,
    register_mcp,
    scripted_peer,
    tool_calls,
)
from integration._support.mcp_grants import create_agent
from integration._support.process import owned_proxy

SERVERS: Final = ("a", "b", "c")
EVERY_TOOL: Final = frozenset(map("_".join, product(SERVERS, ("read", "write"))))


@dataclass(frozen=True, slots=True)
class Behind:
    """A user or a team the agent says it acts for, and the tools it may use: ``None`` when nothing limits it."""

    tools: frozenset[str] | None = None
    exists: bool = True


AGENTS: Final = (EVERY_TOOL, frozenset({"a_read", "b_read", "b_write"}))
TEAMS: Final = (
    None,
    Behind(),
    Behind(frozenset({"b_read", "b_write", "c_read", "c_write"})),
    Behind(frozenset({"a_read"})),
    Behind(frozenset(), exists=False),
)
USERS: Final = (
    None,
    Behind(),
    Behind(frozenset({"a_read", "a_write", "c_read", "c_write"})),
    Behind(frozenset({"a_write", "b_read", "b_write"})),
)


@dataclass(frozen=True, slots=True)
class World:
    scenario: Scenario
    signer: Signer
    peers: Mapping[str, McpPeer]
    aliases: Mapping[str, str]
    identities: Mapping[str, str]

    def permission(self, tools: frozenset[str]) -> dict[str, object]:
        servers: Final = sorted({tool[0] for tool in tools})
        return {
            "mcp_servers": [self.identities[server] for server in servers],
            "mcp_tool_permissions": {
                self.identities[server]: sorted(tool for tool in tools if tool[0] == server)
                for server in servers
                if not {f"{server}_read", f"{server}_write"} <= tools
            },
        }

    def echoed(self, team: Behind | None, user: Behind | None) -> dict[str, str]:
        def identity(behind: Behind, kind: Literal["team", "user"]) -> str:
            if not behind.exists:
                return f"integration-{uuid.uuid4().hex}"
            limits: Final = {} if behind.tools is None else {"object_permission": self.permission(behind.tools)}
            return self.scenario.team(**limits) if kind == "team" else self.scenario.user(**limits)

        return {
            **({} if team is None else {"x-litellm-team-id": identity(team, "team")}),
            **({} if user is None else {"x-litellm-user-id": identity(user, "user")}),
        }

    def used(self, caller: McpCaller) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        """The tools the caller is shown, the ones it gets an answer from, and the ones a server was asked for."""

        def name(tool: str) -> str:
            return tool if caller.entry == "rest" else f"{self.aliases[tool[0]]}-{tool}"

        for peer in self.peers.values():
            peer.drain()
        shown: Final = caller.list_tools().tools
        listed: Final = frozenset({name(tool): tool for tool in EVERY_TOOL}.get(one, one) for one in shown)
        answered: Final = frozenset(
            tool for tool in EVERY_TOOL if caller.call(name(tool), {"x": 1}, self.identities[tool[0]]).ok
        )
        received: Final = chain.from_iterable(tool_calls(peer.drain()) for peer in self.peers.values())
        return listed, answered, frozenset(str(call["body"]["params"]["name"]) for call in received)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory, session_gateway: Gateway) -> Iterator[World]:
    directory: Final = tmp_path_factory.mktemp("agent-callers")
    config: Final = directory / "agent_callers.yaml"
    with ExitStack() as opened:
        signer: Final = opened.enter_context(entra_signer())
        peers: Final = {
            server: opened.enter_context(scripted_peer(echo_tool(f"{server}_read"), echo_tool(f"{server}_write")))
            for server in SERVERS
        }
        database: Final = opened.enter_context(scratch_database("agentcallers"))
        settings: Final = {"master_key": "os.environ/LITELLM_MASTER_KEY", "store_model_in_db": True}
        config.write_text(yaml.safe_dump({"general_settings": {**settings, **signer.general_settings()}}))
        owned: Final = opened.enter_context(
            owned_proxy(session_gateway, directory, {"DATABASE_URL": database}, config=config)
        )
        scenario: Final = opened.enter_context(replace(owned, database_url=database).scenario())
        aliases: Final = {server: f"{server}{uuid.uuid4().hex[:8]}" for server in SERVERS}
        identities: Final = {server: register_mcp(scenario, peers[server], aliases[server]) for server in SERVERS}
        yield World(scenario, signer, MappingProxyType(peers), MappingProxyType(aliases), MappingProxyType(identities))


def _credential(world: World, sign_in: Literal["key", "entra token"], tools: frozenset[str]) -> str:
    if sign_in == "entra token":
        assert os.environ.get("LITELLM_LICENSE"), (
            "signing in with a JWT is enterprise-only: this case needs LITELLM_LICENSE (CI forwards it); without it "
            "every tool is refused and the failure reads as a regression instead of a missing license"
        )
        return entra_agent_token(world.scenario, world.signer, world.permission(tools))
    agent: Final = create_agent(world.scenario, f"integration-{uuid.uuid4().hex[:10]}", world.permission(tools))
    return world.scenario.key(agent_id=agent, object_permission=world.permission(EVERY_TOOL))


@pytest.mark.timeout(900)
@pytest.mark.parametrize("entry", ("mcp", "rest"))
@pytest.mark.parametrize("sign_in", ("key", "entra token"))
def test_an_agent_reaches_only_what_it_and_the_people_behind_it_may_use(
    world: World, sign_in: Literal["key", "entra token"], entry: EntryPoint
) -> None:
    credentials: Final = {tools: _credential(world, sign_in, tools) for tools in AGENTS}
    cases: Final = tuple(product(AGENTS, TEAMS, USERS))
    expected: Final = {
        (agent, team, user): agent.intersection(
            *(behind.tools for behind in (team, user) if behind is not None and behind.tools is not None)
        )
        for agent, team, user in cases
    }
    used: Final = {
        (agent, team, user): world.used(
            McpCaller(world.scenario.gateway, credentials[agent], entry, headers=world.echoed(team, user))
        )
        for agent, team, user in cases
    }
    wrong: Final = tuple(
        f"agent {sorted(case[0])}, team {case[1]}, user {case[2]}: expected {sorted(expected[case])}, "
        f"listed {sorted(listed)}, answered {sorted(answered)}, asked {sorted(asked)}"
        for case, (listed, answered, asked) in used.items()
        if not listed == answered == asked == expected[case]
    )
    assert not wrong, "\n".join(wrong)
