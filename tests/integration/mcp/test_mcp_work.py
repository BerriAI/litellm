from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Final, Literal

import pytest
from integration._support.client import Gateway, Scenario, string_value
from integration._support.mcp import EntryPoint, McpCaller, echo_tool, register_mcp, scripted_peer
from integration._support.mcp_grants import create_agent, delete_end_user
from integration._support.mcp_work_meter import Totals, Work, WorkMeter, metered_gateway

Action = Literal["first list", "list", "call"]
Grants = Literal["team", "every level"]
Case = tuple[int, tuple[Grants, EntryPoint, Action]]
SERVER_COUNTS: Final = (1, 10)


@dataclass(frozen=True, slots=True)
class Cost:
    """What one request may read. A change that adds or saves a read updates the number here."""

    postgres: int
    redis: int
    upstream: int = 0
    fetches_per_server: int = 0
    upstream_per_server: int = 0

    def at(self, servers: int) -> Totals:
        return Totals(
            self.postgres + self.fetches_per_server * servers,
            self.redis + self.fetches_per_server * servers,
            self.upstream + self.upstream_per_server * servers,
        )


# Listing over /mcp fetches a key's access group again for each server: one Postgres query and one Redis write.
COSTS: Final[dict[tuple[Grants, EntryPoint, Action], Cost]] = {
    ("team", "mcp", "first list"): Cost(postgres=19, redis=45, upstream_per_server=3),
    ("team", "mcp", "list"): Cost(postgres=10, redis=5, upstream_per_server=3),
    ("team", "mcp", "call"): Cost(postgres=9, redis=5, upstream=4),
    ("team", "server_mcp", "first list"): Cost(postgres=15, redis=45, upstream=3),
    ("team", "server_mcp", "list"): Cost(postgres=6, redis=5, upstream=3),
    ("team", "server_mcp", "call"): Cost(postgres=3, redis=5, upstream=4),
    ("team", "rest", "first list"): Cost(postgres=6, redis=13, upstream_per_server=3),
    ("team", "rest", "list"): Cost(postgres=3, redis=5, upstream_per_server=3),
    ("team", "rest", "call"): Cost(postgres=3, redis=5, upstream=4),
    ("every level", "mcp", "first list"): Cost(postgres=32, redis=37, fetches_per_server=1, upstream_per_server=3),
    ("every level", "mcp", "list"): Cost(postgres=23, redis=19, fetches_per_server=1, upstream_per_server=3),
    ("every level", "mcp", "call"): Cost(postgres=12, redis=5, upstream=4),
    ("every level", "server_mcp", "first list"): Cost(postgres=26, redis=35, upstream=3),
    ("every level", "server_mcp", "list"): Cost(postgres=17, redis=17, upstream=3),
    ("every level", "server_mcp", "call"): Cost(postgres=6, redis=5, upstream=4),
    ("every level", "rest", "first list"): Cost(postgres=15, redis=23, upstream_per_server=3),
    ("every level", "rest", "list"): Cost(postgres=6, redis=5, upstream_per_server=3),
    ("every level", "rest", "call"): Cost(postgres=6, redis=5, upstream=4),
}


@dataclass(frozen=True, slots=True)
class Server:
    identity: str
    alias: str


def _register(scenario: Scenario, meter: WorkMeter) -> Server:
    alias: Final = f"work{uuid.uuid4().hex[:10]}"
    # Without instructions of its own, /mcp asks a server for them again every 10 seconds.
    return Server(register_mcp(scenario, meter.peer, alias, instructions="Echoes its input."), alias)


def _access_group(scenario: Scenario, name: str, identities: list[str]) -> str:
    created: Final = scenario.gateway.request(
        "POST", "/v1/access_group", {"access_group_name": name, "access_mcp_server_ids": identities}
    )
    assert created.status_code == 201, created.text
    group: Final = string_value(created.json()["access_group_id"])
    scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/v1/access_group/{group}")
    return group


def _caller(scenario: Scenario, grants: Grants, entry: EntryPoint, servers: tuple[Server, ...]) -> McpCaller:
    identities: Final = [server.identity for server in servers]
    permission: Final = {"object_permission": {"mcp_servers": identities}}
    team: Final = scenario.team(**permission)
    alias: Final = servers[0].alias
    if grants == "team":
        return McpCaller(scenario.gateway, scenario.key(team_id=team, user_id=scenario.user()), entry, alias)
    name: Final = f"integration-{uuid.uuid4().hex}"
    scenario.gateway.post("/end_user/new", {"user_id": name, **permission})
    scenario.cleanups.callback(delete_end_user, scenario.gateway, name)
    key: Final = scenario.key(
        team_id=team,
        user_id=scenario.user(**permission),
        agent_id=create_agent(scenario, name, **permission),
        access_group_ids=[_access_group(scenario, name, identities)],
        **permission,
    )
    return McpCaller(scenario.gateway, key, entry, alias, headers={"x-litellm-end-user-id": name})


def _list(caller: McpCaller, servers: tuple[Server, ...]) -> None:
    listed: Final = caller.list_tools()
    assert listed.ok, listed
    expected: Final = 1 if caller.entry == "server_mcp" else len(servers)
    assert sum(tool.endswith("echo") for tool in listed.tools) == expected, listed.tools


def _call(caller: McpCaller, server: Server) -> None:
    called: Final = caller.call(f"{server.alias}-echo", {"a": 1}, server.identity)
    assert (called.ok, called.text) == (True, '{"a": 1}'), called


def _measured(
    meter: WorkMeter,
    scenario: Scenario,
    grants: Grants,
    entry: EntryPoint,
    action: Action,
    servers: tuple[Server, ...],
) -> Work:
    def first_list() -> Callable[[], None]:
        new: Final = _caller(scenario, grants, entry, servers)
        return lambda: _list(new, servers)

    if action == "first list":
        return meter.least(first_list)
    known: Final = _caller(scenario, grants, entry, servers)
    _list(known, servers)
    return meter.least(lambda: lambda: _list(known, servers) if action == "list" else _call(known, servers[0]))


@pytest.mark.timeout(900)
def test_a_request_does_the_recorded_work_at_every_number_of_servers(gateway: Gateway, tmp_path: Path) -> None:
    with (
        scripted_peer(echo_tool("echo")) as peer,
        metered_gateway(gateway, peer, tmp_path) as meter,
        meter.gateway.scenario() as scenario,
    ):
        servers: Final = tuple(_register(scenario, meter) for _ in range(max(SERVER_COUNTS)))

        def unlike_the_record(cases: Iterable[Case]) -> Mapping[Case, Work]:
            measured: Final = {
                (count, cost): _measured(meter, scenario, *cost, servers[:count]) for count, cost in cases
            }
            return {
                (count, cost): work
                for (count, cost), work in measured.items()
                if work.totals() != COSTS[cost].at(count)
            }

        # An overloaded proxy can lose its one read of a key's owners and read each owner on its own instead, so a
        # case counts as changed only when a second, separate measurement says so too.
        changed: Final = unlike_the_record(unlike_the_record(product(SERVER_COUNTS, COSTS)))
    assert not changed, "\n\n".join(
        f"{' '.join(cost)} at {count} servers: expected {COSTS[cost].at(count)}, did {work.totals()}\n{work}"
        for (count, cost), work in changed.items()
    )
