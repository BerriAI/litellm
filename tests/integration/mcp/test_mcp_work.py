from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Final, Literal

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.mcp import EntryPoint, McpCaller, echo_tool, register_mcp, scripted_peer
from integration._support.mcp_work_meter import Totals, Work, WorkMeter, metered_gateway

Action = Literal["first list", "list", "call"]
Case = tuple[int, tuple[EntryPoint, Action]]
SERVER_COUNTS: Final = (1, 10, 50)


@dataclass(frozen=True, slots=True)
class Cost:
    """What one request may read. Postgres and Redis do not depend on how many servers the caller can reach. A change
    that adds or saves a read updates the number here."""

    postgres: int
    redis: int
    upstream: int = 0
    upstream_per_server: int = 0

    def at(self, servers: int) -> Totals:
        return Totals(self.postgres, self.redis, self.upstream + self.upstream_per_server * servers)


COSTS: Final[dict[tuple[EntryPoint, Action], Cost]] = {
    ("mcp", "first list"): Cost(postgres=19, redis=45, upstream_per_server=3),
    ("mcp", "list"): Cost(postgres=10, redis=5, upstream_per_server=3),
    ("mcp", "call"): Cost(postgres=9, redis=5, upstream=4),
    ("rest", "first list"): Cost(postgres=6, redis=13, upstream_per_server=3),
    ("rest", "list"): Cost(postgres=3, redis=5, upstream_per_server=3),
    ("rest", "call"): Cost(postgres=3, redis=5, upstream=4),
}


@dataclass(frozen=True, slots=True)
class Server:
    identity: str
    alias: str


def _register(scenario: Scenario, meter: WorkMeter) -> Server:
    alias: Final = f"work{uuid.uuid4().hex[:10]}"
    return Server(register_mcp(scenario, meter.peer, alias), alias)


def _caller(scenario: Scenario, entry: EntryPoint, servers: tuple[Server, ...]) -> McpCaller:
    team: Final = scenario.team(object_permission={"mcp_servers": [server.identity for server in servers]})
    return McpCaller(scenario.gateway, scenario.key(team_id=team, user_id=scenario.user()), entry)


def _list(caller: McpCaller, servers: tuple[Server, ...]) -> None:
    listed: Final = caller.list_tools()
    assert listed.ok, listed
    assert sum(tool.endswith("echo") for tool in listed.tools) == len(servers), listed.tools


def _call(caller: McpCaller, server: Server) -> None:
    called: Final = caller.call(f"{server.alias}-echo", {"a": 1}, server.identity)
    assert (called.ok, called.text) == (True, '{"a": 1}'), called


def _measured(
    meter: WorkMeter, scenario: Scenario, entry: EntryPoint, action: Action, servers: tuple[Server, ...]
) -> Work:
    def first_list() -> Callable[[], None]:
        new: Final = _caller(scenario, entry, servers)
        return lambda: _list(new, servers)

    if action == "first list":
        return meter.least(first_list)
    known: Final = _caller(scenario, entry, servers)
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
        f"{' '.join(cost)} at {count} servers: expected {COSTS[cost].at(count)}, did\n{work}"
        for (count, cost), work in changed.items()
    )
