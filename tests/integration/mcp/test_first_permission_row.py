"""Overlapping edits of a key, team or agent reach its one permission row, and neither drops the account."""

import os
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import psycopg
import pytest
from integration._support.auth_accounts import (
    Cluster,
    Holder,
    HolderKind,
    Tickets,
    account_cluster,
    grants_of,
    joined_pod,
    key_hash,
    permission_id,
    permission_of,
    row_of,
    tickets_server,
    use_cluster_database,
)
from integration._support.client import Gateway, Scenario, eventually, object_value, string_value
from integration._support.database import read_rows
from pydantic import JsonValue

_LISTS: Final = 'SELECT vector_stores, models FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s'
# A second list each kind's update takes. An agent's takes no vector_stores.
_SECOND: Final[Mapping[HolderKind, str]] = MappingProxyType(
    {"key": "vector_stores", "team": "vector_stores", "agent": "models"}
)
_NAME: Final[Mapping[HolderKind, str]] = MappingProxyType(
    {"key": "key_alias", "team": "team_alias", "agent": "agent_name"}
)
_QUEUED: Final = (
    "SELECT count(*) FROM pg_stat_activity "
    "WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0"
)
_HELD: Final[Mapping[HolderKind, str]] = MappingProxyType(
    {
        "key": 'SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE',
        "team": 'SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE',
        "agent": 'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE',
    }
)
_KINDS: Final[tuple[HolderKind, ...]] = ("team", "key", "agent")
_OFFSETS: Final = (0.0, 0.005, 0.01, 0.02, 0.04)


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    with account_cluster(tmp_path_factory.mktemp("first-row")) as value:
        yield value


@pytest.fixture(scope="module")
def second(cluster: Cluster, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with joined_pod(cluster, tmp_path_factory.mktemp("first-row-second")) as value:
        yield value


@pytest.fixture
def pod(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> Gateway:
    use_cluster_database(cluster, monkeypatch)
    return cluster.pod


@pytest.fixture
def scenario(pod: Gateway) -> Iterator[Scenario]:
    with pod.scenario() as value:
        yield value


@pytest.fixture
def tickets(scenario: Scenario) -> Iterator[Tickets]:
    with tickets_server(scenario, "build", "other") as value:
        yield value


@dataclass(frozen=True, slots=True)
class Unassigned:
    """A key, team or agent that links no permission row."""

    holder: Holder
    identifier: str  # what its update endpoint takes

    def update(
        self, pod: Gateway, permission: Mapping[str, JsonValue], fields: Mapping[str, JsonValue] = MappingProxyType({})
    ) -> tuple[int, str]:
        body: Final[dict[str, JsonValue]] = {**fields, "object_permission": dict(permission)}
        match self.holder.kind:
            case "key":
                response = pod.request("POST", "/key/update", {"key": self.identifier, **body})
            case "team":
                response = pod.request("POST", "/team/update", {"team_id": self.identifier, **body})
            case _:
                response = pod.request("PATCH", f"/v1/agents/{self.identifier}", body)
        return response.status_code, response.text


def _unassigned(scenario: Scenario, kind: HolderKind) -> Unassigned:
    if kind == "key":
        key: Final = scenario.key()
        made = Unassigned(Holder("key", key_hash(key)), key)
    elif kind == "team":
        team: Final = scenario.team()
        made = Unassigned(Holder("team", team), team)
    else:
        name: Final = f"agent-{uuid.uuid4().hex[:10]}"
        card: Final[dict[str, JsonValue]] = {
            "protocolVersion": "1.0",
            "name": name,
            "description": "test agent",
            "url": "https://agent.invalid",
            "version": "1.0",
            "capabilities": {},
            "defaultInputModes": ["text"],
            "defaultOutputModes": ["text"],
            "skills": [],
        }
        created: Final = object_value(
            scenario.gateway.post("/v1/agents", {"agent_name": name, "agent_card_params": card})
        )
        agent: Final = string_value(created["agent_id"])
        scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/v1/agents/{agent}")
        made = Unassigned(Holder("agent", agent), agent)
    assert permission_of(made.holder) is None
    return made


def _mapped(server: str) -> dict[str, JsonValue]:
    return {"mcp_servers": [server], "mcp_auth_profiles": {server: "other"}}


def _others(kind: HolderKind, server: str) -> Mapping[str, dict[str, JsonValue]]:
    return MappingProxyType(
        {
            "servers": {"mcp_servers": [server]},
            "another-list": {_SECOND[kind]: ["kept-value"]},
            "empty": {},
        }
    )


def _queued() -> int:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as observer:
        found: Final = observer.execute(_QUEUED).fetchone()
    return 0 if found is None else found[0]


def _while_the_holder_is_held(
    holder: Holder, updates: Sequence[Callable[[], tuple[int, str]]]
) -> tuple[tuple[int, str], ...]:
    """Each update is sent while the holder's row is held, so all of them have read the same link."""
    with ThreadPoolExecutor(max_workers=len(updates)) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as lock:
        assert lock.execute(_HELD[holder.kind], (holder.id,)).fetchone() is not None
        sent: Final = []
        for waiting, update in enumerate(updates, start=1):
            sent.append(pool.submit(update))
            eventually(_queued, lambda found, needed=waiting: found >= needed, seconds=10)
        lock.commit()
        return tuple(one.result(timeout=30) for one in sent)


def _assert_applied(holder: Holder, server: str, variants: Sequence[str]) -> None:
    permission: Final = permission_of(holder)
    assert permission is not None
    assert permission["mcp_auth_profiles"] == {server: "other"}
    assert permission["mcp_servers"] == [server]
    if "another-list" in variants:
        lists: Final = read_rows(_LISTS, (permission["object_permission_id"],))
        assert lists[0][_SECOND[holder.kind]] == ["kept-value"]


@pytest.mark.parametrize("swapped", (False, True), ids=("map-first", "map-second"))
@pytest.mark.parametrize("variant", ("servers", "another-list", "empty"))
@pytest.mark.parametrize("kind", _KINDS)
def test_both_edits_land_on_one_row(
    pod: Gateway, second: Gateway, scenario: Scenario, tickets: Tickets, kind: HolderKind, variant: str, swapped: bool
) -> None:
    made: Final = _unassigned(scenario, kind)
    server: Final = tickets.server
    mapped: Final = _mapped(server)
    other: Final = _others(kind, server)[variant]
    first, then = (other, mapped) if swapped else (mapped, other)

    answers: Final = _while_the_holder_is_held(
        made.holder, (lambda: made.update(pod, first), lambda: made.update(second, then))
    )

    assert [status for status, _ in answers] == [200, 200], answers
    _assert_applied(made.holder, server, (variant,))


@pytest.mark.parametrize("kind", _KINDS)
def test_three_edits_land_on_one_row(
    pod: Gateway, second: Gateway, scenario: Scenario, tickets: Tickets, kind: HolderKind
) -> None:
    made: Final = _unassigned(scenario, kind)
    server: Final = tickets.server
    others: Final = _others(kind, server)

    answers: Final = _while_the_holder_is_held(
        made.holder,
        (
            lambda: made.update(pod, others["servers"]),
            lambda: made.update(second, _mapped(server)),
            lambda: made.update(pod, others["another-list"]),
        ),
    )

    assert [status for status, _ in answers] == [200, 200, 200], answers
    _assert_applied(made.holder, server, ("another-list",))


@pytest.mark.parametrize("offset", _OFFSETS)
@pytest.mark.parametrize("swapped", (False, True), ids=("map-first", "map-second"))
@pytest.mark.parametrize("kind", _KINDS)
def test_edits_a_few_milliseconds_apart(
    pod: Gateway,
    second: Gateway,
    scenario: Scenario,
    tickets: Tickets,
    kind: HolderKind,
    swapped: bool,
    offset: float,
) -> None:
    server: Final = tickets.server
    mapped: Final = _mapped(server)
    other: Final = _others(kind, server)["servers"]
    first, then = (other, mapped) if swapped else (mapped, other)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(5):
            made = _unassigned(scenario, kind)
            one = pool.submit(made.update, pod, first)
            time.sleep(offset)  # the gap under test, not a wait for anything
            two = pool.submit(made.update, second, then)
            assert (one.result(timeout=30)[0], two.result(timeout=30)[0]) == (200, 200)
            _assert_applied(made.holder, server, ())


@pytest.mark.parametrize("kind", _KINDS)
def test_an_account_edit_keeps_what_a_waiting_edit_changed(
    pod: Gateway, second: Gateway, scenario: Scenario, tickets: Tickets, kind: HolderKind
) -> None:
    made: Final = _unassigned(scenario, kind)
    server: Final = tickets.server
    assert made.update(pod, {"mcp_servers": [server], _SECOND[kind]: ["old-value"]})[0] == 200

    answers: Final = _while_the_holder_is_held(
        made.holder,
        (
            lambda: made.update(pod, {_SECOND[kind]: ["kept-value"]}),
            lambda: made.update(second, {"mcp_auth_profiles": {server: "other"}}),
        ),
    )

    assert [status for status, _ in answers] == [200, 200], answers
    _assert_applied(made.holder, server, ("another-list",))


@pytest.mark.parametrize("kind", _KINDS)
def test_a_refusal_under_the_lock_saves_nothing(
    pod: Gateway, second: Gateway, scenario: Scenario, tickets: Tickets, kind: HolderKind
) -> None:
    """The account edit passes its first check, then waits behind an edit that unlists its server."""
    made: Final = _unassigned(scenario, kind)
    server: Final = tickets.server
    assert made.update(pod, {"mcp_servers": [server]})[0] == 200
    account: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": {server: "other"}}
    renamed: Final = f"renamed-{uuid.uuid4().hex}"

    answers: Final = _while_the_holder_is_held(
        made.holder,
        (
            lambda: made.update(pod, {"mcp_servers": []}),
            lambda: made.update(second, account, {_NAME[kind]: renamed}),
        ),
    )

    assert [status for status, _ in answers] == [200, 400], answers
    permission: Final = permission_of(made.holder)
    assert permission is not None
    assert (permission["mcp_servers"], permission["mcp_auth_profiles"]) == ([], None)
    assert row_of(made.holder)[_NAME[kind]] != renamed
    assert made.update(pod, account) == answers[1]


@pytest.mark.parametrize("swapped", (False, True), ids=("map-first", "map-second"))
@pytest.mark.parametrize("variant", ("servers", "another-list", "empty"))
@pytest.mark.parametrize("kind", _KINDS)
def test_overlapping_edits_of_a_row_keep_the_account(
    pod: Gateway, second: Gateway, scenario: Scenario, tickets: Tickets, kind: HolderKind, variant: str, swapped: bool
) -> None:
    made: Final = _unassigned(scenario, kind)
    server: Final = tickets.server
    assert made.update(pod, {"mcp_servers": [server]})[0] == 200
    mapped: Final = _mapped(server)
    other: Final = _others(kind, server)[variant]
    first, then = (other, mapped) if swapped else (mapped, other)

    answers: Final = _while_the_holder_is_held(
        made.holder, (lambda: made.update(pod, first), lambda: made.update(second, then))
    )

    assert [status for status, _ in answers] == [200, 200], answers
    assert grants_of(made.holder) == {server: "other"}


def test_a_recreated_team_id_gets_a_row_of_its_own(
    pod: Gateway, second: Gateway, scenario: Scenario, tickets: Tickets
) -> None:
    team: Final = f"team-{uuid.uuid4().hex}"
    server: Final = tickets.server
    holder: Final = Holder("team", team)
    old: Final = Unassigned(holder, team)
    scenario.gateway.post("/team/new", {"team_id": team})
    assert old.update(pod, _mapped(server))[0] == 200
    left_behind: Final = permission_id(holder)
    assert pod.request("POST", "/team/delete", {"team_ids": [team]}).status_code == 200
    scenario.team(team_id=team)
    assert permission_of(holder) is None

    answers: Final = _while_the_holder_is_held(
        holder,
        (lambda: old.update(pod, _mapped(server)), lambda: old.update(second, _others("team", server)["servers"])),
    )

    assert [status for status, _ in answers] == [200, 200], answers
    assert permission_id(holder) != left_behind
    _assert_applied(holder, server, ())
