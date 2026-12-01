import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.mcp_profile_matrix import (
    ALPHA,
    BRAVO,
    BROKEN_GRANTS,
    DEFAULT_CREDENTIAL,
    DEFAULT_TENANT,
    PROFILE_UNAVAILABLE_MARKER,
    RUNTIME_ENTRIES,
    CallerKind,
    Carriers,
    Entry,
    Grant,
    Kind,
    Rig,
    Verdict,
    assert_refused,
    assert_served,
    break_stored_profile,
    build_callers,
    hashed,
    profile_fixture,
    profile_peer,
    refusal_for,
    register_profiled_server,
    run_entry,
    scan_proxy_logs,
    sweep_responses,
    verdict,
    withdraw_server_reach,
)


@dataclass(frozen=True, slots=True)
class Cell:
    caller: CallerKind
    carriers: Carriers
    entry: Entry


SOURCES: Final = (
    ("agent-only", CallerKind.AGENT_KEY, lambda held: Carriers(agent=held)),
    ("key-only", CallerKind.KEY, lambda held: Carriers(key=held)),
    ("team-only", CallerKind.TEAM_KEY, lambda held: Carriers(team=held)),
    ("key-over-team", CallerKind.TEAM_KEY, lambda held: Carriers(key=held, team=Grant.VALID)),
    ("agent-over-key", CallerKind.AGENT_KEY, lambda held: Carriers(agent=held, key=Grant.VALID)),
)
STATES: Final = MappingProxyType(
    {
        "agent-only": (Grant.VALID, Grant.UNREADABLE),
        "key-only": (Grant.DEFAULT, Grant.VALID, *sorted(BROKEN_GRANTS, key=list(Grant).index)),
        "team-only": (Grant.VALID, Grant.UNREADABLE),
        "key-over-team": (Grant.DEFAULT, Grant.VALID, Grant.REMOVED, Grant.UNREADABLE),
        "agent-over-key": (Grant.DEFAULT, Grant.VALID, Grant.UNREADABLE),
    }
)


def _cells() -> Iterator[object]:
    for source, caller, carriers in SOURCES:
        for held in STATES[source]:
            for entry in RUNTIME_ENTRIES:
                yield pytest.param(Cell(caller, carriers(held), entry), id=f"{source}-{held.value}-{entry.value}")
    for entry in RUNTIME_ENTRIES:
        yield pytest.param(Cell(CallerKind.KEY, Carriers(), entry), id=f"no-grant-{CallerKind.KEY.value}-{entry.value}")
    for entry in (Entry.REST_LIST, Entry.REST_CALL):
        yield pytest.param(
            Cell(CallerKind.DASHBOARD, Carriers(team=Grant.VALID), entry),
            id=f"team-only-valid-{CallerKind.DASHBOARD.value}-{entry.value}",
        )


@pytest.fixture(scope="module", autouse=True)
def proxy_logs_stay_clean() -> Iterator[None]:
    yield
    scan_proxy_logs()


@pytest.mark.parametrize("cell", _cells())
def test_the_credential_the_upstream_sees_follows_the_callers_grant(gateway: Gateway, cell: Cell) -> None:
    expected: Final = verdict(
        has_profiles=True, carriers=Carriers() if cell.caller is CallerKind.DASHBOARD else cell.carriers
    )
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(Kind.BEARER, ALPHA)
        alias: Final = "r1" + uuid.uuid4().hex[:8]
        server_id: Final = register_profiled_server(
            scenario, peer.url, alias, (selected, profile_fixture(Kind.BEARER, BRAVO))
        )
        key, headers = build_callers(scenario, server_id, cell.caller, cell.carriers)
        stored_state: Final = cell.carriers.effective
        if stored_state in BROKEN_GRANTS and stored_state is not Grant.UNREADABLE:
            break_stored_profile(server_id, stored_state)
        rig: Final = Rig(gateway, server_id, alias, peer, key, headers)
        peer.drain()

        observed: Final = run_entry(rig, cell.entry)
        seen: Final = peer.drain()

        if expected is Verdict.REFUSED:
            assert seen == ()
            assert_refused(cell.entry, observed, refusal_for(stored_state, server_id))
            return
        if expected is Verdict.DEFAULT:
            assert_served(observed, seen, lambda credential: credential == DEFAULT_CREDENTIAL, tenant=DEFAULT_TENANT)
        else:
            assert_served(observed, seen, selected.accepts, tenant=DEFAULT_TENANT)


MCP_ANONYMOUS_REFUSAL: Final = {
    "detail": {"error": "authentication_required", "message": "Authenticate with the gateway to use the MCP endpoint."}
}
REST_ANONYMOUS_REFUSAL: Final = {
    "error": {
        "message": "Authentication Error, No api key passed in.",
        "type": "auth_error",
        "param": None,
        "code": "401",
    }
}


@pytest.mark.parametrize("entry", RUNTIME_ENTRIES, ids=lambda entry: entry.value)
def test_a_request_with_no_credential_reaches_no_upstream(gateway: Gateway, entry: Entry) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "r1" + uuid.uuid4().hex[:8]
        server_id: Final = register_profiled_server(scenario, peer.url, alias, (profile_fixture(Kind.BEARER, ALPHA),))
        rig: Final = Rig(gateway, server_id, alias, peer, None, {})
        peer.drain()

        observed: Final = run_entry(rig, entry)

        assert peer.drain() == ()
        assert [outcome.status for outcome in observed] == [401] * len(observed), observed
        refusal: Final = (
            REST_ANONYMOUS_REFUSAL if entry in (Entry.REST_LIST, Entry.REST_CALL) else MCP_ANONYMOUS_REFUSAL
        )
        assert all(json.loads(outcome.text) == refusal for outcome in observed), observed


@pytest.mark.parametrize("entry", RUNTIME_ENTRIES, ids=lambda entry: entry.value)
def test_a_grant_on_a_server_the_key_cannot_reach_changes_nothing_and_reaches_no_upstream(
    gateway: Gateway, entry: Entry
) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "r1" + uuid.uuid4().hex[:8]
        server_id: Final = register_profiled_server(
            scenario, peer.url, alias, (profile_fixture(Kind.BEARER, ALPHA), profile_fixture(Kind.BEARER, BRAVO))
        )
        key, headers = build_callers(scenario, server_id, CallerKind.KEY, Carriers(key=Grant.VALID))
        withdraw_server_reach("LiteLLM_VerificationToken", "token", hashed(str(key)))
        peer.drain()

        observed: Final = run_entry(Rig(gateway, server_id, alias, peer, key, headers), entry)

        assert verdict(has_profiles=True, carriers=Carriers(key=Grant.VALID), reaches=False) is Verdict.DEFAULT
        assert peer.drain() == ()
        assert not any(outcome.tags or PROFILE_UNAVAILABLE_MARKER in outcome.text for outcome in observed), observed
