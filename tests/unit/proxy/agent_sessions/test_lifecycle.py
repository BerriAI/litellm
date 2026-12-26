from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth, hash_token
from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.agent_sessions.lifecycle import ActingFor, AgentSessions
from litellm.types.proxy.agent_sessions import (
    RenewSessionRequest,
    RenewSessionResponse,
    StartSessionRequest,
    StartSessionResponse,
)
from litellm.types.proxy.services import ServiceAccess
from tests.unit.proxy.agent_sessions.conftest import KeyDesk, platform_key
from tests.unit.proxy.rust_auth_stores import FakeAgentSessionStore

ADMIN: Final = UserAPIKeyAuth(api_key="hashed-admin-key", user_role=LitellmUserRoles.PROXY_ADMIN)


async def _no_services(acting: ActingFor, names: Sequence[str]) -> tuple[ServiceAccess, ...]:
    return ()


def _request(**changes: object) -> StartSessionRequest:
    return StartSessionRequest.model_validate(
        {"team_id": "team-b", "on_behalf_of": {"user_id": "alice"}, "models": ["claude-opus-5-6"], **changes}
    )


async def _started(sessions: AgentSessions, **changes: object) -> StartSessionResponse:
    started: Final = await sessions.start(platform_key(), _request(**changes), _no_services)
    assert isinstance(started, StartSessionResponse), started
    return started


def _code(answer: object) -> str | None:
    return answer.code if isinstance(answer, SessionRefusal) else None


async def test_a_started_session_is_a_key_for_that_person_team_and_agent_with_only_what_was_asked_for(
    sessions: AgentSessions, store: FakeAgentSessionStore, desk: KeyDesk
) -> None:
    started: Final = await _started(sessions, mcp_servers=["linear"], ttl="5m", max_budget=5)

    key: Final = desk.created[0]
    assert (key.token, key.max_budget, key.expires_at) == (started.token, 5, store.now + timedelta(minutes=5))
    assert (key.grant.agent_id, key.grant.team_id, key.grant.user_id) == ("moyai", "team-b", "alice")
    assert (key.grant.models, key.grant.mcp_servers) == (("claude-opus-5-6",), ("linear",))
    assert store.rows[started.id].key_hash == hash_token(started.token)


@pytest.mark.parametrize("field", ["models", "mcp_servers"])
async def test_a_list_left_out_of_the_request_stays_empty_on_the_grant(
    sessions: AgentSessions, desk: KeyDesk, field: str
) -> None:
    request: Final = StartSessionRequest.model_validate({"team_id": "team-b"})

    await sessions.start(platform_key(), request, _no_services)

    assert getattr(desk.created[0].grant, field) == ()


@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(platform_key(teams=("team-a",)), id="team outside act_for"),
        pytest.param(platform_key(teams=()), id="no teams means none"),
        pytest.param(platform_key(agent_id="another-agent"), id="mark names another agent"),
        pytest.param(UserAPIKeyAuth(api_key="k", agent_id="moyai"), id="agent key without the mark"),
        pytest.param(ADMIN, id="proxy admin"),
    ],
)
async def test_only_a_marked_agent_key_starts_a_session_and_only_for_its_teams(
    sessions: AgentSessions, desk: KeyDesk, caller: UserAPIKeyAuth
) -> None:
    assert _code(await sessions.start(caller, _request(), _no_services)) == "session_start_not_allowed"
    assert desk.created == []


@pytest.mark.parametrize(
    ("standing", "code"),
    [
        ({"agent_usable": False}, "session_start_not_allowed"),
        ({"team_usable": False}, "session_start_not_allowed"),
        ({"person_in_team": False}, "person_not_allowed"),
        ({"person_usable": False}, "person_not_allowed"),
    ],
)
async def test_no_session_starts_while_its_agent_team_or_person_cannot_act(
    sessions: AgentSessions, store: FakeAgentSessionStore, desk: KeyDesk, standing: Mapping[str, object], code: str
) -> None:
    store.standing = {**store.standing, **standing}

    assert _code(await sessions.start(platform_key(), _request(), _no_services)) == code
    assert (store.rows, desk.created) == ({}, [])


@pytest.mark.parametrize(
    "people", [pytest.param((), id="nobody"), pytest.param(("alice", "alicia"), id="two people share the email")]
)
async def test_a_person_who_is_not_exactly_one_user_is_refused(
    sessions: AgentSessions, store: FakeAgentSessionStore, desk: KeyDesk, people: tuple[str, ...]
) -> None:
    store.people = {("email", "a@example.com"): people}

    answer: Final = await sessions.start(
        platform_key(), _request(on_behalf_of={"email": "a@example.com"}), _no_services
    )

    assert _code(answer) == "person_not_allowed"
    assert desk.created == []


async def test_no_session_acts_for_the_user_behind_the_master_key(
    sessions: AgentSessions, store: FakeAgentSessionStore, desk: KeyDesk
) -> None:
    store.people = {("user_id", LITELLM_PROXY_ADMIN_NAME): (LITELLM_PROXY_ADMIN_NAME,)}
    request: Final = _request(on_behalf_of={"user_id": LITELLM_PROXY_ADMIN_NAME})

    assert _code(await sessions.start(platform_key(), request, _no_services)) == "person_not_allowed"
    assert desk.created == []


async def test_a_session_whose_key_could_not_be_written_is_ended(
    sessions: AgentSessions, store: FakeAgentSessionStore, desk: KeyDesk
) -> None:
    desk.failure = RuntimeError("key table is locked")

    with pytest.raises(RuntimeError):
        await sessions.start(platform_key(), _request(), _no_services)

    assert [row.end_reason for row in store.rows.values()] == ["start_failed"]


async def test_renewing_moves_the_end_but_never_past_the_longest_lifetime(
    sessions: AgentSessions, store: FakeAgentSessionStore, desk: KeyDesk
) -> None:
    started: Final = await _started(sessions, ttl="60m")
    hourly: Final = RenewSessionRequest(ttl="60m")
    ends: Final[list[timedelta]] = []
    for _ in range(26):
        store.now += timedelta(minutes=59)
        renewed = await sessions.renew(platform_key(), started.id, hourly)
        if isinstance(renewed, RenewSessionResponse):
            ends.append(renewed.expires_at - store.rows[started.id].created_at)

    assert ends[0] == timedelta(minutes=119)
    assert max(ends) == timedelta(hours=25)
    assert _code(await sessions.renew(platform_key(), started.id, hourly)) == "session_expired"
    assert hash_token(started.token) in desk.evicted


async def test_an_ended_session_cannot_be_renewed_and_keeps_its_first_end(
    sessions: AgentSessions, store: FakeAgentSessionStore, desk: KeyDesk
) -> None:
    started: Final = await _started(sessions)
    first: Final = await sessions.end_for(platform_key(), started.id)
    store.now += timedelta(minutes=1)

    assert _code(await sessions.renew(platform_key(), started.id, RenewSessionRequest())) == "session_expired"
    assert await sessions.end_for(platform_key(), started.id) == first
    assert hash_token(started.token) in desk.evicted


async def test_a_session_past_its_end_cannot_be_renewed_and_reads_as_expired(
    sessions: AgentSessions, store: FakeAgentSessionStore
) -> None:
    started: Final = await _started(sessions, ttl="5m")
    store.now += timedelta(minutes=5)

    assert _code(await sessions.renew(platform_key(), started.id, RenewSessionRequest())) == "session_expired"
    await sessions.end_for(platform_key(), started.id)
    assert store.rows[started.id].end_reason == "expired"


@pytest.mark.parametrize(
    ("lost", "reason"),
    [
        ({"person_in_team": False}, "person_removed"),
        ({"person_usable": False}, "person_removed"),
        ({"team_usable": False}, "team_unavailable"),
        ({"agent_usable": False}, "agent_unavailable"),
    ],
)
async def test_renewing_after_the_agent_team_or_person_is_lost_ends_the_session(
    sessions: AgentSessions, store: FakeAgentSessionStore, lost: Mapping[str, object], reason: str
) -> None:
    started: Final = await _started(sessions)
    store.standing = {**store.standing, **lost}

    assert _code(await sessions.renew(platform_key(), started.id, RenewSessionRequest())) == "session_expired"
    assert store.rows[started.id].end_reason == reason


async def test_a_session_whose_key_was_deleted_is_ended_instead_of_renewed(
    sessions: AgentSessions, store: FakeAgentSessionStore
) -> None:
    started: Final = await _started(sessions)
    store.keys_deleted = frozenset({hash_token(started.token)})

    assert _code(await sessions.renew(platform_key(), started.id, RenewSessionRequest())) == "session_expired"
    assert store.rows[started.id].end_reason == "key_deleted"


@pytest.mark.parametrize(
    "stranger",
    [
        pytest.param(platform_key(agent_id="rival", marked_for="rival"), id="another platform"),
        pytest.param(platform_key(teams=("team-a",)), id="no longer acts for the team"),
        pytest.param(UserAPIKeyAuth(api_key="k", user_id="alice", team_id="team-b"), id="the person's own key"),
    ],
)
async def test_a_session_is_hidden_from_every_key_but_its_platforms(
    sessions: AgentSessions, store: FakeAgentSessionStore, stranger: UserAPIKeyAuth
) -> None:
    started: Final = await _started(sessions)

    assert _code(await sessions.renew(stranger, started.id, RenewSessionRequest())) == "session_not_found"
    assert _code(await sessions.end_for(stranger, started.id)) == "session_not_found"
    assert _code(await sessions.logs(stranger, started.id)) == "session_not_found"
    assert store.rows[started.id].ended_at is None


async def test_the_session_itself_cannot_end_or_read_a_session(sessions: AgentSessions, desk: KeyDesk) -> None:
    started: Final = await _started(sessions)
    token: Final = desk.created[0].auth()
    as_admin: Final = token.model_copy(update={"user_role": LitellmUserRoles.PROXY_ADMIN, "agent_id": None})

    for caller in (token, as_admin):
        assert _code(await sessions.end_for(caller, started.id)) == "session_not_found"
        assert _code(await sessions.logs(caller, started.id)) == "session_not_found"


async def test_a_proxy_admin_can_read_and_end_any_session_but_not_prolong_it(sessions: AgentSessions) -> None:
    started: Final = await _started(sessions)

    assert _code(await sessions.logs(ADMIN, started.id)) is None
    assert _code(await sessions.renew(ADMIN, started.id, RenewSessionRequest())) == "session_not_found"
    assert _code(await sessions.end_for(ADMIN, started.id)) is None


async def test_starting_a_session_closes_the_agents_expired_ones(
    sessions: AgentSessions, store: FakeAgentSessionStore
) -> None:
    old: Final = await _started(sessions, ttl="5m")
    store.now += timedelta(minutes=6)

    new: Final = await _started(sessions)

    assert (store.rows[old.id].end_reason, store.rows[new.id].end_reason) == ("expired", None)


async def test_the_log_tells_a_refused_call_from_a_good_one(
    sessions: AgentSessions, store: FakeAgentSessionStore
) -> None:
    row: Final = {
        "start_time": "2026-12-01T00:00:00Z",
        "call_type": "acompletion",
        "model": "m",
        "mcp_namespaced_tool_name": None,
        "service": None,
        "service_request": None,
        "service_outcome": None,
        "spend": 0.5,
    }
    refused_service: Final = {
        "service": "stripe",
        "service_request": "POST /v1/refunds",
        "service_outcome": "refused, request_not_allowed",
    }
    store.logs = (
        {**row, "status": "success", "error_code": None},
        {**row, "status": "failure", "error_code": "403"},
        {**row, "status": "failure", "error_code": None},
        {**row, **refused_service, "status": "failure", "error_code": "403"},
    )
    started: Final = await _started(sessions)

    answer: Final = await sessions.logs(platform_key(), started.id)

    assert not isinstance(answer, SessionRefusal)
    assert [entry.outcome for entry in answer.logs] == ["200", "403", "failed", "refused, request_not_allowed"]
    assert (answer.logs[-1].service, answer.logs[-1].request) == ("stripe", "POST /v1/refunds")


@pytest.mark.parametrize(
    "changes",
    [
        {"ttl": "4m59s"},
        {"ttl": "61m"},
        {"on_behalf_of": {}},
        {"on_behalf_of": {"user_id": "a", "email": "b"}},
        {"max_budget": 0},
        {"max_budget": float("nan")},
        {"models": ["all-proxy-models"]},
        {"models": ["all-team-models"]},
        {"project_id": "p"},
    ],
    ids=str,
)
def test_a_request_the_design_rules_out_is_rejected(changes: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError):
        _request(**changes)
