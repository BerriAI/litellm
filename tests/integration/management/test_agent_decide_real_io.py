"""Approving and rejecting a proposed change, against a real Postgres."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from os import getenv
from typing import Final
from uuid import uuid4

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.agent_endpoints import agent_registry, change_requests
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_versions import announce, save_version
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.types.agents import PatchAgentRequest
from tests.integration.management.test_agent_proposal_read_real_io import (
    _AUTHOR,
    _REVIEWER,
    Proxy,
    _cuttable,
    _proxy,
    proxy,  # noqa: F401  # pytest finds the fixture by name
)
from tests.integration.management.test_agent_propose_real_io import (
    _agent,
    _edit,
    _migrated_database,  # noqa: F401  # pytest finds the fixture by name
    _resolver,
    _revisions,
    _sql,
    _team,
    database,  # noqa: F401  # pytest finds the fixture by name
)
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests

_STATUS: Final = 'SELECT status FROM "LiteLLM_AgentRevision" WHERE id = %s'
_LIVE: Final = "SELECT agent_card_params ->> 'description', version FROM \"LiteLLM_AgentsTable\" WHERE agent_id = %s"
_TEAM_AGENTS: Final = (
    'SELECT p.agents FROM "LiteLLM_TeamTable" t JOIN "LiteLLM_ObjectPermissionTable" p '
    "ON p.object_permission_id = t.object_permission_id WHERE t.team_id = %s"
)


async def _decide(running: Proxy, change: str, **body: object) -> tuple[int, str]:
    running.caller.user = _REVIEWER
    answer: Final = await running.http.post(f"/v1/change_requests/{change}/decide", json=body or {"deploy": True})
    if answer.status_code == 200:
        return 200, str(answer.json()["status"])
    return answer.status_code, str(answer.json()["detail"]["code"])


async def _admin_save(agent: str, description: str) -> None:
    client: Final = proxy_server.prisma_client
    assert client is not None
    await save_version(
        client,
        agent,
        "admin",
        lambda bound: global_agent_registry.patch_agent_in_db(
            agent, PatchAgentRequest(agent_card_params={"description": description}), bound, "admin"
        ),
    )


@dataclass
class Gap:
    """Holds every approval between its last check and the transaction that saves."""

    arrived: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(0))
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def reached(self, count: int = 1) -> None:
        for _ in range(count):
            await asyncio.wait_for(self.arrived.acquire(), 15)


@pytest.fixture
def gap(monkeypatch: pytest.MonkeyPatch) -> Gap:
    held: Final = Gap()
    checked: Final = change_requests.access_at_review

    async def and_wait(*args: object, **kwargs: object) -> object:
        answer: Final = await checked(*args, **kwargs)  # pyright: ignore[reportArgumentType]  # passed through
        held.arrived.release()
        await held.release.wait()
        return answer

    monkeypatch.setattr(change_requests, "access_at_review", and_wait)
    return held


async def _during(gap: Gap, running: Proxy, change: str, act: Callable[[], Awaitable[object]]) -> tuple[int, str]:
    pending: Final = asyncio.create_task(_decide(running, change))
    await gap.reached()
    await act()
    gap.release.set()
    return await asyncio.wait_for(pending, 20)


async def _new_agent(running: Proxy, team: str) -> tuple[str, str]:
    name: Final = f"new-{uuid4().hex}"
    card: Final = {
        "name": name,
        "description": "made",
        "url": "https://1.1.1.1/agent",
        "version": "1.0",
        "capabilities": {},
        "skills": [],
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
    }
    running.caller.user, running.caller.team = _AUTHOR, team
    answer: Final = await running.http.post(
        "/v1/change_requests",
        json={
            "resource_type": "agent",
            "team_id": team,
            "change": {"agent_name": name, "agent_card_params": card},
        },
    )
    assert answer.status_code == 201, answer.text
    return str(answer.json()["id"]), str(answer.json()["resource_id"])


def _ruled_team(url: str, *agents: str) -> str:
    team: Final = _team(url)
    _sql(
        url,
        'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents) VALUES (%s, %s)',
        team,
        list(agents),
    )
    _sql(url, 'UPDATE "LiteLLM_TeamTable" SET object_permission_id = %s WHERE team_id = %s', team, team)
    return team


@pytest.mark.asyncio
async def test_an_approval_is_the_next_version_and_is_served_at_once(proxy: Proxy) -> None:  # noqa: F811
    made: Final = await proxy.proposed()
    agent: Final = str(made["resource_id"])
    assert await _decide(proxy, str(made["id"])) == (200, "deployed")
    assert _sql(proxy.database, _LIVE, agent) == [("new", 1)]
    assert _revisions(proxy.database, agent) == [("deployed", "baseline", None, 0), ("deployed", "proposal_edit", 0, 1)]
    served: Final = global_agent_registry.get_agent_by_id(agent)
    assert served is not None and served.agent_card_params["description"] == "new"
    assert served.litellm_params is not None and served.litellm_params["api_key"] == "hidden-key"


@pytest.mark.asyncio
async def test_a_save_finished_while_the_approval_is_published_is_still_served(
    proxy: Proxy,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: Final = await proxy.proposed()
    agent: Final = str(made["resource_id"])
    publish: Final = agent_registry.publish_config_change_for_object_type

    async def after_another_save(object_type: str) -> None:
        monkeypatch.setattr(agent_registry, "publish_config_change_for_object_type", publish)
        client: Final = proxy_server.prisma_client
        assert client is not None
        later: Final = PatchAgentRequest(agent_card_params={"description": "later"})
        announce(
            await save_version(
                client,
                agent,
                "admin",
                lambda bound: global_agent_registry.patch_agent_in_db(agent, later, bound, "admin"),
            )
        )
        await publish(object_type)

    monkeypatch.setattr(agent_registry, "publish_config_change_for_object_type", after_another_save)
    assert await _decide(proxy, str(made["id"])) == (200, "deployed")
    assert _sql(proxy.database, _LIVE, agent) == [("later", 2)]
    served: Final = global_agent_registry.get_agent_by_id(agent)
    assert served is not None and served.agent_card_params["description"] == "later"


@pytest.mark.asyncio
async def test_of_two_approvals_at_once_one_wins(proxy: Proxy, gap: Gap) -> None:  # noqa: F811
    made: Final = await proxy.proposed()
    both: Final = [asyncio.create_task(_decide(proxy, str(made["id"]))) for _ in range(2)]
    await gap.reached(2)
    gap.release.set()
    answers: Final = await asyncio.gather(*both)
    assert sorted(answers) == [(200, "deployed"), (409, "already_decided")]
    assert [row[3] for row in _revisions(proxy.database, str(made["resource_id"]))] == [0, 1]


@pytest.mark.asyncio
async def test_an_admin_save_before_the_approval_commits_keeps_the_admins_value(
    proxy: Proxy,  # noqa: F811
    gap: Gap,
) -> None:
    made: Final = await proxy.proposed()
    agent: Final = str(made["resource_id"])
    answer: Final = await _during(gap, proxy, str(made["id"]), lambda: _admin_save(agent, "admin"))
    assert answer == (409, "stale_version")
    assert _sql(proxy.database, _LIVE, agent) == [("admin", 1)]
    assert _sql(proxy.database, _STATUS, made["id"]) == [("proposed",)]


@pytest.mark.asyncio
async def test_an_admin_save_after_the_approval_follows_it(proxy: Proxy) -> None:  # noqa: F811
    made: Final = await proxy.proposed()
    agent: Final = str(made["resource_id"])
    assert await _decide(proxy, str(made["id"])) == (200, "deployed")
    await _admin_save(agent, "admin")
    assert _sql(proxy.database, _LIVE, agent) == [("admin", 2)]
    assert [row[3] for row in _revisions(proxy.database, agent)] == [0, 1, 2]


@pytest.mark.asyncio
async def test_approvals_racing_admin_saves_never_skip_or_repeat_a_version(proxy: Proxy) -> None:  # noqa: F811
    for attempt in range(8):
        made = await proxy.proposed()
        agent = str(made["resource_id"])
        saving = asyncio.create_task(_admin_save(agent, f"admin-{attempt}"))
        await asyncio.sleep(attempt * 0.004)
        answer, _ = await asyncio.gather(_decide(proxy, str(made["id"])), saving)
        versions = sorted(row[3] for row in _revisions(proxy.database, agent) if row[3] is not None)
        assert versions == list(range(len(versions))), (answer, versions)
        assert _sql(proxy.database, _LIVE, agent) == [(f"admin-{attempt}", versions[-1])], answer
        assert answer in ((200, "deployed"), (409, "stale_version")), answer


@pytest.mark.asyncio
async def test_an_edit_made_with_change_requests_off_makes_an_older_proposal_stale(
    proxy: Proxy,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: Final = await proxy.proposed()
    change, agent = str(made["id"]), str(made["resource_id"])
    with monkeypatch.context() as off:
        switch_change_requests(off, False)
        await _admin_save(agent, "admin")
    # That save records nothing, so reading the proposal cannot tell yet.
    assert _sql(proxy.database, _LIVE, agent) == [("admin", 0)]
    _, before = await proxy.send(_REVIEWER, "GET", change)
    assert before["actions"] == ["deploy", "reject"]
    assert await _decide(proxy, change) == (409, "stale_version")
    # The refusal records the edit it found, and neither the agent's configuration nor the proposal changes.
    assert _sql(proxy.database, _LIVE, agent) == [("admin", 1)]
    assert _sql(proxy.database, _STATUS, change) == [("proposed",)]
    assert _revisions(proxy.database, agent) == [
        ("deployed", "baseline", None, 0),
        ("proposed", "proposal_edit", 0, None),
        ("deployed", "admin_edit", 0, 1),
    ]
    _, after = await proxy.send(_REVIEWER, "GET", change)
    assert after["actions"] == ["reject"]


@pytest.mark.asyncio
async def test_a_proposal_withdrawn_before_the_approval_commits_is_not_saved(
    proxy: Proxy,  # noqa: F811
    gap: Gap,
) -> None:
    made: Final = await proxy.proposed()
    change: Final = str(made["id"])

    async def withdraw() -> None:
        proxy.caller.user = _AUTHOR
        assert (await proxy.http.post(f"/v1/change_requests/{change}/withdraw")).status_code == 200

    assert await _during(gap, proxy, change, withdraw) == (409, "already_decided")
    assert _sql(proxy.database, _LIVE, made["resource_id"]) == [("old", 0)]
    assert _sql(proxy.database, _STATUS, change) == [("withdrawn",)]


@pytest.mark.asyncio
async def test_an_approved_proposal_cannot_be_withdrawn_or_rejected(proxy: Proxy) -> None:  # noqa: F811
    made: Final = await proxy.proposed()
    change: Final = str(made["id"])
    assert await _decide(proxy, change) == (200, "deployed")
    assert await _decide(proxy, change, deploy=False, note="late") == (409, "already_decided")
    proxy.caller.user = _AUTHOR
    assert (await proxy.http.post(f"/v1/change_requests/{change}/withdraw")).status_code == 409


@pytest.mark.parametrize(
    "removal",
    [
        'DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s',
        'UPDATE "LiteLLM_TeamTable" SET blocked = true WHERE team_id = %s',
        "UPDATE \"LiteLLM_TeamTable\" SET members_with_roles = '[]' WHERE team_id = %s",
        "UPDATE \"LiteLLM_TeamTable\" SET created_at = NOW() + INTERVAL '1 day' WHERE team_id = %s",
    ],
    ids=["deleted", "blocked", "author-removed", "recreated"],
)
@pytest.mark.asyncio
async def test_a_team_lost_during_an_approval_refuses_the_new_agent(
    proxy: Proxy,  # noqa: F811
    gap: Gap,
    removal: str,
) -> None:
    team: Final = _ruled_team(proxy.database, "another")
    change, agent = await _new_agent(proxy, team)

    async def remove() -> None:
        _sql(proxy.database, removal, team)

    assert await _during(gap, proxy, change, remove) == (409, "team_changed")
    assert _sql(proxy.database, 'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', agent) == []
    assert _sql(proxy.database, _STATUS, change) == [("proposed",)]
    assert global_agent_registry.get_agent_by_id(agent) is None
    assert _sql(
        proxy.database, 'SELECT agents FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s', team
    ) == [(["another"],)]


@pytest.mark.parametrize(
    "change_of_settings",
    [
        "UPDATE \"LiteLLM_ObjectPermissionTable\" SET agents = '{another,late}' WHERE object_permission_id = %s",
        "UPDATE \"LiteLLM_ObjectPermissionTable\" SET agent_access_groups = '{late}' WHERE object_permission_id = %s",
        "UPDATE \"LiteLLM_TeamTable\" SET access_group_ids = '{late}' WHERE team_id = %s",
    ],
    ids=["agents", "agent-groups", "access-groups"],
)
@pytest.mark.asyncio
async def test_team_settings_changed_during_an_approval_are_granted_from_as_they_are(
    proxy: Proxy,  # noqa: F811
    gap: Gap,
    change_of_settings: str,
) -> None:
    team: Final = _ruled_team(proxy.database, "another")
    change, agent = await _new_agent(proxy, team)

    async def edit() -> None:
        _sql(proxy.database, change_of_settings, team)

    assert await _during(gap, proxy, change, edit) == (200, "deployed")
    ((granted,),) = _sql(proxy.database, _TEAM_AGENTS, team)
    assert isinstance(granted, list)
    assert granted.count(agent) == 1 and granted[0] == "another"


@pytest.mark.asyncio
async def test_a_reviewer_who_gives_up_does_not_stop_a_save_or_its_cache_clears(
    proxy: Proxy,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team: Final = _ruled_team(proxy.database, "another")
    change, agent = await _new_agent(proxy, team)
    client: Final = proxy_server.prisma_client
    assert client is not None
    cleared: Final[list[str]] = []
    evict: Final = agent_registry.evict_and_broadcast

    async def recording(keys: Sequence[str], cache: UserApiKeyCache) -> None:
        cleared.extend(keys)
        await evict(keys, cache)

    monkeypatch.setattr(agent_registry, "evict_and_broadcast", recording)
    saving, release = asyncio.Event(), asyncio.Event()
    save: Final = change_requests.save_reviewed

    async def slowly(*args: object) -> object:
        answer: Final = await save(*args)  # pyright: ignore[reportArgumentType]  # passed through
        saving.set()
        await release.wait()
        return answer

    monkeypatch.setattr(change_requests, "save_reviewed", slowly)
    actor: Final = change_requests.Actor("root", admin=True)
    reviewing: Final = asyncio.create_task(
        change_requests.decide(client, actor, change, change_requests.Decision(deploy=True))
    )
    await asyncio.wait_for(saving.wait(), 15)
    reviewing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reviewing
    release.set()
    for _ in range(200):
        if global_agent_registry.get_agent_by_id(agent) is not None:
            break
        await asyncio.sleep(0.05)
    assert _sql(proxy.database, _STATUS, change) == [("deployed",)]
    assert global_agent_registry.get_agent_by_id(agent) is not None
    assert f"team_id:{team}" in cleared


@pytest.mark.parametrize("creating", [False, True], ids=["edit", "create"])
@pytest.mark.asyncio
async def test_an_approval_cut_at_any_statement_saves_all_or_nothing(
    database: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    creating: bool,
) -> None:
    async with _cuttable(database, monkeypatch) as (relay, cut):
        team: Final = _ruled_team(database, "another")
        if creating:
            change, agent = await _new_agent(cut, team)
        else:
            made: Final = await cut.proposed()
            change, agent = str(made["id"]), str(made["resource_id"])
        untouched: Final = [] if creating else [("old", 0)]
        saved: Final = [("made" if creating else "new", 1)]
        refused: Final[list[tuple[int, str]]] = []
        for statement in range(1, 60):
            relay.arm_at(statement)
            answer = await _decide(cut, change)
            if answer[0] == 200:
                break
            assert relay.dropped.is_set(), (statement, answer)
            refused.append(answer)
            live = _sql(database, _LIVE, agent)
            if live == saved:  # the commit went through and only its answer was lost
                assert _sql(database, _STATUS, change) == [("deployed",)], statement
                break
            assert live == untouched, (statement, live, refused)
            assert _sql(database, _STATUS, change) == [("proposed",)], (statement, refused)
            assert _sql(database, _TEAM_AGENTS, team) == [(["another"],)], statement
        assert _sql(database, _LIVE, agent) == saved, refused
        assert set(refused) <= {(503, "store_unavailable")}, refused
        assert len(refused) >= 5, refused


@pytest.mark.asyncio
async def test_a_name_taken_in_the_configuration_refuses_the_new_agent(proxy: Proxy) -> None:  # noqa: F811
    team: Final = _ruled_team(proxy.database, "another")
    change, agent = await _new_agent(proxy, team)
    taken: Final = _agent(proxy.database)
    proxy.caller.user = _REVIEWER
    wanted: Final = (await proxy.http.get(f"/v1/change_requests/{change}")).json()["config"]["agent_name"]
    _sql(proxy.database, 'UPDATE "LiteLLM_AgentsTable" SET agent_name = %s WHERE agent_id = %s', wanted, taken)
    assert await _decide(proxy, change) == (409, "name_conflict")
    assert _sql(proxy.database, _STATUS, change) == [("proposed",)]
    assert _sql(proxy.database, _TEAM_AGENTS, team) == [(["another"],)]


@pytest.mark.asyncio
async def test_an_author_removed_while_addresses_are_checked_at_approval_saves_nothing(
    proxy: Proxy,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url: Final = proxy.database
    _resolver(monkeypatch)
    team, agent = _team(url), _agent(url, params={"model": "m"})
    proxy.caller.user, proxy.caller.team = _AUTHOR, team
    moved: Final = _edit(team, agent, agent_card_params={"url": "https://moved.agents.test/a"})
    answer: Final = await proxy.http.post("/v1/change_requests", json=moved)
    assert answer.status_code == 201, answer.text
    made: Final = answer.json()
    removal: Final = "UPDATE \"LiteLLM_TeamTable\" SET members_with_roles = '[]' WHERE team_id = %s"
    _resolver(monkeypatch, lambda _: _sql(url, removal, team))
    assert await _decide(proxy, str(made["id"])) == (409, "team_changed")
    assert _sql(url, _LIVE, agent)[0][1] == 0
    assert _sql(url, _STATUS, made["id"]) == [("proposed",)]


@pytest.mark.asyncio
async def test_an_author_who_can_only_view_is_offered_nothing(proxy: Proxy) -> None:  # noqa: F811
    made: Final = await proxy.proposed()
    for role in (LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        status, own = await proxy.send((_AUTHOR[0], role), "GET", str(made["id"]))
        assert status == 200 and isinstance(own, dict)
        assert own["actions"] == [], role


_NUMBERS: Final = st.one_of(st.integers(), st.floats(allow_nan=False, allow_infinity=False))
_JSON: Final = st.recursive(
    st.one_of(st.none(), st.booleans(), _NUMBERS, st.sampled_from(("", "a", "\u00e9 \U0001f600"))),
    lambda inner: st.one_of(st.lists(inner, max_size=3), st.dictionaries(st.sampled_from("abc"), inner, max_size=3)),
    max_leaves=6,
)
_PARAMS: Final = st.fixed_dictionaries(
    {"api_key": st.just("entered-again")},
    optional={
        "temperature": st.none() | st.floats(0, 2),
        "input_cost_per_token": st.none() | st.floats(min_value=0, allow_nan=False, allow_infinity=False),
        "max_tokens": st.none() | st.integers(min_value=0),
        "extra_body": st.none() | st.dictionaries(st.sampled_from("nm"), _JSON, max_size=2),
        "guardrails": st.none() | st.lists(st.sampled_from(("a", "b")), max_size=2),
    },
)
_CHANGES: Final = st.fixed_dictionaries(
    {},
    optional={
        "agent_card_params": st.fixed_dictionaries({"description": st.sampled_from(("old", "new"))}),
        "litellm_params": st.none() | st.just({}) | _PARAMS,
        "static_headers": st.none() | st.dictionaries(st.sampled_from(("x-a", "x-b")), st.none() | st.just("v")),
        "extra_headers": st.none() | st.lists(st.sampled_from(("x-c", "x-d")), max_size=2, unique=True),
    },
).filter(bool)
_STORED: Final = st.sampled_from(("null", "{}", '{"model": "m", "api_key": "hidden-key"}'))


async def _reviewed_and_approved(running: Proxy, stored: str, change: dict[str, object]) -> tuple[int, str] | None:
    """The answer to approving what was proposed. None when it may not be proposed."""
    team: Final = _team(running.database)
    agent: Final = _agent(running.database)
    _sql(
        running.database,
        'UPDATE "LiteLLM_AgentsTable" SET litellm_params = %s::jsonb WHERE agent_id = %s',
        stored,
        agent,
    )
    if stored == "null":
        _sql(running.database, 'UPDATE "LiteLLM_AgentsTable" SET litellm_params = NULL WHERE agent_id = %s', agent)
    running.caller.user, running.caller.team = _AUTHOR, team
    answer: Final = await running.http.post("/v1/change_requests", json=_edit(team, agent, **change))
    if answer.status_code != 201:
        assert answer.status_code == 400, answer.text
        return None
    return await _decide(running, str(answer.json()["id"]))


def test_what_a_reviewer_was_shown_can_always_be_approved(
    database: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop: Final = asyncio.new_event_loop()
    connected: Final = _proxy(database, monkeypatch)
    running: Final = loop.run_until_complete(connected.__aenter__())

    @settings(
        max_examples=int(getenv("APPROVABLE_EXAMPLES", "60")),
        deadline=None,
        derandomize=True,
        suppress_health_check=tuple(HealthCheck),
    )
    @given(stored=_STORED, change=_CHANGES)
    @example(stored='{"api_key": "hidden-key"}', change={"litellm_params": None})
    @example(stored="null", change={"agent_card_params": {"description": "new"}})
    @example(stored="{}", change={"litellm_params": {"api_key": "k", "input_cost_per_token": -0.0}})
    @example(stored="{}", change={"litellm_params": {"api_key": "k", "extra_body": {"n": 2**70}}})
    @example(stored="{}", change={"litellm_params": {"api_key": "k", "input_cost_per_token": 1e16}})
    def approvable(stored: str, change: dict[str, object]) -> None:
        answer: Final = loop.run_until_complete(_reviewed_and_approved(running, stored, change))
        assert answer in (None, (200, "deployed"))

    try:
        approvable()
    finally:
        loop.run_until_complete(connected.__aexit__(None, None, None))
        loop.close()
