"""Bringing back an earlier version of an agent, against a real Postgres."""

from __future__ import annotations

import asyncio
from typing import Final

import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.agent_endpoints import agent_registry
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_versions import announce, save_version
from litellm.types.agents import PatchAgentRequest
from tests.integration.management.test_agent_decide_real_io import _LIVE, _admin_save, _decide
from tests.integration.management.test_agent_proposal_read_real_io import (
    _AUTHOR,
    _REVIEWER,
    Proxy,
    _cuttable,
    proxy,  # noqa: F401  # pytest finds the fixture by name
)
from tests.integration.management.test_agent_propose_real_io import (
    _agent,
    _migrated_database,  # noqa: F401  # pytest finds the fixture by name
    _revisions,
    _sql,
    database,  # noqa: F401  # pytest finds the fixture by name
)

_ALL: Final = 'SELECT id, version, status, kind, restored_from, config FROM "LiteLLM_AgentRevision" ORDER BY id'
_SAVED_TWICE: Final = [("deployed", "baseline", None, 0), ("deployed", "proposal_edit", 0, 1)]
_RESTORED: Final = [*_SAVED_TWICE, ("deployed", "rollback", 1, 2)]


async def _twice(running: Proxy) -> str:
    """An agent with two versions: what it was, "old", and the approved "new"."""
    made: Final = await running.proposed()
    assert await _decide(running, str(made["id"])) == (200, "deployed")
    return str(made["resource_id"])


async def _restore(
    running: Proxy,
    agent: str,
    version: int = 0,
    expected: int = 1,
    user: tuple[str | None, LitellmUserRoles] = _REVIEWER,
) -> tuple[int, str]:
    running.caller.user = user
    body: Final = {"version": version, "expected_version": expected}
    answer: Final = await running.http.post(f"/v1/agents/{agent}/rollback", json=body)
    if answer.status_code == 200:
        return 200, str(answer.json()["kind"])
    detail: Final = answer.json()["detail"]
    return answer.status_code, detail if isinstance(detail, str) else str(detail["code"])


@pytest.mark.asyncio
async def test_a_restore_is_the_next_version_and_is_served_at_once(proxy: Proxy) -> None:  # noqa: F811
    agent: Final = await _twice(proxy)
    proxy.caller.user = _REVIEWER
    answer: Final = await proxy.http.post(f"/v1/agents/{agent}/rollback", json={"version": 0, "expected_version": 1})
    assert answer.status_code == 200, answer.text
    change: Final = answer.json()
    assert (change["kind"], change["version"], change["restored_from"], change["status"]) == (
        "rollback",
        2,
        0,
        "deployed",
    )
    assert (change["created_by"], change["decided_by"], change["actions"]) == (_REVIEWER[0], _REVIEWER[0], [])
    assert "hidden-key" not in answer.text
    assert _sql(proxy.database, _LIVE, agent) == [("old", 2)]
    assert _revisions(proxy.database, agent) == _RESTORED
    served: Final = global_agent_registry.get_agent_by_id(agent)
    assert served is not None and served.agent_card_params["description"] == "old"
    assert served.litellm_params is not None and served.litellm_params["api_key"] == "hidden-key"


@pytest.mark.asyncio
async def test_a_save_finished_while_the_restore_is_published_is_still_served(
    proxy: Proxy,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent: Final = await _twice(proxy)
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
    assert await _restore(proxy, agent) == (200, "rollback")
    assert _sql(proxy.database, _LIVE, agent) == [("later", 3)]
    served: Final = global_agent_registry.get_agent_by_id(agent)
    assert served is not None and served.agent_card_params["description"] == "later"


@pytest.mark.parametrize(
    ("version", "expected", "user", "answer"),
    [
        (0, 0, _REVIEWER, (409, "stale_version")),
        (1, 1, _REVIEWER, (409, "invalid_source")),
        (7, 1, _REVIEWER, (409, "invalid_source")),
        (0, 1, _AUTHOR, (404, "Not Found")),
        (0, 1, ("viewer", LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY), (404, "Not Found")),
    ],
    ids=["stale", "current", "never-held", "member", "view-only"],
)
@pytest.mark.asyncio
async def test_a_refused_restore_changes_nothing(
    proxy: Proxy,  # noqa: F811
    version: int,
    expected: int,
    user: tuple[str, LitellmUserRoles],
    answer: tuple[int, str],
) -> None:
    agent: Final = await _twice(proxy)
    before: Final = _sql(proxy.database, _ALL)
    assert await _restore(proxy, agent, version, expected, user) == answer
    assert _sql(proxy.database, _ALL) == before
    assert _sql(proxy.database, _LIVE, agent) == [("new", 1)]


@pytest.mark.asyncio
async def test_an_agent_that_does_not_exist_cannot_be_restored(proxy: Proxy) -> None:  # noqa: F811
    assert await _restore(proxy, "no-such-agent") == (404, "Not Found")


@pytest.mark.asyncio
async def test_a_version_that_cannot_be_read_is_not_restored(proxy: Proxy) -> None:  # noqa: F811
    agent: Final = await _twice(proxy)
    _sql(
        proxy.database,
        'UPDATE "LiteLLM_AgentRevision" SET config = %s WHERE resource_id = %s AND version = 0',
        "x",
        agent,
    )
    assert await _restore(proxy, agent) == (409, "unreadable_version")
    assert _sql(proxy.database, _LIVE, agent) == [("new", 1)]


@pytest.mark.asyncio
async def test_an_agent_saved_without_provider_settings_is_restored(proxy: Proxy) -> None:  # noqa: F811
    agent: Final = _agent(proxy.database)
    _sql(proxy.database, 'UPDATE "LiteLLM_AgentsTable" SET litellm_params = NULL WHERE agent_id = %s', agent)
    await _admin_save(agent, "new")
    assert await _restore(proxy, agent) == (200, "rollback")
    assert _sql(proxy.database, _LIVE, agent) == [("old", 2)]


@pytest.mark.asyncio
async def test_of_two_restores_at_once_one_wins(proxy: Proxy) -> None:  # noqa: F811
    agent: Final = await _twice(proxy)
    answers: Final = await asyncio.gather(_restore(proxy, agent), _restore(proxy, agent))
    assert sorted(answers) == [(200, "rollback"), (409, "stale_version")]
    assert _revisions(proxy.database, agent) == _RESTORED


@pytest.mark.asyncio
async def test_restores_racing_admin_saves_never_skip_or_repeat_a_version(proxy: Proxy) -> None:  # noqa: F811
    for attempt in range(8):
        agent = await _twice(proxy)
        proxy.caller.user = _REVIEWER
        saving = asyncio.create_task(_admin_save(agent, f"admin-{attempt}"))
        await asyncio.sleep(attempt * 0.004)
        answer, _ = await asyncio.gather(_restore(proxy, agent), saving)
        versions = sorted(row[3] for row in _revisions(proxy.database, agent))
        assert versions == list(range(len(versions))), (answer, versions)
        assert _sql(proxy.database, _LIVE, agent) == [(f"admin-{attempt}", versions[-1])], answer
        assert answer in ((200, "rollback"), (409, "stale_version")), answer


@pytest.mark.asyncio
async def test_a_restore_cut_at_any_statement_saves_all_or_nothing(
    database: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _cuttable(database, monkeypatch) as (relay, cut):
        agent: Final = await _twice(cut)
        refused: Final[list[tuple[int, str]]] = []
        for statement in range(1, 60):
            relay.arm_at(statement)
            answer = await _restore(cut, agent)
            if answer[0] == 200:
                break
            assert relay.dropped.is_set(), (statement, answer)
            refused.append(answer)
            if _sql(database, _LIVE, agent) == [("old", 2)]:  # the commit went through and only its answer was lost
                break
            assert _sql(database, _LIVE, agent) == [("new", 1)], (statement, refused)
            assert _revisions(database, agent) == _SAVED_TWICE, (statement, refused)
        assert _sql(database, _LIVE, agent) == [("old", 2)], refused
        assert _revisions(database, agent) == _RESTORED, refused
        assert set(refused) <= {(503, "store_unavailable")}, refused
        assert len(refused) >= 5, refused
