import asyncio
import os
from collections.abc import Mapping, Sequence
from functools import reduce
from itertools import permutations
from typing import Final, NamedTuple

import httpx
import psycopg
import pytest
from pydantic import TypeAdapter

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.change_requests.types import Proposal
from tests.integration._support.database import read_rows
from tests.integration.management._change_request_routed_world import routed_world
from tests.integration.management._change_request_world import ADMIN, MEMBERS, agent_rows

_PATH: Final = "/v1/change_requests"
_HISTORY: Final = TypeAdapter(tuple[Proposal, ...])
_PROPOSALS: Final = ("left", "right", "sibling")
_WRITERS: Final = ("left", "right", "restore")


class _Trace(NamedTuple):
    codes: Mapping[str, int]
    statuses: Mapping[str, str]
    snapshots: tuple[tuple[str, int | None], ...]  # (agent_name, restored_from)


def _step(trace: _Trace, action: str) -> _Trace:
    codes, statuses, snapshots = trace
    if action == "withdraw":
        return _Trace({**codes, action: 200}, {**statuses, "left": "withdrawn"}, snapshots)
    # The row lock makes every writer observe v2. Only the first eligible writer can advance it.
    if len(snapshots) != 2 or statuses.get(action) == "withdrawn":
        return _Trace({**codes, action: 409}, statuses, snapshots)
    if action == "restore":
        return _Trace({**codes, action: 200}, statuses, (*snapshots, (snapshots[0][0], 1)))
    return _Trace(
        {**codes, action: 200}, {**statuses, action: "deployed"}, (*snapshots, (f"{snapshots[0][0]}-{action}", None))
    )


def _legal_traces(original: str, withdraw: bool) -> Sequence[_Trace]:
    initial: Final = _Trace({}, dict.fromkeys(_PROPOSALS, "proposed"), ((original, None), (f"{original}-base", None)))
    ready: Final = _step(initial, "withdraw") if withdraw else initial
    return tuple(reduce(_step, order, ready) for order in permutations(_WRITERS))


async def _wait_for_writers(holder: int, count: int) -> None:
    # A later writer can wait behind another waiter instead of the original holder.
    for _ in range(200):
        rows = read_rows(
            """WITH RECURSIVE waiting(pid) AS (
                   SELECT %s::integer UNION SELECT a.pid FROM pg_stat_activity a
                   JOIN waiting w ON w.pid = ANY(pg_blocking_pids(a.pid))
               ) SELECT pid FROM waiting""",
            (str(holder),),
        )
        if len(rows) == count + 1:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"Expected {count} blocked writers")


def _snapshot(version: Proposal) -> tuple[str, int | None]:
    assert version.config is not None
    name: Final = version.config["agent_name"]
    assert isinstance(name, str)
    return name, version.restored_from


async def _history(admin: httpx.AsyncClient, agent: str) -> tuple[Proposal, ...]:
    response: Final = await admin.get(_PATH, params={"resource_id": agent})
    versions: Final = _HISTORY.validate_json(response.raise_for_status().content)
    for number, version in enumerate(versions, 1):
        assert (version.version, version.made_from, version.status) == (number, number - 1, "deployed")
    (live,) = agent_rows(agent)
    assert versions[-1].config is not None
    assert (live["version"], live["agent_name"]) == (len(versions), versions[-1].config["agent_name"])
    return versions


@pytest.mark.asyncio
@pytest.mark.parametrize("order", tuple(permutations(_WRITERS)))
@pytest.mark.parametrize("withdraw", [False, True])
async def test_overlapping_decisions_match_a_valid_order_even_after_restoring_the_same_settings(
    monkeypatch: pytest.MonkeyPatch, order: Sequence[str], withdraw: bool
) -> None:
    async with routed_world(monkeypatch) as world:
        agent: Final = await world.admin_agent()
        original: Final = str(agent_rows(agent)[0]["agent_name"])
        team: Final = await world.team(MEMBERS)
        author: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        target: Final = {"resource_type": "agent", "resource_id": agent}
        async with world.signed_in(ADMIN) as admin, world.signed_in(author) as ana:

            async def propose(name: str) -> str:
                response: Final = await ana.post(_PATH, json={**target, "change": {"agent_name": f"{original}-{name}"}})
                assert response.status_code == 200, response.text
                return Proposal.model_validate_json(response.content).id

            async def deploy(proposal: str) -> httpx.Response:
                return await admin.post(f"{_PATH}/{proposal}/decide", json={"deploy": True})

            async def restore(version: int) -> httpx.Response:
                return await admin.post(f"{_PATH}/rollback", json={**target, "version": version})

            assert (await deploy(await propose("base"))).status_code == 200
            proposals: Final = {name: await propose(name) for name in _PROPOSALS}

            async def queue(action: str, count: int, holder: int) -> asyncio.Task[httpx.Response]:
                task: Final = asyncio.create_task(restore(1) if action == "restore" else deploy(proposals[action]))
                await _wait_for_writers(holder, count)
                return task

            with psycopg.connect(os.environ["DATABASE_URL"]) as lock:
                lock.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (agent,))
                tasks: Final = [await queue(action, i, lock.info.backend_pid) for i, action in enumerate(order, 1)]
                withdrawal: Final = await ana.post(f"{_PATH}/{proposals['left']}/withdraw") if withdraw else None
            responses: Final = dict(zip(order, await asyncio.gather(*tasks), strict=True))
            codes: Final = {
                **{name: result.status_code for name, result in responses.items()},
                **({"withdraw": withdrawal.status_code} if withdrawal is not None else {}),
            }
            versions: Final = await _history(admin, agent)
            for response in responses.values():
                if response.is_success:
                    assert Proposal.model_validate_json(response.content) == versions[-1]
            statuses: Final = {
                name: Proposal.model_validate_json((await admin.get(f"{_PATH}/{key}")).content).status
                for name, key in proposals.items()
            }
            observed: Final = _Trace(
                codes,
                statuses,
                tuple(map(_snapshot, versions)),
            )
            assert observed in _legal_traces(original, withdraw)

            # Returning to the same settings must never make a stale proposal current again.
            restored: Final = Proposal.model_validate_json((await restore(2)).raise_for_status().content)
            assert (restored.version, restored.restored_from, restored.config) == (4, 2, versions[1].config)
            for name, key in proposals.items():
                assert (await deploy(key)).status_code == 409
                proposal = Proposal.model_validate_json((await admin.get(f"{_PATH}/{key}")).content)
                assert (proposal.status, proposal.out_of_date) == (statuses[name], statuses[name] == "proposed")
            assert await _history(admin, agent) == (*versions, restored)
