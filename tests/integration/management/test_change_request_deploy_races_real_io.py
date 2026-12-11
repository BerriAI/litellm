import asyncio
import os
import uuid
from collections.abc import Sequence
from typing import Final, Literal

import psycopg
import pytest
from fastapi import HTTPException
from hypothesis import given, settings
from hypothesis import strategies as st
from integration._support.database import read_rows, write_rows
from integration.management._change_request_world import (
    ADMIN,
    BASE_URL,
    agent_rows,
    isolated_world,
    team_agents,
    versions_of,
)

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints import agent_registry
from litellm.proxy.agent_endpoints.agent_registry import AgentDeploy, AgentRegistry
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal, SnapshotConfig
from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper


@pytest.mark.asyncio
async def test_a_deploy_diffs_against_the_writer_when_the_replica_still_has_the_proposed_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        async with world.client.tx() as replica:
            await replica.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            old: Final = await replica.litellm_agentstable.find_unique(where={"agent_id": agent_id})
            assert old is not None
            await AgentRegistry().patch_agent_in_db(agent_id, {"agent_name": f"other-{agent_id}"}, world.client, "root")
            rename: Final = await world.propose_rename(agent_id, old.agent_name)
            with monkeypatch.context() as context:
                routed: Final = RoutingPrismaWrapper(world.client.writer_db, PrismaWrapper(replica))
                context.setattr(world.client, "db", routed)
                deployed: Final = await world.deployed(rename)
        written: Final = agent_rows(agent_id)
    assert (written[0]["agent_name"], written[0]["version"]) == (old.agent_name, 3)
    assert deployed.config is not None
    assert deployed.config["agent_name"] == old.agent_name


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, {"agent_name": "renamed"}], ids=["delete", "update"])
async def test_a_deploy_over_an_agent_this_release_cannot_read_is_refused_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    change: SnapshotConfig | None,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        proposal: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change=change)
        )
        write_rows(
            'UPDATE "LiteLLM_AgentsTable" SET execution_mode = %s WHERE agent_id = %s',
            ("an-execution-mode-from-a-newer-release", agent_id),
        )
        result: Final = await world.deploy(proposal)
        written: Final = agent_rows(agent_id)
        versions: Final = versions_of(agent_id)
    assert isinstance(result, Refusal)
    assert result.status_code == 409
    assert len(written) == 1
    assert [version[:2] for version in versions] == [(1, "deployed"), (None, "proposed")]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "rename", "delete"])
async def test_a_reload_that_read_the_agents_before_a_deploy_committed_cannot_undo_it(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    ready: Final = asyncio.Event()

    class ReloadLock(asyncio.Lock):
        async def acquire(self) -> Literal[True]:
            if self.locked():
                ready.set()
            return await super().acquire()

    lock: Final = ReloadLock()
    monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
    registry: Final = agent_registry.global_agent_registry
    async with isolated_world(monkeypatch) as world:
        if action == "create":
            proposal = await world.propose_create(await world.team())
        else:
            agent_id: Final = await world.admin_agent()
            change: Final = {"agent_name": f"renamed-{agent_id}"} if action == "rename" else None
            proposal = await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=change))
        async with lock:
            before: Final = await registry.get_all_agents_from_db(world.client)
            deploying: Final = asyncio.create_task(world.deployed(proposal))
            deploying.add_done_callback(lambda _: ready.set())
            await asyncio.wait_for(ready.wait(), timeout=20)
            committed: Final = {row["agent_name"] for row in agent_rows(proposal.resource_id)}
            registry.load_agents_from_db_and_config(db_agents=before)
        await deploying
    stale: Final = {row["agent_name"] for row in before if row["agent_id"] == proposal.resource_id} - committed
    listed: Final = {agent.agent_name for agent in registry.agent_list if agent.agent_id == proposal.resource_id}
    assert listed == committed
    assert not stale & registry.db_agent_names
    assert listed <= registry.db_agent_names
    assert all(registry.get_agent_by_name(name) == registry.get_agent_by_id(proposal.resource_id) for name in listed)


@pytest.mark.asyncio
async def test_two_deploys_of_one_delete_at_once_land_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        delete: Final = await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=None))
        results: Final = await asyncio.gather(world.deploy(delete), world.deploy(delete))
        written: Final = agent_rows(agent_id)
        versions: Final = versions_of(agent_id)
    assert sorted(type(result).__name__ for result in results) == ["Proposal", "Refusal"]
    assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]
    assert written == []
    assert [version[:2] for version in versions] == [(1, "deployed"), (2, "deployed")]


@pytest.mark.asyncio
async def test_two_deploys_of_one_create_at_once_land_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        create: Final = await world.propose_create(await world.team())
        results: Final = await asyncio.gather(world.deploy(create), world.deploy(create))
        written: Final = agent_rows(create.resource_id)
        versions: Final = versions_of(create.resource_id)
    assert sorted(type(result).__name__ for result in results) == ["Proposal", "Refusal"]
    assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]
    assert [row["version"] for row in written] == [1]
    assert [version[:2] for version in versions] == [(1, "deployed")]


@pytest.mark.asyncio
async def test_a_deploy_racing_an_admin_delete_never_fails_with_anything_but_a_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        rename: Final = await world.propose_rename(agent_id, f"raced-{uuid.uuid4().hex}")
        deployed, _ = await asyncio.gather(
            world.deploy(rename), AgentRegistry().delete_agent_from_db(agent_id, world.client, deleted_by="other-admin")
        )
        written: Final = agent_rows(agent_id)
    assert written == []
    assert isinstance(deployed, Proposal) or (isinstance(deployed, Refusal) and deployed.status_code == 409)


@pytest.mark.asyncio
async def test_a_writer_deploying_for_an_agent_that_is_gone_answers_409_and_an_admin_write_keeps_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing: Final = f"cr-missing-{uuid.uuid4().hex}"
    deploy: Final = AgentDeploy(f"cr-proposal-{uuid.uuid4().hex}")
    async with isolated_world(monkeypatch) as world:
        registry: Final = AgentRegistry()
        with pytest.raises(HTTPException) as on_patch:
            await registry.patch_agent_in_db(missing, {"tpm_limit": 1}, world.client, "root", deploy)
        with pytest.raises(HTTPException) as on_delete:
            await registry.delete_agent_from_db(missing, world.client, "root", deploy)
        with pytest.raises(ValueError, match="Agent not found, passed agent_id="):
            await registry.delete_agent_from_db(missing, world.client, "root")
        with pytest.raises(Exception, match="not found") as on_admin_patch:
            await registry.patch_agent_in_db(missing, {"tpm_limit": 1}, world.client, "root")
    assert (on_patch.value.status_code, on_delete.value.status_code) == (409, 409)
    assert not isinstance(on_admin_patch.value, HTTPException)


async def _until_a_query_waits_on(writer_pid: int) -> None:
    for _ in range(200):
        waiting: Final = read_rows(
            "SELECT count(*) AS n FROM pg_stat_activity WHERE %s::integer = ANY(pg_blocking_pids(pid))",
            (str(writer_pid),),
        )
        if waiting[0]["n"]:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("no query waited on the open write")


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [False, True])
async def test_rejection_while_deploy_waits_for_the_agent_rolls_back_the_write(
    monkeypatch: pytest.MonkeyPatch, delete: bool
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        before: Final = agent_rows(agent_id)
        change: Final = None if delete else {"agent_name": f"rename-{agent_id}"}
        proposal: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change=change)
        )
        with psycopg.connect(os.environ["DATABASE_URL"]) as lock:
            lock.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (agent_id,))
            deploying: Final = asyncio.create_task(world.deploy(proposal))
            await _until_a_query_waits_on(lock.info.backend_pid)
            rejected: Final = await world.engine.reject(ADMIN, proposal.id, "too late", BASE_URL)
        result: Final = await deploying
        assert isinstance(rejected, Proposal) and rejected.status == "rejected"
        assert isinstance(result, Refusal) and result.status_code == 409
        assert agent_rows(agent_id) == before
        assert [v[:2] for v in versions_of(agent_id)] == [(1, "deployed"), (None, "rejected")]


@pytest.mark.asyncio
@settings(max_examples=20, deadline=None)
@given(st.lists(st.sampled_from(("edit", "reject", "withdraw", "race", "deploy", "delete")), min_size=2, max_size=7))
async def test_only_winning_writes_advance_the_agent_and_its_history(actions: Sequence[str]) -> None:
    with pytest.MonkeyPatch.context() as patch:
        async with isolated_world(patch) as world:
            team: Final = await world.team()
            create: Final = await world.propose_create(team)
            await world.deployed(create)
            agent: Final = create.resource_id
            proposer: Final = UserAPIKeyAuth(user_id="ana", team_id=team)
            for step, action in enumerate(actions):
                version = 1 + sum(a not in ("reject", "withdraw") for a in actions[: step + 1])
                name = agent_rows(agent)[0]["agent_name"]
                target = f"rename-{agent}-{step}"
                proposal = await world.propose_rename(agent, target)
                if action == "edit":
                    name = f"admin-{agent}-{step}"
                    await AgentRegistry().patch_agent_in_db(agent, {"agent_name": name}, world.client, "root")
                elif action == "reject":
                    rejected = await world.engine.reject(ADMIN, proposal.id, None, BASE_URL)
                    assert isinstance(rejected, Proposal) and rejected.status == "rejected"
                elif action == "withdraw":
                    withdrawn = await world.engine.withdraw(proposer, proposal.id, BASE_URL)
                    assert isinstance(withdrawn, Proposal) and withdrawn.status == "withdrawn"
                elif action == "delete":
                    await AgentRegistry().delete_agent_from_db(agent, world.client, "root")
                elif action == "race":
                    rival = await world.propose_rename(agent, f"rival-{agent}-{step}")
                    results = await asyncio.gather(world.deploy(proposal), world.deploy(rival))
                    (winner,) = [result for result in results if isinstance(result, Proposal)]
                    assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]
                    name = target if winner.id == proposal.id else f"rival-{agent}-{step}"
                else:
                    await world.deployed(proposal)
                    name = target
                retry = await world.deploy(proposal)
                assert isinstance(retry, Refusal) and retry.status_code == 409
                history = versions_of(agent)
                assert [v[0] for v in history if v[1] == "deployed"] == list(range(1, version + 1))
                if action == "delete":
                    assert agent_rows(agent) == []
                    break
                (row,) = agent_rows(agent)
                assert (row["version"], row["agent_name"]) == (version, name)


@pytest.mark.asyncio
async def test_a_create_deployed_while_another_write_gives_the_team_its_first_agent_grant_keeps_both_grants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held_agent: Final = f"cr-held-{uuid.uuid4().hex}"
    held_permission: Final = f"cr-held-permission-{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team(access_group="group-a")
        create: Final = await world.propose_create(team)
        with psycopg.connect(os.environ["DATABASE_URL"]) as grant:
            grant.execute(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents) VALUES (%s, ARRAY[%s])',
                (held_permission, held_agent),
            )
            grant.execute(
                'UPDATE "LiteLLM_TeamTable" SET object_permission_id = %s WHERE team_id = %s', (held_permission, team)
            )
            deploy: Final = asyncio.create_task(world.deployed(create))
            await _until_a_query_waits_on(grant.info.backend_pid)
        await deploy
        granted: Final = team_agents(team)
        permissions: Final = read_rows(
            'SELECT agents FROM "LiteLLM_ObjectPermissionTable" WHERE %s = ANY(agents)', (create.resource_id,)
        )
    assert granted == [held_agent, create.resource_id]
    assert [row["agents"] for row in permissions] == [[held_agent, create.resource_id]]


@pytest.mark.asyncio
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(("agents", "group", "open")), st.lists(st.booleans(), min_size=2, max_size=5))
async def test_concurrent_creates_and_retries_grant_each_winner_once(
    restriction: str, decisions: Sequence[bool]
) -> None:
    with pytest.MonkeyPatch.context() as patch:
        async with isolated_world(patch) as world:
            existing: Final = ("existing",) if restriction == "agents" else None
            team: Final = await world.team(agents=existing, access_group="group" if restriction == "group" else None)
            proposals: Final = [await world.propose_create(team) for _ in decisions]
            results: Final = await asyncio.gather(
                *(
                    world.deploy(p) if deploy else world.engine.reject(ADMIN, p.id, None, BASE_URL)
                    for p, deploy in zip(proposals, decisions, strict=True)
                )
            )
            retries: Final = await asyncio.gather(*(world.deploy(p) for p in proposals))
            grants: Final = team_agents(team)
            winners: Final = [p.resource_id for p, deploy in zip(proposals, decisions, strict=True) if deploy]
            assert [r.status for r in results if isinstance(r, Proposal)] == [
                "deployed" if deploy else "rejected" for deploy in decisions
            ]
            assert [r.status_code for r in retries if isinstance(r, Refusal)] == [409] * len(decisions)
            assert [p.resource_id for p in proposals if agent_rows(p.resource_id)] == winners
            if restriction == "open" or (restriction == "group" and not winners):
                assert grants is None
            else:
                assert isinstance(grants, list)
                assert sorted(grants) == sorted([*(existing or ()), *winners])
