import asyncio
import os
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Final, Literal
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from fastapi import HTTPException, Request
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import TypeAdapter

from litellm.proxy._types import UpdateTeamRequest, UserAPIKeyAuth
from litellm.proxy.agent_endpoints import agent_registry, endpoints
from litellm.proxy.agent_endpoints.agent_registry import AgentDeploy, AgentRegistry
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler
from litellm.proxy.change_requests.agent_grant import grant_agent_to_restricted_team
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal, RollbackRequest, SnapshotConfig
from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.proxy.management_endpoints.team_endpoints import update_team
from litellm.types.agents import AgentConfig
from tests.integration._support.database import read_rows, write_rows
from tests.integration.management._change_request_world import (
    ADMIN,
    BASE_URL,
    World,
    agent_rows,
    isolated_world,
    team_agents,
    versions_of,
)


@pytest.mark.asyncio
async def test_admin_can_reuse_an_approved_delete_name_while_peer_and_replica_still_list_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peer: Final = AgentRegistry()
    monkeypatch.setattr(endpoints, "AGENT_REGISTRY", peer)
    request: Final = Request({"type": "http", "method": "POST", "path": "/v1/agents", "headers": []})
    name: Final = f"fake-agent-{uuid.uuid4()}"
    async with isolated_world(monkeypatch) as world:
        other: Final = await endpoints.create_agent({"agent_name": f"{name}-other"}, request, ADMIN)
        world.track_agent(other.agent_id)
        old: Final = await endpoints.create_agent({"agent_name": name}, request, ADMIN)
        world.track_agent(old.agent_id)
        deletion: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=old.agent_id, change=None)
        )
        async with world.client.tx() as replica:
            await replica.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            assert await replica.litellm_agentstable.find_unique(where={"agent_name": name}) is not None
            await world.deployed(deletion)
            assert peer.get_agent_by_name(name) is not None
            with monkeypatch.context() as context:
                context.setattr(
                    world.client, "db", RoutingPrismaWrapper(world.client.writer_db, PrismaWrapper(replica))
                )
                new: Final = await endpoints.create_agent({"agent_name": name}, request, ADMIN)
                world.track_agent(new.agent_id)
        assert agent_rows(old.agent_id) == []
        assert agent_rows(new.agent_id)[0]["agent_name"] == name
        assert [agent.agent_id for agent in peer.get_agent_list([name])] == [new.agent_id]
        assert peer.get_agent_by_id(old.agent_id) is None
        assert peer.get_agent_by_id(other.agent_id) == other


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["yaml", "shadowed_yaml", "database"])
async def test_admin_cannot_replace_a_configured_name_or_its_new_database_owner(
    monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    peer: Final = AgentRegistry()
    monkeypatch.setattr(endpoints, "AGENT_REGISTRY", peer)
    request: Final = Request({"type": "http", "method": "POST", "path": "/v1/agents", "headers": []})
    name: Final = f"fake-agent-{uuid.uuid4()}"
    config: Final[AgentConfig] = {"agent_name": name, "agent_card_params": {"url": "http://fake-agent.invalid/a2a"}}
    async with isolated_world(monkeypatch) as world:
        old: Final = await endpoints.create_agent({"agent_name": name}, request, ADMIN) if owner == "database" else None
        if old is not None:
            world.track_agent(old.agent_id)
            await world.deployed(await world.propose_rename(old.agent_id, f"{name}-renamed"))
        else:
            peer.load_agents_from_config([config])
            if owner == "shadowed_yaml":
                peer.deregister_agent(name)
        expected: Final = [await world.admin_agent(config)] if old is not None else []
        assert old is None or peer.get_agent_by_name(name) == old
        before: Final = peer.get_agent_list()
        with pytest.raises(HTTPException) as conflict:
            await endpoints.create_agent({"agent_name": name}, request, ADMIN)
        assert conflict.value.status_code == 400
        assert peer.get_agent_list() == before
        assert [
            row["agent_id"]
            for row in read_rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (name,))
        ] == expected


@pytest.mark.asyncio
async def test_rollback_on_a_read_only_writer_can_be_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    parts: Final = urlsplit(database_url)
    query: Final = "&".join(filter(None, (parts.query, "connection_limit=1")))
    monkeypatch.setenv("DATABASE_URL", urlunsplit(parts._replace(query=query)))
    async with isolated_world(monkeypatch) as world:
        monkeypatch.setenv("DATABASE_URL", database_url)
        agent_id: Final = await world.admin_agent({"tpm_limit": 1})
        await AgentRegistry().patch_agent_in_db(agent_id, {"tpm_limit": 2}, world.client, updated_by="root")
        target: Final = RollbackRequest(resource_type="agent", resource_id=agent_id, version=1)
        before: Final = (agent_rows(agent_id), versions_of(agent_id))
        await world.client.writer_db.execute_raw("SET default_transaction_read_only = on")
        try:
            result: Final = await world.engine.rollback(ADMIN, target, BASE_URL)
            assert result == Refusal(status_code=503, detail="The change request database is read-only")
            assert (agent_rows(agent_id), versions_of(agent_id)) == before
        finally:
            await world.client.writer_db.execute_raw("RESET default_transaction_read_only")
        retry: Final = await world.engine.rollback(ADMIN, target, BASE_URL)
        assert isinstance(retry, Proposal) and retry.version == 3
        assert agent_rows(agent_id)[0]["tpm_limit"] == 1


async def _race_proposal(world: World, action: str) -> Proposal:
    if action == "grant":
        return await world.propose_create(await world.team(agents=["fake-existing"]))
    if action == "create":
        return await world.propose_create(await world.team())
    agent_id: Final = await world.admin_agent()
    change: Final = {"agent_name": f"renamed-{agent_id}"} if action == "rename" else None
    return await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=change))


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "rename", "delete"])
async def test_a_deploy_on_a_read_only_writer_can_be_retried(monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    parts: Final = urlsplit(database_url)
    query: Final = "&".join(filter(None, (parts.query, "connection_limit=1")))
    monkeypatch.setenv("DATABASE_URL", urlunsplit(parts._replace(query=query)))
    async with isolated_world(monkeypatch) as world:
        monkeypatch.setenv("DATABASE_URL", database_url)
        proposal: Final = await _race_proposal(world, action)
        before: Final = (agent_rows(proposal.resource_id), versions_of(proposal.resource_id))
        await world.client.writer_db.execute_raw("SET default_transaction_read_only = on")
        result: Final = await world.deploy(proposal)
        assert result == Refusal(status_code=503, detail="The change request database is read-only")
        assert (agent_rows(proposal.resource_id), versions_of(proposal.resource_id)) == before
        await world.client.writer_db.execute_raw("RESET default_transaction_read_only")
        assert (await world.deployed(proposal)).status == "deployed"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "rename", "delete", "grant", "rollback"])
async def test_a_deploy_answers_with_the_committed_version_even_if_history_or_team_is_then_locked(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    parts: Final = urlsplit(database_url)
    query: Final = "&".join(filter(None, (parts.query, "connection_limit=1")))
    monkeypatch.setenv("DATABASE_URL", urlunsplit(parts._replace(query=query)))
    async with isolated_world(monkeypatch) as world:
        monkeypatch.setenv("DATABASE_URL", database_url)
        proposal: Final = await _race_proposal(world, action)
        await world.client.writer_db.execute_raw("SET lock_timeout = '200ms'")
        with psycopg.connect(database_url) as holder, monkeypatch.context() as patch:
            begin: Final = world.client.writer_db.tx
            _ = holder.execute("SET LOCAL lock_timeout = '5s'")

            @asynccontextmanager
            async def lock_after_commit(*, timeout: timedelta, max_wait: timedelta) -> AsyncGenerator[object]:
                async with begin(timeout=timeout, max_wait=max_wait) as tx:
                    yield tx
                if action == "grant":
                    _ = holder.execute('LOCK TABLE "LiteLLM_TeamTable" IN ACCESS EXCLUSIVE MODE')
                else:
                    _ = holder.execute('LOCK TABLE "LiteLLM_ResourceVersion" IN ACCESS EXCLUSIVE MODE')

            patch.setattr(world.client.writer_db, "tx", lock_after_commit)
            answer: Final = (
                await world.engine.rollback(
                    ADMIN,
                    RollbackRequest(resource_type="agent", resource_id=proposal.resource_id, version=1),
                    BASE_URL,
                )
                if action == "rollback"
                else await world.engine.deploy(ADMIN, proposal.id, BASE_URL, note="")
            )
            assert holder.execute(
                "SELECT 1 FROM pg_locks WHERE pid = pg_backend_pid() AND mode = 'AccessExclusiveLock' AND granted"
            ).fetchone()
        if action == "rollback":
            history: Final = await world.engine.history(ADMIN, proposal.resource_id, BASE_URL)
            assert not isinstance(history, Refusal)
            assert [row.version for row in history] == [1, 2]
            assert answer == history[-1]
            return
        stored: Final = await world.engine.get(ADMIN, proposal.id, BASE_URL)
        retry: Final = await world.deploy(proposal)
    assert isinstance(stored, Proposal) and stored.status == "deployed"
    assert (stored.version, stored.note) == (proposal.made_from + 1, "")
    assert isinstance(retry, Refusal) and retry.status_code == 409
    assert answer == stored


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
            await AgentRegistry().patch_agent_in_db(
                agent_id, {"agent_name": f"other-{agent_id}", "tpm_limit": 42}, world.client, "root"
            )
            rename: Final = await world.propose_rename(agent_id, old.agent_name)
            with monkeypatch.context() as context:
                routed: Final = RoutingPrismaWrapper(world.client.writer_db, PrismaWrapper(replica))
                context.setattr(world.client, "db", routed)
                deployed: Final = await world.deployed(rename)
        written: Final = agent_rows(agent_id)
        listed: Final = agent_registry.global_agent_registry.get_agent_by_id(agent_id)
    assert (written[0]["agent_name"], written[0]["version"]) == (old.agent_name, 3)
    assert listed is not None and listed.tpm_limit == 42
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


class ReloadLock(asyncio.Lock):
    def __init__(self) -> None:
        super().__init__()
        self.ready = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        if self.locked():
            self.ready.set()
        return await super().acquire()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
async def test_an_older_reload_cannot_undo_a_direct_admin_write(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    lock: Final = ReloadLock()
    monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
    registry: Final = agent_registry.global_agent_registry
    request: Final = Request({"type": "http", "method": method, "path": "/v1/agents", "headers": []})
    name: Final = f"fake-agent-{uuid.uuid4()}"
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"agent_name": name})
        await registry.apply_deploy(agent_id, world.client)
        new_name: Final = f"{name}-updated"

        async def write() -> str:
            if method == "POST":
                created: Final = await endpoints.create_agent({"agent_name": new_name}, request, ADMIN)
                world.track_agent(created.agent_id)
                return created.agent_id
            if method == "PUT":
                await endpoints.update_agent(agent_id, {"agent_name": new_name}, request, ADMIN)
            elif method == "PATCH":
                await endpoints.patch_agent(agent_id, {"agent_name": new_name}, request, ADMIN)
            else:
                await endpoints.delete_agent(agent_id, ADMIN)
            return agent_id

        async with lock:
            before: Final = await registry.get_all_agents_from_db(world.client)
            writing: Final = asyncio.create_task(write())
            writing.add_done_callback(lambda _: lock.ready.set())
            await asyncio.wait_for(lock.ready.wait(), timeout=20)
            registry.load_agents_from_db_and_config(db_agents=before)
        written: Final = await writing
        listed: Final = [(a.agent_id, a.agent_name) for a in registry.get_agent_list([name, new_name])]
        expected: Final = [(written, new_name)] if method != "DELETE" else []
        if method == "POST":
            expected.append((agent_id, name))
        assert sorted(listed) == sorted(expected)
        assert registry.db_agent_names.intersection((name, new_name)) == {n for _, n in expected}


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "rename", "delete"])
async def test_a_reload_that_read_the_agents_before_a_deploy_committed_cannot_undo_it(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    lock: Final = ReloadLock()
    monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
    registry: Final = agent_registry.global_agent_registry
    async with isolated_world(monkeypatch) as world:
        proposal: Final = await _race_proposal(world, action)
        async with lock:
            before: Final = await registry.get_all_agents_from_db(world.client)
            deploying: Final = asyncio.create_task(world.deployed(proposal))
            deploying.add_done_callback(lambda _: lock.ready.set())
            await asyncio.wait_for(lock.ready.wait(), timeout=20)
            committed: Final = {row["agent_name"] for row in agent_rows(proposal.resource_id)}
            registry.load_agents_from_db_and_config(db_agents=before)
        await deploying
    stale: Final = {row["agent_name"] for row in before if row["agent_id"] == proposal.resource_id} - committed
    listed: Final = {agent.agent_name for agent in registry.agent_list if agent.agent_id == proposal.resource_id}
    assert listed == committed
    assert not stale & registry.db_agent_names
    assert listed <= registry.db_agent_names
    assert all(registry.get_agent_by_name(name) == registry.get_agent_by_id(proposal.resource_id) for name in listed)


class DelayFirstPublication(asyncio.Lock):
    def __init__(self) -> None:
        super().__init__()
        self.committed = asyncio.Event()
        self.resume = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        if not self.committed.is_set():
            self.committed.set()
            await self.resume.wait()
        return await super().acquire()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PATCH"])
@pytest.mark.parametrize("approved", [False, True], ids=["direct", "approved"])
async def test_a_late_uncached_write_cannot_republish_a_deleted_agent(
    monkeypatch: pytest.MonkeyPatch, approved: bool, method: str
) -> None:
    lock: Final = DelayFirstPublication()
    registry: Final = agent_registry.global_agent_registry
    request: Final = Request({"type": "http", "method": method, "path": "/v1/agents", "headers": []})
    async with isolated_world(monkeypatch) as world:
        name: Final = f"fake-cold-{uuid.uuid4()}"
        monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
        config: Final[AgentConfig] = {"agent_name": name, "agent_card_params": {}}
        patched: Final = await world.admin_agent(config) if method == "PATCH" else None
        delayed: Final = asyncio.create_task(
            endpoints.patch_agent(patched, {"tpm_limit": 7}, request, ADMIN)
            if patched is not None
            else endpoints.create_agent(config, request, ADMIN)
        )
        try:
            await asyncio.wait_for(lock.committed.wait(), timeout=20)
            (row,) = read_rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (name,))
            agent_id: Final = row["agent_id"]
            assert isinstance(agent_id, str)
            world.track_agent(agent_id)
            assert registry.get_agent_by_id(agent_id) is None
            if approved:
                await world.deployed(
                    await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=None))
                )
            else:
                await endpoints.delete_agent(agent_id, ADMIN)
        finally:
            lock.resume.set()
            await delayed
        assert agent_rows(agent_id) == []
        assert registry.get_agent_by_id(agent_id) is None
        assert registry.get_agent_list([name]) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [False, True], ids=["rename", "delete"])
async def test_a_late_rename_cannot_undo_a_later_deploy_or_evict_the_new_owner_of_its_name(
    monkeypatch: pytest.MonkeyPatch, delete: bool
) -> None:
    lock: Final = DelayFirstPublication()
    registry: Final = agent_registry.global_agent_registry
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        original: Final = await world.deployed(await world.propose_create(team))
        agent_id: Final = original.resource_id
        name: Final = f"renamed-{agent_id}"
        rename: Final = await world.propose_rename(agent_id, name)
        monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
        delayed: Final = asyncio.create_task(world.deployed(rename))
        try:
            await asyncio.wait_for(lock.committed.wait(), timeout=20)
            assert agent_rows(agent_id)[0]["agent_name"] == name
            change: Final = None if delete else {"agent_name": f"latest-{agent_id}"}
            later: Final = await world.propose(
                ProposeRequest(resource_type="agent", resource_id=agent_id, change=change)
            )
            await world.deployed(later)
            owner: Final = await world.deployed(await world.propose_create(team, name))
        finally:
            lock.resume.set()
            await delayed
        expected: Final = [] if delete else [(f"latest-{agent_id}", agent_id)]
        assert [(row["agent_name"], agent_id) for row in agent_rows(agent_id)] == expected
        assert agent_rows(owner.resource_id)[0]["agent_name"] == name
        assert [a.agent_id for a in registry.get_agent_list([name])] == [owner.resource_id]
        listed: Final = sorted((a.agent_name, a.agent_id) for a in registry.get_agent_list())
        assert listed == sorted([*expected, (name, owner.resource_id)])
        assert registry.db_agent_names == {agent_name for agent_name, _ in listed}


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


@pytest.mark.asyncio
async def test_admin_patch_queued_behind_a_deploy_publishes_the_limit_once_under_the_new_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: Final = agent_registry.global_agent_registry
    request: Final = Request({"type": "http", "method": "PATCH", "path": "/v1/agents", "headers": []})
    async with isolated_world(monkeypatch) as world:
        name: Final = f"fake-agent-{uuid.uuid4()}"
        agent_id: Final = await world.admin_agent({"agent_name": name, "agent_card_params": {}})
        await registry.apply_deploy(agent_id, world.client)
        renamed: Final = f"{name}-updated"
        proposal: Final = await world.propose_rename(agent_id, renamed)
        # Queue a second lock between the writes so the rename publishes before PATCH can commit.
        sql: Final = 'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE'
        async with await psycopg.AsyncConnection.connect(os.environ["DATABASE_URL"]) as barrier:
            with psycopg.connect(os.environ["DATABASE_URL"]) as lock:
                lock.execute(sql, (agent_id,))
                deploying: Final = asyncio.create_task(world.deployed(proposal))
                deploy_pid: Final = await _until_a_query_waits_on(lock.info.backend_pid)
                holding: Final = asyncio.create_task(barrier.execute(sql, (agent_id,)))
                await _until_a_query_waits_on(deploy_pid)
                updating: Final = asyncio.create_task(endpoints.patch_agent(agent_id, {"tpm_limit": 7}, request, ADMIN))
                await _until_a_query_waits_on(barrier.info.backend_pid)
            await holding
            await deploying
            owner: Final = await world.admin_agent({"agent_name": name, "agent_card_params": {}})
            await registry.apply_deploy(owner, world.client)
        patched: Final = await updating
        assert (patched.agent_name, patched.tpm_limit) == (renamed, 7)
        assert [(r["agent_name"], r["version"], r["tpm_limit"]) for r in agent_rows(agent_id)] == [(renamed, 3, 7)]
        assert [a.agent_id for a in registry.get_agent_list([name])] == [owner]
        assert [(a.agent_id, a.tpm_limit) for a in registry.get_agent_list([renamed])] == [(agent_id, 7)]


async def _until_a_query_waits_on(writer_pid: int) -> int:
    for _ in range(200):
        waiting = read_rows(
            "SELECT pid FROM pg_stat_activity WHERE %s::integer = ANY(pg_blocking_pids(pid))",
            (str(writer_pid),),
        )
        if waiting:
            return int(str(waiting[0]["pid"]))
        await asyncio.sleep(0.05)
    raise AssertionError("no query waited on the open write")


@pytest.mark.asyncio
async def test_an_unrelated_team_edit_finishing_after_deploy_keeps_the_cached_grant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        old: Final = await world.admin_agent()
        team: Final = await world.team(agents=[old])
        proposal: Final = await world.propose_create(team)
        member: Final = UserAPIKeyAuth(user_id="ana", team_id=team)
        edit: Final = UpdateTeamRequest.model_validate(
            {"team_id": team, "object_permission": {"vector_stores": ["store"]}}
        )
        request: Final = Request({"type": "http", "method": "POST", "path": "/team/update", "headers": []})
        with psycopg.connect(os.environ["DATABASE_URL"]) as lock:
            lock.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (team,))
            editing: Final = asyncio.ensure_future(update_team(edit, request, ADMIN, None))
            await _until_a_query_waits_on(lock.info.backend_pid)
            await world.deployed(proposal)
            assert await AgentRequestHandler.is_agent_allowed(proposal.resource_id, member)
        await editing
        assert team_agents(team) == [old, proposal.resource_id]
        assert await AgentRequestHandler.is_agent_allowed(proposal.resource_id, member)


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


async def _apply_action(
    world: World, proposer: UserAPIKeyAuth, agent: str, action: str, step: int
) -> tuple[Proposal, str | None]:
    name: Final = agent_rows(agent)[0]["agent_name"]
    assert isinstance(name, str)
    target: Final = f"rename-{agent}-{step}"
    proposal: Final = await world.propose_rename(agent, target)
    if action == "edit":
        replacement: Final = f"admin-{agent}-{step}"
        await AgentRegistry().patch_agent_in_db(agent, {"agent_name": replacement}, world.client, "root")
        return proposal, replacement
    if action == "reject":
        rejected: Final = await world.engine.reject(ADMIN, proposal.id, None, BASE_URL)
        assert isinstance(rejected, Proposal) and rejected.status == "rejected"
        return proposal, name
    if action == "withdraw":
        withdrawn: Final = await world.engine.withdraw(proposer, proposal.id, BASE_URL)
        assert isinstance(withdrawn, Proposal) and withdrawn.status == "withdrawn"
        return proposal, name
    if action == "delete":
        await AgentRegistry().delete_agent_from_db(agent, world.client, "root")
        return proposal, None
    if action == "race":
        rival: Final = await world.propose_rename(agent, f"rival-{agent}-{step}")
        results: Final = await asyncio.gather(world.deploy(proposal), world.deploy(rival))
        (winner,) = [result for result in results if isinstance(result, Proposal)]
        assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]
        return proposal, target if winner.id == proposal.id else f"rival-{agent}-{step}"
    await world.deployed(proposal)
    return proposal, target


async def _check_write(world: World, proposal: Proposal, name: str | None, prefix: Sequence[str]) -> None:
    agent: Final = proposal.resource_id
    version: Final = 1 + sum(a not in ("reject", "withdraw") for a in prefix)
    retry: Final = await world.deploy(proposal)
    assert isinstance(retry, Refusal) and retry.status_code == 409
    history: Final = versions_of(agent)
    assert [v[0] for v in history if v[1] == "deployed"] == list(range(1, version + 1))
    if name is None:
        assert agent_rows(agent) == []
        return
    (row,) = agent_rows(agent)
    assert (row["version"], row["agent_name"]) == (version, name)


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
                proposal, name = await _apply_action(world, proposer, agent, action, step)
                await _check_write(world, proposal, name, actions[: step + 1])
                if action == "delete":
                    break


@pytest.mark.asyncio
async def test_deploy_preserves_a_grant_an_admin_already_added_for_the_pending_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team(agents=["original"])
        proposal: Final = await world.propose_create(team)
        assigned: Final = ["original", proposal.resource_id]
        edit: Final = UpdateTeamRequest.model_validate({"team_id": team, "object_permission": {"agents": assigned}})
        request: Final = Request({"type": "http", "method": "POST", "path": "/team/update", "headers": []})
        await update_team(edit, request, ADMIN, None)
        assert team_agents(team) == assigned
        deployed: Final = await world.deployed(proposal)
        grants: Final = team_agents(team)
    assert deployed.version == 1
    assert grants == assigned


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("replacement", [None, [], ["replacement"]])
async def test_a_team_edit_only_replaces_a_concurrent_grant_if_it_supplies_agents(
    monkeypatch: pytest.MonkeyPatch, existing: bool, replacement: Sequence[str] | None
) -> None:
    async with isolated_world(monkeypatch) as world:
        prior: Final = ["original"] if existing else []
        team: Final = await world.team(agents=prior or None, access_group="group-a")
        proposal: Final = await world.propose_create(team)
        changes: Final = {"vector_stores": ["store"], **({"agents": replacement} if replacement is not None else {})}
        edit: Final = UpdateTeamRequest.model_validate({"team_id": team, "object_permission": changes})
        request: Final = Request({"type": "http", "method": "POST", "path": "/team/update", "headers": []})
        async with world.client.db.tx(timeout=timedelta(seconds=30)) as grant:
            await grant_agent_to_restricted_team(grant, team, proposal.resource_id, proposal.id)
            owner: Final = await grant.query_raw("SELECT pg_backend_pid() AS pid")
            editing: Final = asyncio.ensure_future(update_team(edit, request, ADMIN, None))
            await _until_a_query_waits_on(int(str(owner[0]["pid"])))
            if existing and replacement is None:
                # Keep the grant open beyond Prisma's five-second default while the unrelated edit waits.
                await grant.query_raw("SELECT 1 AS held FROM pg_sleep(7)")
        await editing
        linked: Final = read_rows(
            'SELECT agents, vector_stores FROM "LiteLLM_TeamTable" JOIN "LiteLLM_ObjectPermissionTable" '
            "USING (object_permission_id) WHERE team_id = %s",
            (team,),
        )
    expected: Final = [*prior, proposal.resource_id] if replacement is None else replacement
    assert linked == [{"agents": expected, "vector_stores": ["store"]}]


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
                recorded: Final = TypeAdapter(list[str]).validate_python(grants, strict=True)
                assert sorted(recorded) == sorted([*(existing or ()), *winners])


@pytest.mark.asyncio
async def test_deleting_a_team_can_revoke_a_proposal_while_deploy_waits_for_the_team(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team(agents=["existing"])
        proposal: Final = await world.propose_create(team)
        with psycopg.connect(os.environ["DATABASE_URL"]) as deleting:
            deleting.execute('SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE', (team,))
            deploying: Final = asyncio.create_task(world.deploy(proposal))
            await _until_a_query_waits_on(deleting.info.backend_pid)
            deleting.execute('SELECT 1 FROM "LiteLLM_ResourceVersion" WHERE id = %s FOR UPDATE NOWAIT', (proposal.id,))
            deleting.execute('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,))
        result: Final = await deploying
        assert isinstance(result, Refusal) and result.status_code == 400
        assert agent_rows(proposal.resource_id) == []
        assert versions_of(proposal.resource_id) == [(None, "proposed", None, "ana", None, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("deploy", [True, False], ids=("approve", "reject"))
async def test_a_decision_checks_the_reviewer_after_waiting_for_a_roster_change(
    monkeypatch: pytest.MonkeyPatch, deploy: bool
) -> None:
    async with isolated_world(monkeypatch, team_admins_approve=True) as world:
        team: Final = await world.team(agents=["existing"], admin="tess")
        proposal: Final = await world.propose_create(team)
        reviewer: Final = UserAPIKeyAuth(user_id="tess", team_id=team)
        with psycopg.connect(os.environ["DATABASE_URL"]) as revoking:
            revoking.execute('UPDATE "LiteLLM_TeamTable" SET members_with_roles = %s WHERE team_id = %s', ("[]", team))
            deciding: Final = asyncio.create_task(
                world.deploy(proposal, reviewer)
                if deploy
                else world.engine.reject(reviewer, proposal.id, None, BASE_URL)
            )
            await _until_a_query_waits_on(revoking.info.backend_pid)
        result: Final = await deciding
        assert isinstance(result, Refusal) and result.status_code == 403
        assert agent_rows(proposal.resource_id) == []
        assert team_agents(team) == ["existing"]
        assert versions_of(proposal.resource_id) == [(None, "proposed", None, "ana", None, True)]
