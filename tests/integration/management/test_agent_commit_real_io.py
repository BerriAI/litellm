from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Final

import psycopg
import pytest
from fastapi import HTTPException

from litellm.proxy.agent_endpoints.agent_commit import is_outage, transaction
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.types.agents import AgentConfig, AgentResponse, PatchAgentRequest
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.client import eventually
from tests.integration._support.prisma_clients import connected_proxy_prisma

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

_BLOCKED_BY: Final = "SELECT 1 FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))"


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def agent_database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    return _migrated_database


@pytest.mark.asyncio
async def test_a_returned_refusal_after_mutation_rolls_back_on_the_primary(agent_database: str) -> None:
    refusal: Final = Refused("team_changed", "Team grant changed.")

    async def refuse(tx: PrismaTransaction) -> Refused:
        inserted: Final = await tx.execute_raw(
            'INSERT INTO "LiteLLM_RetiredAgent" (original_agent_id) VALUES ($1)', "refused"
        )
        assert inserted == 1
        return refusal

    async with connected_proxy_prisma(agent_database) as client:
        assert await transaction(client, refuse) == refusal
    with psycopg.connect(agent_database) as observer:
        assert (
            observer.execute(
                'SELECT original_agent_id FROM "LiteLLM_RetiredAgent" WHERE original_agent_id=%s', ("refused",)
            ).fetchall()
            == []
        )


@pytest.mark.asyncio
async def test_a_save_that_fails_its_check_of_the_current_agent_writes_nothing(agent_database: str) -> None:
    registry: Final = AgentRegistry()

    def refuse(current: AgentResponse) -> None:
        raise HTTPException(422, f"{current.agent_name} is managed")

    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db(
            {"agent_name": "checked", "agent_card_params": {}, "rpm_limit": 1}, client, "admin"
        )
        replacement: Final = AgentConfig(agent_name="renamed", agent_card_params={})
        with pytest.raises(HTTPException) as patched:
            await registry.patch_agent_in_db(saved.agent_id, {"rpm_limit": 2}, client, "admin", refuse)
        with pytest.raises(HTTPException) as replaced:
            await registry.update_agent_in_db(saved.agent_id, replacement, client, "admin", refuse)
    assert (patched.value.detail, replaced.value.detail) == ("checked is managed", "checked is managed")
    with psycopg.connect(agent_database) as observer:
        live: Final = 'SELECT agent_name, rpm_limit FROM "LiteLLM_AgentsTable" WHERE agent_id=%s'
        assert observer.execute(live, (saved.agent_id,)).fetchall() == [("checked", 1)]


Save = Callable[[AgentRegistry, "PrismaClient", str], Awaitable[AgentResponse | Mapping[str, object]]]
_SAVES: Final[Mapping[str, Save]] = {
    "admin_edit": lambda registry, client, agent: registry.update_agent_in_db(
        agent, {"agent_name": f"put-{agent}", "agent_card_params": {}}, client, "bob"
    ),
    "delete": lambda registry, client, agent: registry.delete_agent_from_db(agent, client, "bob"),
}


async def _race(
    database: str, registry: AgentRegistry, client: PrismaClient, agent: str, save: Save, first: str
) -> None:
    """Start ``save`` and let ``first`` commit after it has read the agent but before it can write."""
    with psycopg.connect(database) as winner, psycopg.connect(database, autocommit=True) as observer:
        winner.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s FOR UPDATE', (agent,))
        pending: Final = asyncio.create_task(asyncio.wait_for(save(registry, client, agent), timeout=20))
        held_by: Final = (winner.info.backend_pid,)
        await asyncio.to_thread(
            eventually,
            lambda: observer.execute(_BLOCKED_BY, held_by).fetchall(),
            lambda rows: len(rows) == 1,
            seconds=2.5,
        )
        winner.execute(first, (agent,))
        winner.commit()
        await pending


@pytest.mark.parametrize("kind", tuple(_SAVES))
@pytest.mark.asyncio
async def test_an_admin_save_that_loses_one_race_still_succeeds(
    agent_database: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": f"raced-{kind}"}, client, "alice")
        bump: Final = 'UPDATE "LiteLLM_AgentsTable" SET version = version + 1 WHERE agent_id=%s'
        await _race(agent_database, registry, client, saved.agent_id, _SAVES[kind], bump)
    with psycopg.connect(agent_database) as observer:
        live: Final = 'SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id=%s'
        assert observer.execute(live, (saved.agent_id,)).fetchall() == ([] if kind == "delete" else [(3,)])


@pytest.mark.asyncio
async def test_admins_who_lose_the_same_race_keep_every_independent_edit(agent_database: str) -> None:
    registry: Final = AgentRegistry()
    edits: Final[tuple[PatchAgentRequest, ...]] = (
        {"rpm_limit": 11},
        {"tpm_limit": 22},
        {"session_rpm_limit": 33},
        {"session_tpm_limit": 44},
    )
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "simultaneous-edits"}, client, "alice")
        agent: Final = (saved.agent_id,)
        with psycopg.connect(agent_database) as winner, psycopg.connect(agent_database, autocommit=True) as observer:
            winner.execute('UPDATE "LiteLLM_AgentsTable" SET version = version + 1 WHERE agent_id=%s', agent)
            pending: Final = asyncio.gather(
                *(registry.patch_agent_in_db(saved.agent_id, edit, client, "bob") for edit in edits),
                return_exceptions=True,
            )
            waiting: Final = (
                "SELECT pid FROM pg_stat_activity WHERE datname = current_database() "
                "AND wait_event_type = 'Lock' AND query LIKE 'UPDATE \"LiteLLM_AgentsTable\"%'"
            )
            try:
                await asyncio.to_thread(
                    eventually, lambda: observer.execute(waiting).fetchall(), lambda rows: len(rows) == len(edits), 2.5
                )
            finally:
                winner.commit()
                results = await pending
            assert all(isinstance(result, AgentResponse) for result in results), results
            live: Final = (
                "SELECT version, rpm_limit, tpm_limit, session_rpm_limit, session_tpm_limit "
                'FROM "LiteLLM_AgentsTable" WHERE agent_id=%s'
            )
            assert observer.execute(live, agent).fetchall() == [(2 + len(edits), 11, 22, 33, 44)]


@pytest.mark.parametrize("kind", tuple(_SAVES))
@pytest.mark.asyncio
async def test_a_save_that_loses_to_a_deletion_finds_no_agent(
    agent_database: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": f"deleted-under-{kind}"}, client, "alice")
        with pytest.raises(HTTPException) as failure:
            await _race(
                agent_database,
                registry,
                client,
                saved.agent_id,
                _SAVES[kind],
                'DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id=%s',
            )
    assert failure.value.status_code == 404


@pytest.mark.asyncio
async def test_a_value_the_column_cannot_hold_is_not_reported_as_an_outage(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prisma.errors import DataError

    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "limits"}, client, "alice")
        with pytest.raises(DataError, match="3000000000"):
            await registry.patch_agent_in_db(saved.agent_id, {"tpm_limit": 3_000_000_000}, client, "alice")
    with psycopg.connect(agent_database) as observer:
        live: Final = 'SELECT version, tpm_limit FROM "LiteLLM_AgentsTable" WHERE agent_id=%s'
        assert observer.execute(live, (saved.agent_id,)).fetchall() == [(1, None)]


@pytest.mark.asyncio
async def test_a_successful_change_is_kept_and_returned(agent_database: str) -> None:
    async def retire(tx: PrismaTransaction) -> int:
        return await tx.execute_raw('INSERT INTO "LiteLLM_RetiredAgent" (original_agent_id) VALUES ($1)', "kept")

    async with connected_proxy_prisma(agent_database) as client:
        assert await transaction(client, retire) == 1
    with psycopg.connect(agent_database) as db:
        kept: Final = 'SELECT original_agent_id FROM "LiteLLM_RetiredAgent" WHERE original_agent_id=%s'
        assert db.execute(kept, ("kept",)).fetchall() == [("kept",)]


@pytest.mark.asyncio
async def test_a_full_connection_pool_is_an_outage_and_not_a_bug(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    one_connection: Final = f"{agent_database}{'&' if '?' in agent_database else '?'}connection_limit=1&pool_timeout=1"
    monkeypatch.setenv("DATABASE_URL", one_connection)

    async with connected_proxy_prisma(one_connection) as client:

        async def nothing(tx: PrismaTransaction) -> None:
            return None

        async def while_the_only_connection_is_taken(tx: PrismaTransaction) -> tuple[object, ...]:
            read: Final = client.writer_db.query_raw("SELECT 1")
            return await transaction(client, nothing), *await asyncio.gather(read, return_exceptions=True)

        answer: Final = await transaction(client, while_the_only_connection_is_taken)
    assert isinstance(answer, tuple)
    write, read_error = answer
    assert write == Refused("store_unavailable", "The database is unavailable. Try again.")
    assert isinstance(read_error, Exception)
    assert "connection pool" in str(read_error)
    assert is_outage(read_error)


@pytest.mark.asyncio
async def test_a_worker_serves_what_it_saved_even_when_it_cannot_read_it_back(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "served", "rpm_limit": 1}, client, "alice")
    # Leaving the block disconnected the client, so every read through it now fails.
    await registry.apply_committed_agent(client, saved.agent_id, saved.model_copy(update={"rpm_limit": 2}))
    assert [(agent.agent_id, agent.rpm_limit) for agent in registry.get_agent_list()] == [(saved.agent_id, 2)]
    await registry.apply_committed_agent(client, saved.agent_id, None)
    assert registry.get_agent_list() == ()
