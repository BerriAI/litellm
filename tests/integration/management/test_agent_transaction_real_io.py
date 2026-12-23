from __future__ import annotations

import asyncio
import secrets
from collections.abc import Awaitable, Callable, Iterator
from typing import TYPE_CHECKING, Final

import psycopg
import pytest
from prisma import Json
from prisma.errors import DataError, RawQueryError, TableNotFoundError, UniqueViolationError

from litellm.proxy.agent_endpoints.agent_transaction import is_outage, transaction
from litellm.proxy.agent_endpoints.change_refusal import Refused
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database_relay import database_relay, dropped_connection_relay, plaintext_database_url
from tests.integration._support.prisma_clients import connected_proxy_prisma

if TYPE_CHECKING:
    from prisma.types import LiteLLM_AgentsTableCreateInput

    from litellm.proxy.db.prisma_client import PrismaTransaction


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


_INSERT_AGENT: Final = (
    'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by) '
    "VALUES ($1, $2, '{}', 'test', 'test')"
)
_INSERT_RETIRED: Final = 'INSERT INTO "LiteLLM_RetiredAgent" (original_agent_id) VALUES ($1)'


def _agent(agent_id: str, name: str) -> LiteLLM_AgentsTableCreateInput:
    return {
        "agent_id": agent_id,
        "agent_name": name,
        "agent_card_params": Json({}),
        "created_by": "test",
        "updated_by": "test",
    }


async def _syntax_error(tx: PrismaTransaction) -> None:
    await tx.execute_raw("SELEC 1")


async def _missing_table_by_raw_sql(tx: PrismaTransaction) -> None:
    await tx.execute_raw("SELECT * FROM no_such_table")


async def _missing_table_by_model_call(tx: PrismaTransaction) -> None:
    await tx.execute_raw('DROP TABLE "LiteLLM_RetiredAgent"')
    await tx.litellm_retiredagent.find_many()


async def _another_duplicate_by_raw_sql(tx: PrismaTransaction) -> None:
    await tx.execute_raw(_INSERT_RETIRED, "twice")
    await tx.execute_raw(_INSERT_RETIRED, "twice")


async def _another_duplicate_by_model_call(tx: PrismaTransaction) -> None:
    await tx.litellm_retiredagent.create(data={"original_agent_id": "twice"})
    await tx.litellm_retiredagent.create(data={"original_agent_id": "twice"})


async def _identity_registered_twice(tx: PrismaTransaction) -> None:
    for agent_id in ("first", "second"):
        await tx.litellm_agentstable.create(data=_agent(agent_id, agent_id))
        await tx.litellm_agentidentity.create(
            data={"agent_id": agent_id, "provider": "entra", "issuer": "i", "tenant_id": "t", "client_id": "c"}
        )


async def _name_too_large_to_index_by_model_call(tx: PrismaTransaction) -> None:
    await tx.litellm_agentstable.create(data=_agent("large", secrets.token_hex(4000)))


async def _name_too_large_to_index_by_raw_sql(tx: PrismaTransaction) -> None:
    await tx.execute_raw(_INSERT_AGENT, "large", secrets.token_hex(4000))


async def _unsupported_statement(tx: PrismaTransaction) -> None:
    await tx.query_raw('SELECT count(*) FROM "LiteLLM_RetiredAgent" FOR UPDATE')


async def _object_not_ready(tx: PrismaTransaction) -> None:
    await tx.query_raw("SELECT lastval()")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("work", "error"),
    [
        (_syntax_error, RawQueryError),
        (_missing_table_by_raw_sql, RawQueryError),
        (_missing_table_by_model_call, TableNotFoundError),
        (_another_duplicate_by_raw_sql, RawQueryError),
        (_another_duplicate_by_model_call, UniqueViolationError),
        (_identity_registered_twice, UniqueViolationError),
        (_name_too_large_to_index_by_model_call, DataError),
        (_name_too_large_to_index_by_raw_sql, RawQueryError),
        (_unsupported_statement, RawQueryError),
        (_object_not_ready, RawQueryError),
    ],
)
async def test_what_is_neither_an_outage_nor_a_known_refusal_is_raised(
    agent_database: str, work: Callable[[PrismaTransaction], Awaitable[None]], error: type[Exception]
) -> None:
    async with connected_proxy_prisma(agent_database) as client:
        with pytest.raises(error):
            await transaction(client, work)


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [("other", "name"), ("id", "other")], ids=["same_name", "same_id"])
@pytest.mark.parametrize("raw", [False, True], ids=["model_call", "raw_sql"])
async def test_a_duplicate_agent_name_or_id_is_a_name_conflict(
    agent_database: str, second: tuple[str, str], raw: bool
) -> None:
    async def register_twice(tx: PrismaTransaction) -> None:
        for agent_id, name in (("id", "name"), second):
            if raw:
                await tx.execute_raw(_INSERT_AGENT, agent_id, name)
            else:
                await tx.litellm_agentstable.create(data=_agent(agent_id, name))

    async with connected_proxy_prisma(agent_database) as client:
        answer: Final = await transaction(client, register_twice)
    assert answer == Refused("name_conflict", "An agent with this name or ID already exists.")


_CONTENTION_WORDING: Final = ("deadlock detected", "40P01", "canceling statement due to lock timeout")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _CONTENTION_WORDING)
async def test_a_duplicate_agent_name_worded_like_contention_is_a_name_conflict(agent_database: str, name: str) -> None:
    async def register_twice(tx: PrismaTransaction) -> None:
        await tx.execute_raw(_INSERT_AGENT, "first", name)
        await tx.execute_raw(_INSERT_AGENT, "second", name)

    async with connected_proxy_prisma(agent_database) as client:
        answer: Final = await transaction(client, register_twice)
    assert answer == Refused("name_conflict", "An agent with this name or ID already exists.")


@pytest.mark.asyncio
@pytest.mark.parametrize("value", _CONTENTION_WORDING)
async def test_another_duplicate_worded_like_contention_is_raised(agent_database: str, value: str) -> None:
    async def retire_twice(tx: PrismaTransaction) -> None:
        await tx.execute_raw(_INSERT_RETIRED, value)
        await tx.execute_raw(_INSERT_RETIRED, value)

    async with connected_proxy_prisma(agent_database) as client:
        with pytest.raises(RawQueryError):
            await transaction(client, retire_twice)


@pytest.mark.asyncio
async def test_a_deadlock_with_another_change_asks_the_caller_to_retry(agent_database: str) -> None:
    both_hold_one: Final = asyncio.Barrier(2)

    def lock_in_order(first: str, second: str) -> Callable[[PrismaTransaction], Awaitable[None]]:
        async def work(tx: PrismaTransaction) -> None:
            await tx.execute_raw(f'LOCK TABLE "{first}" IN ACCESS EXCLUSIVE MODE')
            await both_hold_one.wait()
            await tx.execute_raw(f'LOCK TABLE "{second}" IN ACCESS EXCLUSIVE MODE')

        return work

    async with connected_proxy_prisma(agent_database) as client:
        answers: Final = await asyncio.gather(
            transaction(client, lock_in_order("LiteLLM_RetiredAgent", "LiteLLM_AgentsTable")),
            transaction(client, lock_in_order("LiteLLM_AgentsTable", "LiteLLM_RetiredAgent")),
        )
    retry: Final = Refused("retry_transaction", "Another change holds this agent. Try again.")
    assert sorted(answers, key=lambda answer: answer is None) == [retry, None]


@pytest.mark.asyncio
async def test_a_lock_held_by_another_change_asks_the_caller_to_retry(agent_database: str) -> None:
    lock: Final = 'LOCK TABLE "LiteLLM_RetiredAgent" IN ACCESS EXCLUSIVE MODE'

    async with connected_proxy_prisma(agent_database) as client:

        async def take_the_lock(tx: PrismaTransaction) -> None:
            await tx.execute_raw(lock)

        async def while_holding_the_lock(tx: PrismaTransaction) -> Refused | None:
            await tx.execute_raw(lock)
            return await transaction(client, take_the_lock)

        answer: Final = await transaction(client, while_holding_the_lock)
    assert answer == Refused("retry_transaction", "Another change holds this agent. Try again.")


_UNAVAILABLE: Final = Refused("store_unavailable", "The database is unavailable. Try again.")


async def _statement_timeout(tx: PrismaTransaction) -> None:
    await tx.execute_raw("SET LOCAL statement_timeout = '100ms'")
    await tx.execute_raw("SELECT pg_sleep(1)")


async def _read_only_server_by_raw_sql(tx: PrismaTransaction) -> None:
    await tx.execute_raw("SET TRANSACTION READ ONLY")
    await tx.execute_raw(_INSERT_RETIRED, "read_only")


async def _read_only_server_by_model_call(tx: PrismaTransaction) -> None:
    await tx.execute_raw("SET TRANSACTION READ ONLY")
    await tx.litellm_retiredagent.create(data={"original_agent_id": "read_only"})


@pytest.mark.asyncio
@pytest.mark.parametrize("work", [_statement_timeout, _read_only_server_by_raw_sql, _read_only_server_by_model_call])
async def test_a_database_that_cannot_serve_the_statement_is_an_outage(
    agent_database: str, work: Callable[[PrismaTransaction], Awaitable[None]]
) -> None:
    async with connected_proxy_prisma(agent_database) as client:
        assert await transaction(client, work) == _UNAVAILABLE


async def _cut_during_raw_sql(tx: PrismaTransaction) -> None:
    await tx.query_raw("SELECT 'cut_here'")


async def _cut_during_a_model_call(tx: PrismaTransaction) -> None:
    await tx.litellm_retiredagent.find_many(where={"original_agent_id": "cut_here"})


async def _cut_during_commit(tx: PrismaTransaction) -> None:
    await tx.query_raw("SELECT 'no cut yet'")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("work", "trigger"),
    [(_cut_during_raw_sql, b"cut_here"), (_cut_during_a_model_call, b"cut_here"), (_cut_during_commit, b"COMMIT")],
)
async def test_a_connection_cut_mid_transaction_is_an_outage(
    agent_database: str,
    monkeypatch: pytest.MonkeyPatch,
    work: Callable[[PrismaTransaction], Awaitable[None]],
    trigger: bytes,
) -> None:
    with dropped_connection_relay(plaintext_database_url(agent_database), trigger) as (relay, url):
        monkeypatch.setenv("DATABASE_URL", url)
        async with connected_proxy_prisma(url) as client:
            relay.arm_once()
            assert await transaction(client, work) == _UNAVAILABLE
            assert relay.dropped.is_set()


@pytest.mark.asyncio
async def test_a_stopped_database_is_an_outage(agent_database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with database_relay(plaintext_database_url(agent_database), b"stop_here", outage_seconds=None) as (relay, url):
        monkeypatch.setenv("DATABASE_URL", url)
        async with connected_proxy_prisma(url) as client:
            relay.arm()

            async def stop(tx: PrismaTransaction) -> None:
                await tx.query_raw("SELECT 'stop_here'")

            assert await transaction(client, stop) == _UNAVAILABLE
            assert await transaction(client, stop) == _UNAVAILABLE
            with pytest.raises(DataError) as unreachable:
                await client.writer_db.query_raw("SELECT 1")
            assert is_outage(unreachable.value)
