from __future__ import annotations

import asyncio
import secrets
from collections.abc import Awaitable, Callable, Iterator
from typing import Final

import psycopg
import pytest

from litellm.proxy.agent_endpoints.agent_transaction import is_outage, transaction
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.repositories.rows import (
    AgentIdentityRowsRepository,
    AgentRowsRepository,
    RetiredAgentIdentityRowsRepository,
    RetiredAgentRowsRepository,
)
from litellm.repositories.transactions import QueryFailure, QueryTransaction
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database_relay import database_relay, dropped_connection_relay, plaintext_database_url
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        with psycopg.connect(url) as db:
            db.execute("""
            CREATE FUNCTION fail_retirement() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                CASE NEW.original_agent_id
                WHEN 'syntax' THEN EXECUTE 'SELEC 1';
                WHEN 'missing' THEN PERFORM * FROM no_such_table;
                WHEN 'unsupported' THEN PERFORM count(*) FROM "LiteLLM_RetiredAgent" FOR UPDATE;
                WHEN 'object' THEN PERFORM lastval();
                WHEN 'read_only' THEN RAISE SQLSTATE '25006';
                WHEN 'slow' THEN PERFORM pg_sleep(12);
                ELSE RETURN NEW;
                END CASE;
                RETURN NEW;
            END
            $$;
            CREATE TRIGGER fail_retirement BEFORE INSERT ON "LiteLLM_RetiredAgent"
            FOR EACH ROW EXECUTE FUNCTION fail_retirement();
            """)
        yield url


@pytest.fixture
def agent_database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    return _migrated_database


@pytest.mark.asyncio
async def test_a_returned_refusal_after_mutation_rolls_back_on_the_primary(agent_database: str) -> None:
    refusal: Final = Refused("team_changed", "Team grant changed.")

    async def refuse(tx: QueryTransaction) -> Refused:
        inserted: Final = await RetiredAgentRowsRepository(tx).retire_agent("refused")
        assert inserted == 1
        return refusal

    async with connected_proxy_database(agent_database) as client:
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
    async def retire(tx: QueryTransaction) -> int:
        return await RetiredAgentRowsRepository(tx).retire_agent("kept")

    async with connected_proxy_database(agent_database) as client:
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

    async with connected_proxy_database(one_connection, writer_connections=1) as client:

        async def nothing(tx: QueryTransaction) -> None:
            return None

        async def while_the_only_connection_is_taken(tx: QueryTransaction) -> tuple[object, ...]:
            read: Final = RetiredAgentRowsRepository(client).record_by_original_agent_id("kept", use_writer=True)
            return tuple(await asyncio.gather(transaction(client, nothing), read, return_exceptions=True))

        answer: Final = await transaction(client, while_the_only_connection_is_taken)
    assert isinstance(answer, tuple)
    write, read_error = answer
    assert write == Refused("store_unavailable", "The database is unavailable. Try again.")
    assert isinstance(read_error, QueryFailure)
    assert is_outage(read_error)


def _agent(agent_id: str, name: str) -> dict[str, str]:
    return {
        "agent_id": agent_id,
        "agent_name": name,
        "agent_card_params": "{}",
        "created_by": "test",
        "updated_by": "test",
    }


async def _duplicate_identity(tx: QueryTransaction) -> None:
    values: Final = {"provider": "entra", "issuer": "i", "tenant_id": "t", "client_id": "c"}
    for agent_id in ("first", "second"):
        await AgentRowsRepository(tx).create_agent(_agent(agent_id, agent_id))
        await AgentIdentityRowsRepository(tx).bind_agent_identity({"agent_id": agent_id, **values}, values)


async def _large_name(tx: QueryTransaction) -> None:
    await AgentRowsRepository(tx).create_agent(_agent("large", secrets.token_hex(4000)))


@pytest.mark.asyncio
@pytest.mark.parametrize(("work", "state"), [(_duplicate_identity, "23505"), (_large_name, "54000")])
async def test_registration_errors_outside_the_agent_keys_are_raised(
    agent_database: str, work: Callable[[QueryTransaction], Awaitable[None]], state: str
) -> None:
    async with connected_proxy_database(agent_database) as client:
        with pytest.raises(QueryFailure) as caught:
            await transaction(client, work)
    assert caught.value.sqlstate == state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "state"), [("syntax", "42601"), ("missing", "42P01"), ("unsupported", "0A000"), ("object", "55000")]
)
async def test_sql_errors_are_raised(agent_database: str, case: str, state: str) -> None:
    async def work(tx: QueryTransaction) -> None:
        await RetiredAgentRowsRepository(tx).retire_agent(case)

    async with connected_proxy_database(agent_database) as client:
        with pytest.raises(QueryFailure) as caught:
            await transaction(client, work)
    assert caught.value.sqlstate == state


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [("other", "name"), ("id", "other")], ids=["same_name", "same_id"])
async def test_a_duplicate_agent_name_or_id_is_a_name_conflict(agent_database: str, second: tuple[str, str]) -> None:
    async def register_twice(tx: QueryTransaction) -> None:
        for agent_id, name in (("id", "name"), second):
            await AgentRowsRepository(tx).create_agent(_agent(agent_id, name))

    async with connected_proxy_database(agent_database) as client:
        answer: Final = await transaction(client, register_twice)
    assert answer == Refused("name_conflict", "An agent with this name or ID already exists.")


_CONTENTION_WORDING: Final = ("deadlock detected", "40P01", "canceling statement due to lock timeout")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _CONTENTION_WORDING)
async def test_a_duplicate_agent_name_worded_like_contention_is_a_name_conflict(agent_database: str, name: str) -> None:
    async def register_twice(tx: QueryTransaction) -> None:
        await AgentRowsRepository(tx).create_agent(_agent("first", name))
        await AgentRowsRepository(tx).create_agent(_agent("second", name))

    async with connected_proxy_database(agent_database) as client:
        answer: Final = await transaction(client, register_twice)
    assert answer == Refused("name_conflict", "An agent with this name or ID already exists.")


@pytest.mark.asyncio
@pytest.mark.parametrize("value", _CONTENTION_WORDING)
async def test_another_duplicate_worded_like_contention_is_raised(agent_database: str, value: str) -> None:
    async def retire_twice(tx: QueryTransaction) -> None:
        values: Final = {"agent_id": None, "provider": "entra", "issuer": "i", "tenant_id": "t", "client_id": value}
        await RetiredAgentIdentityRowsRepository(tx).remember_agent_identity(values)
        await RetiredAgentIdentityRowsRepository(tx).remember_agent_identity(values)

    async with connected_proxy_database(agent_database) as client:
        with pytest.raises(QueryFailure) as error:
            await transaction(client, retire_twice)
    assert error.value.sqlstate == "23505"


@pytest.mark.asyncio
async def test_a_deadlock_with_another_change_asks_the_caller_to_retry(agent_database: str) -> None:
    both_hold_one: Final = asyncio.Barrier(2)

    def lock_in_order(first: str, second: str) -> Callable[[QueryTransaction], Awaitable[None]]:
        async def work(tx: QueryTransaction) -> None:
            await AgentRowsRepository(tx).lock_agent_id(first)
            await both_hold_one.wait()
            await AgentRowsRepository(tx).lock_agent_id(second)

        return work

    async with connected_proxy_database(agent_database) as client:
        answers: Final = await asyncio.gather(
            transaction(client, lock_in_order("one", "two")),
            transaction(client, lock_in_order("two", "one")),
        )
    retry: Final = Refused("retry_transaction", "Another change holds this agent. Try again.")
    assert sorted(answers, key=lambda answer: answer is None) == [retry, None]


@pytest.mark.asyncio
async def test_a_lock_held_by_another_change_asks_the_caller_to_retry(agent_database: str) -> None:
    async with connected_proxy_database(agent_database) as client:

        async def take_the_lock(tx: QueryTransaction) -> None:
            await AgentRowsRepository(tx).lock_agent_id("held")

        async def while_holding_the_lock(tx: QueryTransaction) -> Refused | None:
            await AgentRowsRepository(tx).lock_agent_id("held")
            return await transaction(client, take_the_lock)

        answer: Final = await transaction(client, while_holding_the_lock)
    assert answer == Refused("retry_transaction", "Another change holds this agent. Try again.")


_UNAVAILABLE: Final = Refused("store_unavailable", "The database is unavailable. Try again.")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["slow", "read_only"])
async def test_a_database_that_cannot_serve_the_statement_is_an_outage(agent_database: str, case: str) -> None:
    async def work(tx: QueryTransaction) -> None:
        await RetiredAgentRowsRepository(tx).retire_agent(case)

    async with connected_proxy_database(agent_database) as client:
        assert await transaction(client, work) == _UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", [b"cut_here", b"COMMIT"])
async def test_a_connection_cut_mid_transaction_is_an_outage(
    agent_database: str,
    monkeypatch: pytest.MonkeyPatch,
    trigger: bytes,
) -> None:
    async def work(tx: QueryTransaction) -> None:
        await RetiredAgentRowsRepository(tx).retire_agent("cut_here")

    with dropped_connection_relay(plaintext_database_url(agent_database), trigger) as (relay, url):
        monkeypatch.setenv("DATABASE_URL", url)
        async with connected_proxy_database(url) as client:
            relay.arm_once()
            assert await transaction(client, work) == _UNAVAILABLE
            assert relay.dropped.is_set()
    with psycopg.connect(agent_database) as observer:
        assert (
            observer.execute(
                'SELECT 1 FROM "LiteLLM_RetiredAgent" WHERE original_agent_id=%s', ("cut_here",)
            ).fetchone()
            is None
        )


@pytest.mark.asyncio
async def test_a_stopped_database_is_an_outage(agent_database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with database_relay(plaintext_database_url(agent_database), b"stop_here", outage_seconds=None) as (relay, url):
        monkeypatch.setenv("DATABASE_URL", url)
        async with connected_proxy_database(url) as client:
            relay.arm()

            async def stop(tx: QueryTransaction) -> None:
                await RetiredAgentRowsRepository(tx).retire_agent("stop_here")

            assert await transaction(client, stop) == _UNAVAILABLE
            assert await transaction(client, stop) == _UNAVAILABLE
            with pytest.raises(QueryFailure) as unreachable:
                await RetiredAgentRowsRepository(client).record_by_original_agent_id("kept", use_writer=True)
            assert is_outage(unreachable.value)
