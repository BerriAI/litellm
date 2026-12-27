import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from typing import Final

import psycopg
import pytest
import pytest_asyncio

from litellm.proxy.guardrails.guardrail_registry import (
    GuardrailChangedMeanwhileError,
    GuardrailNotFoundError,
    GuardrailRegistry,
)
from litellm.proxy.utils import PrismaClient
from litellm.types.guardrails import Guardrail
from tests.integration._support.client import eventually
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database

_REGISTRY: Final = GuardrailRegistry()


def _guardrail(name: str, description: str) -> Guardrail:
    return Guardrail(
        guardrail_name=name,
        litellm_params={"guardrail": "hide-secrets", "mode": "pre_call"},
        guardrail_info={"description": description},
    )


@pytest_asyncio.fixture(loop_scope="function")
async def stored() -> AsyncIterator[tuple[PrismaClient, str, str]]:
    name: Final = f"integration-conditional-{uuid.uuid4().hex}"
    async with connected_proxy_database(os.environ["DATABASE_URL"]) as client:
        created: Final = await _REGISTRY.add_guardrail_to_db(_guardrail(name, "created"), client)
        try:
            yield client, str(created["guardrail_id"]), name
        finally:
            await _REGISTRY.delete_guardrail_from_db(str(created["guardrail_id"]), client)


async def _read(client: PrismaClient, guardrail_id: str) -> Guardrail:
    row: Final = await _REGISTRY.get_guardrail_by_id_from_db(guardrail_id, client, use_writer=True)
    assert row is not None
    return row


async def _save(client: PrismaClient, guardrail_id: str, name: str, description: str, read_at: object) -> Guardrail:
    return await _REGISTRY.update_guardrail_in_db(
        guardrail_id, _guardrail(name, description), client, expected_updated_at=read_at
    )


def _wait_until_queued(writers: int) -> None:
    eventually(
        lambda: read_rows(
            "SELECT pid FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'", ()
        ),
        lambda blocked: len(blocked) >= writers,
    )


async def _save_in_turn(
    client: PrismaClient, guardrail_id: str, name: str, version: object, descriptions: tuple[str, ...]
) -> None:
    if not descriptions:
        return
    saved: Final = await _save(client, guardrail_id, name, descriptions[0], version)
    assert saved["updated_at"] == (await _read(client, guardrail_id))["updated_at"]
    await _save_in_turn(client, guardrail_id, name, saved["updated_at"], descriptions[1:])


@pytest.mark.asyncio
async def test_two_updates_from_one_version_have_exactly_one_winner(stored: tuple[PrismaClient, str, str]) -> None:
    client, guardrail_id, name = stored
    read_at: Final = (await _read(client, guardrail_id))["updated_at"]

    async with await psycopg.AsyncConnection.connect(os.environ["DATABASE_URL"]) as holder:
        await holder.execute(
            'SELECT 1 FROM "LiteLLM_GuardrailsTable" WHERE guardrail_id = %s FOR UPDATE', (guardrail_id,)
        )
        writers: Final = [
            asyncio.create_task(_save(client, guardrail_id, name, writer, read_at)) for writer in ("first", "second")
        ]
        await asyncio.to_thread(_wait_until_queued, len(writers))
        await holder.rollback()

    results: Final = await asyncio.gather(*writers, return_exceptions=True)
    winners: Final = [result for result in results if not isinstance(result, BaseException)]
    losers: Final = [result for result in results if isinstance(result, BaseException)]

    assert [type(loser) for loser in losers] == [GuardrailChangedMeanwhileError]
    assert len(winners) == 1
    latest: Final = await _read(client, guardrail_id)
    assert (latest["guardrail_info"], latest["updated_at"]) == (winners[0]["guardrail_info"], winners[0]["updated_at"])


@pytest.mark.asyncio
async def test_a_version_that_was_read_or_returned_always_matches(stored: tuple[PrismaClient, str, str]) -> None:
    client, guardrail_id, name = stored
    write_rows(
        'UPDATE "LiteLLM_GuardrailsTable" SET updated_at = %s WHERE guardrail_id = %s',
        ("2026-01-01 00:00:00.999999", guardrail_id),
    )
    read_at: Final = (await _read(client, guardrail_id))["updated_at"]

    await _save_in_turn(client, guardrail_id, name, read_at, tuple(str(attempt) for attempt in range(25)))


@pytest.mark.asyncio
async def test_an_update_without_a_version_makes_an_earlier_read_stale(
    stored: tuple[PrismaClient, str, str],
) -> None:
    client, guardrail_id, name = stored
    read_at: Final = (await _read(client, guardrail_id))["updated_at"]
    await asyncio.sleep(0.005)
    await _REGISTRY.update_guardrail_in_db(guardrail_id, _guardrail(name, "unconditional"), client)

    with pytest.raises(GuardrailChangedMeanwhileError):
        await _save(client, guardrail_id, name, "stale", read_at)

    assert (await _read(client, guardrail_id))["guardrail_info"] == {"description": "unconditional"}


async def _replaces_a_simultaneous_save(client: PrismaClient, guardrail_id: str, name: str) -> bool:
    """True when a save from the version an earlier save answered with replaced a save that started alongside it."""
    read_at: Final = (await _read(client, guardrail_id))["updated_at"]
    mine, _ = await asyncio.gather(
        _save(client, guardrail_id, name, "mine", read_at),
        _REGISTRY.update_guardrail_in_db(guardrail_id, _guardrail(name, "other"), client),
        return_exceptions=True,
    )
    if isinstance(mine, BaseException) or (await _read(client, guardrail_id))["guardrail_info"] != {
        "description": "other"
    }:
        return False
    try:
        await _save(client, guardrail_id, name, "again", mine["updated_at"])
    except GuardrailChangedMeanwhileError:
        return False
    return True


@pytest.mark.asyncio
async def test_a_save_in_the_same_millisecond_makes_the_version_before_it_stale(
    stored: tuple[PrismaClient, str, str],
) -> None:
    client, guardrail_id, name = stored

    replaced: Final = [await _replaces_a_simultaneous_save(client, guardrail_id, name) for _ in range(200)]

    assert sum(replaced) == 0


@pytest.mark.asyncio
async def test_a_conditional_update_of_a_deleted_guardrail_is_not_found() -> None:
    name: Final = f"integration-conditional-{uuid.uuid4().hex}"
    async with connected_proxy_database(os.environ["DATABASE_URL"]) as client:
        created: Final = await _REGISTRY.add_guardrail_to_db(_guardrail(name, "created"), client)
        guardrail_id: Final = str(created["guardrail_id"])
        read_at: Final = (await _read(client, guardrail_id))["updated_at"]
        await _REGISTRY.delete_guardrail_from_db(guardrail_id, client)

        with pytest.raises(GuardrailNotFoundError, match=f"Guardrail not found, passed guardrail_id={guardrail_id}"):
            await _save(client, guardrail_id, name, "after delete", read_at)
