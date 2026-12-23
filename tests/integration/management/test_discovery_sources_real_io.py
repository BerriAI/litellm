import asyncio
from collections.abc import Iterator
from dataclasses import replace
from typing import Final

import psycopg
import pytest

import litellm

from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.health import health
from litellm.proxy.agent_discovery.records import Conflict, Unavailable
from litellm.proxy.agent_discovery.sources import DiscoverySourceEdit, create, edit, stop, sync
from tests.integration.management._discovery import (
    credential,
    no_credential,
    AWS,
    age,
    isolated_store,
    saved,
)

pytestmark: Final = pytest.mark.asyncio


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def test_vanished_lock_holder_cannot_block_stop(store: Store) -> None:
    await create(store, AWS)
    locked: Final = asyncio.Event()

    async def vanish() -> None:
        async with store.transaction():
            locked.set()
            await asyncio.Event().wait()

    holder: Final = asyncio.create_task(vanish())

    async def stop_when_possible() -> None:
        while True:
            try:
                assert (await stop(store, True, "operator")).stopped
                return
            except psycopg.errors.LockNotAvailable:
                continue

    try:
        await asyncio.wait_for(locked.wait(), 5)
        await asyncio.wait_for(stop_when_possible(), 20)
    finally:
        holder.cancel()
        await asyncio.gather(holder, return_exceptions=True)


async def test_missing_switch_after_empty_stop_blocks_first_source(store: Store) -> None:
    assert (await stop(store, True, "operator")).stopped
    with psycopg.connect(store.connection()[0]) as db:
        db.execute('DELETE FROM "LiteLLM_Config" WHERE param_name=%s', (store.key,))
    restarted: Final = replace(store, slots=asyncio.Semaphore(2))
    with pytest.raises(Unavailable):
        await create(restarted, AWS)
    with pytest.raises(Unavailable):
        async with restarted.transaction(read=True):
            pytest.fail("lost Stop was reported as running")


async def test_unknown_credential_cannot_initialize_discovery(store: Store) -> None:
    with pytest.raises(ValueError, match="Unknown credential"):
        await create(replace(store, credential=no_credential), AWS)
    with psycopg.connect(store.connection()[0]) as db:
        assert (
            db.execute(
                'SELECT param_name FROM "LiteLLM_Config" WHERE param_name IN (%s,%s)',
                (store.key, store.key + ":initialized"),
            ).fetchall()
            == []
        )


async def test_sync_answers_with_the_time_the_list_calls_eligible(store: Store) -> None:
    source: Final = await create(store, AWS)
    age(store, 100)
    answered: Final = await sync(store, source.source_id)
    async with store.transaction(read=True) as tx:
        (listed,) = health(tx).sources
    assert answered == listed.eligible == listed.due


async def test_sync_names_why_it_refuses(store: Store) -> None:
    source: Final = await create(store, AWS)
    await edit(store, source.source_id, DiscoverySourceEdit(revision=1, state="paused"))
    with pytest.raises(Conflict) as inactive:
        await sync(store, source.source_id)
    await stop(store, True, "operator")
    with pytest.raises(Conflict) as stopped:
        await sync(store, source.source_id)
    assert (inactive.value.code, stopped.value.code) == ("source_inactive", "scanning_stopped")


async def test_empty_edit_preserves_queue_and_removed_credential_can_be_paused(store: Store) -> None:
    source: Final = await create(store, AWS)
    await sync(store, source.source_id)
    queued: Final = await saved(store, source.source_id)
    with pytest.raises(ValueError, match="empty edit"):
        await edit(store, source.source_id, DiscoverySourceEdit(revision=1))
    assert await saved(store, source.source_id) == queued
    paused: Final = await edit(
        replace(store, credential=no_credential), source.source_id, DiscoverySourceEdit(revision=1, state="paused")
    )
    assert paused.state == "paused"
    with pytest.raises(ValueError, match="Unknown credential"):
        await edit(
            replace(store, credential=no_credential), source.source_id, DiscoverySourceEdit(revision=2, state="active")
        )
    with pytest.raises(ValueError, match="Unknown credential"):
        await edit(store, source.source_id, DiscoverySourceEdit(revision=2, state="retired", credential_name="absent"))


async def test_one_foundry_project_cannot_have_two_sources_that_differ_in_case(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm, "credential_list", [credential("qa", {"tenant_id": "t", "client_id": "c", "client_secret": "s"})]
    )
    project: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Billing", credential_name="qa", name="one"
    )
    await create(store, project)
    with pytest.raises(Conflict) as refused:
        await create(store, project.model_copy(update={"name": "two", "project": "billing"}))
    assert refused.value.code == "duplicate_source"
