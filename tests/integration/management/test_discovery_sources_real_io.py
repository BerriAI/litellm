import asyncio
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime
from typing import Final, Literal
from uuid import uuid4

import psycopg
import pytest

import litellm

from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.health import DiscoverySourceHealth, health
from litellm.proxy.agent_discovery.records import Conflict, Unavailable
from litellm.proxy.agent_discovery.sources import DiscoverySourceEdit, create, edit, stop, sync
from tests.integration.management._discovery import (
    credential,
    no_credential,
    AWS,
    WEST,
    age,
    isolated_store,
    saved,
)

pytestmark: Final = pytest.mark.asyncio


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def listed_source(store: Store) -> DiscoverySourceHealth:
    async with store.transaction(read=True) as tx:
        (source,) = health(tx).sources
    return source


def start_scan(store: Store) -> None:
    with psycopg.connect(store.connection()[0]) as db:
        db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET scan_id=%s,expires=now()+interval '1 minute',attempted=due""",
            (uuid4(),),
        )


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


async def test_name_cannot_be_reused_by_a_source_elsewhere(store: Store) -> None:
    await create(store, AWS)
    with pytest.raises(Conflict) as refused:
        await create(store, WEST.model_copy(update={"name": AWS.name}))
    assert refused.value.code == "duplicate_source"


async def test_edit_of_an_outdated_revision_changes_nothing(store: Store) -> None:
    source: Final = await create(store, AWS)
    renamed: Final = await edit(store, source.source_id, DiscoverySourceEdit(revision=1, name="renamed"))
    with pytest.raises(Conflict) as refused:
        await edit(store, source.source_id, DiscoverySourceEdit(revision=1, state="paused"))
    assert refused.value.code == "source_changed"
    assert await listed_source(store) == renamed


async def test_stop_cancels_a_running_scan(store: Store) -> None:
    await create(store, AWS)
    start_scan(store)
    assert (await listed_source(store)).scanning
    await stop(store, True, "operator")
    stopped: Final = await listed_source(store)
    assert (stopped.scanning, stopped.result) == (False, "cancelled")


@pytest.mark.parametrize(
    ("patch", "result"),
    (
        (DiscoverySourceEdit(revision=1, state="paused"), "cancelled"),
        (DiscoverySourceEdit(revision=1, credential_name="rotated"), None),
    ),
)
async def test_edit_of_state_or_credential_ends_a_running_scan(
    store: Store, monkeypatch: pytest.MonkeyPatch, patch: DiscoverySourceEdit, result: Literal["cancelled"] | None
) -> None:
    monkeypatch.setattr(litellm, "credential_list", [credential("qa"), credential("rotated")])
    source: Final = await create(store, AWS)
    start_scan(store)
    assert (await listed_source(store)).scanning
    edited: Final = await edit(store, source.source_id, patch)
    assert (edited.scanning, edited.result) == (False, result)


async def test_new_credential_clears_what_the_old_one_found(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "credential_list", [credential("qa"), credential("rotated")])
    source: Final = await create(store, AWS)
    with psycopg.connect(store.connection()[0]) as db:
        db.execute("""UPDATE "LiteLLM_ResourceDiscoverySource" SET result='failed',error='denied'""")
    edited: Final = await edit(store, source.source_id, DiscoverySourceEdit(revision=1, credential_name="rotated"))
    assert (edited.result, edited.error) == (None, None)


async def test_resume_makes_a_waiting_source_due_at_once(store: Store) -> None:
    await create(store, AWS)
    age(store, -3600)  # not due for another hour
    await stop(store, True, "operator")
    resumed: Final = await stop(store, False, "operator")
    assert resumed.resumed_at
    assert (await listed_source(store)).eligible == datetime.fromisoformat(resumed.resumed_at)
