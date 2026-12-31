import asyncio
import base64
import hashlib
import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from typing import Final
from uuid import uuid4

import pytest
from pydantic import ValidationError

from litellm.proxy.agent_discovery.contracts import Agent, Failed
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.health import stale
from litellm.proxy.agent_discovery.inventory import DiscoveryInventory, inventory
from litellm.proxy.agent_discovery.records import Conflict
from litellm.proxy.agent_discovery.registration import (
    Registration,
)
from litellm.proxy.agent_discovery.scans import finish, purge
from litellm.proxy.agent_discovery.sources import DiscoverySourceEdit, create, edit, stop, sync
from tests.integration.management._discovery import AWS, ROWS, WEST, isolated_store
from tests.integration.management._discovery_scans import require_claim, scan


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def page(store: Store, cursor: str | None = None, missing: bool = False) -> DiscoveryInventory:
    async with store.transaction(read=True) as tx:
        return await inventory(tx, None, missing, cursor)


async def test_snapshot_pins_membership_and_metadata_but_not_observation_time(store: Store):
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS)
    first: Final = await page(store)
    assert first.count == 201
    await scan(store, source, ROWS)
    second: Final = await page(store, first.next)
    last: Final = await page(store, second.next)
    assert [len(p.rows) for p in (first, second, last)] == [100, 100, 1]
    assert last.next is None
    assert [r.external_id for r in (*first.rows, *second.rows, *last.rows)] == [a.external_id for a in ROWS]
    await scan(store, source, (Agent(external_id="000", name="new"), *ROWS[1:]))
    await scan(store, source, ROWS)
    with pytest.raises(Conflict):
        await page(store, first.next)


@pytest.mark.parametrize("count,sizes", [(100, [100]), (101, [100, 1])])
async def test_a_page_holds_up_to_a_hundred_agents(store: Store, count: int, sizes: list[int]) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS[:count])
    first: Final = await page(store)
    pages: Final = (first,) if first.next is None else (first, await page(store, first.next))
    assert [len(p.rows) for p in pages] == sizes
    assert pages[-1].next is None


async def test_failed_scan_preserves_inventory_then_empty_and_return_preserve_first_seen(store: Store):
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS)
    before: Final = await page(store)
    await sync(store, source.source_id)
    assert await finish(store, await require_claim(store), Failed(failure="invalid", wait=0))
    failed: Final = await page(store)
    assert (failed.count, failed.sources[0].stale) == (0, "failed")
    assert failed.snapshot == before.snapshot
    assert failed.rows[0].last_seen == before.rows[0].last_seen
    await scan(store, source, ())
    assert (await page(store)).rows == ()
    assert (await page(store, missing=True)).count == 201
    await scan(store, source, ROWS[:1])
    assert (await page(store)).rows[0].first_seen == before.rows[0].first_seen
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoveryInventory" SET missing_since=clock_timestamp()-interval '31 days' WHERE source_id=%s AND missing_since IS NOT NULL""",
            (source.source_id,),
        )
    await purge(store)
    assert (await page(store, missing=True)).count == 0
    assert (await page(store)).count == 1


async def test_cleanup_removes_every_expired_row_and_invalidates_missing_page(store: Store):
    source: Final = await create(store, AWS)
    rows: Final = tuple(Agent(external_id=str(i), name="Billing") for i in range(502))
    await scan(store, source, rows)
    await scan(store, source, ())
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoveryInventory"
               SET missing_since=clock_timestamp()-interval '31 days' WHERE source_id=%s""",
            (source.source_id,),
        )
    await scan(store, source, rows[:1])
    cursor: Final = (await page(store, missing=True)).next
    await purge(store)
    with pytest.raises(Conflict):
        await page(store, cursor, missing=True)
    assert (await page(store, missing=True)).count == 0
    assert (await page(store)).rows[0].external_id == "0"


async def test_page_link_from_before_the_installation_id_was_removed_is_refused(store: Store):
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS)
    shown: Final = await page(store)

    def fingerprint(*parts: object) -> str:
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    versions: Final = [(str(source.source_id), 1)]
    assert shown.snapshot == fingerprint("None", "agent", False, versions)
    assert shown.next is not None
    link: Final = json.loads(base64.urlsafe_b64decode(shown.next))
    stale_link: Final = {**link, "snapshot": fingerprint(str(uuid4()), "None", "agent", False, versions)}
    with pytest.raises(Conflict) as refused:
        await page(store, base64.urlsafe_b64encode(json.dumps(stale_link).encode()).decode())
    assert refused.value.code == "inventory_changed"


async def test_page_link_with_a_nul_character_is_invalid_input(store: Store):
    await scan(store, await create(store, AWS), ROWS)
    link: Final = (await page(store)).next
    assert link is not None
    edited: Final = {**json.loads(base64.urlsafe_b64decode(link)), "external_id": "a\x00"}
    with pytest.raises(ValidationError):
        await page(store, base64.urlsafe_b64encode(json.dumps(edited).encode()).decode())


async def test_long_successful_scan_becomes_overdue_only_after_publication(store: Store) -> None:
    source: Final = await create(store, AWS.model_copy(update={"interval_seconds": 60}))
    work: Final = await require_claim(store)
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET attempted=clock_timestamp()-interval '3 minutes' WHERE source_id=%s""",
            (source.source_id,),
        )
    assert await finish(store, work, ROWS)
    published: Final = await page(store)
    assert (published.count, published.covered) == (len(ROWS), 1)
    async with store.transaction(read=True) as tx:
        record: Final = tx.get(source.source_id)
        assert record.successful_finish is not None
        deadline: Final = record.successful_finish + timedelta(seconds=2 * record.source.interval_seconds)
        assert stale(replace(tx, now=deadline - timedelta(microseconds=1)), record) is None
        assert stale(replace(tx, now=deadline), record) == "overdue"


async def test_resume_needs_a_new_success_to_restore_coverage(store: Store) -> None:
    await create(store, AWS)
    assert await finish(store, await require_claim(store), ROWS)
    assert (await page(store)).covered == 1
    await stop(store, True, "operator")
    await stop(store, False, "operator")
    restart: Final = replace(store, slots=asyncio.Semaphore(2))
    resumed: Final = await page(restart)
    assert (resumed.sources[0].result, resumed.sources[0].stale) == ("succeeded", "awaiting_resume")
    assert (resumed.covered, resumed.count) == (0, 0)
    assert resumed.rows[0].registration == Registration(status="unknown", agents=(), reason="stale_source")
    assert await finish(restart, await require_claim(restart), ROWS)
    assert (await page(store)).covered == 1


async def test_pages_cross_from_one_source_into_the_next_with_the_same_external_ids(store: Store) -> None:
    east: Final = await create(store, AWS)
    west: Final = await create(store, WEST)
    await scan(store, east, ROWS)
    await scan(store, west, ROWS)
    pages: Final = list[DiscoveryInventory]()
    cursor: str | None = None
    while not pages or cursor:
        pages.append(await page(store, cursor))
        cursor = pages[-1].next
    assert [len(p.rows) for p in pages] == [100, 100, 100, 100, 2]
    expected: Final = [
        (source_id, agent.external_id) for source_id in sorted((east.source_id, west.source_id)) for agent in ROWS
    ]
    assert [(row.source_id, row.external_id) for p in pages for row in p.rows] == expected


@pytest.mark.parametrize("change", ["create", "retire"])
async def test_a_source_that_appears_or_retires_between_pages_restarts_them(store: Store, change: str) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS)
    cursor: Final = (await page(store)).next
    if change == "create":
        await create(store, WEST)
    else:
        await edit(store, source.source_id, DiscoverySourceEdit(revision=1, state="retired"))
    with pytest.raises(Conflict) as refused:
        await page(store, cursor)
    assert refused.value.code == "inventory_changed"


async def test_a_page_link_holds_only_under_its_own_filter(store: Store) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS)
    cursor: Final = (await page(store)).next
    async with store.transaction(read=True) as tx:
        assert (await inventory(tx, None, False, cursor)).rows[0].external_id == "100"
        for source_id, missing in ((source.source_id, False), (None, True)):
            with pytest.raises(Conflict) as refused:
                await inventory(tx, source_id, missing, cursor)
            assert refused.value.code == "inventory_changed"
