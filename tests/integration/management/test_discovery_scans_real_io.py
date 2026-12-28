import asyncio
import os
import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Final, Literal, get_args
from uuid import UUID, uuid4

import psycopg
import pytest

import litellm
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from pydantic import TypeAdapter

from litellm.proxy.agent_discovery.contracts import Agent, Failed, Failure
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.health import DiscoverySourceHealth, health, stale
from litellm.proxy.agent_discovery.records import Conflict, Quotas, Unavailable
from litellm.proxy.agent_discovery.scans import Claim, Expired, claim, finish, release, renew
from litellm.proxy.agent_discovery.sources import DiscoverySourceEdit, create, edit, stop, sync
from tests.integration.management._discovery import (
    credential,
    AWS,
    OTHER,
    ROWS,
    WEST,
    Pooler,
    Stall,
    age,
    inventory_rows,
    isolated_schema,
    isolated_store,
    migrate,
    saved,
)
from tests.integration.management._discovery_scans import require_claim, scan

pytestmark: Final = pytest.mark.asyncio


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


@pytest.fixture
def source_schema(store: Store) -> Iterator[tuple[Store, psycopg.Connection]]:
    yield from isolated_schema(store)


async def now(store: Store) -> datetime:
    async with store.transaction(read=True) as tx:
        return tx.now


async def waits(store: Store, source_id: UUID) -> float:
    """How many seconds of provider wait the source has left."""
    record: Final = await saved(store, source_id)
    assert record.retry_after is not None
    return (record.retry_after - await now(store)).total_seconds()


@pytest.mark.parametrize(
    ("claim_index", "isolation"),
    [(True, "read committed"), (False, "read committed"), (False, "repeatable read")],
    ids=["migrated", "schema_push", "schema_push_repeatable_read"],
)
async def test_twenty_replicas_produce_one_source_and_one_claim(
    source_schema: tuple[Store, psycopg.Connection], claim_index: bool, isolation: str
) -> None:
    original, db = source_schema
    url, schema = original.connection()
    escaped: Final = isolation.replace(" ", "\\ ")
    dsn: Final = make_conninfo(url, options=f"-c default_transaction_isolation={escaped}")
    isolated: Final = replace(original, connection=lambda: (dsn, schema))
    migrate(db)
    if not claim_index:
        db.execute("DROP INDEX discovery_claim, discovery_scope, discovery_name")
    await create(isolated, AWS.model_copy(update={"name": "staging", "account": "210987654321"}))
    replicas: Final = tuple(replace(isolated, slots=asyncio.Semaphore(2)) for _ in range(20))
    created: Final = await asyncio.gather(*(create(replica, AWS) for replica in replicas), return_exceptions=True)
    assert sum(isinstance(result, DiscoverySourceHealth) for result in created) == 1, created
    results: Final = await asyncio.gather(*(claim(replica) for replica in replicas), return_exceptions=True)
    assert sum(isinstance(result, Claim) for result in results) == 1
    assert all(result is None or isinstance(result, (Claim, psycopg.errors.LockNotAvailable)) for result in results), (
        results
    )
    held: Final = db.execute(
        'SELECT count(*) FROM "LiteLLM_ResourceDiscoverySource" WHERE scan_id IS NOT NULL'
    ).fetchone()
    assert held == (1,)


@pytest.mark.parametrize("claim_index", [True, False], ids=["migrated", "schema_push"])
@pytest.mark.parametrize("same", ["name", "scope"])
async def test_the_same_name_or_place_added_twice_at_once_makes_one_source(
    source_schema: tuple[Store, psycopg.Connection], claim_index: bool, same: Literal["name", "scope"]
) -> None:
    isolated, db = source_schema
    migrate(db)
    if not claim_index:
        db.execute("DROP INDEX discovery_claim, discovery_scope, discovery_name")
    sources: Final = tuple(
        AWS.model_copy(update={"account": f"{index:012d}"} if same == "name" else {"name": f"source-{index}"})
        for index in range(10)
    )
    replicas: Final = tuple(replace(isolated, slots=asyncio.Semaphore(2)) for _ in sources)
    created: Final = await asyncio.gather(
        *(create(replica, source) for replica, source in zip(replicas, sources)), return_exceptions=True
    )
    assert sum(isinstance(result, DiscoverySourceHealth) for result in created) == 1, created
    assert db.execute('SELECT count(*) FROM "LiteLLM_ResourceDiscoverySource"').fetchone() == (1,)


async def test_partial_migration_makes_discovery_unavailable(
    source_schema: tuple[Store, psycopg.Connection],
) -> None:
    partial, db = source_schema
    for action in (create(partial, AWS), claim(partial)):
        with pytest.raises(psycopg.errors.UndefinedTable):
            await action
    assert db.execute('SELECT count(*) FROM "LiteLLM_Config"').fetchone() == (0,)


@pytest.mark.parametrize("failure", ["timeout", "transient", "internal", "crash", "limit"])
async def test_lost_reply_is_retried_after_a_minute(store: Store, failure: Failure) -> None:
    source: Final = await create(store, AWS)
    assert await finish(store, await require_claim(store), Failed(failure=failure))
    failed: Final = await saved(store, source.source_id)
    assert (failed.result, failed.error, failed.scan_id, failed.expires) == ("failed", failure, None, None)
    assert 50 < await waits(store, source.source_id) <= 60
    assert 50 < (failed.due - await now(store)).total_seconds() <= 60
    assert await claim(store) is None
    age(store, 61)
    if failure == "limit":
        assert (failed.state, await claim(store)) == ("paused", None)
        return
    assert (await require_claim(store)).record.source_id == source.source_id


@pytest.mark.parametrize(
    ("failure", "delays"),
    [
        ("throttled", (60, 120, 240, 300, 300)),
        ("timeout", (60, 120, 240, 300, 300)),
        ("internal", (60, 120, 240, 300, 300)),
        ("transient", (60, 120, 240, 300, 300)),
        ("denied", (None, None)),
        ("invalid", (None, None)),
        ("scope", (None, None)),
    ],
)
async def test_each_failure_sets_when_the_source_is_next_due(
    store: Store, failure: Failure, delays: tuple[int | None, ...]
) -> None:
    source: Final = await create(store, AWS)
    for count, delay in enumerate(delays, start=1):
        await sync(store, source.source_id)
        assert await finish(store, await require_claim(store), Failed(failure=failure, wait=0))
        record = await saved(store, source.source_id)
        assert (record.failures, record.crashes, record.state, record.retry_after) == (count, 0, "active", None)
        if delay is None:
            assert record.attempted is not None
            assert record.due == record.attempted + timedelta(seconds=300)
        else:
            assert timedelta(seconds=delay - 10) < record.due - await now(store) <= timedelta(seconds=delay)
    await sync(store, source.source_id)
    work: Final = await require_claim(store)
    assert await finish(store, work, ())
    succeeded: Final = await saved(store, source.source_id)
    assert (succeeded.result, succeeded.error, succeeded.failures, succeeded.crashes) == ("succeeded", None, 0, 0)
    assert succeeded.attempted == work.record.attempted
    assert succeeded.attempted is not None and succeeded.successful_finish is not None
    assert succeeded.due == succeeded.attempted + timedelta(seconds=300)


async def test_only_crashes_in_a_row_pause_a_source(store: Store) -> None:
    source: Final = await create(store, AWS)
    outcomes: Final[tuple[Failure, ...]] = ("crash", "crash", "denied", "crash", "crash", "crash")
    for failure in outcomes:
        await sync(store, source.source_id)
        assert await finish(store, await require_claim(store), Failed(failure=failure, wait=0))
    record: Final = await saved(store, source.source_id)
    assert (record.crashes, record.failures, record.state) == (3, 6, "paused")


async def test_abandoned_claim_counts_as_a_crash(store: Store) -> None:
    first: Final = await create(store, AWS)
    for crashes in (1, 2, 3):
        work = await require_claim(store)
        assert work.record.source_id == first.source_id
        age(store, 31)
        assert not await renew(store, work)
        # Ending the expired claim is all this call does.
        assert await claim(store) is None
        record = await saved(store, first.source_id)
        assert (record.result, record.error, record.crashes, record.scan_id) == ("failed", "crash", crashes, None)
        assert record.state == ("paused" if crashes == 3 else "active")
        assert 50 < await waits(store, first.source_id) <= 60
        assert not await finish(store, work, ())
        age(store, 600)


async def test_the_next_call_after_an_expired_claim_takes_the_next_source(store: Store) -> None:
    await create(store, AWS)
    second: Final = await create(store, OTHER)
    await require_claim(store)
    age(store, 31)
    assert await claim(store) is None
    assert (await require_claim(store)).record.source_id == second.source_id


Condition = Literal["healthy", "failed", "never_scanned", "running"]


EditKind = Literal["name", "interval", "identity", "pause", "resume", "retire"]


_BEFORE: Final[Mapping[Condition, tuple[str | None, str | None]]] = {
    "healthy": ("succeeded", None),
    "failed": ("failed", "crash"),
    "never_scanned": (None, None),
    "running": ("succeeded", None),
}


def _patch(kind: EditKind, revision: int) -> DiscoverySourceEdit:
    match kind:
        case "name":
            return DiscoverySourceEdit(revision=revision, name="renamed")
        case "interval":
            return DiscoverySourceEdit(revision=revision, interval_seconds=600)
        case "identity":
            return DiscoverySourceEdit(revision=revision, credential_name="qb")
        case "pause":
            return DiscoverySourceEdit(revision=revision, state="paused")
        case "resume":
            return DiscoverySourceEdit(revision=revision, state="active")
        case "retire":
            return DiscoverySourceEdit(revision=revision, state="retired")


@pytest.mark.parametrize("kind", get_args(EditKind))
@pytest.mark.parametrize("condition", get_args(Condition))
async def test_edit_keeps_the_last_result(store: Store, condition: Condition, kind: EditKind) -> None:
    litellm.credential_list.append(credential("qb"))
    source: Final = await create(store, AWS)
    if condition in ("healthy", "running"):
        await scan(store, source, ROWS[:1])
    if condition == "failed":
        assert await finish(store, await require_claim(store), Failed(failure="crash", wait=0))
    running: Final = condition == "running"
    if running:
        await sync(store, source.source_id)
    work: Final = await require_claim(store) if running else None
    await sync(store, source.source_id)
    paused_first: Final = kind == "resume" and not running
    if paused_first:
        await edit(store, source.source_id, _patch("pause", 1))
    mark: Final = await now(store)
    edited: Final = await edit(store, source.source_id, _patch(kind, 2 if paused_first else 1))
    ends: Final = running and kind in ("identity", "pause", "retire")
    ended_as: Final = ("cancelled", None) if ends else _BEFORE[condition]
    expected: Final = (None, None) if kind == "identity" else ended_as
    assert (edited.result, edited.error, edited.scanning) == (*expected, running and not ends)
    if kind == "identity":
        assert edited.stale == "never_scanned"
    record: Final = await saved(store, source.source_id)
    # A sync asked for during a scan that goes on stays queued behind it: an edit leaves its due time alone.
    assert (record.due < mark, record.crashes) == (running and not ends, 0)
    assert record.due <= await now(store)
    assert (record.retry_after is not None) is ends
    stored: Final = {"000": False} if condition in ("healthy", "running") else {}
    assert await inventory_rows(store, source.source_id) == stored
    if work:
        assert await renew(store, work) is not ends
        assert await finish(store, work, ROWS[:1]) is not ends


@pytest.mark.parametrize("ending", ["stop", "pause", "retire", "edit"])
async def test_ended_claim_refuses_a_late_result(
    store: Store, ending: Literal["stop", "pause", "retire", "edit"]
) -> None:
    litellm.credential_list.append(credential("qb"))
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS[:1])
    await sync(store, source.source_id)
    work: Final = await require_claim(store)
    match ending:
        case "stop":
            await stop(store, True, "operator")
        case "pause":
            await edit(store, source.source_id, DiscoverySourceEdit(revision=1, state="paused"))
        case "retire":
            await edit(store, source.source_id, DiscoverySourceEdit(revision=1, state="retired"))
        case "edit":
            await edit(store, source.source_id, DiscoverySourceEdit(revision=1, credential_name="qb"))
    ended: Final = await saved(store, source.source_id)
    outcome: Final = None if ending == "edit" else "cancelled"
    assert (ended.result, ended.error, ended.scan_id, ended.expires) == (outcome, None, None, None)
    assert (ended.failures, ended.crashes) == (0, 0)
    assert 50 < await waits(store, source.source_id) <= 60
    assert not await renew(store, work)
    assert not await finish(store, work, ROWS)
    assert await inventory_rows(store, source.source_id) == {"000": False}
    assert not await finish(store, work, Failed(failure="throttled", wait=3600))
    late: Final = await saved(store, source.source_id)
    assert late == ended.model_copy(update={"retry_after": late.retry_after})
    assert 3500 < await waits(store, source.source_id) <= 3600
    assert not await finish(store, work, Failed(failure="denied", wait=0))
    assert await saved(store, source.source_id) == late


async def test_claim_fencing_survives_stop_resume_and_late_throttling(store: Store) -> None:
    await create(store, AWS)
    await create(store, WEST)
    replicas: Final = tuple(replace(store, slots=asyncio.Semaphore(2)) for _ in range(20))
    winners: Final = tuple(c for c in await asyncio.gather(*(claim(replica) for replica in replicas)) if c)
    assert len(winners) == 1
    work: Final = winners[0]
    assert not await finish(store, replace(work, scan_id=uuid4()), ())
    assert await renew(store, work)
    await sync(store, work.record.source_id)
    await stop(store, True, "operator")
    assert not await renew(store, work)
    await stop(store, False, "operator")
    assert await claim(store) is None
    assert not await finish(store, work, Failed(failure="throttled", wait=90))
    assert not await finish(store, work, ROWS)
    assert await claim(store) is None
    assert 80 < await waits(store, work.record.source_id) <= 90
    async with store.transaction(read=True) as tx:
        assert all(not r.scan_id for r in tx.records)
    assert await inventory_rows(store, work.record.source_id) == {}


async def test_known_wait_blocks_only_its_quota(store: Store) -> None:
    first: Final = await create(store, AWS)
    west: Final = await create(store, WEST)
    independent: Final = await create(store, OTHER)
    work: Final = await require_claim(store)
    assert work.record.source_id == first.source_id
    assert await finish(store, work, Failed(failure="throttled", wait=3600))
    unaffected: Final = await require_claim(store)
    assert unaffected.record.source_id == independent.source_id
    assert await sync(store, west.source_id) - await now(store) > timedelta(seconds=3500)
    assert await finish(store, unaffected, ())
    age(store, 3000)
    due: Final = await require_claim(store)
    assert due.record.source_id == independent.source_id
    assert await finish(store, due, ())
    assert await claim(store) is None
    age(store, 601)
    assert (await require_claim(store)).record.source_id == west.source_id


async def test_retired_source_cannot_run_but_its_longer_wait_still_applies(store: Store) -> None:
    east: Final = await create(store, AWS)
    west: Final = await create(store, WEST)
    async with store.transaction() as tx:
        later: Final = tx.now + timedelta(hours=2)
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET retry_after=CASE WHEN source_id=%s THEN %s ELSE %s END""",
            (east.source_id, later, tx.now + timedelta(hours=1)),
        )
    await edit(store, east.source_id, DiscoverySourceEdit(revision=1, state="retired"))
    async with store.transaction(read=True) as tx:
        quotas: Final = Quotas.of(tx.switch, tx.records)
        assert quotas.eligible(tx.get(east.source_id)) is None
        assert quotas.eligible(tx.get(west.source_id)) == later
        reversed_tx: Final = replace(tx, records=tuple(reversed(tx.records)))
        assert Quotas.of(reversed_tx.switch, reversed_tx.records).eligible(reversed_tx.get(west.source_id)) == later
    assert await claim(store) is None


async def test_provider_wait_does_not_enter_the_scan_order(store: Store) -> None:
    east: Final = await create(store, AWS)
    await edit(store, east.source_id, DiscoverySourceEdit(revision=1, state="paused"))
    west: Final = await create(store, WEST)
    second: Final = await create(store, OTHER)
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET due=now()-CASE WHEN source_id=%s THEN interval '100 seconds' ELSE interval '30 seconds' END,
                retry_after=CASE WHEN source_id=%s THEN now()-interval '1 second' END""",
            (west.source_id, east.source_id),
        )
    work: Final = await require_claim(store)
    assert work.record.source_id == west.source_id
    assert await finish(store, work, ())
    assert (await require_claim(store)).record.source_id == second.source_id


async def test_failing_source_does_not_starve_its_quota(store: Store) -> None:
    failing: Final = await create(store, AWS.model_copy(update={"interval_seconds": 60}))
    healthy: Final = await create(store, WEST.model_copy(update={"interval_seconds": 60}))

    async def turn() -> UUID:
        age(store, 61)
        work: Final = await require_claim(store)
        source_id: Final = work.record.source_id
        assert await finish(store, work, Failed(failure="timeout") if source_id == failing.source_id else ())
        return source_id

    turns: Final = [await turn() for _ in range(8)]
    assert min(turns.count(failing.source_id), turns.count(healthy.source_id)) >= 3, turns


async def test_idle_poll_takes_no_lock(store: Store) -> None:
    await create(store, AWS)
    await create(store, OTHER)
    work: Final = await require_claim(store)
    replica: Final = replace(store, slots=asyncio.Semaphore(2))
    async with store.transaction():
        assert await claim(replica) is None
    assert await finish(store, work, ())
    assert await finish(store, await require_claim(store), ())
    async with store.transaction():
        assert await claim(replica) is None


async def test_sync_while_idle_makes_the_source_due_once(store: Store) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ())
    assert await claim(store) is None
    before: Final = await now(store)
    eligible: Final = await sync(store, source.source_id)
    assert before <= eligible <= await now(store)
    assert await sync(store, source.source_id) == eligible
    assert (await saved(store, source.source_id)).due == eligible
    assert await finish(store, await require_claim(store), ())
    assert await claim(store) is None


@pytest.mark.parametrize(
    "result",
    [ROWS, Failed(failure="denied", wait=0), Failed(failure="crash", wait=0), Failed(failure="timeout", wait=0)],
    ids=["succeeded", "denied", "crash", "timeout"],
)
async def test_sync_during_a_check_gets_exactly_one_more(store: Store, result: tuple[Agent, ...] | Failed) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    eligible: Final = await sync(store, source.source_id)
    assert await sync(store, source.source_id) == eligible
    asked: Final = await saved(store, source.source_id)
    assert asked.attempted is not None and asked.due > asked.attempted
    assert await finish(store, work, result)
    assert (await saved(store, source.source_id)).due == asked.due
    assert await finish(store, await require_claim(store), ())
    assert await claim(store) is None


@pytest.mark.parametrize("change", ["name", "interval"])
async def test_a_rename_or_a_new_interval_adds_no_check(store: Store, change: Literal["name", "interval"]) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    patch: Final = (
        DiscoverySourceEdit(revision=1, name="renamed")
        if change == "name"
        else DiscoverySourceEdit(revision=1, interval_seconds=600)
    )
    await edit(store, source.source_id, patch)
    assert await finish(store, work, ())
    assert await claim(store) is None


async def test_sync_during_a_provider_wait_keeps_the_wait(store: Store) -> None:
    source: Final = await create(store, AWS)
    assert await finish(store, await require_claim(store), Failed(failure="throttled", wait=600))
    eligible: Final = await sync(store, source.source_id)
    assert eligible == (await saved(store, source.source_id)).retry_after
    assert await sync(store, source.source_id) == eligible
    assert (await saved(store, source.source_id)).due <= await now(store)
    assert await claim(store) is None
    age(store, 601)
    assert (await require_claim(store)).record.source_id == source.source_id


async def test_sync_while_stopped_is_refused_and_changes_nothing(store: Store) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ())
    await stop(store, True, "operator")
    before: Final = await saved(store, source.source_id)
    with pytest.raises(Conflict) as refused:
        await sync(store, source.source_id)
    assert refused.value.code == "scanning_stopped"
    assert await saved(store, source.source_id) == before


async def test_stop_ends_a_running_check_so_none_finishes_across_a_resume(store: Store) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ())
    await sync(store, source.source_id)
    work: Final = await require_claim(store)
    succeeded: Final = (await saved(store, source.source_id)).successful_finish
    await stop(store, True, "operator")
    stopped: Final = await saved(store, source.source_id)
    assert stopped.scan_id is stopped.expires is None
    assert (stopped.result, stopped.error) == ("cancelled", None)
    await stop(store, False, "operator")
    assert not await finish(store, work, ROWS)
    assert (await saved(store, source.source_id)).successful_finish == succeeded is not None


@pytest.mark.parametrize(
    ("last", "outcome"),
    [
        (Failed(failure="denied", wait=0), ("failed", "denied")),
        (ROWS, ("succeeded", None)),
        (None, (None, None)),
    ],
    ids=["failed", "succeeded", "never_scanned"],
)
async def test_stop_keeps_the_last_outcome_of_a_source_with_a_sync_queued(
    store: Store, last: tuple[Agent, ...] | Failed | None, outcome: tuple[str | None, str | None]
) -> None:
    source: Final = await create(store, AWS)
    if last is not None:
        assert await finish(store, await require_claim(store), last)
    await sync(store, source.source_id)
    await stop(store, True, "operator")
    record: Final = await saved(store, source.source_id)
    assert (record.result, record.error) == outcome
    assert record.retry_after is None


async def test_sync_flood_preserves_the_first_pending_request(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    times: Final = await asyncio.gather(*(sync(store, source.source_id) for _ in range(10)))
    assert len(set(times)) == 1
    assert await finish(store, work, ())
    followup: Final = await require_claim(store)
    assert followup.record.source_id == source.source_id
    assert await finish(store, followup, ())
    assert await claim(store) is None


async def test_revisions_fence_concurrent_edits_and_invalid_settings(store: Store) -> None:
    source: Final = await create(store, AWS)
    results: Final = await asyncio.gather(
        *(edit(store, source.source_id, DiscoverySourceEdit(revision=1, name=name)) for name in ("first", "second")),
        return_exceptions=True,
    )
    assert [r.code for r in results if isinstance(r, Conflict)] == ["source_changed"]
    async with store.transaction() as tx:
        assert tx.get(source.source_id).revision == 2
        assert tx.get(source.source_id).source.name == ("second" if isinstance(results[0], Conflict) else "first")
        await tx.db.execute('DELETE FROM "LiteLLM_Config" WHERE param_name=%s', (store.key,))
    with pytest.raises(Unavailable):
        await claim(store)
    with pytest.raises(Unavailable):
        await create(store, AWS)


async def test_stop_before_source_setup_survives_restart(store: Store) -> None:
    assert (await stop(store, True, "operator")).stopped
    first: Final = await create(store, AWS)
    restart: Final = replace(store, slots=asyncio.Semaphore(2))
    assert await claim(restart) is None
    await stop(restart, False, "operator")
    assert (await require_claim(restart)).record.source_id == first.source_id


async def test_resume_makes_every_source_due_at_once(store: Store) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ())
    assert await claim(store) is None
    await stop(store, True, "operator")
    await stop(store, False, "operator")
    assert (await require_claim(store)).record.source_id == source.source_id


async def test_ownership_requires_current_transaction_record(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    async with store.transaction(read=True) as tx:
        record: Final = tx.get(source.source_id)
        assert tx.owns(record, work.scan_id)
    await edit(store, source.source_id, DiscoverySourceEdit(revision=1, state="paused"))
    async with store.transaction(read=True) as paused:
        assert not paused.owns(record, work.scan_id)


async def test_expired_scan_cannot_publish_or_shorten_a_newer_wait(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    age(store, 31)
    assert not await renew(store, work)
    assert not await finish(store, work, ROWS)
    assert await inventory_rows(store, source.source_id) == {}
    assert await claim(store) is None
    age(store, 61)
    newer: Final = await require_claim(store)
    assert newer.scan_id != work.scan_id
    assert await finish(store, newer, Failed(failure="throttled", wait=3600))
    assert not await finish(store, work, Failed(failure="throttled", wait=90))
    assert 3500 < await waits(store, source.source_id) <= 3600


async def test_expiry_during_publication_rolls_back_inventory_and_revision(
    source_schema: tuple[Store, psycopg.Connection],
) -> None:
    isolated, db = source_schema
    migrate(db)
    source: Final = await create(isolated, AWS)
    await scan(isolated, source, ROWS[:1])
    await sync(isolated, source.source_id)
    work: Final = await require_claim(isolated)
    async with isolated.transaction() as tx:
        await tx.db.execute(
            """CREATE FUNCTION expire_claim() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                UPDATE "LiteLLM_ResourceDiscoverySource" SET expires=clock_timestamp()
                WHERE source_id=NEW.source_id;
                RETURN NEW;
            END $$;
            CREATE TRIGGER expire_claim AFTER INSERT ON "LiteLLM_ResourceDiscoveryInventory"
            FOR EACH ROW EXECUTE PROCEDURE expire_claim()"""
        )
    with pytest.raises(Expired):
        await finish(isolated, work, ROWS[1:2])
    assert await saved(isolated, source.source_id) == work.record
    assert await inventory_rows(isolated, source.source_id) == {"000": False}


async def test_only_a_changed_inventory_gets_a_new_revision(store: Store) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS[:2])
    await scan(store, source, ROWS[:2])
    assert (await saved(store, source.source_id)).inventory_revision == 1
    await scan(store, source, ROWS[:1])
    assert (await saved(store, source.source_id)).inventory_revision == 2


async def test_other_resource_claim_blocks_claims_until_it_expires(store: Store) -> None:
    first: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource" SET resource_type='mcp_server' WHERE source_id=%s""",
            (first.source_id,),
        )
    second: Final = await create(store, OTHER)
    assert await claim(store) is None
    age(store, 31)
    assert await claim(store) is None
    assert (await require_claim(store)).record.source_id == second.source_id
    async with store.transaction(read=True) as tx:
        row: Final = await (
            await tx.db.execute(
                'SELECT scan_id,error FROM "LiteLLM_ResourceDiscoverySource" WHERE source_id=%s', (first.source_id,)
            )
        ).fetchone()
        assert row == {"scan_id": None, "error": "crash"}
    # The claim's source is no longer among this view's sources.
    assert not await renew(store, work)
    await release(store, work)
    assert not await finish(store, work, Failed(failure="throttled", wait=3600))
    async with store.transaction(read=True) as tx:
        late: Final = await (
            await tx.db.execute(
                """SELECT retry_after > now() + interval '59 minutes' AS waited
                FROM "LiteLLM_ResourceDiscoverySource" WHERE source_id=%s""",
                (first.source_id,),
            )
        ).fetchone()
        assert late == {"waited": True}


async def test_isolation_between_resource_types(store: Store) -> None:
    first: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    async with store.transaction() as tx:
        await tx.db.execute(
            """INSERT INTO "LiteLLM_ResourceDiscoveryInventory"
            (source_id, resource_type,external_id,name,first_seen,last_seen)
            VALUES (%s,'mcp_server','000','server',now(),now())""",
            (first.source_id,),
        )
    assert await finish(store, work, ROWS)
    assert len(await inventory_rows(store, first.source_id)) == len(ROWS)
    await scan(store, first, ())
    async with store.transaction(read=True) as tx:
        row: Final = await (
            await tx.db.execute(
                """SELECT name, missing_since FROM "LiteLLM_ResourceDiscoveryInventory"
                WHERE source_id=%s AND resource_type='mcp_server'""",
                (first.source_id,),
            )
        ).fetchone()
        assert row == {"name": "server", "missing_since": None}


async def test_publishing_a_large_inventory_keeps_giving_the_event_loop_turns(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    agents: Final = tuple(Agent(external_id=f"{i:06}", name="Billing") for i in range(100_000))
    loop: Final = asyncio.get_running_loop()
    gaps: Final[list[float]] = []

    async def beat() -> None:
        while True:
            began = loop.time()
            await asyncio.sleep(0.001)
            gaps.append(loop.time() - began)

    heart: Final = asyncio.create_task(beat())
    try:
        assert await finish(store, work, agents)
    finally:
        heart.cancel()
    assert max(gaps) < 0.2
    assert len(await inventory_rows(store, source.source_id)) == 100_000


async def test_replica_frozen_while_streaming_its_result_cannot_block_stop(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    async with Pooler(store.connection()[0], Stall(1, "copy")) as pooler:
        saving: Final = asyncio.create_task(finish(replace(store, connection=pooler.connection), work, ROWS))
        try:
            await asyncio.wait_for(pooler.stalled.wait(), 5)
            assert (await stop(store, True, "operator")).stopped
            pooler.heal()
            assert not await saving, "a save held back past Stop was applied"
        finally:
            saving.cancel()
            await asyncio.gather(saving, return_exceptions=True)
    assert await inventory_rows(store, source.source_id) == {}
    stopped: Final = await saved(store, source.source_id)
    assert (stopped.result, stopped.scan_id, stopped.successful_finish) == ("cancelled", None, None)


async def test_replica_frozen_while_saving_loses_its_locks_to_the_idle_limit(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)

    async def stop_when_possible() -> None:
        while True:
            try:
                assert (await stop(store, True, "operator")).stopped
                return
            except psycopg.errors.LockNotAvailable:
                continue

    async with Pooler(store.connection()[0], Stall(1, "publish")) as pooler:
        # A limit longer than the server's, so that only the server can free the locks in time.
        saving: Final = asyncio.create_task(finish(replace(store, connection=pooler.connection), work, ROWS, limit=40))
        try:
            await asyncio.wait_for(pooler.stalled.wait(), 5)
            await asyncio.wait_for(stop_when_possible(), 20)
            assert not saving.done()
        finally:
            saving.cancel()
            await asyncio.gather(saving, return_exceptions=True)
    assert await inventory_rows(store, source.source_id) == {}


@pytest.mark.parametrize(("failure", "scans"), [("limit", 1), ("crash", 3)])
async def test_an_edit_begun_before_an_automatic_pause_cannot_resume_the_source(
    store: Store, failure: Failure, scans: int
) -> None:
    source: Final = await create(store, AWS)
    for _ in range(scans):
        before = await saved(store, source.source_id)
        assert before.revision == source.revision, "an end that leaves the source active moved its revision"
        await sync(store, source.source_id)
        assert await finish(store, await require_claim(store), Failed(failure=failure, wait=0))
    with pytest.raises(Conflict) as refused:
        await edit(store, source.source_id, DiscoverySourceEdit(revision=source.revision, state="active"))
    assert refused.value.code == "source_changed"
    paused: Final = await saved(store, source.source_id)
    assert (paused.state, paused.revision) == ("paused", source.revision + 1)


async def test_publication_rollback_preserves_claim_and_history(store: Store) -> None:
    first: Final = await create(store, AWS)
    await scan(store, first, ROWS)
    await sync(store, first.source_id)
    work: Final = await require_claim(store)
    with pytest.raises(psycopg.errors.UniqueViolation):
        await finish(store, work, (ROWS[0], ROWS[0]))
    assert await saved(store, first.source_id) == work.record
    assert await inventory_rows(store, first.source_id) == {agent.external_id: False for agent in ROWS}
    assert await renew(store, work)
    assert await finish(store, work, Failed(failure="invalid", wait=0))


_INTERVAL: Final = 60


_AGENTS: Final = ("a", "b", "c")


@dataclass(frozen=True)
class Source:
    quota: str
    state: str = "active"
    revision: int = 1
    crashes: int = 0
    # Stored agent IDs, and whether each is missing.
    inventory: Mapping[str, bool] = field(default_factory=dict[str, bool])


@dataclass(frozen=True)
class Held:
    source_id: UUID
    scan_id: UUID
    # The claim runs out somewhere between these two times.
    earliest: datetime
    latest: datetime


@dataclass(frozen=True)
class Model:
    sources: Mapping[UUID, Source]
    # Nothing on a quota may be scanned before this time.
    floors: Mapping[str, datetime]
    held: Held | None = None
    stopped: bool = False

    def wait(self, source_id: UUID, start: datetime, seconds: int) -> "Model":
        if not seconds:
            return self
        quota: Final = self.sources[source_id].quota
        until: Final = start + timedelta(seconds=seconds)
        return replace(self, floors={**self.floors, quota: max(until, self.floors.get(quota, until))})

    def source(self, source_id: UUID, changed: Source) -> "Model":
        return replace(self, sources={**self.sources, source_id: changed})

    def cancel(self, start: datetime) -> "Model":
        return replace(self.wait(self.held.source_id, start, 60), held=None) if self.held else self

    def ended(self, start: datetime, result: tuple[Agent, ...] | Failed) -> "Model":
        assert self.held
        source_id: Final = self.held.source_id
        source: Final = self.sources[source_id]
        released: Final = replace(self, held=None)
        if isinstance(result, tuple):
            listed: Final = {agent.external_id: False for agent in result}
            inventory: Final = {**dict.fromkeys(source.inventory, True), **listed}
            return released.source(source_id, replace(source, crashes=0, inventory=inventory))
        crashes: Final = source.crashes + 1 if result.failure == "crash" else 0
        paused: Final = result.failure == "limit" or crashes >= 3
        state: Final = "paused" if paused else source.state
        revision: Final = source.revision + (state != source.state)
        return released.source(
            source_id, replace(source, crashes=crashes, state=state, revision=revision)
        ).wait(source_id, start, result.wait)

    def aged(self, seconds: int) -> "Model":
        passed: Final = timedelta(seconds=seconds)
        held: Final = (
            replace(self.held, earliest=self.held.earliest - passed, latest=self.held.latest - passed)
            if self.held
            else None
        )
        return replace(self, held=held, floors={quota: floor - passed for quota, floor in self.floors.items()})


@dataclass(frozen=True)
class World:
    store: Store
    workers: tuple[Store, Store]
    db: psycopg.Connection

    def now(self) -> datetime:
        row: Final = self.db.execute("SELECT clock_timestamp() AS now").fetchone()
        assert row
        return TypeAdapter(datetime).validate_python(row["now"])

    def check(self, model: Model) -> None:
        now: Final = self.now()
        rows: Final = self.db.execute('SELECT * FROM "LiteLLM_ResourceDiscoverySource"').fetchall()
        claimed: Final = [row for row in rows if row["scan_id"] is not None]
        assert [(row["source_id"], row["scan_id"]) for row in claimed] == (
            [(model.held.source_id, model.held.scan_id)] if model.held else []
        ), "I1 and I2: the claim is the one the model holds"
        for row in rows:
            source = model.sources[row["source_id"]]
            assert (row["state"], row["crashes"], row["revision"]) == (source.state, source.crashes, source.revision)
            stored = self.db.execute(
                """SELECT external_id, missing_since IS NOT NULL AS missing FROM "LiteLLM_ResourceDiscoveryInventory"
                WHERE source_id=%s""",
                (row["source_id"],),
            ).fetchall()
            assert {r["external_id"]: r["missing"] for r in stored} == source.inventory, "I3"
            deadlines = [
                r["retry_after"]
                for r in rows
                if model.sources[r["source_id"]].quota == source.quota and r["retry_after"]
            ]
            if floor := model.floors.get(source.quota):
                assert max(deadlines) >= floor, "I4: a wait is never shortened"
            if source.state == "active":
                assert row["due"] <= now + timedelta(seconds=_INTERVAL), "I9: due again within an interval"
                assert not deadlines or max(deadlines) <= now + timedelta(seconds=120), "I9"


def _result(chance: random.Random) -> tuple[Agent, ...] | Failed:
    if chance.random() < 0.4:
        return tuple(Agent(external_id=i, name="Billing") for i in _AGENTS if chance.random() < 0.5)
    failure: Final[Failure] = chance.choice(("crash", "crash", "throttled", "timeout", "denied", "limit"))
    return Failed(failure=failure, wait=chance.choice((0, 60, 120)))


async def _claim_step(world: World, model: Model, worker: Store) -> tuple[Model, Claim | None]:
    before: Final = world.now()
    work: Final = await claim(worker)
    after: Final = world.now()
    held: Final = model.held
    if held:
        assert work is None, "I1: no second claim, and ending one claims nothing"
        if held.earliest > after:
            return model, None
        expired: Final = world.db.execute(
            'SELECT 1 FROM "LiteLLM_ResourceDiscoverySource" WHERE scan_id=%s', (held.scan_id,)
        ).fetchone()
        assert expired is None or held.latest >= before, "I9: an expired claim is ended"
        return (model if expired else model.ended(before, Failed(failure="crash"))), None
    if work is None:
        return model, None
    source: Final = model.sources[work.record.source_id]
    assert not model.stopped and source.state == "active"
    assert source.quota not in model.floors or model.floors[source.quota] <= after, "I4: no scan inside a wait"
    holding: Final = Held(
        work.record.source_id, work.scan_id, before + timedelta(seconds=30), after + timedelta(seconds=30)
    )
    return replace(model, held=holding), work


async def _step(
    world: World, model: Model, claims: tuple[Claim, ...], chance: random.Random
) -> tuple[Model, Claim | None]:
    worker: Final = chance.choice(world.workers)
    operation: Final = chance.choices(
        ("claim", "renew", "finish", "stop", "resume", "edit", "sync", "age"), (6, 2, 5, 1, 2, 2, 1, 4)
    )[0]
    # The latest claim is the likeliest to still be owned.
    work: Final = None if not claims else claims[-1] if chance.random() < 0.7 else chance.choice(claims)
    before: Final = world.now()
    held: Final = model.held
    owner: Final = bool(work and held and held.scan_id == work.scan_id)
    if operation == "claim":
        return await _claim_step(world, model, worker)
    if operation == "renew" and work:
        renewed: Final = await renew(worker, work)
        after: Final = world.now()
        if not owner or (held and held.latest < before):
            assert not renewed
        elif held and held.earliest > after:
            assert renewed
        if renewed and held:
            lease: Final = timedelta(seconds=30)
            return replace(model, held=replace(held, earliest=before + lease, latest=after + lease)), None
        return model, None
    if operation == "finish" and work:
        result: Final = _result(chance)
        accepted: Final = await finish(worker, work, result)
        if not owner or (held and held.latest < before):
            assert not accepted, "I2: only the owner of an unexpired claim saves"
        elif held and held.earliest > world.now():
            assert accepted
        if accepted:
            return model.ended(before, result), None
        wait: Final = result.wait if isinstance(result, Failed) else 0
        return model.wait(work.record.source_id, before, wait), None
    if operation == "stop" and not model.stopped:
        await stop(worker, True, "operator")
        return replace(model.cancel(before), stopped=True), None
    if operation == "resume" and model.stopped:
        await stop(worker, False, "operator")
        return replace(model, stopped=False), None
    if operation == "edit":
        source_id: Final = chance.choice(tuple(model.sources))
        source: Final = model.sources[source_id]
        state: Final[Literal["active", "paused"]] = chance.choice(("active", "active", "active", "paused"))
        await edit(worker, source_id, DiscoverySourceEdit(revision=source.revision, state=state))
        ends: Final = held is not None and held.source_id == source_id and state != source.state
        cancelled: Final = model.cancel(before) if ends else model
        return cancelled.source(source_id, replace(source, state=state, revision=source.revision + 1, crashes=0)), None
    if operation == "sync":
        target: Final = chance.choice(tuple(model.sources))
        if not model.stopped and model.sources[target].state == "active":
            await sync(worker, target)
        return model, None
    if operation == "age":
        seconds: Final = chance.choice((11, 31, 61, 400))
        age(world.store, seconds)
        return model.aged(seconds), None
    return model, None


@pytest.mark.parametrize("seed", range(12))
async def test_any_order_keeps_the_claim_rules(store: Store, seed: int) -> None:
    chance: Final = random.Random(seed)
    sources: Final = tuple(source.model_copy(update={"interval_seconds": _INTERVAL}) for source in (AWS, WEST, OTHER))
    records: Final = tuple([await create(store, source) for source in sources])
    model = Model({record.source_id: Source(source.quota) for source, record in zip(sources, records)}, {})
    claims: tuple[Claim, ...] = ()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True, row_factory=dict_row) as db:
        world: Final = World(store, (store, replace(store, slots=asyncio.Semaphore(2))), db)
        for _ in range(120):
            model, work = await _step(world, model, claims, chance)
            claims = (*claims, work) if work else claims
            world.check(model)
        # I9: whatever happened, every source that does not wait for a person is scanned again.
        if model.stopped:
            await stop(store, False, "operator")
        if model.held:
            age(store, 400)
            assert await claim(store) is None
        age(store, 400)
        async with store.transaction(read=True) as tx:
            active: Final = {r.source_id for r in tx.records if r.state == "active"}
        scanned: Final = set[UUID]()
        while work := await claim(store):
            scanned.add(work.record.source_id)
            assert await finish(store, work, ())
        assert scanned == active


async def test_source_is_overdue_two_intervals_after_its_last_success(store: Store) -> None:
    source: Final = await create(store, AWS.model_copy(update={"interval_seconds": 60}))
    await scan(store, source, ROWS[:1])
    async with store.transaction(read=True) as tx:
        record: Final = tx.get(source.source_id)
        assert record.successful_finish is not None
        deadline: Final = record.successful_finish + timedelta(seconds=120)
        assert stale(replace(tx, now=deadline - timedelta(microseconds=1)), record) is None
        assert stale(replace(tx, now=deadline), record) == "overdue"


async def test_create_and_edit_answer_from_their_own_transaction(store: Store) -> None:
    opened: Final = list[None]()

    def connection() -> tuple[str, str | None]:
        opened.append(None)
        return store.connection()

    counted: Final = replace(store, connection=connection)
    created: Final = await create(counted, AWS)
    assert len(opened) == 1

    async def shown() -> DiscoverySourceHealth:
        async with store.transaction(read=True) as tx:
            return next(source for source in health(tx).sources if source.source_id == created.source_id)

    assert created == await shown()
    await require_claim(store)
    assert (await shown()).scanning
    opened.clear()
    renamed: Final = await edit(counted, created.source_id, DiscoverySourceEdit(revision=1, name="renamed"))
    # An edit reads the source, looks its credential up outside the write lock, then writes.
    assert len(opened) == 2
    assert (renamed.scanning, renamed.retry_after) == (True, None)
    assert renamed == await shown()
    litellm.credential_list.append(credential("qb"))
    moved: Final = await edit(counted, created.source_id, DiscoverySourceEdit(revision=2, credential_name="qb"))
    # Ending the scan made the quota wait, and the answer already counts it.
    assert (moved.scanning, moved.retry_after is not None, moved.eligible) == (False, True, moved.retry_after)
    assert moved == await shown()


async def test_a_sync_queued_during_a_scan_survives_a_rename(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    await sync(store, source.source_id)
    await edit(store, source.source_id, DiscoverySourceEdit(revision=1, name="renamed"))
    assert await finish(store, work, ROWS[:1])
    assert await claim(store) is not None
