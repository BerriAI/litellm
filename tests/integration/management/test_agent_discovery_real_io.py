import asyncio
import base64
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm.proxy.agent_discovery.contracts import Agent, DiscoverySource
from litellm.proxy.agent_discovery.database import Conflict, Record, Store, Unavailable
from litellm.proxy.agent_discovery.inventory import inventory
from litellm.proxy.agent_discovery.registration import registration, registrations
from litellm.proxy.agent_discovery.scans import Claim, Failure, claim, finish, purge, renew
from litellm.proxy.agent_discovery.sources import DiscoverySourceEdit, create, edit, resolve, stop, sync

pytestmark: Final = pytest.mark.asyncio
AWS: Final = DiscoverySource(
    provider="aws_agentcore", name="prod", identity_ref="qa", account="123456789012", region="us-east-1"
)
ROWS: Final = tuple(Agent(external_id=f"{i:03}", name="Billing") for i in range(51))


def isolated_store() -> Iterator[Store]:
    url: Final = os.environ["DATABASE_URL"]
    instance: Final = Store(lambda: (url, None), uuid4(), asyncio.Semaphore(2), {"qa": "aws_agentcore"})
    try:
        yield instance
    finally:
        with psycopg.connect(url) as db:
            db.execute(
                """DELETE FROM "LiteLLM_ResourceDiscoveryInventory" AS inventory
                USING "LiteLLM_ResourceDiscoverySource" AS source
                WHERE inventory.source_id=source.source_id AND source.installation_id=%s""",
                (instance.installation,),
            )
            db.execute(
                'DELETE FROM "LiteLLM_ResourceDiscoverySource" WHERE installation_id=%s', (instance.installation,)
            )
            db.execute(
                'DELETE FROM "LiteLLM_Config" WHERE param_name IN (%s,%s)',
                (instance.key, instance.key + ":initialized"),
            )


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


MIGRATIONS: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/migrations"
SOURCE_SQL: Final = MIGRATIONS / "20261215090000_resource_discovery/migration.sql"
INVENTORY_SQL: Final = MIGRATIONS / "20261215090100_resource_discovery_inventory/migration.sql"


@pytest.fixture
def source_schema(store: Store) -> Iterator[tuple[Store, psycopg.Connection]]:
    from psycopg import sql

    schema: Final = "partial_" + uuid4().hex
    url: Final = store.connection()[0]
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            db.execute(
                sql.SQL('CREATE TABLE {}."LiteLLM_Config" (LIKE "LiteLLM_Config" INCLUDING ALL)').format(
                    sql.Identifier(schema)
                )
            )
            db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            with db.transaction():
                db.execute(SOURCE_SQL.read_bytes())
            yield replace(store, connection=lambda: (url, schema)), db
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.parametrize(
    ("claim_index", "isolation"),
    [(True, "read committed"), (False, "read committed"), (False, "repeatable read")],
    ids=["migrated", "schema_push", "schema_push_repeatable_read"],
)
async def test_twenty_replicas_produce_one_source_and_one_claim(
    source_schema: tuple[Store, psycopg.Connection], claim_index: bool, isolation: str
) -> None:
    from psycopg.conninfo import make_conninfo

    original, db = source_schema
    url, schema = original.connection()
    escaped: Final = isolation.replace(" ", "\\ ")
    dsn: Final = make_conninfo(url, options=f"-c default_transaction_isolation={escaped}")
    isolated: Final = replace(original, connection=lambda: (dsn, schema))
    with db.transaction():
        db.execute(INVENTORY_SQL.read_bytes())
    if not claim_index:
        db.execute("DROP INDEX discovery_claim, discovery_scope, discovery_name")
    await create(isolated, AWS.model_copy(update={"name": "staging", "account": "210987654321"}))
    replicas: Final = tuple(replace(isolated, slots=asyncio.Semaphore(2)) for _ in range(20))
    created: Final = await asyncio.gather(*(create(replica, AWS) for replica in replicas), return_exceptions=True)
    assert sum(isinstance(result, Record) for result in created) == 1, created
    results: Final = await asyncio.gather(*(claim(replica) for replica in replicas), return_exceptions=True)
    assert sum(isinstance(result, Claim) for result in results) == 1
    assert all(result is None or isinstance(result, (Claim, psycopg.errors.LockNotAvailable)) for result in results), (
        results
    )
    held: Final = db.execute(
        'SELECT count(*) FROM "LiteLLM_ResourceDiscoverySource" WHERE scan_id IS NOT NULL'
    ).fetchone()
    assert held == (1,)


async def test_transaction_uses_utc_for_lease_arithmetic(store: Store):
    from datetime import datetime, timedelta

    from psycopg.conninfo import make_conninfo

    dsn: Final = make_conninfo(store.connection()[0], options="-c timezone=America/New_York")
    eastern: Final = replace(store, connection=lambda: (dsn, None))
    async with eastern.transaction(setup=True) as tx:
        row: Final = await (await tx.db.execute("SELECT '2026-11-01 01:59:50-04'::timestamptz AS start")).fetchone()
        assert row
        start: Final = row["start"]
        assert isinstance(start, datetime)
        assert (start + timedelta(seconds=30)).timestamp() - start.timestamp() == 30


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


async def test_stalled_first_statement_is_abandoned(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.agent_discovery import database

    limit: Final = database.timeout
    monkeypatch.setattr(database, "timeout", lambda seconds: limit(seconds / 100))

    async def pooler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        size: Final = int.from_bytes(await reader.readexactly(4), "big")
        startup: Final = await reader.readexactly(size - 4)
        if not startup.startswith((80877102).to_bytes(4, "big")):  # PostgreSQL's cancel request code
            writer.write(b"R\0\0\0\x08\0\0\0\0Z\0\0\0\x05I")  # login accepted, ready for a query
            await reader.read()
        writer.close()

    async def begin(stalled: Store) -> None:
        async with stalled.transaction(read=True):
            pass

    async with await asyncio.start_server(pooler, "127.0.0.1", 0) as server:
        port: Final[int] = server.sockets[0].getsockname()[1]
        dsn: Final = f"postgresql://discovery@127.0.0.1:{port}/discovery?sslmode=disable&gssencmode=disable"
        task: Final = asyncio.create_task(begin(replace(store, connection=lambda: (dsn, None))))
        try:
            await asyncio.wait({task}, timeout=20)
            assert task.done()
            assert isinstance(task.exception(), asyncio.TimeoutError)
        finally:
            task.cancel()


class InventoryPage(TypedDict):
    stopped: ReadOnly[bool]
    covered: ReadOnly[int]
    count: ReadOnly[int]
    snapshot: ReadOnly[str]
    next: ReadOnly[str | None]
    rows: ReadOnly[Sequence[Mapping[str, object]]]
    sources: ReadOnly[Sequence[Mapping[str, object]]]


async def page(store: Store, cursor: str | None = None, missing: bool = False) -> InventoryPage:
    async with store.transaction(read=True) as tx:
        result: Final = await inventory(tx, None, missing, cursor)
        return TypeAdapter(InventoryPage).validate_python(result, strict=True)


async def require_claim(store: Store) -> Claim:
    work: Final = await claim(store)
    assert work is not None
    return work


async def scan(store: Store, source: Record, agents: tuple[Agent, ...]) -> None:
    await sync(store, source.source_id)
    assert await finish(store, await require_claim(store), agents=agents)


async def test_partial_migration_makes_discovery_unavailable(source_schema: tuple[Store, psycopg.Connection]):
    partial, db = source_schema
    for action in (create(partial, AWS), claim(partial)):
        with pytest.raises(psycopg.errors.UndefinedTable):
            await action
    assert db.execute('SELECT count(*) FROM "LiteLLM_Config"').fetchone() == (0,)


async def test_expiry_during_publication_rolls_back_inventory_and_revision(
    source_schema: tuple[Store, psycopg.Connection],
) -> None:
    from litellm.proxy.agent_discovery.scans import Expired

    isolated, db = source_schema
    with db.transaction():
        db.execute((MIGRATIONS / "20261215090100_resource_discovery_inventory/migration.sql").read_bytes())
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
        await finish(isolated, work, agents=ROWS[1:2])
    async with isolated.transaction(read=True) as tx:
        assert tx.get(source.source_id) == work.record
        rows: Final = await tx.db.execute('SELECT external_id, missing_since FROM "LiteLLM_ResourceDiscoveryInventory"')
        assert await rows.fetchall() == [{"external_id": "000", "missing_since": None}]


async def test_provider_wait_beyond_calendar_range_settles_at_last_timestamp(store: Store):
    first: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    assert await finish(store, work, failure="throttled", wait=999_999_999_999, receipt=True)
    async with store.transaction(read=True) as tx:
        record: Final = tx.get(first.source_id)
        assert record.pending is None
        assert record.retry_after is not None
        assert record.retry_after.isoformat() == "9999-12-31T23:59:59.999999+00:00"
    assert await claim(store) is None


async def test_claim_fencing_survives_stop_resume_and_late_throttling(store: Store):
    first: Final = await create(store, AWS)
    await create(store, AWS.model_copy(update={"name": "other", "region": "us-west-2"}))
    replicas: Final = [replace(store, slots=asyncio.Semaphore(2)) for _ in range(20)]
    winners: Final = [c for c in await asyncio.gather(*(claim(replica) for replica in replicas)) if c]
    assert len(winners) == 1
    work: Final = winners[0]
    assert not await finish(store, replace(work, record=first), agents=())
    assert await renew(store, work)
    await sync(store, first.source_id)
    await stop(store, True, "operator")
    assert not await renew(store, work)
    await stop(store, False, "operator")
    assert await claim(store) is None
    assert not await finish(store, work, failure="throttled", wait=90, receipt=True)
    assert not await finish(store, work, agents=ROWS)
    assert await claim(store) is None
    async with store.transaction(read=True) as tx:
        deadline: Final = tx.get(first.source_id).retry_after
        assert deadline is not None and deadline > tx.now
        assert all(not r.sync_requested and not r.pending for r in tx.records)
    assert (await page(store))["rows"] == []


@pytest.mark.parametrize("ended", ["expired", "stopped"])
async def test_repeating_a_claim_returns_it_or_releases_it_once_it_ended(store: Store, ended: str) -> None:
    source: Final = await create(store, AWS)
    scan_id: Final = uuid4()
    work: Final = await claim(store, scan_id)
    assert work is not None and work.scan_id == scan_id
    assert await claim(store, scan_id) == work
    if ended == "stopped":
        await stop(store, True, "operator")
    else:
        async with store.transaction() as tx:
            await tx.db.execute(
                """UPDATE "LiteLLM_ResourceDiscoverySource" SET expires=now()-interval '1 second' WHERE source_id=%s""",
                (source.source_id,),
            )
    assert await claim(store, scan_id) is None
    async with store.transaction(read=True) as tx:
        released: Final = tx.get(source.source_id)
    assert (released.pending, released.scan_id, released.result) == (None, None, "cancelled")
    if ended == "stopped":
        await stop(store, False, "operator")
    assert (await require_claim(store)).record.source_id == source.source_id


async def test_lost_wait_blocks_alias_but_another_quota_proceeds(store: Store):
    first: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    with pytest.raises(Conflict):
        await resolve(store, first.source_id, work.scan_id, "operator")
    await edit(store, first.source_id, DiscoverySourceEdit(revision=1, state="retired"))
    replacement: Final = await create(store, AWS)
    assert not await finish(store, work, failure="crash")
    independent: Final = await create(store, AWS.model_copy(update={"name": "second", "account": "222222222222"}))
    assert (await require_claim(store)).record.source_id == independent.source_id
    with pytest.raises(Conflict):
        await sync(store, replacement.source_id)
    with pytest.raises(Conflict):
        await resolve(store, first.source_id, uuid4(), "operator")
    await resolve(store, first.source_id, work.scan_id, "operator")
    assert not await finish(store, work, failure="throttled", wait=60, receipt=True)
    assert await sync(store, replacement.source_id)
    async with store.transaction(read=True) as tx:
        assert tx.get(first.source_id).resolved_by == "operator"


async def test_missing_switch_after_empty_stop_blocks_first_source(store: Store):
    assert (await stop(store, True, "operator")).stopped
    with psycopg.connect(store.connection()[0]) as db:
        db.execute('DELETE FROM "LiteLLM_Config" WHERE param_name=%s', (store.key,))
    restarted: Final = replace(store, slots=asyncio.Semaphore(2))
    with pytest.raises(Unavailable):
        await create(restarted, AWS)
    with pytest.raises(Unavailable):
        async with restarted.transaction(read=True):
            pytest.fail("lost Stop was reported as running")


async def test_unknown_identity_cannot_initialize_an_installation(store: Store):
    with pytest.raises(ValueError, match="Unknown identity"):
        await create(replace(store, identities={}), AWS)
    with psycopg.connect(store.connection()[0]) as db:
        assert (
            db.execute(
                'SELECT param_name FROM "LiteLLM_Config" WHERE param_name IN (%s,%s)',
                (store.key, store.key + ":initialized"),
            ).fetchall()
            == []
        )


async def test_sync_keeps_first_request_and_stop_clears_claim_but_keeps_wait(store: Store) -> None:
    source: Final = await create(store, AWS)
    idle: Final = await create(store, AWS.model_copy(update={"name": "idle", "region": "us-west-2"}))
    pending: Final = uuid4()
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET scan_id=%s, pending=%s, error='timeout', expires=now()+interval '1 hour' WHERE source_id=%s""",
            (pending, pending, source.source_id),
        )
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET result='succeeded' WHERE source_id=%s""",
            (idle.source_id,),
        )
    first: Final = await sync(store, source.source_id)
    await sync(store, source.source_id)
    async with store.transaction(read=True) as tx:
        assert tx.get(source.source_id).sync_requested == first
    await stop(store, True, "operator")
    async with store.transaction(read=True) as tx:
        stopped: Final = tx.get(source.source_id)
        assert stopped.scan_id is stopped.expires is stopped.sync_requested is None
        assert stopped.pending == pending
        assert stopped.result == "cancelled"
        assert stopped.error is None
        assert tx.get(idle.source_id).result == "succeeded"


async def test_retired_source_cannot_run_but_its_longer_wait_still_applies(store: Store) -> None:
    from datetime import timedelta

    from litellm.proxy.agent_discovery.sources import Quotas

    east: Final = await create(store, AWS)
    west: Final = await create(store, AWS.model_copy(update={"name": "west", "region": "us-west-2"}))
    async with store.transaction() as tx:
        later: Final = tx.now + timedelta(hours=2)
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET retry_after=CASE WHEN source_id=%s THEN %s ELSE %s END WHERE installation_id=%s""",
            (east.source_id, later, tx.now + timedelta(hours=1), store.installation),
        )
    await edit(store, east.source_id, DiscoverySourceEdit(revision=1, state="retired"))
    async with store.transaction(read=True) as tx:
        quotas: Final = Quotas.from_transaction(tx)
        assert quotas.eligible(tx.get(east.source_id)) is None
        assert quotas.eligible(tx.get(west.source_id)) == later
        reversed_tx: Final = replace(tx, records=tuple(reversed(tx.records)))
        assert Quotas.from_transaction(reversed_tx).eligible(reversed_tx.get(west.source_id)) == later


async def test_empty_edit_preserves_queue_and_removed_identity_can_be_paused(store: Store):
    source: Final = await create(store, AWS)
    await sync(store, source.source_id)
    with pytest.raises(ValueError, match="empty edit"):
        await edit(store, source.source_id, DiscoverySourceEdit(revision=1))
    async with store.transaction(read=True) as tx:
        assert tx.get(source.source_id).sync_requested is not None
    paused: Final = await edit(
        replace(store, identities={}), source.source_id, DiscoverySourceEdit(revision=1, state="paused")
    )
    assert paused.state == "paused"
    with pytest.raises(ValueError, match="Unknown identity"):
        await edit(replace(store, identities={}), source.source_id, DiscoverySourceEdit(revision=2, state="active"))
    with pytest.raises(ValueError, match="Unknown identity"):
        await edit(store, source.source_id, DiscoverySourceEdit(revision=2, state="retired", identity_ref="absent"))


async def test_one_foundry_project_cannot_have_two_sources_that_differ_in_case(store: Store) -> None:
    azure: Final = replace(store, identities={"qa": "azure_foundry"})
    project: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Billing", identity_ref="qa", name="one"
    )
    await create(azure, project)
    with pytest.raises(Conflict, match="Duplicate name or scope"):
        await create(azure, project.model_copy(update={"name": "two", "project": "billing"}))


async def test_revisions_fence_concurrent_edits_and_invalid_settings(store: Store):
    source: Final = await create(store, AWS)
    results: Final = await asyncio.gather(
        *(edit(store, source.source_id, DiscoverySourceEdit(revision=1, name=name)) for name in ("first", "second")),
        return_exceptions=True,
    )
    assert sum(isinstance(r, Conflict) for r in results) == 1
    async with store.transaction() as tx:
        assert tx.get(source.source_id).revision == 2
        assert tx.get(source.source_id).source.name == ("second" if isinstance(results[0], Conflict) else "first")
        await tx.db.execute('DELETE FROM "LiteLLM_Config" WHERE param_name=%s', (store.key,))
    with pytest.raises(Unavailable):
        await claim(store)
    with pytest.raises(Unavailable):
        await create(store, AWS)


async def test_complete_publication_and_retention_before_inventory_reads(store: Store):
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS[:2])
    await scan(store, source, ROWS[:1])
    async with store.transaction() as tx:
        rows: Final = await tx.db.execute(
            """SELECT external_id, missing_since IS NOT NULL AS missing
            FROM "LiteLLM_ResourceDiscoveryInventory" WHERE source_id=%s ORDER BY external_id""",
            (source.source_id,),
        )
        assert await rows.fetchall() == [
            {"external_id": "000", "missing": False},
            {"external_id": "001", "missing": True},
        ]
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoveryInventory" SET missing_since=now()-interval '31 days'
            WHERE source_id=%s AND missing_since IS NOT NULL""",
            (source.source_id,),
        )
    await purge(store)
    async with store.transaction(read=True) as tx:
        left: Final = await tx.db.execute(
            'SELECT external_id FROM "LiteLLM_ResourceDiscoveryInventory" WHERE source_id=%s', (source.source_id,)
        )
        assert await left.fetchall() == [{"external_id": "000"}]


async def test_snapshot_pins_membership_and_metadata_but_not_observation_time(store: Store):
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS)
    first: Final = await page(store)
    assert first["count"] == 51
    await scan(store, source, ROWS)
    second: Final = await page(store, first["next"])
    last: Final = await page(store, second["next"])
    assert [len(p["rows"]) for p in (first, second, last)] == [25, 25, 1]
    assert last["next"] is None
    assert [r["external_id"] for r in (*first["rows"], *second["rows"], *last["rows"])] == [a.external_id for a in ROWS]
    await scan(store, source, (Agent(external_id="000", name="new"), *ROWS[1:]))
    await scan(store, source, ROWS)
    with pytest.raises(Conflict):
        await page(store, first["next"])


async def test_failed_scan_preserves_inventory_then_empty_and_return_preserve_first_seen(store: Store):
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS)
    before: Final = await page(store)
    await sync(store, source.source_id)
    assert await finish(store, await require_claim(store), failure="invalid", receipt=True)
    failed: Final = await page(store)
    assert failed["count"] == 0
    assert failed["snapshot"] == before["snapshot"]
    assert failed["rows"][0]["last_seen"] == before["rows"][0]["last_seen"]
    await scan(store, source, ())
    assert (await page(store))["rows"] == []
    assert (await page(store, missing=True))["count"] == 51
    await scan(store, source, ROWS[:1])
    assert (await page(store))["rows"][0]["first_seen"] == before["rows"][0]["first_seen"]
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoveryInventory" SET missing_since=clock_timestamp()-interval '31 days' WHERE source_id=%s AND missing_since IS NOT NULL""",
            (source.source_id,),
        )
    await purge(store)
    assert (await page(store, missing=True))["count"] == 0
    assert (await page(store))["count"] == 1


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
    cursor: Final = (await page(store, missing=True))["next"]
    await purge(store)
    with pytest.raises(Conflict):
        await page(store, cursor, missing=True)
    assert (await page(store, missing=True))["count"] == 0
    assert (await page(store))["rows"][0]["external_id"] == "0"


async def test_page_link_with_a_nul_character_is_invalid_input(store: Store):
    await scan(store, await create(store, AWS), ROWS)
    link: Final = (await page(store))["next"]
    assert link is not None
    edited: Final = {**json.loads(base64.urlsafe_b64decode(link)), "external_id": "a\x00"}
    with pytest.raises(ValidationError):
        await page(store, base64.urlsafe_b64encode(json.dumps(edited).encode()).decode())


@pytest.mark.parametrize("interruption", ["failed_commit", "waiting_stop", "none"])
async def test_dispatch_requires_a_committed_renewal_and_current_ownership(
    source_schema: tuple[Store, psycopg.Connection], interruption: str
) -> None:
    isolated, db = source_schema
    db.execute((MIGRATIONS / "20261215090100_resource_discovery_inventory/migration.sql").read_bytes())
    source: Final = await create(isolated, AWS)
    work: Final = await require_claim(isolated)
    db.execute("""
        CREATE TABLE barrier (id int PRIMARY KEY);
        INSERT INTO barrier VALUES (1);
        CREATE FUNCTION on_commit() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            PERFORM id FROM barrier FOR UPDATE;
            IF NOT FOUND THEN RAISE EXCEPTION 'lease commit failed'; END IF;
            RETURN NEW;
        END $$;
        CREATE CONSTRAINT TRIGGER on_commit AFTER UPDATE ON "LiteLLM_ResourceDiscoverySource"
        DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.scan_id IS NOT NULL)
        EXECUTE PROCEDURE on_commit()
    """)
    sent: Final = asyncio.Event()
    if interruption == "failed_commit":
        db.execute("DELETE FROM barrier")
        with pytest.raises(psycopg.errors.RaiseException, match="lease commit failed"):
            await renew(isolated, work, sent.set)
        assert not sent.is_set()
        return
    if interruption == "none":
        assert await renew(isolated, work, sent.set)
        assert sent.is_set()
        return
    async with await psycopg.AsyncConnection.connect(os.environ["DATABASE_URL"]) as blocker:
        from psycopg import sql

        _, schema = isolated.connection()
        assert schema
        await blocker.execute(sql.SQL("SELECT * FROM {} FOR UPDATE").format(sql.Identifier(schema, "barrier")))
        pending: Final = asyncio.create_task(renew(isolated, work, sent.set))
        async with asyncio.timeout(3):
            while not (
                row := await (
                    await blocker.execute(
                        "SELECT pid FROM pg_locks WHERE NOT granted AND pg_backend_pid()=ANY(pg_blocking_pids(pid))"
                    )
                ).fetchone()
            ):
                await asyncio.sleep(0.01)
            stopped: Final = asyncio.create_task(stop(isolated, True, "operator"))
            while not await (
                await blocker.execute(
                    "SELECT 1 FROM pg_locks WHERE NOT granted AND %s=ANY(pg_blocking_pids(pid))", (row[0],)
                )
            ).fetchone():
                await asyncio.sleep(0.01)
    assert (await stopped).stopped
    assert not await pending
    assert not sent.is_set()
    async with isolated.transaction(read=True) as tx:
        assert tx.get(source.source_id).pending == work.scan_id


@pytest.mark.parametrize(
    ("failure", "delays"),
    [
        ("transient", (30, 60, 120, 120)),
        ("timeout", (30, 60, 120, 120)),
        ("internal", (30, 60, 120, 120)),
        ("crash", (30, 60)),
        ("denied", (None, None)),
        ("invalid", (None, None)),
        ("scope", (None, None)),
    ],
)
async def test_retry_backs_off_for_temporary_failures_and_waits_an_interval_for_the_rest(
    store: Store, monkeypatch: pytest.MonkeyPatch, failure: Failure, delays: tuple[int | None, ...]
) -> None:
    from datetime import timedelta

    monkeypatch.setattr("random.uniform", lambda _, longest: longest)
    source: Final = await create(store, AWS)
    for delay in delays:
        await sync(store, source.source_id)
        work = await require_claim(store)
        assert await finish(store, work, failure=failure, receipt=True)
        async with store.transaction(read=True) as tx:
            due = tx.get(source.source_id).due
        if delay is None:
            assert due == work.record.due
        else:
            assert timedelta(seconds=delay - 10) < due - tx.now <= timedelta(seconds=delay)


async def test_sync_flood_preserves_the_first_pending_request(store: Store):
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    times: Final = await asyncio.gather(*(sync(store, source.source_id) for _ in range(10)))
    assert len(set(times)) == 1
    assert await finish(store, work, agents=())
    followup: Final = await require_claim(store)
    assert followup.record.source_id == source.source_id
    assert await finish(store, followup, agents=())
    assert await claim(store) is None


async def test_expired_scan_cannot_publish_or_release_a_newer_wait(store: Store):
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource" SET expires=clock_timestamp()-interval '1 second' WHERE source_id=%s""",
            (source.source_id,),
        )
    assert not await renew(store, work)
    assert not await finish(store, work, agents=ROWS)
    assert (await page(store))["rows"] == []
    await sync(store, source.source_id)
    other: Final = await require_claim(store)
    assert other.scan_id != work.scan_id
    assert not await finish(store, work, failure="throttled", wait=90, receipt=True)
    assert await finish(store, other, failure="timeout", receipt=False)
    blocked: Final = (await page(store))["sources"][0]
    assert blocked["unknown_wait"] and blocked["pending"] == other.scan_id
    with pytest.raises(Conflict):
        await sync(store, source.source_id)
    await resolve(store, source.source_id, other.scan_id, "operator")
    assert await sync(store, source.source_id)


async def test_long_successful_scan_becomes_overdue_only_after_publication(store: Store) -> None:
    from datetime import timedelta

    from litellm.proxy.agent_discovery.inventory import stale

    source: Final = await create(store, AWS.model_copy(update={"interval_seconds": 60}))
    work: Final = await require_claim(store)
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET attempted=clock_timestamp()-interval '3 minutes' WHERE source_id=%s""",
            (source.source_id,),
        )
    assert await finish(store, work, agents=ROWS)
    published: Final = await page(store)
    assert (published["count"], published["covered"]) == (len(ROWS), 1)
    async with store.transaction(read=True) as tx:
        record: Final = tx.get(source.source_id)
        assert record.successful_finish is not None
        deadline: Final = record.successful_finish + timedelta(seconds=60)
        assert stale(replace(tx, now=deadline - timedelta(microseconds=1)), record) is None
        assert stale(replace(tx, now=deadline), record) == "Overdue"


async def test_source_is_overdue_one_interval_after_its_next_scan_was_due(store: Store) -> None:
    from datetime import timedelta

    from litellm.proxy.agent_discovery.inventory import stale

    source: Final = await create(store, AWS.model_copy(update={"interval_seconds": 60}))
    await scan(store, source, ROWS[:1])
    async with store.transaction(read=True) as tx:
        record: Final = tx.get(source.source_id)
        assert record.successful_start is not None
        deadline: Final = record.successful_start + timedelta(seconds=120)
        assert stale(replace(tx, now=deadline - timedelta(microseconds=1)), record) is None
        assert stale(replace(tx, now=deadline), record) == "Overdue"


async def test_resume_needs_a_new_success_to_restore_coverage(store: Store) -> None:
    source: Final = await create(store, AWS)
    assert await finish(store, await require_claim(store), agents=ROWS)
    assert (await page(store))["covered"] == 1
    await stop(store, True, "operator")
    await stop(store, False, "operator")
    restart: Final = replace(store, slots=asyncio.Semaphore(2))
    resumed: Final = await page(restart)
    assert resumed["sources"][0]["result"] == "succeeded"
    assert (resumed["covered"], resumed["count"], resumed["rows"][0]["registration"]) == (0, 0, "Unknown. Stale source")
    await sync(restart, source.source_id)
    assert await finish(restart, await require_claim(restart), agents=ROWS)
    assert (await page(store))["covered"] == 1


async def test_stop_before_source_setup_survives_restart(store: Store):
    assert (await stop(store, True, "operator")).stopped
    first: Final = await create(store, AWS)
    restart: Final = replace(store, slots=asyncio.Semaphore(2))
    assert await claim(restart) is None
    assert (await page(restart))["stopped"]
    await stop(restart, False, "operator")
    work: Final = await require_claim(restart)
    assert work.record.source_id == first.source_id
    assert await finish(restart, work, failure="limit", receipt=False)
    source: Final = (await page(store))["sources"][0]
    assert source["state"] == "paused" and source["unknown_wait"]


async def test_other_resource_claim_blocks_dispatch_until_expiry(store: Store):
    first: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource" SET resource_type='mcp_server'
            WHERE source_id=%s""",
            (first.source_id,),
        )
    second: Final = await create(store, AWS.model_copy(update={"name": "second", "account": "222222222222"}))
    assert await claim(store) is None
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource" SET expires=now() WHERE source_id=%s""",
            (first.source_id,),
        )
    assert (await require_claim(store)).record.source_id == second.source_id
    async with store.transaction(read=True) as tx:
        row: Final = await (
            await tx.db.execute(
                'SELECT scan_id,pending FROM "LiteLLM_ResourceDiscoverySource" WHERE source_id=%s',
                (first.source_id,),
            )
        ).fetchone()
        assert row == {"scan_id": None, "pending": work.scan_id}


@pytest.fixture
def other() -> Iterator[Store]:
    yield from isolated_store()


async def test_isolation_between_installations_and_resource_types(store: Store, other: Store):
    first: Final = await create(store, AWS)
    second: Final = await create(other, AWS)
    work: Final = await require_claim(store)
    independent: Final = await require_claim(other)
    assert work.record.source_id == first.source_id
    assert independent.record.source_id == second.source_id
    async with store.transaction() as tx:
        await tx.db.execute(
            """INSERT INTO "LiteLLM_ResourceDiscoveryInventory"
        (source_id, resource_type,external_id,name,first_seen,last_seen)
        VALUES (%s,'mcp_server','000','server',now(),now())""",
            (first.source_id,),
        )
    assert await finish(store, work, agents=ROWS)
    assert await finish(other, independent, agents=())
    assert (await page(other))["rows"] == []
    assert (await page(store))["count"] == 51
    await scan(store, first, ())
    async with store.transaction(read=True) as tx:
        row: Final = await (
            await tx.db.execute(
                """SELECT name, missing_since FROM "LiteLLM_ResourceDiscoveryInventory" WHERE source_id=%s AND resource_type='mcp_server'""",
                (first.source_id,),
            )
        ).fetchone()
        assert row == {"name": "server", "missing_since": None}


async def test_publication_rollback_preserves_claim_and_history(store: Store):
    first: Final = await create(store, AWS)
    await scan(store, first, ROWS)
    before: Final = await page(store)
    await sync(store, first.source_id)
    work: Final = await require_claim(store)
    import psycopg

    with pytest.raises(psycopg.errors.UniqueViolation):
        await finish(store, work, agents=(ROWS[0], ROWS[0]))
    after: Final = await page(store)
    assert after["rows"] == before["rows"]
    assert after["snapshot"] == before["snapshot"]
    assert await renew(store, work)
    assert await finish(store, work, failure="invalid", receipt=True)


async def test_config_order_and_database_overrides_match_effective_agents(
    store: Store, monkeypatch: pytest.MonkeyPatch
):
    from psycopg.types.json import Jsonb

    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    arn: Final = AWS.runtime_prefix + "Billing-abcdefghij"
    target: Final = {"model": "bedrock/agentcore/" + arn, "custom_llm_provider": "bedrock"}
    staging: Final = {**target, "model": "bedrock/agentcore/" + arn.replace("us-east-1", "us-east-2")}
    configured: Final = {"agent_name": "Support", "agent_card_params": {"name": "Billing"}, "litellm_params": target}
    monkeypatch.setattr(
        global_agent_registry,
        "config_agents",
        (configured, {**configured, "litellm_params": staging}, {"agent_name": "Skipped", "litellm_params": target}),
    )
    async with store.transaction(setup=True) as tx:
        await tx.db.execute(
            """CREATE TEMP TABLE "LiteLLM_AgentsTable" (
            agent_id text, agent_name text, litellm_params jsonb, agent_card_params jsonb DEFAULT '{}',
            execution_mode text DEFAULT 'autonomous')"""
        )
        assert registration(AWS, arn, await registrations(tx.db), True) == "Registered as Support"
        await tx.db.execute(
            """INSERT INTO "LiteLLM_AgentsTable" (agent_id,agent_name,litellm_params)
            VALUES ('first','Support',%s),('second','Database',%s)""",
            (Jsonb(staging), Jsonb(target)),
        )
        assert registration(AWS, arn, await registrations(tx.db), True) == "Registered as Database"
        await tx.db.execute("""UPDATE "LiteLLM_AgentsTable" SET execution_mode='future_mode'""")
        targets: Final = await registrations(tx.db)
        assert registration(AWS, arn, targets, True) == "Unknown. Unresolved registration"
        assert registration(AWS, arn + "other", targets, True) == "No matching registration"
        await tx.db.execute('ALTER TABLE pg_temp."LiteLLM_AgentsTable" RENAME COLUMN agent_id TO old_id')
        assert registration(AWS, arn, await registrations(tx.db), True) == "Unknown. Registration lookup unavailable"


async def test_foundry_card_url_fills_only_an_omitted_api_base(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    from psycopg.types.json import Jsonb

    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    source: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Finance", identity_ref="qa", name="qa"
    )
    card: Final = {"url": "https://finance.services.ai.azure.com/api/projects/Finance"}
    params: Final = {"model": "azure_ai/agents/Billing:2", "custom_llm_provider": "azure_ai"}
    override: Final = {**params, "api_base": "https://finance.services.ai.azure.com/api/projects/Other"}
    configured: Final = {"agent_name": "Config", "agent_card_params": card, "litellm_params": params}
    monkeypatch.setattr(
        global_agent_registry,
        "config_agents",
        (configured, {**configured, "agent_name": "Overridden", "litellm_params": override}),
    )
    async with store.transaction(setup=True) as tx:
        await tx.db.execute(
            """CREATE TEMP TABLE "LiteLLM_AgentsTable" (
            agent_id text, agent_name text, litellm_params jsonb, agent_card_params jsonb)"""
        )
        await tx.db.execute(
            """INSERT INTO "LiteLLM_AgentsTable"
            VALUES ('one','Database',%s,%s),('two','Pinned',%s,%s)""",
            (Jsonb(params), Jsonb(card), Jsonb(override), Jsonb(card)),
        )
        targets: Final = await registrations(tx.db)
        assert registration(source, source.scope + "/Billing", targets, True) == (
            "Registered as Config (version 2), Database (version 2)"
        )
        other: Final = source.model_copy(update={"project": "Other"})
        assert registration(other, other.scope + "/Billing", targets, True) == (
            "Registered as Overridden (version 2), Pinned (version 2)"
        )


async def test_expired_shared_wait_preserves_eligibility_order(store: Store):
    east: Final = await create(store, AWS)
    await edit(store, east.source_id, DiscoverySourceEdit(revision=1, state="paused"))
    west: Final = await create(store, AWS.model_copy(update={"name": "west", "region": "us-west-2"}))
    other: Final = await create(store, AWS.model_copy(update={"name": "other", "account": "222222222222"}))
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET due=now()-CASE WHEN source_id=%s THEN interval '100 seconds' ELSE interval '30 seconds' END,
                retry_after=CASE WHEN source_id=%s THEN now()-interval '1 second' END
            WHERE installation_id=%s""",
            (west.source_id, east.source_id, store.installation),
        )
    work: Final = await claim(store)
    assert work and work.record.source_id == other.source_id
    assert await finish(store, work, agents=())
    next_work: Final = await claim(store)
    assert next_work and next_work.record.source_id == west.source_id


@pytest.mark.parametrize(
    "stopped,timestamp",
    [
        (True, "not-a-time"),
        (True, "2026-12-01T12:34:56"),
        (True, "2026-12-01T12:34:56+00:99"),
        (True, "2026-02-30T12:34:56Z"),
        (False, "2026-12-01T12:34:56+00:00"),
    ],
)
async def test_invalid_switch_blocks_transactions(store: Store, stopped: bool, timestamp: str):
    from psycopg.types.json import Jsonb

    async with store.transaction(setup=True) as tx:
        await tx.db.execute(
            'UPDATE "LiteLLM_Config" SET param_value=%s WHERE param_name=%s',
            (Jsonb({"stopped": stopped, "stopped_at": timestamp}), store.key),
        )
    with pytest.raises(Unavailable):
        async with store.transaction():
            pytest.fail("invalid switch permitted a write transaction")


async def test_ownership_requires_current_transaction_record(store: Store):
    source: Final = await create(store, AWS)
    work: Final = await claim(store)
    assert work
    async with store.transaction(read=True) as tx:
        record: Final = tx.get(source.source_id)
        assert tx.owns(record, work.scan_id)
    async with replace(store, installation=uuid4()).transaction(read=True) as other:
        assert not other.owns(record, work.scan_id)
    await edit(store, source.source_id, DiscoverySourceEdit(revision=1, state="paused"))
    async with store.transaction(read=True) as paused:
        assert not paused.owns(record, work.scan_id)
