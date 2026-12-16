import asyncio
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest
from fastapi import FastAPI, HTTPException, Request
from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_discovery.api import access, router
from litellm.proxy.agent_discovery.contracts import Agent, Source
from litellm.proxy.agent_discovery.database import Conflict, Record, Store, Transaction, Unavailable
from litellm.proxy.agent_discovery.inventory import inventory
from litellm.proxy.agent_discovery.registration import registration, registrations
from litellm.proxy.agent_discovery.scans import Claim, claim, finish, purge, renew
from litellm.proxy.agent_discovery.scheduler import attempt_scan, execute, monitor
from litellm.proxy.agent_discovery.sources import Edit, create, edit, resolve, stop, sync
from litellm.proxy.agent_discovery.supervisor import Outcome
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

pytestmark: Final = pytest.mark.asyncio
AWS: Final = Source(
    provider="aws_agentcore", name="prod", identity_ref="qa", account="123456789012", region="us-east-1"
)
ROWS: Final = tuple(Agent(external_id=f"{i:03}", name="Billing") for i in range(51))


def isolated_store() -> Iterator[Store]:
    instance: Final = Store(os.environ["DATABASE_URL"], uuid4(), asyncio.Semaphore(2), {"qa": "aws_agentcore"})
    try:
        yield instance
    finally:
        # Invalid settings can prevent Store.transaction from opening.
        with psycopg.connect(instance.dsn) as db:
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


@pytest.fixture
def source_schema(store: Store) -> Iterator[tuple[Store, psycopg.Connection]]:
    from psycopg import sql

    schema: Final = "partial_" + uuid4().hex
    with psycopg.connect(store.dsn, autocommit=True) as db:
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
            yield replace(store, schema=schema), db
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.parametrize("wrong", ["missing", "column", "predicate"])
async def test_missing_claim_index_blocks_discovery_until_repair(
    source_schema: tuple[Store, psycopg.Connection], wrong: str
) -> None:
    isolated, db = source_schema
    db.execute("DROP INDEX discovery_claim")
    if wrong == "column":
        db.execute(
            'CREATE UNIQUE INDEX discovery_claim ON "LiteLLM_ResourceDiscoverySource"(source_id) WHERE scan_id IS NOT NULL'
        )
    if wrong == "predicate":
        db.execute(
            'CREATE UNIQUE INDEX discovery_claim ON "LiteLLM_ResourceDiscoverySource"(installation_id) WHERE expires IS NOT NULL'
        )
    with pytest.raises(Unavailable):
        async with isolated.transaction(setup=True):
            pytest.fail("setup accepted a missing claim index")
    assert db.execute('SELECT * FROM "LiteLLM_Config"').fetchall() == []
    with db.transaction():
        db.execute("DROP INDEX IF EXISTS discovery_claim")
        db.execute(SOURCE_SQL.read_bytes())
    async with isolated.transaction(setup=True) as tx:
        assert tx.records == ()


async def test_transaction_uses_utc_for_lease_arithmetic(store: Store):
    from datetime import datetime, timedelta

    from psycopg.conninfo import make_conninfo

    eastern: Final = replace(store, dsn=make_conninfo(store.dsn, options="-c timezone=America/New_York"))
    async with eastern.transaction(setup=True) as tx:
        row: Final = await (await tx.db.execute("SELECT '2026-11-01 01:59:50-04'::timestamptz AS start")).fetchone()
        assert row
        start: Final = row["start"]
        assert isinstance(start, datetime)
        assert (start + timedelta(seconds=30)).timestamp() - start.timestamp() == 30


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


async def test_partial_migration_cannot_reserve_a_provider_call(source_schema: tuple[Store, psycopg.Connection]):
    partial, _ = source_schema
    await create(partial, AWS)
    with pytest.raises(psycopg.errors.UndefinedTable):
        await claim(partial)
    async with partial.transaction(read=True) as tx:
        assert tx.records[0].pending is None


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


async def test_lost_wait_blocks_alias_but_another_quota_proceeds(store: Store):
    first: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    with pytest.raises(Conflict):
        await resolve(store, first.source_id, work.scan_id, "operator")
    await edit(store, first.source_id, Edit(revision=1, state="retired"))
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
    with psycopg.connect(store.dsn) as db:
        db.execute('DELETE FROM "LiteLLM_Config" WHERE param_name=%s', (store.key,))
    restarted: Final = replace(store, slots=asyncio.Semaphore(2))
    with pytest.raises(Unavailable):
        await create(restarted, AWS)
    with pytest.raises(Unavailable):
        async with restarted.transaction(read=True):
            pytest.fail("lost Stop was reported as running")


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
    await edit(store, east.source_id, Edit(revision=1, state="retired"))
    async with store.transaction(read=True) as tx:
        quotas: Final = Quotas(tx)
        assert quotas.eligible(tx.get(east.source_id)) is None
        assert quotas.eligible(tx.get(west.source_id)) == later


async def test_empty_edit_preserves_queue_and_removed_identity_can_be_paused(store: Store):
    source: Final = await create(store, AWS)
    await sync(store, source.source_id)
    with pytest.raises(ValueError, match="empty edit"):
        await edit(store, source.source_id, Edit(revision=1))
    async with store.transaction(read=True) as tx:
        assert tx.get(source.source_id).sync_requested is not None
    paused: Final = await edit(replace(store, identities={}), source.source_id, Edit(revision=1, state="paused"))
    assert paused.state == "paused"
    with pytest.raises(ValueError, match="Unknown identity"):
        await edit(replace(store, identities={}), source.source_id, Edit(revision=2, state="active"))
    with pytest.raises(ValueError, match="Unknown identity"):
        await edit(store, source.source_id, Edit(revision=2, state="retired", identity_ref="absent"))


async def test_revisions_fence_concurrent_edits_and_invalid_settings(store: Store):
    source: Final = await create(store, AWS)
    results: Final = await asyncio.gather(
        *(edit(store, source.source_id, Edit(revision=1, name=name)) for name in ("first", "second")),
        return_exceptions=True,
    )
    assert sum(isinstance(r, Conflict) for r in results) == 1
    async with store.transaction() as tx:
        assert tx.get(source.source_id).revision == 2
        assert tx.get(source.source_id).name == ("second" if isinstance(results[0], Conflict) else "first")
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


async def test_cleanup_purges_at_most_500_rows_and_invalidates_missing_page(store: Store):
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
    assert (await page(store, missing=True))["count"] == 1
    await purge(store)
    assert (await page(store, missing=True))["count"] == 0
    assert (await page(store))["rows"][0]["external_id"] == "0"


async def test_read_only_admin_can_only_read_discovery(store: Store):
    app: Final = FastAPI()
    app.state.discovery = store
    auth: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, user_id="viewer")
    scope: Final = {"type": "http", "app": app}
    await scan(store, await create(store, AWS), ROWS)
    reader: Final = await access(Request({**scope, "method": "GET"}), auth)
    assert reader is store
    assert (await page(reader))["count"] == len(ROWS)
    with pytest.raises(HTTPException) as denied:
        await access(Request({**scope, "method": "POST"}), auth)
    assert denied.value.status_code == 403


async def test_fresh_install_api_and_role_checks(store: Store):
    app: Final = FastAPI()
    app.include_router(router)

    def sign_in(role: LitellmUserRoles) -> None:
        assert callable(user_api_key_auth)
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role, user_id="operator")

    sign_in(LitellmUserRoles.PROXY_ADMIN)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test/v1/agents/discovery/") as client:
        disabled: Final = await client.get("sources")
        assert disabled.status_code == 404
        assert disabled.headers["cache-control"] == "no-store"
        app.state.discovery = store
        async with store.slots, store.slots:
            assert (await client.get("sources")).status_code == 503
        assert (await client.get("sources")).json() == {"stopped": False, "sources": []}
        assert (await client.post(f"sources/{uuid4()}/sync")).status_code == 404
        assert (await client.post("sources", json={})).status_code == 400
        created: Final = await client.post("sources", json=AWS.model_dump())
        assert created.status_code == 201, created.text
        assert Record.model_validate_json(created.content).source() == AWS
        responses: Final = TypeAdapter(dict[str, object]).validate_python(
            app.openapi()["paths"]["/v1/agents/discovery/sources"]["post"]["responses"]
        )
        assert set(responses) == {"201", "400", "409", "4XX", "503"}
        assert (await client.post("sources", json=AWS.model_dump())).status_code == 409
        source_id: Final = Record.model_validate_json(created.content).source_id
        path: Final = "sources/" + source_id.hex
        renamed: Final = await client.patch(path, json={"revision": 1, "name": "renamed"})
        assert renamed.status_code == 200
        async with store.transaction(read=True) as tx:
            saved: Final = tx.get(source_id)
            assert saved == Record.model_validate_json(renamed.content)
            assert saved.source() == AWS.model_copy(update={"name": "renamed"})
            assert (saved.state, saved.revision) == ("active", 2)
        assert (await client.patch(path, json={"revision": 1})).status_code == 409
        lost: Final = await require_claim(store)
        recovery: Final = {"pending": str(lost.scan_id), "child_stopped": True, "retry_permitted": True}
        assert (await client.post(path + "/resolve-wait", json=recovery)).status_code == 409
        assert await finish(store, lost, failure="crash")
        recovered: Final = await client.post(path + "/resolve-wait", json=recovery)
        assert recovered.status_code == 200
        assert recovered.json() == {"resolved": True}
        async with store.transaction(read=True) as tx:
            resolved: Final = tx.get(source_id)
            assert resolved.pending is None
            assert resolved.resolved_by == "operator"
            assert resolved.resolved_at is not None
            assert resolved.result == "cancelled"
        assert (await client.post(path + "/resolve-wait", json=recovery)).status_code == 409
        assert (await client.post(path + "/sync")).status_code == 202
        assert (await client.post("stop")).json()["stopped"] is True
        assert (await client.post(path + "/sync")).status_code == 409
        assert (await client.post("resume")).json()["stopped"] is False
        assert (await client.post(path + "/sync")).status_code == 202
        assert (await client.get("inventory?state=invalid")).status_code == 400
        assert (await client.get(f"inventory?source_id={uuid4()}")).status_code == 404
        sign_in(LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
        for method, url in [
            ("POST", "stop"),
            ("POST", "resume"),
            ("POST", "sources"),
            ("PATCH", path),
            ("POST", path + "/sync"),
            ("POST", path + "/resolve-wait"),
        ]:
            response = await client.request(method, url)
            assert response.status_code == 403
            assert response.headers["cache-control"] == "no-store"
        assert await finish(store, await require_claim(store), agents=ROWS)
        listing: Final = await client.get("inventory")
        assert listing.status_code == 200
        assert listing.headers["cache-control"] == "no-store"
        assert listing.json()["sources"][0]["scope"] == AWS.scope
        assert listing.json()["rows"][0]["external_id"] == "000"
        assert listing.json()["count"] == len(ROWS)
        sign_in(LitellmUserRoles.INTERNAL_USER)
        assert (await client.get("sources")).status_code == 403


async def test_initial_renewal_timeout_releases_unused_reservation(store: Store, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_ACCESS_KEY_ID", "stub")
    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_SECRET_ACCESS_KEY", "stub")
    first: Final = await create(store, AWS)
    west: Final = await create(store, AWS.model_copy(update={"name": "west", "region": "us-west-2"}))
    work: Final = await require_claim(store)
    assert work.record.source_id == first.source_id
    async with store.transaction():
        outcome: Final = await attempt_scan(store, work)
    assert outcome == Outcome("internal", receipt=True)
    assert outcome is not None
    assert await finish(store, work, failure=outcome.failure, receipt=outcome.receipt)
    assert (await require_claim(store)).record.source_id == west.source_id


@pytest.mark.parametrize("interruption", ["stop", "cancel", "crash", "late_commit_ack"])
async def test_stop_during_launch_releases_only_unsent_work(
    store: Store, monkeypatch: pytest.MonkeyPatch, interruption: str
):
    from tests.integration._support.process import kill_stray_process

    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_ACCESS_KEY_ID", "stub")
    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_SECRET_ACCESS_KEY", "stub")
    first: Final = await create(store, AWS)
    west: Final = await create(store, AWS.model_copy(update={"name": "west", "region": "us-west-2"}))
    work: Final = await require_claim(store)
    assert work.record.source_id == first.source_id
    child: Final = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        """
import sys
assert sys.stdin.readline() and sys.stdin.readline()
print("continue", flush=True)
sys.exit(42 if sys.stdin.readline().strip() == "go" else 1)
""",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env={},
    )
    launched: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def delayed_handle(
        *args: str, env: object, stdin: int, stdout: int, stderr: int, limit: int, close_fds: bool
    ):
        launched.set()
        await release.wait()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_handle)
    task: Final = asyncio.create_task(execute(store, work))
    try:
        await asyncio.wait_for(launched.wait(), 5)
        if interruption == "late_commit_ack":
            commit: Final = psycopg.AsyncConnection[dict[str, object]].commit
            stopped: Final = asyncio.Event()
            configured: Final = asyncio.Event()

            async def delayed_ack(connection: psycopg.AsyncConnection[dict[str, object]]) -> None:
                await commit(connection)
                if not configured.is_set():
                    configured.set()
                    return
                if not stopped.is_set():
                    stopped.set()
                    await stop(replace(store, slots=asyncio.Semaphore(2)), True, "operator")
                    # Permission must already be in the pipe while the worker awaits its commit.
                    assert await asyncio.wait_for(child.wait(), 5) == 42

            monkeypatch.setattr(psycopg.AsyncConnection, "commit", delayed_ack)
            release.set()
            await task
            assert stopped.is_set()
            async with store.transaction(read=True) as tx:
                assert tx.switch.stopped
                assert tx.get(first.source_id).pending == work.scan_id
            return
        if interruption == "crash":
            release.set()
            await task
            assert child.returncode == 42
            with pytest.raises(Conflict, match="Provider wait unknown"):
                await sync(store, west.source_id)
            return
        await stop(store, True, "operator")
        if interruption == "cancel":
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            await task
        assert child.returncode is not None and child.returncode < 0
        await stop(store, False, "operator")
        assert await sync(store, west.source_id)
    finally:
        release.set()
        if child.returncode is None:
            await asyncio.to_thread(kill_stray_process, child.pid)
        await child.wait()


@pytest.mark.parametrize("failure,attempts", [("crash", 3), ("limit", 1)])
async def test_child_failure_before_permission_pauses_source_and_releases_quota(
    store: Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str, attempts: int
) -> None:
    from litellm.proxy.agent_discovery import supervisor

    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_ACCESS_KEY_ID", "stub")
    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_SECRET_ACCESS_KEY", "stub")
    program: Final = "sys.exit(42)" if failure == "crash" else "data = bytearray(265 * 1024 * 1024)\ntime.sleep(15)"
    (tmp_path / "child.py").write_text("import sys, time\nsys.stdin.readline()\nsys.stdin.readline()\n" + program)
    monkeypatch.setattr(supervisor, "__file__", str(tmp_path / "supervisor.py"))
    source: Final = await create(store, AWS)
    for attempt in range(1, attempts + 1):
        await sync(store, source.source_id)
        await execute(store, await require_claim(store))
        async with store.transaction(read=True) as tx:
            saved = tx.get(source.source_id)
            assert (saved.error, saved.pending, saved.failures) == (failure, None, attempt)
            assert saved.crashes == (attempt if failure == "crash" else 0)
            assert saved.state == ("paused" if attempt == attempts else "active")


@pytest.mark.parametrize("reply", ['{"agents":[],"cursor":"next"}', "continue", "before_permission"])
async def test_stop_between_pages_blocks_continuation_and_releases_wait(
    store: Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply: str
) -> None:
    from tests.integration._support.process import kill_stray_process

    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_ACCESS_KEY_ID", "stub")
    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_SECRET_ACCESS_KEY", "stub")
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    stopped: Final = tmp_path / "stopped"
    second: Final = tmp_path / "second"
    child: Final = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        """
import sys, time
from pathlib import Path
stopped, second = map(Path, sys.argv[1:3])
assert sys.stdin.readline() and sys.stdin.readline()
print("listing", file=sys.stderr, flush=True)
if sys.argv[3] == "before_permission":
    sys.stdin.readline()
    sys.exit()
while not stopped.exists():
    time.sleep(0.01)
print(sys.argv[3], flush=True)
if sys.stdin.readline():
    second.touch()
    print("throttled 900")
""",
        str(stopped),
        str(second),
        reply,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={},
    )

    async def launch(
        *args: str, env: object, stdin: int, stdout: int, stderr: int, limit: int, close_fds: bool
    ) -> asyncio.subprocess.Process:
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    task: Final = asyncio.create_task(execute(store, work))
    try:
        assert child.stderr is not None
        assert await asyncio.wait_for(child.stderr.readline(), 4) == b"listing\n"
        assert (await stop(replace(store, slots=asyncio.Semaphore(2)), True, "operator")).stopped
        stopped.touch()
        await asyncio.wait_for(task, 10)
        assert child.returncode is not None
        assert not second.exists()
        async with store.transaction(read=True) as tx:
            saved: Final = tx.get(source.source_id)
            assert (saved.result, saved.pending, saved.retry_after) == ("cancelled", None, None)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if child.returncode is None:
            await asyncio.to_thread(kill_stray_process, child.pid)
        await child.wait()


async def blocked_backend(blocker: Transaction, previous: int = 0) -> int:
    while True:
        waiting = await blocker.db.execute(
            """SELECT pid FROM pg_locks WHERE NOT granted AND pid<>%s
            AND pg_backend_pid() = ANY(pg_blocking_pids(pid))""",
            (previous,),
        )
        row = await waiting.fetchone()
        if row:
            return TypeAdapter(int).validate_python(row["pid"])
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("cancel_renewal", [True, False])
@pytest.mark.parametrize("lose_switch", [True, False])
async def test_cancellation_waits_for_unused_reservation_settlement(
    store: Store, monkeypatch: pytest.MonkeyPatch, cancel_renewal: bool, lose_switch: bool
):
    if cancel_renewal:
        monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_ACCESS_KEY_ID", "stub")
        monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_SECRET_ACCESS_KEY", "stub")
    else:
        monkeypatch.delenv("LITELLM_DISCOVERY_QA_AWS_ACCESS_KEY_ID", raising=False)
    first: Final = await create(store, AWS)
    west: Final = await create(store, AWS.model_copy(update={"name": "west", "region": "us-west-2"}))
    work: Final = await require_claim(store)
    assert work.record.source_id == first.source_id
    async with store.transaction() as blocker:
        task: Final = asyncio.create_task(execute(store, work))
        if cancel_renewal:
            backend: Final = await asyncio.wait_for(blocked_backend(blocker), 4)
            task.cancel()
            await asyncio.wait_for(blocked_backend(blocker, backend), 4)
        else:
            await asyncio.wait_for(blocked_backend(blocker), 4)
        if lose_switch:
            await blocker.db.execute('DELETE FROM "LiteLLM_Config" WHERE param_name=%s', (store.key,))
        if not (cancel_renewal and lose_switch):
            task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    if lose_switch:
        return
    assert await sync(store, west.source_id)
    async with store.transaction(read=True) as tx:
        assert tx.get(first.source_id).pending is None


@pytest.mark.parametrize("interrupt", ["shutdown", "stop", "both", "kill_denied", "contention"])
async def test_received_throttle_survives_child_reaping(
    store: Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, interrupt: str
) -> None:
    from tests.integration._support.process import kill_stray_process

    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_ACCESS_KEY_ID", "stub")
    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_SECRET_ACCESS_KEY", "stub")
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    stopping: Final = tmp_path / "stopping"
    child: Final = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        f"""
import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: Path({str(stopping)!r}).touch())
sys.stdin.readline()
sys.stdin.readline()
print("throttled 900", flush=True)
time.sleep(60)
""",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env={},
    )

    async def launch(
        *args: str, env: object, stdin: int, stdout: int, stderr: int, limit: int, close_fds: bool
    ) -> asyncio.subprocess.Process:
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    denied: Final = asyncio.Event()

    def deny_kill() -> None:
        denied.set()
        raise PermissionError

    if interrupt == "kill_denied":
        monkeypatch.setattr(child, "kill", deny_kill)
    task: Final = asyncio.create_task(execute(store, work))
    try:
        while not stopping.exists() and not task.done():
            await asyncio.sleep(0.01)
        assert stopping.exists()
        if interrupt == "kill_denied":
            await asyncio.wait_for(denied.wait(), 5)
            await asyncio.wait((task,), timeout=0.5)
            async with store.transaction(read=True) as tx:
                assert tx.get(source.source_id).pending == work.scan_id
            assert not task.done()
            await asyncio.to_thread(kill_stray_process, child.pid)
        elif interrupt == "contention":
            async with store.transaction() as blocker:
                first: Final = await asyncio.wait_for(blocked_backend(blocker), 5)
                second: Final = await asyncio.wait_for(blocked_backend(blocker, first), 5)
                third: Final = await asyncio.wait_for(blocked_backend(blocker, second), 5)
                await asyncio.wait_for(blocked_backend(blocker, third), 5)
        elif interrupt != "shutdown":
            await stop(store, True, "operator")
        if interrupt in ("shutdown", "both"):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        assert child.returncode is not None
        async with store.transaction(read=True) as tx:
            record: Final = tx.get(source.source_id)
            assert record.pending is None
            assert record.retry_after is not None and 895 < (record.retry_after - tx.now).total_seconds() <= 900
    finally:
        if child.returncode is None:
            await asyncio.to_thread(kill_stray_process, child.pid)
        await child.wait()


async def test_shutdown_settlement_respects_budget_under_lock(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_ACCESS_KEY_ID", "stub")
    monkeypatch.setenv("LITELLM_DISCOVERY_QA_AWS_SECRET_ACCESS_KEY", "stub")
    await create(store, AWS)
    work: Final = await require_claim(store)
    async with store.transaction() as blocker:
        task: Final = asyncio.create_task(execute(store, work))
        await asyncio.wait_for(blocked_backend(blocker), 4)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 12)


async def test_throttle_received_while_renewal_times_out_survives_lock_contention(store: Store):
    await create(store, AWS)
    work: Final = await require_claim(store)
    async with store.transaction() as blocker:

        async def reply_during_renewal():
            while True:
                waiting = await blocker.db.execute(
                    """SELECT 1 FROM pg_locks
                    WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))"""
                )
                if await waiting.fetchone():
                    return Outcome("throttled", wait=90)
                await asyncio.sleep(0.05)

        task: Final = asyncio.create_task(reply_during_renewal())
        outcome: Final = await asyncio.wait_for(monitor(store, work, task), 12)
    assert outcome is not None
    assert outcome == Outcome("throttled", wait=90)
    assert await finish(store, work, failure=outcome.failure, wait=outcome.wait, receipt=outcome.receipt)
    async with store.transaction(read=True) as tx:
        source: Final = tx.get(work.record.source_id)
        assert source.pending is None
        assert source.retry_after is not None and source.retry_after > tx.now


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
    target: Final = {"model": "bedrock/agentcore/" + arn}
    staging: Final = {"model": "bedrock/agentcore/" + arn.replace("us-east-1", "us-east-2")}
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


async def test_expired_shared_wait_preserves_eligibility_order(store: Store):
    east: Final = await create(store, AWS)
    await edit(store, east.source_id, Edit(revision=1, state="paused"))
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
    await edit(store, source.source_id, Edit(revision=1, state="paused"))
    async with store.transaction(read=True) as paused:
        assert not paused.owns(record, work.scan_id)
