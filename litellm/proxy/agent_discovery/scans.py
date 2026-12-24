from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Final
from uuid import UUID, uuid4

from .contracts import Agent, Failed
from .database import Store
from .records import Connection, Quotas, Record, Result, Transaction, Unavailable

# Seconds a claim lasts, and how long before its end the scan is stopped.
LEASE: Final = 30
MARGIN: Final = 5


@dataclass(frozen=True, slots=True)
class Claim:
    record: Record
    scan_id: UUID


async def _actionable(tx: Transaction) -> Record | None:
    """The source whose claim has expired or, with no claim held, the source that has waited longest to be scanned."""
    if held := await tx.held():
        return held if held.expires is not None and held.expires <= tx.now else None
    quotas: Final = Quotas.of(tx.switch, tx.records)
    ready: Final = (
        (r.due, r.source_id, r) for r in tx.records if (at := quotas.eligible(r)) is not None and at <= tx.now
    )
    first: Final = min(ready, default=None)
    return first[2] if first else None


async def claim(store: Store) -> Claim | None:
    """Claim the next ready source, or end an expired claim and leave claiming to the next call."""
    # Look without the write lock first, so that idle polls never take it.
    async with store.transaction(read=True) as look:
        if await _actionable(look) is None:
            return None
    async with store.transaction() as tx:
        record: Final = await _actionable(tx)
        if record is None:
            return None
        if record.scan_id is not None:
            # The provider waits above were read before this claim ended, so nothing is claimed here.
            await tx.end(record, Failed(failure="crash"))
            return None
        scan_id: Final = uuid4()
        row: Final = await (
            await tx.db.execute(
                """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET scan_id=%s,expires=%s,attempted=%s WHERE source_id=%s RETURNING *""",
                (scan_id, tx.now + timedelta(seconds=LEASE), tx.now, record.source_id),
            )
        ).fetchone()
        if row is None:
            raise Unavailable
        return Claim(Record.from_row(row), scan_id)


async def renew(store: Store, work: Claim, limit: float = 5.0) -> bool:
    async with store.transaction(limit=limit) as tx:
        record: Final = tx.find(work.record.source_id)
        if record is None or not tx.owns(record, work.scan_id):
            return False
        updated: Final = await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET expires=clock_timestamp()+make_interval(secs=>%s)
            WHERE source_id=%s AND expires>clock_timestamp()""",
            (LEASE, record.source_id),
        )
    return updated.rowcount == 1


async def release(store: Store, work: Claim) -> None:
    async with store.transaction(limit=2.0) as tx:
        record: Final = tx.find(work.record.source_id)
        if record is not None and tx.owns(record, work.scan_id):
            await tx.end(record, None)


async def _observe(db: Connection, agents: tuple[Agent, ...]) -> None:
    """Load a scan's agents into the temporary table that `_publish` reads."""
    await db.execute("""CREATE TEMP TABLE observed(
         external_id text PRIMARY KEY, name text NOT NULL, version text) ON COMMIT DROP""")
    async with db.cursor() as cursor, cursor.copy("COPY observed FROM STDIN") as stream:
        for agent in agents:
            await stream.write_row((agent.external_id, agent.name, agent.version))


async def _publish(tx: Transaction, record: Record) -> None:
    missing: Final = await tx.db.execute(
        """UPDATE "LiteLLM_ResourceDiscoveryInventory" i
        SET missing_since=%s WHERE source_id=%s AND resource_type='agent' AND missing_since IS NULL
        AND NOT EXISTS (SELECT FROM observed o WHERE o.external_id=i.external_id)""",
        (tx.now, record.source_id),
    )
    changed: Final = await tx.db.execute(
        """INSERT INTO "LiteLLM_ResourceDiscoveryInventory" AS i
        (source_id,resource_type,external_id,name,version,first_seen,last_seen)
        SELECT %s,'agent',external_id,name,version,%s,%s FROM observed
        ON CONFLICT (source_id,resource_type,external_id) DO UPDATE
        SET name=excluded.name,version=excluded.version,last_seen=excluded.last_seen,missing_since=NULL
        WHERE (i.name,i.version) IS DISTINCT FROM (excluded.name,excluded.version) OR i.missing_since IS NOT NULL""",
        (record.source_id, tx.now, tx.now),
    )
    await tx.db.execute(
        """UPDATE "LiteLLM_ResourceDiscoveryInventory" SET last_seen=%s
        WHERE source_id=%s AND resource_type='agent' AND missing_since IS NULL AND last_seen<>%s""",
        (tx.now, record.source_id, tx.now),
    )
    if changed.rowcount or missing.rowcount:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource" SET inventory_revision=inventory_revision+1
            WHERE source_id=%s""",
            (record.source_id,),
        )


class Expired(Exception):
    pass


async def finish(store: Store, work: Claim, result: Result, limit: float = 10.0) -> bool:
    """Save a scan's result if the claim is still owned. A provider wait is saved either way."""
    observe: Final = partial(_observe, agents=result) if isinstance(result, tuple) else None
    async with store.transaction(limit=limit, prepare=observe) as tx:
        record: Final = tx.find(work.record.source_id)
        if record is None or not tx.owns(record, work.scan_id):
            if isinstance(result, Failed) and result.wait:
                await tx.db.execute(
                    """UPDATE "LiteLLM_ResourceDiscoverySource" SET retry_after=greatest(retry_after,%s)
                    WHERE source_id=%s""",
                    (tx.now + timedelta(seconds=result.wait), work.record.source_id),
                )
            return False
        if isinstance(result, tuple):
            await _publish(tx, record)
        # Saving takes time, and a claim that ran out meanwhile must roll all of it back.
        live: Final = await tx.db.execute(
            'SELECT 1 FROM "LiteLLM_ResourceDiscoverySource" WHERE source_id=%s AND expires>clock_timestamp()',
            (record.source_id,),
        )
        if not await live.fetchone():
            raise Expired
        await tx.end(record, result)
        return True


async def purge(store: Store) -> None:
    while await _purge_batch(store):
        pass


async def _purge_batch(store: Store) -> bool:
    async with store.transaction() as tx:
        purged: Final = await tx.db.execute(
            """WITH expired AS (
          DELETE FROM "LiteLLM_ResourceDiscoveryInventory" WHERE ctid IN (
            SELECT i.ctid FROM "LiteLLM_ResourceDiscoveryInventory" i
            JOIN "LiteLLM_ResourceDiscoverySource" s USING(source_id)
            WHERE i.resource_type='agent' AND s.resource_type=i.resource_type
            AND i.missing_since<=%s ORDER BY i.missing_since LIMIT 500)
          RETURNING source_id)
          UPDATE "LiteLLM_ResourceDiscoverySource" SET inventory_revision=inventory_revision+1
          WHERE source_id IN (SELECT source_id FROM expired)""",
            (tx.now - timedelta(days=30),),
        )
        return bool(purged.rowcount)
