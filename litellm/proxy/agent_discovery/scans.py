import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final, Literal, TypeAlias
from uuid import UUID, uuid4

from .contracts import Agent
from .database import Record, Store, Transaction, Unavailable
from .sources import Quotas

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout

Failure: TypeAlias = Literal[
    "denied", "throttled", "timeout", "invalid", "scope", "limit", "crash", "internal", "transient"
]


@dataclass(frozen=True, slots=True)
class Claim:
    record: Record
    scan_id: UUID


async def claim(store: Store, scan_id: UUID | None = None) -> Claim | None:
    """Claim the next due source. Repeat the same scan_id after an error, in case the first claim was saved."""
    async with store.transaction() as tx:
        if scan_id and (saved := next((r for r in tx.records if r.pending == scan_id), None)):
            if tx.owns(saved, scan_id):
                return Claim(saved, scan_id)
            # The claim was saved but never used, so no provider was called. Scan this source again now.
            await tx.db.execute(
                """UPDATE "LiteLLM_ResourceDiscoverySource"
                SET pending=NULL,scan_id=NULL,expires=NULL,result='cancelled',error=NULL,due=%s WHERE source_id=%s""",
                (tx.now, saved.source_id),
            )
            return None
        if tx.switch.stopped:
            return None
        active: Final = await tx.db.execute(
            """SELECT 1 FROM "LiteLLM_ResourceDiscoverySource"
            WHERE installation_id=%s AND scan_id IS NOT NULL AND (expires IS NULL OR expires>%s) LIMIT 1""",
            (store.installation, tx.now),
        )
        if await active.fetchone():
            return None
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET scan_id=NULL,expires=NULL,result='cancelled',error=NULL
            WHERE installation_id=%s AND scan_id IS NOT NULL AND expires<=%s""",
            (store.installation, tx.now),
        )
        quotas: Final = Quotas.from_transaction(tx)
        candidates: Final = ((due, r.source_id, r) for r in tx.records if (due := quotas.eligible(r)) and due <= tx.now)
        chosen: Final = min(candidates, default=None)
        if not chosen:
            return None
        record: Final = chosen[2]
        claimed: Final = scan_id or uuid4()
        row: Final = await (
            await tx.db.execute(
                """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET scan_id=%s,pending=%s,expires=%s,attempted=%s,sync_requested=NULL,
                due=%s WHERE source_id=%s RETURNING *""",
                (
                    claimed,
                    claimed,
                    tx.now + timedelta(seconds=30),
                    tx.now,
                    tx.now + timedelta(seconds=record.source.interval_seconds),
                    record.source_id,
                ),
            )
        ).fetchone()
        if row is None:
            raise Unavailable
        return Claim(Record.from_row(row), claimed)


async def renew(store: Store, work: Claim, send: Callable[[], None] | None = None) -> bool:
    async with store.transaction() as tx:
        record: Final = tx.get(work.record.source_id)
        if record.revision != work.record.revision or not tx.owns(record, work.scan_id):
            return False
        updated: Final = await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET expires=clock_timestamp()+interval '30 seconds'
            WHERE source_id=%s AND expires>clock_timestamp()""",
            (record.source_id,),
        )
    if updated.rowcount != 1 or send is None:
        return updated.rowcount == 1
    # The renewal is durable. Recheck under the installation lock in case Stop won during commit.
    async with store.transaction() as guard:
        current: Final = guard.get(work.record.source_id)
        if current.revision != work.record.revision or not guard.owns(current, work.scan_id):
            return False
        send()
        return True


async def _publish(tx: Transaction, record: Record, agents: tuple[Agent, ...]) -> bool:
    await tx.db.execute("""CREATE TEMP TABLE observed(
         external_id text PRIMARY KEY, name text NOT NULL, version text) ON COMMIT DROP""")
    async with tx.db.cursor() as cursor, cursor.copy("COPY observed FROM STDIN") as stream:
        for agent in agents:
            await stream.write_row((agent.external_id, agent.name, agent.version))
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
    return bool(changed.rowcount or missing.rowcount)


class Expired(Exception):
    pass


async def finish(
    store: Store,
    work: Claim,
    *,
    agents: tuple[Agent, ...] | None = None,
    failure: Failure | None = None,
    wait: int = 0,
    receipt: bool = False,
) -> bool:
    if (agents is None) == (failure is None):
        raise ValueError("Expected a complete scan or a failure")
    async with timeout(10), store.transaction() as tx:
        record: Final = tx.get(work.record.source_id)
        if work.scan_id != work.record.scan_id or work.scan_id != record.pending:
            return False
        remaining: Final = datetime.max.replace(tzinfo=timezone.utc) - tx.now
        deadline: Final = tx.now + min(timedelta(seconds=wait), remaining) if wait else None
        if agents is not None or receipt:
            await tx.db.execute(
                """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET pending=NULL,retry_after=greatest(retry_after,%s),
                scan_id=CASE WHEN expires<=%s THEN NULL ELSE scan_id END,
                expires=CASE WHEN expires<=%s THEN NULL ELSE expires END,
                result=CASE WHEN expires<=%s THEN 'cancelled' ELSE result END,
                error=CASE WHEN expires>%s THEN error END
            WHERE source_id=%s""",
                (deadline, tx.now, tx.now, tx.now, tx.now, record.source_id),
            )
        if not tx.owns(record, work.scan_id) or record.revision != work.record.revision:
            return False
        changed: Final = agents is not None and await _publish(tx, record, agents)
        crashes: Final = record.crashes + 1 if failure == "crash" else 0
        pause: Final = failure == "limit" or crashes >= 3
        transient: Final = failure in ("timeout", "transient", "internal", "crash")
        jitter: Final = random.uniform(0, min(record.source.interval_seconds, (30, 60, 120)[min(2, record.failures)]))
        retry: Final = tx.now + timedelta(seconds=jitter) if transient else record.due
        updated: Final = await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET scan_id=NULL,expires=NULL,result=%s,error=%s,failures=%s,crashes=%s,
                state=CASE WHEN %s THEN 'paused' ELSE state END,
                inventory_revision=inventory_revision+%s,due=%s,
                successful_start=CASE WHEN %s THEN attempted ELSE successful_start END,
                successful_finish=CASE WHEN %s THEN clock_timestamp() ELSE successful_finish END
            WHERE source_id=%s AND expires>clock_timestamp()""",
            (
                "failed" if failure else "succeeded",
                failure,
                record.failures + 1 if failure else 0,
                crashes,
                pause,
                int(changed),
                deadline if wait else retry,
                agents is not None,
                agents is not None,
                record.source_id,
            ),
        )
        if not updated.rowcount:
            raise Expired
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
            WHERE s.installation_id=%s AND i.resource_type='agent' AND s.resource_type=i.resource_type
            AND i.missing_since<=%s ORDER BY i.missing_since LIMIT 500)
          RETURNING source_id)
          UPDATE "LiteLLM_ResourceDiscoverySource" SET inventory_revision=inventory_revision+1
          WHERE source_id IN (SELECT source_id FROM expired)""",
            (store.installation, tx.now - timedelta(days=30)),
        )
        return bool(purged.rowcount)
