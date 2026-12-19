import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Final
from uuid import UUID, uuid4

from .database import Record, Store, Unavailable
from .sources import Quotas

if sys.version_info >= (3, 11):
    pass
else:
    pass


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
