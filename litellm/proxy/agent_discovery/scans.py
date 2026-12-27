from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Final
from uuid import UUID, uuid4

from litellm.repositories.rows.discovery import DiscoveryRowsRepository

from .contracts import Agent, Failed
from .database import Store
from .records import Quotas, Record, Result, Transaction, Unavailable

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
        row: Final = await tx.db.claim(scan_id, tx.now + timedelta(seconds=LEASE), tx.now, record.source_id)
        if row is None:
            raise Unavailable
        return Claim(Record.from_row(row), scan_id)


async def renew(store: Store, work: Claim, limit: float = 5.0) -> bool:
    async with store.transaction(limit=limit) as tx:
        record: Final = tx.find(work.record.source_id)
        if record is None or not tx.owns(record, work.scan_id):
            return False
        return await tx.db.renew(LEASE, record.source_id)


async def release(store: Store, work: Claim) -> None:
    async with store.transaction(limit=2.0) as tx:
        record: Final = tx.find(work.record.source_id)
        if record is not None and tx.owns(record, work.scan_id):
            await tx.end(record, None)


async def _observe(db: DiscoveryRowsRepository, agents: tuple[Agent, ...]) -> None:
    """Load a scan's agents into the temporary table that `_publish` reads."""
    await db.observe(tuple((agent.external_id, agent.name, agent.version) for agent in agents))


async def _publish(tx: Transaction, record: Record) -> None:
    await tx.db.publish(tx.now, record.source_id)


class Expired(Exception):
    pass


async def finish(store: Store, work: Claim, result: Result, limit: float = 10.0) -> bool:
    """Save a scan's result if the claim is still owned. A provider wait is saved either way."""
    observe: Final = partial(_observe, agents=result) if isinstance(result, tuple) else None
    async with store.transaction(limit=limit, prepare=observe) as tx:
        record: Final = tx.find(work.record.source_id)
        if record is None or not tx.owns(record, work.scan_id):
            if isinstance(result, Failed) and result.wait:
                await tx.db.back_off(tx.now + timedelta(seconds=result.wait), work.record.source_id)
            return False
        if isinstance(result, tuple):
            await _publish(tx, record)
        # Saving takes time, and a claim that ran out meanwhile must roll all of it back.
        if not await tx.db.live(record.source_id):
            raise Expired
        await tx.end(record, result)
        return True


async def purge(store: Store) -> None:
    while await _purge_batch(store):
        pass


async def _purge_batch(store: Store) -> bool:
    async with store.transaction() as tx:
        return await tx.db.purge(tx.now - timedelta(days=30))
