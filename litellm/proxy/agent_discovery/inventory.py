import base64
import hashlib
import json
from datetime import datetime
from types import MappingProxyType
from typing import Final
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from .health import DiscoverySourceHealth, health, stale
from .records import Conflict, Transaction
from .registration import Models, Registration, Targets, registration, registrations


class DiscoveredAgent(BaseModel):
    model_config = ConfigDict(frozen=True)
    source_id: UUID
    external_id: str
    name: str
    version: str | None
    first_seen: datetime
    last_seen: datetime
    missing_since: datetime | None
    registration: Registration


class DiscoveryInventory(BaseModel):
    model_config = ConfigDict(frozen=True)
    stopped: bool
    sources: tuple[DiscoverySourceHealth, ...]
    rows: tuple[DiscoveredAgent, ...]
    snapshot: str
    covered: int
    configured: int
    count: int
    next: str | None


class Cursor(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    snapshot: str
    source_id: UUID
    external_id: str = Field(pattern=r"^[^\x00]*$")


async def inventory(
    tx: Transaction, source_id: UUID | None, missing: bool, cursor: str | None, models: Models = MappingProxyType({})
) -> DiscoveryInventory:
    selected: Final = (tx.get(source_id),) if source_id else tuple(r for r in tx.records if r.state != "retired")
    records: Final = {r.source_id: r for r in selected}
    versions: Final = [(str(r.source_id), r.inventory_revision) for r in selected]
    fingerprint: Final = json.dumps([str(source_id), "agent", missing, versions])
    snapshot: Final = hashlib.sha256(fingerprint.encode()).hexdigest()
    after: Final = (
        Cursor.model_validate_json(base64.b64decode(cursor, altchars=b"-_", validate=True)) if cursor else None
    )
    if after and after.snapshot != snapshot:
        raise Conflict("inventory_changed")
    rows, counts = await tx.db.inventory(
        tuple(records), missing, after.source_id if after else None, after.external_id if after else None
    )
    fresh: Final = frozenset(r.source_id for r in selected if stale(tx, r) is None)
    targets: Final[Targets | None] = await registrations(tx.db) if rows else {}
    page: Final = tuple(
        DiscoveredAgent.model_validate(
            {
                **row,
                "registration": registration(
                    records[UUID(str(row["source_id"]))].source,
                    str(row["external_id"]),
                    targets,
                    row["source_id"] in fresh,
                    models,
                ),
            }
        )
        for row in rows[:100]
    )
    token: Final = (
        Cursor(snapshot=snapshot, source_id=UUID(str(rows[99]["source_id"])), external_id=str(rows[99]["external_id"]))
        if len(rows) > 100
        else None
    )
    status: Final = health(tx)
    return DiscoveryInventory(
        stopped=status.stopped,
        sources=status.sources,
        rows=page,
        snapshot=snapshot,
        covered=len(fresh),
        configured=len(selected),
        count=sum(total for source, total in counts if source in fresh),
        next=base64.urlsafe_b64encode(token.model_dump_json().encode()).decode() if token else None,
    )
