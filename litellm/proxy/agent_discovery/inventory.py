import base64
import hashlib
import json
from collections.abc import Mapping
from datetime import timedelta
from typing import Final
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

from .database import Conflict, Record, Transaction
from .registration import Targets, registration, registrations
from .sources import Quotas


class Cursor(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    snapshot: str
    source_id: UUID
    external_id: str = Field(pattern=r"^[^\x00]*$")


def stale(tx: Transaction, record: Record) -> str | None:
    if tx.switch.stopped:
        return "Stopped"
    if record.state != "active":
        return record.state
    if record.pending and not tx.owns(record, record.pending):
        return "Provider wait unknown"
    if record.result == "failed":
        return record.error or record.result
    if record.result != "succeeded":
        return record.result or "Pending first scan"
    if record.successful_start is None or record.successful_finish is None:
        return "Pending first scan"
    interval: Final = timedelta(seconds=record.source.interval_seconds)
    if tx.now >= max(record.successful_start + interval, record.successful_finish) + interval:
        return "Overdue"
    if tx.switch.resumed_at and record.successful_start < TypeAdapter(AwareDatetime).validate_python(
        tx.switch.resumed_at
    ):
        return "Awaiting scan after Resume"
    return None


def health(tx: Transaction) -> Mapping[str, object]:
    quotas: Final = Quotas.from_transaction(tx)
    return {
        "stopped": tx.switch.stopped,
        "sources": [
            {
                **r.public(),
                "scope": r.source.scope,
                "quota_deadline": deadline
                if (deadline := quotas.deadlines.get(r.source.quota)) and deadline > tx.now
                else None,
                "scanning": r.scan_id is not None and tx.owns(r, r.scan_id),
                "stale": stale(tx, r),
                "eligible": quotas.eligible(r),
                "unknown_wait": r.source.quota in quotas.unknown,
            }
            for r in tx.records
        ],
    }


async def inventory(tx: Transaction, source_id: UUID | None, missing: bool, cursor: str | None) -> Mapping[str, object]:
    selected: Final = (tx.get(source_id),) if source_id else tuple(r for r in tx.records if r.state != "retired")
    records: Final = {r.source_id: r for r in selected}
    versions: Final = [(str(r.source_id), r.inventory_revision) for r in selected]
    fingerprint: Final = json.dumps([str(tx.installation), str(source_id), "agent", missing, versions])
    snapshot: Final = hashlib.sha256(fingerprint.encode()).hexdigest()
    after: Final = (
        Cursor.model_validate_json(base64.b64decode(cursor, altchars=b"-_", validate=True)) if cursor else None
    )
    if after and after.snapshot != snapshot:
        raise Conflict("Inventory changed. Refresh to continue.")
    ids: Final = list(records)
    rows: Final = await (
        await tx.db.execute(
            """SELECT * FROM "LiteLLM_ResourceDiscoveryInventory"
        WHERE source_id=ANY(%s::uuid[]) AND resource_type='agent' AND (missing_since IS NOT NULL)=%s
        AND (%s::uuid IS NULL OR (source_id,external_id)>(%s::uuid,%s::text))
        ORDER BY source_id,external_id LIMIT 26""",
            (
                ids,
                missing,
                after.source_id if after else None,
                after.source_id if after else None,
                after.external_id if after else None,
            ),
        )
    ).fetchall()
    counts: Final = await (
        await tx.db.execute(
            """SELECT source_id,count(*) AS total
        FROM "LiteLLM_ResourceDiscoveryInventory" WHERE source_id=ANY(%s::uuid[])
        AND resource_type='agent' AND (missing_since IS NOT NULL)=%s GROUP BY source_id""",
            (ids, missing),
        )
    ).fetchall()
    fresh: Final = frozenset(r.source_id for r in selected if not stale(tx, r))
    targets: Final[Targets | None] = await registrations(tx.db) if rows else {}
    page: Final = [
        {
            **row,
            "registration": registration(
                records[UUID(str(row["source_id"]))].source, str(row["external_id"]), targets, row["source_id"] in fresh
            ),
        }
        for row in rows[:25]
    ]
    token: Final = (
        Cursor(snapshot=snapshot, source_id=UUID(str(rows[24]["source_id"])), external_id=str(rows[24]["external_id"]))
        if len(rows) > 25
        else None
    )
    return {
        **health(tx),
        "rows": page,
        "snapshot": snapshot,
        "covered": len(fresh),
        "configured": len(selected),
        "count": sum(int(str(r["total"])) for r in counts if r["source_id"] in fresh),
        "next": base64.urlsafe_b64encode(token.model_dump_json().encode()).decode() if token else None,
    }
