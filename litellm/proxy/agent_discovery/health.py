from dataclasses import replace
from datetime import datetime, timedelta
from typing import Final, Literal, TypeAlias
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, TypeAdapter

from .contracts import Failure, Label, Project, Provider
from .records import Quotas, Record, Transaction

Stale: TypeAlias = Literal[
    "stopped", "paused", "retired", "never_scanned", "failed", "cancelled", "overdue", "awaiting_resume"
]


class DiscoverySourceHealth(BaseModel):
    """A source as every route returns it."""

    model_config = ConfigDict(frozen=True)
    provider: Provider
    region: Label | None = None
    project: Project | None = None
    account: str | None = None
    project_number: str | None = None
    credential_name: str
    name: str
    interval_seconds: int = 300
    source_id: UUID
    scope: str
    revision: int
    inventory_revision: int
    state: Literal["active", "paused", "retired"]
    due: datetime
    attempted: datetime | None
    successful_finish: datetime | None
    result: Literal["succeeded", "failed", "cancelled"] | None
    error: Failure | None
    eligible: datetime | None
    retry_after: datetime | None
    scanning: bool
    stale: Stale | None


class DiscoveryStatus(BaseModel):
    model_config = ConfigDict(frozen=True)
    stopped: bool
    sources: tuple[DiscoverySourceHealth, ...]


def stale(tx: Transaction, record: Record) -> Stale | None:
    if tx.switch.stopped:
        return "stopped"
    if record.state != "active":
        return record.state
    if record.result in ("failed", "cancelled"):
        return record.result
    if record.result is None or record.successful_finish is None:
        return "never_scanned"
    interval: Final = timedelta(seconds=record.source.interval_seconds)
    if tx.now >= record.successful_finish + 2 * interval:
        return "overdue"
    if tx.switch.resumed_at and record.successful_finish < TypeAdapter(AwareDatetime).validate_python(
        tx.switch.resumed_at
    ):
        return "awaiting_resume"
    return None


def _source(tx: Transaction, quotas: Quotas, record: Record) -> DiscoverySourceHealth:
    deadline: Final = quotas.deadlines.get(record.source.quota)
    # The model keeps only its own fields, so the claim and the retry counters stay inside.
    return DiscoverySourceHealth.model_validate(
        {
            **record.source.model_dump(),
            **record.model_dump(exclude={"source"}),
            "scope": record.source.scope,
            "eligible": quotas.eligible(record),
            "retry_after": deadline if deadline and deadline > tx.now else None,
            "scanning": record.scan_id is not None and tx.owns(record, record.scan_id),
            "stale": stale(tx, record),
        }
    )


def health(tx: Transaction) -> DiscoveryStatus:
    quotas: Final = Quotas.of(tx.switch, tx.records)
    return DiscoveryStatus(
        stopped=tx.switch.stopped, sources=tuple(_source(tx, quotas, record) for record in tx.records)
    )


def source_health(tx: Transaction, written: Record) -> DiscoverySourceHealth:
    """The answer for a source that this transaction has just written."""
    others: Final = tuple(record for record in tx.records if record.source_id != written.source_id)
    view: Final = replace(tx, records=(*others, written))
    return _source(view, Quotas.of(view.switch, view.records), written)
