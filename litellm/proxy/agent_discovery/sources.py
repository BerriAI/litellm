from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from types import MappingProxyType
from typing import Final, Literal
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from .contracts import DiscoverySource, Name
from .database import Conflict, DiscoverySwitch, Record, Store, Transaction, Unavailable


class DiscoverySourceEdit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    revision: int = Field(ge=1)
    state: Literal["active", "paused", "retired"] | None = None
    name: str | None = None
    interval_seconds: int | None = None
    identity_ref: Name | None = None


def _check(
    store: Store,
    tx: Transaction,
    source: DiscoverySource,
    exclude: UUID | None = None,
    *,
    state: str = "active",
    identity_changed: bool = False,
) -> ValueError | Conflict | None:
    if (state == "active" or identity_changed) and store.identities.get(source.identity_ref) != source.provider:
        return ValueError("Unknown identity")
    if state != "retired" and any(
        r.source_id != exclude
        and r.state != "retired"
        and (r.source.name == source.name or r.source.scope.lower() == source.scope.lower())
        for r in tx.records
    ):
        return Conflict("Duplicate name or scope")
    return None


async def create(store: Store, source: DiscoverySource) -> Record:
    async with store.transaction(setup=True) as tx:
        if refusal := _check(store, tx, source):
            raise refusal
        row: Final = await (
            await tx.db.execute(
                """
            INSERT INTO "LiteLLM_ResourceDiscoverySource"
            (source_id,installation_id,name,identity_ref,scope,quota,provider,resource_type,account,project,region,
             project_number,interval_seconds,due)
            VALUES (%s,%s,%s,%s,%s,%s,%s,'agent',%s,%s,%s,%s,%s,%s) RETURNING *
        """,
                (
                    uuid4(),
                    store.installation,
                    source.name,
                    source.identity_ref,
                    source.scope,
                    source.quota,
                    source.provider,
                    source.account,
                    source.project,
                    source.region,
                    source.project_number,
                    source.interval_seconds,
                    tx.now,
                ),
            )
        ).fetchone()
        if row is None:
            raise Unavailable
        return Record.from_row(row)


async def edit(store: Store, source_id: UUID, patch: DiscoverySourceEdit) -> Record:
    async with store.transaction() as tx:
        old: Final = tx.get(source_id)
        if patch.revision != old.revision:
            raise Conflict("Source changed")
        if patch.model_fields_set == {"revision"}:
            raise ValueError("empty edit")
        if "state" in patch.model_fields_set and patch.state is None:
            raise ValueError("Expected a source state")
        changes: Final = patch.model_dump(exclude={"revision", "state"}, exclude_unset=True)
        source: Final = DiscoverySource.model_validate({**old.source.model_dump(), **changes})
        state: Final = patch.state or old.state
        if refusal := _check(store, tx, source, source_id, state=state, identity_changed="identity_ref" in changes):
            raise refusal
        row: Final = await (
            await tx.db.execute(
                """
            UPDATE "LiteLLM_ResourceDiscoverySource" SET name=%s,interval_seconds=%s,identity_ref=%s,
            state=%s,revision=revision+1,scan_id=NULL,expires=NULL,sync_requested=NULL,
            result='cancelled',error=NULL,due=%s,crashes=0 WHERE source_id=%s RETURNING *
        """,
                (source.name, source.interval_seconds, source.identity_ref, state, tx.now, source_id),
            )
        ).fetchone()
        if row is None:
            raise Unavailable
        return Record.from_row(row)


async def stop(store: Store, stopped: bool, actor: str) -> DiscoverySwitch:
    async with store.transaction(setup=True) as tx:
        if stopped == tx.switch.stopped:
            return tx.switch
        setting: Final = DiscoverySwitch(
            stopped=stopped,
            actor=actor,
            stopped_at=tx.now.isoformat() if stopped else None,
            resumed_at=None if stopped else tx.now.isoformat(),
        )
        await tx.db.execute(
            'UPDATE "LiteLLM_Config" SET param_value=%s WHERE param_name=%s', (Jsonb(setting.model_dump()), store.key)
        )
        if stopped:
            await tx.db.execute(
                """UPDATE "LiteLLM_ResourceDiscoverySource"
              SET result=CASE WHEN scan_id IS NOT NULL OR sync_requested IS NOT NULL
                  THEN 'cancelled' ELSE result END,
                  error=CASE WHEN scan_id IS NULL AND sync_requested IS NULL THEN error END,
                  scan_id=NULL,expires=NULL,sync_requested=NULL
              WHERE installation_id=%s AND resource_type='agent'""",
                (store.installation,),
            )
        else:
            # Every source is stale until its next success, which can otherwise be a week away.
            await tx.db.execute(
                """UPDATE "LiteLLM_ResourceDiscoverySource" SET due=%s
              WHERE installation_id=%s AND resource_type='agent' AND due>%s""",
                (tx.now, store.installation, tx.now),
            )
        return setting


async def resolve(store: Store, source_id: UUID, pending: UUID, actor: str) -> None:
    async with store.transaction() as tx:
        record: Final = tx.get(source_id)
        if record.pending != pending or tx.owns(record, pending):
            raise Conflict("Pending response changed or scan still running")
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET pending=NULL,resolved_at=%s,resolved_by=%s,scan_id=NULL,expires=NULL,
                result='cancelled',error=NULL WHERE source_id=%s""",
            (tx.now, actor, source_id),
        )


@dataclass(frozen=True, slots=True)
class Quotas:
    """Index the shared reservations and longest retry deadlines once per transaction."""

    stopped: bool
    pending: frozenset[str]
    unknown: frozenset[str]
    deadlines: Mapping[str, datetime]

    @classmethod
    def from_transaction(cls, tx: Transaction) -> "Quotas":
        # Keep the greatest deadline per quota, even when it just expired, to preserve scheduling order.
        waits: Final = sorted((r.source.quota, r.retry_after) for r in tx.records if r.retry_after is not None)
        groups: Final = groupby(waits, key=lambda pair: pair[0])
        return cls(
            tx.switch.stopped,
            frozenset(r.source.quota for r in tx.records if r.pending),
            frozenset(r.source.quota for r in tx.records if r.pending and not tx.owns(r, r.pending)),
            MappingProxyType({quota: max(deadline for _, deadline in group) for quota, group in groups}),
        )

    def eligible(self, record: Record) -> datetime | None:
        if self.stopped or record.state != "active" or record.source.quota in self.pending:
            return None
        due: Final = min(record.due, record.sync_requested or record.due)
        return max(due, self.deadlines.get(record.source.quota, due))


async def sync(store: Store, source_id: UUID) -> datetime:
    async with store.transaction() as tx:
        record: Final = tx.get(source_id)
        if tx.switch.stopped or record.state != "active":
            raise Conflict("Stopped or inactive")
        quotas: Final = Quotas.from_transaction(tx)
        if record.source.quota in quotas.unknown:
            raise Conflict("Provider wait unknown")
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
          SET sync_requested=COALESCE(sync_requested,%s) WHERE source_id=%s""",
            (tx.now, source_id),
        )
    requested: Final = record.sync_requested or tx.now
    return max(requested, quotas.deadlines.get(record.source.quota, requested))
