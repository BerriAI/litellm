from datetime import datetime
from typing import Final, Literal
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from .contracts import Name, Source
from .database import Conflict, Record, Store, Switch, Transaction


class Edit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    revision: int = Field(ge=1)
    state: Literal["active", "paused", "retired"] | None = None
    name: str | None = None
    interval_seconds: int | None = None
    identity_ref: Name | None = None


def _check(
    store: Store,
    tx: Transaction,
    source: Source,
    exclude: UUID | None = None,
    *,
    state: str = "active",
    identity_changed: bool = False,
) -> None:
    if (state == "active" or identity_changed) and store.identities.get(source.identity_ref) != source.provider:
        raise ValueError("Unknown identity")
    if state != "retired" and any(
        r.source_id != exclude and r.state != "retired" and (r.name == source.name or r.scope == source.scope)
        for r in tx.records
    ):
        raise Conflict("Duplicate name or scope")


async def create(store: Store, source: Source) -> Record:
    async with store.transaction(setup=True) as tx:
        _check(store, tx, source)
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
        return Record.model_validate(row)


async def edit(store: Store, source_id: UUID, patch: Edit) -> Record:
    async with store.transaction() as tx:
        old: Final = tx.get(source_id)
        if patch.revision != old.revision:
            raise Conflict("Source changed")
        if patch.model_fields_set == {"revision"}:
            raise ValueError("empty edit")
        if "state" in patch.model_fields_set and patch.state is None:
            raise ValueError("Expected a source state")
        changes: Final = patch.model_dump(exclude={"revision", "state"}, exclude_unset=True)
        source: Final = Source.model_validate({**old.source().model_dump(), **changes})
        state: Final = patch.state or old.state
        _check(store, tx, source, source_id, state=state, identity_changed="identity_ref" in changes)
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
        return Record.model_validate(row)


async def stop(store: Store, stopped: bool, actor: str) -> Switch:
    async with store.transaction(setup=True) as tx:
        if stopped == tx.switch.stopped:
            return tx.switch
        setting: Final = Switch(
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


class Quotas:
    """Index the shared reservations and longest retry deadlines once per transaction."""

    def __init__(self, tx: Transaction) -> None:
        self.stopped = tx.switch.stopped
        self.pending = {r.quota for r in tx.records if r.pending}
        self.unknown = {r.quota for r in tx.records if r.pending and not tx.owns(r, r.pending)}
        self.deadlines = dict[str, datetime]()
        for record in tx.records:
            deadline = record.retry_after
            # A released quota became eligible at expiry, even when its sources were due earlier.
            if deadline:
                self.deadlines[record.quota] = max(deadline, self.deadlines.get(record.quota, deadline))

    def eligible(self, record: Record) -> datetime | None:
        if self.stopped or record.state != "active" or record.quota in self.pending:
            return None
        due: Final = min(record.due, record.sync_requested or record.due)
        return max(due, self.deadlines.get(record.quota, due))


async def sync(store: Store, source_id: UUID) -> datetime:
    async with store.transaction() as tx:
        record: Final = tx.get(source_id)
        if tx.switch.stopped or record.state != "active":
            raise Conflict("Stopped or inactive")
        quotas: Final = Quotas(tx)
        if record.quota in quotas.unknown:
            raise Conflict("Provider wait unknown")
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
          SET sync_requested=COALESCE(sync_requested,%s) WHERE source_id=%s""",
            (tx.now, source_id),
        )
    requested: Final = record.sync_requested or tx.now
    return max(requested, quotas.deadlines.get(record.quota, requested))
