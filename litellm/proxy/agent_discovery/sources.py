from datetime import datetime
from typing import Final, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from .contracts import CredentialName, DiscoverySource
from .credentials import environment
from .database import Store
from .health import DiscoverySourceHealth, source_health
from .records import Conflict, DiscoverySwitch, Quotas, Record, Transaction, Unavailable


class DiscoverySourceEdit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    revision: int = Field(ge=1)
    state: Literal["active", "paused", "retired"] | None = None
    name: str | None = None
    interval_seconds: int | None = None
    credential_name: CredentialName | None = None


def _duplicate(
    tx: Transaction, source: DiscoverySource, exclude: UUID | None = None, *, state: str = "active"
) -> Conflict | None:
    if state != "retired" and any(
        r.source_id != exclude
        and r.state != "retired"
        and (r.source.name == source.name or r.source.scope.lower() == source.scope.lower())
        for r in tx.records
    ):
        return Conflict("duplicate_source")
    return None


async def create(store: Store, source: DiscoverySource) -> DiscoverySourceHealth:
    # A credential it cannot use refuses the source. Looked up before the write lock.
    await environment(source, store.credential)
    async with store.transaction(setup=True) as tx:
        if refusal := _duplicate(tx, source):
            raise refusal
        row: Final = await tx.db.create(
            uuid4(),
            name=source.name,
            credential_name=source.credential_name,
            scope=source.scope,
            provider=source.provider,
            account=source.account,
            project=source.project,
            region=source.region,
            project_number=source.project_number,
            interval_seconds=source.interval_seconds,
            due=tx.now,
        )
        if row is None:
            raise Unavailable
        return source_health(tx, Record.from_row(row))


def _planned(tx: Transaction, source_id: UUID, patch: DiscoverySourceEdit) -> tuple[Record, DiscoverySource, str]:
    """The source as stored, and as the edit would leave it."""
    old: Final = tx.get(source_id)
    if patch.revision != old.revision:
        raise Conflict("source_changed")
    if patch.model_fields_set == {"revision"}:
        raise ValueError("empty edit")
    if "state" in patch.model_fields_set and patch.state is None:
        raise ValueError("Expected a source state")
    changes: Final = patch.model_dump(exclude={"revision", "state"}, exclude_unset=True)
    source: Final = DiscoverySource.model_validate({**old.source.model_dump(), **changes})
    return old, source, patch.state or old.state


async def edit(store: Store, source_id: UUID, patch: DiscoverySourceEdit) -> DiscoverySourceHealth:
    # Look the credential up before the write lock. The revision check below keeps the answer current.
    async with store.transaction(read=True) as tx:
        _, planned, intended = _planned(tx, source_id, patch)
    if intended == "active" or "credential_name" in patch.model_fields_set:
        await environment(planned, store.credential)
    async with store.transaction() as tx:
        old, source, state = _planned(tx, source_id, patch)
        if refusal := _duplicate(tx, source, source_id, state=state):
            raise refusal
        moved: Final = source.credential_name != old.source.credential_name
        # A rename or a new interval leaves the scan itself alone.
        if old.scan_id is not None and (moved or state != old.state):
            await tx.end(old, None)
        # What an old identity found says nothing about the new one.
        row: Final = await tx.db.edit(
            source_id,
            name=source.name,
            interval_seconds=source.interval_seconds,
            credential_name=source.credential_name,
            state=state,
            moved=moved,
            due=tx.now,
        )
        if row is None:
            raise Unavailable
        return source_health(tx, Record.from_row(row))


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
        await tx.db.set_switch(setting.model_dump_json(), store.key)
        if stopped:
            for record in tx.records:
                if record.scan_id is not None:
                    await tx.end(record, None)
        else:
            # Every source is stale until its next success, which can otherwise be a week away.
            await tx.db.schedule_all(tx.now)
        return setting


async def sync(store: Store, source_id: UUID) -> datetime:
    async with store.transaction() as tx:
        record: Final = tx.get(source_id)
        # During a check, a due later than its start asks for one more after it.
        unasked: Final = record.scan_id is not None and not record.asked_again
        queued: Final = record.model_copy(update={"due": tx.now if unasked else min(record.due, tx.now)})
        eligible: Final = Quotas.of(tx.switch, tx.records).eligible(queued)
        if eligible is None:
            raise Conflict("scanning_stopped" if tx.switch.stopped else "source_inactive")
        await tx.db.schedule(queued.due, source_id)
    return eligible
