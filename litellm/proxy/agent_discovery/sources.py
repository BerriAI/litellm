from typing import Final, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from .contracts import DiscoverySource, Name
from .database import Conflict, Record, Store, Transaction, Unavailable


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
