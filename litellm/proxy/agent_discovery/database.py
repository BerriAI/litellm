import asyncio
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from importlib import import_module
from typing import Final, Literal, TypeAlias
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from pydantic import AwareDatetime, BaseModel, ConfigDict, TypeAdapter, ValidationError, model_validator
from typing_extensions import Self

from .contracts import Source

Connection: TypeAlias = psycopg.AsyncConnection[dict[str, object]]


class Unavailable(Exception):
    pass


class Unconfigured(Unavailable):
    pass


class Conflict(Exception):
    pass


class Switch(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    stopped: bool
    actor: str | None = None
    stopped_at: str | None = None
    resumed_at: str | None = None

    @model_validator(mode="after")
    def validate_stop_time(self) -> Self:
        for stamp, expected in ((self.stopped_at, True), (self.resumed_at, False)):
            if stamp is None:
                continue
            if self.stopped != expected or "T" not in stamp:
                raise ValueError("Invalid discovery stop time")
            TypeAdapter(AwareDatetime).validate_python(stamp)
        return self


class Record(Source):
    model_config = ConfigDict(extra="ignore")
    source_id: UUID
    installation_id: UUID
    revision: int
    inventory_revision: int
    state: Literal["active", "paused", "retired"]
    due: datetime
    attempted: datetime | None
    retry_after: datetime | None
    successful_start: datetime | None
    successful_finish: datetime | None
    sync_requested: datetime | None
    result: Literal["succeeded", "failed", "cancelled"] | None
    error: str | None
    scan_id: UUID | None
    pending: UUID | None
    expires: datetime | None
    crashes: int
    failures: int
    resolved_by: str | None
    resolved_at: datetime | None

    def source(self) -> Source:
        return Source.model_validate(self.model_dump(include=set(Source.model_fields)))


@dataclass(frozen=True, slots=True)
class Transaction:
    db: Connection
    installation: UUID
    switch: Switch
    now: datetime
    records: tuple[Record, ...]
    _by_id: Mapping[UUID, Record] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", {record.source_id: record for record in self.records})

    def get(self, source_id: UUID) -> Record:
        return self._by_id[source_id]

    def owns(self, record: Record, scan_id: UUID) -> bool:
        if self._by_id.get(record.source_id) is not record:
            return False
        return (
            not self.switch.stopped
            and record.state == "active"
            and record.scan_id == scan_id
            and record.expires is not None
            and record.expires > self.now
        )


@dataclass(frozen=True, slots=True)
class Store:
    dsn: str
    installation: UUID
    slots: asyncio.Semaphore
    identities: Mapping[str, str]
    schema: str | None = None

    @property
    def key(self) -> str:
        return f"resource_discovery:{self.installation}"

    @asynccontextmanager
    async def transaction(self, *, read: bool = False, setup: bool = False) -> AsyncGenerator[Transaction, None]:
        await asyncio.wait_for(self.slots.acquire(), 2)
        try:
            async with await Connection.connect(self.dsn, connect_timeout=2, row_factory=dict_row) as db:
                if read:
                    await db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                await db.execute("SET LOCAL lock_timeout='2s'")
                await db.execute("SET LOCAL statement_timeout='10s'")
                await db.execute("SET LOCAL TIME ZONE 'UTC'")
                if self.schema:
                    await db.execute("SELECT set_config('search_path',quote_ident(%s),true)", (self.schema,))
                # A schema push can finish while index repair is waiting for another replica.
                recovery: Final = import_module("litellm_proxy_extras.migration_recovery")
                ready_sql: Final = TypeAdapter(str).validate_python(
                    getattr(recovery, "READY_DISCOVERY_INDEXES_SQL", None)
                )

                indexes: Final = await db.execute(ready_sql.encode())
                if await indexes.fetchone() is None:
                    raise Unavailable
                # Keep proof of setup even when there are no sources and the switch is lost.
                initialized: Final = self.key + ":initialized"
                if setup:
                    await db.execute(
                        """WITH first_setup AS (
                      INSERT INTO "LiteLLM_Config"(param_name) VALUES (%s)
                      ON CONFLICT DO NOTHING RETURNING param_name
                    )
                    INSERT INTO "LiteLLM_Config"(param_name,param_value)
                      SELECT %s,'{"stopped":false}'::jsonb FROM first_setup WHERE NOT EXISTS
                      (SELECT FROM "LiteLLM_ResourceDiscoverySource" WHERE installation_id=%s)
                      ON CONFLICT DO NOTHING""",
                        (initialized, self.key, self.installation),
                    )
                setting: Final = await (
                    await db.execute(
                        'SELECT param_value FROM "LiteLLM_Config" WHERE param_name=%s'
                        if read
                        else 'SELECT param_value FROM "LiteLLM_Config" WHERE param_name=%s FOR UPDATE',
                        (self.key,),
                    )
                ).fetchone()
                sources: Final = await (
                    await db.execute(
                        """SELECT * FROM "LiteLLM_ResourceDiscoverySource" WHERE installation_id=%s
                       AND resource_type='agent' ORDER BY source_id"""
                        if read
                        else """SELECT * FROM "LiteLLM_ResourceDiscoverySource" WHERE installation_id=%s
                       AND resource_type='agent' ORDER BY source_id FOR UPDATE""",
                        (self.installation,),
                    )
                ).fetchall()
                if not setting:
                    marker: Final = await db.execute(
                        'SELECT 1 FROM "LiteLLM_Config" WHERE param_name=%s', (initialized,)
                    )
                    if sources or await marker.fetchone():
                        raise Unavailable
                    if not read:
                        raise Unconfigured
                try:
                    switch: Final = Switch.model_validate(setting["param_value"]) if setting else Switch(stopped=False)
                    records: Final = tuple(Record.model_validate(r) for r in sources)
                except ValidationError as error:
                    raise Unavailable from error
                if any(
                    (r.scan_id is None) != (r.expires is None) or (r.scan_id and r.scan_id != r.pending)
                    for r in records
                ):
                    raise Unavailable
                if any(r.scope != raw["scope"] or r.quota != raw["quota"] for r, raw in zip(records, sources)):
                    raise Unavailable
                clock: Final = await (await db.execute("SELECT clock_timestamp() AS now")).fetchone()
                if not clock or not isinstance(clock["now"], datetime):
                    raise Unavailable
                yield Transaction(db, self.installation, switch, clock["now"], records)
        finally:
            self.slots.release()
