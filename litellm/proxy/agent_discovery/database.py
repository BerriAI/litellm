import asyncio
import sys
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
from typing_extensions import Self

from .contracts import DiscoverySource

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout

Connection: TypeAlias = psycopg.AsyncConnection[dict[str, object]]


class Unavailable(Exception):
    pass


class Unconfigured(Unavailable):
    pass


class Conflict(Exception):
    pass


class DiscoverySwitch(BaseModel):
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


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    source: DiscoverySource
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
    crashes: int = Field(ge=0)
    failures: int = Field(ge=0)
    resolved_by: str | None
    resolved_at: datetime | None

    @classmethod
    def from_row(cls, row: Mapping[str, object]) -> Self:
        source: Final = {name: row[name] for name in DiscoverySource.model_fields}
        return cls.model_validate({**row, "source": source})

    def public(self) -> Mapping[str, object]:
        return {**self.source.model_dump(), **self.model_dump(exclude={"source"})}


@dataclass(frozen=True, slots=True)
class Transaction:
    db: Connection
    installation: UUID
    switch: DiscoverySwitch
    now: datetime
    records: tuple[Record, ...]
    _by_id: Mapping[UUID, Record] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", MappingProxyType({record.source_id: record for record in self.records}))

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
    connection: Callable[[], tuple[str, str | None]]
    installation: UUID
    slots: asyncio.Semaphore
    identities: Mapping[str, str]

    @property
    def key(self) -> str:
        return f"resource_discovery:{self.installation}"

    @asynccontextmanager
    async def transaction(self, *, read: bool = False, setup: bool = False) -> AsyncGenerator[Transaction, None]:
        # wait_for can swallow a cancellation on Python 3.10.
        async with timeout(2):
            await self.slots.acquire()
        try:
            dsn, schema = self.connection()
            # Notice a silent network loss in about ten seconds instead of the kernel's default of minutes.
            async with await Connection.connect(
                dsn,
                connect_timeout=2,
                row_factory=dict_row,
                keepalives_idle=5,
                keepalives_interval=2,
                keepalives_count=3,
                tcp_user_timeout=10_000,
            ) as db:
                # A pooler can accept the login and then stall the first statement.
                async with timeout(10):
                    result: Final = await self._begin(db, schema, read=read, setup=setup)
                if isinstance(result, Unavailable):
                    raise result
                yield result
        finally:
            self.slots.release()

    async def _begin(self, db: Connection, schema: str | None, *, read: bool, setup: bool) -> Transaction | Unavailable:
        # Writers must see the previous lock holder's commit, whatever the database's default.
        await db.execute(
            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
            if read
            else "SET TRANSACTION ISOLATION LEVEL READ COMMITTED"
        )
        await db.execute("SET LOCAL lock_timeout='2s'")
        await db.execute("SET LOCAL statement_timeout='10s'")
        # A lock holder that vanishes must not block Stop on the other replicas.
        await db.execute("SET LOCAL idle_in_transaction_session_timeout='15s'")
        await db.execute("SET LOCAL TIME ZONE 'UTC'")
        if schema:
            await db.execute("SELECT set_config('search_path',quote_ident(%s),true)", (schema,))
        return await self._load(db, read=read, setup=setup)

    async def _load(self, db: Connection, *, read: bool, setup: bool) -> Transaction | Unavailable:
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
        await db.execute(
            """SELECT source_id,resource_type,external_id,name,version,first_seen,last_seen,missing_since
            FROM "LiteLLM_ResourceDiscoveryInventory" LIMIT 0"""
        )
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
            marker: Final = await db.execute('SELECT 1 FROM "LiteLLM_Config" WHERE param_name=%s', (initialized,))
            if sources or await marker.fetchone():
                return Unavailable()
            if not read:
                return Unconfigured()
        try:
            switch: Final = (
                DiscoverySwitch.model_validate(setting["param_value"]) if setting else DiscoverySwitch(stopped=False)
            )
            records: Final = tuple(Record.from_row(r) for r in sources)
        except (ValidationError, KeyError):
            return Unavailable()
        if any((r.scan_id is None) != (r.expires is None) or (r.scan_id and r.scan_id != r.pending) for r in records):
            return Unavailable()
        if any(r.source.scope != raw["scope"] or r.source.quota != raw["quota"] for r, raw in zip(records, sources)):
            return Unavailable()
        clock: Final = await (await db.execute("SELECT clock_timestamp() AS now")).fetchone()
        if not clock or not isinstance(clock["now"], datetime):
            return Unavailable()
        return Transaction(db, self.installation, switch, clock["now"], records)
