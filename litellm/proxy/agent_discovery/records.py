from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import groupby
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from uuid import UUID

import psycopg
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from typing_extensions import Self

from .contracts import UNKNOWN_WAIT, Agent, DiscoverySource, Failed, Failure

Connection: TypeAlias = psycopg.AsyncConnection[dict[str, object]]


Result: TypeAlias = tuple[Agent, ...] | Failed


ConflictCode: TypeAlias = Literal[
    "duplicate_source", "source_changed", "scanning_stopped", "source_inactive", "inventory_changed"
]


class Unavailable(Exception):
    pass


class Unconfigured(Unavailable):
    pass


class Conflict(Exception):
    def __init__(self, code: ConflictCode) -> None:
        super().__init__(code)
        self.code: Final = code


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
    revision: int
    inventory_revision: int
    state: Literal["active", "paused", "retired"]
    due: datetime
    attempted: datetime | None
    retry_after: datetime | None
    successful_finish: datetime | None
    result: Literal["succeeded", "failed", "cancelled"] | None
    error: Failure | None
    scan_id: UUID | None
    expires: datetime | None
    crashes: int = Field(ge=0)
    failures: int = Field(ge=0)

    @classmethod
    def from_row(cls, row: Mapping[str, object]) -> Self:
        source: Final = {name: row[name] for name in DiscoverySource.model_fields}
        return cls.model_validate({**row, "source": source})

    @property
    def asked_again(self) -> bool:
        """A claim has due <= attempted. A later due means a sync asked for one more check after it."""
        return self.attempted is not None and self.due > self.attempted


@dataclass(frozen=True, slots=True)
class Quotas:
    """The longest retry deadline of each quota, and when each record may next be scanned."""

    stopped: bool
    deadlines: Mapping[str, datetime]

    @classmethod
    def of(cls, switch: DiscoverySwitch, records: tuple[Record, ...]) -> Self:
        waits: Final = sorted((r.source.quota, r.retry_after) for r in records if r.retry_after is not None)
        groups: Final = groupby(waits, key=lambda pair: pair[0])
        return cls(
            switch.stopped,
            MappingProxyType({quota: max(deadline for _, deadline in group) for quota, group in groups}),
        )

    def eligible(self, record: Record) -> datetime | None:
        if self.stopped or record.state != "active":
            return None
        return max(record.due, self.deadlines.get(record.source.quota, record.due))


@dataclass(frozen=True, slots=True)
class Transaction:
    db: Connection
    switch: DiscoverySwitch
    now: datetime
    records: tuple[Record, ...]
    _by_id: Mapping[UUID, Record] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", MappingProxyType({record.source_id: record for record in self.records}))

    def get(self, source_id: UUID) -> Record:
        return self._by_id[source_id]

    def find(self, source_id: UUID) -> Record | None:
        """For a scan in flight, whose source can leave this view while it runs."""
        return self._by_id.get(source_id)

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

    async def held(self) -> Record | None:
        """The source that holds the claim, of any resource type, expired or not."""
        row: Final = await (
            await self.db.execute('SELECT * FROM "LiteLLM_ResourceDiscoverySource" WHERE scan_id IS NOT NULL')
        ).fetchone()
        return Record.from_row(row) if row else None

    def _ending(self, record: Record, result: Result | None) -> tuple[str, datetime, int, int]:
        """The outcome, next due time, failures and crashes in a row that an ended claim leaves."""
        if result is None:
            return "cancelled", self.now, record.failures, record.crashes
        interval: Final = record.source.interval_seconds
        scheduled: Final = (record.attempted or self.now) + timedelta(seconds=interval)
        if not isinstance(result, Failed):
            return "succeeded", scheduled, 0, 0
        backoff: Final = self.now + timedelta(seconds=min(interval, 60 << record.failures))
        due: Final = scheduled if result.failure in ("denied", "invalid", "scope") else backoff
        crashes: Final = record.crashes + 1 if result.failure == "crash" else 0
        return "failed", due, record.failures + 1, crashes

    async def end(self, record: Record, result: Result | None) -> None:
        """End the record's claim with its scan's result, or None for a cancelled scan. Nothing else ends a claim.

        A result that pauses the source moves its revision, so that an edit begun before the pause is refused.
        """
        failed: Final = result if isinstance(result, Failed) else None
        failure: Final = failed.failure if failed else None
        wait: Final = UNKNOWN_WAIT if result is None else failed.wait if failed else 0
        outcome, due, failures, crashes = self._ending(record, result)
        succeeded: Final = outcome == "succeeded"
        pause: Final = failure == "limit" or (failure == "crash" and crashes >= 3)
        await self.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET scan_id=NULL,expires=NULL,result=%s,error=%s,due=%s,failures=%s,crashes=%s,
                retry_after=greatest(retry_after,%s),state=CASE WHEN %s THEN 'paused' ELSE state END,
                revision=revision+CASE WHEN %s AND state<>'paused' THEN 1 ELSE 0 END,
                successful_finish=CASE WHEN %s THEN clock_timestamp() ELSE successful_finish END
            WHERE source_id=%s""",
            (
                outcome,
                failure,
                min(due, record.due) if record.asked_again else due,
                failures,
                crashes,
                self.now + timedelta(seconds=wait) if wait else None,
                pause,
                pause,
                succeeded,
                record.source_id,
            ),
        )
