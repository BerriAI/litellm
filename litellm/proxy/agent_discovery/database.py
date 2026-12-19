import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from uuid import UUID

import psycopg
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from typing_extensions import Self

from .contracts import DiscoverySource

if sys.version_info >= (3, 11):
    pass
else:
    pass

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
