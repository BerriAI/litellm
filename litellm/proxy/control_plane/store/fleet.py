from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from itertools import groupby
from typing import Final, Generic, Protocol, TypeVar

from pydantic import BaseModel
from sqlalchemy import Column, ColumnElement, RowMapping, Select, Table, Text, exists, literal_column, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from litellm.proxy.control_plane.store.postgres import PostgresTransaction


class Target(Protocol):
    @property
    def dataplane_id(self) -> str: ...
    @property
    def dataplane_url(self) -> str: ...
    @property
    def regional_id(self) -> str: ...


class Mapped(Target, Protocol):
    @property
    def fleet_id(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def revision(self) -> str: ...
    @property
    def desired(self) -> BaseModel | None: ...
    @property
    def managed(self) -> bool: ...
    @property
    def applied_revision(self) -> str | None: ...
    @property
    def attempted_revision(self) -> str | None: ...
    @property
    def last_error(self) -> str | None: ...
    @property
    def unreachable(self) -> bool: ...
    @property
    def updated_by(self) -> str: ...


class TargetKey(BaseModel, frozen=True):
    fleet_id: str
    dataplane_id: str


MappedT = TypeVar("MappedT", bound=Mapped)


@dataclass(frozen=True, slots=True)
class FleetTable(Generic[MappedT]):
    resources: Table
    targets: Table
    link: Column[str]
    regional_id: Column[str]
    query: Select[tuple[object, ...]]
    parse: Callable[[RowMapping], MappedT]
    managed: ColumnElement[bool]
    reset: Mapping[str, object] = field(default_factory=dict[str, object])

    @property
    def planned(self) -> ColumnElement[bool]:
        return self.managed & self.resources.c.desired.is_not(None)

    async def mappings(self, connection: AsyncConnection, fleet_id: str) -> tuple[MappedT, ...]:
        result: Final = await connection.execute(
            self.query.where(self.resources.c.id == fleet_id).order_by(self.targets.c.dataplane_id)
        )
        return tuple(self.parse(row) for row in result.mappings())

    async def resources_managed(self, connection: AsyncConnection) -> tuple[tuple[MappedT, ...], ...]:
        result: Final = await connection.execute(
            self.query.where(self.managed).order_by(self.resources.c.id, self.targets.c.dataplane_id)
        )
        groups: Final = groupby((self.parse(row) for row in result.mappings()), key=lambda row: row.fleet_id)
        return tuple(tuple(group) for _, group in groups)

    async def owner(self, connection: AsyncConnection, target: Target) -> str | None:
        return await connection.scalar(
            select(self.link).where(
                self.targets.c.dataplane_id == target.dataplane_id, self.regional_id == target.regional_id
            )
        )

    async def refresh_url(self, connection: AsyncConnection, fleet_id: str, target: Target) -> None:
        await connection.execute(
            self.targets.update()
            .where(
                self.link == fleet_id,
                self.targets.c.dataplane_id == target.dataplane_id,
                self.regional_id == target.regional_id,
            )
            .values(
                dataplane_url=target.dataplane_url,
                applied_revision=None,
                attempted_revision=None,
                last_error=None,
                unreachable=False,
                **self.reset,
            )
        )

    async def record_attempt(
        self, connection: AsyncConnection, target: Mapped, error: str | None, *, unreachable: bool
    ) -> None:
        await connection.execute(
            self.targets.update()
            .where(
                self.link == target.fleet_id,
                self.targets.c.dataplane_id == target.dataplane_id,
                exists().where(self.resources.c.id == target.fleet_id, self.resources.c.revision == target.revision),
            )
            .values(
                applied_revision=target.revision if error is None else target.applied_revision,
                attempted_revision=target.revision,
                last_error=error,
                unreachable=unreachable,
            )
        )

    async def pending(self, engine: AsyncEngine) -> tuple[TargetKey, ...]:
        async with engine.connect() as connection:
            rows: Final = await connection.execute(
                select(self.link, self.targets.c.dataplane_id)
                .select_from(self.resources.join(self.targets))
                .where(self.planned)
                .order_by(
                    self.targets.c.applied_revision.is_distinct_from(self.resources.c.revision).desc(),
                    self.link,
                    self.targets.c.dataplane_id,
                )
            )
            return tuple(TargetKey(fleet_id=fleet_id, dataplane_id=dataplane_id) for fleet_id, dataplane_id in rows)

    @asynccontextmanager
    async def claim(
        self, engine: AsyncEngine, key: TargetKey
    ) -> AsyncGenerator[tuple[PostgresTransaction, MappedT, str] | None]:
        async with engine.begin() as connection:
            # Pin the desired revision before claiming the target, while allowing sibling targets to reconcile.
            parent: Final = await connection.scalar(
                select(self.resources.c.id)
                .where(self.resources.c.id == key.fleet_id)
                .with_for_update(read=True, skip_locked=True)
            )
            if parent is None:
                yield None
                return
            result: Final = await connection.execute(
                self.query.add_columns(literal_column(f"{self.targets.name}.xmin::text", Text()).label("row_version"))
                .where(
                    self.planned, self.resources.c.id == key.fleet_id, self.targets.c.dataplane_id == key.dataplane_id
                )
                .with_for_update(of=self.targets, skip_locked=True)
            )
            row: Final = result.mappings().one_or_none()
            yield (
                (PostgresTransaction(connection), self.parse(row), str(row["row_version"])) if row is not None else None
            )
