from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from itertools import groupby
from typing import Final

from pydantic import BaseModel
from sqlalchemy import Text, literal_column, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from litellm.proxy.control_plane.store.postgres import PostgresTransaction
from litellm.proxy.control_plane.store.schema import fleet_key_dataplanes as targets
from litellm.proxy.control_plane.store.schema import fleet_keys as keys
from litellm.types.proxy.control_plane.fleet_keys import FleetKeyLimits


class KeyTarget(BaseModel, frozen=True):
    dataplane_id: str
    dataplane_url: str
    key_id: str


class TargetKey(BaseModel, frozen=True):
    fleet_key_id: str
    dataplane_id: str


class MappedKey(KeyTarget, TargetKey, frozen=True):
    key_alias: str
    revision: str
    desired: FleetKeyLimits | None
    updated_by: str
    managed: bool
    applied_revision: str | None
    attempted_revision: str | None
    last_error: str | None
    unreachable: bool


_JOIN: Final = keys.join(targets)
_SELECT: Final = select(keys.c.key_alias, keys.c.revision, keys.c.desired, keys.c.updated_by, *targets.c).select_from(
    _JOIN
)
_PLANNED: Final = targets.c.managed.is_(True) & keys.c.desired.is_not(None)


async def mappings(connection: AsyncConnection, fleet_key_id: str) -> tuple[MappedKey, ...]:
    result: Final = await connection.execute(_SELECT.where(keys.c.id == fleet_key_id).order_by(targets.c.dataplane_id))
    return tuple(MappedKey.model_validate(row) for row in result.mappings())


async def resources(connection: AsyncConnection) -> tuple[tuple[MappedKey, ...], ...]:
    result: Final = await connection.execute(
        _SELECT.where(targets.c.managed.is_(True)).order_by(keys.c.id, targets.c.dataplane_id)
    )
    mapped: Final = (MappedKey.model_validate(row) for row in result.mappings())
    groups: Final = groupby(mapped, key=lambda row: row.fleet_key_id)
    return tuple(tuple(group) for _, group in groups)


async def owner(connection: AsyncConnection, target: KeyTarget) -> str | None:
    return await connection.scalar(
        select(targets.c.fleet_key_id).where(
            targets.c.dataplane_id == target.dataplane_id, targets.c.key_id == target.key_id
        )
    )


async def adopt(
    connection: AsyncConnection,
    fleet_key_id: str,
    alias: str,
    revision: str,
    actor: str,
    selected: tuple[KeyTarget, ...],
) -> None:
    await connection.execute(
        keys.insert().values(id=fleet_key_id, key_alias=alias, revision=revision, updated_by=actor)
    )
    for target in selected:
        await connection.execute(targets.insert().values(fleet_key_id=fleet_key_id, **target.model_dump()))


async def set_desired(
    connection: AsyncConnection,
    fleet_key_id: str,
    desired: FleetKeyLimits,
    revision: str,
    actor: str,
    selected: tuple[str, ...],
) -> None:
    await connection.execute(
        keys.update()
        .where(keys.c.id == fleet_key_id)
        .values(desired=desired.model_dump(mode="json", exclude_unset=True), revision=revision, updated_by=actor)
    )
    await connection.execute(
        targets.update()
        .where(targets.c.fleet_key_id == fleet_key_id)
        .values(managed=targets.c.dataplane_id.in_(selected))
    )


async def refresh_url(connection: AsyncConnection, fleet_key_id: str, mapping: KeyTarget) -> None:
    await connection.execute(
        targets.update()
        .where(
            targets.c.fleet_key_id == fleet_key_id,
            targets.c.dataplane_id == mapping.dataplane_id,
            targets.c.key_id == mapping.key_id,
        )
        .values(
            dataplane_url=mapping.dataplane_url,
            applied_revision=None,
            attempted_revision=None,
            last_error=None,
            unreachable=False,
        )
    )


async def record_attempt(
    connection: AsyncConnection, target: MappedKey, error: str | None, *, unreachable: bool
) -> None:
    await connection.execute(
        targets.update()
        .where(
            targets.c.fleet_key_id == target.fleet_key_id,
            targets.c.dataplane_id == target.dataplane_id,
        )
        .values(
            applied_revision=target.revision if error is None else target.applied_revision,
            attempted_revision=target.revision,
            last_error=error,
            unreachable=unreachable,
        )
    )


@dataclass(frozen=True, slots=True)
class FleetKeyStore:
    engine: AsyncEngine

    async def keys(self) -> tuple[TargetKey, ...]:
        async with self.engine.connect() as connection:
            result: Final = await connection.execute(
                select(targets.c.fleet_key_id, targets.c.dataplane_id)
                .select_from(_JOIN)
                .where(_PLANNED)
                .order_by(targets.c.fleet_key_id, targets.c.dataplane_id)
            )
            return tuple(TargetKey.model_validate(row) for row in result.mappings())

    @asynccontextmanager
    async def claim(self, key: TargetKey) -> AsyncGenerator[tuple[PostgresTransaction, MappedKey, str] | None]:
        async with self.engine.begin() as connection:
            parent: Final = await connection.scalar(
                select(keys.c.id).where(keys.c.id == key.fleet_key_id).with_for_update(read=True, skip_locked=True)
            )
            if parent is None:
                yield None
                return
            result: Final = await connection.execute(
                _SELECT.add_columns(literal_column(f"{targets.name}.xmin::text", Text()).label("row_version"))
                .where(_PLANNED, keys.c.id == key.fleet_key_id, targets.c.dataplane_id == key.dataplane_id)
                .with_for_update(of=targets, skip_locked=True)
            )
            row: Final = result.mappings().one_or_none()
            yield (
                (PostgresTransaction(connection), MappedKey.model_validate(row), str(row["row_version"]))
                if row is not None
                else None
            )
