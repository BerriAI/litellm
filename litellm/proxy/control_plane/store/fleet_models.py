from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from itertools import groupby
from typing import Final

from pydantic import BaseModel
from sqlalchemy import Text, exists, literal_column, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from litellm.proxy.control_plane.store.postgres import PostgresTransaction
from litellm.proxy.control_plane.store.schema import fleet_model_dataplanes as targets
from litellm.proxy.control_plane.store.schema import fleet_models as models
from litellm.types.proxy.control_plane.fleet_models import FleetModelConfig


class TargetKey(BaseModel, frozen=True):
    fleet_model_id: str
    dataplane_id: str


class ModelTarget(BaseModel, frozen=True):
    dataplane_id: str
    dataplane_url: str
    model_id: str
    adopted: bool = False
    ownership_marker: str | None = None


class MappedModel(ModelTarget, TargetKey, frozen=True):
    model_name: str
    revision: str
    desired: FleetModelConfig | None
    updated_by: str
    managed: bool
    applied_revision: str | None
    attempted_revision: str | None
    last_error: str | None
    unreachable: bool


_JOIN: Final = models.join(targets)
_MANAGED: Final = targets.c.managed.is_(True)
_SELECT: Final = select(
    models.c.id.label("fleet_model_id"),
    models.c.model_name,
    models.c.revision,
    models.c.desired,
    models.c.updated_by,
    *(column for column in targets.c if column.key != "fleet_model_id"),
).select_from(_JOIN)


async def mappings(
    connection: AsyncConnection, model_id: str, *, include_inactive: bool = False
) -> tuple[MappedModel, ...]:
    query: Final = _SELECT.where(models.c.id == model_id).order_by(targets.c.dataplane_id)
    result: Final = await connection.execute(query if include_inactive else query.where(_MANAGED))
    return tuple(MappedModel.model_validate(row) for row in result.mappings())


async def resources(connection: AsyncConnection) -> tuple[tuple[MappedModel, ...], ...]:
    result: Final = await connection.execute(_SELECT.where(_MANAGED).order_by(models.c.id, targets.c.dataplane_id))
    mapped: Final = (MappedModel.model_validate(row) for row in result.mappings())
    groups: Final = groupby(mapped, key=lambda row: row.fleet_model_id)
    return tuple(tuple(group) for _, group in groups)


async def owner(connection: AsyncConnection, target: ModelTarget) -> str | None:
    return await connection.scalar(
        select(targets.c.fleet_model_id).where(
            targets.c.dataplane_id == target.dataplane_id, targets.c.model_id == target.model_id
        )
    )


async def save(
    connection: AsyncConnection,
    model_id: str,
    name: str,
    desired: FleetModelConfig | None,
    revision: str,
    actor: str,
    selected: tuple[ModelTarget, ...],
) -> None:
    fields: Final = {
        "model_name": name,
        "desired": desired.model_dump(mode="json", exclude_unset=True) if desired is not None else None,
        "revision": revision,
        "updated_by": actor,
    }
    await connection.execute(
        insert(models).values(id=model_id, **fields).on_conflict_do_update(index_elements=(models.c.id,), set_=fields)
    )
    await connection.execute(
        targets.update()
        .where(targets.c.fleet_model_id == model_id)
        .values(managed=targets.c.dataplane_id.in_(tuple(target.dataplane_id for target in selected)))
    )
    for target in selected:
        await connection.execute(
            insert(targets)
            .values(fleet_model_id=model_id, **target.model_dump(include=set(ModelTarget.model_fields)))
            .on_conflict_do_nothing(index_elements=(targets.c.fleet_model_id, targets.c.dataplane_id))
        )


async def refresh_url(connection: AsyncConnection, fleet_model_id: str, mapping: ModelTarget) -> None:
    await connection.execute(
        targets.update()
        .where(
            targets.c.fleet_model_id == fleet_model_id,
            targets.c.dataplane_id == mapping.dataplane_id,
            targets.c.model_id == mapping.model_id,
        )
        .values(
            dataplane_url=mapping.dataplane_url,
            ownership_marker=None,
            applied_revision=None,
            attempted_revision=None,
            last_error=None,
            unreachable=False,
        )
    )


async def record_attempt(
    connection: AsyncConnection, target: MappedModel, error: str | None, *, unreachable: bool
) -> None:
    await connection.execute(
        targets.update()
        .where(
            targets.c.fleet_model_id == target.fleet_model_id,
            targets.c.dataplane_id == target.dataplane_id,
            exists().where(models.c.id == target.fleet_model_id, models.c.revision == target.revision),
        )
        .values(
            applied_revision=target.revision if error is None else target.applied_revision,
            attempted_revision=target.revision,
            last_error=error,
            unreachable=unreachable,
        )
    )


@dataclass(frozen=True, slots=True)
class FleetModelStore:
    engine: AsyncEngine

    async def keys(self) -> tuple[TargetKey, ...]:
        async with self.engine.connect() as connection:
            rows: Final = await connection.execute(
                select(targets.c.fleet_model_id, targets.c.dataplane_id)
                .select_from(_JOIN)
                .where(_MANAGED, models.c.desired.is_not(None))
                .order_by(targets.c.fleet_model_id, targets.c.dataplane_id)
            )
            return tuple(TargetKey.model_validate(row) for row in rows.mappings())

    @asynccontextmanager
    async def claim(self, key: TargetKey) -> AsyncGenerator[tuple[PostgresTransaction, MappedModel, str] | None]:
        async with self.engine.begin() as connection:
            parent: Final = await connection.scalar(
                select(models.c.id)
                .where(models.c.id == key.fleet_model_id)
                .with_for_update(read=True, skip_locked=True)
            )
            if parent is None:
                yield None
                return
            result: Final = await connection.execute(
                _SELECT.add_columns(literal_column(f"{targets.name}.xmin::text", Text()).label("row_version"))
                .where(
                    _MANAGED,
                    models.c.desired.is_not(None),
                    models.c.id == key.fleet_model_id,
                    targets.c.dataplane_id == key.dataplane_id,
                )
                .with_for_update(of=targets, skip_locked=True)
            )
            row: Final = result.mappings().one_or_none()
            yield (
                (PostgresTransaction(connection), MappedModel.model_validate(row), str(row["row_version"]))
                if row is not None
                else None
            )
