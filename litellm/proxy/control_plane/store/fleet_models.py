from typing import Final

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection

from litellm.proxy.control_plane.store.fleet import FleetTable
from litellm.proxy.control_plane.store.schema import fleet_model_dataplanes as targets
from litellm.proxy.control_plane.store.schema import fleet_models as models
from litellm.types.llms.base_model import LiteLLMFrozenBaseModel
from litellm.types.proxy.control_plane.fleet_models import FleetModelConfig


class ModelTarget(LiteLLMFrozenBaseModel, frozen=True):
    dataplane_id: str
    dataplane_url: str
    model_id: str
    adopted: bool = False
    ownership_marker: str | None = None

    @property
    def regional_id(self) -> str:
        return self.model_id


class MappedModel(ModelTarget, frozen=True):
    fleet_model_id: str
    model_name: str
    revision: str
    desired: FleetModelConfig | None
    updated_by: str
    deleted: bool
    retired: bool
    applied_revision: str | None
    attempted_revision: str | None
    last_error: str | None
    unreachable: bool

    @property
    def fleet_id(self) -> str:
        return self.fleet_model_id

    @property
    def name(self) -> str:
        return self.model_name


TABLE: Final = FleetTable(
    resources=models,
    targets=targets,
    link=targets.c.fleet_model_id,
    regional_id=targets.c.model_id,
    query=select(
        models.c.id.label("fleet_model_id"),
        models.c.model_name,
        models.c.revision,
        models.c.desired,
        models.c.updated_by,
        models.c.deleted,
        *(column for column in targets.c if column.key != "fleet_model_id"),
    ).select_from(models.join(targets)),
    parse=MappedModel.model_validate,
    reset={"ownership_marker": None},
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
        .values(retired=targets.c.dataplane_id.not_in(tuple(target.dataplane_id for target in selected)))
    )
    for target in selected:
        await connection.execute(
            insert(targets)
            .values(fleet_model_id=model_id, **target.model_dump(include=set(ModelTarget.model_fields)))
            .on_conflict_do_nothing(index_elements=(targets.c.fleet_model_id, targets.c.dataplane_id))
        )
