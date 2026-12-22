from typing import Final

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection

from litellm.proxy.control_plane.store.fleet import FleetTable
from litellm.proxy.control_plane.store.schema import fleet_key_dataplanes as targets
from litellm.proxy.control_plane.store.schema import fleet_keys as keys
from litellm.types.llms.base_model import LiteLLMFrozenBaseModel
from litellm.types.proxy.control_plane.fleet_keys import FleetKeyLimits


class KeyTarget(LiteLLMFrozenBaseModel, frozen=True):
    dataplane_id: str
    dataplane_url: str
    key_id: str

    @property
    def regional_id(self) -> str:
        return self.key_id


class MappedKey(KeyTarget, frozen=True):
    fleet_key_id: str
    key_alias: str
    revision: str
    desired: FleetKeyLimits | None
    updated_by: str
    deleted: bool
    retired: bool
    applied_revision: str | None
    attempted_revision: str | None
    last_error: str | None
    unreachable: bool

    @property
    def fleet_id(self) -> str:
        return self.fleet_key_id

    @property
    def name(self) -> str:
        return self.key_alias


TABLE: Final = FleetTable(
    resources=keys,
    targets=targets,
    link=targets.c.fleet_key_id,
    regional_id=targets.c.key_id,
    query=select(
        keys.c.key_alias, keys.c.revision, keys.c.desired, keys.c.updated_by, keys.c.deleted, *targets.c
    ).select_from(keys.join(targets)),
    parse=MappedKey.model_validate,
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
        .values(retired=targets.c.dataplane_id.not_in(selected))
    )
