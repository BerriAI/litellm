from typing import Final

from pydantic import ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection

from litellm.proxy.control_plane.store.fleet import FleetTable
from litellm.proxy.control_plane.store.schema import fleet_team_dataplanes as mappings
from litellm.proxy.control_plane.store.schema import fleet_teams as teams
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.proxy.control_plane.fleet import FleetTeamBudget, ManagedFleetTeam


class TeamMapping(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    dataplane_id: str
    dataplane_url: str
    team_id: str

    @property
    def regional_id(self) -> str:
        return self.team_id


class MappedTeam(TeamMapping, ManagedFleetTeam):
    applied_revision: str | None
    attempted_revision: str | None
    last_error: str | None
    unreachable: bool
    updated_by: str
    retired: bool

    @property
    def fleet_id(self) -> str:
        return self.fleet_team_id

    @property
    def name(self) -> str:
        return self.team_alias


TABLE: Final = FleetTable(
    resources=teams,
    targets=mappings,
    link=mappings.c.fleet_team_id,
    regional_id=mappings.c.team_id,
    query=select(
        teams.c.id.label("fleet_team_id"),
        teams.c.team_alias,
        teams.c.desired,
        teams.c.revision,
        teams.c.updated_by,
        teams.c.deleted,
        mappings.c.dataplane_id,
        mappings.c.dataplane_url,
        mappings.c.team_id,
        mappings.c.applied_revision,
        mappings.c.attempted_revision,
        mappings.c.last_error,
        mappings.c.unreachable,
        mappings.c.retired,
    ).select_from(teams.join(mappings)),
    parse=MappedTeam.model_validate,
)


async def adopt(
    connection: AsyncConnection,
    fleet_team_id: str,
    alias: str,
    revision: str,
    actor: str,
    targets: tuple[TeamMapping, ...],
) -> None:
    await connection.execute(
        teams.insert().values(id=fleet_team_id, team_alias=alias, revision=revision, updated_by=actor)
    )
    await connection.execute(
        mappings.insert(),
        [{**target.model_dump(), "fleet_team_id": fleet_team_id} for target in targets],
    )


async def set_desired(
    connection: AsyncConnection, fleet_team_id: str, desired: FleetTeamBudget, revision: str, actor: str
) -> None:
    await connection.execute(
        teams.update()
        .where(teams.c.id == fleet_team_id)
        .values(desired=desired.model_dump(exclude_unset=True), revision=revision, updated_by=actor)
    )
