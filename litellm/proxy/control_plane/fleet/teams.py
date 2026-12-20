from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal, TypeAlias
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncConnection

from litellm.proxy.common_utils.timezone_utils import budget_duration_error
from litellm.proxy.control_plane.audit.log import AuditLog
from litellm.proxy.control_plane.auth.rbac import Principal
from litellm.proxy.control_plane.common.exceptions import ControlPlaneException, bad_request, error_body
from litellm.proxy.control_plane.common.fanout import Failure, Fanout
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, RetryPolicy
from litellm.proxy.control_plane.dataplanes.registry import Dataplane, DataplaneRegistry
from litellm.proxy.control_plane.fleet.access import is_unreachable, pinned_destination
from litellm.proxy.control_plane.fleet.kind import AuditEntry, Conflict, Inventoried
from litellm.proxy.control_plane.fleet.managed import FleetService, Observation, Observed
from litellm.proxy.control_plane.fleet.team_dataplanes import (
    delete_team,
    differences,
    list_teams,
    lookup_alias,
    write_budget,
)
from litellm.proxy.control_plane.store import fleet_teams
from litellm.proxy.control_plane.store.fleet import FleetTable
from litellm.proxy.control_plane.store.fleet_teams import MappedTeam, TeamMapping
from litellm.proxy.control_plane.store.runtime import RuntimeConfig
from litellm.types.proxy.control_plane.fleet import (
    FleetRelease,
    FleetReleased,
    FleetTeamAdoption,
    FleetTeamAdoptionConflict,
    FleetTeamAdoptionProblem,
    FleetTeamBudget,
    FleetTeamDataplaneStatus,
    FleetTeamStatus,
    ManagedFleetTeam,
)

BudgetChanges: TypeAlias = Mapping[str, float | str | None]


@dataclass(frozen=True, slots=True)
class TeamKind:
    label: Literal["team"] = "team"
    op: Literal["fleet_team"] = "fleet_team"
    table: FleetTable[MappedTeam] = field(default_factory=lambda: fleet_teams.TABLE)
    already_managed: str = "Team is already mapped."
    status_retry: RetryPolicy | None = None

    def new_id(self) -> str:
        return str(uuid4())

    def problem(self, conflicts: tuple[Conflict, ...]) -> FleetTeamAdoptionProblem:
        problem: Final = error_body("fleet-team-adoption-conflict", "Conflict", 409, "Fleet team adoption failed.")
        return FleetTeamAdoptionProblem(
            type=problem.type,
            title=problem.title,
            status=problem.status,
            detail=problem.detail,
            conflicts=tuple(
                FleetTeamAdoptionConflict(dataplane_id=item.dataplane_id, reason=item.reason) for item in conflicts
            ),
        )

    async def select(self, client: DataplaneClient, dataplane: Dataplane, name: str) -> TeamMapping | Failure:
        return await lookup_alias(client, dataplane, name)

    async def inventory(self, client: DataplaneClient, dataplane: Dataplane) -> tuple[Inventoried, ...] | Failure:
        return await list_teams(client, dataplane)

    async def insert(
        self,
        connection: AsyncConnection,
        fleet_id: str,
        name: str,
        revision: str,
        actor: str,
        targets: tuple[TeamMapping, ...],
    ) -> None:
        await fleet_teams.adopt(connection, fleet_id, name, revision, actor, targets)

    def pin(self, registry: DataplaneRegistry, target: MappedTeam) -> Dataplane | Failure:
        return pinned_destination(registry, target)

    async def destination(
        self, client: DataplaneClient, registry: DataplaneRegistry, target: MappedTeam
    ) -> Dataplane | Failure:
        return pinned_destination(registry, target)

    async def read(self, client: DataplaneClient, dataplane: Dataplane, target: MappedTeam) -> BudgetChanges | Failure:
        assert target.desired is not None
        return await differences(client, dataplane, target.team_id, target.desired)

    def compare(self, target: MappedTeam, observed: BudgetChanges) -> BudgetChanges | None:
        return observed or None

    def fields(self, change: BudgetChanges) -> tuple[str, ...]:
        return tuple(sorted(change))

    async def apply(
        self, client: DataplaneClient, dataplane: Dataplane, target: MappedTeam, change: BudgetChanges
    ) -> Failure | None:
        return await write_budget(client, dataplane, target.team_id, change)

    def audit(self, target: MappedTeam, change: BudgetChanges | None, outcome: Failure | None) -> AuditEntry:
        return AuditEntry(
            "POST",
            "/team/update",
            f"Fleet team {target.fleet_team_id}, revision {target.revision}: "
            + (outcome.reason if outcome is not None else "budget applied or already matched"),
        )

    async def delete(self, client: DataplaneClient, dataplane: Dataplane, target: MappedTeam) -> Failure | None:
        return await delete_team(client, dataplane, target.team_id)

    def deletion(self, target: MappedTeam, outcome: Failure | None) -> AuditEntry:
        return AuditEntry(
            "POST",
            "/team/delete",
            f"Fleet team {target.fleet_team_id}, revision {target.revision}: "
            + (outcome.reason if outcome is not None else "deleted or already absent"),
        )


def _dataplane_status(target: MappedTeam, observation: Observation[BudgetChanges]) -> FleetTeamDataplaneStatus:
    desired_revision: Final = target.revision if target.desired is not None or target.retired else None
    last_error: Final = (
        observation.reason
        if isinstance(observation, Failure)
        else target.last_error
        if target.attempted_revision == desired_revision
        else None
    )
    return FleetTeamDataplaneStatus(
        dataplane_id=target.dataplane_id,
        team_id=target.team_id,
        desired_revision=desired_revision,
        applied_revision=target.applied_revision,
        last_error=last_error,
        state=(
            ("drifted" if observation.drifted else "applied")
            if isinstance(observation, Observed)
            else "unreachable"
            if is_unreachable(observation) or (observation is None and last_error is not None and target.unreachable)
            else "deleted"
            if target.retired and last_error is None and target.applied_revision == desired_revision
            else "pending"
        ),
    )


@dataclass(frozen=True, slots=True)
class FleetTeams:
    service: FleetService[TeamMapping, MappedTeam, BudgetChanges, BudgetChanges]

    @classmethod
    def build(cls, runtime: RuntimeConfig, client: DataplaneClient, fanout: Fanout, audit: AuditLog) -> "FleetTeams":
        return cls(FleetService(TeamKind(), runtime, client, fanout, audit))

    async def adopt(self, data: FleetTeamAdoption, principal: Principal) -> ManagedFleetTeam:
        adopted: Final = await self.service.adopt(data.team_alias, data.dataplanes, data.fleet_team_id, principal)
        return ManagedFleetTeam(
            fleet_team_id=adopted.fleet_id,
            team_alias=adopted.name,
            revision=adopted.revision,
            desired=adopted.current.desired if adopted.current is not None else None,
        )

    async def delete(self, fleet_team_id: str, principal: Principal) -> FleetTeamStatus:
        await self.service.delete(fleet_team_id, principal)
        return await self.status(fleet_team_id, principal)

    async def release(self, fleet_team_id: str, data: FleetRelease, principal: Principal) -> FleetReleased:
        return FleetReleased(remaining=await self.service.release(fleet_team_id, data.dataplanes, principal))

    async def put(self, fleet_team_id: str, data: FleetTeamBudget, principal: Principal) -> ManagedFleetTeam:
        error_detail: Final = budget_duration_error(data.budget_duration)
        if error_detail is not None:
            raise ControlPlaneException(bad_request(error_detail))
        async with self.service.revise(fleet_team_id, (), principal) as revising:
            revision: Final = await self.service.commit(fleet_team_id, principal)
            await fleet_teams.set_desired(
                revising.transaction.connection, fleet_team_id, data, revision, principal.subject
            )
        return ManagedFleetTeam(
            fleet_team_id=fleet_team_id, team_alias=revising.linked[0].team_alias, revision=revision, desired=data
        )

    async def status(self, fleet_team_id: str, principal: Principal) -> FleetTeamStatus:
        linked, observations = await self.service.status(fleet_team_id, principal)
        team: Final = linked[0]
        return FleetTeamStatus(
            fleet_team_id=team.fleet_team_id,
            team_alias=team.team_alias,
            revision=team.revision,
            desired=team.desired,
            deleted=team.deleted,
            dataplanes=tuple(_dataplane_status(target, observation) for target, observation in observations),
        )
