from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustTeamMembershipRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_TeamMembership


class TeamMembershipRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustTeamMembershipRepository, client)

    async def records_by_team_id(self, team_id: str, *, use_writer: bool = False) -> Sequence["LiteLLM_TeamMembership"]:
        from prisma.models import LiteLLM_TeamMembership

        rows: Final = await self._repository.records_by_team_id(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in rows]

    async def records_by_team_id_and_budget_id_not_with_budget(
        self, team_id: str, budget_id_not: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamMembership"]:
        from prisma.models import LiteLLM_TeamMembership

        rows: Final = await self._repository.records_by_team_id_and_budget_id_not_with_budget(
            team_id, budget_id_not, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in rows]

    async def records_by_team_id_in_and_user_id_with_budget(
        self, team_id_in: Sequence[str], user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamMembership"]:
        from prisma.models import LiteLLM_TeamMembership

        rows: Final = await self._repository.records_by_team_id_in_and_user_id_with_budget(
            list(team_id_in), user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in rows]

    async def update_rows_budget_id_by_team_id(self, team_id: str, budget_id: str | None) -> int:
        return await self._repository.update_rows_budget_id_by_team_id(team_id, budget_id)

    async def reset_member_spend(self, user_id: str, team_id: str, reset_to: float) -> int:
        return await self._repository.reset_member_spend(user_id, team_id, reset_to)
