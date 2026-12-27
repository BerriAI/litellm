from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustTeamMembershipRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_TeamMembership


class TeamMembershipRowsRepository:
    async def records_by_team_id(self, team_id: str, *, use_writer: bool = False) -> list["LiteLLM_TeamMembership"]:
        from prisma.models import LiteLLM_TeamMembership

        rows: Final = await rust_database.required_repository(RustTeamMembershipRepository).records_by_team_id(
            team_id, use_writer=use_writer
        )
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in rows]

    async def records_by_team_id_and_budget_id_not_with_budget(
        self, team_id: str, budget_id_not: str, *, use_writer: bool = False
    ) -> list["LiteLLM_TeamMembership"]:
        from prisma.models import LiteLLM_TeamMembership

        rows: Final = await rust_database.required_repository(
            RustTeamMembershipRepository
        ).records_by_team_id_and_budget_id_not_with_budget(team_id, budget_id_not, use_writer=use_writer)
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in rows]

    async def records_by_team_id_in_and_user_id_with_budget(
        self, team_id_in: Sequence[str], user_id: str, *, use_writer: bool = False
    ) -> list["LiteLLM_TeamMembership"]:
        from prisma.models import LiteLLM_TeamMembership

        rows: Final = await rust_database.required_repository(
            RustTeamMembershipRepository
        ).records_by_team_id_in_and_user_id_with_budget(list(team_id_in), user_id, use_writer=use_writer)
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in rows]
