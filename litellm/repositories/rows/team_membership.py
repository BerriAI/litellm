from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_records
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
        self, team_id: str, budget_id_not: str | None, *, use_writer: bool = False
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

    async def record_by_user_id_and_team_id(
        self, user_id: str, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_TeamMembership | None":
        from prisma.models import LiteLLM_TeamMembership

        stored: Final = await self._repository.record_by_user_id_and_team_id(
            user_id, team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_TeamMembership, stored)

    async def record_by_user_id_and_team_id_with_budget(
        self, user_id: str, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_TeamMembership | None":
        from prisma.models import LiteLLM_TeamMembership

        stored: Final = await self._repository.record_by_user_id_and_team_id_with_budget(
            user_id, team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_TeamMembership, stored)

    async def memberships_by_team_and_users(
        self, team_ids: Sequence[str], user_ids: Sequence[str] | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamMembership]":
        from prisma.models import LiteLLM_TeamMembership

        stored: Final = await self._repository.memberships_by_team_and_users(
            list(team_ids),
            list(user_ids) if user_ids is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in stored]

    async def lock_team(self, team_id: str) -> None:
        await self._repository.lock_team(team_id)

    async def apply_member_charges(self, members: str) -> int:
        return await self._repository.apply_member_charges(members)

    async def rows_for_spend_reset(
        self, budget_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamMembership]":
        from prisma.models import LiteLLM_TeamMembership

        stored: Final = await self._repository.rows_for_spend_reset(
            list(budget_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in stored]

    async def reset_linked_spend(self, budgets: str) -> int:
        return await self._repository.reset_linked_spend(budgets)

    async def lock_reset_rows(self, budget_ids: Sequence[str]) -> None:
        await self._repository.lock_reset_rows(list(budget_ids))

    async def repair_member_spend(self, budget_ids: Sequence[str]) -> int:
        return await self._repository.repair_member_spend(list(budget_ids))

    async def add_missing_memberships(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.add_missing_memberships(encode_records(rows, ("team_id", "user_id", "budget_id")))

    async def restore_default_budget(
        self, user_id: str, team_id: str, budget_id: str | None, clear_credit: bool
    ) -> "LiteLLM_TeamMembership | None":
        from prisma.models import LiteLLM_TeamMembership

        stored: Final = await self._repository.restore_default_budget(user_id, team_id, budget_id, clear_credit)
        return rust_database.decode(LiteLLM_TeamMembership, stored)

    async def delete_rows_by_team_id_in(self, team_ids: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_team_id_in(list(team_ids))

    async def remove_team_memberships(self, team_id: str, user_ids: Sequence[str]) -> int:
        return await self._repository.remove_team_memberships(team_id, list(user_ids))

    async def delete_rows_by_user_id_in(self, user_ids: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_user_id_in(list(user_ids))

    async def records_by_user_id_in(
        self, user_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamMembership]":
        from prisma.models import LiteLLM_TeamMembership

        stored: Final = await self._repository.records_by_user_id_in(
            list(user_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamMembership.model_validate_json(row) for row in stored]

    async def link_budget(self, user_id: str, team_id: str, budget_id: str) -> int:
        return await self._repository.link_budget(user_id, team_id, budget_id)

    async def unlink_budget(self, user_id: str, team_id: str) -> int:
        return await self._repository.unlink_budget(user_id, team_id)

    async def shared_budget_ids(self, budget_ids: Sequence[str], *, use_writer: bool = False) -> Sequence[str]:
        return await self._repository.shared_budget_ids(
            list(budget_ids), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def insert_membership(
        self, user_id: str, team_id: str, budget_id: str | None
    ) -> "LiteLLM_TeamMembership | None":
        from prisma.models import LiteLLM_TeamMembership

        stored: Final = await self._repository.insert_membership(user_id, team_id, budget_id)
        return rust_database.decode(LiteLLM_TeamMembership, stored)
