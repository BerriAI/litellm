from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustCustomerTeamRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerTeamTable


class CustomerTeamRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustCustomerTeamRepository, client)

    async def record_by_customer_team_id(
        self, customer_team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerTeamTable | None":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.record_by_customer_team_id(
            customer_team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerTeamTable, stored)

    async def record_by_customer_team_id_with_budget_and_budget_override(
        self, customer_team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerTeamTable | None":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.record_by_customer_team_id_with_budget_and_budget_override(
            customer_team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerTeamTable, stored)

    async def records_by_customer_team_id_in_with_budgets(
        self, customer_team_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerTeamTable]":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.records_by_customer_team_id_in_with_budgets(
            list(customer_team_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerTeamTable.model_validate_json(row) for row in stored]

    async def count_records_by_parent_org_id(self, parent_org_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_records_by_parent_org_id(
            parent_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def delete_ids(self, ids: Sequence[str]) -> int:
        return await self._repository.delete_ids(list(ids))

    async def delete_by_customer_team_id(self, customer_team_id: str) -> "LiteLLM_CustomerTeamTable | None":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.delete_by_customer_team_id(customer_team_id)
        return rust_database.decode(LiteLLM_CustomerTeamTable, stored)

    async def records_by_parent_org_id_take(
        self, parent_org_id: str, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerTeamTable]":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.records_by_parent_org_id_take(
            parent_org_id, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerTeamTable.model_validate_json(row) for row in stored]

    async def records_by_customer_team_id_in(
        self, customer_team_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerTeamTable]":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.records_by_customer_team_id_in(
            list(customer_team_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerTeamTable.model_validate_json(row) for row in stored]

    async def matching_count(self, parent_org_id: str | None, *, use_writer: bool = False) -> int:
        return await self._repository.matching_count(
            parent_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def matching_page(
        self, parent_org_id: str | None, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerTeamTable]":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.matching_page(
            parent_org_id, skip, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerTeamTable.model_validate_json(row) for row in stored]

    async def sort_candidates(self, parent_org_id: str | None) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.sort_candidates(parent_org_id)
        return rust_database.raw_rows(stored)

    async def lock_team(self, customer_team_id: str) -> None:
        await self._repository.lock_team(customer_team_id)

    async def insert_values(self, values: Mapping[str, object]) -> "LiteLLM_CustomerTeamTable":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.insert_values(
            encode_fields(
                values,
                (
                    "customer_team_id",
                    "alias",
                    "parent_org_id",
                    "budget_id",
                    "budget_override_id",
                    "budget_override_expires_at",
                    "created_by",
                    "updated_by",
                ),
            )
        )
        return LiteLLM_CustomerTeamTable.model_validate_json(stored)

    async def change_values(
        self, customer_team_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_CustomerTeamTable | None":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.change_values(
            customer_team_id,
            encode_fields(
                changes, ("alias", "budget_id", "budget_override_id", "budget_override_expires_at", "updated_by")
            ),
        )
        return rust_database.decode(LiteLLM_CustomerTeamTable, stored)

    async def insert_default_team(self, values: Mapping[str, object]) -> "LiteLLM_CustomerTeamTable | None":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.insert_default_team(
            encode_fields(values, ("customer_team_id", "alias", "parent_org_id", "created_by", "updated_by"))
        )
        return rust_database.decode(LiteLLM_CustomerTeamTable, stored)

    async def affected_by_budget(
        self, budget_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerTeamTable]":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.affected_by_budget(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerTeamTable.model_validate_json(row) for row in stored]

    async def record_by_customer_team_id_with_budget(
        self, customer_team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerTeamTable | None":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.record_by_customer_team_id_with_budget(
            customer_team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerTeamTable, stored)

    async def increment_spend(self, customer_team_id: str, cost: float) -> int:
        return await self._repository.increment_spend(customer_team_id, cost)

    async def reset_window_spend(self, rows: str) -> int:
        return await self._repository.reset_window_spend(rows)

    async def customer_reset_page(
        self, budget_ids: Sequence[str], now: datetime, cursor: str, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerTeamTable]":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.customer_reset_page(
            list(budget_ids),
            rust_database.utc(now),
            cursor,
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_CustomerTeamTable.model_validate_json(row) for row in stored]

    async def budget_alert_details(
        self, customer_team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerTeamTable | None":
        from prisma.models import LiteLLM_CustomerTeamTable

        stored: Final = await self._repository.budget_alert_details(
            customer_team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerTeamTable, stored)
