from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustCustomerMemberRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerMemberTable


class CustomerMemberRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustCustomerMemberRepository, client)

    async def records_by_parent_team_ids_has_some(
        self, parent_team_ids_has_some: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_CustomerMemberTable"]:
        from prisma.models import LiteLLM_CustomerMemberTable

        rows: Final = await self._repository.records_by_parent_team_ids_has_some(
            list(parent_team_ids_has_some), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in rows]

    async def record_by_customer_member_id(
        self, customer_member_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerMemberTable | None":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.record_by_customer_member_id(
            customer_member_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerMemberTable, stored)

    async def record_by_customer_member_id_with_budget_and_budget_override(
        self, customer_member_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerMemberTable | None":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.record_by_customer_member_id_with_budget_and_budget_override(
            customer_member_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerMemberTable, stored)

    async def record_by_customer_member_id_with_apps(
        self, customer_member_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerMemberTable | None":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.record_by_customer_member_id_with_apps(
            customer_member_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerMemberTable, stored)

    async def records_by_customer_member_id_in_with_budgets(
        self, customer_member_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.records_by_customer_member_id_in_with_budgets(
            list(customer_member_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def count_records_by_parent_org_id(self, parent_org_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_records_by_parent_org_id(
            parent_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def delete_ids(self, ids: Sequence[str]) -> int:
        return await self._repository.delete_ids(list(ids))

    async def delete_by_customer_member_id(self, customer_member_id: str) -> "LiteLLM_CustomerMemberTable | None":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.delete_by_customer_member_id(customer_member_id)
        return rust_database.decode(LiteLLM_CustomerMemberTable, stored)

    async def count_records_by_parent_team_ids_has(self, parent_team_ids_has: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_records_by_parent_team_ids_has(
            parent_team_ids_has, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def count_records_by_budget_id(self, budget_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_records_by_budget_id(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def records_by_parent_team_ids_has(
        self, parent_team_ids_has: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.records_by_parent_team_ids_has(
            parent_team_ids_has, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def records_by_parent_org_id(
        self, parent_org_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.records_by_parent_org_id(
            parent_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def records_by_parent_org_id_in(
        self, parent_org_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.records_by_parent_org_id_in(
            list(parent_org_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def records_by_budget_id(
        self, budget_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.records_by_budget_id(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def members_to_delete(
        self, organization_id: str | None, teams: Sequence[str], take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.members_to_delete(
            organization_id, list(teams), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def matching_count(
        self, parent_org_id: str | None, parent_team_id: str | None, pattern: str, *, use_writer: bool = False
    ) -> int:
        return await self._repository.matching_count(
            parent_org_id, parent_team_id, pattern, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def matching_page(
        self,
        parent_org_id: str | None,
        parent_team_id: str | None,
        pattern: str,
        skip: int,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.matching_page(
            parent_org_id, parent_team_id, pattern, (skip, take), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def lock_member(self, customer_member_id: str) -> None:
        await self._repository.lock_member(customer_member_id)

    async def sort_candidates(
        self, parent_org_id: str | None, parent_team_id: str | None, pattern: str
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.sort_candidates(parent_org_id, parent_team_id, pattern)
        return rust_database.raw_rows(stored)

    async def insert_values(self, values: Mapping[str, object]) -> "LiteLLM_CustomerMemberTable":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.insert_values(
            encode_fields(
                values,
                (
                    "customer_member_id",
                    "alias",
                    "parent_org_id",
                    "parent_team_ids",
                    "budget_id",
                    "budget_override_id",
                    "budget_override_expires_at",
                    "created_by",
                    "updated_by",
                ),
            )
        )
        return LiteLLM_CustomerMemberTable.model_validate_json(stored)

    async def change_values(
        self, customer_member_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_CustomerMemberTable | None":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.change_values(
            customer_member_id,
            encode_fields(
                changes,
                (
                    "alias",
                    "parent_team_ids",
                    "budget_id",
                    "budget_override_id",
                    "budget_override_expires_at",
                    "updated_by",
                ),
            ),
        )
        return rust_database.decode(LiteLLM_CustomerMemberTable, stored)

    async def count_budgets_in(self, budget_id_in: Sequence[str], *, use_writer: bool = False) -> int:
        return await self._repository.count_budgets_in(
            list(budget_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def affected_by_budget(
        self, budget_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.affected_by_budget(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def records_by_customer_member_id_in(
        self, customer_member_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.records_by_customer_member_id_in(
            list(customer_member_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def increment_spend(self, customer_member_id: str, cost: float) -> int:
        return await self._repository.increment_spend(customer_member_id, cost)

    async def reset_window_spend(self, rows: str) -> int:
        return await self._repository.reset_window_spend(rows)

    async def customer_reset_page(
        self, budget_ids: Sequence[str], now: datetime, cursor: str, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.customer_reset_page(
            list(budget_ids),
            rust_database.utc(now),
            cursor,
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def affected_members_page(
        self, cursor: str | None, teams: bool, identities: Sequence[str], take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerMemberTable]":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.affected_members_page(
            cursor, teams, list(identities), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in stored]

    async def budget_alert_details(
        self, customer_member_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerMemberTable | None":
        from prisma.models import LiteLLM_CustomerMemberTable

        stored: Final = await self._repository.budget_alert_details(
            customer_member_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerMemberTable, stored)
