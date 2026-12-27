from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustCustomerOrganizationRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerOrganizationTable


class CustomerOrganizationRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustCustomerOrganizationRepository, client)

    async def record_by_customer_org_id_with_budget(
        self, customer_org_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerOrganizationTable | None":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        row: Final = await self._repository.record_by_customer_org_id_with_budget(
            customer_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerOrganizationTable, row)

    async def count_records_by_budget_template_ids_has(
        self, budget_template_ids_has: str, *, use_writer: bool = False
    ) -> int:
        return await self._repository.count_records_by_budget_template_ids_has(
            budget_template_ids_has, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def records_by_budget_id(
        self, budget_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_CustomerOrganizationTable"]:
        from prisma.models import LiteLLM_CustomerOrganizationTable

        rows: Final = await self._repository.records_by_budget_id(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in rows]

    async def record_by_customer_org_id(
        self, customer_org_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerOrganizationTable | None":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.record_by_customer_org_id(
            customer_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerOrganizationTable, stored)

    async def record_by_customer_org_id_with_apps(
        self, customer_org_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerOrganizationTable | None":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.record_by_customer_org_id_with_apps(
            customer_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerOrganizationTable, stored)

    async def delete_by_customer_org_id(self, customer_org_id: str) -> "LiteLLM_CustomerOrganizationTable | None":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.delete_by_customer_org_id(customer_org_id)
        return rust_database.decode(LiteLLM_CustomerOrganizationTable, stored)

    async def count_records(self, *, use_writer: bool = False) -> int:
        return await self._repository.count_records(use_writer=rust_database.read_from_writer(use_writer))

    async def records_by_alias_take(
        self, alias: str | None, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerOrganizationTable]":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.records_by_alias_take(
            alias, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in stored]

    async def records_by_budget_template_ids_has_some(
        self, budget_template_ids_has_some: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerOrganizationTable]":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.records_by_budget_template_ids_has_some(
            list(budget_template_ids_has_some), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in stored]

    async def records_by_budget_id_in(
        self, budget_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerOrganizationTable]":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.records_by_budget_id_in(
            list(budget_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in stored]

    async def conflicting_alias(
        self, alias: str, excluded: str | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerOrganizationTable]":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.conflicting_alias(
            alias, excluded, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in stored]

    async def matching_count(self, pattern: str, *, use_writer: bool = False) -> int:
        return await self._repository.matching_count(pattern, use_writer=rust_database.read_from_writer(use_writer))

    async def matching_page(
        self, pattern: str, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerOrganizationTable]":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.matching_page(
            pattern, skip, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in stored]

    async def limit_capacity_lock_wait(self) -> None:
        await self._repository.limit_capacity_lock_wait()

    async def lock_capacity(self, lock_key: int) -> None:
        await self._repository.lock_capacity(lock_key)

    async def lock_scoped_capacity(self, scope: str, lock_key: int) -> None:
        await self._repository.lock_scoped_capacity(scope, lock_key)

    async def capacity_counts(self, team_limit: int, member_limit: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.capacity_counts(team_limit, member_limit)
        return rust_database.raw_rows(stored)

    async def member_counts(self, organization_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.member_counts(list(organization_ids))
        return rust_database.raw_rows(stored)

    async def lock_organization(self, customer_org_id: str) -> None:
        await self._repository.lock_organization(customer_org_id)

    async def lock_member_parent(self, customer_member_id: str) -> None:
        await self._repository.lock_member_parent(customer_member_id)

    async def lock_identities(self) -> None:
        await self._repository.lock_identities()

    async def lock_team_parent(self, customer_team_id: str) -> None:
        await self._repository.lock_team_parent(customer_team_id)

    async def insert_values(self, values: Mapping[str, object]) -> "LiteLLM_CustomerOrganizationTable":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.insert_values(
            encode_fields(
                values,
                (
                    "budget_template_ids",
                    "budget_id",
                    "customer_org_id",
                    "alias",
                    "default_budget_template_id",
                    "created_by",
                    "updated_by",
                ),
            )
        )
        return LiteLLM_CustomerOrganizationTable.model_validate_json(stored)

    async def change_values(
        self, customer_org_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_CustomerOrganizationTable | None":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.change_values(
            customer_org_id,
            encode_fields(
                changes, ("budget_template_ids", "budget_id", "alias", "default_budget_template_id", "updated_by")
            ),
        )
        return rust_database.decode(LiteLLM_CustomerOrganizationTable, stored)

    async def records_by_customer_org_id_in(
        self, customer_org_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerOrganizationTable]":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.records_by_customer_org_id_in(
            list(customer_org_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in stored]

    async def increment_spend(self, customer_org_id: str, cost: float) -> int:
        return await self._repository.increment_spend(customer_org_id, cost)

    async def rows_for_spend_reset(
        self, budget_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerOrganizationTable]":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        stored: Final = await self._repository.rows_for_spend_reset(
            list(budget_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in stored]

    async def reset_linked_spend(self, budgets: str) -> int:
        return await self._repository.reset_linked_spend(budgets)

    async def lock_reset_rows(self, budget_ids: Sequence[str]) -> None:
        await self._repository.lock_reset_rows(list(budget_ids))
