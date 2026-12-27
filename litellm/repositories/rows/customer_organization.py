from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustCustomerOrganizationRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerOrganizationTable


class CustomerOrganizationRowsRepository:
    async def record_by_customer_org_id_with_budget(
        self, customer_org_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerOrganizationTable | None":
        from prisma.models import LiteLLM_CustomerOrganizationTable

        row: Final = await rust_database.required_repository(
            RustCustomerOrganizationRepository
        ).record_by_customer_org_id_with_budget(customer_org_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_CustomerOrganizationTable, row)

    async def count_records_by_budget_template_ids_has(
        self, budget_template_ids_has: str, *, use_writer: bool = False
    ) -> int:
        return await rust_database.required_repository(
            RustCustomerOrganizationRepository
        ).count_records_by_budget_template_ids_has(budget_template_ids_has, use_writer=use_writer)

    async def records_by_budget_id(
        self, budget_id: str, *, use_writer: bool = False
    ) -> list["LiteLLM_CustomerOrganizationTable"]:
        from prisma.models import LiteLLM_CustomerOrganizationTable

        rows: Final = await rust_database.required_repository(RustCustomerOrganizationRepository).records_by_budget_id(
            budget_id, use_writer=use_writer
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in rows]

    async def records_by_alias_take(
        self, alias: str, take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_CustomerOrganizationTable"]:
        from prisma.models import LiteLLM_CustomerOrganizationTable

        rows: Final = await rust_database.required_repository(RustCustomerOrganizationRepository).records_by_alias_take(
            alias, take, use_writer=use_writer
        )
        return [LiteLLM_CustomerOrganizationTable.model_validate_json(row) for row in rows]
