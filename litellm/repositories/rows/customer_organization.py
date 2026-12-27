from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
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
