from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustAppGroupCustomerOrgRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AppGroupCustomerOrgTable


class AppGroupCustomerOrgRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAppGroupCustomerOrgRepository, client)

    async def association(
        self, app_group_id: str, customer_org_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AppGroupCustomerOrgTable | None":
        from prisma.models import LiteLLM_AppGroupCustomerOrgTable

        stored: Final = await self._repository.association(
            app_group_id, customer_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppGroupCustomerOrgTable, stored)

    async def insert_association(self, values: Mapping[str, object]) -> "LiteLLM_AppGroupCustomerOrgTable | None":
        from prisma.models import LiteLLM_AppGroupCustomerOrgTable

        stored: Final = await self._repository.insert_association(
            encode_fields(values, ("app_group_id", "customer_org_id"))
        )
        return rust_database.decode(LiteLLM_AppGroupCustomerOrgTable, stored)

    async def change_budget(
        self, app_group_id: str, customer_org_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_AppGroupCustomerOrgTable | None":
        from prisma.models import LiteLLM_AppGroupCustomerOrgTable

        stored: Final = await self._repository.change_budget(
            app_group_id, customer_org_id, encode_fields(changes, ("budget_id",))
        )
        return rust_database.decode(LiteLLM_AppGroupCustomerOrgTable, stored)

    async def page(
        self, app_group_id: str, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_AppGroupCustomerOrgTable]":
        from prisma.models import LiteLLM_AppGroupCustomerOrgTable

        stored: Final = await self._repository.page(
            app_group_id, skip, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AppGroupCustomerOrgTable.model_validate_json(row) for row in stored]

    async def record_by_app_group_id_and_customer_org_id(
        self, app_group_id: str, customer_org_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AppGroupCustomerOrgTable | None":
        from prisma.models import LiteLLM_AppGroupCustomerOrgTable

        stored: Final = await self._repository.record_by_app_group_id_and_customer_org_id(
            app_group_id, customer_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppGroupCustomerOrgTable, stored)

    async def increment_spend(self, app_group_id: str, customer_org_id: str, cost: float) -> int:
        return await self._repository.increment_spend(app_group_id, customer_org_id, cost)
