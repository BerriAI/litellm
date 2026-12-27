from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustAppCustomerOrgRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AppCustomerOrgTable


class AppCustomerOrgRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAppCustomerOrgRepository, client)

    async def association(
        self, app_id: str, customer_org_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AppCustomerOrgTable | None":
        from prisma.models import LiteLLM_AppCustomerOrgTable

        stored: Final = await self._repository.association(
            app_id, customer_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppCustomerOrgTable, stored)

    async def save_association(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_AppCustomerOrgTable":
        from prisma.models import LiteLLM_AppCustomerOrgTable

        stored: Final = await self._repository.save_association(
            encode_fields(
                insert_values,
                (
                    "app_id",
                    "customer_org_id",
                    "tier_budget_id",
                    "budget_id",
                    "budget_override_id",
                    "budget_override_expires_at",
                    "customer_member_budget_id",
                ),
            ),
            encode_fields(
                changes,
                (
                    "tier_budget_id",
                    "budget_id",
                    "budget_override_id",
                    "budget_override_expires_at",
                    "customer_member_budget_id",
                ),
            ),
        )
        return LiteLLM_AppCustomerOrgTable.model_validate_json(stored)

    async def lock_association(self, app_id: str, customer_org_id: str) -> None:
        await self._repository.lock_association(app_id, customer_org_id)

    async def record_by_app_id_and_customer_org_id(
        self, app_id: str, customer_org_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AppCustomerOrgTable | None":
        from prisma.models import LiteLLM_AppCustomerOrgTable

        stored: Final = await self._repository.record_by_app_id_and_customer_org_id(
            app_id, customer_org_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppCustomerOrgTable, stored)

    async def increment_spend(self, app_id: str, customer_org_id: str, cost: float) -> int:
        return await self._repository.increment_spend(app_id, customer_org_id, cost)
