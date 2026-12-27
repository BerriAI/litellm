from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustCustomerBudgetIncreaseRequestRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerBudgetIncreaseRequest


class CustomerBudgetIncreaseRequestRowsRepository:
    async def record_by_request_id(
        self, request_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerBudgetIncreaseRequest | None":
        from prisma.models import LiteLLM_CustomerBudgetIncreaseRequest

        row: Final = await rust_database.required_repository(
            RustCustomerBudgetIncreaseRequestRepository
        ).record_by_request_id(request_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_CustomerBudgetIncreaseRequest, row)

    async def count_records_by_customer_member_id_and_status(
        self, customer_member_id: str, status: str, *, use_writer: bool = False
    ) -> int:
        return await rust_database.required_repository(
            RustCustomerBudgetIncreaseRequestRepository
        ).count_records_by_customer_member_id_and_status(customer_member_id, status, use_writer=use_writer)
