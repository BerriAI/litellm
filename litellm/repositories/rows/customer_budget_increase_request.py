from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustCustomerBudgetIncreaseRequestRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerBudgetIncreaseRequest


class CustomerBudgetIncreaseRequestRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(
            RustCustomerBudgetIncreaseRequestRepository, client
        )

    async def record_by_request_id(
        self, request_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerBudgetIncreaseRequest | None":
        from prisma.models import LiteLLM_CustomerBudgetIncreaseRequest

        stored: Final = await self._repository.record_by_request_id(
            request_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CustomerBudgetIncreaseRequest, stored)

    async def submit(self, values: Mapping[str, object]) -> "LiteLLM_CustomerBudgetIncreaseRequest":
        from prisma.models import LiteLLM_CustomerBudgetIncreaseRequest

        stored: Final = await self._repository.submit(
            encode_fields(
                values,
                (
                    "request_id",
                    "customer_member_id",
                    "requested_max_budget",
                    "expires_at",
                    "reason",
                    "status",
                    "submitted_by",
                    "submitted_at",
                ),
            )
        )
        return LiteLLM_CustomerBudgetIncreaseRequest.model_validate_json(stored)

    async def matching_count(
        self, status: str | None, customer_member_id: str | None, *, use_writer: bool = False
    ) -> int:
        return await self._repository.matching_count(
            status, customer_member_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def matching_page(
        self, status: str | None, customer_member_id: str | None, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_CustomerBudgetIncreaseRequest]":
        from prisma.models import LiteLLM_CustomerBudgetIncreaseRequest

        stored: Final = await self._repository.matching_page(
            status, customer_member_id, skip, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerBudgetIncreaseRequest.model_validate_json(row) for row in stored]

    async def claim_review(
        self, request_id: str, status: str, reviewed_by: str, reviewed_at: datetime, notes: str | None
    ) -> int:
        return await self._repository.claim_review(
            request_id, status, reviewed_by, rust_database.utc(reviewed_at), notes
        )
