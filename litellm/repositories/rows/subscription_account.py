from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustSubscriptionAccountRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SubscriptionAccountTable


class SubscriptionAccountRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSubscriptionAccountRepository, client)

    async def records_by_created_at_asc(
        self, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_SubscriptionAccountTable]":
        from prisma.models import LiteLLM_SubscriptionAccountTable

        stored: Final = await self._repository.records_by_created_at_asc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_SubscriptionAccountTable.model_validate_json(row) for row in stored]

    async def record_by_subscription_account_id(
        self, subscription_account_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_SubscriptionAccountTable | None":
        from prisma.models import LiteLLM_SubscriptionAccountTable

        stored: Final = await self._repository.record_by_subscription_account_id(
            subscription_account_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_SubscriptionAccountTable, stored)

    async def insert_account(self, values: Mapping[str, object]) -> "LiteLLM_SubscriptionAccountTable":
        from prisma.models import LiteLLM_SubscriptionAccountTable

        stored: Final = await self._repository.insert_account(
            encode_fields(
                values,
                (
                    "custom_llm_provider",
                    "account_id",
                    "monthly_fee",
                    "currency",
                    "billing_period_start",
                    "label",
                    "created_by",
                    "updated_by",
                ),
            )
        )
        return LiteLLM_SubscriptionAccountTable.model_validate_json(stored)

    async def change_fee(
        self, subscription_account_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_SubscriptionAccountTable | None":
        from prisma.models import LiteLLM_SubscriptionAccountTable

        stored: Final = await self._repository.change_fee(
            subscription_account_id,
            encode_fields(changes, ("monthly_fee", "currency", "billing_period_start", "label", "updated_by")),
        )
        return rust_database.decode(LiteLLM_SubscriptionAccountTable, stored)

    async def remove_account(self, subscription_account_id: str) -> "LiteLLM_SubscriptionAccountTable | None":
        from prisma.models import LiteLLM_SubscriptionAccountTable

        stored: Final = await self._repository.remove_account(subscription_account_id)
        return rust_database.decode(LiteLLM_SubscriptionAccountTable, stored)
