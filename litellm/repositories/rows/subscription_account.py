from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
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
