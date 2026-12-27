from collections.abc import Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustProviderDailyBilledSpendRepository


class ProviderDailyBilledSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustProviderDailyBilledSpendRepository, client)

    async def store_provider_bill(self, provider: str, days: Sequence[str], spend: Sequence[float], scope: str) -> int:
        return await self._repository.store_provider_bill(provider, list(days), list(spend), scope)
