from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustProviderDailyBilledSpendRepository


class ProviderDailyBilledSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustProviderDailyBilledSpendRepository, client)

    async def store_provider_bill(self, provider: str, days: Sequence[str], spend: Sequence[float], scope: str) -> int:
        return await self._repository.store_provider_bill(provider, list(days), list(spend), scope)

    async def stored_billing_totals(
        self, provider: str, start: str, end: str, scope: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.stored_billing_totals(
            provider, start, end, scope, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))
