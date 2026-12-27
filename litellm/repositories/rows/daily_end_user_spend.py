from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyEndUserSpendRepository


class DailyEndUserSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyEndUserSpendRepository, client)

    async def customers_for_key_defaults(
        self, user_ids: Sequence[str], budget_ids: Sequence[str]
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.customers_for_key_defaults(list(user_ids), list(budget_ids))
        return rust_database.raw_rows(stored)

    async def upsert_daily_end_user(self, rows: str) -> int:
        return await self._repository.upsert_daily_end_user(rows)
