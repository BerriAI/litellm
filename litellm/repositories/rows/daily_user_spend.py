from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyUserSpendRepository


class DailyUserSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyUserSpendRepository, client)

    async def upsert_daily_user(self, rows: str) -> int:
        return await self._repository.upsert_daily_user(rows)
