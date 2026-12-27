from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyAgentSpendRepository


class DailyAgentSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyAgentSpendRepository, client)

    async def upsert_daily_agent(self, rows: str) -> int:
        return await self._repository.upsert_daily_agent(rows)
