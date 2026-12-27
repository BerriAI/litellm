from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyOrganizationSpendRepository


class DailyOrganizationSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyOrganizationSpendRepository, client)

    async def upsert_daily_org(self, rows: str) -> int:
        return await self._repository.upsert_daily_org(rows)
