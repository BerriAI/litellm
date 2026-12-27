from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyCustomerMemberSpendRepository


class DailyCustomerMemberSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyCustomerMemberSpendRepository, client)

    async def upsert_daily_customer_member(self, rows: str) -> int:
        return await self._repository.upsert_daily_customer_member(rows)
