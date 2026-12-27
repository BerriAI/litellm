from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_records
from litellm.rust_bridge._rust import RustDailyGatewayRequestsRepository


class DailyGatewayRequestsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyGatewayRequestsRepository, client)

    async def add_route_counts(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.add_route_counts(
            encode_records(rows, ("date", "category", "route", "status_code", "successful_requests", "failed_requests"))
        )
