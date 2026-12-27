from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_records
from litellm.rust_bridge._rust import RustGatewayRequestRepository


class GatewayRequestRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustGatewayRequestRepository, client)

    async def increment(self, rows: Sequence[Mapping[str, object]]) -> None:
        await self._repository.record_counts(
            encode_records(rows, ("date", "category", "route", "status_code", "successful_requests", "failed_requests"))
        )
