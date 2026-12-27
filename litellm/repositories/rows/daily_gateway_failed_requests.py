from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyGatewayFailedRequestsRepository


class DailyGatewayFailedRequestsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyGatewayFailedRequestsRepository, client)

    async def gateway_activity(
        self, start_date: str, end_date: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.gateway_activity(
            start_date, end_date, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
