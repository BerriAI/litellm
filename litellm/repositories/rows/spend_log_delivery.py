from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSpendLogDeliveryRepository


class SpendLogDeliveryRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSpendLogDeliveryRepository, client)

    async def has_delivery(self, delivery_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.has_delivery(delivery_id)
        return rust_database.raw_rows(stored)
