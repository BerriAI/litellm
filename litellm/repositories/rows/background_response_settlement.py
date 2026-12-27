from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustBackgroundResponseSettlementRepository


class BackgroundResponseSettlementRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustBackgroundResponseSettlementRepository, client)

    async def claim_response(self, response_id: str) -> int:
        return await self._repository.claim_response(response_id)

    async def release_response(self, response_id: str) -> int:
        return await self._repository.release_response(response_id)
