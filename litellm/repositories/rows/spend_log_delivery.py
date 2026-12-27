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

    async def reclaim_deliveries(self, snapshot: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.reclaim_deliveries(snapshot)
        return rust_database.raw_rows(stored)

    async def defer_deliveries(self, snapshot: str, error_label: str) -> int:
        return await self._repository.defer_deliveries(snapshot, error_label)

    async def record_failure(
        self, snapshot: str, error_label: str, max_attempts: int
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.record_failure(snapshot, error_label, max_attempts)
        return rust_database.raw_rows(stored)

    async def claim_retries(self, batch_size: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.claim_retries(batch_size)
        return rust_database.raw_rows(stored)

    async def claim_fresh(self, batch_size: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.claim_fresh(batch_size)
        return rust_database.raw_rows(stored)

    async def park_undecodable(self, delivery_ids: Sequence[str]) -> int:
        return await self._repository.park_undecodable(list(delivery_ids))

    async def backlog(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.backlog()
        return rust_database.raw_rows(stored)

    async def cleanup_applied(self, retention_days: int, batch_size: int) -> int:
        return await self._repository.cleanup_applied(retention_days, batch_size)

    async def storage(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.storage()
        return rust_database.raw_rows(stored)

    async def mark_applied(self, delivery_ids: Sequence[str]) -> int:
        return await self._repository.mark_applied(list(delivery_ids))

    async def limit_rollup_lock_wait(self, timeout_ms: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.limit_rollup_lock_wait(timeout_ms)
        return rust_database.raw_rows(stored)
