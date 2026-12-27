from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustProxyWorkerHeartbeatRepository


class ProxyWorkerHeartbeatRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustProxyWorkerHeartbeatRepository, client)

    async def beat(self, worker_id: str, hostname: str, newest_migration: str | None, liveness_seconds: int) -> int:
        return await self._repository.beat(worker_id, hostname, newest_migration, liveness_seconds)

    async def prune_heartbeats(self, retention_seconds: float) -> int:
        return await self._repository.prune_heartbeats(retention_seconds)

    async def deregister_worker(self, worker_id: str) -> int:
        return await self._repository.deregister_worker(worker_id)

    async def live_worker_count(self, liveness_seconds: float) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.live_worker_count(liveness_seconds)
        return rust_database.raw_rows(stored)
