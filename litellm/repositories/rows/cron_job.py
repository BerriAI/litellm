from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustCronJobRepository

if TYPE_CHECKING:
    pass


class CronJobRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustCronJobRepository, client)

    async def acquire_drain_lock(self, holder: str, expiry: float) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.acquire_drain_lock(holder, expiry)
        return rust_database.raw_rows(stored)

    async def release_drain_lock(self, holder: str, taken_at: str) -> int:
        return await self._repository.release_drain_lock(holder, taken_at)
