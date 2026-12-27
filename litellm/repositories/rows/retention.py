from datetime import date, datetime, timezone
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustRetentionRepository


def _expiry(value: datetime | str) -> str:
    if isinstance(value, str):
        return value
    utc: Final = value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo is not None else value
    return utc.isoformat(timespec="milliseconds")


class RetentionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustRetentionRepository, client)

    async def delete_expired(self, table: str, cutoff: datetime | str, limit: int) -> int:
        return await self._repository.delete_expired(table, _expiry(cutoff), limit)

    async def count_expired(self, table: str, cutoff: datetime | str, limit: int) -> int:
        return await self._repository.count_expired(table, _expiry(cutoff), limit)

    async def measure_storage(self) -> tuple[int, int, int, int, int]:
        return await self._repository.measure_storage()

    async def analyze(self) -> None:
        await self._repository.analyze()

    async def load_size_state(self, param: str) -> str | None:
        return await self._repository.load_size_state(param)

    async def save_size_state(self, param: str, state: str) -> None:
        await self._repository.save_size_state(param, state)

    async def size_step_cutoff(self, offset: int) -> datetime | None:
        return await self._repository.size_step_cutoff(offset)

    async def is_partitioned(self) -> bool:
        return await self._repository.is_partitioned()

    async def list_partitions(self) -> list[tuple[str, str]]:
        return await self._repository.list_partitions()

    async def ensure_partition(self, name: str, lower: date, upper: date) -> None:
        await self._repository.ensure_partition(name, lower, upper)

    async def drop_partition(self, name: str, bound: str) -> None:
        await self._repository.drop_partition(name, bound)
