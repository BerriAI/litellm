from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyUserSpendRepository


class DailyUserSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyUserSpendRepository, client)

    async def upsert_daily_user(self, rows: str) -> int:
        return await self._repository.upsert_daily_user(rows)

    async def keys_using_model(
        self, model: str, start: str, end: str, offset: int, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.keys_using_model(
            model, (start, end), (offset, take), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
