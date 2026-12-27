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

    async def owners_by_key(self, keys: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.owners_by_key(list(keys))
        return rust_database.raw_rows(stored)

    async def captured_daily_totals(
        self, start: str, end: str, providers: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.captured_daily_totals(
            start, end, list(providers), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def user_keys_in_window(
        self, user_id: str, first: str, last: str, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_keys_in_window(
            user_id, first, last, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
