from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyTagSpendRepository


class DailyTagSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyTagSpendRepository, client)

    async def upsert_daily_tag(self, rows: str) -> int:
        return await self._repository.upsert_daily_tag(rows)

    async def tag_activity(
        self, api_keys: Sequence[str] | None, start_date: str | None, end_date: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.tag_activity(
            list(api_keys) if api_keys is not None else None,
            start_date,
            end_date,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def deprecation_tags(
        self, api_keys: Sequence[str], model: str, start: str, end: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.deprecation_tags(
            list(api_keys), model, start, end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def daily_active_users(
        self, start: str, end: str, tags: Sequence[str], pattern: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.daily_active_users(
            start, end, list(tags), pattern, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def monthly_active_users(
        self, start: str, end: str, tags: Sequence[str], pattern: str | None, periods: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monthly_active_users(
            (start, end), (list(tags), pattern), periods, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def usage_by_tag(
        self, start: str, end: str, tags: Sequence[str], pattern: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.usage_by_tag(
            start, end, list(tags), pattern, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def weekly_active_users(
        self, start: str, end: str, tags: Sequence[str], pattern: str | None, periods: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.weekly_active_users(
            (start, end), (list(tags), pattern), periods, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def distinct_user_agent_tags(
        self, max_tags: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.distinct_user_agent_tags(
            max_tags, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def usage_for_selected_tags(
        self, start: str, end: str, tags: Sequence[str], pattern: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.usage_for_selected_tags(
            start, end, list(tags), pattern, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
