from collections.abc import Mapping, Sequence
from datetime import datetime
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

    async def user_alert_totals(
        self, today: str, month_start: str, baseline_start: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_alert_totals(
            today, month_start, baseline_start, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("daily_spend", "monthly_spend", "baseline_spend"))

    async def cloudzero_usage(
        self, start: datetime | None, end: datetime | None, take: int | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.cloudzero_usage(
            rust_database.utc_instant(start) if start is not None else None,
            rust_database.utc_instant(end) if end is not None else None,
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("created_at", "updated_at"), float_columns=("spend",))

    async def focus_usage(
        self, start: datetime | None, end: datetime | None, take: int | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.focus_usage(
            rust_database.utc_instant(start) if start is not None else None,
            rust_database.utc_instant(end) if end is not None else None,
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("created_at", "updated_at"), float_columns=("spend",))

    async def recorded_router_savings(
        self, start: str, end_day: str, api_key: str | None, user_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.recorded_router_savings(
            start, end_day, api_key, user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("saved",))

    async def roi_by_user_day(
        self, start: str, end: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.roi_by_user_day(
            start, end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def usage_with_top_agent(
        self, start: str, end: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.usage_with_top_agent(
            start, end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
