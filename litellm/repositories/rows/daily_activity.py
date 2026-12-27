from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyActivityRepository
from litellm.types.repositories.daily_activity import DailyActivityTable, ExportType

if TYPE_CHECKING:
    from litellm.repositories.daily_activity_sql import ActivityFilters, ExportCursor
    from litellm.types.repositories.daily_activity import DailyActivityRow


class DailyActivityRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyActivityRepository, client)

    async def report_rows(
        self, filters: ActivityFilters, kind: str, limit: int, page_dates: tuple[str, str] | None
    ) -> Sequence[Mapping[str, object]]:
        result: Final = await self._repository.report_rows(
            filters.arguments(), kind, limit, page_dates, use_writer=rust_database.read_from_writer(False)
        )
        return rust_database.raw_rows(result)

    async def report_pages(
        self, filters: ActivityFilters, kind: str, limit: int
    ) -> tuple[list[tuple[str | None, bytes]], list[str], list[str]]:
        return await self._repository.report_pages(
            filters.arguments(), kind, limit, use_writer=rust_database.read_from_writer(False)
        )

    async def daily_count(
        self,
        filters: ActivityFilters,
    ) -> int:
        return await self._repository.daily_count(filters.arguments(), use_writer=rust_database.read_from_writer(False))

    async def daily_page(self, filters: ActivityFilters, limit: int, offset: int) -> tuple["DailyActivityRow", ...]:
        from prisma import models

        result: Final = await self._repository.daily_page(
            filters.arguments(), limit, offset, use_writer=rust_database.read_from_writer(False)
        )
        match filters.table:
            case DailyActivityTable.USER:
                return tuple(models.LiteLLM_DailyUserSpend.model_validate_json(row) for row in result)
            case DailyActivityTable.TEAM:
                return tuple(models.LiteLLM_DailyTeamSpend.model_validate_json(row) for row in result)
            case DailyActivityTable.ORGANIZATION:
                return tuple(models.LiteLLM_DailyOrganizationSpend.model_validate_json(row) for row in result)
            case DailyActivityTable.TAG:
                return tuple(models.LiteLLM_DailyTagSpend.model_validate_json(row) for row in result)
            case DailyActivityTable.CUSTOMER:
                return tuple(models.LiteLLM_DailyEndUserSpend.model_validate_json(row) for row in result)
            case DailyActivityTable.AGENT:
                return tuple(models.LiteLLM_DailyAgentSpend.model_validate_json(row) for row in result)
            case DailyActivityTable.CUSTOMER_MEMBER:
                return tuple(models.LiteLLM_DailyCustomerMemberSpend.model_validate_json(row) for row in result)

    async def key_page(self, filters: ActivityFilters, limit: int, offset: int) -> Sequence[Mapping[str, object]]:
        result: Final = await self._repository.key_page(
            filters.arguments(), limit, offset, use_writer=rust_database.read_from_writer(False)
        )
        return rust_database.raw_rows(result)

    async def user_page(self, filters: ActivityFilters, limit: int, offset: int) -> Sequence[Mapping[str, object]]:
        result: Final = await self._repository.user_page(
            filters.arguments(), limit, offset, use_writer=rust_database.read_from_writer(False)
        )
        return rust_database.raw_rows(result)

    async def search_keys(self, filters: ActivityFilters, search: str, limit: int) -> Sequence[Mapping[str, object]]:
        result: Final = await self._repository.search_keys(
            filters.arguments(), search, limit, use_writer=rust_database.read_from_writer(False)
        )
        return rust_database.raw_rows(result)

    async def top_keys_for_model(
        self, filters: ActivityFilters, by_group: bool, model: str, limit: int
    ) -> Sequence[Mapping[str, object]]:
        result: Final = await self._repository.top_keys_for_model(
            filters.arguments(), by_group, model, limit, use_writer=rust_database.read_from_writer(False)
        )
        return rust_database.raw_rows(result)

    async def cache_leakage(self, filters: ActivityFilters, limit: int) -> Sequence[Mapping[str, object]]:
        result: Final = await self._repository.cache_leakage(
            filters.arguments(), limit, use_writer=rust_database.read_from_writer(False)
        )
        return rust_database.raw_rows(result)

    async def customer_teams(
        self, filters: ActivityFilters, row_ids: tuple[str, ...] | None
    ) -> Sequence[Mapping[str, object]]:
        result: Final = await self._repository.customer_teams(
            filters.arguments(),
            list(row_ids) if row_ids is not None else None,
            use_writer=rust_database.read_from_writer(False),
        )
        return rust_database.raw_rows(result)

    async def customer_rows(self, filters: ActivityFilters, offset: int, limit: int) -> Sequence[Mapping[str, object]]:
        result: Final = await self._repository.customer_rows(
            filters.arguments(), offset, limit, use_writer=rust_database.read_from_writer(False)
        )
        return rust_database.raw_rows(result)

    async def export_daily(
        self, filters: ActivityFilters, kind: ExportType, after: ExportCursor | None, limit: int, include_metadata: bool
    ) -> Sequence[Mapping[str, object]]:
        from litellm.repositories.daily_activity_sql import EXPORT_METADATA_DROPPED_KEYS

        result: Final = await self._repository.export_daily(
            filters.arguments(),
            kind.value,
            ((after.date, after.entity_id, after.group_key) if after is not None else None, limit),
            sorted(EXPORT_METADATA_DROPPED_KEYS) if include_metadata else None,
            use_writer=rust_database.read_from_writer(False),
        )
        return rust_database.raw_rows(result)
