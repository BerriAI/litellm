from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustTelemetryReportRepository


class TelemetryReportRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustTelemetryReportRepository, client)

    async def prune_reports(self, retention_days: int) -> int:
        return await self._repository.prune_reports(retention_days)

    async def reports_after(self, window_end: float, report_id: str, page_size: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.reports_after(window_end, report_id, page_size)
        return rust_database.raw_rows(stored)

    async def save_report(self, report_id: str, window_start: float, window_end: float, payload: str) -> int:
        return await self._repository.save_report(report_id, window_start, window_end, payload)
