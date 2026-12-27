from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final, Literal

from pydantic import ConfigDict, TypeAdapter

from litellm.proxy.utils import PrismaClient
from litellm.repositories import rows as database_rows
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.roi_calculator import ROIReport, ROISyncStatus
from litellm.types.roi_observed import ObservedData

_SYNC_KEY: Final = "roi_calculator_sync"
_REPORT_KEY: Final = "roi_calculator_report"


class _SyncState(LiteLLMBaseModel):
    owner: str
    status: ROISyncStatus
    cancel: bool = False


class _StateRow(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")
    param_value: _SyncState
    expired: bool = False
    last_run_at: datetime


class SyncStore:
    def __init__(
        self,
        prisma: PrismaClient,
        namespace: Literal["roi_calculator", "roi_observed", "roi_oauth_refresh"] = "roi_calculator",
    ) -> None:
        self._settings: Final = database_rows.ConfigRowsRepository(prisma)
        self._sync_key: Final = namespace + "_sync"
        self._report_key: Final = namespace + "_report"

    async def acquire(self, owner: str, status: ROISyncStatus, scheduled_interval: float = 0) -> bool:
        rows: Final = await self._settings.acquire_roi_sync(
            self._sync_key, _SyncState(owner=owner, status=status).model_dump_json(), str(scheduled_interval)
        )
        return bool(rows)

    async def heartbeat(self, owner: str, status: ROISyncStatus) -> bool:
        rows: Final = await self._settings.heartbeat_roi_sync(self._sync_key, owner, status.model_dump_json())
        return bool(rows)

    async def finish(self, owner: str, status: ROISyncStatus, report: ROIReport | ObservedData | None = None) -> bool:
        report_json: Final = (
            report.model_dump_json()
            if isinstance(report, ObservedData)
            else TypeAdapter(ROIReport).dump_json(report).decode()
            if report is not None
            else None
        )
        rows: Final = await self._settings.finish_roi_sync(
            self._sync_key, owner, status.model_dump_json(), report_json, self._report_key
        )
        return bool(rows)

    async def status(self) -> ROISyncStatus | None:
        rows: Final = TypeAdapter(tuple[_StateRow, ...]).validate_python(
            await self._settings.roi_sync_status(self._sync_key)
        )
        if not rows:
            return None
        status: Final = rows[0].param_value.status
        if rows[0].expired and status.running:
            return status.model_copy(
                update=MappingProxyType(
                    {
                        "running": False,
                        "phase": "error",
                        "finished_at": rows[0].last_run_at.replace(tzinfo=timezone.utc).isoformat(),
                        "stage": "Sync interrupted",
                        "error": "The worker stopped responding. Sync again to refresh the report.",
                    }
                )
            )
        return status

    async def cancel(self) -> None:
        await self._settings.cancel_roi_sync(self._sync_key)

    async def clear_report(self) -> None:
        await self._settings.remove_roi_report(self._report_key)
