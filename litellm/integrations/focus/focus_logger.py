"""Focus export logger orchestrating DB pull/transform/upload."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, ClassVar, Final, cast

from typing_extensions import TypedDict, Unpack

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger

from .destinations import FocusTimeWindow
from .settings import FocusExportSettings

if TYPE_CHECKING:
    import polars as pl
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager

    from .export_engine import FocusExportEngine
    from .overrides import SupportsListDeployments
else:
    AsyncIOScheduler = Any

FOCUS_USAGE_DATA_JOB_NAME: Final = "focus_export_usage_data"
DEFAULT_DRY_RUN_LIMIT: Final = 500
MAX_EXPORT_SPAN: Final = timedelta(days=31)


@dataclass(frozen=True, slots=True)
class FocusWindowExport:
    """One window of a manual export and how many FOCUS rows it uploaded; 0 means no file was written."""

    window: FocusTimeWindow
    rows: int


def resolve_export_frequency(settings: FocusExportSettings, configured: str | None) -> str:
    """FOCUS_FREQUENCY (default hourly) on the daily source. The spend_logs source writes one file per charge
    period, so FOCUS_FREQUENCY may only restate the granularity there."""
    requested: Final = (configured or "").strip().lower()
    match settings.source:
        case "daily_spend":
            return requested or "hourly"
        case "spend_logs":
            if requested and requested != settings.data_granularity:
                raise ValueError(
                    f"FOCUS_FREQUENCY='{requested}' doesn't apply to FOCUS_SOURCE=spend_logs, which writes one file "
                    f"per {settings.data_granularity} charge period. Unset it or set it to "
                    f"'{settings.data_granularity}'"
                )
            return settings.data_granularity


def _bucket_step(frequency: str) -> timedelta:
    match frequency:
        case "hourly":
            return timedelta(hours=1)
        case "daily":
            return timedelta(days=1)
        case _:
            raise ValueError(f"Manual FOCUS exports need FOCUS_FREQUENCY=hourly or daily, got '{frequency}'")


def _to_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _floor(moment: datetime, step: timedelta) -> datetime:
    hour_start: Final = _to_utc(moment).replace(minute=0, second=0, microsecond=0)
    return hour_start if step == timedelta(hours=1) else hour_start.replace(hour=0)


def last_closed_window(*, frequency: str, now: datetime) -> FocusTimeWindow:
    """The most recent whole bucket before ``now``, which is the window the scheduler exports."""
    step: Final = _bucket_step(frequency)
    end: Final = _floor(now, step)
    return FocusTimeWindow(start_time=end - step, end_time=end, frequency=frequency)


def aligned_windows(
    *, start_time_utc: datetime, end_time_utc: datetime, frequency: str, now: datetime
) -> tuple[FocusTimeWindow, ...]:
    """Split [start, end) into the windows the scheduler exports, widened to whole buckets and stopping before the
    bucket that is still open at ``now``."""
    step: Final = _bucket_step(frequency)
    start: Final = _floor(start_time_utc, step)
    end_floor: Final = _floor(end_time_utc, step)
    widened_end: Final = end_floor if end_floor == _to_utc(end_time_utc) else end_floor + step
    end: Final = min(widened_end, _floor(now, step))
    if end - start > MAX_EXPORT_SPAN:
        raise ValueError(
            f"Manual FOCUS export spans {(end - start).days} days; the limit is {MAX_EXPORT_SPAN.days} days"
        )
    count: Final = max(0, (end - start) // step)
    return tuple(
        FocusTimeWindow(start_time=start + index * step, end_time=start + (index + 1) * step, frequency=frequency)
        for index in range(count)
    )


def check_deployment_overrides(settings: FocusExportSettings, router: SupportsListDeployments | None) -> None:
    """Log every ``model_info.focus`` block the export will ignore, without stopping proxy startup."""
    from .overrides import deployments_with_overrides

    with_overrides: Final = deployments_with_overrides(router)
    if with_overrides and settings.source != "spend_logs":
        verbose_logger.warning(
            "Ignoring model_info.focus on deployments %s: it needs FOCUS_SOURCE=spend_logs, since the daily spend "
            "table has no deployment id",
            ", ".join(with_overrides),
        )


class _CustomLoggerOptions(TypedDict, total=False, extra_items=object):
    pass


class FocusLogger(CustomLogger):
    """Coordinates Focus export jobs across transformer/serializer/destination layers."""

    export_job_name: ClassVar[str] = FOCUS_USAGE_DATA_JOB_NAME

    def __init__(
        self,
        *,
        provider: str | None = None,
        export_format: str | None = None,
        frequency: str | None = None,
        cron_offset_minute: int | None = None,
        interval_seconds: int | None = None,
        prefix: str | None = None,
        destination_config: Mapping[str, str | None] | None = None,
        settings: FocusExportSettings | None = None,
        **kwargs: Unpack[_CustomLoggerOptions],
    ) -> None:
        super().__init__(**kwargs)
        self.settings: Final = settings or FocusExportSettings()
        self.provider = (provider or os.getenv("FOCUS_PROVIDER") or "s3").lower()
        self.export_format = (export_format or os.getenv("FOCUS_FORMAT") or "parquet").lower()
        self.frequency = resolve_export_frequency(self.settings, frequency or os.getenv("FOCUS_FREQUENCY"))
        self.cron_offset_minute = (
            cron_offset_minute if cron_offset_minute is not None else int(os.getenv("FOCUS_CRON_OFFSET", "5"))
        )
        raw_interval: Final = interval_seconds if interval_seconds is not None else os.getenv("FOCUS_INTERVAL_SECONDS")
        self.interval_seconds: int | None = None
        if raw_interval is not None:
            try:
                self.interval_seconds = int(raw_interval)
            except (ValueError, TypeError):
                verbose_logger.warning(
                    "Invalid FOCUS_INTERVAL_SECONDS value: %s, ignoring",
                    raw_interval,
                )
        env_prefix: Final = os.getenv("FOCUS_PREFIX")
        self.prefix: str = prefix if prefix is not None else (env_prefix if env_prefix else "focus_exports")

        self._destination_config = destination_config
        self._engine: FocusExportEngine | None = None

    def _ensure_engine(self) -> FocusExportEngine:
        """Instantiate the heavy export engine lazily."""
        if self._engine is None:
            from .export_engine import FocusExportEngine

            self._engine = FocusExportEngine(
                provider=self.provider,
                export_format=self.export_format,
                prefix=self.prefix,
                destination_config=self._destination_config,
                settings=self.settings,
            )
        return self._engine

    async def export_usage_data(
        self,
        *,
        limit: int | None = None,
        start_time_utc: datetime | None = None,
        end_time_utc: datetime | None = None,
    ) -> None:
        """Public hook to trigger export immediately.

        When called without time bounds (manual /vantage/export with no
        start/end), exports **all** available data instead of the last
        scheduled window.  The hourly/daily window only applies to
        automatic scheduler runs.
        """
        if bool(start_time_utc) ^ bool(end_time_utc):
            raise ValueError("start_time_utc and end_time_utc must be provided together")

        if start_time_utc and end_time_utc:
            window: Final = FocusTimeWindow(
                start_time=start_time_utc,
                end_time=end_time_utc,
                frequency=self.frequency,
            )
            await self._export_window(window=window, limit=limit)
        else:
            # No time bounds → export all available data
            await self._export_all(limit=limit)

    async def dry_run_export_usage_data(self, limit: int | None = DEFAULT_DRY_RUN_LIMIT) -> dict[str, object]:
        """Return transformed data without uploading."""
        engine: Final = self._ensure_engine()
        return await engine.dry_run_export_usage_data(limit=limit)

    async def preview(
        self,
        *,
        limit: int | None = DEFAULT_DRY_RUN_LIMIT,
        start_time_utc: datetime | None = None,
        end_time_utc: datetime | None = None,
    ) -> pl.DataFrame:
        """Return the FOCUS rows an export of the window would upload, without uploading them."""
        engine: Final = self._ensure_engine()
        return await engine.preview(limit=limit, start_time_utc=start_time_utc, end_time_utc=end_time_utc)

    async def export_range(
        self,
        *,
        start_time_utc: datetime,
        end_time_utc: datetime,
        limit: int | None = None,
        now: datetime | None = None,
    ) -> tuple[FocusWindowExport, ...]:
        """Export every scheduler-sized window covering [start, end), e.g. to backfill history."""
        windows: Final = aligned_windows(
            start_time_utc=start_time_utc,
            end_time_utc=end_time_utc,
            frequency=self.frequency,
            now=now or datetime.now(timezone.utc),
        )
        return tuple(
            [
                FocusWindowExport(window=window, rows=await self._upload_window(window=window, limit=limit))
                for window in windows
            ]
        )

    async def initialize_focus_export_job(self) -> None:
        """Entry point for scheduler jobs to run export cycle with locking."""
        from litellm.proxy.proxy_server import proxy_logging_obj

        pod_lock_manager: PodLockManager | None = None
        if proxy_logging_obj is not None:
            writer: Final[object] = getattr(proxy_logging_obj, "db_spend_update_writer", None)
            if writer is not None:
                pod_lock_manager = getattr(writer, "pod_lock_manager", None)

        if pod_lock_manager and pod_lock_manager.redis_cache:
            acquired: Final = await pod_lock_manager.acquire_lock(cronjob_id=self.export_job_name)
            if not acquired:
                verbose_logger.debug("Focus export: unable to acquire pod lock")
                return
            try:
                await self._run_scheduled_export()
            finally:
                await pod_lock_manager.release_lock(cronjob_id=self.export_job_name)
        else:
            await self._run_scheduled_export()

    @staticmethod
    async def init_focus_export_background_job(
        scheduler: AsyncIOScheduler,
    ) -> None:
        """Register the export cron/interval job with the provided scheduler."""

        # Use exact type match to exclude subclasses like VantageLogger,
        # which have their own dedicated scheduling method.
        focus_loggers: Final[list[CustomLogger]] = [
            cb
            for cb in litellm.logging_callback_manager.get_custom_loggers_for_type(callback_type=FocusLogger)
            if type(cb) is FocusLogger
        ]
        if not focus_loggers:
            verbose_logger.debug("No Focus export logger registered; skipping scheduler")
            return

        focus_logger: Final = cast(FocusLogger, focus_loggers[0])
        from litellm.proxy.proxy_server import llm_router

        check_deployment_overrides(focus_logger.settings, llm_router)
        trigger_kwargs: Final = focus_logger._build_scheduler_trigger()
        scheduler.add_job(
            focus_logger.initialize_focus_export_job,
            **trigger_kwargs,
        )

    def _build_scheduler_trigger(self) -> dict[str, str | int | None]:
        """Return scheduler configuration for the selected frequency."""
        if self.frequency == "interval":
            seconds: Final = self.interval_seconds or 60
            return {"trigger": "interval", "seconds": seconds}

        # a cron trigger given timezone None runs on the host's clock rather than the scheduler's UTC
        if self.frequency == "hourly":
            minute = max(0, min(59, self.cron_offset_minute))
            return {"trigger": "cron", "minute": minute, "second": 0, "timezone": None}

        if self.frequency == "daily":
            total_minutes: Final = max(0, self.cron_offset_minute)
            hour: Final = min(23, total_minutes // 60)
            minute = min(59, total_minutes % 60)
            return {"trigger": "cron", "hour": hour, "minute": minute, "second": 0, "timezone": None}

        raise ValueError(f"Unsupported frequency: {self.frequency}")

    async def _run_scheduled_export(self) -> None:
        """Execute the scheduled export for the configured window."""
        window: Final = self._compute_time_window(datetime.now(timezone.utc))
        await self._export_window(window=window, limit=None)

    async def _export_all(
        self,
        *,
        limit: int | None,
    ) -> None:
        """Export all available data without a time window filter."""
        engine: Final = self._ensure_engine()
        await engine.export_all(limit=limit)

    async def _export_window(
        self,
        *,
        window: FocusTimeWindow,
        limit: int | None,
    ) -> None:
        engine: Final = self._ensure_engine()
        await engine.export_window(window=window, limit=limit)

    async def _upload_window(self, *, window: FocusTimeWindow, limit: int | None) -> int:
        engine: Final = self._ensure_engine()
        return await engine.upload_window(window=window, limit=limit)

    def _compute_time_window(self, now: datetime) -> FocusTimeWindow:
        """Derive the time window to export based on configured frequency."""
        now_utc: Final = now.astimezone(timezone.utc)
        if self.frequency == "hourly":
            end_time = now_utc.replace(minute=0, second=0, microsecond=0)
            start_time = end_time - timedelta(hours=1)
        elif self.frequency == "daily":
            end_time = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
            start_time = end_time - timedelta(days=1)
        elif self.frequency == "interval":
            interval: Final = timedelta(seconds=self.interval_seconds or 60)
            end_time = now_utc
            start_time = end_time - interval
        else:
            raise ValueError(f"Unsupported frequency: {self.frequency}")
        return FocusTimeWindow(
            start_time=start_time,
            end_time=end_time,
            frequency=self.frequency,
        )


__all__ = (
    "FocusLogger",
    "FocusWindowExport",
    "aligned_windows",
    "check_deployment_overrides",
    "last_closed_window",
    "resolve_export_frequency",
)
