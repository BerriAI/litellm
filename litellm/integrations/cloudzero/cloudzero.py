import asyncio
import os
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, cast

from typing_extensions import TypedDict, Unpack

import litellm
from litellm._logging import verbose_logger
from litellm.constants import CLOUDZERO_EXPORT_INTERVAL_MINUTES
from litellm.integrations.custom_logger import CustomLogger

if TYPE_CHECKING:
    from apscheduler.schedulers.asyncio import AsyncIOScheduler
else:
    AsyncIOScheduler = Any


class _CustomLoggerOptions(TypedDict, total=False, extra_items=object):
    pass


class CloudZeroLogger(CustomLogger):
    """
    CloudZero Logger for exporting LiteLLM usage data to CloudZero AnyCost API.

    Environment Variables:
        CLOUDZERO_API_KEY: CloudZero API key for authentication
        CLOUDZERO_CONNECTION_ID: CloudZero connection ID for data submission
        CLOUDZERO_TIMEZONE: Timezone for date handling (default: UTC)
    """

    def __init__(
        self,
        api_key: str | None = None,
        connection_id: str | None = None,
        timezone: str | None = None,
        **kwargs: Unpack[_CustomLoggerOptions],
    ):
        """Initialize CloudZero logger with configuration from parameters or environment variables."""
        super().__init__(**kwargs)

        # Get configuration from parameters first, fall back to environment variables
        self.api_key = api_key or os.getenv("CLOUDZERO_API_KEY")
        self.connection_id = connection_id or os.getenv("CLOUDZERO_CONNECTION_ID")
        self.timezone = timezone or os.getenv("CLOUDZERO_TIMEZONE", "UTC")
        verbose_logger.debug(
            "CloudZero Logger initialized with connection ID: %s, timezone: %s", self.connection_id, self.timezone
        )

    async def initialize_cloudzero_export_job(self):
        """
        Handler for initializing CloudZero export job.

        Runs when CloudZero logger starts up.

        - If redis cache is available, we use the pod lock manager to acquire a lock and export the data.
            - Ensures only one pod exports the data at a time.
        - If redis cache is not available, we export the data directly.
        """
        from litellm.constants import (
            CLOUDZERO_EXPORT_USAGE_DATA_JOB_NAME,
        )
        from litellm.proxy.proxy_server import proxy_logging_obj

        pod_lock_manager: Final = proxy_logging_obj.db_spend_update_writer.pod_lock_manager

        # if using redis, ensure only one pod exports the data at a time
        if pod_lock_manager and pod_lock_manager.redis_cache:
            if await pod_lock_manager.acquire_lock(cronjob_id=CLOUDZERO_EXPORT_USAGE_DATA_JOB_NAME):
                try:
                    await self._hourly_usage_data_export()
                finally:
                    await pod_lock_manager.release_lock(cronjob_id=CLOUDZERO_EXPORT_USAGE_DATA_JOB_NAME)
        else:
            # if not using redis, export the data directly
            await self._hourly_usage_data_export()

    async def _hourly_usage_data_export(self):
        """
        Exports every day with usage in the last two intervals to CloudZero.
        """
        from datetime import timedelta, timezone

        current_time_utc: Final = datetime.now(timezone.utc)
        # Mitigates the possibility of missing spend if an hour is skipped due to a restart in an ephemeral environment
        one_hour_ago_utc: Final = current_time_utc - timedelta(minutes=CLOUDZERO_EXPORT_INTERVAL_MINUTES * 2)
        await self.export_usage_data(
            operation="replace_hourly",
            start_time_utc=one_hour_ago_utc,
            end_time_utc=current_time_utc,
        )

    async def export_usage_data(
        self,
        limit: int | None = None,
        operation: str = "replace_hourly",
        start_time_utc: datetime | None = None,
        end_time_utc: datetime | None = None,
    ):
        """
        Exports the usage data to CloudZero.

        - Reads data from the DB
        - Transforms the data to the CloudZero format
        - Sends the data to CloudZero

        Rows are stamped with their day's midnight, so "replace_hourly" replaces whole days and is sent whole days.

        Args:
            limit: Optional limit on number of records to export
            operation: CloudZero operation type ("replace_hourly" or "sum")
        """
        from litellm.integrations.cloudzero.cz_stream_api import CloudZeroStreamer
        from litellm.integrations.cloudzero.database import LiteLLMDatabase
        from litellm.integrations.cloudzero.transform import CBFTransformer

        try:
            verbose_logger.debug("CloudZero Logger: Starting usage data export")

            # Validate required configuration
            if not self.api_key or not self.connection_id:
                raise ValueError(
                    "CloudZero configuration missing. Please set CLOUDZERO_API_KEY and CLOUDZERO_CONNECTION_ID environment variables."
                )

            # Initialize database connection and load data
            database: Final = LiteLLMDatabase()
            verbose_logger.debug("CloudZero Logger: Loading usage data from database")
            data: Final = await database.get_usage_data(
                limit=limit,
                start_time_utc=start_time_utc,
                end_time_utc=end_time_utc,
                whole_days=operation == "replace_hourly",
            )

            if data.is_empty():
                verbose_logger.debug("CloudZero Logger: No usage data found to export")
                return

            verbose_logger.debug("CloudZero Logger: Processing %s records", len(data))

            streamer: Final = CloudZeroStreamer(
                api_key=self.api_key,
                connection_id=self.connection_id,
                user_timezone=self.timezone,
            )

            def transform_and_send() -> None:
                cbf_data: Final = CBFTransformer().transform(data)

                if cbf_data.is_empty():
                    verbose_logger.warning("CloudZero Logger: No valid data after transformation")
                    return

                verbose_logger.debug("CloudZero Logger: Transmitting %s records to CloudZero", len(cbf_data))
                streamer.send_batched(cbf_data, operation=operation)

                verbose_logger.debug("CloudZero Logger: Successfully exported %s records to CloudZero", len(cbf_data))

            await asyncio.to_thread(transform_and_send)

        except Exception as e:
            verbose_logger.error("CloudZero Logger: Error exporting usage data: %s", e)
            raise

    async def dry_run_export_usage_data(self, limit: int | None = 10000) -> Mapping[str, object]:
        """
        Returns the data that would be exported to CloudZero without actually sending it.

        Args:
            limit: Limit number of records to display (default: 10000)

        Returns:
            dict: Contains usage_data, cbf_data, and summary statistics
        """
        from litellm.integrations.cloudzero.database import LiteLLMDatabase
        from litellm.integrations.cloudzero.transform import CBFTransformer

        try:
            verbose_logger.debug("CloudZero Logger: Starting dry run export")

            # Initialize database connection and load data
            database: Final = LiteLLMDatabase()
            verbose_logger.debug("CloudZero Logger: Loading usage data for dry run")
            data: Final = await database.get_usage_data(limit=limit)

            if data.is_empty():
                verbose_logger.warning("CloudZero Dry Run: No usage data found")
                return {
                    "usage_data": [],
                    "cbf_data": [],
                    "summary": {
                        "total_records": 0,
                        "total_cost": 0,
                        "total_tokens": 0,
                        "unique_accounts": 0,
                        "unique_services": 0,
                    },
                }

            verbose_logger.debug("CloudZero Dry Run: Processing %s records...", len(data))

            # Convert usage data to dict format for response
            usage_data_sample: Final = data.head(50).to_dicts()  # Return first 50 rows

            # Transform data to CloudZero CBF format
            transformer: Final = CBFTransformer()
            cbf_data: Final = transformer.transform(data)

            if cbf_data.is_empty():
                verbose_logger.warning("CloudZero Dry Run: No valid data after transformation")
                return {
                    "usage_data": usage_data_sample,
                    "cbf_data": [],
                    "summary": {
                        "total_records": len(usage_data_sample),
                        "total_cost": sum(row.get("spend", 0) for row in usage_data_sample),
                        "total_tokens": sum(
                            row.get("prompt_tokens", 0) + row.get("completion_tokens", 0) for row in usage_data_sample
                        ),
                        "unique_accounts": 0,
                        "unique_services": 0,
                    },
                }

            # Convert CBF data to dict format for response
            cbf_data_dict: Final = cbf_data.to_dicts()

            # Calculate summary statistics
            total_cost: Final = sum(record.get("cost/cost", 0) for record in cbf_data_dict)
            unique_accounts: Final = len(
                set(record.get("resource/account", "") for record in cbf_data_dict if record.get("resource/account"))
            )
            unique_services: Final = len(
                set(record.get("resource/service", "") for record in cbf_data_dict if record.get("resource/service"))
            )
            total_tokens: Final = sum(record.get("usage/amount", 0) for record in cbf_data_dict)

            verbose_logger.debug("CloudZero Logger: Dry run completed for %s records", len(cbf_data))

            return {
                "usage_data": usage_data_sample,
                "cbf_data": cbf_data_dict,
                "summary": {
                    "total_records": len(cbf_data_dict),
                    "total_cost": total_cost,
                    "total_tokens": total_tokens,
                    "unique_accounts": unique_accounts,
                    "unique_services": unique_services,
                },
            }

        except Exception as e:
            verbose_logger.error("CloudZero Logger: Error in dry run export: %s", e)
            verbose_logger.error("CloudZero Dry Run Error: %s", e)
            raise

    @staticmethod
    async def init_cloudzero_background_job(scheduler: AsyncIOScheduler):
        """
        Initialize the CloudZero background job.

        Starts the background job that exports the usage data to CloudZero every hour.
        """
        from litellm.constants import CLOUDZERO_EXPORT_INTERVAL_MINUTES
        from litellm.integrations.custom_logger import CustomLogger

        prometheus_loggers: Final[list[CustomLogger]] = litellm.logging_callback_manager.get_custom_loggers_for_type(
            callback_type=CloudZeroLogger
        )
        # we need to get the initialized prometheus logger instance(s) and call logger.initialize_remaining_budget_metrics() on them
        verbose_logger.debug("found %s cloudzero loggers", len(prometheus_loggers))
        if len(prometheus_loggers) > 0:
            cloudzero_logger: Final = cast(CloudZeroLogger, prometheus_loggers[0])
            verbose_logger.debug(
                "Initializing remaining budget metrics as a cron job executing every %s minutes"
                % CLOUDZERO_EXPORT_INTERVAL_MINUTES
            )
            scheduler.add_job(
                cloudzero_logger.initialize_cloudzero_export_job,
                "interval",
                minutes=CLOUDZERO_EXPORT_INTERVAL_MINUTES,
            )
