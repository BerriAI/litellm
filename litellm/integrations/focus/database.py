"""Database access helpers for Focus export."""

from __future__ import annotations

from datetime import datetime
from typing import Final

import polars as pl

from litellm.repositories import rows as database_rows


class FocusLiteLLMDatabase:
    """Retrieves LiteLLM usage data for Focus export workflows."""

    def _ensure_prisma_client(self):
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            raise RuntimeError(
                "Database not connected. Connect a database to your proxy - "
                "https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )
        return prisma_client

    async def get_usage_data(
        self,
        *,
        limit: int | None = None,
        start_time_utc: datetime | str | None = None,
        end_time_utc: datetime | str | None = None,
    ) -> pl.DataFrame:
        """Return usage data for the requested window."""
        client: Final = self._ensure_prisma_client()
        try:
            take: Final = int(limit) if limit is not None else None
        except (TypeError, ValueError) as exc:
            raise ValueError("limit must be an integer") from exc
        if take is not None and take < 0:
            raise ValueError("limit must be non-negative")

        try:
            from litellm.proxy.spend_tracking.key_metadata_recovery import (
                fill_missing_api_key_aliases,
            )

            start: Final = datetime.fromisoformat(start_time_utc) if isinstance(start_time_utc, str) else start_time_utc
            end: Final = datetime.fromisoformat(end_time_utc) if isinstance(end_time_utc, str) else end_time_utc
            usage_rows: Final = await database_rows.DailyUserSpendRowsRepository(client).focus_usage(start, end, take)
            recovered_rows: Final = await fill_missing_api_key_aliases(client, usage_rows)
            return pl.DataFrame([dict(row) for row in recovered_rows], infer_schema_length=None)
        except Exception as exc:
            raise RuntimeError(f"Error retrieving usage data: {exc}") from exc
