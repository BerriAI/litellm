# Copyright 2025 CloudZero
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# CHANGELOG: 2025-01-19 - Refactored to use daily spend tables for proper CBF mapping (erik.peterson)
# CHANGELOG: 2025-01-19 - Migrated from pandas to polars for database operations (erik.peterson)
# CHANGELOG: 2025-01-19 - Initial database module for LiteLLM data extraction (erik.peterson)

"""Database connection and data extraction for LiteLLM."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final, Protocol

import polars as pl

from litellm.litellm_core_utils.core_helpers import require_attributes


class _FrameRows(Protocol):
    def to_dicts(self) -> Sequence[Mapping[str, object]]: ...


class LiteLLMDatabase:
    """Handle LiteLLM PostgreSQL database connections and queries."""

    def _ensure_prisma_client(self):
        from litellm.proxy.proxy_server import prisma_client

        """Ensure prisma client is available."""
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )
        return prisma_client

    async def get_usage_data(
        self,
        limit: int | None = None,
        start_time_utc: datetime | None = None,
        end_time_utc: datetime | None = None,
        whole_days: bool = False,
    ) -> pl.DataFrame:
        """Return the rows updated in the requested window, or with whole_days every row of each date they touch."""
        client: Final = self._ensure_prisma_client()

        # Query to get user spend data with team information. Use parameter binding to
        # avoid SQL injection from user-supplied timestamps or limits.
        updated_in_window: Final = """($1::timestamptz IS NULL OR dus.updated_at >= $1::timestamptz)
          AND ($2::timestamptz IS NULL OR dus.updated_at <= $2::timestamptz)"""
        row_filter: Final = (
            f'dus.date IN (SELECT dus.date FROM "LiteLLM_DailyUserSpend" dus WHERE {updated_in_window})'
            if whole_days
            else updated_in_window
        )
        query: Final = f"""
        SELECT
            dus.id,
            dus.date,
            dus.user_id,
            dus.api_key,
            dus.model,
            dus.model_group,
            dus.custom_llm_provider,
            dus.prompt_tokens,
            dus.completion_tokens,
            dus.spend,
            dus.api_requests,
            dus.successful_requests,
            dus.failed_requests,
            dus.cache_creation_input_tokens,
            dus.cache_read_input_tokens,
            dus.created_at,
            dus.updated_at,
            vt.team_id,
            vt.key_alias as api_key_alias,
            tt.team_alias,
            ut.user_email as user_email
        FROM "LiteLLM_DailyUserSpend" dus
        LEFT JOIN "LiteLLM_VerificationToken" vt ON dus.api_key = vt.token
        LEFT JOIN "LiteLLM_TeamTable" tt ON vt.team_id = tt.team_id
        LEFT JOIN "LiteLLM_UserTable" ut ON dus.user_id = ut.user_id
        WHERE {row_filter}
        ORDER BY dus.date DESC, dus.created_at DESC
        """

        params: Final[list[object]] = [
            start_time_utc,
            end_time_utc,
        ]

        if limit is not None:
            try:
                params.append(int(limit))
            except (TypeError, ValueError):
                raise ValueError("limit must be an integer")

        try:
            from litellm.proxy.utils import query_raw_rows

            db_response: Final = await query_raw_rows(
                client.db, query if limit is None else f"{query} LIMIT $3", *params
            )
            from litellm.proxy.spend_tracking.key_metadata_recovery import (
                fill_missing_api_key_aliases,
            )

            usage_rows: Final = (
                require_attributes(db_response, _FrameRows, "to_dicts").to_dicts()
                if isinstance(db_response, pl.DataFrame)
                else db_response
                if isinstance(db_response, list)
                else []
            )
            recovered_rows: Final = await fill_missing_api_key_aliases(client, usage_rows)
            return pl.DataFrame([dict(row) for row in recovered_rows], infer_schema_length=None)
        except Exception as e:
            raise Exception(f"Error retrieving usage data: {e}")
