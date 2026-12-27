import asyncio
import os
import uuid
import zlib
from collections import Counter
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import isclose
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from integration.spend._daily_activity_fixtures import (
    seed_daily_activity_fixture,
    seed_daily_tag_activity_fixture,
    seed_daily_tag_float_tie_fixture,
    seed_daily_team_exclusion_fixture,
    seed_daily_team_unassigned_fixture,
    seed_daily_user_page_fixture,
)
from prisma import Prisma
from psycopg import sql
from pydantic import TypeAdapter
from pytest_mock import MockerFixture

from litellm import constants
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.common_daily_activity import (
    get_daily_activity_aggregated,
    get_user_daily_report,
)
from litellm.proxy.management_endpoints.daily_activity_routes import (
    get_daily_activity_llm_router,
    get_daily_activity_prisma_client,
    get_daily_activity_repository,
    router,
)
from litellm.repositories import transactions
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.daily_activity_repository import DailyActivityDatabase, DailyActivityRepository
from litellm.repositories.daily_activity_sql import ActivityFilters
from litellm.repositories.rows.daily_activity import DailyActivityRowsRepository
from litellm.types.proxy.management_endpoints.common_daily_activity import SpendAnalyticsPaginatedResponse
from litellm.types.repositories.daily_activity import (
    DailyActivityProxyReads,
    DailyActivityScope,
    DailyActivityTable,
    ExportType,
    KeyMetadataRow,
    SpendLogsWindow,
)
from tests.integration._support.prisma_clients import connected_proxy_database


@dataclass(frozen=True, slots=True)
class _TagRollupMetrics:
    tag: str | None
    date: str
    spend: float
    api_requests: int
    prompt_tokens: int


@dataclass(frozen=True, slots=True)
class _TagApiKeyCount:
    tag: str | None
    distinct_api_keys: int


@dataclass(frozen=True, slots=True)
class _TagKeyMembershipCount:
    api_key: str
    tag_count: int


@dataclass(frozen=True, slots=True)
class _TagFloatSpend:
    api_key: str
    spend: float


@dataclass(frozen=True, slots=True)
class _TagRankedKey:
    api_key: str


@dataclass(frozen=True, slots=True)
class _TagDistinctKeyCount:
    total_api_keys: int


_TAG_ROLLUP_METRICS_ADAPTER: Final = TypeAdapter(tuple[_TagRollupMetrics, ...])
_TAG_API_KEY_COUNT_ADAPTER: Final = TypeAdapter(tuple[_TagApiKeyCount, ...])
_TAG_KEY_MEMBERSHIP_COUNT_ADAPTER: Final = TypeAdapter(tuple[_TagKeyMembershipCount, ...])
_TAG_FLOAT_SPEND_ADAPTER: Final = TypeAdapter(tuple[_TagFloatSpend, ...])
_TAG_RANKED_KEY_ADAPTER: Final = TypeAdapter(tuple[_TagRankedKey, ...])
_TAG_DISTINCT_KEY_COUNT_ADAPTER: Final = TypeAdapter(tuple[_TagDistinctKeyCount, ...])


def _scoped_url(url: str, schema: str) -> str:
    parsed: Final = urlsplit(url)
    return urlunsplit(parsed._replace(query=urlencode({**dict(parse_qsl(parsed.query)), "schema": schema})))


@asynccontextmanager
async def _daily_activity_database(
    *,
    single_connection: bool = False,
    include_tag_activity: bool = False,
    include_tag_float_tie_activity: bool = False,
    include_team_unassigned_activity: bool = False,
    include_team_exclusion_activity: bool = False,
    include_user_page_activity: bool = False,
) -> AsyncIterator[Prisma]:
    schema: Final = f"integration_{uuid.uuid4().hex}"
    url: Final = os.environ["DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as setup:
        setup.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with psycopg.connect(url) as connection:
                seed_daily_activity_fixture(
                    connection,
                    schema=schema,
                    ptu_sentinel_api_key=constants.PTU_SENTINEL_API_KEY,
                )
                if include_tag_activity:
                    seed_daily_tag_activity_fixture(connection, schema=schema)
                if include_tag_float_tie_activity:
                    seed_daily_tag_float_tie_fixture(connection, schema=schema)
                if include_team_unassigned_activity:
                    seed_daily_team_unassigned_fixture(
                        connection, schema=schema, ptu_sentinel_api_key=constants.PTU_SENTINEL_API_KEY
                    )
                if include_team_exclusion_activity:
                    seed_daily_team_exclusion_fixture(connection, schema=schema)
                if include_user_page_activity:
                    seed_daily_user_page_fixture(connection, schema=schema)
            scoped_url: Final = _scoped_url(url, schema)
            database: Final = Prisma(datasource={"url": scoped_url})
            await database.connect()
            try:
                async with connected_proxy_database(scoped_url, writer_connections=1 if single_connection else 4):
                    yield database
            finally:
                await database.disconnect()
        finally:
            setup.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@dataclass(frozen=True, slots=True)
class _PrismaDatabase:
    db: Prisma

    @property
    def read_db(self) -> Prisma:
        return self.db


@dataclass(frozen=True, slots=True)
class _ProxyReads(DailyActivityProxyReads):
    database: Prisma

    async def recover_key_metadata(
        self, resolved: Mapping[str, KeyMetadataRow], api_keys: frozenset[str], window: SpendLogsWindow | None
    ) -> Mapping[str, KeyMetadataRow]:
        user_ids: Final = frozenset(row.user_id for row in resolved.values() if row.user_id)
        user_rows: Final = await find_many_in(self.database.litellm_usertable, "user_id", user_ids) if user_ids else ()
        user_emails: Final = MappingProxyType({row.user_id: row.user_email for row in user_rows if row.user_email})
        return MappingProxyType(
            {
                key: KeyMetadataRow(
                    api_key=row.api_key,
                    key_alias=row.key_alias,
                    team_id=row.team_id,
                    user_id=row.user_id,
                    user_email=row.user_email or user_emails.get(row.user_id),
                    key_exists=row.key_exists,
                    tags=row.tags,
                )
                for key, row in resolved.items()
            }
        )


def _repository(database: Prisma) -> DailyActivityRepository:
    client: Final = cast(DailyActivityDatabase, _PrismaDatabase(database))
    return DailyActivityRepository(client, proxy_reads=_ProxyReads(database))


def _scope(
    table: DailyActivityTable,
    entity_id_field: str,
    entity_id: str,
    api_keys: tuple[str, ...] | None = None,
) -> DailyActivityScope:
    return DailyActivityScope(
        table=table,
        entity_id_field=entity_id_field,
        entity_ids=(entity_id,),
        exclude_entity_ids=(),
        api_keys=api_keys,
        start_date="2026-06-01",
        end_date="2026-06-01",
        model=None,
        timezone_offset_minutes=None,
    )


@pytest.mark.asyncio
async def test_repository_queries_and_exports_seeded_daily_activity(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _daily_activity_database() as database:
        repository: Final = _repository(database)
        team_scope: Final = _scope(DailyActivityTable.TEAM, "team_id", "team-1")
        monkeypatch.setattr(constants, "USAGE_EXPORT_BATCH_SIZE", 2)
        aggregate: Final = await repository.aggregated(team_scope, include_entity_breakdown=True, api_key_limit=3)
        totals: Final = tuple(row for row in aggregate.grouping_rows if row.group_level == 127)
        assert len(totals) == 1
        assert totals[0].spend == 1273.0
        assert totals[0].ptu_flat_cost == 42.0
        assert aggregate.distinct_api_keys == 5
        grouped_keys: Final = frozenset(
            row.api_key for row in aggregate.grouping_rows if row.group_level == 31 and row.api_key
        )
        assert grouped_keys == frozenset(("key-a", "key-b", "key-c"))
        entity_totals: Final = tuple(row for row in aggregate.entity_rows or () if row.api_key_rolled)
        assert len(entity_totals) == 1
        assert entity_totals[0].spend == 1273.0
        assert entity_totals[0].ptu_flat_cost == 42.0

        targeted_model_keys: Final = await repository.model_top_keys(
            team_scope, model_group="model-target", by_model_group=False, limit=3
        )
        assert tuple(row.api_key for row in targeted_model_keys) == ("key-target",)
        popular_model_keys: Final = await repository.model_top_keys(
            team_scope, model_group="model-popular", by_model_group=False, limit=3
        )
        assert tuple(row.api_key for row in popular_model_keys) == ("key-a", "key-b", "key-c")
        assert await repository.search_keys(team_scope, search="target", limit=10) == ("key-target",)
        assert await repository.search_keys(team_scope, search="deleted-target", limit=20) == ("key-target",)
        leakage_keys: Final = await repository.cache_leakage_keys(team_scope, limit=2)
        assert tuple(row.api_key for row in leakage_keys) == ("key-cache", "key-c")

        exports: Final = tuple(
            [
                row
                async for row in repository.export_rows(
                    team_scope, export_type=ExportType.DAILY_WITH_KEYS, include_metadata=True
                )
            ]
        )
        assert tuple(row.api_key for row in exports) == (
            "key-a",
            "key-b",
            "key-c",
            "key-cache",
            "key-target",
        )
        assert sum(row.spend for row in exports) == 273.0
        assert sum(row.flat_cost for row in exports) == 0.0
        deleted_key_export: Final = next(row for row in exports if row.api_key == "key-target")
        assert (deleted_key_export.key_alias, deleted_key_export.user_id, deleted_key_export.user_email) == (
            "deleted-target",
            "user-1",
            "user@example.com",
        )
        assert deleted_key_export.key_metadata == {"tags": ["archived"]}
        assert deleted_key_export.user_metadata == {"department": "research", "ldap_password": "REDACTED"}
        active_key_export: Final = next(row for row in exports if row.api_key == "key-a")
        assert active_key_export.key_metadata == {
            "tags": ["blue", "gold"],
            "cost_center": "cc-1",
            "webhook_token": "REDACTED",
            "langfuse": {"apiKey": "REDACTED"},
        }
        assert active_key_export.user_metadata == {"department": "research", "ldap_password": "REDACTED"}
        unprivileged_exports: Final = tuple(
            [row async for row in repository.export_rows(team_scope, export_type=ExportType.DAILY_WITH_KEYS)]
        )
        assert tuple(row.api_key for row in unprivileged_exports) == tuple(row.api_key for row in exports)
        assert all((row.key_metadata, row.user_metadata) == ({}, {}) for row in unprivileged_exports)
        user_exports: Final = tuple(
            [
                row
                async for row in repository.export_rows(
                    team_scope, export_type=ExportType.DAILY_WITH_USERS, include_metadata=True
                )
            ]
        )
        assert len(user_exports) == 1
        assert (user_exports[0].user_id, user_exports[0].user_email, user_exports[0].spend) == (
            "user-1",
            "user@example.com",
            273.0,
        )
        assert user_exports[0].user_metadata == {"department": "research", "ldap_password": "REDACTED"}
        assert user_exports[0].key_metadata == {}
        daily_export: Final = tuple(
            [
                row
                async for row in repository.export_rows(team_scope, export_type=ExportType.DAILY, include_metadata=True)
            ]
        )
        assert len(daily_export) == 1
        assert daily_export[0].spend == 1273.0
        assert (daily_export[0].key_metadata, daily_export[0].user_metadata) == ({}, {})
        assert daily_export[0].flat_cost == 42.0

        metadata: Final = await repository.key_metadata(frozenset(("key-a", "key-target")), None)
        assert metadata["key-a"].key_exists is True
        assert metadata["key-a"].key_alias == "alias-a"
        assert metadata["key-a"].tags == ("blue", "gold")
        assert metadata["key-a"].user_email == "user@example.com"
        assert metadata["key-target"].key_exists is False
        assert metadata["key-target"].key_alias == "deleted-target"
        assert metadata["key-target"].tags == ("archived",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("search", "api_keys", "expected_keys"),
    (
        ("needle-alias", None, ("needle-key",)),
        ("needle-user", None, ("needle-key",)),
        ("needle@example.com", None, ("needle-key",)),
        ("needle-alias", ("key-a",), ()),
    ),
)
async def test_search_keys_matches_token_metadata_outside_top_n_and_respects_scope(
    search: str,
    api_keys: tuple[str, ...] | None,
    expected_keys: tuple[str, ...],
) -> None:
    async with _daily_activity_database() as database:
        await database.execute_raw(
            """
            INSERT INTO "LiteLLM_DailyTeamSpend" (
                id, team_id, date, api_key, model, model_group, custom_llm_provider,
                mcp_namespaced_tool_name, endpoint, prompt_tokens, completion_tokens,
                cache_read_input_tokens, cache_creation_input_tokens, spend, api_requests,
                successful_requests, failed_requests, ptu_flat_cost, updated_at
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19::timestamp
            )
            """,
            "needle-row",
            "team-1",
            "2026-06-01",
            "needle-key",
            "model-needle",
            "",
            "provider-a",
            None,
            "/v1/chat/completions",
            1,
            1,
            0,
            0,
            0.5,
            1,
            1,
            0,
            0.0,
            "2026-06-01 12:00:00",
        )
        await database.execute_raw(
            """
            INSERT INTO "LiteLLM_VerificationToken" (token, key_alias, team_id, user_id, metadata, models)
            VALUES ($1, $2, $3, $4, $5::jsonb, $6::text[])
            """,
            "needle-key",
            "needle-alias",
            "team-1",
            "needle-user",
            '{"tags": []}',
            [],
        )
        await database.execute_raw(
            """
            INSERT INTO "LiteLLM_UserTable" (user_id, user_email, models)
            VALUES ($1, $2, $3::text[])
            """,
            "needle-user",
            "needle@example.com",
            [],
        )

        repository: Final = _repository(database)
        team_scope: Final = _scope(DailyActivityTable.TEAM, "team_id", "team-1", api_keys=api_keys)
        aggregate: Final = await repository.aggregated(team_scope, include_entity_breakdown=False, api_key_limit=1)
        top_keys: Final = frozenset(
            row.api_key for row in aggregate.grouping_rows if row.group_level == 31 and row.api_key
        )
        assert "needle-key" not in top_keys
        assert await repository.search_keys(team_scope, search=search, limit=10) == expected_keys


@pytest.mark.asyncio
async def test_aggregated_returns_totals_with_a_one_key_limit() -> None:
    async with _daily_activity_database() as database:
        aggregate: Final = await _repository(database).aggregated(
            _scope(DailyActivityTable.TEAM, "team_id", "team-1"),
            include_entity_breakdown=False,
            api_key_limit=1,
        )

        totals: Final = tuple(row for row in aggregate.grouping_rows if row.group_level == 127)
        per_key_rows: Final = tuple(row for row in aggregate.grouping_rows if row.api_key is not None)
        per_key_names: Final = frozenset(row.api_key for row in per_key_rows)
        assert len(totals) == 1
        assert totals[0].spend == 1273.0
        assert len(per_key_rows) == 6
        assert len(per_key_names) == 1


@pytest.mark.asyncio
async def test_tag_entity_rollups_bound_keys_and_preserve_full_scope_totals() -> None:
    async with _daily_activity_database(include_tag_activity=True) as database:
        scope: Final = DailyActivityScope(
            table=DailyActivityTable.TAG,
            entity_id_field="tag",
            entity_ids=None,
            exclude_entity_ids=(),
            api_keys=None,
            start_date="2026-06-01",
            end_date="2026-06-02",
            model=None,
            timezone_offset_minutes=None,
        )
        repository: Final = _repository(database)
        aggregate: Final = await repository.aggregated(scope, include_entity_breakdown=True, api_key_limit=3)
        independent_metrics: Final = _TAG_ROLLUP_METRICS_ADAPTER.validate_python(
            await database.query_raw(
                """
                SELECT tag, date, SUM(spend)::float AS spend,
                       SUM(api_requests)::bigint AS api_requests,
                       SUM(prompt_tokens)::bigint AS prompt_tokens
                FROM "LiteLLM_DailyTagSpend"
                WHERE date >= $1 AND date <= $2
                GROUP BY tag, date
                """,
                "2026-06-01",
                "2026-06-02",
            )
        )
        independent_key_counts: Final = _TAG_API_KEY_COUNT_ADAPTER.validate_python(
            await database.query_raw(
                """
                SELECT tag, COUNT(DISTINCT api_key)::bigint AS distinct_api_keys
                FROM "LiteLLM_DailyTagSpend"
                WHERE date >= $1 AND date <= $2 AND api_key <> $3
                GROUP BY tag
                """,
                "2026-06-01",
                "2026-06-02",
                constants.PTU_SENTINEL_API_KEY,
            )
        )
        independent_key_memberships: Final = _TAG_KEY_MEMBERSHIP_COUNT_ADAPTER.validate_python(
            await database.query_raw(
                """
                SELECT api_key, COUNT(DISTINCT tag)::bigint AS tag_count
                FROM "LiteLLM_DailyTagSpend"
                WHERE date >= $1 AND date <= $2
                GROUP BY api_key
                """,
                "2026-06-01",
                "2026-06-02",
            )
        )
        expected_metrics: Final = MappingProxyType({(row.date, row.tag): row for row in independent_metrics})
        expected_key_counts: Final = MappingProxyType(
            {row.tag: row.distinct_api_keys for row in independent_key_counts}
        )
        assert {row.date for row in independent_metrics} == {"2026-06-01", "2026-06-02"}
        assert len(expected_key_counts) == 4
        assert len(independent_key_memberships) == 8
        assert all(row.tag_count == 2 for row in independent_key_memberships)
        assert max(expected_key_counts.values()) > 3

        entity_rows: Final = aggregate.entity_rows or ()
        rolled_rows: Final = tuple(row for row in entity_rows if row.api_key_rolled)
        keyed_rows: Final = tuple(row for row in entity_rows if not row.api_key_rolled and row.api_key)
        top_level_keys: Final = frozenset(
            row.api_key for row in aggregate.grouping_rows if row.group_level == 31 and row.api_key
        )
        entity_day_keys: Final = MappingProxyType(
            {
                key: frozenset(row.api_key for row in keyed_rows if (row.date, row.entity_id) == key and row.api_key)
                for key in frozenset((row.date, row.entity_id) for row in keyed_rows)
            }
        )
        assert entity_day_keys
        assert max(len(keys) for keys in entity_day_keys.values()) <= 3
        assert frozenset(row.api_key for row in keyed_rows) <= top_level_keys

        rolled_by_entity_day: Final = MappingProxyType(
            {(row.date, row.entity_id): row for row in rolled_rows if row.date is not None}
        )
        assert set(rolled_by_entity_day) == set(expected_metrics)
        for key, row in rolled_by_entity_day.items():
            assert row.spend is not None
            assert isclose(row.spend, expected_metrics[key].spend, rel_tol=1e-9, abs_tol=1e-9)
            assert row.api_requests == expected_metrics[key].api_requests
            assert row.prompt_tokens == expected_metrics[key].prompt_tokens
            assert row.distinct_api_keys == expected_key_counts[row.entity_id]

        response: Final = await get_daily_activity_aggregated(
            repository,
            scope,
            include_entity_breakdown=True,
            api_key_limit=3,
        )
        assert response.metadata.entity_total_api_keys == {
            tag: count for tag, count in expected_key_counts.items() if tag is not None
        }
        assert all(
            all(len(entity.api_key_breakdown) <= 3 for entity in day.breakdown.entities.values())
            for day in response.results
        )


@pytest.mark.asyncio
async def test_key_pages_match_full_tag_ranking_and_aggregate_top_keys() -> None:
    async with _daily_activity_database(include_tag_activity=True) as database:
        scope: Final = DailyActivityScope(
            table=DailyActivityTable.TAG,
            entity_id_field="tag",
            entity_ids=None,
            exclude_entity_ids=(),
            api_keys=None,
            start_date="2026-06-01",
            end_date="2026-06-02",
            model=None,
            timezone_offset_minutes=None,
        )
        repository: Final = _repository(database)
        first_page: Final = await repository.key_page(scope, offset=0, limit=3)
        remaining_pages: Final = tuple(
            [
                await repository.key_page(scope, offset=offset, limit=3)
                for offset in range(3, first_page.total_api_keys, 3)
            ]
        )
        pages: Final = (first_page, *remaining_pages)
        actual_keys: Final = tuple(row.api_key for page in pages for row in page.rows)
        expected_rows: Final = _TAG_RANKED_KEY_ADAPTER.validate_python(
            await database.query_raw(
                """
                SELECT api_key
                FROM "LiteLLM_DailyTagSpend"
                WHERE date >= $1 AND date <= $2 AND api_key <> $3
                GROUP BY api_key
                ORDER BY SUM(spend::numeric) DESC, api_key
                """,
                "2026-06-01",
                "2026-06-02",
                constants.PTU_SENTINEL_API_KEY,
            )
        )
        expected_keys: Final = tuple(row.api_key for row in expected_rows)
        independent_count: Final = _TAG_DISTINCT_KEY_COUNT_ADAPTER.validate_python(
            await database.query_raw(
                """
                SELECT COUNT(DISTINCT api_key)::bigint AS total_api_keys
                FROM "LiteLLM_DailyTagSpend"
                WHERE date >= $1 AND date <= $2 AND api_key <> $3
                """,
                "2026-06-01",
                "2026-06-02",
                constants.PTU_SENTINEL_API_KEY,
            )
        )[0].total_api_keys
        aggregate: Final = await repository.aggregated(scope, include_entity_breakdown=False, api_key_limit=3)
        aggregate_top_keys: Final = frozenset(
            row.api_key for row in aggregate.grouping_rows if row.group_level == 31 and row.api_key is not None
        )
        empty_page: Final = await repository.key_page(scope, offset=independent_count + 3, limit=3)

        assert actual_keys == expected_keys
        assert len(actual_keys) == len(frozenset(actual_keys))
        assert all(page.total_api_keys == independent_count for page in pages)
        assert first_page.total_api_keys == independent_count
        assert frozenset(row.api_key for row in first_page.rows) == aggregate_top_keys
        assert empty_page.rows == ()
        assert empty_page.total_api_keys == independent_count


@pytest.mark.asyncio
async def test_top_api_key_rank_is_order_independent_for_float_ties() -> None:
    async with _daily_activity_database(include_tag_float_tie_activity=True) as database:
        float_totals: Final = _TAG_FLOAT_SPEND_ADAPTER.validate_python(
            await database.query_raw(
                """
                SELECT api_key, SUM(spend)::float AS spend
                FROM "LiteLLM_DailyTagSpend"
                WHERE tag = $1 AND date = $2
                GROUP BY api_key
                """,
                "tag-float-tie",
                "2026-06-01",
            )
        )
        float_spends: Final = MappingProxyType({row.api_key: row.spend for row in float_totals})
        assert float_spends["key-z"] > float_spends["key-a"]

        scope: Final = DailyActivityScope(
            table=DailyActivityTable.TAG,
            entity_id_field="tag",
            entity_ids=None,
            exclude_entity_ids=(),
            api_keys=None,
            start_date="2026-06-01",
            end_date="2026-06-01",
            model=None,
            timezone_offset_minutes=None,
        )
        aggregate: Final = await _repository(database).aggregated(scope, include_entity_breakdown=True, api_key_limit=1)
        key_page: Final = await _repository(database).key_page(scope, offset=0, limit=1)
        top_level_keys: Final = frozenset(
            row.api_key for row in aggregate.grouping_rows if row.group_level == 31 and row.api_key
        )
        entity_keyed_keys: Final = frozenset(
            row.api_key for row in aggregate.entity_rows or () if not row.api_key_rolled and row.api_key is not None
        )
        expected_keys: Final = frozenset(("key-a",))
        assert (top_level_keys, entity_keyed_keys) == (
            expected_keys,
            expected_keys,
        ), f"plain float SUM totals: {float_spends}"
        assert frozenset(row.api_key for row in key_page.rows) == expected_keys


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("table", "entity_field", "entity_id", "fixture_name"),
    (
        (DailyActivityTable.USER, "user_id", "user-1", "daily_activity_user.json"),
        (DailyActivityTable.TEAM, "team_id", "team-1", "daily_activity_team.json"),
    ),
)
async def test_aggregated_response_matches_base_golden(
    table: DailyActivityTable, entity_field: str, entity_id: str, fixture_name: str
) -> None:
    async with _daily_activity_database() as database:
        result: Final = await get_daily_activity_aggregated(
            _repository(database),
            _scope(table, entity_field, entity_id),
            entity_metadata_field=MappingProxyType({"team-1": {"team_alias": "Usage Team"}}),
            include_entity_breakdown=True,
        )
        golden_path: Final = Path(__file__).with_name("fixtures") / fixture_name
        assert result.model_dump_json() + "\n" == golden_path.read_text()


@pytest.mark.asyncio
async def test_aggregated_pages_merge_to_the_full_range_including_entity_key_counts() -> None:
    async with _daily_activity_database(include_team_exclusion_activity=True) as database:
        repository: Final = _repository(database)
        scope: Final = replace(
            _scope(DailyActivityTable.TEAM, "team_id", "team-1"), entity_ids=None, end_date="2026-06-04"
        )
        whole: Final = await get_daily_activity_aggregated(
            repository, scope, include_entity_breakdown=True, api_key_limit=1
        )
        newest: Final = await get_daily_activity_aggregated(
            repository, scope, include_entity_breakdown=True, api_key_limit=1, page=1, page_size=2
        )
        oldest: Final = await get_daily_activity_aggregated(
            repository, scope, include_entity_breakdown=True, api_key_limit=1, page=2, page_size=2
        )
        assert [day.date.isoformat() for day in newest.results] == ["2026-06-04"]
        assert [day.date.isoformat() for day in oldest.results] == ["2026-06-01"]
        assert (newest.metadata.page, newest.metadata.total_pages, newest.metadata.has_more) == (1, 2, True)
        assert (oldest.metadata.page, oldest.metadata.total_pages, oldest.metadata.has_more) == (2, 2, False)
        assert newest.results + oldest.results == whole.results
        for page in (newest, oldest):
            assert page.metadata.model_dump(exclude={"page", "total_pages", "has_more", "entity_total_api_keys"}) == (
                whole.metadata.model_dump(exclude={"page", "total_pages", "has_more", "entity_total_api_keys"})
            )
        counts: Final = {
            **(newest.metadata.entity_total_api_keys or {}),
            **(oldest.metadata.entity_total_api_keys or {}),
        }
        assert counts == whole.metadata.entity_total_api_keys


@pytest.mark.asyncio
@pytest.mark.parametrize(("timezone_offset_minutes", "end_date"), [(360, "2026-06-01"), (-360, "2026-06-02")])
async def test_aggregated_pages_preserve_timezone_adjusted_days_guardrails_and_totals(
    timezone_offset_minutes: int,
    end_date: str,
    mocker: MockerFixture,
) -> None:
    clock: Final = mocker.patch("litellm.repositories.daily_activity_sql.datetime", wraps=datetime)
    clock.now.return_value = datetime(2026, 6, 2, 3, tzinfo=timezone.utc)
    async with _daily_activity_database() as database:
        await database.execute_raw(
            """INSERT INTO "LiteLLM_DailyUserSpend" (id, user_id, date, api_key, spend, api_requests, updated_at)
            VALUES ('timezone-page', 'user-1', '2026-06-02', 'key-a', 5, 1, now())"""
        )
        await database.execute_raw(
            'CREATE TABLE "LiteLLM_DailyGuardrailUsageUnits" '
            '(LIKE public."LiteLLM_DailyGuardrailUsageUnits" INCLUDING DEFAULTS)'
        )
        await database.execute_raw(
            'CREATE TABLE "LiteLLM_GuardrailsTable" (LIKE public."LiteLLM_GuardrailsTable" INCLUDING DEFAULTS)'
        )
        await database.execute_raw(
            """INSERT INTO "LiteLLM_DailyGuardrailUsageUnits"
            (guardrail_id, date, team_id, api_key, usage_unit, cost, updated_at)
            VALUES ('demo', '2026-06-01', '', 'key-a', 'unit', 0.75, now()),
                   ('demo', '2026-06-02', '', 'key-a', 'unit', 1.25, now())"""
        )
        repository: Final = _repository(database)
        scope: Final = replace(
            _scope(DailyActivityTable.USER, "user_id", "user-1"),
            end_date=end_date,
            timezone_offset_minutes=timezone_offset_minutes,
            include_current_utc_day=True,
        )
        whole: Final = await get_daily_activity_aggregated(repository, scope, include_guardrail_breakdown=True)
        guardrail_query: Final = mocker.spy(repository, "guardrail_spend")
        newest: Final = await get_daily_activity_aggregated(
            repository, scope, include_guardrail_breakdown=True, page=1, page_size=1
        )
        assert [(row.date, row.spend) for row in guardrail_query.spy_return] == [("2026-06-02", 1.25)]
        oldest: Final = await get_daily_activity_aggregated(
            repository, scope, include_guardrail_breakdown=True, page=2, page_size=1
        )
        assert [(row.date, row.spend) for row in guardrail_query.spy_return] == [("2026-06-01", 0.75)]

        days: Final = newest.results + oldest.results
        assert [day.date.isoformat() for day in days] == ["2026-06-02", "2026-06-01"]
        assert [day.breakdown.guardrails["demo"].metrics.spend for day in days] == [1.25, 0.75]
        assert days == whole.results
        assert sum(day.metrics.spend for day in days) == pytest.approx(whole.metadata.total_spend)
        assert newest.metadata.model_dump(exclude={"page", "total_pages", "has_more"}) == whole.metadata.model_dump(
            exclude={"page", "total_pages", "has_more"}
        )


@pytest.mark.asyncio
async def test_team_entity_rollups_merge_null_and_empty_entity_ids() -> None:
    async with _daily_activity_database(include_team_unassigned_activity=True) as database:
        scope: Final = DailyActivityScope(
            table=DailyActivityTable.TEAM,
            entity_id_field="team_id",
            entity_ids=None,
            exclude_entity_ids=(),
            api_keys=None,
            start_date="2026-06-03",
            end_date="2026-06-03",
            model=None,
            timezone_offset_minutes=None,
        )
        aggregate: Final = await _repository(database).aggregated(scope, include_entity_breakdown=True, api_key_limit=3)

        totals: Final = tuple(row for row in aggregate.grouping_rows if row.group_level == 127)
        assert len(totals) == 1
        assert totals[0].spend == 23.0
        assert aggregate.distinct_api_keys == 2

        rolled_rows: Final = tuple(row for row in aggregate.entity_rows or () if row.api_key_rolled)
        assert len(rolled_rows) == 1
        assert rolled_rows[0].entity_id == ""
        assert rolled_rows[0].spend == 23.0
        assert rolled_rows[0].ptu_flat_cost == 13.0
        assert rolled_rows[0].distinct_api_keys == 2

        keyed_rows: Final = tuple(row for row in aggregate.entity_rows or () if not row.api_key_rolled)
        assert {row.entity_id for row in keyed_rows} == {""}
        assert {row.api_key for row in keyed_rows} == {"key-unassigned-null", "key-unassigned-empty"}


@pytest.mark.asyncio
async def test_team_exclusion_keeps_null_and_empty_entity_rows() -> None:
    async with _daily_activity_database(include_team_exclusion_activity=True) as database:
        repository: Final = _repository(database)
        scope: Final = DailyActivityScope(
            table=DailyActivityTable.TEAM,
            entity_id_field="team_id",
            entity_ids=None,
            exclude_entity_ids=("litellm-dashboard",),
            api_keys=None,
            start_date="2026-06-04",
            end_date="2026-06-04",
            model=None,
            timezone_offset_minutes=None,
        )
        aggregate: Final = await repository.aggregated(scope, include_entity_breakdown=True, api_key_limit=10)

        totals: Final = tuple(row for row in aggregate.grouping_rows if row.group_level == 127)
        assert len(totals) == 1
        assert totals[0].spend == 23.0
        assert aggregate.distinct_api_keys == 3

        keyed_rows: Final = tuple(row for row in aggregate.entity_rows or () if not row.api_key_rolled)
        assert {row.api_key for row in keyed_rows} == {"key-excluded-null", "key-excluded-empty", "key-excluded-normal"}
        assert {row.entity_id for row in keyed_rows} == {"", "team-normal"}

        page: Final = await repository.key_page(scope, offset=0, limit=10)
        assert page.total_api_keys == 3
        assert {row.api_key for row in page.rows} == {"key-excluded-null", "key-excluded-empty", "key-excluded-normal"}

        daily: Final = await repository.daily_rows(scope, page=1, page_size=10)
        assert daily.total_count == 3
        assert {row.api_key for row in daily.rows} == {"key-excluded-null", "key-excluded-empty", "key-excluded-normal"}


@pytest.mark.asyncio
async def test_user_page_ranks_users_and_folds_null_ids() -> None:
    async with _daily_activity_database(include_user_page_activity=True) as database:
        scope: Final = DailyActivityScope(
            table=DailyActivityTable.USER,
            entity_id_field="user_id",
            entity_ids=None,
            exclude_entity_ids=(),
            api_keys=None,
            start_date="2026-06-01",
            end_date="2026-06-02",
            model=None,
            timezone_offset_minutes=None,
        )
        repository: Final = _repository(database)
        full_page: Final = await repository.user_page(scope, offset=0, limit=50)
        empty_page: Final = await repository.user_page(scope, offset=full_page.total_users + 1, limit=50)
        scoped_page: Final = await repository.user_page(replace(scope, entity_ids=("user-alpha",)), offset=0, limit=50)

        assert tuple((row.user_id, row.spend) for row in full_page.rows) == (
            (None, 45.0),
            ("user-zeta", 30.0),
            ("user-alpha", 20.0),
            ("user-beta", 20.0),
            ("user-other", 10.0),
        )
        assert full_page.total_users == 5
        assert empty_page.rows == ()
        assert empty_page.total_users == 5
        assert tuple(row.user_id for row in scoped_page.rows) == ("user-alpha",)
        assert scoped_page.total_users == 1


@pytest.mark.asyncio
async def test_long_user_report_fits_bounded_database_responses() -> None:
    async with _daily_activity_database() as database:
        await database.execute_raw(
            """INSERT INTO "LiteLLM_DailyUserSpend" (id, date, user_id, api_key, model, spend, updated_at)
            SELECT concat_ws('-', d, k, m), to_char(DATE '2025-01-01' + d, 'YYYY-MM-DD'), 'reader',
                'key-' || k, 'model-' || m, k + d + CASE WHEN k = 1 AND d = 0 THEN 300 ELSE 0 END, now()
            FROM generate_series(0, 60, 5) d, generate_series(1, 20) k, generate_series(1, 5) m"""
        )
        repository: Final = _repository(database)
        app: Final = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_daily_activity_repository] = lambda: repository
        app.dependency_overrides[get_daily_activity_prisma_client] = lambda: _PrismaDatabase(database)
        app.dependency_overrides[get_daily_activity_llm_router] = lambda: None
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
            user_role=LitellmUserRoles.INTERNAL_USER, user_id="reader"
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            path: Final = "/user/daily/activity/aggregated"
            params: Final = {"start_date": "2025-01-01", "end_date": "2026-12-31", "api_key_limit": 15}
            response: Final = await client.get(path, params=params)
            await database.execute_raw('ALTER TABLE "LiteLLM_DailyUserSpend" RENAME TO hidden_activity')
            interrupted: Final = await client.get(path, params=params)
            assert interrupted.status_code == 500
            assert "results" not in interrupted.json()
            await database.execute_raw('ALTER TABLE hidden_activity RENAME TO "LiteLLM_DailyUserSpend"')
            recovered: Final = await client.get(path, params=params)
            assert recovered.status_code == 200
            assert recovered.json() == response.json()
        assert response.status_code == 200, response.text
        report: Final = SpendAnalyticsPaginatedResponse.model_validate_json(response.content)
        assert report.metadata.total_spend == 1500 + sum(sum(k + d for k in range(1, 21)) * 5 for d in range(0, 61, 5))
        assert (
            sum(day.breakdown.entities["reader"].metrics.spend for day in report.results) == report.metadata.total_spend
        )
        assert report.metadata.total_api_keys == 20
        assert report.metadata.entity_total_api_keys == {"reader": 20}
        assert len(report.results) == 13
        assert all(
            set(day.breakdown.api_keys) == {"key-1", *(f"key-{k}" for k in range(7, 21))} for day in report.results
        )


@pytest.mark.asyncio
async def test_buffered_report_waits_for_a_busy_read_connection() -> None:
    async with _daily_activity_database(single_connection=True) as database:
        scope: Final = _scope(DailyActivityTable.USER, "user_id", "user-1")
        row: Final = await database.query_first(
            'SELECT SUM(spend) AS spend FROM "LiteLLM_DailyUserSpend" WHERE user_id = $1 AND date = $2',
            "user-1",
            scope.start_date,
        )
        assert row is not None and row["spend"] > 0
        async with transactions.transaction(_PrismaDatabase(database), mode="read", timeout_ms=30000):
            pending: Final = asyncio.create_task(
                get_user_daily_report(
                    _repository(database),
                    scope,
                    api_key_limit=2,
                    include_entity_breakdown=False,
                    include_guardrail_breakdown=False,
                    entity_metadata_field=None,
                )
            )
            done, _ = await asyncio.wait((pending,), timeout=0.3)
            assert not done
        response: Final = await pending
        assert (
            SpendAnalyticsPaginatedResponse.model_validate_json(bytes(response.body)).metadata.total_spend
            == row["spend"]
        )


@pytest.mark.asyncio
async def test_buffered_user_report_exports_only_summary_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import litellm
    from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
    from litellm.proxy import proxy_server
    from litellm.proxy.management_helpers import utils as management

    marker: Final = "private-report-marker"
    async with _daily_activity_database() as database:
        response: Final = await get_user_daily_report(
            _repository(database),
            _scope(DailyActivityTable.USER, "user_id", "user-1"),
            api_key_limit=2,
            include_entity_breakdown=True,
            include_guardrail_breakdown=False,
            entity_metadata_field={"user-1": {"token": marker}},
        )
    body: Final = bytes(response.body)
    report: Final = SpendAnalyticsPaginatedResponse.model_validate_json(body)
    assert report.results[0].breakdown.entities["user-1"].metadata["token"] == marker
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", None)
    monkeypatch.setattr(litellm, "service_callback", [])
    monkeypatch.setattr(management, "is_otel_v2_enabled", lambda: False)
    OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter, skip_set_global=True), tracer_provider=provider)
    moment: Final = datetime(2025, 1, 1, tzinfo=timezone.utc)
    try:
        await management._emit_management_endpoint_otel_span(
            func=test_buffered_user_report_exports_only_summary_attributes,
            kwargs={},
            parent_otel_span=provider.get_tracer(__name__).start_span("request"),
            start_time=moment,
            end_time=moment,
            result=response,
        )
        (span,) = (item for item in exporter.get_finished_spans() if item.name != "request")
        assert span.attributes == {
            "response.populated_days": len(report.results),
            "response.response_bytes": len(body),
            "response.total_spend": report.metadata.total_spend,
            "response.total_api_requests": report.metadata.total_api_requests,
            "response.total_tokens": report.metadata.total_tokens,
        }
    finally:
        provider.shutdown()


@pytest.mark.asyncio
async def test_buffered_user_report_matches_the_full_aggregate() -> None:
    async with _daily_activity_database() as database:
        await database.execute_raw(
            'CREATE TABLE "LiteLLM_DailyGuardrailUsageUnits" '
            '(LIKE public."LiteLLM_DailyGuardrailUsageUnits" INCLUDING DEFAULTS)'
        )
        await database.execute_raw(
            'CREATE TABLE "LiteLLM_GuardrailsTable" (LIKE public."LiteLLM_GuardrailsTable" INCLUDING DEFAULTS)'
        )
        await database.execute_raw(
            """INSERT INTO "LiteLLM_DailyGuardrailUsageUnits"
            (guardrail_id, date, team_id, api_key, usage_unit, cost, updated_at)
            VALUES ('demo', '2026-06-01', '', 'key-a', 'unit', 0.75, now())"""
        )
        repository: Final = _repository(database)
        scope: Final = replace(_scope(DailyActivityTable.USER, "user_id", "user-1"), end_date="2026-12-31")
        for user_scope, entities in ((scope, True), (replace(scope, entity_ids=()), False)):
            reference = await get_daily_activity_aggregated(
                repository,
                user_scope,
                api_key_limit=2,
                include_entity_breakdown=entities,
                include_guardrail_breakdown=True,
            )
            buffered = await get_user_daily_report(
                repository,
                user_scope,
                api_key_limit=2,
                include_entity_breakdown=entities,
                include_guardrail_breakdown=True,
                entity_metadata_field=None,
            )
            assert SpendAnalyticsPaginatedResponse.model_validate_json(bytes(buffered.body)) == reference


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_cost", ["NaN", "Infinity", "-Infinity", "-1.25"])
async def test_buffered_report_matches_numeric_fields_across_range_cutoff(stored_cost: str) -> None:
    async with _daily_activity_database() as database:
        await database.execute_raw(
            """UPDATE "LiteLLM_DailyUserSpend" SET spend = $1::text::float8,
                compression_savings_spend = $1::text::float8 WHERE api_key = 'key-a'""",
            stored_cost,
        )
        repository: Final = _repository(database)
        app: Final = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_daily_activity_repository] = lambda: repository
        app.dependency_overrides[get_daily_activity_prisma_client] = lambda: _PrismaDatabase(database)
        app.dependency_overrides[get_daily_activity_llm_router] = lambda: None
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
            user_role=LitellmUserRoles.INTERNAL_USER, user_id="user-1"
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:

            async def report(end_date: str) -> SpendAnalyticsPaginatedResponse:
                response: Final = await client.get(
                    "/user/daily/activity/aggregated", params={"start_date": "2026-06-01", "end_date": end_date}
                )
                assert response.status_code == 200, response.text
                return SpendAnalyticsPaginatedResponse.model_validate_json(response.content)

            reference: Final = await report("2026-06-30")
            buffered: Final = await report("2026-07-01")
            assert buffered == reference
            assert buffered.results[0].breakdown.api_keys["key-a"].metrics.spend == (
                -1.25 if stored_cost == "-1.25" else 0.0
            )


@pytest.mark.asyncio
async def test_user_exports_prefer_recorded_user_over_nonempty_token_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _daily_activity_database() as database:
        await database.execute_raw(
            """
            INSERT INTO "LiteLLM_UserTable" (user_id, user_email, models, metadata)
            VALUES ($1, $2, $3::text[], $4::jsonb)
            """,
            "user-new-owner",
            "new-owner@example.com",
            [],
            '{"department": "sales"}',
        )
        await database.execute_raw(
            """UPDATE "LiteLLM_VerificationToken" SET user_id = $1 WHERE token = $2""", "user-new-owner", "key-a"
        )
        await database.execute_raw(
            """
            UPDATE "LiteLLM_DailyUserSpend"
            SET user_id = CASE api_key WHEN $1 THEN '' ELSE NULL END
            WHERE api_key = ANY($2::text[])
            """,
            "key-b",
            ["key-b", "key-c"],
        )
        await database.execute_raw("""DELETE FROM "LiteLLM_VerificationToken" WHERE token = $1""", "key-cache")
        await database.execute_raw(
            """UPDATE "LiteLLM_DeletedVerificationToken" SET user_id = '' WHERE token = $1""", "key-target"
        )
        monkeypatch.setattr(constants, "USAGE_EXPORT_BATCH_SIZE", 1)
        repository: Final = _repository(database)
        scope: Final = replace(_scope(DailyActivityTable.USER, "user_id", "user-1"), entity_ids=None)
        user_1_metadata: Final = {"department": "research", "ldap_password": "REDACTED"}

        key_exports: Final = tuple(
            [
                (row.entity_id, row.api_key, row.key_alias, row.user_id, row.user_email, row.user_metadata)
                async for row in repository.export_rows(
                    scope, export_type=ExportType.DAILY_WITH_KEYS, include_metadata=True
                )
            ]
        )
        user_exports: Final = tuple(
            [
                (row.entity_id, row.user_id, row.user_email, row.spend, row.user_metadata)
                async for row in repository.export_rows(
                    scope, export_type=ExportType.DAILY_WITH_USERS, include_metadata=True
                )
            ]
        )

        assert key_exports == (
            ("", "key-b", "alias-b", "user-1", "user@example.com", user_1_metadata),
            ("", "key-c", "alias-c", "user-1", "user@example.com", user_1_metadata),
            ("user-1", "key-a", "alias-a", "user-1", "user@example.com", user_1_metadata),
            ("user-1", "key-cache", None, None, None, {}),
            ("user-1", "key-target", "deleted-target", "", None, {}),
        )
        assert user_exports == (
            ("", "user-1", "user@example.com", 170.0, user_1_metadata),
            ("user-1", "", None, 3.0, {}),
            ("user-1", "user-1", "user@example.com", 100.0, user_1_metadata),
        )


@pytest.mark.asyncio
async def test_a_missing_guardrail_relation_does_not_lose_the_report_snapshot() -> None:
    async with _daily_activity_database(single_connection=True) as database:
        scope: Final = _scope(DailyActivityTable.USER, "user_id", "user-1")
        filters: Final = ActivityFilters(scope)
        async with transactions.transaction(_PrismaDatabase(database), mode="snapshot") as transaction:
            reader: Final = DailyActivityRowsRepository(transaction)
            before: Final = await reader.daily_count(filters)
            assert before > 0
            await database.execute_raw(
                'INSERT INTO "LiteLLM_DailyUserSpend" (id,date,user_id,api_key,spend,updated_at) '
                "VALUES ('late',$1,'user-1','new',5,now())",
                scope.start_date,
            )
            with pytest.raises(transactions.QueryFailure) as failed:
                await reader.report_pages(filters, "guardrails", 2)
            assert failed.value.sqlstate == "42P01"
            assert await reader.daily_count(filters) == before
            groups, keys, _ = await reader.report_pages(filters, "entities", 2)
            assert groups and keys and "new" not in keys
        after: Final = await _repository(database).daily_rows(scope, page=1, page_size=before + 1)
        assert after.total_count == before + 1
        assert "late" in {row.id for row in after.rows}


@pytest.mark.asyncio
async def test_an_interrupted_report_frees_the_snapshot_connection() -> None:
    async with _daily_activity_database(single_connection=True) as database:
        repository: Final = _repository(database)
        scope: Final = _scope(DailyActivityTable.USER, "user_id", "user-1")
        async with database.tx() as blocker:
            await blocker.execute_raw('LOCK TABLE "LiteLLM_DailyUserSpend" IN ACCESS EXCLUSIVE MODE')
            pending: Final = asyncio.create_task(
                repository.report_snapshot(
                    scope, api_key_limit=2, include_entity_breakdown=True, include_guardrails=False
                )
            )
            try:
                async with asyncio.timeout(5):
                    while not await blocker.query_first(
                        """SELECT 1 FROM pg_locks WHERE relation = '"LiteLLM_DailyUserSpend"'::regclass
                        AND mode = 'AccessShareLock' AND NOT granted"""
                    ):
                        await asyncio.sleep(0.01)
            finally:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
        async with asyncio.timeout(5):
            recovered: Final = await repository.report_snapshot(
                scope, api_key_limit=2, include_entity_breakdown=True, include_guardrails=False
            )
        assert recovered.groups.rows(scope.start_date)
        assert recovered.entities is not None and recovered.entities.rows(scope.start_date)


@pytest.mark.asyncio
async def test_literal_key_search_characters_and_empty_scopes_cannot_match_other_keys() -> None:
    async with _daily_activity_database() as database:
        repository: Final = _repository(database)
        scope: Final = _scope(DailyActivityTable.USER, "user_id", "user-1")
        await database.execute_raw(
            'INSERT INTO "LiteLLM_DailyUserSpend" (id,date,user_id,api_key,spend,updated_at) '
            "VALUES ('wild',$1,'user-1',$2,5,now()),('other',$1,'user-1','prefix100',10,now())",
            scope.start_date,
            "prefix%_\\",
        )
        assert await repository.search_keys(scope, search="%_", limit=10) == ("prefix%_\\",)
        assert await repository.search_keys(scope, search="\\", limit=10) == ("prefix%_\\",)
        for empty in (replace(scope, api_keys=()), replace(scope, entity_ids=())):
            assert await repository.search_keys(empty, search="prefix", limit=10) == ()
            page: Final = await repository.daily_rows(empty, page=1, page_size=2)
            assert (page.total_count, page.rows) == (0, ())
            assert not (await repository.key_page(empty, offset=0, limit=3)).rows


@pytest.mark.asyncio
async def test_oversized_day_is_split_without_losing_or_repeating_aggregate_rows() -> None:
    async with _daily_activity_database() as database:
        scope: Final = _scope(DailyActivityTable.USER, "user_id", "busy")
        await database.execute_raw(
            """INSERT INTO "LiteLLM_DailyUserSpend" (id,date,user_id,api_key,model,spend,updated_at)
            SELECT 'r' || n, $1, 'busy', 'busy-key', 'model-' || n, n, now() FROM generate_series(1,600) AS n""",
            scope.start_date,
        )
        repository: Final = _repository(database)
        report: Final = await repository.report_snapshot(
            scope, api_key_limit=2, include_entity_breakdown=False, include_guardrails=False
        )
        comparison: Final = await repository.aggregated(scope, api_key_limit=2, include_entity_breakdown=False)
        pages: Final = report.groups.pages[scope.start_date]
        assert len(pages) >= 3
        assert all(1 <= len(report.groups.adapter.validate_json(zlib.decompress(page))) <= 256 for page in pages)
        assert Counter(report.groups.rows(scope.start_date)) == Counter(
            row for row in comparison.grouping_rows if row.date == scope.start_date
        )
        assert Counter(report.groups.rows(None)) == Counter(row for row in comparison.grouping_rows if row.date is None)
        assert report.groups.api_keys == {"busy-key"}


@pytest.mark.asyncio
async def test_daily_report_records_each_table_even_when_the_optional_read_fails(mocker: MockerFixture) -> None:
    async with _daily_activity_database() as database:
        hooks: Final = MagicMock(async_service_success_hook=AsyncMock(), async_service_failure_hook=AsyncMock())
        mocker.patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(service_logging_obj=hooks))
        report: Final = await _repository(database).report_snapshot(
            _scope(DailyActivityTable.USER, "user_id", "user-1"),
            api_key_limit=2,
            include_entity_breakdown=True,
            include_guardrails=True,
        )
        assert report.guardrails is None
        assert report.groups.api_keys
        async with asyncio.timeout(3):
            while not hooks.async_service_failure_hook.await_count:
                await asyncio.sleep(0.01)
        successes, failures = (
            tuple(
                call.kwargs["event_metadata"]["table_name"]
                for call in hook.await_args_list
                if call.kwargs["call_type"] == "daily_activity_query"
            )
            for hook in (hooks.async_service_success_hook, hooks.async_service_failure_hook)
        )
        assert successes == ("LiteLLM_DailyUserSpend", "LiteLLM_DailyUserSpend")
        assert failures == ("LiteLLM_DailyGuardrailUsageUnits",)


@pytest.mark.asyncio
async def test_member_activity_requires_both_the_requested_hierarchy_level_and_app_scope() -> None:
    async with _daily_activity_database() as database:
        await database.execute_raw(
            'CREATE TABLE "LiteLLM_DailyCustomerMemberSpend" '
            '(LIKE public."LiteLLM_DailyCustomerMemberSpend" INCLUDING DEFAULTS)'
        )
        await database.execute_raw(
            """INSERT INTO "LiteLLM_DailyCustomerMemberSpend"
            (id, date, customer_org_id, customer_team_id, customer_member_id, app_group_id, app_id, api_key, updated_at)
            SELECT label, '2026-06-01', org, team, member, grp, app, label, NOW()
            FROM (VALUES ('both','org','team','member','group','app'), ('other-team','org','other','alt','group','app'),
                         ('other-org','other','team','alt','group','app'), ('other-app','org','team','member','group','y'),
                         ('other-group','org','team','member','z','app')) cases(label,org,team,member,grp,app)"""
        )
        repository: Final = _repository(database)
        for field, value, allowed in (
            ("customer_org_id", "org", {"both", "other-team"}),
            ("customer_team_id", "team", {"both", "other-org"}),
            ("customer_member_id", "member", {"both"}),
        ):
            scope: Final = replace(
                _scope(DailyActivityTable.CUSTOMER_MEMBER, field, value), app_id="app", app_group_id="group"
            )
            page: Final = await repository.daily_rows(scope, page=1, page_size=10)
            assert page.total_count == len(allowed)
            assert {row.id for row in page.rows} == allowed
            assert {row.api_key for row in (await repository.key_page(scope, offset=0, limit=10)).rows} == allowed


@pytest.mark.asyncio
async def test_daily_rows_preserve_the_model_timestamp_instants() -> None:
    from prisma.models import LiteLLM_DailyUserSpend

    async with _daily_activity_database() as database:
        rows: Final = await _repository(database).daily_rows(
            _scope(DailyActivityTable.USER, "user_id", "user-1"), page=1, page_size=1
        )
        (row,) = rows.rows
        original: Final = await database.litellm_dailyuserspend.find_unique(where={"id": row.id})
        assert original is not None
        assert isinstance(row, LiteLLM_DailyUserSpend)
        assert (row.created_at, row.updated_at) == (original.created_at, original.updated_at)
