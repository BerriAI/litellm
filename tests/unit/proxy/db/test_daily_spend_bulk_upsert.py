"""Tests for the single-statement daily spend upsert (LIT-5291)."""

import hashlib
import json
import re
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import replace
from typing import Final

import pytest

from litellm.proxy.db.daily_spend_bulk_upsert import (
    DAILY_SPEND_TABLES,
    build_bulk_upsert,
    conflict_key,
    hashed_row_id,
    merge_by_conflict_key,
    retired_key_columns,
)
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.db_transaction_queue.daily_spend_update_queue import DailySpendUpdateQueue
from litellm.proxy.db.rollup_lock_timeout import rollup_lock_timeout_sql

TAG_TABLE = DAILY_SPEND_TABLES["tag"]
USER_TABLE = DAILY_SPEND_TABLES["user"]
TEAM_TABLE = DAILY_SPEND_TABLES["team"]

# Every nullable member of the unique constraint, so a test that only varied the provider
# cannot pass while a sibling column still leaks a NULL into the conflict target.
NULLABLE_KEY_COLUMNS = ("model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint")


def tag_txn(**overrides):
    return {
        "tag": "team-a",
        "date": "2026-08-10",
        "api_key": "sk-hash",
        "model": "gpt-4o-mini",
        "model_group": "gpt-4o-mini",
        "custom_llm_provider": "openai",
        "mcp_namespaced_tool_name": "",
        "endpoint": "/chat/completions",
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "spend": 0.25,
        "api_requests": 1,
        "successful_requests": 1,
        "failed_requests": 0,
        "request_id": "req-1",
        **overrides,
    }


@pytest.mark.parametrize("column", NULLABLE_KEY_COLUMNS)
def test_conflict_key_normalizes_every_nullable_key_column(column):
    """A NULL member can never match itself in a unique index, so the row would be
    re-inserted on every flush. Each nullable key column must arrive as ''."""
    key = conflict_key(TAG_TABLE, tag_txn(**{column: None}))

    assert "" in key
    assert None not in key
    assert key == conflict_key(TAG_TABLE, tag_txn(**{column: ""}))


@pytest.mark.parametrize("order", [("null_first"), ("empty_first")])
def test_null_and_empty_provider_merge_into_one_row(order):
    """Two queue entries differing only in NULL versus '' arbitrate to the same row.
    Postgres rejects one statement touching a row twice, so they must be folded first.
    Asserted under both input orders: a single ordering would prove nothing here."""
    null_entry = tag_txn(custom_llm_provider=None, spend=0.25, api_requests=1)
    empty_entry = tag_txn(custom_llm_provider="", spend=0.75, api_requests=3)
    transactions = (null_entry, empty_entry) if order == "null_first" else (empty_entry, null_entry)

    merged = merge_by_conflict_key(TAG_TABLE, transactions)

    assert len(merged) == 1
    _, folded = merged[0]
    assert folded["spend"] == pytest.approx(1.0)
    assert folded["api_requests"] == 4


def test_distinct_keys_are_not_merged_and_are_ordered_deterministically():
    unordered = (tag_txn(tag="z-team"), tag_txn(tag="a-team"), tag_txn(tag="m-team"))

    merged = merge_by_conflict_key(TAG_TABLE, unordered)

    assert [txn["tag"] for _, txn in merged] == ["a-team", "m-team", "z-team"]
    assert merged == merge_by_conflict_key(TAG_TABLE, tuple(reversed(unordered)))


def test_one_statement_carries_every_row_in_the_batch():
    batch = merge_by_conflict_key(TAG_TABLE, tuple(tag_txn(tag=f"team-{i}") for i in range(100)))

    sql, params = build_bulk_upsert(TAG_TABLE, batch)

    assert sql.count("INSERT INTO") == 1
    assert len(re.findall(r"ON CONFLICT", sql)) == 1
    # 27 bound columns per row plus the inlined updated_at, so the row count is what
    # separates one multi-row statement from a hundred single-row ones.
    assert len(params) == 100 * 27
    assert "$2600::text" in sql
    assert sql.count("(NOW() AT TIME ZONE 'UTC')") == 100 + 1


def _conflict_target(sql: str) -> str:
    conflict_target = re.search(r"ON CONFLICT \(([^)]*)\)", sql)
    assert conflict_target is not None
    return conflict_target.group(1)


def _written_rows(sql: str, params: tuple[object, ...]) -> list[dict[str, object]]:
    columns = re.findall(r'"([^"]+)"', sql.split("\nVALUES")[0])[1:-1]
    return [
        dict(zip(columns, params[start : start + len(columns)], strict=True))
        for start in range(0, len(params), len(columns))
    ]


ENTITIES_WITH_A_RETIRED_KEY = ("user", "team", "org", "end_user", "agent", "tag")


def _entity_txn(entity: str, **overrides: object) -> dict[str, object]:
    base = {k: v for k, v in tag_txn().items() if k not in ("tag", "request_id")}
    return {**base, DAILY_SPEND_TABLES[entity].entity_id_column: "entity-1", **overrides}


@pytest.mark.parametrize("entity", ENTITIES_WITH_A_RETIRED_KEY)
def test_direct_and_routed_requests_on_one_deployment_keep_their_own_row(entity: str):
    table = DAILY_SPEND_TABLES[entity]
    direct = _entity_txn(entity, model_group="tier-simple", spend=0.25)
    routed = _entity_txn(entity, model_group="smart-router", spend=1.0)

    rows = _written_rows(*build_bulk_upsert(table, merge_by_conflict_key(table, (direct, routed, routed))))

    assert sorted((row["model_group"], row["spend"], row["api_requests"]) for row in rows) == [
        ("smart-router", 2.0, 2),
        ("tier-simple", 0.25, 1),
    ]
    assert len({row["id"] for row in rows}) == 2


@pytest.mark.parametrize("entity", ENTITIES_WITH_A_RETIRED_KEY)
def test_every_flush_of_one_identity_arbitrates_on_the_same_id(entity: str):
    table = DAILY_SPEND_TABLES[entity]
    first_sql, first = build_bulk_upsert(table, merge_by_conflict_key(table, (_entity_txn(entity, spend=1.0),)))
    _, second = build_bulk_upsert(table, merge_by_conflict_key(table, (_entity_txn(entity, spend=9.0),)))

    assert _conflict_target(first_sql) == '"id"'
    assert first[0] == second[0]


def test_a_missing_and_an_empty_model_group_are_one_identity():
    merged = merge_by_conflict_key(TAG_TABLE, (tag_txn(model_group=None), tag_txn(model_group="")))

    (row,) = _written_rows(*build_bulk_upsert(TAG_TABLE, merged))
    assert row["model_group"] == ""
    assert row["api_requests"] == 2


@pytest.mark.parametrize("entity", ENTITIES_WITH_A_RETIRED_KEY)
def test_while_the_retired_key_is_on_the_table_rows_merge_and_arbitrate_on_it(entity: str):
    table = DAILY_SPEND_TABLES[entity]
    retired_key = retired_key_columns(table)
    transactions = (_entity_txn(entity, model_group="tier-simple"), _entity_txn(entity, model_group="smart-router"))

    sql, params = build_bulk_upsert(table, merge_by_conflict_key(table, transactions), retired_key)

    assert _conflict_target(sql) == (
        f'"{table.entity_id_column}", "date", "api_key", "model", "custom_llm_provider", '
        '"mcp_namespaced_tool_name", "endpoint"'
    )
    (row,) = _written_rows(sql, params)
    assert row["spend"] == pytest.approx(0.5)
    assert row["api_requests"] == 2


def test_no_stable_id_is_written_while_the_retired_key_arbitrates():
    """Two writers inserting one new row at once would collide on the id, which is not the conflict
    target then, and Postgres would reject the second one's spend instead of adding it."""
    retired_key = retired_key_columns(USER_TABLE)
    batch = merge_by_conflict_key(USER_TABLE, (_entity_txn("user"),))

    ids = {build_bulk_upsert(USER_TABLE, batch, retired_key)[1][0] for _ in range(2)}

    assert len(ids) == 2
    assert hashed_row_id(USER_TABLE, conflict_key(USER_TABLE, batch[0][1])) not in ids


def test_columns_only_the_retired_key_has_are_named_in_the_target_without_being_inserted():
    retired_key = (*retired_key_columns(TEAM_TABLE), "user_id", "ai_tool")
    batch = merge_by_conflict_key(
        TEAM_TABLE,
        (_entity_txn("team", model_group="tier-simple"), _entity_txn("team", model_group="smart-router")),
    )
    sql, params = build_bulk_upsert(TEAM_TABLE, batch, retired_key)

    assert len(_written_rows(sql, params)) == 1
    assert _conflict_target(sql) == (
        '"team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint", '
        '"user_id", "ai_tool"'
    )
    insert_columns = sql.split("VALUES", 1)[0]
    assert '"user_id"' not in insert_columns
    assert '"ai_tool"' not in insert_columns


@pytest.mark.parametrize(
    "column",
    [
        "prompt_tokens",
        "completion_tokens",
        "spend",
        "guardrail_spend",
        "customer_margin_spend",
        "api_requests",
        "successful_requests",
        "failed_requests",
        "total_response_time_ms",
        "timed_requests",
    ],
)
def test_counters_increment_rather_than_overwrite(column):
    """An overwrite would silently discard every earlier flush's spend for that row."""
    sql, _ = build_bulk_upsert(TAG_TABLE, merge_by_conflict_key(TAG_TABLE, (tag_txn(),)))

    assert f'"{column}" = "LiteLLM_DailyTagSpend"."{column}" + EXCLUDED."{column}"' in sql


def test_request_id_is_preserved_when_a_later_batch_carries_none():
    sql, params = build_bulk_upsert(TAG_TABLE, merge_by_conflict_key(TAG_TABLE, (tag_txn(request_id=None),)))

    assert '"request_id" = COALESCE(EXCLUDED."request_id", "LiteLLM_DailyTagSpend"."request_id")' in sql
    assert None in params


def test_non_tag_tables_carry_no_request_id_column():
    user_txn = {**tag_txn(), "user_id": "u-1"}
    del user_txn["tag"]

    sql, _ = build_bulk_upsert(USER_TABLE, merge_by_conflict_key(USER_TABLE, (user_txn,)))

    assert "request_id" not in sql
    assert '"user_id"' in sql


class _RecordingDb:
    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple[object, ...]]] = []
        self.session_settings: list[tuple[str, tuple[object, ...]]] = []

    async def execute_raw(self, query: str, *args: object) -> int:
        if query == rollup_lock_timeout_sql():
            self.session_settings.append((query, args))
            return 0
        self.statements.append((query, args))
        return len(args)

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator["_RecordingDb"]:
        yield self

    def tx(self, timeout: object = None) -> AbstractAsyncContextManager["_RecordingDb"]:
        return self._tx()


class _RecordingPrismaClient:
    def __init__(self) -> None:
        self.db = _RecordingDb()


@pytest.mark.asyncio
async def test_writer_issues_one_statement_per_batch_not_one_per_key():
    """The whole point of LIT-5291: 250 aggregated keys must not become 250 statements."""
    prisma_client = _RecordingPrismaClient()
    transactions = {f"k{i}": tag_txn(tag=f"team-{i}") for i in range(250)}

    await DBSpendUpdateWriter.update_daily_tag_spend(
        n_retry_times=0,
        prisma_client=prisma_client,
        proxy_logging_obj=None,
        daily_spend_transactions=transactions,
    )

    # 250 keys at a batch size of 100 is three statements, one per batch.
    assert len(prisma_client.db.statements) == 3
    assert [statement.count("ON CONFLICT") for statement, _ in prisma_client.db.statements] == [1, 1, 1]
    assert transactions == {}


@pytest.mark.asyncio
async def test_writer_survives_a_transaction_whose_key_columns_are_null():
    """A NULL key column used to raise out of prisma and drop the whole batch's spend."""
    prisma_client = _RecordingPrismaClient()
    transactions = {
        "mcp": tag_txn(model=None, custom_llm_provider=None, mcp_namespaced_tool_name="server/tool"),
        "chat": tag_txn(),
    }

    await DBSpendUpdateWriter.update_daily_tag_spend(
        n_retry_times=0,
        prisma_client=prisma_client,
        proxy_logging_obj=None,
        daily_spend_transactions=transactions,
    )

    assert len(prisma_client.db.statements) == 1
    _, params = prisma_client.db.statements[0]
    assert None not in params[:9]
    assert transactions == {}


def test_customer_daily_rows_keep_historical_parent_attribution_when_member_id_is_reused():
    table = DAILY_SPEND_TABLES["customer_member"]
    first = {
        **tag_txn(),
        "customer_member_id": "member",
        "customer_team_id": "team-before",
        "customer_org_id": "org-before",
    }
    second = {**first, "customer_team_id": "team-after", "customer_org_id": "org-after", "spend": 0.75}
    merged = merge_by_conflict_key(table, (first, first, second))
    assert len(merged) == 2
    assert {(row["customer_team_id"], row["customer_org_id"], row["spend"]) for _, row in merged} == {
        ("team-before", "org-before", 0.5),
        ("team-after", "org-after", 0.75),
    }
    sql, params = build_bulk_upsert(table, merged)
    assert 'ON CONFLICT ("id")' in sql
    assert all(identity in params for identity in ("member", "team-before", "org-before", "team-after", "org-after"))
    row_ids = {params[index] for index in range(0, len(params), len(params) // 2)}
    assert len(row_ids) == 2
    assert row_ids == {params[0] for _, _ in (build_bulk_upsert(table, merged[:1]),)} | {
        build_bulk_upsert(table, merged[1:])[1][0]
    }


def test_customer_daily_aliases_of_one_model_keep_separate_rows_under_a_stable_id():
    table = DAILY_SPEND_TABLES["customer_member"]
    base = {**tag_txn(), "customer_member_id": "member", "customer_team_id": "team", "customer_org_id": "org"}
    merged = merge_by_conflict_key(
        table,
        (
            {**base, "model_group": "alias-a"},
            {**base, "model_group": "alias-a", "spend": 0.25},
            {**base, "model_group": "alias-b"},
        ),
    )
    assert sorted((row["model_group"], row["spend"]) for _, row in merged) == [("alias-a", 0.5), ("alias-b", 0.25)]
    _, params = build_bulk_upsert(table, merged)
    first_id, second_id = params[0], params[len(params) // 2]
    assert first_id != second_id
    assert build_bulk_upsert(table, merged[:1])[1][0] == first_id


def test_app_daily_rows_split_but_empty_app_preserves_the_pre_app_hash() -> None:
    table: Final = DAILY_SPEND_TABLES["customer_member"]
    base: Final = {
        **tag_txn(),
        "customer_member_id": "member",
        "customer_team_id": "team",
        "customer_org_id": "org",
    }
    legacy_columns: Final = (
        "customer_member_id",
        "customer_team_id",
        "customer_org_id",
        "date",
        "api_key",
        "model",
        "custom_llm_provider",
        "mcp_namespaced_tool_name",
        "endpoint",
        "model_group",
    )
    legacy_pairs: Final = sorted((column, str(base.get(column) or "")) for column in legacy_columns)
    legacy_id: Final = hashlib.sha256(json.dumps(legacy_pairs, separators=(",", ":")).encode()).hexdigest()
    merged: Final = merge_by_conflict_key(
        table,
        (
            base,
            {**base, "app_id": ""},
            {**base, "app_id": "app-a"},
            {**base, "app_id": "app-b"},
        ),
    )
    assert len(merged) == 3
    ids: Final = tuple(build_bulk_upsert(table, (row,))[1][0] for row in merged)
    assert len(set(ids)) == 3 and legacy_id in ids
    assert sorted(row["spend"] for _, row in merged) == [0.25, 0.25, 0.5]


@pytest.mark.asyncio
async def test_old_and_new_queue_keys_flush_once_to_the_same_ungrouped_customer_row() -> None:
    table: Final = DAILY_SPEND_TABLES["customer_member"]
    legacy_table: Final = replace(
        table, parent_id_columns=tuple(column for column in table.parent_id_columns if column != "app_group_id")
    )
    legacy: Final = {
        **tag_txn(),
        "customer_member_id": "member",
        "customer_team_id": "team",
        "customer_org_id": "org",
        "app_id": "app",
    }
    current: Final = {**legacy, "app_group_id": "", "spend": 0.75, "api_requests": 3}
    queue: Final = DailySpendUpdateQueue()
    await queue.add_update({json.dumps(conflict_key(legacy_table, legacy)): legacy})
    await queue.add_update({json.dumps(conflict_key(table, current)): current})
    transactions: Final = await queue.flush_and_get_aggregated_daily_spend_update_transactions()
    assert len(transactions) == 2
    prisma_client: Final = _RecordingPrismaClient()

    await DBSpendUpdateWriter.update_daily_customer_member_spend(
        n_retry_times=0,
        prisma_client=prisma_client,
        proxy_logging_obj=None,
        daily_spend_transactions=transactions,
    )

    assert len(prisma_client.db.statements) == 1
    sql, params = prisma_client.db.statements[0]
    columns: Final = tuple(re.findall(r'"([^"]+)"', sql.split("\nVALUES")[0]))[1:-1]
    row: Final = dict(zip(columns, params, strict=True))
    assert row["id"] == hashed_row_id(legacy_table, conflict_key(legacy_table, legacy))
    assert row["app_group_id"] == ""
    assert row["spend"] == pytest.approx(1.0)
    assert row["api_requests"] == 4
    assert transactions == {}
