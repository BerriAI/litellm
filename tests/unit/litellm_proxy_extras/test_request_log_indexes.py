import logging
import re
from pathlib import Path
from typing import Final, NoReturn

import psycopg
import pytest
from litellm_proxy_extras.migration_recovery import is_additive_migration, is_inert_migration
from litellm_proxy_extras.request_log_indexes import (
    REQUEST_LOG_INDEXES,
    RequestLogIndex,
    db_push_schema_arguments,
    ensure_request_log_indexes,
    filter_request_log_index_diff,
    schema_without_indexes,
)

PACKAGE: Final = Path(__file__).resolve().parents[3] / "litellm" / "proxy-extras" / "litellm_proxy_extras"
SCHEMA: Final = PACKAGE / "schema.prisma"
INERT_MIGRATIONS: Final = (
    "20260823000000_add_spend_logs_api_key_starttime_index",
    "20260831120001_spend_logs_litellm_call_id_index",
    "20250510142544_add_session_id_index_spend_logs",
    "20260228100000_add_spend_logs_composite_index",
    "20260724000000_add_spend_log_tool_index_start_time_idx",
)
CALL_ID_INDEX: Final = RequestLogIndex(
    "LiteLLM_SpendLogs", "LiteLLM_SpendLogs_litellm_call_id_idx", '("litellm_call_id")'
)


def _prisma_indexes_of(schema: str, model: str) -> frozenset[str]:
    """The index names Prisma derives for a model's @@index declarations: <model>_<columns joined by _>_idx."""
    body: Final = re.search(rf"model {model} \{{(.*?)\n\}}", schema, re.DOTALL)
    assert body is not None, model
    declarations: Final[tuple[str, ...]] = tuple(
        match.group(1) for match in re.finditer(r"@@index\(\[([^\]]+)\]\)", body.group(1))
    )
    return frozenset(
        f"{model}_{'_'.join(column.strip() for column in columns.split(','))}_idx" for columns in declarations
    )


class TestTheIndexList:
    def test_every_plain_migration_job_index_is_declared_in_the_prisma_schema_under_the_same_name(self):
        schema: Final = SCHEMA.read_text()
        for index in REQUEST_LOG_INDEXES:
            if index.predicate is not None:
                continue
            assert index.name in _prisma_indexes_of(schema, index.table), index

    @pytest.mark.parametrize("name", INERT_MIGRATIONS)
    def test_the_migrations_that_used_to_build_these_indexes_run_no_sql(self, name: str):
        assert is_inert_migration((PACKAGE / "migrations" / name / "migration.sql").read_text())


class TestIsInertMigration:
    @pytest.mark.parametrize(
        "script",
        (
            "",
            "-- only a comment\n",
            "/* block */\n-- line\n",
            "-- a semicolon; in a comment\n",
            ";\n;",
            "-- why\nSELECT 1;\n",
            "select 1",
        ),
        ids=(
            "empty",
            "line-comment",
            "both-comments",
            "semicolon-in-comment",
            "bare-separators",
            "select-1",
            "lowercase",
        ),
    )
    def test_comments_and_a_select_1_alone_are_inert(self, script: str):
        assert is_inert_migration(script) is True

    @pytest.mark.parametrize(
        "script",
        (
            "SELECT 2;",
            'SELECT 1 FROM "LiteLLM_SpendLogs";',
            '-- comment\nCREATE INDEX "ix" ON "t" ("a");',
            "/* c */ ALTER TABLE t ADD COLUMN a TEXT",
            'SELECT 1; DROP INDEX "ix";',
            'SELECT 1; -- why\rDROP INDEX "ix";',
            'SELECT 1; /* /* */ -- */ DROP INDEX "ix";',
        ),
        ids=(
            "select-2",
            "select-from",
            "index-after-comment",
            "alter-after-block-comment",
            "drop-after-select-1",
            "drop-after-a-carriage-return",
            "drop-after-a-nested-comment",
        ),
    )
    def test_any_statement_is_not_inert(self, script: str):
        assert is_inert_migration(script) is False


class TestIsAdditiveMigration:
    @pytest.mark.parametrize(
        "name",
        ("20261218120000_roles", "20261209000000_add_chat_ui_conversations", "20261208193000_add_virtual_key_allowed_ips"),
    )
    def test_shipped_migrations_that_only_add_missing_objects_are_additive(self, name: str):
        assert is_additive_migration((PACKAGE / "migrations" / name / "migration.sql").read_text()) is True

    @pytest.mark.parametrize(
        "name",
        ("20261221010000_memory_owner_deletion", "20261203000000_drop_ai_tool_spend", "20261209000000_fleet_key_alias_index"),
    )
    def test_shipped_migrations_that_drop_run_code_or_build_concurrently_are_not_additive(self, name: str):
        assert is_additive_migration((PACKAGE / "migrations" / name / "migration.sql").read_text()) is False

    @pytest.mark.parametrize(
        "script",
        (
            "SET LOCAL lock_timeout = '10s';\n-- why\nCREATE UNIQUE INDEX IF NOT EXISTS \"ix\" ON \"t\"(\"a\");",
            "CREATE TABLE IF NOT EXISTS \"t\" (\"a\" TEXT DEFAULT 'x;y', \"b\" INT REFERENCES \"u\"(\"id\"));",
            'ALTER TABLE "t" ADD COLUMN IF NOT EXISTS "a" TEXT, ADD COLUMN IF NOT EXISTS "b" NUMERIC(10,2);',
            "/* only comments */ -- and SELECT 1\nSELECT 1;",
            'CREATE TABLE IF NOT EXISTS "t" ("a" INT, "b" INT GENERATED ALWAYS AS ("a" * 2) STORED);',
        ),
        ids=("index-after-set-local", "semicolon-in-string", "several-added-columns", "inert", "generated-column"),
    )
    def test_statements_that_only_create_what_is_missing_are_additive(self, script: str):
        assert is_additive_migration(script) is True

    @pytest.mark.parametrize(
        "script",
        (
            "CREATE TABLE IF NOT EXISTS \"t\" (\"a\" TEXT DEFAULT '--'); DELETE FROM \"u\";",
            "CREATE TABLE IF NOT EXISTS \"t\" (\"a\" TEXT DEFAULT E'\\''); DROP TABLE \"u\"; -- '",
            'ALTER TABLE "t" ADD COLUMN IF NOT EXISTS "a" TEXT, DROP COLUMN "b";',
            'ALTER TABLE "t" ADD COLUMN "a" TEXT;',
            'CREATE TABLE "t" ("a" INT);',
            'CREATE INDEX CONCURRENTLY IF NOT EXISTS "ix" ON "t" ("a");',
            'DO $$ BEGIN CREATE TABLE IF NOT EXISTS "t" ("a" INT); END $$;',
            'CREATE TABLE IF NOT EXISTS "t" ("a" INT); INSERT INTO "t" VALUES (1);',
            'CREATE TABLE IF NOT EXISTS "t" ("a" INT) /* ( /* nested */ */; DELETE FROM "u";',
            'CREATE TABLE IF NOT EXISTS "t" ("a" INT); -- why\rDELETE FROM "u";',
            'CREATE TABLE IF NOT EXISTS "t" AS WITH "d" AS (DELETE FROM "u" RETURNING *) SELECT * FROM "d";',
            'CREATE TABLE IF NOT EXISTS "t" WITH (fillfactor = 70) AS SELECT * FROM "u";',
        ),
        ids=(
            "delete-after-dashes-in-a-string",
            "drop-after-an-escaped-quote",
            "drop-beside-an-added-column",
            "column-without-if-not-exists",
            "table-without-if-not-exists",
            "concurrent-index",
            "dollar-quoted-body",
            "insert-after-a-table",
            "delete-after-a-nested-comment",
            "delete-after-a-carriage-return",
            "table-filled-by-a-query",
            "table-filled-by-a-query-after-options",
        ),
    )
    def test_any_statement_that_can_change_existing_state_is_not_additive(self, script: str):
        assert is_additive_migration(script) is False


class TestPartitionIndexName:
    def test_a_partition_gets_the_name_postgres_would_give_an_inherited_index(self):
        assert CALL_ID_INDEX.partition_index_name("LiteLLM_SpendLogs_p2026_09") == (
            "LiteLLM_SpendLogs_p2026_09_litellm_call_id_idx"
        )

    def test_an_index_not_prefixed_by_its_table_keeps_its_whole_name(self):
        index = RequestLogIndex("LiteLLM_SpendLogs", "call_id_lookup", '("litellm_call_id")')
        assert index.partition_index_name("LiteLLM_SpendLogs_pdefault") == "LiteLLM_SpendLogs_pdefault_call_id_lookup"

    def test_a_long_name_is_cut_to_63_bytes_with_a_digest_that_keeps_partitions_apart(self):
        first = CALL_ID_INDEX.partition_index_name("LiteLLM_SpendLogs_p" + "x" * 50 + "_2026_09")
        second = CALL_ID_INDEX.partition_index_name("LiteLLM_SpendLogs_p" + "x" * 50 + "_2026_10")
        assert len(first.encode()) == 63 and len(second.encode()) == 63
        assert first != second
        assert first.startswith("LiteLLM_SpendLogs_p") and first[-9] == "_"

    def test_the_byte_limit_counts_multibyte_characters(self):
        name = CALL_ID_INDEX.partition_index_name("é" * 40)
        assert len(name.encode()) <= 63 and len(name) < 63


class TestColumns:
    def test_predicate_columns_are_not_index_keys(self):
        index: Final = RequestLogIndex(
            "users", "restricted", '("user_id") WHERE ("blocked" OR "budget_id" IS NOT NULL)'
        )
        assert index.columns == ("user_id",)
        assert index.predicate == '("blocked" OR "budget_id" IS NOT NULL)'

    def test_the_columns_are_the_quoted_names_of_the_definition_in_order(self):
        index = RequestLogIndex(
            "LiteLLM_SpendLogs", "LiteLLM_SpendLogs_api_key_startTime_idx", '("api_key", "startTime")'
        )
        assert index.columns == ("api_key", "startTime")

    def test_every_migration_job_index_names_at_least_one_column(self):
        assert all(index.columns for index in REQUEST_LOG_INDEXES)


DRIFT_WITH_BOTH_INDEXES: Final = (
    "-- CreateIndex\n"
    'CREATE INDEX "LiteLLM_SpendLogs_litellm_call_id_idx" ON "LiteLLM_SpendLogs"("litellm_call_id");\n'
    "\n"
    "-- CreateIndex\n"
    'CREATE INDEX "LiteLLM_SpendLogs_api_key_startTime_idx" ON "LiteLLM_SpendLogs"("api_key", "startTime");\n'
)


class TestFilterRequestLogIndexDiff:
    @pytest.mark.parametrize("prefix", ("DROP INDEX ", "DROP INDEX IF EXISTS ", 'DROP INDEX CONCURRENTLY "public".'))
    def test_partial_index_drops_are_removed_but_other_drift_survives(self, prefix: str):
        other: Final = 'ALTER TABLE "LiteLLM_EndUserTable" ADD COLUMN alias TEXT;'
        statement: Final = prefix + '"LiteLLM_EndUserTable_restricted_idx";'
        assert filter_request_log_index_diff(statement) == ""
        assert other in filter_request_log_index_diff(statement + other)

    def test_a_drift_script_that_only_creates_the_migration_job_indexes_becomes_empty(self):
        assert filter_request_log_index_diff(DRIFT_WITH_BOTH_INDEXES) == ""

    def test_other_statements_survive_with_the_migration_job_indexes_removed(self):
        other: Final = '-- AlterTable\nALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN     "updated_by" TEXT;\n'
        filtered = filter_request_log_index_diff(other + DRIFT_WITH_BOTH_INDEXES)
        assert 'ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN     "updated_by" TEXT;' in filtered
        assert "LiteLLM_SpendLogs_litellm_call_id_idx" not in filtered
        assert "LiteLLM_SpendLogs_api_key_startTime_idx" not in filtered

    def test_an_index_of_another_name_on_spend_logs_is_kept(self):
        sql: Final = 'CREATE INDEX "LiteLLM_SpendLogs_end_user_idx" ON "LiteLLM_SpendLogs"("end_user");\n'
        assert filter_request_log_index_diff(sql) == sql

    def test_a_drop_of_a_migration_job_index_is_kept_for_the_operator_to_see(self):
        sql: Final = 'DROP INDEX "LiteLLM_SpendLogs_litellm_call_id_idx";\n'
        assert filter_request_log_index_diff(sql) == sql

    def test_an_empty_script_stays_empty(self):
        assert filter_request_log_index_diff("") == ""

    @pytest.mark.parametrize(
        "name",
        (
            "LiteLLM_SpendLogDelivery_retry_due_idx",
            "LiteLLM_SpendLogDelivery_batch_idx",
            "LiteLLM_SpendLogDelivery_fresh_due_idx",
        ),
    )
    def test_a_drop_of_a_partial_delivery_index_is_removed(self, name: str):
        assert filter_request_log_index_diff(f'DROP INDEX "{name}";') == ""


TWO_MODELS_WITH_THE_SAME_COLUMNS: Final = """model A {
  user String
  startTime DateTime
  @@index([user, startTime])
  @@index([startTime(sort: Desc)], map: "a_recent")
}

model B {
  user String
  startTime DateTime
  @@index([user, startTime])
}
"""


class TestSchemaWithoutIndexes:
    def test_leaving_out_every_request_log_index_drops_exactly_their_declarations(self):
        schema: Final = SCHEMA.read_text()
        names: Final = frozenset(index.name for index in REQUEST_LOG_INDEXES)
        declared: Final = frozenset(index.name for index in REQUEST_LOG_INDEXES if index.predicate is None)
        stripped: Final = schema_without_indexes(schema, names)
        for table in frozenset(index.table for index in REQUEST_LOG_INDEXES if index.predicate is None):
            assert _prisma_indexes_of(stripped, table) == _prisma_indexes_of(schema, table) - names, table
        assert len(schema.splitlines()) - len(stripped.splitlines()) == len(declared)

    def test_only_the_named_models_declaration_is_dropped_when_another_model_has_the_same_columns(self):
        stripped: Final = schema_without_indexes(TWO_MODELS_WITH_THE_SAME_COLUMNS, frozenset({"A_user_startTime_idx"}))
        assert stripped == TWO_MODELS_WITH_THE_SAME_COLUMNS.replace("  @@index([user, startTime])\n", "", 1)

    def test_a_declaration_with_a_map_name_is_matched_by_that_name_only(self):
        assert "a_recent" not in schema_without_indexes(TWO_MODELS_WITH_THE_SAME_COLUMNS, frozenset({"a_recent"}))
        assert schema_without_indexes(
            TWO_MODELS_WITH_THE_SAME_COLUMNS, frozenset({"A_startTime_idx"})
        ) == TWO_MODELS_WITH_THE_SAME_COLUMNS

    def test_db_push_keeps_the_shipped_schema_when_the_database_cannot_be_read(self):
        def connect(database_url: str) -> NoReturn:
            raise psycopg.OperationalError("connection to server at writer failed: Connection refused")

        with db_push_schema_arguments(SCHEMA, "postgresql://writer:5432/litellm", "public", connect=connect) as arguments:
            assert arguments == ()


class TestEnsureRequestLogIndexesWithoutAUsableDriver:
    DATABASE_URL: Final = "postgresql://user:secret@writer:5432/litellm"

    def test_an_unloadable_psycopg_skips_the_build_as_done_without_connecting(
        self, unloadable_psycopg: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        def connect(database_url: str) -> NoReturn:
            raise AssertionError(f"connected to {database_url} although psycopg could not be imported")

        with caplog.at_level(logging.WARNING, logger="litellm_proxy_extras"):
            built: Final = ensure_request_log_indexes(self.DATABASE_URL, "public", connect=connect)

        assert built is True
        messages: Final = tuple(record.getMessage() for record in caplog.records)
        skips: Final = tuple(message for message in messages if "skipping the request-log index build" in message)
        assert len(skips) == 1
        assert unloadable_psycopg in skips[0]

    def test_a_database_error_still_reports_the_indexes_as_not_built(self) -> None:
        def connect(database_url: str) -> NoReturn:
            raise psycopg.OperationalError("connection to server at writer failed: Connection refused")

        assert ensure_request_log_indexes(self.DATABASE_URL, "public", connect=connect) is False
