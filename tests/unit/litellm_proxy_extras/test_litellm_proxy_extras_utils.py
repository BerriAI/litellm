import glob
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Final, NoReturn

import pytest
from psycopg.conninfo import conninfo_to_dict

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../litellm-proxy-extras")
    ),
)

from litellm_proxy_extras.utils import (
    PARTITIONED_SPEND_LOGS_PUSH_ERROR,
    ProxyExtrasDBManager,
    _redact_command_error,
    _redact_credentials,
    filter_partitioned_spend_logs_diff,
)

# Path to the migrations directory
_MIGRATIONS_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../../../litellm/proxy-extras/litellm_proxy_extras/migrations",
    )
)


def test_coordination_failure_does_not_misclassify_fatal_password_as_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg
    from litellm_proxy_extras.migration_lock import _coordination_failure

    database_url: Final = "postgresql://u:FATAL@127.0.0.1:5432/db"
    monkeypatch.setenv("DATABASE_URL", database_url)
    error: Final = psycopg.OperationalError(
        'connection failed: connection to server at "127.0.0.1", port 5432 failed: '
        'FATAL:  password authentication failed for user "u"'
    )

    result: Final = _coordination_failure(database_url, error, connecting=True)

    assert result.startswith("Lost or could not establish v2 migration coordination with the database: ")
    assert "P1001" not in result


@pytest.mark.parametrize(
    ("message", "detail"),
    [
        (
            'connection failed: connection to server at "127.0.0.1", port 5432 failed: SSL error: '
            "certificate verify failed",
            "certificate verify failed",
        ),
        (
            'connection failed: connection to server at "127.0.0.1", port 5432 failed: server certificate '
            'for "db.internal" does not match host name "127.0.0.1"',
            "does not match host name",
        ),
        (
            'connection failed: connection to server at "127.0.0.1", port 5432 failed: server does not support '
            "SSL, but SSL was required",
            "SSL was required",
        ),
    ],
)
def test_coordination_failure_does_not_label_tls_failures_as_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
    detail: str,
) -> None:
    import psycopg
    from litellm_proxy_extras.migration_lock import _coordination_failure

    database_url: Final = "postgresql://u:pw@127.0.0.1:5432/db"
    monkeypatch.setenv("DATABASE_URL", database_url)
    error: Final = psycopg.OperationalError(message)

    result: Final = _coordination_failure(database_url, error, connecting=True)

    assert result.startswith("Lost or could not establish v2 migration coordination with the database: ")
    assert "P1001" not in result
    assert detail in result


@pytest.mark.parametrize(
    ("database_url", "message", "host"),
    [
        (
            "postgresql://u:pw@certificate-db.internal:5432/db",
            'connection failed: connection to server at "certificate-db.internal" (10.0.0.5), port 5432 failed: '
            "Connection refused",
            "certificate-db.internal",
        ),
        (
            "postgresql://u:pw@SSL-primary:5432/db",
            'connection failed: connection to server at "SSL-primary" (10.0.0.6), port 5432 failed: '
            "Connection refused",
            "ssl-primary",
        ),
        (
            "postgresql://u:pw@certificate-db.invalid:5432/db",
            "connection failed: failed to resolve host 'certificate-db.invalid': [Errno -2] "
            "Name or service not known",
            "certificate-db.invalid",
        ),
    ],
)
def test_coordination_failure_labels_unreachable_hosts_named_like_tls_markers(
    monkeypatch: pytest.MonkeyPatch,
    database_url: str,
    message: str,
    host: str,
) -> None:
    import psycopg
    from litellm_proxy_extras.migration_lock import _coordination_failure

    monkeypatch.setenv("DATABASE_URL", database_url)
    error: Final = psycopg.OperationalError(message)

    result: Final = _coordination_failure(database_url, error, connecting=True)

    assert f"P1001: Can't reach database server at `{host}:5432`" in result


def test_coordination_failure_labels_connection_refused_as_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg
    from litellm_proxy_extras.migration_lock import _coordination_failure

    database_url: Final = "postgresql://u:pw@127.0.0.1:5432/db"
    monkeypatch.setenv("DATABASE_URL", database_url)
    error: Final = psycopg.OperationalError(
        'connection failed: connection to server at "127.0.0.1", port 5432 failed: Connection refused'
    )

    result: Final = _coordination_failure(database_url, error, connecting=True)

    assert result.startswith("Lost or could not establish v2 migration coordination with the database: ")
    assert "P1001: Can't reach database server at `127.0.0.1:5432`" in result


def test_custom_prisma_dir(monkeypatch):
    import tempfile

    # create a temp directory
    temp_dir = tempfile.mkdtemp()
    monkeypatch.setenv("LITELLM_MIGRATION_DIR", temp_dir)

    ## Check if the prisma dir is the temp directory
    assert ProxyExtrasDBManager._get_prisma_dir() == temp_dir

    ## Check if the schema.prisma file is in the temp directory
    schema_path = os.path.join(temp_dir, "schema.prisma")
    assert os.path.exists(schema_path)

    ## Check if the migrations dir is in the temp directory
    migrations_dir = os.path.join(temp_dir, "migrations")
    assert os.path.exists(migrations_dir)


def _get_all_migrations():
    """Return (migration_name, sql_content) pairs for all migrations."""
    migration_files = sorted(
        glob.glob(os.path.join(_MIGRATIONS_DIR, "*/migration.sql"))
    )
    results = []
    for path in migration_files:
        migration_name = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            results.append((migration_name, f.read()))
    return results


_LINE_COMMENT = re.compile(r"--.*$")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)

_PRE_GUARD_MIGRATIONS = frozenset({
    "20260331000000_add_prompt_environment_and_created_by",
    "20260418000000_add_adaptive_router_tables",
    "20260429161855_workflow_runs_tables",
    "20260605182307_add_timeout_to_mcp_server_table",
    "20260626120000_add_mcp_tool_search_enabled",
    "20260629000000_add_max_concurrent_requests_to_mcp_server_table",
    "20260710000000_add_dcr_bridge_to_mcp_server_table",
    "20260713230852_add_key_type_to_litellm_verification_token",
    "20260811172448_add_shadow_eval",
    "20260813180408_add_shadow_eval_direction",
    "20260814000000_add_proxy_worker_heartbeat",
    "20260817143646_add_daily_guardrail_usage_units",
    "20260818224500_add_shadow_eval_stopped_by",
    "20260819000000_shadow_eval_max_budget",
})


def _blanked_block_comments(sql):
    """`sql` with every `/* ... */` body blanked out, newlines kept so lines still count.

    Prisma opens a destructive migration with a `/* Warnings: You are about to drop the
    column ... */` header, which is prose about the statement rather than the statement.
    """
    return _BLOCK_COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), sql)


def _statements(sql):
    """(line_number, sql) for each line, with comments removed.

    Prisma writes its own explanations as `-- CREATE INDEX CONCURRENTLY ...`, which a
    raw-line scan reads as the statement it is describing.
    """
    return [
        (number, _LINE_COMMENT.sub("", line))
        for number, line in enumerate(_blanked_block_comments(sql).splitlines(), 1)
    ]


def _guarded_migrations(all_migrations):
    """Migrations the DDL rules apply to. Prisma checksums an applied migration, so the
    ones that predate these rules cannot be edited without breaking `migrate deploy`
    for existing installs; they are named once, and the rules bind everything after.
    """
    return [
        (name, sql) for name, sql in all_migrations if name not in _PRE_GUARD_MIGRATIONS
    ]


class TestMigrationSQLIdempotency:
    """Ensure all migration SQL files use idempotent DDL (IF [NOT] EXISTS).

    Migrations on pre-existing instances can fail when DDL statements assume
    the target object doesn't already exist (or still exists for drops).
    These tests enforce that all migrations use safe, re-runnable SQL patterns.
    """

    @pytest.fixture(scope="class")
    def all_migrations(self):
        migrations = _get_all_migrations()
        assert len(migrations) > 0, (
            f"No migrations found. "
            f"Check that _MIGRATIONS_DIR ({_MIGRATIONS_DIR}) is correct."
        )
        return migrations

    def test_create_table_uses_if_not_exists(self, all_migrations):
        """CREATE TABLE statements must use IF NOT EXISTS"""
        violations = []
        for migration_name, sql in _guarded_migrations(all_migrations):
            for line_num, line in _statements(sql):
                if re.search(
                    r"CREATE\s+TABLE\s+", line, re.IGNORECASE
                ) and not re.search(
                    r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS", line, re.IGNORECASE
                ):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert (
            not violations
        ), "CREATE TABLE without IF NOT EXISTS found in migrations:\n" + "\n".join(
            violations
        )

    def test_add_column_uses_if_not_exists(self, all_migrations):
        """ADD COLUMN statements must use IF NOT EXISTS"""
        violations = []
        for migration_name, sql in _guarded_migrations(all_migrations):
            for line_num, line in _statements(sql):
                if re.search(r"ADD\s+COLUMN\s+", line, re.IGNORECASE) and not re.search(
                    r"ADD\s+COLUMN\s+IF\s+NOT\s+EXISTS", line, re.IGNORECASE
                ):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert not violations, (
            "ADD COLUMN without IF NOT EXISTS found in recent migrations:\n"
            + "\n".join(violations)
        )

    def test_drop_column_uses_if_exists(self, all_migrations):
        """DROP COLUMN statements must use IF EXISTS"""
        violations = []
        for migration_name, sql in _guarded_migrations(all_migrations):
            for line_num, line in _statements(sql):
                if re.search(
                    r"DROP\s+COLUMN\s+", line, re.IGNORECASE
                ) and not re.search(
                    r"DROP\s+COLUMN\s+IF\s+EXISTS", line, re.IGNORECASE
                ):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert (
            not violations
        ), "DROP COLUMN without IF EXISTS found in recent migrations:\n" + "\n".join(
            violations
        )

    _DROP_COLUMN_ALLOWLIST = {
        "20250918083359_drop_spec_version_column_from_mcp_table",
        "20260213170952_access_group_change_to_model_name",
        "20260224203854_add_agent_object_permissions_table",
        "20261113120000_drop_customer_budget_reset_at",
        "20261113130000_customer_hierarchy_schema_cleanup",
    }

    def test_no_drop_column_statements(self, all_migrations):
        """Migrations must not drop columns — dropping columns is destructive
        and can break running application instances during rolling deploys."""
        violations = []
        for migration_name, sql in all_migrations:
            if migration_name in self._DROP_COLUMN_ALLOWLIST:
                continue
            for line_num, line in _statements(sql):
                if re.search(r"DROP\s+COLUMN", line, re.IGNORECASE):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert (
            not violations
        ), "DROP COLUMN found in migrations (destructive, not allowed):\n" + "\n".join(
            violations
        )

    def test_drop_index_uses_if_exists(self, all_migrations):
        """DROP INDEX statements must use IF EXISTS"""
        violations = []
        for migration_name, sql in _guarded_migrations(all_migrations):
            for line_num, line in _statements(sql):
                if re.search(r"DROP\s+INDEX\s+", line, re.IGNORECASE) and not re.search(
                    r"DROP\s+INDEX\s+IF\s+EXISTS", line, re.IGNORECASE
                ):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert (
            not violations
        ), "DROP INDEX without IF EXISTS found in recent migrations:\n" + "\n".join(
            violations
        )

    def test_create_index_uses_if_not_exists(self, all_migrations):
        """CREATE INDEX statements must use IF NOT EXISTS"""
        violations = []
        for migration_name, sql in _guarded_migrations(all_migrations):
            for line_num, line in _statements(sql):
                if re.search(
                    r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+", line, re.IGNORECASE
                ) and not re.search(
                    r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?IF\s+NOT\s+EXISTS",
                    line,
                    re.IGNORECASE,
                ):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert not violations, (
            "CREATE INDEX without IF NOT EXISTS found in recent migrations:\n"
            + "\n".join(violations)
        )

    def test_rename_column_is_guarded(self, all_migrations):
        """RENAME COLUMN must be inside a DO $$ IF EXISTS block"""
        violations = []
        for migration_name, sql in _guarded_migrations(all_migrations):
            in_do_block = False
            for line_num, line in _statements(sql):
                if re.search(r"DO\s+\$\$", line, re.IGNORECASE):
                    in_do_block = True
                if re.search(r"END\s+\$\$", line, re.IGNORECASE):
                    in_do_block = False
                if (
                    re.search(r"RENAME\s+COLUMN\s+", line, re.IGNORECASE)
                    and not in_do_block
                ):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert not violations, (
            "RENAME COLUMN without DO $$ IF EXISTS guard found in migrations:\n"
            + "\n".join(violations)
        )

    def test_add_constraint_is_guarded(self, all_migrations):
        """ADD CONSTRAINT must be inside a DO $$ IF NOT EXISTS block"""
        violations = []
        for migration_name, sql in _guarded_migrations(all_migrations):
            in_do_block = False
            for line_num, line in _statements(sql):
                if re.search(r"DO\s+\$\$", line, re.IGNORECASE):
                    in_do_block = True
                if re.search(r"END\s+\$\$", line, re.IGNORECASE):
                    in_do_block = False
                if (
                    re.search(r"ADD\s+CONSTRAINT\s+", line, re.IGNORECASE)
                    and not in_do_block
                ):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert not violations, (
            "ADD CONSTRAINT without DO $$ IF NOT EXISTS guard found in migrations:\n"
            + "\n".join(violations)
        )

    def test_drop_constraint_is_guarded(self, all_migrations):
        """DROP CONSTRAINT must be inside a DO $$ IF EXISTS block"""
        violations = []
        for migration_name, sql in _guarded_migrations(all_migrations):
            in_do_block = False
            for line_num, line in _statements(sql):
                if re.search(r"DO\s+\$\$", line, re.IGNORECASE):
                    in_do_block = True
                if re.search(r"END\s+\$\$", line, re.IGNORECASE):
                    in_do_block = False
                if (
                    re.search(r"DROP\s+CONSTRAINT\s+", line, re.IGNORECASE)
                    and not in_do_block
                ):
                    violations.append(f"  {migration_name}:{line_num}: {line.strip()}")
        assert not violations, (
            "DROP CONSTRAINT without DO $$ IF EXISTS guard found in migrations:\n"
            + "\n".join(violations)
        )


class TestMigrationGuardScope:
    """The guard must ignore SQL comments, exempt only the named pre-guard migrations,
    and still fail on a new migration that uses bare DDL."""

    _NEW = "20990101000000_a_new_migration"

    def _run_rules(self, migrations):
        suite = TestMigrationSQLIdempotency()
        failures = []
        for name in (
            "test_create_table_uses_if_not_exists",
            "test_add_column_uses_if_not_exists",
            "test_create_index_uses_if_not_exists",
            "test_add_constraint_is_guarded",
        ):
            try:
                getattr(suite, name)(migrations)
            except AssertionError:
                failures.append(name)
        return failures

    def test_a_comment_describing_ddl_is_not_the_ddl(self):
        sql = '-- CREATE TABLE "Foo" (id TEXT);\n-- ADD COLUMN "bar" TEXT;\n'
        assert self._run_rules([(self._NEW, sql)]) == []

    def test_a_prisma_warning_block_is_not_the_ddl_it_describes(self):
        sql = (
            "/*\n"
            "  Warnings:\n"
            "\n"
            "  - You are about to CREATE TABLE \"Foo\" and ADD COLUMN \"bar\".\n"
            "\n"
            "*/\n"
            'CREATE TABLE IF NOT EXISTS "Foo" (id TEXT);\n'
        )
        assert self._run_rules([(self._NEW, sql)]) == []

    def test_a_block_comment_does_not_shift_the_reported_line(self):
        sql = "/* filler\nfiller */\n" + 'CREATE TABLE "Foo" (id TEXT);\n'
        suite = TestMigrationSQLIdempotency()
        with pytest.raises(AssertionError) as failure:
            suite.test_create_table_uses_if_not_exists([(self._NEW, sql)])
        assert f"{self._NEW}:3:" in str(failure.value)

    def test_a_new_migration_with_bare_create_table_fails(self):
        assert "test_create_table_uses_if_not_exists" in self._run_rules(
            [(self._NEW, 'CREATE TABLE "Foo" (id TEXT);\n')]
        )

    def test_a_new_migration_with_bare_add_column_fails(self):
        assert "test_add_column_uses_if_not_exists" in self._run_rules(
            [(self._NEW, 'ALTER TABLE "Foo" ADD COLUMN "bar" TEXT;\n')]
        )

    def test_the_guarded_forms_pass(self):
        sql = (
            'CREATE TABLE IF NOT EXISTS "Foo" (id TEXT);\n'
            'ALTER TABLE "Foo" ADD COLUMN IF NOT EXISTS "bar" TEXT;\n'
            'CREATE INDEX IF NOT EXISTS "Foo_bar_idx" ON "Foo"("bar");\n'
        )
        assert self._run_rules([(self._NEW, sql)]) == []

    def test_a_pre_guard_migration_is_exempt_but_a_new_one_is_not(self):
        bare = 'CREATE TABLE "Foo" (id TEXT);\n'
        exempt = sorted(_PRE_GUARD_MIGRATIONS)[0]
        assert self._run_rules([(exempt, bare)]) == []
        assert self._run_rules([(self._NEW, bare)]) != []

    def test_every_pre_guard_migration_still_exists_on_disk(self):
        present = {name for name, _ in _get_all_migrations()}
        missing = _PRE_GUARD_MIGRATIONS - present
        assert not missing, f"pre-guard entries naming no migration: {sorted(missing)}"

    def test_no_pre_guard_entry_is_already_clean(self):
        by_name = dict(_get_all_migrations())
        redundant = [
            name
            for name in sorted(_PRE_GUARD_MIGRATIONS)
            if not self._run_rules([(TestMigrationGuardScope._NEW, by_name[name])])
        ]
        assert not redundant, f"these no longer violate and should be removed: {redundant}"


_PARTITIONED_DRIFT_SQL = """-- AlterTable
ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN     "updated_by" TEXT;

-- AlterTable
ALTER TABLE "LiteLLM_SpendLogs" DROP CONSTRAINT "LiteLLM_SpendLogs_pkey",
ADD COLUMN     "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
ADD COLUMN     "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
ADD CONSTRAINT "LiteLLM_SpendLogs_pkey" PRIMARY KEY ("request_id");

-- DropTable
DROP TABLE "LiteLLM_SpendLogs_legacy";
"""


class TestPartitionedSpendLogsDriftFilter:
    """A doc-partitioned LiteLLM_SpendLogs (litellm/scripts/db/partition_spend_logs.sql) has a
    composite primary key that schema.prisma cannot express, so `prisma migrate diff`
    emits a primary-key rewrite that Postgres rejects, aborting the whole drift script
    before its legitimate statements run."""

    def test_pk_rewrite_and_runbook_artifact_drops_are_removed(self):
        filtered = filter_partitioned_spend_logs_diff(_PARTITIONED_DRIFT_SQL)
        assert 'DROP CONSTRAINT "LiteLLM_SpendLogs_pkey"' not in filtered
        assert 'PRIMARY KEY ("request_id")' not in filtered
        assert "LiteLLM_SpendLogs_legacy" not in filtered

    def test_legitimate_statements_in_the_same_script_are_kept(self):
        filtered = filter_partitioned_spend_logs_diff(_PARTITIONED_DRIFT_SQL)
        assert 'ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN     "updated_by" TEXT;' in filtered
        assert 'ADD COLUMN     "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP' in filtered
        assert 'ADD COLUMN     "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP' in filtered
        assert filtered.count('ALTER TABLE "LiteLLM_SpendLogs"') == 1

    def test_an_alter_containing_only_the_pk_rewrite_is_dropped_entirely(self):
        sql = (
            'ALTER TABLE "LiteLLM_SpendLogs" DROP CONSTRAINT "LiteLLM_SpendLogs_pkey",\n'
            'ADD CONSTRAINT "LiteLLM_SpendLogs_pkey" PRIMARY KEY ("request_id");\n'
        )
        assert filter_partitioned_spend_logs_diff(sql).strip() == ""

    def test_other_tables_pk_changes_are_untouched(self):
        sql = (
            'ALTER TABLE "LiteLLM_TeamTable" DROP CONSTRAINT "LiteLLM_TeamTable_pkey",\n'
            'ADD CONSTRAINT "LiteLLM_TeamTable_pkey" PRIMARY KEY ("team_id");\n'
        )
        filtered = filter_partitioned_spend_logs_diff(sql)
        assert 'DROP CONSTRAINT "LiteLLM_TeamTable_pkey"' in filtered
        assert 'PRIMARY KEY ("team_id")' in filtered


class TestPartitionedSpendLogsPushGuard:
    def _forbid_subprocess(self, monkeypatch):
        import litellm_proxy_extras.utils as utils_module

        def fail_run(cmd, **kwargs):
            raise AssertionError(f"run_prisma should not be called, got: {cmd}")

        monkeypatch.setattr(utils_module.prisma_toolchain, "run_prisma", fail_run)

    def test_v1_db_push_fails_fast_with_guidance(self, monkeypatch):
        monkeypatch.setattr(
            ProxyExtrasDBManager, "spend_logs_is_partitioned", staticmethod(lambda: True)
        )
        self._forbid_subprocess(monkeypatch)
        with pytest.raises(RuntimeError) as err:
            ProxyExtrasDBManager._run_migrations(use_migrate=False, use_v2_resolver=False)
        assert str(err.value) == PARTITIONED_SPEND_LOGS_PUSH_ERROR

    def test_v2_db_push_fails_fast_with_guidance(self, monkeypatch):
        monkeypatch.setattr(
            ProxyExtrasDBManager, "spend_logs_is_partitioned", staticmethod(lambda: True)
        )
        self._forbid_subprocess(monkeypatch)
        with pytest.raises(RuntimeError) as err:
            ProxyExtrasDBManager._setup_database_v2(use_migrate=False)
        assert str(err.value) == PARTITIONED_SPEND_LOGS_PUSH_ERROR


class _FakeCursor:
    def fetchone(self):
        return (1,)


class _FakePsycopgConn:
    def __init__(self, executed):
        self._executed = executed

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params):
        self._executed.append((query, params))
        return _FakeCursor()


class TestLensRenamePendingCheck:
    _DATABASE_URL: Final = "postgresql://litellm:hunter2@localhost:5432/litellm"

    def test_database_failure_text_reaches_the_raised_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import psycopg

        monkeypatch.setenv("DATABASE_URL", self._DATABASE_URL)

        def refuse(conninfo: str, *, connect_timeout: int, autocommit: bool, client_encoding: str) -> NoReturn:
            raise psycopg.OperationalError("FATAL:  sorry, too many clients already")

        with pytest.raises(RuntimeError) as err:
            ProxyExtrasDBManager.raise_if_lens_rename_pending(connect=refuse)
        assert "FATAL:  sorry, too many clients already" in str(err.value)

    def test_password_libpq_echoes_is_redacted_from_the_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import psycopg

        password: Final = "p%zzword"
        database_url: Final = f"postgresql://litellm:{password}@localhost:5432/litellm"
        monkeypatch.setenv("DATABASE_URL", database_url)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        with pytest.raises(psycopg.Error) as libpq:
            psycopg.connect(database_url, connect_timeout=10, autocommit=True)

        def raise_libpq_error(
            conninfo: str, *, connect_timeout: int, autocommit: bool, client_encoding: str
        ) -> NoReturn:
            raise libpq.value

        with pytest.raises(RuntimeError) as err:
            ProxyExtrasDBManager.raise_if_lens_rename_pending(connect=raise_libpq_error)
        assert password not in str(err.value)
        assert str(err.value).endswith(str(libpq.value).strip().replace(password, "REDACTED"))

    def test_legacy_tables_keep_their_own_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATABASE_URL", self._DATABASE_URL)
        executed: Final[list[tuple[str, tuple[str]]]] = []

        def legacy_tables_present(
            conninfo: str, *, connect_timeout: int, autocommit: bool, client_encoding: str
        ) -> _FakePsycopgConn:
            return _FakePsycopgConn(executed)

        with pytest.raises(RuntimeError) as err:
            ProxyExtrasDBManager.raise_if_lens_rename_pending(connect=legacy_tables_present)
        assert str(err.value).startswith("Legacy Lens tables exist.")
        assert executed[0][1] == ("public",)


class TestCustomerMemberBudgetRenamePendingCheck:
    _DATABASE_URL: Final = "postgresql://litellm:hunter2@localhost:5432/litellm?schema=tenant_a"

    def test_a_leftover_budget_template_id_column_refuses_the_push(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATABASE_URL", self._DATABASE_URL)
        executed: Final[list[tuple[str, tuple[str]]]] = []

        def legacy_column_present(
            conninfo: str, *, connect_timeout: int, autocommit: bool, client_encoding: str
        ) -> _FakePsycopgConn:
            return _FakePsycopgConn(executed)

        with pytest.raises(RuntimeError) as err:
            ProxyExtrasDBManager.raise_if_customer_member_budget_rename_pending(connect=legacy_column_present)
        assert "20261112120000_rename_customer_member_budget_columns" in str(err.value)
        assert executed[0][1] == ("tenant_a",)

    def test_an_unreachable_database_refuses_the_push(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import psycopg

        monkeypatch.setenv("DATABASE_URL", self._DATABASE_URL)

        def refuse(conninfo: str, *, connect_timeout: int, autocommit: bool, client_encoding: str) -> NoReturn:
            raise psycopg.OperationalError("FATAL:  sorry, too many clients already")

        with pytest.raises(RuntimeError) as err:
            ProxyExtrasDBManager.raise_if_customer_member_budget_rename_pending(connect=refuse)
        assert "FATAL:  sorry, too many clients already" in str(err.value)


class TestSpendLogsPartitionDetectionSchemaScope:
    """A same-named LiteLLM_SpendLogs in another schema must not trip the
    detector: the catalog lookup has to be scoped to Prisma's target schema."""

    def _detect(self, monkeypatch, database_url):
        import sys
        import types

        executed = []
        fake_psycopg = types.ModuleType("psycopg")
        fake_psycopg.connect = lambda url, **kwargs: _FakePsycopgConn(executed)
        fake_psycopg.OperationalError = type("OperationalError", (Exception,), {})
        fake_psycopg.DatabaseError = type("DatabaseError", (Exception,), {})
        monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
        monkeypatch.setenv("DATABASE_URL", database_url)
        assert ProxyExtrasDBManager.spend_logs_is_partitioned() is True
        return executed[0]

    def test_lookup_is_scoped_to_the_schema_url_param(self, monkeypatch):
        query, params = self._detect(
            monkeypatch, "postgresql://u:p@localhost:5432/db?schema=tenant_a"
        )
        assert "pg_namespace" in query
        assert "n.nspname = %s" in query
        assert params == ("tenant_a",)

    def test_lookup_falls_back_to_public_without_a_schema_param(self, monkeypatch):
        query, params = self._detect(monkeypatch, "postgresql://u:p@localhost:5432/db")
        assert "n.nspname = %s" in query
        assert params == ("public",)

    def test_only_partitioned_relations_match(self, monkeypatch):
        query, _ = self._detect(monkeypatch, "postgresql://u:p@localhost:5432/db")
        assert "pg_partitioned_table" in query


class TestSpendLogsPartitionDetectionMissingPsycopg:
    """psycopg ships in the `extra_proxy` install, but a stripped-down image
    can still lack it. When it does, detection must fail closed to False
    (never crash the migration path) and say so loudly, because a silent
    False here is what let a genuinely partitioned LiteLLM_SpendLogs hit the
    unfiltered primary-key rewrite in production."""

    def test_missing_psycopg_returns_false(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "psycopg", None)
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/db")
        assert ProxyExtrasDBManager.spend_logs_is_partitioned() is False

    def test_missing_psycopg_logs_a_warning(self, monkeypatch, caplog):
        monkeypatch.setitem(sys.modules, "psycopg", None)
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/db")
        with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
            ProxyExtrasDBManager.spend_logs_is_partitioned()
        assert any(
            "psycopg is not installed" in record.message for record in caplog.records
        )


_LOCK_TIMEOUT_MIGRATION: Final = "20260818000000_add_spend_log_timestamps"


@pytest.mark.parametrize(
    "pooled,direct,expected",
    (
        ("postgresql://pool/db?pgbouncer=true", None, "postgresql://pool/db?pgbouncer=true"),
        (
            "postgresql://pool/db?pgbouncer=true",
            "postgresql://writer/db",
            "postgresql://writer/db?schema=public",
        ),
        (
            "postgresql://pool/db?schema=tenant%20one&pgbouncer=true",
            "postgresql://writer/db?sslmode=require&schema=wrong",
            "postgresql://writer/db?sslmode=require&schema=tenant+one",
        ),
    ),
)
def test_v2_migrations_use_the_direct_connection_with_the_runtime_schema(pooled, direct, expected):
    from litellm_proxy_extras.migration_lock import migration_environment

    environment = {"DATABASE_URL": pooled, "PRISMA_OFFLINE_MODE": "true"}
    configured = {**environment, **({"DIRECT_URL": direct} if direct else {})}
    migrated = migration_environment(configured)

    assert migrated["DATABASE_URL"] == expected
    assert migrated["PRISMA_OFFLINE_MODE"] == "true"
    assert configured["DATABASE_URL"] == pooled


class TestLogMigrationLockHolders:
    _MIGRATION_SQL = (
        "-- AlterTable\n"
        'ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN IF NOT EXISTS "created_at" TIMESTAMP(3);\n'
    )

    def _migration_file(self, tmp_path: Path) -> None:
        migration_dir = tmp_path / "migrations" / _LOCK_TIMEOUT_MIGRATION
        migration_dir.mkdir(parents=True)
        (migration_dir / "migration.sql").write_text(self._MIGRATION_SQL)

    def test_the_current_lock_holders_are_logged(self, monkeypatch, tmp_path, caplog):
        self._migration_file(tmp_path)
        monkeypatch.setenv("LITELLM_MIGRATION_DIR", str(tmp_path))
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:9/x")
        executed: list[tuple[object, object]] = []
        connect_kwargs: list[dict[str, object]] = []

        class _Conn:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def execute(self, query, params):
                executed.append((query, params))
                row = (
                    1234,
                    "LiteLLM_SpendLogs",
                    "AccessExclusiveLock",
                    "idle in transaction",
                    "proxy-1",
                    "0:00:42",
                )
                return type("Cur", (), {"fetchall": staticmethod(lambda: (row,))})()

        def fake_connect(*args, **kwargs):
            connect_kwargs.append(kwargs)
            return _Conn()

        monkeypatch.setattr("psycopg.connect", fake_connect)

        with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
            ProxyExtrasDBManager._log_migration_lock_holders(_LOCK_TIMEOUT_MIGRATION)

        assert len(executed) == 1
        assert connect_kwargs[0]["options"] == "-c statement_timeout=5000"
        assert executed[0][1] == ("public", ["LiteLLM_SpendLogs"])
        assert "pg_locks" in str(executed[0][0])
        assert "a.query" not in str(executed[0][0])
        assert "1234" in caplog.text
        assert "LiteLLM_SpendLogs" in caplog.text
        assert "AccessExclusiveLock" in caplog.text
        assert "0:00:42" in caplog.text

    def test_a_database_that_cannot_be_reached_is_skipped_quietly(self, monkeypatch, tmp_path):
        import psycopg

        self._migration_file(tmp_path)
        monkeypatch.setenv("LITELLM_MIGRATION_DIR", str(tmp_path))
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:9/x")

        def refuse(*args, **kwargs):
            raise psycopg.OperationalError("connection refused")

        monkeypatch.setattr("psycopg.connect", refuse)

        assert ProxyExtrasDBManager._log_migration_lock_holders(_LOCK_TIMEOUT_MIGRATION) is None

    def test_a_migration_without_sql_on_disk_never_connects(self, monkeypatch, tmp_path):
        monkeypatch.setenv("LITELLM_MIGRATION_DIR", str(tmp_path))
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:9/x")
        connections = []
        monkeypatch.setattr("psycopg.connect", lambda *args, **kwargs: connections.append(1))

        ProxyExtrasDBManager._log_migration_lock_holders("99999999999999_not_on_disk")

        assert connections == []


class TestJWTKeyMappingCascade:
    """Regression tests for issue #33702.

    A virtual key referenced by a LiteLLM_JWTKeyMapping row could not be deleted
    because LiteLLM_JWTKeyMapping_token_fkey was created ON DELETE RESTRICT, so
    deleting the key (Admin UI, /key/delete, team delete, ...) raised a foreign
    key violation. The mapping must be removed automatically when its key is
    deleted, which the FK now enforces via ON DELETE CASCADE.
    """

    _FK_NAME = "LiteLLM_JWTKeyMapping_token_fkey"

    def _effective_on_delete(self):
        """Replay every migration in order and return the last ON DELETE action
        declared for the JWT key mapping FK."""
        action = None
        for _migration_name, sql in _get_all_migrations():
            for match in re.finditer(
                rf'ADD\s+CONSTRAINT\s+"{re.escape(self._FK_NAME)}".*?'
                r"ON\s+DELETE\s+(CASCADE|RESTRICT|SET\s+NULL|NO\s+ACTION|SET\s+DEFAULT)",
                sql,
                re.IGNORECASE | re.DOTALL,
            ):
                action = re.sub(r"\s+", " ", match.group(1).upper())
        return action

    def test_fk_effective_on_delete_is_cascade(self):
        """The final FK definition across all migrations must cascade deletes."""
        assert self._effective_on_delete() == "CASCADE", (
            f"{self._FK_NAME} must end up ON DELETE CASCADE so deleting a "
            "virtual key removes its JWT key mapping (issue #33702)"
        )

    def test_schema_declares_cascade_on_relation(self):
        """schema.prisma must declare onDelete: Cascade on the mapping relation
        so the generated client and DB agree."""
        schema_paths = glob.glob(
            os.path.abspath(
                os.path.join(
                    os.path.dirname(__file__), "../../../**/schema.prisma"
                )
            ),
            recursive=True,
        )
        declaring = tuple(
            (path, schema)
            for path, schema in ((p, Path(p).read_text()) for p in schema_paths)
            if "model LiteLLM_JWTKeyMapping" in schema
        )
        assert declaring, "No schema.prisma declaring LiteLLM_JWTKeyMapping found"
        for path, schema in declaring:
            match = re.search(
                r"litellm_verification_token\s+LiteLLM_VerificationToken\s+@relation\(([^)]*)\)",
                schema,
            )
            assert match is not None, (
                f"{path} declares LiteLLM_JWTKeyMapping but its verification token "
                "relation could not be parsed, so this test cannot vouch for it "
                "(issue #33702)"
            )
            assert "onDelete: Cascade" in match.group(1), (
                f"{path} must declare onDelete: Cascade on the JWT key mapping "
                "relation (issue #33702)"
            )



class TestStripPrismaQueryParams:
    """The psycopg URL the job connects with is derived from the Prisma-dialect
    DATABASE_URL, whose TLS params mean something else to libpq."""

    @staticmethod
    def _query(url: str) -> dict[str, str]:
        from urllib.parse import parse_qsl, urlparse

        return dict(parse_qsl(urlparse(url).query))

    @pytest.mark.parametrize(
        "url,expected_user,expected_password,expected_host,expected_port,expected_sslmode",
        (
            (
                "postgresql://u:wr ong'pw9@writer:5433/litellm",
                "u",
                "wr ong'pw9",
                "writer",
                "5433",
                None,
            ),
            (
                "postgresql://u:wr ong'pw9@writer:5433/litellm?schema=x&sslmode=require",
                "u",
                "wr ong'pw9",
                "writer",
                "5433",
                "require",
            ),
            (
                "postgresql://u:p%40ss%20w@writer:5433/litellm",
                "u",
                "p@ss w",
                "writer",
                "5433",
                None,
            ),
            (
                "postgresql://u:p%z@writer:5433/litellm",
                "u",
                "p%z",
                "writer",
                "5433",
                None,
            ),
            (
                "postgresql://u:wr ong'pw9@[::1]:5433/litellm",
                "u",
                "wr ong'pw9",
                "::1",
                "5433",
                None,
            ),
        ),
    )
    def test_userinfo_is_encoded_for_libpq(
        self,
        url: str,
        expected_user: str,
        expected_password: str,
        expected_host: str,
        expected_port: str,
        expected_sslmode: str | None,
    ) -> None:
        from psycopg.conninfo import conninfo_to_dict

        result: Final = ProxyExtrasDBManager._strip_prisma_query_params(url)
        conninfo: Final = conninfo_to_dict(result)

        assert conninfo["user"] == expected_user
        assert conninfo["password"] == expected_password
        assert conninfo["host"] == expected_host
        assert conninfo["port"] == expected_port
        assert conninfo["dbname"] == "litellm"
        assert conninfo.get("sslmode") == expected_sslmode
        assert "schema" not in conninfo

    def test_empty_password_userinfo_keeps_its_separator(self) -> None:
        url: Final = "postgresql://u:@writer/litellm"

        assert ProxyExtrasDBManager._strip_prisma_query_params(url) == url

    def test_prisma_ca_sslcert_becomes_sslrootcert_with_verify_full(self):
        url = "postgresql://u:p@writer:5432/db?schema=public&sslmode=require&sslcert=/tmp/pinned.pem&sslaccept=strict"

        cleaned = ProxyExtrasDBManager._strip_prisma_query_params(url)

        assert self._query(cleaned) == {"sslmode": "verify-full", "sslrootcert": "/tmp/pinned.pem"}
        assert cleaned.startswith("postgresql://u:p@writer:5432/db?")

    @pytest.mark.parametrize("sslmode", ["prefer", "require"])
    @pytest.mark.parametrize("sslaccept", ["strict", "unknown-mode-prisma-treats-as-strict"])
    def test_strict_verifies_chain_and_hostname_whatever_sslmode_prisma_was_given(self, sslmode, sslaccept):
        url = f"postgresql://writer/db?sslmode={sslmode}&sslcert=/certs/ca.pem&sslaccept={sslaccept}"

        cleaned = ProxyExtrasDBManager._strip_prisma_query_params(url)

        assert self._query(cleaned) == {"sslmode": "verify-full", "sslrootcert": "/certs/ca.pem"}

    @pytest.mark.parametrize("sslmode", ["", "&sslmode=require", "&sslmode=prefer"])
    def test_strict_without_a_ca_uses_system_roots_and_checks_the_hostname(
        self, sslmode: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from psycopg import pq

        monkeypatch.setattr(pq, "version", lambda: 160000)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("APPDATA", str(tmp_path))
        monkeypatch.delenv("PGSSLROOTCERT", raising=False)
        url: Final = f"postgresql://writer/db?sslaccept=strict{sslmode}"

        settings: Final = conninfo_to_dict(ProxyExtrasDBManager._strip_prisma_query_params(url))

        assert settings["sslrootcert"] == "system"
        assert settings["sslmode"] == "verify-full"

    def test_older_libpq_uses_the_openssl_ca_file_for_strict_connections(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from psycopg import pq

        bundle: Final = tmp_path / "bundle.pem"
        bundle.touch()
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("APPDATA", str(tmp_path))
        monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
        monkeypatch.delenv("PGSSLROOTCERT", raising=False)
        monkeypatch.setattr(pq, "version", lambda: 150000)

        url: Final = ProxyExtrasDBManager._strip_prisma_query_params("postgresql://writer/db?sslaccept=strict")
        settings: Final = conninfo_to_dict(url)

        assert settings["sslrootcert"] == str(bundle)
        assert settings["sslmode"] == "verify-full"

    def test_strict_preserves_an_installed_libpq_root_certificate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("APPDATA", str(tmp_path))
        monkeypatch.delenv("PGSSLROOTCERT", raising=False)
        user_root: Final = tmp_path / ("postgresql" if os.name == "nt" else ".postgresql") / "root.crt"
        user_root.parent.mkdir()
        user_root.touch()

        url: Final = ProxyExtrasDBManager._strip_prisma_query_params("postgresql://writer/db?sslaccept=strict")
        settings: Final = conninfo_to_dict(url)

        assert settings["sslrootcert"] == str(user_root)
        assert settings["sslmode"] == "verify-full"

    def test_strict_honors_the_libpq_environment_root_and_preserves_client_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PGSSLROOTCERT", "/ca.pem")
        url: Final = "postgresql://writer/db?sslaccept=strict&sslcert=/client.crt&sslkey=/client.key"

        settings: Final = conninfo_to_dict(ProxyExtrasDBManager._strip_prisma_query_params(url))

        assert settings.get("sslrootcert", os.environ["PGSSLROOTCERT"]) == "/ca.pem"
        assert settings["sslmode"] == "verify-full"
        assert settings["sslcert"] == "/client.crt"
        assert settings["sslkey"] == "/client.key"

    def test_strict_with_tls_disabled_stays_off(self):
        url = "postgresql://writer/db?sslmode=disable&sslcert=/certs/ca.pem&sslaccept=strict"

        cleaned = ProxyExtrasDBManager._strip_prisma_query_params(url)

        assert self._query(cleaned) == {"sslmode": "disable"}

    @pytest.mark.parametrize("sslaccept", ["&sslaccept=accept_invalid_certs", ""])
    def test_without_strict_the_ca_is_dropped_so_libpq_checks_nothing_like_prisma(self, sslaccept):
        url = f"postgresql://writer/db?sslmode=require&sslcert=/certs/ca.pem{sslaccept}"

        cleaned = ProxyExtrasDBManager._strip_prisma_query_params(url)

        assert self._query(cleaned) == {"sslmode": "require"}

    def test_a_ca_alone_without_strict_or_sslmode_leaves_libpq_its_defaults(self):
        cleaned = ProxyExtrasDBManager._strip_prisma_query_params("postgresql://writer/db?sslcert=/certs/ca.pem")

        assert cleaned == "postgresql://writer/db"

    def test_a_libpq_client_certificate_pair_is_left_alone(self):
        url = "postgresql://writer/db?sslmode=verify-full&sslrootcert=/ca.pem&sslcert=/client.crt&sslkey=/client.key"

        cleaned = ProxyExtrasDBManager._strip_prisma_query_params(url)

        assert self._query(cleaned) == {
            "sslmode": "verify-full",
            "sslrootcert": "/ca.pem",
            "sslcert": "/client.crt",
            "sslkey": "/client.key",
        }

    def test_a_unix_socket_host_query_param_reaches_libpq(self) -> None:
        url: Final = "postgresql://u:p@localhost/litellm?host=/cloudsql/project:region:instance&connection_limit=10"

        conninfo: Final = conninfo_to_dict(ProxyExtrasDBManager._strip_prisma_query_params(url))

        assert conninfo["host"] == "/cloudsql/project:region:instance"
        assert "connection_limit" not in conninfo

    def test_an_explicit_sslrootcert_wins_over_the_prisma_sslcert(self):
        url = "postgresql://writer/db?sslmode=require&sslrootcert=/ca.pem&sslcert=/pinned.pem&sslaccept=strict"

        cleaned = ProxyExtrasDBManager._strip_prisma_query_params(url)

        assert self._query(cleaned) == {"sslmode": "verify-full", "sslrootcert": "/ca.pem"}

    def test_prisma_only_params_are_dropped_and_plain_urls_pass_through(self):
        url = "postgresql://u:p@pooler:6543/db?schema=tenant&pgbouncer=true&connection_limit=5&connect_timeout=3"

        cleaned = ProxyExtrasDBManager._strip_prisma_query_params(url)

        assert cleaned == "postgresql://u:p@pooler:6543/db?connect_timeout=3"
        assert (
            ProxyExtrasDBManager._strip_prisma_query_params("postgresql://u:p@writer/db")
            == "postgresql://u:p@writer/db"
        )


class TestBuildRequestLogIndexes:
    """The migration job hands the index build the direct database URL and the schema
    the migrations target, waits for it, and reports its result."""

    @pytest.fixture
    def builds(self):
        return []

    @pytest.fixture
    def build(self, builds):
        def record(database_url: str, schema: str) -> bool:
            builds.append((database_url, schema))
            return True

        return record

    def test_the_build_gets_the_direct_url_without_prisma_params_and_the_prisma_schema(self, monkeypatch, builds, build):
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@pooler:6543/db?schema=tenant&pgbouncer=true")
        monkeypatch.setenv("DIRECT_URL", "postgresql://u:p@primary:5432/db?connection_limit=1")

        assert ProxyExtrasDBManager.build_request_log_indexes(build=build) is True

        assert builds == [("postgresql://u:p@primary:5432/db", "tenant")]

    def test_the_build_defaults_to_the_database_url_and_the_public_schema(self, monkeypatch, builds, build):
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@primary:5432/db")
        monkeypatch.delenv("DIRECT_URL", raising=False)

        assert ProxyExtrasDBManager.build_request_log_indexes(build=build) is True

        assert builds == [("postgresql://u:p@primary:5432/db", "public")]

    def test_a_build_that_leaves_indexes_missing_is_reported_so_the_job_reruns(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@primary:5432/db")

        assert ProxyExtrasDBManager.build_request_log_indexes(build=lambda url, schema: False) is False

    def test_without_a_database_url_nothing_is_built(self, monkeypatch, builds, build):
        monkeypatch.delenv("DATABASE_URL", raising=False)

        assert ProxyExtrasDBManager.build_request_log_indexes(build=build) is True

        assert builds == []


class TestStartRequestLogIndexBuild:
    """A serving proxy that ran the migrations starts the index build on a daemon thread
    and goes on to serve while it runs."""

    def test_the_build_runs_on_a_daemon_thread_that_does_not_hold_up_the_caller(self):
        release: Final = threading.Event()
        builds: Final[list[str]] = []  # mutable-ok: the builder thread hands back the thread it ran on

        def build() -> bool:
            assert release.wait(5), "the caller never came back from start_request_log_index_build"
            builds.append(threading.current_thread().name)
            return True

        thread: Final = ProxyExtrasDBManager.start_request_log_index_build(build=build)

        assert builds == [], "the build ran before start_request_log_index_build returned"
        assert thread.daemon is True
        release.set()
        thread.join(5)
        assert builds == ["litellm-request-log-indexes"]


class TestRunMigrationJob:
    """`run_migration_job` is `setup_database` followed by the index build, each step's
    result deciding whether the job reports success."""

    @pytest.fixture
    def calls(self):
        return []

    @pytest.fixture
    def setup(self, calls):
        def record(result: bool):
            def setup_database(use_migrate: bool, use_v2_resolver: bool) -> bool:
                calls.append(("setup", use_migrate, use_v2_resolver))
                return result

            return setup_database

        return record

    @pytest.fixture
    def build(self, calls):
        def record(result: bool):
            def build_request_log_indexes() -> bool:
                calls.append(("build",))
                return result

            return build_request_log_indexes

        return record

    def test_the_job_builds_the_indexes_after_the_migrations_succeed(self, calls, setup, build):
        assert ProxyExtrasDBManager.run_migration_job(True, False, setup=setup(True), build=build(True)) is True

        assert calls == [("setup", True, False), ("build",)]

    def test_the_job_fails_without_building_when_the_migrations_fail(self, calls, setup, build):
        assert ProxyExtrasDBManager.run_migration_job(True, True, setup=setup(False), build=build(True)) is False

        assert calls == [("setup", True, True)]

    def test_the_job_fails_when_an_index_could_not_be_built(self, calls, setup, build):
        assert ProxyExtrasDBManager.run_migration_job(True, True, setup=setup(True), build=build(False)) is False

        assert calls == [("setup", True, True), ("build",)]


class TestMigrationJobOwnedDrift:
    JOB_INDEXES = (
        "-- CreateIndex\n"
        'CREATE INDEX "LiteLLM_SpendLogs_litellm_call_id_idx" ON "LiteLLM_SpendLogs"("litellm_call_id");\n'
        "\n-- CreateIndex\n"
        'CREATE INDEX "LiteLLM_SpendLogs_api_key_startTime_idx" ON "LiteLLM_SpendLogs"("api_key", "startTime");\n'
    )

    def test_a_plain_spend_logs_table_only_loses_the_migration_job_indexes(self):
        filtered = ProxyExtrasDBManager._filter_migration_job_owned_drift(
            _PARTITIONED_DRIFT_SQL + self.JOB_INDEXES, partitioned=False
        )
        assert "LiteLLM_SpendLogs_litellm_call_id_idx" not in filtered
        assert "LiteLLM_SpendLogs_api_key_startTime_idx" not in filtered
        assert 'PRIMARY KEY ("request_id")' in filtered

    def test_a_partitioned_spend_logs_table_also_loses_its_partitioning_artifacts(self):
        filtered = ProxyExtrasDBManager._filter_migration_job_owned_drift(
            _PARTITIONED_DRIFT_SQL + self.JOB_INDEXES, partitioned=True
        )
        assert "LiteLLM_SpendLogs_litellm_call_id_idx" not in filtered
        assert 'PRIMARY KEY ("request_id")' not in filtered
        assert "LiteLLM_SpendLogs_legacy" not in filtered
        assert 'ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN     "updated_by" TEXT;' in filtered


@pytest.mark.parametrize(
    "database_url,direct_url,text,expected",
    (
        (
            "postgresql://u:pa ss@db:5432/litellm",
            None,
            'Error: P1000: Authentication failed against database server at "postgresql://u:pa ss@db:5432/litellm"',
            'Error: P1000: Authentication failed against database server at "postgresql://REDACTED@db:5432/litellm"',
        ),
        (
            "postgresql://u:pa'ss@db:5432/litellm",
            None,
            "postgresql://u:pa'ss@db:5432/litellm",
            "postgresql://REDACTED@db:5432/litellm",
        ),
        (
            'postgresql://u:pa"ss@db:5432/litellm',
            None,
            'postgresql://u:pa"ss@db:5432/litellm',
            "postgresql://REDACTED@db:5432/litellm",
        ),
        (
            "postgresql://u:p@ss@db:5432/litellm",
            None,
            "postgresql://u:p@ss@db:5432/litellm",
            "postgresql://REDACTED@db:5432/litellm",
        ),
        (
            "postgresql://u:p%20ss@db:5432/litellm",
            None,
            "postgresql://u:p ss@db:5432/litellm",
            "postgresql://REDACTED@db:5432/litellm",
        ),
        (
            "postgresql://db/litellm?password=a b&sslmode=require",
            None,
            "postgresql://db/litellm?password=a b&sslmode=require",
            "postgresql://db/litellm?REDACTED&sslmode=require",
        ),
        (
            "postgresql://db/litellm?sslpassword=zq'7x",
            None,
            "postgresql://db/litellm?sslpassword=zq'7x",
            "postgresql://db/litellm?REDACTED",
        ),
        (
            None,
            "postgresql://db/litellm?%73slpassword=pa+ss%27word",
            "Failed to decode private key with passphrase 'pa ss'word' (pa%20ss%27word)",
            "Failed to decode private key with passphrase 'REDACTED' (REDACTED)",
        ),
        (
            None,
            "postgresql://u:pa ss@db:5432/litellm",
            "postgresql://u:pa ss@db:5432/litellm",
            "postgresql://REDACTED@db:5432/litellm",
        ),
        (
            None,
            None,
            "postgresql://u:pw@db/x",
            "postgresql://REDACTED@db/x",
        ),
        (
            "postgresql://u:p@db:5432/litellm",
            None,
            "Error: P1001: Can't reach database server at db:5432",
            "Error: P1001: Can't reach database server at db:5432",
        ),
        (
            "postgresql://u:p@db:5432/litellm",
            None,
            "Error:P1001: Can't reach database server at db:5432",
            "Error:P1001: Can't reach database server at db:5432",
        ),
        (
            None,
            None,
            "plain text with no URL",
            "plain text with no URL",
        ),
    ),
)
def test_redact_credentials_masks_passwords_in_embedded_urls(
    database_url: str | None,
    direct_url: str | None,
    text: str,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if database_url is None:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("DATABASE_URL", database_url)
    if direct_url is None:
        monkeypatch.delenv("DIRECT_URL", raising=False)
    else:
        monkeypatch.setenv("DIRECT_URL", direct_url)
    assert _redact_credentials(text) == expected


@pytest.mark.parametrize("password", ("zq'7x", 'zq"7x', "zq'\"7x", "zq 7x", "zq@7x"))
def test_redact_command_error_masks_url_arguments(password: str, monkeypatch: pytest.MonkeyPatch) -> None:
    database_url: Final = f"postgresql://u:{password}@db:5432/litellm"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    error: Final = subprocess.CalledProcessError(1, ["prisma", "migrate", "diff", "--to-url", database_url])

    message: Final = _redact_command_error(error)

    assert "zq" not in message
    assert "7x" not in message
    assert "postgresql://REDACTED@db:5432/litellm" in message
    assert "returned non-zero exit status 1" in message


@pytest.mark.parametrize(
    "command",
    (
        None,
        Path("/usr/bin/prisma"),
        7,
        ("prisma", "migrate", "deploy"),
        ["prisma", "migrate", "deploy"],
        "prisma migrate deploy",
    ),
)
def test_redact_command_error_preserves_unredacted_command_format(
    command: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    error: Final = subprocess.CalledProcessError(1, command)

    assert _redact_command_error(error) == str(error)


def test_redact_command_error_masks_password_in_tuple_url_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    password: Final = "zq 7x"
    database_url: Final = f"postgresql://u:{password}@db:5432/litellm"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    error: Final = subprocess.CalledProcessError(1, ("prisma", "migrate", "deploy", "--to-url", database_url))

    message: Final = _redact_command_error(error)

    assert message.startswith("Command '('")
    assert password not in message
    assert "postgresql://REDACTED@db:5432/litellm" in message


def test_repair_survives_an_unreachable_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:9/x?schema=whatever")

    assert ProxyExtrasDBManager.repair_invalid_indexes() is False
