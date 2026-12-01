import glob
import os
import re
import sys
import threading
from pathlib import Path
from typing import Final

import pytest

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../litellm-proxy-extras")
    ),
)

from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.utils import ProxyExtrasDBManager

# Path to the migrations directory
_MIGRATIONS_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../../../litellm/proxy-extras/litellm_proxy_extras/migrations",
    )
)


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



def test_without_a_database_url_the_request_log_index_build_has_nothing_to_do(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert ProxyExtrasDBManager.build_request_log_indexes() is True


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


def test_repair_survives_an_unreachable_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:9/x?schema=whatever")

    assert ProxyExtrasDBManager.repair_invalid_indexes() is False
