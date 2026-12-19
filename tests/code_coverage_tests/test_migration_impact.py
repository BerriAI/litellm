"""Tests for litellm/scripts/ci_cd/migration_impact.py.

The fixtures are the real statements from the migrations that caused the rolling-upgrade
failures this report exists to announce: the `key_type` column added to
`LiteLLM_VerificationToken` (issue #36418) and the `api_key_id` -> `target_id` rename hidden
inside a `DO $$` block.
"""

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

ROOT: Final = Path(__file__).resolve().parents[2]
CI_CD: Final = ROOT / "litellm" / "scripts" / "ci_cd"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, CI_CD / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


impact: Final = _load("migration_impact")

AUTH_QUERY_SOURCE: Final = '''
                    sql_query = """
                        SELECT
                            v.*,
                            t.spend AS team_spend,
                            -- Added comma to separate b.* columns
                            b.max_budget AS litellm_budget_table_max_budget
                        FROM "LiteLLM_VerificationToken" AS v
                        LEFT JOIN "LiteLLM_TeamTable" AS t ON v.team_id = t.team_id
                        LEFT JOIN "LiteLLM_BudgetTable" AS b ON v.budget_id = b.budget_id
                        WHERE v.token = $1
                    """
'''

VIEW_SOURCE: Final = '''
    await db.execute_raw("""
        CREATE OR REPLACE VIEW "LiteLLM_VerificationTokenView" AS
        SELECT v.*, t.spend AS team_spend
        FROM "LiteLLM_VerificationToken" v
        LEFT JOIN "LiteLLM_TeamTable" t ON v.team_id = t.team_id;
    """)
'''

RENAME_IN_DO_BLOCK: Final = """
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'LiteLLM_ShadowEvalJob' AND column_name = 'api_key_id'
    ) THEN
        ALTER TABLE "LiteLLM_ShadowEvalJob" RENAME COLUMN "api_key_id" TO "target_id";
    END IF;
END $$;

ALTER TABLE "LiteLLM_ShadowEvalJob" ADD COLUMN IF NOT EXISTS "target_type" TEXT NOT NULL DEFAULT 'key';
"""


def _auth_read() -> object:
    reads = impact.star_reads_in_source(AUTH_QUERY_SOURCE, "litellm/proxy/utils.py")
    assert len(reads) == 1
    return reads[0]


BASE_SCHEMA: Final = """
enum KeyType {
  llm_api
  management
}

model LiteLLM_VerificationToken {
    token      String   @id
    key_name   String?
    spend      Float    @default(0.0)
    models     String[]
    team_id    String?
    key_type   KeyType?
    litellm_budget_table LiteLLM_BudgetTable? @relation(fields: [budget_id], references: [budget_id])
    budget_id  String?
    @@index([team_id])
}

model LiteLLM_BudgetTable {
    budget_id  String @id
    max_budget Float?
    keys       LiteLLM_VerificationToken[]
}

model LiteLLM_ModelTable {
    id            Int      @id @default(autoincrement())
    model_aliases Json?    @map("aliases")
    created_at    DateTime @default(now()) @map("created_at")
}

model ClaudeCodePlugin {
    id String @id
    @@map("LiteLLM_ClaudeCodePluginTable")
}
"""


def _context(
    fresh: frozenset[str] = frozenset(),
    reads: tuple[object, ...] = (),
    schema: object = None,
    dropped: frozenset[str] = frozenset(),
    defaulted: frozenset[tuple[str, str]] = frozenset(),
    base_unique: dict[str, tuple[str, tuple[str, ...]]] | None = None,
) -> object:
    return impact.UpgradeContext(fresh, reads, schema, dropped, defaulted, base_unique or {})


def _classify(
    statement: str,
    fresh: frozenset[str] = frozenset(),
    reads: tuple[object, ...] = (),
    schema: object = None,
    dropped: frozenset[str] = frozenset(),
    defaulted: frozenset[tuple[str, str]] = frozenset(),
    base_unique: dict[str, tuple[str, tuple[str, ...]]] | None = None,
) -> object:
    context = _context(fresh, reads, schema, dropped, defaulted, base_unique)
    return impact.classify("20260713230852_add_key_type", statement, context)


def _base_schema() -> object:
    return impact.parse_prisma_schema(BASE_SCHEMA)


def test_split_statements_descends_into_dollar_quoted_blocks() -> None:
    statements = impact.split_statements(RENAME_IN_DO_BLOCK)
    renames = [statement for statement in statements if "RENAME COLUMN" in statement]
    assert len(renames) == 1, statements
    assert '"api_key_id" TO "target_id"' in renames[0]


def test_split_statements_drops_comments() -> None:
    statements = impact.split_statements('-- add a column\nALTER TABLE "T" ADD COLUMN "c" TEXT; /* trailing */')
    assert statements == ('ALTER TABLE "T" ADD COLUMN "c" TEXT',)


@pytest.mark.parametrize("literal", ("'--'", "'/* value */'", "'one;two'", "'it''s -- text'", r"E'can\'t -- text'"))
def test_quoted_delimiters_do_not_hide_a_required_column(literal: str) -> None:
    sql = f'ALTER TABLE "T" ADD COLUMN "note" TEXT DEFAULT {literal}, ADD COLUMN "required" TEXT NOT NULL;'
    statements = impact.split_statements(sql)
    assert len(statements) == 1
    assert literal in statements[0]
    assert _classify(statements[0]).severity == impact.BREAKING


def test_split_statements_handles_nested_comments_and_a_tagged_do_block() -> None:
    sql = """
    /* outer /* nested -- comment */ DROP TABLE \"Hidden\"; */
    DO $tag1$ BEGIN
        PERFORM '-- inside a literal';
        ALTER TABLE \"T\" ADD COLUMN \"required\" TEXT NOT NULL;
    END $tag1$;
    """
    statements = impact.split_statements(sql)
    assert all('DROP TABLE "Hidden"' not in statement for statement in statements)
    assert any(
        'ADD COLUMN "required"' in statement and _classify(statement).severity == impact.BREAKING
        for statement in statements
    )


def test_star_read_discovery_records_table_alias_and_joins() -> None:
    read = _auth_read()
    assert read.table == "LiteLLM_VerificationToken"
    assert read.alias == "v"
    assert set(read.joined) == {"LiteLLM_TeamTable", "LiteLLM_BudgetTable"}
    assert read.location.startswith("litellm/proxy/utils.py:")


def test_star_read_discovery_ignores_aliases_that_only_appear_in_a_comment() -> None:
    # `-- Added comma to separate b.* columns` must not register LiteLLM_BudgetTable as whole-row read.
    tables = {read.table for read in impact.star_reads_in_source(AUTH_QUERY_SOURCE, "litellm/proxy/utils.py")}
    assert tables == {"LiteLLM_VerificationToken"}


def test_star_read_discovery_keeps_comment_markers_inside_sql_literals() -> None:
    source = '''query = """
        SELECT '--' AS delimiter, v.*
        FROM "LiteLLM_VerificationToken" v
    """'''
    reads = impact.star_reads_in_source(source, "query.py")
    assert [read.table for read in reads] == ["LiteLLM_VerificationToken"]


def test_star_read_discovery_ignores_view_definitions() -> None:
    # A view expands `*` when it is created, so it holds no per-connection prepared plan.
    assert impact.star_reads_in_source(VIEW_SOURCE, "litellm/proxy/db/create_views.py") == ()


def test_json_aggregates_do_not_hide_separate_whole_row_reads() -> None:
    source = '''query = """
        SELECT json_agg(t.*), JSONB_AGG (t.*)
        FROM "LiteLLM_TeamTable" t
    """'''
    assert impact.star_reads_in_source(source, "query.py") == ()
    source_with_row = source.replace("SELECT json_agg", "SELECT t.*, json_agg")
    reads = impact.star_reads_in_source(source_with_row, "query.py")
    assert tuple(read.table for read in reads) == ("LiteLLM_TeamTable",)


def test_add_column_on_a_whole_row_read_table_is_a_prepared_plan_change() -> None:
    finding = _classify('ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "key_type" TEXT', reads=(_auth_read(),))
    assert finding.severity == impact.PREPARED_PLAN
    assert finding.table == "LiteLLM_VerificationToken"
    assert "cached plan must not change result type" in finding.effect
    assert "litellm/proxy/utils.py" in finding.effect


def test_add_column_elsewhere_is_not_reported() -> None:
    finding = _classify('ALTER TABLE "LiteLLM_AuditLog" ADD COLUMN "note" TEXT', reads=(_auth_read(),))
    assert finding.severity == impact.INFO


def test_drop_column_outranks_the_prepared_plan_rule() -> None:
    finding = _classify('ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_type"', reads=(_auth_read(),))
    assert finding.severity == impact.BREAKING


def test_rename_is_breaking() -> None:
    finding = _classify('ALTER TABLE "LiteLLM_ShadowEvalJob" RENAME COLUMN "api_key_id" TO "target_id"')
    assert finding.severity == impact.BREAKING


def test_not_null_column_is_breaking_only_without_a_default() -> None:
    without_default = _classify('ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN "created_at" TIMESTAMP(3) NOT NULL')
    with_default = _classify(
        'ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP'
    )
    assert without_default.severity == impact.BREAKING
    assert with_default.severity == impact.INFO


def test_index_builds_are_rated_by_whether_they_lock() -> None:
    blocking = _classify('CREATE INDEX "idx" ON "LiteLLM_SpendLogs"("api_key")')
    concurrent = _classify('CREATE INDEX CONCURRENTLY "idx" ON "LiteLLM_SpendLogs"("api_key")')
    assert blocking.severity == impact.LOCK
    assert concurrent.severity == impact.INFO


def test_constraint_on_a_column_the_old_client_writes_can_reject_its_writes() -> None:
    # NOT VALID only skips the scan of existing rows; new writes from the old pods are still checked.
    schema = _base_schema()
    checked = _classify(
        'ALTER TABLE "LiteLLM_VerificationToken" ADD CONSTRAINT "fk" FOREIGN KEY ("budget_id") '
        'REFERENCES "LiteLLM_BudgetTable"("budget_id") NOT VALID',
        schema=schema,
    )
    assert checked.severity == impact.WRITE_REJECT
    assert "`budget_id`" in checked.effect


def test_constraint_on_a_column_the_old_client_does_not_know_is_rated_by_its_scan() -> None:
    schema = _base_schema()
    validating = _classify(
        'ALTER TABLE "LiteLLM_VerificationToken" ADD CONSTRAINT "fk" FOREIGN KEY ("project_id") '
        'REFERENCES "LiteLLM_ProjectTable"("project_id")',
        schema=schema,
    )
    deferred = _classify(
        'ALTER TABLE "LiteLLM_VerificationToken" ADD CONSTRAINT "fk" FOREIGN KEY ("project_id") '
        'REFERENCES "LiteLLM_ProjectTable"("project_id") NOT VALID',
        schema=schema,
    )
    assert validating.severity == impact.LOCK
    assert deferred.severity == impact.INFO


def test_changes_to_a_table_created_by_the_same_upgrade_are_not_reported() -> None:
    finding = _classify(
        'CREATE INDEX "idx" ON "LiteLLM_NewTable"("id")',
        fresh=frozenset({"LiteLLM_NewTable"}),
    )
    assert finding.severity == impact.INFO
    assert "created by this same upgrade" in finding.effect


def _report(findings: tuple[object, ...], migrations: tuple[str, ...] = ("20260713230852_add_key_type",)) -> object:
    return impact.Report(
        base="v1.93.0", head="v1.99.0", migrations=migrations, findings=findings, star_reads=(_auth_read(),)
    )


def test_markdown_for_an_upgrade_with_no_migrations() -> None:
    rendered = impact.render_markdown(_report(findings=(), migrations=()))
    assert "No database schema changes since `v1.93.0`." in rendered
    assert "|" not in rendered


def test_markdown_leads_with_the_worst_finding_and_its_procedure() -> None:
    finding = _classify('ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "key_type" TEXT', reads=(_auth_read(),))
    rendered = impact.render_markdown(_report(findings=(finding,)))
    assert "20260713230852_add_key_type" in rendered
    assert "| **PREPARED-PLAN** |" in rendered
    assert impact.PROCEDURE[impact.PREPARED_PLAN] in rendered
    assert "`SELECT v.*` on `LiteLLM_VerificationToken`" in rendered


def test_markdown_caps_the_table_and_says_where_the_rest_is() -> None:
    finding = _classify('ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "key_type" TEXT', reads=(_auth_read(),))
    rendered = impact.render_markdown(_report(findings=tuple([finding] * (impact.MAX_ROWS + 3))))
    assert rendered.count("| **PREPARED-PLAN** |") == impact.MAX_ROWS
    assert "...and 3 more" in rendered


def test_worst_severity_ranks_breaking_above_the_rest() -> None:
    lock = _classify('CREATE INDEX "idx" ON "LiteLLM_SpendLogs"("api_key")')
    breaking = _classify('ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_type"', reads=(_auth_read(),))
    assert _report(findings=(lock, breaking)).worst == impact.BREAKING
    assert _report(findings=(lock,)).worst == impact.LOCK


def _git(repo: Path, *args: str) -> None:
    subprocess.run(("git", "-C", str(repo), *args), check=True, capture_output=True)


def _commit(repo: Path, message: str) -> None:
    (repo / "file.txt").write_text(message, encoding="utf-8")
    _git(repo, "add", "file.txt")
    _git(repo, "commit", "-m", message)


def test_default_base_is_the_newest_stable_release_not_the_newest_tag(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    _commit(repo, "first")
    _git(repo, "tag", "v1.98.0")
    _commit(repo, "second")
    _git(repo, "tag", "v1.99.0")
    _commit(repo, "third")
    _git(repo, "tag", "v1.100.0-rc.1")
    _commit(repo, "fourth")

    # The release being cut sits on top of an rc tag; the operator is upgrading from v1.99.0.
    assert impact.default_base(repo, "HEAD") == "v1.99.0"


def test_default_base_skips_the_tag_that_points_at_the_release_itself(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    _commit(repo, "first")
    _git(repo, "tag", "v1.99.0")
    _commit(repo, "second")
    _git(repo, "tag", "v1.100.0")

    assert impact.default_base(repo, "v1.100.0") == "v1.99.0"


def test_foreign_key_on_update_is_not_a_backfill() -> None:
    # `ON UPDATE CASCADE` is part of the constraint; only `UPDATE ... SET` rewrites rows.
    finding = _classify(
        'ALTER TABLE "LiteLLM_JWTKeyMapping" ADD CONSTRAINT "fk" FOREIGN KEY ("token") '
        'REFERENCES "LiteLLM_VerificationToken"("token") ON DELETE CASCADE ON UPDATE CASCADE NOT VALID'
    )
    assert finding.severity == impact.WRITE_REJECT
    assert "backfill" not in finding.effect
    backfill = _classify('UPDATE "LiteLLM_SpendLogs" SET "created_at" = "startTime" WHERE "created_at" IS NULL')
    assert backfill.severity == impact.LOCK


def test_index_rename_is_not_breaking() -> None:
    finding = _classify('ALTER INDEX "old_idx" RENAME TO "new_idx"')
    assert finding.severity == impact.INFO


SPEND_SCHEMA: Final = "model LiteLLM_DailyTagSpend {\n  id String @id\n  prompt_tokens Int\n}\n"


def test_widening_a_type_is_a_prepared_plan_change() -> None:
    finding = _classify(
        'ALTER TABLE "LiteLLM_DailyTagSpend" ALTER COLUMN "prompt_tokens" SET DATA TYPE BIGINT',
        schema=impact.parse_prisma_schema(SPEND_SCHEMA),
    )
    assert finding.severity == impact.PREPARED_PLAN
    assert "cached plan must not change result type" in finding.effect


def test_a_type_the_old_client_cannot_read_is_breaking() -> None:
    finding = _classify(
        'ALTER TABLE "LiteLLM_DailyTagSpend" ALTER COLUMN "prompt_tokens" SET DATA TYPE TEXT',
        schema=impact.parse_prisma_schema(SPEND_SCHEMA),
    )
    assert finding.severity == impact.BREAKING
    assert "`prompt_tokens` to TEXT" in finding.effect


def test_type_change_without_a_schema_to_check_against_is_breaking() -> None:
    finding = _classify('ALTER TABLE "LiteLLM_DailyTagSpend" ALTER COLUMN "prompt_tokens" SET DATA TYPE BIGINT')
    assert finding.severity == impact.BREAKING


def test_not_null_is_judged_per_add_column_clause() -> None:
    one_default_is_not_enough = _classify(
        'ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN "a" TEXT NOT NULL DEFAULT \'x\', ADD COLUMN "b" TEXT NOT NULL'
    )
    assert one_default_is_not_enough.severity == impact.BREAKING


@pytest.mark.parametrize("benign", ['DROP COLUMN "unknown"', 'ALTER COLUMN "token" SET NOT NULL'])
@pytest.mark.parametrize(
    "change,severity,effect",
    [
        ('ADD COLUMN "required_new" TEXT NOT NULL', impact.BREAKING, "no default"),
        ('ALTER COLUMN "token" TYPE INTEGER', impact.BREAKING, "to INTEGER"),
        ('ADD COLUMN "optional_new" TEXT', impact.PREPARED_PLAN, "cached plan"),
    ],
)
def test_compound_alter_keeps_the_worst_effect(benign: str, change: str, severity: str, effect: str) -> None:
    statement: Final = f'ALTER TABLE "LiteLLM_VerificationToken" {benign}, {change}'
    finding: Final = _classify(statement, schema=_base_schema(), reads=(_auth_read(),))
    assert finding.severity == severity
    assert effect in finding.effect
    assert finding.statement == statement


@pytest.mark.parametrize(
    "columns,severity,reported_column",
    [
        ('DROP COLUMN IF EXISTS "unknown", DROP COLUMN "key_name"', impact.BREAKING, "key_name"),
        ('DROP COLUMN "key_name", DROP COLUMN IF EXISTS "unknown"', impact.BREAKING, "key_name"),
        ('DROP COLUMN IF EXISTS "unknown", DROP COLUMN IF EXISTS "another_unknown"', impact.INFO, "unknown"),
    ],
)
def test_compound_drop_checks_all_columns(columns: str, severity: str, reported_column: str) -> None:
    statement: Final = f'ALTER TABLE "LiteLLM_VerificationToken" {columns}'
    finding: Final = _classify(statement, schema=_base_schema())
    assert finding.severity == severity
    assert f"`{reported_column}`" in finding.effect
    assert finding.statement == statement


def test_drop_not_null_beside_an_add_column_is_not_breaking() -> None:
    # 20250707230009_add_mcp_namespaced_tool_name: the `NOT NULL` here belongs to `DROP NOT NULL`.
    finding = _classify(
        'ALTER TABLE "LiteLLM_DailyTagSpend" ADD COLUMN IF NOT EXISTS "mcp_namespaced_tool_name" TEXT, '
        'ALTER COLUMN "model" DROP NOT NULL'
    )
    assert finding.severity == impact.INFO


def test_insert_is_informational() -> None:
    finding = _classify('INSERT INTO "LiteLLM_Config" ("param_name") VALUES (\'x\')')
    assert finding.severity == impact.INFO


def test_markdown_escapes_pipes_inside_a_statement() -> None:
    finding = _classify("UPDATE \"LiteLLM_SpendLogs\" SET \"note\" = 'a' || 'b'")
    rendered = impact.render_markdown(_report(findings=(finding,)))
    assert "'a' \\|\\| 'b'" in rendered
    assert "'a' || 'b'" not in rendered


BASE_SOURCE: Final = '''
SQL = """
    SELECT v.*, t.spend AS team_spend
    FROM "LiteLLM_VerificationToken" AS v
    LEFT JOIN "LiteLLM_TeamTable" AS t ON v.team_id = t.team_id
    WHERE v.token = $1
"""
'''

HEAD_SOURCE: Final = '''
SQL = """
    SELECT v.token, v.key_type, t.spend AS team_spend
    FROM "LiteLLM_VerificationToken" AS v
    LEFT JOIN "LiteLLM_TeamTable" AS t ON v.team_id = t.team_id
    WHERE v.token = $1
"""
'''


def _write_migration(repo: Path, name: str, sql: str) -> None:
    directory = repo / impact.MIGRATIONS_DIR / name
    directory.mkdir(parents=True)
    (directory / "migration.sql").write_text(sql, encoding="utf-8")


def _two_version_repo(tmp_path: Path) -> Path:
    """A repo whose base tag reads the token table whole-row and whose head no longer does."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    (repo / "litellm" / "proxy").mkdir(parents=True)
    (repo / "litellm" / "proxy" / "utils.py").write_text(BASE_SOURCE, encoding="utf-8")
    (repo / "schema.prisma").write_text(BASE_SCHEMA, encoding="utf-8")
    _write_migration(
        repo,
        "20250101000000_baseline",
        'CREATE TABLE "LiteLLM_VerificationToken" ("token" TEXT PRIMARY KEY);\n'
        'CREATE TABLE "LiteLLM_TeamTable" ("team_id" TEXT PRIMARY KEY);\n'
        'CREATE UNIQUE INDEX "LiteLLM_VerificationToken_key_name_key" ON "LiteLLM_VerificationToken"("key_name");\n',
    )
    (repo / impact.MIGRATIONS_DIR / "migration_lock.toml").write_text('provider = "postgresql"\n', encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "tag", "v1.0.0")

    (repo / "litellm" / "proxy" / "utils.py").write_text(HEAD_SOURCE, encoding="utf-8")
    _write_migration(
        repo,
        "20250201000000_add_key_type",
        # Re-declaring an existing table must not make it "fresh"; the ADD COLUMN after it is real.
        'CREATE TABLE IF NOT EXISTS "LiteLLM_VerificationToken" ("token" TEXT PRIMARY KEY);\n'
        'ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "key_type" TEXT;\n'
        'CREATE TABLE "LiteLLM_NewTable" ("id" TEXT PRIMARY KEY);\n'
        'CREATE INDEX "new_idx" ON "LiteLLM_NewTable"("id");\n'
        # A column the base schema never declared: the old client cannot miss it.
        'ALTER TABLE "LiteLLM_TeamTable" DROP COLUMN IF EXISTS "legacy_flag";\n'
        # A column it does declare: the old client selects it on every read.
        'ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_name";\n',
    )
    _write_migration(
        repo,
        "20250202000000_scope_key_name_by_issuer",
        # The jwt_issuer pattern: drop the old key, add a defaulted column, recreate the key wider.
        'DROP INDEX IF EXISTS "LiteLLM_VerificationToken_key_name_key";\n'
        'ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN IF NOT EXISTS "issuer" TEXT NOT NULL DEFAULT \'\';\n'
        'CREATE UNIQUE INDEX "LiteLLM_VerificationToken_issuer_key_name_key" ON "LiteLLM_VerificationToken"'
        '("issuer", "key_name");\n',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "head")
    _git(repo, "tag", "v1.1.0")
    return repo


def test_report_rates_migrations_against_the_queries_the_old_pods_run(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    report = impact.build_report(repo, "v1.0.0", "v1.1.0")

    assert report.migrations == ("20250201000000_add_key_type", "20250202000000_scope_key_name_by_issuer")
    # The whole-row read exists only at v1.0.0; that is the version whose plans go stale.
    assert [read.table for read in report.star_reads] == ["LiteLLM_VerificationToken"]
    assert report.star_reads[0].location.startswith("litellm/proxy/utils.py:")

    by_statement = {finding.statement: finding for finding in report.findings}
    add_column = by_statement['ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "key_type" TEXT']
    assert add_column.severity == impact.PREPARED_PLAN
    new_index = by_statement['CREATE INDEX "new_idx" ON "LiteLLM_NewTable"("id")']
    assert new_index.severity == impact.INFO
    unknown_drop = by_statement['ALTER TABLE "LiteLLM_TeamTable" DROP COLUMN IF EXISTS "legacy_flag"']
    assert unknown_drop.severity == impact.INFO
    known_drop = by_statement['ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_name"']
    assert known_drop.severity == impact.BREAKING
    widened_key = by_statement[
        'CREATE UNIQUE INDEX "LiteLLM_VerificationToken_issuer_key_name_key" ON "LiteLLM_VerificationToken"'
        '("issuer", "key_name")'
    ]
    assert widened_key.severity == impact.LOCK  # widens the key it drops, so nothing new is rejected
    assert report.schema_tables == 4
    assert report.worst == impact.BREAKING


@pytest.mark.parametrize("previous_index", ("active_key_name", "LiteLLM_VerificationToken_key_name_key"))
def test_report_does_not_treat_a_partial_base_index_as_a_full_unique_key(tmp_path: Path, previous_index: str) -> None:
    repo = _two_version_repo(tmp_path)
    _write_migration(
        repo,
        "20250301000000_partial_key",
        f'CREATE UNIQUE INDEX "{previous_index}" ON "LiteLLM_VerificationToken"("key_name") '
        "WHERE \"key_type\" = 'active';",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "partial base")
    _git(repo, "tag", "partial-base")
    _write_migration(
        repo,
        "20250302000000_full_key",
        f'DROP INDEX "{previous_index}";\n'
        'CREATE UNIQUE INDEX "all_key_names" ON "LiteLLM_VerificationToken"("key_name");',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "full index")
    report = impact.build_report(repo, "partial-base", "HEAD")
    finding = next(f for f in report.findings if 'CREATE UNIQUE INDEX "all_key_names"' in f.statement)
    assert finding.severity == impact.WRITE_REJECT


@pytest.mark.parametrize(
    "retirement",
    (
        'DROP INDEX IF EXISTS "other", "old_key";',
        "DROP INDEX IF EXISTS OLD_KEY;",
        'ALTER INDEX "old_key" RENAME TO "renamed_key";',
    ),
)
def test_report_does_not_reuse_an_index_retired_before_the_base(tmp_path: Path, retirement: str) -> None:
    repo = _two_version_repo(tmp_path)
    _write_migration(
        repo,
        "20250301000000_old_key",
        'CREATE UNIQUE INDEX "old_key" ON "LiteLLM_VerificationToken"("key_name");',
    )
    _write_migration(repo, "20250302000000_retire_key", retirement)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "retire before base")
    _git(repo, "tag", "retired-base")
    _write_migration(
        repo,
        "20250303000000_new_key",
        'DROP INDEX IF EXISTS "old_key";\nCREATE UNIQUE INDEX "new_key" ON "LiteLLM_VerificationToken"("key_name");',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "new key")
    report = impact.build_report(repo, "retired-base", "HEAD")
    finding = next(f for f in report.findings if 'CREATE UNIQUE INDEX "new_key"' in f.statement)
    assert finding.severity == impact.WRITE_REJECT


def test_report_does_not_assume_an_if_not_exists_index_was_created(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    _write_migration(
        repo,
        "20250301000000_existing_non_unique",
        'CREATE INDEX "old_key" ON "LiteLLM_VerificationToken"("key_name");',
    )
    _write_migration(
        repo,
        "20250302000000_attempt_unique",
        'CREATE UNIQUE INDEX IF NOT EXISTS "old_key" ON "LiteLLM_VerificationToken"("key_name");',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base with existing index")
    _git(repo, "tag", "if-not-exists-base")
    _write_migration(
        repo,
        "20250303000000_new_key",
        'DROP INDEX "old_key";\nCREATE UNIQUE INDEX "new_key" ON "LiteLLM_VerificationToken"("key_name");',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "new unique key")
    report = impact.build_report(repo, "if-not-exists-base", "HEAD")
    finding = next(f for f in report.findings if 'CREATE UNIQUE INDEX "new_key"' in f.statement)
    assert finding.severity == impact.WRITE_REJECT


def test_report_finds_new_migrations_after_the_repository_directory_move(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    _git(repo, "mv", "litellm-proxy-extras", "litellm/proxy-extras")
    migration = repo / "litellm/proxy-extras/litellm_proxy_extras/migrations/20250301000000_required/migration.sql"
    migration.parent.mkdir(parents=True)
    migration.write_text(
        'ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "required" TEXT NOT NULL;', encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "move migrations and add required column")
    report = impact.build_report(repo, "v1.1.0", "HEAD")
    assert report.migrations == ("20250301000000_required",)
    assert len(report.findings) == 1
    assert report.findings[0].severity == impact.BREAKING


def test_cli_finds_the_repository_from_its_new_script_location(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    script = repo / "litellm/scripts/ci_cd/migration_impact.py"
    script.parent.mkdir(parents=True)
    script.write_bytes((CI_CD / "migration_impact.py").read_bytes())
    output = subprocess.run(
        (sys.executable, "-I", str(script), "--base", "v1.0.0", "--head", "v1.1.0", "--format", "json"),
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(output.stdout)
    assert report["migrations"] == ["20250201000000_add_key_type", "20250202000000_scope_key_name_by_issuer"]


def test_report_for_the_same_ref_twice_has_nothing_to_say(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    report = impact.build_report(repo, "v1.1.0", "v1.1.0")
    assert report.migrations == ()
    assert report.findings == ()
    assert "No database schema changes since `v1.1.0`." in impact.render_markdown(report)


def test_schema_parser_reads_columns_maps_and_enums_and_skips_relations() -> None:
    schema = _base_schema()
    token = schema["LiteLLM_VerificationToken"]
    assert token["token"] == impact.Column(required=True, prisma_type="String")
    assert token["key_name"] == impact.Column(required=False, prisma_type="String")
    assert token["models"].required  # a list column is NOT NULL
    assert token["key_type"].prisma_type == "KeyType"  # enum-typed column
    assert "litellm_budget_table" not in token  # relation field, not a column
    assert "aliases" in schema["LiteLLM_ModelTable"]  # @map renames the column
    assert "model_aliases" not in schema["LiteLLM_ModelTable"]
    assert "LiteLLM_ClaudeCodePluginTable" in schema  # @@map renames the table
    assert "ClaudeCodePlugin" not in schema


def test_dropping_a_column_the_old_client_never_selects_is_not_breaking() -> None:
    schema = _base_schema()
    known = _classify('ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_name"', schema=schema)
    unknown = _classify('ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "settings_updated_at"', schema=schema)
    assert known.severity == impact.BREAKING
    assert "`key_name`" in known.effect
    assert unknown.severity == impact.INFO


def test_renaming_a_column_is_rated_by_whether_the_old_client_uses_it() -> None:
    schema = _base_schema()
    known = _classify('ALTER TABLE "LiteLLM_VerificationToken" RENAME COLUMN "team_id" TO "owner_team"', schema=schema)
    unknown = _classify('ALTER TABLE "LiteLLM_VerificationToken" RENAME COLUMN "tmp" TO "final"', schema=schema)
    assert known.severity == impact.BREAKING
    assert unknown.severity == impact.INFO


def test_set_not_null_is_breaking_only_where_the_old_client_may_write_null() -> None:
    schema = _base_schema()
    optional_at_base = _classify(
        'ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "key_name" SET NOT NULL', schema=schema
    )
    required_at_base = _classify(
        'ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "spend" SET NOT NULL', schema=schema
    )
    assert optional_at_base.severity == impact.BREAKING
    assert required_at_base.severity == impact.LOCK


def test_dropping_a_table_the_old_client_does_not_know_is_informational() -> None:
    schema = _base_schema()
    known = _classify('DROP TABLE "LiteLLM_BudgetTable"', schema=schema)
    unknown = _classify('DROP TABLE "LiteLLM_TmpTable"', schema=schema)
    assert known.severity == impact.BREAKING
    assert unknown.severity == impact.INFO


def test_unique_index_on_columns_the_old_client_writes_can_reject_duplicates() -> None:
    finding = _classify(
        'CREATE UNIQUE INDEX "LiteLLM_VerificationToken_key_name_key" ON "LiteLLM_VerificationToken"("key_name")',
        schema=_base_schema(),
    )
    assert finding.severity == impact.WRITE_REJECT


TOKEN_KEY_NAME_KEY: Final = {"LiteLLM_VerificationToken_key_name_key": ("LiteLLM_VerificationToken", ("key_name",))}


def test_unique_index_that_widens_a_dropped_key_is_only_a_lock() -> None:
    # The Daily*Spend migrations drop the old unique key and create a wider one in the same file: every
    # duplicate the new key rejects, the old key already rejected.
    finding = _classify(
        'CREATE UNIQUE INDEX "LiteLLM_VerificationToken_key_name_team_id_key" ON "LiteLLM_VerificationToken"'
        '("key_name", "team_id")',
        schema=_base_schema(),
        dropped=frozenset({"LiteLLM_VerificationToken_key_name_key"}),
        base_unique=TOKEN_KEY_NAME_KEY,
    )
    assert finding.severity == impact.LOCK


def test_unique_index_that_narrows_a_dropped_key_can_reject_writes() -> None:
    # Dropping (key_name, team_id) for (key_name) is stricter: rows that only differed by team now collide.
    finding = _classify(
        'CREATE UNIQUE INDEX "LiteLLM_VerificationToken_key_name_key" ON "LiteLLM_VerificationToken"("key_name")',
        schema=_base_schema(),
        dropped=frozenset({"LiteLLM_VerificationToken_key_name_team_id_key"}),
        base_unique={
            "LiteLLM_VerificationToken_key_name_team_id_key": ("LiteLLM_VerificationToken", ("key_name", "team_id"))
        },
    )
    assert finding.severity == impact.WRITE_REJECT


def test_nulls_not_distinct_can_reject_rows_a_prior_unique_key_allowed() -> None:
    finding = _classify(
        'CREATE UNIQUE INDEX "strict_key" ON "LiteLLM_VerificationToken"("key_name") NULLS NOT DISTINCT',
        schema=_base_schema(),
        dropped=frozenset({"LiteLLM_VerificationToken_key_name_key"}),
        base_unique=TOKEN_KEY_NAME_KEY,
    )
    assert finding.severity == impact.WRITE_REJECT


def test_nulls_not_distinct_on_a_new_nullable_column_can_reject_old_writes() -> None:
    finding = _classify(
        'CREATE UNIQUE INDEX "strict_new_key" ON "LiteLLM_VerificationToken"("new_column") NULLS NOT DISTINCT',
        schema=_base_schema(),
    )
    assert finding.severity == impact.WRITE_REJECT


def test_unique_index_over_a_new_defaulted_column_still_binds_the_old_pods() -> None:
    # Old pods insert the default, so the new column does not make their rows distinct.
    finding = _classify(
        'CREATE UNIQUE INDEX "idx" ON "LiteLLM_VerificationToken"("key_name", "jwt_issuer")',
        schema=_base_schema(),
        defaulted=frozenset({("LiteLLM_VerificationToken", "jwt_issuer")}),
    )
    assert finding.severity == impact.WRITE_REJECT


def test_check_constraint_with_unquoted_columns_is_matched_against_the_schema() -> None:
    finding = _classify(
        'ALTER TABLE "LiteLLM_VerificationToken" ADD CONSTRAINT "chk" CHECK (key_name <> \'active\') NOT VALID',
        schema=_base_schema(),
    )
    assert finding.severity == impact.WRITE_REJECT
    assert "`key_name`" in finding.effect
    assert "active" not in finding.effect  # a string literal is not a column


def test_constraint_without_a_schema_to_check_against_is_write_reject() -> None:
    finding = _classify('ALTER TABLE "LiteLLM_VerificationToken" ADD CONSTRAINT "chk" CHECK (status = \'active\')')
    assert finding.severity == impact.WRITE_REJECT


def test_defaulted_columns_are_collected_per_clause() -> None:
    statements = [
        'ALTER TABLE "T" ADD COLUMN "a" TEXT NOT NULL DEFAULT \'\', ADD COLUMN "b" TEXT',
        'ALTER TABLE "U" ADD COLUMN IF NOT EXISTS "c" INT DEFAULT 0',
    ]
    assert impact._defaulted_columns(statements) == frozenset({("T", "a"), ("U", "c")})


def test_unique_index_on_a_new_column_is_only_a_lock() -> None:
    finding = _classify(
        'CREATE UNIQUE INDEX "idx" ON "LiteLLM_VerificationToken"("settings_updated_at")', schema=_base_schema()
    )
    assert finding.severity == impact.LOCK


def test_markdown_names_the_schema_it_used_as_evidence() -> None:
    report = impact.Report(
        base="v1.93.0", head="v1.99.0", migrations=("m",), findings=(), star_reads=(), schema_tables=65
    )
    assert "`schema.prisma` at `v1.93.0` (65 tables)" in impact.render_markdown(report)
    blind = impact.Report(base="v1.93.0", head="v1.99.0", migrations=("m",), findings=(), star_reads=())
    assert "no `schema.prisma` at `v1.93.0`" in impact.render_markdown(blind)


def test_markdown_keeps_repository_text_inside_code_spans() -> None:
    from dataclasses import replace

    payload: Final = "`[click](https://example.test)<img src=x>\n| injected"
    finding: Final = replace(
        _classify(f'DROP TABLE "x"; -- {payload}'),
        migration=payload,
    )
    report: Final = replace(_report(findings=(finding,)), base=payload, head=payload)
    rendered: Final = impact.render_markdown(report)
    escaped: Final = payload.replace("\n", " ").replace("|", r"\|")
    code_span: Final = f"`` {escaped} ``"
    statement_span: Final = f'`` DROP TABLE "x"; -- {escaped} ``'

    assert f"Rated against a pod still running {code_span}:" in rendered
    assert f"| **BREAKING** | {code_span} | {statement_span} | {finding.effect} |" in rendered.splitlines()
    assert f"no `schema.prisma` at {code_span}," in rendered


def test_unique_index_sort_order_does_not_hide_a_write_rejection() -> None:
    finding = _classify(
        'CREATE UNIQUE INDEX "k" ON "LiteLLM_VerificationToken"("key_name" DESC NULLS LAST, "team_id" text_pattern_ops)',
        schema=_base_schema(),
    )
    assert finding.severity == impact.WRITE_REJECT
    assert "`key_name`, `team_id` unique" in finding.effect


def test_type_change_on_a_column_the_old_client_does_not_know_is_informational() -> None:
    schema = _base_schema()
    unknown = _classify('ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "tmp" TYPE INTEGER', schema=schema)
    known = _classify('ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "key_name" TYPE INTEGER', schema=schema)
    assert unknown.severity == impact.INFO
    assert known.severity == impact.BREAKING


@pytest.mark.parametrize(
    "statement",
    (
        'DROP TABLE "LiteLLM_TmpTable", "LiteLLM_BudgetTable"',
        'DROP TABLE IF EXISTS "LiteLLM_TmpTable", "LiteLLM_BudgetTable" CASCADE',
        "DROP TABLE LiteLLM_TmpTable, LiteLLM_BudgetTable",
    ),
)
def test_drop_table_checks_every_table_it_lists(statement: str) -> None:
    assert _classify(statement, schema=_base_schema()).severity == impact.BREAKING
    assert _classify('DROP TABLE "LiteLLM_TmpTable", "LiteLLM_OtherTmp"', schema=_base_schema()).severity == impact.INFO


@pytest.mark.parametrize(
    "statement",
    (
        'DROP TABLE "LiteLLM_NewTable", "LiteLLM_BudgetTable"',
        'DROP TABLE IF EXISTS "LiteLLM_NewTable", "LiteLLM_BudgetTable" CASCADE',
        'DROP TABLE "public"."LiteLLM_NewTable", public."LiteLLM_BudgetTable"',
    ),
)
def test_drop_table_led_by_a_table_this_upgrade_created_still_checks_the_rest(statement: str) -> None:
    fresh = frozenset({"LiteLLM_NewTable"})
    assert _classify(statement, fresh=fresh, schema=_base_schema()).severity == impact.BREAKING
    assert (
        _classify('DROP TABLE "LiteLLM_NewTable" CASCADE', fresh=fresh, schema=_base_schema()).severity == impact.INFO
    )


@pytest.mark.parametrize("schema", (None, "base"))
@pytest.mark.parametrize(
    "statement",
    ('DROP TABLE "public"."LiteLLM_NewTable" CASCADE', "DROP TABLE IF EXISTS public.LiteLLM_NewTable CASCADE"),
)
def test_schema_qualified_drop_of_a_table_this_upgrade_created_is_informational(
    statement: str, schema: str | None
) -> None:
    rated = _classify(statement, fresh=frozenset({"LiteLLM_NewTable"}), schema=_base_schema() if schema else None)
    assert rated.severity == impact.INFO, rated.effect


def test_bare_drop_behind_a_guard_is_rated_when_a_later_clause_holds_a_case_expression() -> None:
    statement = (
        'DO $$ BEGIN IF EXISTS (SELECT 1) THEN ALTER TABLE "LiteLLM_VerificationToken" DROP "key_name", '
        "ADD \"tier\" TEXT DEFAULT CASE WHEN 1 = 1 THEN 'a' ELSE 'b' END; END IF; END $$;"
    )
    rated = [
        impact.classify("20260713230852_guarded", part, _context(schema=_base_schema()))
        for part in impact.split_statements(statement)
    ]
    assert impact.BREAKING in [finding.severity for finding in rated], [finding.effect for finding in rated]


def test_cascading_drop_of_a_table_the_old_client_does_not_know_is_unrated() -> None:
    cascading = _classify('DROP TABLE "LiteLLM_TmpTable", "LiteLLM_OtherTmp" CASCADE', schema=_base_schema())
    assert cascading.severity == impact.UNRATED, cascading.effect
    assert "views" in cascading.effect


@pytest.mark.parametrize(
    ("clause", "severity"),
    (
        ('DROP "key_name"', "breaking"),
        ('ADD "required" TEXT NOT NULL', "breaking"),
        ('ADD "optional" TEXT', "info"),
    ),
)
@pytest.mark.parametrize("guard", ("BEGIN ", "IF EXISTS (SELECT 1) THEN ", "BEGIN IF NOT EXISTS (SELECT 1) THEN "))
def test_bare_column_clause_behind_a_block_guard_is_rated_like_the_spelled_out_one(
    guard: str, clause: str, severity: str
) -> None:
    statement = f'DO $$ {guard}ALTER TABLE "LiteLLM_VerificationToken" {clause}; END $$;'
    rated = [
        impact.classify("20260713230852_guarded", part, _context(schema=_base_schema())).severity
        for part in impact.split_statements(statement)
    ]
    assert min(rated, key=impact.SEVERITY_ORDER.index) == severity, rated


@pytest.mark.parametrize(
    "guard",
    (
        "IF (CASE WHEN 1 = 1 THEN true ELSE false END) THEN",
        "IF CASE WHEN 1 = 1 THEN true ELSE false END THEN",
        "IF EXISTS (SELECT CASE WHEN 1 = 1 THEN 1 END) THEN",
        "FOR r IN SELECT CASE WHEN 1 = 1 THEN 1 END LOOP",
        "WHILE (SELECT count(*) FROM (SELECT 1) AS loop) > 0 LOOP",
    ),
)
def test_guard_condition_that_holds_its_own_terminator_does_not_hide_the_guarded_drop(guard: str) -> None:
    statement = f'DO $$ BEGIN {guard} ALTER TABLE "LiteLLM_VerificationToken" DROP "key_name"; END $$;'
    rated = [
        impact.classify("20260713230852_guarded", part, _context(schema=_base_schema()))
        for part in impact.split_statements(statement)
    ]
    assert impact.BREAKING in [finding.severity for finding in rated], [finding.statement for finding in rated]


def test_an_uncovered_clause_beside_a_rated_one_is_still_called_out() -> None:
    schema = _base_schema()
    mixed = _classify(
        'ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_name", ENABLE ROW LEVEL SECURITY', schema=schema
    )
    covered = _classify('ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_name"', schema=schema)
    assert mixed.severity == covered.severity == impact.BREAKING
    assert mixed.effect == f"{covered.effect} {impact.UNRATED_CLAUSE_NOTE}"


def test_set_not_null_on_a_column_added_with_a_default_only_locks() -> None:
    statement = 'ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "fresh" SET NOT NULL'
    schema = _base_schema()
    defaulted = _classify(statement, schema=schema, defaulted=frozenset({("LiteLLM_VerificationToken", "fresh")}))
    assert defaulted.severity == impact.LOCK
    assert _classify(statement, schema=schema).severity == impact.BREAKING


def test_renaming_a_column_without_the_column_keyword_is_breaking() -> None:
    schema = _base_schema()
    known = _classify('ALTER TABLE "LiteLLM_VerificationToken" RENAME "team_id" TO "owner_team"', schema=schema)
    unknown = _classify('ALTER TABLE "LiteLLM_VerificationToken" RENAME tmp TO final', schema=schema)
    assert known.severity == impact.BREAKING
    assert "`team_id`" in known.effect
    assert unknown.severity == impact.INFO


def test_report_counts_a_unique_key_dropped_in_an_earlier_file_of_the_same_upgrade(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    _write_migration(
        repo,
        "20250301000000_old_key",
        'CREATE UNIQUE INDEX "old_key" ON "LiteLLM_VerificationToken"("key_name");',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base key")
    _git(repo, "tag", "keyed-base")
    _write_migration(repo, "20250302000000_drop_key", 'DROP INDEX "old_key";')
    _write_migration(
        repo,
        "20250303000000_wider_key",
        'CREATE UNIQUE INDEX "wider_key" ON "LiteLLM_VerificationToken"("key_name", "team_id");',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "wider key")
    report = impact.build_report(repo, "keyed-base", "HEAD")
    finding = next(f for f in report.findings if 'CREATE UNIQUE INDEX "wider_key"' in f.statement)
    assert finding.severity != impact.WRITE_REJECT


def test_set_not_null_on_an_optional_base_column_stays_breaking_despite_a_redeclared_default() -> None:
    finding = _classify(
        'ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "key_name" SET NOT NULL',
        schema=_base_schema(),
        defaulted=frozenset({("LiteLLM_VerificationToken", "key_name")}),
    )
    assert finding.severity == impact.BREAKING


def test_unique_index_reads_the_column_before_a_quoted_collation() -> None:
    finding = _classify(
        'CREATE UNIQUE INDEX "k" ON "LiteLLM_VerificationToken"(key_name COLLATE "C", team_id "text_pattern_ops")',
        schema=_base_schema(),
    )
    assert finding.severity == impact.WRITE_REJECT
    assert "`key_name`, `team_id` unique" in finding.effect


@pytest.mark.parametrize(
    "key",
    (
        'lower("key_name")',
        '(lower("key_name"))',
        "coalesce(\"team_id\", ''), lower(key_name)",
        '"key_name", (abs(1))',
        'coalesce("fresh", 0)',
    ),
)
def test_unique_expression_index_on_a_column_the_old_client_writes_can_reject_duplicates(key: str) -> None:
    finding = _classify(f'CREATE UNIQUE INDEX "k" ON "LiteLLM_VerificationToken"({key})', schema=_base_schema())
    assert finding.severity == impact.WRITE_REJECT
    assert "expression" in finding.effect


def test_report_does_not_treat_a_dropped_expression_index_as_a_replaced_key(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    _write_migration(
        repo,
        "20250301000000_expression_key",
        'CREATE UNIQUE INDEX "old_key" ON "LiteLLM_VerificationToken"(lower("token"));',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "expression base")
    _git(repo, "tag", "expression-base")
    _write_migration(
        repo,
        "20250302000000_new_key",
        'DROP INDEX "old_key";\nCREATE UNIQUE INDEX "new_key" ON "LiteLLM_VerificationToken"("key_name");',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "new key")
    report = impact.build_report(repo, "expression-base", "HEAD")
    finding = next(f for f in report.findings if 'CREATE UNIQUE INDEX "new_key"' in f.statement)
    assert finding.severity == impact.WRITE_REJECT


def test_unique_expression_index_that_widens_a_dropped_key_is_not_a_write_rejection() -> None:
    statement = 'CREATE UNIQUE INDEX "wider" ON "LiteLLM_VerificationToken"("key_name", lower("team_id"))'
    base_unique = {"old_key": ("LiteLLM_VerificationToken", ("key_name",))}
    replaced = _classify(statement, schema=_base_schema(), dropped=frozenset({"old_key"}), base_unique=base_unique)
    kept = _classify(statement, schema=_base_schema(), base_unique=base_unique)
    assert replaced.severity != impact.WRITE_REJECT
    assert kept.severity == impact.WRITE_REJECT


def test_unique_expression_index_beside_a_column_the_old_client_leaves_null_is_not_a_write_rejection() -> None:
    statement = 'CREATE UNIQUE INDEX "k" ON "LiteLLM_VerificationToken"("fresh", lower("key_name"))'
    assert _classify(statement, schema=_base_schema()).severity != impact.WRITE_REJECT
    not_distinct = _classify(f"{statement} NULLS NOT DISTINCT", schema=_base_schema())
    assert not_distinct.severity == impact.WRITE_REJECT


def test_unique_index_key_list_ignores_parentheses_and_commas_inside_quotes() -> None:
    statement = """CREATE UNIQUE INDEX "k" ON "T"(coalesce("a", '),('), "b(,)", c) WHERE (c > 0)"""
    assert impact._index_elements(statement) == ("""coalesce("a", '),(')""", '"b(,)"', "c")


def test_unique_index_on_a_quoted_column_name_with_a_parenthesis_is_not_an_expression() -> None:
    finding = _classify('CREATE UNIQUE INDEX "k" ON "LiteLLM_VerificationToken"("fresh(v2)")', schema=_base_schema())
    assert finding.severity != impact.WRITE_REJECT
    truncated_to_a_known_name = 'CREATE UNIQUE INDEX "k" ON "LiteLLM_VerificationToken"("key_name(v2)" DESC)'
    assert impact._index_columns(truncated_to_a_known_name) == ("key_name(v2)",)
    assert _classify(truncated_to_a_known_name, schema=_base_schema()).severity != impact.WRITE_REJECT


@pytest.mark.parametrize(
    "statement",
    [
        'ALTER TABLE "LiteLLM_VerificationToken" DROP "spend"',
        'ALTER TABLE "public"."LiteLLM_VerificationToken" DROP COLUMN "spend"',
        'ALTER TABLE public."LiteLLM_VerificationToken" DROP IF EXISTS spend',
        'ALTER TABLE "LiteLLM_VerificationToken" ADD "tenant" TEXT NOT NULL',
        'ALTER TABLE "public"."LiteLLM_VerificationToken" RENAME COLUMN "spend" TO "cost"',
        'DROP VIEW "MonthlyGlobalSpend"',
    ],
)
def test_column_changes_spelled_without_column_or_with_a_schema_are_breaking(statement: str) -> None:
    rated = impact.classify("m", impact.normalize(statement), _context(schema=_base_schema()))
    assert rated.severity == impact.BREAKING, rated


@pytest.mark.parametrize(
    "statement",
    [
        'ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "spend" DROP NOT NULL',
        'ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "spend" DROP DEFAULT',
        """ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "key_name" SET DEFAULT 'DROP spend'""",
    ],
)
def test_spelling_out_column_leaves_other_drop_clauses_alone(statement: str) -> None:
    assert impact.normalize(statement) == statement


@pytest.mark.parametrize(
    "statement", ['TRUNCATE TABLE "LiteLLM_VerificationToken"', 'DELETE FROM "public"."LiteLLM_VerificationToken"']
)
def test_removing_rows_is_a_lock_finding(statement: str) -> None:
    rated = _classify(statement, schema=_base_schema())
    assert (rated.severity, rated.table) == (impact.LOCK, "LiteLLM_VerificationToken")


def test_dropping_a_type_is_breaking_only_when_the_old_schema_declares_it() -> None:
    context = dataclasses.replace(_context(schema=_base_schema()), base_enums=frozenset({"JobStatus"}))
    assert impact.classify("m", 'DROP TYPE IF EXISTS "JobStatus"', context).severity == impact.BREAKING
    assert impact.classify("m", 'ALTER TYPE "JobStatus" RENAME TO "Status"', context).severity == impact.BREAKING
    assert impact.classify("m", 'DROP TYPE IF EXISTS "Unknown"', context).severity == impact.INFO


def test_whole_row_read_is_found_when_the_table_is_on_the_line_after_from() -> None:
    source = 'query = """\nSELECT\n  u.*,\n  json_agg(v.key_alias) AS key_aliases\nFROM\n  "LiteLLM_UserTable" u\n'
    source += 'LEFT JOIN "LiteLLM_VerificationToken" v ON u.user_id = v.user_id\nGROUP BY u.user_id\n"""\n'
    reads = impact.star_reads_in_source(source, "litellm/proxy/utils.py")
    assert [(read.table, read.alias) for read in reads] == [("LiteLLM_UserTable", "u")]


def test_base_older_than_the_migrations_directory_still_owns_its_schema_tables(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    (repo / "schema.prisma").write_text(BASE_SCHEMA, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "tag", "v1.0.0")
    _write_migration(
        repo,
        "20250101000000_baseline",
        'CREATE TABLE "LiteLLM_VerificationToken" ("token" TEXT PRIMARY KEY);\n'
        'ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_name";\n',
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "head")

    report = impact.build_report(repo, "v1.0.0", "HEAD")

    by_statement = {finding.statement: finding.severity for finding in report.findings}
    assert by_statement['ALTER TABLE "LiteLLM_VerificationToken" DROP COLUMN "key_name"'] == impact.BREAKING


def test_truncate_is_rated_by_every_table_it_names() -> None:
    fresh = frozenset({"Fresh", "AlsoFresh"})
    mixed = _classify(
        'TRUNCATE "Fresh", "public"."LiteLLM_VerificationToken" CASCADE', fresh=fresh, schema=_base_schema()
    )
    only_fresh = _classify('TRUNCATE TABLE "Fresh", "AlsoFresh" RESTART IDENTITY', fresh=fresh, schema=_base_schema())
    assert (mixed.severity, only_fresh.severity) == (impact.LOCK, impact.INFO)


def test_truncate_with_only_before_each_fresh_table_is_informational() -> None:
    fresh = frozenset({"Fresh", "AlsoFresh"})
    rated = _classify('TRUNCATE "Fresh", ONLY "AlsoFresh"', fresh=fresh, schema=_base_schema())
    assert rated.severity == impact.INFO, rated


@pytest.mark.parametrize("statement", ['TRUNCATE TABLE "Scratch"', 'DELETE FROM "Scratch" WHERE "id" = 1'])
def test_removing_rows_from_a_table_the_old_client_does_not_know_is_informational(statement: str) -> None:
    assert _classify(statement, schema=_base_schema()).severity == impact.INFO


def test_a_function_body_is_not_split_into_statements_but_a_do_block_is() -> None:
    function = 'CREATE OR REPLACE FUNCTION purge() RETURNS void AS $$ BEGIN DELETE FROM "T"; END $$ LANGUAGE plpgsql;'
    block = 'DO $$ BEGIN DELETE FROM "T"; END $$;'
    assert [s for s in impact.split_statements(function) if "DELETE" in s] == []
    assert [s for s in impact.split_statements(block) if "DELETE" in s] == ['BEGIN DELETE FROM "T"']


def test_truncating_a_known_table_named_only_is_not_informational() -> None:
    schema = impact.parse_prisma_schema("model ONLY {\n    id String @id\n}\n")
    assert _classify('TRUNCATE "ONLY"', schema=schema).severity == impact.LOCK


def test_truncate_cascade_on_a_fresh_table_is_not_informational() -> None:
    fresh = frozenset({"Fresh"})
    assert _classify('TRUNCATE "Fresh" CASCADE', fresh=fresh, schema=_base_schema()).severity == impact.LOCK
    assert _classify('TRUNCATE "Fresh"', fresh=fresh, schema=_base_schema()).severity == impact.INFO


@pytest.mark.parametrize(
    "statement",
    [
        'ALTER TABLE "LiteLLM_VerificationToken" DROP CONSTRAINT "LiteLLM_VerificationToken_pkey"',
        'LOCK TABLE "LiteLLM_VerificationToken" IN ACCESS EXCLUSIVE MODE',
        'CREATE TRIGGER "audit" BEFORE INSERT ON "LiteLLM_VerificationToken" FOR EACH ROW EXECUTE PROCEDURE audit()',
        'BEGIN IF EXISTS (SELECT 1) THEN REINDEX TABLE "LiteLLM_VerificationToken"',
        "DROP SCHEMA public CASCADE",
    ],
)
def test_a_statement_no_rule_covers_is_unrated_not_informational(statement: str) -> None:
    rated = _classify(statement, schema=_base_schema())
    assert rated.severity == impact.UNRATED, rated


@pytest.mark.parametrize(
    "statement",
    [
        "SET LOCAL lock_timeout = '10s'",
        "END IF",
        "BEGIN IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'JobStatus') THEN CREATE TYPE \"JobStatus\" AS ENUM ('a')",
        'CREATE INDEX CONCURRENTLY IF NOT EXISTS "idx" ON "LiteLLM_VerificationToken"("spend")',
        'ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "spend" SET DEFAULT 0',
    ],
)
def test_a_statement_that_only_adds_or_changes_nothing_is_informational(statement: str) -> None:
    rated = _classify(statement, schema=_base_schema())
    assert rated.severity == impact.INFO, rated


def test_dropping_a_unique_key_the_old_pods_upsert_on_is_a_write_reject() -> None:
    history = (
        'CREATE UNIQUE INDEX "daily_key" ON "LiteLLM_VerificationToken"("key_name")',
        'DROP INDEX "daily_key"',
        'CREATE UNIQUE INDEX "daily_key" ON "LiteLLM_VerificationToken"("key_name", "spend")',
        'CREATE INDEX "plain_idx" ON "LiteLLM_VerificationToken"("spend")',
    )
    context = dataclasses.replace(
        _context(schema=_base_schema()), base_unique_tables=impact.unique_index_tables(history)
    )
    assert impact.classify("m", 'DROP INDEX "daily_key"', context).severity == impact.WRITE_REJECT
    assert impact.classify("m", 'DROP INDEX "plain_idx"', context).severity == impact.INFO


def test_fail_on_unrated_exits_one_for_an_unrated_statement(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    _write_migration(repo, "20250301000000_lock", 'LOCK TABLE "LiteLLM_TeamTable" IN ACCESS EXCLUSIVE MODE;\n')
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "lock")
    assert impact.main(["--repo", str(repo), "--base", "v1.1.0", "--head", "HEAD", "--fail-on", "unrated"]) == 1
    assert impact.main(["--repo", str(repo), "--base", "v1.1.0", "--head", "HEAD", "--fail-on", "lock"]) == 0


def test_an_update_that_aliases_its_table_is_a_lock_finding() -> None:
    statement = 'UPDATE "LiteLLM_VerificationToken" v SET "spend" = 0 FROM "LiteLLM_TeamTable" t WHERE v."team_id" = t."team_id"'
    rated = _classify(statement, schema=_base_schema())
    assert (rated.severity, rated.table) == (impact.LOCK, "LiteLLM_VerificationToken")


def test_report_row_shows_a_trigger_statement_from_its_start(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    trigger = (
        'CREATE TRIGGER "audit" AFTER INSERT OR UPDATE ON "LiteLLM_TeamTable" FOR EACH ROW EXECUTE PROCEDURE audit()'
    )
    _write_migration(repo, "20250301000000_trigger", f"{trigger};\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "trigger")
    rendered = impact.render_markdown(impact.build_report(repo, "v1.1.0", "HEAD"))
    assert '| **UNRATED** | `20250301000000_trigger` | `CREATE TRIGGER "audit" AFTER INSERT OR UPDATE' in rendered


def test_a_unique_index_the_base_history_already_dropped_is_not_a_live_key() -> None:
    history = (
        'CREATE UNIQUE INDEX "gone_key" ON "LiteLLM_VerificationToken"("key_name")',
        'DROP INDEX IF EXISTS "gone_key"',
    )
    assert dict(impact.unique_index_tables(history)) == {}
    context = dataclasses.replace(
        _context(schema=_base_schema()), base_unique_tables=impact.unique_index_tables(history)
    )
    assert impact.classify("m", 'DROP INDEX IF EXISTS "gone_key"', context).severity == impact.INFO


def test_drop_index_names_every_index_it_lists_with_or_without_a_schema() -> None:
    statement = 'DROP INDEX CONCURRENTLY IF EXISTS public."first_key", "second_key", third_key CASCADE'
    assert impact.dropped_index_names(statement) == ("first_key", "second_key", "third_key")
    history = (
        'CREATE UNIQUE INDEX "first_key" ON "LiteLLM_VerificationToken"("key_name")',
        'CREATE UNIQUE INDEX "second_key" ON "LiteLLM_VerificationToken"("spend")',
        'DROP INDEX public."first_key"',
    )
    assert dict(impact.unique_index_tables(history)) == {"second_key": "LiteLLM_VerificationToken"}
    context = dataclasses.replace(
        _context(schema=_base_schema()), base_unique_tables=impact.unique_index_tables(history)
    )
    assert impact.classify("m", 'DROP INDEX "first_key", public."second_key"', context).severity == impact.WRITE_REJECT


def test_a_renamed_unique_index_is_tracked_under_its_new_name() -> None:
    history = (
        'CREATE UNIQUE INDEX "old_key" ON "LiteLLM_VerificationToken"("key_name")',
        'ALTER INDEX "old_key" RENAME TO "new_key"',
    )
    assert dict(impact.unique_index_tables(history)) == {"new_key": "LiteLLM_VerificationToken"}


def test_an_unquoted_drop_removes_an_index_whatever_its_case() -> None:
    history = ('CREATE UNIQUE INDEX old_key ON "LiteLLM_VerificationToken"("key_name")', "DROP INDEX IF EXISTS OLD_KEY")
    assert dict(impact.unique_index_tables(history)) == {}


def test_statements_in_a_do_block_keep_their_place_in_the_migration() -> None:
    sql = (
        'CREATE UNIQUE INDEX "k" ON "LiteLLM_VerificationToken"("key_name");\n'
        'DO $$ BEGIN DROP INDEX "k"; END $$;\n'
        'CREATE UNIQUE INDEX "k" ON "LiteLLM_VerificationToken"("key_name");\n'
    )
    assert dict(impact.unique_index_tables(impact.split_statements(sql))) == {"k": "LiteLLM_VerificationToken"}


@pytest.mark.parametrize(
    "statement",
    [
        'ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "note" TEXT, DROP CONSTRAINT "LiteLLM_VerificationToken_pkey"',
        'ALTER TABLE "LiteLLM_VerificationToken" ALTER COLUMN "spend" SET DEFAULT 0, ENABLE ROW LEVEL SECURITY',
        'ALTER TABLE "LiteLLM_VerificationToken" SET SCHEMA archive',
    ],
)
def test_an_alter_table_clause_no_rule_covers_is_not_hidden_by_a_rated_clause(statement: str) -> None:
    rated = _classify(statement, schema=_base_schema())
    assert rated.severity == impact.UNRATED, rated


def test_an_alter_table_whose_clauses_are_all_rated_is_not_unrated() -> None:
    statement = (
        'ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "price" NUMERIC(10,2) DEFAULT 0, '
        "ADD COLUMN \"tags\" TEXT[] DEFAULT ARRAY['a', 'b']::TEXT[], ALTER COLUMN \"spend\" DROP DEFAULT"
    )
    assert _classify(statement, schema=_base_schema()).severity != impact.UNRATED


def test_report_row_shows_a_guarded_trigger_from_its_start(tmp_path: Path) -> None:
    repo = _two_version_repo(tmp_path)
    body = 'IF TRUE THEN CREATE TRIGGER "audit" AFTER INSERT OR UPDATE ON "LiteLLM_TeamTable" EXECUTE PROCEDURE audit(); END IF;'
    _write_migration(repo, "20250301000000_trigger", f"DO $$ BEGIN {body} END $$;\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "trigger")
    rendered = impact.render_markdown(impact.build_report(repo, "v1.1.0", "HEAD"))
    assert '| `CREATE TRIGGER "audit" AFTER INSERT OR UPDATE' in rendered


def test_a_quoted_index_name_keeps_its_case_in_the_history() -> None:
    history = (
        'CREATE UNIQUE INDEX "Key" ON "LiteLLM_VerificationToken"("key_name")',
        'DROP INDEX IF EXISTS "KEY"',
        "DROP INDEX IF EXISTS Key",
    )
    assert dict(impact.unique_index_tables(history)) == {"Key": "LiteLLM_VerificationToken"}
    context = dataclasses.replace(
        _context(schema=_base_schema()), base_unique_tables=impact.unique_index_tables(history)
    )
    assert impact.classify("m", 'DROP INDEX "Key"', context).severity == impact.WRITE_REJECT
    assert impact.classify("m", "DROP INDEX Key", context).severity == impact.INFO


@pytest.mark.parametrize(
    "constraint",
    [
        'PRIMARY KEY ("token")',
        'UNIQUE ("key_name")',
        'CHECK ("spend" >= 0)',
        'FOREIGN KEY ("team_id") REFERENCES "T"("id")',
    ],
)
def test_an_unnamed_constraint_added_to_a_known_table_is_not_informational(constraint: str) -> None:
    rated = _classify(f'ALTER TABLE "LiteLLM_VerificationToken" ADD {constraint}', schema=_base_schema())
    assert rated.severity == impact.WRITE_REJECT, rated


def test_a_bare_index_name_is_folded_the_same_way_when_created_and_dropped() -> None:
    history = ('CREATE UNIQUE INDEX Daily_Key ON "LiteLLM_VerificationToken"("key_name")',)
    assert tuple(impact.unique_indexes(history)) == impact.dropped_index_names("DROP INDEX DAILY_KEY") == ("daily_key",)


@pytest.mark.parametrize("name", ["", 'CONSTRAINT "no_overlap" '])
def test_an_exclusion_constraint_on_a_column_the_old_pods_write_is_a_write_reject(name: str) -> None:
    statement = f'ALTER TABLE "LiteLLM_VerificationToken" ADD {name}EXCLUDE USING gist ("key_name" WITH =)'
    assert _classify(statement, schema=_base_schema()).severity == impact.WRITE_REJECT


@pytest.mark.parametrize(
    "suffix",
    [
        'WHERE ("key_name" IS NOT NULL)',
        ', ADD COLUMN "other" TEXT GENERATED ALWAYS AS (lower("key_name")) STORED',
    ],
)
def test_exclusion_key_stops_before_predicate_or_next_clause(suffix: str) -> None:
    statement = f'ALTER TABLE "LiteLLM_VerificationToken" ADD EXCLUDE USING gist ("fresh" WITH =) {suffix}'
    assert _classify(statement, schema=_base_schema()).severity == impact.LOCK


def test_exclusion_key_keeps_nested_expressions_and_ignores_quoted_parentheses() -> None:
    statement = """ALTER TABLE "LiteLLM_VerificationToken" ADD EXCLUDE USING gist
        ((coalesce("fresh", ')') || "key_name") WITH =) WHERE ("token" IS NOT NULL)"""
    finding = _classify(statement, schema=_base_schema())
    assert finding.severity == impact.WRITE_REJECT
    assert "`key_name`" in finding.effect
    assert "`token`" not in finding.effect


@pytest.mark.parametrize(
    "statement",
    [
        'CREATE TABLE "New" (id TEXT REFERENCES "New", token TEXT REFERENCES public."LiteLLM_VerificationToken")',
        'ALTER TABLE "New" ADD FOREIGN KEY (token) REFERENCES "LiteLLM_VerificationToken"("token") NOT VALID',
    ],
)
def test_new_table_foreign_key_locks_the_referenced_table(statement: str) -> None:
    finding = _classify(statement, fresh=frozenset({"New"}), schema=_base_schema())
    assert finding.severity == impact.LOCK
    assert "`LiteLLM_VerificationToken`" in finding.effect


def test_new_table_references_only_other_new_tables() -> None:
    statement = """CREATE TABLE "New" (id TEXT REFERENCES "Other", note TEXT DEFAULT 'REFERENCES Live')"""
    assert _classify(statement, fresh=frozenset({"New", "Other"})).severity == impact.INFO


@pytest.mark.parametrize("schema_available", [True, False])
def test_redeclaring_an_existing_table_does_not_add_a_foreign_key(schema_available: bool) -> None:
    statement = (
        'CREATE TABLE IF NOT EXISTS public."LiteLLM_VerificationToken" '
        '("budget_id" TEXT REFERENCES "LiteLLM_BudgetTable"("budget_id"))'
    )
    schema = _base_schema() if schema_available else None
    assert _classify(statement, schema=schema).severity == impact.INFO
    fresh_statement = statement.replace("LiteLLM_VerificationToken", "New")
    assert _classify(fresh_statement, fresh=frozenset({"New"}), schema=schema).severity == impact.LOCK


@pytest.mark.parametrize("retire_before_base", [True, False])
@pytest.mark.parametrize(
    "retirement",
    [
        'DROP TABLE IF EXISTS public."Old", "Other" CASCADE;',
        'ALTER TABLE "Old" RENAME TO "Archived";',
    ],
)
def test_recreating_a_retired_table_locks_the_live_parent(
    tmp_path: Path, retire_before_base: bool, retirement: str
) -> None:
    repo = _two_version_repo(tmp_path)
    _write_migration(repo, "20250301_create", 'CREATE TABLE "Old" (id TEXT); CREATE TABLE "Other" (id TEXT);')
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "create")
    _write_migration(repo, "20250302_retire", retirement)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "retire")
    create = 'CREATE TABLE IF NOT EXISTS "Old" (id TEXT REFERENCES "LiteLLM_BudgetTable"("budget_id"));'
    _write_migration(repo, "20250303_recreate", create + create)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "recreate")
    report = impact.build_report(repo, "HEAD~1" if retire_before_base else "HEAD~2", "HEAD")
    assert sorted(f.severity for f in report.findings if f.migration == "20250303_recreate") == [
        impact.INFO,
        impact.LOCK,
    ]


@pytest.mark.parametrize(
    ("handler", "end"),
    [
        ("EXCEPTION WHEN undefined_table THEN", ""),
        ("EXCEPTION WHEN division_by_zero THEN NULL; WHEN OTHERS THEN", ""),
        ("CASE WHEN true THEN", "END CASE;"),
    ],
)
def test_when_branch_tracks_new_table_and_its_foreign_key(handler: str, end: str) -> None:
    sql = (
        f'DO $$ BEGIN PERFORM 1; {handler} CREATE TABLE IF NOT EXISTS "New" '
        '(id TEXT REFERENCES "LiteLLM_BudgetTable"("budget_id")); '
        f'ALTER TABLE "New" ADD required TEXT NOT NULL; {end} END $$;'
    )
    statements = impact.split_statements(sql)
    findings = tuple(impact._classify_in_order({"handler": statements}, _context(schema=_base_schema()), frozenset()))
    assert next(f.severity for f in findings if "CREATE TABLE" in f.statement) == impact.LOCK
    assert next(f.severity for f in findings if "ALTER TABLE" in f.statement) == impact.INFO
