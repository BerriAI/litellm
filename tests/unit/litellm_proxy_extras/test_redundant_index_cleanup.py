import logging
import re
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Final, NoReturn

import psycopg
import pytest
from litellm_proxy_extras.request_log_indexes import (
    REDUNDANT_INDEXES as CLEANUP_INDEXES,
)
from litellm_proxy_extras.request_log_indexes import (
    REQUEST_LOG_INDEXES,
    RedundantIndex,
    RequestLogIndex,
    drop_redundant_indexes,
    filter_request_log_index_diff,
)
from litellm_proxy_extras.utils import ProxyExtrasDBManager
from psycopg import sql
from typing_extensions import Self

ROOT: Final = Path(__file__).resolve().parents[3]
PACKAGE: Final = ROOT / "litellm/proxy-extras/litellm_proxy_extras"
MIGRATION: Final = PACKAGE / "migrations/20261204000000_drop_redundant_indexes_hot_fillfactor/migration.sql"
REDUNDANT_INDEXES: Final = (
    ("LiteLLM_ManagedFileTable", "LiteLLM_ManagedFileTable_unified_file_id_idx"),
    ("LiteLLM_ManagedObjectTable", "LiteLLM_ManagedObjectTable_unified_object_id_idx"),
    ("LiteLLM_ManagedObjectTable", "LiteLLM_ManagedObjectTable_model_object_id_idx"),
    ("LiteLLM_ManagedVectorStoreTable", "LiteLLM_ManagedVectorStoreTable_unified_resource_id_idx"),
    ("LiteLLM_WorkflowRun", "LiteLLM_WorkflowRun_session_id_idx"),
    ("LiteLLM_DailyUserSpend", "LiteLLM_DailyUserSpend_user_id_date_idx"),
    ("LiteLLM_DailyUserSpend", "LiteLLM_DailyUserSpend_api_key_idx"),
    ("LiteLLM_DailyTeamSpend", "LiteLLM_DailyTeamSpend_team_id_date_idx"),
    ("LiteLLM_DailyOrganizationSpend", "LiteLLM_DailyOrganizationSpend_organization_id_date_idx"),
    ("LiteLLM_DailyEndUserSpend", "LiteLLM_DailyEndUserSpend_end_user_id_date_idx"),
    ("LiteLLM_DailyAgentSpend", "LiteLLM_DailyAgentSpend_agent_id_date_idx"),
    ("LiteLLM_DailyTagSpend", "LiteLLM_DailyTagSpend_tag_date_idx"),
    ("LiteLLM_DailyGlobalSpend", "LiteLLM_DailyGlobalSpend_date_idx"),
    ("LiteLLM_DailyModelUsage", "LiteLLM_DailyModelUsage_date_idx"),
    ("LiteLLM_DailyGatewayRequests", "LiteLLM_DailyGatewayRequests_date_idx"),
    ("LiteLLM_DailyGatewayFailedRequests", "LiteLLM_DailyGatewayFailedRequests_date_idx"),
    ("LiteLLM_DailyRequestErrors", "LiteLLM_DailyRequestErrors_date_idx"),
    ("LiteLLM_DailyGuardrailMetrics", "LiteLLM_DailyGuardrailMetrics_guardrail_id_idx"),
    ("LiteLLM_DailyPolicyMetrics", "LiteLLM_DailyPolicyMetrics_policy_id_idx"),
    ("LiteLLM_MCPUserEnvVars", "LiteLLM_MCPUserEnvVars_user_id_idx"),
    ("LiteLLM_PromptTable", "LiteLLM_PromptTable_prompt_id_idx"),
    ("LiteLLM_WorkflowEvent", "LiteLLM_WorkflowEvent_run_id_idx"),
    ("LiteLLM_WorkflowMessage", "LiteLLM_WorkflowMessage_run_id_idx"),
)
HOT_TABLES: Final = (
    "LiteLLM_DailyUserSpend",
    "LiteLLM_DailyTeamSpend",
    "LiteLLM_DailyOrganizationSpend",
    "LiteLLM_DailyEndUserSpend",
    "LiteLLM_DailyAgentSpend",
    "LiteLLM_DailyTagSpend",
    "LiteLLM_DailyCustomerMemberSpend",
    "LiteLLM_DailyModelUsage",
    "LiteLLM_DailyToolSpend",
    "LiteLLM_DailyGatewayRequests",
    "LiteLLM_DailyGatewayFailedRequests",
    "LiteLLM_DailyRequestErrors",
    "LiteLLM_DailyGuardrailMetrics",
    "LiteLLM_DailyGuardrailUsageUnits",
    "LiteLLM_BudgetWindowSpend",
    "LiteLLM_AutoRouterDailySpend",
    "LiteLLM_ToolTable",
    "LiteLLM_ProxyWorkerHeartbeat",
    "LiteLLM_TeamMembership",
)


def _model_body(table: str) -> str:
    model: Final = re.search(rf"model {table} \{{(.*?)\n\}}", (ROOT / "litellm/schema.prisma").read_text(), re.DOTALL)
    assert model is not None, table
    return model[1]


def _index_columns(body: str) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(column.strip() for column in declaration.split(","))
        for declaration in re.findall(r"@@(?:index|unique|id)\(\[([^]]+)\]", body)
    )


def test_schema_copies_match_byte_for_byte() -> None:
    canonical: Final = (ROOT / "litellm/schema.prisma").read_bytes()
    assert (ROOT / "litellm/proxy/schema.prisma").read_bytes() == canonical
    assert (PACKAGE / "schema.prisma").read_bytes() == canonical


def test_boot_migration_only_sets_lock_bounded_fillfactors() -> None:
    script: Final = MIGRATION.read_text()
    assert script.startswith("SET LOCAL lock_timeout = '10s';")
    assert "DROP INDEX" not in script.upper()


@pytest.mark.parametrize(("table", "name"), REDUNDANT_INDEXES)
def test_removed_index_keeps_a_covering_key(table: str, name: str) -> None:
    body: Final = _model_body(table)
    columns: Final = name[len(table) + 1 : -4]
    index_names: Final = tuple(
        f"{table}_{'_'.join(column.strip() for column in declaration.split(','))}_idx"
        for declaration in re.findall(r"@@index\(\[([^]]+)\]\)", body)
    )
    assert name not in index_names
    covering: Final = _index_columns(body)
    single_unique: Final = tuple(re.findall(r"^\s+(\w+)\s+[^\n]*@unique", body, re.MULTILINE))
    assert any("_".join(key).startswith(columns + "_") for key in covering) or columns in single_unique, name


def test_fillfactor_targets_only_the_verified_counter_tables() -> None:
    tables: Final = tuple(re.findall(r'ALTER TABLE "([^"]+)" SET \(fillfactor = 70\);', MIGRATION.read_text()))
    assert tables == HOT_TABLES
    for table in tables:
        assert _model_body(table)


def test_required_membership_unique_and_daily_user_lookup_remain() -> None:
    assert "@@unique([user_id, organization_id])" in _model_body("LiteLLM_OrganizationMembership")
    assert "@@index([api_key, date])" in _model_body("LiteLLM_DailyUserSpend")


def test_cleanup_targets_exactly_the_approved_table_and_index_pairs() -> None:
    assert tuple((index.table, index.name) for index in CLEANUP_INDEXES) == REDUNDANT_INDEXES


@pytest.mark.parametrize(
    "prefix",
    (
        "DROP INDEX ",
        "DROP INDEX IF EXISTS ",
        'DROP INDEX CONCURRENTLY "tenant".',
        'DROP INDEX CONCURRENTLY IF EXISTS "tenant".',
    ),
)
@pytest.mark.parametrize(("table", "name"), REDUNDANT_INDEXES)
def test_drift_leaves_known_drops_to_the_concurrent_cleanup(table: str, name: str, prefix: str) -> None:
    unrelated: Final = 'DROP INDEX "unrelated_lookup";'
    column: Final = f'ALTER TABLE "{table}" ADD COLUMN "extra" TEXT;'
    filtered: Final = filter_request_log_index_diff(f'{prefix}"{name}";{unrelated}{column}')
    assert filtered == unrelated + column


@pytest.mark.parametrize(
    "statement",
    (
        'DROP INDEX "unrelated_lookup";',
        'DROP INDEX IF EXISTS "tenant"."unrelated_lookup";',
        'DROP INDEX CONCURRENTLY "tenant"."unrelated_lookup";',
        'CREATE INDEX "unrelated_lookup" ON "LiteLLM_WorkflowMessage"("run_id");',
    ),
)
def test_drift_preserves_unrelated_index_changes(statement: str) -> None:
    assert filter_request_log_index_diff(statement) == statement


def test_drift_filter_respects_the_injected_cleanup_scope() -> None:
    index: Final = CLEANUP_INDEXES[0]
    statement: Final = f'DROP INDEX "{index.name}";'
    assert filter_request_log_index_diff(statement, redundant_indexes=()) == statement


DATABASE_URL: Final = "postgresql://localhost/litellm"
CANDIDATE: Final = RedundantIndex("LiteLLM_WorkflowMessage", "LiteLLM_WorkflowMessage_run_id_idx")


@dataclass(frozen=True, slots=True)
class _Coverage:
    table: str
    covered: bool


@dataclass(frozen=True, slots=True)
class _Lock:
    acquired: bool


class _Cursor:
    def __init__(self, connection: "_Connection") -> None:
        self.connection: Final = connection
        self.query: str = ""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def execute(self, query: str, params: tuple[object, ...]) -> "_Cursor":
        self.query = query
        self.connection.execute(query, params)
        return self

    def fetchall(self) -> tuple[RedundantIndex, ...]:
        return self.connection.candidates

    def fetchone(self) -> _Lock | _Coverage | None:
        if "pg_try_advisory_lock" in self.query:
            return _Lock(self.connection.lock_available)
        return self.connection.coverage


class _Connection:
    def __init__(
        self,
        candidates: tuple[RedundantIndex, ...] = (CANDIDATE,),
        coverage: _Coverage | None = _Coverage(CANDIDATE.table, True),
        lock_available: bool = True,
        fail_drop: bool = False,
    ) -> None:
        self.candidates: Final = candidates
        self.coverage: Final = coverage
        self.lock_available: Final = lock_available
        self.fail_drop: Final = fail_drop
        self.statements: tuple[str, ...] = ()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def cursor(self, *, row_factory: object) -> _Cursor:
        return _Cursor(self)

    def execute(self, query: str | sql.Composable, params: tuple[object, ...] | None = None) -> None:
        statement: Final = query if isinstance(query, str) else query.as_string(None)
        self.statements += (statement,)
        if self.fail_drop and statement.startswith("DROP INDEX"):
            raise psycopg.OperationalError("connection lost during index cleanup")

    def open_connection(
        self, database_url: str, *, connect_timeout: int, autocommit: bool, client_encoding: str
    ) -> Self:
        assert (database_url, connect_timeout, autocommit, client_encoding) == (DATABASE_URL, 10, True, "utf8")
        return self

    @property
    def drops(self) -> tuple[str, ...]:
        return tuple(statement for statement in self.statements if statement.startswith("DROP INDEX"))


@pytest.mark.parametrize("coverage", (_Coverage(CANDIDATE.table, False), _Coverage("another_table", True)))
def test_cleanup_keeps_an_index_without_verified_coverage(
    monkeypatch: pytest.MonkeyPatch, coverage: _Coverage
) -> None:
    connection: Final = _Connection(coverage=coverage)
    monkeypatch.setattr(psycopg, "connect", connection.open_connection)
    assert drop_redundant_indexes(DATABASE_URL, indexes=(CANDIDATE,)) is False
    assert connection.drops == ()
    assert any("pg_advisory_unlock" in statement for statement in connection.statements)


def test_cleanup_drops_a_covered_index_concurrently_in_the_requested_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection: Final = _Connection()
    monkeypatch.setattr(psycopg, "connect", connection.open_connection)
    assert drop_redundant_indexes(DATABASE_URL, schema='tenant"quoted', indexes=(CANDIDATE,)) is True
    assert connection.drops == (
        'DROP INDEX CONCURRENTLY IF EXISTS "tenant""quoted"."LiteLLM_WorkflowMessage_run_id_idx"',
    )
    assert any("pg_advisory_unlock" in statement for statement in connection.statements)


def test_cleanup_with_no_candidates_is_quiet_and_takes_no_lock(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    connection: Final = _Connection(candidates=())
    monkeypatch.setattr(psycopg, "connect", connection.open_connection)
    with caplog.at_level(logging.INFO, logger="litellm_proxy_extras"):
        assert drop_redundant_indexes(DATABASE_URL, indexes=(CANDIDATE,)) is True
    assert connection.drops == ()
    assert not any("pg_try_advisory_lock" in statement for statement in connection.statements)
    assert caplog.records == []


def test_cleanup_retries_later_when_the_migration_lock_is_held(monkeypatch: pytest.MonkeyPatch) -> None:
    connection: Final = _Connection(lock_available=False)
    monkeypatch.setattr(psycopg, "connect", connection.open_connection)
    assert drop_redundant_indexes(DATABASE_URL, indexes=(CANDIDATE,)) is False
    assert connection.drops == ()
    assert not any("pg_advisory_unlock" in statement for statement in connection.statements)


def test_cleanup_accepts_an_index_disappearing_before_the_lock_is_acquired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection: Final = _Connection(coverage=None)
    monkeypatch.setattr(psycopg, "connect", connection.open_connection)
    assert drop_redundant_indexes(DATABASE_URL, indexes=(CANDIDATE,)) is True
    assert connection.drops == ()


def test_cleanup_reports_a_failed_drop_and_releases_its_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    connection: Final = _Connection(fail_drop=True)
    monkeypatch.setattr(psycopg, "connect", connection.open_connection)
    assert drop_redundant_indexes(DATABASE_URL, indexes=(CANDIDATE,)) is False
    assert len(connection.drops) == 1
    assert any("pg_advisory_unlock" in statement for statement in connection.statements)


def test_cleanup_skips_when_driver_unavailable(
    monkeypatch: pytest.MonkeyPatch, unloadable_psycopg: str, caplog: pytest.LogCaptureFixture
) -> None:
    connection: Final = _Connection()
    monkeypatch.setattr(psycopg, "connect", connection.open_connection)
    with caplog.at_level(logging.WARNING, logger="litellm_proxy_extras"):
        assert drop_redundant_indexes(DATABASE_URL, indexes=(CANDIDATE,)) is True
    assert connection.statements == ()
    assert "skipping redundant-index cleanup" in caplog.text
    assert unloadable_psycopg in caplog.text


class _Job:
    def __init__(self, built: bool, cleaned: bool) -> None:
        self.built: Final = built
        self.cleaned: Final = cleaned
        self.events: tuple[tuple[str, str, str], ...] = ()

    def build(self, database_url: str, schema: str) -> bool:
        self.events += (("build", database_url, schema),)
        return self.built

    def drop(self, database_url: str, schema: str) -> bool:
        self.events += (("drop", database_url, schema),)
        return self.cleaned


@pytest.mark.parametrize(("built", "cleaned"), ((False, True), (True, False), (True, True)))
def test_manager_builds_covering_indexes_before_cleanup(
    monkeypatch: pytest.MonkeyPatch, built: bool, cleaned: bool
) -> None:
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL + "?schema=tenant_a")
    monkeypatch.setenv("DIRECT_URL", "postgresql://writer/litellm?connection_limit=2")
    job: Final = _Job(built, cleaned)
    assert ProxyExtrasDBManager.build_request_log_indexes(build=job.build, drop_redundant=job.drop) is (
        built and cleaned
    )
    build_event: Final = ("build", "postgresql://writer/litellm", "tenant_a")
    drop_event: Final = ("drop", "postgresql://writer/litellm", "tenant_a")
    assert job.events == ((build_event, drop_event) if built else (build_event,))


def test_manager_custom_builder_can_run_without_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    job: Final = _Job(True, False)
    assert ProxyExtrasDBManager.build_request_log_indexes(build=job.build) is True
    assert job.events == (("build", DATABASE_URL, "public"),)


def test_cleanup_reports_a_failed_connection() -> None:
    def refuse(database_url: str) -> NoReturn:
        raise psycopg.OperationalError("database unavailable")

    assert drop_redundant_indexes(DATABASE_URL, indexes=(CANDIDATE,), connect=refuse) is False


def test_manager_without_a_database_does_not_build_or_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    job: Final = _Job(False, False)
    assert ProxyExtrasDBManager.build_request_log_indexes(build=job.build, drop_redundant=job.drop) is True
    assert job.events == ()


@pytest.mark.parametrize(("built", "cleaned"), ((False, True), (True, False), (True, True)))
def test_db_push_prep_builds_covering_index_concurrently_before_dropping(
    monkeypatch: pytest.MonkeyPatch, built: bool, cleaned: bool
) -> None:
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL + "?schema=tenant_b")
    monkeypatch.setenv("DIRECT_URL", "postgresql://writer/litellm")
    monkeypatch.setattr(ProxyExtrasDBManager, "spend_logs_is_partitioned", staticmethod(lambda: False))
    monkeypatch.setattr(ProxyExtrasDBManager, "raise_if_lens_rename_pending", staticmethod(lambda: None))
    monkeypatch.setattr(
        ProxyExtrasDBManager, "raise_if_customer_member_budget_rename_pending", staticmethod(lambda: None)
    )
    events: list[tuple[str, object]] = []

    def build(database_url: str, schema: str, indexes: tuple[RequestLogIndex, ...]) -> bool:
        events.append(("build", (database_url, schema, tuple(item.name for item in indexes))))
        return built

    def drop(database_url: str, schema: str) -> bool:
        events.append(("drop", (database_url, schema)))
        return cleaned

    expected_covering: Final = tuple(
        item.name for item in REQUEST_LOG_INDEXES if item.table == "LiteLLM_DailyUserSpend"
    )
    if built and cleaned:
        ProxyExtrasDBManager._prepare_for_db_push(build=build, drop_redundant=drop)
        assert events == [
            ("build", ("postgresql://writer/litellm", "tenant_b", expected_covering)),
            ("drop", ("postgresql://writer/litellm", "tenant_b")),
        ]
    else:
        with pytest.raises(RuntimeError, match="before prisma db push"):
            ProxyExtrasDBManager._prepare_for_db_push(build=build, drop_redundant=drop)
        expected_events = [("build", ("postgresql://writer/litellm", "tenant_b", expected_covering))]
        if built:
            expected_events.append(("drop", ("postgresql://writer/litellm", "tenant_b")))
        assert events == expected_events
