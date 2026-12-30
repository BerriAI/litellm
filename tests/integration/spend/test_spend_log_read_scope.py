import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Final, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
import psycopg
import pytest
import pytest_asyncio
from integration._support.client import Gateway, delete_key_if_present, eventually, object_value, string_value
from integration._support.database import read_rows
from integration._support.process import owned_proxy_process
from prisma import Prisma
from psycopg import sql
from psycopg.types.json import Jsonb
from pydantic import TypeAdapter

from litellm.proxy.auth.authorization import AllRows, OwnedRows, ReadScope
from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.spend_tracking.spend_management_endpoints import (
    _SESSION_GROUP_KEY_SQL,
    _count_spend_log_list,
    _spend_log_payload_query,
    _SpendLogIdLookup,
    _SpendLogWindow,
    read_scope_sql,
)
from litellm.proxy.utils import query_raw_within_statement_timeout


@dataclass(frozen=True, slots=True)
class SpendRow:
    request_id: str
    user: str | None
    team_id: str | None
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class RequestId:
    request_id: str


REQUEST_IDS: Final = TypeAdapter(tuple[RequestId, ...])
ROWS: Final = (
    SpendRow("own", "caller", None, "foreign"),
    SpendRow("team-1", "other", "first"),
    SpendRow("team-2", "third", "second"),
    SpendRow("foreign", "other", "outside"),
    SpendRow("ownerless", None, None),
    SpendRow("team-ownerless", None, "first"),
)


def _seed_rows(
    connection: psycopg.Connection,
    schema: str,
    rows: tuple[SpendRow, ...],
    session_id: str,
    started: datetime,
) -> None:
    utc_timestamp: Final = started.astimezone(timezone.utc).replace(tzinfo=None)
    with connection.cursor() as cursor:
        cursor.executemany(
            sql.SQL(
                'INSERT INTO {} (request_id, "user", team_id, litellm_call_id, session_id, '
                '"startTime", "endTime", messages, response, call_type) '
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'acompletion')"
            ).format(sql.Identifier(schema, "LiteLLM_SpendLogs")),
            tuple(
                (
                    row.request_id,
                    row.user,
                    row.team_id,
                    row.call_id,
                    session_id,
                    utc_timestamp,
                    utc_timestamp,
                    Jsonb([{"role": "user", "content": row.request_id + " payload"}]),
                    Jsonb({"id": row.request_id}),
                )
                for row in rows
            ),
        )


def _seed_alias_rows(
    connection: psycopg.Connection,
    rows: tuple[tuple[str, str, str | None, str], ...],
    session_id: str,
    started: datetime,
) -> None:
    utc_timestamp: Final = started.astimezone(timezone.utc).replace(tzinfo=None)
    with connection.cursor() as cursor:
        cursor.executemany(
            sql.SQL(
                'INSERT INTO {} (request_id, api_key, "user", session_id, "startTime", "endTime", '
                "metadata, messages, response, call_type) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'acompletion')"
            ).format(sql.Identifier("public", "LiteLLM_SpendLogs")),
            tuple(
                (
                    request_id,
                    api_key,
                    user_id,
                    session_id,
                    utc_timestamp,
                    utc_timestamp,
                    Jsonb({"user_api_key_alias": key_alias}),
                    Jsonb([{"role": "user", "content": request_id + " payload"}]),
                    Jsonb({"id": request_id}),
                )
                for request_id, api_key, user_id, key_alias in rows
            ),
        )


@pytest_asyncio.fixture(loop_scope="function")
async def spend_database() -> AsyncIterator[Prisma]:
    schema: Final = f"integration_spend_scope_{uuid.uuid4().hex}"
    url: Final = os.environ["DATABASE_URL"]
    parsed: Final = urlsplit(url)
    scoped_url: Final = urlunsplit(
        parsed._replace(query=urlencode({**dict(parse_qsl(parsed.query)), "schema": schema}))
    )
    with psycopg.connect(url, autocommit=True) as setup:
        setup.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            setup.execute(
                sql.SQL('CREATE TABLE {} (LIKE public."LiteLLM_SpendLogs" INCLUDING ALL)').format(
                    sql.Identifier(schema, "LiteLLM_SpendLogs")
                )
            )
            _seed_rows(setup, schema, ROWS, "scope-session", datetime(2026, 1, 1, tzinfo=timezone.utc))
            database: Final = Prisma(datasource={"url": scoped_url})
            await database.connect()
            try:
                yield database
            finally:
                await database.disconnect()
        finally:
            setup.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.asyncio
@pytest.mark.parametrize("preceding_filters", [False, True])
@pytest.mark.parametrize(
    ("scope", "user_filter", "expected"),
    [
        (AllRows(), None, ("foreign", "own", "ownerless", "team-1", "team-2", "team-ownerless")),
        (OwnedRows("caller"), None, ("own",)),
        (OwnedRows(None), None, ()),
        (OwnedRows(None, ("first", "second")), None, ("team-1", "team-2", "team-ownerless")),
        (OwnedRows(None, ("first", "second")), "other", ("team-1",)),
        (OwnedRows("caller", ("first", "second")), None, ("own", "team-1", "team-2", "team-ownerless")),
        (OwnedRows("caller", ("first", "second")), "other", ("team-1",)),
        (OwnedRows("caller", ("first' OR TRUE --",)), None, ("own",)),
        (OwnedRows("caller' OR TRUE --", ("first",)), None, ("team-1", "team-ownerless")),
    ],
)
async def test_ownership_sql_selects_allowed_rows_and_intersects_filters(
    spend_database: Prisma,
    scope: ReadScope,
    user_filter: str | None,
    expected: tuple[str, ...],
    preceding_filters: bool,
) -> None:
    window_params: Final = ("scope-session", "2026-01-01", "2026-01-02") if preceding_filters else ()
    window_sql: Final = (
        'session_id = $1 AND "startTime" >= $2::timestamp AND "startTime" < $3::timestamp AND '
        if preceding_filters
        else ""
    )
    clause, scope_params = read_scope_sql(scope, len(window_params) + 1)
    filter_sql: Final = f' AND "user" = ${len(window_params) + len(scope_params) + 1}' if user_filter else ""
    params: Final = window_params + scope_params + ((user_filter,) if user_filter else ())
    result: Final = await spend_database.query_raw(
        f'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE {window_sql}{clause or "TRUE"}{filter_sql} '
        "ORDER BY request_id",
        *params,
    )
    assert tuple(row.request_id for row in REQUEST_IDS.validate_python(result)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("id_column", "scope", "expected"),
    [
        ("request_id", AllRows(), ("foreign",)),
        ("request_id", OwnedRows("caller"), ()),
        ("litellm_call_id", AllRows(), ("own",)),
        ("litellm_call_id", OwnedRows("caller"), ("own",)),
        ("litellm_call_id", OwnedRows(None), ()),
    ],
)
async def test_payload_sql_filters_foreign_collisions(
    spend_database: Prisma,
    id_column: Literal["request_id", "litellm_call_id"],
    scope: ReadScope,
    expected: tuple[str, ...],
) -> None:
    query, params = _spend_log_payload_query(id_column, "foreign", scope, _SpendLogWindow())
    result: Final = await spend_database.query_raw(query, *params)
    assert tuple(row.request_id for row in REQUEST_IDS.validate_python(result)) == expected


SEEDED_AT: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [AllRows(), OwnedRows("caller", ("first",))])
@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (_SpendLogWindow(start=SEEDED_AT - timedelta(seconds=1)), ("own",)),
        (_SpendLogWindow(start=SEEDED_AT, end=SEEDED_AT), ("own",)),
        (_SpendLogWindow(start=SEEDED_AT + timedelta(seconds=1)), ()),
        (_SpendLogWindow(end=SEEDED_AT - timedelta(seconds=1)), ()),
    ],
)
async def test_payload_sql_by_call_id_keeps_to_the_window(
    spend_database: Prisma, scope: ReadScope, window: _SpendLogWindow, expected: tuple[str, ...]
) -> None:
    query, params = _spend_log_payload_query("litellm_call_id", "foreign", scope, window)
    result: Final = await spend_database.query_raw(query, *params)
    assert tuple(row.request_id for row in REQUEST_IDS.validate_python(result)) == expected


async def _drop_call_id_indexes(spend_database: Prisma) -> None:
    await spend_database.execute_raw(
        """
        DO $$
        DECLARE index_name text;
        BEGIN
            FOR index_name IN
                SELECT indexname FROM pg_indexes
                WHERE schemaname = current_schema()
                AND tablename = 'LiteLLM_SpendLogs'
                AND indexdef LIKE '%litellm_call_id%'
            LOOP
                EXECUTE format('DROP INDEX %I', index_name);
            END LOOP;
        END $$
        """
    )


async def _plan_without_seq_scans(spend_database: Prisma, query: str, params: tuple[object, ...]) -> str:
    async with spend_database.tx() as transaction:
        await transaction.execute_raw("SET LOCAL enable_seqscan = off")
        return json.dumps(await transaction.query_raw(f"EXPLAIN (FORMAT JSON) {query}", *params))


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [AllRows(), OwnedRows("caller", ("first",))])
@pytest.mark.parametrize(
    ("id_column", "lookup_id", "window"),
    [
        ("request_id", "own", _SpendLogWindow()),
        ("litellm_call_id", "foreign", _SpendLogWindow(start=SEEDED_AT)),
    ],
)
async def test_payload_sql_reads_through_an_index_without_the_call_id_index(
    spend_database: Prisma,
    scope: ReadScope,
    id_column: Literal["request_id", "litellm_call_id"],
    lookup_id: str,
    window: _SpendLogWindow,
) -> None:
    await _drop_call_id_indexes(spend_database)
    query, params = _spend_log_payload_query(id_column, lookup_id, scope, window)
    plan: Final = await _plan_without_seq_scans(spend_database, query, params)
    assert "Seq Scan" not in plan, plan
    assert "Index Cond" in plan, plan


@dataclass(frozen=True, slots=True)
class _ReadTarget:
    read_db: PrismaWrapper | Prisma


async def _list_id_lookup(
    spend_database: Prisma, scope: ReadScope, window: _SpendLogWindow
) -> tuple[str, tuple[object, ...], int]:
    scope_clause, scope_params = read_scope_sql(scope, 1)
    list_filter, total = await _count_spend_log_list(
        _ReadTarget(spend_database),
        conditions=(scope_clause,) if scope_clause else (),
        params=scope_params,
        session_status=None,
        group_clause="",
        id_lookup=_SpendLogIdLookup("foreign", window),
    )
    return f'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE {list_filter.where}', list_filter.params, total


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "window", "expected"),
    [
        (AllRows(), _SpendLogWindow(), ("foreign",)),
        (OwnedRows("caller"), _SpendLogWindow(start=SEEDED_AT), ("own",)),
    ],
)
async def test_list_id_lookup_matches_request_id_before_call_id_without_the_call_id_index(
    spend_database: Prisma, scope: ReadScope, window: _SpendLogWindow, expected: tuple[str, ...]
) -> None:
    """"foreign" is one row's request_id and another row's litellm_call_id. The Logs list answers the request it
    names, falls back to the call id only when the caller's scope keeps no such request, and reads through an
    index either way while the call id sits inside the window."""
    await _drop_call_id_indexes(spend_database)
    query, params, total = await _list_id_lookup(spend_database, scope, window)
    result: Final = await spend_database.query_raw(f"{query} ORDER BY request_id", *params)
    assert tuple(row.request_id for row in REQUEST_IDS.validate_python(result)) == expected
    assert total == len(expected)
    plan: Final = await _plan_without_seq_scans(spend_database, query, params)
    assert "Seq Scan" not in plan, plan


@pytest.mark.asyncio
async def test_list_id_lookup_finds_a_call_id_older_than_the_window(spend_database: Prisma) -> None:
    query, params, total = await _list_id_lookup(
        spend_database, OwnedRows("caller"), _SpendLogWindow(start=SEEDED_AT + timedelta(seconds=1))
    )
    result: Final = await spend_database.query_raw(f"{query} ORDER BY request_id", *params)
    assert tuple(row.request_id for row in REQUEST_IDS.validate_python(result)) == ("own",)
    assert total == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("session_status", "expected_total"), [("success", 1), ("failure", 0)])
async def test_list_id_lookup_keeps_the_session_outcome_filter(
    spend_database: Prisma, session_status: str, expected_total: int
) -> None:
    _, total = await _count_spend_log_list(
        _ReadTarget(spend_database),
        conditions=(),
        params=(),
        session_status=session_status,
        group_clause=f"GROUP BY {_SESSION_GROUP_KEY_SQL}",
        id_lookup=_SpendLogIdLookup("own", _SpendLogWindow()),
    )
    assert total == expected_total


@pytest.mark.asyncio
async def test_statement_timeout_read_waits_for_a_busy_connection() -> None:
    parsed: Final = urlsplit(os.environ["DATABASE_URL"])
    one_connection_url: Final = urlunsplit(
        parsed._replace(query=urlencode({**dict(parse_qsl(parsed.query)), "connection_limit": 1, "pool_timeout": 60}))
    )
    database: Final = Prisma(datasource={"url": one_connection_url})
    await database.connect()
    try:
        holder: Final = asyncio.create_task(database.query_raw("SELECT pg_sleep(3)::text AS slept"))
        await asyncio.sleep(0.5)
        rows: Final = await query_raw_within_statement_timeout(
            _ReadTarget(PrismaWrapper(original_prisma=database, iam_token_db_auth=False)), "SELECT 1 AS ready"
        )
        await holder
    finally:
        await database.disconnect()
    assert rows == [{"ready": 1}]


def _delete_session(session_id: str, database_url: str | None = None) -> None:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"]) as connection:
        connection.execute('DELETE FROM "LiteLLM_SpendLogs" WHERE session_id = %s', (session_id,))


def _delete_daily_team_spend(api_key: str, database_url: str) -> None:
    with psycopg.connect(database_url) as connection:
        connection.execute('DELETE FROM "LiteLLM_DailyTeamSpend" WHERE api_key = %s', (api_key,))


@pytest.mark.parametrize(
    ("member_role", "permissions", "team_access"),
    [
        ("admin", [], True),
        ("user", ["/spend/logs"], True),
        ("user", ["/key/info"], False),
        ("user", [], False),
    ],
)
def test_spend_log_routes_preserve_user_and_permitted_team_access(
    gateway: Gateway, member_role: str, permissions: list[str], team_access: bool
) -> None:
    session_id: Final = f"scope-{uuid.uuid4().hex}"
    started: Final = datetime.now(timezone.utc) - timedelta(hours=1)
    with gateway.scenario() as scenario:
        caller: Final = scenario.user(user_role="internal_user")
        other: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(
            members_with_roles=[{"user_id": caller, "role": member_role}],
            team_member_permissions=list(permissions),
        )
        outside_team: Final = scenario.team(
            members_with_roles=[{"user_id": other, "role": "admin"}],
            team_member_permissions=["/spend/logs"],
        )
        key: Final = scenario.key(user_id=caller)
        other_key: Final = scenario.key(user_id=other)
        rows: Final = (
            SpendRow(session_id + "-own", caller, None, session_id + "-foreign"),
            SpendRow(session_id + "-team", other, team),
            SpendRow(session_id + "-foreign", other, outside_team),
            SpendRow(session_id + "-ownerless", None, None),
            SpendRow(session_id + "-outside", other, outside_team),
        )
        scenario.cleanups.callback(_delete_session, session_id)
        with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
            _seed_rows(connection, "public", rows, session_id, started)
        expected: Final = (rows[0].request_id, rows[1].request_id) if team_access else (rows[0].request_id,)
        session: Final = gateway.request("GET", "/spend/logs/session/ui", key=key, params={"session_id": session_id})
        assert session.status_code == 200, session.text
        assert session.json()["total"] == len(expected), session.text
        assert sorted(row["request_id"] for row in session.json()["data"]) == list(expected), session.text
        filters: Final = {
            "session_id": session_id,
            "start_date": (started - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
            "end_date": (started + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
        }
        listed: Final = gateway.request("GET", "/spend/logs/ui", key=key, params=filters)
        assert listed.status_code == 200, listed.text
        assert sorted(row["request_id"] for row in listed.json()["data"]) == list(expected), listed.text
        narrowed: Final = gateway.request("GET", "/spend/logs/ui", key=key, params={**filters, "user_id": other})
        assert narrowed.status_code == (200 if team_access else 403), narrowed.text
        if team_access:
            assert [row["request_id"] for row in narrowed.json()["data"]] == [rows[1].request_id], narrowed.text
        refused: Final = gateway.request("GET", f"/spend/logs/ui/{rows[4].request_id}", key=key)
        assert refused.status_code == 403, refused.text
        for caller_key, expected_id in ((key, rows[0].request_id), (other_key, rows[2].request_id)):
            payload: Final = gateway.request("GET", f"/spend/logs/ui/{rows[2].request_id}", key=caller_key)
            assert payload.status_code == 200, payload.text
            assert payload.json()["messages"] == [{"role": "user", "content": expected_id + " payload"}], payload.text
        admin: Final = gateway.request("GET", f"/spend/logs/ui/{rows[2].request_id}")
        assert admin.status_code == 200, admin.text
        assert admin.json()["messages"] == [{"role": "user", "content": rows[2].request_id + " payload"}], admin.text


def _chat_request_id(gateway: Gateway, model: str, key: str) -> str:
    response: Final = gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "max_tokens": 20, "messages": [{"role": "user", "content": f"scope {uuid.uuid4().hex}"}]},
        key=key,
    )
    assert response.status_code == 200, response.text
    body: Final = TypeAdapter(dict[str, object]).validate_python(response.json())
    return str(body["id"])


def test_spend_log_key_alias_is_exact_includes_deleted_keys_and_preserves_scope(tmp_path: Path) -> None:
    with httpx.Client(base_url="http://127.0.0.1:1", timeout=15, trust_env=False) as source_client:
        source_gateway: Final = Gateway(source_client, "sk-integration-master", "http://127.0.0.1:8190")
        with owned_proxy_process(source_gateway, tmp_path, {}) as owned:
            gateway: Final = owned.gateway
            with gateway.scenario() as scenario:
                assert gateway.database_url is not None
                database_url: Final = gateway.database_url
                owner: Final = scenario.user(user_role="internal_user")
                other_owner: Final = scenario.user(user_role="internal_user")
                key_alias: Final = f"prod-key-{uuid.uuid4().hex}"
                overlapping_key_alias: Final = f"{key_alias}-2"
                deleted_key_alias: Final = f"deleted-key-{uuid.uuid4().hex}"
                cli_session_alias: Final = f"cli-session-{uuid.uuid4().hex}"
                key: Final = scenario.key(user_id=owner, key_alias=key_alias)
                overlapping_key: Final = scenario.key(
                    user_id=other_owner,
                    key_alias=overlapping_key_alias,
                )
                deleted_key_response: Final = gateway.post(
                    "/key/generate",
                    {"key_alias": deleted_key_alias},
                )
                deleted_key: Final = string_value(deleted_key_response["key"])
                scenario.cleanups.callback(delete_key_if_present, gateway, deleted_key)
                request_ids: Final = tuple(f"alias-{uuid.uuid4().hex}" for _ in range(4))
                session_id: Final = f"key-alias-{uuid.uuid4().hex}"
                started: Final = datetime.now(timezone.utc) - timedelta(hours=1)
                scenario.cleanups.callback(_delete_session, session_id, database_url)
                with psycopg.connect(database_url) as connection:
                    _seed_alias_rows(
                        connection,
                        (
                            (request_ids[0], sha256(key.encode()).hexdigest(), owner, key_alias),
                            (
                                request_ids[1],
                                sha256(overlapping_key.encode()).hexdigest(),
                                other_owner,
                                overlapping_key_alias,
                            ),
                            (
                                request_ids[2],
                                sha256(deleted_key.encode()).hexdigest(),
                                other_owner,
                                deleted_key_alias,
                            ),
                            (request_ids[3], cli_session_alias, other_owner, cli_session_alias),
                        ),
                        session_id,
                        started,
                    )
                gateway.post("/key/delete", {"keys": [deleted_key]})
                date_filters: Final = {
                    "start_date": started.strftime("%Y-%m-%d %H:%M:%S"),
                    "end_date": (started + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S"),
                }

                for path in ("/spend/logs/ui", "/spend/logs/v2"):
                    exact: Final = gateway.request(
                        "GET",
                        path,
                        params={**date_filters, "key_alias": key_alias},
                    )
                    assert exact.status_code == 200, exact.text
                    assert exact.json()["total"] == 1, exact.text
                    assert [row["request_id"] for row in exact.json()["data"]] == [request_ids[0]], exact.text

                    deleted: Final = gateway.request(
                        "GET",
                        path,
                        params={**date_filters, "key_alias": deleted_key_alias},
                    )
                    assert deleted.status_code == 200, deleted.text
                    assert deleted.json()["total"] == 1, deleted.text
                    assert [row["request_id"] for row in deleted.json()["data"]] == [request_ids[2]], deleted.text

                    cli_session: Final = gateway.request(
                        "GET",
                        path,
                        params={**date_filters, "key_alias": cli_session_alias},
                    )
                    assert cli_session.status_code == 200, cli_session.text
                    assert cli_session.json()["total"] == 1, cli_session.text
                    assert [row["request_id"] for row in cli_session.json()["data"]] == [request_ids[3]], (
                        cli_session.text
                    )

                    absent: Final = gateway.request(
                        "GET",
                        path,
                        params={**date_filters, "key_alias": f"absent-{uuid.uuid4().hex}"},
                    )
                    assert absent.status_code == 200, absent.text
                    assert absent.json()["total"] == 0, absent.text
                    assert absent.json()["data"] == [], absent.text

                foreign_alias: Final = gateway.request(
                    "GET",
                    "/spend/logs/ui",
                    params={**date_filters, "key_alias": overlapping_key_alias},
                    key=key,
                )
                assert foreign_alias.status_code == 200, foreign_alias.text
                assert foreign_alias.json()["data"] == [], foreign_alias.text


def test_spend_log_project_id_matches_project_keys_includes_deleted_keys_and_preserves_scope(
    tmp_path: Path,
) -> None:
    with httpx.Client(base_url="http://127.0.0.1:1", timeout=15, trust_env=False) as source_client:
        source_gateway: Final = Gateway(source_client, "sk-integration-master", "http://127.0.0.1:8190")
        with owned_proxy_process(source_gateway, tmp_path, {}) as owned:
            gateway: Final = owned.gateway
            with gateway.scenario() as scenario:
                assert gateway.database_url is not None
                database_url: Final = gateway.database_url
                owner: Final = scenario.user(user_role="internal_user")
                other_owner: Final = scenario.user(user_role="internal_user")
                team: Final = scenario.team()
                project: Final = scenario.project(team)
                other_project: Final = scenario.project(team)
                key_alias: Final = f"project-key-{uuid.uuid4().hex}"
                other_key_alias: Final = f"other-project-key-{uuid.uuid4().hex}"
                deleted_key_alias: Final = f"deleted-project-key-{uuid.uuid4().hex}"
                key: Final = scenario.key(user_id=owner, team_id=team, project_id=project, key_alias=key_alias)
                other_key: Final = scenario.key(
                    user_id=other_owner,
                    team_id=team,
                    project_id=other_project,
                    key_alias=other_key_alias,
                )
                deleted_key_response: Final = gateway.post(
                    "/key/generate",
                    {"team_id": team, "project_id": project, "key_alias": deleted_key_alias},
                )
                deleted_key: Final = string_value(deleted_key_response["key"])
                scenario.cleanups.callback(delete_key_if_present, gateway, deleted_key)
                request_ids: Final = tuple(f"project-{uuid.uuid4().hex}" for _ in range(3))
                session_id: Final = f"project-filter-{uuid.uuid4().hex}"
                started: Final = datetime.now(timezone.utc) - timedelta(hours=1)
                scenario.cleanups.callback(_delete_session, session_id, database_url)
                with psycopg.connect(database_url) as connection:
                    _seed_alias_rows(
                        connection,
                        (
                            (request_ids[0], sha256(key.encode()).hexdigest(), owner, key_alias),
                            (request_ids[1], sha256(other_key.encode()).hexdigest(), other_owner, other_key_alias),
                            (request_ids[2], sha256(deleted_key.encode()).hexdigest(), other_owner, deleted_key_alias),
                        ),
                        session_id,
                        started,
                    )
                gateway.post("/key/delete", {"keys": [deleted_key]})
                date_filters: Final = {
                    "start_date": started.strftime("%Y-%m-%d %H:%M:%S"),
                    "end_date": (started + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S"),
                }

                for path in ("/spend/logs/ui", "/spend/logs/v2"):
                    unfiltered: Final = gateway.request("GET", path, params={**date_filters, "session_id": session_id})
                    assert unfiltered.status_code == 200, unfiltered.text
                    assert {row["request_id"] for row in unfiltered.json()["data"]} == set(request_ids), unfiltered.text

                    in_project: Final = gateway.request("GET", path, params={**date_filters, "project_id": project})
                    assert in_project.status_code == 200, in_project.text
                    assert in_project.json()["total"] == 2, in_project.text
                    assert {row["request_id"] for row in in_project.json()["data"]} == {
                        request_ids[0],
                        request_ids[2],
                    }, in_project.text

                    absent: Final = gateway.request(
                        "GET",
                        path,
                        params={**date_filters, "project_id": f"absent-{uuid.uuid4().hex}"},
                    )
                    assert absent.status_code == 200, absent.text
                    assert absent.json()["total"] == 0, absent.text
                    assert absent.json()["data"] == [], absent.text

                    scoped: Final = gateway.request(
                        "GET",
                        path,
                        params={**date_filters, "project_id": project},
                        key=key,
                    )
                    assert scoped.status_code == 200, scoped.text
                    assert [row["request_id"] for row in scoped.json()["data"]] == [request_ids[0]], scoped.text

                grouped: Final = gateway.request(
                    "GET",
                    "/spend/logs/ui",
                    params={**date_filters, "group_by_session": "true", "project_id": project},
                )
                assert grouped.status_code == 200, grouped.text
                assert grouped.json()["total"] == 2, grouped.text
                assert {row["request_id"] for row in grouped.json()["data"]} == {request_ids[0], request_ids[2]}, (
                    grouped.text
                )

                deleted_token: Final = sha256(deleted_key.encode()).hexdigest()
                scenario.cleanups.callback(_delete_daily_team_spend, deleted_token, database_url)
                with psycopg.connect(database_url) as connection:
                    connection.execute(
                        'UPDATE "LiteLLM_SpendLogs" SET team_id = %s WHERE session_id = %s', (team, session_id)
                    )
                    connection.execute(
                        'INSERT INTO "LiteLLM_DailyTeamSpend" (id, team_id, date, api_key, updated_at) '
                        "VALUES (gen_random_uuid()::text, %s, %s, %s, now())",
                        (team, f"{started.astimezone(timezone.utc):%Y-%m-%d}", deleted_token),
                    )
                team_admin_key: Final = scenario.key(user_id=scenario.member(team, role="admin"))
                for team_project, expected in (
                    (project, {request_ids[0], request_ids[2]}),
                    (other_project, {request_ids[1]}),
                ):
                    team_view: Final = gateway.request(
                        "GET",
                        "/spend/logs/v2",
                        params={**date_filters, "team_id": team, "project_id": team_project},
                        key=team_admin_key,
                    )
                    assert team_view.status_code == 200, team_view.text
                    assert team_view.json()["total"] == len(expected), team_view.text
                    assert {row["request_id"] for row in team_view.json()["data"]} == expected, team_view.text


def _legacy_spend_rows(gateway: Gateway, key: str, params: dict[str, str]) -> list[dict[str, object]]:
    response: Final = gateway.request("GET", "/spend/logs", key=key, params=params)
    assert response.status_code == 200, response.text
    return TypeAdapter(list[dict[str, object]]).validate_python(response.json())


def _legacy_spend_status(gateway: Gateway, key: str, params: dict[str, str]) -> int:
    return gateway.request("GET", "/spend/logs", key=key, params=params).status_code


def test_legacy_spend_logs_refuse_internal_user_filters_outside_their_own_user(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        user_a: Final = scenario.user(user_role="internal_user")
        user_b: Final = scenario.user(user_role="internal_user")
        key_a: Final = scenario.key(user_id=user_a, models=[model])
        key_b: Final = scenario.key(user_id=user_b, models=[model])
        request_a: Final = _chat_request_id(gateway, model, key_a)
        request_b: Final = _chat_request_id(gateway, model, key_b)
        for request_id in (request_a, request_b):
            eventually(
                lambda request_id=request_id: read_rows(
                    'SELECT request_id, "user" FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (request_id,)
                ),
                lambda rows: len(rows) == 1,
                seconds=70,
            )

        filtered: Final = _legacy_spend_rows(gateway, key_a, {"user_id": user_a})
        assert {string_value(object_value(row)["request_id"]) for row in filtered} == {request_a}, filtered
        hashed_key_b: Final = sha256(key_b.encode()).hexdigest()
        for foreign_filter in ({"user_id": user_b}, {"api_key": key_b}, {"api_key": hashed_key_b}):
            assert _legacy_spend_status(gateway, key_a, foreign_filter) == 403, foreign_filter

        by_request: Final = _legacy_spend_rows(gateway, key_a, {"request_id": request_b})
        assert by_request == [], by_request

        now: Final = datetime.now(timezone.utc)
        window: Final = {
            "start_date": (now - timedelta(days=1)).strftime("%Y-%m-%d"),
            "end_date": (now + timedelta(days=1)).strftime("%Y-%m-%d"),
        }
        summarized: Final = _legacy_spend_rows(gateway, key_a, {**window, "summarize": "true"})
        assert user_b not in {name for row in summarized for name in object_value(object_value(row)["users"])}, (
            summarized
        )
        assert sum(float(str(object_value(row)["spend"])) for row in summarized) == pytest.approx(0.06), summarized
        unsummarized: Final = _legacy_spend_rows(gateway, key_a, {**window, "summarize": "false"})
        assert unsummarized != [], unsummarized
        assert {string_value(object_value(row)["user"]) for row in unsummarized} == {user_a}, unsummarized

        master: Final = _legacy_spend_rows(gateway, gateway.key, {"user_id": user_b, "request_id": request_b})
        assert [string_value(object_value(row)["request_id"]) for row in master] == [request_b], master
        for api_key in (key_b, hashed_key_b):
            admin_by_key = _legacy_spend_rows(gateway, gateway.key, {"api_key": api_key})
            assert [
                (string_value(object_value(row)["request_id"]), object_value(row)["user"]) for row in admin_by_key
            ] == [(request_b, user_b)], admin_by_key
        assert _legacy_spend_status(gateway, key_a, {**window, "summarize": "true", "api_key": key_b}) == 403
        admin_summarized: Final = _legacy_spend_rows(
            gateway, gateway.key, {**window, "summarize": "true", "api_key": key_b}
        )
        assert sum(float(str(object_value(row)["spend"])) for row in admin_summarized) == pytest.approx(0.06), (
            admin_summarized
        )
        admin_users: Final = {
            name: float(str(spend))
            for row in admin_summarized
            for name, spend in object_value(object_value(row)["users"]).items()
        }
        assert admin_users == pytest.approx({user_b: 0.06}), admin_summarized
