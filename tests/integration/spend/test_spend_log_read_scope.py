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

import httpx
import psycopg
import pytest
import pytest_asyncio
from fastapi import HTTPException
from integration._support.client import Gateway, delete_key_if_present, eventually, object_value, string_value
from integration._support.database import private_spend_schema, read_rows
from integration._support.prisma_clients import connected_proxy_database
from integration._support.process import owned_proxy_process
from psycopg import sql
from psycopg.types.json import Jsonb
from pydantic import TypeAdapter

from litellm.proxy.auth.authorization import AllRows, OwnedRows, ReadScope
from litellm.proxy.spend_tracking.spend_management_endpoints import (
    _query_spend_log_payload,
    _read_grants,
    _SpendLogWindow,
)
from litellm.proxy.utils import PrismaClient, read_spend_rows
from litellm.repositories import transactions
from litellm.repositories.rows import SpendLogRowsRepository
from litellm.repositories.spend_log_filters import SpendLogFilters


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
async def spend_database() -> AsyncIterator[PrismaClient]:
    with private_spend_schema() as (setup, schema, url):
        _seed_rows(setup, schema, ROWS, "scope-session", datetime(2026, 1, 1, tzinfo=timezone.utc))
        async with connected_proxy_database(url) as database:
            yield database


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
    spend_database: PrismaClient,
    scope: ReadScope,
    user_filter: str | None,
    expected: tuple[str, ...],
    preceding_filters: bool,
) -> None:
    unrestricted, owner, teams = _read_grants(scope)
    filters: Final = SpendLogFilters(
        unrestricted=unrestricted,
        owner=owner,
        teams=teams,
        user=user_filter,
        session_pattern="scope-session" if preceding_filters else None,
        start=datetime(2026, 1, 1, tzinfo=timezone.utc) if preceding_filters else None,
        end=datetime(2026, 1, 2, tzinfo=timezone.utc) if preceding_filters else None,
    )
    logs: Final = SpendLogRowsRepository(spend_database)
    for grouped in (False, True):
        fetch: Final = logs.filtered_log_sessions if grouped else logs.filtered_logs
        result: Final = await fetch(filters, "startTime", False, 20, 0)
        ids: Final = tuple(sorted(row.request_id for row in REQUEST_IDS.validate_python(result)))
        if grouped:
            assert ids == expected[:1]
        else:
            assert ids == expected
        assert await logs.count_filtered_logs(filters, grouped, 20) == len(ids)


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
    spend_database: PrismaClient,
    id_column: Literal["request_id", "litellm_call_id"],
    scope: ReadScope,
    expected: tuple[str, ...],
) -> None:
    result: Final = await _query_spend_log_payload(spend_database, id_column, "foreign", scope, _SpendLogWindow())
    assert tuple(row.request_id for row in REQUEST_IDS.validate_python(result)) == expected


SEEDED_AT: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [AllRows(), OwnedRows("caller", ("first",))])
@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (_SpendLogWindow(start=SEEDED_AT - timedelta(seconds=1)), ("own",)),
        (_SpendLogWindow(start=SEEDED_AT, end=SEEDED_AT), ("own",)),
        (_SpendLogWindow(start=SEEDED_AT + timedelta(microseconds=1)), ()),
        (_SpendLogWindow(end=SEEDED_AT - timedelta(seconds=1)), ()),
    ],
)
async def test_payload_sql_by_call_id_keeps_to_the_window(
    spend_database: PrismaClient, scope: ReadScope, window: _SpendLogWindow, expected: tuple[str, ...]
) -> None:
    result: Final = await _query_spend_log_payload(spend_database, "litellm_call_id", "foreign", scope, window)
    assert tuple(row.request_id for row in REQUEST_IDS.validate_python(result)) == expected


@pytest.mark.asyncio
async def test_session_totals_and_model_names_share_the_organization_filter(spend_database: PrismaClient) -> None:
    await spend_database.writer_db.execute_raw(
        """
        UPDATE "LiteLLM_SpendLogs"
        SET api_key = 'shared', model = request_id, spend = CASE WHEN request_id = 'own' THEN 1 ELSE 10 END,
            organization_id = CASE WHEN request_id = 'own' THEN 'mine' WHEN request_id = 'foreign' THEN 'other' END
        """
    )
    repository: Final = SpendLogRowsRepository(spend_database)
    rows: Final = await repository.session_totals(["scope-session"], ["shared"], 64, 10, ["mine"])
    assert len(rows) == 1
    assert rows[0]["session_total_spend"] == 1
    assert rows[0]["session_total_count"] == 1
    assert rows[0]["session_models"] == ["own"]
    assert not await repository.session_totals(["scope-session"], ["shared"], 64, 10, [])
    all_rows: Final = await repository.session_totals(["scope-session"], ["shared"], 64, 10, None)
    assert all_rows[0]["session_total_count"] == len(ROWS)
    assert all_rows[0]["session_models"] == sorted(row.request_id for row in ROWS)


async def _drop_call_id_indexes(spend_database: PrismaClient) -> None:
    await spend_database.writer_db.execute_raw(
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


async def _plan_without_seq_scans(spend_database: PrismaClient, query: str, params: tuple[object, ...]) -> str:
    async with spend_database.writer_db.tx() as transaction:
        await transaction.execute_raw("SET LOCAL enable_seqscan = off")
        await transaction.execute_raw(f"PREPARE spend_lookup AS {query}")
        arguments: Final = sql.SQL(", ").join(sql.Literal(list(p) if isinstance(p, tuple) else p) for p in params)
        explain: Final = sql.SQL("EXPLAIN (FORMAT JSON) EXECUTE spend_lookup({})").format(arguments)
        return json.dumps(await transaction.query_raw(explain.as_string()))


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
    spend_database: PrismaClient,
    scope: ReadScope,
    id_column: Literal["request_id", "litellm_call_id"],
    lookup_id: str,
    window: _SpendLogWindow,
) -> None:
    await _drop_call_id_indexes(spend_database)
    file: Final = "payload_by_request.sql" if id_column == "request_id" else "payload_by_call.sql"
    directory: Final = Path(__file__).resolve().parents[3] / "litellm/rust/crates/repositories/src/spend_log/queries"
    query: Final = (directory / file).read_text(encoding="utf-8")
    bounds: Final = () if id_column == "request_id" else (window.start, window.end)
    params: Final = (lookup_id, *bounds, *_read_grants(scope))
    plan: Final = await _plan_without_seq_scans(spend_database, query, params)
    assert "Seq Scan" not in plan, plan
    assert "Index Cond" in plan, plan


async def _count_logs(tx: transactions.QueryTransaction) -> int:
    return await SpendLogRowsRepository(tx).count_filtered_logs(SpendLogFilters(unrestricted=True), False, 10)


@pytest.mark.asyncio
async def test_statement_timeout_read_waits_for_a_busy_connection() -> None:
    with private_spend_schema() as (_, _, url):
        async with connected_proxy_database(url, writer_connections=1) as client:
            async with transactions.transaction(client, mode="read"):
                pending: Final = asyncio.create_task(read_spend_rows(client, _count_logs))
                done, _ = await asyncio.wait((pending,), timeout=0.2)
                assert not done
            assert await asyncio.wait_for(pending, timeout=5) == 0


@pytest.mark.asyncio
async def test_spend_reads_cancel_at_the_statement_deadline_and_the_connection_recovers() -> None:
    with private_spend_schema() as (setup, schema, url):
        async with connected_proxy_database(url, writer_connections=1) as client:
            with setup.transaction():
                setup.execute(
                    sql.SQL("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE").format(
                        sql.Identifier(schema, "LiteLLM_SpendLogs")
                    )
                )
                with pytest.raises(HTTPException) as error:
                    await read_spend_rows(client, _count_logs, timeout=timedelta(seconds=1))
                assert error.value.status_code == 503
                assert error.value.detail == {"error": "Spend logs took longer than 1s. Pick a shorter date range"}
            assert await read_spend_rows(client, _count_logs) == 0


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
