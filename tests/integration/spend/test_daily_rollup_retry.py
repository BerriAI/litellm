import json
import os
import uuid
from collections.abc import Iterable
from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import sha256
from typing import Final

import psycopg
import pytest
from integration._support.agent_database import migrated_database
from integration._support.client import Gateway, delete_key_if_present, eventually, string_value
from integration._support.database import private_schema, read_rows, refusing_connections
from integration._support.database_relay import dropped_connection_relay, plaintext_database_url
from integration._support.prisma_clients import connected_proxy_database
from integration._support.wire import Reply, Request, wire_server
from psycopg import sql

from litellm.proxy.db.model_usage_rollup import ModelUsageKey, ModelUsageTransaction
from litellm.proxy.db.spend_log_tool_index import ToolUsageTransaction
from litellm.proxy.utils import PrismaClient, ProxyLogging, ProxyUpdateSpend, UserApiKeyCache, update_spend_logs_job
from litellm.repositories.transactions import QueryFailure

ROLLUP_TIME: Final = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
ROLLUP_DAY: Final = ROLLUP_TIME.date().isoformat()


def _queue_rollups(client: PrismaClient, monkeypatch: pytest.MonkeyPatch, request_id: str) -> None:
    tool: Final = ToolUsageTransaction(request_id, ROLLUP_DAY, ROLLUP_TIME, ("tool",), 0.25, 7)
    monkeypatch.setattr(client, "tool_usage_transactions", [tool])
    monkeypatch.setattr(client, "model_usage_transactions", [_model_increment()])


def _model_increment() -> ModelUsageTransaction:
    return ModelUsageTransaction(ModelUsageKey(ROLLUP_DAY, "group", "model", "provider", "task"), 0.25, 4, 3, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("state", "retry"), [("40001", True), ("40P01", True), ("57P01", False), ("23514", False)])
async def test_end_user_spend_retries_the_whole_charge_only_for_rolled_back_conflicts(state: str, retry: bool) -> None:
    with private_schema("LiteLLM_EndUserTable") as (db, schema, url):
        db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        db.execute("""INSERT INTO "LiteLLM_EndUserTable" (user_id, spend, blocked) VALUES ('first', 2.0, false)""")
        db.execute("CREATE SEQUENCE charge_attempts")
        db.execute(
            sql.SQL(
                "CREATE FUNCTION refuse_once() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN IF nextval('charge_attempts') = 1 THEN "
                "RAISE EXCEPTION 'charge refused' USING ERRCODE = {}; END IF; RETURN NEW; END $$"
            ).format(sql.Literal(state))
        )
        db.execute(
            """CREATE TRIGGER refuse AFTER INSERT ON "LiteLLM_EndUserTable"
            FOR EACH ROW WHEN (NEW.user_id = 'second') EXECUTE FUNCTION refuse_once()"""
        )
        async with connected_proxy_database(url) as client:
            with nullcontext() if retry else pytest.raises(QueryFailure):
                await ProxyUpdateSpend.update_end_user_spend(
                    n_retry_times=1,
                    prisma_client=client,
                    proxy_logging_obj=ProxyLogging(UserApiKeyCache()),
                    end_user_list_transactions={"first": 0.25, "second": 0.5},
                )
        assert db.execute("SELECT last_value, is_called FROM charge_attempts").fetchone() == (2 if retry else 1, True)
        expected: Final = [("first", 2.25), ("second", 0.5)] if retry else [("first", 2.0)]
        assert db.execute('SELECT user_id, spend FROM "LiteLLM_EndUserTable" ORDER BY user_id').fetchall() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("state", "recover"), [("40P01", True), ("40001", True), ("23514", False), ("55000", False)])
async def test_rollup_flush_replays_aborted_increments_once_and_leaves_rejected_rows_out(
    monkeypatch: pytest.MonkeyPatch, state: str, recover: bool
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "false")
    request_id: Final = uuid.uuid4().hex
    logging: Final = ProxyLogging(UserApiKeyCache())
    tables: Final = ("LiteLLM_DailyToolSpend", "LiteLLM_DailyModelUsage")
    with private_schema("LiteLLM_SpendLogToolIndex", *tables) as (db, schema, url):
        db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        db.execute("CREATE SEQUENCE rollup_attempts")
        db.execute(
            sql.SQL(
                "CREATE FUNCTION refuse_rollup() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN PERFORM nextval('rollup_attempts'); "
                "RAISE EXCEPTION 'rollup refused' USING ERRCODE = {}; END $$"
            ).format(sql.Literal(state))
        )
        for table in tables:
            db.execute(
                sql.SQL(
                    "CREATE TRIGGER refuse BEFORE INSERT ON {} FOR EACH ROW EXECUTE FUNCTION refuse_rollup()"
                ).format(sql.Identifier(table))
            )
        async with connected_proxy_database(url) as client:
            _queue_rollups(client, monkeypatch, request_id)
            await update_spend_logs_job(client, None, logging)
            assert db.execute("SELECT last_value FROM rollup_attempts").fetchall() == [(2,)]
            assert db.execute('SELECT request_id FROM "LiteLLM_SpendLogToolIndex"').fetchall() == [(request_id,)]
            assert db.execute('SELECT spend FROM "LiteLLM_DailyToolSpend"').fetchall() == []
            assert db.execute('SELECT spend FROM "LiteLLM_DailyModelUsage"').fetchall() == []
            db.execute("DROP FUNCTION refuse_rollup() CASCADE")
            await update_spend_logs_job(client, None, logging)
            await update_spend_logs_job(client, None, logging)
            expected: Final = [(1, 0.25)] if recover else []
            assert db.execute('SELECT request_count, spend FROM "LiteLLM_DailyToolSpend"').fetchall() == expected
            assert db.execute('SELECT request_count, spend FROM "LiteLLM_DailyModelUsage"').fetchall() == expected
            assert db.execute('SELECT request_id FROM "LiteLLM_SpendLogToolIndex"').fetchall() == [(request_id,)]


@pytest.mark.asyncio
async def test_a_committed_model_increment_is_not_repeated_after_the_reply_is_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "false")
    logging: Final = ProxyLogging(UserApiKeyCache())
    with (
        private_schema("LiteLLM_DailyModelUsage") as (db, schema, url),
        dropped_connection_relay(plaintext_database_url(url), b"COMMIT\x00", on_reply=True) as (relay, writer),
    ):
        db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        async with connected_proxy_database(writer) as client:
            monkeypatch.setattr(client, "model_usage_transactions", [_model_increment()])
            relay.arm_once()
            await update_spend_logs_job(client, None, logging)
            assert relay.dropped.is_set()
            await update_spend_logs_job(client, None, logging)
            assert db.execute('SELECT request_count, spend FROM "LiteLLM_DailyModelUsage"').fetchall() == [(1, 0.25)]


@pytest.mark.asyncio
async def test_rollups_survive_a_database_refusing_all_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    from prisma.errors import PrismaError

    from litellm.rust_bridge._rust import RustDatabaseFailure

    monkeypatch.setenv("LITELLM_RUST", "false")
    admin: Final = os.environ["DATABASE_URL"]
    logging: Final = ProxyLogging(UserApiKeyCache())
    with migrated_database() as url:
        async with connected_proxy_database(url) as client:
            _queue_rollups(client, monkeypatch, uuid.uuid4().hex)
            with refusing_connections(url, admin_url=admin):
                with pytest.raises((PrismaError, RustDatabaseFailure)):
                    await update_spend_logs_job(client, None, logging)
            await update_spend_logs_job(client, None, logging)
        with psycopg.connect(url) as db:
            assert db.execute('SELECT request_count, spend FROM "LiteLLM_DailyToolSpend"').fetchall() == [(1, 0.25)]
            assert db.execute('SELECT request_count, spend FROM "LiteLLM_DailyModelUsage"').fetchall() == [(1, 0.25)]


def _execute(statements: Iterable[sql.Composable]) -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        for statement in statements:
            connection.execute(statement)


def _install_daily_user_rollup_fault(user_id: str) -> str:
    suffix: Final = f"fault-{uuid.uuid4().hex}"
    sequence: Final = sql.Identifier(f"{suffix}_attempts")
    function: Final = sql.Identifier(suffix)
    _execute(
        (
            sql.SQL("CREATE SEQUENCE {}").format(sequence),
            sql.SQL("GRANT USAGE ON SEQUENCE {} TO PUBLIC").format(sequence),
            sql.SQL(
                "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS $fault$ "
                "BEGIN PERFORM nextval({}); "
                "RAISE EXCEPTION 'synthetic daily rollup outage' USING ERRCODE = '55P03'; "
                "END $fault$"
            ).format(function, sql.Literal(f"{suffix}_attempts")),
            sql.SQL(
                'CREATE TRIGGER {} BEFORE INSERT ON "LiteLLM_DailyUserSpend" '
                "FOR EACH ROW WHEN (NEW.user_id = {}) EXECUTE FUNCTION {}()"
            ).format(sql.Identifier(suffix), sql.Literal(user_id), function),
        )
    )
    return suffix


def _lift_daily_user_rollup_fault(suffix: str) -> None:
    _execute(
        (
            sql.SQL('DROP TRIGGER IF EXISTS {} ON "LiteLLM_DailyUserSpend"').format(sql.Identifier(suffix)),
            sql.SQL("DROP FUNCTION IF EXISTS {}()").format(sql.Identifier(suffix)),
            sql.SQL("DROP SEQUENCE IF EXISTS {}").format(sql.Identifier(f"{suffix}_attempts")),
        )
    )


def _rollup_attempts(suffix: str) -> int:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        row: Final = connection.execute(
            sql.SQL("SELECT CASE WHEN is_called THEN last_value ELSE 0 END FROM {}").format(
                sql.Identifier(f"{suffix}_attempts")
            )
        ).fetchone()
    assert row is not None
    return int(row[0])


@pytest.mark.covers("spend.daily_rollup.failed_user_commit_is_retried_until_report_and_daily_activity_agree")
def test_failed_daily_user_rollup_commit_is_retried_so_spend_report_and_daily_activity_agree(
    gateway: Gateway,
) -> None:
    def provider(request: Request) -> Reply:
        assert request.method == "POST" and request.target == "/v1/chat/completions"
        return Reply(
            body=json.dumps(
                {
                    "id": "chatcmpl-" + uuid.uuid4().hex,
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "synthetic rollup answer"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40},
                }
            ).encode()
        )

    with wire_server(provider) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            api_base=wire.url + "/v1", input_cost_per_token=0.001, output_cost_per_token=0.002, num_retries=0
        )
        user: Final = scenario.user()
        key: Final = string_value(gateway.post("/key/generate", {"user_id": user, "models": [model]})["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, key)
        digest: Final = sha256(key.encode()).hexdigest()
        suffix: Final = _install_daily_user_rollup_fault(user)
        scenario.cleanups.callback(_lift_daily_user_rollup_fault, suffix)
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "rollup retry control"}]},
            key=key,
        )
        assert response.status_code == 200, response.text
        assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(20 * 0.001 + 20 * 0.002)
        body: Final = response.json()
        spend_rows: Final = eventually(
            lambda: read_rows(
                'SELECT spend, DATE("startTime")::text AS day, model FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
                (body["id"],),
            ),
            lambda values: len(values) == 1,
            seconds=70,
        )
        assert float(spend_rows[0]["spend"]) == pytest.approx(0.06)
        day: Final = string_value(spend_rows[0]["day"])
        stored_model: Final = string_value(spend_rows[0]["model"])
        eventually(lambda: _rollup_attempts(suffix), lambda attempts: attempts >= 1, seconds=70)
        _lift_daily_user_rollup_fault(suffix)
        activity: Final = eventually(
            lambda: gateway.request(
                "GET",
                "/user/daily/activity/aggregated",
                params={"start_date": day, "end_date": day, "api_key": digest},
            ),
            lambda polled: (
                polled.status_code == 200
                and len(polled.json().get("results", ())) > 0
                and polled.json()["results"][0]["breakdown"]["api_keys"]
                .get(digest, {})
                .get("metrics", {})
                .get("spend", 0)
                == pytest.approx(0.06)
            ),
            seconds=90,
        )
        assert activity.status_code == 200, activity.text
        metrics: Final = activity.json()["results"][0]["breakdown"]["api_keys"][digest]["metrics"]
        assert metrics == {
            "spend": pytest.approx(0.06),
            "customer_margin_spend": 0.0,
            "cache_cost": 0.0,
            "priced_cache_tokens": 0,
            "flat_cost": pytest.approx(0.0),
            "ptu_hours": pytest.approx(0.0),
            "prompt_tokens": 20,
            "completion_tokens": 20,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "compression_saved_tokens": 0,
            "compression_savings_spend": pytest.approx(0.0),
            "prompt_caching_savings_spend": pytest.approx(0.0),
            "gateway_injected_caching_savings_spend": pytest.approx(0.0),
            "autorouter_savings_spend": pytest.approx(0.0),
            "guardrail_spend": pytest.approx(0.0),
            "total_tokens": 40,
            "successful_requests": 1,
            "failed_requests": 0,
            "api_requests": 1,
            "total_response_time_ms": metrics["total_response_time_ms"],
            "timed_requests": metrics["timed_requests"],
        }
        report: Final = gateway.request(
            "GET",
            "/global/spend/report",
            params={"start_date": day, "end_date": day, "api_key": digest},
        )
        assert report.status_code == 200, report.text
        assert report.json() == [
            {
                "api_key": digest,
                "total_cost": pytest.approx(0.06),
                "total_input_tokens": 20,
                "total_output_tokens": 20,
                "model_details": [
                    {
                        "model": stored_model,
                        "total_cost": pytest.approx(0.06),
                        "total_input_tokens": 20,
                        "total_output_tokens": 20,
                    }
                ],
            }
        ]
        assert metrics["spend"] == pytest.approx(report.json()[0]["total_cost"])
