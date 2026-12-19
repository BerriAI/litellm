import contextlib
import asyncio
import json
import os
import uuid
import subprocess
import sys
import time
from collections.abc import Awaitable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import psycopg
from psycopg import sql
import pytest
import litellm

from litellm.accounting.application import apply_deliveries
from litellm.caching.dual_cache import DualCache
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.constants import BILLED_RETRY_ATTEMPT_METADATA_KEY, INTERNAL_CALL_ORIGIN_METADATA_KEY
from litellm.proxy.spend_tracking.spend_tracking_utils import spend_log_row_with_retained_metadata
from litellm.proxy import proxy_server
from litellm.proxy._types import SpendLogsMetadataFields, UserAPIKeyAuth
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.model_usage_rollup import flush_model_usage_transactions
from litellm.proxy.guardrails.usage_tracking import PendingRollups, process_spend_logs_guardrail_usage
from litellm.proxy.utils import PrismaClient
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters.types import (
    end_user_counter,
    key_counter,
    model_access_group_counter,
    org_counter,
    project_counter,
    tag_counter,
    team_member_counter,
)
from litellm.proxy.hooks.model_budget_shared_windows import DatabaseSharedWindows
from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter
from litellm.repositories.accounting_delivery_repository import AccountingDeliveryRepository, DeliveryProjection
from litellm.repositories.database import Database
from litellm.repositories.spend_logs_repository import SpendLogsRepository
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.utils import ModelResponse, Usage
from tests.integration._support.database import scratch_database

_ROOT: Final = Path(__file__).resolve().parents[3]
_NOW: Final = datetime(2026, 11, 2, tzinfo=timezone.utc)
_ENTITY_TABLES: Final = (
    "LiteLLM_VerificationToken",
    "LiteLLM_UserTable",
    "LiteLLM_TeamTable",
    "LiteLLM_TeamMembership",
    "LiteLLM_OrganizationTable",
    "LiteLLM_OrganizationMembership",
    "LiteLLM_EndUserTable",
    "LiteLLM_AgentsTable",
    "LiteLLM_TagTable",
    "LiteLLM_ProjectTable",
    "LiteLLM_ModelAccessGroupBudgetTable",
)
_DAILY_TABLES: Final = (
    "LiteLLM_DailyUserSpend",
    "LiteLLM_DailyTeamSpend",
    "LiteLLM_DailyOrganizationSpend",
    "LiteLLM_DailyEndUserSpend",
    "LiteLLM_DailyAgentSpend",
    "LiteLLM_DailyTagSpend",
    "LiteLLM_DailyModelUsage",
    "LiteLLM_DailyGuardrailUsageUnits",
    "LiteLLM_BudgetWindowSpend",
)


@pytest.mark.parametrize("batch_size,row_count,transactions,distinct_models", [(None, 251, 1, False), (None, 1001, 3, False), ("200", 251, 2, False), ("3001", 3001, 1, True)])
@pytest.mark.asyncio
async def test_worker_drains_a_backlog_in_one_run_one_configured_batch_per_transaction(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, batch_size: str | None, row_count: int, transactions: int, distinct_models: bool
):
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    if batch_size is None:
        monkeypatch.delenv("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", raising=False)
    else:
        monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", batch_size)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    writer = DBSpendUpdateWriter()
    await client.db.connect()
    try:
        assert await _retrieve_batch(writer, 0.25)
        stored = await client.writer_db.query_raw('SELECT to_jsonb(s) AS row FROM "LiteLLM_SpendLogs" s')
        delivery = (await client.writer_db.query_raw('SELECT accounting_payload FROM "LiteLLM_SpendLogDelivery"'))[0]["accounting_payload"]
        assert await SpendLogsRepository(client).insert_with_deliveries(tuple(
            {**stored[0]["row"], "request_id": f"backlog-{index:05}", "model": f"backlog-model-{index}" if distinct_models else stored[0]["row"]["model"], "accounting_payload": {**delivery, "request_id": f"backlog-{index:05}", "model": f"backlog-model-{index}" if distinct_models else delivery["model"]}} for index in range(row_count - 1)
        )) == row_count - 1
        started = time.monotonic()
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        print(f"Ledger backlog queued={row_count} seconds={time.monotonic() - started:.3f}")
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery" WHERE state=\'applied\'').fetchone() == (row_count,)
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery" WHERE state=\'pending\'').fetchone() == (0,)
            assert connection.execute('SELECT COUNT(DISTINCT applied_at) FROM "LiteLLM_SpendLogDelivery"').fetchone() == (transactions,)
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (row_count * 0.25,)
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_DailyUserSpend"').fetchone() == (row_count if distinct_models else 1,)
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
async def test_worker_removes_more_expired_receipts_than_one_cleanup_batch_in_one_run(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", "100")
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute(
            'INSERT INTO "LiteLLM_SpendLogDelivery" '
            "(delivery_id, request_id, accounting_payload, is_batch, state, applied_at) "
            "SELECT 'expired-' || n, 'expired-' || n, '{}'::jsonb, false, 'applied', "
            "CURRENT_TIMESTAMP - INTERVAL '2 days' FROM generate_series(1, 501) AS n"
        )
    await client.db.connect()
    try:
        await flush_accounting_deliveries(DBSpendUpdateWriter(), client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery"').fetchone() == (0,)
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
async def test_worker_checks_storage_and_repeats_delay_alerts_once_per_interval(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    from litellm.accounting.worker import flush_accounting_deliveries

    class _Alerts:
        def __init__(self) -> None:
            self.messages: list[str] = []  # mutable-ok: alert sink the worker appends to

        async def alerting_handler(self, message: str, level: str, alert_type: object) -> None:
            self.messages.append(message)

    class _Clock:
        def __init__(self) -> None:
            self.now = 0.0

        def __call__(self) -> float:
            return self.now

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_ALERT_BYTES", "1")
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute(
            'INSERT INTO "LiteLLM_SpendLogDelivery" '
            "(delivery_id, request_id, accounting_payload, is_batch, attempts, created_at, next_attempt_at) "
            "VALUES ('stuck', 'stuck', '{}'::jsonb, false, 1, CURRENT_TIMESTAMP - INTERVAL '1 hour', "
            "CURRENT_TIMESTAMP + INTERVAL '1 hour')"
        )
    client: Final = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    clock: Final = _Clock()
    writer: Final = DBSpendUpdateWriter(accounting_clock=clock)
    alerts: Final = _Alerts()
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_CHECK_INTERVAL_SECONDS", "100")

    async def flush_at(moment: float) -> tuple[str, ...]:
        clock.now = moment
        before: Final = len(alerts.messages)
        await flush_accounting_deliveries(writer, client, alerts)
        return tuple(message.split(",")[0] for message in alerts.messages[before:])

    await client.db.connect()
    try:
        first: Final = await flush_at(0.0)
        with psycopg.connect(parity_database, autocommit=True) as connection:
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch, state) '
                "VALUES ('batch', 'batch', '{}'::jsonb, true, 'applied')"
            )
        within: Final = (await flush_at(10.0), await flush_at(99.0))
        after: Final = await flush_at(100.0)
    finally:
        await client.db.disconnect()

    delayed: Final = "Accounting deliveries are delayed. Pending=1"
    assert first == ("Accounting delivery storage requires review. Retained batches=0", delayed)
    assert within == ((), ())
    assert after == ("Accounting delivery storage requires review. Retained batches=1", delayed)


@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize("exclude_messages", [False, True])
@pytest.mark.asyncio
async def test_registered_proxy_callbacks_charge_model_windows_before_persisting_spend(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, ledger: bool, exclude_messages: bool
):
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.utils import Rules, function_setup

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setenv("LITELLM_COLLECTOR_ENABLED", "false")
    for name in ("callbacks", "input_callback", "success_callback", "failure_callback", "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr(litellm, "standard_logging_payload_excluded_fields", ["messages"] if exclude_messages else [])
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": ledger})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    client.model_usage_transactions = []
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    writer = DBSpendUpdateWriter()
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "db_spend_update_writer", writer)
    limiter = PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=DualCache(), clock=lambda: _NOW.timestamp(),
        shared_windows=DatabaseSharedWindows(prisma_client_source=lambda: client),
    )
    monkeypatch.setattr(proxy_server, "model_max_budget_limiter", limiter)
    litellm.logging_callback_manager.add_litellm_callback(limiter)
    proxy_server.cost_tracking()
    logging, _ = function_setup("acompletion", Rules(), _NOW, model="ledger-test", messages=[], litellm_call_id="registered-window")
    logging.update_environment_variables(
        optional_params={}, custom_llm_provider="openai",
        litellm_params={"metadata": {"user_api_key": "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683", "user_api_key_model_max_budget": {
            "ledger-test": {"max_budget": 100, "budget_duration": "1d"}
        }}},
    )
    logging.model_call_details["response_cost"] = 0.25
    response = ModelResponse(id="registered-window", model="ledger-test", usage=Usage(prompt_tokens=10, completion_tokens=5))
    await client.db.connect()
    try:
        await logging.async_success_handler(response, _NOW, _NOW, standard_logging_object={
            "model": "ledger-test", "model_group": "ledger-test", "response_cost": 0.25,
            "metadata": {"user_api_key_hash": "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683"},
            "model_map_information": {}, "hidden_params": {}, "request_tags": [],
        })
        await drain_logging_tasks()
        await SpendLogsRepository(client).insert_with_deliveries(tuple(client.spend_log_transactions))
        if ledger:
            await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        await writer._commit_spend_updates_to_db_without_redis_buffer(client, 0, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT spend FROM "LiteLLM_BudgetWindowSpend" WHERE entity_type=\'model_max_budget\'').fetchall() == [(0.25,)]
            assert connection.execute('SELECT spend FROM "LiteLLM_SpendLogs"').fetchall() == [(0.25,)]
    finally:
        await client.db.disconnect()


@pytest.fixture(scope="module")
def ledger_schema() -> str:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "prisma",
            "migrate",
            "diff",
            "--from-empty",
            "--to-schema-datamodel",
            str(_ROOT / "litellm/schema.prisma"),
            "--script",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=_ROOT,
    ).stdout


@pytest.fixture
def parity_database(ledger_schema: str) -> Iterator[str]:
    with scratch_database("spendlogs_parity") as url, psycopg.connect(url, autocommit=True) as connection:
        connection.execute(ledger_schema)
        connection.execute(
            "INSERT INTO \"LiteLLM_BudgetTable\" (budget_id, created_by, updated_by) VALUES ('budget', 'test', 'test')"
        )
        connection.execute("INSERT INTO \"LiteLLM_UserTable\" (user_id) VALUES ('user')")
        connection.execute("INSERT INTO \"LiteLLM_TeamTable\" (team_id) VALUES ('team')")
        connection.execute(
            'INSERT INTO "LiteLLM_OrganizationTable" '
            "(organization_id, organization_alias, budget_id, created_by, updated_by) "
            "VALUES ('org', 'org', 'budget', 'test', 'test')"
        )
        connection.execute("INSERT INTO \"LiteLLM_TeamMembership\" (team_id, user_id) VALUES ('team', 'user')")
        connection.execute(
            "INSERT INTO \"LiteLLM_OrganizationMembership\" (organization_id, user_id) VALUES ('org', 'user')"
        )
        connection.execute("INSERT INTO \"LiteLLM_VerificationToken\" (token) VALUES ('2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683')")
        connection.execute("INSERT INTO \"LiteLLM_EndUserTable\" (user_id) VALUES ('end-user')")
        connection.execute(
            'INSERT INTO "LiteLLM_AgentsTable" '
            "(agent_id, agent_name, agent_card_params, created_by, updated_by) "
            "VALUES ('agent', 'agent', '{}', 'test', 'test')"
        )
        connection.execute(
            'INSERT INTO "LiteLLM_ProjectTable" (project_id, created_by, updated_by) '
            "VALUES ('project', 'test', 'test')"
        )
        connection.execute("INSERT INTO \"LiteLLM_TagTable\" (tag_name) VALUES ('tag')")
        connection.execute("INSERT INTO \"LiteLLM_ModelAccessGroupBudgetTable\" (access_group_name) VALUES ('group')")
        yield url


def _snapshot(url: str) -> dict[str, list[object]]:
    with psycopg.connect(url) as connection:
        return {
            table: [
                row[0]
                for row in connection.execute(
                    sql.SQL(
                        "SELECT to_jsonb(t) - 'id' - 'created_at' - 'updated_at' - 'request_id' - 'last_active' FROM {} t "
                        "ORDER BY (to_jsonb(t) - 'id' - 'created_at' - 'updated_at' - 'request_id' - 'last_active')::text"
                    ).format(sql.Identifier(table))
                ).fetchall()
            ]
            for table in (*_ENTITY_TABLES, *_DAILY_TABLES)
        }


def _reset(url: str) -> None:
    with psycopg.connect(url, autocommit=True) as connection:
        for table in _ENTITY_TABLES:
            connection.execute(sql.SQL("UPDATE {} SET spend=0").format(sql.Identifier(table)))
        for table in (*_DAILY_TABLES, "LiteLLM_SpendLogs", "LiteLLM_SpendLogDelivery"):
            connection.execute(sql.SQL("TRUNCATE {}").format(sql.Identifier(table)))
        connection.execute('UPDATE "LiteLLM_VerificationToken" SET total_spend=0')
        connection.execute('UPDATE "LiteLLM_TeamMembership" SET total_spend=0')


async def _assert_legacy_database_parity(
    parity_database: str,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    origin: str | None,
    cost: float,
    retention: str,
    reset_kind: str | None = None,
    correction_order: str | None = None,
    toggle_after_capture: bool = False,
    fallback_narrowing: bool = False,
    failing_table: str | None = None,
    organization_id: str | None = "org",
    export_url: str | None = None,
    export_failure: bool = False,
):
    monkeypatch.setitem(
        litellm.model_cost,
        "ledger-test",
        {
            "input_cost_per_token": 0.002,
            "output_cost_per_token": 0.004,
            "cache_read_input_token_cost": 0.0005,
            "cache_creation_input_token_cost": 0.003,
            "litellm_provider": "openai",
            "mode": "chat",
            "max_tokens": 4096,
        },
    )
    if fallback_narrowing:
        monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[{
            "model_name": "ledger-test",
            "litellm_params": {"model": "openai/ledger-test", "api_key": "test"},
            "model_info": {"id": "deployment", "access_groups": ["group"]},
        }]))
        with psycopg.connect(parity_database, autocommit=True) as connection:
            connection.execute(
                "INSERT INTO \"LiteLLM_ModelAccessGroupBudgetTable\" (access_group_name) VALUES ('unserved-group')"
            )
    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    client.model_usage_transactions = []
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    await client.db.connect()
    database: Final = await Database.open(
        client, parity_database, None, writer_connections=2, reader_connections=0
    )
    results = []
    try:
        for path in ("legacy", "ledger"):
            _reset(parity_database)
            if reset_kind is not None:
                _prime_reset(parity_database, reset_kind)
            monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": path == "ledger"})
            monkeypatch.setattr(proxy_server, "disable_spend_logs", path == "ledger" and retention == "lean")
            writer = DBSpendUpdateWriter()
            monkeypatch.setattr(proxy_server.proxy_logging_obj, "db_spend_update_writer", writer)
            monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
            monkeypatch.setattr(proxy_server, "spend_counter_cache", DualCache())
            for cache_key in (
                AuthObject.virtual_key("2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683"),
                AuthObject.team("team"),
            ):
                await proxy_server.user_api_key_cache.async_set_cache(
                    key=cache_key,
                    value={
                        "budget_limits": [
                            {"budget_duration": "1d", "max_budget": 100, "reset_at": "2026-11-04T00:00:00+00:00"}
                        ]
                    },
                )
            request_kwargs = {
                "model": "ledger-test",
                "custom_llm_provider": "openai",
                "call_type": "acompletion",
                "litellm_call_id": "request",
                "standard_logging_object": {
                    "model": "ledger-test",
                    "model_group": "ledger-test",
                    "metadata": {
                        "user_api_key_hash": "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683",
                        "usage_object": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "cache_read_input_tokens": 4,
                            "cache_creation_input_tokens": 1,
                        },
                    },
                    "model_map_information": {},
                    "hidden_params": {},
                    "request_tags": ["tag"],
                    "model_id": "deployment",
                    "response_cost": cost,
                    "autorouter_savings": 0.125,
                    "guardrail_information": [
                        {
                            "guardrail_id": "guard",
                            "guardrail_name": "guard",
                            "guardrail_status": "success",
                            "guardrail_usage": {"text": 2},
                            "guardrail_cost_by_unit": {"text": 0.02},
                            "guardrail_cost": 0.02,
                            "guardrail_cost_in_spend": True,
                        }
                    ],
                },
                "agent_id": "agent",
                "user": "end-user",
                "litellm_params": {
                    "metadata": {
                        "user_api_key": "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683",
                        "user_api_key_model_max_budget": {"ledger-test": {"max_budget": 100, "budget_duration": "1d"}},
                        "user_api_key_user_id": "user",
                        "user_api_key_team_id": "team",
                        "user_api_key_org_id": organization_id,
                        "user_api_key_project_id": "project",
                        "user_api_key_end_user_id": "end-user",
                        "tags": ["tag"],
                        "user_api_key_matched_model_access_groups": ["group", "unserved-group"] if fallback_narrowing else ["group"],
                        "model_info": {"id": "deployment"},
                        "litellm_gateway_injected_cache": "deployment",
                        "compression_savings": {"tokens_before": 20, "tokens_after": 10, "tokens_saved": 10},
                        "status": status,
                        **({BILLED_RETRY_ATTEMPT_METADATA_KEY: True} if origin == "billed_retry" else {}),
                        **({INTERNAL_CALL_ORIGIN_METADATA_KEY: origin} if origin == "auto_router" else {}),
                    },
                    "user": "end-user",
                },
            }
            limiter = PROXY_VirtualKeyModelMaxBudgetLimiter(
                dual_cache=proxy_server.spend_counter_cache,
                clock=lambda: _NOW.timestamp(),
                shared_windows=DatabaseSharedWindows(prisma_client_source=lambda: client),
            )
            if status == "success":
                await limiter.async_log_success_event(request_kwargs, None, _NOW, _NOW)
            charged = await writer.update_database(
                token="2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683",
                user_id="user",
                end_user_id="end-user",
                team_id="team",
                org_id=organization_id,
                project_id="project",
                kwargs=request_kwargs,
                completion_response=ModelResponse(
                    id="request", model="ledger-test", usage=Usage(prompt_tokens=10, completion_tokens=5)
                ),
                start_time=_NOW,
                end_time=_NOW,
                response_cost=cost,
            )
            assert charged
            await proxy_server.increment_spend_counters(
                token="2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683",
                team_id="team",
                user_id="user",
                response_cost=cost,
                request_started_at=_NOW,
                **({"windows_from_ledger": True} if path == "ledger" else {}),
            )
            await drain_logging_tasks()
            rows = tuple(client.spend_log_transactions)
            client.spend_log_transactions = []
            assert len(rows) == 1
            if path == "ledger" and retention == "lean":
                assert rows[0]["accounting_log_disabled"] is True
                assert not {"messages", "response", "proxy_server_request", "metadata"}.intersection(rows[0])
                frozen = rows[0]["accounting_payload"]
                if isinstance(frozen, str):
                    frozen = json.loads(frozen)
                assert not {"messages", "response", "proxy_server_request"}.intersection(frozen)
            stored_rows = (
                tuple(spend_log_row_with_retained_metadata(row, SpendLogsMetadataFields(include=())) for row in rows)
                if retention == "stripped"
                else rows
            )
            if toggle_after_capture:
                for enabled in (True, False, True):
                    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": enabled})
                    await SpendLogsRepository(client).insert_with_deliveries(stored_rows)
            elif path == "ledger" and export_url is not None:
                import httpx
                from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
                from litellm.proxy.utils import ProxyUpdateSpend

                monkeypatch.setenv("SPEND_LOGS_URL", export_url)
                handler = AsyncHTTPHandler(timeout=10)
                wire_rows = [
                    {key: value.isoformat() if isinstance(value, datetime) else value for key, value in row.items()}
                    for row in stored_rows
                ]
                try:
                    if export_failure:
                        with pytest.raises(httpx.HTTPStatusError):
                            await ProxyUpdateSpend.update_spend_logs(0, client, handler, proxy_server.proxy_logging_obj, wire_rows)
                    else:
                        await ProxyUpdateSpend.update_spend_logs(0, client, handler, proxy_server.proxy_logging_obj, wire_rows)
                finally:
                    await handler.close()
            else:
                await SpendLogsRepository(client).insert_with_deliveries(stored_rows)
            if path == "ledger" and (retention == "lean" or export_url is not None):
                assert await client.writer_db.query_raw('SELECT COUNT(*) AS count FROM "LiteLLM_SpendLogs"') == [{"count": 0}]
            if reset_kind is not None:
                await _apply_reset(reset_kind, client)
            if correction_order == "before":
                await _publish_savings_correction(client, stored_rows[0])
            if path != "ledger":
                await writer._commit_spend_updates_to_db_without_redis_buffer(client, 0, proxy_server.proxy_logging_obj)
                await writer.commit_daily_tag_spend_to_db(client, 0, proxy_server.proxy_logging_obj)
                await flush_model_usage_transactions(prisma_client=client, transactions=client.model_usage_transactions)
                client.model_usage_transactions = []
                await process_spend_logs_guardrail_usage(client, rows, pending=PendingRollups())
            else:

                async def apply(transaction, deliveries, writer: DBSpendUpdateWriter = writer):
                    await apply_deliveries(
                        transaction,
                        deliveries,
                        prisma_client=client,
                        writer=writer,
                        proxy_logging_obj=proxy_server.proxy_logging_obj,
                    )

                if failing_table is not None:
                    before_failure = _snapshot(parity_database)
                    with psycopg.connect(parity_database, autocommit=True) as connection:
                        connection.execute(sql.SQL('ALTER TABLE {} ADD CONSTRAINT reject_spend CHECK (spend = 0)').format(sql.Identifier(failing_table)))
                    failed = await AccountingDeliveryRepository(client.writer_db).apply_pending(apply)
                    assert (failed.applied, failed.failed) == (0, 1)
                    assert _snapshot(parity_database) == before_failure
                    with psycopg.connect(parity_database, autocommit=True) as connection:
                        assert connection.execute('SELECT state::text, attempts FROM "LiteLLM_SpendLogDelivery"').fetchall() == [("pending", 1)]
                        connection.execute(sql.SQL('ALTER TABLE {} DROP CONSTRAINT reject_spend').format(sql.Identifier(failing_table)))
                        connection.execute('UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at=CURRENT_TIMESTAMP')
                result = await AccountingDeliveryRepository(client.writer_db).apply_pending(apply)
                assert result.applied == 1, result
                await writer._commit_spend_updates_to_db_without_redis_buffer(client, 0, proxy_server.proxy_logging_obj)
            if correction_order == "after":
                await _publish_savings_correction(client, stored_rows[0])
            results.append(_snapshot(parity_database))
        differences = {
            (index, table): (results[0][table], result[table])
            for index, result in enumerate(results[1:], 1)
            for table in results[0]
            if results[0][table] != result[table]
        }
        assert not differences, differences
        prior_spend = 5 if reset_kind is not None else 0
        assert results[-1]["LiteLLM_UserTable"][0]["spend"] == cost + prior_spend
        daily = results[-1]["LiteLLM_DailyUserSpend"][0]
        assert daily["compression_savings_spend"] > 0, results[-1]["LiteLLM_DailyUserSpend"]
        assert daily["prompt_caching_savings_spend"] != 0
        assert daily["gateway_injected_caching_savings_spend"] != 0
        assert daily["autorouter_savings_spend"] == pytest.approx(
            (0 if origin == "auto_router" else 0.125) + (0.2 if correction_order else 0)
        )
        assert daily["guardrail_spend"] == pytest.approx(min(0.02, cost))
        group_spend = {row["access_group_name"]: row["spend"] for row in results[-1]["LiteLLM_ModelAccessGroupBudgetTable"]}
        assert group_spend == {"group": cost + prior_spend, **({"unserved-group": prior_spend} if fallback_narrowing else {})}
        assert results[-1]["LiteLLM_DailyGuardrailUsageUnits"]
        windows = results[-1]["LiteLLM_BudgetWindowSpend"]
        assert len(windows) == (2 if cost else 0) + (1 if status == "success" else 0)
        assert all(row["spend"] == cost for row in windows)
        if reset_kind in ("key", "global"):
            assert results[-1]["LiteLLM_VerificationToken"][0]["spend"] == cost
        if reset_kind == "global":
            assert results[-1]["LiteLLM_TeamTable"][0]["spend"] == cost
        if reset_kind == "team_member":
            assert results[-1]["LiteLLM_TeamMembership"][0]["spend"] == cost
    finally:
        await database.aclose()


@pytest.mark.parametrize(
    "status,origin,cost",
    [
        ("success", None, 0.25),
        ("failure", None, 0.25),
        ("success", None, 0.0),
        ("success", "auto_router", 0.25),
        ("failure", "billed_retry", 0.25),
    ],
)
@pytest.mark.parametrize("retention", ["full", "stripped", "lean"])
@pytest.mark.asyncio
async def test_stored_ledger_matches_real_legacy_database_updates(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, status: str, origin: str | None, cost: float, retention: str
):
    await _assert_legacy_database_parity(parity_database, monkeypatch, status, origin, cost, retention)


@pytest.mark.parametrize("retention", ["full", "stripped", "lean"])
@pytest.mark.asyncio
async def test_missing_organization_matches_legacy_daily_rollups(parity_database, monkeypatch, retention):
    await _assert_legacy_database_parity(
        parity_database, monkeypatch, "success", None, 0.25, retention, organization_id=None
    )
    with psycopg.connect(parity_database) as connection:
        assert connection.execute('SELECT count(*) FROM "LiteLLM_DailyOrganizationSpend"').fetchone() == (0,)


@pytest.mark.parametrize("reset_kind", ["key", "team_member", "global"])
@pytest.mark.asyncio
async def test_pending_delivery_after_reset_matches_queued_legacy_spend(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, reset_kind: str
):
    await _assert_legacy_database_parity(parity_database, monkeypatch, "success", None, 0.25, "full", reset_kind)


def _prime_reset(url: str, reset_kind: str) -> None:
    with psycopg.connect(url, autocommit=True) as connection:
        for table in _ENTITY_TABLES:
            connection.execute(sql.SQL("UPDATE {} SET spend=5").format(sql.Identifier(table)))


async def _apply_reset(reset_kind: str, client: PrismaClient) -> None:
    from litellm.proxy._types import ResetSpendRequest, UserAPIKeyAuth, LitellmUserRoles
    from litellm.proxy.management_endpoints.key_management_endpoints import reset_key_spend_fn
    from litellm.proxy.management_endpoints.team_endpoints import reset_team_member_spend_fn
    from litellm.proxy.spend_tracking.spend_management_endpoints import global_spend_reset

    admin = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    if reset_kind == "global":
        await global_spend_reset()
    elif reset_kind == "key":
        await reset_key_spend_fn(
            key="2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683", data=ResetSpendRequest(reset_to=0), user_api_key_dict=admin, litellm_changed_by=None
        )
    elif reset_kind == "team_member":
        await reset_team_member_spend_fn(
            team_id="team", user_id="user", data=ResetSpendRequest(reset_to=0), user_api_key_dict=admin
        )


_BUDGETED_TABLES: Final = (
    "LiteLLM_VerificationToken",
    "LiteLLM_UserTable",
    "LiteLLM_TeamTable",
    "LiteLLM_TeamMembership",
    "LiteLLM_OrganizationTable",
    "LiteLLM_EndUserTable",
    "LiteLLM_ProjectTable",
    "LiteLLM_TagTable",
    "LiteLLM_ModelAccessGroupBudgetTable",
)


_PARITY_KEY: Final = "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683"


def _delivery_served_at(
    served: datetime, spend: float, window_start: datetime | None = None, api_key: str = _PARITY_KEY
) -> DeliveryProjection:
    return DeliveryProjection(
        {
            "request_id": f"served-{served.isoformat()}",
            "startTime": (served - timedelta(seconds=5)).isoformat(),
            "request_duration_ms": 5000,
            "api_key": api_key,
            "user": "user",
            "team_id": "team",
            "spend": spend,
            "model": "gpt-test",
            "model_group": "gpt-test",
            "custom_llm_provider": "openai",
            "request_tags": ["tag"],
            "metadata": {
                "accounting_entities": {
                    "api_key": api_key,
                    "user": "user",
                    "team_id": "team",
                    "organization_id": "org",
                    "end_user": "end-user",
                    "project_id": "project",
                    "agent_id": "agent",
                    "customer_org_id": "customer-org",
                    "customer_team_id": "customer-team",
                    "customer_member_id": "member",
                },
                "accounting_model_access_groups": ["group"],
                "accounting_windows": [
                    {
                        "entity_type": "key",
                        "entity_id": _PARITY_KEY,
                        "window_duration": "1d",
                        "window_start": (
                            window_start or served.replace(hour=0, minute=0, second=0, microsecond=0)
                        ).isoformat(),
                    }
                ],
            },
        }
    )


_CUSTOMER_TABLES: Final = ("LiteLLM_CustomerOrganizationTable", "LiteLLM_CustomerTeamTable", "LiteLLM_CustomerMemberTable")
_CLOCKED_TABLES: Final = (*_BUDGETED_TABLES, *_CUSTOMER_TABLES)
_TIER_LINKED_TABLES: Final = (
    "LiteLLM_VerificationToken",
    "LiteLLM_TeamMembership",
    "LiteLLM_OrganizationTable",
    "LiteLLM_EndUserTable",
    "LiteLLM_ProjectTable",
    "LiteLLM_TagTable",
    "LiteLLM_ModelAccessGroupBudgetTable",
    *_CUSTOMER_TABLES,
)
_TIER_MOVES: Final = {
    "tier_move_forward": ("other", "budget"),
    "tier_move_reverse": ("budget", "other"),
    "tier_move_reverse_from_member_credit": ("budget", "other"),
}
_KEY_TIER_CUSTOMERS: Final = ("key_customer_budget", "customer_second_key", "customer_legacy_regenerated_key")
_NEW_CUSTOMERS: Final = ("new_default_customer", "new_key_customer")
_DEFAULT_TIER_CUSTOMERS: Final = ("default_customer_budget", "new_default_customer", "customer_moved_to_the_default")
_UNLINKED_CUSTOMERS: Final = (*_DEFAULT_TIER_CUSTOMERS, *_KEY_TIER_CUSTOMERS, *_NEW_CUSTOMERS)
_MEMBER_CREDIT_TIERS: Final = ("member_rollover_credit", "tier_move_reverse_from_member_credit")


_RECORDED_PERIOD_STARTS: Final = {"never_reset": None, "edited_since_reset": _NOW - timedelta(days=3)}


_USER_ROLLOVER_BUDGETS: Final = {
    "user_rollover_credit": (100, 200),
    "user_rollover_ceiling_infinite": (100, float("inf")),
    "user_rollover_ceiling_at_budget": (100, 100),
    "user_rollover_without_budget": (0, 200),
}


def _other_tier(scenario: str, boundary: datetime) -> tuple[str, datetime] | None:
    if scenario.startswith("tier_move_reverse"):
        return "7d", boundary - timedelta(days=1)
    if scenario in ("tier_move_forward", "customer_second_key", "customer_moved_to_the_default"):
        return "1d", boundary + timedelta(days=1)
    return None


def _after_the_reset(parity_database: str, scenario: str, boundary: datetime) -> None:
    with psycopg.connect(parity_database, autocommit=True) as connection:
        if scenario in _TIER_MOVES:
            for table in _TIER_LINKED_TABLES:
                connection.execute(
                    sql.SQL("UPDATE {} SET budget_id=%s").format(sql.Identifier(table)), (_TIER_MOVES[scenario][1],)
                )
        if scenario == "customer_moved_to_the_default":
            connection.execute('UPDATE "LiteLLM_EndUserTable" SET budget_id=NULL')
        if scenario == "customer_legacy_regenerated_key":
            connection.execute(
                'INSERT INTO "LiteLLM_DeletedVerificationToken" (id, token, key_id, deleted_at) VALUES (%s, %s, NULL, %s)',
                ("regenerated", _PARITY_KEY, boundary + timedelta(hours=1, minutes=30)),
            )
            connection.execute(
                'UPDATE "LiteLLM_VerificationToken" SET token=%s WHERE token=%s', ("regenerated-token", _PARITY_KEY)
            )


async def _apply_deliveries_served_around_a_reset(
    parity_database: str,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    *,
    by_reset_job: bool = False,
    spend_at_reset: float = 5.0,
) -> datetime:
    """Every budgeted row's period and the key's budget window start at the returned boundary, and of the two
    deliveries applied together one was served an hour before and the other an hour after. With ``by_reset_job`` no
    period is recorded yet, the boundary is a due reset two hours ago, and the reset job runs it before the deliveries
    land."""
    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setattr(litellm, "max_end_user_budget_id", "budget" if scenario in _DEFAULT_TIER_CUSTOMERS else None)
    monkeypatch.setattr(litellm, "budget_rollover", scenario == "global_rollover")
    _seed_customer_hierarchy(parity_database)
    boundary: Final = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=2) if by_reset_job else _NOW
    clock: Final = {"duration": "1d", "reset_at": boundary if by_reset_job else boundary + timedelta(days=1)}
    tier: Final = _TIER_MOVES[scenario][0] if scenario in _TIER_MOVES else "budget"
    other_tier: Final = _other_tier(scenario, boundary)
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute(
            'UPDATE "LiteLLM_BudgetTable" SET budget_duration=%(duration)s, budget_reset_at=%(reset_at)s', clock
        )
        connection.execute(
            'INSERT INTO "LiteLLM_BudgetWindowSpend" '
            "(entity_type, entity_id, window_duration, window_start, spend, updated_at) "
            "VALUES ('key', %s, '1d', %s, 0, %s)",
            (_PARITY_KEY, boundary.replace(tzinfo=None), boundary.replace(tzinfo=None)),
        )
        if other_tier is not None:
            connection.execute(
                'INSERT INTO "LiteLLM_BudgetTable" '
                "(budget_id, max_budget, budget_duration, budget_reset_at, created_by, updated_by) "
                "VALUES ('other', 100, %s, %s, 'test', 'test')",
                other_tier,
            )
        for table in ("LiteLLM_UserTable", "LiteLLM_TeamTable"):
            connection.execute(
                sql.SQL("UPDATE {} SET budget_duration=%(duration)s, budget_reset_at=%(reset_at)s").format(
                    sql.Identifier(table)
                ),
                clock,
            )
        if scenario == "key_budget_tier" or scenario in _TIER_MOVES:
            connection.execute('UPDATE "LiteLLM_VerificationToken" SET budget_id=%s', (tier,))
        else:
            connection.execute(
                'UPDATE "LiteLLM_VerificationToken" SET budget_duration=%(duration)s, budget_reset_at=%(reset_at)s',
                clock,
            )
        if scenario == "expired_key":
            connection.execute('UPDATE "LiteLLM_VerificationToken" SET expires=%s', (boundary + timedelta(minutes=30),))
        for table in _TIER_LINKED_TABLES[1:]:
            if table != "LiteLLM_EndUserTable" or scenario not in _UNLINKED_CUSTOMERS:
                connection.execute(sql.SQL("UPDATE {} SET budget_id=%s").format(sql.Identifier(table)), (tier,))
        if scenario in ("customer_override", "customer_override_expired"):
            connection.execute(
                'INSERT INTO "LiteLLM_BudgetTable" '
                "(budget_id, max_budget, budget_duration, budget_reset_at, created_by, updated_by) "
                "VALUES ('template', %s, '30d', %s, 'test', 'test')",
                (None if scenario == "customer_override" else 100, boundary + timedelta(days=10)),
            )
            connection.execute(
                'UPDATE "LiteLLM_CustomerMemberTable" '
                "SET budget_id='template', budget_override_id='budget', budget_override_expires_at=%s",
                (boundary + timedelta(hours=1 if scenario == "customer_override_expired" else 120),),
            )
        if scenario == "uncapped_customer_budget":
            connection.execute(
                'INSERT INTO "LiteLLM_BudgetTable" '
                "(budget_id, max_budget, budget_duration, budget_reset_at, created_by, updated_by) "
                "VALUES ('customer', NULL, %(duration)s, %(reset_at)s, 'test', 'test')",
                clock,
            )
            for table in _CUSTOMER_TABLES:
                connection.execute(sql.SQL("UPDATE {} SET budget_id='customer'").format(sql.Identifier(table)))
        if scenario in (*_KEY_TIER_CUSTOMERS, "new_key_customer"):
            connection.execute(
                "UPDATE \"LiteLLM_VerificationToken\" "
                "SET metadata = metadata || '{\"end_user_budget_id\": \"budget\"}'::jsonb"
            )
        if scenario in _KEY_TIER_CUSTOMERS:
            connection.execute(
                'INSERT INTO "LiteLLM_DailyEndUserSpend" (id, end_user_id, date, api_key, updated_at) '
                "VALUES ('spent-through-the-key', 'end-user', %s, %s, NOW())",
                (boundary.date().isoformat(), _PARITY_KEY),
            )
        if scenario in _NEW_CUSTOMERS:
            connection.execute('DELETE FROM "LiteLLM_EndUserTable"')
        if scenario == "customer_moved_to_the_default":
            connection.execute('UPDATE "LiteLLM_EndUserTable" SET budget_id=\'other\'')
        if scenario == "customer_second_key":
            connection.execute(
                'INSERT INTO "LiteLLM_VerificationToken" (token, metadata) '
                """VALUES ('second-key', '{"end_user_budget_id": "other"}'::jsonb)"""
            )
            connection.execute(
                'INSERT INTO "LiteLLM_DailyEndUserSpend" (id, end_user_id, date, api_key, updated_at) '
                "VALUES ('spent-through-the-second-key', 'end-user', %s, 'second-key', NOW())",
                (boundary.date().isoformat(),),
            )
        if scenario in _USER_ROLLOVER_BUDGETS:
            connection.execute(
                'UPDATE "LiteLLM_UserTable" SET max_budget=%s, rollover_max_budget=%s', _USER_ROLLOVER_BUDGETS[scenario]
            )
        if scenario in _MEMBER_CREDIT_TIERS:
            connection.execute("UPDATE \"LiteLLM_BudgetTable\" SET rollover_max_budget=200 WHERE budget_id='budget'")
        for table in _CLOCKED_TABLES:
            connection.execute(
                sql.SQL("UPDATE {} SET spend=%s, budget_period_start=%s").format(sql.Identifier(table)),
                (spend_at_reset, None) if by_reset_job else (0, _RECORDED_PERIOD_STARTS.get(scenario, boundary)),
            )
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        if by_reset_job:
            from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

            job: Final = ResetBudgetJob(proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client)
            await job.reset_budget_for_litellm_keys()
            await job.reset_budget_for_litellm_users()
            await job.reset_budget_for_litellm_teams()
            await job.reset_budget_for_litellm_budget_table()
            _after_the_reset(parity_database, scenario, boundary)
        delivering_key: Final = "second-key" if scenario == "customer_second_key" else _PARITY_KEY
        async with client.db.tx() as transaction:
            await apply_deliveries(
                transaction,
                (
                    _delivery_served_at(boundary - timedelta(hours=1), 0.25, api_key=delivering_key),
                    _delivery_served_at(
                        boundary + timedelta(hours=1),
                        0.5,
                        boundary - timedelta(days=1) if scenario == "stale_window_stamp" else None,
                        api_key=delivering_key,
                    ),
                ),
                prisma_client=client,
                writer=DBSpendUpdateWriter(),
                proxy_logging_obj=proxy_server.proxy_logging_obj,
            )
    finally:
        await client.db.disconnect()
    return boundary


def _period_spend(parity_database: str, tables: tuple[str, ...]) -> dict[str, list[tuple[object, ...]]]:
    with psycopg.connect(parity_database) as connection:
        return {
            table: connection.execute(sql.SQL("SELECT spend FROM {}").format(sql.Identifier(table))).fetchall()
            for table in tables
        }


@pytest.mark.parametrize(
    "scenario",
    [
        "own_key_clock",
        "user_rollover_ceiling_infinite",
        "user_rollover_ceiling_at_budget",
        "user_rollover_without_budget",
        "stale_window_stamp",
    ],
)
@pytest.mark.asyncio
async def test_a_delivery_served_before_the_current_budget_period_adds_only_to_lifetime_and_daily_spend(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """The request served an hour before the period start belongs to the closed period and the one served an hour
    after to the current one. A user whose rollover settings earn no credit, with an infinite ceiling, one at its
    budget or no budget, keeps an exact period too. A request served after the budget window reset counts in the new
    window even when the proxy's cached window, which can lag the reset, stamped it with the closed one."""
    await _apply_deliveries_served_around_a_reset(parity_database, monkeypatch, scenario)

    assert _period_spend(parity_database, _CLOCKED_TABLES) == dict.fromkeys(_CLOCKED_TABLES, [(0.5,)])
    with psycopg.connect(parity_database) as connection:
        assert connection.execute('SELECT spend FROM "LiteLLM_BudgetWindowSpend"').fetchall() == [(0.5,)]
        assert connection.execute('SELECT spend FROM "LiteLLM_AgentsTable"').fetchall() == [(0.75,)]
        assert connection.execute('SELECT spend FROM "LiteLLM_OrganizationMembership"').fetchall() == [(0.75,)]
        assert connection.execute('SELECT total_spend FROM "LiteLLM_VerificationToken"').fetchall() == [(0.75,)]
        assert connection.execute('SELECT total_spend FROM "LiteLLM_TeamMembership"').fetchall() == [(0.75,)]
        assert connection.execute(
            'SELECT date, spend FROM "LiteLLM_DailyUserSpend" ORDER BY date'
        ).fetchall() == [("2026-11-01", 0.25), ("2026-11-02", 0.5)]


_TABLES_COUNTING_THE_EARLIER_DELIVERY: Final = {
    "global_rollover": _CLOCKED_TABLES,
    "user_rollover_credit": ("LiteLLM_UserTable",),
    "member_rollover_credit": ("LiteLLM_TeamMembership",),
    "never_reset": _CLOCKED_TABLES,
    "edited_since_reset": _CLOCKED_TABLES,
}


@pytest.mark.parametrize("scenario", list(_TABLES_COUNTING_THE_EARLIER_DELIVERY))
@pytest.mark.asyncio
async def test_a_late_delivery_keeps_counting_where_no_reset_closed_its_period(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Rollover carries the closed period's overage into the next one, and rollover credit is granted from the spend
    the closed period ended with, so those rows keep counting the late charge toward the current period as before. A
    row never reset since its period start was first recorded and a budget edited after its last reset never had
    that charge zeroed either, so it keeps counting there too, while every other row and the key's budget window
    still leave it out."""
    await _apply_deliveries_served_around_a_reset(parity_database, monkeypatch, scenario)

    counting: Final = _TABLES_COUNTING_THE_EARLIER_DELIVERY[scenario]
    assert _period_spend(parity_database, _CLOCKED_TABLES) == {
        table: [(0.75,)] if table in counting else [(0.5,)] for table in _CLOCKED_TABLES
    }
    with psycopg.connect(parity_database) as connection:
        assert connection.execute('SELECT spend FROM "LiteLLM_BudgetWindowSpend"').fetchall() == [(0.5,)]
        assert connection.execute('SELECT total_spend FROM "LiteLLM_VerificationToken"').fetchall() == [(0.75,)]
        assert connection.execute('SELECT total_spend FROM "LiteLLM_TeamMembership"').fetchall() == [(0.75,)]


@pytest.mark.parametrize(
    "scenario,spend_at_reset,not_closed",
    [
        ("own_key_clock", 5.0, {}),
        ("own_key_clock", 0.0, {}),
        ("key_budget_tier", 5.0, {}),
        ("key_budget_tier", 0.0, {}),
        ("member_rollover_credit", 5.0, {"LiteLLM_TeamMembership": 0.75}),
        ("default_customer_budget", 5.0, {}),
        ("default_customer_budget", 0.0, {}),
        ("key_customer_budget", 5.0, {}),
        ("key_customer_budget", 0.0, {}),
        ("customer_override", 5.0, {}),
        ("customer_override", 0.0, {}),
        ("customer_override_expired", 5.0, {"LiteLLM_CustomerMemberTable": 5.75}),
        ("uncapped_customer_budget", 5.0, dict.fromkeys(_CUSTOMER_TABLES, 5.75)),
        ("expired_key", 5.0, {"LiteLLM_VerificationToken": 5.75}),
    ],
)
@pytest.mark.asyncio
async def test_a_delivery_held_across_a_reset_job_run_counts_only_toward_the_period_it_was_served_in(
    parity_database: str,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    spend_at_reset: float,
    not_closed: dict[str, float],
) -> None:
    """No period start is recorded before the reset job runs, so the write that resets each row is what starts its
    new period at the reset time it closed, whether or not the row had spend to zero. A row the job leaves alone, a
    customer override or budget with no limit, or an expired key, keeps counting the late charge, and a team member
    whose budget grants rollover credit keeps counting it toward the period the credit was granted from."""
    await _apply_deliveries_served_around_a_reset(
        parity_database, monkeypatch, scenario, by_reset_job=True, spend_at_reset=spend_at_reset
    )

    assert _period_spend(parity_database, _CLOCKED_TABLES) == {
        table: [(not_closed.get(table, 0.5),)] for table in _CLOCKED_TABLES
    }


@pytest.mark.parametrize(
    "scenario,period_spend",
    [("tier_move_forward", 5.75), ("tier_move_reverse", 0.5), ("tier_move_reverse_from_member_credit", 0.5)],
)
@pytest.mark.asyncio
async def test_a_row_moved_to_another_budget_tier_keeps_the_period_its_own_last_reset_started(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, scenario: str, period_spend: float
) -> None:
    await _apply_deliveries_served_around_a_reset(parity_database, monkeypatch, scenario, by_reset_job=True)

    assert _period_spend(parity_database, _TIER_LINKED_TABLES) == dict.fromkeys(_TIER_LINKED_TABLES, [(period_spend,)])


@pytest.mark.parametrize("scenario", ["customer_second_key", "customer_legacy_regenerated_key"])
@pytest.mark.asyncio
async def test_a_customer_reset_through_one_keys_budget_leaves_a_late_charge_through_any_key_out_of_the_new_period(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    await _apply_deliveries_served_around_a_reset(parity_database, monkeypatch, scenario, by_reset_job=True)

    assert _period_spend(parity_database, ("LiteLLM_EndUserTable",)) == {"LiteLLM_EndUserTable": [(0.5,)]}


def _customer_periods(parity_database: str) -> list[tuple[object, ...]]:
    with psycopg.connect(parity_database) as connection:
        return connection.execute('SELECT spend, budget_period_start FROM "LiteLLM_EndUserTable"').fetchall()


@pytest.mark.parametrize("scenario", _NEW_CUSTOMERS)
@pytest.mark.asyncio
async def test_a_customer_first_charged_before_its_tier_reset_and_delivered_after_starts_in_the_new_period(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """The customer has no row when the default customer budget or its key's customer budget resets, so the reset
    never starts its period. The delivery that creates the row starts it where the tier's current period started."""
    boundary: Final = await _apply_deliveries_served_around_a_reset(
        parity_database, monkeypatch, scenario, by_reset_job=True
    )

    assert _customer_periods(parity_database) == [(0.5, boundary.replace(tzinfo=None))]


@pytest.mark.asyncio
async def test_an_existing_customer_with_no_period_start_never_takes_the_start_of_the_tier_it_moved_to(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The customer rode another tier when the default customer budget reset and rides the default once the charge
    is delivered. No reset of its own closed its period, so the late charge keeps counting."""
    await _apply_deliveries_served_around_a_reset(
        parity_database, monkeypatch, "customer_moved_to_the_default", by_reset_job=True
    )

    assert _customer_periods(parity_database) == [(5.75, None)]


_FIRST_CHARGES_OF_NEW_CUSTOMERS: Final = {
    "default_customer_budget": (None, False),
    "key_customer_budget": ("budget", False),
    "created_through_customer_new_on_the_default_budget": (None, True),
    "created_through_customer_new_on_the_key_tier": ("budget", True),
}


@pytest.mark.parametrize("scenario", list(_FIRST_CHARGES_OF_NEW_CUSTOMERS))
@pytest.mark.asyncio
async def test_a_new_customers_next_request_is_judged_on_the_new_period_once_its_held_first_charge_is_delivered(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """The first request of a customer with no row is served, counted in its spend counter and held. Its tier resets,
    which drops no counter of a customer it has no row for, and the customer may be created by an admin before the
    delivery lands. The delivery keeps the closed period's charge out of the new period and its counter."""
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.proxy._types import LitellmUserRoles, NewCustomerRequest
    from litellm.proxy.auth.auth_checks import check_end_user_budget, get_end_user_object
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob
    from litellm.proxy.management_endpoints.customer_endpoints import new_end_user
    from litellm.proxy.utils import ProxyUpdateSpend

    reset_at: Final = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=2)
    key_tier, created_by_admin = _FIRST_CHARGES_OF_NEW_CUSTOMERS[scenario]
    counter: Final = end_user_counter("end-user")
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute('DELETE FROM "LiteLLM_EndUserTable"')
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET max_budget=0.6, budget_duration='1d', budget_reset_at=%s",
            (reset_at,),
        )
        connection.execute(
            'UPDATE "LiteLLM_VerificationToken" SET metadata=%s::jsonb',
            (json.dumps({} if key_tier is None else {"end_user_budget_id": key_tier}),),
        )
    async with _ledger_client(parity_database, monkeypatch) as client:
        monkeypatch.setattr(litellm, "max_end_user_budget_id", None if key_tier is not None else "budget")
        database: Final = await Database.open(client, parity_database, None, writer_connections=2, reader_connections=0)
        try:
            writer: Final = DBSpendUpdateWriter()
            await _record_call(writer, "first-request", end_user="end-user", served=reset_at - timedelta(hours=1), cost=0.7)
            rows: Final = _wire(client.spend_log_transactions)
            client.spend_log_transactions = []
            await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_server.proxy_logging_obj, rows)
            await proxy_server.spend_counter_store.set(counter, 0.7)

            await ResetBudgetJob(
                proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
            ).reset_budget_for_litellm_budget_table()
            if created_by_admin:
                await new_end_user(
                    NewCustomerRequest(user_id="end-user"),
                    UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
                )
            await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)

            assert _customer_periods(parity_database) == [(0.0, reset_at.replace(tzinfo=None))]
            customer: Final = await get_end_user_object(
                "end-user", client, proxy_server.user_api_key_cache, key_end_user_budget_id=key_tier
            )
            assert customer is not None
            assert await _admission(check_end_user_budget(customer, "/chat/completions")) == "admitted"
        finally:
            await proxy_server.spend_counter_store.delete((counter,))
            await database.aclose()


_PRE_CREATED_CUSTOMERS: Final = {
    "on_the_key_tier": ("reset", "admitted", (0.0, "reset", "admitted")),
    "key_joined_the_tier_after_its_reset": (None, "refused", (0.0, "reset", "admitted")),
    "own_budget": (None, "refused", (0.7, None, "refused")),
}


@pytest.mark.parametrize("scenario", list(_PRE_CREATED_CUSTOMERS))
@pytest.mark.asyncio
async def test_a_customer_created_before_its_first_request_is_reset_by_the_key_tier_its_held_charge_went_through(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """The customer has a row with no period start, created before its first request, and no proxy-wide default
    applies. That request goes through a key whose customer budget resets while its delivery is held, so the customer
    has no daily spend through the key yet. The reset covers the customer through the pending delivery, starting its
    period and dropping its counter at once. A key that only names the tier after its reset leaves the customer to
    its delivery, which judges a customer nothing has charged by the tier its key names then, like a customer the
    delivery creates. A customer on a budget of its own was never reset, so the charge keeps counting."""
    from litellm.proxy._types import LitellmUserRoles, NewCustomerRequest
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob
    from litellm.proxy.management_endpoints.customer_endpoints import new_end_user
    from litellm.proxy.utils import ProxyUpdateSpend

    period_at_reset, admission_at_reset, (spend, period, admission) = _PRE_CREATED_CUSTOMERS[scenario]
    reset_at: Final = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=2)
    counter: Final = end_user_counter("end-user")
    tier_at_reset: Final = {} if scenario == "key_joined_the_tier_after_its_reset" else {"end_user_budget_id": "budget"}
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute('DELETE FROM "LiteLLM_EndUserTable"')
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET max_budget=0.6, budget_duration='1d', budget_reset_at=%s",
            (reset_at,),
        )
        connection.execute(
            'INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by) '
            "VALUES ('other', 0.6, 'test', 'test')"
        )
        connection.execute('UPDATE "LiteLLM_VerificationToken" SET metadata=%s::jsonb', (json.dumps(tier_at_reset),))
    async with _ledger_client(parity_database, monkeypatch) as client:
        monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
        database: Final = await Database.open(client, parity_database, None, writer_connections=2, reader_connections=0)
        try:
            await new_end_user(
                NewCustomerRequest(user_id="end-user", budget_id="other" if scenario == "own_budget" else None),
                UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
            )
            writer: Final = DBSpendUpdateWriter()
            await _record_call(writer, "first-request", end_user="end-user", served=reset_at - timedelta(hours=1), cost=0.7)
            rows: Final = _wire(client.spend_log_transactions)
            client.spend_log_transactions = []
            await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_server.proxy_logging_obj, rows)
            await proxy_server.spend_counter_store.set(counter, 0.7)

            await ResetBudgetJob(
                proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
            ).reset_budget_for_litellm_budget_table()
            with psycopg.connect(parity_database, autocommit=True) as connection:
                connection.execute(
                    'UPDATE "LiteLLM_VerificationToken" SET metadata=%s::jsonb',
                    (json.dumps({"end_user_budget_id": "budget"}),),
                )

            assert await _end_user_now(client, parity_database) == (
                (0.0, reset_at.replace(tzinfo=None) if period_at_reset == "reset" else None),
                admission_at_reset,
            )
            assert await _end_user_after_delivery(client, writer, parity_database) == (
                (spend, reset_at.replace(tzinfo=None) if period == "reset" else None),
                admission,
            )
        finally:
            await proxy_server.spend_counter_store.delete((counter,))
            await database.aclose()


@pytest.mark.asyncio
async def test_a_late_charge_from_the_closed_period_leaves_the_newer_counted_spend_of_a_customer_its_reset_wrote(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reset starts the customer's new period and drops its counter, and a request served after it is counted
    there while its delivery is held. The closed period's charge, delivered then, stays out of the new period and
    leaves that newer request counted, so the customer is still over its budget."""
    from litellm.proxy._types import LitellmUserRoles, NewCustomerRequest
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob
    from litellm.proxy.management_endpoints.customer_endpoints import new_end_user
    from litellm.proxy.utils import ProxyUpdateSpend

    reset_at: Final = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=2)
    counter: Final = end_user_counter("end-user")
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute('DELETE FROM "LiteLLM_EndUserTable"')
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET max_budget=0.6, budget_duration='1d', budget_reset_at=%s",
            (reset_at,),
        )
        connection.execute(
            'UPDATE "LiteLLM_VerificationToken" SET metadata=%s::jsonb', (json.dumps({"end_user_budget_id": "budget"}),)
        )
    async with _ledger_client(parity_database, monkeypatch) as client:
        monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
        database: Final = await Database.open(client, parity_database, None, writer_connections=2, reader_connections=0)
        try:
            await new_end_user(
                NewCustomerRequest(user_id="end-user"),
                UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
            )
            writer: Final = DBSpendUpdateWriter()
            await _record_call(writer, "closed-request", end_user="end-user", served=reset_at - timedelta(hours=1), cost=0.7)
            rows: Final = _wire(client.spend_log_transactions)
            client.spend_log_transactions = []
            await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_server.proxy_logging_obj, rows)
            await ResetBudgetJob(
                proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
            ).reset_budget_for_litellm_budget_table()
            await proxy_server.spend_counter_store.set(counter, 0.7)

            assert await _end_user_after_delivery(client, writer, parity_database) == (
                (0.0, reset_at.replace(tzinfo=None)),
                "refused",
            )
        finally:
            await proxy_server.spend_counter_store.delete((counter,))
            await database.aclose()


def _key_tier_due_two_hours_ago(parity_database: str, customers_ahead: int) -> datetime:
    reset_at: Final = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=2)
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute('DELETE FROM "LiteLLM_EndUserTable"')
        connection.execute(
            'INSERT INTO "LiteLLM_EndUserTable" (user_id) '
            "SELECT 'a-customer-ahead-' || lpad(n::text, 6, '0') FROM generate_series(1, %s) n",
            (customers_ahead,),
        )
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET max_budget=0.6, budget_duration='1d', budget_reset_at=%s",
            (reset_at,),
        )
        connection.execute(
            'UPDATE "LiteLLM_VerificationToken" SET metadata=%s::jsonb', (json.dumps({"end_user_budget_id": "budget"}),)
        )
    return reset_at


async def _held_first_charge(client: PrismaClient, served: datetime) -> DBSpendUpdateWriter:
    from litellm.proxy._types import LitellmUserRoles, NewCustomerRequest
    from litellm.proxy.management_endpoints.customer_endpoints import new_end_user
    from litellm.proxy.utils import ProxyUpdateSpend

    await new_end_user(
        NewCustomerRequest(user_id="end-user"), UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    writer: Final = DBSpendUpdateWriter()
    await _record_call(writer, "first-request", end_user="end-user", served=served, cost=0.7)
    rows: Final = _wire(client.spend_log_transactions)
    client.spend_log_transactions = []
    await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_server.proxy_logging_obj, rows)
    await proxy_server.spend_counter_store.set(end_user_counter("end-user"), 0.7)
    return writer


async def _end_user_now(client: PrismaClient, parity_database: str) -> tuple[tuple[object, ...] | None, str]:
    from litellm.proxy.auth.auth_checks import check_end_user_budget, get_end_user_object

    with psycopg.connect(parity_database) as connection:
        period: Final = connection.execute(
            'SELECT spend, budget_period_start FROM "LiteLLM_EndUserTable" WHERE user_id = %s', ("end-user",)
        ).fetchone()
    customer: Final = await get_end_user_object(
        "end-user", client, proxy_server.user_api_key_cache, key_end_user_budget_id="budget"
    )
    assert customer is not None
    await proxy_server.user_api_key_cache.async_delete_cache(AuthObject.end_user(customer.user_id).key)
    return period, await _admission(check_end_user_budget(customer, "/chat/completions"))


async def _end_user_after_delivery(
    client: PrismaClient, writer: DBSpendUpdateWriter, parity_database: str
) -> tuple[tuple[object, ...] | None, str]:
    from litellm.accounting.worker import flush_accounting_deliveries

    await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
    return await _end_user_now(client, parity_database)


@pytest.mark.asyncio
async def test_a_customer_past_the_first_page_is_reset_by_the_key_tier_its_held_charge_went_through(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first charge's delivery has been held since its request was served, before the reset. The sweep reads
    the pending deliveries once before its first page of customers, so a customer on a later page still rides the
    key tier that charge went through."""
    from litellm.constants import RESET_BUDGET_JOB_BATCH_SIZE
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    reset_at: Final = _key_tier_due_two_hours_ago(parity_database, customers_ahead=RESET_BUDGET_JOB_BATCH_SIZE)
    served: Final = reset_at - timedelta(hours=1)
    async with _ledger_client(parity_database, monkeypatch) as client:
        monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
        database: Final = await Database.open(client, parity_database, None, writer_connections=2, reader_connections=0)
        try:
            writer: Final = await _held_first_charge(client, served=served)
            with psycopg.connect(parity_database, autocommit=True) as connection:
                held: Final = connection.execute(
                    'UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at = %s, created_at = %s',
                    (served.replace(tzinfo=None), served.replace(tzinfo=None)),
                )
                assert held.rowcount == 1

            await ResetBudgetJob(
                proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
            ).reset_budget_for_litellm_budget_table()

            assert await _end_user_now(client, parity_database) == ((0.0, reset_at.replace(tzinfo=None)), "admitted")
            assert await _end_user_after_delivery(client, writer, parity_database) == (
                (0.0, reset_at.replace(tzinfo=None)),
                "admitted",
            )
        finally:
            await proxy_server.spend_counter_store.delete((end_user_counter("end-user"),))
            await database.aclose()


@pytest.mark.asyncio
async def test_a_customer_started_by_its_own_reset_keeps_that_start_when_its_keys_tier_started_earlier(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The customer has no spend and no budget of its own, and a reset through the tier its key named then started its
    period. The key now names a tier whose period started earlier. A charge served between the two starts belongs to
    the period the customer's own reset closed."""
    now: Final = datetime.now(timezone.utc).replace(microsecond=0)
    tier_start: Final = now - timedelta(hours=3)
    own_start: Final = now - timedelta(hours=1)
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute('DELETE FROM "LiteLLM_EndUserTable"')
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET max_budget=0.6, budget_duration='1d', budget_reset_at=%s, "
            "budget_period_start=%s",
            (tier_start + timedelta(days=1), tier_start),
        )
        connection.execute(
            'UPDATE "LiteLLM_VerificationToken" SET metadata=%s::jsonb', (json.dumps({"end_user_budget_id": "budget"}),)
        )
    async with _ledger_client(parity_database, monkeypatch) as client:
        monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
        database: Final = await Database.open(client, parity_database, None, writer_connections=2, reader_connections=0)
        try:
            writer: Final = await _held_first_charge(client, served=now - timedelta(hours=2))
            with psycopg.connect(parity_database, autocommit=True) as connection:
                connection.execute(
                    'UPDATE "LiteLLM_EndUserTable" SET budget_period_start = %s', (own_start.replace(tzinfo=None),)
                )

            assert await _end_user_after_delivery(client, writer, parity_database) == (
                (0.0, own_start.replace(tzinfo=None)),
                "admitted",
            )
        finally:
            await proxy_server.spend_counter_store.delete((end_user_counter("end-user"),))
            await database.aclose()


async def _until_blocked_on(parity_database: str, table: str, sweep: asyncio.Task[None]) -> None:
    async with await psycopg.AsyncConnection.connect(parity_database, autocommit=True) as probe:
        while not sweep.done():
            waiting = await probe.execute(
                "SELECT count(*) FROM pg_locks WHERE NOT granted AND relation = %s::regclass", (f'"{table}"',)
            )
            if await waiting.fetchone() == (1,):
                return
            await asyncio.sleep(0.05)
    await sweep
    raise AssertionError(f"the sweep finished without reading {table}")


@pytest.mark.asyncio
async def test_a_held_charge_committed_after_the_sweep_read_the_backlog_still_resets_its_customer(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The delivery's transaction starts before the sweep reads the pending deliveries and commits only after that
    read, before the customer's page, as a pod flushing its queue during the sweep does. The page still sees it and
    resets the customer through the key tier."""
    from psycopg.types.json import Jsonb

    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    reset_at: Final = _key_tier_due_two_hours_ago(parity_database, customers_ahead=0)
    async with _ledger_client(parity_database, monkeypatch) as client:
        monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
        database: Final = await Database.open(client, parity_database, None, writer_connections=2, reader_connections=0)
        try:
            writer: Final = await _held_first_charge(client, served=reset_at - timedelta(hours=1))
            with psycopg.connect(parity_database, autocommit=True) as connection:
                deliveries: Final = connection.execute(
                    'DELETE FROM "LiteLLM_SpendLogDelivery" '
                    "RETURNING delivery_id, request_id, accounting_payload, is_batch"
                ).fetchall()
            assert len(deliveries) == 1
            async with await psycopg.AsyncConnection.connect(parity_database) as late_writer:
                await late_writer.cursor().executemany(
                    'INSERT INTO "LiteLLM_SpendLogDelivery" '
                    "(delivery_id, request_id, accounting_payload, is_batch, next_attempt_at, created_at) "
                    "VALUES (%s, %s, %s, %s, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC')",
                    [(delivery, request, Jsonb(payload), batch) for delivery, request, payload, batch in deliveries],
                )
                await late_writer.execute('LOCK TABLE "LiteLLM_EndUserTable" IN ACCESS EXCLUSIVE MODE')
                sweep: Final = asyncio.create_task(
                    ResetBudgetJob(
                        proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
                    ).reset_budget_for_litellm_budget_table()
                )
                await _until_blocked_on(parity_database, "LiteLLM_EndUserTable", sweep)
                await late_writer.commit()
            await sweep

            assert await _end_user_now(client, parity_database) == ((0.0, reset_at.replace(tzinfo=None)), "admitted")
            assert await _end_user_after_delivery(client, writer, parity_database) == (
                (0.0, reset_at.replace(tzinfo=None)),
                "admitted",
            )
        finally:
            await proxy_server.spend_counter_store.delete((end_user_counter("end-user"),))
            await database.aclose()


_OWN_CLOCKS: Final =("LiteLLM_VerificationToken", "LiteLLM_UserTable", "LiteLLM_TeamTable")


@pytest.mark.asyncio
async def test_a_key_user_or_team_budget_reset_keeps_the_mcp_policy_fingerprint(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key, user or team reset rewrites only spend and the budget clock, so it never makes a cached MCP policy look
    stale."""
    from litellm.models.mcp_policy import PolicySubject
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob
    from litellm.repositories.mcp_policy_repository import MCPPolicyRepository

    monkeypatch.setenv("DATABASE_URL", parity_database)
    now: Final = datetime.now(timezone.utc)
    with psycopg.connect(parity_database, autocommit=True) as connection:
        for table in _OWN_CLOCKS:
            connection.execute(
                sql.SQL("UPDATE {} SET budget_duration='1d', budget_reset_at=%s").format(sql.Identifier(table)),
                (now - timedelta(hours=1),),
            )
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET budget_duration='1d', budget_reset_at=%s", (now + timedelta(hours=1),)
        )
        connection.execute("UPDATE \"LiteLLM_VerificationToken\" SET user_id='user', team_id='team', budget_id='budget'")
    subject: Final = PolicySubject(key_hash="2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683")
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        before: Final = await MCPPolicyRepository(client).get_fingerprint(subject)
        job: Final = ResetBudgetJob(proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client)
        await job.reset_budget_for_litellm_keys()
        await job.reset_budget_for_litellm_users()
        await job.reset_budget_for_litellm_teams()
        await job.reset_budget_for_litellm_budget_table()
        after: Final = await MCPPolicyRepository(client).get_fingerprint(subject)
    finally:
        await client.db.disconnect()

    with psycopg.connect(parity_database) as connection:
        assert {
            table: connection.execute(
                sql.SQL("SELECT budget_period_start IS NOT NULL FROM {}").format(sql.Identifier(table))
            ).fetchall()
            for table in _OWN_CLOCKS
        } == dict.fromkeys(_OWN_CLOCKS, [(True,)])
    assert after.digest == before.digest


@pytest.mark.parametrize("correction_order", ["before", "after"])
@pytest.mark.asyncio
async def test_baseline_correction_order_preserves_frozen_request_savings(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, correction_order: str
):
    await _assert_legacy_database_parity(
        parity_database, monkeypatch, "success", None, 0.25, "full", correction_order=correction_order
    )


async def _publish_savings_correction(client: PrismaClient, row) -> None:
    from litellm.proxy.route_llm_request import ROUTE_ENDPOINT_MAPPING
    from litellm.proxy.db.baseline_accounting import (
        BaselinePublication,
        DailyBaselineAttribution,
        DailyBaselineTarget,
        _Change,
        _publish,
    )

    metadata_before = (
        await client.writer_db.query_raw(
            'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE request_id=$1', row["request_id"]
        )
    )[0]["metadata"]
    if isinstance(metadata_before, str):
        metadata_before = json.loads(metadata_before)
    change = _Change(
        request_id=row["request_id"],
        publication=BaselinePublication(
            comparison_id="autorouter-baseline:v3:" + "a" * 64,
            comparison_started_at=_NOW.timestamp(),
            status="estimated",
            reason="modeled",
            provenance="modeled",
            actual_spend=0.25,
            baseline_spend=0.575,
        ),
        api_key=row["api_key"],
        session_id="session",
        router_name="router",
        baseline_model="ledger-test",
        covered_delta=0,
        actual_delta=0.0,
        savings_delta=0.2,
        daily=DailyBaselineAttribution(
            date=_NOW.date().isoformat(),
            api_key=row["api_key"],
            model=row["model"],
            custom_llm_provider=row["custom_llm_provider"],
            model_group=row["model_group"],
            endpoint=ROUTE_ENDPOINT_MAPPING.get(row["call_type"]),
            targets=tuple(
                DailyBaselineTarget(entity=entity, entity_id=identity)
                for entity, identity in (
                    ("user", "user"),
                    ("team", "team"),
                    ("org", "org"),
                    ("end_user", "end-user"),
                    ("agent", "agent"),
                    ("tag", "tag"),
                )
            ),
        ),
    )
    async with client.writer_db.tx() as transaction:
        await _publish(transaction, (change,))
    metadata_after = (
        await client.writer_db.query_raw(
            'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE request_id=$1', row["request_id"]
        )
    )[0]["metadata"]
    if isinstance(metadata_after, str):
        metadata_after = json.loads(metadata_after)
    assert metadata_after["autorouter_savings"] == pytest.approx(0.325)
    if "accounting_payload" in row:
        delivery = (await client.writer_db.query_raw(
            'SELECT accounting_payload FROM "LiteLLM_SpendLogDelivery" WHERE request_id=$1', row["request_id"]
        ))[0]["accounting_payload"]
        assert delivery["metadata"]["accounting_savings"]["autorouter"] == pytest.approx(0.125)


@pytest.mark.asyncio
async def test_flag_changes_do_not_reclassify_or_reapply_buffered_rows(
    parity_database: str,
    monkeypatch: pytest.MonkeyPatch,
):
    await _assert_legacy_database_parity(
        parity_database,
        monkeypatch,
        "success",
        None,
        0.25,
        "stripped",
        toggle_after_capture=True,
    )


@pytest.mark.parametrize("entity_type", ["key", "team"])
@pytest.mark.asyncio
async def test_window_seed_excludes_pending_and_parked_but_preserves_legacy_cutoff(
    parity_database: str,
    monkeypatch: pytest.MonkeyPatch,
    entity_type: str,
):
    from datetime import timedelta
    from litellm.proxy.db.budget_window_spend_writer import spend_logs_seed_totals, commit_window_spend_updates

    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        for request_id, cost, offset in (
            ("old-legacy", 2.0, -1),
            ("current-legacy", 5.0, 0),
            ("applied", 3.0, 1),
            ("pending", 7.0, 0),
            ("parked", 11.0, 0),
        ):
            await client.writer_db.execute_raw(
                'INSERT INTO "LiteLLM_SpendLogs" '
                '(request_id,call_type,api_key,team_id,spend,"startTime","endTime") '
                "VALUES ($1,'acompletion','key','team',$2::float8,$3::timestamp,$3::timestamp)",
                request_id,
                cost,
                _NOW + timedelta(seconds=offset),
            )
        for request_id, state in (("applied", "applied"), ("pending", "pending"), ("parked", "parked")):
            await client.writer_db.execute_raw(
                'INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id,request_id,state,accounting_payload,is_batch) '
                'VALUES ($1,$1,$2::"AccountingDeliveryState",$$ {} $$::jsonb,false)',
                request_id,
                state,
            )
        start = _NOW - timedelta(hours=1)
        totals = await spend_logs_seed_totals(client, entity_type, entity_type, start, _NOW)
        assert totals is not None and totals.total == 10.0 and totals.before_batch == 5.0
        unbounded = await spend_logs_seed_totals(client, entity_type, entity_type, start, None)
        assert unbounded is not None and unbounded.total == unbounded.before_batch == 10.0
        await commit_window_spend_updates(
            client,
            (
                {
                    "entity_type": entity_type,
                    "entity_id": entity_type,
                    "window_duration": "1d",
                    "window_start": start.isoformat(),
                    "started_at": _NOW.isoformat(),
                    "spend": 5.0,
                },
            ),
        )
        rows = await client.writer_db.query_raw('SELECT spend FROM "LiteLLM_BudgetWindowSpend"')
        assert rows[0]["spend"] == 10.0
    finally:
        await client.db.disconnect()


@pytest.mark.parametrize("disable_logs", [False, True])
@pytest.mark.asyncio
async def test_batch_claim_failure_queues_an_atomic_retry_and_repeated_retrieve_does_not_charge(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, disable_logs: bool
):
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    writer = DBSpendUpdateWriter()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", disable_logs)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    await client.db.connect()


    try:
        with psycopg.connect(parity_database, autocommit=True) as connection:
            connection.execute(
                'ALTER TABLE "LiteLLM_SpendLogDelivery" ADD CONSTRAINT reject_batch '
                "CHECK (request_id <> 'batch_batch_cost')"
            )
        assert await _retrieve_batch(writer, 0.25)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogs"').fetchone() == (0,)
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery"').fetchone() == (0,)
        assert len(client.spend_log_transactions) == 1
        queued = tuple(client.spend_log_transactions)
        assert "accounting_payload" in queued[0]
        with psycopg.connect(parity_database, autocommit=True) as connection:
            connection.execute('ALTER TABLE "LiteLLM_SpendLogDelivery" DROP CONSTRAINT reject_batch')
        assert await SpendLogsRepository(client).insert_with_deliveries(queued) == 1
        assert await _retrieve_batch(writer, 0.25) is False
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT spend FROM "LiteLLM_VerificationToken" WHERE token=\'2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683\'').fetchone() == (0.25,)
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (0.25,)
            assert connection.execute('SELECT state::text FROM "LiteLLM_SpendLogDelivery"').fetchall() == [("applied",)]
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogs"').fetchone() == (int(not disable_logs),)
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
async def test_failed_claim_over_a_legacy_zero_batch_row_still_charges_it_once(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    client.model_usage_transactions = []
    writer = DBSpendUpdateWriter()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": False})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    await client.db.connect()
    try:
        assert await _retrieve_batch(writer, 0)
        await drain_logging_tasks()
        await SpendLogsRepository(client).insert_with_deliveries(tuple(client.spend_log_transactions))
        client.spend_log_transactions = []
        monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
        with psycopg.connect(parity_database, autocommit=True) as connection:
            assert connection.execute(
                'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id=\'batch_batch_cost\''
            ).fetchall() == [(0.0,)]
            connection.execute('ALTER TABLE "LiteLLM_SpendLogDelivery" RENAME TO "LiteLLM_SpendLogDelivery_unavailable"')
        assert await _retrieve_batch(writer, 0.25)
        queued = tuple(client.spend_log_transactions)
        assert ["accounting_payload" in row for row in queued] == [True]
        with psycopg.connect(parity_database, autocommit=True) as connection:
            connection.execute('ALTER TABLE "LiteLLM_SpendLogDelivery_unavailable" RENAME TO "LiteLLM_SpendLogDelivery"')
        assert await SpendLogsRepository(client).insert_with_deliveries(queued) == 1
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        assert await _retrieve_batch(writer, 0.25) is False
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT spend FROM "LiteLLM_VerificationToken" WHERE token=\'2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683\'').fetchone() == (0.25,)
            assert connection.execute(
                'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id=\'batch_batch_cost\''
            ).fetchall() == [(0.0,)]
            assert connection.execute('SELECT state::text FROM "LiteLLM_SpendLogDelivery"').fetchall() == [("applied",)]
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
async def test_worker_exposes_invalid_accounting_as_delayed_then_parked_work(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    from prometheus_client import REGISTRY
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    writer = DBSpendUpdateWriter()
    await client.db.connect()
    try:
        with psycopg.connect(parity_database, autocommit=True) as connection:
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogDelivery" '
                "(delivery_id, request_id, created_at, accounting_payload, is_batch) "
                "VALUES ('invalid-accounting', 'invalid-accounting', CURRENT_TIMESTAMP - INTERVAL '1 hour', "
                '$$ {"metadata": {"accounting_windows": [{}]}} $$::jsonb, false)'
            )
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        assert REGISTRY.get_sample_value("litellm_accounting_pending") == 1
        assert REGISTRY.get_sample_value("litellm_accounting_parked") == 0
        with psycopg.connect(parity_database, autocommit=True) as connection:
            assert connection.execute(
                'SELECT state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery"'
            ).fetchall() == [("pending", 1, "KeyError")]
            connection.execute(
                'UPDATE "LiteLLM_SpendLogDelivery" SET attempts=4, next_attempt_at=CURRENT_TIMESTAMP'
            )
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        assert REGISTRY.get_sample_value("litellm_accounting_pending") == 0
        assert REGISTRY.get_sample_value("litellm_accounting_parked") == 1
        with psycopg.connect(parity_database) as connection:
            assert connection.execute(
                'SELECT state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery"'
            ).fetchall() == [("parked", 5, "KeyError")]
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (0,)
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
async def test_fallback_charges_only_groups_declared_by_the_served_deployment(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    await _assert_legacy_database_parity(
        parity_database, monkeypatch, "success", None, 0.25, "stripped", fallback_narrowing=True
    )


@pytest.mark.asyncio
async def test_worker_delivers_under_another_leaders_lock_then_cleans_reports_and_releases_its_lock(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    from prometheus_client import REGISTRY
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.caching.redis_cache import RedisCache
    from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_RETENTION_DAYS", "1")
    cache = RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), namespace=uuid.uuid4().hex)
    other_leader = PodLockManager(cache)
    writer = DBSpendUpdateWriter(redis_cache=cache)
    writer.pod_lock_manager.redis_cache = cache
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        reports_before: Final = REGISTRY.get_sample_value("litellm_accounting_batch_seconds_count")
        assert reports_before is not None
        with psycopg.connect(parity_database, autocommit=True) as connection:
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogDelivery" '
                "(delivery_id, request_id, accounting_payload, is_batch, attempts) "
                "VALUES ('fresh', 'fresh', %s::jsonb, false, 0), ('retry', 'retry', %s::jsonb, false, 1)",
                (
                    json.dumps({"spend": 0.25, "metadata": {"accounting_entities": {"user": "user"}}}),
                    json.dumps({"spend": 0.5, "metadata": {"accounting_entities": {"user": "user"}}}),
                ),
            )
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogDelivery" '
                '(delivery_id, request_id, accounting_payload, is_batch, state, applied_at) '
                "VALUES ('expired', 'expired', '{}'::jsonb, false, 'applied', CURRENT_TIMESTAMP - INTERVAL '2 days')"
            )
        assert await other_leader.acquire_lock(cronjob_id="accounting_delivery", allow_reentrant=False)
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute(
                'SELECT request_id, state::text, attempts FROM "LiteLLM_SpendLogDelivery" ORDER BY request_id'
            ).fetchall() == [("expired", "applied", 0), ("fresh", "applied", 0), ("retry", "applied", 1)]
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (0.75,)
        assert REGISTRY.get_sample_value("litellm_accounting_batch_seconds_count") == reports_before
        assert await writer.pod_lock_manager.acquire_lock(cronjob_id="accounting_delivery", allow_reentrant=False) is False
        await other_leader.release_lock(cronjob_id="accounting_delivery")
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute(
                'SELECT request_id, state::text, attempts FROM "LiteLLM_SpendLogDelivery" ORDER BY request_id'
            ).fetchall() == [("fresh", "applied", 0), ("retry", "applied", 1)]
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (0.75,)
        assert REGISTRY.get_sample_value("litellm_accounting_batch_seconds_count") == reports_before + 1
        assert await other_leader.acquire_lock(cronjob_id="accounting_delivery", allow_reentrant=False)
    finally:
        await other_leader.release_lock(cronjob_id="accounting_delivery")
        await client.db.disconnect()
        await cache.disconnect()


async def _retrieve_batch(writer: DBSpendUpdateWriter, cost: float) -> bool:
    return await writer.update_database(
        token="2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683", user_id="user", end_user_id=None, team_id="team", org_id=None,
        kwargs={
            "model": "ledger-test", "call_type": "aretrieve_batch", "litellm_call_id": "batch",
            "litellm_params": {"metadata": {"status": "success", "user_api_key": "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683"}},
        },
        completion_response={"id": "batch", "status": "completed"},
        start_time=_NOW, end_time=_NOW, response_cost=cost,
    )


@pytest.mark.parametrize("ledger_after_zero_row,delivery_unavailable", [(False, False), (True, False), (True, True)])
@pytest.mark.asyncio
async def test_zero_cost_legacy_batch_row_is_charged_once_across_a_flag_change(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, ledger_after_zero_row: bool, delivery_unavailable: bool
):
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    client.model_usage_transactions = []
    writer = DBSpendUpdateWriter()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": False})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    await client.db.connect()
    try:
        assert await _retrieve_batch(writer, 0)
        await drain_logging_tasks()
        monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": ledger_after_zero_row})
        assert await _retrieve_batch(writer, 0.25)
        await drain_logging_tasks()
        assert await _retrieve_batch(writer, 0.25) is False
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (0,)
            assert connection.execute('SELECT spend FROM "LiteLLM_SpendLogs"').fetchall() == [
                (0.0 if ledger_after_zero_row else 0.25,)
            ]
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery"').fetchone() == (
                int(ledger_after_zero_row),
            )
        if delivery_unavailable:
            with psycopg.connect(parity_database, autocommit=True) as connection:
                connection.execute('ALTER TABLE "LiteLLM_SpendLogDelivery" RENAME TO temporarily_unavailable_delivery')
        try:
            await writer.db_update_spend_transaction_handler(client, 0, proxy_server.proxy_logging_obj)
        finally:
            if delivery_unavailable:
                with psycopg.connect(parity_database, autocommit=True) as connection:
                    connection.execute('ALTER TABLE temporarily_unavailable_delivery RENAME TO "LiteLLM_SpendLogDelivery"')
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (0.25,)
            assert connection.execute('SELECT spend, api_requests FROM "LiteLLM_DailyUserSpend"').fetchall() == [(0.25, 2)]
    finally:
        await client.db.disconnect()


@pytest.mark.parametrize("failing_table", [
    "LiteLLM_UserTable", "LiteLLM_VerificationToken", "LiteLLM_TeamTable", "LiteLLM_TeamMembership",
    "LiteLLM_OrganizationMembership", "LiteLLM_OrganizationTable", "LiteLLM_ProjectTable", "LiteLLM_AgentsTable", "LiteLLM_EndUserTable",
])
@pytest.mark.asyncio
async def test_destination_failure_rolls_back_all_earlier_updates_before_retry(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, failing_table: str
):
    await _assert_legacy_database_parity(
        parity_database, monkeypatch, "success", None, 0.25, "full", failing_table=failing_table
    )


@pytest.mark.asyncio
async def test_spend_logs_cleanup_does_not_remove_pending_accounting(parity_database, monkeypatch):
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.proxy.db.db_transaction_queue.spend_log_cleanup import SpendLogCleanup

    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    writer = DBSpendUpdateWriter()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    cleanup = SpendLogCleanup(clock=lambda: 0)
    await client.db.connect()
    try:
        assert await _retrieve_batch(writer, 0.25)
        delete_sql = 'DELETE FROM "LiteLLM_SpendLogs" WHERE request_id IN (SELECT request_id FROM "LiteLLM_SpendLogs" WHERE "startTime" < $1::timestamp LIMIT $2::integer)'
        assert await cleanup._execute_delete_batch(client, delete_sql, _NOW + timedelta(days=1), "LiteLLM_SpendLogs", 60) == 1
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        assert await _retrieve_batch(writer, 0.25) is False
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogs"').fetchone() == (0,)
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=$$user$$').fetchone() == (0.25,)
            assert connection.execute('SELECT state::text FROM "LiteLLM_SpendLogDelivery"').fetchall() == [("applied",)]
    finally:
        await client.db.disconnect()


@pytest.mark.parametrize("mode", ["local", "url", "disabled"])
@pytest.mark.parametrize("receipt_state", ["pending", "parked", "applied", "retained"])
@pytest.mark.asyncio
async def test_ledger_charged_batch_is_not_charged_again_after_flag_disable(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, receipt_state: str, mode: str
):
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    writer = DBSpendUpdateWriter()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", mode == "disabled")
    if mode == "url":
        monkeypatch.setenv("SPEND_LOGS_URL", "http://127.0.0.1:1")
    await client.db.connect()
    try:
        assert await _retrieve_batch(writer, 0)
        assert await _retrieve_batch(writer, 0.25)
        if receipt_state in ("applied", "retained"):
            await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database, autocommit=True) as connection:
            if receipt_state == "retained":
                connection.execute("UPDATE \"LiteLLM_SpendLogDelivery\" SET applied_at = CURRENT_TIMESTAMP - INTERVAL '400 days'")
            if receipt_state == "parked":
                connection.execute('UPDATE "LiteLLM_SpendLogDelivery" SET state=\'parked\'')
        assert await AccountingDeliveryRepository(client.writer_db).cleanup_applied() == 0
        monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": False})
        assert await _retrieve_batch(writer, 0.25) is False
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT spend FROM "LiteLLM_SpendLogs"').fetchall() == (
                [(0.25,)] if mode != "disabled" else []
            )
            expected_spend = 0 if receipt_state == "parked" else 0.25
            expected_state = "parked" if receipt_state == "parked" else "applied"
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (expected_spend,)
            assert connection.execute('SELECT state::text FROM "LiteLLM_SpendLogDelivery"').fetchall() == [(expected_state,)]
    finally:
        await client.db.disconnect()


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("export_status", [200, 500])
@pytest.mark.asyncio
async def test_export_failure_does_not_change_committed_accounting(parity_database, monkeypatch, export_status, disabled):
    requests = asyncio.Queue()

    async def receive(reader, writer):
        header = await reader.readuntil(b"\r\n\r\n")
        length = next(int(line.split(b":", 1)[1]) for line in header.split(b"\r\n") if line.lower().startswith(b"content-length:"))
        body = await reader.readexactly(length)
        await requests.put(json.loads(body))
        writer.write(f"HTTP/1.1 {export_status} Result\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}".encode())
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(receive, "127.0.0.1", 0)
    try:
        port = server.sockets[0].getsockname()[1]
        await _assert_legacy_database_parity(
            parity_database, monkeypatch, "success", None, 0.25, "lean" if disabled else "full",
            export_url=f"http://127.0.0.1:{port}", export_failure=export_status == 500 and not disabled,
        )
        assert requests.qsize() == int(not disabled)
        if disabled:
            return
        exported = await asyncio.wait_for(requests.get(), timeout=5)
        assert len(exported) == 1
        assert exported[0]["spend"] == 0.25
        assert "accounting_payload" not in exported[0]
        assert "accounting_log_disabled" not in exported[0]
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_spend_logs_url_without_an_export_client_keeps_local_logs_and_charges_once(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.proxy.utils import ProxyUpdateSpend

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setenv("SPEND_LOGS_URL", "http://127.0.0.1:1")
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    client.model_usage_transactions = []
    writer = DBSpendUpdateWriter()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    await client.db.connect()
    try:
        assert await writer.update_database(
            token="2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683", user_id="user", end_user_id=None, team_id="team", org_id=None,
            kwargs={
                "model": "ledger-test", "call_type": "acompletion", "litellm_call_id": "url-request",
                "litellm_params": {"metadata": {"status": "success", "user_api_key": "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683"}},
            },
            completion_response=ModelResponse(
                id="url-request", model="ledger-test", usage=Usage(prompt_tokens=10, completion_tokens=5)
            ),
            start_time=_NOW, end_time=_NOW, response_cost=0.25,
        )
        await drain_logging_tasks()
        rows = [
            {key: value.isoformat() if isinstance(value, datetime) else value for key, value in row.items()}
            for row in client.spend_log_transactions
        ]
        client.spend_log_transactions = []
        await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_server.proxy_logging_obj, rows)
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute(
                'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id=\'url-request\''
            ).fetchall() == [(0.25,)]
            assert connection.execute('SELECT state::text FROM "LiteLLM_SpendLogDelivery"').fetchall() == [("applied",)]
            assert connection.execute('SELECT spend FROM "LiteLLM_VerificationToken" WHERE token=\'2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683\'').fetchone() == (0.25,)
    finally:
        await client.db.disconnect()


@contextlib.asynccontextmanager
async def _ledger_client(parity_database: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", parity_database)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    client.model_usage_transactions = []
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    await client.db.connect()
    try:
        yield client
    finally:
        await client.db.disconnect()


async def _record_call(
    writer: DBSpendUpdateWriter,
    call_id: str,
    *,
    token: str = "2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683",
    user: str = "user",
    tags: object = None,
    end_user: str | None = None,
    served: datetime = _NOW,
    cost: float = 0.25,
) -> None:
    metadata = {"status": "success", "user_api_key": token, **({"tags": tags} if tags is not None else {})}
    assert await writer.update_database(
        token=token, user_id=user, end_user_id=end_user, team_id="team", org_id=None,
        kwargs={
            "model": "ledger-test", "call_type": "aembedding", "litellm_call_id": call_id,
            "litellm_params": {"metadata": metadata},
        },
        completion_response=None, start_time=served, end_time=served, response_cost=cost,
    )
    await drain_logging_tasks()


def _wire(rows) -> list[dict[str, object]]:
    return [
        {key: value.isoformat() if isinstance(value, datetime) else value for key, value in row.items()}
        for row in rows
    ]


async def _flush(writer: DBSpendUpdateWriter, client: PrismaClient) -> None:
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.proxy.utils import ProxyUpdateSpend

    rows = _wire(client.spend_log_transactions)
    client.spend_log_transactions = []
    await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_server.proxy_logging_obj, rows)
    await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)


def _key_spend(parity_database: str) -> object:
    with psycopg.connect(parity_database) as connection:
        return connection.execute(
            'SELECT spend FROM "LiteLLM_VerificationToken" WHERE token=%s', ("2c70e12b7a0646f92279f427c7b38e7334d8e5389cff167a1dc30e73f826b683",)
        ).fetchone()


@pytest.mark.asyncio
async def test_requests_sharing_a_client_call_id_are_each_charged_but_a_replay_is_not(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    async with _ledger_client(parity_database, monkeypatch) as client:
        writer = DBSpendUpdateWriter()
        await _record_call(writer, "shared-call-id")
        await _record_call(writer, "shared-call-id")
        buffered = _wire(client.spend_log_transactions)
        await _flush(writer, client)
        assert await SpendLogsRepository(client).insert_with_deliveries(buffered) == 0
        await _flush(writer, client)
        assert _key_spend(parity_database) == (0.5,)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute(
                'SELECT request_id, state::text FROM "LiteLLM_SpendLogDelivery"'
            ).fetchall() == [("shared-call-id", "applied"), ("shared-call-id", "applied")]
            assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogs"').fetchone() == (1,)


@pytest.mark.asyncio
async def test_an_opaque_bearer_token_is_never_stored_in_a_delivery(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    async with _ledger_client(parity_database, monkeypatch) as client:
        writer = DBSpendUpdateWriter()
        await _record_call(writer, "opaque-call", token="opaque-bearer-secret")
        await _flush(writer, client)
        with psycopg.connect(parity_database) as connection:
            stored = connection.execute('SELECT accounting_payload::text, state::text FROM "LiteLLM_SpendLogDelivery"').fetchall()
        assert [state for _, state in stored] == ["applied"]
        assert "opaque-bearer-secret" not in stored[0][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("rust", [False, True], ids=["python", "rust"])
async def test_queued_request_detail_respects_the_policy_at_flush(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, rust: bool,
) -> None:
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.proxy.db.native_database import ServiceLoggingEvents
    from litellm.proxy.db.rust_spend_log_writer import install_rust_spend_log_writer, uninstall_rust_spend_log_writer
    from litellm.proxy.utils import update_spend_logs_job
    from litellm.rust_bridge._rust import DatabaseEndpoint, RustDatabase

    async with _ledger_client(parity_database, monkeypatch) as client:
        writer = DBSpendUpdateWriter()
        native = None
        if rust:
            native = await RustDatabase.connect(
                ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=lambda: None),
                await DatabaseEndpoint.resolve(parity_database, 1),
                None,
            )
        try:
            if native is not None:
                await install_rust_spend_log_writer(client, native, {"use_spend_logs_ledger": True})
            await _record_call(writer, "queued-before-toggle")
            monkeypatch.setattr(proxy_server, "disable_spend_logs", True)

            await update_spend_logs_job(
                prisma_client=client, db_writer_client=None, proxy_logging_obj=proxy_server.proxy_logging_obj,
            )
            await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)

            assert _key_spend(parity_database) == (0.25,)
            with psycopg.connect(parity_database) as connection:
                assert connection.execute(
                    'SELECT request_id, state::text FROM "LiteLLM_SpendLogDelivery"'
                ).fetchall() == [("queued-before-toggle", "applied")]
                assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogs"').fetchone() == (0,)
        finally:
            if native is not None:
                await uninstall_rust_spend_log_writer(client)
                await native.close()


@pytest.mark.asyncio
async def test_an_evicted_spend_log_still_charges_its_request(parity_database: str, monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.utils import enqueue_spend_logs

    async with _ledger_client(parity_database, monkeypatch) as client:
        writer = DBSpendUpdateWriter()
        await _record_call(writer, "evicted-call")
        await _record_call(writer, "kept-call")
        queued = tuple(client.spend_log_transactions)
        client.spend_log_transactions = []
        await enqueue_spend_logs(client, queued, max_bytes=1)
        assert [row.get("accounting_log_disabled") for row in client.spend_log_transactions] == [True, False]
        await _flush(writer, client)
        assert _key_spend(parity_database) == (0.5,)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT request_id FROM "LiteLLM_SpendLogs"').fetchall() == [("kept-call",)]


@pytest.mark.parametrize("isolation_budget", [5, 0], ids=["isolated", "budget_exhausted"])
@pytest.mark.asyncio
async def test_a_spend_log_postgres_rejects_still_charges_its_request_and_the_rest_of_the_batch(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, isolation_budget: int
):
    from prisma.errors import DataError

    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.proxy.utils import _create_spend_logs_with_poison_isolation

    class RejectsOneLog:
        def __init__(self, repository: SpendLogsRepository) -> None:
            self.repository = repository

        async def insert_with_deliveries(self, rows, *, write_spend_logs: bool = True) -> int:
            if any(row["request_id"] == "poison-call" and not row.get("accounting_log_disabled") for row in rows):
                raise DataError({"user_facing_error": {"message": 'invalid byte sequence for encoding "UTF8": 0x00'}})
            return await self.repository.insert_with_deliveries(rows, write_spend_logs=write_spend_logs)

    async with _ledger_client(parity_database, monkeypatch) as client:
        writer = DBSpendUpdateWriter()
        await _record_call(writer, "poison-call")
        await _record_call(writer, "clean-call")
        rows = tuple(client.jsonify_object(row) for row in client.spend_log_transactions)
        client.spend_log_transactions = []
        await _create_spend_logs_with_poison_isolation(RejectsOneLog(SpendLogsRepository(client)), rows, isolation_budget)
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        assert _key_spend(parity_database) == (0.5,)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT request_id FROM "LiteLLM_SpendLogs"').fetchall() == (
                [("clean-call",)] if isolation_budget else []
            )
            assert connection.execute(
                'SELECT state::text, COUNT(*) FROM "LiteLLM_SpendLogDelivery" GROUP BY 1'
            ).fetchall() == [("applied", 2)]


@pytest.mark.asyncio
async def test_a_request_with_a_non_text_tag_is_still_charged(parity_database: str, monkeypatch: pytest.MonkeyPatch):
    async with _ledger_client(parity_database, monkeypatch) as client:
        writer = DBSpendUpdateWriter()
        await _record_call(writer, "tagged-call", tags=[None, "real-tag"])
        await _flush(writer, client)
        assert _key_spend(parity_database) == (0.25,)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute(
                'SELECT tag, spend FROM "LiteLLM_DailyTagSpend" WHERE tag=\'real-tag\''
            ).fetchall() == [("real-tag", 0.25)]


@pytest.mark.parametrize("threshold", ["count", "bytes"])
@pytest.mark.asyncio
async def test_retained_batch_storage_threshold_alerts_without_deleting_receipts(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, threshold: str
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.types.integrations.slack_alerting import AlertType

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setenv("LITELLM_ACCOUNTING_BATCH_DELIVERY_ALERT_COUNT", "1" if threshold == "count" else "1000000")
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_ALERT_BYTES", "1" if threshold == "bytes" else "1073741824")
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    alerts = SimpleNamespace(alerting_handler=AsyncMock())
    await client.db.connect()
    try:
        with psycopg.connect(parity_database, autocommit=True) as connection:
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogDelivery" '
                "(delivery_id, request_id, state, applied_at, accounting_payload, is_batch) "
                "VALUES ('old-batch', 'old-batch', 'applied', CURRENT_TIMESTAMP - INTERVAL '400 days', '{}', true)"
            )
        await flush_accounting_deliveries(DBSpendUpdateWriter(), client, alerts)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT request_id, state::text FROM "LiteLLM_SpendLogDelivery"').fetchall() == [
                ("old-batch", "applied")
            ]
            table_bytes = connection.execute(
                'SELECT pg_total_relation_size(\'"LiteLLM_SpendLogDelivery"\')'
            ).fetchone()[0]
        alerts.alerting_handler.assert_awaited_once_with(
            message=f"Accounting delivery storage requires review. Retained batches=1, table bytes={table_bytes}.",
            level="High", alert_type=AlertType.failed_tracking_spend,
        )
    finally:
        await client.db.disconnect()


@pytest.mark.parametrize("backlog", ["retries", "expired"])
@pytest.mark.parametrize("batch_size", [1, 1100])
@pytest.mark.asyncio
async def test_worker_drains_recovered_and_expired_work_at_its_configured_capacity(
    parity_database, monkeypatch, backlog, batch_size
):
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setenv("LITELLM_ACCOUNTING_DELIVERY_BATCH_SIZE", str(batch_size))
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    writer = DBSpendUpdateWriter()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    await client.db.connect()
    try:
        assert await _retrieve_batch(writer, 0.25)
        with psycopg.connect(parity_database, autocommit=True) as connection:
            if backlog == "retries":
                connection.execute(
                    'INSERT INTO "LiteLLM_SpendLogDelivery" '
                    "(delivery_id, request_id, accounting_payload, is_batch, attempts) "
                    "SELECT 'retry-' || i || '-' || delivery_id, 'retry-' || i, accounting_payload, false, 1 "
                    'FROM "LiteLLM_SpendLogDelivery" CROSS JOIN generate_series(1, 3) i'
                )
            else:
                connection.execute(
                    'INSERT INTO "LiteLLM_SpendLogDelivery" '
                    "(delivery_id, request_id, accounting_payload, is_batch, state, applied_at) "
                    "SELECT 'expired-' || i, 'expired-' || i, '{}', false, 'applied', "
                    "CURRENT_TIMESTAMP - INTERVAL '2 days' FROM generate_series(1, 1100) i"
                )
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (
                0.25 * (1 + min(batch_size, 3)) if backlog == "retries" else 0.25,
            )
            assert connection.execute(
                'SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery" WHERE state=\'pending\' OR request_id LIKE \'expired-%\''
             ).fetchone() == ((3 - min(batch_size, 3)) if backlog == "retries" else max(0, 1100 - batch_size * 2),)
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
async def test_analytics_overflow_across_requests_still_applies_every_charge(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
):
    from litellm.accounting.worker import flush_accounting_deliveries

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    writer = DBSpendUpdateWriter()
    await client.db.connect()
    try:
        assert await _retrieve_batch(writer, 0.25)
        stored = await client.writer_db.query_raw('SELECT to_jsonb(s) AS row FROM "LiteLLM_SpendLogs" s')
        delivery = (await client.writer_db.query_raw('SELECT accounting_payload FROM "LiteLLM_SpendLogDelivery"'))[0][
            "accounting_payload"
        ]
        oversized_savings = {**delivery["metadata"], "compression_savings": {"tokens_saved": 2**62}}
        assert await SpendLogsRepository(client).insert_with_deliveries(
            tuple(
                {
                    **stored[0]["row"],
                    "request_id": f"overflow-{index}",
                    "accounting_payload": {**delivery, "request_id": f"overflow-{index}", "metadata": oversized_savings},
                }
                for index in range(3)
            )
        ) == 3
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        with psycopg.connect(parity_database) as connection:
            assert connection.execute(
                'SELECT state::text, COUNT(*) FROM "LiteLLM_SpendLogDelivery" GROUP BY state'
            ).fetchall() == [("applied", 4)]
            assert connection.execute('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=\'user\'').fetchone() == (1.0,)
            assert connection.execute(
                'SELECT api_requests, compression_saved_tokens FROM "LiteLLM_DailyUserSpend"'
            ).fetchone() == (4, 3 * 2**40)
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ledger,keep_logs,failing_table",
    [
        (True, True, None),
        (True, False, None),
        (False, True, None),
        (False, False, None),
        (True, True, "LiteLLM_DailyCustomerMemberSpend"),
    ],
)
async def test_customer_daily_usage_is_atomic_with_accounting_and_survives_budget_reset(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, ledger: bool, keep_logs: bool, failing_table: str | None
) -> None:
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": ledger})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", not keep_logs)
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    client.spend_log_transactions = []
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    writer = DBSpendUpdateWriter()
    _seed_customer_hierarchy(parity_database)
    await client.db.connect()
    try:
        ids = {"customer_member_id": "member", "customer_team_id": "customer-team", "customer_org_id": "customer-org"}
        request_ids = {f"user_api_key_{key}": value for key, value in ids.items()}
        assert await writer.update_database(
            token="key",
            user_id="user",
            team_id="team",
            org_id="org",
            end_user_id="end-user",
            response_cost=0.25,
            start_time=_NOW,
            end_time=_NOW + timedelta(seconds=1),
            kwargs={
                "model": "ledger-test",
                "custom_llm_provider": "openai",
                "call_type": "acompletion",
                "litellm_call_id": "customer-request",
                "litellm_params": {"metadata": {"status": "success", "user_api_key": "key", **request_ids}},
            },
            completion_response=ModelResponse(
                id="customer-request", model="ledger-test", usage=Usage(prompt_tokens=10, completion_tokens=5)
            ),
        )
        await drain_logging_tasks()
        await SpendLogsRepository(client).insert_with_deliveries(tuple(client.spend_log_transactions))
        if failing_table is not None:
            before_failure = _snapshot(parity_database)
            with psycopg.connect(parity_database) as connection:
                connection.execute(
                    sql.SQL("ALTER TABLE {} ADD CONSTRAINT reject_customer_spend CHECK (spend = 0)").format(
                        sql.Identifier(failing_table)
                    )
                )
            await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
            assert _snapshot(parity_database) == before_failure
            with psycopg.connect(parity_database) as connection:
                assert connection.execute(
                    'SELECT state::text, attempts FROM "LiteLLM_SpendLogDelivery"'
                ).fetchall() == [("pending", 1)]
                for table in (
                    "LiteLLM_CustomerMemberTable",
                    "LiteLLM_CustomerTeamTable",
                    "LiteLLM_CustomerOrganizationTable",
                ):
                    assert connection.execute(
                        sql.SQL("SELECT spend FROM {}").format(sql.Identifier(table))
                    ).fetchall() == [(0.0,)]
                assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_DailyCustomerMemberSpend"').fetchone() == (0,)
                connection.execute(
                    sql.SQL("ALTER TABLE {} DROP CONSTRAINT reject_customer_spend").format(
                        sql.Identifier(failing_table)
                    )
                )
                connection.execute('UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at=CURRENT_TIMESTAMP')
        await writer.db_update_spend_transaction_handler(client, 0, proxy_server.proxy_logging_obj)
        await flush_accounting_deliveries(writer, client, proxy_server.proxy_logging_obj)
        await writer.db_update_spend_transaction_handler(client, 0, proxy_server.proxy_logging_obj)
        tables = ("LiteLLM_CustomerMemberTable", "LiteLLM_CustomerTeamTable", "LiteLLM_CustomerOrganizationTable")
        with psycopg.connect(parity_database) as connection:
            for table in tables:
                assert connection.execute(sql.SQL("SELECT spend FROM {}").format(sql.Identifier(table))).fetchall() == [
                    (0.25,)
                ]
            daily_before = connection.execute(
                'SELECT customer_member_id, customer_team_id, customer_org_id, date, spend, prompt_tokens, completion_tokens, api_requests FROM "LiteLLM_DailyCustomerMemberSpend"'
            ).fetchall()
            assert daily_before == [("member", "customer-team", "customer-org", "2026-11-02", 0.25, 10, 5, 1)]
            logs = connection.execute('SELECT metadata FROM "LiteLLM_SpendLogs"').fetchall()
            assert len(logs) == int(keep_logs)
        job = ResetBudgetJob(proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client)
        with psycopg.connect(parity_database) as connection:
            connection.execute(
                "UPDATE \"LiteLLM_BudgetTable\" SET budget_reset_at=%s WHERE budget_id='budget'",
                (datetime.now(timezone.utc) + timedelta(hours=1),),
            )
        await job.reset_budget_for_litellm_budget_table()
        with psycopg.connect(parity_database) as connection:
            for table in tables:
                assert connection.execute(sql.SQL("SELECT spend FROM {}").format(sql.Identifier(table))).fetchall() == [
                    (0.25,)
                ]
            connection.execute("UPDATE \"LiteLLM_BudgetTable\" SET budget_reset_at=%s WHERE budget_id='budget'", (_NOW,))
        await job.reset_budget_for_litellm_budget_table()
        await job.reset_budget_for_litellm_budget_table()
        with psycopg.connect(parity_database) as connection:
            for table in tables:
                assert connection.execute(sql.SQL("SELECT spend FROM {}").format(sql.Identifier(table))).fetchall() == [
                    (0.0,)
                ]
            assert connection.execute(
                "SELECT budget_reset_at > %s FROM \"LiteLLM_BudgetTable\" WHERE budget_id='budget'", (_NOW,)
            ).fetchall() == [(True,)]
            assert (
                connection.execute(
                    'SELECT customer_member_id, customer_team_id, customer_org_id, date, spend, prompt_tokens, completion_tokens, api_requests FROM "LiteLLM_DailyCustomerMemberSpend"'
                ).fetchall()
                == daily_before
            )
    finally:
        await client.db.disconnect()


def _seed_customer_hierarchy(parity_database: str) -> None:
    with psycopg.connect(parity_database) as connection:
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET max_budget=100, budget_duration='1d', budget_reset_at=%s WHERE budget_id='budget'", (_NOW,)
        )
        connection.execute(
            "INSERT INTO \"LiteLLM_CustomerOrganizationTable\" (customer_org_id, budget_id, created_by, updated_by) VALUES ('customer-org', 'budget', 'test', 'test')"
        )
        connection.execute(
            "INSERT INTO \"LiteLLM_CustomerTeamTable\" (customer_team_id, parent_org_id, budget_id, created_by, updated_by) VALUES ('customer-team', 'customer-org', 'budget', 'test', 'test')"
        )
        connection.execute(
            "INSERT INTO \"LiteLLM_CustomerMemberTable\" (customer_member_id, parent_org_id, parent_team_ids, budget_id, created_by, updated_by) VALUES ('member', 'customer-org', ARRAY['customer-team'], 'budget', 'test', 'test')"
        )


@pytest.mark.asyncio
async def test_customer_budget_reset_keeps_charges_landing_after_the_reset_and_is_not_reapplied(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cascade zeroes the customer rows and advances the budget row's window in one transaction, so a
    second run inside the new window writes nothing, and spend charged after the reset stays."""
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    _seed_customer_hierarchy(parity_database)
    tables = ("LiteLLM_CustomerMemberTable", "LiteLLM_CustomerTeamTable", "LiteLLM_CustomerOrganizationTable")
    with psycopg.connect(parity_database) as connection:
        for table in tables:
            connection.execute(sql.SQL("UPDATE {} SET spend=7").format(sql.Identifier(table)))
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        job = ResetBudgetJob(proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client)
        await job.reset_budget_for_litellm_budget_table()
        with psycopg.connect(parity_database) as connection:
            for table in tables:
                assert connection.execute(sql.SQL("SELECT spend FROM {}").format(sql.Identifier(table))).fetchall() == [
                    (0.0,)
                ]
                connection.execute(sql.SQL("UPDATE {} SET spend=2").format(sql.Identifier(table)))
        await job.reset_budget_for_litellm_budget_table()
        with psycopg.connect(parity_database) as connection:
            for table in tables:
                assert connection.execute(sql.SQL("SELECT spend FROM {}").format(sql.Identifier(table))).fetchall() == [
                    (2.0,)
                ]
            assert connection.execute(
                "SELECT budget_reset_at > %s FROM \"LiteLLM_BudgetTable\" WHERE budget_id='budget'", (_NOW,)
            ).fetchall() == [(True,)]
    finally:
        await client.db.disconnect()


_STAMPED_LINKED_TABLES: Final = (
    "LiteLLM_VerificationToken",
    "LiteLLM_OrganizationTable",
    "LiteLLM_ProjectTable",
    "LiteLLM_TagTable",
    "LiteLLM_ModelAccessGroupBudgetTable",
    "LiteLLM_CustomerOrganizationTable",
)


@pytest.mark.asyncio
async def test_a_tier_reset_starts_the_period_of_rows_with_nothing_to_zero_without_marking_them_updated(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Starting a new period changes nothing anyone edited, so a row with no spend keeps the updated_at its last real
    change left, which the key list sorts by. A key on its own budget clock is not the tier's to start at all."""
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    _seed_customer_hierarchy(parity_database)
    edited_at: Final = datetime(2026, 10, 1, 9, 30)
    with psycopg.connect(parity_database) as connection:
        for table in _STAMPED_LINKED_TABLES:
            connection.execute(
                sql.SQL("UPDATE {} SET budget_id='budget', spend=0, budget_period_start=NULL, updated_at=%s").format(
                    sql.Identifier(table)
                ),
                (edited_at,),
            )
        connection.execute(
            'INSERT INTO "LiteLLM_VerificationToken" (token, budget_id, budget_duration, budget_reset_at, updated_at) '
            "VALUES ('own-clock-key', 'budget', '30d', %s, %s)",
            (datetime.now(timezone.utc) + timedelta(days=10), edited_at),
        )
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        job = ResetBudgetJob(proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client)
        await job.reset_budget_for_litellm_budget_table()
    finally:
        await client.db.disconnect()

    period_start: Final = _NOW.replace(tzinfo=None)
    with psycopg.connect(parity_database) as connection:
        stamped = {
            table: connection.execute(
                sql.SQL("SELECT budget_period_start, updated_at FROM {}").format(sql.Identifier(table))
            ).fetchall()
            for table in _STAMPED_LINKED_TABLES[1:]
        }
        keys = connection.execute(
            'SELECT token, budget_period_start, updated_at FROM "LiteLLM_VerificationToken" ORDER BY token'
        ).fetchall()
    assert stamped == dict.fromkeys(_STAMPED_LINKED_TABLES[1:], [(period_start, edited_at)])
    assert keys == [(_PARITY_KEY, period_start, edited_at), ("own-clock-key", None, edited_at)]


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [True, False])
async def test_customer_member_reset_follows_an_active_override_window_else_the_template(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, expired: bool
) -> None:
    """An unexpired override with its own duration runs the member's window, so the template's reset leaves
    the member alone and the override's reset zeroes it; once the override expires the template's does."""
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    _seed_customer_hierarchy(parity_database)
    now = datetime.now(timezone.utc)
    with psycopg.connect(parity_database) as connection:
        connection.execute(
            'INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, budget_duration, budget_reset_at, created_by, updated_by)'
            " VALUES ('override', 100, '1d', %s, 'test', 'test')",
            (now + timedelta(hours=1),),
        )
        connection.execute(
            'UPDATE "LiteLLM_CustomerMemberTable" SET spend=5, budget_override_id=%s, budget_override_expires_at=%s',
            ("override", now + timedelta(days=-1 if expired else 1)),
        )
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        job = ResetBudgetJob(proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client)
        await job.reset_budget_for_litellm_budget_table()
        with psycopg.connect(parity_database) as connection:
            (spend,) = connection.execute('SELECT spend FROM "LiteLLM_CustomerMemberTable"').fetchone()
            assert spend == (0.0 if expired else 5.0)
            connection.execute(
                "UPDATE \"LiteLLM_BudgetTable\" SET budget_reset_at=%s WHERE budget_id='override'", (_NOW,)
            )
        await job.reset_budget_for_litellm_budget_table()
        with psycopg.connect(parity_database) as connection:
            (spend,) = connection.execute('SELECT spend FROM "LiteLLM_CustomerMemberTable"').fetchone()
            assert spend == 0.0
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entity,table",
    [
        ("org", "LiteLLM_CustomerOrganizationTable"),
        ("team", "LiteLLM_CustomerTeamTable"),
        ("member", "LiteLLM_CustomerMemberTable"),
    ],
)
async def test_customer_budget_reset_reloads_cached_hierarchy_spend(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, entity: str, table: str
) -> None:
    from litellm.proxy.auth.customer_hierarchy_auth import get_customer_hierarchy
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    _seed_customer_hierarchy(parity_database)
    with psycopg.connect(parity_database) as connection:
        connection.execute(sql.SQL("UPDATE {} SET spend=5").format(sql.Identifier(table)))
    client = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        before = await get_customer_hierarchy("member", client, proxy_server.user_api_key_cache)
        assert before is not None
        assert next(scope.spend for scope in before.scopes if scope.key == f"customer_{entity}") == 5.0
        await ResetBudgetJob(
            proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
        ).reset_budget_for_litellm_budget_table()
        after = await get_customer_hierarchy("member", client, proxy_server.user_api_key_cache)
        assert after is not None
        assert tuple(scope.spend for scope in after.scopes) == (0.0, 0.0, 0.0)
    finally:
        await client.db.disconnect()


@pytest.mark.asyncio
async def test_customer_budget_reset_reloads_the_cached_organization_alias_spend(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth.customer_hierarchy_auth import (
        CustomerHierarchyAuth,
        get_customer_organization_hierarchy,
    )
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    _seed_customer_hierarchy(parity_database)
    with psycopg.connect(parity_database) as connection:
        connection.execute("UPDATE \"LiteLLM_CustomerOrganizationTable\" SET spend=5, alias='customer-org-alias'")
    client: Final = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    try:
        before: Final = await get_customer_organization_hierarchy(
            "customer-org-alias", client, proxy_server.user_api_key_cache
        )
        assert isinstance(before, CustomerHierarchyAuth)
        assert tuple(scope.spend for scope in before.scopes) == (5.0,)
        await ResetBudgetJob(
            proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
        ).reset_budget_for_litellm_budget_table()
        after: Final = await get_customer_organization_hierarchy(
            "customer-org-alias", client, proxy_server.user_api_key_cache
        )
        assert isinstance(after, CustomerHierarchyAuth)
        assert tuple(scope.spend for scope in after.scopes) == (0.0,)
    finally:
        await client.db.disconnect()


_COUNTERS_HELD_AT_A_RESET: Final = {
    "LiteLLM_VerificationToken": key_counter(_PARITY_KEY),
    "LiteLLM_TeamMembership": team_member_counter("user", "team"),
    "LiteLLM_OrganizationTable": org_counter("org"),
    "LiteLLM_TagTable": tag_counter("tag"),
    "LiteLLM_ProjectTable": project_counter("project"),
    "LiteLLM_ModelAccessGroupBudgetTable": model_access_group_counter("group"),
}


async def _admission(check: Awaitable[None]) -> str:
    try:
        await check
    except litellm.BudgetExceededError:
        return "refused"
    return "admitted"


async def _org_and_tag_admissions(client: PrismaClient) -> dict[str, str]:
    from litellm.proxy.auth.auth_checks import organization_max_budget_check, tag_max_budget_check_for_tags

    token: Final = UserAPIKeyAuth(token=_PARITY_KEY, org_id="org")
    return {
        "org": await _admission(
            organization_max_budget_check(
                token, None, client, proxy_server.user_api_key_cache, proxy_server.proxy_logging_obj
            )
        ),
        "tag": await _admission(
            tag_max_budget_check_for_tags(
                ("tag",), client, proxy_server.user_api_key_cache, proxy_server.proxy_logging_obj, token
            )
        ),
    }


@pytest.mark.asyncio
async def test_a_reset_admits_a_row_with_no_spend_against_its_new_period_not_the_charge_its_counter_still_held(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A charge served before the reset but not delivered yet sits in the row's spend counter while the row's spend
    is still 0. The reset starts the row's new period whether or not it had spend to zero, so it drops the counter
    too, else admission counts the closed period's charge against the new one."""
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET max_budget=1, budget_duration='1d', budget_reset_at=%s",
            (datetime.now(timezone.utc) - timedelta(hours=2),),
        )
        for table in _COUNTERS_HELD_AT_A_RESET:
            connection.execute(sql.SQL("UPDATE {} SET budget_id='budget'").format(sql.Identifier(table)))
    client: Final = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    counters: Final = tuple(_COUNTERS_HELD_AT_A_RESET.values())
    await client.db.connect()
    database: Final = await Database.open(
        client, parity_database, None, writer_connections=2, reader_connections=0
    )
    try:
        for counter in counters:
            await proxy_server.spend_counter_store.set(counter, 1.5)
        assert await _org_and_tag_admissions(client) == {"org": "refused", "tag": "refused"}

        await ResetBudgetJob(
            proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
        ).reset_budget_for_litellm_budget_table()

        assert await _org_and_tag_admissions(client) == {"org": "admitted", "tag": "admitted"}
        assert {
            table: await proxy_server.get_current_spend(counter_key=counter, fallback_spend=0.0, max_budget=1.0)
            for table, counter in _COUNTERS_HELD_AT_A_RESET.items()
        } == dict.fromkeys(_COUNTERS_HELD_AT_A_RESET, 0.0)
    finally:
        await proxy_server.spend_counter_store.delete(counters)
        await database.aclose()


class _HeldTable:
    """A table whose ``find_many`` waits for ``release`` after reading, so a reset can land mid-load."""

    def __init__(self, table: object, reading: asyncio.Event, release: asyncio.Event) -> None:
        self._table = table
        self._reading = reading
        self._release = release

    async def find_many(self, **kwargs: object) -> object:
        rows: Final = await self._table.find_many(**kwargs)
        self._reading.set()
        await self._release.wait()
        return rows


@pytest.mark.asyncio
async def test_customer_budget_reset_is_not_undone_by_a_hierarchy_load_in_flight(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request that read the member rows before the reset committed finishes loading after the reset
    dropped the cache entry. The spend it read is the closed window's, so the next request reloads."""
    from types import SimpleNamespace

    from litellm.proxy.auth.customer_hierarchy_auth import get_customer_hierarchy
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    _seed_customer_hierarchy(parity_database)
    with psycopg.connect(parity_database) as connection:
        connection.execute('UPDATE "LiteLLM_CustomerMemberTable" SET spend=5')
    client: Final = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    reading, release = asyncio.Event(), asyncio.Event()
    held_client: Final = SimpleNamespace(
        db=SimpleNamespace(
            litellm_customermembertable=client.db.litellm_customermembertable,
            litellm_customerteamtable=_HeldTable(client.db.litellm_customerteamtable, reading, release),
        )
    )
    try:
        in_flight: Final = asyncio.create_task(
            get_customer_hierarchy("member", held_client, proxy_server.user_api_key_cache)
        )
        await reading.wait()
        await ResetBudgetJob(
            proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
        ).reset_budget_for_litellm_budget_table()
        release.set()
        stale: Final = await in_flight
        assert stale is not None
        assert stale.scopes[-1].spend == 5.0
        after: Final = await get_customer_hierarchy("member", client, proxy_server.user_api_key_cache)
        assert after is not None
        assert tuple(scope.spend for scope in after.scopes) == (0.0, 0.0, 0.0)
    finally:
        release.set()
        await client.db.disconnect()


@pytest.mark.asyncio
async def test_customer_budget_reset_is_not_undone_by_an_organization_alias_load_in_flight(
    parity_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from litellm.proxy.auth.customer_hierarchy_auth import (
        CustomerHierarchyAuth,
        get_customer_organization_hierarchy,
    )
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob

    monkeypatch.setenv("DATABASE_URL", parity_database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    _seed_customer_hierarchy(parity_database)
    with psycopg.connect(parity_database) as connection:
        connection.execute("UPDATE \"LiteLLM_CustomerOrganizationTable\" SET spend=5, alias='customer-org-alias'")
    client: Final = PrismaClient(database_url=parity_database, proxy_logging_obj=proxy_server.proxy_logging_obj)
    await client.db.connect()
    reading, release = asyncio.Event(), asyncio.Event()
    held_client: Final = SimpleNamespace(
        db=SimpleNamespace(
            litellm_customerorganizationtable=_HeldTable(client.db.litellm_customerorganizationtable, reading, release)
        )
    )
    try:
        in_flight: Final = asyncio.create_task(
            get_customer_organization_hierarchy("customer-org-alias", held_client, proxy_server.user_api_key_cache)
        )
        await reading.wait()
        await ResetBudgetJob(
            proxy_logging_obj=proxy_server.proxy_logging_obj, prisma_client=client
        ).reset_budget_for_litellm_budget_table()
        release.set()
        stale: Final = await in_flight
        assert isinstance(stale, CustomerHierarchyAuth)
        assert tuple(scope.spend for scope in stale.scopes) == (5.0,)
        after: Final = await get_customer_organization_hierarchy(
            "customer-org-alias", client, proxy_server.user_api_key_cache
        )
        assert isinstance(after, CustomerHierarchyAuth)
        assert tuple(scope.spend for scope in after.scopes) == (0.0,)
    finally:
        release.set()
        await client.db.disconnect()


@pytest.mark.parametrize("ledger_enabled", [False, True])
@pytest.mark.asyncio
async def test_spend_flush_drains_deliveries_stored_by_this_process_even_after_disabling_the_ledger(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, ledger_enabled: bool
):
    from litellm.proxy.utils import ProxyUpdateSpend

    writer: Final = DBSpendUpdateWriter()
    async with _ledger_client(parity_database, monkeypatch) as client:
        await _record_call(writer, "queued-before-flag-change")
        await ProxyUpdateSpend.update_spend_logs(
            0, client, None, proxy_server.proxy_logging_obj, _wire(client.spend_log_transactions)
        )
        monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": ledger_enabled})
        await writer.db_update_spend_transaction_handler(client, 0, proxy_server.proxy_logging_obj)
    with psycopg.connect(parity_database) as connection:
        deliveries: Final = connection.execute('SELECT state::text FROM "LiteLLM_SpendLogDelivery"').fetchall()
    assert deliveries == [("applied",)]
    assert _key_spend(parity_database) == (0.25,)


@pytest.mark.parametrize(
    "ledger, stored, unspent_rows_start",
    [(False, None, False), (False, "delivery", True), (False, "customer_organization", True), (True, None, True)],
    ids=["no_delivery_possible", "delivery_stored", "customer_organization", "ledger_on"],
)
@pytest.mark.asyncio
async def test_a_tier_reset_starts_unspent_rows_only_where_a_charge_can_still_arrive_as_a_stored_delivery(
    parity_database: str, monkeypatch: pytest.MonkeyPatch, ledger: bool, stored: str | None, unspent_rows_start: bool
) -> None:
    from litellm.proxy.common_utils.reset_budget_job import ResetBudgetJob
    from litellm.proxy.spend_tracking.rust_spend_log_rows import drains_spend_logs_ledger
    from litellm.proxy.spend_tracking.spend_logs_ledger_setting import note_spend_logs_delivery_stored

    note_spend_logs_delivery_stored()()
    closed_at: Final = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=2)
    with psycopg.connect(parity_database, autocommit=True) as connection:
        connection.execute(
            "UPDATE \"LiteLLM_BudgetTable\" SET budget_duration='1d', budget_reset_at=%s", (closed_at,)
        )
        connection.execute("UPDATE \"LiteLLM_VerificationToken\" SET budget_id='budget', spend=2")
        connection.execute("INSERT INTO \"LiteLLM_VerificationToken\" (token, budget_id) VALUES ('idle-key', 'budget')")
        connection.execute("UPDATE \"LiteLLM_EndUserTable\" SET budget_id='budget', spend=3")
        connection.execute(
            "INSERT INTO \"LiteLLM_EndUserTable\" (user_id, budget_id) VALUES ('idle-customer', 'budget')"
        )
        if stored == "delivery":
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch) '
                "VALUES ('held', 'held', '{}'::jsonb, false)"
            )
        if stored == "customer_organization":
            connection.execute(
                'INSERT INTO "LiteLLM_CustomerOrganizationTable" (customer_org_id, created_by, updated_by) '
                "VALUES ('customer-org', 'test', 'test')"
            )
    async with _ledger_client(parity_database, monkeypatch) as client:
        monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": ledger})
        await ResetBudgetJob(
            proxy_logging_obj=proxy_server.proxy_logging_obj,
            prisma_client=client,
            deliveries_configured=drains_spend_logs_ledger,
        ).reset_budget_for_litellm_budget_table()
    idle_start: Final = closed_at.replace(tzinfo=None) if unspent_rows_start else None
    with psycopg.connect(parity_database) as connection:
        assert connection.execute(
            'SELECT token, spend, budget_period_start FROM "LiteLLM_VerificationToken" ORDER BY token'
        ).fetchall() == [(_PARITY_KEY, 0.0, closed_at.replace(tzinfo=None)), ("idle-key", 0.0, idle_start)]
        assert connection.execute(
            'SELECT user_id, spend, budget_period_start FROM "LiteLLM_EndUserTable" ORDER BY user_id'
        ).fetchall() == [("end-user", 0.0, closed_at.replace(tzinfo=None)), ("idle-customer", 0.0, idle_start)]
