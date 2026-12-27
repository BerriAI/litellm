import asyncio
import uuid
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from typing import Final

import pytest

from litellm.proxy.db.gateway_request_tracking import commit_gateway_requests_to_db
from litellm.proxy.db.request_error_tracking import commit_request_errors_to_db
from litellm.proxy.db.spend_log_tool_index import ToolUsageTransaction, flush_tool_usage_transactions
from litellm.repositories import rows, transactions
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
async def test_concurrent_reports_count_each_status_and_include_the_legacy_totals_once(writer: str) -> None:
    from litellm.types.proxy.gateway_requests import GatewayRequestCounts, GatewayRequestKey
    from litellm.types.proxy.request_errors import RequestErrorKey

    day: Final = "2026-05-02"
    route: Final = uuid.uuid4().hex
    counts: Final = {
        GatewayRequestKey(day, "llm", route): GatewayRequestCounts(2, 3),
        GatewayRequestKey(day, "llm", route, 200): GatewayRequestCounts(1, 0),
        GatewayRequestKey(day, "llm", route, 429): GatewayRequestCounts(0, 4),
        GatewayRequestKey(day, "llm", route, 500): GatewayRequestCounts(0, 1),
    }
    failures: Final = {
        RequestErrorKey(day, route, "", "user", "group", status): num for status, num in ((429, 4), (500, 1))
    }
    async with connected_proxy_database(writer) as client:
        for result in await asyncio.gather(
            commit_gateway_requests_to_db(prisma_client=client, snapshot=counts),
            commit_gateway_requests_to_db(prisma_client=client, snapshot=dict(reversed(counts.items()))),
            commit_request_errors_to_db(prisma_client=client, snapshot=failures),
            commit_request_errors_to_db(prisma_client=client, snapshot=dict(reversed(failures.items()))),
        ):
            assert result == {}
    assert read_rows(
        'SELECT successful_requests,failed_requests FROM "LiteLLM_DailyGatewayRequests" WHERE route=%s',
        (route,),
        database_url=writer,
    ) == [{"successful_requests": 6, "failed_requests": 16}]
    assert (
        read_rows(
            'SELECT status_code,failed_requests FROM "LiteLLM_DailyGatewayFailedRequests" WHERE route=%s ORDER BY status_code',
            (route,),
            database_url=writer,
        )
        == read_rows(
            'SELECT status_code,failed_requests FROM "LiteLLM_DailyRequestErrors" WHERE api_key=%s ORDER BY status_code',
            (route,),
            database_url=writer,
        )
        == [{"status_code": 429, "failed_requests": 8}, {"status_code": 500, "failed_requests": 2}]
    )


@pytest.mark.asyncio
async def test_rejected_route_total_also_rolls_back_the_status_breakdown(writer: str) -> None:
    from litellm.types.proxy.gateway_requests import GatewayRequestCounts, GatewayRequestKey

    key: Final = GatewayRequestKey("2026-05-02", "llm", uuid.uuid4().hex, 429)
    counts: Final = {key: GatewayRequestCounts(1, 1)}
    write_rows(
        """INSERT INTO "LiteLLM_DailyGatewayRequests" (date,category,route,successful_requests,updated_at)
           VALUES (%s,%s,%s,9223372036854775807,NOW())""",
        (key.date, key.category, key.route),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        assert await commit_gateway_requests_to_db(prisma_client=client, snapshot=counts) == counts
    assert (
        read_rows(
            'SELECT * FROM "LiteLLM_DailyGatewayFailedRequests" WHERE route=%s', (key.route,), database_url=writer
        )
        == []
    )


@pytest.mark.asyncio
async def test_discovery_updates_usage_without_overwriting_the_owner_or_policy(writer: str) -> None:
    from litellm.proxy.db.tool_registry_writer import batch_upsert_tools, list_tools, update_tool_policy

    name: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        assert (
            await batch_upsert_tools(
                client, [{"tool_name": name, "origin": "mcp_server", "created_by": "first", "call_count": 2}]
            )
            == ()
        )
        before: Final = await update_tool_policy(client, name, "admin", input_policy="trusted")
        assert before is not None
        assert await batch_upsert_tools(client, [{"tool_name": name, "created_by": "second", "call_count": 3}]) == ()
        (found,) = await list_tools(client, input_policy="trusted")
        assert await list_tools(client, input_policy="untrusted") == []
    assert (found.tool_id, found.call_count, found.origin, found.created_by, found.updated_by, found.output_policy) == (
        before.tool_id,
        5,
        "mcp_server",
        "first",
        "admin",
        before.output_policy,
    )


@pytest.mark.asyncio
async def test_each_invoked_tool_gets_the_full_usage_and_a_repeated_index_write_is_safe(
    writer: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints.tool_management_endpoints import get_tool_spend

    at: Final = datetime(2026, 5, 2, 11, tzinfo=timezone.utc)
    day: Final = at.date().isoformat()
    first: Final = ToolUsageTransaction(uuid.uuid4().hex, day, at, ("alpha", "beta"), 0.25, 7)
    second: Final = ToolUsageTransaction(uuid.uuid4().hex, day, at, ("alpha",), 1, 13)
    async with connected_proxy_database(writer) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        await flush_tool_usage_transactions(client, (first, second))
        assert (
            await rows.SpendLogToolIndexRowsRepository(client).index_tools(
                [{"request_id": first.request_id, "tool_name": "alpha", "start_time": at}]
            )
            == 0
        )
        await flush_tool_usage_transactions(
            client, (ToolUsageTransaction(uuid.uuid4().hex, day, at, ("beta",), 0.5, 11),)
        )
        summary: Final = await get_tool_spend(UserAPIKeyAuth(user_role="proxy_admin"), day, day)
    assert [(item.tool_name, item.spend, item.call_count, item.total_tokens) for item in summary.by_tool] == [
        ("alpha", 1.25, 2, 20),
        ("beta", 0.75, 2, 18),
    ]
    assert [(item.date, item.tool_name, item.spend) for item in summary.daily] == [
        (day, "alpha", 1.25),
        (day, "beta", 0.75),
    ]
    assert read_rows(
        'SELECT tool_name FROM "LiteLLM_SpendLogToolIndex" WHERE request_id=%s ORDER BY tool_name',
        (first.request_id,),
        database_url=writer,
    ) == [{"tool_name": "alpha"}, {"tool_name": "beta"}]


@pytest.mark.asyncio
async def test_a_locked_tool_total_rolls_back_the_other_total_but_keeps_the_index(
    writer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.db import rollup_lock_timeout

    monkeypatch.setattr(rollup_lock_timeout, "SPEND_ROLLUP_LOCK_TIMEOUT_MS", 100)
    txn: Final = ToolUsageTransaction(
        uuid.uuid4().hex, "2026-05-03", datetime(2026, 5, 3, tzinfo=timezone.utc), ("available", "locked"), 1, 5
    )

    day: Final = "2026-05-03"
    totals: Final = tuple(
        {"date": day, "tool_name": name, "spend": 1.0, "total_tokens": 5, "request_count": 1}
        for name in ("available", "locked")
    )
    async with connected_proxy_database(writer) as client:
        await rows.DailyToolSpendRowsRepository(client).add_daily_totals(totals)
        async with transactions.transaction(client) as owner:
            await rows.DailyToolSpendRowsRepository(owner).add_daily_totals(totals[1:])
            with pytest.raises(transactions.QueryFailure) as rejected:
                await flush_tool_usage_transactions(client, (txn,), n_retry_times=0)
            assert rejected.value.sqlstate == "55P03"
    assert read_rows(
        'SELECT count(*) AS n FROM "LiteLLM_SpendLogToolIndex" WHERE request_id=%s',
        (txn.request_id,),
        database_url=writer,
    ) == [{"n": 2}]
    assert read_rows(
        'SELECT tool_name,request_count FROM "LiteLLM_DailyToolSpend" WHERE date=%s ORDER BY tool_name',
        (day,),
        database_url=writer,
    ) == [{"tool_name": "available", "request_count": 1}, {"tool_name": "locked", "request_count": 2}]


@pytest.mark.asyncio
async def test_guardrail_events_count_each_run_but_keep_one_index_and_funnel_buckets_stay_separate(writer: str) -> None:
    from litellm.proxy.guardrails.usage_tracking import PendingRollups, process_spend_logs_guardrail_usage

    request: Final = uuid.uuid4().hex
    rule: Final = uuid.uuid4().hex
    entry: Final = {"guardrail_id": rule, "guardrail_status": "passed", "duration": 0.125}
    log: Final = {
        "request_id": request,
        "startTime": "2026-05-03T02:30:00+04:00",
        "metadata": {"guardrail_information": [entry, {**entry, "guardrail_status": "blocked", "policy_id": "scope"}]},
    }
    async with connected_proxy_database(writer) as client:
        for _ in range(2):
            await process_spend_logs_guardrail_usage(client, [log], pending=PendingRollups())
        funnel: Final = rows.ShadowEvalFunnelRowsRepository(client)
        await funnel.add_funnel_events(request, 1, 2, 3, 4, 5)
        await funnel.add_funnel_events(request, 2, 2, 0, 3, 6)
    assert read_rows(
        """SELECT date,requests_evaluated,passed_count,blocked_count,total_latency_ms,latency_count
           FROM "LiteLLM_DailyGuardrailMetrics" WHERE guardrail_id=%s""",
        (rule,),
        database_url=writer,
    ) == [
        {
            "date": "2026-05-02",
            "requests_evaluated": 4,
            "passed_count": 2,
            "blocked_count": 2,
            "total_latency_ms": 500,
            "latency_count": 4,
        }
    ]
    assert read_rows(
        """SELECT policy_id, start_time = TIMESTAMP '2026-05-02 22:30:00' AS correct
           FROM "LiteLLM_SpendLogGuardrailIndex" WHERE request_id=%s""",
        (request,),
        database_url=writer,
    ) == [{"policy_id": "scope", "correct": True}]
    assert read_rows(
        """SELECT not_sampled,same_model,unjudgeable,shed,withheld
           FROM "LiteLLM_ShadowEvalFunnel" WHERE job_id=%s""",
        (request,),
        database_url=writer,
    ) == [{"not_sampled": 3, "same_model": 4, "unjudgeable": 3, "shed": 7, "withheld": 11}]


@pytest.mark.asyncio
async def test_latest_model_health_keeps_deployments_separate_and_reads_json_and_time(writer: str) -> None:
    from litellm.proxy.db.health_check_latest import fetch_latest_health_checks_for_models, query_latest_health_checks

    at: Final = datetime(2026, 5, 2, 12, 30, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        repository: Final = rows.HealthCheckRowsRepository(client)
        for name, deployment, age in (("first", "a", 0), ("first", "a", 1), ("first", "b", 2), ("second", None, 3)):
            await repository.record_health_check(
                {
                    "model_name": name,
                    "model_id": deployment,
                    "status": "healthy",
                    "details": {"age": age},
                    "checked_at": at - timedelta(seconds=age),
                }
            )
        page: Final = await fetch_latest_health_checks_for_models(client, ("first",))
        all_rows: Final = await query_latest_health_checks(client)
    assert [(r.model_id, r.details, r.checked_at) for r in page] == [
        ("a", {"age": 0}, at),
        ("b", {"age": 2}, at - timedelta(seconds=2)),
    ]
    assert [(r.model_id, r.model_name) for r in all_rows] == [("a", "first"), ("b", "first"), (None, "second")]


@pytest.mark.asyncio
async def test_window_cutoffs_filter_each_spend_scope_independently(writer: str) -> None:
    from litellm.proxy.db.spend_counter_reseed import SpendCounterReseed

    write_rows(
        """INSERT INTO "LiteLLM_SpendLogs" (request_id,call_type,api_key,team_id,"user",spend,"startTime","endTime")
           SELECT gen_random_uuid()::text,'chat',k,t,u,c,ts,ts
           FROM (VALUES ('a','one','me',5,TIMESTAMP '2026-05-01 23:59:59.999'),
                        ('a','one','me',1,TIMESTAMP '2026-05-02'),
                        ('b','one','me',2,TIMESTAMP '2026-05-02 00:10'),
                        ('b','two','me',4,TIMESTAMP '2026-05-02 01:00')) AS v(k,t,u,c,ts)""",
        (),
        database_url=writer,
    )
    at: Final = datetime.fromisoformat("2026-05-02T02:00:00+02:00")
    async with connected_proxy_database(writer) as client:
        read: Final = SpendCounterReseed.window_from_spend_logs
        assert await read(client, "Key", "a", at) == 1
        assert await read(client, "Team", "one", at) == 3
        assert await read(client, "User", "me", at) == 7
        assert await read(client, "User", "missing", at) == 0


@pytest.mark.asyncio
async def test_reports_aggregate_users_across_keys_and_select_active_non_null_tags(writer: str) -> None:
    from litellm.proxy.roi_calculator.sync import read_spend

    day: Final = date(2026, 5, 2)
    write_rows(
        """INSERT INTO "LiteLLM_DailyUserSpend" (id, user_id, api_key, date, spend, api_requests, updated_at)
           VALUES ('one','reader','a','2026-05-02',0.25,2,NOW()),('two','reader','b','2026-05-02',1.5,4,NOW()),
                  ('older','reader','a','2026-05-01',6,1,NOW())""",
        (),
        database_url=writer,
    )
    write_rows(
        """INSERT INTO "LiteLLM_DailyTagSpend" (id, api_key, date, tag, model, api_requests, updated_at)
           SELECT gen_random_uuid()::text,k,'2026-05-02',tag,model,c,NOW()
           FROM (VALUES ('a','x','m',1),('a','x','m',2),('a','y','m',0),
                        ('a',NULL,'m',1),('a','z','other',1),('b','t','m',1)) AS v(k,tag,model,c)""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        (report,) = await read_spend(client, day, day)
        assert (report["user_id"], report["spend"], report["requests"]) == ("reader", 1.75, 6)
        tags: Final = await rows.DailyTagSpendRowsRepository(client).deprecation_tags(
            ("a",), "m", day.isoformat(), day.isoformat()
        )
        assert list(tags) == [{"api_key": "a", "tag": "x"}]
