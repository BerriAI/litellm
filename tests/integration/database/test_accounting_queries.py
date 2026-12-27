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
from tests.integration._support.prisma_clients import connected_proxy_database, connected_proxy_prisma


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


@pytest.mark.asyncio
async def test_unqualified_rollups_keep_the_search_path_but_model_increments_still_target_public() -> None:
    from litellm.proxy.db.tool_table_bulk_upsert import tool_discovery_rows

    with migrated_database() as url:
        write_rows(
            """DO $$
               DECLARE relation text;
               BEGIN
                 EXECUTE 'CREATE SCHEMA ' || quote_ident(current_user);
                 FOREACH relation IN ARRAY ARRAY['LiteLLM_DailyRequestErrors','LiteLLM_DailyGuardrailMetrics',
                                                'LiteLLM_ToolTable','LiteLLM_ShadowEvalFunnel']
                 LOOP
                   EXECUTE 'CREATE TABLE ' || quote_ident(current_user) || '.' || quote_ident(relation)
                        || ' (LIKE public.' || quote_ident(relation) || ' INCLUDING ALL)';
                 END LOOP;
               END $$""",
            (),
            database_url=url,
        )
        day: Final = "2026-06-03"
        async with connected_proxy_database(url) as client:
            await rows.DailyRequestErrorsRowsRepository(client).add_request_errors(
                [
                    {
                        "date": day,
                        "api_key": "a",
                        "team_id": "",
                        "user_id": "",
                        "model_group": "",
                        "status_code": 429,
                        "failed_requests": 1,
                    }
                ]
            )
            await rows.ToolRowsRepository(client).record_discoveries(tool_discovery_rows([{"tool_name": "lookup"}]))
            await rows.ShadowEvalFunnelRowsRepository(client).add_funnel_events("leg", 1, 0, 0, 0, 0)
            metrics: Final = rows.DailyGuardrailMetricsRowsRepository(client)
            await metrics.add_counts("old", day, 1, 1, 0, 0)
            await metrics.add_timed_counts("new", day, 1, 1, 0, 0, 2.0, 1)
        assert read_rows(
            """SELECT (SELECT count(*) FROM "LiteLLM_DailyRequestErrors") AS errors,
                      (SELECT count(*) FROM "LiteLLM_ToolTable") AS tools,
                      (SELECT count(*) FROM "LiteLLM_ShadowEvalFunnel") AS legs,
                      (SELECT array_agg(guardrail_id) FROM "LiteLLM_DailyGuardrailMetrics") AS unqualified,
                      (SELECT array_agg(guardrail_id) FROM public."LiteLLM_DailyGuardrailMetrics") AS qualified""",
            (),
            database_url=url,
        ) == [{"errors": 1, "tools": 1, "legs": 1, "unqualified": ["old"], "qualified": ["new"]}]


@pytest.mark.asyncio
async def test_selected_deployments_keep_their_exact_dimensions_and_daily_totals_include_the_whole_gateway(
    writer: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints import model_insights_endpoints as insights

    start: Final = "2026-05-05"
    end: Final = "2026-05-06"
    write_rows(
        """INSERT INTO "LiteLLM_DailyModelUsage" (date,model_group,model,custom_llm_provider,task_type,spend,
            prompt_tokens,completion_tokens,request_count,successful_requests,failed_requests,updated_at)
           VALUES ('2026-05-05','g','one','host','chat',2,4,6,3,2,1,NOW()),
                  ('2026-05-06','g','one','host','chat',4,2,7,2,2,0,NOW()),
                  ('2026-05-05','g','one','other','chat',1,0,2,1,1,0,NOW()),
                  ('2026-05-04','g','one','host','chat',12,4,8,4,4,0,NOW())""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(insights, "MODEL_INSIGHTS_TOP_MODELS", 1)
        admin: Final = UserAPIKeyAuth(user_role="proxy_admin")
        overview: Final = await insights.get_model_insights(admin, start, end, "spend")
        tasks: Final = await insights.get_model_insight_tasks(admin, start, end, "spend")
    (top,) = overview.top_models
    assert (top.provider, top.spend, top.requests, top.prompt_tokens, top.completion_tokens, top.failed_requests) == (
        "host",
        6,
        5,
        6,
        13,
        1,
    )
    assert [(r.date, r.provider, r.spend) for r in overview.daily] == [(start, "host", 2), (end, "host", 4)]
    assert [(r.date, r.spend) for r in overview.daily_totals] == [(start, 3), (end, 4)]
    (task,) = tasks.tasks
    assert (task.task_type, task.value, task.provider, task.share) == ("chat", 7, "host", 100)


@pytest.mark.asyncio
async def test_agent_reports_preserve_exact_tag_precedence_wildcards_and_untagged_aggregation(
    writer: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints import user_agent_analytics_endpoints as agents

    day: Final = datetime.now(timezone.utc).date().isoformat()
    token: Final = uuid.uuid4().hex
    write_rows(
        "INSERT INTO \"LiteLLM_VerificationToken\" (token,user_id,models) VALUES (%s,'reader','{}')",
        (token,),
        database_url=writer,
    )
    write_rows(
        """INSERT INTO "LiteLLM_DailyTagSpend" (id,api_key,date,tag,api_requests,successful_requests,
                                              prompt_tokens,completion_tokens,spend,updated_at)
           SELECT gen_random_uuid()::text,%s,%s,tag,n,n,n,2*n,n/2.0,NOW()
             FROM (VALUES ('User-Agent:cli_1',2),('User-Agent:cliX1',3),('internal',9)) AS v(tag,n)""",
        (token, day),
        database_url=writer,
    )
    write_rows(
        """INSERT INTO "LiteLLM_DailyUserSpend" (id,api_key,user_id,date,api_requests,successful_requests,updated_at)
           VALUES (gen_random_uuid()::text,%s,'reader',%s,10,8,NOW())""",
        (token, day),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        admin: Final = UserAPIKeyAuth(user_role="proxy_admin")
        tags: Final = ["User-Agent:cli_1"]
        daily: Final = await agents.get_daily_active_users("CLI_1", None, admin)
        assert {r.tag for r in daily.results} == {"User-Agent:cli_1", "User-Agent:cliX1"}
        for read in (agents.get_weekly_active_users, agents.get_monthly_active_users):
            (period,) = (await read("internal", tags, admin)).results
            assert (period.tag, period.active_users) == ("User-Agent:cli_1", 1)
            assert (
                period.period_start and period.period_end and period.period_start[:10] <= day <= period.period_end[:10]
            )
        (summary,) = (await agents.get_tag_summary(day, day, "internal", tags, admin)).results
        assert (summary.unique_users, summary.total_requests, summary.total_tokens, summary.total_spend) == (
            1,
            2,
            6,
            1.0,
        )
        distinct: Final = await agents.get_distinct_user_agent_tags(admin)
        assert set(tags) <= {r.tag for r in distinct.results}
        (plain,) = (await agents.get_per_user_analytics(None, None, 1, 20, admin)).results
        (filtered,) = (await agents.get_per_user_analytics("cli_1", None, 1, 20, admin)).results
        (chosen,) = (await agents.get_per_user_analytics("internal", tags, 1, 20, admin)).results
        assert (plain.user_agent, plain.total_requests, plain.successful_requests) == ("User-Agent:cliX1", 10, 8)
        assert (filtered.user_agent, filtered.total_requests, filtered.total_tokens) == ("User-Agent:cli_1", 2, 6)
        assert filtered == chosen


@pytest.mark.asyncio
async def test_audit_filters_apply_to_both_json_images_and_hide_an_author_that_is_a_key(writer: str) -> None:
    write_rows(
        """INSERT INTO "LiteLLM_AuditLog"
               (id, updated_at, changed_by, changed_by_api_key, action, table_name, object_id, before_value, updated_values)
           SELECT id, stamp::timestamp, actor, key, 'update', kind, 'project', old::jsonb, new::jsonb
           FROM (VALUES
               ('a','2026-05-05 01:00','reader','first','mcp','{"team_id":"Abc42"}','{"token":"match"}'),
               ('b','2026-05-05 01:01','reader','second','mcp','{"token":"match"}','{"team_id":"Ab_42"}'),
               ('c','2026-05-05 01:01','reader','third','mcp','{"team_id":4242,"token":"match"}',NULL),
               ('d','2026-05-05 01:00','reader','fourth','mcp',NULL,'{"team_id":"Abc42","token":"other"}'),
               ('e','2026-05-05 01:02','reader','fifth','mcp','{"team_id":"Abc42","token":"match"}',NULL),
               ('f','2026-05-05 01:00','reader','sixth','private','{"team_id":"Abc42","token":"match"}',NULL),
               ('g','2026-05-05 01:01','author','author','mcp','{"team_id":"abc42","token":"match"}',NULL)
           ) AS v(id,stamp,actor,key,kind,old,new)""",
        (),
        database_url=writer,
    )
    filters: Final = {
        "object_team_id": "Ab_42",
        "object_key_hash": "ma%h",
        "start_date": "2026-05-05T10:00:00+09:00",
        "end_date": "2026-05-05T10:01:00+09:00",
    }
    visible: Final = ("mcp",)
    async with connected_proxy_database(writer) as client:
        audit: Final = rows.AuditLogRowsRepository(client)
        assert await audit.count_search(filters, None) == 3
        assert await audit.count_search(filters, visible) == 2
        (first,) = await audit.search_page(filters, visible, "id", True, 1, 0)
        (second,) = await audit.search_page(filters, visible, "id", True, 1, 1)
        assert (first.id, second.id) == ("b", "a")
        assert not await audit.search_page(filters, visible, "id", True, 1, 2)
        escaped: Final = {**filters, "object_team_id": r"Ab\_42"}
        assert [row.id for row in await audit.search_page(escaped, visible, "id", False, 2, 0)] == ["b"]
        strings: Final = {**filters, "object_team_id": "%"}
        assert [row.id for row in await audit.search_page(strings, visible, "id", False, 5, 0)] == ["a", "b", "g"]
        for query in ({"search": "author"}, {"changed_by": "author"}, {"search": "second"}):
            assert await audit.count_search(query, None) == 1
            assert await audit.count_search(query, visible) == 0
            assert not await audit.search_page(query, visible, "updated_at", False, 5, 0)


@pytest.fixture(scope="module")
def shadowed_database() -> Iterator[str]:
    with migrated_database() as url:
        write_rows(
            """DO $$
               DECLARE relation text;
               BEGIN
                 EXECUTE 'CREATE SCHEMA ' || quote_ident(current_user);
                 FOREACH relation IN ARRAY ARRAY['LiteLLM_Config','LiteLLM_ManagedFileTable','LiteLLM_DailyGuardrailMetrics',
                     'LiteLLM_UserTable','LiteLLM_TeamTable','LiteLLM_VerificationToken','LiteLLM_BudgetTable']
                 LOOP
                   EXECUTE 'CREATE TABLE ' || quote_ident(current_user) || '.' || quote_ident(relation)
                        || ' (LIKE public.' || quote_ident(relation) || ' INCLUDING ALL)';
                 END LOOP;
               END $$""",
            (),
            database_url=url,
        )
        yield url


@pytest.mark.asyncio
async def test_customer_budget_update_validates_the_limits_it_locked_before_replacing_them(
    shadowed_database: str,
) -> None:
    from pydantic import ValidationError

    from litellm.proxy.management_helpers.customer_hierarchy import CustomerHierarchyStore
    from litellm.types.proxy.management_endpoints.customer_hierarchy import Budget

    budget_id: Final = uuid.uuid4().hex
    write_rows(
        """INSERT INTO public."LiteLLM_BudgetTable" (budget_id, max_budget, budget_limits, created_by, updated_by)
           VALUES (%s, 7, '[]', 'owner', 'owner')""",
        (budget_id,),
        database_url=shadowed_database,
    )
    write_rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, budget_limits, created_by, updated_by)
           VALUES (%s, 3, '{}', 'owner', 'owner')""",
        (budget_id,),
        database_url=shadowed_database,
    )
    async with connected_proxy_prisma(shadowed_database) as reference:
        model: Final = await reference.db.litellm_budgettable.find_unique(where={"budget_id": budget_id})
        assert model is not None and model.max_budget == 7
        assert await reference.db.query_raw(
            'SELECT max_budget FROM "LiteLLM_BudgetTable" WHERE budget_id = $1', budget_id
        ) == [{"max_budget": 3}]
    patch: Final = Budget(max_budget=12, budget_limits=None)
    async with connected_proxy_database(shadowed_database) as client:
        with pytest.raises(ValidationError):
            async with transactions.transaction(client) as tx:
                store: Final = CustomerHierarchyStore(tx, datetime.now(timezone.utc), premium_user=True)
                await store.update_budget(budget_id, patch, "editor")
        assert read_rows(
            'SELECT max_budget, updated_by FROM public."LiteLLM_BudgetTable" WHERE budget_id = %s',
            (budget_id,),
            database_url=shadowed_database,
        ) == [{"max_budget": 7, "updated_by": "owner"}]
        write_rows(
            """UPDATE "LiteLLM_BudgetTable" SET budget_limits = '[]' WHERE budget_id = %s""",
            (budget_id,),
            database_url=shadowed_database,
        )
        async with transactions.transaction(client) as retry:
            retried: Final = CustomerHierarchyStore(retry, datetime.now(timezone.utc), premium_user=True)
            assert await retried.update_budget(budget_id, patch, "editor") == budget_id
    assert read_rows(
        'SELECT max_budget, updated_by FROM public."LiteLLM_BudgetTable" WHERE budget_id = %s',
        (budget_id,),
        database_url=shadowed_database,
    ) == [{"max_budget": 12, "updated_by": "editor"}]


@pytest.mark.asyncio
async def test_revision_claims_follow_the_unqualified_writer(shadowed_database: str) -> None:
    async with connected_proxy_database(shadowed_database) as client:
        config: Final = rows.ConfigRowsRepository(client)
        assert await config.initialize_revision("notice", '{"revision":1}', 0) == 1
        assert await config.change_revision("notice", '{"revision":2}', 1) == 1
        assert await config.change_revision("notice", '{"revision":3}', 1) == 0
    assert read_rows(
        """SELECT param_value FROM "LiteLLM_Config" WHERE param_name = 'notice'""",
        (),
        database_url=shadowed_database,
    ) == [{"param_value": {"revision": 2}}]


@pytest.mark.asyncio
async def test_only_model_scoped_file_pages_read_the_unqualified_table(shadowed_database: str) -> None:
    write_rows(
        """INSERT INTO "LiteLLM_ManagedFileTable" (id,unified_file_id,model_mappings,updated_at)
                VALUES ('a','visible','{"model":"first"}',NOW());
           INSERT INTO public."LiteLLM_ManagedFileTable" (id,unified_file_id,model_mappings,updated_at)
                VALUES ('b','ordinary','{"model":"second"}',NOW())""",
        (),
        database_url=shadowed_database,
    )
    async with connected_proxy_database(shadowed_database) as client:
        files: Final = rows.ManagedFileRowsRepository(client)
        (ordinary,) = await files.visible_file_page(True, None, None, None, None, True, 10)
        (scoped,) = await files.visible_file_page(True, None, None, ["model"], None, True, 10)
        assert (ordinary.unified_file_id, scoped.unified_file_id) == ("ordinary", "visible")


@pytest.mark.asyncio
async def test_counts_only_guardrail_reads_switch_schema_only_when_public_lacks_latency(shadowed_database: str) -> None:
    day: Final = "2026-06-04"
    async with connected_proxy_database(shadowed_database) as client:
        metrics: Final = rows.DailyGuardrailMetricsRowsRepository(client)
        await metrics.add_counts("legacy", day, 3, 3, 0, 0)
        await metrics.add_timed_counts("timed", day, 5, 5, 0, 0, 8.0, 5)
        (timed,) = await metrics.daily_metrics(day, day, True, None)
        assert (timed.guardrail_id, timed.latency_count) == ("timed", 5)
        assert await metrics.first_record_by_guardrail_id("legacy") is None
        write_rows(
            """ALTER TABLE public."LiteLLM_DailyGuardrailMetrics" DROP COLUMN latency_count, DROP COLUMN total_latency_ms""",
            (),
            database_url=shadowed_database,
        )
        (old,) = await metrics.daily_metrics(day, day, True, None)
        assert (old.guardrail_id, old.requests_evaluated, old.latency_count) == ("legacy", 3, 0)
        assert await metrics.first_record_by_guardrail_id("legacy") == old
        assert await metrics.first_record_by_guardrail_id("timed") is None


@pytest.mark.asyncio
async def test_mixed_reset_pages_route_credit_and_guarded_spend_separately_from_model_updates(
    shadowed_database: str,
) -> None:
    from litellm.repositories.unit_of_work import spend_reset_unit_of_work

    write_rows(
        """INSERT INTO "LiteLLM_UserTable" (user_id,spend) VALUES ('charged',5),('plain',7),('credit',9);
           INSERT INTO public."LiteLLM_UserTable" (user_id,spend) VALUES ('charged',5),('plain',7),('credit',9);
           INSERT INTO "LiteLLM_TeamTable" (team_id,spend) VALUES ('charged',5),('plain',7);
           INSERT INTO public."LiteLLM_TeamTable" (team_id,spend) VALUES ('charged',5),('plain',7);
           INSERT INTO "LiteLLM_VerificationToken" (token,spend) VALUES ('charged',5),('plain',7);
           INSERT INTO public."LiteLLM_VerificationToken" (token,spend) VALUES ('charged',5),('plain',7)""",
        (),
        database_url=shadowed_database,
    )
    async with connected_proxy_database(shadowed_database) as client:
        async with spend_reset_unit_of_work(client) as page:
            page.users.queue_credit_reset(
                "credit", datetime(2026, 6, 4, tzinfo=timezone.utc), None, 1, 1, 8, None, None
            )
            for group in (page.keys, page.users, page.teams):
                group.queue_spend_reset(
                    "charged",
                    datetime(2026, 6, 4, tzinfo=timezone.utc),
                    3,
                    None,
                    expected_max_budget=None,
                    expected_budget_duration=None,
                )
                group.queue_spend_reset("plain", None, 2, None, expected_max_budget=None, expected_budget_duration=None)
    assert read_rows(
        """SELECT 'key' AS kind, l.spend AS raw, p.spend AS model FROM "LiteLLM_VerificationToken" l
             JOIN public."LiteLLM_VerificationToken" p USING(token)
           UNION ALL SELECT 'user', l.spend, p.spend FROM "LiteLLM_UserTable" l
             JOIN public."LiteLLM_UserTable" p USING(user_id)
           UNION ALL SELECT 'team', l.spend, p.spend FROM "LiteLLM_TeamTable" l
             JOIN public."LiteLLM_TeamTable" p USING(team_id)
           ORDER BY kind,raw""",
        (),
        database_url=shadowed_database,
    ) == [
        {"kind": "key", "raw": 2, "model": 5},
        {"kind": "key", "raw": 7, "model": 5},
        {"kind": "team", "raw": 2, "model": 5},
        {"kind": "team", "raw": 7, "model": 5},
        {"kind": "user", "raw": 2, "model": 5},
        {"kind": "user", "raw": 7, "model": 5},
        {"kind": "user", "raw": 8, "model": 9},
    ]
