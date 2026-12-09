import json
from datetime import date

import httpx
import pytest
from google.protobuf.json_format import ParseDict
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest

from litellm.proxy.spend_tracking.external_usage.otel import ClaudeCodeOTelSource
from litellm.proxy.spend_tracking.external_usage.sources import ClaudeCodeUsageSource, CursorUsageSource, Usage

DAY = date(2026, 2, 1)


@pytest.mark.asyncio
async def test_claude_code_reads_every_page_and_ignores_api_actors():
    actor = {"type": "user_actor", "email_address": "developer@example.com"}
    model = {
        "model": "model-a",
        "estimated_cost": {"amount": 120, "currency": "USD"},
        "tokens": {"input": 9, "output": 11, "cache_read": 15, "cache_creation": 17},
    }

    def report(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/organizations/usage_report/claude_code"
        assert request.url.params["starting_at"] == DAY.isoformat()
        assert request.headers["x-api-key"] == "<ADMIN_KEY>"
        if "page" not in request.url.params:
            return httpx.Response(
                200,
                json={
                    "data": [{"actor": {"type": "api_actor"}, "model_breakdown": [model]}],
                    "has_more": True,
                    "next_page": "second",
                },
            )
        assert request.url.params["page"] == "second"
        return httpx.Response(
            200,
            json={
                "data": [{"actor": actor, "model_breakdown": [model]}],
                "has_more": False,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(report)) as client:
        rows = [row async for row in ClaudeCodeUsageSource(client, "<ADMIN_KEY>").fetch_day(DAY)]

    assert rows == [Usage("developer@example.com", "model-a", 1.2, 9, 11, 15, 17)]


@pytest.mark.asyncio
async def test_cursor_uses_inclusive_utc_day_and_preserves_zero_charged_cost():
    first_ms = 1769904000000
    last_ms = first_ms + 86_400_000 - 1
    event = {
        "userEmail": "developer@example.com",
        "model": "model-a",
        "chargedCents": 0,
        "tokenUsage": {
            "inputTokens": 2,
            "outputTokens": 3,
            "cacheReadTokens": 5,
            "cacheWriteTokens": 7,
            "totalCents": 60,
        },
    }

    def events(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/teams/filtered-usage-events"
        payload = json.loads(request.content)
        assert (payload["startDate"], payload["endDate"]) == (first_ms, last_ms)
        if payload["page"] == 1:
            return httpx.Response(
                200,
                json={
                    "usageEvents": [{**event, "timestamp": str(last_ms + 1)}],
                    "pagination": {"hasNextPage": True},
                },
            )
        assert payload["page"] == 2
        return httpx.Response(
            200,
            json={
                "usageEvents": [{**event, "timestamp": str(last_ms)}],
                "pagination": {"hasNextPage": False},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(events)) as client:
        rows = [row async for row in CursorUsageSource(client, "<ADMIN_KEY>").fetch_day(DAY)]

    assert rows == [Usage("developer@example.com", "model-a", 0, 2, 3, 5, 7, 1)]


@pytest.mark.parametrize("protobuf", [False, True], ids=["json", "protobuf"])
def test_otel_imports_only_api_requests_with_attributable_usage(protobuf):
    request = {
        "body": {"stringValue": "claude_code.api_request"},
        "attributes": [
            {"key": "event.timestamp", "value": {"stringValue": f"{DAY.isoformat()}T01:00:00Z"}},
            {"key": "model", "value": {"stringValue": "model-a"}},
            {"key": "cost_usd", "value": {"doubleValue": 0.5}},
            {"key": "input_tokens", "value": {"intValue": "3"}},
            {"key": "cache_read_tokens", "value": {"intValue": "42"}},
        ],
    }
    export = {
        "resourceLogs": [
            {
                "resource": {"attributes": [{"key": "user.email", "value": {"stringValue": "developer@example.com"}}]},
                "scopeLogs": [
                    {
                        "logRecords": [
                            request,
                            {**request, "body": {"stringValue": "claude_code.user_prompt"}},
                            {
                                **request,
                                "attributes": [
                                    *request["attributes"],
                                    {"key": "user.email", "value": {"stringValue": ""}},
                                ],
                            },
                        ]
                    }
                ],
            }
        ]
    }
    payload = (
        ParseDict(export, ExportLogsServiceRequest()).SerializeToString() if protobuf else json.dumps(export).encode()
    )

    assert tuple(ClaudeCodeOTelSource().parse(payload, protobuf=protobuf)) == (
        (DAY, Usage("developer@example.com", "model-a", 0.5, 3, 0, 42, 0, 1)),
    )
