import json
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

import litellm
from litellm._internal_context import pinned_billing_time
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.prompt_caching_requests import router
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.passthrough_endpoints.pass_through_endpoints import PassthroughStandardLoggingPayload
from tests.unit.proxy.db.fake_prisma_engine import statement_timeout_error, statement_timeout_reads

pytestmark = pytest.mark.usefixtures("local_model_cost_map")

_START: Final = "2026-09-01T00:00:00Z"
_END: Final = "2026-09-02T00:00:00Z"
_URL: Final = "/cost_optimization/prompt_caching/requests"


def _app(role: LitellmUserRoles | None) -> FastAPI:
    application: Final = FastAPI()
    application.include_router(router)

    def caller() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_role=role)

    application.dependency_overrides[user_api_key_auth] = caller
    return application


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [None, LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY])
async def test_non_admin_is_denied_before_database_access(
    role: LitellmUserRoles | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app(role)), base_url="http://test") as client:
        response: Final = await client.get(_URL, params={"start_date": _START, "end_date": _END})
    assert response.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [
    {"filter": "savings"}, {"page_size": 0}, {"page_size": 101}, {"start_date": "invalid"},
    {"cursor_start_time": "invalid", "cursor_request_id": "request"},
    {"cursor_start_time": _START, "cursor_request_id": ""},
])
async def test_invalid_request_is_rejected(params: Mapping[str, str | int]) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(LitellmUserRoles.PROXY_ADMIN)), base_url="http://test"
    ) as client:
        response: Final = await client.get(_URL, params={"start_date": _START, "end_date": _END, **params})
    assert response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{"cursor_start_time": _START}, {"cursor_request_id": "request"}])
async def test_incomplete_cursor_is_rejected(
    params: Mapping[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(LitellmUserRoles.PROXY_ADMIN)), base_url="http://test"
    ) as client:
        response: Final = await client.get(_URL, params={"start_date": _START, "end_date": _END, **params})
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_the_requests_read_is_cancelled_by_postgres_after_30s(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    prisma: Final = MagicMock()
    transaction: Final = statement_timeout_reads(prisma, AsyncMock(return_value=[]))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(LitellmUserRoles.PROXY_ADMIN)), base_url="http://test"
    ) as client:
        response: Final = await client.get(_URL, params={"start_date": _START, "end_date": _END})

    assert response.status_code == 200, response.text
    assert transaction.statements == ("SET LOCAL statement_timeout = 30000",)


@pytest.mark.asyncio
async def test_a_cancelled_requests_read_is_a_503_with_a_date_range_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    prisma: Final = MagicMock()
    statement_timeout_reads(prisma, AsyncMock(side_effect=statement_timeout_error()))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(LitellmUserRoles.PROXY_ADMIN)), base_url="http://test"
    ) as client:
        response: Final = await client.get(_URL, params={"start_date": _START, "end_date": _END})

    assert response.status_code == 503, response.text
    assert response.json() == {
        "detail": {"error": "Prompt caching requests took longer than 30s. Pick a shorter date range"}
    }


@pytest.mark.asyncio
async def test_a_row_with_no_priced_start_reads_its_savings_at_the_finish_it_was_billed_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy import proxy_server

    model: Final = "off-peak-requests-route-savings-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "input_cost_per_token": 0.01,
            "output_cost_per_token": 0.02,
            "cache_read_input_token_cost": 0.001,
            "litellm_provider": "openai",
            "mode": "chat",
            "off_peak_pricing": {
                "hours_utc": "23:00-00:00",
                "priced_at": "request_start",
                "input_cost_per_token": 0.002,
                "cache_read_input_token_cost": 0.0002,
            },
        },
    )
    row: Final = {
        "request_id": "written-before-priced-start",
        "start_time": "2026-12-02T22:59:55+00:00",
        "end_time": "2026-12-02T23:00:05+00:00",
        "model": model,
        "model_id": None,
        "custom_llm_provider": "openai",
        "spend": 0.5,
        "usage_object": {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "prompt_tokens_details": {"text_tokens": 40, "cached_tokens": 60, "cache_creation_tokens": 0},
        },
        "cost_breakdown": {"total_cost": 0.5},
        "gateway_marker": None,
    }
    prisma: Final = MagicMock()
    statement_timeout_reads(prisma, AsyncMock(return_value=[row]))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(LitellmUserRoles.PROXY_ADMIN)), base_url="http://test"
    ) as client:
        response: Final = await client.get(_URL, params={"start_date": _START, "end_date": "2026-12-03T00:00:00Z"})

    assert response.status_code == 200, response.text
    assert response.json()["requests"][0]["net_savings"] == pytest.approx(60 * (0.002 - 0.0002))


_OFF_PEAK_OPENS: Final = datetime(2026, 12, 2, 23, 0, tzinfo=timezone.utc)
_PEAK_INPUT: Final = 0.01
_PEAK_CACHE_READ: Final = 0.001


async def _anthropic_pass_through_spend_row(model: str, started: datetime, finished: datetime) -> Mapping[str, object]:
    local_start: Final = started.astimezone().replace(tzinfo=None)
    local_end: Final = finished.astimezone().replace(tzinfo=None)
    logging_obj: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=local_start,
        litellm_call_id="cached-off-peak-edge",
        function_id="cached-off-peak-edge",
    )
    logging_obj.update_environment_variables(
        model=model, custom_llm_provider="anthropic", optional_params={}, litellm_params={}
    )
    url: Final = "https://api.anthropic.com/v1/messages"
    request_body: Final = {"model": model, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
    response_body: Final = {
        "id": "msg_cached_off_peak_edge",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 10},
    }
    with pinned_billing_time(finished):
        await PassThroughEndpointLogging().pass_through_async_success_handler(
            httpx_response=httpx.Response(200, json=response_body, request=httpx.Request("POST", url)),
            response_body=response_body,
            logging_obj=logging_obj,
            url_route=url,
            result="",
            start_time=local_start,
            end_time=local_end,
            cache_hit=False,
            request_body=request_body,
            passthrough_logging_payload=PassthroughStandardLoggingPayload(
                url=url, request_body=request_body, request_method="POST"
            ),
            custom_llm_provider="anthropic",
        )
    spend_log: Final = get_logging_payload(
        kwargs=logging_obj.model_call_details, response_obj=None, start_time=local_start, end_time=local_end
    )
    metadata: Final = json.loads(spend_log["metadata"])
    return {
        "request_id": spend_log["request_id"],
        "start_time": started,
        "end_time": finished,
        "model": spend_log["model"],
        "model_id": None,
        "custom_llm_provider": "anthropic",
        "spend": spend_log["spend"],
        "usage_object": metadata["usage_object"],
        "cost_breakdown": metadata["cost_breakdown"],
        "gateway_marker": None,
    }


@pytest.mark.asyncio
async def test_a_cached_pass_through_call_that_crosses_into_off_peak_saves_at_the_rates_it_was_billed_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    model: Final = "claude-cached-off-peak-edge-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "input_cost_per_token": _PEAK_INPUT,
            "output_cost_per_token": 0.02,
            "cache_read_input_token_cost": _PEAK_CACHE_READ,
            "litellm_provider": "anthropic",
            "mode": "chat",
            "off_peak_pricing": {
                "hours_utc": "23:00-00:00",
                "priced_at": "request_start",
                "input_cost_per_token": 0.005,
                "output_cost_per_token": 0.01,
                "cache_read_input_token_cost": 0.0001,
            },
        },
    )
    row: Final = await _anthropic_pass_through_spend_row(
        model, _OFF_PEAK_OPENS - timedelta(seconds=1), _OFF_PEAK_OPENS + timedelta(seconds=30)
    )
    prisma: Final = MagicMock()
    statement_timeout_reads(prisma, AsyncMock(return_value=[row]))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(LitellmUserRoles.PROXY_ADMIN)), base_url="http://test"
    ) as client:
        response: Final = await client.get(_URL, params={"start_date": _START, "end_date": "2026-12-03T00:00:00Z"})

    assert response.status_code == 200, response.text
    (request,) = response.json()["requests"]
    assert request["net_savings"] == pytest.approx(1000 * (_PEAK_INPUT - _PEAK_CACHE_READ))
