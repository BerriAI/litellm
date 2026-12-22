import asyncio
from datetime import datetime, timezone
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import HTTPException, Response

import litellm
from litellm.llms.pass_through.typesafe_logging_handler import TypeSafePassthroughLoggingHandler
from litellm.proxy._types import LiteLLMRoutes, UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import bivia_proxy_route
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    EndpointType,
    HttpPassThroughEndpointHelpers,
    InitPassThroughEndpointHelpers,
)


def test_bivia_route_is_registered_in_mapped_pass_through_routes() -> None:
    assert "/bivia" in LiteLLMRoutes.mapped_pass_through_routes.value
    assert InitPassThroughEndpointHelpers.is_registered_pass_through_route(route="/bivia/v1/systemone") is True
    assert InitPassThroughEndpointHelpers.is_registered_pass_through_route(route="/bivia/ground") is True


@pytest.mark.parametrize(
    ("url", "expected"),
    (
        ("https://api.articul8.ai/bivia/v1/systemone", EndpointType.DECISIONS),
        ("https://api.articul8.ai/bivia/boolean", EndpointType.DECISIONS),
        ("https://api.articul8.ai/bivia/extract", EndpointType.DECISIONS),
        ("https://api.articul8.ai/bivia/ground", EndpointType.DECISIONS),
        ("https://api.articul8.ai/bivia/audio/attribute", EndpointType.DECISIONS),
        ("https://api.articul8.ai/bivia/ds", EndpointType.DECISIONS),
        ("https://api.articul8.ai/bivia/health", EndpointType.GENERIC),
        ("https://api.articul8.ai/bivia/v1/models", EndpointType.GENERIC),
    ),
)
def test_bivia_get_endpoint_type_classifies_decision_routes(url: str, expected: EndpointType) -> None:
    assert HttpPassThroughEndpointHelpers.get_endpoint_type(url=url, custom_llm_provider="bivia") == expected


@pytest.mark.parametrize(
    ("method", "endpoint"),
    (
        ("GET", "metrics"),
        ("GET", "stats"),
        ("POST", "admin/tune"),
        ("POST", "generate"),
        ("GET", "v1/systemone"),
        ("POST", "health"),
    ),
)
def test_bivia_proxy_route_rejects_disallowed_endpoints_with_404(method: str, endpoint: str) -> None:
    fake_request = MagicMock()
    fake_request.method = method

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            bivia_proxy_route(
                endpoint=endpoint,
                request=fake_request,
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            )
        )
    assert exc_info.value.status_code == 404


def test_bivia_proxy_route_strips_v1_from_api_base_and_forwards_allowed_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as mod

    monkeypatch.setenv("A8_API_KEY", "a8-proxy-key")
    monkeypatch.setenv("BIVIA_API_BASE", "https://api.articul8.ai/bivia/v1/")
    monkeypatch.setattr(mod.passthrough_endpoint_router, "get_proxy_wide_credentials", lambda custom_llm_provider: None)

    captured: dict[str, object] = {}

    def _fake_create_pass_through_route(**kwargs: object):
        captured.update(kwargs)

        async def _handler(req: object, resp: Response, auth: object) -> Response:
            return Response(status_code=200, content=b'{"ok": true}')

        return _handler

    monkeypatch.setattr(mod, "create_pass_through_route", _fake_create_pass_through_route)

    fake_request = MagicMock()
    fake_request.method = "POST"

    response = asyncio.run(
        bivia_proxy_route(
            endpoint="v1/systemone",
            request=fake_request,
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
        )
    )
    assert response.status_code == 200
    assert captured["target"] == "https://api.articul8.ai/bivia/v1/systemone"
    assert captured["custom_llm_provider"] == "bivia"
    assert captured["custom_headers"] == {"Authorization": "Bearer a8-proxy-key"}


@pytest.mark.parametrize(
    ("url_route", "response_body", "expected_prompt_tokens", "expected_billed_tokens", "expected_model"),
    (
        (
            "/bivia/v1/systemone",
            {
                "model": "dec-1",
                "answers": {"q": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 48, "output_tokens": 0, "billable_tokens": 1000},
            },
            48,
            1000,
            "bivia/dec-1",
        ),
        (
            "/bivia/boolean",
            {
                "model": "dec-1",
                "answer": True,
                "input_tokens": 48,
                "billable_tokens": 1000,
            },
            48,
            1000,
            "bivia/dec-1",
        ),
        (
            "/bivia/ground",
            {
                "boxes": [{"x1": 10, "y1": 20, "x2": 100, "y2": 200}],
                "input_tokens": 312,
                "billable_tokens": 1000,
            },
            312,
            1000,
            "bivia/dec-1",
        ),
        (
            "/bivia/health",
            {"status": "ok"},
            0,
            0,
            "bivia/dec-1",
        ),
    ),
    ids=("systemone_nested_usage", "boolean_top_level_tokens", "ground_without_model", "health_zero_cost"),
)
def test_bivia_passthrough_logging_handler_tracks_actual_tokens_and_billable_cost(
    url_route: str,
    response_body: dict[str, object],
    expected_prompt_tokens: int,
    expected_billed_tokens: int,
    expected_model: str,
) -> None:
    expected_rate = float(litellm.model_cost["bivia/dec-1"]["input_cost_per_token"])
    now = datetime.now(timezone.utc)
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.litellm_call_id = "call-bivia-1"

    result = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=httpx.Response(status_code=200, json=response_body),
        response_body=response_body,
        logging_obj=logging_obj,
        url_route=url_route,
        result="",
        start_time=now,
        end_time=now,
        cache_hit=False,
        request_body={},
        custom_llm_provider="bivia",
    )

    kwargs = result["kwargs"]
    assert kwargs["model"] == expected_model
    assert kwargs["combined_usage_object"].prompt_tokens == expected_prompt_tokens
    assert kwargs["response_cost"] == pytest.approx(expected_billed_tokens * expected_rate)
