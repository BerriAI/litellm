from datetime import datetime
from typing import Final, Literal
from unittest.mock import MagicMock

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.typesafe_passthrough_logging_handler import (
    TypeSafePassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging


@pytest.fixture(autouse=True)
def local_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))


def _response() -> httpx.Response:
    return httpx.Response(
        200,
        request=httpx.Request("POST", "https://api.typesafe.ai/v1/systemone"),
        json={"model": "jev-1.13.0"},
    )


def _logging_obj() -> MagicMock:
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    return logging_obj


def _handler_result(response_body: dict, request_body: dict) -> dict:
    return TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body=response_body,
        logging_obj=_logging_obj(),
        url_route="https://api.typesafe.ai/v1/systemone",
        result='{"answers": {}}',
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        request_body=request_body,
        custom_llm_provider="typesafe",
    )


def test_uses_registry_pricing_and_standard_usage():
    logging_obj = _logging_obj()
    model_key = "typesafe/jev-1.13.0"
    model_cost = litellm.model_cost[model_key]
    response = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body={"model": "jev-1.13.0", "usage": {"input_tokens": 312, "output_tokens": 48}},
        logging_obj=logging_obj,
        url_route="https://api.typesafe.ai/v1/systemone",
        result='{"answers": {}}',
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        request_body={"model": "jev-latest"},
        custom_llm_provider="typesafe",
    )

    expected_cost = 312 * model_cost["input_cost_per_token"] + 48 * model_cost["output_cost_per_token"]
    assert response["kwargs"]["response_cost"] == pytest.approx(expected_cost)
    assert response["kwargs"]["combined_usage_object"].prompt_tokens == 312
    assert response["kwargs"]["combined_usage_object"].completion_tokens == 48
    assert response["kwargs"]["combined_usage_object"].total_tokens == 360


def test_uses_decisions_pricing_fields_when_the_row_has_them(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "nimble-latest"
    pricing: Final = {
        "input_cost_per_token": 1.0,
        "input_cost_per_token_decisions": 2.0,
        "output_cost_per_token": 1.0,
        "output_cost_per_token_decisions": 3.0,
        "litellm_provider": "bespoke",
        "mode": "chat",
    }
    monkeypatch.setitem(litellm.model_cost, f"bespoke/{model}", pricing)
    result: Final = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body={"model": model, "usage": {"input_tokens": 2, "output_tokens": 1}},
        logging_obj=_logging_obj(),
        url_route="https://api.bespoke.example/v1/systemone",
        result='{"answers": {}}',
        start_time=datetime(2000, 1, 1),
        end_time=datetime(2000, 1, 1),
        cache_hit=False,
        request_body={"model": model},
        custom_llm_provider="bespoke",
    )

    assert result["kwargs"]["response_cost"] == pytest.approx(7.0)


def test_falls_back_to_request_model_when_response_model_is_missing():
    result = _handler_result(
        {"usage": {"input_tokens": 10, "output_tokens": 2}},
        {"model": "jev-latest"},
    )

    model_cost = litellm.model_cost["typesafe/jev-latest"]
    expected_cost = 10 * model_cost["input_cost_per_token"] + 2 * model_cost["output_cost_per_token"]
    assert result["kwargs"]["model"] == "typesafe/jev-latest"
    assert result["kwargs"]["response_cost"] == pytest.approx(expected_cost)


def test_call_naming_no_model_is_logged_as_unknown_and_never_priced_as_a_registry_model():
    result = _handler_result({"usage": {"input_tokens": 10, "output_tokens": 2}}, {})

    assert result["kwargs"]["model"] == "typesafe/unknown"
    assert result["kwargs"]["response_cost"] == 0.0


def test_missing_usage_is_zero_cost():
    result = _handler_result({"model": "jev-1.13.0"}, {"model": "jev-latest"})

    assert result["kwargs"]["response_cost"] == 0.0


def test_records_model_provider_and_cost_on_logging_details():
    logging_obj = _logging_obj()
    result = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body={"model": "jev-1.13.0", "usage": {"input_tokens": 1, "output_tokens": 0}},
        logging_obj=logging_obj,
        url_route="https://api.typesafe.ai/v1/systemone",
        result="{}",
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        request_body={"model": "jev-latest"},
        custom_llm_provider="typesafe",
    )

    assert result["kwargs"]["model"] == "typesafe/jev-1.13.0"
    assert result["kwargs"]["custom_llm_provider"] == "typesafe"
    assert result["kwargs"]["response_cost"] > 0
    assert logging_obj.model_call_details["model"] == "typesafe/jev-1.13.0"
    assert logging_obj.model_call_details["custom_llm_provider"] == "typesafe"
    assert logging_obj.model_call_details["response_cost"] == result["kwargs"]["response_cost"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("decisions", "evaluation"), ids=("decisions", "legacy-evaluation"))
@pytest.mark.parametrize("guardrail_cost", [0.0, 0.25])
@pytest.mark.parametrize("metadata_slot", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize(
    "provider,requested,routing_model",
    [
        ("laya", "english", "multilingual"),
        ("laya", "english", None),
        ("bespoke", "nimble-latest", None),
        ("bespoke", "bespokelabs/Bespoke-Nimble-9B", None),
    ],
)
async def test_oss_gateway_accounts_for_checkpoint_usage_and_registered_cost(
    monkeypatch: pytest.MonkeyPatch,
    routing_model: str | None,
    metadata_slot: str,
    guardrail_cost: float,
    provider: str,
    requested: str,
    mode: Literal["decisions", "evaluation"],
) -> None:
    checkpoint: Final = routing_model or requested
    model: Final = f"{provider}/{checkpoint}"
    input_rate: Final = 0.002
    output_rate: Final = 0.005
    pricing_row: Final = {
        "input_cost_per_token": input_rate,
        "output_cost_per_token": output_rate,
        "litellm_provider": provider,
        "mode": mode,
    }
    monkeypatch.setitem(litellm.model_cost, model, pricing_row)
    start: Final = datetime.now()
    logging_obj: Final = Logging(
        model=requested,
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=start,
        litellm_call_id="oss-accounting",
        function_id="oss-accounting",
        kwargs={},
    )
    from fastapi import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": f"/{provider}/v1/systemone",
            "headers": [],
            "query_string": b"",
        }
    )
    auth: Final = UserAPIKeyAuth(
        api_key="oss-budget-key",
        token="oss-budget-key",
        model_max_budget={f"{provider}/{requested}": {"budget_limit": 0.01, "time_period": "1d"}},
    )
    request_body: Final = {"model": requested, metadata_slot: {"model_group": "unbounded-client-choice"}}
    logging_kwargs: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=auth,
        logging_obj=logging_obj,
        passthrough_logging_payload={"url": f"https://{provider}.test/v1/systemone"},
        _parsed_body=request_body,
    )
    logging_kwargs["litellm_params"]["metadata"]["standard_logging_guardrail_information"] = [
        {"guardrail_name": "trusted-hook", "guardrail_cost": guardrail_cost},
    ]
    logging_obj.update_environment_variables(
        model=requested,
        user="unknown",
        optional_params={},
        litellm_params=logging_kwargs["litellm_params"],
        call_type="pass_through_endpoint",
    )
    body: Final = {
        "model": "laya-rl-agent" if provider == "laya" else requested,
        "usage": {"input_tokens": 10, "output_tokens": 3},
        **({"routing": {"model": routing_model}} if routing_model else {}),
    }
    normalized: Final = PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=httpx.Response(
            200, request=httpx.Request("POST", f"https://{provider}.test/v1/systemone"), json=body
        ),
        response_body=body,
        request_body={"model": requested},
        logging_obj=logging_obj,
        url_route=f"https://{provider}.test/v1/systemone",
        result="{}",
        start_time=start,
        end_time=datetime.now(),
        cache_hit=False,
        custom_llm_provider=provider,
        **logging_kwargs,
    )
    logged: Final = normalized["kwargs"]
    expected_cost: Final = 10 * input_rate + 3 * output_rate
    assert (logged["model"], logged["custom_llm_provider"]) == (model, provider)
    assert logged["response_cost"] == pytest.approx(expected_cost)
    assert logged["combined_usage_object"].model_dump(exclude_none=True) == {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
    }
    assert logging_obj.model_call_details["model"] == model
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(expected_cost)
    assert logged["standard_logging_object"]["model"] == model
    assert logged["standard_logging_object"]["model_group"] == f"{provider}/{requested}"
    assert logged["standard_logging_object"]["response_cost"] == pytest.approx(expected_cost + guardrail_cost)

    from litellm.caching.caching import DualCache
    from litellm.exceptions import BudgetExceededError
    from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter

    budget_limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(DualCache())
    assert await budget_limiter.is_key_within_model_budget(auth, f"{provider}/{requested}")
    await budget_limiter.async_log_success_event(logged, None, start, datetime.now())
    with pytest.raises(BudgetExceededError):
        await budget_limiter.is_key_within_model_budget(auth, f"{provider}/{requested}")


def test_openrouter_decisions_response_uses_provider_cost_without_cost_map_row(
    monkeypatch: pytest.MonkeyPatch,
):
    logging_obj = _logging_obj()
    cost: Final = 1.5834e-5
    monkeypatch.delitem(litellm.model_cost, "openrouter/typesafe/jev-1.13", raising=False)
    response = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body={
            "model": "typesafe/jev-1.13-20260917",
            "usage": {"input_tokens": 282, "output_tokens": 20, "cost": cost},
        },
        logging_obj=logging_obj,
        url_route="https://openrouter.ai/api/alpha/decisions",
        result='{"answers": {}}',
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        request_body={"model": "typesafe/jev-1.13"},
        custom_llm_provider="openrouter",
    )

    assert response["kwargs"]["model"] == "openrouter/typesafe/jev-1.13-20260917"
    assert response["kwargs"]["custom_llm_provider"] == "openrouter"
    assert response["kwargs"]["response_cost"] == cost
    assert response["kwargs"]["combined_usage_object"].prompt_tokens == 282
    assert response["kwargs"]["combined_usage_object"].completion_tokens == 20
    assert response["kwargs"]["combined_usage_object"].total_tokens == 302


@pytest.mark.parametrize("reported_cost", [float("nan"), float("inf")])
def test_openrouter_non_finite_cost_logs_the_token_price(monkeypatch: pytest.MonkeyPatch, reported_cost: float) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openrouter/typesafe/jev-1.13",
        {"input_cost_per_token": 1.0, "output_cost_per_token": 3.0, "litellm_provider": "openrouter", "mode": "chat"},
    )
    logging_obj: Final = _logging_obj()

    result: Final = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body={
            "model": "typesafe/jev-1.13-20260917",
            "usage": {"input_tokens": 2, "output_tokens": 1, "cost": reported_cost},
        },
        logging_obj=logging_obj,
        url_route="https://openrouter.ai/api/alpha/decisions",
        result='{"answers": {}}',
        start_time=datetime(2000, 1, 1),
        end_time=datetime(2000, 1, 1),
        cache_hit=False,
        request_body={"model": "typesafe/jev-1.13"},
        custom_llm_provider="openrouter",
    )

    assert result["kwargs"]["response_cost"] == pytest.approx(5.0)
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(5.0)


def test_success_handler_dispatches_openrouter_to_the_shared_handler():
    logging_obj = _logging_obj()
    normalized = PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=_response(),
        response_body={
            "model": "typesafe/jev-1.13-20260917",
            "usage": {"input_tokens": 282, "output_tokens": 20},
        },
        request_body={"model": "typesafe/jev-1.13"},
        logging_obj=logging_obj,
        url_route="https://openrouter.ai/api/alpha/decisions",
        result="{}",
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        custom_llm_provider="openrouter",
    )

    assert normalized["kwargs"]["custom_llm_provider"] == "openrouter"
    assert normalized["kwargs"]["model"] == "openrouter/typesafe/jev-1.13-20260917"


@pytest.mark.parametrize("route", ["alpha/decisions", "alpha/extractions"])
def test_success_handler_bills_openrouter_alpha_routes_from_the_reported_cost(route: str) -> None:
    cost: Final = 8.36e-6
    normalized: Final = PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=_response(),
        response_body={
            "model": "typesafe/jev-1.13-20260917",
            "usage": {"input_tokens": 209, "output_tokens": 3, "cost": cost},
        },
        request_body={"model": "typesafe/jev-1.13"},
        logging_obj=_logging_obj(),
        url_route=f"https://openrouter.ai/api/{route}",
        result="{}",
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        custom_llm_provider="openrouter",
    )

    logged: Final = normalized["kwargs"]["standard_logging_object"]
    assert (logged["model"], logged["response_cost"], logged["prompt_tokens"], logged["completion_tokens"]) == (
        "openrouter/typesafe/jev-1.13-20260917",
        cost,
        209,
        3,
    ), route


def test_success_handler_skips_typesafe_pricing_for_non_decisions_openrouter_routes():
    logging_obj = _logging_obj()
    normalized = PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=_response(),
        response_body={
            "model": "typesafe/jev-1.13-20260917",
            "usage": {"input_tokens": 282, "output_tokens": 20},
        },
        request_body={"model": "typesafe/jev-1.13"},
        logging_obj=logging_obj,
        url_route="https://openrouter.ai/api/v1/chat/completions",
        result="{}",
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        custom_llm_provider="openrouter",
    )

    assert normalized["standard_logging_response_object"] is None
    assert "combined_usage_object" not in normalized["kwargs"]
    assert normalized["kwargs"].get("model") != "openrouter/typesafe/jev-1.13-20260917"


def test_eu_jev_decision_is_priced_from_its_registry_row():
    model_cost: Final = litellm.model_cost["eu_jev/eu-jeff-1.0.0"]
    response: Final = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body={"model": "eu-jeff-1.0.0", "usage": {"input_tokens": 64, "output_tokens": 0}},
        logging_obj=_logging_obj(),
        url_route="https://eu-jev.com/v1/systemone",
        result='{"answers": {}}',
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        request_body={"model": "eu-jeff-latest"},
        custom_llm_provider="eu_jev",
    )

    assert response["kwargs"]["model"] == "eu_jev/eu-jeff-1.0.0"
    assert response["kwargs"]["custom_llm_provider"] == "eu_jev"
    assert response["kwargs"]["response_cost"] == pytest.approx(64 * model_cost["input_cost_per_token"])
    assert response["kwargs"]["response_cost"] > 0
    assert response["kwargs"]["combined_usage_object"].prompt_tokens == 64
    assert response["kwargs"]["combined_usage_object"].completion_tokens == 0


# eu-jev.com/docs (read 2026-10-21): an omitted model and the legacy names answer with the current release,
# which a future eu/jev release reports under a version the registry does not list yet, and a caller may pin it.
@pytest.mark.parametrize(
    "request_body", [{}, {"model": "jeff-latest"}, {"model": "jeff-1.0.0"}, {"model": "eu-jeff-99.0.0"}]
)
def test_eu_jev_release_without_its_own_row_is_priced_as_the_latest_alias(request_body: dict[str, object]) -> None:
    unlisted_release: Final = "eu-jeff-99.0.0"
    assert f"eu_jev/{unlisted_release}" not in litellm.model_cost
    response: Final = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body={"model": unlisted_release, "usage": {"input_tokens": 64, "output_tokens": 0}},
        logging_obj=_logging_obj(),
        url_route="https://eu-jev.com/v1/systemone",
        result='{"answers": {}}',
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        request_body=request_body,
        custom_llm_provider="eu_jev",
    )

    latest_cost: Final = litellm.model_cost["eu_jev/eu-jeff-latest"]["input_cost_per_token"]
    assert response["kwargs"]["model"] == f"eu_jev/{unlisted_release}"
    assert latest_cost > 0
    assert response["kwargs"]["response_cost"] == pytest.approx(64 * latest_cost)


def test_eu_jev_pinned_release_is_not_priced_as_the_latest_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "eu_jev/eu-jeff-latest",
        {**litellm.model_cost["eu_jev/eu-jeff-latest"], "input_cost_per_token": 1.0},
    )
    response: Final = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
        httpx_response=_response(),
        response_body={"model": "eu-jeff-1.0.0", "usage": {"input_tokens": 64, "output_tokens": 0}},
        logging_obj=_logging_obj(),
        url_route="https://eu-jev.com/v1/systemone",
        result='{"answers": {}}',
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        request_body={"model": "eu-jeff-1.0.0"},
        custom_llm_provider="eu_jev",
    )

    pinned_cost: Final = litellm.model_cost["eu_jev/eu-jeff-1.0.0"]["input_cost_per_token"]
    assert response["kwargs"]["response_cost"] == pytest.approx(64 * pinned_cost)


def test_success_handler_dispatches_eu_jev_to_the_shared_handler():
    normalized: Final = PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=_response(),
        response_body={"model": "eu-jeff-1.0.0", "usage": {"input_tokens": 64, "output_tokens": 0}},
        request_body={"model": "eu-jeff-latest"},
        logging_obj=_logging_obj(),
        url_route="https://eu-jev.com/v1/systemone",
        result="{}",
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        custom_llm_provider="eu_jev",
    )

    assert normalized["kwargs"]["custom_llm_provider"] == "eu_jev"
    assert normalized["kwargs"]["model"] == "eu_jev/eu-jeff-1.0.0"


@pytest.mark.asyncio
async def test_finalize_before_dispatch_keeps_handler_usage_in_the_spend_row() -> None:
    """The spend row's token columns must carry the usage the EU Jev handler read
    from the provider body, not zeros recomputed from the opaque pass-through response.

    Mirrors the proxy call site: the caller passes its init kwargs (no usage yet);
    pass_through_async_success_handler normalizes with the provider handler and the
    log dispatch then finalizes cost before the success callbacks run.
    """
    from fastapi import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers
    from litellm.proxy.spend_tracking.cost_finalization import finalize_proxy_response_cost
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.types.utils import StandardPassThroughResponseObject, Usage

    model_key: Final = "eu_jev/eu-jeff-1.0.0"
    pricing: Final = litellm.model_cost[model_key]
    start: Final = datetime(2000, 1, 1)
    logging_obj: Final = Logging(
        model="eu-jeff-1.0.0",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=start,
        litellm_call_id="eu-jev-finalize-usage",
        function_id="eu-jev-finalize-usage",
        kwargs={},
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/eu_jev/v1/systemone",
            "headers": [],
            "query_string": b"",
        }
    )
    auth: Final = UserAPIKeyAuth(api_key="eu-jev-finalize-key", token="eu-jev-finalize-key")
    request_body: Final = {"model": "eu-jeff-1.0.0"}
    caller_kwargs: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=auth,
        logging_obj=logging_obj,
        passthrough_logging_payload={"url": "https://eu-jev.com/v1/systemone"},
        _parsed_body=dict(request_body),
    )
    logging_obj.update_environment_variables(
        model="eu-jeff-1.0.0",
        user="unknown",
        optional_params={},
        litellm_params=caller_kwargs["litellm_params"],
        call_type="pass_through_endpoint",
    )
    body: Final = {"model": "eu-jeff-1.0.0", "usage": {"input_tokens": 12, "output_tokens": 1}}
    expected_cost: Final = 12 * pricing["input_cost_per_token"] + 1 * pricing["output_cost_per_token"]

    finalized_details: Final[list[dict[str, object]]] = []  # mutable-ok: records what the injected dispatch saw

    async def finalize_then_record(
        logging_obj: Logging,
        standard_logging_response_object: object,
        **_: object,
    ) -> None:
        await finalize_proxy_response_cost(logging_obj, standard_logging_response_object)
        finalized_details.append(dict(logging_obj.model_call_details))

    await PassThroughEndpointLogging(log_dispatch=finalize_then_record).pass_through_async_success_handler(
        httpx_response=httpx.Response(
            200, request=httpx.Request("POST", "https://eu-jev.com/v1/systemone"), json=body
        ),
        response_body=body,
        logging_obj=logging_obj,
        url_route="https://eu-jev.com/v1/systemone",
        result="{}",
        start_time=start,
        end_time=start,
        cache_hit=False,
        request_body=request_body,
        custom_llm_provider="eu_jev",
        finalize_before_dispatch=True,
        **caller_kwargs,
    )

    assert len(finalized_details) == 1, "the success handler never reached the log dispatch"
    details: Final = finalized_details[0]
    finalized_usage: Final = details.get("combined_usage_object")
    assert isinstance(finalized_usage, Usage) and finalized_usage.total_tokens == 13, (
        f"finalization dropped the handler usage: {finalized_usage}"
    )
    row: Final = get_logging_payload(
        kwargs=details,
        response_obj=StandardPassThroughResponseObject(response="{}"),
        start_time=start,
        end_time=start,
    )
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (12, 1, 13)
    assert row["spend"] == pytest.approx(expected_cost)
