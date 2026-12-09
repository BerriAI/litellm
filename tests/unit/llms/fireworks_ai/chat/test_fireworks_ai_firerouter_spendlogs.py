"""Unit tests for Fireworks FireRouter usage.cost and x-firerouter-served-model SpendLogs integration."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import httpx

from litellm.cost_calculator import response_cost_calculator
from litellm.litellm_core_utils.litellm_logging import Logging, get_standard_logging_object_payload
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.fireworks_ai.chat.transformation import FireworksAIConfig
from litellm.llms.fireworks_ai.common_utils import get_fireworks_served_model
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.utils import LlmProviders, ModelResponse, Usage


def _make_raw_response(body: dict[str, object], headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json=body,
        headers=headers or {},
        request=httpx.Request("POST", "https://api.fireworks.ai/inference/v1/chat/completions"),
    )


def test_fireworks_transform_response_propagates_usage_cost_and_served_model():
    config = FireworksAIConfig()
    raw = _make_raw_response(
        body={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "glm-5p3-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0.0042},
        },
        headers={"x-firerouter-served-model": "glm-5p3-flash"},
    )
    response = config.transform_response(
        model="accounts/fireworks/routers/auto",
        raw_response=raw,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    additional_headers = response.hidden_params["additional_headers"]
    assert additional_headers["llm_provider-x-litellm-response-cost"] == 0.0042
    assert additional_headers["llm_provider-x-firerouter-served-model"] == "glm-5p3-flash"
    assert (
        response_cost_calculator(
            response_object=response,
            model="accounts/fireworks/routers/auto",
            custom_llm_provider=LlmProviders.FIREWORKS_AI.value,
            call_type="completion",
            optional_params={},
        )
        == 0.0042
    )


def test_fireworks_transform_response_omits_cost_header_when_usage_cost_absent():
    config = FireworksAIConfig()
    raw = _make_raw_response(
        body={
            "id": "chatcmpl-2",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "accounts/fireworks/models/glm-5p3",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )
    response = config.transform_response(
        model="accounts/fireworks/models/glm-5p3",
        raw_response=raw,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert "llm_provider-x-litellm-response-cost" not in response.hidden_params["additional_headers"]


def test_fireworks_streaming_propagates_usage_cost_to_hidden_params():
    response = ModelResponse(
        id="chatcmpl-stream-1",
        model="fireworks_ai/accounts/fireworks/routers/auto",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150, cost=0.0075),
    )
    CustomStreamWrapper._propagate_usage_cost_to_hidden_params(
        response=response,
        custom_llm_provider=LlmProviders.FIREWORKS_AI.value,
    )

    assert response.hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"] == 0.0075


def test_get_fireworks_served_model_handles_casing_and_blanks():
    assert (
        get_fireworks_served_model(
            {"additional_headers": {"LLM_Provider-X-FireRouter-Served-Model": " glm-5p3-flash "}}
        )
        == "glm-5p3-flash"
    )
    assert get_fireworks_served_model({"additional_headers": {"llm_provider-x-firerouter-served-model": "   "}}) is None
    assert get_fireworks_served_model({"additional_headers": {}}) is None
    assert get_fireworks_served_model(None) is None


def test_standard_logging_and_spend_logs_record_fireworks_served_model():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    response = ModelResponse(
        id="chatcmpl-auto-1",
        model="auto",
        usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
    )
    response.hidden_params = {
        "additional_headers": {
            "llm_provider-x-firerouter-served-model": "glm-5p3-flash",
            "llm_provider-x-litellm-response-cost": 0.0042,
        }
    }
    logging_obj = Logging(
        model="accounts/fireworks/routers/auto",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=now,
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    kwargs = {
        "model": "accounts/fireworks/routers/auto",
        "custom_llm_provider": LlmProviders.FIREWORKS_AI.value,
        "call_type": "completion",
        "response_cost": 0.0042,
        "litellm_call_id": "call-1",
        "litellm_params": {
            "metadata": {
                "model_group": "auto",
                "user_api_key_hash": "key-hash-1",
                "user_api_key_user_id": "dev-1",
                "user_api_key_team_id": "team-1",
            }
        },
    }

    slp = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )
    assert slp is not None
    assert slp["model"] == "glm-5p3-flash"
    assert slp["model_group"] == "auto"
    assert slp["response_cost"] == 0.0042

    spend_payload = get_logging_payload(
        kwargs={**kwargs, "standard_logging_object": slp},
        response_obj=response,
        start_time=now,
        end_time=now,
    )
    assert spend_payload["model"] == "glm-5p3-flash"
    assert spend_payload["model_group"] == "auto"
    assert spend_payload["spend"] == 0.0042


def test_non_fireworks_provider_ignores_firerouter_served_model_header():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    response = ModelResponse(
        id="chatcmpl-openai-1",
        model="gpt-4o",
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    response.hidden_params = {"additional_headers": {"llm_provider-x-firerouter-served-model": "spoofed-model"}}
    logging_obj = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=now,
        litellm_call_id="call-2",
        function_id="fn-2",
    )
    slp = get_standard_logging_object_payload(
        kwargs={
            "model": "gpt-4o",
            "custom_llm_provider": "openai",
            "call_type": "completion",
            "litellm_call_id": "call-2",
            "litellm_params": {"metadata": {"model_group": "gpt-4o"}},
        },
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )
    assert slp is not None
    assert slp["model"] == "gpt-4o"
