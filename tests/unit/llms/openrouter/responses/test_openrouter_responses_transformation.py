"""
Tests for OpenRouter Responses API configuration.

Validates that OpenRouter is registered as a native Responses API provider,
routing requests directly to https://openrouter.ai/api/v1/responses instead
of falling back to the chat completion bridge. This is required to preserve
reasoning.encrypted_content for multi-turn stateless workflows.

Related issue: https://github.com/BerriAI/litellm/issues/22189
"""

import json
from collections.abc import Mapping
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.encoders import jsonable_encoder

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.openrouter.responses.transformation import (
    OpenRouterResponsesAPIConfig,
)
from litellm.types.llms.openai import (
    ResponseCompletedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
)
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager


class TestOpenRouterResponsesAPIConfig:
    """Test OpenRouter Responses API configuration."""

    def test_custom_llm_provider(self):
        """custom_llm_provider should return OPENROUTER."""
        config = OpenRouterResponsesAPIConfig()
        assert config.custom_llm_provider == LlmProviders.OPENROUTER

    def test_get_complete_url_default(self):
        """Default URL should point to OpenRouter's Responses API endpoint."""
        config = OpenRouterResponsesAPIConfig()
        url = config.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://openrouter.ai/api/v1/responses"

    def test_get_complete_url_custom_base(self):
        """Custom api_base should be respected."""
        config = OpenRouterResponsesAPIConfig()
        url = config.get_complete_url(
            api_base="https://custom.openrouter.ai/api/v1",
            litellm_params={},
        )
        assert url == "https://custom.openrouter.ai/api/v1/responses"

    def test_get_complete_url_strips_trailing_slash(self):
        """Trailing slashes on api_base should be stripped."""
        config = OpenRouterResponsesAPIConfig()
        url = config.get_complete_url(
            api_base="https://openrouter.ai/api/v1/",
            litellm_params={},
        )
        assert url == "https://openrouter.ai/api/v1/responses"

    def test_validate_environment_sets_auth_header(self):
        """validate_environment should set the Authorization header."""
        config = OpenRouterResponsesAPIConfig()
        from litellm.types.router import GenericLiteLLMParams

        params = GenericLiteLLMParams(api_key="sk-or-test-key")
        headers = config.validate_environment(
            headers={}, model="openai/o4-mini", litellm_params=params
        )
        assert headers["Authorization"] == "Bearer sk-or-test-key"

    def test_validate_environment_raises_without_key(self, monkeypatch):
        """validate_environment should raise when no API key is available."""
        config = OpenRouterResponsesAPIConfig()
        from litellm.types.router import GenericLiteLLMParams

        # Clear any globally set API keys so the validation correctly raises
        monkeypatch.setattr(litellm, "api_key", None)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OR_API_KEY", raising=False)

        with pytest.raises(ValueError, match="OpenRouter API key is required") as exc_info:
            config.validate_environment(
                headers={},
                model="openai/o4-mini",
                litellm_params=GenericLiteLLMParams(),
            )
        e = exc_info.value
        assert "OpenRouter API key is required" in str(e)


class TestOpenRouterResponsesAPIRegistration:
    """Test that OpenRouter is properly registered as a native Responses API provider."""

    def test_provider_config_manager_returns_openrouter_config(self):
        """
        ProviderConfigManager.get_provider_responses_api_config should return
        OpenRouterResponsesAPIConfig for the OPENROUTER provider, NOT None.

        When it returns None, requests fall through to the completion bridge,
        which loses encrypted_content (the bug in issue #22189).
        """
        config = ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.OPENROUTER,
        )
        assert config is not None, (
            "OpenRouter must be registered as a native Responses API provider "
            "to preserve reasoning.encrypted_content"
        )
        assert isinstance(config, OpenRouterResponsesAPIConfig)

    def test_openrouter_not_using_completion_bridge(self):
        """
        Verify that OpenRouter does NOT fall through to the completion bridge.
        The completion bridge drops encrypted_content because chat completions
        use a different format (reasoning_details) than the Responses API.
        """
        config = ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.OPENROUTER,
        )
        # If config is not None, the native Responses API path is used
        assert config is not None
        # The URL should point to OpenRouter's responses endpoint
        url = config.get_complete_url(api_base=None, litellm_params={})
        assert "/responses" in url


_PRICED_OPENROUTER_MODEL: Final = "openrouter/test-org/reported-cost-responses"
_PRICED_BASE_MODEL: Final = "openrouter-test-responses-base-model"
_INPUT_COST_PER_TOKEN: Final = 1e-6
_OUTPUT_COST_PER_TOKEN: Final = 2e-6
_OPENROUTER_DISCOUNT: Final = 0.2
_OPENROUTER_MARGIN_PERCENT: Final = 0.5
_OPENROUTER_MARGIN_FIXED: Final = 0.01


@pytest.fixture
def priced_openrouter_model(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            _PRICED_OPENROUTER_MODEL: {
                "input_cost_per_token": _INPUT_COST_PER_TOKEN,
                "output_cost_per_token": _OUTPUT_COST_PER_TOKEN,
                "litellm_provider": "openrouter",
                "mode": "responses",
            },
            _PRICED_BASE_MODEL: {
                "input_cost_per_token": 1.0,
                "output_cost_per_token": 1.0,
                "litellm_provider": "openai",
                "mode": "responses",
            },
        }
    )
    return _PRICED_OPENROUTER_MODEL


def _discounted_and_margined(reported_cost: float) -> float:
    return reported_cost * (1 - _OPENROUTER_DISCOUNT) * (1 + _OPENROUTER_MARGIN_PERCENT) + _OPENROUTER_MARGIN_FIXED


def _token_priced(input_tokens: int, output_tokens: int) -> float:
    return input_tokens * _INPUT_COST_PER_TOKEN + output_tokens * _OUTPUT_COST_PER_TOKEN


def _openrouter_bill(response: object, model: str) -> float:
    return litellm.completion_cost(completion_response=response, model=model, custom_llm_provider="openrouter")


@pytest.mark.parametrize("cost", [1.23e-5, None])
def test_openrouter_responses_returns_provider_reported_cost(priced_openrouter_model: str, cost: float | None) -> None:
    usage: dict[str, object] = {
        "input_tokens": 2,
        "output_tokens": 3,
        "total_tokens": 5,
    }
    if cost is not None:
        usage["cost"] = cost
    response = OpenRouterResponsesAPIConfig().transform_response_api_response(
        model=priced_openrouter_model,
        raw_response=httpx.Response(
            200,
            json={
                "id": "resp_test",
                "created_at": 1,
                "model": "unmapped-model",
                "object": "response",
                "output": [],
                "status": "completed",
                "usage": usage,
            },
        ),
        logging_obj=MagicMock(),
    )

    assert _openrouter_bill(response, priced_openrouter_model) == pytest.approx(
        _token_priced(2, 3) if cost is None else cost
    )


def test_openrouter_reply_failing_validation_reaches_the_client_as_sent_and_keeps_its_reported_cost(
    priced_openrouter_model: str,
) -> None:
    sent: Final = {
        "id": "resp_test",
        "created_at": 1,
        "model": "unmapped-model",
        "object": "response",
        "output": [],
        "status": "completed",
        "truncation": "",
        "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5, "cost": 1.23e-5},
    }

    response: Final = OpenRouterResponsesAPIConfig().transform_response_api_response(
        model=priced_openrouter_model,
        raw_response=httpx.Response(200, json=sent),
        logging_obj=Logging(
            model=priced_openrouter_model,
            messages=[],
            stream=False,
            call_type="responses",
            start_time=None,
            litellm_call_id="test",
            function_id="test",
        ),
    )

    assert _openrouter_bill(response, priced_openrouter_model) == pytest.approx(1.23e-5)
    assert {key: value for key, value in jsonable_encoder(response).items() if key in sent} == sent


@pytest.mark.parametrize("cost", [float("nan"), float("inf")])
def test_openrouter_responses_drops_a_non_finite_provider_cost(priced_openrouter_model: str, cost: float) -> None:
    body: Final = {
        "id": "resp_test",
        "created_at": 1,
        "model": "unmapped-model",
        "object": "response",
        "output": [],
        "status": "completed",
        "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5, "cost": cost},
    }
    response: Final = OpenRouterResponsesAPIConfig().transform_response_api_response(
        model=priced_openrouter_model,
        raw_response=httpx.Response(
            200, content=json.dumps(body).encode(), headers={"content-type": "application/json"}
        ),
        logging_obj=MagicMock(),
    )

    assert _openrouter_bill(response, priced_openrouter_model) == pytest.approx(_token_priced(2, 3))
    assert json.loads(json.dumps(response.model_dump(), allow_nan=False, default=str))["usage"]["cost"] is None


@pytest.mark.parametrize(
    "event_type",
    ["response.completed", "response.incomplete", "response.failed"],
)
def test_openrouter_terminal_stream_events_return_provider_reported_cost(
    priced_openrouter_model: str, event_type: str
) -> None:
    event = OpenRouterResponsesAPIConfig().transform_streaming_response(
        model=priced_openrouter_model,
        parsed_chunk={
            "type": event_type,
            "response": {
                "id": "resp_test",
                "created_at": 1,
                "model": "unmapped-model",
                "object": "response",
                "output": [],
                "status": "completed",
                "usage": {
                    "input_tokens": 2,
                    "output_tokens": 3,
                    "total_tokens": 5,
                    "cost": 1.23e-5,
                },
            },
        },
        logging_obj=MagicMock(),
    )
    assert isinstance(
        event,
        (ResponseCompletedEvent, ResponseIncompleteEvent, ResponseFailedEvent),
    )

    assert _openrouter_bill(event.response, priced_openrouter_model) == pytest.approx(1.23e-5)


def _responses_through_openrouter(
    model: str, usage: Mapping[str, object], metadata: Mapping[str, object] | None = None
) -> ResponsesAPIResponse:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "resp_billed",
                "created_at": 1,
                "model": model.removeprefix("openrouter/"),
                "object": "response",
                "output": [],
                "status": "completed",
                "usage": dict(usage),
            },
        )

    response: Final = litellm.responses(
        model=model,
        input="hi",
        api_key="sk-test",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        **({"metadata": dict(metadata)} if metadata is not None else {}),
    )
    assert isinstance(response, ResponsesAPIResponse)
    return response


@pytest.mark.parametrize("base_model", [None, _PRICED_BASE_MODEL])
def test_openrouter_responses_bill_the_reported_cost_with_the_configured_discount_and_margin(
    monkeypatch: pytest.MonkeyPatch, priced_openrouter_model: str, base_model: str | None
) -> None:
    monkeypatch.setattr(litellm, "cost_discount_config", {"openrouter": _OPENROUTER_DISCOUNT})
    monkeypatch.setattr(
        litellm,
        "cost_margin_config",
        {"openrouter": {"percentage": _OPENROUTER_MARGIN_PERCENT, "fixed_amount": _OPENROUTER_MARGIN_FIXED}},
    )

    response: Final = _responses_through_openrouter(
        priced_openrouter_model,
        {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30, "cost": 0.25},
        metadata=None if base_model is None else {"model_info": {"base_model": base_model}},
    )

    assert response._hidden_params["response_cost"] == pytest.approx(_discounted_and_margined(0.25))
    assert response.usage is not None
    assert response.usage.cost == pytest.approx(_discounted_and_margined(0.25))
    assert _openrouter_bill(response, priced_openrouter_model) == pytest.approx(_discounted_and_margined(0.25))


@pytest.mark.parametrize("cost", [0.25, 0])
def test_openrouter_responses_without_adjustments_bill_the_reported_cost_exactly(
    priced_openrouter_model: str, cost: float
) -> None:
    response: Final = _responses_through_openrouter(
        priced_openrouter_model, {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30, "cost": cost}
    )

    assert response._hidden_params["response_cost"] == pytest.approx(cost)
