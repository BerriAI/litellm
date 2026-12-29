import json
from datetime import datetime, timezone
from typing import Final

import pytest
import respx

import litellm
from litellm._internal_context import pinned_billing_time
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

_DEFAULT_API_BASE: Final = "https://router.flatkey.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_DEEPSEEK_MODELS: Final = (
    "deepseek-v4-1-flash-1214",
    "deepseek-v4-1-flash",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
)
_FLATKEY_MODELS: Final = (
    *_DEEPSEEK_MODELS,
    "glm-5.3",
    "glm-5.2",
    "kimi-k3.1-pro",
    "kimi-k3",
    "qwen4-max",
    "qwen3.8-flash",
    "MiniMax-M4",
    "MiniMax-M3.1-Flash",
)
# Flatkey doubles its DeepSeek prices from Monday to Friday, 01:00 to 04:00 and 06:00 to 10:00 UTC. Read on
# 2026-12-24 from https://flatkey.ai/api/models/price-index. 2026-12-21 is a Monday, 2026-12-26 a Saturday
_PEAK_MINUTES: Final = (
    datetime(2026, 12, 21, 1, 0, tzinfo=timezone.utc),
    datetime(2026, 12, 21, 3, 59, tzinfo=timezone.utc),
    datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc),
    datetime(2026, 12, 21, 9, 59, tzinfo=timezone.utc),
)
_OFF_PEAK_MINUTES: Final = (
    datetime(2026, 12, 21, 0, 59, tzinfo=timezone.utc),
    datetime(2026, 12, 21, 4, 0, tzinfo=timezone.utc),
    datetime(2026, 12, 21, 5, 59, tzinfo=timezone.utc),
    datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc),
    datetime(2026, 12, 26, 2, 0, tzinfo=timezone.utc),
)
_GET_NUMBER: Final = {
    "type": "function",
    "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
}


def _chat_completion(model: str, cached_tokens: int = 0) -> dict[str, object]:
    return {
        "id": "chatcmpl-flatkey",
        "object": "chat.completion",
        "created": 1_790_000_000,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def _cost_of_one_million_in_and_out_with_400k_cache_hits(model: str, moment: datetime) -> float:
    with pinned_billing_time(moment):
        return litellm.completion_cost(
            completion_response=ModelResponse(
                model=model,
                usage=Usage(
                    prompt_tokens=1_000_000,
                    completion_tokens=1_000_000,
                    total_tokens=2_000_000,
                    prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400_000),
                ),
            ),
            model=f"flatkey/{model}",
            custom_llm_provider="flatkey",
        )


def _expected_cost(rates: dict[str, float]) -> float:
    return (
        600_000 * rates["input_cost_per_token"]
        + 400_000 * rates["cache_read_input_token_cost"]
        + 1_000_000 * rates["output_cost_per_token"]
    )


@pytest.mark.parametrize("provider_key", [None, ""])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_missing_flatkey_key_never_sends_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, provider_key: str | None, asynchronous: bool
) -> None:
    monkeypatch.delenv("FLATKEY_API_KEY", raising=False)
    monkeypatch.delenv("FLATKEY_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(401)
        if asynchronous:
            with pytest.raises(litellm.AuthenticationError, match="FLATKEY_API_KEY"):
                await litellm.acompletion(
                    model="flatkey/glm-5.3",
                    messages=[{"role": "user", "content": "ping"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        else:
            with pytest.raises(litellm.AuthenticationError, match="FLATKEY_API_KEY"):
                litellm.completion(
                    model="flatkey/glm-5.3",
                    messages=[{"role": "user", "content": "ping"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        assert len(upstream.calls) == 0


@pytest.mark.parametrize(
    ("environment_api_base", "explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    [
        (None, None, None, _DEFAULT_API_BASE, "fake-environment-key"),
        ("https://environment.example/v1", None, None, "https://environment.example/v1", "fake-environment-key"),
        (
            "https://environment.example/v1",
            "https://explicit.example/v1",
            "fake-explicit-key",
            "https://explicit.example/v1",
            "fake-explicit-key",
        ),
    ],
)
def test_flatkey_credentials_prefer_explicit_values_then_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    environment_api_base: str | None,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
) -> None:
    monkeypatch.setenv("FLATKEY_API_KEY", "fake-environment-key")
    monkeypatch.delenv("FLATKEY_API_BASE", raising=False)
    if environment_api_base is not None:
        monkeypatch.setenv("FLATKEY_API_BASE", environment_api_base)

    assert get_llm_provider(model="flatkey/glm-5.3", api_base=explicit_api_base, api_key=explicit_api_key) == (
        "glm-5.3",
        "flatkey",
        expected_api_key,
        expected_api_base,
    )


@pytest.mark.parametrize("cached_tokens", [0, 80])
@pytest.mark.parametrize("model", _FLATKEY_MODELS)
def test_flatkey_chat_renames_the_output_limit_forwards_tools_and_accounts_for_cache(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, cached_tokens: int, model: str
) -> None:
    monkeypatch.setenv("FLATKEY_API_KEY", "fake-environment-key")
    monkeypatch.delenv("FLATKEY_API_BASE", raising=False)
    with pinned_billing_time(_PEAK_MINUTES[0]), respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_chat_completion(model, cached_tokens))
        response: Final = litellm.completion(
            model=f"flatkey/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_completion_tokens=64,
            reasoning_effort="low",
            tools=[_GET_NUMBER],
            tool_choice="auto",
        )
        cost: Final = litellm.completion_cost(completion_response=response)

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(request.content) == {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 64,
        "reasoning_effort": "low",
        "tools": [_GET_NUMBER],
        "tool_choice": "auto",
    }
    assert response.choices[0].message.content == "pong"
    rates: Final = litellm.model_cost[f"flatkey/{model}"]
    assert rates["cache_read_input_token_cost"] < rates["input_cost_per_token"]
    assert cost == pytest.approx(
        (100 - cached_tokens) * rates["input_cost_per_token"]
        + cached_tokens * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )


@pytest.mark.parametrize("model", _DEEPSEEK_MODELS)
@pytest.mark.parametrize("moment", _PEAK_MINUTES, ids=str)
def test_flatkey_bills_the_listed_deepseek_rate_in_peak_hours(
    local_model_cost_map: None, model: str, moment: datetime
) -> None:
    assert _cost_of_one_million_in_and_out_with_400k_cache_hits(model, moment) == pytest.approx(
        _expected_cost(litellm.model_cost[f"flatkey/{model}"])
    )


@pytest.mark.parametrize("model", _DEEPSEEK_MODELS)
@pytest.mark.parametrize("moment", _OFF_PEAK_MINUTES, ids=str)
def test_flatkey_bills_half_the_listed_deepseek_rate_outside_peak_hours(
    local_model_cost_map: None, model: str, moment: datetime
) -> None:
    rates: Final = litellm.model_cost[f"flatkey/{model}"]

    assert _expected_cost(rates["off_peak_pricing"]) == pytest.approx(_expected_cost(rates) / 2)
    assert _cost_of_one_million_in_and_out_with_400k_cache_hits(model, moment) == pytest.approx(
        _expected_cost(rates["off_peak_pricing"])
    )


def test_flatkey_responses_request_is_bridged_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("FLATKEY_API_KEY", "fake-environment-key")
    monkeypatch.delenv("FLATKEY_API_BASE", raising=False)
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_chat_completion("glm-5.3"))
        response: Final = litellm.responses(model="flatkey/glm-5.3", input="ping")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "glm-5.3"
    assert body["messages"] == [{"role": "user", "content": "ping"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "pong"


@pytest.mark.asyncio
async def test_flatkey_anthropic_messages_request_is_bridged_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("FLATKEY_API_KEY", "fake-environment-key")
    monkeypatch.delenv("FLATKEY_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_chat_completion("glm-5.3"))
        response: Final = await litellm.anthropic.messages.acreate(
            model="flatkey/glm-5.3", messages=[{"role": "user", "content": "ping"}], max_tokens=32
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "glm-5.3"
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "pong" for block in response["content"])


def test_a_model_the_map_has_not_listed_keeps_its_tools_and_stays_unpriced(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("FLATKEY_API_KEY", "fake-environment-key")
    monkeypatch.delenv("FLATKEY_API_BASE", raising=False)
    model: Final = "flatkey-model-the-map-has-not-listed"
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_chat_completion(model))
        response: Final = litellm.completion(
            model=f"flatkey/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=64,
            reasoning_effort="low",
            tools=[_GET_NUMBER],
            tool_choice="auto",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["tools"] == [_GET_NUMBER]
    assert body["tool_choice"] == "auto"
    assert body["reasoning_effort"] == "low"
    with pytest.raises(litellm.ModelNotMappedError):
        litellm.completion_cost(completion_response=response)
