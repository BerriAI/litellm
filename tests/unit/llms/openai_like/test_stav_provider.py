import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.stav.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_CHAT_MODEL: Final = "stav/zai-org/glm-5-2"
_WIRE_MODEL: Final = "zai-org/glm-5-2"
_NON_REASONING_MODEL: Final = "stav/mistral-ai/mistral-small-3-2-24b-instruct-2506"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl-stav",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _WIRE_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Stav"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}
_RESPONSE: Final = {
    "id": "resp-stav",
    "object": "response",
    "created_at": 1_790_000_000,
    "status": "completed",
    "model": _WIRE_MODEL,
    "output": [
        {
            "type": "message",
            "id": "msg-stav",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello from Stav", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_STAV_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("stav/"))


def test_stav_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STAV_API_KEY", "stav-test-key")
    monkeypatch.delenv("STAV_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == (_WIRE_MODEL, "stav", "stav-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://stav.env.example/v1", "stav-env-key"),
        (
            "https://stav.internal.example/v1",
            "stav-explicit-key",
            "https://stav.internal.example/v1",
            "stav-explicit-key",
        ),
    ),
)
def test_stav_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("STAV_API_KEY", "stav-env-key")
    monkeypatch.setenv("STAV_API_BASE", "https://stav.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("stav", expected_api_key, expected_api_base)


def test_stav_api_base_routes_an_unprefixed_model_to_stav(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STAV_API_KEY", "stav-env-key")

    model, provider, api_key, _ = get_llm_provider(model=_WIRE_MODEL, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == (_WIRE_MODEL, "stav", "stav-env-key")


@pytest.mark.parametrize("router_model", ("auto", "@acme/support-router"))
def test_stav_router_names_reach_the_wire_unchanged(monkeypatch: pytest.MonkeyPatch, router_model: str):
    monkeypatch.setenv("STAV_API_KEY", "stav-env-key")

    model, provider, _, _ = get_llm_provider(model=f"stav/{router_model}")

    assert (model, provider) == (router_model, "stav")


@pytest.mark.usefixtures("local_model_cost_map")
def test_stav_chat_completion_request_sends_reasoning_effort_to_a_reasoning_model():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="stav-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer stav-test-key"
    assert body["model"] == _WIRE_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from Stav"


@pytest.mark.usefixtures("local_model_cost_map")
def test_stav_cost_map_marks_which_models_reason():
    assert litellm.supports_reasoning(model=_CHAT_MODEL)
    assert not litellm.supports_reasoning(model=_NON_REASONING_MODEL)
    assert litellm.supports_function_calling(model=_NON_REASONING_MODEL)


@pytest.mark.usefixtures("local_model_cost_map")
def test_stav_chat_cost_uses_the_cost_map_row_not_the_reported_cost_in_another_currency():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    # Stav states usage.cost in the workspace's billing currency (here NOK), not USD.
    reply: Final = {
        **_CHAT_COMPLETION,
        "usage": {**_CHAT_COMPLETION["usage"], "cost": 0.5, "cost_currency": "NOK"},
    }
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=reply)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="stav-test-key"
        )

    expected: Final = 10 * row["input_cost_per_token"] + 3 * row["output_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_stav_responses_request_goes_to_the_responses_endpoint():
    with respx.mock() as upstream:
        route: Final = upstream.post(_RESPONSES_URL).respond(200, json=_RESPONSE)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="stav-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _WIRE_MODEL
    assert body["input"] == "Say hello"
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Stav"


@pytest.mark.asyncio
async def test_stav_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="stav-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _WIRE_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Stav" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_stav_wildcard_lists_every_stav_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _STAV_ROWS
    assert set(get_known_models_from_wildcard("stav/*")) == _STAV_ROWS


_UNMAPPED_MODEL: Final = "stav/acme/not-in-the-price-map"
_NOK_USAGE: Final = {**_CHAT_COMPLETION["usage"], "cost": 0.5, "cost_currency": "NOK", "cost_usd": 0.05}


def _stav_sse(model: str) -> str:
    chunks: Final = (
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": _NOK_USAGE},
    )
    head: Final = {"id": "chatcmpl-stav", "object": "chat.completion.chunk", "created": 1_790_000_000, "model": model}
    return "".join(f"data: {json.dumps({**head, **chunk})}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


def test_stav_is_billed_from_cost_usd_never_from_cost():
    from litellm.litellm_core_utils.core_helpers import billed_usage_cost

    reply: Final = {**_CHAT_COMPLETION, "usage": _NOK_USAGE}
    without_usd: Final = {
        **_CHAT_COMPLETION,
        "usage": {**_CHAT_COMPLETION["usage"], "cost": 0.5, "cost_currency": "NOK"},
    }
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=reply)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="stav-test-key"
        )
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=without_usd)
        older: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="stav-test-key"
        )

    assert billed_usage_cost(response, "openai") == pytest.approx(0.5)
    assert billed_usage_cost(response, "stav") == pytest.approx(0.05)
    assert billed_usage_cost(older, "stav") is None


def test_stav_reported_cost_on_the_streaming_and_responses_paths_is_cost_usd():
    from litellm.litellm_core_utils.core_helpers import provider_reported_usage_cost
    from litellm.types.llms.openai import ResponseAPIUsage

    usage: Final = ResponseAPIUsage(input_tokens=10, output_tokens=3, total_tokens=13, cost=0.5, cost_usd=0.05)
    older: Final = ResponseAPIUsage(input_tokens=10, output_tokens=3, total_tokens=13, cost=0.5)

    assert provider_reported_usage_cost(usage, "openai") == pytest.approx(0.5)
    assert provider_reported_usage_cost(usage, "stav") == pytest.approx(0.05)
    assert provider_reported_usage_cost(older, "stav") is None


@pytest.mark.usefixtures("local_model_cost_map")
def test_stav_model_missing_from_the_price_map_is_billed_its_cost_usd():
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json={**_CHAT_COMPLETION, "usage": _NOK_USAGE})
        response: Final = litellm.completion(
            model=_UNMAPPED_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="stav-test-key"
        )

    assert response._hidden_params["response_cost"] == pytest.approx(0.05)


@pytest.mark.usefixtures("local_model_cost_map")
def test_stav_stream_missing_from_the_price_map_is_billed_its_cost_usd():
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = Logging(
        model=_UNMAPPED_MODEL,
        messages=[{"role": "user", "content": "Say hello"}],
        stream=True,
        call_type="completion",
        start_time=None,
        litellm_call_id="stav-stream-cost",
        function_id="stav-stream-cost",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "stav"
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, text=_stav_sse("acme/not-in-the-price-map"), headers={"content-type": "text/event-stream"}
        )
        stream: Final = litellm.completion(
            model=_UNMAPPED_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="stav-test-key",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks: Final = list(stream)

    built: Final = litellm.stream_chunk_builder(chunks=stream.chunks, logging_obj=logging_obj)

    assert chunks
    assert built is not None
    assert built._hidden_params["response_cost"] == pytest.approx(0.05)
