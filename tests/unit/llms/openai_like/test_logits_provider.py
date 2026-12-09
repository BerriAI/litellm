import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.logits.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "logits/deepseek/deepseek-v4.1-flash"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_logits",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "deepseek/deepseek-v4.1-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Logits", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}
_STREAM_CHUNKS: Final = (
    {
        "id": "chatcmpl_logits",
        "object": "chat.completion.chunk",
        "created": 1_790_000_000,
        "model": "deepseek/deepseek-v4.1-flash",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}],
    },
    {
        "id": "chatcmpl_logits",
        "object": "chat.completion.chunk",
        "created": 1_790_000_000,
        "model": "deepseek/deepseek-v4.1-flash",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
    {
        "id": "chatcmpl_logits",
        "object": "chat.completion.chunk",
        "created": 1_790_000_000,
        "model": "deepseek/deepseek-v4.1-flash",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    },
)
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_LOGITS_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("logits/"))


def test_logits_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOGITS_API_KEY", "logits-test-key")
    monkeypatch.delenv("LOGITS_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("deepseek/deepseek-v4.1-flash", "logits", "logits-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://logits.env.example/v1", "logits-env-key"),
        (
            "https://logits.internal.example/v1",
            "logits-explicit-key",
            "https://logits.internal.example/v1",
            "logits-explicit-key",
        ),
    ),
)
def test_logits_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("LOGITS_API_KEY", "logits-env-key")
    monkeypatch.setenv("LOGITS_API_BASE", "https://logits.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("logits", expected_api_key, expected_api_base)


def test_logits_api_base_routes_an_unprefixed_model_to_logits(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOGITS_API_KEY", "logits-env-key")

    model, provider, api_key, _ = get_llm_provider(model="moonshotai/kimi-k3.1-pro", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("moonshotai/kimi-k3.1-pro", "logits", "logits-env-key")


def test_logits_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="logits-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer logits-test-key"
    assert body["model"] == "deepseek/deepseek-v4.1-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from Logits"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_logits_streaming_returns_the_final_usage_chunk():
    sse: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in _STREAM_CHUNKS) + "data: [DONE]\n\n"
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )
        chunks: Final = tuple(
            litellm.completion(
                model=_CHAT_MODEL,
                messages=[{"role": "user", "content": "Say hello"}],
                stream=True,
                stream_options={"include_usage": True},
                api_key="logits-test-key",
            )
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "Hello"
    assert [chunk.usage.total_tokens for chunk in chunks if getattr(chunk, "usage", None)] == [11]


@pytest.mark.usefixtures("local_model_cost_map")
def test_logits_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="logits-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_logits_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="logits-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "deepseek/deepseek-v4.1-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Logits"


@pytest.mark.usefixtures("local_model_cost_map")
def test_logits_wildcard_lists_every_logits_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _LOGITS_ROWS
    assert set(get_known_models_from_wildcard("logits/*")) == _LOGITS_ROWS
