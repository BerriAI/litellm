import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.fastrun.si/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "fastrun/z-ai/glm-5.3-flash"
_UPSTREAM_MODEL: Final = "z-ai/glm-5.3-flash"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_fastrun",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _UPSTREAM_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from fastrun", "reasoning": "Say hi"},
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
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_FASTRUN_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("fastrun/"))


def _chunk(delta: Mapping[str, str], finish_reason: str | None = None) -> str:
    choice: Final = {"index": 0, "delta": dict(delta), "finish_reason": finish_reason}
    payload: Final = {
        "id": "chatcmpl_fastrun",
        "object": "chat.completion.chunk",
        "created": 1_790_000_000,
        "model": _UPSTREAM_MODEL,
        "choices": [choice],
    }
    return f"data: {json.dumps(payload)}\n\n"


def test_fastrun_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FASTRUN_API_KEY", "fastrun-test-key")
    monkeypatch.delenv("FASTRUN_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == (_UPSTREAM_MODEL, "fastrun", "fastrun-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://fastrun.env.example/v1", "fastrun-env-key"),
        (
            "https://fastrun.internal.example/v1",
            "fastrun-explicit-key",
            "https://fastrun.internal.example/v1",
            "fastrun-explicit-key",
        ),
    ),
)
def test_fastrun_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("FASTRUN_API_KEY", "fastrun-env-key")
    monkeypatch.setenv("FASTRUN_API_BASE", "https://fastrun.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("fastrun", expected_api_key, expected_api_base)


def test_fastrun_api_base_routes_an_unprefixed_model_to_fastrun(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FASTRUN_API_KEY", "fastrun-env-key")

    model, provider, api_key, _ = get_llm_provider(model=_UPSTREAM_MODEL, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == (_UPSTREAM_MODEL, "fastrun", "fastrun-env-key")


def test_fastrun_chat_completion_sends_max_tokens_and_reads_reasoning():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="fastrun-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer fastrun-test-key"
    assert body["model"] == _UPSTREAM_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from fastrun"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_fastrun_streamed_reasoning_arrives_as_reasoning_content():
    stream_body: Final = (
        _chunk({"role": "assistant", "reasoning": "Say "})
        + _chunk({"reasoning": "hi"})
        + _chunk({"content": "Hello from fastrun"})
        + _chunk({}, finish_reason="stop")
        + "data: [DONE]\n\n"
    )
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, headers={"content-type": "text/event-stream"}, content=stream_body.encode()
        )
        chunks: Final = list(
            litellm.completion(
                model=_CHAT_MODEL,
                messages=[{"role": "user", "content": "Say hello"}],
                stream=True,
                api_key="fastrun-test-key",
            )
        )

    built: Final = litellm.stream_chunk_builder(chunks, messages=[{"role": "user", "content": "Say hello"}])
    assert built.choices[0].message.reasoning_content == "Say hi"
    assert built.choices[0].message.content == "Hello from fastrun"


@pytest.mark.usefixtures("local_model_cost_map")
def test_fastrun_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="fastrun-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_fastrun_model_missing_from_the_cost_map_keeps_tools_and_reasoning():
    from litellm.utils import supports_function_calling, supports_reasoning

    supported: Final = litellm.get_supported_openai_params(model="a-future-model", custom_llm_provider="fastrun")

    assert supported is not None
    assert {"tools", "tool_choice", "reasoning_effort"} <= set(supported)
    assert supports_function_calling("fastrun/a-future-model") is True
    assert supports_reasoning("fastrun/a-future-model") is True


def test_fastrun_text_completion_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.text_completion(model=_CHAT_MODEL, prompt="Say hello", api_key="fastrun-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _UPSTREAM_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert response.choices[0].text == "Hello from fastrun"


def test_fastrun_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model=_CHAT_MODEL, input="Say hello", max_output_tokens=64, api_key="fastrun-test-key"
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _UPSTREAM_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from fastrun"


@pytest.mark.asyncio
async def test_fastrun_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="fastrun-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == _UPSTREAM_MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from fastrun" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_fastrun_wildcard_lists_every_fastrun_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _FASTRUN_ROWS
    assert set(get_known_models_from_wildcard("fastrun/*")) == _FASTRUN_ROWS
