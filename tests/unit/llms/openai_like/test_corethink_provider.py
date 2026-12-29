import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://inference.corethink.ai/api/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_LISTED_MODEL: Final = "corethink/anthropic/claude-sonnet-5.6"
_UNLISTED_MODEL: Final = "corethink/example-lab/model-without-a-cost-row"
_REPORTED_COST: Final = 0.0123
_USAGE: Final = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "cost": _REPORTED_COST}
_CHAT_COMPLETION: Final = {
    "id": "gen-corethink",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "example-lab/model-without-a-cost-row",
    "provider": "CoreThink",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Hello from CoreThink"}, "finish_reason": "stop"}
    ],
    "usage": _USAGE,
}
_CHUNK: Final = {
    "id": "gen-corethink",
    "object": "chat.completion.chunk",
    "created": 1_790_000_000,
    "model": "example-lab/model-without-a-cost-row",
}
_STREAM_CHUNKS: Final = (
    {**_CHUNK, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}]},
    {**_CHUNK, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    {**_CHUNK, "choices": [], "usage": _USAGE},
)
_STREAM_BODY: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in _STREAM_CHUNKS) + "data: [DONE]\n\n"
_RESPONSE: Final = {
    "id": "resp_corethink",
    "object": "response",
    "created_at": 1_790_000_000,
    "status": "completed",
    "model": "anthropic/claude-sonnet-5.6",
    "output": [
        {
            "type": "message",
            "id": "msg_corethink",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello from CoreThink", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
}
_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "qwen/qwen3-embedding-8b",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_CORETHINK_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("corethink/"))


def test_corethink_keeps_the_vendor_in_the_model_and_reads_the_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORETHINK_API_KEY", "corethink-env-key")
    monkeypatch.delenv("CORETHINK_API_BASE", raising=False)

    assert get_llm_provider(model=_LISTED_MODEL) == (
        "anthropic/claude-sonnet-5.6",
        "corethink",
        "corethink-env-key",
        _DEFAULT_API_BASE,
    )


def test_corethink_api_base_can_be_overridden_from_the_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORETHINK_API_BASE", "https://corethink.internal.example/api/v1")

    _, provider, _, api_base = get_llm_provider(model=_LISTED_MODEL)

    assert (provider, api_base) == ("corethink", "https://corethink.internal.example/api/v1")


def test_corethink_chat_request_keeps_prompt_cache_marks_and_tools():
    cached_system: Final = {
        "role": "system",
        "content": [{"type": "text", "text": "Long shared prefix", "cache_control": {"type": "ephemeral"}}],
    }
    tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_LISTED_MODEL,
            messages=[cached_system, {"role": "user", "content": "Say hello"}],
            tools=[tool],
            reasoning_effort="low",
            api_key="corethink-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer corethink-test-key"
    assert body["model"] == "anthropic/claude-sonnet-5.6"
    assert body["messages"][0] == cached_system
    assert body["tools"] == [tool]
    assert body["reasoning_effort"] == "low"
    assert response.choices[0].message.content == "Hello from CoreThink"


@pytest.mark.usefixtures("local_model_cost_map")
def test_corethink_bills_the_cost_the_gateway_reports_for_a_model_without_a_row():
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_UNLISTED_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="corethink-test-key"
        )

    assert _UNLISTED_MODEL not in _CORETHINK_ROWS
    assert litellm.completion_cost(completion_response=response) == pytest.approx(_REPORTED_COST)


@pytest.mark.usefixtures("local_model_cost_map")
def test_corethink_stream_bills_the_cost_in_the_final_usage_chunk():
    messages: Final = [{"role": "user", "content": "Say hello"}]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, text=_STREAM_BODY, headers={"content-type": "text/event-stream"}
        )
        chunks: Final = tuple(
            litellm.completion(
                model=_UNLISTED_MODEL,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
                api_key="corethink-test-key",
            )
        )

    rebuilt: Final = litellm.stream_chunk_builder(list(chunks), messages=messages)
    assert rebuilt.choices[0].message.content == "Hello"
    assert litellm.completion_cost(
        completion_response=rebuilt, model=_UNLISTED_MODEL, custom_llm_provider="corethink"
    ) == pytest.approx(_REPORTED_COST)


def test_corethink_responses_request_goes_to_the_native_responses_endpoint():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/responses").respond(200, json=_RESPONSE)
        response: Final = litellm.responses(model=_LISTED_MODEL, input="Say hello", api_key="corethink-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert (body["model"], body["input"]) == ("anthropic/claude-sonnet-5.6", "Say hello")
    assert response.output[0].content[0].text == "Hello from CoreThink"


def test_corethink_embedding_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/embeddings").respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(
            model="corethink/qwen/qwen3-embedding-8b", input=["Say hello"], api_key="corethink-test-key"
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert (body["model"], body["input"]) == ("qwen/qwen3-embedding-8b", ["Say hello"])
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]


@pytest.mark.usefixtures("local_model_cost_map")
def test_corethink_wildcard_lists_every_corethink_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _CORETHINK_ROWS
    assert set(get_known_models_from_wildcard("corethink/*")) == _CORETHINK_ROWS
