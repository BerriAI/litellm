import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_BASE: Final = "https://llm.protoface.com/v1"
_MODEL: Final = "protoface/deepseek/deepseek-v4.1-flash-1214"
_RESPONSE: Final = {
    "id": "chatcmpl_protoface",
    "object": "chat.completion",
    "created": 1797285594,
    "model": "deepseek/deepseek-v4.1-flash-1214",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello", "reasoning_content": "A greeting"},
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
_ROWS: Final = json.loads((Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text())


def test_protoface_resolves_canonical_id_and_env_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROTOFACE_API_KEY", "protoface-test-key")
    monkeypatch.delenv("PROTOFACE_API_BASE", raising=False)
    result: Final = get_llm_provider(model=_MODEL)
    assert result == ("deepseek/deepseek-v4.1-flash-1214", "protoface", "protoface-test-key", _BASE)


@pytest.mark.parametrize("explicit", (False, True))
def test_protoface_explicit_credentials_override_environment(monkeypatch: pytest.MonkeyPatch, explicit: bool) -> None:
    monkeypatch.setenv("PROTOFACE_API_KEY", "protoface-env-key")
    monkeypatch.setenv("PROTOFACE_API_BASE", "https://protoface.example/v1")
    result: Final = get_llm_provider(
        model=_MODEL,
        api_key="protoface-explicit-key" if explicit else None,
        api_base="https://explicit.example/v1" if explicit else None,
    )
    expected: Final = (
        ("protoface", "protoface-explicit-key", "https://explicit.example/v1")
        if explicit
        else ("protoface", "protoface-env-key", "https://protoface.example/v1")
    )
    assert result[1:] == expected


@pytest.mark.usefixtures("local_model_cost_map")
def test_protoface_chat_translates_request_response_and_cached_usage() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(200, json=_RESPONSE)
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=64,
            reasoning_effort="none",
            api_key="protoface-test-key",
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer protoface-test-key"
    assert body == {
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 64,
        "reasoning_effort": "none",
    }
    assert response.choices[0].message.content == "Hello"
    assert response.choices[0].message.reasoning_content == "A greeting"
    row: Final = _ROWS[_MODEL]
    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_protoface_stream_preserves_content_and_terminal_usage() -> None:
    events: Final = (
        {
            "id": "chatcmpl_protoface",
            "object": "chat.completion.chunk",
            "created": 1797285594,
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl_protoface",
            "object": "chat.completion.chunk",
            "created": 1797285594,
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "choices": [],
            "usage": _RESPONSE["usage"],
        },
    )
    finished: Final = {
        "id": "chatcmpl_protoface",
        "object": "chat.completion.chunk",
        "created": 1797285594,
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    wire: Final = (
        "".join(f"data: {json.dumps(event)}\n\n" for event in (events[0], finished, events[1])) + "data: [DONE]\n\n"
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(
            200, content=wire, headers={"content-type": "text/event-stream"}
        )
        chunks: Final = tuple(
            litellm.completion(
                model=_MODEL,
                messages=[{"role": "user", "content": "Say hello"}],
                api_key="protoface-test-key",
                stream=True,
                stream_options={"include_usage": True},
            )
        )
    assert json.loads(route.calls.last.request.content)["stream_options"] == {"include_usage": True}
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "Hello"
    assert tuple(chunk.usage.total_tokens for chunk in chunks if getattr(chunk, "usage", None)) == (13,)


def test_protoface_rejects_invalid_credentials() -> None:
    with respx.mock() as upstream:
        upstream.post(f"{_BASE}/chat/completions").respond(
            401, json={"error": {"message": "Invalid API key", "type": "authentication_error"}}
        )
        with pytest.raises(litellm.AuthenticationError):
            litellm.completion(
                model=_MODEL,
                messages=[{"role": "user", "content": "Hello"}],
                api_key="protoface-invalid-key",
                num_retries=0,
            )
