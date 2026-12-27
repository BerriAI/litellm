import json
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

CYSUO_API_BASE: Final = "https://api.cysuo.com/v1"
CYSUO_MODEL_ID: Final = "deepseek-v4.1-flash-1017"
CYSUO_MODEL: Final = f"cysuo/{CYSUO_MODEL_ID}"


def _chat_completion_body() -> dict[str, object]:
    return {
        "id": "chatcmpl_cysuo",
        "object": "chat.completion",
        "created": 1_786_000_000,
        "model": CYSUO_MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from Cysuo"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
    }


def _responses_body() -> dict[str, object]:
    return {
        "id": "resp_cysuo",
        "object": "response",
        "created_at": 1_786_000_000,
        "model": CYSUO_MODEL_ID,
        "status": "completed",
        "output": [
            {
                "id": "msg_cysuo",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello from Cysuo", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
    }


def _messages_body() -> dict[str, object]:
    return {
        "id": "msg_cysuo",
        "type": "message",
        "role": "assistant",
        "model": CYSUO_MODEL_ID,
        "content": [{"type": "text", "text": "Hello from Cysuo"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 4, "output_tokens": 3},
    }


@pytest.mark.usefixtures("local_model_cost_map")
def test_cysuo_wildcard_lists_every_cysuo_row() -> None:
    expected: Final = sorted(
        model for model, info in litellm.model_cost.items() if info.get("litellm_provider") == "cysuo"
    )
    assert expected
    assert sorted(get_known_models_from_wildcard("cysuo/*")) == expected


def test_cysuo_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CYSUO_API_KEY", "cysuo-env-key")
    monkeypatch.delenv("CYSUO_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=CYSUO_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == CYSUO_MODEL_ID
    assert provider == "cysuo"
    assert api_key == "cysuo-env-key"
    assert api_base == CYSUO_API_BASE


def test_cysuo_keeps_explicit_credentials_over_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CYSUO_API_KEY", "cysuo-env-key")
    monkeypatch.setenv("CYSUO_API_BASE", "https://cysuo-env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=CYSUO_MODEL,
        custom_llm_provider=None,
        api_base="https://proxy.example.com/cysuo/v1",
        api_key="cysuo-explicit-key",
    )

    assert provider == "cysuo"
    assert api_key == "cysuo-explicit-key"
    assert api_base == "https://proxy.example.com/cysuo/v1"


def test_cysuo_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{CYSUO_API_BASE}/chat/completions").respond(200, json=_chat_completion_body())
        response: Final = litellm.completion(
            model=CYSUO_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="cysuo-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer cysuo-test-key"
    assert body["model"] == CYSUO_MODEL_ID
    assert response.choices[0].message.content == "Hello from Cysuo"


def test_cysuo_chat_completion_reads_key_and_base_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CYSUO_API_KEY", "cysuo-env-key")
    monkeypatch.setenv("CYSUO_API_BASE", "https://proxy.example.com/cysuo/v1")
    with respx.mock() as upstream:
        route: Final = upstream.post("https://proxy.example.com/cysuo/v1/chat/completions").respond(
            200, json=_chat_completion_body()
        )
        litellm.completion(model=CYSUO_MODEL, messages=[{"role": "user", "content": "Say hello"}])

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer cysuo-env-key"


def test_cysuo_responses_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{CYSUO_API_BASE}/responses").respond(200, json=_responses_body())
        response: Final = litellm.responses(
            model=CYSUO_MODEL,
            input="Say hello",
            api_key="cysuo-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer cysuo-test-key"
    assert body["model"] == CYSUO_MODEL_ID
    assert response.output[0].content[0].text == "Hello from Cysuo"


@pytest.mark.asyncio
async def test_cysuo_anthropic_messages_request_is_sent_natively():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{CYSUO_API_BASE}/messages").respond(200, json=_messages_body())
        response: Final = await litellm.anthropic.messages.acreate(
            model=CYSUO_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="cysuo-test-key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer cysuo-test-key"
    assert body["model"] == CYSUO_MODEL_ID
    assert response["content"][0]["text"] == "Hello from Cysuo"
