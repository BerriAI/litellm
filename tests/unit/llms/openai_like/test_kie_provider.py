import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.cost.dispatch import cost_per_token
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

KIE_OPENAI_BASE: Final = "https://api.kie.ai/openai/v1"
KIE_XAI_BASE: Final = "https://api.kie.ai/xai/v1"
KIE_ANTHROPIC_BASE: Final = "https://api.kie.ai/anthropic"
KIE_GEMINI_NEON_BASE: Final = "https://api.kie.ai/gemini-4-neon-openai/v1"


def _chat_completion_body(model: str = "gemini-4-neon") -> dict[str, object]:
    return {
        "id": "chatcmpl_kie",
        "object": "chat.completion",
        "created": 1_789_000_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from Kie AI"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
    }


def _responses_body(model: str = "gpt-6.3-astra") -> dict[str, object]:
    return {
        "id": "resp_kie",
        "object": "response",
        "created_at": 1_789_000_000,
        "model": model,
        "status": "completed",
        "output": [
            {
                "id": "msg_kie",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello from Kie Responses", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 6, "output_tokens": 4, "total_tokens": 10},
    }


def _messages_body(model: str = "claude-sonnet-5-6") -> dict[str, object]:
    return {
        "id": "msg_kie_claude",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "Hello from Kie Anthropic"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 6, "output_tokens": 4},
    }


@pytest.mark.usefixtures("local_model_cost_map")
def test_kie_wildcard_lists_every_kie_row() -> None:
    expected: Final = sorted(
        model for model, info in litellm.model_cost.items() if info.get("litellm_provider") == "kie"
    )
    assert expected
    assert sorted(litellm.models_by_provider["kie"]) == expected
    assert sorted(litellm.kie_models) == expected


@pytest.mark.parametrize(
    ("model_id", "expected_base"),
    [
        ("gpt-6.3-astra", KIE_OPENAI_BASE),
        ("grok-4-7", KIE_XAI_BASE),
        ("claude-sonnet-5-6", KIE_ANTHROPIC_BASE),
        ("gemini-4-neon", KIE_GEMINI_NEON_BASE),
    ],
)
def test_kie_provider_resolution_routes_by_model_family(
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    expected_base: str,
) -> None:
    monkeypatch.setenv("KIE_API_KEY", "kie-env-key")
    monkeypatch.delenv("KIE_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=f"kie/{model_id}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == model_id
    assert provider == "kie"
    assert api_key == "kie-env-key"
    assert api_base == expected_base


def test_kie_keeps_explicit_credentials_over_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIE_API_KEY", "kie-env-key")
    monkeypatch.setenv("KIE_API_BASE", "https://kie-env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="kie/gpt-6.3-astra",
        custom_llm_provider=None,
        api_base="https://proxy.example.com/kie/v1",
        api_key="kie-explicit-key",
    )

    assert provider == "kie"
    assert api_key == "kie-explicit-key"
    assert api_base == "https://proxy.example.com/kie/v1"


def test_kie_responses_sets_explicit_stream_false_when_omitted() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{KIE_OPENAI_BASE}/responses").respond(
            200, json=_responses_body("gpt-6.3-astra")
        )
        response: Final = litellm.responses(
            model="kie/gpt-6.3-astra",
            input="Say hello",
            api_key="kie-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer kie-test-key"
    assert body["model"] == "gpt-6.3-astra"
    assert body["stream"] is False
    assert response.output[0].content[0].text == "Hello from Kie Responses"


def test_kie_grok_responses_routes_to_xai_wire_surface() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{KIE_XAI_BASE}/responses").respond(
            200, json=_responses_body("grok-4-7")
        )
        response: Final = litellm.responses(
            model="kie/grok-4-7",
            input="Say hello",
            api_key="kie-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == f"{KIE_XAI_BASE}/responses"
    assert body["model"] == "grok-4-7"
    assert body["stream"] is False
    assert response.output[0].content[0].text == "Hello from Kie Responses"


def test_kie_chat_completion_bridges_responses_mode_models() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{KIE_OPENAI_BASE}/responses").respond(
            200, json=_responses_body("gpt-6.1-sol")
        )
        response: Final = litellm.completion(
            model="kie/gpt-6.1-sol",
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="kie-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert body["model"] == "gpt-6.1-sol"
    assert body["stream"] is False
    assert response.choices[0].message.content == "Hello from Kie Responses"


def test_kie_chat_completion_request_for_chat_endpoint_model() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{KIE_GEMINI_NEON_BASE}/chat/completions").respond(
            200, json=_chat_completion_body("gemini-4-neon")
        )
        response: Final = litellm.completion(
            model="kie/gemini-4-neon",
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="kie-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer kie-test-key"
    assert body["model"] == "gemini-4-neon"
    assert response.choices[0].message.content == "Hello from Kie AI"


@pytest.mark.asyncio
async def test_kie_anthropic_messages_request_is_sent_natively_with_bearer_auth() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{KIE_ANTHROPIC_BASE}/v1/messages").respond(
            200, json=_messages_body("claude-sonnet-5-6")
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model="kie/claude-sonnet-5-6",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="kie-test-key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer kie-test-key"
    assert body["model"] == "claude-sonnet-5-6"
    assert response["content"][0]["text"] == "Hello from Kie Anthropic"


@pytest.mark.usefixtures("local_model_cost_map")
def test_kie_model_costs_and_capabilities() -> None:
    kie_models: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("kie/")))
    assert len(kie_models) >= 9
    for model in kie_models:
        info = litellm.get_model_info(model)
        assert info["litellm_provider"] == "kie"
        prompt_cost, completion_cost = cost_per_token(
            model=model,
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
            custom_llm_provider="kie",
        )
        assert prompt_cost == pytest.approx(info["input_cost_per_token"] * 1_000_000)
        assert completion_cost == pytest.approx(info["output_cost_per_token"] * 1_000_000)
