import json
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.fluence.cloud/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_fluence",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "fluence/coder",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Fluence"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}
_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _sse(*events: dict[str, object]) -> bytes:
    return b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events) + b"data: [DONE]\n\n"


def test_fluence_is_a_registered_provider():
    assert litellm.LlmProviders.FLUENCE.value == "fluence"
    assert "fluence" in litellm.provider_list
    assert "fluence" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


@pytest.mark.parametrize(
    ("model", "expected_model"),
    [
        ("fluence/fluence/coder", "fluence/coder"),
        ("fluence/openai/gpt-4.1-nano", "openai/gpt-4.1-nano"),
    ],
)
def test_fluence_provider_resolution_keeps_the_nested_model_id(
    monkeypatch: pytest.MonkeyPatch, model: str, expected_model: str
):
    monkeypatch.setenv("FLUENCE_API_KEY", "fluence-env-key")
    monkeypatch.delenv("FLUENCE_API_BASE", raising=False)

    resolved_model, provider, api_key, api_base = get_llm_provider(
        model=model,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert resolved_model == expected_model
    assert provider == "fluence"
    assert api_key == "fluence-env-key"
    assert api_base == _DEFAULT_API_BASE


def test_fluence_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLUENCE_API_KEY", "fluence-env-key")
    monkeypatch.setenv("FLUENCE_API_BASE", "https://fluence.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="fluence/fluence/coder",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "fluence"
    assert api_base == "https://fluence.env.example/v1"


def test_fluence_explicit_credentials_win_over_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLUENCE_API_KEY", "fluence-env-key")
    monkeypatch.setenv("FLUENCE_API_BASE", "https://fluence.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="fluence/fluence/coder",
        custom_llm_provider=None,
        api_base="https://fluence.internal.example/v1",
        api_key="fluence-explicit-key",
    )

    assert provider == "fluence"
    assert api_key == "fluence-explicit-key"
    assert api_base == "https://fluence.internal.example/v1"


def test_fluence_models_use_provider_defaults_without_cost_map_rows():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert not any(name.startswith("fluence/") for name in litellm.model_cost)
    assert supports_function_calling("fluence/fluence/coder") is True
    assert supports_reasoning("fluence/fluence/coder") is True


def test_fluence_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    fluence: Final = next(provider for provider in providers if provider["litellm_provider"] == "fluence")

    assert fluence["provider"] == "FLUENCE"
    assert fluence["provider_display_name"] == "Fluence"
    assert fluence["default_model_placeholder"] == "fluence/fluence/coder"
    assert {field["key"]: field["required"] for field in fluence["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_fluence_endpoint_support_backup_mirrors_root():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["fluence"]
    root: Final = json.loads(root_path.read_text())["providers"]["fluence"]

    assert backup == root
    assert root["display_name"] == "Fluence (`fluence`)"


def test_fluence_chat_completion_request_forwards_tools_and_reasoning_effort():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="fluence/fluence/coder",
            messages=[{"role": "user", "content": "Say hello"}],
            tools=[_TOOL],
            tool_choice="auto",
            reasoning_effort="low",
            max_completion_tokens=64,
            api_key="fluence-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer fluence-test-key"
    assert body["model"] == "fluence/coder"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["tools"] == [_TOOL]
    assert body["tool_choice"] == "auto"
    assert body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] == 64
    assert response.choices[0].message.content == "Hello from Fluence"


def test_fluence_streaming_chat_completion_keeps_final_usage():
    chunk: Final = {
        "id": "chatcmpl_fluence",
        "object": "chat.completion.chunk",
        "created": 1_790_000_000,
        "model": "fluence/coder",
    }
    stream_body: Final = _sse(
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}]},
        {**chunk, "choices": [{"index": 0, "delta": {"content": " from Fluence"}, "finish_reason": "stop"}]},
        {**chunk, "choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}},
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).mock(
            return_value=httpx.Response(200, content=stream_body, headers={"content-type": "text/event-stream"})
        )
        chunks: Final = list(
            litellm.completion(
                model="fluence/fluence/coder",
                messages=[{"role": "user", "content": "Say hello"}],
                stream=True,
                stream_options={"include_usage": True},
                api_key="fluence-test-key",
            )
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert "".join(part.choices[0].delta.content or "" for part in chunks if part.choices) == "Hello from Fluence"
    usage_chunks: Final = [part for part in chunks if getattr(part, "usage", None)]
    assert usage_chunks[-1].usage.total_tokens == 7


def test_fluence_chat_never_borrows_the_openai_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FLUENCE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        with pytest.raises(litellm.AuthenticationError, match="FLUENCE_API_KEY"):
            litellm.completion(model="fluence/fluence/coder", messages=[{"role": "user", "content": "Say hello"}])

    assert route.call_count == 0


@pytest.mark.parametrize(
    ("model", "expected_model"),
    [
        ("fluence/fluence/coder", "fluence/coder"),
        ("fluence/openai/gpt-4.1-nano", "openai/gpt-4.1-nano"),
    ],
)
def test_fluence_responses_request_is_bridged_to_chat_completions(model: str, expected_model: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model=model,
            input="Say hello",
            api_key="fluence-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == expected_model
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Fluence"


@pytest.mark.asyncio
async def test_fluence_async_responses_request_keeps_the_routing_profile_id(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        await litellm.aresponses(model="fluence/fluence/coder", input="Say hello", api_key="fluence-test-key")

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["model"] == "fluence/coder"


@pytest.mark.asyncio
async def test_fluence_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="fluence/fluence/coder",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="fluence-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer fluence-test-key"
    assert body["model"] == "fluence/coder"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert any(block.get("text") == "Hello from Fluence" for block in response["content"])
