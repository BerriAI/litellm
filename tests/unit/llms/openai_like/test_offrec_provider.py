import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.offrec.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MODEL: Final = "claude-haiku-5-5"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_offrec",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from offrec"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}
_EXPECTED_ENDPOINTS: Final = {
    "chat_completions": True,
    "messages": True,
    "responses": True,
    "text_completion": False,
    "embeddings": False,
    "image_generations": False,
    "audio_transcriptions": False,
    "audio_speech": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}
OFFREC_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("offrec/")))
OFFREC_CACHE_WRITE_MODELS: Final = tuple(
    name for name in OFFREC_MODELS if "cache_creation_input_token_cost" in litellm.model_cost[name]
)


def test_offrec_is_a_registered_provider():
    assert litellm.LlmProviders.OFFREC.value == "offrec"
    assert "offrec" in litellm.provider_list
    assert "offrec" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_offrec_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OFFREC_API_KEY", "offrec-test-key")
    monkeypatch.delenv("OFFREC_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=f"offrec/{_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == _MODEL
    assert provider == "offrec"
    assert api_key == "offrec-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_offrec_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OFFREC_API_KEY", "offrec-env-key")
    monkeypatch.setenv("OFFREC_API_BASE", "https://offrec.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=f"offrec/{_MODEL}",
        custom_llm_provider=None,
        api_base="https://offrec.internal.example/v1",
        api_key="offrec-explicit-key",
    )

    assert provider == "offrec"
    assert api_key == "offrec-explicit-key"
    assert api_base == "https://offrec.internal.example/v1"


def test_offrec_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OFFREC_API_KEY", "offrec-env-key")
    monkeypatch.setenv("OFFREC_API_BASE", "https://offrec.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model=f"offrec/{_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "offrec"
    assert api_base == "https://offrec.env.example/v1"


def test_offrec_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OFFREC_API_KEY", "offrec-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model=_MODEL,
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == _MODEL
    assert provider == "offrec"
    assert api_key == "offrec-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", OFFREC_MODELS)
def test_offrec_model_cost_and_capabilities(model: str):
    from litellm.cost_calculator import cost_per_token
    from litellm.utils import (
        supports_function_calling,
        supports_prompt_caching,
        supports_reasoning,
        supports_response_schema,
        supports_tool_choice,
        supports_vision,
    )

    entry: Final = litellm.model_cost[model]
    prompt_cost, completion_cost = cost_per_token(
        model=model,
        prompt_tokens=1_000,
        completion_tokens=1_000,
        custom_llm_provider="offrec",
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 1_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 1_000)
    if entry["supports_prompt_caching"]:
        cached_prompt_cost, _ = cost_per_token(
            model=model,
            prompt_tokens=1_000,
            completion_tokens=0,
            cache_read_input_tokens=1_000,
            custom_llm_provider="offrec",
        )
        assert cached_prompt_cost == pytest.approx(entry["cache_read_input_token_cost"] * 1_000)
    assert model_info["max_tokens"] == entry["max_output_tokens"]
    assert model_info["litellm_provider"] == "offrec"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_prompt_caching(model) is entry["supports_prompt_caching"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


def test_offrec_haiku_long_prompt_bills_every_token_at_the_long_context_rate():
    """offrec bills every token of a call over 100K input tokens at Haiku 5.5's
    long-context rates ($0.50 in / $2.50 out per 1M), as /v1/llm/pricing states."""
    from litellm.cost_calculator import cost_per_token

    short_in, short_out = cost_per_token(
        model="offrec/claude-haiku-5-5", prompt_tokens=100_000, completion_tokens=1_000, custom_llm_provider="offrec"
    )
    long_in, long_out = cost_per_token(
        model="offrec/claude-haiku-5-5", prompt_tokens=100_001, completion_tokens=1_000, custom_llm_provider="offrec"
    )

    assert short_in == pytest.approx(100_000 * 0.10 / 1e6)
    assert short_out == pytest.approx(1_000 * 0.50 / 1e6)
    assert long_in == pytest.approx(100_001 * 0.50 / 1e6)
    assert long_out == pytest.approx(1_000 * 2.50 / 1e6)


@pytest.mark.parametrize("model", OFFREC_MODELS)
def test_offrec_prompt_caching_flag_matches_a_cache_read_price(model: str):
    entry: Final = litellm.model_cost[model]

    assert entry["supports_prompt_caching"] is ("cache_read_input_token_cost" in entry)


@pytest.mark.parametrize("model", OFFREC_CACHE_WRITE_MODELS)
def test_offrec_usage_cache_reads_and_writes_bill_at_the_row_prices(model: str):
    """offrec counts cache reads and writes inside prompt_tokens and reports them as
    prompt_tokens_details.cached_tokens and prompt_tokens_details.cache_write_tokens."""
    from litellm.types.utils import ModelResponse, Usage

    entry: Final = litellm.model_cost[model]
    usage: Final = Usage(
        prompt_tokens=1_000,
        completion_tokens=10,
        total_tokens=1_010,
        prompt_tokens_details={"cached_tokens": 300, "cache_write_tokens": 600},
    )

    cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(model=model.removeprefix("offrec/"), usage=usage),
        model=model,
        custom_llm_provider="offrec",
    )

    assert cost == pytest.approx(
        100 * entry["input_cost_per_token"]
        + 300 * entry["cache_read_input_token_cost"]
        + 600 * entry["cache_creation_input_token_cost"]
        + 10 * entry["output_cost_per_token"]
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_offrec_wildcard_expands_to_every_offrec_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("offrec/*")) == set(OFFREC_MODELS)


def test_offrec_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("offrec/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("offrec/a-model-not-in-the-cost-map") is True


def test_offrec_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    offrec_entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("offrec/")}

    assert offrec_entries
    assert tuple(sorted(offrec_entries)) == OFFREC_MODELS
    assert offrec_entries == {name: backup[name] for name in offrec_entries}


def test_offrec_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    offrec: Final = next(provider for provider in providers if provider["litellm_provider"] == "offrec")

    assert offrec["provider"] == "OFFREC"
    assert offrec["provider_display_name"] == "offrec"
    assert offrec["default_model_placeholder"] in OFFREC_MODELS
    assert {field["key"]: field["required"] for field in offrec["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_offrec_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["offrec"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["offrec"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


@pytest.mark.parametrize("reasoning_effort", ["none", "max"])
def test_offrec_chat_completion_request(reasoning_effort: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=f"offrec/{_MODEL}",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="offrec-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer offrec-test-key"
    assert body["model"] == _MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from offrec"


def test_offrec_streaming_request():
    chunks: Final = [
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1_790_000_000,
            "model": _MODEL,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}, "finish_reason": None}],
        },
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1_790_000_000,
            "model": _MODEL,
            "choices": [{"index": 0, "delta": {"content": "from offrec"}, "finish_reason": "stop"}],
        },
    ]
    sse: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, text=sse, headers={"content-type": "text/event-stream"}
        )
        stream: Final = litellm.completion(
            model=f"offrec/{_MODEL}",
            messages=[{"role": "user", "content": "Say hello"}],
            stream=True,
            api_key="offrec-test-key",
        )
        text: Final = "".join((part.choices[0].delta.content or "") for part in stream)

    assert json.loads(route.calls.last.request.content)["stream"] is True
    assert text == "Hello from offrec"


def test_offrec_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model=f"offrec/{_MODEL}",
            input="Say hello",
            api_key="offrec-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer offrec-test-key"
    assert body["model"] == _MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from offrec"


@pytest.mark.asyncio
async def test_offrec_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"offrec/{_MODEL}",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="offrec-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer offrec-test-key"
    assert body["model"] == _MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from offrec" for block in response["content"])
