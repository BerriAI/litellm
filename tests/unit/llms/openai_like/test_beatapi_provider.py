import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage
from litellm.utils import trim_messages, validate_environment

_DEFAULT_API_BASE: Final = "https://api.beatapi.io/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"


def _runtime_test_credential(label: str) -> str:
    return "-".join(("unit", label, "credential"))


def _runtime_bearer_header(credential: str) -> str:
    return " ".join(("Bearer", credential))


_CHAT_MODEL: Final = "beatapi/deepseek-v4.1-flash"
_RESPONSES_MODEL: Final = "beatapi/gpt-6.3-astra"
_MESSAGES_MODEL: Final = "beatapi/claude-opus-5-6"

_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_BEATAPI_MODELS: Final = tuple(sorted(name for name in _COST_MAP_ROWS if name.startswith("beatapi/")))

_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_beatapi",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "deepseek-v4.1-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from BeatAPI", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 5,
        "total_tokens": 105,
        "prompt_tokens_details": {"cached_tokens": 80},
    },
}

_RESPONSES_PAYLOAD: Final = {
    "id": "resp_beatapi",
    "object": "response",
    "created_at": 1_790_000_000,
    "model": "gpt-6.3-astra",
    "status": "completed",
    "output": [
        {
            "id": "msg_beatapi",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello from BeatAPI Responses", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
}

_ANTHROPIC_MESSAGES_PAYLOAD: Final = {
    "id": "msg_beatapi_01",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-6",
    "content": [{"type": "text", "text": "Hello from BeatAPI Messages"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 5},
}


def test_beatapi_is_a_registered_provider(local_model_cost_map: None) -> None:
    assert litellm.LlmProviders.BEATAPI.value == "beatapi"
    assert "beatapi" in litellm.provider_list
    assert "beatapi" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert len(_BEATAPI_MODELS) == 16
    assert "beatapi/claude-opus-5-6" in _BEATAPI_MODELS
    assert "beatapi/claude-sonnet-5-6" in _BEATAPI_MODELS
    assert set(litellm.models_by_provider["beatapi"]) == set(_BEATAPI_MODELS)


def test_beatapi_validate_environment_checks_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BEATAPI_API_KEY", raising=False)
    assert validate_environment(model="beatapi/claude-opus-5-6") == {
        "keys_in_environment": False,
        "missing_keys": ["BEATAPI_API_KEY"],
    }

    env_credential: Final = _runtime_test_credential("env")
    monkeypatch.setenv("BEATAPI_API_KEY", env_credential)
    assert validate_environment(model="beatapi/claude-opus-5-6") == {
        "keys_in_environment": True,
        "missing_keys": [],
    }

    monkeypatch.delenv("BEATAPI_API_KEY", raising=False)
    assert validate_environment(model="beatapi/claude-opus-5-6", api_key=_runtime_test_credential("explicit")) == {
        "keys_in_environment": True,
        "missing_keys": [],
    }


def test_beatapi_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    env_credential: Final = _runtime_test_credential("env")
    explicit_credential: Final = _runtime_test_credential("explicit")
    monkeypatch.setenv("BEATAPI_API_KEY", env_credential)
    monkeypatch.delenv("BEATAPI_API_BASE", raising=False)

    assert get_llm_provider(model=_CHAT_MODEL) == (
        "deepseek-v4.1-flash",
        "beatapi",
        env_credential,
        _DEFAULT_API_BASE,
    )

    monkeypatch.setenv("BEATAPI_API_BASE", "https://beatapi.env.example/v1")
    assert get_llm_provider(model=_CHAT_MODEL) == (
        "deepseek-v4.1-flash",
        "beatapi",
        env_credential,
        "https://beatapi.env.example/v1",
    )

    assert get_llm_provider(
        model=_CHAT_MODEL,
        api_key=explicit_credential,
        api_base="https://gateway.example/v1",
    ) == ("deepseek-v4.1-flash", "beatapi", explicit_credential, "https://gateway.example/v1")


def test_beatapi_api_base_routes_an_unprefixed_model_to_beatapi(monkeypatch: pytest.MonkeyPatch) -> None:
    env_credential: Final = _runtime_test_credential("env")
    monkeypatch.setenv("BEATAPI_API_KEY", env_credential)

    model, provider, api_key, api_base = get_llm_provider(
        model="deepseek-v4.1-flash",
        api_base=_DEFAULT_API_BASE,
    )

    assert (model, provider, api_key, api_base) == (
        "deepseek-v4.1-flash",
        "beatapi",
        env_credential,
        _DEFAULT_API_BASE,
    )


def test_beatapi_chat_forwards_reasoning_and_accounts_for_cache(local_model_cost_map: None) -> None:
    test_credential: Final = _runtime_test_credential("chat")
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            api_key=test_credential,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == _runtime_bearer_header(test_credential)
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from BeatAPI"
    assert response.choices[0].message.reasoning_content == "Say hi"

    rates: Final = litellm.model_cost[_CHAT_MODEL]
    expected: Final = (
        20 * rates["input_cost_per_token"]
        + 80 * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert rates["cache_read_input_token_cost"] < rates["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("model", "prompt_tokens", "cached_tokens", "completion_tokens", "in_key", "cache_key", "out_key"),
    (
        (
            "beatapi/claude-haiku-5-5",
            120_000,
            20_000,
            1_000,
            "input_cost_per_token_above_100k_tokens",
            "cache_read_input_token_cost_above_100k_tokens",
            "output_cost_per_token_above_100k_tokens",
        ),
        (
            "beatapi/gpt-6.3-astra",
            300_000,
            50_000,
            2_000,
            "input_cost_per_token_above_272k_tokens",
            "cache_read_input_token_cost_above_272k_tokens",
            "output_cost_per_token_above_272k_tokens",
        ),
        (
            "beatapi/grok-4.7",
            250_000,
            50_000,
            1_000,
            "input_cost_per_token_above_199999_tokens",
            "cache_read_input_token_cost_above_199999_tokens",
            "output_cost_per_token_above_199999_tokens",
        ),
    ),
)
def test_beatapi_long_context_tier_pricing(
    local_model_cost_map: None,
    model: str,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    in_key: str,
    cache_key: str,
    out_key: str,
) -> None:
    rates: Final = litellm.model_cost[model]
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
        ),
    )
    expected: Final = (
        (prompt_tokens - cached_tokens) * rates[in_key]
        + cached_tokens * rates[cache_key]
        + completion_tokens * rates[out_key]
    )
    assert litellm.completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="beatapi",
    ) == pytest.approx(expected)


def test_beatapi_grok_4_7_tier_boundary_at_200k_tokens(local_model_cost_map: None) -> None:
    model: Final = "beatapi/grok-4.7"
    rates: Final = litellm.model_cost[model]

    below_threshold: Final = ModelResponse(
        model=model,
        usage=Usage(prompt_tokens=199_999, completion_tokens=0, total_tokens=199_999),
    )
    at_threshold: Final = ModelResponse(
        model=model,
        usage=Usage(prompt_tokens=200_000, completion_tokens=0, total_tokens=200_000),
    )
    at_threshold_with_cache_and_output: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=200_000,
            completion_tokens=1_000,
            total_tokens=201_000,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=50_000),
        ),
    )

    assert litellm.completion_cost(
        completion_response=below_threshold,
        model=model,
        custom_llm_provider="beatapi",
    ) == pytest.approx(199_999 * rates["input_cost_per_token"])
    assert litellm.completion_cost(
        completion_response=at_threshold,
        model=model,
        custom_llm_provider="beatapi",
    ) == pytest.approx(200_000 * rates["input_cost_per_token_above_199999_tokens"])
    assert litellm.completion_cost(
        completion_response=at_threshold_with_cache_and_output,
        model=model,
        custom_llm_provider="beatapi",
    ) == pytest.approx(
        150_000 * rates["input_cost_per_token_above_199999_tokens"]
        + 50_000 * rates["cache_read_input_token_cost_above_199999_tokens"]
        + 1_000 * rates["output_cost_per_token_above_199999_tokens"]
    )


def test_beatapi_model_vision_capabilities_and_limits(local_model_cost_map: None) -> None:
    # Verified 2026-12-23 against https://api.beatapi.io/v1/text/models and https://api.beatapi.io/v1/pricing.
    text_only_models: Final = frozenset(
        {
            "beatapi/deepseek-v4-pro-0813",
            "beatapi/gemini-4-hydrogen",
            "beatapi/glm-5.4",
        }
    )
    for model in _BEATAPI_MODELS:
        expected_vision: Final = model not in text_only_models
        assert litellm.model_cost[model]["supports_vision"] is expected_vision
        assert litellm.supports_vision(model=model) is expected_vision
    # Verified 2026-12-23 against https://api.beatapi.io/v1/text/models and /v1/pricing.
    assert litellm.model_cost["beatapi/gemini-4-hydrogen"]["max_output_tokens"] == 1_000_000
    assert litellm.model_cost["beatapi/claude-opus-5-6"]["supports_pdf_input"] is True
    assert litellm.model_cost["beatapi/claude-opus-5-6"]["cache_creation_input_token_cost_above_1hr"] == pytest.approx(
        2.8e-06
    )
    assert "supports_pdf_input" not in litellm.model_cost["beatapi/claude-sonnet-5-6"]
    assert litellm.model_cost["beatapi/claude-sonnet-5-6"][
        "cache_creation_input_token_cost_above_1hr"
    ] == pytest.approx(1.4e-06)
    for claude_model in (
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    ):
        beatapi_row: Final = litellm.model_cost[f"beatapi/{claude_model}"]
        upstream_row: Final = litellm.model_cost[claude_model]
        for flag in (
            "supports_adaptive_thinking",
            "thinking_always_on",
            "thinking_on_by_default",
            "supports_between_tools_thinking",
        ):
            assert beatapi_row.get(flag) is upstream_row.get(flag), f"{claude_model} mismatch on {flag}"


def test_beatapi_gpt6_uses_native_responses_endpoint() -> None:
    test_credential: Final = _runtime_test_credential("responses")
    with respx.mock() as upstream:
        route: Final = upstream.post(_RESPONSES_URL).respond(200, json=_RESPONSES_PAYLOAD)
        response: Final = litellm.responses(
            model=_RESPONSES_MODEL,
            api_key=test_credential,
            input="Say hello",
            store=False,
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _RESPONSES_URL
    assert request.headers["authorization"] == _runtime_bearer_header(test_credential)
    assert body["model"] == "gpt-6.3-astra"
    assert response.output[0].content[0].text == "Hello from BeatAPI Responses"


def test_beatapi_non_responses_model_bridges_responses_to_chat_completions() -> None:
    test_credential: Final = _runtime_test_credential("responses-bridge")
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model=_CHAT_MODEL,
            api_key=test_credential,
            input="Say hello",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from BeatAPI"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "upstream_model"),
    (
        ("beatapi/claude-opus-5-6", "claude-opus-5-6"),
        ("beatapi/claude-sonnet-5-6", "claude-sonnet-5-6"),
        ("beatapi/claude-opus-5-5", "claude-opus-5-5"),
    ),
)
async def test_beatapi_claude_uses_native_anthropic_messages_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    upstream_model: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    test_credential: Final = _runtime_test_credential("messages")
    payload: Final = {**_ANTHROPIC_MESSAGES_PAYLOAD, "model": upstream_model}
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(200, json=payload)
        response: Final = await litellm.anthropic.messages.acreate(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Say hello",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                }
            ],
            max_tokens=32,
            api_key=test_credential,
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _MESSAGES_URL
    assert request.headers["authorization"] == _runtime_bearer_header(test_credential)
    assert body["model"] == upstream_model
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert any(block.get("text") == "Hello from BeatAPI Messages" for block in response["content"])


@pytest.mark.asyncio
async def test_beatapi_non_claude_model_bridges_messages_to_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    test_credential: Final = _runtime_test_credential("messages-bridge")
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key=test_credential,
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from BeatAPI" for block in response["content"])


def test_beatapi_models_trim_to_their_input_budget(local_model_cost_map: None) -> None:
    model_names: Final = tuple(model for model in litellm.model_cost if model.startswith("beatapi/"))
    assert len(model_names) == 16
    messages: Final = [{"role": "user", "content": "hello " * 500}]
    budget: Final = 100
    for model in model_names:
        trimmed: Final = trim_messages(
            messages,
            model=model,
            trim_ratio=budget / litellm.model_cost[model]["max_input_tokens"],
        )
        assert litellm.token_counter(model=model, messages=messages) > budget
        assert litellm.token_counter(model=model, messages=trimmed) <= budget


@pytest.mark.usefixtures("local_model_cost_map")
def test_beatapi_wildcard_lists_every_beatapi_row() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("beatapi/*")) == set(_BEATAPI_MODELS)


def test_beatapi_backup_registries_and_add_model_form_match() -> None:
    package_root: Final = Path(litellm.__file__).parent
    repo_root: Final = package_root.parent

    cost_map: Final = json.loads((repo_root / "model_prices_and_context_window.json").read_text())
    cost_map_backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    beatapi_cost_rows: Final = {name: entry for name, entry in cost_map.items() if name.startswith("beatapi/")}
    assert tuple(sorted(beatapi_cost_rows)) == _BEATAPI_MODELS
    assert beatapi_cost_rows == {name: cost_map_backup[name] for name in beatapi_cost_rows}

    endpoints_root: Final = json.loads((repo_root / "provider_endpoints_support.json").read_text())
    endpoints_backup: Final = json.loads((package_root / "provider_endpoints_support_backup.json").read_text())
    assert endpoints_root["providers"]["beatapi"] == endpoints_backup["providers"]["beatapi"]
    assert endpoints_root["providers"]["beatapi"]["endpoints"]["chat_completions"] is True
    assert endpoints_root["providers"]["beatapi"]["endpoints"]["responses"] is True
    assert endpoints_root["providers"]["beatapi"]["endpoints"]["messages"] is True

    fields: Final = json.loads((package_root / "proxy/public_endpoints/provider_create_fields.json").read_text())
    beatapi_form: Final = next(provider for provider in fields if provider["litellm_provider"] == "beatapi")
    assert beatapi_form["provider"] == "BEATAPI"
    assert beatapi_form["default_model_placeholder"] in _BEATAPI_MODELS
    assert {field["key"]: field["required"] for field in beatapi_form["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }
