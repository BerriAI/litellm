import json
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
from litellm.types.utils import (
    ModelResponse,
    PromptTokensDetailsWrapper,
    Usage,
)

MARTLLM_API_BASE: Final = "https://api.martllm.com/v1"
MARTLLM_CHAT_MODEL_ID: Final = "openai/gpt-6.3-astra"
MARTLLM_CHAT_MODEL: Final = f"martllm/{MARTLLM_CHAT_MODEL_ID}"
MARTLLM_ALIAS_MODEL_ID: Final = "deepseek/deepseek-chat-v3.1"
MARTLLM_ALIAS_MODEL: Final = f"martllm/{MARTLLM_ALIAS_MODEL_ID}"
MARTLLM_CANONICAL_ALIAS_SOURCE: Final = "martllm/deepseek/deepseek-v3.1"

_EXPECTED_ENDPOINTS: Final = {
    "chat_completions": True,
    "messages": True,
    "responses": True,
    "image_generations": False,
    "video_generations": False,
    "audio_speech": False,
    "embeddings": False,
    "audio_transcriptions": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}


def _chat_completion_body() -> dict[str, object]:
    return {
        "id": "chatcmpl_martllm",
        "object": "chat.completion",
        "created": 1_797_000_000,
        "model": MARTLLM_CHAT_MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from MartLLM"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "prompt_tokens_details": {"cached_tokens": 4},
        },
    }


def _responses_body() -> dict[str, object]:
    return {
        "id": "resp_martllm",
        "object": "response",
        "created_at": 1_797_000_000,
        "model": MARTLLM_CHAT_MODEL_ID,
        "status": "completed",
        "output": [
            {
                "id": "msg_martllm",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello from MartLLM", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
    }


def _messages_body() -> dict[str, object]:
    return {
        "id": "msg_martllm",
        "type": "message",
        "role": "assistant",
        "model": MARTLLM_CHAT_MODEL_ID,
        "content": [{"type": "text", "text": "Hello from MartLLM"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 4, "output_tokens": 3},
    }


@pytest.mark.usefixtures("local_model_cost_map")
def test_martllm_is_a_registered_provider() -> None:
    martllm_models: Final = sorted(
        model for model, info in litellm.model_cost.items() if info.get("litellm_provider") == "martllm"
    )
    assert litellm.LlmProviders.MARTLLM.value == "martllm"
    assert "martllm" in litellm.provider_list
    assert "martllm" in litellm.constants.openai_compatible_providers
    assert MARTLLM_API_BASE in litellm.constants.openai_compatible_endpoints
    assert len(martllm_models) >= 387
    assert MARTLLM_CHAT_MODEL in martllm_models
    assert MARTLLM_ALIAS_MODEL in martllm_models
    assert set(litellm.models_by_provider["martllm"]) == set(martllm_models)
    assert sorted(get_known_models_from_wildcard("martllm/*")) == martllm_models


def test_martllm_provider_resolution_preserves_vendor_model_slug(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "martllm-test-key")
    monkeypatch.delenv("MARTLLM_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=MARTLLM_CHAT_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == MARTLLM_CHAT_MODEL_ID
    assert provider == "martllm"
    assert api_key == "martllm-test-key"
    assert api_base == MARTLLM_API_BASE


def test_martllm_provider_resolves_with_custom_llm_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "martllm-env-key")
    monkeypatch.delenv("MARTLLM_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=MARTLLM_CHAT_MODEL_ID,
        custom_llm_provider="martllm",
        api_base=None,
        api_key=None,
    )

    assert model == MARTLLM_CHAT_MODEL_ID
    assert provider == "martllm"
    assert api_key == "martllm-env-key"
    assert api_base == MARTLLM_API_BASE


def test_martllm_provider_resolves_from_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "martllm-env-key")
    non_provider_prefixed_model: Final = "abliteration-ai/abliteration-abliterated-model-large-flash"

    model, provider, api_key, api_base = get_llm_provider(
        model=non_provider_prefixed_model,
        custom_llm_provider=None,
        api_base=MARTLLM_API_BASE,
        api_key=None,
    )

    assert model == non_provider_prefixed_model
    assert provider == "martllm"
    assert api_key == "martllm-env-key"
    assert api_base == MARTLLM_API_BASE


def test_martllm_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "martllm-env-key")
    monkeypatch.setenv("MARTLLM_API_BASE", "https://martllm-env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=MARTLLM_CHAT_MODEL,
        custom_llm_provider=None,
        api_base="https://proxy.example.com/martllm/v1",
        api_key="martllm-explicit-key",
    )

    assert provider == "martllm"
    assert api_key == "martllm-explicit-key"
    assert api_base == "https://proxy.example.com/martllm/v1"


def test_martllm_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "martllm-env-key")
    monkeypatch.setenv("MARTLLM_API_BASE", "https://martllm-env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model=MARTLLM_CHAT_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "martllm"
    assert api_base == "https://martllm-env.example/v1"


def test_martllm_chat_completion_request() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{MARTLLM_API_BASE}/chat/completions").respond(200, json=_chat_completion_body())
        response: Final = litellm.completion(
            model=MARTLLM_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="martllm-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer martllm-test-key"
    assert body["model"] == MARTLLM_CHAT_MODEL_ID
    assert response.choices[0].message.content == "Hello from MartLLM"


def test_martllm_responses_request() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{MARTLLM_API_BASE}/responses").respond(200, json=_responses_body())
        response: Final = litellm.responses(
            model=MARTLLM_CHAT_MODEL,
            input="Say hello",
            api_key="martllm-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer martllm-test-key"
    assert body["model"] == MARTLLM_CHAT_MODEL_ID
    assert response.output[0].content[0].text == "Hello from MartLLM"


@pytest.mark.asyncio
async def test_martllm_anthropic_messages_request_is_sent_natively() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{MARTLLM_API_BASE}/messages").respond(200, json=_messages_body())
        response: Final = await litellm.anthropic.messages.acreate(
            model=MARTLLM_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="martllm-test-key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer martllm-test-key"
    assert body["model"] == MARTLLM_CHAT_MODEL_ID
    assert response["content"][0]["text"] == "Hello from MartLLM"


@pytest.mark.usefixtures("local_model_cost_map")
def test_martllm_completion_cost_for_gpt_6_3_astra_with_cache_tokens() -> None:
    row: Final = litellm.model_cost[MARTLLM_CHAT_MODEL]
    input_rate: Final = float(row["input_cost_per_token"])
    output_rate: Final = float(row["output_cost_per_token"])
    cache_read_rate: Final = float(row["cache_read_input_token_cost"])
    cache_write_rate: Final = float(row["cache_creation_input_token_cost"])

    cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(
            model=MARTLLM_CHAT_MODEL,
            usage=Usage(
                prompt_tokens=1_000_000,
                completion_tokens=500_000,
                total_tokens=1_500_000,
                prompt_tokens_details=PromptTokensDetailsWrapper(
                    cached_tokens=200_000,
                    cache_creation_tokens=100_000,
                ),
            ),
        ),
        model=MARTLLM_CHAT_MODEL,
        custom_llm_provider="martllm",
    )

    expected: Final = (
        700_000 * input_rate
        + 200_000 * cache_read_rate
        + 100_000 * cache_write_rate
        + 500_000 * output_rate
    )
    assert cost == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_martllm_end_to_end_completion_cost_matches_catalog() -> None:
    row: Final = litellm.model_cost[MARTLLM_CHAT_MODEL]
    input_rate: Final = float(row["input_cost_per_token"])
    output_rate: Final = float(row["output_cost_per_token"])
    cache_read_rate: Final = float(row["cache_read_input_token_cost"])

    with respx.mock() as upstream:
        upstream.post(f"{MARTLLM_API_BASE}/chat/completions").respond(200, json=_chat_completion_body())
        response: Final = litellm.completion(
            model=MARTLLM_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="martllm-test-key",
        )

    assert response.model == MARTLLM_CHAT_MODEL
    expected: Final = 6 * input_rate + 4 * cache_read_rate + 4 * output_rate
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_martllm_also_callable_as_alias_matches_canonical_pricing() -> None:
    alias_info: Final = litellm.get_model_info(MARTLLM_ALIAS_MODEL)
    canonical_info: Final = litellm.get_model_info(MARTLLM_CANONICAL_ALIAS_SOURCE)

    assert alias_info["litellm_provider"] == "martllm"
    assert alias_info["input_cost_per_token"] == pytest.approx(canonical_info["input_cost_per_token"])
    assert alias_info["output_cost_per_token"] == pytest.approx(canonical_info["output_cost_per_token"])


def test_martllm_provider_endpoints_support_and_create_fields() -> None:
    package_root: Final = Path(litellm.__file__).parent
    root_endpoints: Final = json.loads((package_root.parent / "provider_endpoints_support.json").read_text())
    backup_endpoints: Final = json.loads((package_root / "provider_endpoints_support_backup.json").read_text())

    assert root_endpoints["providers"]["martllm"] == backup_endpoints["providers"]["martllm"]
    flags: Final = root_endpoints["providers"]["martllm"]["endpoints"]
    for endpoint_name, expected in _EXPECTED_ENDPOINTS.items():
        assert flags[endpoint_name] is expected, endpoint_name

    create_fields: Final = json.loads(
        (package_root / "proxy" / "public_endpoints" / "provider_create_fields.json").read_text()
    )
    martllm_field: Final = next(item for item in create_fields if item["litellm_provider"] == "martllm")
    assert martllm_field["provider"] == "MARTLLM"
    assert martllm_field["provider_display_name"] == "MartLLM"
    assert martllm_field["default_model_placeholder"] == MARTLLM_CHAT_MODEL
