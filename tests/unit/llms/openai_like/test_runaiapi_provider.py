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
    CacheCreationTokenDetails,
    ModelResponse,
    PromptTokensDetailsWrapper,
    Usage,
)

RUNAIAPI_API_BASE: Final = "https://runaiapi.com/api/v1"
RUNAIAPI_CHAT_MODEL_ID: Final = "claude-sonnet-5-6"
RUNAIAPI_CHAT_MODEL: Final = f"runaiapi/{RUNAIAPI_CHAT_MODEL_ID}"
RUNAIAPI_HAIKU_MODEL: Final = "runaiapi/claude-haiku-5-5"
RUNAIAPI_RESPONSES_MODEL_ID: Final = "codex-gpt-6.3-astra"
RUNAIAPI_RESPONSES_MODEL: Final = f"runaiapi/{RUNAIAPI_RESPONSES_MODEL_ID}"

_EXPECTED_ENDPOINTS: Final = {
    "chat_completions": True,
    "messages": True,
    "responses": True,
    "image_generations": True,
    "video_generations": True,
    "audio_speech": True,
    "embeddings": False,
    "audio_transcriptions": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}


def _chat_completion_body() -> dict[str, object]:
    return {
        "id": "chatcmpl_runaiapi",
        "object": "chat.completion",
        "created": 1_790_000_000,
        "model": RUNAIAPI_CHAT_MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from RunAIAPI"},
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
        "id": "resp_runaiapi",
        "object": "response",
        "created_at": 1_790_000_000,
        "model": RUNAIAPI_RESPONSES_MODEL_ID,
        "status": "completed",
        "output": [
            {
                "id": "msg_runaiapi",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello from RunAIAPI", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
    }


def _messages_body() -> dict[str, object]:
    return {
        "id": "msg_runaiapi",
        "type": "message",
        "role": "assistant",
        "model": RUNAIAPI_CHAT_MODEL_ID,
        "content": [{"type": "text", "text": "Hello from RunAIAPI"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 4, "output_tokens": 3},
    }


@pytest.mark.usefixtures("local_model_cost_map")
def test_runaiapi_is_a_registered_provider() -> None:
    runaiapi_models: Final = sorted(
        model for model, info in litellm.model_cost.items() if info.get("litellm_provider") == "runaiapi"
    )
    assert litellm.LlmProviders.RUNAIAPI.value == "runaiapi"
    assert "runaiapi" in litellm.provider_list
    assert "runaiapi" in litellm.constants.openai_compatible_providers
    assert RUNAIAPI_API_BASE in litellm.constants.openai_compatible_endpoints
    assert runaiapi_models
    assert set(litellm.models_by_provider["runaiapi"]) == set(runaiapi_models)
    assert sorted(get_known_models_from_wildcard("runaiapi/*")) == runaiapi_models


def test_runaiapi_provider_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNAIAPI_API_KEY", "runaiapi-test-key")
    monkeypatch.delenv("RUNAIAPI_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=RUNAIAPI_CHAT_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == RUNAIAPI_CHAT_MODEL_ID
    assert provider == "runaiapi"
    assert api_key == "runaiapi-test-key"
    assert api_base == RUNAIAPI_API_BASE


def test_runaiapi_provider_resolves_from_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNAIAPI_API_KEY", "runaiapi-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model=RUNAIAPI_CHAT_MODEL_ID,
        custom_llm_provider=None,
        api_base=RUNAIAPI_API_BASE,
        api_key=None,
    )

    assert model == RUNAIAPI_CHAT_MODEL_ID
    assert provider == "runaiapi"
    assert api_key == "runaiapi-env-key"
    assert api_base == RUNAIAPI_API_BASE


def test_runaiapi_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNAIAPI_API_KEY", "runaiapi-env-key")
    monkeypatch.setenv("RUNAIAPI_API_BASE", "https://runaiapi-env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=RUNAIAPI_CHAT_MODEL,
        custom_llm_provider=None,
        api_base="https://proxy.example.com/runaiapi/v1",
        api_key="runaiapi-explicit-key",
    )

    assert provider == "runaiapi"
    assert api_key == "runaiapi-explicit-key"
    assert api_base == "https://proxy.example.com/runaiapi/v1"


def test_runaiapi_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNAIAPI_API_KEY", "runaiapi-env-key")
    monkeypatch.setenv("RUNAIAPI_API_BASE", "https://runaiapi-env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model=RUNAIAPI_CHAT_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "runaiapi"
    assert api_base == "https://runaiapi-env.example/v1"


def test_runaiapi_chat_completion_request() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{RUNAIAPI_API_BASE}/chat/completions").respond(200, json=_chat_completion_body())
        response: Final = litellm.completion(
            model=RUNAIAPI_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="runaiapi-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer runaiapi-test-key"
    assert body["model"] == RUNAIAPI_CHAT_MODEL_ID
    assert response.choices[0].message.content == "Hello from RunAIAPI"


def test_runaiapi_responses_request() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{RUNAIAPI_API_BASE}/responses").respond(200, json=_responses_body())
        response: Final = litellm.responses(
            model=RUNAIAPI_RESPONSES_MODEL,
            input="Say hello",
            api_key="runaiapi-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer runaiapi-test-key"
    assert body["model"] == RUNAIAPI_RESPONSES_MODEL_ID
    assert response.output[0].content[0].text == "Hello from RunAIAPI"


@pytest.mark.asyncio
async def test_runaiapi_anthropic_messages_request_is_sent_natively() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{RUNAIAPI_API_BASE}/messages").respond(200, json=_messages_body())
        response: Final = await litellm.anthropic.messages.acreate(
            model=RUNAIAPI_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="runaiapi-test-key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer runaiapi-test-key"
    assert body["model"] == RUNAIAPI_CHAT_MODEL_ID
    assert response["content"][0]["text"] == "Hello from RunAIAPI"


@pytest.mark.usefixtures("local_model_cost_map")
def test_runaiapi_claude_cache_read_and_5m_1h_write_costs() -> None:
    cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(
            model=RUNAIAPI_CHAT_MODEL_ID,
            usage=Usage(
                prompt_tokens=1_000_000,
                completion_tokens=1_000_000,
                total_tokens=2_000_000,
                prompt_tokens_details=PromptTokensDetailsWrapper(
                    cached_tokens=200_000,
                    cache_creation_tokens=300_000,
                    cache_creation_token_details=CacheCreationTokenDetails(
                        ephemeral_5m_input_tokens=100_000,
                        ephemeral_1h_input_tokens=200_000,
                    ),
                ),
            ),
        ),
        model=RUNAIAPI_CHAT_MODEL,
    )
    # 500k uncached input ($1.80/1M) + 200k cache read ($0.09/1M)
    # + 100k 5m cache write ($2.25/1M) + 200k 1h cache write ($3.60/1M)
    # + 1M output ($9.00/1M)
    expected: Final = 0.5 * 1.8 + 0.2 * 0.09 + 0.1 * 2.25 + 0.2 * 3.6 + 1.0 * 9.0
    assert cost == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_runaiapi_claude_haiku_5_5_long_context_tier_above_100k() -> None:
    standard_cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(
            model="claude-haiku-5-5",
            usage=Usage(prompt_tokens=100_000, completion_tokens=10_000, total_tokens=110_000),
        ),
        model=RUNAIAPI_HAIKU_MODEL,
    )
    assert standard_cost == pytest.approx(0.1 * 0.09 + 0.01 * 0.45)

    long_context_cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(
            model="claude-haiku-5-5",
            usage=Usage(prompt_tokens=120_000, completion_tokens=10_000, total_tokens=130_000),
        ),
        model=RUNAIAPI_HAIKU_MODEL,
    )
    assert long_context_cost == pytest.approx(0.12 * 0.45 + 0.01 * 2.25)


@pytest.mark.usefixtures("local_model_cost_map")
def test_runaiapi_multimodal_catalog_entries_resolve() -> None:
    responses_info: Final = litellm.get_model_info(RUNAIAPI_RESPONSES_MODEL)
    assert responses_info["litellm_provider"] == "runaiapi"
    assert responses_info["mode"] == "responses"
    assert responses_info["input_cost_per_token"] == pytest.approx(6e-06)
    assert responses_info["output_cost_per_token"] == pytest.approx(3e-05)

    image_info: Final = litellm.get_model_info("runaiapi/image-pro")
    assert image_info["litellm_provider"] == "runaiapi"
    assert image_info["mode"] == "image_generation"
    assert image_info["output_cost_per_image"] == pytest.approx(0.02)

    video_info: Final = litellm.get_model_info("runaiapi/seedance-2-0")
    assert video_info["litellm_provider"] == "runaiapi"
    assert video_info["mode"] == "video_generation"
    assert video_info["output_cost_per_second"] == pytest.approx(0.144)
    assert video_info["output_cost_per_second_480p"] == pytest.approx(0.066)
    assert video_info["output_cost_per_second_1080p"] == pytest.approx(0.356)
    assert video_info["output_cost_per_second_4k"] == pytest.approx(0.74)

    tts_info: Final = litellm.get_model_info("runaiapi/speech-2.6-turbo")
    assert tts_info["litellm_provider"] == "runaiapi"
    assert tts_info["mode"] == "audio_speech"
    assert tts_info["input_cost_per_character"] == pytest.approx(4.8e-05)


def test_runaiapi_provider_endpoints_support_and_create_fields() -> None:
    package_root: Final = Path(litellm.__file__).parent
    root_endpoints: Final = json.loads((package_root.parent / "provider_endpoints_support.json").read_text())
    backup_endpoints: Final = json.loads((package_root / "provider_endpoints_support_backup.json").read_text())

    assert root_endpoints["providers"]["runaiapi"] == backup_endpoints["providers"]["runaiapi"]
    flags: Final = root_endpoints["providers"]["runaiapi"]["endpoints"]
    for endpoint_name, expected in _EXPECTED_ENDPOINTS.items():
        assert flags[endpoint_name] is expected, endpoint_name

    create_fields: Final = json.loads(
        (package_root / "proxy" / "public_endpoints" / "provider_create_fields.json").read_text()
    )
    runaiapi_field: Final = next(item for item in create_fields if item["litellm_provider"] == "runaiapi")
    assert runaiapi_field["provider"] == "RUNAIAPI"
    assert runaiapi_field["provider_display_name"] == "RunAIAPI"
    assert runaiapi_field["default_model_placeholder"].startswith("runaiapi/")
