import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from typing import Final, TypeAlias

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.types.llms.openai import AllMessageValues
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.utils import StandardCallbackDynamicParams

GEMINI_API: Final = "https://generativelanguage.googleapis.com/"
VOICE_API: Final = "https://voice.test/v1"
TTS_MODEL: Final = "gemini/gemini-3.8-flash-tts"
TTS_MODELS: Final = (TTS_MODEL, "vertex_ai/gemini-3.8-flash-tts", "vertex_ai_beta/gemini-3.8-flash-tts")
TTS_NAMED_GATEWAY_MODEL: Final = "custom_openai/gemini-3.8-flash-tts"
SINGER_MODEL: Final = "gemini/litellm-test-singer"
SONGWRITER_MODEL: Final = "gemini/litellm-test-songwriter"
TEXT_CAPABLE_TTS_MODEL: Final = "gemini/gemini-litellm-test-tts-chat"
LYRIA_MODEL: Final = "gemini/lyria-3.5"
GEMINI_TWIN_OF_A_VERTEX_AI_LYRIA_MODEL: Final = "gemini/lyria-3-clip-preview"
VERTEX_AI_LYRIA_MODELS: Final = (
    "vertex_ai/lyria-002",
    "vertex_ai/lyria-3-clip-preview",
    "vertex_ai_beta/lyria-3-clip-preview",
)
UNLISTED_GEMINI_MODEL: Final = "gemini/litellm-test-composer"
HOUSE_JINGLE: Final = "house-jingle"
HOUSE_JINGLE_MODEL: Final = "gemini/litellm-test-house-jingle"
VERTEX_AI_HOUSE_JINGLE_MODEL: Final = "vertex_ai/gemini-litellm-test-house-jingle"
TEXT_GEMINI_MODEL: Final = "gemini/gemini-3.8-flash"
VOICE_MODEL: Final = "custom_openai/litellm-test-voice"
UNLISTED_MODEL: Final = "custom_openai/litellm-test-unlisted"
SPOKEN_REPLY: Final = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [{"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": "AAAAAA=="}}],
            },
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3, "totalTokenCount": 5},
}
SUNG_REPLY: Final = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [
                    {"text": "La la la"},
                    {"inlineData": {"mimeType": "audio/mpeg", "data": "AAAAAA=="}},
                ],
            },
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3, "totalTokenCount": 5},
}
TEXT_REPLY: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "litellm-test-voice",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
}
AUDIO: Final = {"voice": "alloy", "format": "wav"}

Bridge: TypeAlias = Callable[..., Awaitable[object]]
RouterBridge: TypeAlias = Callable[[Router, str], Awaitable[object]]


async def _responses(model: str, **params: object) -> object:
    return await litellm.aresponses(model=model, input="Say hello", api_key="test-key", **params)


async def _messages(model: str, **params: object) -> object:
    return await litellm.anthropic_messages(
        model=model,
        messages=[{"role": "user", "content": "Say hello"}],
        max_tokens=16,
        api_key="test-key",
        **params,
    )


async def _text_completion(model: str, **params: object) -> object:
    return await litellm.atext_completion(model=model, prompt="Say hello", api_key="test-key", **params)


BRIDGES: Final = (
    pytest.param(_responses, "/v1/responses", id="responses"),
    pytest.param(_messages, "/v1/messages", id="messages"),
    pytest.param(_text_completion, "/v1/completions", id="completions"),
)
SURFACES: Final = (
    pytest.param(_responses, id="responses"),
    pytest.param(_messages, id="messages"),
    pytest.param(_text_completion, id="completions"),
)


async def _router_responses(router: Router, model: str) -> object:
    return await router.aresponses(model=model, input="Say hello")


async def _router_messages(router: Router, model: str) -> object:
    return await router.aanthropic_messages(
        model=model, messages=[{"role": "user", "content": "Say hello"}], max_tokens=16
    )


async def _router_text_completion(router: Router, model: str) -> object:
    return await router.atext_completion(model=model, prompt="Say hello")


ROUTER_BRIDGES: Final = (
    pytest.param(_router_responses, "/v1/responses", id="responses"),
    pytest.param(_router_messages, "/v1/messages", id="messages"),
    pytest.param(_router_text_completion, "/v1/completions", id="completions"),
)
ROUTER_SURFACES: Final = (
    pytest.param(_router_responses, id="responses"),
    pytest.param(_router_messages, id="messages"),
    pytest.param(_router_text_completion, id="completions"),
)


def _router_serving(model: str) -> Router:
    return Router(model_list=[{"model_name": model, "litellm_params": {"model": model, "api_key": "test-key"}}])


def _house_jingle_priced_through_model_info(model: str, base_model: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": HOUSE_JINGLE,
                "litellm_params": {"model": model, "api_key": "test-key"},
                "model_info": {"base_model": base_model},
            }
        ]
    )


def _house_jingle_priced_through_litellm_params(model: str, base_model: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": HOUSE_JINGLE,
                "litellm_params": {"model": model, "api_key": "test-key", "base_model": base_model},
            }
        ]
    )


PricedRouter: TypeAlias = Callable[[str, str], Router]
BASE_MODEL_SOURCES: Final = (
    pytest.param(_house_jingle_priced_through_model_info, id="model_info-base_model"),
    pytest.param(_house_jingle_priced_through_litellm_params, id="litellm_params-base_model"),
)


@pytest.fixture(autouse=True)
def _providers_over_httpx(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)
    litellm.register_model(
        {
            SINGER_MODEL: {"litellm_provider": "gemini", "mode": "chat", "supported_output_modalities": ["audio"]},
            SONGWRITER_MODEL: {
                "litellm_provider": "gemini",
                "mode": "chat",
                "supported_output_modalities": ["audio", "text"],
                "gemini_supports_text_only_output": False,
            },
            TEXT_CAPABLE_TTS_MODEL: {
                "litellm_provider": "gemini",
                "mode": "chat",
                "supported_output_modalities": ["text", "audio"],
                "gemini_supports_text_only_output": True,
            },
            VOICE_MODEL: {
                "litellm_provider": "custom_openai",
                "mode": "chat",
                "supported_output_modalities": ["text", "audio"],
            },
        },
        persist_across_reloads=False,
        add_to_provider_model_sets=False,
    )
    yield
    client_cache.flush_cache()


def _upstream(respx_mock: respx.MockRouter, api: str, reply: dict[str, object]) -> respx.Route:
    return respx_mock.post(url__startswith=api).mock(return_value=httpx.Response(200, json=reply))


def _sent_body(route: respx.Route) -> dict[str, object]:
    return json.loads(route.calls.last.request.content)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(("bridge", "endpoint"), BRIDGES)
@pytest.mark.parametrize(
    "audio_model", (*TTS_MODELS, SONGWRITER_MODEL, LYRIA_MODEL, GEMINI_TWIN_OF_A_VERTEX_AI_LYRIA_MODEL)
)
@pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
async def test_model_that_always_returns_audio_is_refused_before_any_upstream_call(
    respx_mock: respx.MockRouter, bridge: Bridge, endpoint: str, audio_model: str, drop_params: bool
) -> None:
    upstream: Final = respx_mock.post().mock(return_value=httpx.Response(200, json=SPOKEN_REPLY))

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        await bridge(audio_model, drop_params=drop_params)

    assert refusal.value.status_code == 400
    assert f"{audio_model} returns audio, which {endpoint} cannot carry. Call /v1/chat/completions" in str(
        refusal.value
    )
    assert upstream.call_count == 0


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(("bridge", "endpoint"), BRIDGES)
@pytest.mark.parametrize("lyria_model", VERTEX_AI_LYRIA_MODELS)
async def test_vertex_ai_lyria_refusal_points_at_the_speech_endpoint_that_returns_the_song(
    respx_mock: respx.MockRouter, bridge: Bridge, endpoint: str, lyria_model: str
) -> None:
    upstream: Final = respx_mock.post().mock(return_value=httpx.Response(200, json=SUNG_REPLY))

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        await bridge(lyria_model)

    assert refusal.value.status_code == 400
    assert (
        f"{lyria_model} returns audio, which {endpoint} cannot carry. Call /v1/audio/speech to get the audio."
    ) in str(refusal.value)
    assert upstream.call_count == 0


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", SURFACES)
async def test_tts_named_model_on_another_provider_still_reaches_upstream(
    respx_mock: respx.MockRouter, bridge: Bridge
) -> None:
    upstream: Final = _upstream(respx_mock, VOICE_API, TEXT_REPLY)

    reply: Final = await bridge(TTS_NAMED_GATEWAY_MODEL, api_base=VOICE_API)

    assert upstream.call_count == 1
    assert "Hello" in str(reply)


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", SURFACES)
async def test_model_listed_with_only_audio_output_still_reaches_upstream(
    respx_mock: respx.MockRouter, bridge: Bridge
) -> None:
    upstream: Final = _upstream(respx_mock, GEMINI_API, SUNG_REPLY)

    reply: Final = await bridge(SINGER_MODEL)

    assert upstream.call_count == 1
    assert "La la la" in str(reply)


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", SURFACES)
async def test_tts_named_model_whose_row_allows_text_only_answers_reaches_upstream(
    respx_mock: respx.MockRouter, bridge: Bridge
) -> None:
    upstream: Final = _upstream(respx_mock, GEMINI_API, SUNG_REPLY)

    reply: Final = await bridge(TEXT_CAPABLE_TTS_MODEL)

    assert upstream.call_count == 1
    assert "La la la" in str(reply)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(("bridge", "endpoint"), ROUTER_BRIDGES)
@pytest.mark.parametrize("deployment", ("lyria-with-model-info", "lyria-without-model-info"))
async def test_lyria_deployment_model_info_cannot_let_any_lyria_deployment_through(
    respx_mock: respx.MockRouter, bridge: RouterBridge, endpoint: str, deployment: str
) -> None:
    upstream: Final = respx_mock.post().mock(return_value=httpx.Response(200, json=SUNG_REPLY))
    router: Final = Router(
        model_list=[
            {
                "model_name": "lyria-with-model-info",
                "litellm_params": {"model": LYRIA_MODEL, "api_key": "test-key"},
                "model_info": {"gemini_supports_text_only_output": True},
            },
            {"model_name": "lyria-without-model-info", "litellm_params": {"model": LYRIA_MODEL, "api_key": "test-key"}},
        ]
    )

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        await bridge(router, deployment)

    assert refusal.value.status_code == 400
    assert f"{LYRIA_MODEL} returns audio, which {endpoint} cannot carry" in str(refusal.value)
    assert upstream.call_count == 0


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(("bridge", "endpoint"), ROUTER_BRIDGES)
@pytest.mark.parametrize("lyria_model", ("gemini/lyria-5", "gemini/Lyria-5-pro-preview"))
async def test_lyria_model_missing_from_the_cost_map_is_refused_behind_a_wildcard(
    respx_mock: respx.MockRouter, bridge: RouterBridge, endpoint: str, lyria_model: str
) -> None:
    upstream: Final = respx_mock.post().mock(return_value=httpx.Response(200, json=SUNG_REPLY))
    router: Final = _router_serving("gemini/*")

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        await bridge(router, lyria_model)

    assert refusal.value.status_code == 400
    assert f"{lyria_model} returns audio, which {endpoint} cannot carry" in str(refusal.value)
    assert upstream.call_count == 0


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", ROUTER_SURFACES)
@pytest.mark.parametrize("model", (UNLISTED_GEMINI_MODEL, "gemini/litellm-test-lyria-cover"))
async def test_gemini_model_missing_from_the_cost_map_reaches_upstream_behind_a_wildcard(
    respx_mock: respx.MockRouter, bridge: RouterBridge, model: str
) -> None:
    upstream: Final = _upstream(respx_mock, GEMINI_API, SUNG_REPLY)
    router: Final = _router_serving("gemini/*")

    reply: Final = await bridge(router, model)

    assert upstream.call_count == 1
    assert "La la la" in str(reply)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(("bridge", "endpoint"), ROUTER_BRIDGES)
@pytest.mark.parametrize("priced_router", BASE_MODEL_SOURCES)
@pytest.mark.parametrize(
    ("deployment_model", "base_model", "audio_endpoint"),
    [
        pytest.param(HOUSE_JINGLE_MODEL, LYRIA_MODEL, "/v1/chat/completions", id="gemini-lyria"),
        pytest.param(HOUSE_JINGLE_MODEL, "lyria-3.5", "/v1/chat/completions", id="unprefixed-gemini-lyria"),
        pytest.param(HOUSE_JINGLE_MODEL, TTS_MODEL, "/v1/chat/completions", id="gemini-tts"),
        pytest.param(VERTEX_AI_HOUSE_JINGLE_MODEL, "vertex_ai/lyria-002", "/v1/audio/speech", id="vertex_ai-lyria"),
        pytest.param(
            "custom_openai/litellm-test-house-jingle",
            LYRIA_MODEL,
            "/v1/chat/completions",
            id="openai-compatible-deployment-gemini-lyria",
        ),
    ],
)
async def test_deployment_billed_as_a_model_that_always_returns_audio_is_refused_before_any_upstream_call(
    respx_mock: respx.MockRouter,
    bridge: RouterBridge,
    endpoint: str,
    priced_router: PricedRouter,
    deployment_model: str,
    base_model: str,
    audio_endpoint: str,
) -> None:
    upstream: Final = respx_mock.post().mock(return_value=httpx.Response(200, json=SUNG_REPLY))
    router: Final = priced_router(deployment_model, base_model)

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        await bridge(router, HOUSE_JINGLE)

    assert refusal.value.status_code == 400
    assert (
        f"{deployment_model} returns audio, which {endpoint} cannot carry. Call {audio_endpoint} to get the audio."
    ) in str(refusal.value)
    assert upstream.call_count == 0


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("priced_router", BASE_MODEL_SOURCES)
async def test_chat_completions_still_returns_the_song_from_a_deployment_billed_as_lyria(
    respx_mock: respx.MockRouter, priced_router: PricedRouter
) -> None:
    upstream: Final = _upstream(respx_mock, GEMINI_API, SUNG_REPLY)
    router: Final = priced_router(HOUSE_JINGLE_MODEL, LYRIA_MODEL)

    response: Final = await router.acompletion(model=HOUSE_JINGLE, messages=[{"role": "user", "content": "Sing"}])

    assert upstream.call_count == 1
    assert response.choices[0].message.audio is not None


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", ROUTER_SURFACES)
@pytest.mark.parametrize("priced_router", BASE_MODEL_SOURCES)
async def test_deployment_billed_as_a_text_gemini_model_reaches_upstream(
    respx_mock: respx.MockRouter, bridge: RouterBridge, priced_router: PricedRouter
) -> None:
    upstream: Final = _upstream(respx_mock, GEMINI_API, SUNG_REPLY)
    router: Final = priced_router(HOUSE_JINGLE_MODEL, TEXT_GEMINI_MODEL)

    reply: Final = await bridge(router, HOUSE_JINGLE)

    assert upstream.call_count == 1
    assert "La la la" in str(reply)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(("bridge", "endpoint"), BRIDGES)
@pytest.mark.parametrize(
    ("audio_request", "named"),
    [
        pytest.param({"audio": AUDIO}, "audio", id="audio"),
        pytest.param({"modalities": ["text", "audio"]}, "modalities", id="modalities"),
        pytest.param({"audio": AUDIO, "modalities": ["audio"]}, "audio and modalities", id="audio-and-modalities"),
        pytest.param(
            {"audio": AUDIO, "modalities": ["audio"], "additional_drop_params": ["audio"]},
            "modalities",
            id="only-modalities-left-after-additional-drop",
        ),
    ],
)
async def test_audio_request_is_refused_without_drop_params(
    respx_mock: respx.MockRouter, bridge: Bridge, endpoint: str, audio_request: dict[str, object], named: str
) -> None:
    upstream: Final = _upstream(respx_mock, VOICE_API, TEXT_REPLY)

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        await bridge(VOICE_MODEL, api_base=VOICE_API, **audio_request)

    assert refusal.value.status_code == 400
    assert (
        f"asks {VOICE_MODEL} for audio through {named}, which {endpoint} cannot carry. "
        f"Leave out {named}, or set drop_params: true to send the request without it. "
        f"If {VOICE_MODEL} can return audio, call /v1/chat/completions to get it."
    ) in str(refusal.value)
    assert upstream.call_count == 0


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", SURFACES)
@pytest.mark.parametrize(
    "drop",
    [
        pytest.param({"drop_params": True}, id="drop_params"),
        pytest.param({"additional_drop_params": ["audio", "modalities"]}, id="additional_drop_params"),
    ],
)
async def test_dropped_audio_request_reaches_upstream_without_audio(
    respx_mock: respx.MockRouter, bridge: Bridge, drop: dict[str, object]
) -> None:
    upstream: Final = _upstream(respx_mock, VOICE_API, TEXT_REPLY)

    await bridge(VOICE_MODEL, api_base=VOICE_API, audio=AUDIO, modalities=["audio"], **drop)

    sent: Final = _sent_body(upstream)
    assert "audio" not in sent
    assert "modalities" not in sent


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", SURFACES)
async def test_global_drop_params_drops_audio_before_upstream(
    respx_mock: respx.MockRouter, bridge: Bridge, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    upstream: Final = _upstream(respx_mock, VOICE_API, TEXT_REPLY)

    await bridge(VOICE_MODEL, api_base=VOICE_API, audio=AUDIO, modalities=["audio"])

    sent: Final = _sent_body(upstream)
    assert "audio" not in sent
    assert "modalities" not in sent


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", SURFACES)
@pytest.mark.parametrize(
    "audio_request",
    [
        pytest.param({"modalities": ["text", "audio"]}, id="audio-modality"),
        pytest.param({"audio": AUDIO, "modalities": ["text"]}, id="audio-config"),
    ],
)
async def test_dropping_audio_keeps_the_text_modality(
    respx_mock: respx.MockRouter, bridge: Bridge, audio_request: dict[str, object]
) -> None:
    upstream: Final = _upstream(respx_mock, VOICE_API, TEXT_REPLY)

    await bridge(VOICE_MODEL, api_base=VOICE_API, drop_params=True, **audio_request)

    sent: Final = _sent_body(upstream)
    assert sent["modalities"] == ["text"]
    assert "audio" not in sent


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("bridge", SURFACES)
@pytest.mark.parametrize("model", [VOICE_MODEL, UNLISTED_MODEL])
async def test_text_request_passes_through(respx_mock: respx.MockRouter, bridge: Bridge, model: str) -> None:
    upstream: Final = _upstream(respx_mock, VOICE_API, TEXT_REPLY)

    await bridge(model, api_base=VOICE_API, modalities=["text"])

    assert _sent_body(upstream)["modalities"] == ["text"]


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("audio_model", "audio_reply"),
    [pytest.param(TTS_MODEL, SPOKEN_REPLY, id="tts"), pytest.param(SONGWRITER_MODEL, SUNG_REPLY, id="song")],
)
async def test_chat_completions_still_returns_audio_from_a_model_that_always_returns_audio(
    respx_mock: respx.MockRouter, audio_model: str, audio_reply: dict[str, object]
) -> None:
    upstream: Final = _upstream(respx_mock, GEMINI_API, audio_reply)

    response: Final = await litellm.acompletion(
        model=audio_model, messages=[{"role": "user", "content": "Say hello"}], api_key="test-key"
    )

    assert upstream.call_count == 1
    assert response.choices[0].message.audio is not None


def _spoken_answer(
    model: str, messages: list[AllMessageValues], non_default_params: Mapping[str, object]
) -> tuple[str, list[AllMessageValues], dict[str, object]]:
    return model, list(messages), {**non_default_params, "audio": AUDIO, "modalities": ["text", "audio"]}


class _SpokenAnswerTemplate(CustomPromptManagement):
    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: Mapping[str, object],
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return _spoken_answer(model, messages, non_default_params)

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: Mapping[str, object],
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: object,
        prompt_spec: PromptSpec | None = None,
        tools: Sequence[Mapping[str, object]] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return _spoken_answer(model, messages, non_default_params)


async def _responses_with_a_spoken_answer_template(asynchronous: bool, **params: object) -> object:
    request: Final[dict[str, object]] = {
        "model": VOICE_MODEL,
        "input": "Say hello",
        "api_key": "test-key",
        "api_base": VOICE_API,
        "prompt_id": "spoken-answer",
        "callbacks": [_SpokenAnswerTemplate()],
        **params,
    }
    return await litellm.aresponses(**request) if asynchronous else litellm.responses(**request)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("asynchronous", [True, False], ids=["aresponses", "responses"])
async def test_audio_a_prompt_template_asks_for_on_a_responses_call_is_refused_without_drop_params(
    respx_mock: respx.MockRouter, asynchronous: bool
) -> None:
    upstream: Final = _upstream(respx_mock, VOICE_API, TEXT_REPLY)

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        await _responses_with_a_spoken_answer_template(asynchronous)

    assert refusal.value.status_code == 400
    assert f"asks {VOICE_MODEL} for audio through audio and modalities, which /v1/responses cannot carry" in str(
        refusal.value
    )
    assert upstream.call_count == 0


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("asynchronous", [True, False], ids=["aresponses", "responses"])
async def test_audio_a_prompt_template_asks_for_on_a_responses_call_is_dropped_under_drop_params(
    respx_mock: respx.MockRouter, asynchronous: bool
) -> None:
    upstream: Final = _upstream(respx_mock, VOICE_API, TEXT_REPLY)

    await _responses_with_a_spoken_answer_template(asynchronous, drop_params=True)

    sent: Final = _sent_body(upstream)
    assert sent["modalities"] == ["text"]
    assert "audio" not in sent
