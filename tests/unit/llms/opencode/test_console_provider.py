import asyncio
import base64
import json
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.google_genai import agenerate_content, agenerate_content_stream, generate_content_stream
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import RESPONSE_COST_HEADER
from litellm.litellm_core_utils.get_provider_specific_headers import ProviderSpecificHeaderUtils
from litellm.llms.opencode.audio_speech.transformation import OpenCodeTextToSpeechConfig
from litellm.llms.opencode.audio_transcription.transformation import OpenCodeAudioTranscriptionConfig
from litellm.llms.opencode.chat.transformation import OpenCodeGoChatConfig
from litellm.llms.opencode.common_utils import opencode_api_base
from litellm.llms.opencode.decisions.transformation import OpenCodeDecisionsConfig, OpenCodeGoDecisionsConfig
from litellm.proxy.litellm_pre_call_utils import add_provider_specific_headers_to_request
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager


def upstream_reply(route: str, model: str, usage_extra: Mapping[str, object] | None = None) -> Mapping[str, object]:
    usage: Final = usage_extra or {}
    if route == "gemini":
        return {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
                **usage,
            },
        }
    if route == "messages":
        return {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5, **usage},
        }
    if route == "responses":
        return {
            "id": "resp_test",
            "object": "response",
            "created_at": 1700000000,
            "model": model,
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_test",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, **usage},
        }
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, **usage},
    }


class CostRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.costs: list[float | None] = []  # mutable-ok: test probe accumulates logged costs

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook
        self.costs.append(kwargs.get("response_cost"))

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.costs.append(TypeAdapter(float | None).validate_python(kwargs.get("response_cost")))


async def logged_cost(recorder: CostRecorder) -> float | None:
    for _ in range(100):
        if recorder.costs:
            return recorder.costs[-1]
        await asyncio.sleep(0.02)
    raise AssertionError("success callback never ran")


@pytest.fixture
def cost_recorder(monkeypatch: pytest.MonkeyPatch) -> CostRecorder:
    recorder: Final = CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    return recorder


@pytest.fixture
def opencode_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    for provider in ("opencode", "opencode_go"):
        for route in ("chat", "responses", "messages", "gemini"):
            endpoint = {
                "chat": "/v1/chat/completions",
                "responses": "/v1/responses",
                "messages": "/v1/messages",
                "gemini": "/v1beta/models",
            }[route]
            monkeypatch.setitem(
                litellm.model_cost,
                f"{provider}/fixture-{route}",
                {
                    "litellm_provider": provider,
                    "mode": "responses" if route == "responses" else "chat",
                    "supported_endpoints": [endpoint],
                    "max_output_tokens": 128000,
                    "max_input_tokens": 1000000,
                    "input_cost_per_token": 0.000002,
                    "output_cost_per_token": 0.000005,
                    "cache_read_input_token_cost": 0.000001,
                    "supports_function_calling": True,
                },
            )
        monkeypatch.setitem(
            litellm.model_cost,
            f"{provider}/fixture-embedding",
            {
                "litellm_provider": provider,
                "mode": "embedding",
                "supported_endpoints": ["/v1/embeddings"],
                "max_input_tokens": 8192,
                "input_cost_per_token": 0.00000002,
                "output_cost_per_token": 0,
            },
        )
        monkeypatch.setitem(
            litellm.model_cost,
            f"{provider}/jev-fixture",
            {
                "litellm_provider": provider,
                "mode": "decisions",
                "supported_endpoints": ["/v1/decisions", "/v1/systemone"],
                "max_input_tokens": 64000,
                "input_cost_per_token": 0.000000042,
                "output_cost_per_token": 0,
            },
        )
    monkeypatch.setitem(
        litellm.model_cost,
        "opencode/fixture-speech",
        {
            "litellm_provider": "opencode",
            "mode": "audio_speech",
            "supported_endpoints": ["/v1/audio/speech"],
            "input_cost_per_character": 0.000015,
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "opencode/fixture-transcription",
        {
            "litellm_provider": "opencode",
            "mode": "audio_transcription",
            "supported_endpoints": ["/v1/audio/transcriptions"],
            "input_cost_per_second": 0.000075,
        },
    )
    for name in (
        "OPENCODE_API_KEY",
        "OPENCODE_GO_API_KEY",
        "OPENCODE_API_BASE",
        "OPENCODE_GO_API_BASE",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_API_BASE",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream", "expected_path"),
    [
        ("chat", "/inference/openai/v1/chat/completions"),
        ("responses", "/inference/openai/v1/responses"),
        ("messages", "/inference/anthropic/v1/messages"),
        ("gemini", "/inference/google/v1beta/models/fixture-gemini:generateContent"),
    ],
)
async def test_console_chat_routes_by_model_protocol(opencode_catalog: None, upstream: str, expected_path: str) -> None:
    model: Final = f"fixture-{upstream}"

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == expected_path
        assert request.headers["authorization"] == "Bearer console-key"
        assert "x-opencode-session" not in request.headers
        body: Final = json.loads(request.content)
        if upstream != "gemini":
            assert body["model"] == model
        return httpx.Response(200, json=upstream_reply(upstream, model))

    with respx.mock(using="httpx") as transport:
        transport.post().mock(side_effect=respond)
        response: Final = await litellm.acompletion(
            model=f"opencode/{model}",
            api_key="console-key",
            messages=[{"role": "user", "content": "hello"}],
        )
    assert response.choices[0].message.content == "hello"


@pytest.mark.asyncio
async def test_console_native_responses_and_messages_routes(opencode_catalog: None) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/responses"):
            return httpx.Response(200, json=upstream_reply("responses", "fixture-responses"))
        assert request.url.path == "/inference/anthropic/v1/messages"
        return httpx.Response(200, json=upstream_reply("messages", "fixture-messages"))

    with respx.mock(using="httpx") as transport:
        transport.post().mock(side_effect=respond)
        response: Final = await litellm.aresponses(
            model="opencode/fixture-responses", api_key="console-key", input="hello"
        )
        message: Final = await litellm.anthropic.messages.acreate(
            model="opencode/fixture-messages",
            api_key="console-key",
            max_tokens=128,
            messages=[{"role": "user", "content": "hello"}],
        )
    assert response.output[0].content[0].text == "hello"
    assert message["content"][0]["text"] == "hello"


def test_console_never_falls_back_to_other_provider_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "go-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    from litellm.llms.opencode.common_utils import opencode_headers

    with pytest.raises(litellm.AuthenticationError, match="OPENCODE_API_KEY"):
        opencode_headers({}, {}, None, "glm-5.3", "opencode")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"cost": 0.0022, "opencode": {"billing_source": "balance", "list_cost": 0.00412}}, 0.0022),
        ({"cost": 0.0022}, 0.0022),
        ({"opencode": {"billing_source": "balance", "list_cost": 0.00412}}, 0.00412),
        ({"cost": 0, "opencode": {"billing_source": "balance", "list_cost": 0.00412}}, 0.0),
        ({"cost": "invalid", "opencode": {"billing_source": "balance", "list_cost": 0.00412}}, 0.00412),
    ],
)
async def test_console_reports_cost_from_cost_or_list_cost(
    opencode_catalog: None, usage: Mapping[str, object], expected: float
) -> None:
    with respx.mock(using="httpx") as transport:
        transport.post().mock(return_value=httpx.Response(200, json=upstream_reply("chat", "fixture-chat", usage)))
        response: Final = await litellm.acompletion(
            model="opencode/fixture-chat",
            api_key="console-key",
            messages=[{"role": "user", "content": "hello"}],
        )
    assert response._hidden_params["additional_headers"][RESPONSE_COST_HEADER] == pytest.approx(expected)
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("opencode", "opencode_go"))
async def test_embeddings_route_auth_and_cost(opencode_catalog: None, provider: str) -> None:
    expected_path: Final = (
        "/inference/go/openai/v1/embeddings" if provider == "opencode_go" else "/inference/openai/v1/embeddings"
    )

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == expected_path
        assert request.headers["authorization"] == "Bearer console-key"
        assert "x-opencode-session" not in request.headers
        body: Final = json.loads(request.content)
        assert body == {"model": "fixture-embedding", "input": ["hello"], "encoding_format": "float"}
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
                "model": "fixture-embedding",
                "usage": {
                    "prompt_tokens": 10,
                    "total_tokens": 10,
                    "cost": 0.0002,
                    "opencode": {"billing_source": "balance", "list_cost": 0.00025},
                },
            },
        )

    with respx.mock(using="httpx") as transport:
        transport.post().mock(side_effect=respond)
        response: Final = await litellm.aembedding(
            model=f"{provider}/fixture-embedding",
            input=["hello"],
            api_key="console-key",
            encoding_format="float",
        )
    expected_cost: Final = 0.00025 if provider == "opencode_go" else 0.0002
    assert response.data[0]["embedding"] == [0.1, 0.2]
    assert response._hidden_params["additional_headers"][RESPONSE_COST_HEADER] == pytest.approx(expected_cost)


def test_transcription_route_and_reported_cost() -> None:
    config: Final = OpenCodeAudioTranscriptionConfig()
    assert (
        config.get_complete_url(None, None, "gpt-transcribe", {}, {})
        == "https://opencode.ai/inference/openai/v1/audio/transcriptions"
    )
    headers: Final = config.validate_environment({}, "gpt-transcribe", [], {}, {}, api_key="console-key")
    assert headers["Authorization"] == "Bearer console-key"
    response: Final = config.transform_audio_transcription_response(
        httpx.Response(
            200,
            json={
                "text": "hello",
                "usage": {
                    "type": "duration",
                    "seconds": 3.2,
                    "cost": 0.0002,
                    "opencode": {"billing_source": "balance", "list_cost": 0.00024},
                },
            },
        )
    )
    assert response.text == "hello"
    assert response._hidden_params["additional_headers"][RESPONSE_COST_HEADER] == pytest.approx(0.0002)


def test_speech_route_and_auth(opencode_catalog: None) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=b"audio-bytes", headers={"content-type": "audio/mpeg"})
        )
        response: Final = litellm.speech(
            model="opencode/fixture-speech",
            input="hello",
            voice="eve",
            api_key="console-key",
            response_format="mp3",
        )
    assert response.content == b"audio-bytes"
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer console-key"
    assert json.loads(request.content) == {
        "model": "fixture-speech",
        "input": "hello",
        "voice": "eve",
        "response_format": "mp3",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("opencode", "opencode_go"))
async def test_decisions_routes_to_provider_specific_endpoint(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "console-key")
    expected_path: Final = (
        "/inference/go/openai/v1/decisions" if provider == "opencode_go" else "/inference/openai/v1/decisions"
    )
    questions: Final = [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}]
    upstream_response: Final = {
        "model": "jev-fixture",
        "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 1,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 11,
        },
    }

    with respx.mock(using="httpx") as transport:
        route: Final = transport.post(f"https://opencode.ai{expected_path}").mock(
            return_value=httpx.Response(200, json=upstream_response)
        )
        response: Final = await litellm.adecisions(
            model=f"{provider}/jev-fixture",
            input="The package arrived broken.",
            questions=list(questions),
        )
    assert route.called
    assert route.calls.last.request.headers["authorization"] == "Bearer console-key"
    assert response.answers[0].probability == 0.9


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("opencode", "opencode_go"))
async def test_client_opencode_session_header_wins_and_no_session_sends_no_header(
    opencode_catalog: None, provider: str
) -> None:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: test probe accumulates requests

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=upstream_reply("chat", "fixture-chat"))

    with respx.mock(using="httpx") as transport:
        transport.post().mock(side_effect=respond)
        await litellm.acompletion(
            model=f"{provider}/fixture-chat",
            api_key="console-key",
            messages=[{"role": "user", "content": "hello"}],
            litellm_session_id="derived-session",
            proxy_server_request={"headers": {"x-opencode-session": "ses_client_own_B"}},
        )
        await litellm.acompletion(
            model=f"{provider}/fixture-chat",
            api_key="console-key",
            messages=[{"role": "user", "content": "hello"}],
        )
    assert sent[0].headers["x-opencode-session"] == "ses_client_own_B"
    assert "x-opencode-session" not in sent[1].headers


def test_proxy_forwards_client_opencode_session_header_only_to_opencode_providers() -> None:
    data: Final[dict[str, object]] = {}  # mutable-ok: pre-call helper writes its scoped headers into data
    add_provider_specific_headers_to_request(
        data=data, headers={"x-opencode-session": "ses_client_own_B", "x-other": "not-forwarded"}
    )
    scoped: Final = data["provider_specific_header"]
    for provider in (LlmProviders.OPENCODE.value, LlmProviders.OPENCODE_GO.value):
        assert ProviderSpecificHeaderUtils.get_provider_specific_headers(scoped, provider) == {
            "x-opencode-session": "ses_client_own_B"
        }
    assert ProviderSpecificHeaderUtils.get_provider_specific_headers(scoped, LlmProviders.OPENAI.value) == {}


def test_transcription_call_routes_and_parses_response(opencode_catalog: None) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/transcriptions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "text": "hello",
                    "usage": {
                        "type": "duration",
                        "seconds": 3.2,
                        "cost": 0.0002,
                        "opencode": {"billing_source": "balance", "list_cost": 0.00024},
                    },
                },
            )
        )
        response: Final = litellm.transcription(
            model="opencode/fixture-transcription",
            file=("audio.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
            api_key="console-key",
        )
    assert route.called
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer console-key"
    assert response.text == "hello"
    assert response._hidden_params["additional_headers"][RESPONSE_COST_HEADER] == pytest.approx(0.0002)


def test_console_model_discovery(opencode_catalog: None) -> None:
    with respx.mock(using="httpx") as transport:
        transport.get("https://opencode.ai/inference/v1/models").respond(
            json={"object": "list", "data": [{"id": "fixture-chat", "object": "model"}]}
        )
        models: Final = litellm.get_valid_models(
            check_provider_endpoint=True,
            custom_llm_provider="opencode",
            api_key="console-key",
        )
    assert models == ["opencode/fixture-chat"]


@pytest.mark.asyncio
async def test_opencode_go_systemone_uses_go_systemone_endpoint(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "console-key")
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/go/systemone/v1/systemone").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "jev-fixture",
                    "answers": {"is_defect": {"type": "noul", "noul": 0.9}},
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            )
        )
        response: Final = await litellm.asystemone(
            model="opencode_go/jev-fixture",
            state="The package arrived broken.",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        )
    assert route.called
    assert response.answers["is_defect"].noul == 0.9


@pytest.mark.asyncio
async def test_systemone_refusal_answer_is_left_out_after_one_billed_call(
    opencode_catalog: None, cost_recorder: CostRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "console-key")
    router: Final = litellm.Router(
        model_list=[{"model_name": "jev", "litellm_params": {"model": "opencode/jev-fixture"}}], num_retries=2
    )
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/systemone/v1/systemone").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "jev-fixture",
                    "answers": {"is_defect": {"type": "noul", "noul": 0.9}, "is_fraud": {"type": "refusal"}},
                    "usage": {
                        "input_tokens": 283,
                        "output_tokens": 21,
                        "cost": 0.00042,
                        "opencode": {"billing_source": "balance", "list_cost": 0.00042},
                    },
                },
            )
        )
        response: Final = await router.asystemone(
            model="jev",
            state="The package arrived broken.",
            questions={
                "is_defect": {"type": "noul", "instructions": "Is this a defect?"},
                "is_fraud": {"type": "noul", "instructions": "Is this claim fraudulent?"},
            },
        )
    assert route.call_count == 1
    assert tuple(response.answers) == ("is_defect",)
    assert await logged_cost(cost_recorder) == pytest.approx(0.00042)


def _sse(event: Mapping[str, object]) -> str:
    return f"data: {json.dumps(event)}\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "expected_cost"),
    [("opencode", 0.0022), ("opencode_go", 0.00412)],
)
async def test_gemini_stream_preserves_reported_cost(
    opencode_catalog: None,
    cost_recorder: CostRecorder,
    provider: str,
    expected_cost: float,
) -> None:
    chunk: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "totalTokenCount": 15,
            "cost": 0.0022,
            "opencode": {"billing_source": "balance", "list_cost": 0.00412},
        },
    }
    prefix: Final = "/inference/go" if provider == "opencode_go" else "/inference"
    expected_url: Final = (
        f"https://opencode.ai{prefix}/google/v1beta/models/fixture-gemini:streamGenerateContent?alt=sse"
    )
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=_sse(chunk),
            )
        )
        stream: Final = await litellm.acompletion(
            model=f"{provider}/fixture-gemini",
            api_key="console-key",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        pieces: Final = [piece async for piece in stream]
    assert route.called
    assert "".join(piece.choices[0].delta.content or "" for piece in pieces if piece.choices) == "hello"
    assert await logged_cost(cost_recorder) == pytest.approx(expected_cost)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
async def test_gemini_stream_bills_the_price_set_on_the_request_over_the_reported_cost(
    opencode_catalog: None, cost_recorder: CostRecorder, provider: str
) -> None:
    chunk: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "totalTokenCount": 15,
            "cost": 0.0022,
            "opencode": {"billing_source": "balance", "list_cost": 0.00412},
        },
    }
    with respx.mock(using="httpx") as transport:
        transport.post(url__regex=r"https://opencode\.ai/inference/.*streamGenerateContent.*").mock(
            return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, text=_sse(chunk))
        )
        stream: Final = await litellm.acompletion(
            model=f"{provider}/fixture-gemini",
            api_key="console-key",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
            stream_options={"include_usage": True},
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        pieces: Final = [piece async for piece in stream]
    assert pieces
    assert await logged_cost(cost_recorder) == pytest.approx(10 * 0.001 + 5 * 0.002)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "deployment_price_wins", "expected_cost"),
    [
        ("opencode", True, 10 * 0.001 + 5 * 0.002),
        ("opencode_go", True, 10 * 0.001 + 5 * 0.002),
        ("opencode", False, 0.0022),
        ("opencode_go", False, 0.00412),
    ],
)
async def test_gemini_stream_bills_the_deployment_price_only_when_the_operator_lets_it_beat_the_reported_cost(
    opencode_catalog: None,
    cost_recorder: CostRecorder,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    deployment_price_wins: bool,
    expected_cost: float,
) -> None:
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", deployment_price_wins)
    chunk: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "totalTokenCount": 15,
            "cost": 0.0022,
            "opencode": {"billing_source": "balance", "list_cost": 0.00412},
        },
    }
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "priced-gemini",
                "litellm_params": {
                    "model": f"{provider}/fixture-gemini",
                    "api_key": "console-key",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
            }
        ]
    )
    with respx.mock(using="httpx") as transport:
        transport.post(url__regex=r"https://opencode\.ai/inference/.*streamGenerateContent.*").mock(
            return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, text=_sse(chunk))
        )
        stream: Final = await router.acompletion(
            model="priced-gemini",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        pieces: Final = [piece async for piece in stream]
    assert pieces
    assert await logged_cost(cost_recorder) == pytest.approx(expected_cost)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "expected_cost"),
    [("opencode", 0.00042), ("opencode_go", 0.00084)],
)
async def test_decisions_reports_provider_cost(
    opencode_catalog: None,
    cost_recorder: CostRecorder,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    expected_cost: float,
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "console-key")
    expected_path: Final = (
        "/inference/go/openai/v1/decisions" if provider == "opencode_go" else "/inference/openai/v1/decisions"
    )
    questions: Final = [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}]
    upstream_response: Final = {
        "model": "jev-fixture",
        "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 1,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 11,
            "cost": 0.00042,
            "opencode": {"billing_source": "balance", "list_cost": 0.00084},
        },
    }
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post(f"https://opencode.ai{expected_path}").mock(
            return_value=httpx.Response(200, json=upstream_response)
        )
        response: Final = await litellm.adecisions(
            model=f"{provider}/jev-fixture",
            input="The package arrived broken.",
            questions=list(questions),
        )
    assert route.called
    assert response._hidden_params["additional_headers"][RESPONSE_COST_HEADER] == pytest.approx(expected_cost)
    assert await logged_cost(cost_recorder) == pytest.approx(expected_cost)


def test_console_decisions_custom_bases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_API_BASE", raising=False)
    config: Final = OpenCodeDecisionsConfig()
    assert config.resolve_api_base(None) == "https://opencode.ai/inference/openai"
    assert config.get_complete_url("https://opencode.ai", "m") == "https://opencode.ai/inference/openai/v1/decisions"
    assert (
        config.get_complete_url("https://opencode.ai/inference/openai/v1/", "m")
        == "https://opencode.ai/inference/openai/v1/decisions"
    )
    assert (
        config.get_complete_url("https://gateway.example", "m")
        == "https://gateway.example/inference/openai/v1/decisions"
    )
    assert (
        config.get_complete_url("https://gateway.example/", "m")
        == "https://gateway.example/inference/openai/v1/decisions"
    )
    assert (
        config.get_complete_url("https://gateway.example/inference/openai/v1", "m")
        == "https://gateway.example/inference/openai/v1/decisions"
    )
    assert (
        config.get_complete_url("https://gateway.example/inference/openai/v1/", "m")
        == "https://gateway.example/inference/openai/v1/decisions"
    )
    assert config.get_complete_url("https://gateway.example/v1", "m") == "https://gateway.example/v1/decisions"


def test_opencode_go_decisions_custom_bases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_GO_API_BASE", raising=False)
    monkeypatch.delenv("OPENCODE_API_BASE", raising=False)
    config: Final = OpenCodeGoDecisionsConfig()
    assert config.resolve_api_base(None) == "https://opencode.ai/inference/go/openai"
    assert config.get_complete_url("https://opencode.ai", "m") == "https://opencode.ai/inference/go/openai/v1/decisions"
    assert (
        config.get_complete_url("https://opencode.ai/inference/go/openai/v1", "m")
        == "https://opencode.ai/inference/go/openai/v1/decisions"
    )
    assert (
        config.get_complete_url("https://gateway.example", "m")
        == "https://gateway.example/inference/go/openai/v1/decisions"
    )
    assert (
        config.get_complete_url("https://gateway.example/inference/go/openai/v1", "m")
        == "https://gateway.example/inference/go/openai/v1/decisions"
    )
    assert (
        config.get_complete_url("https://gateway.example/inference/go/openai/v1/", "m")
        == "https://gateway.example/inference/go/openai/v1/decisions"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_base", "expected_path"),
    [
        ("https://gateway.example", "/inference/go/openai/v1/decisions"),
        ("https://gateway.example/inference/go/openai/v1", "/inference/go/openai/v1/decisions"),
        ("https://gateway.example/inference/go/openai/v1/", "/inference/go/openai/v1/decisions"),
        ("https://gateway.example/v1", "/v1/decisions"),
        ("https://gateway.example/v1/", "/v1/decisions"),
    ],
)
async def test_decisions_custom_base_resolves_family_base_once(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch, api_base: str, expected_path: str
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "console-key")
    questions: Final = [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}]
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post(f"https://gateway.example{expected_path}").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "jev-fixture",
                    "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
                    "usage": {
                        "input_tokens": 10,
                        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                        "output_tokens": 1,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 11,
                    },
                },
            )
        )
        await litellm.adecisions(
            model="opencode_go/jev-fixture",
            input="The package arrived broken.",
            questions=list(questions),
            api_base=api_base,
        )
    assert route.called
    assert route.calls.last.request.url.path == expected_path


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("opencode", "opencode_go"))
@pytest.mark.parametrize(
    ("raw_header", "litellm_session_id", "expected_session"),
    [
        ("   ", "derived-session", "derived-session"),
        ("\t\n", None, None),
        ("ses_from_proxy_header", "derived-session", "ses_from_proxy_header"),
    ],
)
async def test_proxy_session_header_path_to_acompletion(
    opencode_catalog: None,
    provider: str,
    raw_header: str,
    litellm_session_id: str | None,
    expected_session: str | None,
) -> None:
    data: Final[dict[str, object]] = {  # mutable-ok: pre-call helper writes its scoped headers into data
        "model": f"{provider}/fixture-chat",
        "api_key": "console-key",
        "messages": [{"role": "user", "content": "hello"}],
    }
    add_provider_specific_headers_to_request(data=data, headers={"x-opencode-session": raw_header})
    if raw_header.strip():
        assert "provider_specific_header" in data
    else:
        assert "provider_specific_header" not in data
    sent: Final[list[httpx.Request]] = []  # mutable-ok: test probe accumulates requests

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=upstream_reply("chat", "fixture-chat"))

    with respx.mock(using="httpx") as transport:
        transport.post().mock(side_effect=respond)
        kwargs: Final[dict[str, object]] = {
            **data,
            "proxy_server_request": {"headers": {"x-opencode-session": raw_header}},
        }
        if litellm_session_id is not None:
            kwargs["litellm_session_id"] = litellm_session_id
        await litellm.acompletion(**kwargs)
    assert sent[0].headers.get("x-opencode-session") == expected_session


@pytest.mark.asyncio
@pytest.mark.parametrize("api_base", ["https://gateway.example/v1", "https://gateway.example/v1/"])
async def test_gemini_v1_api_base_override(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "console-key")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta/models/fixture-gemini:generateContent"
        assert request.headers["authorization"] == "Bearer console-key"
        return httpx.Response(200, json=upstream_reply("gemini", "fixture-gemini"))

    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(side_effect=respond)
        response: Final = await litellm.acompletion(
            model="opencode/fixture-gemini",
            messages=[{"role": "user", "content": "hello"}],
            api_base=api_base,
        )
    assert route.called
    assert response.choices[0].message.content == "hello"


@pytest.mark.parametrize(
    ("header_source", "expected"),
    [("explicit", "ses_speech_client"), ("litellm_session_id", "speech-litellm-session"), (None, None)],
)
def test_speech_forwards_only_a_session_the_caller_sent(
    opencode_catalog: None, header_source: str | None, expected: str | None
) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=b"audio-bytes", headers={"content-type": "audio/mpeg"})
        )
        kwargs: Final = {
            "model": "opencode/fixture-speech",
            "input": "hello",
            "voice": "eve",
            "api_key": "console-key",
        }
        if header_source == "explicit":
            kwargs["extra_headers"] = {"x-opencode-session": "ses_speech_client"}
        elif header_source == "litellm_session_id":
            kwargs["litellm_session_id"] = "speech-litellm-session"
        litellm.speech(**kwargs)
    request: Final = route.calls.last.request
    assert request.headers.get("x-opencode-session") == expected


@pytest.mark.parametrize(
    ("header_source", "expected"),
    [
        ("explicit", "ses_transcription_client"),
        ("litellm_session_id", "transcription-litellm-session"),
        (None, None),
    ],
)
def test_transcription_forwards_only_a_session_the_caller_sent(
    opencode_catalog: None, header_source: str | None, expected: str | None
) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "hello"})
        )
        kwargs: Final = {
            "model": "opencode/fixture-transcription",
            "file": ("audio.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
            "api_key": "console-key",
        }
        if header_source == "explicit":
            kwargs["extra_headers"] = {"x-opencode-session": "ses_transcription_client"}
        elif header_source == "litellm_session_id":
            kwargs["litellm_session_id"] = "transcription-litellm-session"
        litellm.transcription(**kwargs)
    request: Final = route.calls.last.request
    assert request.headers.get("x-opencode-session") == expected


def test_opencode_go_has_no_audio_provider_configs() -> None:
    assert (
        ProviderConfigManager.get_provider_audio_transcription_config("gpt-transcribe", LlmProviders.OPENCODE_GO)
        is None
    )
    assert ProviderConfigManager.get_provider_text_to_speech_config("kokoro-82m", LlmProviders.OPENCODE_GO) is None
    assert isinstance(
        ProviderConfigManager.get_provider_audio_transcription_config("gpt-transcribe", LlmProviders.OPENCODE),
        OpenCodeAudioTranscriptionConfig,
    )
    assert isinstance(
        ProviderConfigManager.get_provider_text_to_speech_config("kokoro-82m", LlmProviders.OPENCODE),
        OpenCodeTextToSpeechConfig,
    )


def test_opencode_go_audio_calls_are_unsupported(opencode_catalog: None) -> None:
    with pytest.raises(litellm.UnsupportedEndpointError):
        litellm.transcription(
            model="opencode_go/kokoro-82m",
            file=("audio.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
            api_key="console-key",
        )
    with pytest.raises(litellm.UnsupportedEndpointError):
        litellm.speech(model="opencode_go/kokoro-82m", input="hello", voice="eve", api_key="console-key")


def test_audio_error_messages_name_opencode_key(opencode_catalog: None) -> None:
    with pytest.raises(litellm.AuthenticationError, match="OPENCODE_API_KEY"):
        OpenCodeAudioTranscriptionConfig().validate_environment({}, "gpt-transcribe", [], {}, {}, api_key=None)
    with pytest.raises(litellm.AuthenticationError, match="OPENCODE_API_KEY"):
        OpenCodeTextToSpeechConfig().validate_environment({}, "kokoro-82m", api_key=None)


def _unsigned_reasoning_turn(model: str, turn: int, tool: bool) -> Mapping[str, object]:
    answer: Final[Mapping[str, object]] = (
        {"type": "tool_use", "id": f"call_{turn}", "name": "get_weather", "input": {"city": "Paris"}}
        if tool
        else {"type": "text", "text": f"answer {turn}"}
    )
    return {
        "id": f"msg_{turn}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "thinking", "thinking": f"reasoning {turn}"}, answer],
        "stop_reason": "tool_use" if tool else "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "replayed"),
    [
        pytest.param("fixture-messages", True, id="non_claude_model_gets_its_earlier_reasoning_back"),
        pytest.param("claude-fixture", False, id="claude_model_never_gets_unsigned_reasoning"),
    ],
)
async def test_console_chat_replays_earlier_unsigned_reasoning_on_every_later_turn(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch, model: str, replayed: bool
) -> None:
    monkeypatch.setitem(litellm.model_cost, "opencode/claude-fixture", litellm.model_cost["opencode/fixture-messages"])
    sent: Final[list[Mapping[str, object]]] = []  # mutable-ok: test probe accumulates request bodies

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/inference/anthropic/v1/messages"
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=_unsigned_reasoning_turn(model, len(sent), tool=len(sent) == 1))

    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    history: Final[list[object]] = [  # mutable-ok: the conversation grows turn by turn
        {"role": "user", "content": "What is the weather in Paris?"}
    ]
    follow_ups: Final = (
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny, 21C"},
        {"role": "user", "content": "And tomorrow?"},
        None,
    )
    with respx.mock(using="httpx") as transport:
        transport.post().mock(side_effect=respond)
        for follow_up in follow_ups:
            response = await litellm.acompletion(
                model=f"opencode/{model}",
                api_key="console-key",
                messages=history,
                tools=tools,
                max_tokens=1024,
                litellm_session_id="one-conversation",
            )
            assert response.choices[0].message.reasoning_content == f"reasoning {len(sent)}"
            history.extend(filter(None, (response.choices[0].message.model_dump(), follow_up)))

    assistant_turns: Final = [
        [
            (block["type"], block.get("thinking"))
            for message in body["messages"]
            if message["role"] == "assistant"
            for block in message["content"]
            if block["type"] == "thinking"
        ]
        for body in sent
    ]
    assert assistant_turns == (
        [[], [("thinking", "reasoning 1")], [("thinking", "reasoning 1"), ("thinking", "reasoning 2")]]
        if replayed
        else [[], [], []]
    )


@pytest.mark.asyncio
async def test_console_api_base_does_not_move_go_calls(opencode_catalog: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENCODE_API_BASE", "https://console-gateway.example/v1")
    with respx.mock(using="httpx") as transport:
        go_chat: Final = transport.post("https://opencode.ai/inference/go/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=upstream_reply("chat", "fixture-chat"))
        )
        console_chat: Final = transport.post("https://console-gateway.example/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=upstream_reply("chat", "fixture-chat"))
        )
        go_models: Final = transport.get("https://opencode.ai/inference/go/v1/models").respond(
            json={"data": [{"id": "fixture-chat"}]}
        )
        for provider in ("opencode_go", "opencode"):
            await litellm.acompletion(
                model=f"{provider}/fixture-chat",
                api_key="shared-key",
                messages=[{"role": "user", "content": "hello"}],
            )
        assert OpenCodeGoChatConfig().get_models(api_key="shared-key") == ["opencode_go/fixture-chat"]
    assert (go_chat.call_count, console_chat.call_count, go_models.call_count) == (1, 1, 1)
    assert OpenCodeGoDecisionsConfig().resolve_api_base(None) == "https://opencode.ai/inference/go/openai"


def test_token_priced_speech_reports_audio_usage_and_cost(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "opencode/fixture-token-speech",
        {
            "litellm_provider": "opencode",
            "mode": "audio_speech",
            "supported_endpoints": ["/v1/audio/speech"],
            "input_cost_per_token": 5e-07,
            "output_cost_per_audio_token": 9e-06,
        },
    )
    samples: Final = b"\x01\x02\x03\x04"
    streamed_wav: Final = b"RIFF\xff\xff\xff\xffWAVEfmt " + bytes(20) + b"data\xff\xff\xff\xff"
    events: Final = (
        {"type": "speech.audio.delta", "audio": base64.b64encode(streamed_wav).decode()},
        {"type": "speech.audio.delta", "audio": base64.b64encode(samples).decode()},
        {"type": "speech.audio.done", "usage": {"input_tokens": 12, "output_tokens": 82, "cost": 0.0005}},
    )
    body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        )
        response: Final = litellm.speech(
            model="opencode/fixture-token-speech",
            input="hello",
            voice="Kore",
            api_key="console-key",
            response_format="wav",
        )
    assert json.loads(route.calls.last.request.content)["stream_format"] == "sse"
    assert response.content[44:] == samples
    assert int.from_bytes(response.content[4:8], "little") == len(response.content) - 8
    assert int.from_bytes(response.content[40:44], "little") == len(samples)
    assert response.response.headers["content-type"] == "audio/wav"
    assert response.usage is not None
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (12, 82)
    assert response.hidden_params["additional_headers"][RESPONSE_COST_HEADER] == pytest.approx(0.0005)
    billed: Final = litellm.completion_cost(
        completion_response=response,
        model="opencode/fixture-token-speech",
        custom_llm_provider="opencode",
        call_type="speech",
        prompt="hello",
    )
    assert billed == pytest.approx(0.0005)
    assert billed != pytest.approx(12 * 5e-07 + 82 * 9e-06)


def test_character_priced_speech_does_not_ask_for_events(opencode_catalog: None) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=b"audio-bytes", headers={"content-type": "audio/mpeg"})
        )
        litellm.speech(model="opencode/fixture-speech", input="hello", voice="eve", api_key="console-key")
    assert "stream_format" not in json.loads(route.calls.last.request.content)


@pytest.mark.parametrize(
    ("config", "api_base", "expected"),
    [
        (
            OpenCodeDecisionsConfig(),
            "https://opencode.ai/inference/us/openai/v1",
            "https://opencode.ai/inference/us/openai/v1/decisions",
        ),
        (
            OpenCodeDecisionsConfig(),
            "https://opencode.ai/inference/us/anthropic/v1",
            "https://opencode.ai/inference/us/openai/v1/decisions",
        ),
        (OpenCodeDecisionsConfig(), "https://opencode.ai/custom/v1", "https://opencode.ai/custom/v1/decisions"),
        (
            OpenCodeDecisionsConfig(),
            "https://opencode.ai/inference/systemone/v1",
            "https://opencode.ai/inference/openai/v1/decisions",
        ),
        (
            OpenCodeDecisionsConfig(),
            "https://opencode.ai/inference/openai/v1/decisions",
            "https://opencode.ai/inference/openai/v1/decisions",
        ),
        (
            OpenCodeGoDecisionsConfig(),
            "https://opencode.ai/inference/go/anthropic/v1",
            "https://opencode.ai/inference/go/openai/v1/decisions",
        ),
    ],
)
def test_decisions_keeps_the_configured_opencode_path(
    config: OpenCodeDecisionsConfig, api_base: str, expected: str
) -> None:
    assert config.get_complete_url(api_base, "m") == expected


@pytest.mark.parametrize(
    ("litellm_params", "expected"),
    [
        ({"litellm_session_id": "conversation-1"}, "conversation-1"),
        ({"proxy_server_request": {"headers": {"x-opencode-session": "client-own"}}}, "client-own"),
        ({}, None),
    ],
)
def test_decisions_forwards_the_caller_session(litellm_params: Mapping[str, object], expected: str | None) -> None:
    headers: Final = OpenCodeDecisionsConfig().validate_environment({}, "jev-fixture", "console-key", litellm_params)
    assert headers.get("x-opencode-session") == expected


def test_transcription_does_not_offer_streaming_it_cannot_deliver() -> None:
    config: Final = OpenCodeAudioTranscriptionConfig()
    supported: Final = config.get_supported_openai_params("gpt-transcribe")
    assert "stream" not in supported
    assert {"keywords", "languages", "language", "timestamp_granularities"} <= set(supported)
    assert supported == config.get_supported_openai_params("whisper-large-v3")


def _token_speech_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "opencode/fixture-token-speech",
        {
            "litellm_provider": "opencode",
            "mode": "audio_speech",
            "supported_endpoints": ["/v1/audio/speech"],
            "input_cost_per_token": 5e-07,
            "output_cost_per_audio_token": 9e-06,
        },
    )


def test_token_priced_speech_cannot_opt_out_of_usage(opencode_catalog: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _token_speech_row(monkeypatch)
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=b"audio-bytes", headers={"content-type": "audio/wav"})
        )
        with pytest.raises(Exception) as unbilled:  # noqa: PT011  # the message is asserted below
            litellm.speech(
                model="opencode/fixture-token-speech",
                input="hello",
                voice="Kore",
                api_key="console-key",
                response_format="wav",
                extra_body={"stream_format": "audio"},
            )
    assert json.loads(route.calls.last.request.content)["stream_format"] == "sse"
    assert "without usage" in str(unbilled.value)


@pytest.mark.parametrize("stream", [True, "true", "1", "yes", "on"])
def test_transcription_rejects_stream_before_calling_opencode(opencode_catalog: None, stream: object) -> None:
    with respx.mock(using="httpx", assert_all_called=False) as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "hello"})
        )
        with pytest.raises(litellm.BadRequestError, match="stream"):
            litellm.transcription(
                model="opencode/fixture-transcription",
                file=("audio.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
                api_key="console-key",
                extra_body={"stream": stream},
            )
    assert not route.called


def test_embeddings_send_a_single_string_as_the_caller_wrote_it(opencode_catalog: None) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/embeddings").mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": [0.1], "index": 0}],
                    "model": "fixture-embedding",
                    "usage": {"prompt_tokens": 0, "total_tokens": 0},
                },
            )
        )
        litellm.embedding(model="opencode/fixture-embedding", input="", api_key="console-key")
    assert json.loads(route.calls.last.request.content)["input"] == ""


def test_transcription_sends_lists_as_bracketed_form_fields(opencode_catalog: None) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "hello"})
        )
        litellm.transcription(
            model="opencode/fixture-transcription",
            file=("audio.wav", b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
            api_key="console-key",
            timestamp_granularities=["word", "segment"],
        )
    sent: Final = route.calls.last.request.content
    assert sent.count(b'name="timestamp_granularities[]"') == 2
    assert b'name="timestamp_granularities"' not in sent


def test_character_priced_speech_bills_every_character_sent(opencode_catalog: None) -> None:
    with respx.mock(using="httpx") as transport:
        transport.post("https://opencode.ai/inference/openai/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=b"audio-bytes", headers={"content-type": "audio/mpeg"})
        )
        response: Final = litellm.speech(
            model="opencode/fixture-speech", input="Hi  there  you.", voice="eve", api_key="console-key"
        )
    assert response.hidden_params["billed_characters"] == len("Hi  there  you.")


_BLOCK_CONTENT_REPLY: Final = {
    "id": "chatcmpl-fixture",
    "object": "chat.completion",
    "model": "fixture-chat",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "considering"}]},
                    {"type": "text", "text": "pong"},
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.0001},
}


def test_chat_reply_sent_as_content_blocks_is_returned_as_text_and_reasoning(opencode_catalog: None) -> None:
    with respx.mock(using="httpx") as transport:
        transport.post("https://opencode.ai/inference/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_BLOCK_CONTENT_REPLY)
        )
        response: Final = litellm.completion(
            model="opencode/fixture-chat", messages=[{"role": "user", "content": "ping"}], api_key="console-key"
        )
    assert response.choices[0].message.content == "pong"
    assert response.choices[0].message.reasoning_content == "considering"
    assert response._hidden_params["response_cost"] == 0.0001


def test_chat_stream_sent_as_content_blocks_keeps_the_text_and_reasoning(opencode_catalog: None) -> None:
    deltas: Final = (
        {"role": "assistant", "content": [{"type": "thinking", "thinking": [{"type": "text", "text": "considering"}]}]},
        {"content": [{"type": "text", "text": "pong"}]},
    )
    events: Final = "".join(
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-fixture",
                "object": "chat.completion.chunk",
                "model": "fixture-chat",
                "choices": [{"index": 0, "delta": delta}],
            }
        )
        + "\n\n"
        for delta in deltas
    )
    with respx.mock(using="httpx") as transport:
        transport.post("https://opencode.ai/inference/openai/v1/chat/completions").mock(
            return_value=httpx.Response(
                200, content=f"{events}data: [DONE]\n\n".encode(), headers={"content-type": "text/event-stream"}
            )
        )
        chunks: Final = list(
            litellm.completion(
                model="opencode/fixture-chat",
                messages=[{"role": "user", "content": "ping"}],
                api_key="console-key",
                stream=True,
            )
        )
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "pong"
    assert (
        "".join(getattr(chunk.choices[0].delta, "reasoning_content", None) or "" for chunk in chunks) == "considering"
    )


@pytest.mark.parametrize(
    ("model", "api_base", "expected"),
    [
        ("opencode/fixture-chat", "https://opencode.ai/inference", "https://opencode.ai/inference/openai/v1"),
        ("opencode_go/fixture-chat", "https://opencode.ai/inference/go/", "https://opencode.ai/inference/go/openai/v1"),
        (
            "opencode/fixture-chat",
            "https://opencode.ai/inference/google/v1beta",
            "https://opencode.ai/inference/openai/v1",
        ),
        ("opencode/fixture-chat", "https://gateway.example.com/inference", "https://gateway.example.com/inference"),
    ],
)
def test_a_bare_opencode_service_root_gets_the_model_family_path(
    opencode_catalog: None, model: str, api_base: str, expected: str
) -> None:
    provider, _, name = model.partition("/")
    assert opencode_api_base(api_base, model=name, provider=provider) == expected


@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
def test_gemini_format_chat_sends_gemini_only_params_inside_generation_config(
    opencode_catalog: None, provider: str
) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(200, json=upstream_reply("gemini", "fixture-gemini"))
        )
        litellm.completion(
            model=f"{provider}/fixture-gemini",
            messages=[{"role": "user", "content": "ping"}],
            api_key="console-key",
            top_k=5,
            reasoning_summary="auto",
            extra_headers={"x-opencode-session": "conversation-1"},
        )
    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["generationConfig"]["top_k"] == 5
    assert sent.keys() <= {"contents", "generationConfig", "system_instruction", "tools", "toolConfig"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "expected_url", "expected_cost"),
    [
        ("opencode", "https://opencode.ai/inference/systemone/v1/systemone", 0.00042),
        ("opencode_go", "https://opencode.ai/inference/go/systemone/v1/systemone", 0.00084),
    ],
)
async def test_systemone_sends_the_callers_body_to_the_native_route_and_reports_provider_cost(
    opencode_catalog: None,
    cost_recorder: CostRecorder,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    expected_url: str,
    expected_cost: float,
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "console-key")
    monkeypatch.setenv(
        "OPENCODE_GO_API_BASE" if provider == "opencode" else "OPENCODE_API_BASE", "https://other.example"
    )
    state: Final = [
        {"type": "input_text", "text": "Check."},
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
    ]
    questions: Final = {
        "has_tone": {"type": "noul", "instructions": "Is there an audible tone?"},
        "color": {"type": "choice", "instructions": "Which color?", "criteria": {"blue": "blue", "red": "red"}},
    }
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "jev-fixture",
                    "answers": {
                        "has_tone": {"type": "noul", "noul": 0.8, "confidence": 0.8},
                        "color": {"type": "choice", "choice": "blue", "probabilities": {"blue": 0.7, "red": 0.3}},
                    },
                    "usage": {
                        "input_tokens": 112,
                        "output_tokens": 0,
                        "cost": 0.00042,
                        "opencode": {"billing_source": "balance", "list_cost": 0.00084},
                    },
                },
            )
        )
        response: Final = await litellm.asystemone(
            model=f"{provider}/jev-fixture",
            state=state,
            questions=questions,
            litellm_session_id="derived-session",
        )
        await litellm.asystemone(model=f"{provider}/jev-fixture", state=state, questions=questions)
    first, second = (call.request for call in route.calls)
    assert json.loads(first.content) == {"model": "jev-fixture", "state": state, "questions": questions}
    assert first.headers["authorization"] == "Bearer console-key"
    assert first.headers["x-opencode-session"] == "derived-session"
    assert "x-opencode-session" not in second.headers
    answers: Final = response.model_dump()["answers"]
    assert answers["has_tone"]["confidence"] == 0.8
    assert answers["color"]["probabilities"] == {"blue": 0.7, "red": 0.3}
    assert response._hidden_params["additional_headers"][RESPONSE_COST_HEADER] == pytest.approx(expected_cost)
    assert await logged_cost(cost_recorder) == pytest.approx(expected_cost)


@pytest.mark.parametrize(
    ("config", "api_base", "expected"),
    [
        (
            OpenCodeDecisionsConfig(),
            "https://opencode.ai/inference/systemone/v1",
            "https://opencode.ai/inference/systemone/v1/systemone",
        ),
        (
            OpenCodeDecisionsConfig(),
            "https://opencode.ai/inference/systemone/v1/systemone",
            "https://opencode.ai/inference/systemone/v1/systemone",
        ),
        (
            OpenCodeDecisionsConfig(),
            "https://opencode.ai/inference/openai/v1/decisions",
            "https://opencode.ai/inference/systemone/v1/systemone",
        ),
        (
            OpenCodeDecisionsConfig(),
            "https://opencode.ai/inference/us/openai/v1",
            "https://opencode.ai/inference/us/systemone/v1/systemone",
        ),
        (
            OpenCodeDecisionsConfig(),
            "https://gateway.example",
            "https://gateway.example/inference/systemone/v1/systemone",
        ),
        (OpenCodeDecisionsConfig(), "https://gateway.example/custom/v1", "https://gateway.example/custom/v1/systemone"),
        (
            OpenCodeGoDecisionsConfig(),
            "https://opencode.ai/inference/go/openai/v1",
            "https://opencode.ai/inference/go/systemone/v1/systemone",
        ),
        (
            OpenCodeGoDecisionsConfig(),
            "https://gateway.example",
            "https://gateway.example/inference/go/systemone/v1/systemone",
        ),
    ],
)
def test_systemone_normalizes_the_configured_api_base_to_the_systemone_route(
    config: OpenCodeDecisionsConfig, api_base: str, expected: str
) -> None:
    assert config.systemone_config().get_complete_url(api_base, "m") == expected


@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
def test_chat_verbosity_reaches_a_responses_format_model(opencode_catalog: None, provider: str) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(200, json=upstream_reply("responses", "fixture-responses"))
        )
        litellm.completion(
            model=f"{provider}/fixture-responses",
            messages=[{"role": "user", "content": "ping"}],
            api_key="console-key",
            verbosity="low",
            extra_headers={"x-opencode-session": "conversation-1"},
        )
    assert json.loads(route.calls.last.request.content)["text"]["verbosity"] == "low"


@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
def test_chat_structured_output_sends_the_beta_header_its_request_body_needs(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setitem(
        litellm.model_cost, f"{provider}/claude-sonnet-4-5", litellm.model_cost[f"{provider}/fixture-messages"]
    )
    with respx.mock(using="httpx", assert_all_mocked=False) as transport:
        route: Final = transport.post(host="opencode.ai").mock(
            return_value=httpx.Response(200, json=upstream_reply("messages", "claude-sonnet-4-5"))
        )
        litellm.completion(
            model=f"{provider}/claude-sonnet-4-5",
            messages=[{"role": "user", "content": "ping"}],
            api_key="console-key",
            extra_headers={"x-opencode-session": "conversation-1"},
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                },
            },
        )
    sent: Final = route.calls.last.request
    assert "output_format" in json.loads(sent.content)
    assert "structured-outputs" in sent.headers["anthropic-beta"]


def test_proxy_forwards_client_anthropic_headers_to_opencode_native_messages_only() -> None:
    data: Final[dict[str, object]] = {}  # mutable-ok: pre-call helper writes its scoped headers into data
    add_provider_specific_headers_to_request(data=data, headers={"anthropic-beta": "client-beta-1"})
    scoped: Final = data["provider_specific_header"]
    for provider in (LlmProviders.OPENCODE.value, LlmProviders.OPENCODE_GO.value):
        assert ProviderSpecificHeaderUtils.get_provider_specific_headers(
            scoped, provider, native_anthropic_messages=True
        ) == {"anthropic-beta": "client-beta-1"}
        assert ProviderSpecificHeaderUtils.get_provider_specific_headers(scoped, provider) == {}


NATIVE_GEMINI_REQUEST: Final[Mapping[str, object]] = {
    "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
    "tools": [{"functionDeclarations": [{"name": "lookup", "parameters": {"type": "object"}}]}],
    "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
    "systemInstruction": {"parts": [{"text": "be brief"}]},
    "generationConfig": {"maxOutputTokens": 64, "thinkingConfig": {"thinkingLevel": "low", "includeThoughts": True}},
}

NATIVE_GEMINI_REPLY: Final[Mapping[str, object]] = {
    "responseId": "reply-1",
    "modelVersion": "fixture-gemini-001",
    "candidates": [
        {
            "index": 0,
            "finishReason": "STOP",
            "content": {
                "role": "model",
                "parts": [
                    {"text": "planning", "thought": True},
                    {"functionCall": {"id": "call-1", "name": "lookup", "args": {}}, "thoughtSignature": "c2ln"},
                ],
            },
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 10,
        "candidatesTokenCount": 5,
        "thoughtsTokenCount": 7,
        "cachedContentTokenCount": 4,
        "totalTokenCount": 22,
        "cost": 0.0123,
        "opencode": {"list_cost": 0.0456},
    },
}

NATIVE_GEMINI_ROUTES: Final = [
    ("opencode", "https://opencode.ai/inference/google/v1beta/models/fixture-gemini", 0.0123),
    ("opencode_go", "https://opencode.ai/inference/go/google/v1beta/models/fixture-gemini", 0.0456),
]


def _native_gemini_call_args(provider: str) -> Mapping[str, object]:
    return {
        "model": f"{provider}/fixture-gemini",
        "contents": NATIVE_GEMINI_REQUEST["contents"],
        "tools": NATIVE_GEMINI_REQUEST["tools"],
        "config": NATIVE_GEMINI_REQUEST["generationConfig"],
        "toolConfig": NATIVE_GEMINI_REQUEST["toolConfig"],
        "systemInstruction": NATIVE_GEMINI_REQUEST["systemInstruction"],
        "api_key": "console-key",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "url", "reported_cost"), NATIVE_GEMINI_ROUTES)
async def test_native_generate_content_sends_the_callers_body_and_returns_the_upstream_reply(
    opencode_catalog: None, cost_recorder: CostRecorder, provider: str, url: str, reported_cost: float
) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(return_value=httpx.Response(200, json=NATIVE_GEMINI_REPLY))
        response: Final = await agenerate_content(
            **_native_gemini_call_args(provider), extra_headers={"x-opencode-session": "conversation-1"}
        )
        cost: Final = await logged_cost(cost_recorder)
    sent: Final = route.calls.last.request
    assert str(sent.url) == f"{url}:generateContent"
    assert json.loads(sent.content) == NATIVE_GEMINI_REQUEST
    assert sent.headers["x-opencode-session"] == "conversation-1"
    assert sent.headers["authorization"] == "Bearer console-key"
    assert response.model_dump(by_alias=True, exclude_none=True) == NATIVE_GEMINI_REPLY
    assert cost == reported_cost


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "url", "reported_cost"), NATIVE_GEMINI_ROUTES)
async def test_native_stream_generate_content_relays_upstream_events_and_bills_the_reported_cost(
    opencode_catalog: None, cost_recorder: CostRecorder, provider: str, url: str, reported_cost: float
) -> None:
    events: Final = (
        {"responseId": "reply-1", "candidates": NATIVE_GEMINI_REPLY["candidates"]},
        {"responseId": "reply-1", "usageMetadata": NATIVE_GEMINI_REPLY["usageMetadata"]},
    )
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(
                200,
                content="".join(f"data: {json.dumps(event)}\n\n" for event in events).encode(),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream: Final = await agenerate_content_stream(
            **_native_gemini_call_args(provider), extra_headers={"x-opencode-session": "conversation-1"}
        )
        relayed: Final = [json.loads(chunk.decode().removeprefix("data: ")) async for chunk in stream]
        cost: Final = await logged_cost(cost_recorder)
    sent: Final = route.calls.last.request
    assert str(sent.url) == f"{url}:streamGenerateContent?alt=sse"
    assert json.loads(sent.content) == NATIVE_GEMINI_REQUEST
    assert relayed == list(events)
    assert cost == reported_cost


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
@pytest.mark.parametrize(
    ("session_args", "expected"),
    [
        ({}, None),
        ({"litellm_session_id": "trace-1"}, "trace-1"),
        ({"litellm_session_id": "trace-1", "extra_headers": {"x-opencode-session": "client-1"}}, "client-1"),
    ],
)
async def test_native_generate_content_only_sends_a_session_the_caller_supplied(
    opencode_catalog: None, provider: str, session_args: Mapping[str, object], expected: str | None
) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(return_value=httpx.Response(200, json=NATIVE_GEMINI_REPLY))
        await agenerate_content(**_native_gemini_call_args(provider), **session_args)
    assert route.calls.last.request.headers.get("x-opencode-session") == expected


class FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: list[str] = []  # mutable-ok: test probe accumulates logged failures
        self.successes: list[object] = []  # mutable-ok: test probe accumulates logged successes

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook
        self.failures.append(str(kwargs.get("exception")))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook
        self.successes.append(response_obj)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
async def test_native_generate_content_signs_only_the_first_unsigned_function_call_of_a_model_turn(
    opencode_catalog: None, provider: str
) -> None:
    placeholder: Final = base64.b64encode(b"skip_thought_signature_validator").decode()
    unsigned_turn: Final = {
        "role": "model",
        "parts": [
            {"functionCall": {"name": "lookup", "args": {"q": "a"}}},
            {"functionCall": {"name": "lookup", "args": {"q": "b"}}},
        ],
    }
    signed_turn: Final = {
        "role": "model",
        "parts": [{"functionCall": {"name": "lookup", "args": {}}, "thoughtSignature": "c2ln"}],
    }
    user_turn: Final = {"role": "user", "parts": [{"functionResponse": {"name": "lookup", "response": {"ok": True}}}]}
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(return_value=httpx.Response(200, json=NATIVE_GEMINI_REPLY))
        await agenerate_content(
            model=f"{provider}/fixture-gemini",
            contents=[unsigned_turn, user_turn, signed_turn, user_turn],
            api_key="console-key",
        )
    assert json.loads(route.calls.last.request.content) == {
        "contents": [
            {
                "role": "model",
                "parts": [
                    {"functionCall": {"name": "lookup", "args": {"q": "a"}}, "thoughtSignature": placeholder},
                    {"functionCall": {"name": "lookup", "args": {"q": "b"}}},
                ],
            },
            user_turn,
            signed_turn,
            user_turn,
        ]
    }


@pytest.mark.asyncio
async def test_opencode_go_generate_content_repeat_is_answered_from_the_response_cache(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    call: Final = {
        "model": "opencode_go/fixture-gemini",
        "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
        "api_key": "console-key",
    }
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(return_value=httpx.Response(200, json=upstream_reply("gemini", "")))
        first: Final = await agenerate_content(**call)
        for _ in range(100):
            if litellm.cache.cache.cache_dict:
                break
            await asyncio.sleep(0.02)
        second: Final = await agenerate_content(**call)
    assert route.call_count == 1
    assert first["candidates"][0]["content"]["parts"] == [{"text": "hello"}]
    assert second["candidates"][0]["content"]["parts"] == [{"text": "hello"}]


@pytest.mark.asyncio
async def test_opencode_go_generate_content_cache_namespace_keeps_one_tenants_reply_from_another(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    call: Final = {
        "model": "opencode_go/fixture-gemini",
        "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
        "api_key": "console-key",
    }
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(return_value=httpx.Response(200, json=upstream_reply("gemini", "")))
        await agenerate_content(**call, cache={"namespace": "tenant-a"})
        for _ in range(100):
            if litellm.cache.cache.cache_dict:
                break
            await asyncio.sleep(0.02)
        await agenerate_content(**call, cache={"namespace": "tenant-a"})
        calls_for_one_tenant: Final = route.call_count
        await agenerate_content(**call, cache={"namespace": "tenant-b"})
    assert calls_for_one_tenant == 1
    assert route.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "native_only",
    [
        {"config": {"thinkingConfig": {"thinkingLevel": "low", "includeThoughts": True}}},
        {"toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["lookup"]}}},
        {"cachedContent": "cachedContents/abc"},
        {"safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"}]},
        {"systemInstruction": {"parts": [{"text": "Answer in French"}, {"text": "Answer in one word"}]}},
        {"config": {"seed": 7}},
        {"config": {"topK": 5}},
        {"labels": {"team": "search"}},
        {"tools": [{"googleSearch": {}}]},
        {"tools": [{"functionDeclarations": [{"name": "lookup", "response": {"type": "OBJECT"}}]}]},
        {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}},
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"inlineData": {"mimeType": "image/png", "data": "aGk="}}, {"text": "describe"}],
                }
            ]
        },
        {"toolConfig": {"functionCallingConfig": {"mode": "VALIDATED"}}},
        {
            "contents": [
                {"role": "user", "parts": [{"text": "add 2 and 2 with code"}]},
                {
                    "role": "model",
                    "parts": [
                        {"executableCode": {"language": "PYTHON", "code": "print(2 + 2)"}},
                        {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "4"}},
                    ],
                },
                {"role": "user", "parts": [{"text": "now double it"}]},
            ]
        },
        {
            "contents": [
                {"role": "user", "parts": [{"text": "look it up"}]},
                {
                    "role": "model",
                    "parts": [{"functionCall": {"name": "lookup", "args": {}}, "thoughtSignature": "c2ln"}],
                },
                {"role": "user", "parts": [{"functionResponse": {"name": "lookup", "response": {"ok": True}}}]},
            ]
        },
        {"extra_body": {"cachedContent": "cachedContents/abc"}},
    ],
)
async def test_opencode_go_generate_content_with_a_native_only_control_stays_native_when_the_cache_is_on(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch, native_only: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(return_value=httpx.Response(200, json=NATIVE_GEMINI_REPLY))
        replies: Final = [
            await agenerate_content(
                model="opencode_go/fixture-gemini",
                api_key="console-key",
                **{"contents": [{"role": "user", "parts": [{"text": "ping"}]}], **native_only},
            )
            for _ in range(2)
        ]
    assert route.call_count == 2
    assert [reply.model_dump(by_alias=True, exclude_none=True) for reply in replies] == [NATIVE_GEMINI_REPLY] * 2


def test_opencode_go_synchronous_stream_stays_native_and_readable_with_for_when_the_cache_is_on(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    tools: Final = [{"functionDeclarations": [{"name": "lookup", "parameters": {"type": "object"}}]}]
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(
                200,
                content=f"data: {json.dumps(NATIVE_GEMINI_REPLY)}\n\n".encode(),
                headers={"content-type": "text/event-stream"},
            )
        )
        chunks: Final = [
            json.loads(chunk.decode().removeprefix("data: "))
            for chunk in generate_content_stream(
                model="opencode_go/fixture-gemini",
                contents=[{"role": "user", "parts": [{"text": "ping"}]}],
                tools=tools,
                api_key="console-key",
            )
            if chunk.strip()
        ]
    assert chunks == [NATIVE_GEMINI_REPLY]
    assert json.loads(route.calls.last.request.content)["tools"] == tools


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
@pytest.mark.parametrize(
    "events_before_error",
    [(), ({"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}}]},)],
)
async def test_native_stream_that_fails_inside_a_200_reply_raises_and_is_logged_as_one_failure_and_no_success(
    opencode_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    events_before_error: tuple[Mapping[str, object], ...],
) -> None:
    recorder: Final = FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    error: Final = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}
    events: Final = (*events_before_error, error)
    with respx.mock(using="httpx") as transport:
        transport.post().mock(
            return_value=httpx.Response(
                200,
                content="".join(f"data: {json.dumps(event)}\n\n" for event in events).encode(),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream: Final = await agenerate_content_stream(
            model=f"{provider}/fixture-gemini",
            contents=[{"role": "user", "parts": [{"text": "ping"}]}],
            api_key="console-key",
        )
        relayed: Final[list[object]] = []  # mutable-ok: collects the events the caller received before the failure

        async def read_stream() -> None:
            async for chunk in stream:
                relayed.append(json.loads(chunk.decode().removeprefix("data: ")))

        with pytest.raises(litellm.ServiceUnavailableError, match=r"The model is overloaded\."):
            await read_stream()
        for _ in range(100):
            if recorder.failures:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
    assert relayed == list(events_before_error)
    assert len(recorder.failures) == 1, recorder.failures
    assert "The model is overloaded." in recorder.failures[0]
    assert recorder.successes == []


@pytest.mark.asyncio
async def test_opencode_go_generate_content_repeat_with_settings_the_chat_path_keeps_is_served_from_the_cache(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    call: Final = {
        "model": "opencode_go/fixture-gemini",
        "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
        "config": {"temperature": 0.2, "maxOutputTokens": 64, "topP": 0.9, "stopSequences": ["END"]},
        "api_key": "console-key",
    }
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(return_value=httpx.Response(200, json=upstream_reply("gemini", "")))
        await agenerate_content(**call)
        for _ in range(100):
            if litellm.cache.cache.cache_dict:
                break
            await asyncio.sleep(0.02)
        await agenerate_content(**call)
    assert route.call_count == 1
    sent: Final = json.loads(route.calls.last.request.content)["generationConfig"]
    assert sent == {"max_output_tokens": 64, "stop_sequences": ["END"], "temperature": 0.2, "top_p": 0.9}, sent


@pytest.mark.asyncio
async def test_opencode_go_generate_content_served_through_the_cache_path_keeps_the_callers_timeout(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(return_value=httpx.Response(200, json=upstream_reply("gemini", "")))
        await agenerate_content(
            model="opencode_go/fixture-gemini",
            contents=[{"role": "user", "parts": [{"text": "ping"}]}],
            api_key="console-key",
            timeout=7.5,
        )
    assert route.calls.last.request.extensions["timeout"]["read"] == 7.5


@pytest.mark.asyncio
async def test_native_stream_that_fails_before_upstream_reports_usage_bills_the_prompt_from_the_request(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: Final[list[Mapping[str, object]]] = []  # mutable-ok: collects the failure log's kwargs

    class UsageRecorder(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook
            logged.append(kwargs)

    monkeypatch.setattr(litellm, "callbacks", [UsageRecorder()])
    sent: Final = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}}]}
    error: Final = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}
    with respx.mock(using="httpx") as transport:
        transport.post().mock(
            return_value=httpx.Response(
                200,
                content="".join(f"data: {json.dumps(event)}\n\n" for event in (sent, error)).encode(),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream: Final = await agenerate_content_stream(
            model="opencode_go/fixture-gemini",
            contents=[{"role": "user", "parts": [{"text": "ping " * 50}]}],
            api_key="console-key",
        )
        with pytest.raises(litellm.ServiceUnavailableError):
            async for _ in stream:
                pass
        for _ in range(100):
            if logged:
                break
            await asyncio.sleep(0.02)
    assert len(logged) == 1, logged
    usage: Final = logged[0]["combined_usage_object"]
    assert usage.prompt_tokens >= 50, usage
    assert usage.completion_tokens >= 1, usage


@pytest.mark.asyncio
async def test_native_stream_that_fails_before_upstream_reports_usage_bills_the_tool_definitions_in_the_prompt(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: Final[list[Mapping[str, object]]] = []  # mutable-ok: collects the failure log's kwargs

    class UsageRecorder(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook
            logged.append(kwargs)

    monkeypatch.setattr(litellm, "callbacks", [UsageRecorder()])
    sent: Final = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}}]}
    error: Final = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}
    with respx.mock(using="httpx") as transport:
        transport.post().mock(
            return_value=httpx.Response(
                200,
                content="".join(f"data: {json.dumps(event)}\n\n" for event in (sent, error)).encode(),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream: Final = await agenerate_content_stream(
            model="opencode_go/fixture-gemini",
            contents=[{"role": "user", "parts": [{"text": "ping"}]}],
            tools=[
                {
                    "functionDeclarations": [
                        {"name": "lookup", "description": "weather " * 300, "parameters": {"type": "OBJECT"}}
                    ]
                }
            ],
            api_key="console-key",
        )
        with pytest.raises(litellm.ServiceUnavailableError):
            async for _ in stream:
                pass
        for _ in range(100):
            if logged:
                break
            await asyncio.sleep(0.02)
    assert len(logged) == 1, logged
    usage: Final = logged[0]["combined_usage_object"]
    assert usage.prompt_tokens >= 300, usage


@pytest.mark.asyncio
async def test_native_stream_that_fails_with_an_image_in_the_request_does_not_bill_the_image_bytes_as_text(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: Final[list[Mapping[str, object]]] = []  # mutable-ok: collects the failure log's kwargs

    class UsageRecorder(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook
            logged.append(kwargs)

    monkeypatch.setattr(litellm, "callbacks", [UsageRecorder()])
    image: Final = base64.b64encode(bytes(range(256)) * 400).decode()
    sent: Final = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}}]}
    error: Final = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}
    with respx.mock(using="httpx") as transport:
        transport.post().mock(
            return_value=httpx.Response(
                200,
                content="".join(f"data: {json.dumps(event)}\n\n" for event in (sent, error)).encode(),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream: Final = await agenerate_content_stream(
            model="opencode_go/fixture-gemini",
            contents=[
                {
                    "role": "user",
                    "parts": [{"inlineData": {"mimeType": "image/png", "data": image}}, {"text": "describe this"}],
                }
            ],
            api_key="console-key",
        )
        with pytest.raises(litellm.ServiceUnavailableError):
            async for _ in stream:
                pass
        for _ in range(100):
            if logged:
                break
            await asyncio.sleep(0.02)
    assert len(logged) == 1, logged
    usage: Final = logged[0]["combined_usage_object"]
    assert 0 < usage.prompt_tokens < 2000, (usage, len(image))


@pytest.mark.asyncio
async def test_opencode_go_async_stream_stays_native_and_repeats_reach_upstream_when_the_cache_is_on(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(
                200,
                content=f"data: {json.dumps(NATIVE_GEMINI_REPLY)}\n\n".encode(),
                headers={"content-type": "text/event-stream"},
            )
        )
        streams: Final = [
            [
                json.loads(chunk.decode().removeprefix("data: "))
                async for chunk in await agenerate_content_stream(
                    model="opencode_go/fixture-gemini",
                    contents=[{"role": "user", "parts": [{"text": "ping"}]}],
                    api_key="console-key",
                )
                if chunk.strip()
            ]
            for _ in range(2)
        ]
    assert streams == [[NATIVE_GEMINI_REPLY]] * 2
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_native_stream_that_fails_after_sending_text_bills_the_tokens_the_caller_received(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: Final[list[Mapping[str, object]]] = []  # mutable-ok: collects the failure log's kwargs

    class UsageRecorder(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook
            logged.append(kwargs)

    monkeypatch.setattr(litellm, "callbacks", [UsageRecorder()])
    sent: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}}],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "totalTokenCount": 10},
    }
    error: Final = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}
    with respx.mock(using="httpx") as transport:
        transport.post().mock(
            return_value=httpx.Response(
                200,
                content="".join(f"data: {json.dumps(event)}\n\n" for event in (sent, error)).encode(),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream: Final = await agenerate_content_stream(
            model="opencode_go/fixture-gemini",
            contents=[{"role": "user", "parts": [{"text": "ping"}]}],
            api_key="console-key",
        )
        with pytest.raises(litellm.ServiceUnavailableError):
            async for _ in stream:
                pass
        for _ in range(100):
            if logged:
                break
            await asyncio.sleep(0.02)
    assert len(logged) == 1, logged
    usage: Final = logged[0]["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == (7, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
async def test_native_generate_content_on_a_chat_format_model_still_goes_through_chat_completions(
    opencode_catalog: None, provider: str
) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(200, json=upstream_reply("chat", "fixture-chat"))
        )
        await agenerate_content(
            model=f"{provider}/fixture-chat",
            contents=NATIVE_GEMINI_REQUEST["contents"],
            api_key="console-key",
            extra_headers={"x-opencode-session": "conversation-1"},
        )
    assert route.calls.last.request.url.path.endswith("/v1/chat/completions")


@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
def test_gemini_format_chat_keeps_the_callers_nested_generation_config_beside_loose_params(
    opencode_catalog: None, provider: str
) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(200, json=upstream_reply("gemini", "fixture-gemini"))
        )
        litellm.completion(
            model=f"{provider}/fixture-gemini",
            messages=[{"role": "user", "content": "ping"}],
            api_key="console-key",
            top_k=5,
            temperature=0.5,
            extra_body={"generationConfig": {"maxOutputTokens": 64}},
            extra_headers={"x-opencode-session": "conversation-1"},
        )
    sent: Final = json.loads(route.calls.last.request.content)["generationConfig"]
    assert (sent["maxOutputTokens"], sent["top_k"], sent["temperature"]) == (64, 5, 0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
async def test_systemone_forwards_the_callers_safety_identifier(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "console-key")
    questions: Final = {"blue": {"type": "noul", "instructions": "Is the sky blue?"}}
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "jev-fixture",
                    "answers": {"blue": {"type": "noul", "noul": True}},
                    "usage": {"input_tokens": 9, "output_tokens": 0},
                },
            )
        )
        await litellm.asystemone(
            model=f"{provider}/jev-fixture",
            state="The sky is blue.",
            questions=questions,
            safety_identifier="user-123",
        )
    assert json.loads(route.calls.last.request.content)["safety_identifier"] == "user-123"


@pytest.mark.parametrize(("audio", "media_type"), [(b"audio-bytes", "audio/wav"), (b"ID3-audio", "audio/mpeg")])
def test_character_priced_speech_returns_audio_when_the_caller_asks_opencode_for_events(
    opencode_catalog: None, audio: bytes, media_type: str
) -> None:
    chunk: Final = base64.b64encode(audio).decode()
    events: Final = (
        f'data: {{"type":"speech.audio.delta","audio":"{chunk}"}}\n\ndata: {{"type":"speech.audio.done"}}\n\n'
    )
    with respx.mock(using="httpx") as transport:
        transport.post("https://opencode.ai/inference/openai/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=events.encode(), headers={"content-type": "text/event-stream"})
        )
        response: Final = litellm.speech(
            model="opencode/fixture-speech",
            input="Hi  there.",
            voice="eve",
            api_key="console-key",
            stream_format="sse",
        )
    assert response.content == audio
    assert response.response.headers["content-type"] == media_type
    assert response.hidden_params["billed_characters"] == len("Hi  there.")


@pytest.mark.parametrize("stream", [False, True])
def test_chat_sends_replayed_content_block_thinking_back_in_the_shape_opencode_returned(
    opencode_catalog: None, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "opencode/fixture-chat",
        {**litellm.model_cost["opencode/fixture-chat"], "opencode_supports_thinking_content_parts": True},
    )
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post("https://opencode.ai/inference/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_BLOCK_CONTENT_REPLY)
        )
        first: Final = litellm.completion(
            model="opencode/fixture-chat", messages=[{"role": "user", "content": "ping"}], api_key="console-key"
        )
        litellm.completion(
            model="opencode/fixture-chat",
            messages=[
                {"role": "user", "content": "ping"},
                first.choices[0].message.model_dump(exclude_none=True),
                {"role": "user", "content": "again"},
                {"role": "assistant", "content": "plain", "reasoning_content": "kept as the caller wrote it"},
                {"role": "user", "content": "last"},
                {
                    "role": "assistant",
                    "content": "from another model",
                    "thinking_blocks": [{"type": "thinking", "thinking": "unsigned"}],
                },
                {"role": "user", "content": "end"},
            ],
            api_key="console-key",
            stream=stream,
        )
    sent: Final = json.loads(route.calls.last.request.content)["messages"]
    assert sent[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "considering"}]},
            {"type": "text", "text": "pong"},
        ],
    }
    assert sent[3] == {"role": "assistant", "content": "plain", "reasoning_content": "kept as the caller wrote it"}
    assert sent[5]["content"] == "from another model"


@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
def test_chat_model_without_thinking_content_parts_gets_replayed_reasoning_as_the_caller_sent_it(
    opencode_catalog: None, provider: str
) -> None:
    reasoning_turn: Final = {
        "role": "assistant",
        "content": "42",
        "reasoning_content": "41 plus one is 42",
        "thinking_blocks": [{"type": "thinking", "thinking": "41 plus one is 42", "signature": "mistral"}],
    }
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post(url__regex=r"https://opencode\.ai/inference/.*/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": "fixture-chat",
                    "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "52"}}
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )
        )
        litellm.completion(
            model=f"{provider}/fixture-chat",
            messages=[
                {"role": "user", "content": "My number is 41, plus one?"},
                reasoning_turn,
                {"role": "user", "content": "Add ten"},
            ],
            api_key="opencode-key",
        )
    sent: Final = json.loads(route.calls.last.request.content)["messages"][1]
    assert (sent["content"], sent["reasoning_content"]) == ("42", "41 plus one is 42"), sent


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["opencode", "opencode_go"])
async def test_native_messages_sends_the_callers_anthropic_beta_to_opencode(
    opencode_catalog: None, provider: str
) -> None:
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post().mock(
            return_value=httpx.Response(200, json=upstream_reply("messages", "fixture-messages"))
        )
        await litellm.anthropic.messages.acreate(
            model=f"{provider}/fixture-messages",
            api_key="console-key",
            max_tokens=128,
            messages=[{"role": "user", "content": "hello"}],
            extra_headers={"anthropic-beta": "client-beta-1", "x-opencode-session": "conversation-1"},
        )
    assert "client-beta-1" in route.calls.last.request.headers["anthropic-beta"]
