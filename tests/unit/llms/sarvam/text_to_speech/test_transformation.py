import asyncio
import base64
import json
from typing import Final

import pytest
from respx import MockRouter

import litellm

_INPUT: Final = "नमस्ते Maya"
_AUDIO: Final = b"RIFF\x04\x00\x00\x00WAVE"


@pytest.mark.parametrize("use_async", [False, True])
def test_bulbul_synthesizes_the_requested_audio(
    respx_mock: MockRouter, use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://speech.example.test/base/text-to-speech").respond(
        json={"audios": [base64.b64encode(_AUDIO).decode()]}
    )
    params: Final = {
        "model": "sarvam/bulbul:v3",
        "input": _INPUT,
        "voice": "shubh",
        "api_key": "test",
        "api_base": "https://speech.example.test/base",
        "response_format": "wav",
        "speed": 1.2,
        "extra_body": {"language_code": "hi-IN", "pitch": 0.2, "speech_sample_rate": 16000},
    }
    response: Final = asyncio.run(litellm.aspeech(**params)) if use_async else litellm.speech(**params)
    req: Final = route.calls.last.request
    assert req.headers["api-subscription-key"] == params["api_key"]
    assert json.loads(req.content) == {
        "text": _INPUT,
        "model": "bulbul:v3",
        "speaker": "shubh",
        "pace": 1.2,
        "output_audio_codec": "wav",
        "language_code": "hi-IN",
        "pitch": 0.2,
        "speech_sample_rate": 16000,
    }
    assert response.content == _AUDIO
    assert response.content_type == "audio/wav"
    assert response.hidden_params["billed_characters"] == len(_INPUT)
    rate: Final = litellm.get_model_info("sarvam/bulbul:v3")["input_cost_per_character"]
    assert response.hidden_params["response_cost"] == pytest.approx(len(_INPUT) * rate)


def test_bulbul_sends_single_text_and_uses_native_defaults(
    respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    route: Final = respx_mock.post("https://api.sarvam.ai/text-to-speech").respond(json={"audios": ["SUQz"]})
    response: Final = litellm.speech(model="sarvam/bulbul:v4-flash", input="hello", language_code="en-IN")
    assert response.content == b"ID3"
    assert json.loads(route.calls.last.request.content) == {
        "model": "bulbul:v4-flash",
        "text": "hello",
        "language_code": "en-IN",
        "output_audio_codec": "mp3",
    }


def test_bulbul_rejects_blank_language_and_corrupt_audio(respx_mock: MockRouter) -> None:
    route: Final = respx_mock.post("https://api.sarvam.ai/text-to-speech").respond(json={"audios": ["!"]})
    with pytest.raises(litellm.BadRequestError, match="language_code"):
        litellm.speech(model="sarvam/bulbul:v3", input=_INPUT, language_code=" ", api_key="test")
    with pytest.raises(litellm.BadGatewayError, match="Invalid Sarvam audio response"):
        litellm.speech(model="sarvam/bulbul:v3", input=_INPUT, language_code="hi-IN", api_key="test")
    assert route.call_count == 1


def test_streaming_requires_an_incremental_transport() -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="streaming"):
        litellm.speech(model="sarvam/bulbul:v3", input=_INPUT, language_code="hi-IN", api_key="test", stream=True)


def test_bulbul_drops_an_unsupported_codec_only_when_requested(respx_mock: MockRouter) -> None:
    route: Final = respx_mock.post("https://api.sarvam.ai/text-to-speech").respond(json={"audios": ["SUQz"]})
    params: Final = {"model": "sarvam/bulbul:v3", "input": "hello", "language_code": "en-IN", "api_key": "test"}
    with pytest.raises(litellm.UnsupportedParamsError, match="codec"):
        litellm.speech(**params, response_format="unknown")
    response: Final = litellm.speech(**params, response_format="unknown", drop_params=True)
    assert response.content == b"ID3"
    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["output_audio_codec"] == "mp3"


def test_bulbul_allows_the_provider_to_choose_the_language(respx_mock: MockRouter) -> None:
    route: Final = respx_mock.post("https://api.sarvam.ai/text-to-speech").respond(json={"audios": ["SUQz"]})
    result: Final = litellm.speech(model="sarvam/bulbul:v3", input=_INPUT, api_key="<API_KEY>")
    assert result.content == b"ID3"
    assert json.loads(route.calls.last.request.content) == {
        "model": "bulbul:v3",
        "text": _INPUT,
        "output_audio_codec": "mp3",
    }


def test_bulbul_requires_an_explicit_key_for_custom_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "<API_KEY>")
    with pytest.raises(litellm.BadRequestError, match="caller-supplied"):
        litellm.speech(model="sarvam/bulbul:v3", input=_INPUT, api_base="https://speech.example.test")


@pytest.mark.parametrize("use_async", [False, True])
def test_bulbul_does_not_follow_redirects(
    respx_mock: MockRouter, use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    target: Final = "https://speech.example.test/new"
    original: Final = respx_mock.post("https://api.sarvam.ai/text-to-speech").respond(307, headers={"location": target})
    redirected: Final = respx_mock.post(target).respond(json={"audios": ["SUQz"]})
    params: Final = {"model": "sarvam/bulbul:v3", "input": _INPUT, "api_key": "<API_KEY>"}
    with pytest.raises((litellm.APIError, litellm.APIConnectionError, litellm.BadRequestError)):
        asyncio.run(litellm.aspeech(**params)) if use_async else litellm.speech(**params)
    assert original.call_count == 1
    assert not redirected.called
