import asyncio
import json
from email import policy
from email.parser import BytesParser
from typing import Final

import httpx
import pytest
from respx import MockRouter

import litellm

_AUDIO: Final = ("example.flac", b"fLaC-test", "audio/flac")


def _form(request: httpx.Request) -> dict[str, bytes]:
    envelope: Final = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.content
    message: Final = BytesParser(policy=policy.default).parsebytes(envelope)
    return {
        str(part.get_param("name", header="content-disposition")): part.get_payload(decode=True)
        for part in message.iter_parts()
    }


@pytest.mark.parametrize("use_async", [False, True])
def test_saaras_maps_upload_and_word_timestamps(
    respx_mock: MockRouter, use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://speech.example.test/gateway/speech-to-text").respond(
        json={"transcript": "नमस्ते", "language_code": "hi-IN", "words": [{"text": "नमस्ते", "start": 0.1, "end": 0.5}]}
    )
    params: Final = {
        "model": "sarvam/saaras:v4",
        "api_key": "test",
        "api_base": "https://speech.example.test/gateway",
        "file": _AUDIO,
        "language": "hi",
        "timestamp_granularities": ["word"],
        "keywords": ["New Delhi", "राहुल"],
        "mode": "verbatim",
        "response_format": "verbose_json",
    }
    result: Final = asyncio.run(litellm.atranscription(**params)) if use_async else litellm.transcription(**params)
    request: Final = route.calls.last.request
    fields: Final = _form(request)
    assert request.headers["api-subscription-key"] == params["api_key"]
    assert {**fields, "keyterms": json.loads(fields["keyterms"])} == {
        "model": b"saaras:v4",
        "file": _AUDIO[1],
        "mode": b"verbatim",
        "language_code": b"hi-IN",
        "timestamp_granularity": b"word",
        "keyterms": params["keywords"],
    }
    assert result.text == "नमस्ते"
    assert result.model_dump()["words"] == [{"word": "नमस्ते", "start": 0.1, "end": 0.5}]


def test_saaras_detects_language_and_uses_native_speech_url(
    respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    route: Final = respx_mock.post("https://api.sarvam.ai/speech-to-text").respond(json={"transcript": "hello"})
    result: Final = litellm.transcription(model="sarvam/saaras:v3", file=_AUDIO, stream=False)
    assert result.text == "hello"
    assert _form(route.calls.last.request) == {"model": b"saaras:v3", "file": _AUDIO[1]}


@pytest.mark.parametrize(
    "params",
    [
        {"keyterms": ["name"]},
        {"timestamp_granularities": ["word"]},
        {"timestamp_granularities": ["word", "segment"]},
    ],
)
def test_unsupported_transcription_options_can_be_dropped(respx_mock: MockRouter, params: dict[str, object]) -> None:
    route: Final = respx_mock.post("https://api.sarvam.ai/speech-to-text").respond(json={"transcript": "hello"})
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.transcription(model="sarvam/saaras:v3", file=_AUDIO, api_key="test", **params)
    result: Final = litellm.transcription(
        model="sarvam/saaras:v3", file=_AUDIO, api_key="test", drop_params=True, **params
    )
    assert result.text == "hello"
    assert _form(route.calls.last.request) == {"model": b"saaras:v3", "file": _AUDIO[1]}


@pytest.mark.parametrize("use_async", [False, True])
def test_raw_pcm_reports_seconds_for_usage_and_cost(
    respx_mock: MockRouter, use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    native: Final = respx_mock.post("https://api.sarvam.ai/speech-to-text").respond(json={"transcript": "hello"})
    seconds: Final = 2.5
    audio: Final = ("voice.pcm", bytes(int(16000 * 2 * seconds)), "audio/pcm")
    params: Final = {"file": audio, "model": "sarvam/saaras:v4", "api_key": "test", "input_audio_codec": "pcm_s16le"}
    result: Final = asyncio.run(litellm.atranscription(**params)) if use_async else litellm.transcription(**params)
    assert b"Content-Type: application/octet-stream" in native.calls.last.request.content
    assert result.model_dump()["usage"] == {"type": "duration", "seconds": seconds}
    rate: Final = litellm.get_model_info("sarvam/saaras:v4")["input_cost_per_second"]
    assert litellm.completion_cost(
        completion_response=result, model="sarvam/saaras:v4", call_type="transcription"
    ) == pytest.approx(rate * seconds)


@pytest.mark.parametrize("use_async", [False, True])
def test_dropped_raw_codec_uses_the_uploaded_wav_duration(
    respx_mock: MockRouter, use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    native: Final = respx_mock.post("https://api.sarvam.ai/speech-to-text").respond(json={"transcript": "hello"})
    recording: Final = io.BytesIO()
    with wave.open(recording, "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "NONE"))
        wav.writeframes(bytes(16000))
    params: Final = {
        "model": "sarvam/saaras:v4",
        "file": ("voice.wav", recording.getvalue(), "audio/wav"),
        "api_key": "<API_KEY>",
        "input_audio_codec": "pcm_s16le",
        "additional_drop_params": ["input_audio_codec"],
    }
    result: Final = asyncio.run(litellm.atranscription(**params)) if use_async else litellm.transcription(**params)
    assert "input_audio_codec" not in _form(native.calls.last.request)
    assert result.model_dump()["usage"] == {"type": "duration", "seconds": 1.0}
    rate: Final = litellm.get_model_info("sarvam/saaras:v4")["input_cost_per_second"]
    assert litellm.completion_cost(
        completion_response=result, model="sarvam/saaras:v4", call_type="transcription"
    ) == pytest.approx(rate)


def test_saaras_requires_an_explicit_key_for_custom_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "<API_KEY>")
    with pytest.raises(litellm.BadRequestError, match="caller-supplied"):
        litellm.transcription(model="sarvam/saaras:v4", file=_AUDIO, api_base="https://speech.example.test")


@pytest.mark.parametrize("use_async", [False, True])
def test_saaras_does_not_redirect_uploads(
    respx_mock: MockRouter, use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    target: Final = "https://speech.example.test/new"
    original: Final = respx_mock.post("https://api.sarvam.ai/speech-to-text").respond(307, headers={"location": target})
    redirected: Final = respx_mock.post(target).respond(json={"transcript": "hello"})
    params: Final = {"model": "sarvam/saaras:v4", "file": _AUDIO, "api_key": "<API_KEY>"}
    with pytest.raises((litellm.APIError, litellm.APIConnectionError, litellm.BadRequestError)):
        asyncio.run(litellm.atranscription(**params)) if use_async else litellm.transcription(**params)
    assert original.call_count == 1
    assert not redirected.called
