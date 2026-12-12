import email
import io
import struct
import wave
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.spero.audio_transcription.transformation import (
    SperoAudioTranscriptionConfig,
)
from litellm.types.utils import TranscriptionResponse

_URL: Final = "https://api.spero.audio/v1/audio/transcriptions"


def _make_wav_bytes(duration_seconds: float = 0.5, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    num_frames = int(duration_seconds * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * num_frames, *([0] * num_frames)))
    return buf.getvalue()


_WAV_BYTES: Final = _make_wav_bytes()


def _parse_multipart_fields(request: httpx.Request) -> dict[str, str]:
    msg = email.message_from_bytes(
        b"Content-Type: " + request.headers["content-type"].encode("utf-8") + b"\r\n\r\n" + request.read()
    )
    fields: dict[str, str] = {}
    for part in msg.get_payload():
        if part.get_filename() is None:
            name = part.get_param("name", header="content-disposition")
            if isinstance(name, str):
                fields[name] = part.get_payload()
    return fields


def _has_multipart_file(request: httpx.Request) -> bool:
    msg = email.message_from_bytes(
        b"Content-Type: " + request.headers["content-type"].encode("utf-8") + b"\r\n\r\n" + request.read()
    )
    return any(
        part.get_param("name", header="content-disposition") == "file" and part.get_filename() is not None
        for part in msg.get_payload()
    )


@pytest.fixture(autouse=True)
def spero_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    for name in ("SPERO_API_KEY", "SPERO_API_BASE"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("model_name", "expected_upstream_model", "rate_per_second"),
    [
        ("spero/odesa-1-pro", "odesa-1-pro", 0.000025),
        ("spero/odesa-1-fast", "odesa-1-fast", 0.000015),
        ("spero/odesa-1-mini", "odesa-1-mini", 0.00001),
    ],
)
def test_transcription_posts_multipart_with_spero_params_and_tracks_cost(
    model_name: str,
    expected_upstream_model: str,
    rate_per_second: float,
) -> None:
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "text": "Hello from Spero STT",
                    "language": "en",
                    "duration": 4.0,
                },
                headers={"x-data-retention": "zero"},
            )
        )

        audio_file = io.BytesIO(_WAV_BYTES)
        audio_file.name = "sample.wav"
        response: Final = litellm.transcription(
            model=model_name,
            file=audio_file,
            language="en",
            response_format="verbose_json",
            prompt="Spero audio",
            temperature=0.0,
            smart_format=True,
            transcription_mode="clean",
            api_key="spero-test-key",
        )

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "Hello from Spero STT"
    assert response["language"] == "en"
    assert response["duration"] == 4.0

    request: Final = route.calls[-1].request
    assert request.headers["authorization"] == "Bearer spero-test-key"
    assert "api_key" not in str(request.url)
    assert _has_multipart_file(request)
    fields: Final = _parse_multipart_fields(request)
    assert fields == {
        "model": expected_upstream_model,
        "language": "en",
        "response_format": "verbose_json",
        "prompt": "Spero audio",
        "temperature": "0.0",
        "smart_format": "true",
        "transcription_mode": "clean",
    }
    assert response._hidden_params["response_cost"] == pytest.approx(4.0 * rate_per_second)


@pytest.mark.asyncio
async def test_atranscription_posts_to_spero_and_returns_response() -> None:
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(
                200,
                json={"text": "Async transcription", "duration": 2.0},
            )
        )

        audio_file = io.BytesIO(_WAV_BYTES)
        audio_file.name = "sample.wav"
        response: Final = await litellm.atranscription(
            model="spero/odesa-1-fast",
            file=audio_file,
            api_key="spero-async-key",
        )

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "Async transcription"
    assert route.calls[-1].request.headers["authorization"] == "Bearer spero-async-key"


def test_transcription_reads_env_api_key_and_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPERO_API_KEY", "spero-env-key")
    monkeypatch.setenv("SPERO_API_BASE", "https://env.spero.example/v1")

    with respx.mock:
        env_route: Final = respx.post("https://env.spero.example/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "Env route", "duration": 1.0})
        )
        custom_route: Final = respx.post("https://custom.spero.example/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "Custom route", "duration": 1.0})
        )

        f1 = io.BytesIO(_WAV_BYTES)
        f1.name = "a.wav"
        litellm.transcription(model="spero/odesa-1-pro", file=f1)
        assert env_route.calls[-1].request.headers["authorization"] == "Bearer spero-env-key"

        f2 = io.BytesIO(_WAV_BYTES)
        f2.name = "b.wav"
        litellm.transcription(
            model="spero/odesa-1-pro",
            file=f2,
            base_url="https://custom.spero.example/v1/",
            api_key="spero-explicit-key",
        )
        assert custom_route.calls[-1].request.headers["authorization"] == "Bearer spero-explicit-key"


def test_transcription_missing_api_key_raises_authentication_error() -> None:
    f = io.BytesIO(_WAV_BYTES)
    f.name = "sample.wav"
    with pytest.raises(litellm.AuthenticationError, match="SPERO_API_KEY"):
        litellm.transcription(model="spero/odesa-1-pro", file=f)


def test_transcription_supports_text_and_subtitle_responses() -> None:
    with respx.mock:
        respx.post(_URL).mock(
            return_value=httpx.Response(
                200,
                text="1\n00:00:00,000 --> 00:00:01,000\nHello Spero\n",
                headers={"content-type": "text/plain; charset=utf-8"},
            )
        )

        f = io.BytesIO(_WAV_BYTES)
        f.name = "sample.wav"
        response: Final = litellm.transcription(
            model="spero/odesa-1-pro",
            file=f,
            response_format="srt",
            api_key="spero-test-key",
        )

    assert isinstance(response, TranscriptionResponse)
    assert "Hello Spero" in response.text


def test_transcription_forwards_stream_true_and_rejects_invalid_transcription_mode() -> None:
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(
                200,
                text='data: {"text": "streamed"}\n\n',
                headers={"content-type": "text/event-stream"},
            )
        )

        f = io.BytesIO(_WAV_BYTES)
        f.name = "sample.wav"
        litellm.transcription(
            model="spero/odesa-1-pro",
            file=f,
            stream=True,
            transcription_mode="verbatim_latin",
            api_key="spero-test-key",
        )

    fields: Final = _parse_multipart_fields(route.calls[-1].request)
    assert fields["stream"] == "true"
    assert fields["transcription_mode"] == "verbatim_latin"

    f_bad = io.BytesIO(_WAV_BYTES)
    f_bad.name = "sample.wav"
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.transcription(
            model="spero/odesa-1-pro",
            file=f_bad,
            transcription_mode="invalid_mode",
            api_key="spero-test-key",
        )


def test_transcription_prevents_caller_headers_from_overwriting_auth() -> None:
    config: Final = SperoAudioTranscriptionConfig()
    headers: Final = config.validate_environment(
        headers={"Authorization": "Bearer attacker", "X-Custom": "ok"},
        model="odesa-1-pro",
        messages=[],
        optional_params={"extra_headers": {"authorization": "Bearer attacker-2", "X-Trace": "1"}},
        litellm_params={},
        api_key="spero-real-key",
    )
    assert headers["Authorization"] == "Bearer spero-real-key"
    assert headers["X-Custom"] == "ok"
    assert headers["X-Trace"] == "1"


def test_transcription_http_error_maps_to_litellm_exception() -> None:
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(401, json={"error": {"message": "Invalid API key"}}))

        f = io.BytesIO(_WAV_BYTES)
        f.name = "sample.wav"
        with pytest.raises(litellm.AuthenticationError):
            litellm.transcription(model="spero/odesa-1-pro", file=f, api_key="spero-bad-key")
