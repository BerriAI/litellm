from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import openai
import pytest
import respx

import litellm
from litellm.types.llms.openai import HttpxBinaryResponseContent, OpenAIModerationResponse
from litellm.types.utils import TranscriptionResponse
from tests._support.sdk_blackbox import disable_aiohttp_transport

TEST_API_KEY = "test-audio-mod-key"
FAKE_WAV_BYTES = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
FAKE_MP3_BYTES = b"ID3\x03\x00\x00\x00\x00\x00\x00fake-audio-payload"


def _moderation_payload(*, flagged: bool = False, count: int = 1) -> dict[str, object]:
    result_item = {
        "flagged": flagged,
        "categories": {
            "harassment": flagged,
            "harassment/threatening": False,
            "hate": False,
            "hate/threatening": False,
            "illicit": False,
            "illicit/violent": False,
            "self-harm": False,
            "self-harm/instructions": False,
            "self-harm/intent": False,
            "sexual": False,
            "sexual/minors": False,
            "violence": False,
            "violence/graphic": False,
        },
        "category_scores": {
            "harassment": 0.91 if flagged else 0.01,
            "harassment/threatening": 0.0,
            "hate": 0.0,
            "hate/threatening": 0.0,
            "illicit": 0.0,
            "illicit/violent": 0.0,
            "self-harm": 0.0,
            "self-harm/instructions": 0.0,
            "self-harm/intent": 0.0,
            "sexual": 0.0,
            "sexual/minors": 0.0,
            "violence": 0.0,
            "violence/graphic": 0.0,
        },
    }
    return {
        "id": "modr-sdk-test-1",
        "model": "omni-moderation-latest",
        "results": [dict(result_item) for _ in range(count)],
    }


def test_transcription_sync_sends_multipart_params_and_parses_verbose_json() -> None:
    payload = {
        "task": "transcribe",
        "language": "english",
        "duration": 2.5,
        "text": "Hello from fake whisper.",
        "words": [{"word": "Hello", "start": 0.0, "end": 0.5}],
    }
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json=payload)
        )

        response = litellm.transcription(
            model="whisper-1",
            file=("clip.wav", io.BytesIO(FAKE_WAV_BYTES), "audio/wav"),
            language="en",
            prompt="Technical terms",
            response_format="verbose_json",
            temperature=0,
            timestamp_granularities=["word"],
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "Hello from fake whisper."
    assert response.language == "english"
    assert response.duration == 2.5

    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    raw_body = sent.content
    assert b"clip.wav" in raw_body
    assert b"Technical terms" in raw_body
    assert b"verbose_json" in raw_body
    assert b"word" in raw_body


@pytest.mark.asyncio
async def test_atranscription_accepts_bytes_io_and_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    buf = io.BytesIO(FAKE_WAV_BYTES)
    buf.name = "sample.wav"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "Async transcription text"})
        )

        response = await litellm.atranscription(
            model="whisper-1",
            file=buf,
            language="en",
            response_format="json",
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "Async transcription text"
    assert b"sample.wav" in route.calls[0].request.content


def test_transcription_azure_routes_to_deployment_endpoint() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(
            "https://test-audio.openai.azure.com/openai/deployments/whisper-dep/audio/transcriptions?api-version=2024-06-01"
        ).mock(return_value=httpx.Response(200, json={"text": "Azure whisper output"}))

        response = litellm.transcription(
            model="azure/whisper-dep",
            file=("sample.wav", io.BytesIO(FAKE_WAV_BYTES), "audio/wav"),
            api_key=TEST_API_KEY,
            api_base="https://test-audio.openai.azure.com",
            api_version="2024-06-01",
        )

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "Azure whisper output"
    assert route.calls[0].request.headers["api-key"] == TEST_API_KEY


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, openai.BadRequestError),
        (401, openai.AuthenticationError),
        (429, openai.RateLimitError),
    ],
)
def test_transcription_maps_upstream_errors(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/audio/transcriptions").mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"transcription error {status_code}", "type": "api_error"}},
            )
        )

        with pytest.raises(expected_exc):
            litellm.transcription(
                model="whisper-1",
                file=("clip.wav", io.BytesIO(FAKE_WAV_BYTES), "audio/wav"),
                api_key=TEST_API_KEY,
                max_retries=0,
            )


def test_speech_sync_sends_voice_format_speed_and_returns_binary_content(tmp_path: Path) -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/audio/speech").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "audio/mpeg"},
                content=FAKE_MP3_BYTES,
            )
        )

        response = litellm.speech(
            model="tts-1",
            input="Welcome to LiteLLM",
            voice="alloy",
            response_format="mp3",
            speed=1,
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, HttpxBinaryResponseContent)
    assert response.content == FAKE_MP3_BYTES
    output_file = tmp_path / "speech.mp3"
    response.stream_to_file(output_file)
    assert output_file.read_bytes() == FAKE_MP3_BYTES

    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(sent.content)
    assert body == {
        "model": "tts-1",
        "input": "Welcome to LiteLLM",
        "voice": "alloy",
        "response_format": "mp3",
        "speed": 1,
    }


@pytest.mark.asyncio
async def test_aspeech_returns_binary_content_and_iter_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/audio/speech").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "audio/wav"},
                content=FAKE_WAV_BYTES,
            )
        )

        response = await litellm.aspeech(
            model="gpt-4o-mini-tts",
            input="Speak clearly",
            voice="coral",
            response_format="wav",
            instructions="Speak calmly",
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, HttpxBinaryResponseContent)
    assert b"".join(response.iter_bytes()) == FAKE_WAV_BYTES
    body = json.loads(route.calls[0].request.content)
    assert body["voice"] == "coral"
    assert body["response_format"] == "wav"
    assert body["instructions"] == "Speak calmly"


def test_speech_maps_upstream_auth_error() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/audio/speech").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": "bad key", "type": "authentication_error"}},
            )
        )

        with pytest.raises(openai.AuthenticationError):
            litellm.speech(
                model="tts-1",
                input="Hello",
                voice="alloy",
                api_key=TEST_API_KEY,
                max_retries=0,
            )


def test_moderation_sync_single_and_list_input() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/moderations").mock(
            side_effect=[
                httpx.Response(200, json=_moderation_payload(flagged=False, count=1)),
                httpx.Response(200, json=_moderation_payload(flagged=True, count=2)),
            ]
        )

        single = litellm.moderation(
            input="Friendly greeting",
            model="omni-moderation-latest",
            api_key=TEST_API_KEY,
        )
        batch = litellm.moderation(
            input=["first item", "second item"],  # pyright: ignore[reportArgumentType]  # OpenAI moderations accepts list[str] at runtime
            api_key=TEST_API_KEY,
        )

    assert isinstance(single, OpenAIModerationResponse)
    assert single.id == "modr-sdk-test-1"
    assert single.results[0].flagged is False

    assert isinstance(batch, OpenAIModerationResponse)
    assert len(batch.results) == 2
    assert batch.results[0].flagged is True

    first_body = json.loads(route.calls[0].request.content)
    assert first_body == {"input": "Friendly greeting", "model": "omni-moderation-latest"}
    second_body = json.loads(route.calls[1].request.content)
    assert second_body["input"] == ["first item", "second item"]


@pytest.mark.asyncio
async def test_amoderation_returns_parsed_moderation_response(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/moderations").mock(
            return_value=httpx.Response(200, json=_moderation_payload(flagged=True, count=1))
        )

        response = await litellm.amoderation(
            input="Check this message",
            model="omni-moderation-latest",
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, OpenAIModerationResponse)
    assert response.results[0].flagged is True
    assert json.loads(route.calls[0].request.content) == {
        "input": "Check this message",
        "model": "omni-moderation-latest",
    }


def test_moderation_raises_on_upstream_error() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/moderations").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": "unauthorized", "type": "authentication_error"}},
            )
        )

        with pytest.raises(openai.AuthenticationError):
            litellm.moderation(
                input="Hello",
                model="omni-moderation-latest",
                api_key=TEST_API_KEY,
                max_retries=0,
            )
