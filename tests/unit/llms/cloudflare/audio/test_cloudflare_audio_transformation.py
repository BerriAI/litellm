import base64
from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm

_ACCOUNT: Final = "acct123"
_BASE: Final = f"https://api.cloudflare.com/client/v4/accounts/{_ACCOUNT}/ai/run"
_STT_MODEL: Final = "cloudflare/@cf/openai/whisper-large-v3-turbo"
_STT_URL: Final = f"{_BASE}/@cf/openai/whisper-large-v3-turbo"
_TTS_MODEL: Final = "cloudflare/@cf/deepgram/aura-1"
_TTS_URL: Final = f"{_BASE}/@cf/deepgram/aura-1"
_AUDIO: Final = b"RIFF" + b"\x00" * 64
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture(autouse=True)
def cloudflare_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", _ACCOUNT)
    monkeypatch.delenv("CLOUDFLARE_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def test_transcription_posts_base64_audio_to_the_workers_ai_run_endpoint():
    with respx.mock:
        route: Final = respx.post(_STT_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {
                        "text": "hello world",
                        "word_count": 2,
                        "segments": [{"start": 0.0, "end": 1.5, "text": "hello world"}],
                        "transcription_info": {"language": "en"},
                    },
                },
            )
        )

        response: Final = litellm.transcription(
            model=_STT_MODEL,
            file=("audio.wav", _AUDIO, "audio/wav"),
            language="en",
            prompt="names to expect",
            api_key="test-key",
        )

    assert response.text == "hello world"
    assert response["language"] == "en"
    assert response["segments"][0]["text"] == "hello world"
    request: Final = route.calls[-1].request
    assert request.headers["authorization"] == "Bearer test-key"
    assert _sent_body(route) == {
        "audio": base64.b64encode(_AUDIO).decode(),
        "language": "en",
        "initial_prompt": "names to expect",
    }


@pytest.mark.asyncio
async def test_atranscription_posts_to_workers_ai():
    with respx.mock:
        route: Final = respx.post(_STT_URL).mock(
            return_value=httpx.Response(200, json={"success": True, "result": {"text": "async hello"}})
        )

        response: Final = await litellm.atranscription(
            model=_STT_MODEL,
            file=("audio.wav", _AUDIO, "audio/wav"),
            api_key="test-key",
        )

    assert response.text == "async hello"
    assert route.called


def test_transcription_reads_the_cloudflare_key_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "env-key")
    with respx.mock:
        route: Final = respx.post(_STT_URL).mock(return_value=httpx.Response(200, json={"result": {"text": "hello"}}))

        litellm.transcription(model=_STT_MODEL, file=("audio.wav", _AUDIO, "audio/wav"))

    assert route.calls[-1].request.headers["authorization"] == "Bearer env-key"


def test_transcription_returns_the_vtt_document_when_asked_for_it():
    with respx.mock:
        respx.post(_STT_URL).mock(
            return_value=httpx.Response(
                200,
                json={"result": {"text": "hello", "vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\nhello\n"}},
            )
        )

        response: Final = litellm.transcription(
            model=_STT_MODEL,
            file=("audio.wav", _AUDIO, "audio/wav"),
            response_format="vtt",
            api_key="test-key",
        )

    assert response.text.startswith("WEBVTT")


def test_speech_posts_text_to_the_workers_ai_run_endpoint_and_returns_audio():
    with respx.mock:
        route: Final = respx.post(_TTS_URL).mock(
            return_value=httpx.Response(200, content=b"mp3-bytes", headers={"content-type": "audio/mpeg"})
        )

        response: Final = litellm.speech(
            model=_TTS_MODEL,
            input="Hello world",
            voice="asteria",
            api_key="test-key",
        )

    assert response.content == b"mp3-bytes"
    assert route.calls[-1].request.headers["authorization"] == "Bearer test-key"
    assert _sent_body(route) == {"text": "Hello world", "speaker": "asteria"}


@pytest.mark.asyncio
async def test_aspeech_posts_to_workers_ai():
    with respx.mock:
        route: Final = respx.post(_TTS_URL).mock(
            return_value=httpx.Response(200, content=b"mp3-bytes", headers={"content-type": "audio/mpeg"})
        )

        response: Final = await litellm.aspeech(
            model=_TTS_MODEL,
            input="Hello world",
            api_key="test-key",
        )

    assert response.content == b"mp3-bytes"
    assert _sent_body(route) == {"text": "Hello world"}


def test_speech_decodes_the_base64_audio_melotts_returns():
    audio: Final = b"melotts-mp3"
    with respx.mock:
        route: Final = respx.post(f"{_BASE}/@cf/myshell-ai/melotts").mock(
            return_value=httpx.Response(
                200,
                json={"success": True, "result": {"audio": base64.b64encode(audio).decode()}},
            )
        )

        response: Final = litellm.speech(
            model="cloudflare/@cf/myshell-ai/melotts",
            input="Hello world",
            voice="en",
            api_key="test-key",
        )

    assert response.content == audio
    assert _sent_body(route) == {"prompt": "Hello world", "lang": "en"}


def test_speech_posts_to_the_deployment_api_base():
    with respx.mock:
        route: Final = respx.post("https://gateway.example/client/v4/accounts/acct123/ai/run/@cf/deepgram/aura-1").mock(
            return_value=httpx.Response(200, content=b"mp3-bytes")
        )

        litellm.speech(
            model=_TTS_MODEL,
            input="Hello world",
            api_key="test-key",
            api_base="https://gateway.example/client/v4/accounts/acct123/ai/v1",
        )

    assert route.called
