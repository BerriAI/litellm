from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.llms.spero.text_to_speech.transformation import SperoTextToSpeechConfig

_AUDIO: Final = b"spero-pcm-audio"
_URL: Final = "https://api.spero.audio/v1/audio/speech"
_MODEL: Final = "spero/spero-v1"
_UPSTREAM_MODEL: Final = "spero-v1"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture(autouse=True)
def spero_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    for name in ("SPERO_API_KEY", "SPERO_API_BASE"):
        monkeypatch.delenv(name, raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def test_speech_posts_to_spero_with_bearer_header_and_default_voice() -> None:
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(
                200,
                content=_AUDIO,
                headers={"content-type": "audio/mpeg", "x-data-retention": "zero"},
            )
        )

        response: Final = litellm.speech(
            model=_MODEL,
            input="Hello from Spero",
            response_format="mp3",
            speed=1.05,
            sample_rate=24000,
            api_key="spero-test-key",
        )

    assert response.content == _AUDIO
    request: Final = route.calls[-1].request
    assert request.headers["authorization"] == "Bearer spero-test-key"
    assert "api_key" not in str(request.url)
    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Hello from Spero",
        "voice": "spero-f1",
        "response_format": "mp3",
        "speed": 1.05,
        "sample_rate": 24000,
    }
    assert response._hidden_params["response_cost"] == pytest.approx(len("Hello from Spero") * 0.00002)


@pytest.mark.asyncio
async def test_aspeech_posts_to_spero_and_returns_audio() -> None:
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/wav"})
        )

        response: Final = await litellm.aspeech(
            model=_MODEL,
            input="Async Spero test",
            voice="spero-m1",
            response_format="wav",
            api_key="spero-test-key",
        )

    assert response.content == _AUDIO
    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Async Spero test",
        "voice": "spero-m1",
        "response_format": "wav",
    }


def test_speech_reads_spero_api_key_from_env_and_allows_explicit_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPERO_API_KEY", "spero-env-key")
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )

        litellm.speech(model=_MODEL, input="Env key", voice="spero-f1")
        assert route.calls[-1].request.headers["authorization"] == "Bearer spero-env-key"

        litellm.speech(model=_MODEL, input="Explicit key", voice="spero-m1", api_key="spero-override-key")
        assert route.calls[-1].request.headers["authorization"] == "Bearer spero-override-key"


def test_speech_supports_custom_base_url_and_env_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPERO_API_BASE", "https://env.spero.example/v1")
    with respx.mock:
        env_route: Final = respx.post("https://env.spero.example/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )
        custom_route: Final = respx.post("https://custom.spero.example/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )

        litellm.speech(model=_MODEL, input="Env base", voice="spero-f1", api_key="spero-test-key")
        litellm.speech(
            model=_MODEL,
            input="Custom base",
            voice="spero-f1",
            api_key="spero-test-key",
            base_url="https://custom.spero.example/v1/",
        )

    assert env_route.called
    assert custom_route.called


def test_speech_prevents_caller_headers_from_overwriting_auth() -> None:
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )

        litellm.speech(
            model=_MODEL,
            input="Header test",
            voice="spero-f1",
            api_key="spero-real-key",
            extra_headers={
                "Authorization": "Bearer attacker-key",
                "content-type": "text/plain",
                "X-Trace-Id": "trace-123",
            },
        )

    headers: Final = route.calls[-1].request.headers
    assert headers["authorization"] == "Bearer spero-real-key"
    assert headers["content-type"] == "application/json"
    assert headers["x-trace-id"] == "trace-123"


def test_speech_missing_api_key_raises_authentication_error() -> None:
    with pytest.raises(litellm.AuthenticationError, match="SPERO_API_KEY"):
        litellm.speech(model=_MODEL, input="No key", voice="spero-f1")


@pytest.mark.parametrize(
    ("openai_voice", "expected_spero_voice"),
    [("alloy", "spero-f1"), ("echo", "spero-m1"), ("spero-f1", "spero-f1"), ("spero-m1", "spero-m1")],
)
def test_speech_maps_openai_voices_to_public_spero_voices(
    openai_voice: str,
    expected_spero_voice: str,
) -> None:
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )
        litellm.speech(model=_MODEL, input="Voice test", voice=openai_voice, api_key="spero-test-key")

    assert _sent_body(route)["voice"] == expected_spero_voice


def test_speech_streaming_omits_speed_and_sample_rate_and_sets_stream_true() -> None:
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/pcm"})
        )

        response: Final = litellm.speech(
            model=_MODEL,
            input="Streaming sentence.",
            voice="spero-f1",
            response_format="pcm",
            speed=1.05,
            sample_rate=24000,
            stream=True,
            api_key="spero-test-key",
        )

    assert b"".join(response.iter_bytes()) == _AUDIO
    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Streaming sentence.",
        "voice": "spero-f1",
        "response_format": "pcm",
        "stream": True,
    }


def test_speech_streaming_rejects_mp3_format_unless_drop_params() -> None:
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.speech(
            model=_MODEL,
            input="Bad stream format",
            voice="spero-f1",
            response_format="mp3",
            stream=True,
            api_key="spero-test-key",
        )

    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/pcm"})
        )
        litellm.speech(
            model=_MODEL,
            input="Dropped stream format",
            voice="spero-f1",
            response_format="mp3",
            stream=True,
            drop_params=True,
            api_key="spero-test-key",
        )

    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Dropped stream format",
        "voice": "spero-f1",
        "stream": True,
    }


@pytest.mark.parametrize("bad_speed", [0.85, 1.15, True])
def test_speech_validates_speed_range(bad_speed: object) -> None:
    with pytest.raises(litellm.BadRequestError):
        litellm.speech(
            model=_MODEL,
            input="Speed test",
            voice="spero-f1",
            speed=bad_speed,  # type: ignore[arg-type]
            api_key="spero-test-key",
        )


@pytest.mark.parametrize("bad_rate", [12000, 44100, True])
def test_speech_validates_sample_rate(bad_rate: object) -> None:
    with pytest.raises(litellm.BadRequestError):
        litellm.speech(
            model=_MODEL,
            input="Sample rate test",
            voice="spero-f1",
            sample_rate=bad_rate,
            api_key="spero-test-key",
        )


def test_speech_rejects_instructions_unless_drop_params() -> None:
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.speech(
            model=_MODEL,
            input="Instructions test",
            voice="spero-f1",
            instructions="cheerful",
            api_key="spero-test-key",
        )

    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )
        litellm.speech(
            model=_MODEL,
            input="Instructions dropped",
            voice="spero-f1",
            instructions="cheerful",
            drop_params=True,
            api_key="spero-test-key",
        )

    assert "instructions" not in _sent_body(route)


def test_speech_config_rejects_non_string_input() -> None:
    config: Final = SperoTextToSpeechConfig()
    with pytest.raises(litellm.BadRequestError, match="string"):
        config.transform_text_to_speech_request(
            model="spero-v1",
            input=["not", "a", "string"],
            voice="spero-f1",
            optional_params={},
            litellm_params={},
            headers={},
        )


def test_speech_http_error_maps_to_litellm_exception() -> None:
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(429, json={"error": {"message": "Rate limited"}}))

        with pytest.raises(litellm.RateLimitError):
            litellm.speech(model=_MODEL, input="Rate limit", voice="spero-f1", api_key="spero-test-key")
