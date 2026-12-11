from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm

_AUDIO: Final = b"openrouter-pcm-audio"
_URL: Final = "https://openrouter.ai/api/v1/audio/speech"
_MODEL: Final = "openrouter/google/gemini-3.1-flash-tts-preview"
_UPSTREAM_MODEL: Final = "google/gemini-3.1-flash-tts-preview"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture(autouse=True)
def openrouter_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    for name in ("OPENROUTER_API_KEY", "OR_API_KEY", "OPENROUTER_API_BASE"):
        monkeypatch.delenv(name, raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def test_speech_posts_the_openai_shaped_request_to_openrouter_and_returns_its_audio():
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/pcm"})
        )

        response: Final = litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            response_format="wav",
            speed=1.25,
            instructions="say it cheerfully",
            api_key="sk-or-deployment",
        )

    assert response.content == _AUDIO
    assert route.calls[-1].request.headers["authorization"] == "Bearer sk-or-deployment"
    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Hello world",
        "voice": "Kore",
        "response_format": "wav",
        "speed": 1.25,
        "instructions": "say it cheerfully",
    }


@pytest.mark.asyncio
async def test_aspeech_posts_to_openrouter_and_returns_its_audio():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        response: Final = await litellm.aspeech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="sk-or-deployment",
        )

    assert response.content == _AUDIO
    assert _sent_body(route) == {"model": _UPSTREAM_MODEL, "input": "Hello world", "voice": "Kore"}


@pytest.mark.parametrize("env_var", ["OPENROUTER_API_KEY", "OR_API_KEY"])
def test_speech_reads_the_openrouter_key_from_the_environment(monkeypatch: pytest.MonkeyPatch, env_var: str):
    monkeypatch.setenv(env_var, "sk-or-from-env")
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore")

    assert route.calls[-1].request.headers["authorization"] == "Bearer sk-or-from-env"


def test_speech_sends_the_deployment_key_over_the_environment_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-from-env")
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore", api_key="sk-or-deployment")

    assert route.calls[-1].request.headers["authorization"] == "Bearer sk-or-deployment"


def test_speech_posts_to_the_deployment_api_base():
    with respx.mock:
        route: Final = respx.post("https://gateway.example/api/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=_AUDIO)
        )

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="sk-or-deployment",
            api_base="https://gateway.example/api/v1/",
        )

    assert route.called


def test_speech_posts_to_the_openrouter_api_base_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_BASE", "https://env-gateway.example/api/v1")
    with respx.mock:
        route: Final = respx.post("https://env-gateway.example/api/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=_AUDIO)
        )

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore", api_key="sk-or-deployment")

    assert route.called


def test_speech_leaves_voice_out_for_models_that_need_none():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", api_key="sk-or-deployment")

    assert _sent_body(route) == {"model": _UPSTREAM_MODEL, "input": "Hello world"}


def test_speech_rejects_a_structured_voice_before_calling_openrouter():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(litellm.BadRequestError, match="voice"):
            litellm.speech(
                model=_MODEL,
                input="Hello world",
                voice={"voice_id": "Kore"},
                api_key="sk-or-deployment",
            )

    assert not route.called


def test_speech_drops_a_structured_voice_when_the_deployment_drops_params():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice={"voice_id": "Kore"},
            api_key="sk-or-deployment",
            drop_params=True,
        )

    assert _sent_body(route) == {"model": _UPSTREAM_MODEL, "input": "Hello world"}


def test_speech_without_any_openrouter_key_fails_before_calling_openrouter():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(litellm.AuthenticationError, match="OPENROUTER_API_KEY"):
            litellm.speech(model=_MODEL, input="Hello world", voice="Kore")

    assert not route.called


@pytest.mark.parametrize(
    ("status_code", "exception_class"),
    [(400, litellm.BadRequestError), (401, litellm.AuthenticationError), (429, litellm.RateLimitError)],
)
def test_speech_maps_openrouter_errors_to_litellm_exceptions(
    status_code: int, exception_class: type[Exception]
):
    error_body: Final = {"error": {"code": status_code, "message": "voice Nope is not available"}}
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(status_code, json=error_body))

        with pytest.raises(exception_class, match="voice Nope is not available"):
            litellm.speech(model=_MODEL, input="Hello world", voice="Nope", api_key="sk-or-deployment", num_retries=0)
