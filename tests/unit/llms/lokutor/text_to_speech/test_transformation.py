from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm

_AUDIO: Final = b"ID3lokutor-audio"
_API_KEY: Final = "<LOKUTOR_API_KEY>"
_URL: Final = "https://api.lokutor.com/v1/audio/speech"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture
def lokutor_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("LOKUTOR_API_KEY", raising=False)
    monkeypatch.delenv("LOKUTOR_API_BASE", raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


async def _speech_hello(is_async: bool) -> object:
    if is_async:
        return await litellm.aspeech(model="lokutor/tts-1", input="Hello", voice="alloy", api_key=_API_KEY)
    return litellm.speech(model="lokutor/tts-1", input="Hello", voice="alloy", api_key=_API_KEY)


@pytest.mark.parametrize("response_format", ["mp3", "opus", "wav", "pcm"])
def test_speech_sends_the_openai_request_to_lokutor(lokutor_env: None, response_format: str):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        response: Final = litellm.speech(
            model="lokutor/tts-1",
            input="Hello",
            voice="alloy",
            response_format=response_format,
            speed=1.25,
            instructions="whisper it",
            api_key=_API_KEY,
        )

        assert response.content == _AUDIO
        assert route.calls[-1].request.headers["authorization"] == f"Bearer {_API_KEY}"
        assert _sent_body(route) == {
            "model": "tts-1",
            "input": "Hello",
            "voice": "alloy",
            "response_format": response_format,
            "speed": 1.25,
        }


@pytest.mark.asyncio
async def test_aspeech_sends_the_openai_request_to_lokutor(lokutor_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        response: Final = await litellm.aspeech(model="lokutor/default", input="Hello", voice="F1", api_key=_API_KEY)

        assert response.content == _AUDIO
        assert _sent_body(route) == {"model": "default", "input": "Hello", "voice": "F1"}


@pytest.mark.parametrize(
    ("env_base", "api_base", "url"),
    [
        ("https://lokutor.example.test/v1", None, "https://lokutor.example.test/v1/audio/speech"),
        (
            "https://lokutor.example.test/v1",
            "https://other.example.test/v1/",
            "https://other.example.test/v1/audio/speech",
        ),
    ],
)
def test_speech_reads_the_key_and_base_from_the_environment_unless_passed(
    lokutor_env: None, monkeypatch: pytest.MonkeyPatch, env_base: str, api_base: str | None, url: str
):
    monkeypatch.setenv("LOKUTOR_API_KEY", _API_KEY)
    monkeypatch.setenv("LOKUTOR_API_BASE", env_base)
    with respx.mock:
        route: Final = respx.post(url).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model="lokutor/tts-1", input="Hello", voice="alloy", api_base=api_base)

        assert route.calls[-1].request.headers["authorization"] == f"Bearer {_API_KEY}"


def test_speech_without_a_key_answers_401_before_calling_lokutor(lokutor_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(litellm.AuthenticationError, match="LOKUTOR_API_KEY") as excinfo:
            litellm.speech(model="lokutor/tts-1", input="Hello", voice="alloy")

        assert excinfo.value.status_code == 401
        assert not route.called


@pytest.mark.parametrize("response_format", ["aac", "flac", "MP3", ["mp3"]])
def test_speech_rejects_formats_lokutor_does_not_return(lokutor_env: None, response_format: object):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(litellm.UnsupportedParamsError, match="mp3, opus, wav, pcm") as excinfo:
            litellm.speech(
                model="lokutor/tts-1", input="Hello", voice="alloy", response_format=response_format, api_key=_API_KEY
            )

        assert excinfo.value.status_code == 400
        assert not route.called


def test_speech_drops_an_unsupported_format_when_drop_params_is_set(lokutor_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model="lokutor/tts-1",
            input="Hello",
            voice="alloy",
            response_format="flac",
            speed=0.75,
            drop_params=True,
            api_key=_API_KEY,
        )

        assert _sent_body(route) == {"model": "tts-1", "input": "Hello", "voice": "alloy", "speed": 0.75}


@pytest.mark.parametrize("voice", [None, " ", {"id": "F1"}])
def test_speech_without_a_voice_name_answers_400_before_calling_lokutor(lokutor_env: None, voice: object):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(litellm.BadRequestError, match="voice") as excinfo:
            litellm.speech(model="lokutor/tts-1", input="Hello", voice=voice, api_key=_API_KEY)

        assert excinfo.value.status_code == 400
        assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("status_code", "error"),
    [(401, litellm.AuthenticationError), (400, litellm.BadRequestError), (429, litellm.RateLimitError)],
)
async def test_speech_raises_the_litellm_error_for_a_lokutor_rejection(
    lokutor_env: None, is_async: bool, status_code: int, error: type[Exception]
):
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(status_code, json={"error": "rejected by lokutor"}))

        with pytest.raises(error, match="rejected by lokutor") as excinfo:
            await _speech_hello(is_async)

        assert getattr(excinfo.value, "status_code", None) == status_code


@pytest.mark.parametrize("model", ["lokutor/tts-1", "lokutor/default"])
def test_speech_bills_every_input_character_at_the_lokutor_price(
    lokutor_env: None, local_model_cost_map: None, model: str
):
    spoken_text: Final = "Hello.   Hola, ¿qué tal?"
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        response: Final = litellm.speech(model=model, input=spoken_text, voice="alloy", api_key=_API_KEY)

        price_per_character: Final = litellm.model_cost[model]["input_cost_per_character"]
        assert price_per_character > 0
        assert response._hidden_params["response_cost"] == pytest.approx(len(spoken_text) * price_per_character)
