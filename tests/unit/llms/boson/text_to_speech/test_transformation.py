from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm

_KEY: Final = "boson-unit-test"
_URL: Final = "https://api.boson.ai/v1/audio/speech"
_AUDIO: Final = b"ID3 audio bytes"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture
def boson_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("BOSON_API_KEY", _KEY)
    monkeypatch.delenv("BOSON_API_BASE", raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def test_speech_sends_an_openai_shaped_request_with_the_env_key(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/wav"})
        )

        response: Final = litellm.speech(
            model="boson/higgs-tts-3.1", input="Hello there", voice="louise", response_format="wav"
        )

    assert response.content == _AUDIO
    assert route.calls[-1].request.headers["authorization"] == f"Bearer {_KEY}"
    assert _sent_body(route) == {
        "model": "higgs-tts-3.1",
        "input": "Hello there",
        "voice": "louise",
        "response_format": "wav",
    }


@pytest.mark.asyncio
async def test_aspeech_sends_the_same_request(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        response: Final = await litellm.aspeech(model="boson/higgs-tts-3", input="Hello there", voice="louise")

    assert response.content == _AUDIO
    assert _sent_body(route) == {"model": "higgs-tts-3", "input": "Hello there", "voice": "louise"}


def test_speech_forwards_boson_fields_from_kwargs_and_extra_body(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model="boson/higgs-tts-3.1",
            input="LiteLLM costs 5 dollars",
            ref_audio="https://example.com/reference.wav",
            ref_text="A short reference clip.",
            normalize=False,
            pronunciation_dictionary=[{"text": "LiteLLM", "pronunciation": "lite L L M"}],
            extra_body={"language": "eng"},
        )

    assert _sent_body(route) == {
        "model": "higgs-tts-3.1",
        "input": "LiteLLM costs 5 dollars",
        "ref_audio": "https://example.com/reference.wav",
        "ref_text": "A short reference clip.",
        "normalize": False,
        "pronunciation_dictionary": [{"text": "LiteLLM", "pronunciation": "lite L L M"}],
        "language": "eng",
    }


def test_speech_sends_the_id_of_a_voice_object(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model="boson/higgs-tts-3.1", input="Hello", voice={"id": "voice_custom"})

    assert _sent_body(route)["voice"] == "voice_custom"


def test_speech_honors_the_api_base_env(boson_env: None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BOSON_API_BASE", "https://boson-gateway.example/v1/")
    with respx.mock:
        route: Final = respx.post("https://boson-gateway.example/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=_AUDIO)
        )

        litellm.speech(model="boson/higgs-tts-3.1", input="Hello", voice="louise")

    assert route.called


@pytest.mark.parametrize(("param", "value"), [("speed", 1.5), ("instructions", "Speak slowly")])
def test_speech_rejects_openai_params_boson_cannot_honor(boson_env: None, param: str, value: object):
    with respx.mock(assert_all_called=False) as mock:
        route: Final = mock.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))
        with pytest.raises(litellm.UnsupportedParamsError, match=param):
            litellm.speech(model="boson/higgs-tts-3.1", input="Hello", voice="louise", **{param: value})

    assert not route.called


def test_speech_drops_unsupported_params_when_asked(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model="boson/higgs-tts-3.1", input="Hello", voice="louise", speed=1.5, drop_params=True)

    assert "speed" not in _sent_body(route)


def test_speech_accepts_the_default_speed(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model="boson/higgs-tts-3.1", input="Hello", voice="louise", speed=1.0)

    assert "speed" not in _sent_body(route)


def test_speech_without_a_key_fails_before_calling_boson(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("BOSON_API_KEY", raising=False)
    with respx.mock(assert_all_called=False) as mock:
        route: Final = mock.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))
        with pytest.raises(litellm.AuthenticationError):
            litellm.speech(model="boson/higgs-tts-3.1", input="Hello", voice="louise")
    assert not route.called


def test_speech_surfaces_a_boson_error_status(boson_env: None):
    with respx.mock:
        respx.post(_URL).mock(
            return_value=httpx.Response(
                400, json={"error": {"type": "invalid_request_error", "code": "input_too_long", "message": "too long"}}
            )
        )
        with pytest.raises(litellm.BadRequestError) as raised:
            litellm.speech(model="boson/higgs-tts-3.1", input="Hello", voice="louise")

    assert raised.value.status_code == 400
    assert "input_too_long" in raised.value.message


@pytest.mark.parametrize(
    ("text", "characters"),
    [("Hi, there", 9), ("<|emotion:elation|>Hi, there", 9), ("a < b | c > d", 13), ("你好 吗", 4)],
)
def test_speech_bills_the_text_as_sent_without_control_tags(
    boson_env: None, monkeypatch: pytest.MonkeyPatch, text: str, characters: int
):
    monkeypatch.setitem(
        litellm.model_cost,
        "boson/higgs-tts-3.1",
        {"litellm_provider": "boson", "mode": "audio_speech", "input_cost_per_character": 0.001},
    )
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))
        speech: Final = litellm.speech(model="boson/higgs-tts-3.1", input=text, voice="louise")

    assert litellm.completion_cost(
        completion_response=speech, model="boson/higgs-tts-3.1", prompt=text, call_type="speech"
    ) == pytest.approx(characters * 0.001)
