from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.llms.yoob.common_utils import YoobException
from litellm.llms.yoob.text_to_speech.transformation import YoobTextToSpeechConfig

_AUDIO: Final = b"ID3yoob-audio"
_API_KEY: Final = "yk_test_key"
_URL: Final = "https://tts-api.yoob.com/v1/audio/speech"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture
def yoob_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("YOOB_API_BASE", raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def test_passes_voice_ids_through_and_defaults_the_voice():
    config: Final = YoobTextToSpeechConfig()

    assert config.map_openai_params(model="yoob-tts-1", optional_params={}, voice=" w7 ")[0] == "w7"
    assert config.map_openai_params(model="yoob-tts-1", optional_params={}, voice=None)[0] == "w1243"
    assert config.map_openai_params(model="yoob-tts-1", optional_params={}, voice={"voice_id": "w9"})[0] == "w9"


def test_keeps_speed_instructions_and_format():
    config: Final = YoobTextToSpeechConfig()

    _, params = config.map_openai_params(
        model="yoob-tts-1",
        optional_params={"speed": 1.1, "instructions": "warm", "response_format": "wav"},
        voice="w1243",
    )

    assert params == {"speed": 1.1, "instructions": "warm", "response_format": "wav"}


def test_rejects_unknown_formats_unless_drop_params():
    config: Final = YoobTextToSpeechConfig()

    with pytest.raises(litellm.UnsupportedParamsError, match="response_format='ulaw'"):
        config.map_openai_params(model="yoob-tts-1", optional_params={"response_format": "ulaw"}, voice="w1243")

    _, params = config.map_openai_params(
        model="yoob-tts-1", optional_params={"response_format": "ulaw"}, voice="w1243", drop_params=True
    )
    assert "response_format" not in params


def test_forwards_yoob_request_fields():
    config: Final = YoobTextToSpeechConfig()

    _, params = config.map_openai_params(
        model="yoob-tts-1",
        optional_params={},
        voice="w1243",
        kwargs={"quality": "fast", "extra_body": {"seed": 7}, "unrelated": 1},
    )

    assert params == {"quality": "fast", "seed": 7}


def test_requires_an_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("YOOB_API_KEY", raising=False)

    with pytest.raises(litellm.AuthenticationError, match="YOOB_API_KEY"):
        YoobTextToSpeechConfig().validate_environment(headers={}, model="yoob-tts-1", api_key=None)


def test_reads_the_api_key_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("YOOB_API_KEY", "yk_from_env")

    headers: Final = YoobTextToSpeechConfig().validate_environment(headers={}, model="yoob-tts-1")

    assert headers["Authorization"] == "Bearer yk_from_env"


@pytest.mark.parametrize("api_base", [None, "https://tts-api.yoob.com/v1", "https://tts-api.yoob.com/v1/"])
def test_builds_the_speech_url(api_base: str | None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("YOOB_API_BASE", raising=False)

    assert YoobTextToSpeechConfig().get_complete_url(model="yoob-tts-1", api_base=api_base, litellm_params={}) == _URL


def test_maps_upstream_failures_to_a_yoob_exception():
    error: Final = YoobTextToSpeechConfig().get_error_class("nope", 429, {})

    assert isinstance(error, YoobException)
    assert error.status_code == 429


def test_speech_calls_the_yoob_endpoint(yoob_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )

        response: Final = litellm.speech(
            model="yoob/yoob-tts-1",
            input="[laughing] Hello!",
            voice="w1243",
            instructions="warm",
            api_key=_API_KEY,
        )

        assert response.content == _AUDIO
        assert route.calls[-1].request.headers["authorization"] == "Bearer yk_test_key"
        assert _sent_body(route) == {
            "model": "yoob-tts-1",
            "voice": "w1243",
            "input": "[laughing] Hello!",
            "response_format": "mp3",
            "instructions": "warm",
        }


def test_speech_forwards_quality(yoob_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model="yoob/yoob-tts-1", input="Hi", voice="w7", response_format="wav", quality="fast", api_key=_API_KEY
        )

        body: Final = _sent_body(route)
        assert body["quality"] == "fast"
        assert body["response_format"] == "wav"


def test_speech_raises_on_errors(yoob_env: None):
    with respx.mock:
        respx.post(_URL).mock(
            return_value=httpx.Response(401, json={"error": {"message": "Invalid API key", "code": "invalid_api_key"}})
        )

        with pytest.raises(Exception, match="Invalid API key"):
            litellm.speech(model="yoob/yoob-tts-1", input="Hi", voice="w7", api_key="bad")


@pytest.mark.asyncio
async def test_aspeech_calls_the_yoob_endpoint(yoob_env: None):
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        response: Final = await litellm.aspeech(model="yoob/yoob-tts-1", input="Hi", voice="w7", api_key=_API_KEY)

        assert response.content == _AUDIO


def test_cost_map_prices_characters():
    info: Final = litellm.get_model_info("yoob/yoob-tts-1")

    assert info["input_cost_per_character"] == 2e-05
    assert info["mode"] == "audio_speech"
