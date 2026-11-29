from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.yoob.audio_transcription.transformation import YoobAudioTranscriptionConfig
from litellm.llms.yoob.common_utils import YoobException

_API_KEY: Final = "yk_test_key"
_URL: Final = "https://tts-api.yoob.com/v1/audio/transcriptions"
_WAV: Final = b"RIFF\x24\x00\x00\x00WAVEfmt "


@pytest.fixture
def yoob_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("YOOB_API_BASE", raising=False)


def test_keeps_supported_and_yoob_params():
    config: Final = YoobAudioTranscriptionConfig()

    params: Final = config.map_openai_params(
        non_default_params={"language": "en", "vocabulary": "Yoob", "emotion": False, "temperature": 0.2},
        optional_params={},
        model="yoob-asr-pro-v1",
        drop_params=False,
    )

    assert params == {"language": "en", "vocabulary": "Yoob", "emotion": False}


def test_builds_the_form_with_yoob_fields():
    config: Final = YoobAudioTranscriptionConfig()

    request: Final = config.transform_audio_transcription_request(
        model="yoob-asr-turbo-v1",
        audio_file=("call.wav", _WAV),
        optional_params={"language": "en", "response_format": "verbose_json", "emotion": False},
        litellm_params={},
    )

    assert request.data == {
        "model": "yoob-asr-turbo-v1",
        "language": "en",
        "response_format": "verbose_json",
        "emotion": "false",
    }
    assert request.files is not None
    assert request.files["file"][0] == "call.wav"


def test_requires_an_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("YOOB_API_KEY", raising=False)

    with pytest.raises(YoobException, match="YOOB_API_KEY"):
        YoobAudioTranscriptionConfig().validate_environment(
            headers={}, model="yoob-asr-pro-v1", messages=[], optional_params={}, litellm_params={}
        )


def test_reads_the_api_base_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("YOOB_API_BASE", "https://example.test/v1/")

    url: Final = YoobAudioTranscriptionConfig().get_complete_url(
        api_base=None, api_key=None, model="yoob-asr-pro-v1", optional_params={}, litellm_params={}
    )

    assert url == "https://example.test/v1/audio/transcriptions"


def test_parses_segments_language_and_duration():
    response: Final = YoobAudioTranscriptionConfig().transform_audio_transcription_response(
        httpx.Response(
            200,
            json={
                "text": "Hello there.",
                "language": "english",
                "duration": 1.5,
                "segments": [{"start": 0.0, "end": 1.5, "text": "Hello there.", "emotion": "happy"}],
            },
        )
    )

    assert response.text == "Hello there."
    assert response["language"] == "english"
    assert response["duration"] == 1.5
    assert response["segments"][0]["emotion"] == "happy"


def test_raises_on_a_json_response_without_text():
    with pytest.raises(YoobException, match="no `text` field"):
        YoobAudioTranscriptionConfig().transform_audio_transcription_response(
            httpx.Response(200, json={"language": "english", "duration": 1.5})
        )


def test_keeps_an_empty_transcript_for_silent_audio():
    response: Final = YoobAudioTranscriptionConfig().transform_audio_transcription_response(
        httpx.Response(200, json={"text": "", "duration": 1.5})
    )

    assert response.text == ""


def test_transcription_calls_the_yoob_endpoint(yoob_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, json={"text": "Hello there.", "language": "english"})
        )

        response: Final = litellm.transcription(
            model="yoob/yoob-asr-pro-v1",
            file=("call.wav", _WAV),
            language="en",
            vocabulary="Yoob",
            api_key=_API_KEY,
        )

        assert response.text == "Hello there."
        request: Final = route.calls[-1].request
        assert request.headers["authorization"] == "Bearer yk_test_key"
        body: Final = request.content
        assert b'name="model"\r\n\r\nyoob-asr-pro-v1' in body
        assert b'name="language"\r\n\r\nen' in body
        assert b'name="vocabulary"\r\n\r\nYoob' in body


@pytest.mark.asyncio
async def test_atranscription_calls_the_yoob_endpoint(yoob_env: None):
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(200, json={"text": "Hi."}))

        response: Final = await litellm.atranscription(
            model="yoob/yoob-asr-turbo-v1", file=("call.wav", _WAV), api_key=_API_KEY
        )

        assert response.text == "Hi."


def test_cost_map_prices_seconds():
    pro: Final = litellm.get_model_info("yoob/yoob-asr-pro-v1")
    turbo: Final = litellm.get_model_info("yoob/yoob-asr-turbo-v1")

    assert pro["input_cost_per_second"] == 8.333e-05
    assert turbo["input_cost_per_second"] == 4.167e-05
    assert pro["mode"] == turbo["mode"] == "audio_transcription"
