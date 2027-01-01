import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.elevenlabs.text_to_speech.transformation import (
    ElevenLabsTextToSpeechConfig,
)


def test_should_encode_elevenlabs_voice_id_path_segment():
    config = ElevenLabsTextToSpeechConfig()

    url = config.get_complete_url(
        model="elevenlabs/tts",
        api_base="https://api.elevenlabs.io",
        litellm_params={
            config.ELEVENLABS_VOICE_ID_KEY: "voice/../../models?x=1#frag",
        },
    )

    assert url == "https://api.elevenlabs.io/v1/text-to-speech/voice%2F..%2F..%2Fmodels%3Fx%3D1%23frag"


def test_should_reject_dot_segment_elevenlabs_voice_id():
    config = ElevenLabsTextToSpeechConfig()

    with pytest.raises(ValueError, match="voice_id cannot be a dot path segment"):
        config.get_complete_url(
            model="elevenlabs/tts",
            api_base="https://api.elevenlabs.io",
            litellm_params={config.ELEVENLABS_VOICE_ID_KEY: ".."},
        )


def test_speech_keeps_an_internal_prefixed_kwarg_out_of_the_elevenlabs_request(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12346"
    mock_route: Final = respx_mock.post(url__regex=rf"{api_base}/v1/text-to-speech/.*").mock(
        return_value=httpx.Response(status_code=200, content=b"audio", headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model="elevenlabs/eleven_multilingual_v2",
        input="hi",
        voice="21m00Tcm4TlvDq8ikWAM",
        api_base=api_base,
        api_key="fake_elevenlabs_api_key",
        _litellm_undeclared_sentinel="internal",
    )

    assert mock_route.called
    sent: Final = json.loads(respx_mock.calls[0].request.content)
    assert "_litellm_undeclared_sentinel" not in sent, sent
    assert sent["text"] == "hi"


def test_speech_sends_the_elevenlabs_key_and_never_the_openai_key_to_elevenlabs(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", "openai-only-value")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "elevenlabs-only-value")
    api_base: Final = "http://localhost:12346"
    route: Final = respx_mock.post(url__regex=rf"{api_base}/v1/text-to-speech/.*").mock(
        return_value=httpx.Response(status_code=200, content=b"audio", headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model="elevenlabs/eleven_multilingual_v2", input="hi", voice="21m00Tcm4TlvDq8ikWAM", api_base=api_base
    )

    assert [call.request.headers.get_list("xi-api-key") for call in route.calls] == [["elevenlabs-only-value"]]


def test_speech_to_elevenlabs_fails_before_sending_when_only_the_openai_key_is_set(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", "openai-only-value")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    route: Final = respx_mock.route().mock(return_value=httpx.Response(status_code=200, content=b"audio"))

    with pytest.raises(Exception, match="ElevenLabs API key is required"):
        litellm.speech(
            model="elevenlabs/eleven_multilingual_v2",
            input="hi",
            voice="21m00Tcm4TlvDq8ikWAM",
            api_base="http://localhost:12346",
        )

    assert route.call_count == 0


@pytest.mark.parametrize(
    ("stream", "expected_path"),
    [
        (True, "/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM/stream"),
        (False, "/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM"),
    ],
)
def test_speech_calls_the_elevenlabs_streaming_endpoint_only_when_stream_is_requested(
    respx_mock: respx.MockRouter, stream: bool, expected_path: str
) -> None:
    api_base: Final = "http://localhost:12346"
    respx_mock.post(url__regex=rf"{api_base}/v1/text-to-speech/.*").mock(
        return_value=httpx.Response(status_code=200, content=b"audio", headers={"content-type": "audio/mpeg"})
    )

    response: Final = litellm.speech(
        model="elevenlabs/eleven_flash_v2_5",
        input="hi",
        voice="21m00Tcm4TlvDq8ikWAM",
        api_base=api_base,
        api_key="fake_elevenlabs_api_key",
        response_format="mp3",
        stream=stream,
    )

    assert response.read() == b"audio"
    sent_url: Final = respx_mock.calls[0].request.url
    assert sent_url.path == expected_path
    assert sent_url.params["output_format"] == "mp3_44100_128"


@pytest.mark.parametrize(
    ("response_format", "expected_output_format"),
    [("wav", "wav_24000"), ("pcm", "pcm_24000")],
)
def test_speech_maps_wav_and_pcm_to_elevenlabs_output_formats(
    respx_mock: respx.MockRouter,
    response_format: str,
    expected_output_format: str,
) -> None:
    api_base: Final = "http://localhost:12346"
    mock_route: Final = respx_mock.post(url__regex=rf"{api_base}/v1/text-to-speech/.*").mock(
        return_value=httpx.Response(status_code=200, content=b"audio", headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model="elevenlabs/eleven_multilingual_v2",
        input="hi",
        voice="21m00Tcm4TlvDq8ikWAM",
        response_format=response_format,
        api_base=api_base,
        api_key="fake_elevenlabs_api_key",
    )

    assert mock_route.called
    request_url: Final = httpx.URL(str(respx_mock.calls[0].request.url))
    assert request_url.params["output_format"] == expected_output_format


def test_voice_mappings_avoid_retiring_dec31_default_ids() -> None:
    config = ElevenLabsTextToSpeechConfig()

    assert config._extract_voice_id("lily") == "OZ0L6eISlOejga3XjDFt"
    assert config._extract_voice_id("sage") == "gOupLcAkjEnguROwi4oS"
    assert "EXAVITQu4vr4xnSDxMaL" not in config.VOICE_MAPPINGS.values()
    assert "CwhRBWXzGAHq8TQ4Fs17" not in config.VOICE_MAPPINGS.values()
