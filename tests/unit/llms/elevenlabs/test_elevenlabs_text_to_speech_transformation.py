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


@pytest.mark.parametrize("stream", [False, True])
def test_speech_sends_zero_retention_as_a_query_parameter(respx_mock: respx.MockRouter, stream: bool) -> None:
    api_base: Final = "https://api.eu.residency.elevenlabs.io"
    route: Final = respx_mock.post(url__regex=rf"{api_base}/v1/text-to-speech/.*").mock(
        return_value=httpx.Response(status_code=200, content=b"audio", headers={"content-type": "audio/mpeg"})
    )

    litellm.speech(
        model="elevenlabs/eleven_multilingual_v2",
        input="hello",
        voice="voice-id",
        api_base=api_base,
        api_key="<API_KEY>",
        stream=stream,
        enable_logging=False,
        extra_body={"enable_logging": True},
    )

    request: Final = route.calls.last.request
    expected_path: Final = "/v1/text-to-speech/voice-id/stream" if stream else "/v1/text-to-speech/voice-id"
    assert request.url == httpx.URL(f"{api_base}{expected_path}?enable_logging=false")
    assert json.loads(request.content) == {"text": "hello", "model_id": "eleven_multilingual_v2"}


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
