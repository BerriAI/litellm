from typing import Final

import httpx
import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm.llms.ovhcloud.audio_transcription.transformation import OVHCloudAudioTranscriptionConfig
from litellm.llms.ovhcloud.utils import OVHCloudException
from litellm.types.utils import TranscriptionResponse



class TestOVHCloudDurationFieldMigration:
    """Tests for OVHCloud duration -> seconds field migration."""

    def test_seconds_field_mapped_to_duration(self):
        """New `seconds` field should be normalized to `duration`."""
        from litellm.llms.ovhcloud.audio_transcription.transformation import (
            OVHCloudAudioTranscriptionConfig,
        )
        from unittest.mock import MagicMock

        config = OVHCloudAudioTranscriptionConfig()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "text": "Hello world",
            "seconds": 3.14,
        }

        result = config.transform_audio_transcription_response(mock_response)

        assert result.text == "Hello world"
        assert result._hidden_params["duration"] == 3.14

    def test_legacy_duration_field_still_works(self):
        """Legacy `duration` field should still be accepted."""
        from litellm.llms.ovhcloud.audio_transcription.transformation import (
            OVHCloudAudioTranscriptionConfig,
        )
        from unittest.mock import MagicMock

        config = OVHCloudAudioTranscriptionConfig()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "text": "Hello world",
            "duration": 2.71,
        }

        result = config.transform_audio_transcription_response(mock_response)

        assert result.text == "Hello world"
        assert result._hidden_params["duration"] == 2.71


    def test_seconds_zero_mapped_to_duration(self):
        """seconds=0.0 must not be treated as falsy and lost."""
        from litellm.llms.ovhcloud.audio_transcription.transformation import (
            OVHCloudAudioTranscriptionConfig,
        )
        from unittest.mock import MagicMock

        config = OVHCloudAudioTranscriptionConfig()
        mock_response = MagicMock()
        mock_response.json.return_value = {"text": "silence", "seconds": 0.0}
        result = config.transform_audio_transcription_response(mock_response)
        assert result._hidden_params["duration"] == 0.0        


def _transform(payload: object) -> TranscriptionResponse:
    return OVHCloudAudioTranscriptionConfig().transform_audio_transcription_response(httpx.Response(200, json=payload))


@pytest.mark.parametrize(
    ("payload", "expected_text", "expected_hidden_params"),
    [
        (
            {"text": "hello", "seconds": 3.5, "duration": 9},
            "hello",
            {"text": "hello", "seconds": 3.5, "duration": 3.5},
        ),
        (
            {"transcript": "from transcript", "seconds": None, "duration": 4},
            "from transcript",
            {"transcript": "from transcript", "seconds": None, "duration": 4},
        ),
        ({"language": "en"}, "", {"language": "en"}),
    ],
)
def test_transform_audio_transcription_response_normalizes_text_and_duration(
    payload: dict[str, object], expected_text: str, expected_hidden_params: dict[str, object]
):
    response = _transform(payload)

    assert response.text == expected_text
    assert response._hidden_params == expected_hidden_params


@pytest.mark.parametrize("payload", [7, "spoken secret", [{"text": "spoken secret"}]])
def test_transform_audio_transcription_response_rejects_non_object_bodies(payload: object):
    with pytest.raises(ValidationError) as exc_info:
        _transform(payload)

    assert "spoken secret" not in str(exc_info.value)


def test_transform_audio_transcription_response_keeps_a_non_json_body_out_of_the_error():
    raw_response = httpx.Response(200, text='{"text": "spoken secret')

    with pytest.raises(OVHCloudException, match="non-JSON") as exc_info:
        OVHCloudAudioTranscriptionConfig().transform_audio_transcription_response(raw_response)

    assert "spoken secret" not in str(exc_info.value)


@pytest.mark.parametrize(("diarize", "expected_field"), [(True, "true"), (False, "false"), ("True", "true"), ("FALSE", "false")])
@respx.mock
def test_transcription_sends_diarize_as_a_form_field(diarize: bool | str, expected_field: str):
    route: Final = respx.post("https://ovhcloud.test/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    litellm.transcription(
        model="ovhcloud/whisper-large-v3",
        file=("audio.wav", b"RIFF0000WAVE", "audio/wav"),
        diarize=diarize,
        api_base="https://ovhcloud.test/v1",
        api_key="<API_KEY>",
    )

    body: Final = route.calls.last.request.content.decode("latin-1")
    assert f'name="diarize"\r\n\r\n{expected_field}\r\n' in body


@respx.mock
def test_transcription_omits_diarize_when_the_caller_does_not_set_it():
    route: Final = respx.post("https://ovhcloud.test/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    litellm.transcription(
        model="ovhcloud/whisper-large-v3",
        file=("audio.wav", b"RIFF0000WAVE", "audio/wav"),
        api_base="https://ovhcloud.test/v1",
        api_key="<API_KEY>",
    )

    assert b'name="diarize"' not in route.calls.last.request.content


@respx.mock
def test_transcription_returns_the_speaker_segments_ovhcloud_sends_back():
    speaker_segments: Final = [{"speaker": 0, "text": "hello", "start": 0.0, "end": 1.0}]
    respx.post("https://ovhcloud.test/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello", "diarization": speaker_segments})
    )

    response: Final = litellm.transcription(
        model="ovhcloud/whisper-large-v3",
        file=("audio.wav", b"RIFF0000WAVE", "audio/wav"),
        diarize=True,
        api_base="https://ovhcloud.test/v1",
        api_key="<API_KEY>",
    )

    assert response.model_dump()["diarization"] == speaker_segments


def test_transform_audio_transcription_response_adds_no_diarization_field_when_ovhcloud_sends_none():
    assert "diarization" not in _transform({"text": "hello"}).model_dump()
