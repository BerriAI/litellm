"""
Regression tests for issue #56740.

OVHcloud documents `diarize` on /v1/audio/transcriptions, but the OVHcloud transcription
config only forwarded the OpenAI optional params, so `diarize` was dropped without an error.
"""

from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.ovhcloud.audio_transcription.transformation import OVHCloudAudioTranscriptionConfig


def _form_fields(content: bytes) -> dict[str, str]:
    fields: Final[dict[str, str]] = {}
    for part in content.decode("latin-1").split("\r\n--"):
        if 'name="' not in part:
            continue
        name = part.split('name="', 1)[1].split('"', 1)[0]
        fields[name] = part.split("\r\n\r\n", 1)[1].rsplit("\r\n", 1)[0]
    return fields


@pytest.mark.parametrize(
    ("diarize", "expected_field"),
    [(True, "true"), (False, "false"), ("True", "true"), ("FALSE", "false")],
)
@respx.mock
def test_transcription_sends_diarize_as_a_form_field(diarize: bool | str, expected_field: str) -> None:
    route: Final = respx.post("https://ovhcloud.test/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    litellm.transcription(
        model="ovhcloud/whisper-large-v3",
        file=("audio.wav", b"RIFF0000WAVE", "audio/wav"),
        diarize=diarize,
        api_base="https://ovhcloud.test/v1",
        api_key="test-key",
    )

    fields = _form_fields(route.calls.last.request.content)
    assert fields["model"] == "whisper-large-v3"
    assert fields["diarize"] == expected_field


@respx.mock
def test_transcription_omits_diarize_when_the_caller_does_not_set_it() -> None:
    route: Final = respx.post("https://ovhcloud.test/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    litellm.transcription(
        model="ovhcloud/whisper-large-v3",
        file=("audio.wav", b"RIFF0000WAVE", "audio/wav"),
        language="en",
        api_base="https://ovhcloud.test/v1",
        api_key="test-key",
    )

    fields = _form_fields(route.calls.last.request.content)
    assert "diarize" not in fields
    assert fields["language"] == "en"


def test_map_openai_params_keeps_diarize_and_the_openai_params() -> None:
    mapped = OVHCloudAudioTranscriptionConfig().map_openai_params(
        {"diarize": True, "language": "fr", "unknown_param": 1}, {}, "whisper-large-v3", False
    )

    assert mapped == {"diarize": True, "language": "fr"}
