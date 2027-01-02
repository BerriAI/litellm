import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.aws_polly.text_to_speech.transformation import AWSPollyTextToSpeechConfig


def test_installed_botocore_signs_the_speech_request() -> None:
    headers, body = AWSPollyTextToSpeechConfig()._sign_polly_request(
        request_body={"Text": "ping", "VoiceId": "Joanna"},
        endpoint_url="https://polly.us-west-2.amazonaws.com/v1/speech",
        litellm_params={
            "aws_access_key_id": "test-key",
            "aws_secret_access_key": "test-secret",
            "aws_region_name": "us-west-2",
        },
    )
    authorization: Final = headers["Authorization"]
    assert "/us-west-2/polly/aws4_request" in authorization
    assert json.loads(body) == {"Text": "ping", "VoiceId": "Joanna"}


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("standard", "standard"),
        ("Long-Form", "long-form"),
        ("aws_polly/generative", "generative"),
        ("aws_polly", "neural"),
        ("unknown", "neural"),
    ],
)
def test_extract_engine_from_model(model: str, expected: str) -> None:
    assert AWSPollyTextToSpeechConfig()._extract_engine_from_model(model) == expected


# Polly's OutputFormat has ogg_opus next to ogg_vorbis (SynthesizeSpeech API reference and the botocore
# polly service model), so OpenAI's "opus" should get the Opus codec, not Vorbis.
@pytest.mark.respx()
def test_opus_response_format_requests_ogg_opus(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    route: Final = respx_mock.post("https://polly.us-east-1.amazonaws.com/v1/speech").mock(
        return_value=httpx.Response(200, content=b"OggS", headers={"content-type": "audio/ogg"})
    )

    _ = litellm.speech(
        model="aws_polly/neural", input="hello", voice="Joanna", response_format="opus", aws_region_name="us-east-1"
    )

    assert json.loads(route.calls.last.request.content)["OutputFormat"] == "ogg_opus"


# Polly's SampleRate doc: "Valid value for ogg_opus is 48000", while ogg_vorbis took 8000 to 48000.
@pytest.mark.respx()
def test_opus_sends_the_only_sample_rate_polly_accepts_for_ogg_opus(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    route: Final = respx_mock.post("https://polly.us-east-1.amazonaws.com/v1/speech").mock(
        return_value=httpx.Response(200, content=b"OggS", headers={"content-type": "audio/ogg"})
    )

    _ = litellm.speech(
        model="aws_polly/neural",
        input="hello",
        voice="Joanna",
        response_format="opus",
        sample_rate="24000",
        aws_region_name="us-east-1",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert (body["OutputFormat"], body["SampleRate"]) == ("ogg_opus", "48000")
