"""
Tests for IBM WatsonX Audio Transcription.

Validates the WatsonX transcription response transformation.
"""

import traceback
from typing import Final
from unittest.mock import MagicMock
from urllib.parse import parse_qs

import httpx
import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm.llms.watsonx.audio_transcription.transformation import (
    IBMWatsonXAudioTranscriptionConfig,
)
from litellm.types.utils import TranscriptionResponse
from litellm.llms.watsonx.common_utils import iam_token_cache


class TestWatsonXAudioTranscription:
    def test_transform_audio_transcription_response_removes_model_field(self):
        """
        Test that transform_audio_transcription_response removes the 'model' field
        from WatsonX response before creating TranscriptionResponse.

        This test ensures that when WatsonX returns a response with a 'model' field,
        it is removed before creating the TranscriptionResponse object, since
        TranscriptionResponse doesn't accept a 'model' parameter.
        """
        handler = IBMWatsonXAudioTranscriptionConfig()

        # Mock response with 'model' field (as WatsonX may return)
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "text": "Hello, this is a test transcription.",
            "model": "whisper-large-v3-turbo",  # This field should be removed
            "duration": 5.5,
        }
        mock_response.text = '{"text": "Hello, this is a test transcription.", "model": "whisper-large-v3-turbo", "duration": 5.5}'

        # This should not raise a TypeError - model field should be removed
        result = handler.transform_audio_transcription_response(mock_response)

        # Verify the result is a TranscriptionResponse
        assert isinstance(result, TranscriptionResponse)

        # Verify the text is correct
        assert result.text == "Hello, this is a test transcription."

        # Verify duration is set via dictionary assignment
        assert result["duration"] == 5.5

        # Verify the model field is NOT in the serialized result
        # Check via model_dump() or dict() to ensure it's not in the output
        try:
            result_dict = result.model_dump()
        except AttributeError:
            # Fallback for pydantic v1
            result_dict = result.dict()

        # The 'model' field should not be in the result
        assert "model" not in result_dict, "Model field should be removed from response"

    def test_transform_audio_transcription_response_without_model_field(self):
        """
        Test that transform_audio_transcription_response works correctly
        when WatsonX response doesn't include a 'model' field.
        """
        handler = IBMWatsonXAudioTranscriptionConfig()

        # Mock response without 'model' field
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "text": "Hello, this is a test transcription.",
            "duration": 5.5,
        }
        mock_response.text = (
            '{"text": "Hello, this is a test transcription.", "duration": 5.5}'
        )

        result = handler.transform_audio_transcription_response(mock_response)

        # Verify the result is a TranscriptionResponse
        assert isinstance(result, TranscriptionResponse)

        # Verify the text is correct
        assert result.text == "Hello, this is a test transcription."

        # Verify duration is set via dictionary assignment
        assert result["duration"] == 5.5


def _transform_transcription_response(payload: object) -> TranscriptionResponse:
    return IBMWatsonXAudioTranscriptionConfig().transform_audio_transcription_response(
        httpx.Response(200, json=payload)
    )


@pytest.mark.parametrize(
    ("payload", "expected_extras"),
    [
        ({"text": "hello"}, {}),
        ({"text": "hello", "model": "whisper-large-v3-turbo"}, {}),
        (
            {"text": "hello", "duration": 1.5, "language": "en", "task": "transcribe"},
            {"duration": 1.5, "language": "en", "task": "transcribe"},
        ),
        (
            {"text": "hello", "segments": [{"id": 0, "text": "hello"}], "words": None},
            {"segments": [{"id": 0, "text": "hello"}], "words": None},
        ),
    ],
)
def test_transform_audio_transcription_response_copies_every_field_except_model(
    payload: dict[str, object], expected_extras: dict[str, object]
) -> None:
    response = _transform_transcription_response(payload)

    assert response.text == "hello"
    assert not hasattr(response, "model")
    assert {key: response[key] for key in expected_extras} == expected_extras


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "sensitive"},
        {"duration": 2.0, "segments": [{"text": "sensitive"}]},
        {"text": None, "usage": None, "note": "sensitive"},
    ],
)
def test_transform_audio_transcription_response_without_text_or_usage_keeps_the_body_out_of_the_error(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="Invalid response format") as exc_info:
        _transform_transcription_response(payload)

    assert "sensitive" not in "".join(traceback.format_exception(exc_info.value))


@pytest.mark.parametrize("payload", [["not", "an", "object"], "plain text", 7, True])
def test_transform_audio_transcription_response_rejects_non_object_bodies_without_echoing_them(
    payload: object,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        _transform_transcription_response(payload)

    assert "input_value" not in str(exc_info.value)


def test_transform_audio_transcription_response_keeps_a_non_json_body_out_of_the_error() -> None:
    raw_response = httpx.Response(200, text='{"text": "sensitive')

    with pytest.raises(ValueError, match="Error transforming response to json") as exc_info:
        IBMWatsonXAudioTranscriptionConfig().transform_audio_transcription_response(raw_response)

    assert "sensitive" not in str(exc_info.value)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(
    ("api_key", "expected_authorization"),
    (("deployment-apikey", "Bearer iam-for-deployment-apikey"), (None, "Bearer env-token")),
    ids=("own api key over env token", "env token fallback"),
)
def test_audio_transcription_authenticates_with_its_own_api_key_over_the_env_token(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, api_key: str | None, expected_authorization: str
):
    for env_name in ("WATSONX_ZENAPIKEY", "WATSONX_APIKEY", "WATSONX_API_KEY", "WX_API_KEY", "WATSONX_IAM_URL"):
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv("WATSONX_TOKEN", "env-token")
    iam_token_cache.flush_cache()
    respx_mock.post("https://iam.cloud.ibm.com/identity/token").mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={"access_token": f"iam-for-{parse_qs(request.content.decode())['apikey'][0]}", "expires_in": 3600},
        )
    )

    headers: Final = IBMWatsonXAudioTranscriptionConfig().validate_environment(
        headers={}, model="ibm/model", messages=[], optional_params={}, litellm_params={}, api_key=api_key
    )

    assert headers["Authorization"] == expected_authorization


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("credentials_param", ("watsonx_credentials", "wx_credentials"))
def test_audio_transcription_runs_on_the_calls_own_watsonx_credentials(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, credentials_param: str
):
    for env_name in ("WATSONX_ZENAPIKEY", "WATSONX_TOKEN", "WATSONX_API_KEY", "WX_API_KEY", "WATSONX_IAM_URL"):
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv("WATSONX_APIKEY", "host-apikey")
    monkeypatch.setenv("WATSONX_URL", "https://wx.example")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    iam_token_cache.flush_cache()
    respx_mock.post("https://iam.cloud.ibm.com/identity/token").mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={"access_token": f"iam-for-{parse_qs(request.content.decode())['apikey'][0]}", "expires_in": 3600},
        )
    )
    host: Final = respx_mock.route(host="wx.example").mock(return_value=httpx.Response(200, json={"text": "hi"}))
    caller: Final = respx_mock.route(host="caller.example").mock(return_value=httpx.Response(200, json={"text": "hi"}))

    litellm.transcription(
        model="watsonx/whisper-large-v3-turbo",
        file=("hi.wav", b"RIFF0000WAVEfmt ", "audio/wav"),
        project_id="project",
        **{credentials_param: {"url": "https://caller.example", "apikey": "caller-apikey"}},
    )

    assert caller.calls.last.request.headers["authorization"] == "Bearer iam-for-caller-apikey"
    assert host.call_count == 0
