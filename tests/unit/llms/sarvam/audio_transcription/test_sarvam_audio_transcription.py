"""Unit tests for the Sarvam speech-to-text provider. No network, no API key."""

from __future__ import annotations

import httpx
import pytest

from litellm.llms.sarvam.audio_transcription.transformation import (
    SarvamAudioTranscriptionConfig,
    SarvamAudioTranscriptionError,
)


@pytest.fixture
def config() -> SarvamAudioTranscriptionConfig:
    return SarvamAudioTranscriptionConfig()


def test_url_defaults_to_speech_to_text(config):
    assert config.get_complete_url(None, None, "saaras:v4", {}, {}) == "https://api.sarvam.ai/speech-to-text"


def test_url_respects_a_custom_base(config):
    assert (
        config.get_complete_url("https://api.sarvam.ai/v2", None, "saaras:v4", {}, {})
        == "https://api.sarvam.ai/v2/speech-to-text"
    )


def test_url_is_not_duplicated_when_it_already_points_at_the_endpoint(config):
    base = "https://api.sarvam.ai/speech-to-text"
    assert config.get_complete_url(base, None, "saaras:v4", {}, {}) == base


def test_uses_the_subscription_key_header(config, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "sk_from_env")
    headers = config.validate_environment({}, "saaras:v4", [], {}, {})
    assert headers["api-subscription-key"] == "sk_from_env"
    assert "Authorization" not in headers


def test_missing_key_raises(config, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SARVAM_API_KEY"):
        config.validate_environment({}, "saaras:v4", [], {}, {})


def test_request_sends_model_and_language(config):
    request = config.transform_audio_transcription_request(
        "saaras:v4",
        b"RIFF....WAVE",
        {"language_code": "hi-IN"},
        {},
    )
    assert request.data == {"model": "saaras:v4", "language_code": "hi-IN"}
    assert request.files is not None and "file" in request.files


def test_request_omits_language_when_absent(config):
    request = config.transform_audio_transcription_request("saaras:v4", b"RIFF", {}, {})
    assert request.data == {"model": "saaras:v4"}


def test_response_maps_transcript_to_text(config):
    raw = httpx.Response(
        200,
        json={"transcript": "नमस्ते", "language_code": "hi-IN", "request_id": "req-1"},
        headers={"content-type": "application/json"},
    )
    response = config.transform_audio_transcription_response(raw)
    assert response.text == "नमस्ते"
    assert response._hidden_params["language"] == "hi-IN"
    assert response._hidden_params["request_id"] == "req-1"


def test_response_falls_back_to_raw_text_for_non_json(config):
    raw = httpx.Response(200, text="plain body", headers={"content-type": "text/plain"})
    assert config.transform_audio_transcription_response(raw).text == "plain body"


def test_openai_language_maps_to_language_code(config):
    mapped = config.map_openai_params({"language": "ta-IN"}, {}, "saaras:v4", False)
    assert mapped == {"language_code": "ta-IN"}


def test_error_class_carries_the_status_code(config):
    error = config.get_error_class("boom", 429, {})
    assert isinstance(error, SarvamAudioTranscriptionError)
    assert error.status_code == 429
