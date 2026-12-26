"""Unit tests for the Sarvam text-to-speech provider. No network, no API key."""

from __future__ import annotations

import base64

import httpx
import pytest

from litellm.llms.sarvam.text_to_speech.transformation import SarvamTextToSpeechConfig


@pytest.fixture
def config() -> SarvamTextToSpeechConfig:
    return SarvamTextToSpeechConfig()


def test_url_defaults_to_text_to_speech(config):
    assert config.get_complete_url("bulbul:v3", None, {}) == "https://api.sarvam.ai/text-to-speech"


def test_url_respects_a_custom_base(config):
    assert (
        config.get_complete_url("bulbul:v3", "https://api.sarvam.ai/v2", {})
        == "https://api.sarvam.ai/v2/text-to-speech"
    )


def test_url_is_not_duplicated(config):
    base = "https://api.sarvam.ai/text-to-speech"
    assert config.get_complete_url("bulbul:v3", base, {}) == base


def test_uses_the_subscription_key_header(config):
    headers = config.validate_environment({}, "bulbul:v3", api_key="sk_explicit")
    assert headers["api-subscription-key"] == "sk_explicit"
    assert "Authorization" not in headers


def test_missing_key_raises(config, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SARVAM_API_KEY"):
        config.validate_environment({}, "bulbul:v3")


def test_openai_language_maps_to_target_language_code(config):
    voice, mapped = config.map_openai_params("bulbul:v3", {"language": "ta-IN"})
    assert mapped["target_language_code"] == "ta-IN"
    assert voice is None


def test_openai_voice_maps_to_speaker(config):
    voice, _ = config.map_openai_params("bulbul:v3", {}, voice="anushka")
    assert voice == "anushka"


def test_request_body_shape(config):
    request = config.transform_text_to_speech_request(
        "bulbul:v3",
        "வணக்கம்",
        "anushka",
        {"target_language_code": "ta-IN"},
        {},
        {},
    )
    assert request["dict_body"] == {
        "text": "வணக்கம்",
        "model": "bulbul:v3",
        "speaker": "anushka",
        "target_language_code": "ta-IN",
    }


def test_request_uses_default_speaker_and_language(config):
    request = config.transform_text_to_speech_request("bulbul:v3", "hello", None, {}, {}, {})
    assert request["dict_body"]["speaker"] == "meera"
    assert request["dict_body"]["target_language_code"] == "hi-IN"


def test_response_decodes_base64_audio(config):
    audio = base64.b64encode(b"RIFF....WAVE").decode()
    raw = httpx.Response(
        200,
        json={"audios": [audio], "request_id": "req-1"},
        headers={"content-type": "application/json"},
    )
    result = config.transform_text_to_speech_response("bulbul:v3", raw, None)
    assert result.response.content == b"RIFF....WAVE"
