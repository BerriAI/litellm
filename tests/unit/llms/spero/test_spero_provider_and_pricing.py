import json
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.llms.spero.audio_transcription.transformation import (
    SperoAudioTranscriptionConfig,
)
from litellm.llms.spero.text_to_speech.transformation import SperoTextToSpeechConfig
from litellm.types.utils import LlmProviders, TranscriptionResponse
from litellm.utils import ProviderConfigManager

_REPO_ROOT: Final = Path(__file__).resolve().parents[4]
_COST_MAP_PATH: Final = _REPO_ROOT / "model_prices_and_context_window.json"
_BACKUP_COST_MAP_PATH: Final = _REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json"


def test_spero_provider_enum_and_configs_registered() -> None:
    assert LlmProviders.SPERO == "spero"
    assert LlmProviders.SPERO.value == "spero"

    tts_config: Final = ProviderConfigManager.get_provider_text_to_speech_config(
        model="spero-v1",
        provider=LlmProviders.SPERO,
    )
    stt_config: Final = ProviderConfigManager.get_provider_audio_transcription_config(
        model="odesa-1-pro",
        provider=LlmProviders.SPERO,
    )

    assert isinstance(tts_config, SperoTextToSpeechConfig)
    assert isinstance(stt_config, SperoAudioTranscriptionConfig)


@pytest.mark.parametrize(
    ("full_model", "expected_model"),
    [
        ("spero/spero-v1", "spero-v1"),
        ("spero/odesa-1-pro", "odesa-1-pro"),
        ("spero/odesa-1-fast", "odesa-1-fast"),
        ("spero/odesa-1-mini", "odesa-1-mini"),
    ],
)
def test_get_llm_provider_resolves_spero_models(
    monkeypatch: pytest.MonkeyPatch,
    full_model: str,
    expected_model: str,
) -> None:
    monkeypatch.setenv("SPERO_API_KEY", "spero-test-env-key")
    monkeypatch.delenv("SPERO_API_BASE", raising=False)

    model, provider, api_key, api_base = litellm.get_llm_provider(model=full_model)

    assert model == expected_model
    assert provider == "spero"
    assert api_key == "spero-test-env-key"
    assert api_base == "https://api.spero.audio/v1"


def test_get_llm_provider_honors_explicit_spero_api_base_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPERO_API_KEY", "spero-test-env-key")
    monkeypatch.setenv("SPERO_API_BASE", "https://env.spero.example/v1")

    model, provider, api_key, api_base = litellm.get_llm_provider(
        model="spero-v1",
        custom_llm_provider="spero",
        api_key="spero-explicit-key",
        api_base="https://custom.spero.example/v1",
    )

    assert model == "spero-v1"
    assert provider == "spero"
    assert api_key == "spero-explicit-key"
    assert api_base == "https://custom.spero.example/v1"


def test_get_supported_openai_params_for_spero_transcription() -> None:
    params: Final = litellm.get_supported_openai_params(
        model="spero/odesa-1-pro",
        request_type="transcription",
    )
    assert params == ["language", "prompt", "response_format", "temperature", "stream"]


def test_validate_environment_checks_spero_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPERO_API_KEY", raising=False)
    missing: Final = litellm.validate_environment(model="spero/spero-v1")
    assert missing["keys_in_environment"] is False
    assert "SPERO_API_KEY" in missing["missing_keys"]

    monkeypatch.setenv("SPERO_API_KEY", "spero-test-env-key")
    present: Final = litellm.validate_environment(model="spero/spero-v1")
    assert present["keys_in_environment"] is True
    assert present["missing_keys"] == []


def test_model_cost_map_contains_spero_pricing_and_matches_backup() -> None:
    cost_map: Final = json.loads(_COST_MAP_PATH.read_text(encoding="utf-8"))
    backup_map: Final = json.loads(_BACKUP_COST_MAP_PATH.read_text(encoding="utf-8"))

    expected_models: Final = {
        "spero/spero-v1": ("audio_speech", "input_cost_per_character", 0.00002),
        "spero/odesa-1-pro": ("audio_transcription", "input_cost_per_second", 0.000025),
        "spero/odesa-1-fast": ("audio_transcription", "input_cost_per_second", 0.000015),
        "spero/odesa-1-mini": ("audio_transcription", "input_cost_per_second", 0.00001),
    }

    for model_key, (mode, rate_key, expected_rate) in expected_models.items():
        assert model_key in cost_map
        assert cost_map[model_key] == backup_map[model_key]
        entry = cost_map[model_key]
        assert entry["litellm_provider"] == "spero"
        assert entry["mode"] == mode
        assert entry[rate_key] == pytest.approx(expected_rate)
        assert model_key in litellm.spero_models


def test_spero_speech_completion_cost_bills_per_character() -> None:
    prompt_text: Final = "Hello from Spero TTS."
    cost: Final = litellm.completion_cost(
        model="spero/spero-v1",
        prompt=prompt_text,
        call_type="speech",
    )
    assert cost == pytest.approx(len(prompt_text) * 0.00002)


@pytest.mark.parametrize(
    ("model", "rate_per_second"),
    [
        ("spero/odesa-1-pro", 0.000025),
        ("spero/odesa-1-fast", 0.000015),
        ("spero/odesa-1-mini", 0.00001),
    ],
)
def test_spero_transcription_completion_cost_bills_per_second(
    model: str,
    rate_per_second: float,
) -> None:
    response: Final = TranscriptionResponse(text="Hello world", duration=12.5)
    response.set_audio_transcription_duration(12.5)

    cost: Final = litellm.completion_cost(
        model=model,
        completion_response=response,
        call_type="transcription",
    )
    assert cost == pytest.approx(12.5 * rate_per_second)
