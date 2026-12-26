from typing import Final

import pytest

import litellm
from litellm.constants import AIRCAPS_DEFAULT_API_BASE
from litellm.llms.aircaps.audio_transcription.transformation import AirCapsAudioTranscriptionConfig
from litellm.utils import ProviderConfigManager


def test_aircaps_models_resolve_to_the_aircaps_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIRCAPS_API_KEY", "test-key")
    monkeypatch.delenv("AIRCAPS_API_BASE", raising=False)

    model, provider, api_key, api_base = litellm.get_llm_provider(model="aircaps/a5s-async-v1")

    assert (model, provider, api_key, api_base) == ("a5s-async-v1", "aircaps", "test-key", AIRCAPS_DEFAULT_API_BASE)


def test_aircaps_transcription_config_is_registered() -> None:
    config: Final = ProviderConfigManager.get_provider_audio_transcription_config(
        model="a5s-async-v1", provider=litellm.LlmProviders.AIRCAPS
    )

    assert isinstance(config, AirCapsAudioTranscriptionConfig)
    assert litellm.AirCapsAudioTranscriptionConfig is AirCapsAudioTranscriptionConfig


def test_every_priced_aircaps_model_is_a_transcription_model(local_model_cost_map: None) -> None:
    aircaps_rows: Final = {
        name: row for name, row in litellm.model_cost.items() if row.get("litellm_provider") == "aircaps"
    }

    assert "aircaps/a5s-async-v1" in aircaps_rows
    assert set(litellm.models_by_provider["aircaps"]) == set(aircaps_rows)
    assert all(row["mode"] == "audio_transcription" for row in aircaps_rows.values())
    assert all(row["input_cost_per_second"] > 0 for row in aircaps_rows.values())
