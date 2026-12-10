from typing import Final

import pytest
from pydantic import ValidationError

from litellm.llms.zoom_ai.realtime.byol import zoom_ai_voice_agent_llm

_PROVIDER_KEY: Final = "<OPENAI_API_KEY>"


def test_a_deployment_without_byol_params_uses_the_built_in_llm() -> None:
    assert zoom_ai_voice_agent_llm({"model": "zoom_ai/voice-agent", "api_key": "<ZOOM_AI_API_KEY>"}) is None


def test_byol_params_become_the_think_provider() -> None:
    llm: Final = zoom_ai_voice_agent_llm(
        {"byol_provider": "openai", "byol_model": "gpt-4.1-mini", "byol_api_key": _PROVIDER_KEY}
    )

    assert llm is not None
    assert llm.think_provider() == {
        "type": "openai",
        "model": "gpt-4.1-mini",
        "headers": {"X-Api-Key": _PROVIDER_KEY},
    }


def test_the_provider_key_stays_out_of_the_config_repr() -> None:
    llm: Final = zoom_ai_voice_agent_llm(
        {"byol_provider": "anthropic", "byol_model": "claude-sonnet-5-5", "byol_api_key": _PROVIDER_KEY}
    )

    assert _PROVIDER_KEY not in repr(llm)


def test_an_unsupported_provider_is_refused_without_echoing_the_key() -> None:
    with pytest.raises(ValidationError) as refused:
        zoom_ai_voice_agent_llm({"byol_provider": "gemini", "byol_model": "x", "byol_api_key": _PROVIDER_KEY})

    assert _PROVIDER_KEY not in str(refused.value)


def test_a_partial_byol_config_is_refused() -> None:
    with pytest.raises(ValidationError):
        zoom_ai_voice_agent_llm({"byol_provider": "openai", "byol_model": "gpt-4.1-mini"})
