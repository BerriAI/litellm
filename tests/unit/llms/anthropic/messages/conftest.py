from collections.abc import Iterator
from typing import Final

import pytest

import litellm
from tests.unit.proxy.proxy_auth_state import proxy_auth_state  # noqa: F401  # fixtures


WITHOUT_LOW_TIERS_MODEL: Final = "reasoner-without-low-tiers"
WITHOUT_MINIMAL_MODEL: Final = "reasoner-without-minimal"


def _reasoner_refusing(
    model: str, model_cost_key: str, provider: str, refused_efforts: frozenset[str]
) -> Iterator[str]:
    litellm.model_cost[model_cost_key] = {
        "litellm_provider": provider,
        "mode": "responses",
        "supports_reasoning": True,
        **{
            f"supports_{effort}_reasoning_effort": effort not in refused_efforts
            for effort in ("none", "minimal", "low")
        },
    }
    litellm.get_model_info.cache_clear()
    try:
        yield f"{provider}/{model}"
    finally:
        litellm.model_cost.pop(model_cost_key, None)
        litellm.get_model_info.cache_clear()


@pytest.fixture
def openai_model_without_low_tiers(local_model_cost_map: None) -> Iterator[str]:
    yield from _reasoner_refusing(
        WITHOUT_LOW_TIERS_MODEL, WITHOUT_LOW_TIERS_MODEL, "openai", frozenset({"none", "minimal", "low"})
    )


@pytest.fixture
def azure_model_without_low_tiers(local_model_cost_map: None) -> Iterator[str]:
    yield from _reasoner_refusing(
        WITHOUT_LOW_TIERS_MODEL, f"azure/{WITHOUT_LOW_TIERS_MODEL}", "azure", frozenset({"none", "minimal", "low"})
    )


@pytest.fixture
def azure_model_without_minimal(local_model_cost_map: None) -> Iterator[str]:
    yield from _reasoner_refusing(
        WITHOUT_MINIMAL_MODEL, f"azure/{WITHOUT_MINIMAL_MODEL}", "azure", frozenset({"none", "minimal"})
    )
