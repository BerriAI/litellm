from typing import Final

import litellm
from litellm.cost.shared.constants import RERANK_CALL_TYPES
from litellm.cost.shared.model_resolution import cost_map_entry_prices_anything
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import LlmProviders, ModelInfo
from litellm.utils import (
    ProviderConfigManager,
    cached_get_model_info_helper,
    provider_matched_runtime_model_cost_registrations,
)


def _rerank_model_info(model: str, custom_llm_provider: str) -> ModelInfo | None:
    try:
        return ModelInfo(
            **cached_get_model_info_helper(
                model=model, custom_llm_provider=custom_llm_provider, preserve_unset_costs=True
            ),
            supported_openai_params=None,
        )
    except Exception:  # noqa: BLE001  # the lookup raises plain Exception for an unmapped model
        return None


def rerank_cost(
    model: str,
    custom_llm_provider: str | None,
    billed_units: RerankBilledUnits | None = None,
    model_info: ModelInfo | None = None,
) -> tuple[float, float]:
    _, provider, _, _ = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
    config: Final = ProviderConfigManager.get_provider_rerank_config(
        model=model,
        api_base=None,
        present_version_params=[],
        provider=LlmProviders(provider),
    )
    return config.calculate_rerank_cost(
        model=model,
        custom_llm_provider=provider,
        billed_units=billed_units,
        model_info=model_info or _rerank_model_info(model, provider),
    )


def has_registered_rerank_price(call_type: str | None, model: str | None, custom_llm_provider: str | None) -> bool:
    if call_type not in RERANK_CALL_TYPES or model is None or custom_llm_provider is None:
        return False
    return any(
        cost_map_entry_prices_anything(entry)
        for _, entry in provider_matched_runtime_model_cost_registrations(model, custom_llm_provider)
    )
