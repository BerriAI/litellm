from typing import Final

import litellm
from litellm.types.rerank import RerankBilledUnits, RerankResponse
from litellm.types.utils import LlmProviders, ModelInfo
from litellm.utils import ProviderConfigManager, cached_get_model_info_helper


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


def response_billed_units(completion_response: object) -> RerankBilledUnits | None:
    if not isinstance(completion_response, RerankResponse):
        return None
    billed_units: Final[RerankBilledUnits] = (completion_response.meta or {}).get("billed_units") or {}
    return RerankBilledUnits(
        search_units=billed_units.get("search_units"),
        total_tokens=billed_units.get("total_tokens"),
    )


def billed_search_units(billed_units: RerankBilledUnits) -> int:
    # A missing count is one Cohere request. An explicit zero stays zero.
    search_units: Final[int | None] = billed_units.get("search_units")
    return 1 if search_units is None else search_units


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
