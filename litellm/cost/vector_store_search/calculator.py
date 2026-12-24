from typing import Final

import litellm
from litellm import verbose_logger
from litellm.cost.shared.rust_routes import rust_vector_store_search_cost
from litellm.types.utils import LlmProviders
from litellm.types.vector_stores import VectorStoreSearchResponse
from litellm.utils import ProviderConfigManager


def vector_store_search_cost(
    model: str | None,
    custom_llm_provider: str,
    response: VectorStoreSearchResponse,
) -> tuple[float, float]:
    resolved: Final = litellm.get_llm_provider(model=model) if model is not None and "/" in model else None
    api_type: Final = resolved[0] if resolved is not None else None
    provider: Final = resolved[1] if resolved is not None else custom_llm_provider or "openai"
    config: Final = ProviderConfigManager.get_provider_vector_stores_config(
        provider=LlmProviders(provider),
        api_type=api_type,
    )
    if config is None:
        verbose_logger.debug("Vector store search is not supported for %s", provider)
        return 0.0, 0.0
    if provider == LlmProviders.VERTEX_AI.value and api_type == "search_api":
        # the one store with a price, a cost map row the Rust cost core reads
        rust_cost: Final = rust_vector_store_search_cost("vertex_ai/search_api", provider)
        if rust_cost is not None:
            return rust_cost
    return config.calculate_vector_store_cost(response=response)
