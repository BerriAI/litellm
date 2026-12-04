from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm import verbose_logger
from litellm.types.utils import LlmProviders
from litellm.types.vector_stores import VectorStoreSearchResponse
from litellm.utils import ProviderConfigManager


def vector_store_search_cost(
    model: str | None,
    custom_llm_provider: str,
    response: object,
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
    return config.calculate_vector_store_cost(response=TypeAdapter(VectorStoreSearchResponse).validate_python(response))
