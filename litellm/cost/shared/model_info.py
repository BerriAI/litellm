from typing import Final

import litellm
from litellm.types.utils import ModelInfo
from litellm.utils import get_model_info_for_call


def model_info_for_cost(
    model: str, custom_llm_provider: str | None, api_base: str | None = None, api_key: str | None = None
) -> ModelInfo | None:
    try:
        return get_model_info_for_call(
            model=model, custom_llm_provider=custom_llm_provider, api_base=api_base, api_key=api_key
        )
    except Exception as error:
        litellm.verbose_logger.debug("Model pricing lookup failed for %s, %s", model, error)
        return None


def lookup_model_info_or_none(model: str, custom_llm_provider: str | None) -> ModelInfo | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception as error:  # noqa: BLE001  # get_model_info raises bare Exception for unmapped models
        litellm.verbose_logger.debug("Model info lookup failed for %s, %s", model, error)
        return None


def first_price(model_info: ModelInfo | None, *keys: str) -> float | None:
    if model_info is None:
        return None
    prices: Final = (model_info.get(key) for key in keys)
    return next((price for price in prices if isinstance(price, (int, float))), None)
