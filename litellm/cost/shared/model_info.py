from collections.abc import Callable
from typing import Final

import litellm
from litellm.types.utils import ModelInfo
from litellm.utils import get_base_model_info_for_call, get_model_info_for_call


def model_info_for_cost(
    model: str,
    custom_llm_provider: str | None,
    api_base: str | None = None,
    api_key: str | None = None,
    *,
    look_up: Callable[[str, str | None, str | None, str | None], ModelInfo] = get_model_info_for_call,
) -> ModelInfo | None:
    try:
        return look_up(model, custom_llm_provider, api_base, api_key)
    except Exception as error:
        litellm.verbose_logger.debug("Model pricing lookup failed for %s, %s", model, error)
        return None


def base_model_info_for_cost(base_model: str, custom_llm_provider: str | None) -> ModelInfo | None:
    return model_info_for_cost(base_model, custom_llm_provider, look_up=get_base_model_info_for_call)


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
