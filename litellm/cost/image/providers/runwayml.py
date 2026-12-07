from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.cost.shared.utils import get_cost_per_unit, resolve_image_model_info
from litellm.llms.runwayml.image_generation.transformation import RUNWAYML_DEFAULT_IMAGE_RATIO
from litellm.types.utils import ImageResponse, ModelInfo

_PROVIDER_ENTRY_KEY: Final = "runwayml_image"
_1080P_PRICE_KEY: Final = "output_cost_per_image_1080p"
_720P_SIDE: Final = "720"
_MAPPING: Final = TypeAdapter(Mapping[str, object])


def _mapping(value: object) -> Mapping[str, object]:
    return _MAPPING.validate_python(value) if isinstance(value, Mapping) else {}


def _is_720p(ratio: object) -> bool:
    return isinstance(ratio, str) and _720P_SIDE in ratio.split(":")


def _price_per_1080p_image(prices: ModelInfo) -> float | None:
    price: Final = _mapping(_mapping(prices.get("provider_specific_entry")).get(_PROVIDER_ENTRY_KEY)).get(
        _1080P_PRICE_KEY
    )
    return float(price) if isinstance(price, (int, float)) and not isinstance(price, bool) else None


def cost_calculator(
    model: str,
    image_response: ImageResponse,
    optional_params: Mapping[str, object] | None = None,
    model_info: ModelInfo | None = None,
) -> float:
    """
    RunwayML bills per image, at a higher rate for a 1080p ratio than for a 720p one on models that price both.

    A deployment that sets its own ``output_cost_per_image`` bills that price at every resolution.
    """
    prices: Final = resolve_image_model_info(
        model=model,
        custom_llm_provider=litellm.LlmProviders.RUNWAYML.value,
        model_info=model_info,
    )
    price_per_image: Final = get_cost_per_unit(prices, "output_cost_per_image", default_value=None) or 0.0
    deployment_sets_price: Final = model_info is not None and model_info.get("output_cost_per_image") is not None
    ratio: Final = (optional_params or {}).get("ratio", RUNWAYML_DEFAULT_IMAGE_RATIO)
    price_per_1080p_image: Final = None if deployment_sets_price or _is_720p(ratio) else _price_per_1080p_image(prices)
    return (price_per_image if price_per_1080p_image is None else price_per_1080p_image) * len(
        image_response.data or ()
    )
