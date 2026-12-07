from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.constants import RUNWAYML_DEFAULT_IMAGE_RATIO
from litellm.cost.shared.utils import resolve_image_model_info
from litellm.types.utils import ImageResponse, ModelInfo

_PROVIDER_ENTRY_KEY: Final = "runwayml_image"
_MAX_720P_SHORT_SIDE: Final = 720
_MAPPING: Final = TypeAdapter(Mapping[str, object])


def _mapping(value: object) -> Mapping[str, object]:
    return _MAPPING.validate_python(value) if isinstance(value, Mapping) else {}


def _number(table: Mapping[str, object], key: str) -> float | None:
    value: Final = table.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _resolution_tier(ratio: object) -> str | None:
    if not isinstance(ratio, str):
        return None
    width, separator, height = ratio.partition(":")
    if not separator or not width.isdigit() or not height.isdigit():
        return None
    return "720p" if min(int(width), int(height)) <= _MAX_720P_SHORT_SIDE else "1080p"


def _output_cost_per_image(
    pricing: Mapping[str, object], deployment_pricing: Mapping[str, object], ratio: object
) -> float:
    deployment_price: Final = _number(deployment_pricing, "output_cost_per_image")
    if deployment_price is not None:
        return deployment_price
    tier: Final = _resolution_tier(ratio)
    tier_prices: Final = _mapping(_mapping(pricing.get("provider_specific_entry")).get(_PROVIDER_ENTRY_KEY))
    tier_price: Final = None if tier is None else _number(tier_prices, f"output_cost_per_image_{tier}")
    if tier_price is not None:
        return tier_price
    return _number(pricing, "output_cost_per_image") or 0.0


def cost_calculator(
    model: str,
    image_response: ImageResponse,
    optional_params: Mapping[str, object] | None = None,
    model_info: ModelInfo | None = None,
) -> float:
    pricing: Final = resolve_image_model_info(
        model=model,
        custom_llm_provider=litellm.LlmProviders.RUNWAYML.value,
        model_info=model_info,
    )
    ratio: Final = (optional_params or {}).get("ratio", RUNWAYML_DEFAULT_IMAGE_RATIO)
    num_images: Final = len(image_response.data) if image_response.data else 0
    return _output_cost_per_image(_mapping(pricing), _mapping(model_info), ratio) * num_images
