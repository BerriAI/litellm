from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.constants import (
    RUNWAYML_DEFAULT_IMAGE_RATIO,
    RUNWAYML_IMAGE_SIZE_TO_RATIO,
    RUNWAYML_RENDERED_RATIO_HIDDEN_PARAM,
)
from litellm.cost.shared.image_token_cost import resolve_image_model_info
from litellm.types.utils import ImageResponse, ModelInfo
from litellm.utils import provider_matched_runtime_model_cost_registrations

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
    if not separator or not (width.isascii() and width.isdigit()) or not (height.isascii() and height.isdigit()):
        return None
    return "720p" if min(int(width), int(height)) <= _MAX_720P_SHORT_SIDE else "1080p"


def _price(source: Mapping[str, object], tier: str | None) -> float | None:
    tier_prices: Final = _mapping(_mapping(source.get("provider_specific_entry")).get(_PROVIDER_ENTRY_KEY))
    tier_price: Final = None if tier is None else _number(tier_prices, f"output_cost_per_image_{tier}")
    return tier_price if tier_price is not None else _number(source, "output_cost_per_image")


def cost_calculator(
    model: str,
    image_response: object,
    model_info: ModelInfo | None = None,
    optional_params: Mapping[str, object] | None = None,
    size: str | None = None,
) -> float:
    if not isinstance(image_response, ImageResponse):
        raise ValueError(f"image_response must be of type ImageResponse, got type={type(image_response)}")
    pricing: Final = resolve_image_model_info(
        model=model,
        custom_llm_provider=litellm.LlmProviders.RUNWAYML.value,
        model_info=model_info,
    )
    registrations: Final = provider_matched_runtime_model_cost_registrations(model, litellm.LlmProviders.RUNWAYML.value)
    rendered_ratio: Final = image_response.hidden_params.get(RUNWAYML_RENDERED_RATIO_HIDDEN_PARAM)
    size_ratio: Final = None if size is None else RUNWAYML_IMAGE_SIZE_TO_RATIO.get(size, RUNWAYML_DEFAULT_IMAGE_RATIO)
    tier: Final = _resolution_tier((optional_params or {}).get("ratio") or rendered_ratio or size_ratio)
    sources: Final = (_mapping(model_info), *(fields for _, fields in registrations), _mapping(pricing))
    prices: Final = (_price(source, tier) for source in sources)
    num_images: Final = len(image_response.data) if image_response.data else 0
    return next((price for price in prices if price is not None), 0.0) * num_images
