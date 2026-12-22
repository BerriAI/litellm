from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import ImageResponse, ModelInfo

RerankTokenUnit: TypeAlias = Literal["input_tokens", "total_tokens"]


@dataclass(frozen=True, slots=True)
class MeteredUnits:
    units: float
    usd_per_unit: float | None


def metered_cost(*metered: MeteredUnits) -> float:
    """USD for every metered quantity at its own rate, where a quantity with no rate costs 0."""
    return sum((entry.units * (entry.usd_per_unit or 0.0) for entry in metered), 0.0)


def generated_images_cost(model_info: ModelInfo, image_response: ImageResponse) -> float:
    return metered_cost(MeteredUnits(len(image_response.data or ()), model_info.get("output_cost_per_image")))


def rerank_search_cost(model_info: ModelInfo | None, billed_units: RerankBilledUnits | None) -> float | None:
    """None when the model has no per-query price or the response reported no search units."""
    if model_info is None or billed_units is None:
        return None
    usd_per_query: Final = model_info.get("input_cost_per_query")
    search_units: Final = billed_units.get("search_units")
    if usd_per_query is None or search_units is None:
        return None
    return metered_cost(MeteredUnits(search_units, usd_per_query))


def rerank_token_cost(
    model_info: ModelInfo | None, billed_units: RerankBilledUnits | None, token_unit: RerankTokenUnit
) -> float:
    if model_info is None or billed_units is None:
        return 0.0
    return metered_cost(MeteredUnits(billed_units.get(token_unit) or 0, model_info.get("input_cost_per_token")))
