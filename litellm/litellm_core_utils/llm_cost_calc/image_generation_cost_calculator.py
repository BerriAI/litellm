import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.llm_cost_calc.utils import CostCalculatorUtils, TokenTypeCostBreakdown
from litellm.litellm_core_utils.model_cost_table import published
from litellm.types.llms.openai import ImageGenerationRequestQuality
from litellm.types.utils import ImageResponse, ModelInfo

_IMAGE_COST_INFO: Final = TypeAdapter(Mapping[str, object])
_IMAGE_PRICE: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)


@dataclass(frozen=True, slots=True)
class ImageGenerationCost:
    total_cost: float
    input_cost: float
    output_cost: float
    tool_cost: float | None
    token_breakdown: TokenTypeCostBreakdown | None


@dataclass(frozen=True, slots=True)
class ImageGenerationCostRequest:
    model: str
    custom_llm_provider: str | None
    completion_response: ImageResponse
    quality: str | None = None
    n: int | None = None
    size: str | None = None
    optional_params: Mapping[str, object] | None = None
    call_type: str = "image_generation"
    model_info: ModelInfo | None = None
    vertex_location: str | None = None
    service_tier: str | None = None
    include_breakdown: bool = False


class ImageGenerationCostCalculator(Protocol):
    def calculate(self, request: ImageGenerationCostRequest) -> ImageGenerationCost: ...


class ProviderImageGenerationCostCalculator:
    def calculate(self, request: ImageGenerationCostRequest) -> ImageGenerationCost:
        itemization: Final = _ImageCostItemization()
        total: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
            model=request.model,
            custom_llm_provider=request.custom_llm_provider,
            completion_response=request.completion_response,
            quality=request.quality,
            n=request.n,
            size=request.size,
            optional_params=request.optional_params,
            call_type=request.call_type,
            model_info=request.model_info,
            vertex_location=request.vertex_location,
            service_tier=request.service_tier,
            report_token_cost=itemization.record_token_cost if request.include_breakdown else None,
        )
        return itemization.result(total, request.completion_response.svg_usage is not None)


class _ImageCostItemization:
    def __init__(self) -> None:
        self.input_cost = 0.0
        self.output_cost: float | None = None
        self.token_breakdown: TokenTypeCostBreakdown | None = None

    def record_token_cost(
        self, input_cost: float, output_cost: float, breakdown: TokenTypeCostBreakdown | None
    ) -> None:
        self.input_cost += input_cost
        self.output_cost = (self.output_cost or 0.0) + output_cost
        if breakdown is not None:
            self.token_breakdown = breakdown

    def result(self, total_cost: float, has_svg_authoring: bool) -> ImageGenerationCost:
        output_cost: Final = self.output_cost
        remainder: Final = 0.0 if output_cost is None else total_cost - (self.input_cost + output_cost)
        return ImageGenerationCost(
            total_cost=total_cost,
            input_cost=self.input_cost,
            output_cost=(
                total_cost
                if output_cost is None
                else total_cost - self.input_cost
                if has_svg_authoring
                else output_cost
            ),
            tool_cost=None if has_svg_authoring or math.isclose(remainder, 0.0, abs_tol=1e-15) else remainder,
            token_breakdown=self.token_breakdown,
        )


def default_image_cost_calculator(
    model: str,
    custom_llm_provider: str | None = None,
    quality: str | None = None,
    n: int | None = 1,
    size: str | None = "1024-x-1024",
    optional_params: Mapping[str, object] | None = None,
    model_info: ModelInfo | None = None,
) -> float:
    requested_size: Final = size or "1024-x-1024"
    size_str: Final = (
        requested_size.replace("x", "-x-") if "x" in requested_size and "-x-" not in requested_size else requested_size
    )
    height, width = map(int, size_str.split("-x-"))
    model_name_without_custom_llm_provider: Final = (
        model.replace(f"{custom_llm_provider}/", "")
        if custom_llm_provider and model.startswith(f"{custom_llm_provider}/")
        else None
    )
    base_model_name: Final = (
        f"{custom_llm_provider}/{size_str}/{model_name_without_custom_llm_provider}"
        if model_name_without_custom_llm_provider is not None
        else f"{size_str}/{model}"
    )
    model_name_with_quality: Final = f"{quality}/{base_model_name}" if quality else base_model_name
    provider_first_model_name_with_quality: Final = (
        f"{custom_llm_provider}/{quality}/{size_str}/{model_name_without_custom_llm_provider or model}"
        if quality and custom_llm_provider
        else None
    )
    model_name_with_v2_quality: Final = f"{ImageGenerationRequestQuality.HIGH.value}/{base_model_name}"
    verbose_logger.debug("Looking up cost for models: %s, %s", model_name_with_quality, base_model_name)
    model_without_provider: Final = f"{size_str}/{model.split('/')[-1]}"
    model_with_quality_without_provider: Final = (
        f"{quality}/{model_without_provider}" if quality else model_without_provider
    )
    models_to_check: Final = (
        model_name_with_quality,
        provider_first_model_name_with_quality,
        base_model_name,
        model_name_with_v2_quality,
        model_with_quality_without_provider,
        model_without_provider,
        model,
        model_name_without_custom_llm_provider,
    )
    cost_map: Final = published()
    matched_model: Final = next(
        (candidate for candidate in models_to_check if candidate is not None and candidate in cost_map), None
    )
    if matched_model is None and model_info is None:
        raise Exception(f"Model not found in cost map. Tried checking {models_to_check}")

    shared_cost_info: Final = (
        _IMAGE_COST_INFO.validate_python(cost_map[matched_model]) if matched_model is not None else None
    )
    deployment_cost_info: Final = _IMAGE_COST_INFO.validate_python(model_info) if model_info is not None else None
    price_tables: Final = tuple(table for table in (deployment_cost_info, shared_cost_info) if table is not None)
    image_count: Final = n if n is not None else 1
    unit_counts: Final = (
        ("input_cost_per_image", image_count),
        ("output_cost_per_image", image_count),
        ("input_cost_per_pixel", height * width * image_count),
    )
    table_costs: Final = (
        next(
            (
                price * units
                for key, units in unit_counts
                if (price := _IMAGE_PRICE.validate_python(table.get(key))) is not None
            ),
            None,
        )
        for table in price_tables
    )
    cost: Final = next((table_cost for table_cost in table_costs if table_cost is not None), None)
    if cost is None:
        raise Exception(f"No pricing information found for model {model}. Tried checking {models_to_check}")
    return cost
