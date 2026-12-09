import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.cost.shared.utils import TokenTypeCostBreakdown
from litellm.types.images.main import ImageSVGAuthorDeployment
from litellm.types.utils import ImageResponse, ModelInfo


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
    svg_author: ImageSVGAuthorDeployment | None = None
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
            svg_author=request.svg_author,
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
