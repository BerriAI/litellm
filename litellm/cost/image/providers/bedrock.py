from typing import Final

from litellm.cost.shared.image_token_cost import flat_image_cost
from litellm.llms.bedrock.image_generation.image_handler import BedrockImageGeneration
from litellm.types.utils import ImageResponse, ModelInfo


def cost_calculator(
    model: str,
    image_response: ImageResponse,
    size: str | None = None,
    optional_params: dict[str, object] | None = None,
    model_info: ModelInfo | None = None,
) -> float:
    """
    Bedrock image generation cost calculator

    Handles both Stability 1 and Stability 3 models
    """
    if model_info is not None and model_info.get("output_cost_per_image") is not None:
        return flat_image_cost(model_info, image_response)
    config_class: Final = BedrockImageGeneration.get_config_class(model=model)
    return config_class.cost_calculator(
        model=model,
        image_response=image_response,
        size=size,
        optional_params=optional_params,
    )
