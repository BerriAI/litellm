from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)

from .transformation import (
    OpenRouterImageGenerationConfig,
    OpenRouterImagesAPIGenerationConfig,
    is_openrouter_dedicated_image_model,
)

__all__ = [
    "OpenRouterImageGenerationConfig",
    "OpenRouterImagesAPIGenerationConfig",
    "get_openrouter_image_generation_config",
    "is_openrouter_dedicated_image_model",
]


def get_openrouter_image_generation_config(model: str) -> BaseImageGenerationConfig:
    if is_openrouter_dedicated_image_model(model):
        return OpenRouterImagesAPIGenerationConfig()
    return OpenRouterImageGenerationConfig()
