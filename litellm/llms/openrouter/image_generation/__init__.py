from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)

from .images_api_transformation import OpenRouterImagesAPIGenerationConfig, requires_images_api
from .transformation import OpenRouterImageGenerationConfig

__all__ = [
    "OpenRouterImageGenerationConfig",
]


def get_openrouter_image_generation_config(model: str) -> BaseImageGenerationConfig:
    if requires_images_api(model):
        return OpenRouterImagesAPIGenerationConfig()
    return OpenRouterImageGenerationConfig()
