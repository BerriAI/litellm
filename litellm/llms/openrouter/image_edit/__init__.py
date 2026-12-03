from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.openrouter.image_generation.images_api_transformation import requires_images_api

from .images_api_transformation import OpenRouterImagesAPIEditConfig
from .transformation import OpenRouterImageEditConfig

__all__ = [
    "OpenRouterImageEditConfig",
]


def get_openrouter_image_edit_config(model: str) -> BaseImageEditConfig:
    if requires_images_api(model):
        return OpenRouterImagesAPIEditConfig()
    return OpenRouterImageEditConfig()
