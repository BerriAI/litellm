from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.openrouter.image_generation.transformation import (
    is_openrouter_dedicated_image_model,
)

from .transformation import (
    OpenRouterImageEditConfig,
    OpenRouterImagesAPIImageEditConfig,
)

__all__ = [
    "OpenRouterImageEditConfig",
    "OpenRouterImagesAPIImageEditConfig",
    "get_openrouter_image_edit_config",
]


def get_openrouter_image_edit_config(model: str) -> BaseImageEditConfig:
    if is_openrouter_dedicated_image_model(model):
        return OpenRouterImagesAPIImageEditConfig()
    return OpenRouterImageEditConfig()
