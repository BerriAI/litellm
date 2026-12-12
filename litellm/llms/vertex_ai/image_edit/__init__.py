from litellm.cost.image.providers.vertex_ai_edit import cost_calculator
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig

from .vertex_gemini_transformation import VertexAIGeminiImageEditConfig

__all__ = [
    "VertexAIGeminiImageEditConfig",
    "cost_calculator",
    "get_vertex_ai_image_edit_config",
]


def get_vertex_ai_image_edit_config(model: str) -> BaseImageEditConfig:
    return VertexAIGeminiImageEditConfig()
