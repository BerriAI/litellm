from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig

from .cost_calculator import cost_calculator
from .vertex_gemini_transformation import VertexAIGeminiImageEditConfig

__all__ = [
    "VertexAIGeminiImageEditConfig",
    "cost_calculator",
    "get_vertex_ai_image_edit_config",
]


def get_vertex_ai_image_edit_config(model: str) -> BaseImageEditConfig:
    return VertexAIGeminiImageEditConfig()
