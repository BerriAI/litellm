from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)

from .vertex_gemini_transformation import VertexAIGeminiImageGenerationConfig

__all__ = [
    "VertexAIGeminiImageGenerationConfig",
    "get_vertex_ai_image_generation_config",
]


def get_vertex_ai_image_generation_config(model: str) -> BaseImageGenerationConfig:
    return VertexAIGeminiImageGenerationConfig()
