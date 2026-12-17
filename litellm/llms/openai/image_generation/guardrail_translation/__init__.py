"""OpenAI Image Generation handler for Unified Guardrails."""

from typing import Final

from litellm.llms.openai.image_generation.guardrail_translation.handler import (
    ImageTo3DGuardrailHandler,
    OpenAIImageEditHandler,
    OpenAIImageGenerationHandler,
)
from litellm.types.utils import CallTypes

guardrail_translation_mappings: Final = {
    CallTypes.image_generation: OpenAIImageGenerationHandler,
    CallTypes.aimage_generation: OpenAIImageGenerationHandler,
    CallTypes.image_edit: OpenAIImageEditHandler,
    CallTypes.aimage_edit: OpenAIImageEditHandler,
    CallTypes.acreate_3d_generation: ImageTo3DGuardrailHandler,
}

__all__ = ["OpenAIImageEditHandler", "OpenAIImageGenerationHandler", "guardrail_translation_mappings"]
