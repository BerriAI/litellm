from collections.abc import Sequence
from typing import TYPE_CHECKING

from litellm._lazy_imports import lazy_names, resolve_lazy_attribute

if TYPE_CHECKING:
    from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig
    from litellm.llms.base_llm.audio_transcription.transformation import BaseAudioTranscriptionConfig
    from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig
    from litellm.llms.base_llm.chat.transformation import BaseConfig
    from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
    from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
    from litellm.llms.base_llm.image_generation.transformation import BaseImageGenerationConfig


__all__ = [
    "BaseAnthropicMessagesConfig",
    "BaseAudioTranscriptionConfig",
    "BaseBatchesConfig",
    "BaseConfig",
    "BaseEmbeddingConfig",
    "BaseImageEditConfig",
    "BaseImageGenerationConfig",
]


def __getattr__(name: str) -> object:
    return resolve_lazy_attribute(__name__, name)


def __dir__() -> Sequence[str]:
    return sorted(set(globals()) | lazy_names(__name__))
