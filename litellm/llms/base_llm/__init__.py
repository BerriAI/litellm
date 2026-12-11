import importlib
from typing import Final

_EXPORTS: Final = {
    "BaseAnthropicMessagesConfig": ".anthropic_messages.transformation",
    "BaseAudioTranscriptionConfig": ".audio_transcription.transformation",
    "BaseBatchesConfig": ".batches.transformation",
    "BaseConfig": ".chat.transformation",
    "BaseEmbeddingConfig": ".embedding.transformation",
    "BaseImageEditConfig": ".image_edit.transformation",
    "BaseImageGenerationConfig": ".image_generation.transformation",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:
    try:
        module_path: Final = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value: Final = getattr(importlib.import_module(module_path, __name__), name)
    globals()[name] = value
    return value
