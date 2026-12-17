from typing import Literal

from typing_extensions import ReadOnly, TypedDict


class VertexAIProviderConfig(TypedDict, total=False):
    """A cost map row's `vertex_ai_provider_config`: what depends on Vertex AI serving the model."""

    audio_api: ReadOnly[Literal["lyria_predict", "lyria_interactions"]]
    supported_audio_formats: ReadOnly[tuple[Literal["mp3", "wav"], ...]]
    supports_logprobs: ReadOnly[bool]
    supports_mid_conversation_system: ReadOnly[bool]
    supports_search_tools_with_functions: ReadOnly[bool]
    supports_speech_metadata: ReadOnly[bool]
    supports_url_context: ReadOnly[bool]
    uses_embed_content: ReadOnly[bool]
