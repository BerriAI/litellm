from typing import Literal

from typing_extensions import ReadOnly

from litellm.cost.provider_config.base import BaseProviderConfig


class VertexAIProviderConfig(BaseProviderConfig, total=False):
    """A cost map row's `vertex_ai_provider_config`: what depends on Vertex AI serving the model."""

    audio_api: ReadOnly[Literal["lyria_predict", "lyria_interactions"]]
    supported_audio_formats: ReadOnly[tuple[Literal["mp3", "wav"], ...]]
    supports_logprobs: ReadOnly[bool]
    supports_search_tools_with_functions: ReadOnly[bool]
    supports_speech_metadata: ReadOnly[bool]
    supports_url_context: ReadOnly[bool]
    uses_embed_content: ReadOnly[bool]
