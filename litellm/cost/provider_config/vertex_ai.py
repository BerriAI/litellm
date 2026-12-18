from typing import Literal

from pydantic import StrictBool

from litellm.cost.provider_config.base import BaseProviderConfig


class VertexAIProviderConfig(BaseProviderConfig):
    """A cost map row's `vertex_ai_provider_config`: what depends on Vertex AI serving the model."""

    audio_api: Literal["lyria_predict", "lyria_interactions"] | None = None
    supported_audio_formats: tuple[Literal["mp3", "wav"], ...] | None = None
    supports_logprobs: StrictBool | None = None
    supports_search_tools_with_functions: StrictBool | None = None
    supports_speech_metadata: StrictBool | None = None
    supports_url_context: StrictBool | None = None
    uses_embed_content: StrictBool | None = None
