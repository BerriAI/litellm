from typing import Literal

from typing_extensions import ReadOnly, TypedDict


class VertexAIProviderConfig(TypedDict, total=False):
    """A cost map row's `vertex_ai_provider_config`: what depends on Vertex AI serving the model."""

    audio_api: ReadOnly[Literal["lyria_predict", "lyria_interactions"]]
