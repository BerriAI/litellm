from typing import Literal

from pydantic import StrictBool

from litellm.cost.price_fields import Multiplier, Price
from litellm.cost.provider_config.base import BaseProviderCostMapConfig


class VertexAIProviderCostMapConfig(BaseProviderCostMapConfig):
    """A cost map row's `vertex_ai_provider_config`: what depends on Vertex AI serving the model."""

    audio_api: Literal["lyria_predict", "lyria_interactions"] | None = None
    supported_audio_formats: tuple[Literal["mp3", "wav"], ...] | None = None
    supports_logprobs: StrictBool | None = None
    supports_multiple_candidates: StrictBool | None = None
    supports_search_tools_with_functions: StrictBool | None = None
    supports_speaker_labels_with_custom_vocabulary: StrictBool | None = None
    supports_speech_metadata: StrictBool | None = None
    supports_url_context: StrictBool | None = None
    uses_embed_content: StrictBool | None = None

    input_cost_per_audio_token_above_200k_tokens: Price | None = None
    input_cost_per_audio_token_above_200k_tokens_batches: Price | None = None
    input_cost_per_audio_token_above_200k_tokens_flex: Price | None = None
    input_cost_per_audio_token_above_200k_tokens_priority: Price | None = None
    input_cost_per_video_per_second_above_15s_interval: Price | None = None
    input_cost_per_video_per_second_above_8s_interval: Price | None = None
    regional_endpoint_uplift_multiplier: Multiplier | None = None
