from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool

from litellm.cost.price_fields import Price


class BaseModelCostMapConfig(BaseModel):
    """The keys every provider's `<provider>_model_config` shares: what a model does on every API that serves it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    reasoning_effort_levels: tuple[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"], ...] | None = (
        None
    )
    supports_audio_input: StrictBool | None = None
    supports_audio_output: StrictBool | None = None
    supports_computer_use: StrictBool | None = None
    supports_function_calling: StrictBool | None = None
    supports_low_reasoning_effort: StrictBool | None = None
    supports_max_reasoning_effort: StrictBool | None = None
    supports_minimal_reasoning_effort: StrictBool | None = None
    supports_none_reasoning_effort: StrictBool | None = None
    supports_parallel_function_calling: StrictBool | None = None
    supports_pdf_input: StrictBool | None = None
    supports_reasoning: StrictBool | None = None
    supports_sampling_params: StrictBool | None = None
    supports_system_messages: StrictBool | None = None
    supports_video_input: StrictBool | None = None
    supports_vision: StrictBool | None = None
    supports_xhigh_reasoning_effort: StrictBool | None = None

    cache_creation_input_token_cost: Price | None = None
    cache_creation_input_token_cost_above_100k_tokens: Price | None = None
    cache_creation_input_token_cost_above_200k_tokens: Price | None = None
    cache_creation_input_token_cost_above_272k_tokens: Price | None = None
    cache_creation_input_token_cost_above_272k_tokens_flex: Price | None = None
    cache_creation_input_token_cost_above_272k_tokens_priority: Price | None = None
    cache_creation_input_token_cost_batches: Price | None = None
    cache_creation_input_token_cost_flex: Price | None = None
    cache_creation_input_token_cost_priority: Price | None = None
    cache_read_input_audio_token_cost: Price | None = None
    cache_read_input_audio_token_cost_priority: Price | None = None
    cache_read_input_image_token_cost: Price | None = None
    cache_read_input_token_cost: Price | None = None
    cache_read_input_token_cost_above_100k_tokens: Price | None = None
    cache_read_input_token_cost_above_200k_tokens: Price | None = None
    cache_read_input_token_cost_above_200k_tokens_priority: Price | None = None
    cache_read_input_token_cost_above_272k_tokens: Price | None = None
    cache_read_input_token_cost_above_272k_tokens_flex: Price | None = None
    cache_read_input_token_cost_above_272k_tokens_priority: Price | None = None
    cache_read_input_token_cost_above_512k_tokens: Price | None = None
    cache_read_input_token_cost_batches: Price | None = None
    cache_read_input_token_cost_flex: Price | None = None
    cache_read_input_token_cost_priority: Price | None = None
    explicit_cache_read_input_token_cost: Price | None = None
    input_cost_per_audio_token: Price | None = None
    input_cost_per_audio_token_batches: Price | None = None
    input_cost_per_audio_token_priority: Price | None = None
    input_cost_per_character: Price | None = None
    input_cost_per_image: Price | None = None
    input_cost_per_image_token: Price | None = None
    input_cost_per_image_token_batches: Price | None = None
    input_cost_per_pixel: Price | None = None
    input_cost_per_query: Price | None = None
    input_cost_per_second: Price | None = None
    input_cost_per_token: Price | None = None
    input_cost_per_token_above_100k_tokens: Price | None = None
    input_cost_per_token_above_200k_tokens: Price | None = None
    input_cost_per_token_above_200k_tokens_batches: Price | None = None
    input_cost_per_token_above_200k_tokens_priority: Price | None = None
    input_cost_per_token_above_272k_tokens: Price | None = None
    input_cost_per_token_above_272k_tokens_flex: Price | None = None
    input_cost_per_token_above_272k_tokens_priority: Price | None = None
    input_cost_per_token_above_512k_tokens: Price | None = None
    input_cost_per_token_batches: Price | None = None
    input_cost_per_token_flex: Price | None = None
    input_cost_per_token_priority: Price | None = None
    input_cost_per_video_per_second: Price | None = None
    input_cost_per_video_token: Price | None = None
    ocr_cost_per_page: Price | None = None
    output_cost_per_audio_token: Price | None = None
    output_cost_per_image: Price | None = None
    output_cost_per_image_1K: Price | None = None
    output_cost_per_image_2K: Price | None = None
    output_cost_per_image_token: Price | None = None
    output_cost_per_pixel: Price | None = None
    output_cost_per_reasoning_token: Price | None = None
    output_cost_per_second: Price | None = None
    output_cost_per_second_1080p: Price | None = None
    output_cost_per_second_2k: Price | None = None
    output_cost_per_second_480p: Price | None = None
    output_cost_per_second_4k: Price | None = None
    output_cost_per_second_720p: Price | None = None
    output_cost_per_token: Price | None = None
    output_cost_per_token_above_100k_tokens: Price | None = None
    output_cost_per_token_above_200k_tokens: Price | None = None
    output_cost_per_token_above_200k_tokens_batches: Price | None = None
    output_cost_per_token_above_200k_tokens_priority: Price | None = None
    output_cost_per_token_above_272k_tokens: Price | None = None
    output_cost_per_token_above_272k_tokens_flex: Price | None = None
    output_cost_per_token_above_272k_tokens_priority: Price | None = None
    output_cost_per_token_above_512k_tokens: Price | None = None
    output_cost_per_token_batches: Price | None = None
    output_cost_per_token_flex: Price | None = None
    output_cost_per_token_priority: Price | None = None
