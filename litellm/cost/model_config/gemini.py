from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from litellm.cost.model_config.base import ChatModelCostMapConfig
from litellm.cost.price_fields import Price

GeminiImageAspectRatio: TypeAlias = Annotated[str, Field(strict=True, pattern=r"^[1-9][0-9]*:[1-9][0-9]*$")]
GeminiImageSize: TypeAlias = Annotated[str, Field(strict=True, pattern=r"^[1-9][0-9]*K?$")]


class GeminiChatModelCostMapConfig(ChatModelCostMapConfig):
    """A cost map row's `gemini_chat_model_config`: what a Gemini model does on every API that serves it.

    A default is what a new Gemini model gets when its row leaves the key out. `model_fields_set` holds the keys
    the row wrote, so a row that writes `null` stays unset and a reader can prefer the row's flat value.
    """

    image_aspect_ratios: tuple[GeminiImageAspectRatio, ...] | None = None
    image_sizes: tuple[GeminiImageSize, ...] | None = None
    max_image_size: Literal["512", "1K", "2K", "4K", "8K"] | None = None
    requires_thought_signature: StrictBool | None = None
    supports_continuation: StrictBool | None = None
    supports_custom_image_size: StrictBool | None = None
    supports_function_call_id: StrictBool | None = None
    supports_image_size: StrictBool | None = None
    supports_integer_enums: StrictBool | None = None
    supports_media_in_tool_response: StrictBool | None = True
    supports_part_media_resolution: StrictBool | None = True
    supports_penalty_parameters: StrictBool | None = None
    supports_response_json_schema: StrictBool | None = None
    uses_thinking_level: StrictBool | None = None

    cache_read_input_audio_token_cost: Price | None = None
    cache_read_input_audio_token_cost_priority: Price | None = None
    cache_read_input_token_cost_above_200k_tokens_priority: Price | None = None
    input_cost_per_audio_token_batches: Price | None = None
    input_cost_per_audio_token_priority: Price | None = None
    input_cost_per_character: Price | None = None
    input_cost_per_image: Price | None = None
    input_cost_per_image_token: Price | None = None
    input_cost_per_token_above_200k_tokens_batches: Price | None = None
    input_cost_per_token_above_200k_tokens_priority: Price | None = None
    input_cost_per_video_per_second: Price | None = None
    input_cost_per_video_token: Price | None = None
    output_cost_per_image: Price | None = None
    output_cost_per_reasoning_token: Price | None = None
    output_cost_per_token_above_200k_tokens_batches: Price | None = None
    output_cost_per_token_above_200k_tokens_priority: Price | None = None


class GeminiRealtimeModelCostMapConfig(BaseModel):
    """A cost map row's `gemini_realtime_model_config`: what a Gemini Live model does on every API that serves it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    audio_only_live: StrictBool | None = None
    native_audio: StrictBool | None = None
