from pydantic import StrictBool

from litellm.cost.model_config.base import BaseModelConfig


class GeminiModelConfig(BaseModelConfig):
    """A cost map row's `gemini_model_config`: what a Gemini model does on every API that serves it."""

    audio_only_live: StrictBool | None = None
    native_audio: StrictBool | None = None
    requires_thought_signature: StrictBool | None = None
    supports_continuation: StrictBool | None = None
    supports_embedding_image_input: StrictBool | None = None
    supports_function_call_id: StrictBool | None = None
    supports_image_size: StrictBool | None = None
    supports_integer_enums: StrictBool | None = None
    supports_media_in_tool_response: StrictBool | None = None
    supports_multimodal: StrictBool | None = None
    supports_part_media_resolution: StrictBool | None = None
    supports_penalty_parameters: StrictBool | None = None
    supports_response_json_schema: StrictBool | None = None
    uses_thinking_level: StrictBool | None = None
