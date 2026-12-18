from litellm.cost.model_config.base import BaseModelConfig


class GeminiModelConfig(BaseModelConfig):
    """A cost map row's `gemini_model_config`: what a Gemini model does on every API that serves it."""

    audio_only_live: bool | None = None
    native_audio: bool | None = None
    requires_thought_signature: bool | None = None
    supports_continuation: bool | None = None
    supports_embedding_image_input: bool | None = None
    supports_function_call_id: bool | None = None
    supports_image_size: bool | None = None
    supports_integer_enums: bool | None = None
    supports_media_in_tool_response: bool | None = None
    supports_multimodal: bool | None = None
    supports_part_media_resolution: bool | None = None
    supports_penalty_parameters: bool | None = None
    supports_response_json_schema: bool | None = None
    uses_thinking_level: bool | None = None
