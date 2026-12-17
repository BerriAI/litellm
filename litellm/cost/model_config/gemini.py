from typing_extensions import ReadOnly, TypedDict


class GeminiModelConfig(TypedDict, total=False):
    """A cost map row's `gemini_model_config`: what a Gemini model does on every API that serves it."""

    audio_only_live: ReadOnly[bool]
    native_audio: ReadOnly[bool]
    requires_thought_signature: ReadOnly[bool]
    supports_continuation: ReadOnly[bool]
    supports_function_call_id: ReadOnly[bool]
    supports_integer_enums: ReadOnly[bool]
    supports_media_in_tool_response: ReadOnly[bool]
    supports_part_media_resolution: ReadOnly[bool]
    supports_penalty_parameters: ReadOnly[bool]
    supports_response_json_schema: ReadOnly[bool]
    supports_sampling_params: ReadOnly[bool]
    uses_thinking_level: ReadOnly[bool]
