from pydantic import StrictBool

from litellm.cost.model_config.base import BaseModelCostMapConfig


class GeminiModelCostMapConfig(BaseModelCostMapConfig):
    """A cost map row's `gemini_model_config`: what a Gemini model does on every API that serves it.

    A default is what a new Gemini model gets when its row leaves the key out. `model_fields_set` holds the keys
    the row wrote, so a row that writes `null` stays unset and a reader can prefer the row's flat value.
    """

    supports_function_calling: StrictBool | None = True
    supports_pdf_input: StrictBool | None = True
    supports_reasoning: StrictBool | None = True
    supports_system_messages: StrictBool | None = True
    supports_vision: StrictBool | None = True

    audio_only_live: StrictBool | None = None
    native_audio: StrictBool | None = None
    requires_thought_signature: StrictBool | None = None
    supports_continuation: StrictBool | None = None
    supports_embedding_image_input: StrictBool | None = None
    supports_function_call_id: StrictBool | None = None
    supports_image_size: StrictBool | None = None
    supports_integer_enums: StrictBool | None = None
    supports_media_in_tool_response: StrictBool | None = True
    supports_multimodal: StrictBool | None = None
    supports_part_media_resolution: StrictBool | None = True
    supports_penalty_parameters: StrictBool | None = None
    supports_response_json_schema: StrictBool | None = None
    uses_thinking_level: StrictBool | None = None
