from collections.abc import Mapping, Sequence
from typing import ClassVar, Final, Literal, cast

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.model_retirement import is_past_deprecation_date
from litellm.litellm_core_utils.prompt_templates.factory import (
    convert_generic_image_chunk_to_openai_image_obj,
    convert_to_anthropic_image_obj,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    convert_url_to_base64,
)
from litellm.types.llms.openai import AllMessageValues, ChatCompletionFileObject, ChatCompletionImageObject
from litellm.types.llms.vertex_ai import ContentType, GeminiThinkingConfig, PartType
from litellm.utils import supports_reasoning

from ...vertex_ai.common_utils import gemini_fetches_url_itself
from ...vertex_ai.gemini.transformation import gemini_convert_messages_with_history
from ...vertex_ai.gemini.vertex_and_google_ai_studio_gemini import GEMINI_SERVICE_TIER_ALIASES, VertexGeminiConfig


def _cost_map_rows() -> Mapping[str, Mapping[str, object]]:
    return cast(Mapping[str, Mapping[str, object]], litellm.model_cost)  # cast-ok: JSON rows by model id


def _image_url_fields(img_element: ChatCompletionImageObject) -> tuple[str | None, str | None, str | None]:
    image_value: Final = img_element.get("image_url")
    if isinstance(image_value, dict):
        return image_value.get("url"), image_value.get("format"), image_value.get("detail")
    return image_value, None, None


def _thinks_only_when_asked(model: str) -> bool:
    return "flash-lite" in model


def _refused_by_successor(
    param: str, *, model: str, successor: str, drop_params: bool
) -> Literal[False] | UnsupportedParamsError:
    if drops_unsupported_params(drop_params):
        return False
    return UnsupportedParamsError(
        status_code=400,
        message=(
            f"gemini does not support parameters: ['{param}'], for model={model}, since its successor {successor} "
            "does not take it. To drop it, set `litellm.drop_params=True`."
        ),
    )


class GoogleAIStudioGeminiConfig(VertexGeminiConfig):
    """
    Reference: https://ai.google.dev/api/rest/v1beta/GenerationConfig

    The class `GoogleAIStudioGeminiConfig` provides configuration for the Google AI Studio's Gemini API interface. Below are the parameters:

    - `temperature` (float): This controls the degree of randomness in token selection.

    - `max_output_tokens` (integer): This sets the limitation for the maximum amount of token in the text output. In this case, the default value is 256.

    - `top_p` (float): The tokens are selected from the most probable to the least probable until the sum of their probabilities equals the `top_p` value. Default is 0.95.

    - `top_k` (integer): The value of `top_k` determines how many of the most probable tokens are considered in the selection. For example, a `top_k` of 1 means the selected token is the most probable among all tokens. The default value is 40.

    - `response_mime_type` (str): The MIME type of the response. The default value is 'text/plain'. Other values - `application/json`.

    - `response_schema` (dict): Optional. Output response schema of the generated candidate text when response mime type can have schema. Schema can be objects, primitives or arrays and is a subset of OpenAPI schema. If set, a compatible response_mime_type must also be set. Compatible mimetypes: application/json: Schema for JSON response.

    - `candidate_count` (int): Number of generated responses to return.

    - `stop_sequences` (List[str]): The set of character sequences (up to 5) that will stop output generation. If specified, the API will stop at the first appearance of a stop sequence. The stop sequence will not be included as part of the response.

    Note: Please make sure to modify the default parameters as required for your use case.
    """

    _route: ClassVar[str] = "gemini"
    _service_tier_aliases: ClassVar[Mapping[str, str]] = GEMINI_SERVICE_TIER_ALIASES

    temperature: float | None = None
    max_output_tokens: int | None = None
    top_p: float | None = None
    top_k: int | None = None
    response_mime_type: str | None = None
    response_schema: dict | None = None
    candidate_count: int | None = None
    stop_sequences: list | None = None

    def __init__(
        self,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        response_mime_type: str | None = None,
        response_schema: dict | None = None,
        candidate_count: int | None = None,
        stop_sequences: list | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def is_model_gemini_audio_model(self, model: str) -> bool:
        return "tts" in model

    @classmethod
    def gemini_3_successor_serving(cls, model: str) -> str | None:
        if cls._is_gemini_3_or_newer(model):
            return None
        row: Final = _cost_map_rows().get(f"{cls._route}/{model.split('/')[-1]}", {})
        successor: Final = row.get("successor_model")
        if not isinstance(successor, str) or row.get("routes_to_successor") is not True:
            return None
        if is_past_deprecation_date(row) and cls._is_gemini_3_or_newer(successor):
            return successor
        return None

    @classmethod
    def is_served_by_gemini_3_successor(cls, model: str) -> bool:
        return cls.gemini_3_successor_serving(model) is not None

    def _drops_logprobs(self, model: str, drop_params: bool, allowed_openai_params: Sequence[str]) -> bool:
        successor: Final = self.gemini_3_successor_serving(model)
        if successor is None or not drops_unsupported_params(drop_params):
            return False
        if {"logprobs", "top_logprobs"} & set(allowed_openai_params):
            return False
        return _cost_map_rows().get(f"{self._route}/{successor.split('/')[-1]}", {}).get("supports_logprobs") is False

    def _forwards_penalty(
        self, param: str, *, nonzero: bool, model: str, drop_params: bool, allowed_openai_params: Sequence[str]
    ) -> bool | UnsupportedParamsError:
        successor: Final = self.gemini_3_successor_serving(model)
        if successor is None or not nonzero or param in allowed_openai_params:
            return super()._forwards_penalty(
                param,
                nonzero=nonzero,
                model=model,
                drop_params=drop_params,
                allowed_openai_params=allowed_openai_params,
            )
        return _refused_by_successor(param, model=model, successor=successor, drop_params=drop_params)

    def _forwards_candidate_count(
        self, n: object, *, model: str, drop_params: bool, allowed_openai_params: Sequence[str]
    ) -> bool | UnsupportedParamsError:
        if not (isinstance(n, int) and n > 1) or "n" in allowed_openai_params:
            return True
        successor: Final = self.gemini_3_successor_serving(model)
        if successor is None:
            return True
        return _refused_by_successor("n", model=model, successor=successor, drop_params=drop_params)

    def _served_thinking_config(
        self,
        thinking_config: GeminiThinkingConfig,
        *,
        param: str,
        model: str,
        allowed_openai_params: Sequence[str],
    ) -> GeminiThinkingConfig:
        if thinking_config.get("thinkingBudget") != 0 or param in allowed_openai_params:
            return thinking_config
        successor: Final = self.gemini_3_successor_serving(model)
        if successor is None or not _thinks_only_when_asked(successor):
            return thinking_config
        return {"includeThoughts": False}

    def get_supported_openai_params(self, model: str) -> list[str]:
        supported_params: Final = [
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "tools",
            "tool_choice",
            "functions",
            "response_format",
            "n",
            "stop",
            "logprobs",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "modalities",
            "parallel_tool_calls",
            "web_search_options",
            "include_server_side_tool_invocations",
            "service_tier",
        ]
        if supports_reasoning(model, custom_llm_provider="gemini") or self._is_gemini_3_or_newer(model):
            supported_params.append("reasoning_effort")
            supported_params.append("thinking")
        if self.is_model_gemini_audio_model(model):
            supported_params.append("audio")
        return supported_params

    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str | None = None,
        litellm_params: dict | None = None,
    ) -> list[ContentType]:
        """
        Google AI Studio Gemini does not support HTTP/HTTPS URLs for files.
        Convert them to base64 data instead.
        """
        for message in messages:
            _message_content = message.get("content")
            if _message_content is not None and isinstance(_message_content, list):
                _parts: list[PartType] = []
                for element in _message_content:
                    if element.get("type") == "image_url":
                        img_element = cast(ChatCompletionImageObject, element)  # cast-ok: runtime type tag checked
                        _image_url, format, detail = _image_url_fields(img_element)
                        if _image_url and "https://" in _image_url and not gemini_fetches_url_itself(_image_url):
                            image_obj = convert_to_anthropic_image_obj(_image_url, format=format)
                            converted_image_url = convert_generic_image_chunk_to_openai_image_obj(image_obj)
                            if detail is not None:
                                img_element["image_url"] = {
                                    "url": converted_image_url,
                                    "detail": detail,
                                }
                            else:
                                img_element["image_url"] = converted_image_url
                    elif element.get("type") == "file":
                        file_element = cast(ChatCompletionFileObject, element)
                        _file_field = file_element.get("file")
                        if _file_field is None:
                            raise litellm.BadRequestError(
                                message="Content block has type='file' but is missing the required 'file' field",
                                model=model,
                                llm_provider="gemini",
                            )
                        file_id = _file_field.get("file_id")
                        if (
                            file_id
                            and ("http://" in file_id or "https://" in file_id)
                            and not gemini_fetches_url_itself(file_id)
                        ):
                            # Convert HTTP/HTTPS file URL to base64 data
                            try:
                                base64_data = convert_url_to_base64(file_id)
                                _file_field["file_data"] = base64_data
                                _file_field.pop("file_id", None)
                            except Exception:
                                # If conversion fails, leave as is and let the API handle it
                                pass
        return gemini_convert_messages_with_history(
            messages=messages,
            model=model,
            litellm_params=litellm_params,
            custom_llm_provider="gemini",
        )

    def transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: mirrors override contract
        model: str | None = None,
        litellm_params: dict[str, object] | None = None,  # mutable-ok: mirrors override contract
    ) -> list[ContentType]:  # mutable-ok: mirrors override contract
        return self._transform_messages(messages, model, litellm_params)
