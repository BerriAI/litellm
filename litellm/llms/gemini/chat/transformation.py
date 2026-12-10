from collections.abc import Mapping, Sequence
from typing import ClassVar, Final

from litellm.types.llms.openai import AllMessageValues
from litellm.types.llms.vertex_ai import ContentType
from litellm.utils import supports_reasoning

from ...vertex_ai.gemini.transformation import gemini_convert_messages_with_history, inline_ai_studio_tool_result_media
from ...vertex_ai.gemini.vertex_and_google_ai_studio_gemini import GEMINI_SERVICE_TIER_ALIASES, VertexGeminiConfig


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
    _removes_undeclared_thinking_levels: ClassVar[bool] = True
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
        response_schema: Mapping[str, object] | None = None,
        candidate_count: int | None = None,
        stop_sequences: Sequence[object] | None = None,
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

    def get_supported_openai_params(self, model: str) -> list[str]:
        sampling_params: Final = ("temperature", "top_p") if self.supports_sampling_params(model) else ()
        supported_params: Final = [
            *sampling_params,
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
        litellm_params: dict[str, object] | None = None,
    ) -> list[ContentType]:
        return gemini_convert_messages_with_history(
            messages=inline_ai_studio_tool_result_media(messages),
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
