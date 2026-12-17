"""
CompactifAI chat completion transformation
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

import httpx
from typing_extensions import ReadOnly, Required, TypedDict

import litellm
from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.llms.base_llm.chat.transformation import BaseLLMException, ChatCallTarget
from litellm.llms.openai.common_utils import OpenAIError
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

from ...openai.chat.gpt_transformation import OpenAIGPTConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class _JsonResponse(Protocol):
    def json(self) -> object: ...


def _json_body(response: _JsonResponse) -> object:
    return response.json()


class _CompactifAIToolCall(TypedDict):
    function: ReadOnly[Mapping[str, str]]


class _CompactifAIMessage(TypedDict, total=False):
    content: str | None  # writable-ok: json mode moves a lone tool call's arguments into the content in place
    tool_calls: Sequence[_CompactifAIToolCall] | None  # writable-ok: json mode clears the tool call it moved


class _CompactifAIChoice(TypedDict, total=False):
    message: ReadOnly[_CompactifAIMessage]


class CompactifAIResponseFields(TypedDict, total=False):
    """The chat completion fields of a CompactifAI response body."""

    id: ReadOnly[str]
    choices: ReadOnly[Required[Sequence[_CompactifAIChoice]]]
    created: ReadOnly[int]
    model: ReadOnly[str]
    system_fingerprint: ReadOnly[str | None]
    usage: ReadOnly[Mapping[str, object]]
    object: ReadOnly[str]


class CompactifAIChatConfig(OpenAIGPTConfig):
    """
    Configuration class for CompactifAI chat completions.
    Since CompactifAI is OpenAI-compatible, we extend OpenAIGPTConfig.
    """

    def _get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        """
        Get API base and key for CompactifAI provider.
        """
        api_base = api_base or "https://api.compactif.ai/v1"
        dynamic_api_key: Final = api_key or get_secret_str("COMPACTIFAI_API_KEY") or ""
        return api_base, dynamic_api_key

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        """
        Transform CompactifAI response to LiteLLM format.
        Since CompactifAI is OpenAI-compatible, we can use the standard OpenAI transformation.
        """
        ## LOGGING
        logging_obj.post_call(
            input=messages,
            api_key=api_key,
            original_response=raw_response.text,
            additional_args={"complete_input_dict": request_data},
        )

        ## RESPONSE OBJECT
        response_json: Final = cast(  # cast-ok: the body passes through unvalidated, as before it was typed
            CompactifAIResponseFields, _json_body(raw_response)
        )

        # Handle JSON mode if needed
        if json_mode:
            for choice in response_json["choices"]:
                message = choice.get("message")
                if message and (tool_calls := message.get("tool_calls")) and len(tool_calls) == 1:
                    message["content"] = tool_calls[0]["function"].get("arguments", "")
                    message["tool_calls"] = None

        returned_response: Final = ModelResponse(**response_json)

        returned_response.model = f"compactifai/{model}"
        set_hidden_param(returned_response, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, "compactifai/")

        return returned_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, str] | httpx.Headers
    ) -> BaseLLMException:
        """
        Get the appropriate error class for CompactifAI errors.
        Since CompactifAI is OpenAI-compatible, we use OpenAI error handling.
        """
        return OpenAIError(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_key=target.api_key or get_secret_str("COMPACTIFAI_API_KEY") or litellm.api_key,
            api_base=target.api_base or litellm.api_base or "https://api.compactif.ai/v1",
        )
