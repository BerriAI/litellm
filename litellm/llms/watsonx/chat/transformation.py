"""
Translation from OpenAI's `/chat/completions` endpoint to IBM WatsonX's `/text/chat` endpoint.

Docs: https://cloud.ibm.com/apidocs/watsonx-ai#text-chat
"""

import copy
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Protocol

import httpx
from pydantic import StrictInt, TypeAdapter, ValidationError

import litellm
from litellm import verbose_logger
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.databricks.streaming_utils import ModelResponseIterator
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.llms.watsonx import (
    WatsonXAIEndpoint,
    WatsonXModelPattern,
)
from litellm.types.utils import LlmProviders, ModelResponse

from ....utils import (
    _get_model_cost_entry_for_provider_config,  # pyright: ignore[reportPrivateUsage]  # the typed cost map row lookup
    remove_additional_properties,
    remove_strict_from_schema,
)
from ...base_llm.chat.transformation import BaseLLMException
from ...openai.chat.gpt_transformation import OpenAIGPTConfig
from ...openai_like.chat.handler_call import OpenAILikeHandlerStreamCall
from ...openai_like.chat.transformation import OpenAILikeChatConfig
from ..common_utils import (
    IBMWatsonXMixin,
    WatsonXAIError,
    get_api_params,  # pyright: ignore[reportUnknownVariableType]  # its `params` is an unparameterized dict
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


class _HFTemplateFn(Protocol):
    def __call__(self, *, model: str, messages: list[dict[str, str]]) -> str: ...


def _accepts_param(model: str, param: str) -> bool:
    """Reads `supports_<param>` from the cost map. An unmapped `mistral-large-2512` answers 400 `extra_forbidden`."""
    values: Final = (
        _get_model_cost_entry_for_provider_config(key, LlmProviders.WATSONX).get(f"supports_{param}")
        for key in (f"watsonx/{model}", model)
    )
    return next((value for value in values if isinstance(value, bool)), "mistral-large-2512" not in model)


_INTEGER_LOGIT_BIAS: Final = TypeAdapter(dict[str | int, StrictInt])
_MAPPED_PARAMS: Final = TypeAdapter(dict[str, object])


def _is_integer_logit_bias(logit_bias: object) -> bool:
    """IBM answers 400 `json_type_error` for a `logit_bias` value that is not an integer."""
    try:
        _INTEGER_LOGIT_BIAS.validate_python(logit_bias)
    except ValidationError:
        return False
    return True


def _without_a_logit_bias_to_drop(params: Mapping[str, object], drop_params: bool) -> Mapping[str, object]:
    drops: Final = (drop_params or litellm.drop_params is True) and not _is_integer_logit_bias(
        params.get("logit_bias", {})
    )
    return {param: value for param, value in params.items() if not (drops and param == "logit_bias")}


class IBMWatsonXChatConfig(OpenAILikeHandlerStreamCall, IBMWatsonXMixin, OpenAIGPTConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:
        params: Final = [
            "temperature",  # equivalent to temperature
            "max_tokens",  # equivalent to max_new_tokens
            "max_completion_tokens",
            "top_p",  # equivalent to top_p
            "frequency_penalty",  # equivalent to repetition_penalty
            "stop",  # equivalent to stop_sequences
            "seed",  # equivalent to random_seed
            "stream",  # equivalent to stream
            "tools",
            "tool_choice",  # equivalent to tool_choice + tool_choice_option
            "logprobs",
            "top_logprobs",
            "n",
            "presence_penalty",
            "response_format",
            "reasoning_effort",
            "logit_bias",
        ]
        return [
            param
            for param in params
            if param not in ("max_completion_tokens", "logit_bias") or _accepts_param(model, param)
        ]

    def is_tool_choice_option(self, tool_choice: object) -> bool:
        if tool_choice is None:
            return False
        if isinstance(tool_choice, str):
            return tool_choice in ["auto", "none", "required"]
        return False

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        ## TOOLS ##
        _tools = non_default_params.pop("tools", None)
        if _tools is not None:
            # remove 'additionalProperties' from tools
            _tools = remove_additional_properties(copy.deepcopy(_tools))  # pyright: ignore[reportUnknownArgumentType]  # tools arrive untyped through the bare-dict params
            # remove 'strict' from tools
            _tools = remove_strict_from_schema(_tools)
        if _tools is not None:
            non_default_params["tools"] = _tools

        ## TOOL CHOICE ##

        _tool_choice: Final = non_default_params.pop("tool_choice", None)
        if self.is_tool_choice_option(_tool_choice):
            optional_params["tool_choice_option"] = _tool_choice
        elif _tool_choice is not None:
            optional_params["tool_choice"] = _tool_choice
        return dict(
            _without_a_logit_bias_to_drop(
                _MAPPED_PARAMS.validate_python(
                    super().map_openai_params(non_default_params, optional_params, model, drop_params)
                ),
                drop_params,
            )
        )

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        api_base = api_base or get_secret_str("HOSTED_VLLM_API_BASE")
        dynamic_api_key = api_key or get_secret_str("HOSTED_VLLM_API_KEY") or ""  # vllm does not require an api key
        return api_base, dynamic_api_key

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: the mixin adds the auth headers to it
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: dict[str, object],  # mutable-ok: the auth payload is added to the call's params
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: the http handler signs and sends these headers
        api_params: Final = get_api_params(params=optional_params, model=model)
        request_headers: Final[dict[str, object]] = super().validate_environment(
            headers=headers,
            model=model,
            messages=list(messages),
            optional_params=optional_params,
            litellm_params=dict(litellm_params),
            api_key=api_key,
            api_base=api_base,
        )
        optional_params.update(self.prepare_payload(model=model, api_params=api_params))
        return request_headers

    def transform_request(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: dict[str, object],  # mutable-ok: the handler popped these keys off the call's params
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this dict as the request body
        optional_params.pop("base_model", None)
        optional_params.pop("max_retries", None)
        optional_params["stream"] = optional_params.pop("stream", None) or False
        request_model: Final = self.streamed_chunk_model(model=model, optional_params=optional_params)
        return {
            "model": request_model,
            "messages": self.transform_messages(messages=list(messages), model=request_model),
            **optional_params,
        }

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: "LiteLLMLoggingObj",
        request_data: Mapping[str, object],
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        return OpenAILikeChatConfig._transform_response(  # pyright: ignore[reportPrivateUsage]  # the OpenAI-like response parser watsonx chat has always used
            model=model,
            response=raw_response,
            model_response=model_response,
            stream=bool(optional_params.get("stream")),
            logging_obj=logging_obj,
            optional_params=dict(optional_params),
            api_key=api_key,
            data=dict(request_data),
            messages=list(messages),
            print_verbose=None,
            encoding=encoding,
            json_mode=json_mode,
            custom_llm_provider=LlmProviders.WATSONX.value,
            base_model=None,
        )

    def get_model_response_iterator(
        self,
        streaming_response: "Iterator[str] | AsyncIterator[str] | ModelResponse",
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> ModelResponseIterator:
        return ModelResponseIterator(streaming_response=streaming_response, sync_stream=sync_stream)

    def streamed_chunk_model(self, model: str, optional_params: Mapping[str, object]) -> str:
        return "" if model.startswith("deployment/") else model

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        # FIXME: the watsonx chat handler dropped the provider's response headers from its errors
        return WatsonXAIError(status_code=status_code, message=error_message)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        url = self._get_base_url(api_base=api_base)
        if model.startswith("deployment/"):
            deployment_id: Final = "/".join(model.split("/")[1:])
            endpoint = (
                WatsonXAIEndpoint.DEPLOYMENT_CHAT_STREAM.value if stream else WatsonXAIEndpoint.DEPLOYMENT_CHAT.value
            )
            endpoint = endpoint.format(deployment_id=deployment_id)
        else:
            endpoint = WatsonXAIEndpoint.CHAT_STREAM.value if stream else WatsonXAIEndpoint.CHAT.value
        url = join_api_base(url, endpoint)

        ## add api version
        url = self._add_api_version_to_url(url=url, api_version=optional_params.pop("api_version", None))
        return url

    @staticmethod
    def _apply_prompt_template_core(
        model: str, messages: list[dict[str, str]], hf_template_fn: _HFTemplateFn
    ) -> str | None:
        """Core logic for applying prompt templates"""
        from litellm.litellm_core_utils.prompt_templates.factory import (
            custom_prompt,
            ibm_granite_pt,
            mistral_instruct_pt,
        )

        if WatsonXModelPattern.GRANITE_CHAT.value in model:
            return ibm_granite_pt(messages=messages)
        elif WatsonXModelPattern.IBM_MISTRAL.value in model:
            return mistral_instruct_pt(messages=messages)
        elif WatsonXModelPattern.GPT_OSS.value in model:
            # Extract HuggingFace model name from watsonx/ or watsonx_text/ prefix
            if "watsonx/" in model:
                hf_model = model.split("watsonx/")[-1]
            elif "watsonx_text/" in model:
                hf_model = model.split("watsonx_text/")[-1]
            else:
                hf_model = model
            try:
                result: Final = hf_template_fn(model=hf_model, messages=messages)
                # Return result if it's truthy (not None and not empty string)
                # The caller will handle None/empty by falling back to default
                if result:
                    return result
            except Exception:
                # Silently fall through to return None - caller will handle fallback
                pass
        elif WatsonXModelPattern.LLAMA3_INSTRUCT.value in model:
            return custom_prompt(
                role_dict={
                    "system": {
                        "pre_message": "<|start_header_id|>system<|end_header_id|>\n",
                        "post_message": "<|eot_id|>",
                    },
                    "user": {
                        "pre_message": "<|start_header_id|>user<|end_header_id|>\n",
                        "post_message": "<|eot_id|>",
                    },
                    "assistant": {
                        "pre_message": "<|start_header_id|>assistant<|end_header_id|>\n",
                        "post_message": "<|eot_id|>",
                    },
                },
                messages=messages,
                initial_prompt_value="<|begin_of_text|>",
                final_prompt_value="<|start_header_id|>assistant<|end_header_id|>\n",
            )
        return None

    @staticmethod
    async def aapply_prompt_template(model: str, messages: list[dict[str, str]]) -> str | None:
        """Apply prompt template (async version)"""
        from litellm.litellm_core_utils.prompt_templates.factory import (
            ahf_chat_template,
            custom_prompt,
            ibm_granite_pt,
            mistral_instruct_pt,
        )

        if WatsonXModelPattern.GRANITE_CHAT.value in model:
            return ibm_granite_pt(messages=messages)
        elif WatsonXModelPattern.IBM_MISTRAL.value in model:
            return mistral_instruct_pt(messages=messages)
        elif WatsonXModelPattern.GPT_OSS.value in model:
            # Extract HuggingFace model name from watsonx/ or watsonx_text/ prefix
            if "watsonx/" in model:
                hf_model = model.split("watsonx/")[-1]
            elif "watsonx_text/" in model:
                hf_model = model.split("watsonx_text/")[-1]
            else:
                hf_model = model
            try:
                result = await ahf_chat_template(model=hf_model, messages=messages)
                # Return result if it's truthy (not None and not empty string)
                # The caller (_aconvert_watsonx_messages_core) will handle None/empty by falling back to default
                if result:
                    return result
            except Exception as e:
                # Log the exception for debugging but don't raise it
                # The caller will fall back to default prompt factory
                try:
                    verbose_logger.debug("Failed to apply HuggingFace template for model %s: %s", hf_model, e)
                except Exception:
                    # If logging fails, silently continue - don't break the flow
                    pass
        elif WatsonXModelPattern.LLAMA3_INSTRUCT.value in model:
            return custom_prompt(
                role_dict={
                    "system": {
                        "pre_message": "<|start_header_id|>system<|end_header_id|>\n",
                        "post_message": "<|eot_id|>",
                    },
                    "user": {
                        "pre_message": "<|start_header_id|>user<|end_header_id|>\n",
                        "post_message": "<|eot_id|>",
                    },
                    "assistant": {
                        "pre_message": "<|start_header_id|>assistant<|end_header_id|>\n",
                        "post_message": "<|eot_id|>",
                    },
                },
                messages=messages,
                initial_prompt_value="<|begin_of_text|>",
                final_prompt_value="<|start_header_id|>assistant<|end_header_id|>\n",
            )
        return None

    @staticmethod
    def apply_prompt_template(model: str, messages: list[dict[str, str]]) -> str | None:
        """Apply prompt template (sync version)"""
        from litellm.litellm_core_utils.prompt_templates.factory import (
            hf_chat_template,
        )

        return IBMWatsonXChatConfig._apply_prompt_template_core(
            model=model, messages=messages, hf_template_fn=hf_chat_template
        )
