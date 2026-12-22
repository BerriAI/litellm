"""
Support for OpenAI's `/v1/chat/completions` endpoint.

Calls done in OpenAI/openai.py as OpenRouter is openai-compatible.

Docs: https://openrouter.ai/docs/parameters
"""

from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import replace
from enum import Enum
from itertools import chain
from typing import TYPE_CHECKING, Final, cast

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import finite_cost
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR, get_hidden_params, set_hidden_params
from litellm.litellm_core_utils.reasoning_effort_capability import (
    declared_reasoning_efforts,
    declared_reasoning_efforts_for_map_key,
)
from litellm.litellm_core_utils.reasoning_effort_strength import (
    REASONING_EFFORT_STRENGTH_RANK,
    nearest_declared_reasoning_effort,
)
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.chat.transformation import BaseLLMException, ChatCallTarget, with_class_defaults
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam
from litellm.types.llms.openrouter import OpenRouterErrorMessage
from litellm.types.utils import ModelResponse, ModelResponseStream

from ...openai.chat.gpt_transformation import OpenAIGPTConfig
from ..common_utils import OpenRouterException

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))


_MODEL_LIST: Final = TypeAdapter(tuple[object, ...], config=ConfigDict(hide_input_in_errors=True))


_RESPONSE_CHOICES: Final = TypeAdapter(tuple[Mapping[str, object], ...], config=ConfigDict(hide_input_in_errors=True))


def _non_streaming_error(response: Mapping[str, object], headers: httpx.Headers) -> OpenRouterException | None:
    choices: Final = _RESPONSE_CHOICES.validate_python(response.get("choices") or ())
    choice: Final = next(
        (choice for choice in choices if choice.get("finish_reason") == "error" or choice.get("error")), None
    )
    if choice is None:
        return None
    error: Final = choice.get("error")
    details: Final[Mapping[str, object]] = _JSON_OBJECT.validate_python(error) if isinstance(error, Mapping) else {}
    code: Final = details.get("code")
    message: Final = details.get("message")
    return OpenRouterException(
        status_code=code if isinstance(code, int) and 400 <= code < 600 else 502,
        message=(
            message
            if isinstance(message, str) and message
            else "OpenRouter returned finish_reason 'error': the provider failed during generation"
        ),
        headers=headers,
        body=dict(response),
    )


class CacheControlSupportedModels(str, Enum):
    """Models that support cache_control in content blocks."""

    CLAUDE = "claude"
    GEMINI = "gemini"
    MINIMAX = "minimax"
    GLM = "glm"
    ZAI = "z-ai"


def openrouter_model_supports_cache_control(model: str) -> bool:
    model_lower: Final = model.lower()
    return any(supported_model.value in model_lower for supported_model in CacheControlSupportedModels)


def _declared_efforts(model: str) -> tuple[str, ...]:
    lowered: Final = model.lower()
    spellings: Final = (model, model.partition(":")[0], lowered, lowered.partition(":")[0])
    keys: Final = tuple(f"openrouter/{name}" for name in spellings)
    loaded: Final = (declared_reasoning_efforts_for_map_key(key) for key in keys)
    bundled: Final = (
        declared_reasoning_efforts(litellm.utils.get_bundled_model_cost_map().get(key, {})) for key in keys
    )
    return next(filter(None, chain(loaded, bundled)), ())


def _effort_every_routed_model_accepts(request: Mapping[str, object]) -> Mapping[str, object]:
    requested: Final = request.get("reasoning_effort")
    model: Final = request.get("model")
    if not isinstance(requested, str) or not isinstance(model, str):
        return {}
    accepted: Final = nearest_declared_reasoning_effort(requested, _declared_efforts(model))
    listed: Final = request.get("models")
    fallbacks: Final = _MODEL_LIST.validate_python(listed) if isinstance(listed, (list, tuple)) else ()
    fallback_efforts: Final = (
        nearest_declared_reasoning_effort(accepted, _declared_efforts(name))
        for name in fallbacks
        if isinstance(name, str)
    )
    return {
        "reasoning_effort": min(
            (accepted, *fallback_efforts), key=lambda effort: REASONING_EFFORT_STRENGTH_RANK.get(effort, 0)
        )
    }


class OpenrouterConfig(OpenAIGPTConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Include reasoning parameters regardless of model-map capabilities.
        """
        supported_params: Final = super().get_supported_openai_params(model=model)
        return list(dict.fromkeys([*supported_params, "reasoning_effort", "thinking"]))

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        mapped_openai_params: Final = super().map_openai_params(non_default_params, optional_params, model, drop_params)

        # OpenRouter-only parameters
        extra_body: Final = {}
        transforms: Final = non_default_params.pop("transforms", None)
        models: Final = non_default_params.pop("models", None)
        route: Final = non_default_params.pop("route", None)
        if transforms is not None:
            extra_body["transforms"] = transforms
        if models is not None:
            extra_body["models"] = models
        if route is not None:
            extra_body["route"] = route
        mapped_openai_params["extra_body"] = extra_body  # openai client supports `extra_body` param
        return mapped_openai_params

    def _supports_cache_control_in_content(self, model: str) -> bool:
        """
        Check if the model supports cache_control in content blocks.

        Returns:
            bool: True if model supports cache_control (Claude or Gemini models)
        """
        return openrouter_model_supports_cache_control(model)

    def remove_cache_control_flag_from_messages_and_tools(
        self,
        model: str,
        messages: list[AllMessageValues],
        tools: list["ChatCompletionToolParam"] | None = None,
    ) -> tuple[list[AllMessageValues], list["ChatCompletionToolParam"] | None]:
        if self._supports_cache_control_in_content(model):
            return messages, tools
        else:
            return super().remove_cache_control_flag_from_messages_and_tools(model, messages, tools)

    def _move_cache_control_to_content(self, messages: list[AllMessageValues]) -> list[AllMessageValues]:
        """
        Move cache_control from message level to content blocks.
        OpenRouter requires cache_control to be inside content blocks, not at message level.

        To avoid exceeding Anthropic's limit of 4 cache breakpoints, cache_control is only
        added to the LAST content block in each message.
        """
        transformed_messages: Final[list[AllMessageValues]] = []
        for message in messages:
            message_dict = dict(message)
            cache_control = message_dict.pop("cache_control", None)

            if cache_control is not None:
                content = message_dict.get("content")

                if isinstance(content, list):
                    # Content is already a list, add cache_control only to the last block
                    if len(content) > 0:
                        content_copy = []
                        for i, block in enumerate(content):
                            block_dict = dict(block)
                            # Only add cache_control to the last content block
                            if i == len(content) - 1:
                                block_dict["cache_control"] = cache_control
                            content_copy.append(block_dict)
                        message_dict["content"] = content_copy
                else:
                    # Content is a string, convert to structured format
                    message_dict["content"] = [
                        {
                            "type": "text",
                            "text": content,
                            "cache_control": cache_control,
                        }
                    ]

            # Cast back to AllMessageValues after modification
            transformed_messages.append(cast(AllMessageValues, message_dict))

        return transformed_messages

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        """
        Transform the overall request to be sent to the API.

        Returns:
            dict: The transformed request. Sent as the body of the API call.
        """
        if self._supports_cache_control_in_content(model):
            messages = self._move_cache_control_to_content(messages)

        extra_body: Final = optional_params.pop("extra_body", {})
        response: Final = super().transform_request(model, messages, optional_params, litellm_params, headers)
        response.update(extra_body)

        # ALWAYS add usage parameter to get cost data from OpenRouter
        # This ensures cost tracking works for all OpenRouter models
        if "usage" not in response:
            response["usage"] = {"include": True}

        return {**response, **_effort_every_routed_model_accepts(_JSON_OBJECT.validate_python(response))}

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        return {**extra_body, **_effort_every_routed_model_accepts({**request, **extra_body})}

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: "LiteLLMLoggingObj",
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        """
        Transform the response from OpenRouter API.

        Extracts cost information from response headers if available.

        Returns:
            ModelResponse: The transformed response with cost information.
        """
        # Call parent transform_response to get the standard ModelResponse
        model_response = super().transform_response(
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )

        # Extract cost from OpenRouter response body
        # OpenRouter returns cost information in the usage object when usage.include=true
        response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())
        try:
            response_provider: Final = response_json.get("provider")
            if isinstance(response_provider, str) and response_provider:
                set_hidden_params(
                    model_response,
                    {**(get_hidden_params(model_response) or {}), "upstream_provider": response_provider},
                )
            if "usage" in response_json and response_json["usage"]:
                response_cost: Final = _JSON_OBJECT.validate_python(response_json["usage"]).get("cost")
                if response_cost is not None:
                    # Store cost in hidden params for the cost calculator to use
                    if not hasattr(model_response, HIDDEN_PARAMS_ATTR):
                        set_hidden_params(model_response, {})
                    cost_hidden_params: Final = (
                        cast(  # cast-ok: preserve mapping operations on dynamic response metadata
                            dict[str, object], getattr(model_response, HIDDEN_PARAMS_ATTR)
                        )
                    )
                    if "additional_headers" not in cost_hidden_params:
                        cost_hidden_params["additional_headers"] = {}
                    additional_headers: Final = cast(  # cast-ok: preserve mapping operations on response metadata
                        dict[str, object], cost_hidden_params["additional_headers"]
                    )
                    reported_cost: Final = (
                        finite_cost(float(response_cost)) if isinstance(response_cost, str | int | float) else None
                    )
                    if reported_cost is not None:
                        additional_headers["llm_provider-x-litellm-response-cost"] = reported_cost
        except Exception:
            # If we can't extract cost, continue without it - don't fail the response
            pass

        response_error: Final = _non_streaming_error(response_json, raw_response.headers)
        if response_error is not None:
            failed_attempt: Final = logging_obj.served_round(model_response)
            logging_obj.record_served_rounds_for_failure(() if failed_attempt is None else (failed_attempt,))
            raise response_error

        return model_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return OpenRouterException(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> "OpenRouterChatCompletionStreamingHandler":
        return OpenRouterChatCompletionStreamingHandler(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_base=target.api_base
            or litellm.api_base
            or get_secret_str("OPENROUTER_API_BASE")
            or "https://openrouter.ai/api/v1",
            api_key=target.api_key
            or litellm.api_key
            or litellm.openrouter_key
            or get_secret_str("OPENROUTER_API_KEY")
            or get_secret_str("OR_API_KEY"),
            headers={
                "HTTP-Referer": get_secret_str("OR_SITE_URL") or "https://litellm.ai",
                "X-Title": get_secret_str("OR_APP_NAME") or "liteLLM",
                **(target.headers or litellm.headers or {}),
            },
            optional_params=with_class_defaults(
                target.optional_params, type(self).get_config(), merged_keys=frozenset({"extra_body"})
            ),
        )


class OpenRouterChatCompletionStreamingHandler(BaseModelResponseIterator):
    def chunk_parser(self, chunk: dict) -> ModelResponseStream:
        try:
            ## HANDLE ERROR IN CHUNK ##
            if "error" in chunk:
                error_chunk: Final = chunk["error"]
                error_message: Final = OpenRouterErrorMessage(
                    message="Message: {}, Metadata: {}, User ID: {}".format(
                        error_chunk["message"],
                        error_chunk.get("metadata", {}),
                        error_chunk.get("user_id", ""),
                    ),
                    code=error_chunk["code"],
                    metadata=error_chunk.get("metadata", {}),
                )
                raise OpenRouterException(
                    message=error_message["message"],
                    status_code=error_message["code"],
                    headers=error_message["metadata"].get("headers", {}),
                    body=error_chunk if isinstance(error_chunk, dict) else None,
                )

            new_choices: Final = []
            for choice in chunk["choices"]:
                choice["delta"]["reasoning_content"] = choice["delta"].get("reasoning")
                new_choices.append(choice)
            model_response: Final = ModelResponseStream(
                id=chunk["id"],
                object="chat.completion.chunk",
                created=chunk["created"],
                usage=chunk.get("usage"),
                model=chunk["model"],
                choices=new_choices,
            )
            typed_chunk: Final[Mapping[str, object]] = cast(  # cast-ok: stream chunks are decoded JSON objects
                Mapping[str, object], chunk
            )
            upstream_provider: Final[object] = typed_chunk.get("provider")
            if isinstance(upstream_provider, str) and upstream_provider:
                set_hidden_params(model_response, {"upstream_provider": upstream_provider})
        except KeyError as e:
            raise OpenRouterException(
                message=f"KeyError: {e}, Got unexpected response from OpenRouter: {chunk}",
                status_code=400,
                headers={"Content-Type": "application/json"},
            )
        except Exception as e:
            raise e
        else:
            return model_response
