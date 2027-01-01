from collections.abc import AsyncIterator, Coroutine, Iterable, Mapping
from typing import Final, cast

from openai.types.chat import ChatCompletionStreamOptionsParam
from typing_extensions import TypedDict

import litellm
from litellm.litellm_core_utils.hidden_params import (
    fireworks_provider_headers,
    fireworks_provider_headers_hidden_params,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.rules import Rules
from litellm.llms.anthropic.messages.utils import proxy_sub_call_logging_kwargs
from litellm.types.google_genai.adapters import GenerateContentCompletionKwargs
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CallTypes, CustomPricingLiteLLMParams, ModelResponse

from .transformation import GoogleGenAIAdapter, GoogleGenAISSEStream

# Initialize adapter
GOOGLE_GENAI_ADAPTER: Final = GoogleGenAIAdapter()
CUSTOM_PRICING_PARAMS: Final = frozenset(CustomPricingLiteLLMParams.model_fields)
_RESPONSE_CACHE_CONTROLS: Final = ("cache", "caching")


class _TranslatedCompletionKwargs(TypedDict, total=False, extra_items=object):
    pass


_FORWARDED_REQUEST_KEYS: Final = (
    "metadata",
    "litellm_metadata",
    "proxy_server_request",
    "extra_headers",
    "litellm_logging_obj",
    "litellm_call_id",
    "litellm_session_id",
    "no-log",
)


def _message_text(messages: Iterable[Mapping[str, object]]) -> str:
    return "".join(content for message in messages if isinstance(content := message.get("content"), str))


def _run_pre_call_rules(logging_obj: LiteLLMLoggingObj, messages: Iterable[Mapping[str, object]], model: str) -> None:
    try:
        Rules().pre_call_rules(input=_message_text(messages), model=model)
    except Exception:
        logging_obj.mark_logging_complete(event_type="sync_failure")
        logging_obj.mark_logging_complete(event_type="async_failure")
        raise


def _forwarded_request_kwargs(
    request_kwargs: Mapping[str, object], custom_logging_obj: LiteLLMLoggingObj | None
) -> Mapping[str, object]:
    forwarded: Final = {key: request_kwargs[key] for key in _FORWARDED_REQUEST_KEYS if key in request_kwargs}
    if not isinstance(custom_logging_obj, LiteLLMLoggingObj):
        return forwarded
    return {
        **forwarded,
        **{key: value for key, value in request_kwargs.items() if key in CUSTOM_PRICING_PARAMS},
        "litellm_logging_obj": custom_logging_obj,
        "litellm_call_id": custom_logging_obj.litellm_call_id,
    }


def _parent_logging_controls(
    parent_kwargs: Mapping[str, object], completion_kwargs: Mapping[str, object]
) -> Mapping[str, object]:
    """The inner completion call writes the log, so it gets the request's message-logging, callback and
    ``no-log`` settings, which the proxy stamps on the outer call from the team's or key's settings."""
    controls: Final = {
        **{key: value for key, value in proxy_sub_call_logging_kwargs(parent_kwargs).items() if value is not None},
        **({"no-log": parent_kwargs["no-log"]} if "no-log" in parent_kwargs else {}),
    }
    return {
        key: value for key, value in controls.items() if key != "proxy_server_request" and key not in completion_kwargs
    }


def _response_cache_controls(request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **{key: request_kwargs[key] for key in _RESPONSE_CACHE_CONTROLS if key in request_kwargs},
        **({"timeout": request_kwargs["timeout"]} if request_kwargs.get("timeout") is not None else {}),
    }


def _adapter_stream_options(requested: object) -> ChatCompletionStreamOptionsParam | None:
    match requested:
        case {"include_usage": True}:
            return {"include_usage": True}
        case Mapping():
            return None
        case _:
            return {"include_usage": True}


def _generate_content_response(
    completion_response: object, adapter_kwargs: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: the generateContent body the handlers already return
    outer_logging_obj: Final = adapter_kwargs.get("litellm_logging_obj")
    bridged_headers: Final = fireworks_provider_headers(completion_response)
    if isinstance(outer_logging_obj, LiteLLMLoggingObj):
        outer_logging_obj.record_bridged_provider_headers(bridged_headers)
    return GOOGLE_GENAI_ADAPTER.translate_completion_to_generate_content(
        cast(ModelResponse, completion_response)  # cast-ok: acompletion returned a non-stream response
    )


class GenerateContentToCompletionHandler:
    """Handler for transforming generate_content calls to completion format when provider config is None"""

    @staticmethod
    def _prepare_completion_kwargs(
        model: str,
        contents: list[dict[str, object]] | dict[str, object],
        config: dict[str, object] | None = None,
        stream: object = False,
        litellm_params: GenericLiteLLMParams | None = None,
        extra_kwargs: Mapping[str, object] | None = None,
        custom_logging_obj: LiteLLMLoggingObj | None = None,
        completion_call_type: CallTypes = CallTypes.acompletion,
    ) -> GenerateContentCompletionKwargs:
        """Prepare kwargs for litellm.completion/acompletion"""

        request_kwargs: Final = extra_kwargs or {}
        completion_request: Final = GOOGLE_GENAI_ADAPTER.translate_generate_content_to_completion(
            model=model,
            contents=contents,
            config=config,
            litellm_params=litellm_params,
            **request_kwargs,
        )
        stream_options: Final = _adapter_stream_options(request_kwargs.get("stream_options")) if stream else None
        forwarded_kwargs: Final = _forwarded_request_kwargs(request_kwargs, custom_logging_obj)
        logging_obj: Final = forwarded_kwargs.get("litellm_logging_obj")
        plain_adapter_logging_obj: Final = logging_obj if custom_logging_obj is None else None
        if isinstance(plain_adapter_logging_obj, LiteLLMLoggingObj):
            plain_adapter_logging_obj.set_logged_call_type(completion_call_type.value)
        if isinstance(logging_obj, LiteLLMLoggingObj):
            logging_obj.apply_adapter_request(completion_request["messages"], stream_options)
        request_completion_kwargs: Final = {
            **completion_request,
            **forwarded_kwargs,
            **_response_cache_controls(request_kwargs),
            **({"stream": True} if stream else {}),
            **({"stream_options": stream_options} if stream_options is not None else {}),
        }
        parent_logging_controls: Final = (
            {}
            if isinstance(custom_logging_obj, LiteLLMLoggingObj)
            else _parent_logging_controls(request_kwargs, request_completion_kwargs)
        )
        completion_kwargs: Final = GenerateContentCompletionKwargs(
            **_TranslatedCompletionKwargs(**{**request_completion_kwargs, **parent_logging_controls})
        )
        messages: Final = completion_kwargs.get("messages", ())
        if isinstance(plain_adapter_logging_obj, LiteLLMLoggingObj) and messages and Rules.has_pre_call_rules():
            _run_pre_call_rules(plain_adapter_logging_obj, messages, model)

        return completion_kwargs

    @staticmethod
    async def async_generate_content_handler(
        model: str,
        contents: list[dict[str, object]] | dict[str, object],
        litellm_params: GenericLiteLLMParams,
        config: dict[str, object] | None = None,
        stream: object = False,
        custom_logging_obj: LiteLLMLoggingObj | None = None,
        **kwargs: object,
    ) -> dict[str, object] | AsyncIterator[bytes]:
        """Handle generate_content call asynchronously using completion adapter"""

        completion_kwargs: Final = GenerateContentToCompletionHandler._prepare_completion_kwargs(
            model=model,
            contents=contents,
            config=config,
            stream=stream,
            litellm_params=litellm_params,
            extra_kwargs=kwargs,
            custom_logging_obj=custom_logging_obj,
        )

        completion_response: Final = await litellm.acompletion(**completion_kwargs)

        if stream:
            # Check if completion_response is actually a stream or a ModelResponse
            # This can happen in error cases or when stream is not properly supported
            if not hasattr(completion_response, "__aiter__"):
                # If it's not a stream, treat it as a regular response
                return _generate_content_response(completion_response, kwargs)
            else:
                # Transform streaming completion response to generate_content format
                transformed_stream: Final = GOOGLE_GENAI_ADAPTER.translate_completion_output_params_streaming(
                    completion_response
                )
                if transformed_stream is not None:
                    bridged: Final = fireworks_provider_headers_hidden_params(completion_response)
                    return GoogleGenAISSEStream(transformed_stream, bridged)
                raise ValueError("Failed to transform streaming response")
        else:
            # Transform completion response back to generate_content format
            return _generate_content_response(completion_response, kwargs)

    @staticmethod
    def generate_content_handler(
        model: str,
        contents: list[dict[str, object]] | dict[str, object],
        litellm_params: GenericLiteLLMParams,
        config: dict[str, object] | None = None,
        stream: object = False,
        _is_async: bool = False,
        custom_logging_obj: LiteLLMLoggingObj | None = None,
        **kwargs: object,
    ) -> dict[str, object] | AsyncIterator[bytes] | Coroutine[None, None, dict[str, object] | AsyncIterator[bytes]]:
        """Handle generate_content call using completion adapter"""

        if _is_async:
            return GenerateContentToCompletionHandler.async_generate_content_handler(
                model=model,
                contents=contents,
                config=config,
                stream=stream,
                litellm_params=litellm_params,
                custom_logging_obj=custom_logging_obj,
                **kwargs,
            )

        completion_kwargs: Final = GenerateContentToCompletionHandler._prepare_completion_kwargs(
            model=model,
            contents=contents,
            config=config,
            stream=stream,
            litellm_params=litellm_params,
            extra_kwargs=kwargs,
            custom_logging_obj=custom_logging_obj,
            completion_call_type=CallTypes.completion,
        )

        completion_response: Final = litellm.completion(**completion_kwargs)

        if stream:
            # Check if completion_response is actually a stream or a ModelResponse
            # This can happen in error cases or when stream is not properly supported
            if not hasattr(completion_response, "__iter__"):
                # If it's not a stream, treat it as a regular response
                return _generate_content_response(completion_response, kwargs)
            else:
                # Transform streaming completion response to generate_content format
                transformed_stream: Final = GOOGLE_GENAI_ADAPTER.translate_completion_output_params_streaming(
                    completion_response
                )
                if transformed_stream is not None:
                    return transformed_stream
                raise ValueError("Failed to transform streaming response")
        else:
            # Transform completion response back to generate_content format
            return _generate_content_response(completion_response, kwargs)
