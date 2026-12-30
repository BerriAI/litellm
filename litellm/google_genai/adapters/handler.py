from collections.abc import AsyncIterator, Coroutine, Iterator, Mapping
from typing import Final, cast

from openai.types.chat import ChatCompletionStreamOptionsParam
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

import litellm
from litellm.cost.shared.guardrail_cost import object_mapping
from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict
from litellm.litellm_core_utils.hidden_params import (
    fireworks_provider_headers,
    fireworks_provider_headers_hidden_params,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.routing_common_utils import (
    CALLER_SET_PARAM_NAMES_KEY,
    DEPLOYMENT_PROVIDER_PARAMS_KWARG,
    ROUTER_ONLY_CALL_KWARGS,
)
from litellm.llms.anthropic.messages.utils import proxy_sub_call_logging_kwargs
from litellm.llms.base_llm.google_genai.transformation import GENERATE_CONTENT_REQUEST_TOP_LEVEL_FIELDS
from litellm.types.google_genai.adapters import GenerateContentCompletionKwargs
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CallTypes, CustomPricingLiteLLMParams, ModelResponse
from litellm.utils import get_non_default_completion_params

from .transformation import GoogleGenAIAdapter, GoogleGenAISSEStream

# Initialize adapter
GOOGLE_GENAI_ADAPTER: Final = GoogleGenAIAdapter()
CUSTOM_PRICING_PARAMS: Final = frozenset(CustomPricingLiteLLMParams.model_fields)
_GENERATE_CONTENT_REQUEST_SHAPE_KWARGS: Final = frozenset(
    {
        CallTypes.generate_content.value,
        CallTypes.agenerate_content.value,
        CallTypes.generate_content_stream.value,
        CallTypes.agenerate_content_stream.value,
        "contents",
        "model",
        "config",
        "generationConfig",
        "generation_config",
        "systemInstruction",
        "system_instruction",
        "tools",
        "toolConfig",
        "tool_config",
    }
)
_GENERATE_CONTENT_ONLY_KWARGS: Final = _GENERATE_CONTENT_REQUEST_SHAPE_KWARGS | frozenset(
    {
        *GENERATE_CONTENT_REQUEST_TOP_LEVEL_FIELDS,
        "safety_settings",
        "cached_content",
        "continuation_token",
        "cacheControl",
        "cache_control",
        "serviceTier",
        "service_tier",
        "store",
        "modelArmorConfig",
        "model_armor_config",
        "outputConfig",
        "output_config",
    }
)
_RESPONSE_CACHE_CONTROLS: Final = ("cache", "caching")


class _TranslatedCompletionKwargs(TypedDict, total=False, extra_items=object):
    pass


def _mark_failure_logged_by_inner_completion(adapter_kwargs: Mapping[str, object]) -> None:
    outer_logging_obj: Final = adapter_kwargs.get("litellm_logging_obj")
    if isinstance(outer_logging_obj, LiteLLMLoggingObj):
        outer_logging_obj.mark_logging_complete(event_type="sync_failure")
        outer_logging_obj.mark_logging_complete(event_type="async_failure")


_ABSENT: Final = object()
_FIELD_NAMES: Final = TypeAdapter(tuple[str, ...])


def _field_names(value: object) -> frozenset[str] | None:
    try:
        return frozenset(_FIELD_NAMES.validate_python(value, strict=True))
    except ValidationError:
        return None


def _recorded_caller_set_names(extra_kwargs: Mapping[str, object]) -> frozenset[str] | None:
    proxy_request: Final = object_mapping(extra_kwargs.get("proxy_server_request"))
    return _field_names(proxy_request.get(CALLER_SET_PARAM_NAMES_KEY)) if proxy_request is not None else None


def _caller_request_fields(extra_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    proxy_request: Final = object_mapping(extra_kwargs.get("proxy_server_request"))
    body: Final = object_mapping(proxy_request.get("body")) if proxy_request is not None else None
    if body is None:
        return {}
    caller_set: Final = _recorded_caller_set_names(extra_kwargs)
    if caller_set is None:
        return body
    return {key: value for key, value in body.items() if key in caller_set}


def _deployment_provider_params(extra_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = object_mapping(extra_kwargs.get(DEPLOYMENT_PROVIDER_PARAMS_KWARG))
    return params if params is not None else {}


def _params_the_caller_did_not_set(
    merged: Mapping[str, object], caller_fields: Mapping[str, object], deployment: Mapping[str, object]
) -> Iterator[tuple[str, object]]:
    for key, value in merged.items():
        if caller_fields.get(key, _ABSENT) != value:
            yield key, value
        elif key in deployment:
            yield key, deployment[key]


def _provider_specific_params(
    extra_kwargs: Mapping[str, object], translated: Mapping[str, object]
) -> Mapping[str, object]:
    never_forwarded: Final = ROUTER_ONLY_CALL_KWARGS | {DEPLOYMENT_PROVIDER_PARAMS_KWARG} | translated.keys()
    kept_out_of_the_request: Final = never_forwarded | _GENERATE_CONTENT_ONLY_KWARGS
    gemini_named_provider_params: Final = (
        _GENERATE_CONTENT_ONLY_KWARGS - _GENERATE_CONTENT_REQUEST_SHAPE_KWARGS - never_forwarded
    )
    deployment: Final = _deployment_provider_params(extra_kwargs)
    forwarded: Final = dict(
        _params_the_caller_did_not_set(
            get_non_default_completion_params(extra_kwargs), _caller_request_fields(extra_kwargs), deployment
        )
    )
    from_request: Final = {key: value for key, value in forwarded.items() if key not in kept_out_of_the_request}
    from_deployment: Final = {key: value for key, value in deployment.items() if key in gemini_named_provider_params}
    gemini_named_from_request: Final = (
        {key: value for key, value in forwarded.items() if key in gemini_named_provider_params}
        if _recorded_caller_set_names(extra_kwargs) is not None
        else {}
    )
    return {**from_request, **from_deployment, **gemini_named_from_request}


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


def _adapter_stream_options(requested: object) -> ChatCompletionStreamOptionsParam | None:
    match requested:
        case {"include_usage": True}:
            return {"include_usage": True}
        case Mapping():
            return None
        case _:
            return {"include_usage": True}


def _generate_content_response(
    completion_response: object, adapter_kwargs: Mapping[str, object], *, logged_by_inner_completion: bool = False
) -> dict[str, object]:  # mutable-ok: the generateContent body the handlers already return
    outer_logging_obj: Final = adapter_kwargs.get("litellm_logging_obj")
    bridged_headers: Final = fireworks_provider_headers(completion_response)
    if isinstance(outer_logging_obj, LiteLLMLoggingObj):
        outer_logging_obj.record_bridged_provider_headers(bridged_headers)
        if logged_by_inner_completion:
            outer_logging_obj.record_success_logged_by_inner_completion(
                get_hidden_params_dict(completion_response).get("response_cost")
            )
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
    ) -> GenerateContentCompletionKwargs:
        """Prepare kwargs for litellm.completion/acompletion"""

        # Transform generate_content request to completion format
        completion_request: Final = GOOGLE_GENAI_ADAPTER.translate_generate_content_to_completion(
            model=model,
            contents=contents,
            config=config,
            litellm_params=litellm_params,
            **(extra_kwargs or {}),
        )

        completion_kwargs: Final = dict[str, object](
            {
                **completion_request,
                **(_provider_specific_params(extra_kwargs, completion_request) if extra_kwargs is not None else {}),
            }
        )

        # Forward extra_kwargs that should be passed to completion call
        if extra_kwargs is not None:
            # Forward metadata for custom callback
            if "metadata" in extra_kwargs:
                completion_kwargs["metadata"] = extra_kwargs["metadata"]
            # Forward extra_headers for providers that require custom headers (e.g., github_copilot)
            if "extra_headers" in extra_kwargs:
                completion_kwargs["extra_headers"] = extra_kwargs["extra_headers"]
            if "proxy_server_request" in extra_kwargs:
                completion_kwargs["proxy_server_request"] = extra_kwargs["proxy_server_request"]
            if "litellm_metadata" in extra_kwargs:
                completion_kwargs["litellm_metadata"] = extra_kwargs["litellm_metadata"]
            # The inner completion call is the one the response cache serves, so it keeps the caller's
            # cache controls, such as the namespace that keeps one tenant's replies from another's
            completion_kwargs.update(
                {key: extra_kwargs[key] for key in _RESPONSE_CACHE_CONTROLS if key in extra_kwargs}
            )
            if extra_kwargs.get("timeout") is not None:
                completion_kwargs.update({"timeout": extra_kwargs["timeout"]})

        if isinstance(custom_logging_obj, LiteLLMLoggingObj):
            completion_kwargs["litellm_logging_obj"] = custom_logging_obj
            completion_kwargs["litellm_call_id"] = custom_logging_obj.litellm_call_id
            completion_kwargs.update(
                {key: value for key, value in (extra_kwargs or {}).items() if key in CUSTOM_PRICING_PARAMS}
            )

        else:
            completion_kwargs.update(_parent_logging_controls(extra_kwargs or {}, completion_kwargs))

        if stream:
            completion_kwargs["stream"] = stream
            stream_options: Final = _adapter_stream_options((extra_kwargs or {}).get("stream_options"))
            if stream_options is not None:
                completion_kwargs["stream_options"] = stream_options

        return GenerateContentCompletionKwargs(**_TranslatedCompletionKwargs(**completion_kwargs))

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

        try:
            completion_response: Final = await litellm.acompletion(**completion_kwargs)
        except Exception:
            _mark_failure_logged_by_inner_completion(kwargs)
            raise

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
            return _generate_content_response(
                completion_response, kwargs, logged_by_inner_completion=custom_logging_obj is None
            )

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
        )

        try:
            completion_response: Final = litellm.completion(**completion_kwargs)
        except Exception:
            _mark_failure_logged_by_inner_completion(kwargs)
            raise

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
            return _generate_content_response(
                completion_response, kwargs, logged_by_inner_completion=custom_logging_obj is None
            )
