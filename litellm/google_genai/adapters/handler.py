from collections.abc import AsyncIterator, Coroutine, Mapping
from typing import Final, cast

from openai.types.chat import ChatCompletionStreamOptionsParam
from typing_extensions import TypedDict

import litellm
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.call_kwargs import optional_str
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.types.google_genai.adapters import GenerateContentCompletionKwargs
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CustomPricingLiteLLMParams, ModelResponse

from .transformation import GoogleGenAIAdapter

# Initialize adapter
GOOGLE_GENAI_ADAPTER: Final = GoogleGenAIAdapter()
CUSTOM_PRICING_PARAMS: Final = frozenset(CustomPricingLiteLLMParams.model_fields)


class _TranslatedCompletionKwargs(TypedDict, total=False, extra_items=object):
    pass


def _mark_failure_logged_by_inner_completion(adapter_kwargs: Mapping[str, object]) -> None:
    outer_logging_obj: Final = adapter_kwargs.get("litellm_logging_obj")
    if isinstance(outer_logging_obj, LiteLLMLoggingObj):
        outer_logging_obj.mark_logging_complete(event_type="sync_failure")
        outer_logging_obj.mark_logging_complete(event_type="async_failure")


def _adapter_stream_options(
    requested: object, model: str, litellm_params: GenericLiteLLMParams | None
) -> ChatCompletionStreamOptionsParam | None:
    match requested:
        case {"include_usage": True}:
            return {"include_usage": True}
        case Mapping():
            return None
        case _:
            custom_provider: Final = optional_str(attribute_or_none(litellm_params, "custom_llm_provider"))
            try:
                _, provider, _, _ = get_llm_provider(model=model, custom_llm_provider=custom_provider)
            except BadRequestError:
                return {"include_usage": True}
            # These completion adapters reject the option before opening the stream.
            return None if provider in ("bytez", "oci") else {"include_usage": True}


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

        completion_kwargs: Final = dict[str, object](completion_request)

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

        if isinstance(custom_logging_obj, LiteLLMLoggingObj):
            completion_kwargs["litellm_logging_obj"] = custom_logging_obj
            completion_kwargs["litellm_call_id"] = custom_logging_obj.litellm_call_id
            completion_kwargs.update(
                {key: value for key, value in (extra_kwargs or {}).items() if key in CUSTOM_PRICING_PARAMS}
            )

        if stream:
            completion_kwargs["stream"] = stream
            stream_options: Final = _adapter_stream_options(
                (extra_kwargs or {}).get("stream_options"), model, litellm_params
            )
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
                generate_content_response = GOOGLE_GENAI_ADAPTER.translate_completion_to_generate_content(
                    cast(ModelResponse, completion_response)
                )
                return generate_content_response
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
            generate_content_response = GOOGLE_GENAI_ADAPTER.translate_completion_to_generate_content(
                cast(ModelResponse, completion_response)
            )
            return generate_content_response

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
                generate_content_response = GOOGLE_GENAI_ADAPTER.translate_completion_to_generate_content(
                    cast(ModelResponse, completion_response)
                )
                return generate_content_response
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
            generate_content_response = GOOGLE_GENAI_ADAPTER.translate_completion_to_generate_content(
                cast(ModelResponse, completion_response)
            )
            return generate_content_response
