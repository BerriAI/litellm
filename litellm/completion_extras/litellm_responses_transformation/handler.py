"""
Handler for transforming /chat/completions api requests to litellm.responses requests
"""

from collections.abc import AsyncIterable, Coroutine, Iterable, Mapping
from typing import (
    TYPE_CHECKING,
    Final,
    TypeAlias,
    Union,
    cast,  # noqa: TID251  # optional_params reaches the bridge as an untyped dict
)

import httpx
from typing_extensions import ReadOnly, TypedDict

from litellm.litellm_core_utils.call_kwargs import optional_str
from litellm.litellm_core_utils.chat_completion_agentic_loop import refused_turn_billed_on_failure
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.types.integrations.custom_logger import CHAT_COMPLETION_AGENTIC_SURFACE
from litellm.types.litellm_params import PROMPT_MANAGEMENT_APPLIED
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.proxy.guardrails.guardrail_hooks.headroom import HEADROOM_REQUEST_CONTEXT_KEY

if TYPE_CHECKING:
    from litellm import LiteLLMLoggingObj, ModelResponse

_PostProcessedStream: TypeAlias = object


class ResponsesToCompletionBridgeHandlerInputKwargs(TypedDict):
    model: ReadOnly[str]
    messages: ReadOnly[list]
    optional_params: ReadOnly[dict[str, object]]
    litellm_params: ReadOnly[dict[str, object]]
    headers: ReadOnly[dict[str, object]]
    model_response: ReadOnly["ModelResponse"]
    logging_obj: ReadOnly["LiteLLMLoggingObj"]
    custom_llm_provider: ReadOnly[str]
    encoding: ReadOnly[object]
    client: ReadOnly[object]


def _provider_response_headers(stream: object) -> httpx.Headers | None:
    from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator

    match stream:
        case BaseResponsesAPIStreamingIterator(response=httpx.Response(headers=headers)):
            return headers
        case _:
            return None


def _restore_routing_prefix(model: str, custom_llm_provider: str) -> str:
    """`responses()` runs `get_llm_provider()` itself, so hand back the prefixed model `completion()` started from."""
    return f"{custom_llm_provider}/{model}"


class ResponsesToCompletionBridgeHandler:
    def __init__(self):
        from .transformation import LiteLLMResponsesTransformationHandler

        super().__init__()
        self.transformation_handler = LiteLLMResponsesTransformationHandler()

    @staticmethod
    def _resolve_stream_flag(optional_params: dict[str, object], litellm_params: dict[str, object]) -> bool:
        stream = optional_params.get("stream")
        if stream is None:
            stream = litellm_params.get("stream", False)
        return bool(stream)

    @staticmethod
    def _is_preformatted_cached_chat_stream(result: object) -> bool:
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

        return isinstance(result, CustomStreamWrapper) and result.custom_llm_provider == "cached_response"

    @staticmethod
    def _coerce_response_object(
        response_obj: object,
        hidden_params: Mapping[object, object] | None,
    ) -> "ResponsesAPIResponse":
        if isinstance(response_obj, ResponsesAPIResponse):
            response = response_obj
        elif isinstance(response_obj, dict):
            try:
                response = ResponsesAPIResponse(**response_obj)
            except Exception:
                response = ResponsesAPIResponse.model_construct(**response_obj)
        else:
            raise ValueError("Unexpected responses stream payload")

        if hidden_params:
            existing: Final = getattr(response, "_hidden_params", None)
            if not isinstance(existing, dict) or not existing:
                setattr(response, "_hidden_params", dict(hidden_params))
            else:
                for key, value in hidden_params.items():
                    existing.setdefault(key, value)
        return response

    def _collect_response_from_stream(self, stream_iter: Iterable[object]) -> "ResponsesAPIResponse":
        for _ in stream_iter:
            pass

        completed: Final[object] = getattr(stream_iter, "completed_response", None)
        response_obj: Final[object] = getattr(completed, "response", None) if completed else None
        if response_obj is None:
            raise ValueError("Stream ended without a completed response")

        hidden_params: Final = getattr(stream_iter, "_hidden_params", None)
        response: Final = self._coerce_response_object(response_obj, hidden_params)
        if not isinstance(response, ResponsesAPIResponse):
            raise ValueError("Stream completed response is invalid")
        return response

    async def _collect_response_from_stream_async(self, stream_iter: AsyncIterable[object]) -> "ResponsesAPIResponse":
        async for _ in stream_iter:
            pass

        completed: Final[object] = getattr(stream_iter, "completed_response", None)
        response_obj: Final[object] = getattr(completed, "response", None) if completed else None
        if response_obj is None:
            raise ValueError("Stream ended without a completed response")

        hidden_params: Final = getattr(stream_iter, "_hidden_params", None)
        response: Final = self._coerce_response_object(response_obj, hidden_params)
        if not isinstance(response, ResponsesAPIResponse):
            raise ValueError("Stream completed response is invalid")
        return response

    def validate_input_kwargs(self, kwargs: Mapping[str, object]) -> ResponsesToCompletionBridgeHandlerInputKwargs:
        from litellm import LiteLLMLoggingObj
        from litellm.types.utils import ModelResponse

        typed_kwargs: Final = kwargs

        model: Final = typed_kwargs.get("model")
        if model is None or not isinstance(model, str):
            raise ValueError("model is required")

        custom_llm_provider: Final = typed_kwargs.get("custom_llm_provider")
        if custom_llm_provider is None or not isinstance(custom_llm_provider, str):
            raise ValueError("custom_llm_provider is required")

        messages: Final = typed_kwargs.get("messages")
        if messages is None or not isinstance(messages, list):
            raise ValueError("messages is required")

        optional_params: Final = typed_kwargs.get("optional_params")
        if optional_params is None or not isinstance(optional_params, dict):
            raise ValueError("optional_params is required")

        litellm_params: Final = typed_kwargs.get("litellm_params")
        if litellm_params is None or not isinstance(litellm_params, dict):
            raise ValueError("litellm_params is required")

        headers: Final = typed_kwargs.get("headers")
        if headers is None or not isinstance(headers, dict):
            raise ValueError("headers is required")

        model_response: Final = typed_kwargs.get("model_response")
        if model_response is None or not isinstance(model_response, ModelResponse):
            raise ValueError("model_response is required")

        logging_obj: Final = typed_kwargs.get("logging_obj")
        if logging_obj is None or not isinstance(logging_obj, LiteLLMLoggingObj):
            raise ValueError("logging_obj is required")

        return ResponsesToCompletionBridgeHandlerInputKwargs(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
            model_response=model_response,
            logging_obj=logging_obj,
            custom_llm_provider=custom_llm_provider,
            encoding=typed_kwargs.get("encoding"),
            client=typed_kwargs.get("client"),
        )

    def completion(
        self, *args: object, **kwargs: object
    ) -> Union[
        Coroutine[None, None, Union["ModelResponse", _PostProcessedStream]],
        "ModelResponse",
        _PostProcessedStream,
    ]:
        if kwargs.get("acompletion") is True:
            return self.acompletion(**kwargs)

        from litellm import responses
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

        validated_kwargs: Final = self.validate_input_kwargs(kwargs)
        model: Final = validated_kwargs["model"]
        messages: Final = validated_kwargs["messages"]
        optional_params = validated_kwargs["optional_params"]
        litellm_params: Final = validated_kwargs["litellm_params"]
        headers: Final = validated_kwargs["headers"]
        model_response: Final = validated_kwargs["model_response"]
        logging_obj: Final = validated_kwargs["logging_obj"]
        custom_llm_provider: Final = validated_kwargs["custom_llm_provider"]
        from .transformation import serves_anthropic_messages

        streams_reasoning_signatures: Final = serves_anthropic_messages(logging_obj)
        if kwargs.get("stream") is True and "stream" not in optional_params:
            optional_params = {**optional_params, "stream": True}
        logging_obj.record_bridged_chat_request(optional_params, litellm_params)

        request_data: Final = self.transformation_handler.transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
            litellm_logging_obj=logging_obj,
            client=validated_kwargs["client"],
        )

        # Set on request_data rather than passed as explicit kwargs: the spread of
        # `sanitized_litellm_params` already carries both, so passing them again
        # would raise a duplicate-keyword TypeError.
        request_data["custom_llm_provider"] = custom_llm_provider
        request_data["model"] = _restore_routing_prefix(model, custom_llm_provider)
        if kwargs.get("cache") is not None:
            request_data["cache"] = kwargs["cache"]
        if kwargs.get(HEADROOM_REQUEST_CONTEXT_KEY) is not None:
            request_data[HEADROOM_REQUEST_CONTEXT_KEY] = kwargs[HEADROOM_REQUEST_CONTEXT_KEY]
        result: Final = responses(**request_data, **PROMPT_MANAGEMENT_APPLIED)

        from litellm.types.utils import ModelResponse

        stream: Final = self._resolve_stream_flag(optional_params, litellm_params)
        json_mode: Final = kwargs.get("json_mode") is True
        if isinstance(result, ResponsesAPIResponse):
            with refused_turn_billed_on_failure(logging_obj, result):
                completed_response: Final = self.transformation_handler.transform_response(
                    model=model,
                    raw_response=result,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    request_data=request_data,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    encoding=validated_kwargs["encoding"],
                    api_key=optional_str(kwargs.get("api_key")),
                    json_mode=json_mode,
                )
            if not stream:
                return completed_response
            return self._completed_response_as_stream(
                response=completed_response,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
                json_mode=json_mode,
            )
        elif isinstance(result, ModelResponse):
            if not stream:
                return result
            return self._completed_response_as_stream(
                response=result,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
                json_mode=json_mode,
            )
        elif not stream:
            responses_api_response: Final = self._collect_response_from_stream(result)
            with refused_turn_billed_on_failure(logging_obj, responses_api_response):
                return self.transformation_handler.transform_response(
                    model=model,
                    raw_response=responses_api_response,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    request_data=request_data,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    encoding=validated_kwargs["encoding"],
                    api_key=optional_str(kwargs.get("api_key")),
                    json_mode=json_mode,
                )
        else:
            if self._is_preformatted_cached_chat_stream(result):
                return self._apply_post_stream_processing(result, model, custom_llm_provider)
            from .transformation import (
                is_structured_output_request,
                reasoning_origin_for,
                replays_responses_history,
            )

            completion_stream: Final = self.transformation_handler.get_model_response_iterator(
                streaming_response=result,
                sync_stream=True,
                json_mode=json_mode,
                structured_output=is_structured_output_request(
                    cast("Mapping[str, object]", optional_params)  # cast-ok: optional_params is an untyped dict
                ),
                reasoning_origin=reasoning_origin_for(custom_llm_provider, model),
                replays_openai_history=replays_responses_history(custom_llm_provider),
                streams_reasoning_signatures=streams_reasoning_signatures,
            )
            streamwrapper: Final = CustomStreamWrapper(
                completion_stream=completion_stream,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
                _response_headers=_provider_response_headers(result),
            )
            return self._apply_post_stream_processing(streamwrapper, model, custom_llm_provider)

    async def acompletion(self, *args: object, **kwargs: object) -> Union["ModelResponse", _PostProcessedStream]:
        from litellm import aresponses
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

        validated_kwargs: Final = self.validate_input_kwargs(kwargs)
        model: Final = validated_kwargs["model"]
        messages: Final = validated_kwargs["messages"]
        optional_params = validated_kwargs["optional_params"]
        litellm_params: Final = validated_kwargs["litellm_params"]
        headers: Final = validated_kwargs["headers"]
        model_response: Final = validated_kwargs["model_response"]
        logging_obj: Final = validated_kwargs["logging_obj"]
        custom_llm_provider: Final = validated_kwargs["custom_llm_provider"]
        from .transformation import serves_anthropic_messages

        streams_reasoning_signatures: Final = serves_anthropic_messages(logging_obj)
        if kwargs.get("stream") is True and "stream" not in optional_params:
            optional_params = {**optional_params, "stream": True}
        logging_obj.record_bridged_chat_request(optional_params, litellm_params)

        try:
            request_data: Final = self.transformation_handler.transform_request(
                model=model,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                headers=headers,
                litellm_logging_obj=logging_obj,
                client=validated_kwargs["client"],
            )
        except Exception as e:
            raise e

        # Set on request_data rather than passed as explicit kwargs: the spread of
        # `sanitized_litellm_params` already carries both, so passing them again
        # would raise a duplicate-keyword TypeError.
        request_data["custom_llm_provider"] = custom_llm_provider
        request_data["model"] = _restore_routing_prefix(model, custom_llm_provider)
        if kwargs.get("cache") is not None:
            request_data["cache"] = kwargs["cache"]
        if kwargs.get(HEADROOM_REQUEST_CONTEXT_KEY) is not None:
            request_data[HEADROOM_REQUEST_CONTEXT_KEY] = kwargs[HEADROOM_REQUEST_CONTEXT_KEY]
        result: Final = await aresponses(
            **request_data,
            **PROMPT_MANAGEMENT_APPLIED,
            aresponses=True,
            _agentic_loop_api_surface=CHAT_COMPLETION_AGENTIC_SURFACE,
        )

        from litellm.types.utils import ModelResponse

        stream: Final = self._resolve_stream_flag(optional_params, litellm_params)
        json_mode: Final = kwargs.get("json_mode") is True
        if isinstance(result, ResponsesAPIResponse):
            with refused_turn_billed_on_failure(logging_obj, result):
                completed_response: Final = self.transformation_handler.transform_response(
                    model=model,
                    raw_response=result,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    request_data=request_data,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    encoding=validated_kwargs["encoding"],
                    api_key=optional_str(kwargs.get("api_key")),
                    json_mode=json_mode,
                )
            if not stream:
                return completed_response
            return self._completed_response_as_stream(
                response=completed_response,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
                json_mode=json_mode,
            )
        elif isinstance(result, ModelResponse):
            if not stream:
                return result
            return self._completed_response_as_stream(
                response=result,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
                json_mode=json_mode,
            )
        elif not stream:
            responses_api_response: Final = await self._collect_response_from_stream_async(result)
            with refused_turn_billed_on_failure(logging_obj, responses_api_response):
                return self.transformation_handler.transform_response(
                    model=model,
                    raw_response=responses_api_response,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    request_data=request_data,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    encoding=validated_kwargs["encoding"],
                    api_key=optional_str(kwargs.get("api_key")),
                    json_mode=json_mode,
                )
        else:
            if self._is_preformatted_cached_chat_stream(result):
                return self._apply_post_stream_processing(result, model, custom_llm_provider)
            from .transformation import (
                is_structured_output_request,
                reasoning_origin_for,
                replays_responses_history,
            )

            completion_stream: Final = self.transformation_handler.get_model_response_iterator(
                streaming_response=result,
                sync_stream=False,
                json_mode=json_mode,
                structured_output=is_structured_output_request(
                    cast("Mapping[str, object]", optional_params)  # cast-ok: optional_params is an untyped dict
                ),
                reasoning_origin=reasoning_origin_for(custom_llm_provider, model),
                replays_openai_history=replays_responses_history(custom_llm_provider),
                streams_reasoning_signatures=streams_reasoning_signatures,
            )
            streamwrapper: Final = CustomStreamWrapper(
                completion_stream=completion_stream,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
                _response_headers=_provider_response_headers(result),
            )
            return self._apply_post_stream_processing(streamwrapper, model, custom_llm_provider)

    def _completed_response_as_stream(
        self,
        response: "ModelResponse",
        model: str,
        custom_llm_provider: str,
        logging_obj: "LiteLLMLoggingObj",
        json_mode: bool | None,
    ) -> _PostProcessedStream:
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
        from litellm.llms.base_llm.base_model_iterator import MockResponseIterator

        billed_cost: Final = (get_hidden_params(response) or {}).get("response_cost")
        streamwrapper: Final = CustomStreamWrapper(
            completion_stream=MockResponseIterator(model_response=response, json_mode=json_mode),
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
            response_cost=(
                float(billed_cost)
                if isinstance(billed_cost, (int, float)) and not isinstance(billed_cost, bool)
                else None
            ),
        )
        return self._apply_post_stream_processing(streamwrapper, model, custom_llm_provider)

    @staticmethod
    def _apply_post_stream_processing(
        stream: object,
        model: str,
        custom_llm_provider: str,
    ) -> _PostProcessedStream:
        """Apply provider-specific post-stream processing if available."""
        from litellm.types.utils import LlmProviders
        from litellm.utils import ProviderConfigManager

        try:
            provider_config: Final = ProviderConfigManager.get_provider_chat_config(
                model=model, provider=LlmProviders(custom_llm_provider)
            )
        except (ValueError, KeyError):
            return stream

        if provider_config is not None:
            return provider_config.post_stream_processing(stream)
        return stream


responses_api_bridge: Final = ResponsesToCompletionBridgeHandler()
