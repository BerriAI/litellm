"""
Handler for transforming responses api requests to litellm.completion requests
"""

import sys
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.caching.caching import responses_input_message_count, with_caller_message_count
from litellm.exceptions import (
    MalformedRequestFieldError,
    UnknownPreviousResponseError,
    UnresolvablePreviousResponseError,
)
from litellm.litellm_core_utils.allowed_tools_tool_choice import unenforced_allowed_tools_tool_choice
from litellm.litellm_core_utils.core_helpers import attribute_or_none, drops_unsupported_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.model_param_helper import embeds_thought_signature_in_tool_call_id
from litellm.litellm_core_utils.prompt_templates.common_utils import invalid_type_message, is_present_non_string
from litellm.responses.additional_tools import HoistedAdditionalTools, hoist_additional_tools
from litellm.responses.bridge_check import str_keyed_mapping
from litellm.responses.litellm_completion_transformation.client_tool_search import bridge_client_tool_search
from litellm.responses.litellm_completion_transformation.compaction_items import holds_compaction_summary
from litellm.responses.litellm_completion_transformation.compaction_trigger import (
    CompactionSummaryStream,
    as_compaction_reply,
    ends_in_compaction_trigger,
    with_trailing_compaction_trigger_as_summary_prompt,
    without_a_forced_tool,
)
from litellm.responses.litellm_completion_transformation.error_param import error_param_named_as_a_responses_field
from litellm.responses.litellm_completion_transformation.missing_role import missing_message_role
from litellm.responses.litellm_completion_transformation.session_handler import ResponsesSessionHandler, StoredTurns
from litellm.responses.litellm_completion_transformation.streaming_iterator import (
    LiteLLMCompletionStreamingIterator,
)
from litellm.responses.litellm_completion_transformation.tool_search import (
    has_client_tool_search,
    search_result_origin,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
    holds_an_earlier_reply,
    hosted_searches_sent,
    malformed_bridge_fields,
    previous_response_ids_metadata,
    previous_response_not_found,
    previous_response_refusal,
    with_compaction_items_as_params,
)
from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator
from litellm.types.llms.openai import (
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
)
from litellm.types.utils import ModelResponse

_REQUEST_KWARGS_ADAPTER: Final = TypeAdapter(dict[str, object])
_NO_REQUEST_KWARGS: Final[Mapping[str, object]] = MappingProxyType({})


def _chat_verbosity(responses_api_request: Mapping[str, object]) -> Mapping[str, object]:
    match responses_api_request.get("text"):
        case {"verbosity": str() as verbosity}:
            return {"verbosity": verbosity}
        case _:
            return {}


class _ExplicitTransformArgs(TypedDict):
    model: ReadOnly[str]
    input: ReadOnly[str | ResponseInputParam]
    caller_input: ReadOnly[str | ResponseInputParam]
    names_non_string_fields: ReadOnly[bool]
    responses_api_request: ReadOnly[ResponsesAPIOptionalRequestParams]
    custom_llm_provider: ReadOnly[str | None]
    stream: ReadOnly[bool | None]
    extra_headers: ReadOnly[Mapping[str, object] | None]


def _chat_completion_request(
    explicit: _ExplicitTransformArgs, request_kwargs: Mapping[str, object]
) -> dict[str, object]:
    return {
        **LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            **explicit, **{key: value for key, value in request_kwargs.items() if key not in explicit}
        ),
        **_chat_verbosity(explicit["responses_api_request"]),
    }


def _proxy_database_connected() -> bool:
    return attribute_or_none(sys.modules.get("litellm.proxy.proxy_server"), "prisma_client") is not None


def _stored_turns_need_aresponses(
    client_response_ids: tuple[str, ...], model: str, provider: str | None
) -> UnresolvablePreviousResponseError:
    message: Final = (
        f"Previous response with id '{client_response_ids[-1]}' can only be continued with `litellm.aresponses()` in "
        "this process. Its conversation is rebuilt from the LiteLLM proxy's database, which only the proxy's event "
        "loop can query."
    )
    return previous_response_refusal(client_response_ids)(
        message=message,
        model=model,
        llm_provider=provider,
        body={"message": message, "type": "invalid_request_error", "param": "previous_response_id", "code": None},
    )


def _sync_follow_up_refusal(
    client_response_ids: tuple[str, ...], model: str, provider: str | None
) -> UnresolvablePreviousResponseError:
    return (
        _stored_turns_need_aresponses(client_response_ids, model, provider)
        if _proxy_database_connected()
        else previous_response_not_found(client_response_ids, model, provider)
    )


def _invalid_previous_response_id(
    previous_response_id: object, model: str, provider: str | None
) -> UnknownPreviousResponseError:
    message: Final = invalid_type_message("previous_response_id", previous_response_id)
    return UnknownPreviousResponseError(
        message=message,
        model=model,
        llm_provider=provider,
        body={
            "message": message,
            "type": "invalid_request_error",
            "param": "previous_response_id",
            "code": "invalid_type",
        },
    )


def _malformed_bridge_field(
    name: str, expected: str, value: object, model: str, provider: str | None
) -> MalformedRequestFieldError:
    wrong_value: Final = name == "truncation" and isinstance(value, str)
    message: Final = (
        f"Invalid value for '{name}': expected {expected}"
        if wrong_value
        else invalid_type_message(name, value, expected)
    )
    return MalformedRequestFieldError(
        message=message,
        model=model,
        llm_provider=provider or "",
        body={
            "message": message,
            "type": "invalid_request_error",
            "param": name,
            "code": "invalid_value" if wrong_value else "invalid_type",
        },
    )


def _with_usable_bridge_fields(
    request: ResponsesAPIOptionalRequestParams, model: str, provider: str | None, drop_params: bool
) -> ResponsesAPIOptionalRequestParams | MalformedRequestFieldError:
    malformed: Final = malformed_bridge_fields(request)
    if not malformed:
        return request
    if not drop_params:
        return _malformed_bridge_field(*malformed[0], model, provider)
    names: Final = frozenset(name for name, _, _ in malformed)
    return {
        **request,
        "instructions": None if "instructions" in names else request.get("instructions"),
        "truncation": None if "truncation" in names else request.get("truncation"),
        "text": None if "text" in names else request.get("text"),
    }


@dataclass(frozen=True, slots=True)
class _BridgedRequest:
    input: str | ResponseInputParam
    responses_api_request: ResponsesAPIOptionalRequestParams


def _bridged_reply(
    completion_response: object,
    *,
    model: str,
    custom_llm_provider: str | None,
    request_input: str | ResponseInputParam,
    responses_api_request: ResponsesAPIOptionalRequestParams,
    litellm_metadata: object,
    tool_call_provider_fields: bool,
    summarizes_into_compaction: bool,
    request_kwargs: Mapping[str, object],
    earlier_searches: Sequence[Mapping[str, object]] = (),
) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
    hosted_tool_results_origin: Final = search_result_origin(model, custom_llm_provider, request_kwargs)
    if isinstance(completion_response, ModelResponse):
        return LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            chat_completion_response=(
                as_compaction_reply(completion_response, llm_provider=custom_llm_provider)
                if summarizes_into_compaction
                else completion_response
            ),
            request_input=request_input,
            responses_api_request=responses_api_request,
            earlier_searches=earlier_searches,
            hosted_tool_results_origin=hosted_tool_results_origin,
        )
    if isinstance(completion_response, litellm.CustomStreamWrapper):
        return LiteLLMCompletionStreamingIterator(
            model=model,
            litellm_custom_stream_wrapper=completion_response,
            request_input=request_input,
            responses_api_request=responses_api_request,
            custom_llm_provider=custom_llm_provider,
            litellm_metadata=str_keyed_mapping(litellm_metadata),
            tool_call_provider_fields=tool_call_provider_fields,
            compaction_summary=(
                CompactionSummaryStream(llm_provider=custom_llm_provider) if summarizes_into_compaction else None
            ),
            earlier_searches=earlier_searches,
            hosted_tool_results_origin=hosted_tool_results_origin,
        )
    raise ValueError(f"Unexpected response type: {type(completion_response)}")


def _bridged_request(
    hoisted: HoistedAdditionalTools,
    responses_api_request: ResponsesAPIOptionalRequestParams,
    loaded_earlier: Sequence[Mapping[str, object]],
) -> _BridgedRequest:
    searched: Final = bridge_client_tool_search(hoisted.input, hoisted.tools, loaded_earlier)
    return _BridgedRequest(
        input=searched.input,
        responses_api_request=(
            {**responses_api_request, "tools": list(searched.tools)}
            if hoisted.hoisted or searched.bridged
            else responses_api_request
        ),
    )


def _with_the_tool_choice_sent(
    responses_api_request: ResponsesAPIOptionalRequestParams,
    custom_llm_provider: str | None,
    request_kwargs: Mapping[str, object],
) -> ResponsesAPIOptionalRequestParams:
    api_version: Final = request_kwargs.get("api_version")
    tool_choice: Final[object] = responses_api_request.get(  # pyright: ignore[reportUnknownMemberType]  # ToolChoice has an untyped member
        "tool_choice"
    )
    if not unenforced_allowed_tools_tool_choice(
        tool_choice, custom_llm_provider, api_version if isinstance(api_version, str) else None
    ):
        return responses_api_request
    return {**responses_api_request, "tool_choice": None}


def _log_full_tool_names(
    request_kwargs: Mapping[str, object],
    responses_api_request: ResponsesAPIOptionalRequestParams,
    request_input: str | ResponseInputParam,
) -> None:
    logging_obj: Final = request_kwargs.get("litellm_logging_obj")
    names: Final = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
        LiteLLMCompletionResponsesConfig.request_tools(responses_api_request), request_input
    )
    if names and isinstance(logging_obj, LiteLLMLoggingObj):
        logging_obj.record_bridged_tool_names(names)


class LiteLLMCompletionTransformationHandler:
    def response_api_handler(
        self,
        previous_response_client_ids: tuple[str, ...] = (),
        /,
        *,
        model: str,
        input: str | ResponseInputParam,
        responses_api_request: ResponsesAPIOptionalRequestParams,
        custom_llm_provider: str | None = None,
        _is_async: bool = False,
        stream: bool | None = None,
        extra_headers: Mapping[str, object] | None = None,
        request_kwargs: Mapping[str, object] = _NO_REQUEST_KWARGS,
    ) -> (
        ResponsesAPIResponse
        | BaseResponsesAPIStreamingIterator
        | Coroutine[object, object, ResponsesAPIResponse | BaseResponsesAPIStreamingIterator]
    ):
        missing_role: Final = missing_message_role(input, model, custom_llm_provider)
        if missing_role is not None:
            raise missing_role
        summarizes: Final = ends_in_compaction_trigger(input)
        drop_params: Final = drops_unsupported_params(request_kwargs.get("drop_params"))
        usable_request: Final = _with_usable_bridge_fields(
            without_a_forced_tool(responses_api_request) if summarizes else responses_api_request,
            model,
            custom_llm_provider,
            drop_params,
        )
        if isinstance(usable_request, MalformedRequestFieldError):
            raise usable_request
        request: Final = usable_request
        hoisted: Final = hoist_additional_tools(
            with_trailing_compaction_trigger_as_summary_prompt(input),
            request.get("tools"),
            drop_params=drop_params,
        )
        previous_response_id: Final = request.get("previous_response_id")
        if is_present_non_string(previous_response_id):
            raise _invalid_previous_response_id(previous_response_id, model, custom_llm_provider)
        if _is_async and previous_response_id and has_client_tool_search(hoisted.tools):
            return self._async_response_api_handler_after_earlier_searches(
                previous_response_client_ids,
                previous_response_id,
                hoisted,
                model=model,
                caller_input=input,
                responses_api_request=request,
                custom_llm_provider=custom_llm_provider,
                stream=stream,
                extra_headers=extra_headers,
                request_kwargs=request_kwargs,
                summarizes_into_compaction=summarizes,
            )
        bridged: Final = _bridged_request(hoisted, request, ())
        bridged_input: Final = bridged.input
        bridged_request: Final = bridged.responses_api_request
        litellm_completion_request: Final = _chat_completion_request(
            {
                "model": model,
                "input": bridged_input,
                "caller_input": input,
                "names_non_string_fields": True,
                "responses_api_request": bridged_request,
                "custom_llm_provider": custom_llm_provider,
                "stream": stream,
                "extra_headers": extra_headers,
            },
            request_kwargs,
        )
        echoed_request: Final = _with_the_tool_choice_sent(bridged_request, custom_llm_provider, request_kwargs)

        if _is_async:
            return self.async_response_api_handler(
                previous_response_client_ids,
                None,
                responses_input_message_count(input),
                litellm_completion_request=litellm_completion_request,
                request_input=bridged_input,
                responses_api_request=echoed_request,
                summarizes_into_compaction=summarizes,
                request_kwargs=request_kwargs,
            )

        if (
            previous_response_id
            and not holds_compaction_summary(with_compaction_items_as_params(bridged_input))
            and not holds_an_earlier_reply(bridged_input)
        ):
            raise _sync_follow_up_refusal(
                previous_response_client_ids or (previous_response_id,), model, custom_llm_provider
            )
        _log_full_tool_names(request_kwargs, echoed_request, bridged_input)
        with error_param_named_as_a_responses_field(request_kwargs, bridged_request):
            litellm_completion_response: Final[ModelResponse | litellm.CustomStreamWrapper] = litellm.completion(
                **{
                    **request_kwargs,
                    **litellm_completion_request,
                    **with_caller_message_count(request_kwargs, responses_input_message_count(input)),
                    "_skip_responses_api_bridge": True,
                },
            )
        return _bridged_reply(
            litellm_completion_response,
            model=model,
            custom_llm_provider=custom_llm_provider,
            request_input=bridged_input,
            responses_api_request=echoed_request,
            litellm_metadata=request_kwargs.get("litellm_metadata"),
            tool_call_provider_fields=not embeds_thought_signature_in_tool_call_id(request_kwargs),
            summarizes_into_compaction=summarizes,
            request_kwargs=request_kwargs,
        )

    async def _async_response_api_handler_after_earlier_searches(
        self,
        previous_response_client_ids: tuple[str, ...],
        previous_response_id: str,
        hoisted: HoistedAdditionalTools,
        /,
        *,
        model: str,
        caller_input: str | ResponseInputParam,
        responses_api_request: ResponsesAPIOptionalRequestParams,
        custom_llm_provider: str | None,
        stream: bool | None,
        extra_headers: Mapping[str, object] | None,
        request_kwargs: Mapping[str, object],
        summarizes_into_compaction: bool,
    ) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
        stored_turns: Final = await ResponsesSessionHandler.get_stored_turns_for_previous_response_id(
            previous_response_id, previous_response_client_ids
        )
        bridged: Final = _bridged_request(
            hoisted,
            responses_api_request,
            ResponsesSessionHandler.client_tool_search_tools_loaded_before(
                stored_turns, previous_response_id, previous_response_client_ids
            ),
        )
        return await self.async_response_api_handler(
            previous_response_client_ids,
            stored_turns,
            responses_input_message_count(caller_input),
            litellm_completion_request=_chat_completion_request(
                {
                    "model": model,
                    "input": bridged.input,
                    "caller_input": caller_input,
                    "names_non_string_fields": True,
                    "responses_api_request": bridged.responses_api_request,
                    "custom_llm_provider": custom_llm_provider,
                    "stream": stream,
                    "extra_headers": extra_headers,
                },
                request_kwargs,
            ),
            request_input=bridged.input,
            responses_api_request=_with_the_tool_choice_sent(
                bridged.responses_api_request, custom_llm_provider, request_kwargs
            ),
            summarizes_into_compaction=summarizes_into_compaction,
            request_kwargs=request_kwargs,
        )

    async def async_response_api_handler(
        self,
        previous_response_client_ids: tuple[str, ...] = (),
        stored_turns: StoredTurns | None = None,
        caller_message_count: int | None = None,
        /,
        *,
        litellm_completion_request: Mapping[str, object],
        request_input: str | ResponseInputParam,
        responses_api_request: ResponsesAPIOptionalRequestParams,
        summarizes_into_compaction: bool = False,
        request_kwargs: Mapping[str, object] = _NO_REQUEST_KWARGS,
    ) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
        previous_response_id: Final[str | None] = responses_api_request.get("previous_response_id")
        completion_request: Final[Mapping[str, object]] = (
            await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
                previous_response_id=previous_response_id,
                litellm_completion_request=dict(litellm_completion_request),
                instructions=responses_api_request.get("instructions"),
                request_kwargs=request_kwargs,
                previous_response_client_ids=previous_response_client_ids,
                stored_turns=stored_turns,
                input_replaces_history=holds_compaction_summary(with_compaction_items_as_params(request_input)),
                request_input=request_input,
            )
            if previous_response_id
            else {
                **_REQUEST_KWARGS_ADAPTER.validate_python(litellm_completion_request),
                **previous_response_ids_metadata((), request_kwargs),
            }
        )

        completion_kwargs: Final[Mapping[str, object]] = {
            **request_kwargs,
            **completion_request,
            **with_caller_message_count(request_kwargs, caller_message_count),
            "_skip_responses_api_bridge": True,
        }
        _log_full_tool_names(request_kwargs, responses_api_request, request_input)
        with error_param_named_as_a_responses_field(request_kwargs, responses_api_request):
            litellm_completion_response: Final[ModelResponse | litellm.CustomStreamWrapper] = await litellm.acompletion(
                **completion_kwargs
            )
        provider: Final = completion_request.get("custom_llm_provider")
        return _bridged_reply(
            litellm_completion_response,
            model=str(completion_request.get("model") or ""),
            custom_llm_provider=provider if isinstance(provider, str) else None,
            request_input=request_input,
            responses_api_request=responses_api_request,
            litellm_metadata=request_kwargs.get("litellm_metadata"),
            tool_call_provider_fields=not embeds_thought_signature_in_tool_call_id(request_kwargs),
            summarizes_into_compaction=summarizes_into_compaction,
            request_kwargs=request_kwargs,
            earlier_searches=hosted_searches_sent(completion_request.get("messages")) if previous_response_id else (),
        )
