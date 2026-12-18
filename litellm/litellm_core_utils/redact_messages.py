# +-----------------------------------------------+
# |                                               |
# |           Give Feedback / Get Help            |
# | https://github.com/BerriAI/litellm/issues/new |
# |                                               |
# +-----------------------------------------------+
#
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import asyncio
import copy
import inspect
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

from pydantic import JsonValue, TypeAdapter, ValidationError

import litellm
from litellm.constants import REDACTED_BY_LITELLM
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.classifier_logging import without_classifier_audit
from litellm.litellm_core_utils.core_helpers import (
    get_metadata_variable_name_from_kwargs,
)
from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY
from litellm.llms.vertex_ai.common_utils import redact_vertex_ai_metadata_from_logged_object
from litellm.responses.utils import responses_api_response_typed_where_valid
from litellm.secret_managers.main import str_to_bool
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.llms.vertex_ai import VERTEX_AI_PROVIDER_METADATA_FIELDS
from litellm.types.router import BaselineRouteStamp
from litellm.types.utils import StandardCallbackDynamicParams
from litellm.types.vector_stores import RETRIEVAL_QUERY_PARAMS

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import (
        Logging as _LiteLLMLoggingObject,
    )

    LiteLLMLoggingObject = _LiteLLMLoggingObject
else:
    LiteLLMLoggingObject = Any


def opted_out_of_message_logging(custom_logger: CustomLogger) -> bool:
    return hasattr(custom_logger, "message_logging") and custom_logger.message_logging is not True


def redact_message_input_output_from_custom_logger(result: object, custom_logger: CustomLogger) -> object:
    """A redacted copy of the result when the custom logger has opted out of message logging, else the result."""
    if opted_out_of_message_logging(custom_logger):
        return perform_redaction({}, result, redact_streaming_responses=False)
    return result


def redacted_model_call_details_for_custom_logger(
    model_call_details: dict[str, object], custom_logger: CustomLogger
) -> dict[str, object]:
    """
    Returns a copy of model_call_details with the request messages, request fields and streaming responses
    redacted when the custom logger has opted out of message logging. The shared model_call_details is left
    untouched so other callbacks and the spend log still receive the unredacted values.
    """
    if not opted_out_of_message_logging(custom_logger):
        return model_call_details
    redacted_details: Final = {
        **model_call_details,
        **{
            streaming_key: _redacted_streaming_response_copy(model_call_details[streaming_key])
            for streaming_key in ("complete_streaming_response", "async_complete_streaming_response")
            if model_call_details.get(streaming_key) is not None
        },
    }
    perform_redaction(redacted_details, None, redact_streaming_responses=False)
    return redacted_details


_PLAIN_DICT: Final = TypeAdapter(dict[object, object])
_PLAIN_LIST: Final = TypeAdapter(list[object])


def _is_container(value: object) -> bool:
    return type(value) is dict or type(value) is list


def _entries(node: object) -> tuple[tuple[object, object], ...]:
    """A plain dict's items or a plain list's indexed items, read in one pass so a writer elsewhere cannot tear the
    copy."""
    if isinstance(node, dict):
        return tuple(_PLAIN_DICT.validate_python(node).items())
    if isinstance(node, list):
        return tuple(enumerate(_PLAIN_LIST.validate_python(node)))
    return ()


def _empty_copy_of(container: object) -> dict[object, object] | list[object]:  # mutable-ok: filled by the walk
    return {} if type(container) is dict else []


_OWN_CONTAINER_DEPTH: Final = 4


def with_own_containers(details: Mapping[str, object]) -> Mapping[str, object]:
    """Copies each dict and list within four levels of details once, nearest first, so aliases stay aliased in the
    copy and a hook's write to the call's params, metadata, tags, request body or optional params stays the copy's
    own. Deeper containers and every other object, such as a span or a result, stay shared, so a large nested
    payload costs no deep copy."""
    root: Final = dict(details)
    own_root: Final[dict[object, object]] = {}  # mutable-ok: filled by the walk below
    copies: Final[dict[int, dict[object, object] | list[object]]] = {id(root): own_root}  # mutable-ok: id memo
    pending: Final[deque[tuple[object, dict[object, object] | list[object], int]]] = deque(  # mutable-ok: walk queue
        [(root, own_root, 0)]
    )
    while pending:
        node, own, depth = pending.popleft()
        entries = _entries(node)
        for _, value in entries:
            if depth < _OWN_CONTAINER_DEPTH and _is_container(value) and id(value) not in copies:
                child = _empty_copy_of(value)
                copies[id(value)] = child
                pending.append((value, child, depth + 1))
        if isinstance(own, dict):
            own.update({key: copies.get(id(value), value) for key, value in entries})
        else:
            own.extend([copies.get(id(value), value) for _, value in entries])
    return {str(key): value for key, value in own_root.items()}


def _redacted_streaming_response_copy(streaming_response):
    redacted_response: Final = copy.deepcopy(streaming_response)
    _redact_streaming_response(redacted_response)
    return redacted_response


BEDROCK_GUARDRAIL_TRACE_FIELDS: Final = ("trace", "amazon-bedrock-trace")
_MATCHED_TEXT_KEYS: Final = frozenset({"match", "regex"})
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def _without_matched_text(trace: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    redacted: Final = dict(copy.deepcopy(trace))
    stack: Final[list[JsonValue]] = [redacted]  # mutable-ok: iterative walk, recursive_detector bans recursion here
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key in _MATCHED_TEXT_KEYS & node.keys():
                node[key] = "[REDACTED]"
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return redacted


def _redacted_bedrock_trace(trace: object) -> object:
    try:
        return _without_matched_text(_JSON_OBJECT.validate_python(trace))
    except ValidationError:
        return trace


def _redact_bedrock_guardrail_trace(response: object) -> None:
    """A Bedrock guardrail trace echoes the matched text of its sensitive-information and word findings back."""
    mapping: Final = _as_mapping(response)
    if isinstance(response, dict):
        traces: Final = {
            field: _redacted_bedrock_trace(value)
            for field, value in (mapping or {}).items()
            if field in BEDROCK_GUARDRAIL_TRACE_FIELDS
        }
        response.update(traces)
        return
    for field, value in ((name, getattr(response, name, None)) for name in BEDROCK_GUARDRAIL_TRACE_FIELDS):
        if value is not None:
            setattr(response, field, _redacted_bedrock_trace(value))


def _redacted_streaming_response(streaming_response: object) -> object:
    """Responses API replies are redacted on a copy since the stream's caller may still hold their output items.
    Assembled chat responses are built for logging alone and are redacted in place."""
    if isinstance(streaming_response, litellm.ResponsesAPIResponse):
        return _redacted_responses_api_copy(streaming_response)
    _redact_streaming_response(streaming_response)
    return streaming_response


def _redacted_responses_api_copy(response: ResponsesAPIResponse) -> ResponsesAPIResponse:
    output: Final[object] = getattr(response, "output", None)
    detached: Final = response.model_copy(update={"output": copy.deepcopy(output)} if isinstance(output, list) else {})
    _redact_streaming_response(detached)
    return detached


def _redact_streaming_response(streaming_response):
    if hasattr(streaming_response, "choices"):
        for choice in streaming_response.choices:
            _redact_choice_content(choice)
        redact_vertex_ai_metadata_from_logged_object(streaming_response)
        if isinstance(streaming_response, litellm.ModelResponse):
            _redact_bedrock_guardrail_trace(streaming_response)
    elif hasattr(streaming_response, "output"):
        _redact_responses_api_output(streaming_response.output)
        if hasattr(streaming_response, "reasoning") and streaming_response.reasoning is not None:
            streaming_response.reasoning = None


def _redact_tool_calls(tool_calls) -> None:
    """Redact tool call arguments (assistant tool calls carry prompt-derived data)."""
    if not tool_calls:
        return
    for tool_call in tool_calls:
        function = getattr(tool_call, "function", None)
        if function is not None and hasattr(function, "arguments"):
            function.arguments = REDACTED_BY_LITELLM


def _redact_function_call(function_call) -> None:
    """Redact legacy assistant function_call arguments."""
    if function_call is not None and hasattr(function_call, "arguments"):
        function_call.arguments = REDACTED_BY_LITELLM


def _redact_choice_content(choice):
    """Helper to redact content in a choice (message or delta)."""
    if isinstance(choice, litellm.Choices):
        if choice.message.content is not None:
            choice.message.content = REDACTED_BY_LITELLM
        if getattr(choice.message, "reasoning_content", None) is not None:
            choice.message.reasoning_content = REDACTED_BY_LITELLM
        if hasattr(choice.message, "thinking_blocks"):
            choice.message.thinking_blocks = None
        _redact_provider_specific_fields(choice.message)
        _redact_tool_calls(getattr(choice.message, "tool_calls", None))
        _redact_function_call(getattr(choice.message, "function_call", None))
    elif isinstance(choice, litellm.utils.StreamingChoices):
        if choice.delta.content is not None:
            choice.delta.content = REDACTED_BY_LITELLM
        if getattr(choice.delta, "reasoning_content", None) is not None:
            choice.delta.reasoning_content = REDACTED_BY_LITELLM
        if hasattr(choice.delta, "thinking_blocks"):
            choice.delta.thinking_blocks = None
        _redact_provider_specific_fields(choice.delta)
        _redact_tool_calls(getattr(choice.delta, "tool_calls", None))
        _redact_function_call(getattr(choice.delta, "function_call", None))


def _as_mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None  # pyright: ignore[reportUnknownVariableType]  # keys are read one by one


def _redact_provider_specific_fields(message: object) -> None:
    if (fields := _as_mapping(getattr(message, "provider_specific_fields", None))) is not None:
        setattr(message, "provider_specific_fields", _redacted_provider_specific_fields(fields))  # noqa: B010  # typed as object


def _redact_provider_specific_fields_dict(choice: Mapping[str, object]) -> None:
    for message in (choice.get("message"), choice.get("delta")):
        if (
            (readable := _as_mapping(message)) is not None
            and (fields := _as_mapping(readable.get("provider_specific_fields"))) is not None
            and isinstance(message, dict)
        ):
            message["provider_specific_fields"] = _redacted_provider_specific_fields(fields)


def _redacted_provider_specific_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    """Copy of provider_specific_fields with its reasoning redacted the same way as the message's own."""
    return {
        **fields,
        **({"reasoning_content": REDACTED_BY_LITELLM} if fields.get("reasoning_content") is not None else {}),
        **{key: None for key in ("thinking_blocks", "reasoningContentBlocks", "citations") if key in fields},
    }


def _redact_responses_api_output(output_items):
    """Helper to redact ResponsesAPIResponse output items."""
    for output_item in output_items:
        if getattr(output_item, "text", None) is not None:
            output_item.text = REDACTED_BY_LITELLM

        if hasattr(output_item, "content") and isinstance(output_item.content, list):
            for content_part in output_item.content:
                if getattr(content_part, "text", None) is not None:
                    content_part.text = REDACTED_BY_LITELLM
                if getattr(content_part, "refusal", None) is not None:
                    content_part.refusal = REDACTED_BY_LITELLM

        # Redact reasoning items in output array
        if hasattr(output_item, "type") and output_item.type == "reasoning":
            if hasattr(output_item, "summary") and isinstance(output_item.summary, list):
                for summary_item in output_item.summary:
                    if getattr(summary_item, "text", None) is not None:
                        summary_item.text = REDACTED_BY_LITELLM

        if hasattr(output_item, "type") and output_item.type == "function_call" and hasattr(output_item, "arguments"):
            output_item.arguments = REDACTED_BY_LITELLM
        if hasattr(output_item, "type") and output_item.type == "custom_tool_call" and hasattr(output_item, "input"):
            output_item.input = REDACTED_BY_LITELLM


def _redact_responses_api_output_dict(output_items, redacted_str: str):
    """Helper to redact ResponsesAPIResponse output items in dict form."""
    for output_item in output_items:
        if not isinstance(output_item, dict):
            continue

        if output_item.get("text") is not None:
            output_item["text"] = redacted_str

        if isinstance(output_item.get("content"), list):
            for content_item in output_item["content"]:
                if isinstance(content_item, dict) and content_item.get("text") is not None:
                    content_item["text"] = redacted_str
                if isinstance(content_item, dict) and content_item.get("refusal") is not None:
                    content_item["refusal"] = redacted_str

        if output_item.get("type") == "reasoning" and isinstance(output_item.get("summary"), list):
            for summary_item in output_item["summary"]:
                if isinstance(summary_item, dict) and summary_item.get("text") is not None:
                    summary_item["text"] = redacted_str

        if output_item.get("type") == "function_call" and "arguments" in output_item:
            output_item["arguments"] = redacted_str
        if output_item.get("type") == "custom_tool_call" and "input" in output_item:
            output_item["input"] = redacted_str


_REDACTED_REQUEST_FIELDS: Final = ("query_image", *RETRIEVAL_QUERY_PARAMS)
_NESTED_REQUEST_FIELDS: Final = ("extra_body", "additional_args", "complete_input_dict")


def _request_field_redactions(params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **{field: REDACTED_BY_LITELLM for field in _REDACTED_REQUEST_FIELDS if params.get(field) is not None},
        **{
            field: _with_redacted_request_fields(nested)
            for field in _NESTED_REQUEST_FIELDS
            if (nested := _as_mapping(params.get(field))) is not None
        },
    }


def _with_redacted_request_fields(params: Mapping[str, object]) -> Mapping[str, object]:
    redactions: Final = _request_field_redactions(params)
    return {**params, **redactions} if redactions else params


def redacted_standard_logging_payload(payload: Mapping[str, object]) -> Mapping[str, object]:
    """
    Return a copy of a ``StandardLoggingPayload`` with its messages and response redacted.

    The success path redacts through ``perform_redaction`` before a callback ever sees the
    payload, but the failure path does not, so a callback that batches both has to redact
    the ones it is handed.
    """
    return _redact_standard_logging_object(payload)


def _redact_standard_logging_object(payload: Mapping[str, object]) -> dict[str, object]:
    standard_logging_object: Final = copy.deepcopy(without_classifier_audit(payload))
    redacted_str: Final = REDACTED_BY_LITELLM

    if standard_logging_object.get("messages") is not None:
        standard_logging_object["messages"] = [{"role": "user", "content": redacted_str}]
    model_parameters: Final = _as_mapping(standard_logging_object.get("model_parameters"))
    if model_parameters is not None:
        standard_logging_object["model_parameters"] = _with_redacted_request_fields(model_parameters)

    response: Final = standard_logging_object.get("response")
    if response is not None:
        if isinstance(response, dict) and "output" in response:
            # ResponsesAPIResponse format - redact content in output items
            if isinstance(response.get("output"), list):
                _redact_responses_api_output_dict(response["output"], redacted_str)
            redact_vertex_ai_metadata_from_logged_object(response)
        elif isinstance(response, dict) and "choices" in response:
            # ModelResponse dict format - redact content in choices
            if isinstance(response.get("choices"), list):
                _redact_model_response_dict_choices(response["choices"], redacted_str)
            redact_vertex_ai_metadata_from_logged_object(response)
            _redact_bedrock_guardrail_trace(response)
        elif isinstance(response, str):
            standard_logging_object["response"] = redacted_str
        else:
            # For other formats (empty dict, None, etc.), use simple text format
            standard_logging_object["response"] = {"text": redacted_str}

    error_information: Final = _as_mapping(standard_logging_object.get("error_information"))
    if (
        error_information is not None
        and (provider_fields := _as_mapping(error_information.get("provider_specific_fields"))) is not None
    ):
        from litellm.litellm_core_utils.provider_error_fields import redact_prompt_fields_from_provider_error

        standard_logging_object["error_information"] = {
            **error_information,
            "provider_specific_fields": redact_prompt_fields_from_provider_error(provider_fields),
        }
    return standard_logging_object


def _redact_tool_calls_dict(message: Mapping[str, object]) -> None:
    """Redact tool call / function_call arguments in a dict-form message or delta."""
    tool_calls: Final = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for tool_call in tool_calls:
            if isinstance(tool_call, dict) and isinstance(tool_call.get("function"), dict):
                tool_call["function"]["arguments"] = REDACTED_BY_LITELLM

    function_call: Final = message.get("function_call")
    if isinstance(function_call, dict) and "arguments" in function_call:
        function_call["arguments"] = REDACTED_BY_LITELLM


def _redact_model_response_dict_choices(choices, redacted_str: str):
    for choice in choices:
        if isinstance(choice, dict):
            _redact_provider_specific_fields_dict(choice)
            if "message" in choice and isinstance(choice["message"], dict):
                if choice["message"].get("content") is not None:
                    choice["message"]["content"] = redacted_str
                if choice["message"].get("reasoning_content") is not None:
                    choice["message"]["reasoning_content"] = redacted_str
                if "thinking_blocks" in choice["message"]:
                    choice["message"]["thinking_blocks"] = None
                if "audio" in choice["message"]:
                    choice["message"]["audio"] = None
                _redact_tool_calls_dict(choice["message"])
            elif "delta" in choice and isinstance(choice["delta"], dict):
                if choice["delta"].get("content") is not None:
                    choice["delta"]["content"] = redacted_str
                if choice["delta"].get("reasoning_content") is not None:
                    choice["delta"]["reasoning_content"] = redacted_str
                if "thinking_blocks" in choice["delta"]:
                    choice["delta"]["thinking_blocks"] = None
                if "audio" in choice["delta"]:
                    choice["delta"]["audio"] = None
                _redact_tool_calls_dict(choice["delta"])
            elif choice.get("text") is not None:
                choice["text"] = redacted_str
        else:
            _redact_choice_content(choice)


def _redacted_baseline_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    route: Final = metadata.get("_autorouter_baseline_route")
    if not isinstance(route, BaselineRouteStamp):
        return metadata
    return {**metadata, "_autorouter_baseline_route": replace(route, request_parameters=None)}


def _redacted_proxy_server_request(request: Mapping[str, object], *, redact_body: bool) -> Mapping[str, object]:
    """Copy of proxy_server_request; redact_body redacts its body the same way as the top-level request."""
    body: Final = _as_mapping(request.get("body"))
    if not redact_body or body is None:
        return without_classifier_audit(request)
    redacted_body: Final = {**body}
    perform_redaction(redacted_body, result=None)
    return {**without_classifier_audit(request), "body": redacted_body}


def _redact_hidden_provider_specific_fields(params: Mapping[str, object]) -> None:
    """Redact the provider_specific_fields copied into metadata hidden_params, keeping each metadata dict."""
    for metadata in (params.get("metadata"), params.get("litellm_metadata")):
        if (
            (readable := _as_mapping(metadata)) is not None
            and (hidden_params := _as_mapping(readable.get("hidden_params"))) is not None
            and (fields := _as_mapping(hidden_params.get("provider_specific_fields"))) is not None
            and isinstance(metadata, dict)
        ):
            metadata["hidden_params"] = {
                **hidden_params,
                "provider_specific_fields": _redacted_provider_specific_fields(fields),
            }


def _without_vertex_ai_metadata(params: Mapping[str, object]) -> Mapping[str, object]:
    """
    success_handler() merges response._hidden_params into litellm_params.metadata['hidden_params'] before
    redaction runs, so the Vertex metadata is dropped from that copy too. The metadata is rebuilt rather than
    edited, since its hidden_params can be the response's own dict.
    """
    stripped: Final = {
        key: {**metadata, "hidden_params": _hidden_params_without_vertex_ai_metadata(metadata)}
        for key, value in params.items()
        if key in ("metadata", "litellm_metadata")
        and (metadata := _as_mapping(value)) is not None
        and _holds_vertex_ai_metadata(metadata.get("hidden_params"))
    }
    return {**params, **stripped} if stripped else params


def _holds_vertex_ai_metadata(hidden_params: object) -> bool:
    fields: Final = _as_mapping(hidden_params)
    return fields is not None and any(field in fields for field in VERTEX_AI_PROVIDER_METADATA_FIELDS)


def _hidden_params_without_vertex_ai_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    hidden_params: Final = _as_mapping(metadata.get("hidden_params")) or {}
    return {key: value for key, value in hidden_params.items() if key not in VERTEX_AI_PROVIDER_METADATA_FIELDS}


def redacted_litellm_params(params: Mapping[str, object], *, redact_request_body: bool = True) -> dict[str, object]:
    """
    Copy of litellm_params without classifier audit fields or baseline route request parameters.
    redact_request_body also redacts the nested proxy_server_request body.
    """
    request: Final = _as_mapping(params.get("proxy_server_request"))
    return {
        **(_with_redacted_request_fields(params) if redact_request_body else params),
        **{
            key: _redacted_baseline_metadata(value)
            for key, value in params.items()
            if key in ("metadata", "litellm_metadata") and isinstance(value, Mapping)
        },
        **(
            {"proxy_server_request": _redacted_proxy_server_request(request, redact_body=redact_request_body)}
            if request is not None
            else {}
        ),
    }


def perform_redaction(model_call_details: dict[str, object], result, redact_streaming_responses: bool = True):
    """
    Performs the actual redaction on the logging object and result.

    redact_streaming_responses=False skips the in-place redaction of the shared streaming
    response entries; per-callback redaction hands each opted-out callback its own redacted
    copy via redacted_model_call_details_for_custom_logger instead. It also leaves the shared
    proxy request body and hidden provider fields as they are, since the spend log reads them.
    """
    # Redact model_call_details
    params: Final = _as_mapping(model_call_details.get("litellm_params"))
    if params is not None:
        if redact_streaming_responses:
            _redact_hidden_provider_specific_fields(params)
        model_call_details["litellm_params"] = _without_vertex_ai_metadata(
            redacted_litellm_params(params, redact_request_body=redact_streaming_responses)
        )
    model_call_details["messages"] = [{"role": "user", "content": REDACTED_BY_LITELLM}]
    model_call_details["prompt"] = ""
    model_call_details["input"] = ""
    optional_params: Final = _as_mapping(model_call_details.get("optional_params"))
    model_call_details.update(
        {
            **_request_field_redactions(model_call_details),
            **({"optional_params": _with_redacted_request_fields(optional_params)} if optional_params else {}),
        }
    )
    model_call_details.pop(SERVED_OUTPUT_TEXTS_KEY, None)
    standard_logging_object: Final = model_call_details.get("standard_logging_object")
    if isinstance(standard_logging_object, Mapping):
        model_call_details["standard_logging_object"] = _redact_standard_logging_object(standard_logging_object)

    # Redact streaming response
    if redact_streaming_responses and model_call_details.get("stream", False) is True:
        model_call_details.update(
            {
                streaming_key: _redacted_streaming_response(model_call_details[streaming_key])
                for streaming_key in ("complete_streaming_response", "async_complete_streaming_response")
                if model_call_details.get(streaming_key) is not None
            }
        )

    # Redact result
    if result is not None:
        # Check if result is a coroutine, async generator, or other async object - these cannot be deepcopied
        if (
            asyncio.iscoroutine(result)
            or inspect.iscoroutinefunction(result)
            or hasattr(result, "__aiter__")
            or hasattr(result, "__anext__")  # async generator
        ):  # async iterator
            # For async objects, return a simple redacted response without deepcopy
            return {"text": REDACTED_BY_LITELLM}

        if not (
            isinstance(result, (litellm.ModelResponse, litellm.ResponsesAPIResponse, litellm.EmbeddingResponse))
            or (isinstance(result, dict) and ("choices" in result or "output" in result))
        ):
            return {"text": REDACTED_BY_LITELLM}

        _result: Final = copy.deepcopy(result)
        if isinstance(_result, litellm.ModelResponse):
            if hasattr(_result, "choices") and _result.choices is not None:
                for choice in _result.choices:
                    _redact_choice_content(choice)
            redact_vertex_ai_metadata_from_logged_object(_result)
            _redact_bedrock_guardrail_trace(_result)
        elif isinstance(_result, dict) and "choices" in _result:
            # Handle dict representation of ModelResponse (e.g., from model_dump())
            if _result.get("choices") is not None:
                _redact_model_response_dict_choices(_result["choices"], REDACTED_BY_LITELLM)
            redact_vertex_ai_metadata_from_logged_object(_result)
            _redact_bedrock_guardrail_trace(_result)
        elif isinstance(_result, dict) and "output" in _result:
            if isinstance(_result.get("output"), list):
                _redact_responses_api_output_dict(_result["output"], REDACTED_BY_LITELLM)
        elif isinstance(_result, litellm.ResponsesAPIResponse):
            typed_result: Final = responses_api_response_typed_where_valid(_result)
            output: Final[object] = getattr(typed_result, "output", None)
            if isinstance(output, list):
                _redact_responses_api_output(output)
            # Redact reasoning field in ResponsesAPIResponse
            if typed_result.reasoning is not None:
                typed_result.reasoning = None
            return typed_result
        elif isinstance(_result, litellm.EmbeddingResponse):
            if hasattr(_result, "data") and _result.data is not None:
                _result.data = []
        else:
            return {"text": REDACTED_BY_LITELLM}
        return _result


def should_redact_message_logging(model_call_details: dict) -> bool:
    """
    Determine if message logging should be redacted.

    Priority order:
    1. Dynamic parameter (turn_off_message_logging in request)
    2. Headers (litellm-disable-message-redaction / litellm-enable-message-redaction)
    3. Global setting (litellm.turn_off_message_logging)
    """
    litellm_params: Final = model_call_details.get("litellm_params", {})

    metadata_field: Final = get_metadata_variable_name_from_kwargs(litellm_params)
    metadata = litellm_params.get(metadata_field, {})
    if not isinstance(metadata, dict):
        # Fall back: litellm_metadata was None, try metadata
        metadata = litellm_params.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    # Get headers from the metadata
    request_headers: Final = metadata.get("headers", {})

    # Check for headers that explicitly control redaction
    if request_headers and bool(request_headers.get("litellm-disable-message-redaction", False)):
        # User explicitly disabled redaction via header
        return False

    possible_enable_headers: Final = [
        "litellm-enable-message-redaction",  # old header. maintain backwards compatibility
        "x-litellm-enable-message-redaction",  # new header
    ]

    is_redaction_enabled_via_header = False
    for header in possible_enable_headers:
        if bool(request_headers.get(header, False)):
            is_redaction_enabled_via_header = True
            break

    # Priority 1: Check dynamic parameter first (if explicitly set)
    dynamic_turn_off: Final = _get_turn_off_message_logging_from_dynamic_params(model_call_details)
    if dynamic_turn_off is not None:
        # Dynamic parameter is explicitly set, use it
        return dynamic_turn_off

    # Priority 2: Check if header explicitly enables redaction
    if is_redaction_enabled_via_header:
        return True

    # Priority 3: Fall back to global setting
    return litellm.turn_off_message_logging is True


def redact_message_input_output_from_logging(model_call_details: dict, result, input: object | None = None) -> Any:
    """
    Removes messages, prompts, input, response from logging. This modifies the data in-place
    only redacts when litellm.turn_off_message_logging == True
    """
    if should_redact_message_logging(model_call_details):
        return perform_redaction(model_call_details, result)
    return result


def _get_turn_off_message_logging_from_dynamic_params(
    model_call_details: dict,
) -> bool | None:
    """
    gets the value of `turn_off_message_logging` from the dynamic params, if it exists.

    handles boolean and string values of `turn_off_message_logging`
    """
    standard_callback_dynamic_params: Final[StandardCallbackDynamicParams | None] = model_call_details.get(
        "standard_callback_dynamic_params", None
    )
    if standard_callback_dynamic_params:
        _turn_off_message_logging: Final = standard_callback_dynamic_params.get("turn_off_message_logging")
        if isinstance(_turn_off_message_logging, bool):
            return _turn_off_message_logging
        elif isinstance(_turn_off_message_logging, str):
            return str_to_bool(_turn_off_message_logging)
    return None


def redact_user_api_key_info(metadata: dict) -> dict:
    """
    removes any user_api_key_info before passing to logging object, if flag set

    Usage:

    SDK
    ```python
    litellm.redact_user_api_key_info = True
    ```

    PROXY:
    ```yaml
    litellm_settings:
        redact_user_api_key_info: true
    ```
    """
    if litellm.redact_user_api_key_info is not True:
        return metadata

    new_metadata: Final = {}
    for k, v in metadata.items():
        if isinstance(k, str) and k.startswith("user_api_key"):
            pass
        else:
            new_metadata[k] = v

    return new_metadata
