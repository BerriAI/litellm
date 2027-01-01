import asyncio
import functools
import inspect
import re
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Any, Final, TypeAlias, TypeVar, cast

from pydantic import BaseModel
from typing_extensions import TypeIs  # noqa: TID251  # TypeIs reaches typing only on 3.13

from litellm._logging import format_base64_size, verbose_logger
from litellm.constants import (
    BASE64_TRUNCATION_INLINE_COPY_MAX_CHARS,
    BASE64_TRUNCATION_OFFLOAD_THRESHOLD_CHARS,
    BASE64_TRUNCATION_OFFLOAD_THRESHOLD_STRINGS,
    MAX_BASE64_LENGTH_FOR_LOGGING,
    TRUNCATED_BASE64_MARKER,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, get_litellm_metadata_from_kwargs
from litellm.types.utils import (
    ModelResponse,
    ModelResponseStream,
    TextCompletionResponse,
)

if TYPE_CHECKING:
    from openai.types.audio.speech_create_params import SpeechCreateParams
    from opentelemetry.trace import Span as _Span

    from litellm import ModelResponse as _ModelResponse
    from litellm.litellm_core_utils.litellm_logging import (
        Logging as LiteLLMLoggingObject,
    )

    LiteLLMModelResponse = _ModelResponse
    Span: TypeAlias = _Span
else:
    LiteLLMModelResponse = Any
    LiteLLMLoggingObject = Any
    Span = Any


import litellm

"""
Helper utils used for logging callbacks
"""

# Regex matching data-URI base64 content: "data:<mime>;base64,<payload>"
# Captures: group(1)=mime_type, group(2)=base64_payload
_DATA_URI_RE: Final = re.compile(r"data:([^;,\s]{1,255});base64,([A-Za-z0-9+/=]+)")
_RAW_BASE64_RE: Final = re.compile(r"[A-Za-z0-9+/=_\-\r\n]*")
_RAW_BASE64_PROBE_CHARS: Final = 256
_DATA_URI_PREFIX: Final = "data:"
_DATA_URI_BASE64_MARKER: Final = ";base64,"

# Maximum nesting depth for _truncate_base64_in_value to guard against
# pathological payloads. OpenAI message format is typically 3-4 levels deep.
_MAX_TRUNCATION_DEPTH: Final = 20


def _base64_data_uri_replacer(match: re.Match[str]) -> str:
    """Replace a single base64 data-URI match with a size placeholder if too long."""
    mime_type: Final = match.group(1)
    payload: Final = match.group(2)
    if len(payload) <= MAX_BASE64_LENGTH_FOR_LOGGING:
        return match.group(0)
    size_str: Final = format_base64_size(len(payload))
    return f"data:{mime_type};base64,{TRUNCATED_BASE64_MARKER}{size_str}]"


def _truncate_base64_source_data(data: str) -> str:
    if len(data) <= MAX_BASE64_LENGTH_FOR_LOGGING:
        return data
    return f"[base64_data truncated: {format_base64_size(len(data))}]"


def _keep_text(text: str) -> str:
    return text


def _starts_like_raw_base64(value: str) -> bool:
    return _RAW_BASE64_RE.fullmatch(value, 0, _RAW_BASE64_PROBE_CHARS) is not None


def _truncate_dict_string(
    container: Mapping[str, object],
    container_key: str | None,
    key: str,
    value: str,
    truncate_data_uris: Callable[[str], str],
    truncate_source_data: Callable[[str], str],
) -> str:
    if key == "data" and container.get("type") == "base64":
        return truncate_source_data(value)
    if key == "data" and container_key == "input_audio" and _starts_like_raw_base64(value):
        return truncate_source_data(value)
    return truncate_data_uris(value)


def _may_contain_base64_data_uri(value: str) -> bool:
    return ";" in value and _DATA_URI_PREFIX in value and _DATA_URI_BASE64_MARKER in value


def _truncate_base64_in_string(value: str) -> str:
    """Replace long base64 data-URI payloads in a string with a size placeholder."""
    if MAX_BASE64_LENGTH_FOR_LOGGING <= 0 or not _may_contain_base64_data_uri(value):
        return value
    return _DATA_URI_RE.sub(_base64_data_uri_replacer, value)


def _truncate_base64_in_value(
    value: str | dict[str, object] | list[object] | None,
    truncate_data_uris: Callable[[str], str],
    truncate_source_data: Callable[[str], str],
) -> str | dict[str, object] | list[object] | None:
    """Iteratively truncate base64 data URIs, Anthropic base64 sources and OpenAI input_audio data in a JSON-like value.

    Uses an explicit stack instead of recursion to satisfy the project's
    recursive-function detector and avoid stack-overflow on deep payloads.
    """
    # We mutate *copies* of dicts/lists in-place via parent references.
    if isinstance(value, str):
        return truncate_data_uris(value)
    if not isinstance(value, (dict, list)):
        return value

    # Shallow-copy the root so we don't mutate the caller's data.
    root: Final = {k: v for k, v in value.items()} if isinstance(value, dict) else list(value)
    stack: Final[list[tuple[dict[str, object] | list[object], int, str | None]]] = [  # mutable-ok: explicit stack
        (root, 0, None)
    ]

    while stack:
        container, depth, container_key = stack.pop()
        if depth > _MAX_TRUNCATION_DEPTH:
            continue
        if isinstance(container, dict):
            for k, v in container.items():
                if isinstance(v, str):
                    container[k] = _truncate_dict_string(
                        container, container_key, k, v, truncate_data_uris, truncate_source_data
                    )
                elif isinstance(v, dict):
                    copy: dict[str, object] | list[object] = {ck: cv for ck, cv in v.items()}
                    container[k] = copy
                    stack.append((copy, depth + 1, k))
                elif (items := as_object_list(v)) is not None:
                    copy = list(items)
                    container[k] = copy
                    stack.append((copy, depth + 1, None))
        else:
            for i, v in enumerate(container):
                if isinstance(v, str):
                    container[i] = truncate_data_uris(v)
                elif isinstance(v, dict):
                    copy = {ck: cv for ck, cv in v.items()}
                    container[i] = copy
                    stack.append((copy, depth + 1, None))
                elif (items := as_object_list(v)) is not None:
                    copy = list(items)
                    container[i] = copy
                    stack.append((copy, depth + 1, None))

    return root


def truncate_base64_in_messages(
    messages: str | list | dict | None,
) -> str | list[object] | dict[str, object] | None:
    """
    Return a copy of *messages* with long base64 data-URI payloads, Anthropic base64 source ``data``
    and OpenAI ``input_audio`` ``data`` replaced by human-readable size placeholders.
    """
    if messages is None or MAX_BASE64_LENGTH_FOR_LOGGING <= 0:
        return messages
    return _copy_messages(messages, _truncate_base64_in_string, _truncate_base64_source_data)


def truncate_base64_data_uris_in_messages(messages: Sequence[object]) -> object:
    """Return a copy of *messages* with long base64 data URIs shortened and raw base64 ``data`` kept whole."""
    return _copy_messages(list(messages), _truncate_base64_in_string, _keep_text)


def _copy_messages(
    messages: str | dict[str, object] | list[object],  # mutable-ok: same contract as truncate_base64_in_messages
    truncate_data_uris: Callable[[str], str],
    truncate_source_data: Callable[[str], str],
) -> str | dict[str, object] | list[object] | None:  # mutable-ok: same contract as truncate_base64_in_messages
    try:
        return _truncate_base64_in_value(messages, truncate_data_uris, truncate_source_data)
    except Exception as e:
        verbose_logger.debug("Failed to truncate base64 in messages: %s", e)
        return messages


_ATTACHMENT_PART_TYPES: Final = frozenset(
    {
        "image_url",
        "input_image",
        "image",
        "image_file",
        "file",
        "input_file",
        "document",
        "container_upload",
        "input_audio",
        "audio",
        "audio_url",
        "video",
        "video_url",
        "input_video",
        "media",
        "document_url",
        "computer_screenshot",
        "image_generation_call",
    }
)


_PART_LIST_KEYS: Final = ("content", "output", "outputs", "images")
_IMAGE_LIST_KEY: Final = "images"
_REQUEST_MESSAGE_KEYS: Final = ("messages", "input")
_CALLER_REQUEST_KEYS: Final = ("body", "originating_request_masked")
_PROVIDER_REQUEST_KEYS: Final = ("complete_input_dict", "retried_request_body", "raw_request_typed_dict")


_LoggedValue = TypeVar("_LoggedValue")


def _is_attachment_part(part: object) -> bool:
    mapping: Final = as_str_mapping(part)
    if mapping is None:
        return False
    part_type: Final = mapping.get("type")
    return part_type in _ATTACHMENT_PART_TYPES if isinstance(part_type, str) else "file" in mapping


def _plain(value: object) -> object:
    return value.model_dump() if isinstance(value, BaseModel) else value


def _as_parts(value: object) -> Sequence[object] | None:
    return tuple(_plain(part) for part in value) if isinstance(value, list | tuple) else None


def _copy_of(value: object) -> tuple[object, dict[str, object] | None]:  # mutable-ok: the copy is rewritten in place
    mapping: Final = as_str_mapping(value)
    if mapping is None:
        return value, None
    copy: Final = dict(mapping)
    return copy, copy


def strip_file_parts_from_messages(
    messages: _LoggedValue,
) -> _LoggedValue | list[object]:  # mutable-ok: truncate_base64_in_messages and the payload take a list
    """
    Return a copy of *messages* without the file, image, audio, and video parts under each ``content``,
    ``output``, ``outputs``, or ``images`` key, including those nested inside a kept part such as a tool result. SDK
    callers can pass tuples and pydantic objects, which come back as lists and dicts.
    """
    entries: Final = _as_parts(messages)
    if entries is None:
        return messages
    copies: Final = tuple(_copy_of(entry) for entry in entries if not _is_attachment_part(entry))
    stack: Final[list[dict[str, object]]] = [  # mutable-ok: explicit stack
        holder for _, holder in copies if holder is not None
    ]
    while stack:
        holder = stack.pop()
        for key in _PART_LIST_KEYS:
            value = _plain(holder.get(key))
            if _is_attachment_part(value):
                del holder[key]
                continue
            copy, nested = _copy_of(value)
            if nested is not None:
                holder[key] = copy
                stack.append(nested)
                continue
            parts = _as_parts(value)
            if parts is None:
                continue
            kept = tuple(_copy_of(part) for part in parts if key != _IMAGE_LIST_KEY and not _is_attachment_part(part))
            holder[key] = [copy for copy, _ in kept]
            stack.extend(nested for _, nested in kept if nested is not None)
        audio = as_str_mapping(_plain(holder.get("audio")))
        if audio is not None and "data" in audio:
            holder["audio"] = {key: value for key, value in audio.items() if key != "data"}
    return [copy for copy, _ in copies]


def logged_request_messages(messages: _LoggedValue) -> _LoggedValue:
    """Return *messages* as the logging payload records them under ``litellm.strip_base64_files_from_logs``."""
    if litellm.strip_base64_files_from_logs is not True:
        return messages
    stripped: Final = strip_file_parts_from_messages(messages)
    return cast(_LoggedValue, stripped)  # cast-ok: a list comes back as copies of its entries minus attachments


def logs_provider_request() -> bool:
    """Whether loggers may record the request body in the provider's own format, where attachments take a different
    shape per provider, so ``litellm.strip_base64_files_from_logs`` leaves the body out instead of filtering it."""
    return litellm.strip_base64_files_from_logs is not True


LoggedHeaderRedactor: TypeAlias = Callable[[Mapping[str, str]], Mapping[str, str]]

_logged_header_redactor: Final[list[LoggedHeaderRedactor | None]] = [  # mutable-ok: one slot, set at proxy startup
    None
]


def install_logged_header_redactor(redactor: LoggedHeaderRedactor | None) -> LoggedHeaderRedactor | None:
    """Make *redactor* build every logged copy of the headers a provider request carries, and return the one it
    replaces. The proxy installs the redactor its logged request headers go through, so a header it masks there is
    masked here too."""
    previous: Final = _logged_header_redactor[0]
    _logged_header_redactor[0] = redactor
    return previous


def _logged_headers(value: _LoggedValue) -> _LoggedValue | Mapping[str, object]:
    redactor: Final = _logged_header_redactor[0]
    headers: Final = as_str_mapping(value)
    if redactor is None or headers is None:
        return value
    redacted: Final = redactor({str(name): text for name, text in headers.items() if isinstance(text, str)})
    logged: Final = {
        name: redacted.get(str(name), text) if isinstance(text, str) else text for name, text in headers.items()
    }
    return value if logged == headers else logged


def logged_provider_request(body: _LoggedValue) -> _LoggedValue | Mapping[str, object]:
    """*body*, a request in the provider's own format, as loggers record it. Its ``extra_headers`` reach the provider as
    HTTP headers, so the logged copy takes them from the installed logged-header redactor while the provider still
    gets *body* itself. *body* comes back unchanged when the redactor masks nothing."""
    request: Final = as_str_mapping(body)
    if request is None:
        return body
    headers: Final = request.get("extra_headers")
    logged_extra_headers: Final = _logged_headers(headers)
    return body if logged_extra_headers is headers else {**request, "extra_headers": logged_extra_headers}


def _logged_request_arg(key: str, value: object) -> object:
    if key == "complete_input_dict":
        return logged_provider_request(value)
    return _logged_headers(value) if key == "headers" else value


def logged_request_args(additional_args: Mapping[str, object]) -> Mapping[str, object]:
    """*additional_args* from a provider handler as loggers record it: its provider request and its outgoing
    ``headers`` go through the installed logged-header redactor, and it comes back unchanged when nothing is masked."""
    logged: Final = {key: _logged_request_arg(key, value) for key, value in additional_args.items()}
    return additional_args if all(logged[key] is value for key, value in additional_args.items()) else logged


def logged_call_input(details: Mapping[str, object]) -> object:
    """Return the ``input`` of *details* as loggers record it under ``litellm.strip_base64_files_from_logs``. A handler
    can set ``input`` to the body it sends the provider, as text, so the caller's messages take its place."""
    call_input: Final = details["input"]
    messages: Final = details.get("messages")
    return logged_request_messages(call_input if logs_provider_request() or messages is None else messages)


def _with_logged_messages(source: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: logged_request_messages(value) if key in _REQUEST_MESSAGE_KEYS else value
        for key, value in source.items()
        if key not in _PROVIDER_REQUEST_KEYS
    }


def logged_request_body(body: object) -> object:
    """Return *body*, the caller's request, as loggers record it under ``litellm.strip_base64_files_from_logs``."""
    if logs_provider_request():
        return body
    fields: Final = as_str_mapping(body)
    return None if fields is None else _with_logged_messages(fields)


def _logged_provider_args(details: Mapping[str, object]) -> Mapping[str, object]:
    additional_args: Final = as_str_mapping(details.get("additional_args"))
    return {} if additional_args is None else {"additional_args": _with_logged_messages(additional_args)}


def _logged_client_request(details: Mapping[str, object]) -> Mapping[str, object]:
    litellm_params: Final = as_str_mapping(details.get("litellm_params"))
    proxy_request: Final = as_str_mapping(litellm_params.get("proxy_server_request")) if litellm_params else None
    if litellm_params is None or proxy_request is None:
        return {}
    return {
        "litellm_params": {
            **litellm_params,
            "proxy_server_request": {
                key: logged_request_body(value) if key in _CALLER_REQUEST_KEYS else value
                for key, value in proxy_request.items()
            },
        }
    }


def logged_call_details(
    details: dict[str, object],  # mutable-ok: callbacks take the call details as a dict
) -> dict[str, object]:  # mutable-ok: callbacks take the call details as a dict
    """Return *details* for a logger that records them whole. Under ``litellm.strip_base64_files_from_logs`` each copy of
    the request messages goes through ``logged_request_messages``, and the copies of the request body in the provider's
    own format are left out."""
    if logs_provider_request():
        return details
    return {
        **_with_logged_messages(details),
        **({"input": logged_call_input(details)} if "input" in details else {}),
        **_logged_provider_args(details),
        **_logged_client_request(details),
    }


_StringTree = str | Sequence["_StringTree"] | Mapping[str, "_StringTree"] | None


def _iter_string_leaves(value: _StringTree) -> Iterator[str]:
    stack: Final[list[_StringTree]] = [value]  # mutable-ok: explicit stack, recursive functions are banned in litellm/
    while stack:
        match stack.pop():
            case str() as text:
                yield text
            case Mapping() as mapping:
                stack.extend(mapping.values())
            case Sequence() as items:
                stack.extend(items)
            case None:
                pass


def _is_object_mapping(
    value: object,
) -> TypeIs[Mapping[object, object]]:  # guard-ok: isinstance decides it, keys and values stay object
    return isinstance(value, Mapping)


def _is_object_sequence(
    value: object,
) -> TypeIs[Sequence[object]]:  # guard-ok: isinstance decides it, items stay object
    return isinstance(value, list | tuple)


def _content_children(value: object) -> Iterable[object] | None:
    if isinstance(value, BaseModel):
        fields: Final[Mapping[str, object]] = vars(value)
        extra: Final[Mapping[str, object]] = value.__pydantic_extra__ or {}
        return chain.from_iterable((*fields.items(), *extra.items()))
    if _is_object_mapping(value):
        return chain.from_iterable(value.items())
    return value if _is_object_sequence(value) else None


@dataclass(frozen=True, slots=True)
class _RevisitedContainer:
    container_id: int


def content_leaves(value: object) -> tuple[object, ...]:
    stack: Final[list[object]] = [value]  # mutable-ok: explicit stack, recursive functions are banned in litellm/
    walked: Final[set[int]] = set()  # mutable-ok: ids of the containers already walked, so a cycle ends the walk
    leaves: Final[list[object]] = []  # mutable-ok: collected in walk order, returned as a tuple
    while stack:
        match stack.pop():
            case str() | int() | float() | None as scalar:
                leaves.append(scalar)
            case container if id(container) in walked:
                leaves.append(_RevisitedContainer(id(container)))
            case container if (children := _content_children(container)) is not None:
                walked.add(id(container))
                stack.extend(children)
            case leaf:
                leaves.append(leaf)
    return tuple(leaves)


def _is_few_plain_strings(leaves: tuple[str, ...]) -> bool:
    return len(leaves) < BASE64_TRUNCATION_OFFLOAD_THRESHOLD_STRINGS and not any(
        _may_contain_base64_data_uri(leaf) for leaf in leaves
    )


async def truncate_base64_in_messages_async(
    messages: str | list | dict | None,  # mutable-ok: same contract as truncate_base64_in_messages
) -> str | list[object] | dict[str, object] | None:  # mutable-ok: same contract as truncate_base64_in_messages
    """
    Same result as truncate_base64_in_messages, but payloads whose string content
    reaches BASE64_TRUNCATION_OFFLOAD_THRESHOLD_CHARS are copied in a worker thread,
    so neither the regex pass over multi-MB base64 images nor the copy of a long
    history blocks the event loop. A few strings with no data URI, under
    BASE64_TRUNCATION_INLINE_COPY_MAX_CHARS in total, are copied inline, since
    checking them for data URIs and copying them costs less than the thread hop.
    """
    if messages is None or MAX_BASE64_LENGTH_FOR_LOGGING <= 0:
        return messages
    leaves: Final = tuple(_iter_string_leaves(messages))
    total_chars: Final = sum(len(leaf) for leaf in leaves)
    if total_chars < BASE64_TRUNCATION_OFFLOAD_THRESHOLD_CHARS:
        return truncate_base64_in_messages(messages)
    if total_chars < BASE64_TRUNCATION_INLINE_COPY_MAX_CHARS and _is_few_plain_strings(leaves):
        return _copy_messages(messages, _keep_text, _truncate_base64_source_data)
    return await asyncio.to_thread(truncate_base64_in_messages, messages)


# Global service logger instance to avoid recreating it
_service_logger = None


def _get_service_logger():
    """Get or create the global ServiceLogging instance"""
    global _service_logger
    if _service_logger is None:
        from litellm._service_logger import ServiceLogging

        _service_logger = ServiceLogging()
    return _service_logger


def _get_parent_otel_span_from_logging_obj(
    logging_obj: LiteLLMLoggingObject | None = None,
) -> Span | None:
    """
    Extract the parent OTEL span from the logging object using existing helper.

    Args:
        logging_obj: The LiteLLM logging object containing model call details

    Returns:
        The parent OTEL span if found, None otherwise
    """
    try:
        if logging_obj is None or not hasattr(logging_obj, "model_call_details"):
            return None

        # Reuse existing function by passing model_call_details as kwargs
        from litellm.litellm_core_utils.core_helpers import (
            get_parent_otel_span_from_kwargs,
        )

        return get_parent_otel_span_from_kwargs(logging_obj.model_call_details)

    except Exception as e:
        verbose_logger.exception("Error in _get_parent_otel_span_from_logging_obj: %s", e)
        return None


def convert_litellm_response_object_to_str(
    response_obj: object,
) -> str | None:
    """
    Get the string of the response object from LiteLLM

    """
    if isinstance(response_obj, litellm.ModelResponse):
        response_str = ""
        for choice in response_obj.choices:
            if isinstance(choice, litellm.Choices):
                if choice.message.content and isinstance(choice.message.content, str):
                    response_str += choice.message.content
        return response_str

    return None


def assemble_complete_response_from_streaming_chunks(
    result: ModelResponse | TextCompletionResponse | ModelResponseStream,
    start_time: datetime,
    end_time: datetime,
    request_kwargs: Mapping[str, object],
    streaming_chunks: list[object],
    is_async: bool,
) -> ModelResponse | TextCompletionResponse | None:
    """
    Assemble a complete response from a streaming chunks

    - assemble a complete streaming response if result.choices[0].finish_reason is not None
    - else append the chunk to the streaming_chunks


    Args:
        result: ModelResponse
        start_time: datetime
        end_time: datetime
        request_kwargs: dict
        streaming_chunks: List[Any]
        is_async: bool

    Returns:
        Optional[Union[ModelResponse, TextCompletionResponse]]: Complete streaming response

    """
    complete_streaming_response: ModelResponse | TextCompletionResponse | None = None

    if isinstance(result, ModelResponse):
        return result

    if result.choices[0].finish_reason is not None:  # if it's the last chunk
        streaming_chunks.append(result)
        try:
            messages: Final = cast(list[dict[str, object]] | None, request_kwargs.get("messages", None))
            complete_streaming_response = litellm.stream_chunk_builder(
                chunks=streaming_chunks,
                messages=messages,
                start_time=start_time,
                end_time=end_time,
            )
        except Exception as e:
            log_message: Final = "Error occurred building stream chunk in {} success logging: {}".format(
                "async" if is_async else "sync", str(e)
            )
            verbose_logger.exception(log_message)
            complete_streaming_response = None
    else:
        streaming_chunks.append(result)
    return complete_streaming_response


_assemble_complete_response_from_streaming_chunks = assemble_complete_response_from_streaming_chunks


_METADATA_KWARGS: Final = ("litellm_metadata", "metadata")


def _object_items(value: object) -> Sequence[object]:
    return value if isinstance(value, (list, tuple)) else ()


def _timing_window(value: object) -> tuple[float, float] | None:
    bounds: Final = _object_items(value)
    if len(bounds) != 2:
        return None
    start: Final = bounds[0]
    end: Final = bounds[1]
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return (float(start), float(end))
    return None


def _llm_api_timing_windows(metadata: object) -> tuple[tuple[float, float], ...]:
    recorded: Final = (as_str_mapping(metadata) or {}).get("llm_api_timing_windows")
    windows: Final = (_timing_window(value) for value in _object_items(recorded))
    return tuple(window for window in windows if window is not None)


def _request_metadata(logging_obj: LiteLLMLoggingObject) -> dict[str, object]:  # mutable-ok: written in place
    return get_litellm_metadata_from_kwargs(logging_obj.model_call_details)


def count_follow_up_provider_time(logging_obj: LiteLLMLoggingObject, follow_up_kwargs: Mapping[str, object]) -> None:
    """Add the provider time of a follow-up call the request waited for to the request's own record of provider time.

    A follow-up gets its own copy of the request's metadata, so the windows it records never reach the request, and
    the request would report the follow-up's model time as LiteLLM overhead.
    """
    metadata: Final = _request_metadata(logging_obj)
    own: Final = _llm_api_timing_windows(metadata)
    follow_up: Final = chain.from_iterable(
        _llm_api_timing_windows(follow_up_kwargs.get(key)) for key in _METADATA_KWARGS
    )
    added: Final = tuple(dict.fromkeys(window for window in follow_up if window not in own))
    if added:
        metadata["llm_api_timing_windows"] = (*own, *added)


def _set_duration_in_model_call_details(
    logging_obj: LiteLLMLoggingObject | None,
    start_time: datetime,
    end_time: datetime,
):
    """Helper to set duration in model_call_details, with error handling"""
    try:
        duration_ms: Final = (end_time - start_time).total_seconds() * 1000
        if logging_obj and hasattr(logging_obj, "model_call_details"):
            logging_obj.model_call_details["llm_api_duration_ms"] = duration_ms
            metadata: Final = _request_metadata(logging_obj)
            metadata["llm_api_timing_windows"] = (
                *_llm_api_timing_windows(metadata),
                (start_time.timestamp(), end_time.timestamp()),
            )
        else:
            verbose_logger.debug("`logging_obj` not found - unable to track `llm_api_duration_ms")
    except Exception as e:
        verbose_logger.warning("Error setting `llm_api_duration_ms`: %s", e)


def speech_create_params(
    model: str, voice: str, input: str, optional_params: Mapping[str, object]
) -> "SpeechCreateParams":
    """The provider-mapped speech body, in the shape the OpenAI and Azure SDKs take."""
    from openai.types.audio.speech_create_params import SpeechCreateParams

    return cast(  # cast-ok: map_openai_params already mapped these to this SDK call's params
        SpeechCreateParams, {"model": model, "voice": voice, "input": input, **optional_params}
    )


def speech_request_body(model: str, voice: str, optional_params: Mapping[str, object]) -> Mapping[str, object]:
    """Speech request body for telemetry, without the caller headers the provider SDKs
    take as request kwargs rather than body fields."""
    return {
        "model": model,
        "voice": voice,
        **{key: value for key, value in optional_params.items() if key != "extra_headers"},
    }


def track_llm_api_timing():
    """
    Decorator to track LLM API call timing for both sync and async functions.
    The logging_obj is expected to be passed as an argument to the decorated function.
    Logs timing using ServiceLogging similar to Redis cache.
    """

    def decorator(func):
        @functools.wraps(func)
        async def async_wrapper(*args: object, **kwargs):
            start_time: Final = datetime.now()
            start_time_float: Final = time.time()
            logging_obj: Final = kwargs.get("logging_obj", None)

            # Extract parent OTEL span from logging object
            parent_otel_span: Final = _get_parent_otel_span_from_logging_obj(logging_obj)

            try:
                result: Final = await func(*args, **kwargs)
                return result
            finally:
                end_time: Final = datetime.now()
                end_time_float: Final = time.time()
                duration: Final = end_time_float - start_time_float

                # Set duration in model call details
                _set_duration_in_model_call_details(
                    logging_obj=logging_obj,
                    start_time=start_time,
                    end_time=end_time,
                )

                # Log timing using ServiceLogging (like Redis cache)
                try:
                    from litellm.types.services import ServiceTypes

                    service_logger: Final = _get_service_logger()

                    # Get function name for call_type
                    call_type: Final = f"{func.__name__} <- track_llm_api_timing"

                    # Create async task for service logging (similar to Redis cache pattern)
                    asyncio.create_task(
                        service_logger.async_service_success_hook(
                            service=ServiceTypes.LITELLM,
                            duration=duration,
                            call_type=call_type,
                            start_time=start_time_float,
                            end_time=end_time_float,
                            parent_otel_span=parent_otel_span,
                        )
                    )
                except Exception as e:
                    verbose_logger.debug("Error in service logging: %s", e)

        @functools.wraps(func)
        def sync_wrapper(*args: object, **kwargs):
            start_time: Final = datetime.now()
            start_time_float: Final = time.time()
            logging_obj: Final = kwargs.get("logging_obj", None)

            # Extract parent OTEL span from logging object
            parent_otel_span: Final = _get_parent_otel_span_from_logging_obj(logging_obj)

            try:
                result: Final = func(*args, **kwargs)
                return result
            finally:
                end_time: Final = datetime.now()
                end_time_float: Final = time.time()
                duration: Final = end_time_float - start_time_float

                # Set duration in model call details
                _set_duration_in_model_call_details(
                    logging_obj=logging_obj,
                    start_time=start_time,
                    end_time=end_time,
                )

                # Log timing using ServiceLogging (like Redis cache)
                try:
                    from litellm.types.services import ServiceTypes

                    service_logger: Final = _get_service_logger()

                    # Get function name for call_type
                    call_type: Final = f"{func.__name__} <- track_llm_api_timing"

                    # Use sync service logging for sync functions
                    service_logger.service_success_hook(
                        service=ServiceTypes.LITELLM,
                        duration=duration,
                        call_type=call_type,
                        start_time=start_time_float,
                        end_time=end_time_float,
                        parent_otel_span=parent_otel_span,
                    )
                except Exception as e:
                    verbose_logger.debug("Error in service logging: %s", e)

        # Check if the function is async or sync
        if inspect.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
