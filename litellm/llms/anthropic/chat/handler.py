"""
Calling + translation logic for anthropic's `/v1/messages` endpoint
"""

import copy
import hashlib
import io
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, Union, cast
from urllib.parse import urlparse

import httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
import litellm.litellm_core_utils
import litellm.types
import litellm.types.utils
from litellm._logging import verbose_logger
from litellm.anthropic_beta_gated_fields import strip_beta_gated_request_body
from litellm.anthropic_beta_headers_manager import (
    update_request_with_filtered_beta,
)
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import RESPONSE_FORMAT_TOOL_NAME
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_mapping
from litellm.exceptions import Timeout, with_provider_reply
from litellm.litellm_core_utils.core_helpers import map_finish_reason
from litellm.litellm_core_utils.hidden_params import set_hidden_params
from litellm.litellm_core_utils.json_fragment_accumulator import JSONFragmentAccumulator
from litellm.litellm_core_utils.prompt_templates.common_utils import FORWARDED_TEXT_OFFSETS_KEY
from litellm.llms.base_llm.base_utils import (
    RESPONSE_FORMAT_ENVELOPE_NAME_KEYS,
    ResponseFormatSchema,
    answer_json_text,
    decoded_answer_object,
    names_a_response_format_property,
    partial_response_format_answer,
    response_format_answer_json,
    response_format_envelope_contents,
    split_response_format_answer,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    decode_error_body,
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.types.llms.anthropic import (
    ANTHROPIC_CODE_EXECUTION_RESULT_TYPES,
    ANTHROPIC_CODE_EXECUTION_TOOL_NAMES,
    CODE_EXECUTION_POSITIONS_FIELD,
    AnthropicCodeExecutionPosition,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    MessageBlockDelta,
    MessageStartBlock,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
)
from litellm.types.responses.main import (
    HOSTED_WEB_TOOL_NAMES,
    OutputCodeInterpreterCall,
    build_code_interpreter_log_outputs,
    build_web_search_call,
)
from litellm.types.utils import (
    Delta,
    GenericStreamingChunk,
    LlmProviders,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
    generate_id,
)

from ...base import BaseLLM
from ..common_utils import (
    AnthropicError,
    drop_clear_thinking_edits_for_model,
    is_anthropic_invalid_thinking_block_error,
    is_anthropic_invalid_thinking_signature_error,
    is_anthropic_tool_use_id_pattern_error,
    is_claude_strict_tools_rejection,
    messages_with_renamed_tool_use_ids,
    messages_without_unsignable_thinking,
    process_anthropic_headers,
    refusal_params,
    stop_reason_provider_specific_fields,
    supports_per_turn_effort,
    validated_object_list,
)
from .transformation import (
    ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY,
    AnthropicConfig,
    JsonModeRequest,
    anthropic_thinking_lacks_replayed_blocks,
    forwarded_strict_tool_names,
    with_extra_body_fields,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer
    from litellm.llms.base_llm.chat.transformation import BaseConfig

_THINKING_BLOCK_TYPES: Final = frozenset({"thinking", "redacted_thinking"})
_DECODED_JSON: Final = TypeAdapter(object)
_STRICT_TOOL_REJECTIONS_BEYOND_THE_SHARED_CHECK: Final = (
    "Schema is too complex",
    "disallowed feature structured_outputs",
)
_STR_KEYED_MAPPING: Final = TypeAdapter(Mapping[str, object])


class _StreamedServerToolCall(ChatCompletionToolCallChunk):
    tool_calls_before: ReadOnly[int]
    """How many regular tool calls Claude wrote before this one, since a streamed reply keeps no shared index."""


def _loads_stream_chunk(payload: str) -> dict[str, object] | None:
    if not payload.lstrip().startswith("{"):
        verbose_logger.debug("Skipping an Anthropic stream data line that is not a JSON object: %.100s", payload)
        return None
    try:
        decoded: Final = _DECODED_JSON.validate_python(json.loads(payload))
    except json.JSONDecodeError:
        raise
    except (ValueError, RecursionError):
        verbose_logger.debug("Skipping an Anthropic stream data line that cannot be decoded: %.100s", payload)
        return None
    return decoded if is_str_keyed_dict(decoded) else None


_EnvelopeVerdict = Literal["undecided", "pass_through", "hold"]
_FIRST_OBJECT_KEY: Final = re.compile(r'^\s*\{\s*"((?:[^"\\]|\\.)*)"\s*:')
_OBJECT_KEY_PREFIX: Final = re.compile(r'^\s*(?:\{\s*(?:"(?:[^"\\]|\\.)*\\?(?:"\s*)?)?)?$')
_ENVELOPE_NAME_KEY_PATTERN: Final = "|".join(sorted(RESPONSE_FORMAT_ENVELOPE_NAME_KEYS))
_FIRST_NAME_VALUE: Final = re.compile(r'^\s*\{\s*"(?:' + _ENVELOPE_NAME_KEY_PATTERN + r')"\s*:\s*"((?:[^"\\]|\\.)*)"')
_NAME_VALUE_PREFIX: Final = re.compile(
    r'^\s*\{\s*"(?:' + _ENVELOPE_NAME_KEY_PATTERN + r')"\s*:\s*(?:"(?:[^"\\]|\\.)*\\?)?$'
)
_STRING_VALUE_THEN_KEY: Final = re.compile(r'^"(?:[^"\\]|\\.)*"\s*,\s*"((?:[^"\\]|\\.)*)"\s*:')
_LABEL_THEN_KEY: Final = re.compile(r'"((?:[^"\\]|\\.)*)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*:\s*')
_LEADING_LABELS: Final = re.compile(r'(?:"(?:[^"\\]|\\.)*"\s*,\s*"(?:[^"\\]|\\.)*"\s*:\s*)*')
_CLOSED_STRING: Final = re.compile(r'"((?:[^"\\]|\\.)*)"')
_UNDECIDED_PREFIX_LIMIT: Final = 4096


def _key_after_a_string_verdict(string_value_start: str, schema: ResponseFormatSchema) -> _EnvelopeVerdict:
    next_key: Final = _STRING_VALUE_THEN_KEY.match(string_value_start)
    if next_key is None:
        return "undecided"
    return "pass_through" if next_key.group(1) in schema.declared_names else "hold"


def _is_a_label(text: str, schema: ResponseFormatSchema, tool_name: str) -> bool:
    return text in schema.declared_names or text == tool_name


def _label_verdict(label: str, next_key: str, schema: ResponseFormatSchema, tool_name: str) -> _EnvelopeVerdict:
    if _is_a_label(label, schema, tool_name):
        return "hold"
    return "pass_through" if next_key in schema.declared_names else "undecided"


def _leading_labels_verdict(string_value_start: str, schema: ResponseFormatSchema, tool_name: str) -> _EnvelopeVerdict:
    last_value_start: Final = _LEADING_LABELS.sub("", string_value_start, count=1)
    labelled: Final = string_value_start[: len(string_value_start) - len(last_value_start)]
    verdicts: Final[tuple[_EnvelopeVerdict, ...]] = tuple(
        _label_verdict(pair.group(1), pair.group(2), schema, tool_name) for pair in _LABEL_THEN_KEY.finditer(labelled)
    )
    decided: Final[_EnvelopeVerdict | None] = next((verdict for verdict in verdicts if verdict != "undecided"), None)
    if decided is not None:
        return decided
    last_label: Final = _CLOSED_STRING.match(last_value_start)
    if last_label is not None and _is_a_label(last_label.group(1), schema, tool_name):
        return "hold"
    return "undecided" if not last_value_start or last_value_start.startswith('"') else "pass_through"


def _string_value_verdict(string_value_start: str, schema: ResponseFormatSchema, tool_name: str) -> _EnvelopeVerdict:
    if schema.required_names:
        return _key_after_a_string_verdict(string_value_start, schema)
    return _leading_labels_verdict(string_value_start, schema, tool_name)


def _first_value_verdict(after_first_key: str, schema: ResponseFormatSchema, tool_name: str) -> _EnvelopeVerdict:
    value_start: Final = after_first_key.lstrip()
    if not value_start:
        return "undecided"
    if value_start.startswith('"'):
        return _string_value_verdict(value_start, schema, tool_name)
    if value_start.startswith("{") and not schema.accepts_a_lone_undeclared_key:
        return "hold"
    return "pass_through"


def _prefix_verdict(buffered_json: str, schema: ResponseFormatSchema, tool_name: str) -> _EnvelopeVerdict:
    first_key: Final = _FIRST_OBJECT_KEY.match(buffered_json)
    if first_key is None:
        return "undecided" if _OBJECT_KEY_PREFIX.match(buffered_json) else "pass_through"
    if first_key.group(1) in RESPONSE_FORMAT_ENVELOPE_NAME_KEYS:
        first_value: Final = _FIRST_NAME_VALUE.match(buffered_json)
        if first_value is not None and first_value.group(1) == tool_name:
            return "hold"
        if first_value is None and _NAME_VALUE_PREFIX.match(buffered_json):
            return "undecided"
    if first_key.group(1) == "values" and "values" not in schema.declared_names:
        return "hold"
    if first_key.group(1) in schema.declared_names or not schema.declared_names:
        return "pass_through"
    return _first_value_verdict(buffered_json[first_key.end() :], schema, tool_name)


def _unwrapped_values_answer(arguments: str) -> str:
    payload_object: Final = decoded_answer_object(arguments)
    values: Final = None if payload_object is None else payload_object.get("values")
    return arguments if values is None else answer_json_text(values, ensure_ascii=True)


def _held_answer(held: str, schema: ResponseFormatSchema) -> str:
    payload_object: Final = decoded_answer_object(held)
    contents: Final = (
        None
        if payload_object is None
        else response_format_envelope_contents(payload_object, schema, RESPONSE_FORMAT_TOOL_NAME)
    )
    return held if contents is None else response_format_answer_json(contents)


def _split_answer_text(blocks: tuple[str, ...], schema: ResponseFormatSchema) -> str:
    answer: Final = split_response_format_answer(blocks, schema)
    if answer is not None:
        return response_format_answer_json(answer)
    return "".join(_held_answer(block, schema) for block in blocks)


def _envelope_verdict(buffered_json: str, schema: ResponseFormatSchema, tool_name: str) -> _EnvelopeVerdict:
    verdict: Final = _prefix_verdict(buffered_json, schema, tool_name)
    if verdict == "undecided" and len(buffered_json) > _UNDECIDED_PREFIX_LIMIT:
        return "hold"
    return verdict


async def make_call(
    client: AsyncHTTPHandler | None,
    api_base: str,
    headers: dict[str, object],
    data: str,
    model: str,
    messages: Sequence[object],
    logging_obj: "LiteLLMLoggingObj",
    timeout: float | httpx.Timeout | None,
    json_mode: bool,
    speed: str | None = None,
    tool_name_reverse_map: dict[str, str] | None = None,
    response_format_schema: ResponseFormatSchema | None = None,
) -> tuple["ModelResponseIterator", httpx.Headers]:
    if client is None:
        client = litellm.module_level_aclient

    try:
        response: Final = await client.post(
            api_base,
            headers=headers,
            data=data,
            stream=True,
            timeout=timeout,
            logging_obj=logging_obj,
        )
    except httpx.HTTPStatusError as e:
        error_headers = getattr(e, "headers", None)
        error_response: Final[object] = getattr(e, "response", None)
        if error_headers is None and error_response:
            error_headers = getattr(error_response, "headers", None)
        await e.response.aread()
        raise with_provider_reply(
            AnthropicError(
                status_code=e.response.status_code,
                message=decode_error_body(e.response.content, e.response),
                headers=error_headers,
            ),
            e.response,
        )
    except Exception as e:
        for exception in litellm.LITELLM_EXCEPTION_TYPES:
            if isinstance(e, exception):
                raise e
        raise AnthropicError(status_code=500, message=str(e))

    completion_stream: Final = ModelResponseIterator(
        streaming_response=aiter_sse_lines(response.aiter_text()),
        sync_stream=False,
        json_mode=json_mode,
        speed=speed,
        tool_name_reverse_map=tool_name_reverse_map,
        response_format_schema=response_format_schema,
        response=response,
    )

    # LOGGING
    logging_obj.post_call(
        input=messages,
        api_key="",
        original_response=completion_stream,  # Pass the completion stream for logging
        additional_args={"complete_input_dict": data},
    )

    return completion_stream, response.headers


def make_sync_call(
    client: HTTPHandler | None,
    api_base: str,
    headers: Mapping[str, object],
    data: str,
    model: str,
    messages: Sequence[object],
    logging_obj: "LiteLLMLoggingObj",
    timeout: float | httpx.Timeout | None,
    json_mode: bool,
    speed: str | None = None,
    tool_name_reverse_map: dict[str, str] | None = None,
    response_format_schema: ResponseFormatSchema | None = None,
) -> tuple["ModelResponseIterator", httpx.Headers]:
    if client is None:
        client = litellm.module_level_client  # re-use a module level client

    try:
        response: Final = client.post(
            api_base,
            headers=headers,
            data=data,
            stream=True,
            timeout=timeout,
            logging_obj=logging_obj,
        )
    except httpx.HTTPStatusError as e:
        error_headers = getattr(e, "headers", None)
        error_response: Final[object] = getattr(e, "response", None)
        if error_headers is None and error_response:
            error_headers = getattr(error_response, "headers", None)
        e.response.read()
        raise with_provider_reply(
            AnthropicError(
                status_code=e.response.status_code,
                message=decode_error_body(e.response.content, e.response),
                headers=error_headers,
            ),
            e.response,
        )
    except Exception as e:
        for exception in litellm.LITELLM_EXCEPTION_TYPES:
            if isinstance(e, exception):
                raise e
        raise AnthropicError(status_code=500, message=str(e))

    if response.status_code != 200:
        response_headers: Final = getattr(response, "headers", None)
        response.read()
        raise with_provider_reply(
            AnthropicError(
                status_code=response.status_code,
                message=decode_error_body(response.content, response),
                headers=response_headers,
            ),
            response,
        )

    completion_stream: Final = ModelResponseIterator(
        streaming_response=iter_sse_lines(response.iter_text()),
        sync_stream=True,
        json_mode=json_mode,
        speed=speed,
        tool_name_reverse_map=tool_name_reverse_map,
        response_format_schema=response_format_schema,
        response=response,
    )

    # LOGGING
    logging_obj.post_call(
        input=messages,
        api_key="",
        original_response="first stream response received",
        additional_args={"complete_input_dict": data},
    )

    return completion_stream, response.headers


_CREDENTIAL_SCOPE_HEADERS: Final = frozenset({"x-api-key", "authorization", "api-key"})


def _target_scope_fingerprint(
    custom_llm_provider: str,
    api_key: str | None,
    headers: Mapping[str, object],
    litellm_params: Mapping[str, object],
) -> str:
    auth_headers: Final = tuple(
        sorted(
            (key.lower(), str(value))
            for key, value in headers.items()
            if key.lower() in _CREDENTIAL_SCOPE_HEADERS and value is not None
        )
    )
    metadata: Final = object_mapping(litellm_params.get("metadata")) or {}
    model_info: Final = (
        object_mapping(metadata.get("model_info")) or object_mapping(litellm_params.get("model_info")) or {}
    )
    deployment_id: Final = str(litellm_params.get("model_id") or model_info.get("id") or "")
    payload: Final = json.dumps(
        {
            "provider": custom_llm_provider,
            "deployment_id": deployment_id,
            "api_key": api_key or "",
            "auth_headers": auth_headers,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _RequestTarget:
    api_base: str
    model: str
    custom_llm_provider: str
    scope_fingerprint: str = ""

    @property
    def key(self) -> str:
        if self.scope_fingerprint:
            return f"{self.model} {self.api_base} {self.scope_fingerprint}"
        return f"{self.model} {self.api_base}"

    @property
    def guessed_resend_key(self) -> str:
        return f"{_GUESSED_RESEND_ANSWERED} {self.model} {self.api_base}"


class _UnsignedThinkingMemory(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: str) -> None: ...


_UNSIGNED_THINKING_MEMORY_SECONDS: Final = 3600
_ACCEPTS_UNSIGNED_THINKING: Final = "accepts"
_REJECTS_UNSIGNED_THINKING: Final = "rejects"
_GUESSED_RESEND_ANSWERED: Final = "guessed resend answered"
_TARGETS_UNSIGNED_THINKING_SUPPORT: Final[_UnsignedThinkingMemory] = InMemoryCache(
    max_size_in_memory=1000, default_ttl=_UNSIGNED_THINKING_MEMORY_SECONDS
)


def _with_messages(request: Mapping[str, object], messages: Sequence[object] | None) -> Mapping[str, object] | None:
    return None if messages is None else {**request, "messages": list(messages)}


def _without_unsigned_thinking(request: Mapping[str, object], target: _RequestTarget) -> Mapping[str, object] | None:
    messages: Final = messages_without_unsignable_thinking(request.get("messages"))
    if messages is None:
        return None
    if not anthropic_thinking_lacks_replayed_blocks(request.get("thinking"), messages):
        return {**request, "messages": list(messages)}
    verbose_logger.warning(
        "Dropping 'thinking' param because leaving out unsigned thinking blocks left no thinking block for the "
        "tool_use turns. The model won't use extended thinking for this turn."
    )
    without_thinking: Final = {key: value for key, value in request.items() if key != "thinking"}
    drop_clear_thinking_edits_for_model(without_thinking, target.model, target.custom_llm_provider)
    return {**without_thinking, "messages": list(messages)}


def _remember_unsigned_thinking_rejection(
    target: _RequestTarget, memory: _UnsignedThinkingMemory = _TARGETS_UNSIGNED_THINKING_SUPPORT
) -> None:
    verbose_logger.warning(
        "%s at %s rejected unsigned thinking blocks, so LiteLLM resent the request without them "
        "and leaves them out of requests to it for the next %s seconds",
        target.model,
        urlparse(target.api_base).hostname,
        _UNSIGNED_THINKING_MEMORY_SECONDS,
    )
    memory.set_cache(target.key, _REJECTS_UNSIGNED_THINKING)


def _remember_unsigned_thinking_acceptance(
    request: Mapping[str, object],
    target: _RequestTarget,
    memory: _UnsignedThinkingMemory = _TARGETS_UNSIGNED_THINKING_SUPPORT,
) -> None:
    if memory.get_cache(target.key) is not None:
        return
    if messages_without_unsignable_thinking(request.get("messages")) is None:
        return
    memory.set_cache(target.key, _ACCEPTS_UNSIGNED_THINKING)


def _remember_guessed_resend_answered(
    target: _RequestTarget, memory: _UnsignedThinkingMemory = _TARGETS_UNSIGNED_THINKING_SUPPORT
) -> None:
    if memory.get_cache(target.guessed_resend_key) is None:
        memory.set_cache(target.guessed_resend_key, _GUESSED_RESEND_ANSWERED)


def _request_the_target_accepts(
    request: Mapping[str, object],
    target: _RequestTarget,
    memory: _UnsignedThinkingMemory = _TARGETS_UNSIGNED_THINKING_SUPPORT,
) -> Mapping[str, object]:
    if memory.get_cache(target.key) != _REJECTS_UNSIGNED_THINKING:
        return request
    without_unsigned_thinking: Final = _without_unsigned_thinking(request, target)
    return request if without_unsigned_thinking is None else without_unsigned_thinking


def _request_without_rejected_strict_tools(
    request: Mapping[str, object], error: AnthropicError, strict_forwarded_tool_names: frozenset[str]
) -> Mapping[str, object] | None:
    """
    Claude compiles strict tools on its side, and no local check predicts every schema or pattern it turns down, so
    under ``drop_params`` a request it rejects for its strict tools goes out once more without the ``strict`` litellm
    forwarded from an OpenAI tool. ``strict`` the caller wrote on an Anthropic tool stays, and so does Claude's
    rejection of it. Without ``drop_params`` no tool name is passed in, and Claude's rejection reaches the caller.
    """
    message: Final[object] = error.message
    error_text: Final = message.decode(errors="replace") if isinstance(message, bytes) else str(message)
    tools: Final = validated_object_list(request.get("tools")) or ()
    forwarded: Final = tuple(
        (fields := object_mapping(tool)) is not None
        and fields.get("strict") is True
        and fields.get("name") in strict_forwarded_tool_names
        for tool in tools
    )
    if not any(forwarded) or not (
        is_claude_strict_tools_rejection(error.status_code, error_text)
        or (
            error.status_code == 400
            and any(rejection in error_text for rejection in _STRICT_TOOL_REJECTIONS_BEYOND_THE_SHARED_CHECK)
        )
    ):
        return None
    verbose_logger.warning(
        "Claude rejected the request's strict tools, so under drop_params litellm sent it again without the `strict` it forwarded from "
        "%d OpenAI tools and the provider does not enforce their schemas. Claude said: %s",
        sum(forwarded),
        error_text,
    )
    return {
        **request,
        "tools": [
            {key: value for key, value in (object_mapping(tool) or {}).items() if key != "strict"} if drop else tool
            for tool, drop in zip(tools, forwarded, strict=True)
        ],
    }


_REQUEST_REJECTION_STATUSES: Final = frozenset({400, 422})


@dataclass(frozen=True, slots=True)
class _RequestRepair:
    request: Mapping[str, object]
    remember_unsigned_thinking_rejection: bool = False
    error_if_resend_fails: AnthropicError | None = None
    remember_guessed_resend_answered: bool = False


def _repaired_request(
    request: Mapping[str, object],
    error: AnthropicError,
    target: _RequestTarget,
    strict_forwarded_tool_names: frozenset[str],
    memory: _UnsignedThinkingMemory = _TARGETS_UNSIGNED_THINKING_SUPPORT,
) -> _RequestRepair | None:
    if error.status_code not in _REQUEST_REJECTION_STATUSES:
        return None
    error_text: Final = str(error)
    if is_anthropic_tool_use_id_pattern_error(error_text):
        renamed: Final = _with_messages(request, messages_with_renamed_tool_use_ids(request.get("messages")))
        return None if renamed is None else _RequestRepair(request=renamed)
    without_strict: Final = _request_without_rejected_strict_tools(request, error, strict_forwarded_tool_names)
    if without_strict is not None:
        return _RequestRepair(request=without_strict)
    without_unsigned_thinking: Final = _without_unsigned_thinking(request, target)
    if without_unsigned_thinking is None:
        return None
    if is_anthropic_invalid_thinking_block_error(error_text):
        return _RequestRepair(
            request=without_unsigned_thinking,
            remember_unsigned_thinking_rejection=is_anthropic_invalid_thinking_signature_error(error_text),
        )
    if memory.get_cache(target.key) == _ACCEPTS_UNSIGNED_THINKING:
        return None
    a_guessed_resend_answered: Final = memory.get_cache(target.guessed_resend_key) == _GUESSED_RESEND_ANSWERED
    verbose_logger.warning(
        "%s at %s answered %s to a request carrying unsigned thinking blocks, so LiteLLM resent it once without "
        "them. If this model is Claude, set model_info.base_model to its Claude name to leave them out up front",
        target.model,
        urlparse(target.api_base).hostname,
        error.status_code,
    )
    return _RequestRepair(
        request=without_unsigned_thinking,
        error_if_resend_fails=None if a_guessed_resend_answered else error,
        remember_guessed_resend_answered=True,
    )


_MAX_REQUEST_REPAIRS: Final = 3


_TIMEOUT_STATUSES: Final = frozenset({408, 504})
_RATE_LIMITED_STATUS: Final = 429
_SERVER_ERROR_STATUS_FLOOR: Final = 500


def _caller_keeps_the_resend_failure(failure: AnthropicError | Timeout) -> bool:
    if isinstance(failure, Timeout) or failure.status_code in _TIMEOUT_STATUSES:
        return True
    return failure.status_code != _RATE_LIMITED_STATUS and failure.status_code < _SERVER_ERROR_STATUS_FLOOR


def _log_failed_guess(target: _RequestTarget, error: AnthropicError, failure: AnthropicError | Timeout) -> None:
    verbose_logger.warning(
        "%s at %s failed the resend without unsigned thinking too (%s), so the caller gets its first answer, %s",
        target.model,
        urlparse(target.api_base).hostname,
        failure.status_code,
        error.status_code,
    )


def _send_repairing_rejected_requests(
    send: Callable[[Mapping[str, object]], "ModelResponse | CustomStreamWrapper"],
    request: Mapping[str, object],
    target: _RequestTarget,
    strict_forwarded_tool_names: frozenset[str],
    repairs_left: int = _MAX_REQUEST_REPAIRS,
    error_if_send_fails: AnthropicError | None = None,
) -> "ModelResponse | CustomStreamWrapper":
    try:
        response: Final = send(request)
    except (AnthropicError, Timeout) as failure:
        repair: Final = (
            _repaired_request(request, failure, target, strict_forwarded_tool_names)
            if isinstance(failure, AnthropicError) and repairs_left > 0
            else None
        )
        if repair is None:
            if error_if_send_fails is None or _caller_keeps_the_resend_failure(failure):
                raise
            _log_failed_guess(target, error_if_send_fails, failure)
            raise error_if_send_fails from failure
        repaired_response: Final = _send_repairing_rejected_requests(
            send, repair.request, target, strict_forwarded_tool_names, repairs_left - 1, repair.error_if_resend_fails
        )
        if repair.remember_unsigned_thinking_rejection:
            _remember_unsigned_thinking_rejection(target)
        if repair.remember_guessed_resend_answered:
            _remember_guessed_resend_answered(target)
        return repaired_response
    _remember_unsigned_thinking_acceptance(request, target)
    return response


async def _asend_repairing_rejected_requests(
    send: Callable[[Mapping[str, object]], Awaitable["ModelResponse | CustomStreamWrapper"]],
    request: Mapping[str, object],
    target: _RequestTarget,
    strict_forwarded_tool_names: frozenset[str],
    repairs_left: int = _MAX_REQUEST_REPAIRS,
    error_if_send_fails: AnthropicError | None = None,
) -> "ModelResponse | CustomStreamWrapper":
    try:
        response: Final = await send(request)
    except (AnthropicError, Timeout) as failure:
        repair: Final = (
            _repaired_request(request, failure, target, strict_forwarded_tool_names)
            if isinstance(failure, AnthropicError) and repairs_left > 0
            else None
        )
        if repair is None:
            if error_if_send_fails is None or _caller_keeps_the_resend_failure(failure):
                raise
            _log_failed_guess(target, error_if_send_fails, failure)
            raise error_if_send_fails from failure
        repaired_response: Final = await _asend_repairing_rejected_requests(
            send, repair.request, target, strict_forwarded_tool_names, repairs_left - 1, repair.error_if_resend_fails
        )
        if repair.remember_unsigned_thinking_rejection:
            _remember_unsigned_thinking_rejection(target)
        if repair.remember_guessed_resend_answered:
            _remember_guessed_resend_answered(target)
        return repaired_response
    _remember_unsigned_thinking_acceptance(request, target)
    return response


class AnthropicChatCompletion(BaseLLM):
    def __init__(self) -> None:
        super().__init__()

    async def acompletion_stream_function(
        self,
        model: str,
        messages: Sequence[object],
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        print_verbose: Callable[..., object],
        timeout: float | httpx.Timeout,
        client: AsyncHTTPHandler | None,
        encoding: object,
        api_key: object,
        logging_obj: "LiteLLMLoggingObj",
        stream: object,
        _is_function_call: object,
        data: dict[str, object],
        json_mode: bool,
        optional_params=None,
        litellm_params: object = None,
        logger_fn: object = None,
        headers={},
    ):
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

        data["stream"] = True

        completion_stream, headers = await make_call(
            client=client,
            api_base=api_base,
            headers=headers,
            data=json.dumps(data),
            model=model,
            messages=messages,
            logging_obj=logging_obj,
            timeout=timeout,
            json_mode=json_mode,
            speed=optional_params.get("speed") if optional_params else None,
            tool_name_reverse_map=(
                litellm_params.get(ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY) if isinstance(litellm_params, dict) else None
            ),
            response_format_schema=(
                JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode and optional_params else None
            ),
        )
        streamwrapper: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider="anthropic",
            logging_obj=logging_obj,
            _response_headers=process_anthropic_headers(headers),
        )
        return streamwrapper

    async def acompletion_function(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        print_verbose: Callable[..., object],
        timeout: float | httpx.Timeout,
        encoding: "Tokenizer | None",
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        stream: object,
        _is_function_call: object,
        data: dict[str, object],
        optional_params: dict[str, object],
        json_mode: bool,
        litellm_params: dict[str, object],
        provider_config: "BaseConfig",
        logger_fn: object = None,
        headers={},
        client: AsyncHTTPHandler | None = None,
    ) -> Union[ModelResponse, "CustomStreamWrapper"]:
        async_handler: Final = client or get_async_httpx_client(llm_provider=litellm.LlmProviders.ANTHROPIC)

        try:
            response: Final = await async_handler.post(
                api_base,
                headers=headers,
                json=data,
                timeout=timeout,
                logging_obj=logging_obj,
            )
        except Exception as e:
            ## LOGGING
            logging_obj.post_call(
                input=messages,
                api_key=api_key,
                original_response=str(e),
                additional_args={"complete_input_dict": data},
            )
            status_code: Final = getattr(e, "status_code", 500)
            error_headers = getattr(e, "headers", None)
            error_text = getattr(e, "text", str(e))
            error_response: Final[object] = getattr(e, "response", None)
            if error_headers is None and error_response:
                error_headers = getattr(error_response, "headers", None)
            if error_response and hasattr(error_response, "text"):
                error_text = getattr(error_response, "text", error_text)
            raise with_provider_reply(
                AnthropicError(
                    message=error_text,
                    status_code=status_code,
                    headers=error_headers,
                ),
                error_response,
            )

        return provider_config.transform_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            json_mode=json_mode,
        )

    def completion(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str,
        custom_llm_provider: str,
        custom_prompt_dict: dict,
        model_response: ModelResponse,
        print_verbose: Callable[..., object],
        encoding,
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        optional_params: dict,
        timeout: float | httpx.Timeout,
        litellm_params: dict,
        acompletion: object = None,
        logger_fn: object = None,
        headers={},
        client=None,
    ):
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
        from litellm.utils import ProviderConfigManager

        optional_params = copy.deepcopy(optional_params)
        stream: Final = optional_params.pop("stream", None)
        json_mode: Final = bool(optional_params.pop("json_mode", False))
        is_vertex_request: Final[bool] = optional_params.pop("is_vertex_request", False)
        optional_params.pop("vertex_count_tokens_location", None)
        strict_forwarded_tool_names: Final = (
            forwarded_strict_tool_names(_STR_KEYED_MAPPING.validate_python(optional_params)) or frozenset[str]()
        )
        _is_function_call: Final = False
        messages = copy.deepcopy(messages)
        from litellm.llms.claude_subscription import (
            ClaudeSubscriptionConfig,
            with_subscription_billing_attribution,
        )

        is_claude_subscription: Final = (
            _STR_KEYED_MAPPING.validate_python(litellm_params).get("anthropic_auth_type") == "claude_subscription"
        )
        auth_config: Final = ClaudeSubscriptionConfig() if is_claude_subscription else AnthropicConfig()
        headers = auth_config.validate_environment(
            api_key=api_key,
            headers=headers,
            model=model,
            messages=messages,
            optional_params={
                **with_extra_body_fields(_STR_KEYED_MAPPING.validate_python(optional_params)),
                "is_vertex_request": is_vertex_request,
            },
            litellm_params=litellm_params,
            api_base=api_base,
        )

        config: Final = ProviderConfigManager.get_provider_chat_config(
            model=model,
            provider=LlmProviders(custom_llm_provider),
        )
        if config is None:
            raise ValueError(f"Provider config not found for model: {model} and provider: {custom_llm_provider}")

        transform_params: Final = {**optional_params, "is_vertex_request": is_vertex_request}
        target: Final = _RequestTarget(
            api_base=api_base,
            model=model,
            custom_llm_provider=custom_llm_provider,
            scope_fingerprint=_target_scope_fingerprint(
                custom_llm_provider=custom_llm_provider,
                api_key=api_key,
                headers=_STR_KEYED_MAPPING.validate_python(headers),
                litellm_params=_STR_KEYED_MAPPING.validate_python(litellm_params),
            ),
        )

        def strict_tool_names_drop_params_may_drop() -> frozenset[str]:
            """``transform_request`` rewrites tool names Anthropic does not accept, after strict was forwarded."""
            params: Final = _STR_KEYED_MAPPING.validate_python(litellm_params)
            if not (litellm.drop_params or params.get("drop_params") is True):
                return frozenset()
            sent_to_original: Final = object_mapping(params.get(ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY)) or {}
            return strict_forwarded_tool_names | frozenset(
                sent for sent, original in sent_to_original.items() if original in strict_forwarded_tool_names
            )

        def finish_request(
            request_data: dict,  # mutable-ok: dict-typed callees take it
        ) -> tuple[dict[str, str], dict]:  # mutable-ok: rewritten in place downstream
            """Filter beta headers and emit pre_call, returning `(headers, data)`.

            The pair stays mutable because the streaming path rewrites it in
            place (`data["stream"] = True`) before sending.
            """
            request_headers, filtered_data = update_request_with_filtered_beta(
                headers=headers,
                request_data=request_data,
                provider=custom_llm_provider,
                api_base=api_base,
            )
            data: Final = dict(
                strip_beta_gated_request_body(
                    filtered_data,
                    request_headers,
                    drop_params=litellm_params.get("drop_params"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # litellm_params is the handler's bare dict
                    model=model,
                    provider=custom_llm_provider,
                    supports_per_turn_effort=supports_per_turn_effort(
                        model,
                        custom_llm_provider,
                        litellm_params,  # pyright: ignore[reportUnknownArgumentType]  # litellm_params is the handler's bare dict
                    ),
                )
            )
            if is_claude_subscription:
                data["system"] = with_subscription_billing_attribution(data.get("system"))
            logging_obj.pre_call(
                input=messages,
                api_key=api_key,
                additional_args={
                    "complete_input_dict": data,
                    "api_base": api_base,
                    "headers": request_headers,
                },
            )
            print_verbose(f"_is_function_call: {_is_function_call}")
            return request_headers, data

        async def acompletion_dispatch() -> "ModelResponse | CustomStreamWrapper":
            """Translate then send, so the provider config can inline remote media off the event loop."""
            request: Final = _STR_KEYED_MAPPING.validate_python(
                await config.async_transform_request(
                    model=model,
                    messages=messages,
                    optional_params=transform_params,
                    litellm_params=litellm_params,
                    headers=headers,
                )
            )
            return await _asend_repairing_rejected_requests(
                asend,
                _request_the_target_accepts(request, target),
                target,
                strict_tool_names_drop_params_may_drop(),
            )

        async def asend(request: Mapping[str, object]) -> "ModelResponse | CustomStreamWrapper":
            request_headers, data = finish_request(dict(request))
            if (
                stream is True
            ):  # if function call - fake the streaming (need complete blocks for output parsing in openai format)
                print_verbose("makes async anthropic streaming POST request")
                data["stream"] = stream
                return await self.acompletion_stream_function(
                    model=model,
                    messages=messages,
                    data=data,
                    api_base=api_base,
                    custom_prompt_dict=custom_prompt_dict,
                    model_response=model_response,
                    print_verbose=print_verbose,
                    encoding=encoding,
                    api_key=api_key,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    stream=stream,
                    _is_function_call=_is_function_call,
                    json_mode=json_mode,
                    litellm_params=litellm_params,
                    logger_fn=logger_fn,
                    headers=request_headers,
                    timeout=timeout,
                    client=(client if client is not None and isinstance(client, AsyncHTTPHandler) else None),
                )
            return await self.acompletion_function(
                model=model,
                messages=messages,
                data=data,
                api_base=api_base,
                custom_prompt_dict=custom_prompt_dict,
                model_response=model_response,
                print_verbose=print_verbose,
                encoding=encoding,
                api_key=api_key,
                provider_config=config,
                logging_obj=logging_obj,
                optional_params=optional_params,
                stream=stream,
                _is_function_call=_is_function_call,
                litellm_params=litellm_params,
                logger_fn=logger_fn,
                headers=request_headers,
                client=client,
                json_mode=json_mode,
                timeout=timeout,
            )

        def send(request: Mapping[str, object]) -> "ModelResponse | CustomStreamWrapper":
            request_headers, data = finish_request(dict(request))
            if (
                stream is True
            ):  # if function call - fake the streaming (need complete blocks for output parsing in openai format)
                data["stream"] = stream
                completion_stream, response_headers = make_sync_call(
                    client=client,
                    api_base=api_base,
                    headers=request_headers,
                    data=json.dumps(data),
                    model=model,
                    messages=messages,
                    logging_obj=logging_obj,
                    timeout=timeout,
                    json_mode=json_mode,
                    speed=optional_params.get("speed") if optional_params else None,
                    tool_name_reverse_map=(
                        litellm_params.get(ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY)
                        if isinstance(litellm_params, dict)
                        else None
                    ),
                    response_format_schema=(
                        JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode else None
                    ),
                )
                return CustomStreamWrapper(
                    completion_stream=completion_stream,
                    model=model,
                    custom_llm_provider="anthropic",
                    logging_obj=logging_obj,
                    _response_headers=process_anthropic_headers(response_headers),
                )

            sync_client: Final = (
                client if isinstance(client, HTTPHandler) else get_httpx_client(params={"timeout": timeout})
            )
            try:
                response: Final = sync_client.post(
                    api_base,
                    headers=request_headers,
                    data=json.dumps(data),
                    timeout=timeout,
                    logging_obj=logging_obj,
                )
            except Exception as e:
                status_code: Final = getattr(e, "status_code", 500)
                error_headers = getattr(e, "headers", None)
                error_text = getattr(e, "text", str(e))
                error_response: Final[object] = getattr(e, "response", None)
                if error_headers is None and error_response:
                    error_headers = getattr(error_response, "headers", None)
                if error_response and hasattr(error_response, "text"):
                    error_text = getattr(error_response, "text", error_text)
                raise with_provider_reply(
                    AnthropicError(
                        message=error_text,
                        status_code=status_code,
                        headers=error_headers,
                    ),
                    error_response,
                )
            return config.transform_response(
                model=model,
                raw_response=response,
                model_response=model_response,
                logging_obj=logging_obj,
                api_key=api_key,
                request_data=data,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                encoding=encoding,
                json_mode=json_mode,
            )

        if acompletion is True:
            return acompletion_dispatch()
        request: Final = _STR_KEYED_MAPPING.validate_python(
            config.transform_request(
                model=model,
                messages=messages,
                optional_params=transform_params,
                litellm_params=litellm_params,
                headers=headers,
            )
        )
        return _send_repairing_rejected_requests(
            send,
            _request_the_target_accepts(request, target),
            target,
            strict_tool_names_drop_params_may_drop(),
        )

    def embedding(self):
        # logic for parsing in - calling - parsing out model embedding calls
        pass


class _TextOffset(TypedDict, total=False):
    text_offset: ReadOnly[int]


@dataclass(frozen=True, slots=True)
class _WrittenAt:
    text_offset: int
    thinking_offset: int
    block_offset: int


class ModelResponseIterator:
    def __init__(
        self,
        streaming_response,
        sync_stream: bool,
        json_mode: bool | None = False,
        speed: str | None = None,
        tool_name_reverse_map: dict[str, str] | None = None,
        response_format_schema: ResponseFormatSchema | None = None,
        response: httpx.Response | None = None,
    ):
        self.streaming_response = streaming_response
        self.response_iterator = self.streaming_response
        self.sync_stream = sync_stream
        self._response = response
        self.content_blocks: list[ContentBlockDelta] = []
        self.tool_index = -1
        self.thinking_block_index = -1
        self.json_mode = json_mode
        self.speed = speed
        self._cumulative_usage: Mapping[str, object] = MappingProxyType({})
        # rewritten-name -> caller's original. Built per-request from the
        # forward map in AnthropicConfig._build_request_tool_name_maps; only
        # contains entries we actually rewrote, so a tool legitimately named
        # `foo_bar` is *not* reverse-mapped just because some other tool was
        # rewritten to `foo_bar` in a different request. Empty/None is the
        # common case (no '/' or other invalid chars in any tool name).
        self.tool_name_reverse_map: dict[str, str] = tool_name_reverse_map or {}
        # Generate response ID once per stream to match OpenAI-compatible behavior
        self.response_id = generate_id()
        self.served_model: str | None = None

        # Track if we're currently streaming a response_format tool
        self.is_response_format_tool: bool = False
        # Track if we've converted any response_format tools (affects finish_reason)
        self.converted_response_format_tool: bool = False
        self.response_format_schema = response_format_schema
        self._response_format_buffer: io.StringIO = io.StringIO()
        self._response_format_verdict: _EnvelopeVerdict = "undecided"
        self._split_answer_blocks: tuple[str, ...] = ()
        self._withheld_answer_close: str = ""
        self._streamed_answer_keys: frozenset[str] | None = None
        self._held_prose: str = ""
        self._streamed_text_length: int = 0
        self._text_offset_sent_for_block: int | None = None
        self._offsets_after_held_prose: Mapping[int, int] = MappingProxyType({})
        self._offsets_after_released_prose: Mapping[int, int] = MappingProxyType({})
        self._redacted_thinking_block_indexes: frozenset[int] = frozenset()
        self._released_offsets_sent: bool = False
        self._schemaless_input_started: bool = False

        # For handling partial JSON chunks from fragmentation
        # See: https://github.com/BerriAI/litellm/issues/17473
        self._json_buffer = JSONFragmentAccumulator()
        self.chunk_type: Literal["valid_json", "accumulated_json"] = "valid_json"

        # Track current content block type to avoid emitting tool calls for non-tool blocks
        # See: https://github.com/BerriAI/litellm/issues/17254
        self.current_content_block_type: str | None = None

        # Accumulate web_search_tool_result blocks for multi-turn reconstruction
        # See: https://github.com/BerriAI/litellm/issues/17737
        self.web_search_results: list[dict[str, object]] = []
        self._web_search_calls: dict[str, object] = {}  # mutable-ok: provider call state by id

        # Accumulate compaction blocks for multi-turn reconstruction
        self.compaction_blocks: list[dict[str, object]] = []

        # Accumulate streamed thinking text so final usage can split reasoning
        # tokens from regular output tokens.
        self.reasoning_content_chunks: list[str] = []

        # Track server tool use inputs and results for code_interpreter_results
        self._server_tool_inputs: dict[object, object] = {}
        self.tool_results: list[dict[str, object]] = []
        self._current_server_tool_id: str | None = None
        self._current_server_tool_name: str = ""
        self._server_tool_calls: tuple[_StreamedServerToolCall, ...] = ()
        self._container_id: object = None
        self._server_tool_use_starts: Mapping[str, _WrittenAt] = MappingProxyType({})
        self._code_execution_positions: tuple[AnthropicCodeExecutionPosition, ...] = ()
        self._code_call_ids: tuple[str, ...] = ()
        self._server_tool_blocks_started: int = 0

    @property
    def accumulated_json(self) -> str:
        return self._json_buffer.snapshot()

    @accumulated_json.setter
    def accumulated_json(self, value: str) -> None:
        self._json_buffer.set(value)

    def check_empty_tool_call_args(self) -> bool:
        """
        Check if the tool call block so far has been an empty string
        """
        args = ""
        # if text content block -> skip
        if len(self.content_blocks) == 0:
            return False

        if (
            self.content_blocks[0]["delta"]["type"] == "text_delta"
            or self.content_blocks[0]["delta"]["type"] == "thinking_delta"
        ):
            return False

        for block in self.content_blocks:
            if block["delta"]["type"] == "input_json_delta":
                args += block["delta"].get("partial_json", "")

        if len(args) == 0:
            return True
        return False

    def _handle_usage(self, anthropic_usage_chunk: Mapping[str, object]) -> Usage:
        # message_delta usage is cumulative but may omit fields reported at message_start.
        self._cumulative_usage = MappingProxyType({**self._cumulative_usage, **anthropic_usage_chunk})
        reasoning_content: Final = "".join(self.reasoning_content_chunks) if self.reasoning_content_chunks else None
        usage: Final = AnthropicConfig().calculate_usage(
            usage_object=self._cumulative_usage,
            reasoning_content=reasoning_content,
            speed=self.speed,
        )
        reported_speed: Final = self._cumulative_usage.get("speed")
        if isinstance(reported_speed, str):
            self.speed = reported_speed
        return usage

    def _content_block_delta_helper(
        self, chunk: dict
    ) -> tuple[
        str,
        ChatCompletionToolCallChunk | None,
        list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock],
        dict[str, object],
        str | None,
    ]:
        """
        Helper function to handle the content block delta
        """
        text = ""
        tool_use: ChatCompletionToolCallChunk | None = None
        provider_specific_fields: Final[dict[str, object]] = {}
        reasoning_content: str | None = None
        content_block: Final = ContentBlockDelta(**chunk)
        thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] = []

        if "text" in content_block["delta"]:
            return (
                self._hold_prose(content_block["delta"]["text"]),
                tool_use,
                thinking_blocks,
                provider_specific_fields,
                reasoning_content,
            )
        self.content_blocks.append(content_block)
        if "partial_json" in content_block["delta"]:
            # web_search_tool_result blocks also have input_json_delta but should not be treated as tool calls
            # See: https://github.com/BerriAI/litellm/issues/17254
            if self.current_content_block_type == "tool_use":
                tool_use = cast(
                    ChatCompletionToolCallChunk,
                    {
                        "id": None,
                        "type": "function",
                        "function": {
                            "name": None,
                            "arguments": content_block["delta"]["partial_json"],
                        },
                        "index": self.tool_index,
                    },
                )
        elif "citation" in content_block["delta"]:
            provider_specific_fields["citation"] = content_block["delta"]["citation"]
        elif "thinking" in content_block["delta"] or "signature" in content_block["delta"]:
            thinking_content: Final = content_block["delta"].get("thinking")
            if isinstance(thinking_content, str):
                # Anthropic sends empty thinking deltas as heartbeats until the summary is ready
                reasoning_content = thinking_content
            if isinstance(thinking_content, str) and thinking_content:
                self.reasoning_content_chunks.append(thinking_content)
                thinking_blocks = [
                    ChatCompletionThinkingBlock(
                        type="thinking",
                        thinking=thinking_content,
                        index=self.thinking_block_index,
                        **self._written_after_text(),
                    )
                ]
                provider_specific_fields["thinking_blocks"] = thinking_blocks

            signature: Final = content_block["delta"].get("signature")
            if isinstance(signature, str) and signature:
                thinking_blocks = [
                    ChatCompletionThinkingBlock(
                        type="thinking",
                        thinking="",
                        signature=signature,
                        index=self.thinking_block_index,
                        **self._written_after_text(),
                    )
                ]
                provider_specific_fields["thinking_blocks"] = thinking_blocks
                if reasoning_content is None:
                    reasoning_content = ""
        elif "content" in content_block["delta"] and content_block["delta"].get("type") == "compaction_delta":
            compaction_delta: Final = content_block["delta"]["content"]
            provider_specific_fields["compaction_delta"] = {
                "type": "compaction_delta",
                "content": compaction_delta,
            }
            if self.compaction_blocks and isinstance(compaction_delta, str):
                streamed_summary: Final = self.compaction_blocks[-1].get("content")
                self.compaction_blocks = [
                    *self.compaction_blocks[:-1],
                    {
                        **self.compaction_blocks[-1],
                        "content": (streamed_summary if isinstance(streamed_summary, str) else "") + compaction_delta,
                    },
                ]
                provider_specific_fields["compaction_blocks"] = self.compaction_blocks

        return (
            text,
            tool_use,
            thinking_blocks,
            provider_specific_fields,
            reasoning_content,
        )

    def _written_after_text(self) -> _TextOffset:
        """
        A thinking block is signed over the text written before it, so a block
        that follows text carries the length of that text as ``text_offset``.
        Only its first streamed fragment does, since a client that adds up the
        deltas of a stream adds up their numbers too. Prose held back in JSON
        mode does not count, since a JSON answer replaces it. If it is released
        instead, ``_released_text_offsets`` and ``_released_offset_fragments``
        send the lengths that include it.
        """
        if self._held_prose:
            self._offsets_after_held_prose = {
                **self._offsets_after_held_prose,
                self.thinking_block_index: self._streamed_text_length + len(self._held_prose),
            }
        text_before: Final = self._streamed_text_length
        if not text_before or self._text_offset_sent_for_block == self.thinking_block_index:
            return _TextOffset()
        self._text_offset_sent_for_block = self.thinking_block_index
        return _TextOffset(text_offset=text_before)

    def _handle_redacted_thinking_content(
        self,
        content_block_start: ContentBlockStart,
        provider_specific_fields: dict[str, object],
    ) -> tuple[list[ChatCompletionRedactedThinkingBlock], dict[str, object]]:
        """
        Handle the redacted thinking content
        """
        self._redacted_thinking_block_indexes |= {self.thinking_block_index}
        thinking_blocks: Final = [
            ChatCompletionRedactedThinkingBlock(
                type="redacted_thinking",
                data=content_block_start["content_block"]["data"],
                index=self.thinking_block_index,
                **self._written_after_text(),
            )
        ]
        provider_specific_fields["thinking_blocks"] = thinking_blocks

        return thinking_blocks, provider_specific_fields

    def get_content_block_start(self, chunk: dict) -> ContentBlockStart:
        from litellm.types.llms.anthropic import (
            ContentBlockStartText,
            ContentBlockStartToolUse,
        )

        if chunk.get("content_block", {}).get("type") == "tool_use":
            content_block_start = ContentBlockStartToolUse(**chunk)
        else:
            content_block_start = ContentBlockStartText(**chunk)

        return content_block_start

    def _web_search_call_snapshot(self) -> dict[str, object]:
        return dict(self._web_search_calls)

    def _refresh_pending_web_search_call(self, tool_use_id: str, tool_name: str) -> bool:
        if tool_use_id not in self._web_search_calls:
            return False
        self._web_search_calls[tool_use_id] = build_web_search_call(
            tool_use_id,
            self._server_tool_inputs.get(tool_use_id, {}),
            {"content": []},
            status="in_progress",
            tool_name=tool_name,
        )
        return True

    def _complete_web_search_call(self, result: dict[str, object], tool_name: str) -> None:
        tool_use_id: Final = result.get("tool_use_id")
        if not isinstance(tool_use_id, str):
            return
        self._web_search_calls[tool_use_id] = build_web_search_call(
            tool_id=tool_use_id,
            tool_input=self._server_tool_inputs.get(tool_use_id, {}),
            result=result,
            tool_name=tool_name,
        )

    def _written_so_far(self) -> _WrittenAt:
        written_at: Final = _WrittenAt(
            text_offset=self._streamed_text_length + len(self._held_prose),
            thinking_offset=self.thinking_block_index + 1,
            block_offset=self._server_tool_blocks_started,
        )
        self._server_tool_blocks_started += 1
        return written_at

    def _record_code_execution_position(self, step_id: str, called_at: _WrittenAt, result_at: _WrittenAt) -> None:
        position: Final = AnthropicCodeExecutionPosition(
            id=step_id,
            text_offset=called_at.text_offset,
            thinking_offset=called_at.thinking_offset,
            block_offset=called_at.block_offset,
            result_text_offset=result_at.text_offset,
            result_thinking_offset=result_at.thinking_offset,
            result_block_offset=result_at.block_offset,
        )
        self._code_execution_positions = (
            *(earlier for earlier in self._code_execution_positions if earlier["id"] != step_id),
            position,
        )

    def _code_execution_positions_after(
        self, result: Mapping[str, object], result_written_at: _WrittenAt
    ) -> Mapping[str, object]:
        if result.get("type") not in ANTHROPIC_CODE_EXECUTION_RESULT_TYPES:
            return {}
        step_id: Final = str(result.get("tool_use_id"))
        self._record_code_execution_position(
            step_id, self._server_tool_use_starts.get(step_id, result_written_at), result_written_at
        )
        return {CODE_EXECUTION_POSITIONS_FIELD: list(self._code_execution_positions)}

    def _unrun_code_call_positions(self) -> Mapping[str, object]:
        """A code call written beside a client tool call runs once the client answers, so it has no result here."""
        positioned: Final = frozenset(position["id"] for position in self._code_execution_positions)
        unrun: Final = tuple(
            (step_id, self._server_tool_use_starts[step_id])
            for step_id in self._code_call_ids
            if step_id not in positioned and step_id in self._server_tool_use_starts
        )
        for step_id, called_at in unrun:
            self._record_code_execution_position(step_id, called_at, called_at)
        return {CODE_EXECUTION_POSITIONS_FIELD: list(self._code_execution_positions)} if unrun else {}

    def _build_code_interpreter_results(self) -> list[OutputCodeInterpreterCall]:
        """Convert accumulated tool_results to OutputCodeInterpreterCall objects.

        Called during streaming to produce provider-neutral code_interpreter_results
        alongside the raw tool_results, so the Responses API layer doesn't need
        Anthropic-specific knowledge.

        Returns the full cumulative list each time (not incremental), matching
        how web_search_results works.  stream_chunk_builder uses "last value
        wins" for list-valued provider_specific_fields keys, so the last
        emission must contain every result.
        """
        results: Final[list[OutputCodeInterpreterCall]] = []
        for tr in self.tool_results:
            if tr.get("type") != "bash_code_execution_tool_result":
                continue
            call_id = tr.get("tool_use_id", "")
            content = tr.get("content", {})
            log_outputs = build_code_interpreter_log_outputs(content)
            tool_input = self._server_tool_inputs.get(call_id, {})
            code = tool_input.get("command", "") if is_str_keyed_dict(tool_input) else ""
            results.append(
                OutputCodeInterpreterCall.model_validate(
                    {
                        "type": "code_interpreter_call",
                        "id": call_id,
                        "code": code,
                        "container_id": self._container_id,
                        "status": "completed",
                        "outputs": log_outputs,
                    }
                )
            )
        return results

    def chunk_parser(self, chunk: dict) -> ModelResponseStream:
        try:
            type_chunk: Final = chunk.get("type", "") or ""

            text = ""
            tool_use: ChatCompletionToolCallChunk | None = None
            finish_reason = ""
            usage: Usage | None = None
            provider_specific_fields: dict[str, object] = {}
            reasoning_content: str | None = None
            thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None

            # Always use index=0 for OpenAI choice format (fixes multi-choice errors)
            index: Final = 0
            if type_chunk == "content_block_delta":
                """
                Anthropic content chunk
                chunk = {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Hello'}}
                """
                (
                    text,
                    tool_use,
                    thinking_blocks,
                    provider_specific_fields,
                    reasoning_content,
                ) = self._content_block_delta_helper(chunk=chunk)
            elif type_chunk == "content_block_start":
                """
                event: content_block_start
                data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_01T1x1fJ34qAmk2tNTrN7Up6","name":"get_weather","input":{}}}
                """

                content_block_start: Final = self.get_content_block_start(chunk=chunk)
                self.content_blocks = []  # reset content blocks when new block starts
                # Track current content block type for filtering deltas
                self.current_content_block_type = content_block_start["content_block"]["type"]
                if self.current_content_block_type in _THINKING_BLOCK_TYPES:
                    self.thinking_block_index += 1
                if content_block_start["content_block"]["type"] == "text":
                    text = self._release_answer_close() + self._hold_prose(
                        content_block_start["content_block"].get("text") or ""
                    )
                elif (
                    content_block_start["content_block"]["type"] == "tool_use"
                    or content_block_start["content_block"]["type"] == "server_tool_use"
                ):
                    # Reverse-map the (sanitized) tool name back to the
                    # caller's original. No-op when the map is empty.
                    _stream_tool_name = content_block_start["content_block"]["name"]
                    if self.tool_name_reverse_map and _stream_tool_name in self.tool_name_reverse_map:
                        _stream_tool_name = self.tool_name_reverse_map[_stream_tool_name]
                    # Use empty string for arguments in content_block_start - actual arguments
                    # come in subsequent content_block_delta chunks and get accumulated.
                    # Using str(input) here would prepend '{}' causing invalid JSON accumulation.
                    if content_block_start["content_block"]["type"] == "tool_use":
                        provider_specific_fields.update(self._unrun_code_call_positions())
                        self.tool_index += 1
                        tool_use = ChatCompletionToolCallChunk(
                            id=content_block_start["content_block"]["id"],
                            type="function",
                            function=ChatCompletionToolCallFunctionChunk(
                                name=_stream_tool_name,
                                arguments="",
                            ),
                            index=self.tool_index,
                        )
                    # Track server tool use inputs for code_interpreter_results.
                    # The initial input in content_block_start is typically {}
                    # for streaming; the full input arrives via input_json_delta
                    # and is assembled at content_block_stop.
                    if content_block_start["content_block"]["type"] == "server_tool_use":
                        self._current_server_tool_id = content_block_start["content_block"]["id"]
                        self._current_server_tool_name = _stream_tool_name
                        if _stream_tool_name in ANTHROPIC_CODE_EXECUTION_TOOL_NAMES:
                            self._code_call_ids = (*self._code_call_ids, self._current_server_tool_id)
                        self._server_tool_use_starts = MappingProxyType(
                            {
                                **self._server_tool_use_starts,
                                self._current_server_tool_id: self._written_so_far(),
                            }
                        )
                        tool_input: Final = content_block_start["content_block"].get("input", {})
                        self._server_tool_inputs[self._current_server_tool_id] = tool_input
                        if _stream_tool_name in HOSTED_WEB_TOOL_NAMES:
                            self._web_search_calls[self._current_server_tool_id] = build_web_search_call(
                                self._current_server_tool_id,
                                tool_input,
                                {"content": []},
                                status="in_progress",
                                tool_name=_stream_tool_name,
                            )
                            provider_specific_fields["web_search_calls"] = self._web_search_call_snapshot()
                    # Include caller information if present (for programmatic tool calling)
                    if "caller" in content_block_start["content_block"]:
                        caller_data: Final = content_block_start["content_block"]["caller"]
                        if caller_data and tool_use is not None:
                            tool_use["caller"] = caller_data
                elif content_block_start["content_block"]["type"] == "redacted_thinking":
                    (
                        thinking_blocks,
                        provider_specific_fields,
                    ) = self._handle_redacted_thinking_content(
                        content_block_start=content_block_start,
                        provider_specific_fields=provider_specific_fields,
                    )

                elif content_block_start["content_block"]["type"] == "compaction":
                    # Handle compaction blocks
                    # The full content comes in content_block_start
                    self.compaction_blocks.append(content_block_start["content_block"])
                    provider_specific_fields["compaction_blocks"] = self.compaction_blocks
                    provider_specific_fields["compaction_start"] = {
                        "type": "compaction",
                        "content": content_block_start["content_block"].get("content", ""),
                    }

                elif content_block_start["content_block"]["type"].endswith("_tool_result"):
                    # Handle all tool result types (web_search, bash_code_execution, text_editor, etc.)
                    content_type: Final = content_block_start["content_block"]["type"]
                    result_written_at: Final = self._written_so_far()

                    # Special handling for web_search_tool_result for backwards compatibility
                    if content_type == "web_search_tool_result":
                        # Capture web_search_tool_result for multi-turn reconstruction
                        # The full content comes in content_block_start, not in deltas
                        # See: https://github.com/BerriAI/litellm/issues/17737
                        self.web_search_results.append(content_block_start["content_block"])
                        self._complete_web_search_call(content_block_start["content_block"], "web_search")
                        provider_specific_fields["web_search_results"] = self.web_search_results
                        provider_specific_fields["web_search_calls"] = self._web_search_call_snapshot()
                    elif content_type == "web_fetch_tool_result":
                        # Capture web_fetch_tool_result for multi-turn reconstruction
                        # The full content comes in content_block_start, not in deltas
                        # Fixes: https://github.com/BerriAI/litellm/issues/18137
                        self.web_search_results.append(content_block_start["content_block"])
                        self._complete_web_search_call(content_block_start["content_block"], "web_fetch")
                        provider_specific_fields["web_search_results"] = self.web_search_results
                        provider_specific_fields["web_search_calls"] = self._web_search_call_snapshot()
                    else:
                        self.tool_results.append(content_block_start["content_block"])
                        provider_specific_fields["tool_results"] = self.tool_results
                        provider_specific_fields.update(
                            self._code_execution_positions_after(
                                content_block_start["content_block"], result_written_at
                            )
                        )
                        if content_type != "tool_search_tool_result":
                            # Convert to provider-neutral code_interpreter_results
                            provider_specific_fields["code_interpreter_results"] = (
                                self._build_code_interpreter_results()
                            )

            elif type_chunk == "content_block_stop":
                ContentBlockStop(**chunk)
                # check if tool call content block - only for tool_use and server_tool_use blocks
                if self.current_content_block_type in ("tool_use", "server_tool_use"):
                    is_empty: Final = self.check_empty_tool_call_args()
                    if is_empty and self.current_content_block_type == "tool_use":
                        tool_use = ChatCompletionToolCallChunk(
                            id=None,
                            type="function",
                            function=ChatCompletionToolCallFunctionChunk(
                                name=None,
                                arguments="{}",
                            ),
                            index=self.tool_index,
                        )
                    # Update server_tool_inputs with fully assembled input
                    # from input_json_delta chunks (content_block_start has {})
                    if self.current_content_block_type == "server_tool_use" and self._current_server_tool_id:
                        args = ""
                        for block in self.content_blocks:
                            if block["delta"]["type"] == "input_json_delta":
                                partial_json = block["delta"].get("partial_json")
                                if isinstance(partial_json, str):
                                    args += partial_json
                        if args:
                            try:
                                self._server_tool_inputs[self._current_server_tool_id] = json.loads(args)
                            except (json.JSONDecodeError, TypeError):
                                pass
                        server_tool_input: Final = self._server_tool_inputs.get(self._current_server_tool_id, {})
                        if self._refresh_pending_web_search_call(
                            self._current_server_tool_id, self._current_server_tool_name
                        ):
                            provider_specific_fields["web_search_calls"] = self._web_search_call_snapshot()
                        self._server_tool_calls = (
                            *self._server_tool_calls,
                            _StreamedServerToolCall(
                                id=self._current_server_tool_id,
                                type="function",
                                function=ChatCompletionToolCallFunctionChunk(
                                    name=self._current_server_tool_name,
                                    arguments=args or json.dumps(server_tool_input),
                                ),
                                index=len(self._server_tool_calls),
                                tool_calls_before=self.tool_index + 1,
                            ),
                        )
                        provider_specific_fields["server_tool_calls"] = list(self._server_tool_calls)
                        self._current_server_tool_id = None
                if self.is_response_format_tool:
                    text = self._flush_response_format_buffer()
                # Reset response_format tool tracking when block stops
                self.is_response_format_tool = False
                # Reset current content block type
                self.current_content_block_type = None
            elif type_chunk == "tool_result":
                # Handle tool_result blocks (for tool search results with tool_reference)
                # These are automatically handled by Anthropic API, we just pass them through
                pass
            elif type_chunk == "message_delta":
                finish_reason, usage, container, stop_reason_fields = self._handle_message_delta(chunk)
                provider_specific_fields.update(stop_reason_fields)
                provider_specific_fields.update(self._unrun_code_call_positions())
                text = self._release_answer_close() + self._drain_split_answer_blocks() + self._release_held_prose()
                provider_specific_fields.update(self._released_text_offsets())
                self._released_offsets_sent = True
                if container:
                    provider_specific_fields["container"] = container
                    # Store container_id and re-emit code_interpreter_results
                    # so stream_chunk_builder's last-value-wins picks up the
                    # version with container_id populated.
                    container_id: Final = container.get("id") if is_str_keyed_dict(container) else None
                    if container_id and self.tool_results:
                        self._container_id = container_id
                        provider_specific_fields["code_interpreter_results"] = self._build_code_interpreter_results()
            elif type_chunk == "message_start":
                """
                Anthropic
                chunk = {
                    "type": "message_start",
                    "message": {
                        "id": "msg_vrtx_011PqREFEMzd3REdCoUFAmdG",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-sonnet-20240229",
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {
                            "input_tokens": 270,
                            "output_tokens": 1
                        }
                    }
                }
                """
                message_start_block: Final = MessageStartBlock(**chunk)
                start_message: Final = message_start_block["message"]
                if "model" in start_message:
                    self.served_model = start_message["model"]
                input_transformations: Final = start_message.get("input_transformations")
                if input_transformations is not None:
                    provider_specific_fields["input_transformations"] = input_transformations
                if "usage" in message_start_block["message"]:
                    usage = self._handle_usage(anthropic_usage_chunk=message_start_block["message"]["usage"])
            elif type_chunk == "error":
                """
                {"type":"error","error":{"details":null,"type":"api_error","message":"Internal server error"}      }
                """
                _error_dict: Final = chunk.get("error", {}) or {}
                message: Final = _error_dict.get("message", None) or str(chunk)
                raise AnthropicError(
                    message=message,
                    status_code=500,  # it looks like Anthropic API does not return a status code in the chunk error - default to 500
                )

            text, tool_use = self._handle_json_mode_chunk(
                text=text + self._settle_held_prose(tool_use), tool_use=tool_use
            )
            refusal_fields: Final = refusal_params(provider_specific_fields)
            self._streamed_text_length += len(text)

            returned_chunk: Final = ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=index,
                        delta=Delta(
                            content=text,
                            tool_calls=[tool_use] if tool_use is not None else None,
                            provider_specific_fields=(provider_specific_fields if provider_specific_fields else None),
                            thinking_blocks=(
                                thinking_blocks
                                or (list(self._released_offset_fragments()) if type_chunk == "message_delta" else None)
                                or None
                            ),
                            reasoning_content=reasoning_content,
                            **refusal_fields,
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                usage=usage,
                id=self.response_id,
                model=self.served_model,
            )
            if type_chunk == "message_start":
                set_hidden_params(returned_chunk, {"anthropic_message_start": True})

            return returned_chunk

        except json.JSONDecodeError:
            raise ValueError(f"Failed to decode JSON from chunk: {chunk}")

    def _handle_json_mode_chunk(
        self, text: str, tool_use: ChatCompletionToolCallChunk | None
    ) -> tuple[str, ChatCompletionToolCallChunk | None]:
        """
        If JSON mode is enabled, convert the tool call to a message.

        Anthropic returns the JSON schema as part of the tool call
        OpenAI returns the JSON schema as part of the content, this handles placing it in the content

        Tool streaming follows Anthropic's fine-grained streaming pattern:
        - content_block_start: Contains complete tool info (id, name, empty arguments)
        - content_block_delta: Contains argument deltas (partial_json)
        - content_block_stop: Signals end of tool

        Reference: https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/fine-grained-tool-streaming

        Args:
            text: str
            tool_use: Optional[ChatCompletionToolCallChunk]
        Returns:
            Tuple[str, Optional[ChatCompletionToolCallChunk]]

            text: The text to use in the content
            tool_use: The ChatCompletionToolCallChunk to use in the chunk response
        """
        if not self.json_mode or tool_use is None:
            return text, tool_use

        # Check if this is a new tool call (has id)
        if tool_use.get("id") is not None:
            # New tool call from content_block_start - tool name is always complete here
            # (per Anthropic's fine-grained streaming pattern)
            tool_name: Final = tool_use.get("function", {}).get("name", "")
            self.is_response_format_tool = tool_name == RESPONSE_FORMAT_TOOL_NAME
            if self.is_response_format_tool:
                self.tool_index -= 1

        if self.is_response_format_tool and self.response_format_schema is not None:
            self.converted_response_format_tool = True
            return self._stream_response_format_fragment(tool_use, self.response_format_schema), None

        # Convert tool to content if we're tracking a response_format tool
        if self.is_response_format_tool:
            self.converted_response_format_tool = True
            return self._stream_schemaless_fragment(tool_use), None

        return text, tool_use

    def _stream_schemaless_fragment(self, tool_use: ChatCompletionToolCallChunk) -> str:
        fragment: Final = tool_use.get("function", {}).get("arguments") or ""
        if tool_use.get("id") is not None:
            self._schemaless_input_started = False
        is_first_piece: Final = not self._schemaless_input_started
        self._schemaless_input_started = self._schemaless_input_started or bool(fragment.strip())
        return _unwrapped_values_answer(fragment) if is_first_piece else fragment

    def _stream_response_format_fragment(
        self, tool_use: ChatCompletionToolCallChunk, schema: ResponseFormatSchema
    ) -> str:
        if tool_use.get("id") is not None:
            self._response_format_buffer = io.StringIO()
            held_back: Final = self._split_answer_blocks or self._streamed_answer_keys is not None
            self._response_format_verdict = "hold" if held_back else "undecided"
            return ""
        fragment: Final = tool_use.get("function", {}).get("arguments") or ""
        self._response_format_buffer.write(fragment)
        if self._response_format_verdict == "pass_through":
            return self._withhold_answer_close(fragment)
        if self._response_format_verdict == "hold":
            return ""
        buffered: Final = self._response_format_buffer.getvalue()
        self._response_format_verdict = _envelope_verdict(buffered, schema, RESPONSE_FORMAT_TOOL_NAME)
        return self._withhold_answer_close(buffered) if self._response_format_verdict == "pass_through" else ""

    def _hold_prose(self, text: str) -> str:
        if not self.json_mode or self.response_format_schema is None:
            return text
        self._held_prose += text
        return ""

    def _settle_held_prose(self, tool_use: ChatCompletionToolCallChunk | None) -> str:
        if tool_use is None or tool_use.get("id") is None or self.current_content_block_type != "tool_use":
            return ""
        return self._take_held_prose(dropped=tool_use.get("function", {}).get("name") == RESPONSE_FORMAT_TOOL_NAME)

    def _release_held_prose(self) -> str:
        return self._take_held_prose(dropped=self.converted_response_format_tool)

    def _take_held_prose(self, *, dropped: bool) -> str:
        held: Final = self._held_prose
        if not dropped:
            self._offsets_after_released_prose = {
                **self._offsets_after_released_prose,
                **self._offsets_after_held_prose,
            }
        self._held_prose = ""
        self._offsets_after_held_prose = MappingProxyType({})
        return "" if dropped else held

    def _released_text_offsets(self) -> Mapping[str, object]:
        if not self._offsets_after_released_prose:
            return {}
        return {
            FORWARDED_TEXT_OFFSETS_KEY: [
                self._offsets_after_released_prose.get(index) for index in range(self.thinking_block_index + 1)
            ]
        }

    def _released_offset_fragments(
        self,
    ) -> Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]:
        """
        The same lengths as one more fragment of each thinking block, for a client
        that puts blocks together by ``index`` and sends back only the blocks.
        """
        return [
            ChatCompletionRedactedThinkingBlock(type="redacted_thinking", index=index, text_offset=offset)
            if index in self._redacted_thinking_block_indexes
            else ChatCompletionThinkingBlock(type="thinking", thinking="", index=index, text_offset=offset)
            for index, offset in sorted(self._offsets_after_released_prose.items())
        ]

    def _withhold_answer_close(self, text: str) -> str:
        pending: Final = self._withheld_answer_close + text
        body: Final = pending.rstrip()
        cut: Final = len(body) - 1 if body.endswith("}") else len(pending)
        self._withheld_answer_close = pending[cut:]
        return pending[:cut]

    def _release_answer_close(self) -> str:
        close: Final = self._withheld_answer_close
        self._withheld_answer_close = ""
        self._streamed_answer_keys = None
        return close

    def _join_streamed_answer(self, held: str, schema: ResponseFormatSchema) -> str | None:
        streamed: Final = self._streamed_answer_keys
        fields: Final = partial_response_format_answer(held, schema)
        if streamed is None or fields is None or not streamed.isdisjoint(fields):
            return None
        self._streamed_answer_keys = streamed | frozenset(fields)
        separator: Final = ", " if streamed else ""
        return f"{separator}{response_format_answer_json(fields)[1:-1]}" if fields else ""

    def _flush_response_format_buffer(self) -> str:
        schema: Final = self.response_format_schema
        if schema is None:
            return ""
        held: Final = self._response_format_buffer.getvalue()
        verdict: Final = self._response_format_verdict
        self._response_format_buffer = io.StringIO()
        self._response_format_verdict = "undecided"
        if verdict == "pass_through":
            answer: Final = partial_response_format_answer(held, schema)
            close: Final = "" if answer is not None else self._release_answer_close()
            self._streamed_answer_keys = None if answer is None else frozenset(answer)
            return close
        joined: Final = self._join_streamed_answer(held, schema)
        if joined is not None:
            return joined
        released: Final = self._release_answer_close()
        if self._split_answer_blocks or names_a_response_format_property(held, schema):
            self._split_answer_blocks = (*self._split_answer_blocks, held)
            return released
        return released + (_held_answer(held, schema) if held else "")

    def _drain_split_answer_blocks(self) -> str:
        blocks: Final = self._split_answer_blocks
        self._split_answer_blocks = ()
        if self.response_format_schema is None or not blocks:
            return ""
        return _split_answer_text(blocks, self.response_format_schema)

    def cut_stream_chunk(self) -> ModelResponseStream | None:
        unsent: Final = self._flush_response_format_buffer() if self._response_format_buffer.getvalue() else ""
        text: Final = (
            unsent + self._release_answer_close() + self._drain_split_answer_blocks() + self._release_held_prose()
        )
        if not text and (self._released_offsets_sent or not self._offsets_after_released_prose):
            return None
        self._released_offsets_sent = True
        return ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=text or None,
                        provider_specific_fields=dict(self._released_text_offsets()) or None,
                        thinking_blocks=list(self._released_offset_fragments()) or None,
                    ),
                )
            ],
            id=self.response_id,
            model=self.served_model,
        )

    def _handle_message_delta(self, chunk: dict) -> tuple[str, Usage | None, object, Mapping[str, object]]:
        """
        Handle message_delta event for finish_reason, usage, and container.

        Args:
            chunk: The message_delta chunk

        Returns:
            Tuple of (finish_reason, usage, container)
        """
        message_delta: Final = MessageBlockDelta(**chunk)
        provider_finish_reason: Final = map_finish_reason(
            finish_reason=message_delta["delta"].get("stop_reason", "stop") or "stop"
        )
        called_only_the_response_format_tool: Final = (
            provider_finish_reason == "tool_calls" and self.converted_response_format_tool and self.tool_index < 0
        )
        finish_reason: Final = "stop" if called_only_the_response_format_tool else provider_finish_reason
        usage: Final = (
            self._handle_usage(anthropic_usage_chunk=message_delta["usage"]) if "usage" in message_delta else None
        )
        container: Final = message_delta["delta"].get("container")
        return finish_reason, usage, container, stop_reason_provider_specific_fields(message_delta["delta"])

    def _handle_accumulated_json_chunk(self, data_str: str, is_final: bool = False) -> ModelResponseStream | None:
        """
        Handle partial JSON chunks by accumulating them until valid JSON is received.

        This fixes network fragmentation issues where SSE data chunks may be split
        across TCP packets. See: https://github.com/BerriAI/litellm/issues/17473

        Mid-stream, defer parsing until the buffer's last byte can close a value:
        attempting a parse after every fragment of one large object is O(n^2) and
        holds the GIL, freezing the event loop. At end of stream (is_final) no more
        data is coming, so drain whatever complete values remain regardless of the
        trailing byte.

        Args:
            data_str: The JSON string to parse (without "data:" prefix)
            is_final: True when called from the end-of-stream drain, where the
                trailing-byte heuristic no longer applies

        Returns:
            ModelResponseStream if JSON is complete, None if still accumulating
        """
        self._json_buffer.append(data_str)

        if not is_final and not self._json_buffer.could_close_json():
            return None

        while True:
            found, decoded = self._json_buffer.pop_next_value()
            if not found:
                return None
            if isinstance(decoded, dict):
                return self.chunk_parser(chunk=decoded)

    def _parse_sse_data(self, str_line: str) -> ModelResponseStream | None:
        """
        Parse SSE data line, handling both complete and partial JSON chunks.

        Args:
            str_line: The SSE line starting with "data:"

        Returns:
            ModelResponseStream if parsing succeeded, None if accumulating partial JSON
        """
        data_str: Final = str_line[5:]  # Remove "data:" prefix

        if self.chunk_type == "accumulated_json":
            # Already in accumulation mode, keep accumulating
            return self._handle_accumulated_json_chunk(data_str)

        # Try to parse as valid JSON first
        try:
            data_json: Final = _loads_stream_chunk(data_str)
            return None if data_json is None else self.chunk_parser(chunk=data_json)
        except json.JSONDecodeError:
            # Switch to accumulation mode and start accumulating
            self.chunk_type = "accumulated_json"
            return self._handle_accumulated_json_chunk(data_str)

    @property
    def response(self) -> httpx.Response | None:
        return self._response

    # Sync iterator
    def close(self) -> None:
        response: Final = self._response
        self._response = None
        if response is not None:
            response.close()

    async def aclose(self) -> None:
        response: Final = self._response
        self._response = None
        if response is None:
            return
        if self.sync_stream:
            response.close()
            return
        await response.aclose()

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            try:
                chunk = self.response_iterator.__next__()
            except StopIteration:
                # If we have accumulated JSON when stream ends, try to parse it
                if self._json_buffer:
                    result = self._handle_accumulated_json_chunk(data_str="", is_final=True)
                    if result is not None:
                        return result
                cut_stream_chunk = self.cut_stream_chunk()
                if cut_stream_chunk is not None:
                    return cut_stream_chunk
                raise StopIteration
            except ValueError as e:
                raise RuntimeError(f"Error receiving chunk from stream: {e}")

            try:
                str_line = chunk
                if isinstance(chunk, bytes):  # Handle binary data
                    str_line = chunk.decode("utf-8")  # Convert bytes to string
                    index = str_line.find("data:")
                    if index != -1:
                        str_line = str_line[index:]

                if str_line.startswith("data:"):
                    result = self._parse_sse_data(str_line)
                    if result is not None:
                        return result
                    # If None, continue loop to get more chunks for accumulation
                else:
                    return GenericStreamingChunk(
                        text="",
                        is_finished=False,
                        finish_reason="",
                        usage=None,
                        index=0,
                        tool_use=None,
                    )
            except StopIteration:
                raise StopIteration
            except ValueError as e:
                raise RuntimeError(f"Error parsing chunk: {e},\nReceived chunk: {chunk}")

    # Async iterator
    def __aiter__(self):
        self.async_response_iterator = self.streaming_response.__aiter__()
        return self

    async def __anext__(self):
        while True:
            try:
                chunk = await self.async_response_iterator.__anext__()
            except StopAsyncIteration:
                # If we have accumulated JSON when stream ends, try to parse it
                if self._json_buffer:
                    result = self._handle_accumulated_json_chunk(data_str="", is_final=True)
                    if result is not None:
                        return result
                cut_stream_chunk = self.cut_stream_chunk()
                if cut_stream_chunk is not None:
                    return cut_stream_chunk
                raise StopAsyncIteration
            except ValueError as e:
                raise RuntimeError(f"Error receiving chunk from stream: {e}")

            try:
                str_line = chunk
                if isinstance(chunk, bytes):  # Handle binary data
                    str_line = chunk.decode("utf-8")  # Convert bytes to string
                    index = str_line.find("data:")
                    if index != -1:
                        str_line = str_line[index:]

                if str_line.startswith("data:"):
                    result = self._parse_sse_data(str_line)
                    if result is not None:
                        return result
                    # If None, continue loop to get more chunks for accumulation
                else:
                    return GenericStreamingChunk(
                        text="",
                        is_finished=False,
                        finish_reason="",
                        usage=None,
                        index=0,
                        tool_use=None,
                    )
            except StopAsyncIteration:
                raise StopAsyncIteration
            except ValueError as e:
                raise RuntimeError(f"Error parsing chunk: {e},\nReceived chunk: {chunk}")

    def convert_str_chunk_to_generic_chunk(self, chunk: str) -> ModelResponseStream | None:
        """
        Convert a string chunk to a GenericStreamingChunk

        Note: This is used for Anthropic pass through streaming logging

        We can move __anext__, and __next__ to use this function since it's common logic.
        Did not migrate them to minmize changes made in 1 PR.
        """
        str_line = chunk
        if isinstance(chunk, bytes):  # Handle binary data
            str_line = chunk.decode("utf-8")  # Convert bytes to string

        # Extract the data line from SSE format
        # SSE events can be: "event: X\ndata: {...}\n\n" or just "data: {...}\n\n"
        index: Final = str_line.find("data:")
        if index != -1:
            str_line = str_line[index:]

        if str_line.startswith("data:"):
            data_json: Final = _loads_stream_chunk(str_line[5:])
            return None if data_json is None else self.chunk_parser(chunk=data_json)
        else:
            return ModelResponseStream(id=self.response_id)
