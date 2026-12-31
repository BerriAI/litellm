import json
import re
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence, Set
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Final, NoReturn, Protocol, cast, runtime_checkable

import httpx
from openai.types.responses.response_function_web_search import ResponseFunctionWebSearch
from pydantic import BaseModel, BeforeValidator, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.anthropic_beta_headers_manager import get_unsupported_headers
from litellm.constants import (
    ANTHROPIC_BILLING_METADATA_PREFIX,
    ANTHROPIC_MIN_THINKING_BUDGET_TOKENS,
    ANTHROPIC_WEB_SEARCH_TOOL_MAX_USES,
    DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS,
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MINIMAL_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
    DROP_UNSUPPORTED_PARAMS_HINT,
    JSON_MODE_PREAMBLE_TEXT_KEY,
    RESPONSE_FORMAT_TOOL_NAME,
    RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION,
)
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_mapping
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.litellm_core_utils.asyncify import is_event_loop_running
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    coerce_token_limit,
    drops_unsupported_params,
    iter_items,
    json_contains,
    map_finish_reason,
    require_attributes,
    require_get,
    subscript,
)
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    defs_unpacked,
    invalid_type_message,
    is_present_non_string,
    is_unhashable_value_behind,
    sanitize_input_schema_for_anthropic,
    thinking_block_without_text_offset,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    RemoteMedia,
    async_format_pdf_links,
    async_inline_remote_media,
    format_pdf_links,
    inline_remote_image_urls,
    is_unformatted_pdf_link_image,
    with_remote_media_placeholders,
)
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    is_object_schema,
    schema_fragment_ref,
    schema_grammar_branch_count,
    schema_has_lookaround_pattern,
    schema_has_open_object,
    schema_has_unresolvable_ref,
    schema_optional_property_count,
    schema_string_formats,
    schema_union_property_count,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    message_field,
    parts_of,
    place_mid_conversation_system,
    split_leading_system_run,
)
from litellm.litellm_core_utils.reasoning_effort_utils import warn_non_string_reasoning_effort
from litellm.litellm_core_utils.tool_fields import tool_params_without_hosted_mcp
from litellm.llms.base_llm.base_utils import (
    ResponseFormatSchema,
    answer_json_text,
    decoded_answer_object,
    optional_str,
    response_format_answer_json,
    response_format_schema,
    split_response_format_answer,
    type_to_response_format_param,
    unwrap_response_format_envelope,
)
from litellm.llms.base_llm.chat.transformation import REQUEST_PARAMS, BaseConfig, BaseLLMException
from litellm.types.llms.anthropic import (
    ANTHROPIC_ADVISOR_TOOL_TYPE,
    ANTHROPIC_BETA_HEADER_VALUES,
    ANTHROPIC_CLIENT_TOOLSET_PREFIXES,
    ANTHROPIC_HOSTED_TOOLS,
    ANTHROPIC_TOOL_SEARCH_TOOL_TYPES,
    CLAUDE_CODE_EXECUTION_TOOL_NAMES,
    CONTAINER_UPLOAD_CODE_EXECUTION_TYPE,
    FIRST_PARTY_ANTHROPIC_API_PROVIDERS,
    AllAnthropicPassThroughMessageValues,
    AllAnthropicToolsValues,
    AnthropicCodeExecutionTool,
    AnthropicComputerTool,
    AnthropicHostedTools,
    AnthropicInputSchema,
    AnthropicMcpServerTool,
    AnthropicMessagesTool,
    AnthropicMessagesToolChoice,
    AnthropicOutputSchema,
    AnthropicOutputTokensDetails,
    AnthropicSystemMessageContent,
    AnthropicThinkingParam,
    AnthropicWebSearchTool,
    AnthropicWebSearchUserLocation,
    advisor_iteration,
)
from litellm.types.llms.openai import (
    REASONING_EFFORT,
    AllMessageValues,
    ChatCompletionCachedContent,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionSystemMessage,
    ChatCompletionThinkingBlock,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolParam,
    OpenAIMcpServerTool,
    OpenAIWebSearchOptions,
)
from litellm.types.responses.main import (
    CLAUDE_CODE_EXECUTION_RESULT_TYPES,
    HOSTED_WEB_TOOL_NAMES,
    OutputCodeInterpreterCall,
    build_code_interpreter_log_outputs,
    build_web_search_call,
    claude_code_execution_code,
)
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CompletionTokensDetailsWrapper,
    PromptTokensDetailsWrapper,
    ServerToolUse,
)
from litellm.types.utils import Message as LitellmMessage
from litellm.utils import (
    EXTRA_BODY_ROUTING_KEYS,
    ModelResponse,
    Usage,
    add_dummy_tool,
    any_assistant_message_has_thinking_blocks,
    deployment_model_info,
    get_max_tokens,
    has_tool_call_blocks,
    last_assistant_with_tool_calls_has_no_thinking_blocks,
    supports_mid_conversation_system,
    supports_reasoning,
    thinking_param_needs_replayed_thinking_blocks,
    token_counter,
)

from ..common_utils import (
    EFFORT_CAPABILITY_KEYS,
    STOP_REASON_FIELDS,
    AnthropicError,
    AnthropicModelInfo,
    chat_target_keeps_unsigned_thinking,
    disables_thinking,
    drop_clear_thinking_edits_for_model,
    eager_input_streaming_flag,
    is_claude_code_attribution_block,
    is_malformed_billing_header,
    process_anthropic_headers,
    refusal_params,
    requests_thinking,
    requires_native_compaction_beta,
    stop_reason_provider_specific_fields,
    strip_advisor_blocks_from_messages,
    tool_search_result_renamed,
    tools_marked_for_a_tool_config_point,
    validated_object_list,
    validated_object_mapping,
    with_mcp_toolsets,
    with_resolved_native_advisor_models,
    without_stale_tool_search_results,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LoggingClass = LiteLLMLoggingObj
else:
    LoggingClass = Any


# Anthropic requires tool names to match ^[a-zA-Z0-9_-]{1,128}$. Any other
# character (commonly '/' or '.' from OpenAPI-derived MCP tools, e.g.
# "actions/download-job-logs-for-workflow-run") must be replaced before
# the request is sent.
#
# A naive "replace [^a-zA-Z0-9_-] with _" is unsafe because it's lossy:
# `foo/bar` and `foo_bar` both collapse to `foo_bar`. Two tools with the
# same sanitized name would either 400 at Anthropic (duplicate) or, worse,
# cause the response side to mis-translate `foo_bar` (a name the caller
# really did register) back to `foo/bar`.
#
# Instead we build a *per-request* forward map (original -> sanitized)
# whose codomain is unique within the request: when two originals collapse
# to the same candidate, or when a sanitized name collides with an already-
# valid name elsewhere in the request, we append numeric suffixes
# (`_2`, `_3`, ...) until the result is free.
#
# The reverse map (sanitized -> original) only contains entries where the
# original was actually rewritten. So a tool whose name is already valid
# round-trips identically and is *never* mistakenly re-mapped on the
# response side.
_ANTHROPIC_TOOL_NAME_INVALID_CHARS: Final = re.compile(r"[^a-zA-Z0-9_-]")
_ANTHROPIC_TOOL_NAME_MAX_LEN: Final = 128
_DEFER_LOADING_ADAPTER: Final = TypeAdapter(bool)
_TOOL_FIELDS_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_TOOLS_ADAPTER: Final = TypeAdapter(list[object])
_CONTENT_BLOCKS_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_RESPONSE_BLOCKS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_REQUEST_PARAMS_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_OUTPUT_CONFIG_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_DECLARED_EFFORT_KEYS: Final = (*EFFORT_CAPABILITY_KEYS, "supports_adaptive_thinking")
_OUTPUT_CONFIG_EFFORTS: Final = frozenset(("high", "medium", "low", "xhigh", "max"))
EXTRA_BODY_GUARDED_KEYS: Final = EXTRA_BODY_ROUTING_KEYS | frozenset({"messages", "system", "tools", "stream"})
_NATIVE_OUTPUT_STRING_FORMATS: Final = frozenset(
    ("date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid")
)
NATIVE_OUTPUT_MAX_UNION_PARAMETERS: Final = 16
NATIVE_OUTPUT_MAX_OPTIONAL_PARAMETERS: Final = 24
NATIVE_OUTPUT_MAX_GRAMMAR_BRANCHES: Final = 2048
STRICT_TOOLS_MAX_PER_REQUEST: Final = 20


def _text_length_through(written: int, block: Mapping[str, object]) -> int:
    text: Final = block.get("text")
    return written + len(text) if block.get("type") == "text" and isinstance(text, str) else written


def _runs_claude_code(completion_response: Mapping[str, object]) -> bool:
    content: Final = filter(None, map(as_str_mapping, as_object_list(completion_response.get("content")) or ()))
    return any(
        block.get("type") == "server_tool_use" and block.get("name") in CLAUDE_CODE_EXECUTION_TOOL_NAMES
        for block in content
    )


def server_tool_use_positions(completion_response: Mapping[str, object]) -> Mapping[str, tuple[int, int]]:
    """
    Where each hosted step sat in the reply, as the length of the text and the
    number of thinking blocks written before it, so a reply split back into
    items can put the step where the model wrote it.
    """
    content: Final = tuple(filter(None, map(as_str_mapping, as_object_list(completion_response.get("content")) or ())))
    text_before: Final = tuple(accumulate(content, _text_length_through, initial=0))
    thinking_before: Final = tuple(
        accumulate((block.get("type") in ("thinking", "redacted_thinking") for block in content), initial=0)
    )
    return MappingProxyType(
        {
            block_id: (written, thought)
            for block, written, thought in zip(content, text_before, thinking_before)
            if block.get("type") == "server_tool_use" and isinstance(block_id := block.get("id"), str)
        }
    )


def _written_after_text(
    thinking_blocks: Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock],
    completion_response: Mapping[str, object],
) -> Iterator[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]:
    """
    A thinking block is signed over the text written before it, so a block
    that follows text carries the length of that text as ``text_offset``.
    """
    content: Final = tuple(filter(None, map(as_str_mapping, as_object_list(completion_response.get("content")) or ())))
    text_before: Final = tuple(
        written
        for block, written in zip(content, accumulate(content, _text_length_through, initial=0))
        if block.get("type") in ("thinking", "redacted_thinking")
    )
    for block, written in zip(thinking_blocks, text_before):
        if not written:
            yield block
        elif block["type"] == "thinking":
            yield {**block, "text_offset": written}
        else:
            yield {**block, "text_offset": written}


def _iteration_tokens(iteration: Mapping[str, object], field: str) -> int:
    count: Final = iteration.get(field)
    return int(count) if isinstance(count, (int, float)) and 0 < count < float("inf") else 0


def _tool_call_ids_failing(
    index: int, tool_calls: object, fails: Callable[[object], bool]
) -> Iterator[tuple[str, object]]:
    ids: Final = ((position, message_field(tool_call, "id")) for position, tool_call in enumerate(parts_of(tool_calls)))
    return (
        (f"messages[{index}].tool_calls[{position}].id", tool_call_id)
        for position, tool_call_id in ids
        if fails(tool_call_id)
    )


def _roles_failing(messages: Sequence[object], fails: Callable[[object], bool]) -> Iterator[tuple[str, object]]:
    roles: Final = ((index, message_field(message, "role")) for index, message in enumerate(messages))
    return ((f"messages[{index}].role", role) for index, role in roles if fails(role))


def _is_non_empty_non_string(value: object) -> bool:
    return bool(value) and is_present_non_string(value)


def _assistant_tool_call_ids_failing(
    messages: Sequence[object], fails: Callable[[object], bool]
) -> Iterator[tuple[str, object]]:
    assistant_turns: Final = (
        (index, message) for index, message in enumerate(messages) if message_field(message, "role") == "assistant"
    )
    return chain.from_iterable(
        _tool_call_ids_failing(index, message_field(message, "tool_calls"), fails) for index, message in assistant_turns
    )


def _tool_answer_ids_failing(
    messages: Sequence[object], fails: Callable[[object], bool]
) -> Iterator[tuple[str, object]]:
    answers: Final = (
        (index, message_field(message, "tool_call_id"))
        for index, message in enumerate(messages)
        if message_field(message, "role") in ("tool", "function")
    )
    return ((f"messages[{index}].tool_call_id", tool_call_id) for index, tool_call_id in answers if fails(tool_call_id))


def _is_non_string_value_behind(error: AttributeError, value: object) -> bool:
    return is_present_non_string(value) and value is error.obj


def _fields_behind(messages: Sequence[object], error: Exception) -> Iterable[tuple[str, object]]:
    match error:
        case TypeError():
            caused_error: Final = partial(is_unhashable_value_behind, error)
            return chain(
                _assistant_tool_call_ids_failing(messages, caused_error),
                _tool_answer_ids_failing(messages, caused_error),
                _roles_failing(messages, caused_error),
            )
        case AttributeError():
            return _assistant_tool_call_ids_failing(messages, partial(_is_non_string_value_behind, error))
        case _:
            return ()


def admitted_extra_body(
    extra_body: Mapping[str, object], request: Mapping[str, object], drop_params: bool
) -> Mapping[str, object] | AnthropicError:
    guarded: Final = sorted(EXTRA_BODY_GUARDED_KEYS.intersection(extra_body))
    if guarded and not drop_params:
        return AnthropicError(
            status_code=400,
            message=f"extra_body can't set {', '.join(guarded)}, since litellm builds them from the request. "
            "Send them as request fields, or set drop_params to drop them",
        )
    if guarded:
        litellm.verbose_logger.warning("drop_params dropped extra_body keys %s, since litellm builds them", guarded)
    unguarded: Final = {key: value for key, value in extra_body.items() if key not in EXTRA_BODY_GUARDED_KEYS}
    match unguarded.get("max_tokens"), request.get("max_tokens"):
        case (int() as requested_cap, int() as admitted_cap) if requested_cap > admitted_cap and not drop_params:
            return AnthropicError(
                status_code=400,
                message=f"extra_body can't raise max_tokens above the request's max_tokens ({admitted_cap}). "
                "Send max_tokens as a request field, or set drop_params to cap it",
            )
        case (int() as requested_cap, int() as admitted_cap) if requested_cap > admitted_cap:
            return MappingProxyType({**unguarded, "max_tokens": admitted_cap})
        case _:
            return MappingProxyType(unguarded)


THINKING_MIN_TOP_P: Final = 0.95


def without_params_thinking_rejects(request: Mapping[str, object], model: str) -> Mapping[str, object]:
    thinking: Final = as_str_mapping(request.get("thinking"))
    thinking_type: Final = None if thinking is None else thinking.get("type")
    if thinking_type not in ("enabled", "adaptive"):
        return request
    top_p: Final = request.get("top_p")
    tool_choice: Final = as_str_mapping(request.get("tool_choice"))
    rejected: Final = frozenset(
        key
        for key, is_rejected in (
            ("temperature", request.get("temperature") not in (None, 1)),
            ("top_p", isinstance(top_p, (int, float)) and top_p < THINKING_MIN_TOP_P),
            ("top_k", request.get("top_k") is not None),
            (
                "tool_choice",
                thinking_type == "enabled" and tool_choice is not None and tool_choice.get("type") in ("any", "tool"),
            ),
        )
        if is_rejected
    )
    if not rejected:
        return request
    litellm.verbose_logger.warning(
        "drop_params dropped %s for model=%s, since Anthropic rejects them while thinking is on "
        "(a forced tool_choice is downgraded to 'auto')",
        sorted(rejected),
        model,
    )
    downgraded_tool_choice: Final = (
        {"tool_choice": {key: value for key, value in (tool_choice or {}).items() if key != "name"} | {"type": "auto"}}
        if "tool_choice" in rejected
        else {}
    )
    return {key: value for key, value in request.items() if key not in rejected} | downgraded_tool_choice


def with_extra_body_fields(params: Mapping[str, object]) -> Mapping[str, object]:
    extra_body: Final = request_extra_body(params.get("extra_body"))
    fields: Final[Mapping[str, object]] = MappingProxyType({}) if isinstance(extra_body, AnthropicError) else extra_body
    return MappingProxyType(
        {
            **{key: value for key, value in params.items() if key != "extra_body"},
            **{key: value for key, value in fields.items() if key not in EXTRA_BODY_GUARDED_KEYS},
        }
    )


def request_extra_body(extra_body: object) -> Mapping[str, object] | AnthropicError:
    match extra_body:
        case None:
            return MappingProxyType({})
        case Mapping():
            return _REQUEST_PARAMS_ADAPTER.validate_python(extra_body)
        case _:
            return AnthropicError(
                status_code=400,
                message=f"Invalid type for 'extra_body': expected an object, got {type(extra_body).__name__}",
            )


def non_string_message_field_error(messages: Sequence[object], error: Exception) -> AnthropicError | None:
    malformed_field: Final = next(
        chain(_roles_failing(messages, _is_non_empty_non_string), _fields_behind(messages, error)), None
    )
    if malformed_field is None:
        return None
    return AnthropicError(status_code=400, message=invalid_type_message(*malformed_field))


def _is_non_list_collection(value: object) -> bool:
    return isinstance(value, (str, bytes, bytearray, Set, Mapping))


def _is_non_list_thinking_blocks(value: object) -> bool:
    return isinstance(value, (int, float)) or (_is_non_list_collection(value) and bool(value))


def _thinking_block_fault(field: str, block: object) -> tuple[str, object, str] | None:
    if not isinstance(block, Mapping):
        return (field, block, "an object")
    block_type: Final = cast(Mapping[str, object], block).get("type")  # cast-ok: isinstance proved a mapping
    if isinstance(block_type, str):
        return None
    return (f"{field}.type", block_type, "a string")


def _thinking_blocks_faults(index: int, thinking_blocks: object) -> tuple[tuple[str, object, str], ...]:
    if _is_non_list_thinking_blocks(thinking_blocks):
        return ((f"messages[{index}].thinking_blocks", thinking_blocks, "a list"),)
    faults: Final = (
        _thinking_block_fault(f"messages[{index}].thinking_blocks[{position}]", block)
        for position, block in enumerate(parts_of(thinking_blocks))
    )
    return tuple(fault for fault in faults if fault is not None)


def malformed_thinking_blocks_error(messages: Sequence[object]) -> AnthropicError | None:
    assistant_turns: Final = (
        (index, message) for index, message in enumerate(messages) if message_field(message, "role") == "assistant"
    )
    fault: Final = next(
        chain.from_iterable(
            _thinking_blocks_faults(index, message_field(message, "thinking_blocks"))
            for index, message in assistant_turns
        ),
        None,
    )
    if fault is None:
        return None
    return AnthropicError(status_code=400, message=invalid_type_message(*fault))


def _with_thinking_blocks(message: AllMessageValues, thinking_blocks: Sequence[object] | None) -> AllMessageValues:
    if isinstance(message, BaseModel):
        return cast(  # cast-ok: a replayed response Message reads like a message dict
            AllMessageValues, message.model_copy(update={"thinking_blocks": thinking_blocks})
        )
    return cast(  # cast-ok: dict spread keeps message shape
        AllMessageValues, {**message, "thinking_blocks": thinking_blocks}
    )


def without_malformed_thinking_blocks(message: AllMessageValues) -> AllMessageValues:
    thinking_blocks: Final = message_field(message, "thinking_blocks")
    if not _thinking_blocks_faults(0, thinking_blocks):
        return message
    if _is_non_list_thinking_blocks(thinking_blocks):
        return _with_thinking_blocks(message, None)
    return _with_thinking_blocks(
        message, tuple(block for block in parts_of(thinking_blocks) if _thinking_block_fault("", block) is None)
    )


def _is_non_sequence_iterable(value: object) -> bool:
    return isinstance(value, Iterable) and not isinstance(value, (Sequence, Mapping, Set))


def _repeatable_blocks_by_identity(turns: Iterable[object]) -> Mapping[int, tuple[object, ...]]:
    values: Final = (
        message_field(turn, "thinking_blocks") for turn in turns if message_field(turn, "role") == "assistant"
    )
    iterables: Final = {
        id(value): cast(Iterable[object], value)  # cast-ok: _is_non_sequence_iterable proved it is iterable
        for value in values
        if _is_non_sequence_iterable(value)
    }
    return MappingProxyType({key: tuple(value) for key, value in iterables.items()})


def _with_repeatable_thinking_blocks(
    message: AllMessageValues, repeatable: Mapping[int, tuple[object, ...]]
) -> AllMessageValues:
    blocks: Final = repeatable.get(id(message_field(message, "thinking_blocks")))
    return message if blocks is None else _with_thinking_blocks(message, blocks)


def _is_unreadable_content_block(block: object) -> bool:
    if not isinstance(block, Mapping):
        return not callable(getattr(block, "get", None))
    return not isinstance(cast(Mapping[str, object], block).get("type"), str)  # cast-ok: isinstance proved a mapping


def _has_unreadable_content_block(messages: Sequence[object]) -> bool:
    blocks: Final = chain.from_iterable(parts_of(message_field(message, "content")) for message in messages)
    return any(_is_unreadable_content_block(block) for block in blocks)


def _translates_cleanly(
    translate: Callable[[Sequence[AllMessageValues]], Sequence[AllAnthropicPassThroughMessageValues]],
    conversation: Sequence[AllMessageValues],
) -> bool:
    try:
        return not _has_unreadable_content_block(translate(with_remote_media_placeholders(conversation)))
    except Exception:  # noqa: BLE001  # the translator raises many types and any failure means this probe failed
        return False


@dataclass(frozen=True, slots=True)
class _ThinkingBlocksTranslation:
    messages: Sequence[AllAnthropicPassThroughMessageValues]
    cleaned_conversation: Sequence[AllMessageValues] | None = None


def _replays_thinking(messages: Sequence[object]) -> bool:
    blocks: Final = chain.from_iterable(parts_of(message_field(message, "content")) for message in messages)
    return any(message_field(block, "type") in ("thinking", "redacted_thinking") for block in blocks)


def _replays_tool_use(messages: Sequence[object]) -> bool:
    blocks: Final = chain.from_iterable(parts_of(message_field(message, "content")) for message in messages)
    return any(message_field(block, "type") == "tool_use" for block in blocks)


def _may_drop_thinking_param(thinking: object) -> bool:
    return litellm.modify_params and thinking_param_needs_replayed_thinking_blocks(thinking)


def anthropic_thinking_lacks_replayed_blocks(thinking: object, messages: Sequence[object]) -> bool:
    return _may_drop_thinking_param(thinking) and _replays_tool_use(messages) and not _replays_thinking(messages)


def _thinking_param_lacks_replayed_blocks(
    thinking: object,
    messages: Sequence[AllMessageValues],
    *,
    drop_params: bool = False,
    keeps_unsigned_thinking: bool = False,
) -> bool:
    if not _may_drop_thinking_param(thinking):
        return False
    from litellm.litellm_core_utils.prompt_templates.factory import has_replayable_thinking_block

    turns: Final = list(messages)
    if any(
        turn["role"] == "assistant"
        and has_replayable_thinking_block(
            turn, drop_params=drop_params, keeps_unsigned_thinking=keeps_unsigned_thinking
        )
        for turn in turns
    ):
        return False
    return last_assistant_with_tool_calls_has_no_thinking_blocks(
        turns
    ) and not any_assistant_message_has_thinking_blocks(turns)


def translated_without_malformed_thinking_blocks(
    translate: Callable[[Sequence[AllMessageValues]], Sequence[AllAnthropicPassThroughMessageValues]],
    conversation: Sequence[AllMessageValues],
    messages: Sequence[AllMessageValues],
    drop_params: bool,
) -> _ThinkingBlocksTranslation | AnthropicError:
    repeatable: Final = _repeatable_blocks_by_identity(chain(messages, conversation))
    repeatable_conversation: Final = tuple(
        _with_repeatable_thinking_blocks(message, repeatable) for message in conversation
    )
    thinking_blocks_error: Final = malformed_thinking_blocks_error(
        tuple(_with_repeatable_thinking_blocks(message, repeatable) for message in messages)
    )
    if thinking_blocks_error is None or _translates_cleanly(translate, repeatable_conversation):
        return _ThinkingBlocksTranslation(translate(repeatable_conversation))
    cleaned_conversation: Final = tuple(
        without_malformed_thinking_blocks(message) for message in repeatable_conversation
    )
    if not _translates_cleanly(translate, cleaned_conversation):
        return _ThinkingBlocksTranslation(translate(repeatable_conversation))
    if not drop_params:
        return thinking_blocks_error
    return _ThinkingBlocksTranslation(translate(cleaned_conversation), cleaned_conversation)


def _tool_type(tool: object) -> str | None:
    match tool:
        case {"type": str() as tool_type}:
            return tool_type
        case _:
            return None


def _requested_effort(reasoning_effort: object) -> str | None:
    match reasoning_effort:
        case str():
            return reasoning_effort
        case {"effort": str(effort)}:
            return effort
        case _:
            return None


def _is_openai_tool_search_tool(tool: object) -> bool:
    return _tool_type(tool) == "tool_search"


def _is_anthropic_tool_search_tool(tool: object) -> bool:
    return _tool_type(tool) in ANTHROPIC_TOOL_SEARCH_TOOL_TYPES


def is_anthropic_client_toolset(tool: object) -> bool:
    tool_type: Final = _tool_type(tool)
    return tool_type is not None and tool_type.startswith(ANTHROPIC_CLIENT_TOOLSET_PREFIXES)


_TOOL_TYPES_ANTHROPIC_EXPRESSES: Final = frozenset(
    {
        "function",
        "custom",
        "namespace",
        "url",
        "mcp",
        "tool_search_tool_regex_20251119",
        "tool_search_tool_bm25_20251119",
        ANTHROPIC_ADVISOR_TOOL_TYPE,
    }
)
_TOOL_TYPE_PREFIXES_ANTHROPIC_EXPRESSES: Final = (
    *ANTHROPIC_CLIENT_TOOLSET_PREFIXES,
    *(hosted_tool.value for hosted_tool in ANTHROPIC_HOSTED_TOOLS),
)


_ANTHROPIC_COMPUTER_TOOL_TYPE: Final = re.compile(r"computer_\d{8}")
_OPENAI_WEB_SEARCH_TOOL_TYPE: Final = re.compile(r"web_search(?:_preview)?(?:_\d{4}_\d{2}_\d{2})?")


def _anthropic_expresses_tool_type(tool_type: str) -> bool:
    return _OPENAI_WEB_SEARCH_TOOL_TYPE.fullmatch(tool_type) is None and (
        tool_type in _TOOL_TYPES_ANTHROPIC_EXPRESSES
        or tool_type.startswith(_TOOL_TYPE_PREFIXES_ANTHROPIC_EXPRESSES)
        or _ANTHROPIC_COMPUTER_TOOL_TYPE.fullmatch(tool_type) is not None
    )


def _is_anthropic_computer_tool(tool: object) -> bool:
    match as_str_mapping(tool):
        case {"type": str() as tool_type} as fields if "function" not in fields:
            return _ANTHROPIC_COMPUTER_TOOL_TYPE.fullmatch(tool_type) is not None
        case _:
            return False


def _reaches_anthropic_as_sent(tool: object) -> bool:
    return is_anthropic_client_toolset(tool) or _is_anthropic_computer_tool(tool)


def _tool_type_anthropic_cannot_express(tool: object) -> str | None:
    match as_str_mapping(tool):
        case {"type": str() as tool_type, "function": _} if tool_type.startswith("computer_"):
            return None
        case {"type": str() as tool_type} if not _anthropic_expresses_tool_type(tool_type):
            return tool_type
        case _:
            return None


def _tool_type_databricks_claude_cannot_express(tool: object) -> str | None:
    return _tool_type(tool) if _reaches_anthropic_as_sent(tool) else _tool_type_anthropic_cannot_express(tool)


def _unexpressible_types(tool: object, cannot_express: Callable[[object], str | None]) -> tuple[str, ...]:
    match as_str_mapping(tool):
        case {"type": "namespace", "tools": list() as members}:
            return tuple(
                tool_type
                for member in _TOOLS_ADAPTER.validate_python(members)
                if (tool_type := cannot_express(member)) is not None
            )
        case _:
            return tuple(tool_type for tool_type in (cannot_express(tool),) if tool_type is not None)


def _expressible_part(tool: object, cannot_express: Callable[[object], str | None]) -> object | None:
    match as_str_mapping(tool):
        case {"type": "namespace", "tools": list() as members} as fields:
            return {
                **fields,
                "tools": [
                    member for member in _TOOLS_ADAPTER.validate_python(members) if cannot_express(member) is None
                ],
            }
        case _:
            return tool if cannot_express(tool) is None else None


def _without_defer_loading(fields: object) -> object:
    match fields:
        case Mapping():
            return {
                key: value
                for key, value in _TOOL_FIELDS_ADAPTER.validate_python(fields).items()
                if key != "defer_loading"
            }
        case _:
            return fields


def _member_without_deferral(member: object) -> object:
    match member:
        case Mapping():
            return {
                key: _without_defer_loading(value) if key == "function" else value
                for key, value in _TOOL_FIELDS_ADAPTER.validate_python(member).items()
                if key != "defer_loading"
            }
        case _:
            return member


def _namespace_members_without_deferral(members: object) -> object:
    match members:
        case list():
            return [_member_without_deferral(member) for member in _TOOLS_ADAPTER.validate_python(members)]
        case _:
            return members


def _field_without_deferral(key: str, value: object) -> object:
    match key:
        case "function":
            return _without_defer_loading(value)
        case "tools":
            return _namespace_members_without_deferral(value)
        case _:
            return value


def _without_deferral(tool: object) -> object:
    match tool:
        case Mapping():
            return {
                key: _field_without_deferral(key, value)
                for key, value in _TOOL_FIELDS_ADAPTER.validate_python(tool).items()
                if key != "defer_loading"
            }
        case _:
            return tool


def _validated_defer_loading(value: object) -> bool:
    try:
        return _DEFER_LOADING_ADAPTER.validate_python(value, strict=True)
    except ValidationError as exc:
        raise litellm.utils.UnsupportedParamsError(message="defer_loading must be a boolean", status_code=400) from exc


def _hosted_web_tool_use(block: object) -> tuple[str, str, object] | None:
    match block:
        case {
            "type": "server_tool_use",
            "name": str() as name,
            "id": str() as call_id,
            "input": object() as tool_input,
        } if name in HOSTED_WEB_TOOL_NAMES:
            return call_id, name, tool_input
        case _:
            return None


def _server_tool_use_id(block: object) -> str | None:
    match block:
        case {"type": "server_tool_use", "id": str() as call_id}:
            return call_id
        case _:
            return None


def _dict_or_empty(value: object) -> object:
    return validated_object_mapping(value) or {}


_RESPONSE_BODY_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(
    Annotated[Mapping[str, object], BeforeValidator(_dict_or_empty)]
)


def _server_tool_use_ids(completion_response: Mapping[str, object]) -> frozenset[str]:
    blocks: Final = _CONTENT_BLOCKS_ADAPTER.validate_python(completion_response.get("content") or ())
    return frozenset(filter(None, map(_server_tool_use_id, blocks)))


def _hosted_web_call(call_id: str, tool_name: str, tool_input: object, result: object) -> ResponseFunctionWebSearch:
    return build_web_search_call(
        tool_id=call_id,
        tool_input=tool_input,
        result=result,
        status=None if result is not None else "in_progress",
        tool_name=tool_name,
    )


class _AnthropicCacheCreation(TypedDict, total=False):
    ephemeral_5m_input_tokens: ReadOnly[int | None]
    ephemeral_1h_input_tokens: ReadOnly[int | None]


class _AnthropicUsageIteration(TypedDict, total=False):
    """One entry of the ``usage.iterations`` array on an Anthropic response."""

    input_tokens: ReadOnly[int | None]
    output_tokens: ReadOnly[int | None]
    cache_creation_input_tokens: ReadOnly[int | None]
    cache_read_input_tokens: ReadOnly[int | None]
    cache_creation: ReadOnly[_AnthropicCacheCreation]
    type: ReadOnly[str | None]
    model: ReadOnly[str | None]


class _AnthropicToolResultBlock(TypedDict, total=False):
    """A ``*_tool_result`` content block on an Anthropic response."""

    type: ReadOnly[str]
    tool_use_id: ReadOnly[str]
    content: ReadOnly[object]


def _provider_fields_with_tool_names(message: object, forward_map: Mapping[str, str]) -> Mapping[str, object] | None:
    provider_fields: Final = as_str_mapping(message_field(message, "provider_specific_fields"))
    replayed_results: Final = parts_of(provider_fields.get("tool_results")) if provider_fields is not None else ()
    if provider_fields is None or not replayed_results:
        return None
    return {
        **provider_fields,
        "tool_results": [tool_search_result_renamed(result, forward_map) for result in replayed_results],
    }


_ENUM_TYPE_CHECKS: Final[Mapping[object, Callable[[object], bool]]] = MappingProxyType(
    {
        "null": lambda v: v is None,
        "boolean": lambda v: isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "string": lambda v: isinstance(v, str),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
    }
)


def _enum_conflicts_with_declared_type(schema: Mapping[str, object]) -> bool:
    """Whether ``schema``'s ``enum`` cannot match its declared ``type``."""
    enum_values: Final = schema.get("enum")
    declared_type: Final = schema.get("type")
    if not isinstance(enum_values, list) or declared_type is None:
        return False
    if isinstance(declared_type, list):
        return True
    check: Final = _ENUM_TYPE_CHECKS.get(declared_type)
    enum_items: Final = cast(list[object], enum_values)  # cast-ok: isinstance above proved it is a list
    return check is not None and not all(check(value) for value in enum_items)


def _as_json_object(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None


def _filtered_output_subschema(value: object) -> object:
    subschema: Final = _as_json_object(value)
    return value if subschema is None else AnthropicConfig.filter_anthropic_output_schema(subschema)


def _filtered_output_subschemas(value: object) -> object:
    subschemas: Final = _as_json_object(value)
    if subschemas is None:
        return value
    return {name: _filtered_output_subschema(subschema) for name, subschema in subschemas.items()}


def _filtered_output_branches(branches: Sequence[object]) -> Sequence[object]:
    return [_filtered_output_subschema(branch) for branch in branches]


class _SupportsStartswith(Protocol):
    def startswith(self, prefix: str, /) -> bool: ...


@runtime_checkable
class _SupportsAdd(Protocol):
    def __add__(self, other: object, /) -> object: ...


def _concatenated(left: object, right: str | Sequence[object]) -> object:
    if isinstance(left, _SupportsAdd):
        return left + right
    raise TypeError(f"unsupported operand type(s) for +: '{type(left).__name__}' and '{type(right).__name__}'")


def _extended_any_of(result: Mapping[str, object], branches: Sequence[object]) -> object:
    filtered: Final = _filtered_output_branches(branches)
    return _concatenated(result["anyOf"], filtered) if "anyOf" in result else filtered


def _described_with_note(description: object, note: str) -> object:
    return _concatenated(_concatenated(description, " "), note) if description else note


# Single, internal-only key on ``litellm_params`` used to thread the per-
# request reverse map (sanitized -> original) from request build to response
# parsing. ``litellm_params`` is never serialized to a provider; ``optional_
# params`` IS (it becomes the JSON body via ``data = {**optional_params}``).
# Keep these two channels strictly separate -- never stash internal
# coordination state in ``optional_params``.
ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY: Final = "_anthropic_tool_name_map"


def _basic_sanitize_anthropic_tool_name(name: str) -> str:
    """Lossy: replace [^a-zA-Z0-9_-] with '_' and truncate to 128.

    Used as a candidate generator for the per-request forward map.
    Callers should NOT use this directly for translation -- always go
    through the forward map so collisions are resolved.
    """
    if not isinstance(name, str) or not name:
        return name
    return _ANTHROPIC_TOOL_NAME_INVALID_CHARS.sub("_", name)[:_ANTHROPIC_TOOL_NAME_MAX_LEN]


def build_anthropic_tool_name_maps(
    original_names: list[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Build (forward, reverse) tool-name maps for a single request.

    forward[original] = sanitized   -- only present when name was rewritten
    reverse[sanitized] = original   -- inverse of `forward`

    Properties:
    - All sanitized names satisfy ^[a-zA-Z0-9_-]{1,128}$.
    - Sanitized names are unique within the request (no two originals
      collide on the wire).
    - A name that's already valid AND doesn't collide with another tool's
      sanitized form passes through untouched and is absent from the maps.
      That's the key correctness property: response-side translation only
      runs on entries we actually rewrote, so a tool legitimately named
      `foo_bar` is never incorrectly retyped to `foo/bar` just because
      some *other* request had that pair.
    - Order-dependent: when two originals would clash, the *second* one
      seen gets the disambiguating suffix. Callers should preserve the
      caller's tool order (we do).
    """
    forward: Final[dict[str, str]] = {}
    used: Final[set[str]] = set()

    # First pass: reserve slots for names that are already valid so they
    # always have priority regardless of input order.
    for original in original_names:
        if not isinstance(original, str) or not original:
            continue
        candidate = _basic_sanitize_anthropic_tool_name(original)
        if candidate == original:
            used.add(candidate)

    # Second pass: sanitize/disambiguate names that need rewriting.
    for original in original_names:
        if not isinstance(original, str) or not original:
            continue
        candidate = _basic_sanitize_anthropic_tool_name(original)
        if candidate == original:
            continue
        # Skip duplicates of the same original name. Without this guard the
        # second pass would assign a fresh suffix and overwrite the forward
        # map entry, causing every reference to map to the suffixed name and
        # leaving the original sanitized slot orphaned in `used` with no
        # reverse mapping.
        if original in forward:
            continue
        # Disambiguate against names already chosen this request.
        unique = candidate
        n = 1
        while unique in used:
            n += 1
            suffix = f"_{n}"
            # Keep within the 128-char cap.
            head = candidate[: _ANTHROPIC_TOOL_NAME_MAX_LEN - len(suffix)]
            unique = f"{head}{suffix}"
        forward[original] = unique
        used.add(unique)
    reverse: Final = {v: k for k, v in forward.items()}
    return forward, reverse


REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT: Final[dict[str, str]] = {
    "low": "low",
    "minimal": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}

DROP_UNSUPPORTED_OUTPUT_CONFIG_WARNING: Final = (
    "Dropping unsupported `output_config` for model=%s "
    "(drop_params=True). Effort is only supported on Opus 4.5+, "
    "Sonnet 4.6+, and Mythos Preview."
)

DROP_UNSUPPORTED_EFFORT_WARNING: Final = "Dropping `output_config.effort` for model=%s under drop_params: %s"

DROP_UNSUPPORTED_ADAPTIVE_THINKING_WARNING: Final = (
    "Dropping adaptive `thinking` for model=%s: max_tokens is too small to fit the minimum thinking budget."
)

DROP_UNSUPPORTED_SPEED_WARNING: Final = (
    "Dropping unsupported `speed` for model=%s (drop_params=True). Fast mode is only supported on select Opus models."
)
SERVICE_TIER_PROVIDERS: Final = FIRST_PARTY_ANTHROPIC_API_PROVIDERS | {"azure_ai"}

OPENAI_TO_ANTHROPIC_SERVICE_TIER: Final = MappingProxyType(
    {"auto": "auto", "default": "standard_only", "standard_only": "standard_only"}
)

ANTHROPIC_TO_OPENAI_SERVICE_TIER: Final = MappingProxyType({"standard_only": "default"})


def openai_service_tier(anthropic_tier: str) -> str:
    return ANTHROPIC_TO_OPENAI_SERVICE_TIER.get(anthropic_tier, anthropic_tier)


DROP_UNSUPPORTED_SERVICE_TIER_WARNING: Final = (
    "Dropping unsupported `service_tier` for model=%s (drop_params=True). "
    "Anthropic only accepts 'auto' and 'standard_only'."
)

MESSAGES_SERVICE_TIER_PROVIDERS: Final = SERVICE_TIER_PROVIDERS | {"bedrock_mantle"}

DROP_SERVICE_TIER_PROVIDER_WARNING: Final = (
    "Dropping `service_tier` for model=%s on provider=%s. Only the Anthropic API routes accept it."
)

DROP_UNSUPPORTED_TOOL_SEARCH_WARNING: Final = (
    "Dropping the OpenAI `tool_search` tool and the `defer_loading` of the other tools for model=%s on %s "
    "(drop_params=True) because this route cannot run that tool search."
)


TOOL_SEARCH_MODEL_INFO_REMEDY: Final = (
    " If this model does run tool search, set `supports_tool_search: true` in its `model_info`, or for the SDK "
    "with `litellm.register_model`."
)


DROP_UNEXPRESSIBLE_TOOLS_WARNING: Final = (
    "Dropping the %s tool(s) for model=%s on %s (drop_params=True) because LiteLLM does not map them to a Claude "
    "tool on this endpoint."
)


def tools_anthropic_can_express(tools: Sequence[object], model: str, route: str, drop_params: bool) -> Sequence[object]:
    return _tools_expressible_by(_tool_type_anthropic_cannot_express, tools, model, route, drop_params)


def tools_databricks_claude_can_express(tools: Sequence[object], model: str, drop_params: bool) -> Sequence[object]:
    return _tools_expressible_by(_tool_type_databricks_claude_cannot_express, tools, model, "databricks", drop_params)


def _tools_expressible_by(
    cannot_express: Callable[[object], str | None],
    tools: Sequence[object],
    model: str,
    route: str,
    drop_params: bool,
) -> Sequence[object]:
    unexpressible_types: Final = tuple(
        dict.fromkeys(chain.from_iterable(_unexpressible_types(tool, cannot_express) for tool in tools))
    )
    if not unexpressible_types:
        return tools
    named_types: Final = ", ".join(f"`{tool_type}`" for tool_type in unexpressible_types)
    if not (litellm.drop_params or drop_params):
        raise litellm.utils.UnsupportedParamsError(
            message=(
                f"{model} on {route} does not support the {named_types} tool type, since LiteLLM does not map it "
                "to a Claude tool on this endpoint. To drop it, set `litellm.drop_params=True` or for proxy:\n\n"
                "`litellm_settings:\n drop_params: true`\n"
            ),
            status_code=400,
        )
    litellm.verbose_logger.warning(DROP_UNEXPRESSIBLE_TOOLS_WARNING, named_types, model, route)
    return [part for part in (_expressible_part(tool, cannot_express) for tool in tools) if part is not None]


def openai_tool_call_chunk(
    tool_id: str, name: str, arguments: str, index: int, content_block: Mapping[str, object]
) -> ChatCompletionToolCallChunk:
    function: Final = ChatCompletionToolCallFunctionChunk(name=name, arguments=arguments)
    match content_block.get("toolset_name"):
        case str() as toolset_name:
            return ChatCompletionToolCallChunk(
                id=tool_id,
                type="function",
                function=function,
                index=index,
                provider_specific_fields={"toolset_name": toolset_name},
            )
        case _:
            return ChatCompletionToolCallChunk(id=tool_id, type="function", function=function, index=index)


def tools_without_unsupported_tool_search(
    tools: Sequence[object], model: str, route: str, drop_params: bool, remedy: str
) -> Sequence[object]:
    if not any(_is_openai_tool_search_tool(tool) for tool in tools):
        return tools
    if not (litellm.drop_params or drop_params):
        raise litellm.utils.UnsupportedParamsError(
            message=(
                f"{model} on {route} cannot run the OpenAI `tool_search` tool as sent. Only a server-executed "
                f"`tool_search` on a route that supports tool search becomes Anthropic's tool search.{remedy} "
                "To drop it and the `defer_loading` of the other tools, set `litellm.drop_params=True` or for "
                "proxy:\n\n`litellm_settings:\n drop_params: true`\n"
            ),
            status_code=400,
        )
    litellm.verbose_logger.warning(DROP_UNSUPPORTED_TOOL_SEARCH_WARNING, model, route)
    return [_without_deferral(tool) for tool in tools if not _is_openai_tool_search_tool(tool)]


def mapped_max_output_tokens(cost_map_key: str) -> int | None:
    row: Final = object_mapping(litellm.model_cost.get(cost_map_key)) or {}  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # cost map rows are untyped JSON
    match row.get("max_output_tokens"):
        case int() as max_tokens:
            return max_tokens
        case _:
            return None


def _own_max_output_tokens(model: str) -> int | None:
    try:
        return get_max_tokens(model)
    except Exception:
        return None


def _strict_openai_tool(tool: Mapping[str, object], nested: bool) -> tuple[str, Mapping[str, object]] | None:
    if "input_schema" in tool:
        return None
    function: Final = object_mapping(tool.get("function")) or (tool if nested else {})
    name: Final = function.get("name")
    if function.get("strict") is not True or not isinstance(name, str):
        return None
    return name, object_mapping(function.get("parameters")) or {}


def _parameters_of_openai_tools_requesting_strict(tools: object) -> Mapping[str, Mapping[str, object]]:
    top_level: Final = tuple(
        fields for tool in validated_object_list(tools) or () if (fields := object_mapping(tool)) is not None
    )
    nested: Final = chain.from_iterable(
        validated_object_list(tool.get("tools")) or () for tool in top_level if tool.get("type") == "namespace"
    )
    candidates: Final = chain(
        (_strict_openai_tool(tool, nested=False) for tool in top_level if tool.get("type") != "namespace"),
        (_strict_openai_tool(object_mapping(tool) or {}, nested=True) for tool in nested),
    )
    return dict(candidate for candidate in candidates if candidate is not None)


def _with_strict_input_schema(
    tool: Mapping[str, object], openai_parameters: Mapping[str, object]
) -> Mapping[str, object] | None:
    translated_schema: Final = object_mapping(tool.get("input_schema"))
    if translated_schema is None:
        return None
    translation_lost_a_root_ref: Final = "$ref" in openai_parameters
    input_schema: Final = openai_parameters if translation_lost_a_root_ref else translated_schema
    strict_schema: Final = AnthropicConfig.native_output_schema(defs_unpacked(input_schema, keep_ref_siblings=True))
    if strict_schema is None:
        return None
    return {**tool, "input_schema": sanitize_input_schema_for_anthropic(strict_schema), "strict": True}


STRICT_FORWARDED_TOOL_NAMES_PARAM: Final = "litellm_strict_forwarded_tool_names"
_TOOL_NAMES: Final = TypeAdapter(list[str])


def forwarded_strict_tool_names(params: Mapping[str, object]) -> frozenset[str] | None:
    """
    The tool names litellm forwarded ``strict`` for, or None when ``params`` holds no such list. A value of any other
    shape under this name is the caller's own field, and it goes to the provider like every other field litellm does
    not know.
    """
    try:
        return frozenset(_TOOL_NAMES.validate_python(params.get(STRICT_FORWARDED_TOOL_NAMES_PARAM)))
    except ValidationError:
        return None


def _within_strict_request_limits(strict_schemas: Sequence[Mapping[str, object]], strict_tool_count: int) -> bool:
    return (
        strict_tool_count <= STRICT_TOOLS_MAX_PER_REQUEST
        and sum(map(schema_optional_property_count, strict_schemas)) <= NATIVE_OUTPUT_MAX_OPTIONAL_PARAMETERS
        and sum(map(schema_union_property_count, strict_schemas)) <= NATIVE_OUTPUT_MAX_UNION_PARAMETERS
    )


def _tools_with_strict_forwarded(
    tools: Sequence[object],
    requested: Mapping[str, Mapping[str, object]],
    route_takes_strict: bool,
    output_format: object,
) -> Sequence[object]:
    """
    Put ``strict: true`` on the translated tools whose OpenAI form asked for it.

    Claude compiles every strict tool and the native output schema into one grammar, and it rejects the whole
    request when a schema cannot be compiled or the request holds too many strict tools, optional parameters, or
    union parameters. A tool keeps ``strict`` only while the request stays acceptable, so a request that works
    without ``strict`` never starts failing because of it.
    """
    fields_by_tool: Final = tuple(object_mapping(tool) or {} for tool in tools)
    candidates: Final = {
        str(fields["name"]): strict_tool
        for fields in fields_by_tool
        if route_takes_strict
        and fields.get("type") == "custom"
        and fields.get("name") in requested
        and (strict_tool := _with_strict_input_schema(fields, requested[str(fields["name"])])) is not None
    }
    caller_strict_tools: Final = tuple(
        fields for fields in fields_by_tool if fields.get("strict") is True and fields.get("name") not in candidates
    )
    strict_schemas: Final = tuple(
        schema
        for source in (*candidates.values(), *caller_strict_tools)
        if (schema := object_mapping(source.get("input_schema"))) is not None
    ) + tuple(
        schema
        for schema in (object_mapping((object_mapping(output_format) or {}).get("schema")),)
        if schema is not None
    )
    within_limits: Final = _within_strict_request_limits(strict_schemas, len(candidates) + len(caller_strict_tools))
    forwarded: Final = candidates if within_limits else {}
    dropped: Final = sorted(requested.keys() - forwarded.keys())
    if dropped:
        litellm.verbose_logger.warning(
            "litellm sent the tools %s without `strict`, so the provider does not enforce their schemas, because %s.",
            dropped,
            "this model on this route is not declared to take strict tools. Set "
            "`supports_native_structured_output: true` in its model_info when the provider account accepts them"
            if not route_takes_strict
            else "the request holds more strict tools, optional parameters, or union parameters than Claude compiles"
            if not within_limits
            else "Claude cannot compile their schemas",
        )
    return [forwarded.get(str(fields.get("name")), tool) for fields, tool in zip(fields_by_tool, tools, strict=True)]


class AnthropicConfig(AnthropicModelInfo, BaseConfig):
    """
    Reference: https://docs.anthropic.com/claude/reference/messages_post

    to pass metadata to anthropic, it's {"user_id": "any-relevant-information"}
    """

    _workload_identity_eligible: ClassVar[bool] = True

    max_tokens: int | None = None
    stop_sequences: list | None = None
    temperature: int | None = None
    top_p: int | None = None
    top_k: int | None = None
    metadata: dict | None = None
    system: str | None = None

    def __init__(
        self,
        max_tokens: int | None = None,
        stop_sequences: Sequence[object] | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
        top_k: int | None = None,
        metadata: Mapping[str, object] | None = None,
        system: str | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @property
    def custom_llm_provider(self) -> str | None:
        return "anthropic"

    @property
    def _resolved_provider(self) -> str:
        return self.custom_llm_provider or "anthropic"

    def uses_native_structured_output(self, model: str) -> bool:
        return AnthropicConfig._supports_model_capability(
            model, "supports_native_structured_output", self._resolved_provider
        )

    def forwards_strict_tools(self, model: str) -> bool:
        return self._resolved_provider == "anthropic" and self.uses_native_structured_output(model)

    @classmethod
    def get_config(
        cls,
        *,
        model: str | None = None,
        configured_max_output_tokens: int | None = None,
        custom_llm_provider: str | None = None,
    ):
        config: Final = super().get_config()

        # anthropic requires a default value for max_tokens
        if config.get("max_tokens") is None:
            config["max_tokens"] = (
                configured_max_output_tokens
                if configured_max_output_tokens is not None
                else cls.get_max_tokens_for_model(model, custom_llm_provider)
            )

        return config

    @staticmethod
    def get_max_tokens_for_model(model: str | None = None, custom_llm_provider: str | None = None) -> int:
        """
        Get the max output tokens for a given model from its own cost-map row, then from its
        unversioned id's row (claude-sonnet-4-6@default reads claude-sonnet-4-6), else from the
        serving host's row (e.g. vertex_ai/claude-3-5-haiku@20241022).
        Falls back to DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS (configurable via env var) if no row exists.
        """
        if model is None:
            return DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS
        own_max_tokens: Final = _own_max_output_tokens(model)
        if own_max_tokens is not None:
            return own_max_tokens
        unversioned_model, version_separator, _ = model.partition("@")
        unversioned_max_tokens: Final = mapped_max_output_tokens(unversioned_model) if version_separator else None
        if unversioned_max_tokens is not None:
            return unversioned_max_tokens
        host_max_tokens: Final = (
            None if custom_llm_provider is None else mapped_max_output_tokens(f"{custom_llm_provider}/{model}")
        )
        return DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS if host_max_tokens is None else host_max_tokens

    @staticmethod
    def convert_tool_use_to_openai_format(
        anthropic_tool_content: dict[str, Any],
        index: int,
    ) -> ChatCompletionToolCallChunk:
        """
        Convert Anthropic tool_use format to OpenAI ChatCompletionToolCallChunk format.

        Args:
            anthropic_tool_content: Anthropic tool_use content block with format:
                {"type": "tool_use", "id": "...", "name": "...", "input": {...}}
            index: The index of this tool call

        Returns:
            ChatCompletionToolCallChunk in OpenAI format
        """
        tool_call: Final = openai_tool_call_chunk(
            tool_id=anthropic_tool_content["id"],
            name=anthropic_tool_content["name"],
            arguments=json.dumps(anthropic_tool_content["input"]),
            index=index,
            content_block=anthropic_tool_content,
        )
        # Include caller information if present (for programmatic tool calling)
        if "caller" in anthropic_tool_content:
            tool_call["caller"] = cast(dict[str, object], anthropic_tool_content["caller"])
        return tool_call

    @staticmethod
    def _supports_effort_level(model: str, level: str, custom_llm_provider: str) -> bool:
        """Check ``supports_{level}_reasoning_effort`` in the model map."""
        return AnthropicConfig._supports_model_capability(
            model, f"supports_{level}_reasoning_effort", custom_llm_provider
        )

    @staticmethod
    def _validate_effort_for_model(model: str, effort: str | None, custom_llm_provider: str) -> str | None:
        """Return ``None`` if ``effort`` is allowed on ``model``, else an error message."""
        if effort == "max" and not (
            AnthropicConfig._is_adaptive_thinking_model(model, custom_llm_provider)
            or AnthropicConfig._supports_effort_level(model, "max", custom_llm_provider)
        ):
            return f"effort='max' is not supported by this model. Got model: {model}"
        if effort == "xhigh" and not AnthropicConfig._supports_effort_level(model, "xhigh", custom_llm_provider):
            return f"effort='xhigh' is not supported by this model. Got model: {model}"
        return None

    @classmethod
    def validate_effort_for_model(
        cls,
        model: str,
        effort: str | None,
        custom_llm_provider: str,
    ) -> str | None:
        return cls._validate_effort_for_model(model, effort, custom_llm_provider)

    @staticmethod
    def _model_supports_effort_param(model: str, custom_llm_provider: str) -> bool:
        """Whether the model accepts ``output_config.effort`` at all.

        A model qualifies if its map entry advertises ``supports_output_config``
        or any ``supports_*_reasoning_effort`` flag. The two are independent
        signals: e.g. Claude Opus 4.5 supports ``output_config`` without
        advertising a non-default (max/xhigh) effort level.
        """
        if AnthropicConfig._supports_model_capability(model, "supports_output_config", custom_llm_provider):
            return True
        return any(
            AnthropicConfig._supports_effort_level(model, level, custom_llm_provider)
            for level in ("low", "minimal", "medium", "high", "xhigh", "max")
        )

    @classmethod
    def model_supports_effort_param(
        cls,
        model: str,
        custom_llm_provider: str,
    ) -> bool:
        return cls._model_supports_effort_param(model, custom_llm_provider)

    @staticmethod
    def _model_supports_speed_param(model: str, custom_llm_provider: str | None = None) -> bool:
        """Whether the model accepts Anthropic's ``speed`` parameter (fast mode).

        Fast mode is first-party Claude API-only (not Bedrock, Vertex, or Azure).
        Those providers strip their prefix before this shared transform runs, so a
        bare ``claude-opus-4-8`` would otherwise resolve to the direct-API entry;
        the routed provider is checked explicitly to keep them out, and each
        first-party host reads its own entry, since they offer fast mode on different models.
        """
        if custom_llm_provider is not None and custom_llm_provider not in FIRST_PARTY_ANTHROPIC_API_PROVIDERS:
            return False
        return (
            AnthropicModelInfo._get_exact_model_capability(
                AnthropicModelInfo._host_model_map_key(model, custom_llm_provider), "supports_speed"
            )
            is True
        )

    @staticmethod
    def _maybe_drop_speed_param(
        model: str,
        optional_params: dict[str, object],
        drop_params: bool,
        custom_llm_provider: str | None = None,
    ) -> None:
        if "speed" not in optional_params:
            return
        if AnthropicConfig._model_supports_speed_param(model, custom_llm_provider):
            return
        if not (litellm.drop_params or drop_params):
            speed_value: Final = optional_params.get("speed")
            raise litellm.utils.UnsupportedParamsError(
                message=f"{model} does not support speed={speed_value!r}. {DROP_UNSUPPORTED_PARAMS_HINT}",
                status_code=400,
            )
        litellm.verbose_logger.warning(
            DROP_UNSUPPORTED_SPEED_WARNING,
            model,
        )
        optional_params.pop("speed", None)

    @staticmethod
    def _map_service_tier(value: str, model: str, drop_params: bool) -> str | None:
        anthropic_tier: Final = OPENAI_TO_ANTHROPIC_SERVICE_TIER.get(value)
        if anthropic_tier is not None:
            return anthropic_tier
        if not (litellm.drop_params or drop_params):
            raise litellm.utils.UnsupportedParamsError(
                message=(
                    f"{model} does not support service_tier={value!r}. Anthropic accepts 'auto', "
                    f"'standard_only', or OpenAI's 'default' (sent as 'standard_only'). {DROP_UNSUPPORTED_PARAMS_HINT}"
                ),
                status_code=400,
            )
        litellm.verbose_logger.warning(DROP_UNSUPPORTED_SERVICE_TIER_WARNING, model)
        return None

    @classmethod
    def maybe_drop_speed_param(
        cls,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: mirrors override contract
        drop_params: bool,
        custom_llm_provider: str | None = None,
    ) -> None:
        return cls._maybe_drop_speed_param(model, optional_params, drop_params, custom_llm_provider)

    @staticmethod
    def provider_supports_service_tier(custom_llm_provider: str | None) -> bool:
        """Anthropic's ``service_tier`` is accepted by the direct API and the Foundry and Mantle gateways in
        front of it. Vertex rejects the field and Bedrock Invoke only takes its own tier names."""
        return custom_llm_provider is None or custom_llm_provider in MESSAGES_SERVICE_TIER_PROVIDERS

    @classmethod
    def maybe_drop_service_tier_param(
        cls,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: mirrors override contract
        custom_llm_provider: str | None = None,
    ) -> None:
        if "service_tier" not in optional_params or cls.provider_supports_service_tier(custom_llm_provider):
            return
        litellm.verbose_logger.warning(DROP_SERVICE_TIER_PROVIDER_WARNING, model, custom_llm_provider)
        optional_params.pop("service_tier", None)

    @staticmethod
    def _raise_invalid_reasoning_effort(model: str, value: object, llm_provider: str) -> NoReturn:
        """Raise a ``BadRequestError`` for an unrecognised ``reasoning_effort``.

        Args:
            model: The model id the request was routed to (surfaced in the error).
            value: The offending ``reasoning_effort`` value supplied by the caller.
            llm_provider: Provider tag for the raised exception (``"anthropic"``,
                ``"bedrock_converse"``, ``"databricks"``, ...).

        Raises:
            litellm.exceptions.BadRequestError: Always.
        """
        raise litellm.exceptions.BadRequestError(
            message=(
                f"Invalid reasoning_effort: {value!r}. "
                f"Must be one of: 'minimal', 'low', 'medium', "
                f"'high', 'xhigh', 'max', 'none'"
            ),
            model=model,
            llm_provider=llm_provider,
        )

    @classmethod
    def raise_invalid_reasoning_effort(
        cls,
        model: str,
        value: object,
        llm_provider: str,
    ) -> NoReturn:
        return cls._raise_invalid_reasoning_effort(model, value, llm_provider)

    def get_supported_openai_params(self, model: str):
        sampling_params: Final = ("temperature", "top_p") if self._supports_sampling_params(model) else ("temperature",)
        params: Final = [
            "stream",
            "stop",
            *sampling_params,
            "max_tokens",
            "max_completion_tokens",
            "tools",
            "tool_choice",
            "extra_headers",
            "parallel_tool_calls",
            "response_format",
            "user",
            "web_search_options",
            "speed",
            "context_management",
            "cache_control",
        ]

        if (
            "claude-3-7-sonnet" in model
            or AnthropicConfig._is_adaptive_thinking_model(model, self._resolved_provider)
            or supports_reasoning(
                model=model,
                custom_llm_provider=self.custom_llm_provider,
            )
        ):
            params.append("thinking")
            params.append("reasoning_effort")

        if self._resolved_provider in SERVICE_TIER_PROVIDERS:
            params.append("service_tier")

        return params

    @staticmethod
    def filter_anthropic_output_schema(schema: Mapping[str, object]) -> Mapping[str, object]:
        """
        Filter out unsupported fields from JSON schema for Anthropic's output_format API.

        Anthropic's output_format doesn't support certain JSON schema properties.
        These are constraints that cannot be enforced by the constrained-decoding
        grammar Anthropic compiles the schema into, so the API rejects them with a
        400 ``invalid_request_error`` (e.g. "output_format.schema: For 'array' type,
        property 'uniqueItems' is not supported"):
        - maxItems/minItems above 1/uniqueItems/contains/minContains/maxContains/prefixItems: array constraints
        - minimum/maximum/exclusiveMinimum/exclusiveMaximum/multipleOf: numeric constraints
        - minLength/maxLength: string constraints
        - minProperties/maxProperties/patternProperties/propertyNames: object constraints
        - dependentRequired/dependentSchemas/unevaluatedProperties: object constraints
        - if/then/else/not: conditional and negation keywords

        ``oneOf`` is also rejected ("Schema type 'oneOf' is not supported") and is
        rewritten to ``anyOf``, matching the Anthropic SDK. Unknown keywords are
        ignored by the API, so anything not listed here passes through untouched.

        This mirrors the transformation done by the Anthropic Python SDK.
        See: https://platform.claude.com/docs/en/build-with-claude/structured-outputs#how-sdk-transformation-works

        The SDK approach:
        1. Remove unsupported constraints from schema
        2. Add constraint info to description (e.g., "Must be at least 100")
        3. Validate responses against original schema
        Args:
            schema: The JSON schema dictionary to filter

        Returns:
            A new dictionary with unsupported fields removed and descriptions updated

        Related issues:
        - https://github.com/BerriAI/litellm/issues/19444
        """
        if not isinstance(schema, dict):
            return schema

        constraint_labels: Final = {
            "minItems": "minimum number of items: {}",
            "maxItems": "maximum number of items: {}",
            "uniqueItems": "all array items must be unique",
            "contains": "array must contain an item matching: {}",
            "minContains": "minimum number of matching items: {}",
            "maxContains": "maximum number of matching items: {}",
            "prefixItems": "leading items must match, in order: {}",
            "minimum": "minimum value: {}",
            "maximum": "maximum value: {}",
            "exclusiveMinimum": "exclusive minimum value: {}",
            "exclusiveMaximum": "exclusive maximum value: {}",
            "multipleOf": "must be a multiple of {}",
            "minLength": "minimum length: {}",
            "maxLength": "maximum length: {}",
            "minProperties": "minimum number of properties: {}",
            "maxProperties": "maximum number of properties: {}",
            "patternProperties": "properties whose names match each pattern must satisfy: {}",
            "propertyNames": "property names must satisfy: {}",
            "dependentRequired": "dependent required properties: {}",
            "dependentSchemas": "dependent schemas: {}",
            "unevaluatedProperties": "unevaluated properties must satisfy: {}",
            "if": "conditional (if): {}",
            "then": "conditional (then): {}",
            "else": "conditional (else): {}",
            "not": "must not match: {}",
        }
        schema_fields: Final[Mapping[str, object]] = MappingProxyType(schema)
        min_items: Final = schema.get("minItems")
        enforced_min_items: Final = (
            isinstance(min_items, int) and not isinstance(min_items, bool) and min_items in (0, 1)
        )
        unsupported_fields: Final = set(constraint_labels) - ({"minItems"} if enforced_min_items else set())

        # Build description additions from removed constraints. Iterating
        # constraint_labels (not the set) keeps the note order deterministic across
        # processes, so identical requests serialize identically regardless of
        # PYTHONHASHSEED and stay cache-friendly.
        constraint_descriptions: Final[list[str]] = []
        for field, label in constraint_labels.items():
            if field not in schema or field not in unsupported_fields:
                continue
            value = schema_fields[field]
            # A falsy boolean constraint (e.g. ``uniqueItems: false``) imposes no
            # real requirement, so don't add a misleading advisory note for it.
            if isinstance(value, bool) and not value:
                continue
            # Sub-schema constraints (e.g. ``contains``) are serialized as JSON so
            # the advisory note preserves what the constraint actually required,
            # instead of just noting that it existed.
            note_value = json.dumps(value) if isinstance(value, (dict, list)) else value
            constraint_descriptions.append(label.format(note_value))

        result: Final[dict[str, object]] = {}

        # Update description with removed constraint info
        if constraint_descriptions:
            constraint_note: Final = "Note: " + ", ".join(constraint_descriptions) + "."
            result["description"] = _described_with_note(schema.get("description"), constraint_note)

        drops_conflicting_type: Final = _enum_conflicts_with_declared_type(schema)

        for key, value in schema_fields.items():
            if key in unsupported_fields:
                continue
            if key == "type" and drops_conflicting_type:
                continue
            if key == "description" and "description" in result:
                # Already handled above
                continue

            branches = as_object_list(value)
            if key in ("properties", "$defs", "definitions"):
                result[key] = _filtered_output_subschemas(value)
            elif key == "items":
                result[key] = _filtered_output_subschema(value)
            elif key == "anyOf" and branches is not None:
                result["anyOf"] = _extended_any_of(result, branches)
            elif key == "allOf" and branches is not None:
                result[key] = _filtered_output_branches(branches)
            elif key == "$ref" and isinstance(value, str):
                result[key] = schema_fragment_ref(value)
            elif key == "oneOf" and branches is not None:
                # Anthropic rejects oneOf ("Schema type 'oneOf' is not supported");
                # the Anthropic SDK rewrites it to anyOf, so do the same.
                result["anyOf"] = _extended_any_of(result, branches)
            else:
                result[key] = value

        # Anthropic requires additionalProperties=false for object schemas
        # See: https://docs.anthropic.com/en/docs/build-with-claude/structured-outputs
        if is_object_schema(result):
            result["additionalProperties"] = False

        return result

    def get_json_schema_from_pydantic_object(self, response_format: type[BaseModel] | dict | None) -> dict | None:
        return type_to_response_format_param(
            response_format, ref_template="/$defs/{model}"
        )  # Relevant issue: https://github.com/BerriAI/litellm/issues/7755

    def get_cache_control_headers(self) -> dict[str, str]:
        # Anthropic no longer requires the prompt-caching beta header
        # Prompt caching now works automatically when cache_control is used in messages
        # Reference: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
        return {
            "anthropic-version": "2023-06-01",
        }

    def _map_tool_choice(
        self,
        tool_choice: str | None,
        parallel_tool_use: bool | None,
    ) -> AnthropicMessagesToolChoice | None:
        _tool_choice: AnthropicMessagesToolChoice | None = None
        if tool_choice == "auto":
            _tool_choice = AnthropicMessagesToolChoice(
                type="auto",
            )
        elif tool_choice == "required":
            _tool_choice = AnthropicMessagesToolChoice(type="any")
        elif tool_choice == "none":
            _tool_choice = AnthropicMessagesToolChoice(type="none")
        elif isinstance(tool_choice, dict):
            if "type" in tool_choice and "function" not in tool_choice:
                tool_type: Final = tool_choice.get("type")
                if tool_type == "auto":
                    _tool_choice = AnthropicMessagesToolChoice(type="auto")
                elif tool_type == "required" or tool_type == "any":
                    _tool_choice = AnthropicMessagesToolChoice(type="any")
                elif tool_type == "none":
                    _tool_choice = AnthropicMessagesToolChoice(type="none")
            else:
                _tool_name: Final = tool_choice.get("function", {}).get("name")
                if _tool_name is not None:
                    _tool_choice = AnthropicMessagesToolChoice(type="tool")
                    _tool_choice["name"] = _tool_name

        if parallel_tool_use is not None:
            # Anthropic uses 'disable_parallel_tool_use' flag to determine if parallel tool use is allowed
            # this is the inverse of the openai flag.
            if tool_choice == "none":
                pass
            elif _tool_choice is not None:
                _tool_choice["disable_parallel_tool_use"] = not parallel_tool_use
            else:  # use anthropic defaults and make sure to send the disable_parallel_tool_use flag
                _tool_choice = AnthropicMessagesToolChoice(
                    type="auto",
                    disable_parallel_tool_use=not parallel_tool_use,
                )
        return _tool_choice

    def _map_tool_helper(
        self,
        tool: ChatCompletionToolParam,
    ) -> tuple[AllAnthropicToolsValues | None, AnthropicMcpServerTool | None]:
        returned_tool: AllAnthropicToolsValues | None = None
        mcp_server: AnthropicMcpServerTool | None = None

        if tool["type"] == "function" or tool["type"] == "custom":
            _input_schema: Final = tool["function"].get(
                "parameters",
                {
                    "type": "object",
                    "properties": {},
                },
            )

            input_anthropic_schema: Final = sanitize_input_schema_for_anthropic(_input_schema)

            _eager_input_streaming: Final = eager_input_streaming_flag(tool)
            _tool: Final = (
                AnthropicMessagesTool(
                    name=tool["function"]["name"],
                    input_schema=input_anthropic_schema,
                    type="custom",
                )
                if _eager_input_streaming is None
                else AnthropicMessagesTool(
                    name=tool["function"]["name"],
                    input_schema=input_anthropic_schema,
                    type="custom",
                    eager_input_streaming=_eager_input_streaming,
                )
            )

            _description: Final = tool["function"].get("description")
            if _description is not None:
                _tool["description"] = _description

            returned_tool = _tool

        elif tool["type"].startswith("computer_"):
            ## check if all required 'display_' params are given
            if "parameters" not in tool["function"]:
                raise AnthropicError(status_code=400, message="Missing required parameter: parameters")

            _display_width_px: Final[int | None] = tool["function"]["parameters"].get("display_width_px")
            _display_height_px: Final[int | None] = tool["function"]["parameters"].get("display_height_px")
            if _display_width_px is None or _display_height_px is None:
                raise AnthropicError(
                    status_code=400, message="Missing required parameter: display_width_px or display_height_px"
                )

            _computer_tool: Final = AnthropicComputerTool(
                type=tool["type"],
                name=tool["function"].get("name", "computer"),
                display_width_px=_display_width_px,
                display_height_px=_display_height_px,
            )

            _display_number: Final = tool["function"]["parameters"].get("display_number")
            if _display_number is not None:
                _computer_tool["display_number"] = _display_number

            returned_tool = _computer_tool
        elif any(tool["type"].startswith(t) for t in ANTHROPIC_HOSTED_TOOLS):
            function_name_obj: Final = tool.get("name", tool.get("function", {}).get("name"))
            if function_name_obj is None or not isinstance(function_name_obj, str):
                raise AnthropicError(status_code=400, message="Missing required parameter: name")
            function_name: Final = function_name_obj

            additional_tool_params: Final = {}
            for k, v in tool.items():
                if k != "type" and k != "name":
                    additional_tool_params[k] = v

            returned_tool = AnthropicHostedTools(
                type=tool["type"],
                name=function_name,
                **additional_tool_params,
            )
        elif tool["type"] == "url":  # mcp server tool
            mcp_server = AnthropicMcpServerTool(**tool)
        elif tool["type"] == "mcp":
            mcp_server = self._map_openai_mcp_server_tool(cast(OpenAIMcpServerTool, tool))
        elif tool["type"] == "tool_search_tool_regex_20251119":
            # Tool search tool using regex
            from litellm.types.llms.anthropic import AnthropicToolSearchToolRegex

            tool_name_obj = tool.get("name", "tool_search_tool_regex")
            if not isinstance(tool_name_obj, str):
                raise litellm.utils.UnsupportedParamsError(
                    message="Tool search tool must have a valid name", status_code=400
                )
            tool_name = tool_name_obj
            returned_tool = AnthropicToolSearchToolRegex(
                type="tool_search_tool_regex_20251119",
                name=tool_name,
            )
        elif tool["type"] == "tool_search_tool_bm25_20251119":
            # Tool search tool using BM25
            from litellm.types.llms.anthropic import AnthropicToolSearchToolBM25

            tool_name_obj = tool.get("name", "tool_search_tool_bm25")
            if not isinstance(tool_name_obj, str):
                raise litellm.utils.UnsupportedParamsError(
                    message="Tool search tool must have a valid name", status_code=400
                )
            tool_name = tool_name_obj
            returned_tool = AnthropicToolSearchToolBM25(
                type="tool_search_tool_bm25_20251119",
                name=tool_name,
            )
        elif tool["type"] == ANTHROPIC_ADVISOR_TOOL_TYPE:
            from litellm.types.llms.anthropic import AnthropicAdvisorTool

            _tool_dict: Final = cast(dict, tool)
            advisor_model: Final = _tool_dict.get("model")
            if not isinstance(advisor_model, str):
                raise litellm.utils.UnsupportedParamsError(
                    message="Advisor tool must have a valid model", status_code=400
                )
            _advisor_tool: Final = AnthropicAdvisorTool(
                type=ANTHROPIC_ADVISOR_TOOL_TYPE,
                name="advisor",
                model=advisor_model,
            )
            if _tool_dict.get("max_uses") is not None:
                _advisor_tool["max_uses"] = _tool_dict["max_uses"]
            if _tool_dict.get("caching") is not None:
                _advisor_tool["caching"] = _tool_dict["caching"]
            returned_tool = _advisor_tool
        if returned_tool is None and mcp_server is None:
            raise litellm.utils.UnsupportedParamsError(
                message=f"LiteLLM does not map the `{tool['type']}` tool type to a Claude tool.", status_code=400
            )

        ## check if cache_control is set in the tool
        _cache_control: Final = tool.get("cache_control", None)
        _cache_control_function: Final = tool.get("function", {}).get("cache_control", None)
        if returned_tool is not None:
            # Only set cache_control on tools that support it (not tool search tools)
            tool_type = returned_tool.get("type", "")
            if tool_type not in (
                "tool_search_tool_regex_20251119",
                "tool_search_tool_bm25_20251119",
            ):
                if _cache_control is not None:
                    returned_tool["cache_control"] = _cache_control
                elif _cache_control_function is not None and isinstance(_cache_control_function, dict):
                    returned_tool["cache_control"] = ChatCompletionCachedContent(**_cache_control_function)

        ## check if defer_loading is set in the tool
        _defer_loading: Final = tool.get("defer_loading", None)
        _defer_loading_function: Final = tool.get("function", {}).get("defer_loading", None)
        if returned_tool is not None:
            # Only set defer_loading on tools that support it (not tool search tools or computer tools)
            tool_type = returned_tool.get("type", "")
            if tool_type not in (
                "tool_search_tool_regex_20251119",
                "tool_search_tool_bm25_20251119",
                "computer_20241022",
                "computer_20250124",
            ):
                if _defer_loading is not None:
                    returned_tool["defer_loading"] = _validated_defer_loading(_defer_loading)
                elif _defer_loading_function is not None:
                    if not isinstance(_defer_loading_function, bool):
                        raise litellm.utils.UnsupportedParamsError(
                            message="defer_loading must be a boolean", status_code=400
                        )
                    returned_tool["defer_loading"] = _defer_loading_function

        ## check if allowed_callers is set in the tool
        _allowed_callers: Final = tool.get("allowed_callers", None)
        _allowed_callers_function: Final = tool.get("function", {}).get("allowed_callers", None)
        if returned_tool is not None:
            # Only set allowed_callers on tools that support it (not tool search tools or computer tools)
            tool_type = returned_tool.get("type", "")
            if tool_type not in (
                "tool_search_tool_regex_20251119",
                "tool_search_tool_bm25_20251119",
                "computer_20241022",
                "computer_20250124",
            ):
                if _allowed_callers is not None:
                    if not isinstance(_allowed_callers, list) or not all(
                        isinstance(item, str) for item in _allowed_callers
                    ):
                        raise litellm.utils.UnsupportedParamsError(
                            message="allowed_callers must be a list of strings", status_code=400
                        )
                    returned_tool["allowed_callers"] = _allowed_callers
                elif _allowed_callers_function is not None:
                    if not isinstance(_allowed_callers_function, list) or not all(
                        isinstance(item, str) for item in _allowed_callers_function
                    ):
                        raise litellm.utils.UnsupportedParamsError(
                            message="allowed_callers must be a list of strings", status_code=400
                        )
                    returned_tool["allowed_callers"] = _allowed_callers_function

        ## check if input_examples is set in the tool
        _input_examples: Final = tool.get("input_examples", None)
        _input_examples_function: Final = tool.get("function", {}).get("input_examples", None)
        if returned_tool is not None:
            # Only set input_examples on user-defined tools (type "custom" or no type)
            tool_type = returned_tool.get("type", "")
            if tool_type == "custom" or (tool_type == "" and "name" in returned_tool):
                if _input_examples is not None and isinstance(_input_examples, list):
                    returned_tool["input_examples"] = _input_examples
                elif _input_examples_function is not None and isinstance(_input_examples_function, list):
                    returned_tool["input_examples"] = _input_examples_function

        return returned_tool, mcp_server

    def map_tool_helper(
        self,
        tool: ChatCompletionToolParam,
    ) -> tuple[AllAnthropicToolsValues | None, AnthropicMcpServerTool | None]:
        return self._map_tool_helper(tool)

    def _map_openai_mcp_server_tool(self, tool: OpenAIMcpServerTool) -> AnthropicMcpServerTool:
        from litellm.types.llms.anthropic import AnthropicMcpServerToolConfiguration

        allowed_tools: Final = tool.get("allowed_tools", None)
        tool_configuration: AnthropicMcpServerToolConfiguration | None = None
        if allowed_tools is not None:
            tool_configuration = AnthropicMcpServerToolConfiguration(
                allowed_tools=tool.get("allowed_tools", None),
            )

        headers: Final = tool.get("headers", {})
        authorization_token: str | None = None
        if headers is not None:
            bearer_token: Final = headers.get("Authorization", None)
            if bearer_token is not None:
                authorization_token = bearer_token.replace("Bearer ", "")

        initial_tool: Final = AnthropicMcpServerTool(
            type="url",
            url=tool["server_url"],
            name=tool["server_label"],
        )

        if tool_configuration is not None:
            initial_tool["tool_configuration"] = tool_configuration
        if authorization_token is not None:
            initial_tool["authorization_token"] = authorization_token
        return initial_tool

    def _tools_with_openai_tool_search_mapped(
        self, tools: Sequence[object], model: str, drop_params: bool
    ) -> Sequence[object]:
        from litellm.responses.litellm_completion_transformation.tool_search import (
            anthropic_tool_search_chat_tool,
            runs_tool_search_on_the_server,
        )

        first_search_tool_index: Final = next(
            (index for index, tool in enumerate(tools) if _is_openai_tool_search_tool(tool)), None
        )
        if first_search_tool_index is None:
            return tools
        if any(_is_anthropic_tool_search_tool(tool) for tool in tools):
            return [tool for tool in tools if not _is_openai_tool_search_tool(tool)]
        model_runs_tool_search: Final = litellm.supports_tool_search(model, self._resolved_provider)
        search_runs_on_the_server: Final = all(
            runs_tool_search_on_the_server(tool) for tool in tools if _is_openai_tool_search_tool(tool)
        )
        if not (model_runs_tool_search and search_runs_on_the_server):
            return tools_without_unsupported_tool_search(
                tools=tools,
                model=model,
                route=self._resolved_provider,
                drop_params=drop_params,
                remedy="" if model_runs_tool_search else TOOL_SEARCH_MODEL_INFO_REMEDY,
            )
        return [
            *tools[:first_search_tool_index],
            anthropic_tool_search_chat_tool(),
            *(tool for tool in tools[first_search_tool_index + 1 :] if not _is_openai_tool_search_tool(tool)),
        ]

    def runs_hosted_mcp(self) -> bool:
        return ANTHROPIC_BETA_HEADER_VALUES.MCP_CLIENT_2025_04_04.value not in get_unsupported_headers(
            self._resolved_provider
        )

    def sends_mcp_toolsets(self) -> bool:
        return self.runs_hosted_mcp()

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "runs" if self.runs_hosted_mcp() else "drops"

    def _tools_param_with_openai_tool_search_mapped(
        self, non_default_params: Mapping[str, object], model: str, drop_params: bool
    ) -> Mapping[str, object]:
        tools: Final = non_default_params.get("tools")
        if not isinstance(tools, list):
            return {}
        return {
            "tools": list(
                self._tools_with_openai_tool_search_mapped(
                    tools=_TOOLS_ADAPTER.validate_python(tools), model=model, drop_params=drop_params
                )
            )
        }

    def _map_tools(
        self,
        tools: list,
    ) -> tuple[list[AllAnthropicToolsValues], list[AnthropicMcpServerTool]]:
        anthropic_tools: Final[list[AllAnthropicToolsValues]] = []
        mcp_servers: Final[list[AnthropicMcpServerTool]] = []
        for tool in tools:
            if tool.get("type") == "namespace":
                # Namespace is a grouping container (e.g. codex's multi_agent_v1).
                # Extract its nested tools and map them individually.
                for nested in tool.get("tools") or []:
                    if "input_schema" in nested or _reaches_anthropic_as_sent(nested):
                        # Already in Anthropic format.
                        anthropic_tools.append(nested)
                    elif "function" not in nested and "name" in nested:
                        # Flat format: {type, name, description, parameters, ...}.
                        # Normalize to OpenAI-wrapped format before mapping.
                        wrapped = cast(
                            ChatCompletionToolParam,
                            {
                                "type": nested.get("type", "function"),
                                "function": {k: v for k, v in nested.items() if k != "type"},
                            },
                        )
                        nested_tool, nested_mcp = self._map_tool_helper(wrapped)
                        if nested_tool is not None:
                            anthropic_tools.append(nested_tool)
                        if nested_mcp is not None:
                            mcp_servers.append(nested_mcp)
                    elif "function" in nested:
                        nested_tool, nested_mcp = self._map_tool_helper(cast(ChatCompletionToolParam, nested))
                        if nested_tool is not None:
                            anthropic_tools.append(nested_tool)
                        if nested_mcp is not None:
                            mcp_servers.append(nested_mcp)
            elif "input_schema" in tool or _reaches_anthropic_as_sent(tool):
                anthropic_tools.append(tool)
            else:  # assume openai tool call
                new_tool, mcp_server_tool = self._map_tool_helper(tool)

                if new_tool is not None:
                    anthropic_tools.append(new_tool)
                if mcp_server_tool is not None:
                    mcp_servers.append(mcp_server_tool)
        return anthropic_tools, mcp_servers

    def map_tools(
        self,
        tools: list[  # mutable-ok: mirrors override contract
            ChatCompletionToolParam | AllAnthropicToolsValues | dict[str, object]
        ],
    ) -> tuple[list[AllAnthropicToolsValues], list[AnthropicMcpServerTool]]:  # mutable-ok: mirrors override contract
        return self._map_tools(tools)

    @staticmethod
    def _rewrite_tool_names_in_messages(
        messages: list[AllMessageValues],
        name_forward_map: dict[str, str],
    ) -> list[AllMessageValues]:
        """Return a copy of `messages` with tool_call/function_call names, and
        the tools a replayed tool search found, rewritten using the per-request
        forward map.

        Only mutates messages whose tool_call/function_call name is *in* the
        forward map. Names absent from the map (already valid, no collision)
        round-trip untouched. We only deep-copy the entries we actually
        change to keep this O(turns-with-rewritten-tools), not O(history).
        """
        if not name_forward_map:
            return messages
        new_messages: Final[list[AllMessageValues]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                new_messages.append(msg)
                continue
            tool_calls = msg.get("tool_calls")
            function_call = msg.get("function_call")
            renamed_provider_fields = _provider_fields_with_tool_names(msg, name_forward_map)
            if not tool_calls and not function_call and renamed_provider_fields is None:
                new_messages.append(msg)
                continue
            new_msg = dict(msg)
            if isinstance(tool_calls, list):
                new_calls = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        new_calls.append(tc)
                        continue
                    fn = tc.get("function")
                    fn_name = fn.get("name") if isinstance(fn, dict) else None
                    if isinstance(fn, dict) and isinstance(fn_name, str) and fn_name in name_forward_map:
                        new_fn = dict(fn)
                        new_fn["name"] = name_forward_map[fn_name]
                        new_tc = dict(tc)
                        new_tc["function"] = new_fn
                        new_calls.append(new_tc)
                    else:
                        new_calls.append(tc)
                new_msg["tool_calls"] = new_calls
            fc_name = function_call.get("name") if isinstance(function_call, dict) else None
            if isinstance(function_call, dict) and isinstance(fc_name, str) and fc_name in name_forward_map:
                new_fc = dict(function_call)
                new_fc["name"] = name_forward_map[fc_name]
                new_msg["function_call"] = new_fc
            if renamed_provider_fields is not None:
                new_msg["provider_specific_fields"] = renamed_provider_fields
            new_messages.append(cast(AllMessageValues, new_msg))
        return new_messages

    @staticmethod
    def _build_request_tool_name_maps(
        tools: Sequence[object] | None,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Build the (forward, reverse) tool-name maps for an OpenAI tools list.

        Operates on **OpenAI-format** tool dicts (pre-``_map_tools``). The
        production sanitization path uses ``_sanitize_tool_names_in_request``
        instead, which operates on **Anthropic-format** tools (post-
        ``_map_tools``, where ``type == "custom"``). This helper exists for
        callers that need to compute the maps from the raw OpenAI shape --
        e.g. test setup or future pre-mapping consumers.

        See build_anthropic_tool_name_maps for the collision rules. Pulls
        the original name out of either ``{"function": {"name": ...}}``
        (legacy OpenAI shape) or ``{"name": ...}`` (rare top-level shape).
        """
        original_names: Final[list[str]] = []
        for raw_tool in tools or []:
            tool = _as_json_object(raw_tool)
            if tool is None:
                continue
            function = _as_json_object(tool.get("function"))
            original = function.get("name") if function is not None else None
            if original is None:
                original = tool.get("name")
            if isinstance(original, str) and original:
                original_names.append(original)
        return build_anthropic_tool_name_maps(original_names)

    @staticmethod
    def _sanitize_tool_names_in_request(
        optional_params: dict[str, object],
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Sanitize ``optional_params['tools']`` and ``optional_params['tool_choice']``
        in place so every name matches Anthropic's ``^[a-zA-Z0-9_-]{1,128}$``.

        Returns ``(forward, reverse)`` for use by message-history rewriting
        and response translation. ``forward[original] = sanitized`` is only
        populated for names that were actually rewritten -- i.e. either
        contained an invalid character or collided with another tool's
        sanitized form. Names already valid AND unique pass through and are
        absent from both maps.

        Only ``type == "custom"`` tools (the OpenAI function-tool shape) are
        considered. Hosted tools (``web_search``, ``bash``, ``code_execution``,
        ``computer_*``, ``mcp``, ...) own reserved names defined by Anthropic
        and must not be touched.
        """
        tools: Final = optional_params.get("tools")
        if not isinstance(tools, list) or not tools:
            return {}, {}

        # 1. Collect originals from the Anthropic-shaped custom-tool entries.
        #    Order matters: the first occurrence wins the canonical slot;
        #    later collisions get numeric suffixes (see
        #    ``build_anthropic_tool_name_maps``).
        original_names: Final[list[str]] = []
        for t in tools:
            if not isinstance(t, dict):
                continue
            if t.get("type") != "custom":
                continue
            name = t.get("name")
            if isinstance(name, str) and name:
                original_names.append(name)

        if not original_names:
            return {}, {}

        forward, reverse = build_anthropic_tool_name_maps(original_names)
        if not forward:
            # Every name was already valid -- nothing to do.
            return forward, reverse

        # 2. Apply forward map. Build a new list with copy-on-change entries
        #    so a caller reusing the same tool list/dicts across requests
        #    doesn't see its inputs permanently rewritten (which would also
        #    drop the original key from `forward` on the next request).
        new_tools: Final[list[object]] = []
        for t in tools:
            if (
                isinstance(t, dict)
                and t.get("type") == "custom"
                and isinstance(t.get("name"), str)
                and t["name"] in forward
            ):
                new_tools.append({**t, "name": forward[t["name"]]})
            else:
                new_tools.append(t)
        optional_params["tools"] = new_tools

        # 3. Same for ``tool_choice`` when it targets a named tool. Copy
        #    rather than mutate for the same reason as above.
        tool_choice: Final = optional_params.get("tool_choice")
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "tool":
            tc_name: Final = tool_choice.get("name")
            if isinstance(tc_name, str) and tc_name in forward:
                optional_params["tool_choice"] = {
                    **tool_choice,
                    "name": forward[tc_name],
                }

        return forward, reverse

    def _detect_tool_search_tools(self, tools: Sequence[Mapping[str, object]] | None) -> bool:
        """Check if tool search tools are present in the tools list."""
        if not tools:
            return False

        for tool in tools:
            tool_type = tool.get("type", "")
            if tool_type in [
                "tool_search_tool_regex_20251119",
                "tool_search_tool_bm25_20251119",
            ]:
                return True
        return False

    def _separate_deferred_tools(
        self, tools: Sequence[Mapping[str, object]]
    ) -> tuple[list[Mapping[str, object]], list[Mapping[str, object]]]:
        """
        Separate tools into deferred and non-deferred lists.

        Returns:
            Tuple of (non_deferred_tools, deferred_tools)
        """
        non_deferred: Final[list[Mapping[str, object]]] = []
        deferred: Final[list[Mapping[str, object]]] = []

        for tool in tools:
            if tool.get("defer_loading", False):
                deferred.append(tool)
            else:
                non_deferred.append(tool)

        return non_deferred, deferred

    def _map_stop_sequences(self, stop: str | list[str] | None) -> list[str] | None:
        new_stop: list[str] | None = None
        if isinstance(stop, str):
            if (
                stop.isspace() and litellm.drop_params is True
            ):  # anthropic doesn't allow whitespace characters as stop-sequences
                return new_stop
            new_stop = [stop]
        elif isinstance(stop, list):
            new_v: Final = []
            for v in stop:
                if (
                    v.isspace() and litellm.drop_params is True
                ):  # anthropic doesn't allow whitespace characters as stop-sequences
                    continue
                new_v.append(v)
            if len(new_v) > 0:
                new_stop = new_v
        return new_stop

    def map_stop_sequences(
        self,
        stop: str | list[str] | None,  # mutable-ok: mirrors override contract
    ) -> list[str] | None:  # mutable-ok: mirrors override contract
        return self._map_stop_sequences(stop)

    @staticmethod
    def _map_reasoning_effort(
        reasoning_effort: REASONING_EFFORT | str | None,
        model: str,
        custom_llm_provider: str,
        llm_provider: str = "anthropic",
        drop_params: bool = False,
    ) -> AnthropicThinkingParam | None:
        """Capability probes read the cost map under ``custom_llm_provider``; ``llm_provider`` only tags raised exceptions."""
        if reasoning_effort is None:
            return None
        if reasoning_effort == "none":
            if AnthropicModelInfo._is_always_on_thinking_model(model, custom_llm_provider):
                return AnthropicModelInfo.always_on_thinking_off_param(
                    model, custom_llm_provider, "reasoning_effort=none", drop_params, llm_provider
                )
            if AnthropicModelInfo.thinks_by_default(model, custom_llm_provider):
                return AnthropicThinkingParam(type="disabled")
            return None
        if AnthropicConfig._is_adaptive_thinking_model(model, custom_llm_provider):
            # without display, Anthropic defaults adaptive thinking to
            # display="omitted" and returns a blank thinking block
            return AnthropicThinkingParam(
                type="adaptive",
                display="summarized",
            )
        elif reasoning_effort == "low":
            return AnthropicThinkingParam(
                type="enabled",
                budget_tokens=DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
            )
        elif reasoning_effort == "medium":
            return AnthropicThinkingParam(
                type="enabled",
                budget_tokens=DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
            )
        elif reasoning_effort == "high":
            return AnthropicThinkingParam(
                type="enabled",
                budget_tokens=DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
            )
        elif reasoning_effort == "xhigh":
            return AnthropicThinkingParam(
                type="enabled",
                budget_tokens=DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
            )
        elif reasoning_effort == "max":
            return AnthropicThinkingParam(
                type="enabled",
                budget_tokens=DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
            )
        elif reasoning_effort == "minimal":
            return AnthropicThinkingParam(
                type="enabled",
                budget_tokens=max(
                    DEFAULT_REASONING_EFFORT_MINIMAL_THINKING_BUDGET,
                    ANTHROPIC_MIN_THINKING_BUDGET_TOKENS,
                ),
            )
        else:
            raise litellm.exceptions.BadRequestError(
                message=(
                    f"Unmapped reasoning effort: {reasoning_effort!r}. "
                    f"Must be one of: 'minimal', 'low', 'medium', 'high', "
                    f"'xhigh', 'max', 'none'."
                ),
                model=model,
                llm_provider=llm_provider,
            )

    @classmethod
    def map_reasoning_effort(
        cls,
        reasoning_effort: REASONING_EFFORT | str | None,
        model: str,
        custom_llm_provider: str,
        llm_provider: str = "anthropic",
        drop_params: bool = False,
    ) -> AnthropicThinkingParam | None:
        return cls._map_reasoning_effort(reasoning_effort, model, custom_llm_provider, llm_provider, drop_params)

    @staticmethod
    def cap_thinking_budget_to_max_tokens(
        thinking: AnthropicThinkingParam, max_tokens: int | None
    ) -> AnthropicThinkingParam | None:
        """Cap a legacy ``thinking.budget_tokens`` below ``max_tokens`` (Anthropic
        requires ``max_tokens > budget_tokens``). Returns the (possibly capped)
        thinking dict, or ``None`` when ``max_tokens`` is too small to fit even the
        minimum thinking budget and thinking should be dropped."""
        budget: Final = thinking.get("budget_tokens")
        if max_tokens is None or not isinstance(budget, int):
            return thinking
        if max_tokens <= ANTHROPIC_MIN_THINKING_BUDGET_TOKENS:
            return None
        if budget < max_tokens:
            return thinking
        return AnthropicThinkingParam(type=thinking.get("type", "enabled"), budget_tokens=max_tokens - 1)

    def _extract_json_schema_from_response_format(self, value: dict | None) -> dict[str, object] | None:
        if value is None:
            return None
        json_schema: dict | None = None
        if "response_schema" in value:
            json_schema = value["response_schema"]
        elif "json_schema" in value:
            json_schema = value["json_schema"]["schema"]

        return json_schema

    @staticmethod
    def native_output_schema(json_schema: Mapping[str, object]) -> Mapping[str, object] | None:
        if (
            schema_has_unresolvable_ref(json_schema)
            or schema_has_open_object(json_schema)
            or schema_has_lookaround_pattern(json_schema)
            or not schema_string_formats(json_schema) <= _NATIVE_OUTPUT_STRING_FORMATS
            or schema_union_property_count(json_schema) > NATIVE_OUTPUT_MAX_UNION_PARAMETERS
            or schema_optional_property_count(json_schema) > NATIVE_OUTPUT_MAX_OPTIONAL_PARAMETERS
            or schema_grammar_branch_count(json_schema) > NATIVE_OUTPUT_MAX_GRAMMAR_BRANCHES
        ):
            return None
        return AnthropicConfig.filter_anthropic_output_schema(dict(json_schema))

    def uses_native_structured_output_for_schema(
        self,
        model: str,
        json_schema: Mapping[str, object] | None,
        request_params: Mapping[str, object],
    ) -> bool:
        open_object_takes_json_tool: Final = (
            json_schema is not None
            and schema_has_open_object(json_schema)
            and not self.is_thinking_requested(request_params)
            and not self.is_thinking_enabled(dict(request_params))
            and not request_params.get("tools")
            and not AnthropicModelInfo.forced_tool_use_unsupported(model)
        )
        return self.uses_native_structured_output(model) and not open_object_takes_json_tool

    def native_output_format_schema(self, json_schema: Mapping[str, object]) -> Mapping[str, object] | None:
        return self.filter_anthropic_output_schema(dict(defs_unpacked(json_schema)))

    def map_response_format_to_anthropic_output_format(self, value: dict | None) -> AnthropicOutputSchema | None:
        json_schema: Final = self._extract_json_schema_from_response_format(value)
        if json_schema is None:
            return None
        native_schema: Final = self.native_output_format_schema(json_schema)
        if native_schema is None:
            return None
        return AnthropicOutputSchema(type="json_schema", schema=dict(native_schema))

    def map_response_format_to_anthropic_tool(
        self, value: dict | None, optional_params: dict[str, object], tool_is_forced: bool
    ) -> AnthropicMessagesTool | None:
        ignore_response_format_types: Final = ["text"]
        if value is None or value["type"] in ignore_response_format_types:  # value is a no-op
            return None

        json_schema: Final[dict[str, object] | None] = self._extract_json_schema_from_response_format(value)
        if json_schema is None:
            return None
        """
        When using tools in this way: - https://docs.anthropic.com/en/docs/build-with-claude/tool-use#json-mode
        - You usually want to provide a single tool
        - You should set tool_choice (see Forcing tool use) to instruct the model to explicitly use that tool
        - Remember that the model will pass the input to the tool, so the name of the tool and description should be from the model’s perspective.
        """

        _tool: Final = self._create_json_tool_call_for_response_format(
            json_schema=json_schema,
            description=None if tool_is_forced else RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION,
        )

        return _tool

    def map_web_search_tool(
        self,
        value: OpenAIWebSearchOptions,
    ) -> AnthropicWebSearchTool:
        value_typed: Final = cast(OpenAIWebSearchOptions, value)
        hosted_web_search_tool: Final = AnthropicWebSearchTool(
            type="web_search_20250305",
            name="web_search",
        )
        user_location: Final = value_typed.get("user_location")
        if user_location is not None:
            anthropic_user_location: Final = AnthropicWebSearchUserLocation(type="approximate")
            anthropic_user_location_keys: Final = AnthropicWebSearchUserLocation.__annotations__.keys()
            user_location_approximate: Final = user_location.get("approximate")
            if user_location_approximate is not None:
                for key, user_location_value in user_location_approximate.items():
                    if key in anthropic_user_location_keys and key != "type":
                        anthropic_user_location[key] = user_location_value
                hosted_web_search_tool["user_location"] = anthropic_user_location

        ## MAP SEARCH CONTEXT SIZE
        search_context_size: Final = value_typed.get("search_context_size")
        if search_context_size is not None:
            hosted_web_search_tool["max_uses"] = ANTHROPIC_WEB_SEARCH_TOOL_MAX_USES[search_context_size]

        return hosted_web_search_tool

    @staticmethod
    def map_openai_context_management_to_anthropic(
        context_management: Sequence[Mapping[str, object]] | dict[str, object],
    ) -> dict[str, object] | None:
        """
        OpenAI format: [{"type": "compaction", "compact_threshold": 200000}]
        Anthropic format: {
            "edits": [
                {
                    "type": "compact_20260112",
                    "trigger": {"type": "input_tokens", "value": 150000}
                }
            ]
        }

        Args:
            context_management: OpenAI or Anthropic context_management parameter

        Returns:
            Anthropic-formatted context_management dict, or None if invalid
        """
        # If already in Anthropic format (dict with 'edits'), pass through
        if isinstance(context_management, dict) and "edits" in context_management:
            return context_management

        # If in OpenAI format (list), transform to Anthropic format
        if isinstance(context_management, list):
            anthropic_edits: Final[list[dict[str, object]]] = []
            for entry in context_management:
                if not isinstance(entry, dict):
                    continue

                entry_type = entry.get("type")
                if entry_type == "compaction":
                    anthropic_edit: dict[str, object] = {"type": "compact_20260112"}
                    compact_threshold = entry.get("compact_threshold")
                    # Rewrite to 'trigger' with correct nesting if threshold exists
                    if compact_threshold is not None and isinstance(compact_threshold, (int, float)):
                        anthropic_edit["trigger"] = {
                            "type": "input_tokens",
                            "value": int(compact_threshold),
                        }
                    # Map any other keys by passthrough except handled ones
                    for k in entry:
                        if k not in {
                            "type",
                            "compact_threshold",
                        }:  # only passthrough other keys
                            anthropic_edit[k] = entry[k]

                    anthropic_edits.append(anthropic_edit)

            if anthropic_edits:
                return {"edits": anthropic_edits}

        return None

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict:
        request_params: Final = (
            tool_params_without_hosted_mcp(
                non_default_params,
                model=model,
                route=self._resolved_provider,
                drop_params=drop_params,
                handling=self.hosted_mcp_tool_handling(model),
            )
            if "tools" in non_default_params or "tool_choice" in non_default_params
            else non_default_params
        )
        response_format_tool_is_forced: Final = (
            "response_format" in request_params
            and AnthropicModelInfo.response_format_tool_can_be_forced(
                model, self._resolved_provider, REQUEST_PARAMS.validate_python(request_params)
            )
        )

        # NB: ``map_openai_params`` deliberately does NOT sanitize tool names
        # here. Names are the *original* OpenAI names at this stage, and must
        # remain so until ``transform_request`` -- which is the single
        # chokepoint where Anthropic, Bedrock-Anthropic, and Vertex-Anthropic
        # all pass through. Doing it there guarantees:
        #   1. one source of truth for the per-request forward/reverse maps,
        #   2. the maps land on ``litellm_params`` (internal), never on
        #      ``optional_params`` (which is serialized into the request body
        #      via ``data = {**optional_params}`` and would 400 with
        #      ``Extra inputs are not permitted``).

        requested_params: Final = cast(  # cast-ok: request_params is the untyped dict of the shared signature
            Mapping[str, object], request_params
        )

        for param, value in request_params.items():
            if param == "max_tokens" or param == "max_completion_tokens":
                optional_params["max_tokens"] = value if isinstance(value, int) else max(1, int(round(value)))
            elif param == "tools":
                anthropic_tools, mcp_servers = self._map_tools(
                    list(
                        tools_anthropic_can_express(
                            tools=self._tools_with_openai_tool_search_mapped(
                                tools=value, model=model, drop_params=drop_params
                            ),
                            model=model,
                            route=self._resolved_provider,
                            drop_params=drop_params,
                        )
                    )
                )
                optional_params = self._add_tools_to_optional_params(
                    optional_params=optional_params, tools=anthropic_tools
                )
                if mcp_servers:
                    optional_params["mcp_servers"] = mcp_servers
            elif param == "tool_choice" or param == "parallel_tool_calls":
                _tool_choice: AnthropicMessagesToolChoice | None = self._map_tool_choice(
                    tool_choice=request_params.get("tool_choice"),
                    parallel_tool_use=request_params.get("parallel_tool_calls"),
                )

                if _tool_choice is not None:
                    optional_params["tool_choice"] = AnthropicConfig._apply_forced_tool_choice(
                        model=model, tool_choice=_tool_choice, drop_params=drop_params
                    )
            elif param == "stream" and value is True:
                optional_params["stream"] = value
            elif param == "stop" and (isinstance(value, str) or isinstance(value, list)):
                _value = self._map_stop_sequences(value)
                if _value is not None:
                    optional_params["stop_sequences"] = _value
            elif param == "temperature" or param == "top_p":
                AnthropicConfig._apply_sampling_param(
                    optional_params=optional_params,
                    model=model,
                    param=param,
                    value=value,
                    drop_params=drop_params,
                    output_key=param,
                )
            elif param == "response_format" and isinstance(value, dict):
                if self.uses_native_structured_output_for_schema(
                    model,
                    self._extract_json_schema_from_response_format(value),
                    REQUEST_PARAMS.validate_python(request_params),
                ):
                    _output_format = self.map_response_format_to_anthropic_output_format(value)
                    if _output_format is not None:
                        optional_params["output_format"] = _output_format
                else:
                    _tool = self.map_response_format_to_anthropic_tool(
                        value, optional_params, response_format_tool_is_forced
                    )
                    if _tool is None:
                        continue
                    if response_format_tool_is_forced:
                        _tool_choice = {
                            "name": RESPONSE_FORMAT_TOOL_NAME,
                            "type": "tool",
                        }
                        optional_params["tool_choice"] = _tool_choice

                    optional_params = self._add_tools_to_optional_params(optional_params=optional_params, tools=[_tool])
                optional_params["json_mode"] = True
            elif (
                param == "user"
                and value is not None
                and isinstance(value, str)
                and _valid_user_id(value)  # anthropic fails on emails
            ):
                optional_params["metadata"] = {"user_id": value}
            elif param == "thinking":
                if (
                    isinstance(value, dict)
                    and value.get("type") == "adaptive"
                    and not AnthropicConfig._is_adaptive_thinking_model(model, self._resolved_provider)
                ):
                    # Callers (e.g. Claude Code) send adaptive thinking
                    # unconditionally; translate it down to the legacy
                    # `thinking={type: enabled, budget_tokens}` interface a
                    # pre-4.6 model actually supports instead of forwarding a
                    # shape the model will reject.
                    max_tokens = request_params.get("max_completion_tokens") or request_params.get("max_tokens")
                    legacy_thinking = AnthropicConfig._map_reasoning_effort(
                        reasoning_effort="medium",
                        model=model,
                        custom_llm_provider=self._resolved_provider,
                        llm_provider=self._resolved_provider,
                    )
                    capped_thinking = (
                        AnthropicConfig.cap_thinking_budget_to_max_tokens(legacy_thinking, max_tokens)
                        if legacy_thinking is not None
                        else None
                    )
                    if capped_thinking is not None:
                        optional_params["thinking"] = capped_thinking
                    else:
                        litellm.verbose_logger.warning(
                            DROP_UNSUPPORTED_ADAPTIVE_THINKING_WARNING,
                            model,
                        )
                        optional_params.pop("thinking", None)
                else:
                    optional_params["thinking"] = value
                    AnthropicModelInfo.translate_legacy_thinking_for_adaptive_model(
                        model=model,
                        optional_params=optional_params,
                        custom_llm_provider=self._resolved_provider,
                        drop_params=drop_params,
                    )
            elif param == "reasoning_effort":
                # Accept both string ("low") and dict ({"effort": "low",
                # "summary": "concise"}). The Responses->Chat parser keeps the
                # full dict when `summary` is set (see #25359), so a dict here
                # is the standard shape Otto/OpenAI-Responses-Bridge callers
                # send. Coerce to the effort string before mapping — same
                # shape-tolerance the GPT-5 path already implements in
                # `_normalize_reasoning_effort_for_chat_completion`.
                effort_value = _requested_effort(requested_params[param])
                if effort_value is None:
                    warn_non_string_reasoning_effort(requested_params[param], model)
                    continue
                mapped_thinking = AnthropicConfig._map_reasoning_effort(
                    reasoning_effort=effort_value,
                    model=model,
                    custom_llm_provider=self._resolved_provider,
                    llm_provider=self._resolved_provider,
                    drop_params=drop_params,
                )
                if mapped_thinking is None or mapped_thinking.get("type") in ("disabled", "between_tools"):
                    optional_params.pop("thinking", None)
                    optional_params.pop("output_config", None)
                if mapped_thinking is not None:
                    optional_params["thinking"] = mapped_thinking
                    if mapped_thinking.get("type") not in (
                        "disabled",
                        "between_tools",
                    ) and AnthropicConfig._is_adaptive_thinking_model(model, self._resolved_provider):
                        mapped_effort = REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT.get(effort_value)
                        if mapped_effort is None:
                            AnthropicConfig._raise_invalid_reasoning_effort(
                                model=model,
                                value=effort_value,
                                llm_provider=self._resolved_provider,
                            )
                        optional_params["output_config"] = {"effort": mapped_effort}
            elif param == "web_search_options" and isinstance(value, dict):
                hosted_web_search_tool = self.map_web_search_tool(cast(OpenAIWebSearchOptions, value))
                self._add_tools_to_optional_params(optional_params=optional_params, tools=[hosted_web_search_tool])
            elif param == "extra_headers":
                optional_params["extra_headers"] = value
            elif param == "context_management":
                # Supports both OpenAI list format and Anthropic dict format
                if isinstance(value, (list, dict)):
                    anthropic_context_management = self.map_openai_context_management_to_anthropic(value)
                    if anthropic_context_management is not None:
                        optional_params["context_management"] = anthropic_context_management
            elif param == "speed" and isinstance(value, str):
                optional_params["speed"] = value
                AnthropicConfig._maybe_drop_speed_param(
                    model=model,
                    optional_params=optional_params,
                    drop_params=drop_params,
                    custom_llm_provider=self.custom_llm_provider,
                )
            elif param == "cache_control" and isinstance(value, dict):
                # Pass through top-level cache_control for automatic prompt caching
                optional_params["cache_control"] = value
            elif (
                param == "service_tier"
                and isinstance(value, str)
                and self._resolved_provider in SERVICE_TIER_PROVIDERS
                and (anthropic_tier := AnthropicConfig._map_service_tier(value, model, drop_params)) is not None
            ):
                optional_params["service_tier"] = anthropic_tier  # rebind-ok: in-place fill is this method's contract

        mapped_params: Final = cast(  # cast-ok: optional_params is the untyped dict of the shared signature
            MutableMapping[str, object], optional_params
        )
        thinking_changed: Final = mapped_params.get("thinking") != requested_params.get("thinking")
        requested_effort: Final = _requested_effort(requested_params.get("reasoning_effort"))
        client_keeps_edit: Final = (
            requested_effort == "none"
            and not requests_thinking(requested_params.get("thinking"))
            and not drops_unsupported_params(drop_params)
        )
        if not client_keeps_edit and (thinking_changed or requested_effort is not None):
            drop_clear_thinking_edits_for_model(
                mapped_params, model, self._resolved_provider, effort_decided=requested_effort is not None
            )

        ## handle thinking tokens
        self.update_optional_params_with_thinking_tokens(
            non_default_params=request_params, optional_params=optional_params
        )

        strict_requested: Final = _parameters_of_openai_tools_requesting_strict(requested_params.get("tools"))
        mapped_tools: Final = validated_object_list(mapped_params.get("tools"))
        if strict_requested and mapped_tools is not None and requested_params.get("tool_choice") != "none":
            tools_sent: Final = _tools_with_strict_forwarded(
                tools=mapped_tools,
                requested=strict_requested,
                route_takes_strict=self.forwards_strict_tools(model),
                output_format=mapped_params.get("output_format"),
            )
            mapped_params["tools"] = tools_sent
            strict_forwarded: Final = sorted(
                str(fields["name"])
                for tool in tools_sent
                if (fields := object_mapping(tool)) is not None
                and fields.get("strict") is True
                and fields.get("name") in strict_requested
            )
            if strict_forwarded:
                mapped_params[STRICT_FORWARDED_TOOL_NAMES_PARAM] = strict_forwarded

        return optional_params

    def _create_json_tool_call_for_response_format(
        self,
        json_schema: dict[str, object] | None = None,
        description: str | None = None,
    ) -> AnthropicMessagesTool:
        """
        Handles creating a tool call for getting responses in JSON format.

        Args:
            json_schema (Optional[dict]): The JSON schema the response should be in
            description (Optional[str]): The tool description, left off the tool when None

        Returns:
            AnthropicMessagesTool: The tool call to send to Anthropic API to get responses in JSON format
        """
        _input_schema: Final[AnthropicInputSchema] = AnthropicInputSchema(
            type="object",
        )

        if json_schema is None:
            # Anthropic raises a 400 BadRequest error if properties is passed as None
            # see usage with additionalProperties (Example 5) https://github.com/anthropics/anthropic-cookbook/blob/main/tool_use/extracting_structured_json.ipynb
            _input_schema["additionalProperties"] = True
            _input_schema["properties"] = {}
        else:
            _input_schema.update(cast(AnthropicInputSchema, json_schema))

        if description is None:
            return AnthropicMessagesTool(name=RESPONSE_FORMAT_TOOL_NAME, input_schema=_input_schema)
        return AnthropicMessagesTool(
            name=RESPONSE_FORMAT_TOOL_NAME, input_schema=_input_schema, description=description
        )

    def should_strip_billing_metadata(self) -> bool:
        """
        Whether to drop x-anthropic-billing-header system blocks before sending upstream.

        The first-party Anthropic API uses these blocks for Claude Code attribution, so the
        base config keeps them. Providers that reject them (e.g. Bedrock) override this to True.
        """
        return False

    def should_strip_malformed_billing_metadata(self) -> bool:
        """
        Whether to drop system blocks that carry the billing prefix without Claude Code's fields.

        Hosts that keep Claude Code's block and answer 400 to any other use of the prefix override this to True.
        """
        return False

    def _strips_billing_metadata(self, text: object, *, leads_system: bool) -> bool:
        if not isinstance(text, str):
            return False
        if self.should_strip_billing_metadata():
            return is_claude_code_attribution_block(text) or (
                leads_system and text.startswith(ANTHROPIC_BILLING_METADATA_PREFIX)
            )
        return leads_system and self.should_strip_malformed_billing_metadata() and is_malformed_billing_header(text)

    def translate_system_message(self, messages: list[AllMessageValues]) -> list[AnthropicSystemMessageContent]:
        """
        Translate system message to anthropic format.

        Removes system message from the original list and returns a new list of anthropic system message content.
        When should_strip_billing_metadata() is True, x-anthropic-billing-header blocks that lead the system
        prompt are dropped, and so is Claude Code's own billing header wherever it sits. Any other later
        block that starts with the prefix is the caller's own text and stays.
        """
        system_prompt_indices: Final[list[int]] = []
        anthropic_system_message_list: Final[list[AnthropicSystemMessageContent]] = []
        for idx, message in enumerate(messages):
            if message["role"] == "system":
                system_prompt_indices.append(idx)
                system_message_block = ChatCompletionSystemMessage(**message)
                if isinstance(system_message_block["content"], str):
                    if not system_message_block["content"].strip():
                        continue
                    if self._strips_billing_metadata(
                        system_message_block["content"], leads_system=not anthropic_system_message_list
                    ):
                        continue
                    anthropic_system_message_content = AnthropicSystemMessageContent(
                        type="text",
                        text=system_message_block["content"],
                    )
                    if "cache_control" in system_message_block:
                        anthropic_system_message_content["cache_control"] = system_message_block["cache_control"]
                    anthropic_system_message_list.append(anthropic_system_message_content)
                elif isinstance(message["content"], list):
                    for _content in message["content"]:
                        text_value = _content.get("text")
                        is_blank_text = not text_value.strip() if isinstance(text_value, str) else not text_value
                        if _content.get("type") == "text" and is_blank_text:
                            continue
                        if _content.get("type") == "text" and self._strips_billing_metadata(
                            text_value, leads_system=not anthropic_system_message_list
                        ):
                            continue
                        anthropic_system_message_content = AnthropicSystemMessageContent(
                            type=_content.get("type"),
                            text=text_value,
                        )
                        if "cache_control" in _content:
                            anthropic_system_message_content["cache_control"] = _content["cache_control"]

                        anthropic_system_message_list.append(anthropic_system_message_content)

        if len(system_prompt_indices) > 0:
            for idx in reversed(system_prompt_indices):
                messages.pop(idx)

        return anthropic_system_message_list

    def add_code_execution_tool(
        self,
        messages: list[AllAnthropicPassThroughMessageValues],
        tools: list[AllAnthropicToolsValues | dict],
    ) -> list[AllAnthropicToolsValues | dict[str, object]]:
        """if 'container_upload' in messages, add code_execution tool

        Takes the pass-through union because the translator emits ``role: "system"``
        in ``messages`` for models that accept it; only ``content`` is read here."""
        add_code_execution_tool = False
        for message in messages:
            message_content = message.get("content", None)
            if message_content and isinstance(message_content, list):
                for content in message_content:
                    content_type = content.get("type", None)
                    if content_type == "container_upload":
                        add_code_execution_tool = True
                        break

        if add_code_execution_tool:
            ## check if code_execution tool is already in tools
            for tool in tools:
                tool_type = tool.get("type", None)
                if tool_type and isinstance(tool_type, str) and tool_type.startswith("code_execution"):
                    return tools
            tools.append(
                AnthropicCodeExecutionTool(
                    name="code_execution",
                    type=CONTAINER_UPLOAD_CODE_EXECUTION_TYPE,
                )
            )
        return tools

    def _ensure_beta_header(self, headers: dict[str, str], beta_value: str) -> None:
        """
        Ensure a beta header value is present in the anthropic-beta header.
        Merges with existing values instead of overriding them.

        Args:
            headers: Dictionary of headers to update
            beta_value: The beta header value to add
        """
        existing_values: Final = tuple(
            beta.strip()
            for key, value in headers.items()
            if key.lower() == "anthropic-beta"
            for beta in value.split(",")
            if beta.strip()
        )
        for key in tuple(headers):
            if key.lower() == "anthropic-beta":
                headers.pop(key)
        headers["anthropic-beta"] = ", ".join(dict.fromkeys((*existing_values, beta_value)))

    def _ensure_context_management_beta_header(self, headers: dict[str, str], context_management: object) -> None:
        """
        Add appropriate beta headers based on context_management edits.
        """
        edits = []
        # If anthropic format (dict with "edits" key)
        if isinstance(context_management, dict) and "edits" in context_management:
            edits = context_management.get("edits", [])
        # If OpenAI format: list of context management entries
        elif isinstance(context_management, list):
            edits = context_management
        # Defensive: ignore/fallback if context_management not valid
        else:
            return

        has_compact = False
        has_other = False

        for edit in edits:
            edit_type = edit.get("type", "")
            if edit_type == "compact_20260112" or edit_type == "compaction":
                has_compact = True
            else:
                has_other = True

        # Add compact header if any compact edits/entries exist
        if has_compact:
            self._ensure_beta_header(headers, ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value)

        # Add context management header if any other edits/entries exist
        if has_other:
            self._ensure_beta_header(
                headers,
                ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value,
            )

    def update_headers_with_optional_anthropic_beta(
        self, headers: dict[str, str], optional_params: Mapping[str, object], messages: Sequence[object] = ()
    ) -> dict[str, str]:
        """Update headers with optional anthropic beta."""

        # Skip adding beta headers for Vertex requests
        # Vertex AI handles these headers differently
        is_vertex_request: Final = optional_params.get("is_vertex_request", False)
        if is_vertex_request:
            return headers

        if requires_native_compaction_beta(self._resolved_provider, optional_params, messages):
            self._ensure_beta_header(headers, ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_09_04.value)

        _tools: Final = optional_params.get("tools", [])
        for raw_tool in iter_items(_tools):
            tool = require_get(raw_tool)
            if tool.get("type", None) and require_attributes(
                tool.get("type"), _SupportsStartswith, "startswith"
            ).startswith(ANTHROPIC_HOSTED_TOOLS.WEB_FETCH.value):
                self._ensure_beta_header(headers, ANTHROPIC_BETA_HEADER_VALUES.WEB_FETCH_2025_09_10.value)
            elif tool.get("type", None) and require_attributes(
                tool.get("type"), _SupportsStartswith, "startswith"
            ).startswith(ANTHROPIC_HOSTED_TOOLS.MEMORY.value):
                self._ensure_beta_header(
                    headers,
                    ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value,
                )
        if optional_params.get("context_management") is not None:
            self._ensure_context_management_beta_header(headers, optional_params["context_management"])
        output_config: Final = optional_params.get("output_config")
        if optional_params.get("output_format") is not None or (
            isinstance(output_config, dict) and output_config.get("format") is not None
        ):
            self._ensure_beta_header(headers, ANTHROPIC_BETA_HEADER_VALUES.STRUCTURED_OUTPUT_2025_09_25.value)
        if optional_params.get("speed") == "fast":
            self._ensure_beta_header(headers, ANTHROPIC_BETA_HEADER_VALUES.FAST_MODE_2026_02_01.value)
        for raw_tool in iter_items(_tools):
            if require_get(raw_tool).get("type") == ANTHROPIC_ADVISOR_TOOL_TYPE:
                self._ensure_beta_header(headers, ANTHROPIC_BETA_HEADER_VALUES.ADVISOR_TOOL_2026_03_01.value)
                break
        return headers

    def inlines_remote_media(self, media: RemoteMedia) -> bool:
        return inline_remote_image_urls(media) and media.url.startswith("http://")

    def probes_pdf_link(self, media: RemoteMedia) -> bool:
        return is_unformatted_pdf_link_image(media) and not self.inlines_remote_media(media)

    def _with_pdf_links_formatted(self, messages: Sequence[AllMessageValues]) -> Sequence[AllMessageValues]:
        return messages if is_event_loop_running() else format_pdf_links(messages, should_probe=self.probes_pdf_link)

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig signature
        headers: dict[str, object],  # mutable-ok: BaseConfig signature
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature
        inlined: Final = await async_inline_remote_media(messages, should_inline=self.inlines_remote_media)
        return self.transform_request(
            model=model,
            messages=list(await async_format_pdf_links(inlined, should_probe=self.probes_pdf_link)),
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    @staticmethod
    def _messages_within_cache_control_cap(
        messages: Sequence[AllMessageValues], optional_params: Mapping[str, object]
    ) -> Sequence[AllMessageValues]:
        from litellm.integrations.anthropic_cache_control_hook import messages_within_cache_control_cap

        return messages_within_cache_control_cap(
            messages, optional_params.get("tools"), optional_params.get("cache_control"), optional_params
        )

    def translates_prompt_cache_breakpoint(self, model: str) -> bool:
        return True

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict[str, object],
        headers: dict,
    ) -> dict:
        """
        Translate messages to anthropic format.
        """
        ## VALIDATE REQUEST
        """Anthropic requires ``tools`` when messages include tool blocks; LiteLLM injects a dummy tool if omitted (no ``modify_params`` needed)."""
        from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook, cache_control_count
        from litellm.litellm_core_utils.prompt_templates.factory import (
            anthropic_messages_pt,
            awaits_code_execution_result,
            replayed_container_id,
            with_reasoning_content_as_thinking_block,
        )
        from litellm.llms.anthropic.messages.native.utils import renames_tool_use_ids_up_front

        drop_params: Final = drops_unsupported_params(litellm_params.get("drop_params"))
        deployment_params: Final = _REQUEST_PARAMS_ADAPTER.validate_python(litellm_params)
        api_base: Final = optional_str(deployment_params.get("api_base")) or optional_str(litellm.api_base)
        keeps_unsigned_thinking: Final = chat_target_keeps_unsigned_thinking(
            self._resolved_provider,
            model,
            optional_str(deployment_params.get("base_model")),
            api_base,
        )
        rewrites_tool_use_ids: Final = renames_tool_use_ids_up_front(model, self._resolved_provider, api_base)
        translated_messages: Final = (
            list(
                AnthropicCacheControlHook.prompt_cache_breakpoints_as_capped_cache_control(
                    messages,
                    drop_params,
                    cache_control_count,
                    lambda: AnthropicCacheControlHook.count_chat_external_cache_breakpoints(optional_params),
                )
            )
            if self.translates_prompt_cache_breakpoint(model)
            else messages
        )
        capped_messages: Final = (
            list(
                self._messages_within_cache_control_cap(
                    translated_messages, _REQUEST_PARAMS_ADAPTER.validate_python(optional_params)
                )
            )
            if drop_params
            else translated_messages
        )
        replayed_messages: Final = (
            [with_reasoning_content_as_thinking_block(message, drop_params=drop_params) for message in capped_messages]
            if keeps_unsigned_thinking
            else capped_messages
        )

        if "tools" not in optional_params and has_tool_call_blocks(replayed_messages):
            optional_params["tools"], _ = self._map_tools(add_dummy_tool(custom_llm_provider="anthropic"))

        # Drop thinking param if thinking is enabled but thinking_blocks are missing
        # This prevents the error: "Expected thinking or redacted_thinking, but found tool_use"
        #
        # IMPORTANT: Only drop thinking if NO assistant messages have thinking_blocks.
        # If any message has thinking_blocks, we must keep thinking enabled, otherwise
        # Anthropic errors with: "When thinking is disabled, an assistant message cannot contain thinking"
        # Related issue: https://github.com/BerriAI/litellm/issues/18926
        def drop_thinking_without_replayed_blocks(turns: Sequence[AllMessageValues]) -> None:
            thinking: Final = cast(object, optional_params.get("thinking"))  # cast-ok: optional_params is untyped
            if _thinking_param_lacks_replayed_blocks(
                thinking,
                turns,
                drop_params=drop_params,
                keeps_unsigned_thinking=keeps_unsigned_thinking,
            ):
                mapped_params: Final = cast(  # cast-ok: optional_params is the untyped dict of the shared signature
                    MutableMapping[str, object], optional_params
                )
                mapped_params.pop("thinking", None)
                drop_clear_thinking_edits_for_model(mapped_params, model, self._resolved_provider)
                litellm.verbose_logger.warning(
                    "Dropping 'thinking' param because the last assistant message with tool_calls "
                    "has no thinking_blocks. The model won't use extended thinking for this turn."
                )

        drop_thinking_without_replayed_blocks(replayed_messages)

        AnthropicConfig._maybe_drop_speed_param(
            model=model,
            optional_params=optional_params,
            drop_params=drop_params,
            custom_llm_provider=self.custom_llm_provider,
        )

        thinking_params: Final = cast(  # cast-ok: optional_params is the untyped dict of the shared signature
            MutableMapping[str, object], optional_params
        )
        requested_thinking: Final = thinking_params.get("thinking")
        AnthropicModelInfo.map_disabled_thinking(
            model=model,
            optional_params=optional_params,
            custom_llm_provider=self._resolved_provider,
        )
        if drop_params and disables_thinking(requested_thinking):
            drop_clear_thinking_edits_for_model(thinking_params, model, self._resolved_provider)

        # === Tool-name sanitization (single chokepoint) ===
        # Anthropic enforces ^[a-zA-Z0-9_-]{1,128}$ on every tool name. We
        # sanitize *here* -- not in map_openai_params -- because:
        #
        #   - This function is the single boundary shared by AnthropicConfig,
        #     AmazonAnthropicConfig (Bedrock invoke), VertexAIAnthropicConfig,
        #     and AzureAnthropicConfig (all call ``super().transform_request``
        #     or ``AnthropicConfig.transform_request(self, ...)``). Sanitizing
        #     once here covers every Anthropic-shaped request.
        #   - The forward/reverse maps are coordination state; they belong on
        #     ``litellm_params`` (internal-only), never on ``optional_params``
        #     (which becomes the JSON body via ``{**optional_params}``).
        #   - It keeps ``map_openai_params`` a pure param translator with no
        #     side-channel state.
        #
        # The reverse map only contains entries for names that were actually
        # rewritten -- so a tool legitimately named ``foo_bar`` is never
        # incorrectly retyped to ``foo/bar`` on the response side.
        # See build_anthropic_tool_name_maps for the collision-handling
        # rules and rationale.
        _name_forward_map, _name_reverse_map = self._sanitize_tool_names_in_request(
            optional_params=optional_params,
        )
        request_messages: Final = (
            self._rewrite_tool_names_in_messages(replayed_messages, _name_forward_map)
            if _name_forward_map
            else replayed_messages
        )
        if _name_reverse_map and isinstance(litellm_params, dict):
            litellm_params[ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY] = _name_reverse_map

        # Only the leading system run becomes the top-level system prompt. A later
        # system message stays in the conversation: hoisting it rewrites the cached
        # prefix and re-bills the whole history at cache-write pricing (#36559).
        leading_system_run, later_messages = split_leading_system_run(request_messages)
        anthropic_system_message_list: Final = self.translate_system_message(messages=list(leading_system_run))
        # Handling anthropic API Prompt Caching
        if len(anthropic_system_message_list) > 0:
            optional_params["system"] = anthropic_system_message_list
        try:
            conversation: Final = place_mid_conversation_system(
                later_messages,
                supports_mid_conversation_system=supports_mid_conversation_system(
                    model=model, custom_llm_provider=self.custom_llm_provider
                ),
            )
        except TypeError as error:
            field_error: Final = non_string_message_field_error(messages, error)
            if field_error is None:
                raise
            raise field_error from error
        # Format rest of message according to anthropic guidelines
        try:
            translation: Final = translated_without_malformed_thinking_blocks(
                lambda turns: anthropic_messages_pt(
                    model=model,
                    messages=list(self._with_pdf_links_formatted(turns)),
                    llm_provider=self._resolved_provider,
                    drop_params=drop_params,
                    rewrites_tool_use_ids=rewrites_tool_use_ids,
                    keeps_unsigned_thinking=keeps_unsigned_thinking,
                ),
                conversation,
                messages,
                drop_params,
            )
        except Exception as e:
            conversion_field_error: Final = non_string_message_field_error(messages, e)
            raise conversion_field_error or AnthropicError(
                status_code=400,
                message=f"{e}\nReceived Messages={request_messages}",
            )  # don't use verbose_logger.exception, if exception is raised
        if isinstance(translation, AnthropicError):
            raise translation
        if translation.cleaned_conversation is not None and not _replays_thinking(translation.messages):
            drop_thinking_without_replayed_blocks(translation.cleaned_conversation)
        anthropic_messages = list(translation.messages)

        request_params: Final = cast(  # cast-ok: optional_params is the untyped dict of the shared transform signature
            dict[str, object], optional_params
        )
        extra_body: Final = request_extra_body(request_params.get("extra_body"))
        if isinstance(extra_body, AnthropicError):
            raise extra_body
        sent_headers: Final = self.update_headers_with_optional_anthropic_beta(
            headers=headers,
            optional_params=dict(with_extra_body_fields(request_params)),
            messages=anthropic_messages,
        )

        ## Auto-strip advisor blocks from history if advisor tool is absent.
        ## Prevents Anthropic 400: advisor_tool_result in history requires advisor tool.
        _all_tools: Final = optional_params.get("tools") or []
        _has_advisor = any(isinstance(t, dict) and t.get("type") == ANTHROPIC_ADVISOR_TOOL_TYPE for t in _all_tools)
        anthropic_messages = list(
            without_stale_tool_search_results(
                anthropic_messages
                if _has_advisor
                else strip_advisor_blocks_from_messages(anthropic_messages, drop_params=drop_params, model=model),
                _TOOLS_ADAPTER.validate_python(_all_tools),
            )
        )

        ## Add code_execution tool if container_upload is in messages
        _tools: Final = (
            cast(
                list[AllAnthropicToolsValues | dict] | None,
                optional_params.get("tools"),
            )
            or []
        )
        tools: Final = with_resolved_native_advisor_models(
            self.add_code_execution_tool(messages=anthropic_messages, tools=_tools), litellm_params
        )
        if tools:
            optional_params["tools"] = tools

        ## Load Config
        model_info: Final[object] = cast(  # cast-ok: request parameters are a Mapping
            Mapping[str, object], litellm_params
        ).get("model_info")
        configured_max_output_tokens: Final = (
            coerce_token_limit(
                cast(Mapping[str, object], model_info).get("max_output_tokens")  # cast-ok: runtime Mapping check
            )
            if isinstance(model_info, Mapping)
            else None
        )
        config: Final[Mapping[str, object]] = MappingProxyType(
            litellm.AnthropicConfig.get_config(
                model=model,
                configured_max_output_tokens=configured_max_output_tokens,
                custom_llm_provider=self._resolved_provider,
            )
        )
        for k, v in config.items():
            if (
                k not in optional_params
            ):  # completion(top_k=3) > anthropic_config(top_k=3) <- allows for dynamic variables to be passed in
                optional_params[k] = v

        ## Handle user_id in metadata
        _litellm_metadata: Final = litellm_params.get("metadata", None)
        if (
            _litellm_metadata
            and isinstance(_litellm_metadata, dict)
            and "user_id" in _litellm_metadata
            and _litellm_metadata["user_id"] is not None
            and _valid_user_id(_litellm_metadata["user_id"])
        ):
            optional_params["metadata"] = {"user_id": _litellm_metadata["user_id"]}

        ## Ensure metadata only contains user_id (only documented field in Anthropic Messages API)
        if "metadata" in optional_params and isinstance(optional_params["metadata"], dict):
            _user_id: Final = optional_params["metadata"].get("user_id")
            if _user_id is not None:
                optional_params["metadata"] = {"user_id": _user_id}
            else:
                optional_params.pop("metadata")

        # Remove internal LiteLLM parameters that should not be sent to Anthropic API
        optional_params.pop("is_vertex_request", None)
        optional_params.pop("client_metadata", None)
        marked_tools: Final = tools_marked_for_a_tool_config_point(
            request_params.get("tools"), request_params.pop("cache_control_injection_points", None)
        )
        if marked_tools is not None:
            from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook

            request_litellm_params: Final = cast(  # cast-ok: litellm_params is the untyped dict of the shared signature
                Mapping[str, object], litellm_params
            )
            AnthropicCacheControlHook.record_gateway_injection(request_litellm_params, 1)

        # ``top_k`` is a provider-specific kwarg that bypasses
        # ``map_openai_params``; gate it here, the single boundary shared by
        # the direct Anthropic, Bedrock invoke, Vertex, and Azure paths.
        top_k: Final = optional_params.pop("top_k", None)
        if top_k is not None:
            AnthropicConfig._apply_sampling_param(
                optional_params=optional_params,
                model=model,
                param="top_k",
                value=top_k,
                drop_params=litellm_params.get("drop_params") is True,
                output_key="top_k",
            )
        output_format: Final = request_params.get("output_format")
        if output_format is not None and not isinstance(output_format, Mapping) and drop_params:
            request_params.pop("output_format")

        carried_container_id: Final = (
            replayed_container_id(messages)
            if "container" not in request_params
            and "container" not in extra_body
            and awaits_code_execution_result(anthropic_messages)
            else None
        )
        translated_body: Final[Mapping[str, object]] = {
            "model": model,
            "messages": anthropic_messages,
            **{
                key: value
                for key, value in request_params.items()
                if key != "extra_body"
                and not (
                    key == STRICT_FORWARDED_TOOL_NAMES_PARAM and forwarded_strict_tool_names(request_params) is not None
                )
            },
            **({} if marked_tools is None else {"tools": list(marked_tools)}),
            **({} if carried_container_id is None else {"container": carried_container_id}),
        }
        request_body: Final = dict(
            with_mcp_toolsets(translated_body, sent_headers) if self.sends_mcp_toolsets() else translated_body
        )
        self._apply_output_config(
            data=request_body,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            drop_params=drop_params,
        )
        admitted: Final = admitted_extra_body(extra_body, request_body, drop_params)
        if isinstance(admitted, AnthropicError):
            raise admitted
        request: Final = {**request_body, **admitted}
        return dict(without_params_thinking_rejects(request, model)) if drop_params else request

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        fields: Final = request_extra_body(extra_body)
        if isinstance(fields, AnthropicError):
            raise fields
        admitted: Final = admitted_extra_body(
            fields, request, drops_unsupported_params(litellm_params.get("drop_params"))
        )
        if isinstance(admitted, AnthropicError):
            raise admitted
        return admitted

    def merge_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: the merged body is the dict the HTTP handler signs and sends
        merged: Final = super().merge_extra_body(
            extra_body=extra_body, request=request, model=model, litellm_params=litellm_params
        )
        if not drops_unsupported_params(litellm_params.get("drop_params")):
            return merged
        return dict(without_params_thinking_rejects(merged, model))

    def _apply_output_config(
        self,
        data: dict[str, object],
        model: str,
        optional_params: dict[str, object],
        litellm_params: Mapping[str, object],
        drop_params: bool,
    ) -> None:
        """Validate and apply output_config to the request data.

        The ``drop_params`` gate here is an effort gate: ``format`` is a
        structured-output field, not an effort field, so it survives the drop
        and is vetted where it is consumed (the map's
        ``supports_native_structured_output`` flag on emission paths).
        """
        if "output_config" not in optional_params:
            return
        output_config: Final = optional_params.get("output_config")
        if not output_config or not isinstance(output_config, dict):
            return
        capability_model: Final = self._effort_capability_model(model, litellm_params)
        sent: Final = self._output_config_to_send(
            model=model,
            output_config=_OUTPUT_CONFIG_ADAPTER.validate_python(output_config),
            effort_model=capability_model or model,
            drops_unsupported=drop_params and (litellm.drop_params is True or capability_model is not None),
            declared=self._declared_effort_flags(capability_model or model, litellm_params),
            keeps_accepted_effort=litellm.drop_params is not True
            and AnthropicModelInfo.is_listed_only_for_other_providers(
                capability_model or model, self._resolved_provider
            )
            and not AnthropicModelInfo.states_effort_support(
                capability_model or model, self._resolved_provider, litellm_params
            ),
        )
        if sent is None:
            optional_params.pop("output_config", None)
            data.pop("output_config", None)
            return
        optional_params["output_config"] = sent  # rebind-ok: out-param store
        data["output_config"] = sent  # rebind-ok: out-param store

    def _effort_capability_model(self, model: str, litellm_params: Mapping[str, object]) -> str | None:
        provider: Final = self._resolved_provider
        if (
            AnthropicModelInfo.is_catalog_model(model, provider)
            or AnthropicModelInfo.states_effort_support(model, provider, litellm_params)
            or self._model_supports_effort_param(model, provider)
        ):
            return model
        if (
            self._is_adaptive_thinking_model(model, provider)
            or self._declared_effort_flags(model, litellm_params).get("supports_adaptive_thinking") is True
        ):
            return None
        base_model: Final = litellm_params.get("base_model")
        declared: Final = base_model.rpartition("/")[2] if isinstance(base_model, str) else None
        if declared is not None and AnthropicModelInfo.is_mapped_model(declared):
            return declared
        return model if AnthropicModelInfo.is_mapped_model(model) else None

    def _declared_effort_flags(self, model: str, litellm_params: Mapping[str, object]) -> Mapping[str, bool]:
        provider: Final = self._resolved_provider
        if AnthropicModelInfo.is_catalog_model(model, provider):
            return MappingProxyType({})
        deployment: Final = deployment_model_info(litellm_params) or {}
        from_rows: Final = {
            key: row
            for key in _DECLARED_EFFORT_KEYS
            if (row := AnthropicModelInfo._get_model_capability(f"{provider}/{model}", key)) is not None
        }
        from_deployment: Final = {key: True for key in _DECLARED_EFFORT_KEYS if deployment.get(key) is True}
        return MappingProxyType({**from_rows, **from_deployment})

    def _effort_flag(self, model: str, key: str, declared: Mapping[str, bool]) -> bool:
        stated: Final = declared.get(key)
        if stated is not None:
            return stated
        return AnthropicModelInfo._supports_model_capability(model, key, self._resolved_provider)

    def effort_accepted_after_transform(self, model: str, litellm_params: Mapping[str, object]) -> bool:
        effort_model: Final = self._effort_capability_model(model, litellm_params) or model
        declared: Final = self._declared_effort_flags(effort_model, litellm_params)
        return any(self._effort_flag(effort_model, key, declared) for key in EFFORT_CAPABILITY_KEYS)

    def _drops_unsupported_output_config(
        self, model: str, output_config: Mapping[str, object], declared: Mapping[str, bool]
    ) -> bool:
        return any(key != "format" for key in output_config) and not any(
            self._effort_flag(model, key, declared) for key in EFFORT_CAPABILITY_KEYS
        )

    def _declared_effort_gate(self, model: str, effort: str | None, declared: Mapping[str, bool]) -> str | None:
        if effort == "max" and not (
            self._effort_flag(model, "supports_adaptive_thinking", declared)
            or self._effort_flag(model, "supports_max_reasoning_effort", declared)
        ):
            return f"effort='max' is not supported by this model. Got model: {model}"
        if effort == "xhigh" and not self._effort_flag(model, "supports_xhigh_reasoning_effort", declared):
            return f"effort='xhigh' is not supported by this model. Got model: {model}"
        return None

    def _output_config_to_send(
        self,
        model: str,
        output_config: Mapping[str, object],
        effort_model: str,
        drops_unsupported: bool,
        declared: Mapping[str, bool],
        keeps_accepted_effort: bool,
    ) -> Mapping[str, object] | None:
        effort: Final = output_config.get("effort")
        valid_effort: Final = effort if isinstance(effort, str) and effort in _OUTPUT_CONFIG_EFFORTS else None
        accepted: Final = (effort is None or valid_effort is not None) and (
            self._declared_effort_gate(effort_model, valid_effort, declared) is None
        )
        if (
            drops_unsupported
            and not (keeps_accepted_effort and accepted)
            and self._drops_unsupported_output_config(effort_model, output_config, declared)
        ):
            litellm.verbose_logger.warning(DROP_UNSUPPORTED_OUTPUT_CONFIG_WARNING, effort_model)
            preserved_format: Final = output_config.get("format")
            return None if preserved_format is None else {"format": preserved_format}
        if effort is not None and valid_effort is None:
            raise litellm.exceptions.BadRequestError(
                message=(f"Invalid effort value: {effort!r}. Must be one of: 'high', 'medium', 'low', 'xhigh', 'max'"),
                model=model,
                llm_provider=self._resolved_provider,
            )
        gate_error: Final = self._declared_effort_gate(effort_model, valid_effort, declared)
        if gate_error is None:
            return output_config
        if not drops_unsupported:
            raise litellm.exceptions.BadRequestError(
                message=gate_error,
                model=model,
                llm_provider=self._resolved_provider,
            )
        litellm.verbose_logger.warning(DROP_UNSUPPORTED_EFFORT_WARNING, effort_model, gate_error)
        return {key: value for key, value in output_config.items() if key != "effort"} or None

    def _resolve_json_mode_non_streaming(
        self,
        json_mode: bool | None,
        tool_calls: list[ChatCompletionToolCallChunk],
        response_format_schema: ResponseFormatSchema | None = None,
    ) -> tuple[
        LitellmMessage | None,
        list[ChatCompletionToolCallChunk],
        str | None,
    ]:
        """Strip internal response_format tool calls; merge payload into content when mixed with user tools."""
        if json_mode is not True or not tool_calls:
            return None, tool_calls, None

        json_indices: Final = [
            i for i, t in enumerate(tool_calls) if t.get("function", {}).get("name") == RESPONSE_FORMAT_TOOL_NAME
        ]
        if not json_indices:
            return None, tool_calls, None

        if len(json_indices) == len(tool_calls):
            json_tool: Final = tool_calls[json_indices[0]]
            if json_tool.get("function", {}).get("arguments") is None:
                return None, tool_calls, None
            _message: Final = AnthropicConfig.convert_tool_response_to_message(
                tool_calls=tool_calls, response_format_schema=response_format_schema
            )
            return _message, [], None

        json_msg: Final = AnthropicConfig.convert_tool_response_to_message(
            [tool_calls[i] for i in json_indices], response_format_schema=response_format_schema
        )
        extra_content: Final[str | None] = json_msg.content if json_msg is not None else None
        filtered_tools: Final = [t for i, t in enumerate(tool_calls) if i not in json_indices]
        return None, filtered_tools, extra_content

    def extract_response_content(
        self, completion_response: dict
    ) -> tuple[
        str,
        list[object] | None,
        list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None,
        str | None,
        list[ChatCompletionToolCallChunk],
        list[object] | None,
        list[_AnthropicToolResultBlock] | None,
        list[object] | None,
    ]:
        text_content = ""
        citations: list[object] | None = None
        thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None
        reasoning_content: str | None = None
        tool_calls: Final[list[ChatCompletionToolCallChunk]] = []
        web_search_results: list[object] | None = None
        tool_results: list[_AnthropicToolResultBlock] | None = None
        compaction_blocks: list[object] | None = None
        for idx, content in enumerate(completion_response["content"]):
            if content["type"] == "text":
                text_content += content["text"]
            ## TOOL CALLING
            elif content["type"] == "tool_use" or content["type"] == "server_tool_use":
                tool_call = AnthropicConfig.convert_tool_use_to_openai_format(
                    anthropic_tool_content=content,
                    index=idx,
                )
                tool_calls.append(tool_call)

            ## TOOL RESULTS - handle all tool result types (code execution, etc.)
            elif content["type"].endswith("_tool_result"):
                # Handle web_search_tool_result separately for backwards compatibility
                if content["type"] == "web_search_tool_result" or content["type"] == "web_fetch_tool_result":
                    if web_search_results is None:
                        web_search_results = []
                    web_search_results.append(content)
                else:
                    # All other tool results (bash_code_execution_tool_result, text_editor_code_execution_tool_result, etc.)
                    if tool_results is None:
                        tool_results = []
                    tool_results.append(content)

            elif content.get("type") == "thinking":
                if thinking_blocks is None:
                    thinking_blocks = []
                thinking_blocks.append(cast(ChatCompletionThinkingBlock, content))
            elif content["type"] == "redacted_thinking":
                if thinking_blocks is None:
                    thinking_blocks = []
                thinking_blocks.append(cast(ChatCompletionRedactedThinkingBlock, content))

            ## COMPACTION
            elif content["type"] == "compaction":
                if compaction_blocks is None:
                    compaction_blocks = []
                compaction_blocks.append(content)

            ## CITATIONS
            if content.get("citations") is not None:
                if citations is None:
                    citations = []
                citations.append(
                    [
                        {
                            **citation,
                            "supported_text": content.get("text", ""),
                        }
                        for citation in content["citations"]
                    ]
                )
        if thinking_blocks is not None:
            reasoning_content = ""
            for block in thinking_blocks:
                thinking_content = cast(str | None, block.get("thinking"))
                if thinking_content is not None:
                    reasoning_content += thinking_content

        return (
            text_content,
            citations,
            thinking_blocks
            and list(
                _written_after_text(
                    thinking_blocks,
                    cast("Mapping[str, object]", completion_response),  # cast-ok: every block is read as a mapping
                )
            ),
            reasoning_content,
            tool_calls,
            web_search_results,
            tool_results,
            compaction_blocks,
        )

    @staticmethod
    def thinking_tokens_from_usage(usage_object: Mapping[str, object]) -> int | None:
        details: Final = usage_object.get("output_tokens_details")
        if not isinstance(details, Mapping):
            return None
        try:
            return AnthropicOutputTokensDetails.model_validate(details).thinking_tokens
        except ValidationError:
            return None

    @staticmethod
    def _response_has_thinking_block(completion_response: Mapping[str, object] | None) -> bool:
        if completion_response is None:
            return False
        content: Final = completion_response.get("content")
        if not isinstance(content, list):
            return False
        return any(
            isinstance(block, Mapping) and block.get("type") in ("thinking", "redacted_thinking") for block in content
        )

    def _build_completion_token_details(
        self,
        usage_object: Mapping[str, object],
        iterations: Sequence[object] | None,
        completion_tokens: int,
        reasoning_content: str | None,
        completion_response: Mapping[str, object] | None,
    ) -> CompletionTokensDetailsWrapper:
        iteration_thinking_tokens: Final = self._sum_iteration_thinking_tokens(iterations) if iterations else None
        reported_thinking_tokens: Final = (
            iteration_thinking_tokens
            if iteration_thinking_tokens is not None
            else self.thinking_tokens_from_usage(usage_object)
        )
        if reported_thinking_tokens is not None:
            capped_reported: Final = min(max(0, reported_thinking_tokens), completion_tokens)
            return CompletionTokensDetailsWrapper(
                reasoning_tokens=capped_reported,
                text_tokens=completion_tokens - capped_reported,
            )
        if reasoning_content:
            estimated: Final = min(
                token_counter(text=reasoning_content, count_response_tokens=True),
                completion_tokens,
            )
            return CompletionTokensDetailsWrapper(
                reasoning_tokens=max(0, estimated),
                text_tokens=completion_tokens - max(0, estimated),
            )
        if self._response_has_thinking_block(completion_response):
            return CompletionTokensDetailsWrapper(reasoning_tokens=None, text_tokens=None)
        return CompletionTokensDetailsWrapper(reasoning_tokens=0, text_tokens=completion_tokens)

    def _sum_iteration_thinking_tokens(self, iterations: Sequence[object]) -> int | None:
        per_iteration: Final = tuple(
            self.thinking_tokens_from_usage(iteration) if isinstance(iteration, Mapping) else None
            for iteration in iterations
        )
        reported: Final = tuple(tokens for tokens in per_iteration if tokens is not None)
        return sum(reported) if len(reported) == len(per_iteration) else None

    @staticmethod
    def is_anthropic_usage_object(usage_object: Mapping[str, object]) -> bool:
        """Anthropic reports prompt cache tokens as top-level ``cache_read_input_tokens`` /
        ``cache_creation_input_tokens``; no other API surface uses those keys, and the
        Responses API mapping would silently drop them.

        Requiring a cache key is deliberate: Responses API usage also carries top-level
        ``input_tokens``, so the cache keys are the only shape discriminator between the
        two. A cache-free Anthropic payload falls through to the Responses API mapping,
        which is safe because both mappings agree whenever no cache tokens are present.
        """
        if "prompt_tokens" in usage_object or "input_tokens" not in usage_object:
            return False
        return any(key in usage_object for key in ("cache_read_input_tokens", "cache_creation_input_tokens"))

    @staticmethod
    def _aggregate_cache_creation_token_details(
        iterations: Sequence[_AnthropicUsageIteration],
    ) -> CacheCreationTokenDetails | None:
        breakdowns: Final = tuple(c for c in (it.get("cache_creation") for it in iterations) if isinstance(c, Mapping))
        if not breakdowns:
            return None
        detailed_5m: Final = sum(int(c.get("ephemeral_5m_input_tokens") or 0) for c in breakdowns)
        detailed_1h: Final = sum(int(c.get("ephemeral_1h_input_tokens") or 0) for c in breakdowns)
        total: Final = sum(int(it.get("cache_creation_input_tokens") or 0) for it in iterations)
        undetailed: Final = max(total - detailed_5m - detailed_1h, 0)
        return CacheCreationTokenDetails(
            ephemeral_5m_input_tokens=detailed_5m + undetailed,
            ephemeral_1h_input_tokens=detailed_1h,
        )

    @staticmethod
    def _resolve_cache_creation_token_details(
        iterations: Sequence[_AnthropicUsageIteration] | None,
        cache_creation: _AnthropicCacheCreation | None,
    ) -> CacheCreationTokenDetails | None:
        if iterations:
            aggregated: Final = AnthropicConfig._aggregate_cache_creation_token_details(iterations)
            if aggregated is not None:
                return aggregated
        if not isinstance(cache_creation, Mapping):
            return None
        return CacheCreationTokenDetails(
            ephemeral_5m_input_tokens=cache_creation.get("ephemeral_5m_input_tokens"),
            ephemeral_1h_input_tokens=cache_creation.get("ephemeral_1h_input_tokens"),
        )

    def calculate_usage(
        self,
        usage_object: Mapping[str, Any],
        reasoning_content: str | None,
        completion_response: dict[str, Any] | None = None,
        speed: str | None = None,
    ) -> Usage:
        # NOTE: Sometimes the usage object has None set explicitly for token counts, meaning .get() & key access returns None, and we need to account for this
        raw_prompt_tokens: Final = usage_object.get("input_tokens", 0) or 0
        prompt_tokens: int = int(raw_prompt_tokens) if isinstance(raw_prompt_tokens, (int, float)) else 0
        raw_completion_tokens: Final = usage_object.get("output_tokens", 0) or 0
        completion_tokens: int = int(raw_completion_tokens) if isinstance(raw_completion_tokens, (int, float)) else 0
        _usage: Final = usage_object
        cache_creation_input_tokens: int = 0
        cache_read_input_tokens: int = 0
        reported_iterations: Final[Sequence[_AnthropicUsageIteration] | None] = _usage.get("iterations")
        iterations: Final = (
            tuple(it for it in reported_iterations if advisor_iteration(it) is None)
            if reported_iterations
            else reported_iterations
        )
        usage_cache_creation: Final[_AnthropicCacheCreation | None] = _usage.get("cache_creation")
        cache_creation_token_details: Final = self._resolve_cache_creation_token_details(
            iterations, usage_cache_creation
        )
        web_search_requests: int | None = None
        tool_search_requests: int | None = None
        usage_fields: Final[Mapping[str, object]] = usage_object
        inference_geo: Final = usage_fields.get("inference_geo")
        service_tier: Final = cast(
            str | None,
            _usage.get("service_tier"),
        )
        raw_speed: Final = _usage.get("speed")
        resolved_speed: Final = raw_speed if isinstance(raw_speed, str) else speed

        if iterations:
            prompt_tokens = sum(_iteration_tokens(it, "input_tokens") for it in iterations)
            completion_tokens = sum(_iteration_tokens(it, "output_tokens") for it in iterations)
            cache_creation_input_tokens = sum(_iteration_tokens(it, "cache_creation_input_tokens") for it in iterations)
            cache_read_input_tokens = sum(_iteration_tokens(it, "cache_read_input_tokens") for it in iterations)
            prompt_tokens += cache_creation_input_tokens + cache_read_input_tokens

        if not iterations:
            if "cache_creation_input_tokens" in _usage and _usage["cache_creation_input_tokens"] is not None:
                cache_creation_input_tokens = _usage["cache_creation_input_tokens"]
                prompt_tokens += cache_creation_input_tokens
            if "cache_read_input_tokens" in _usage and _usage["cache_read_input_tokens"] is not None:
                cache_read_input_tokens = _usage["cache_read_input_tokens"]
                prompt_tokens += cache_read_input_tokens
        if "server_tool_use" in _usage and _usage["server_tool_use"] is not None:
            if (
                "web_search_requests" in _usage["server_tool_use"]
                and _usage["server_tool_use"]["web_search_requests"] is not None
            ):
                web_search_requests = cast(int, _usage["server_tool_use"]["web_search_requests"])
            if (
                "tool_search_requests" in _usage["server_tool_use"]
                and _usage["server_tool_use"]["tool_search_requests"] is not None
            ):
                tool_search_requests = cast(int, _usage["server_tool_use"]["tool_search_requests"])

        # Count tool_search_requests from content blocks if not in usage
        # Anthropic doesn't always include tool_search_requests in the usage object
        if tool_search_requests is None and completion_response is not None:
            tool_search_count = 0
            for content in completion_response.get("content", []):
                if content.get("type") == "server_tool_use":
                    tool_name = content.get("name", "")
                    if "tool_search" in tool_name:
                        tool_search_count += 1
            if tool_search_count > 0:
                tool_search_requests = tool_search_count

        raw_input_tokens: Final = prompt_tokens - cache_read_input_tokens - cache_creation_input_tokens
        prompt_tokens_details: Final = PromptTokensDetailsWrapper(
            cached_tokens=cache_read_input_tokens,
            cache_creation_tokens=cache_creation_input_tokens,
            cache_creation_token_details=cache_creation_token_details,
            text_tokens=raw_input_tokens,
        )
        completion_token_details: Final = self._build_completion_token_details(
            usage_object=_usage,
            iterations=iterations,
            completion_tokens=completion_tokens,
            reasoning_content=reasoning_content,
            completion_response=completion_response,
        )
        total_tokens: Final = prompt_tokens + completion_tokens

        usage: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=prompt_tokens_details,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            completion_tokens_details=completion_token_details,
            iterations=reported_iterations,
            server_tool_use=(
                ServerToolUse(
                    web_search_requests=web_search_requests,
                    tool_search_requests=tool_search_requests,
                )
                if (web_search_requests is not None or tool_search_requests is not None)
                else None
            ),
            inference_geo=inference_geo,
            speed=resolved_speed,
            service_tier=service_tier,
        )
        return usage

    def _build_code_by_id_map(self, tool_calls: list[ChatCompletionToolCallChunk]) -> dict[str, str]:
        code_by_id: Final[dict[str, str]] = {}
        for tc in tool_calls:
            try:
                args: object = _DECODED_JSON.validate_python(json.loads(tc.get("function", {}).get("arguments", "{}")))
                if not isinstance(args, Mapping):
                    continue
                call_id = tc.get("id")
                if isinstance(call_id, str):
                    code_by_id[call_id] = claude_code_execution_code(args)
            except Exception:
                pass
        return code_by_id

    def _build_code_interpreter_results(
        self,
        tool_results: Sequence[_AnthropicToolResultBlock],
        code_by_id: dict[str, str],
        container_id: str | None,
    ) -> list[OutputCodeInterpreterCall]:
        code_interpreter_results: Final[list[OutputCodeInterpreterCall]] = []
        for tr in tool_results:
            if tr.get("type") not in CLAUDE_CODE_EXECUTION_RESULT_TYPES:
                continue
            call_id = tr.get("tool_use_id", "")
            content = tr.get("content", {})
            log_outputs = build_code_interpreter_log_outputs(content)
            code_interpreter_results.append(
                OutputCodeInterpreterCall(
                    type="code_interpreter_call",
                    id=call_id,
                    code=code_by_id.get(call_id, ""),
                    container_id=container_id,
                    status="completed",
                    outputs=log_outputs,
                )
            )
        return code_interpreter_results

    def _build_web_search_calls(
        self,
        web_search_results: Sequence[object],
        completion_response: Mapping[str, object],
    ) -> list[ResponseFunctionWebSearch]:
        blocks: Final = _CONTENT_BLOCKS_ADAPTER.validate_python(completion_response.get("content") or ())
        results_by_call: Final = {
            (tool_use_id, result.get("type")): result
            for result in _RESPONSE_BLOCKS.validate_python(web_search_results)
            if isinstance((tool_use_id := result.get("tool_use_id")), str)
        }
        tool_uses: Final = tuple(filter(None, map(_hosted_web_tool_use, blocks)))
        tool_use_ids: Final = frozenset(call_id for call_id, _, _ in tool_uses)
        return [
            *(
                _hosted_web_call(call_id, str(result_type).removesuffix("_tool_result"), {}, result)
                for (call_id, result_type), result in results_by_call.items()
                if call_id not in tool_use_ids
            ),
            *(
                _hosted_web_call(
                    call_id, tool_name, tool_input, results_by_call.get((call_id, f"{tool_name}_tool_result"))
                )
                for call_id, tool_name, tool_input in tool_uses
            ),
        ]

    def _build_provider_specific_fields(
        self,
        completion_response: Mapping[str, object],
        citations: Sequence[object] | None,
        thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None,
        web_search_results: Sequence[object] | None,
        tool_results: Sequence[_AnthropicToolResultBlock] | None,
        compaction_blocks: Sequence[object] | None,
        tool_calls: list[ChatCompletionToolCallChunk],
        server_tool_use_ids: frozenset[str],
    ) -> dict[str, object]:
        provider_specific_fields: Final[dict[str, object]] = {
            "citations": citations,
            "thinking_blocks": thinking_blocks,
        }

        context_management: Final = completion_response.get("context_management")
        if context_management is not None:
            provider_specific_fields["context_management"] = context_management

        input_transformations: Final = completion_response.get("input_transformations")
        if input_transformations is not None:
            provider_specific_fields["input_transformations"] = input_transformations

        if web_search_results is not None:
            provider_specific_fields["web_search_results"] = web_search_results

        web_search_calls: Final = self._build_web_search_calls(web_search_results or (), completion_response)
        if web_search_results is not None or web_search_calls:
            provider_specific_fields["web_search_calls"] = web_search_calls

        if tool_results is not None:
            provider_specific_fields["tool_results"] = tool_results

        container: Final = completion_response.get("container")
        container_fields: Final[Mapping[str, object] | None] = container if isinstance(container, dict) else None
        if tool_results is not None and any(result.get("type") != "tool_search_tool_result" for result in tool_results):
            raw_container_id: Final = container_fields.get("id") if container_fields is not None else None
            container_id: Final = raw_container_id if isinstance(raw_container_id, str) else None
            code_by_id: Final = self._build_code_by_id_map(tool_calls)
            code_interpreter_results = self._build_code_interpreter_results(tool_results, code_by_id, container_id)
            provider_specific_fields["code_interpreter_results"] = code_interpreter_results
            step_positions: Final = server_tool_use_positions(completion_response)
            if step_positions and (thinking_blocks or _runs_claude_code(completion_response)):
                provider_specific_fields["server_tool_use_positions"] = {
                    step_id: list(position) for step_id, position in step_positions.items()
                }

        if container is not None:
            provider_specific_fields["container"] = container

        if compaction_blocks is not None:
            provider_specific_fields["compaction_blocks"] = compaction_blocks

        server_tool_calls: Final = [tc for tc in tool_calls if tc["id"] in server_tool_use_ids]
        if server_tool_calls:
            provider_specific_fields["server_tool_calls"] = server_tool_calls

        stop_reason_fields: Final = stop_reason_provider_specific_fields(
            STOP_REASON_FIELDS.validate_python(completion_response)
        )
        return {**provider_specific_fields, **stop_reason_fields}

    def transform_parsed_response(
        self,
        completion_response: dict,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        json_mode: bool | None = None,
        prefix_prompt: str | None = None,
        speed: str | None = None,
        tool_name_reverse_map: dict[str, str] | None = None,
        response_format_schema: ResponseFormatSchema | None = None,
    ):
        _hidden_params: Final[dict[str, object]] = {}
        _hidden_params["additional_headers"] = process_anthropic_headers(dict(raw_response.headers))
        if "error" in completion_response:
            response_headers: Final = getattr(raw_response, "headers", None)
            raise AnthropicError(
                message=str(completion_response["error"]),
                status_code=raw_response.status_code,
                headers=response_headers,
            )

        (
            text_content,
            citations,
            thinking_blocks,
            reasoning_content,
            tool_calls,
            web_search_results,
            tool_results,
            compaction_blocks,
        ) = self.extract_response_content(completion_response=completion_response)

        # Reverse-map rewritten tool names back to caller's originals so a
        # downstream OpenAI-style dispatcher can match on the registered name.
        # See build_anthropic_tool_name_maps for why this is keyed on the
        # per-request reverse map (so a tool legitimately named `foo_bar` is
        # never incorrectly retyped to `foo/bar`). No-op when the map is
        # empty (the common case).
        if tool_name_reverse_map and tool_calls:
            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if fn is None:
                    continue
                _name = fn.get("name")
                if isinstance(_name, str) and _name in tool_name_reverse_map:
                    fn["name"] = tool_name_reverse_map[_name]

        model_text_content: Final = text_content
        if (
            prefix_prompt is not None
            and not text_content.startswith(prefix_prompt)
            and not litellm.disable_add_prefix_to_prompt
        ):
            text_content = prefix_prompt + text_content

        server_tool_use_ids: Final = _server_tool_use_ids(_RESPONSE_BODY_ADAPTER.validate_python(completion_response))
        client_tool_calls: Final = [tc for tc in tool_calls if tc["id"] not in server_tool_use_ids]
        provider_specific_fields: Final = self._build_provider_specific_fields(
            completion_response,
            citations,
            thinking_blocks,
            web_search_results,
            tool_results,
            compaction_blocks,
            tool_calls,
            server_tool_use_ids,
        )

        json_mode_message, tool_calls_for_message, json_extra_content = self._resolve_json_mode_non_streaming(
            json_mode=json_mode,
            tool_calls=client_tool_calls,
            response_format_schema=response_format_schema,
        )
        merged_text = text_content or ""
        if json_extra_content:
            merged_text = merged_text + json_extra_content if merged_text else json_extra_content

        refusal_fields: Final = refusal_params(STOP_REASON_FIELDS.validate_python(completion_response))
        _message = litellm.Message(
            tool_calls=tool_calls_for_message,
            content=merged_text or None,
            provider_specific_fields=provider_specific_fields,
            thinking_blocks=thinking_blocks,
            reasoning_content=reasoning_content,
            **refusal_fields,
        )
        _message.provider_specific_fields = provider_specific_fields

        if json_mode_message is not None:
            stop_reason_fields: Final = stop_reason_provider_specific_fields(
                STOP_REASON_FIELDS.validate_python(completion_response)
            )
            completion_response["stop_reason"] = "stop"
            input_transformations: Final = provider_specific_fields.get("input_transformations")
            json_mode_fields: Final = {
                **stop_reason_fields,
                **({} if input_transformations is None else {"input_transformations": input_transformations}),
                **(
                    {JSON_MODE_PREAMBLE_TEXT_KEY: model_text_content}
                    if model_text_content and model_text_content.strip()
                    else {}
                ),
            }
            if json_mode_fields:
                json_mode_message.provider_specific_fields = json_mode_fields
            if "refusal" in refusal_fields:
                json_mode_message.refusal = refusal_fields["refusal"]
            if thinking_blocks:
                json_mode_message.thinking_blocks = cast(  # cast-ok: the same blocks minus text_offset
                    "list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]",
                    [thinking_block_without_text_offset(block) for block in thinking_blocks],
                )
                json_mode_message.reasoning_content = reasoning_content
            _message = json_mode_message

        model_response.choices[0].message = _message
        model_response.hidden_params["original_response"] = completion_response["content"]
        model_response.choices[0].finish_reason = map_finish_reason(completion_response["stop_reason"])

        if "usage" in completion_response and completion_response["usage"] is not None:
            usage: Final = self.calculate_usage(
                usage_object=completion_response["usage"],
                reasoning_content=reasoning_content,
                completion_response=completion_response,
                speed=speed,
            )
            setattr(model_response, "usage", usage)
        elif hasattr(model_response, "usage"):
            delattr(model_response, "usage")

        model_response.created = int(time.time())
        model_response.model = completion_response["model"]

        _hidden_params["provider_specific_fields"] = provider_specific_fields
        model_response.hidden_params = _hidden_params
        return model_response

    def get_prefix_prompt(self, messages: list[AllMessageValues]) -> str | None:
        """
        Get the prefix prompt from the messages.

        Check last message
        - if it's assistant message, with 'prefix': true, return the content

        E.g. :    {"role": "assistant", "content": "Argentina", "prefix": True}
        """
        if len(messages) == 0:
            return None

        message: Final = messages[-1]
        message_content: Final = message.get("content")
        if message["role"] == "assistant" and message.get("prefix", False) and isinstance(message_content, str):
            return message_content

        return None

    def response_body_overrides(self, body: Mapping[str, object]) -> Mapping[str, object] | None:
        return None

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LoggingClass,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        ## LOGGING
        logging_obj.post_call(
            input=messages,
            api_key=api_key,
            original_response=raw_response.text,
            additional_args={"complete_input_dict": request_data},
        )

        ## RESPONSE OBJECT
        try:
            completion_response: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            response_headers: Final = getattr(raw_response, "headers", None)
            raise AnthropicError(
                message=f"Unable to get json response - {e}, Original Response: {raw_response.text}",
                status_code=raw_response.status_code,
                headers=response_headers,
            )

        prefix_prompt: Final = self.get_prefix_prompt(messages=messages)
        speed: Final = optional_params.get("speed")
        tool_name_reverse_map: dict[str, str] | None = None
        if isinstance(litellm_params, dict):
            _candidate: Final = litellm_params.get(ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY)
            if isinstance(_candidate, dict):
                tool_name_reverse_map = _candidate

        response_format_schema: Final = (
            JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode else None
        )
        body: Final = response_body(completion_response)
        overrides: Final = self.response_body_overrides(body)
        model_response = self.transform_parsed_response(
            completion_response={**body, **overrides} if overrides else body,
            raw_response=raw_response,
            model_response=model_response,
            json_mode=json_mode,
            prefix_prompt=prefix_prompt,
            speed=speed,
            tool_name_reverse_map=tool_name_reverse_map,
            response_format_schema=response_format_schema,
        )
        if litellm_params.get("anthropic_auth_type") == "claude_subscription":
            set_hidden_param(model_response, "custom_llm_provider", "anthropic")
            set_hidden_param(model_response, "anthropic_auth_type", "claude_subscription")
        return model_response

    @staticmethod
    def _convert_tool_response_to_message(
        tool_calls: list[ChatCompletionToolCallChunk],
        response_format_schema: ResponseFormatSchema | None = None,
    ) -> LitellmMessage | None:
        """
        In JSON mode, Anthropic API returns JSON schema as a tool call, we need to convert it to a message to follow the OpenAI format

        """
        ## HANDLE JSON MODE - anthropic returns single function call
        json_mode_content_str: Final[str | None] = tool_calls[0]["function"].get("arguments")
        if json_mode_content_str is None:
            return None
        split_answer: Final = (
            None
            if response_format_schema is None
            else split_response_format_answer(
                tuple(tool_call["function"].get("arguments") or "" for tool_call in tool_calls),
                response_format_schema,
            )
        )
        if split_answer is not None:
            return litellm.Message(content=response_format_answer_json(split_answer))
        payload_object: Final = decoded_answer_object(json_mode_content_str)
        if payload_object is None:
            return litellm.Message(content=json_mode_content_str)
        if response_format_schema is not None:
            return litellm.Message(
                content=response_format_answer_json(
                    unwrap_response_format_envelope(payload_object, response_format_schema, RESPONSE_FORMAT_TOOL_NAME)
                )
            )
        # a lot of the times the `values` key is not present in the tool response
        # relevant issue: https://github.com/BerriAI/litellm/issues/6741
        values: Final = payload_object.get("values")
        return litellm.Message(
            content=answer_json_text(payload_object if values is None else values, ensure_ascii=True)
        )

    @classmethod
    def convert_tool_response_to_message(
        cls,
        tool_calls: list[ChatCompletionToolCallChunk],  # mutable-ok: mirrors override contract
        response_format_schema: ResponseFormatSchema | None = None,
    ) -> LitellmMessage | None:
        return cls._convert_tool_response_to_message(tool_calls, response_format_schema)

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return AnthropicError(
            status_code=status_code,
            message=error_message,
            headers=cast(httpx.Headers, headers),
        )


_DECODED_JSON: Final = TypeAdapter(object)
_REQUEST_TOOLS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def response_body(completion_response: object) -> dict[str, object]:
    if is_str_keyed_dict(completion_response):
        return completion_response
    subscript(completion_response, "error" if json_contains(completion_response, "error") else "content")
    return require_attributes(completion_response, dict[str, object], "__getitem__")


class JsonModeRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    tools: object = None

    def tool_schema(self) -> ResponseFormatSchema | None:
        try:
            tools: Final = _REQUEST_TOOLS.validate_python(self.tools)
        except ValidationError:
            return None
        json_tool: Final = next((tool for tool in tools if tool.get("name") == RESPONSE_FORMAT_TOOL_NAME), None)
        return None if json_tool is None else response_format_schema(json_tool.get("input_schema"))


def _valid_user_id(user_id: object) -> bool:
    """
    Validate that user_id is a string and not an email or phone number.
    Returns: bool: True if valid (string, not email or phone), False otherwise
    """
    if not isinstance(user_id, str):
        return False
    email_pattern: Final = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    phone_pattern: Final = r"^\+?[\d\s\(\)-]{7,}$"

    if re.match(email_pattern, user_id):
        return False
    if re.match(phone_pattern, user_id):
        return False

    return True
