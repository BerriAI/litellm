"""
Implements logging integration with Datadog's LLM Observability Service


API Reference: https://docs.datadoghq.com/llm_observability/setup/api/?tab=example#api-standards

"""

import asyncio
import contextlib
import json
import math
import os
import threading
import weakref
from collections.abc import Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.constants import REDACTED_BY_LITELLM, REDACTED_BY_LITELM_STRING
from litellm.cost.shared.cache_tokens import (
    extract_cache_creation_tokens,
    extract_cache_read_tokens,
)
from litellm.cost.shared.decisions_pricing import DECISIONS_CALL_TYPES
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.integrations.datadog.datadog_handler import (
    get_datadog_base_url_from_env,
    get_datadog_service,
    get_datadog_tags,
    normalize_datadog_tag_value,
)
from litellm.integrations.datadog.datadog_mock_client import (
    create_mock_datadog_client,
    should_use_datadog_mock,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.dd_tracing import tracer
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_content_list_to_str,
    handle_any_messages_to_chat_completion_str_messages_conversion,
)
from litellm.litellm_core_utils.provider_affinity import get_sent_session_id
from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.litellm_core_utils.thread_pool_executor import executor
from litellm.llms.anthropic.common_utils import anthropic_server_tool_call_params
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    get_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # its params argument is a bare dict
    httpxSpecialProvider,
)
from litellm.types.integrations.datadog_llm_obs import *
from litellm.types.logged_response import (
    LoggedChatResponse,
    LoggedChoice,
    LoggedEmbeddingResponse,
    LoggedImageResponse,
    LoggedItemsResponse,
    LoggedOtherResponse,
    LoggedRerankResponse,
    LoggedTextResponse,
    parse_logged_response,
)
from litellm.types.utils import (
    AUDIT_GUARDRAIL_FIELDS,
    PROMPT_CARRYING_GUARDRAIL_FIELDS,
    PROMPT_QUOTING_ROUTING_DECISION_FIELDS,
    CallTypes,
    StandardLoggingMetadata,
    StandardLoggingPayload,
    StandardLoggingPayloadErrorInformation,
)

_EMPTY_MAPPING: Final[Mapping[str, object]] = MappingProxyType({})
_EMPTY_MESSAGE: Final[Message] = {"role": "", "content": ""}
_MAX_PARSED_TOOL_ARGUMENT_CHARS: Final = 256 * 1024
_JSON_OBJECT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_DECODED_RESPONSE: Final = TypeAdapter(object)
_DecisionAnswers: TypeAlias = dict[str, dict[str, object]] | tuple[dict[str, object], ...]
_SAFE_REDACTED_MESSAGE_ROLES: Final = frozenset(
    {"agent", "assistant", "developer", "function", "model", "system", "tool", "user"}
)

_CLASSIFIED_GUARDRAIL_FIELDS: Final = AUDIT_GUARDRAIL_FIELDS | PROMPT_CARRYING_GUARDRAIL_FIELDS

_PROMPT_CARRYING_METADATA_FIELDS: Final = frozenset(
    {
        "routing_decision",
        "requester_metadata",
        "prompt_management_metadata",
        "mcp_tool_call_metadata",
        "vector_store_request_metadata",
    }
)

_ROUTER_SPAN_FIELDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tier": "router_tier",
        "cause": "router_cause",
        "score": "router_score",
        "escalated": "router_escalated",
        "signals": "router_signals",
        "routed_model": "routed_model",
    }
)
_ROUTER_DIMENSIONS: Final[tuple[str, ...]] = ("router_tier", "router_cause", "router_escalated", "routed_model")
_COST_DIMENSIONS: Final[tuple[str, ...]] = ("team", "user", "key_alias", "model_group", *_ROUTER_DIMENSIONS)


def _logging_metadata_of(standard_logging_payload: StandardLoggingPayload) -> StandardLoggingMetadata | None:
    return standard_logging_payload.get("metadata")


def _metadata_of(standard_logging_payload: StandardLoggingPayload) -> Mapping[str, object]:
    metadata: Final = _logging_metadata_of(standard_logging_payload)
    return metadata or _EMPTY_MAPPING


def _router_span_fields(
    standard_logging_payload: StandardLoggingPayload, redact_prompt_text: bool
) -> Mapping[str, object]:
    """Flatten the auto-router decision, omitting prompt-quoting fields when redaction is enabled."""
    routing_decision: Final = _mapping_field(_metadata_of(standard_logging_payload), "routing_decision")
    if not routing_decision:
        return _EMPTY_MAPPING
    escalated: Final = bool(routing_decision.get("escalated") or routing_decision.get("context_escalated"))
    return MappingProxyType(
        {
            _ROUTER_SPAN_FIELDS[record_field]: value
            for record_field, value in (*routing_decision.items(), ("escalated", escalated))
            if record_field in _ROUTER_SPAN_FIELDS
            and value is not None
            and not (redact_prompt_text and record_field in PROMPT_QUOTING_ROUTING_DECISION_FIELDS)
        }
    )


class _DecidedResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    answers: _DecisionAnswers


def _decision_answers(standard_logging_payload: StandardLoggingPayload) -> _DecisionAnswers:
    if standard_logging_payload.get("call_type") not in DECISIONS_CALL_TYPES:
        return ()
    try:
        return _DecidedResponse.model_validate(standard_logging_payload.get("response")).answers
    except ValidationError:
        return ()


def _answers_by_question(answers: _DecisionAnswers) -> Mapping[str, Mapping[str, object]]:
    if not isinstance(answers, tuple):
        return answers
    names: Final = tuple(name for answer in answers if isinstance(name := answer.get("name"), str))
    positions: Final = tuple(str(position) for position in range(len(answers)))
    return dict(zip(names if len(frozenset(names)) == len(answers) else positions, answers, strict=True))


def _decision_confidence(standard_logging_payload: StandardLoggingPayload) -> Mapping[str, float]:
    return {
        question: confidence
        for question, answer in _answers_by_question(_decision_answers(standard_logging_payload)).items()
        if isinstance(confidence := answer.get("confidence"), (int, float)) and math.isfinite(confidence)
    }


def _guardrail_entries(guardrail_information: object) -> tuple[Mapping[str, object], ...]:
    """The guardrail records as a sequence, whatever shape the payload carries.

    `guardrail_information` is typed as a list, but a guardrail that writes the metadata key itself
    can leave a single record there; Prometheus normalizes the same shape at
    `_guardrail_overhead_seconds`.
    """
    if isinstance(guardrail_information, Mapping):
        return (guardrail_information,)
    if isinstance(guardrail_information, (list, tuple)):
        return tuple(entry for entry in guardrail_information if isinstance(entry, Mapping))
    return ()


def _guardrail_entry_without_prompt_carriers(entry: Mapping[str, object]) -> Mapping[str, object]:
    """One guardrail record kept as its audit fields, with the prompt-quoting ones marked redacted.

    Built as an allow-list rather than a deny-list: a key neither set classifies is dropped, so a
    guardrail that records its own extra detail cannot put the caller's prompt on a redacted span.
    """
    return {
        field: REDACTED_BY_LITELM_STRING if field in PROMPT_CARRYING_GUARDRAIL_FIELDS else value
        for field, value in entry.items()
        if field in _CLASSIFIED_GUARDRAIL_FIELDS
    }


def _guardrail_information_without_prompt_carriers(
    guardrail_information: object,
) -> tuple[Mapping[str, object], ...] | None:
    """The guardrail records reduced to what a redacted span may carry.

    Redaction removes the prompt, not the record that a guardrail ran: the name, mode, status,
    timings and masked-entity counts are what an operator reads to answer whether a guardrail
    caught anything on a request, and none of them reproduce the prompt. Field-level rather than
    dropping the list, which is what `_sanitize_guardrail_information_for_spend_logs` already does
    for spend logs.
    """
    if guardrail_information is None:
        return None
    return tuple(_guardrail_entry_without_prompt_carriers(entry) for entry in _guardrail_entries(guardrail_information))


def _metadata_without_prompt_carriers(standard_logging_metadata: Mapping[str, object]) -> Mapping[str, object]:
    """The metadata minus the records that quote prompts, tool arguments, tool results, or retrieved text."""
    return MappingProxyType(
        {
            field: value
            for field, value in standard_logging_metadata.items()
            if field not in _PROMPT_CARRYING_METADATA_FIELDS
        }
    )


def _safe_identifier(value: object) -> str:
    return value if isinstance(value, str) else ""


def _redact_tool_call(tool_call: ToolCall) -> ToolCall:
    return ToolCall(
        name=_safe_identifier(tool_call.get("name")),
        arguments=REDACTED_BY_LITELLM,
        tool_id=_safe_identifier(tool_call.get("tool_id")),
        type=_safe_identifier(tool_call.get("type")),
    )


def _redact_tool_result(tool_result: ToolResult) -> ToolResult:
    return ToolResult(
        name=_safe_identifier(tool_result.get("name")),
        result=REDACTED_BY_LITELLM,
        tool_id=_safe_identifier(tool_result.get("tool_id")),
        type=_safe_identifier(tool_result.get("type")),
    )


def _redact_message(message: Message) -> Message:
    role: Final = message.get("role", "")
    tool_calls: Final = message.get("tool_calls", ())
    tool_results: Final = message.get("tool_results", ())
    redacted: Final[Message] = {
        "role": role if isinstance(role, str) and role in _SAFE_REDACTED_MESSAGE_ROLES else "",
        "content": REDACTED_BY_LITELLM,
        **({"tool_calls": tuple(_redact_tool_call(call) for call in tool_calls)} if tool_calls else {}),
        **({"tool_results": tuple(_redact_tool_result(result) for result in tool_results)} if tool_results else {}),
    }
    return redacted


def _redact_messages(messages: Sequence[Message]) -> tuple[Message, ...]:
    return tuple(_redact_message(message) for message in messages)


def _tool_output_tokens(messages: Sequence[Message], model: str) -> float | None:
    results: Final = tuple(
        result.get("result", "") for message in messages for result in message.get("tool_results", ())
    )
    if not results:
        return None
    return float(sum(litellm.token_counter(model=model, text=result) for result in results))


def _cost_dimension_tags(
    standard_logging_payload: StandardLoggingPayload, router_fields: Mapping[str, object]
) -> tuple[str, ...]:
    """The dimensions LLM Obs breaks token and cost metrics down by, as span tags."""
    metadata: Final = _metadata_of(standard_logging_payload)
    dimensions: Final = (
        ("user", metadata.get("user_api_key_user_id")),
        ("key_alias", metadata.get("user_api_key_alias")),
        ("model_group", standard_logging_payload.get("model_group")),
        *((dimension, router_fields.get(dimension)) for dimension in _ROUTER_DIMENSIONS),
    )
    return tuple(
        f"{key}:{normalized}"
        for key, value in dimensions
        if value is not None and (normalized := normalize_datadog_tag_value(value)) != ""
    )


def _declared_cost_tags(span_tags: Sequence[str]) -> tuple[str, ...]:
    """Declare only cost dimensions carrying a value on this span."""
    present: Final = frozenset(key for tag in span_tags if (key := tag.partition(":")[0]) and tag.partition(":")[2])
    return tuple(dimension for dimension in _COST_DIMENSIONS if dimension in present)


def _reasoning_output_tokens(usage_object: Mapping[str, object] | None) -> float:
    """The provider's reasoning-token count, from either the chat or the responses spelling."""
    if usage_object is None:
        return 0.0
    return next(
        (
            float(reasoning_tokens)
            for details_field in ("completion_tokens_details", "output_tokens_details")
            if isinstance(
                reasoning_tokens := _mapping_field(usage_object, details_field).get("reasoning_tokens"), (int, float)
            )
            and not isinstance(reasoning_tokens, bool)
        ),
        0.0,
    )


def _mapping_field(source: Mapping[str, object], key: str) -> Mapping[str, object]:
    """The value at `key` when it is a mapping, else an empty one."""
    value: Final = source.get(key)
    return value if isinstance(value, dict) else _EMPTY_MAPPING


def _text_field(source: Mapping[str, object], key: str, default: str = "") -> str:
    return _safe_identifier(source.get(key, default))


def _content_blocks(message: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    content: Final = message.get("content")
    if not isinstance(content, list):
        return ()
    return tuple(block for block in content if isinstance(block, dict))


def _to_dd_arguments(raw_arguments: object) -> dict[str, object] | str:
    """
    Arguments as the object LLM Obs types them as, or the raw string when they are not one.

    Strings past the size bound ship unparsed: decoding multiplies memory on hostile compact
    JSON, and the raw string is what the intake receives either way.
    """
    if not isinstance(raw_arguments, str):
        return raw_arguments if isinstance(raw_arguments, dict) else str(raw_arguments)
    if len(raw_arguments) > _MAX_PARSED_TOOL_ARGUMENT_CHARS:
        return raw_arguments
    try:
        return _JSON_OBJECT.validate_python(safe_json_loads(raw_arguments))
    except ValidationError:
        return raw_arguments


def _to_dd_tool_calls(message: Mapping[str, object]) -> tuple[ToolCall, ...]:
    """
    The tool calls a message carries, in LLM Obs' ToolCall schema, from either dialect.

    OpenAI puts them in `tool_calls` with the callee nested under `function` and `arguments`
    serialized; Anthropic puts them in `content` as `tool_use` blocks with `input` already an
    object. LLM Obs reads `name` / `arguments` / `tool_id` either way.
    """
    raw_tool_calls: Final = message.get("tool_calls")
    openai_calls: Final = tuple(
        ToolCall(
            name=_text_field(function, "name"),
            arguments=_to_dd_arguments(function.get("arguments", "")),
            tool_id=_text_field(tool_call, "id"),
            type=_text_field(tool_call, "type", "function"),
        )
        for tool_call in (
            *anthropic_server_tool_call_params(message),
            *(raw_tool_calls if isinstance(raw_tool_calls, list) else ()),
        )
        if isinstance(tool_call, dict)
        for function in [_mapping_field(tool_call, "function")]
    )
    anthropic_calls: Final = tuple(
        ToolCall(
            name=_text_field(block, "name"),
            arguments=_to_dd_arguments(block.get("input") or {}),
            tool_id=_text_field(block, "id"),
            type="tool_use",
        )
        for block in _content_blocks(message)
        if block.get("type") == "tool_use"
    )
    return openai_calls + anthropic_calls


def _to_dd_tool_results(message: Mapping[str, object], tool_call_names: Mapping[str, str]) -> tuple[ToolResult, ...]:
    """
    The tool results a message carries, linked back to the call each answers.

    OpenAI models a result as a whole `role: "tool"` message keyed by `tool_call_id`;
    Anthropic nests `tool_result` blocks inside a user message, keyed by `tool_use_id`.
    """

    def to_result(tool_id: str, result: object) -> ToolResult:
        return ToolResult(
            name=tool_call_names.get(tool_id, ""),
            result=result if isinstance(result, str) else safe_dumps(result),
            tool_id=tool_id,
            type="function",
        )

    if message.get("role") == "tool":
        return (to_result(str(message.get("tool_call_id", "")), message.get("content") or ""),)
    return tuple(
        to_result(str(block.get("tool_use_id", "")), block.get("content") or "")
        for block in _content_blocks(message)
        if block.get("type") == "tool_result"
    )


def _tool_call_names_by_id(messages: Sequence[object]) -> Mapping[str, str]:
    """Ids to tool names for result linking; reads names structurally and parses nothing."""
    openai_pairs: Final = tuple(
        (tool_call.get("id"), function.get("name", ""))
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("tool_calls"), list)
        for tool_call in message["tool_calls"]
        if isinstance(tool_call, dict)
        for function in [_mapping_field(tool_call, "function")]
    )
    anthropic_pairs: Final = tuple(
        (block.get("id"), block.get("name", ""))
        for message in messages
        if isinstance(message, dict)
        for block in _content_blocks(message)
        if block.get("type") == "tool_use"
    )
    return MappingProxyType({str(tool_id): str(name) for tool_id, name in openai_pairs + anthropic_pairs if tool_id})


def _to_dd_message(message: object, tool_call_names: Mapping[str, str]) -> Message:
    """
    Map one chat message onto LLM Obs' Message schema, adding fields and never destroying content.

    Content collapses to its text only when it has text; a content list with none (tool blocks,
    images) rides along unchanged so nothing the caller logged is lost. Tool calls and results
    move into the fields the LLM Obs Tools panel reads, from both the OpenAI and Anthropic shapes.
    """
    if not isinstance(message, dict):
        converted: Final = handle_any_messages_to_chat_completion_str_messages_conversion(message)
        return converted[0] if converted else _EMPTY_MESSAGE

    text: Final = convert_content_list_to_str(message)  # pyright: ignore[reportArgumentType]  # caller-supplied dict
    original_content: Final = message.get("content")
    content: Final = (
        text if text or not isinstance(original_content, list) or not original_content else original_content
    )
    reasoning: Final = message.get("reasoning_content")
    tool_calls: Final = _to_dd_tool_calls(message)
    tool_results: Final = _to_dd_tool_results(message, tool_call_names)
    dd_message: Final[Message] = {
        "role": message.get("role", ""),
        "content": content,
        **({"reasoning_content": reasoning} if reasoning is not None else {}),
        **({"tool_calls": tool_calls} if tool_calls else {}),
        **({"tool_results": tool_results} if tool_results else {}),
    }
    return dd_message


def _to_dd_messages(messages: object) -> tuple[Message, ...]:
    """Map a whole conversation, resolving each tool result against the calls that precede it."""
    if messages is None:
        return ()
    if not isinstance(messages, list):
        return tuple(handle_any_messages_to_chat_completion_str_messages_conversion(messages))
    tool_call_names: Final = _tool_call_names_by_id(messages)
    return tuple(_to_dd_message(message, tool_call_names) for message in messages)


def _to_dd_tool_definition(entry: Mapping[str, object]) -> ToolDefinition | None:
    function: Final = entry.get("function")
    declared: Final[Mapping[str, object]] = function if isinstance(function, dict) else entry
    name: Final = _text_field(declared, "name")
    if not name:
        return None
    schema: Final = declared.get("parameters") or declared.get("input_schema")
    description: Final = _text_field(declared, "description")
    if not isinstance(schema, dict):
        return ToolDefinition(name=name, description=description)
    return ToolDefinition(name=name, description=description, schema=schema)


def _to_dd_tool_definitions(model_parameters: object) -> tuple[ToolDefinition, ...]:
    """
    Map the request's declared tools onto LLM Obs' ToolDefinition schema.

    Handles the wrapped chat-completions shape and the bare shape the Anthropic and
    Responses surfaces use, since both reach this logger through `model_parameters`.
    """
    if not isinstance(model_parameters, dict):
        return ()
    raw_tools: Final = model_parameters.get("tools") or model_parameters.get("functions")
    if not isinstance(raw_tools, list):
        return ()
    return tuple(
        definition
        for entry in raw_tools
        if isinstance(entry, dict)
        if (definition := _to_dd_tool_definition(entry)) is not None
    )


_SYNC_INTAKE_TIMEOUT_SECONDS: Final = 5.0
_MAX_REMEMBERED_CALLS: Final = 10_000


class _RememberedCalls:
    def __init__(self) -> None:
        self._call_ids: Final[dict[str, None]] = {}  # mutable-ok: bounded dedupe memory

    def remember(self, call_id: str) -> None:
        self._call_ids[call_id] = None
        if len(self._call_ids) > _MAX_REMEMBERED_CALLS:
            del self._call_ids[next(iter(self._call_ids))]

    def forget(self, call_id: str) -> bool:
        """True when the call was remembered."""
        return self._call_ids.pop(call_id, "absent") is None


class DataDogLLMObsLogger(CustomBatchLogger):
    def __init__(self, **kwargs):
        try:
            verbose_logger.debug("DataDogLLMObs: Initializing logger")

            self.is_mock_mode = should_use_datadog_mock()

            if self.is_mock_mode:
                create_mock_datadog_client()
                verbose_logger.debug("[DATADOG MOCK] DataDogLLMObs logger initialized in mock mode")

            # Configure DataDog endpoint (Agent or Direct API)
            # Use LITELLM_DD_AGENT_HOST to avoid conflicts with ddtrace's DD_AGENT_HOST
            # Check for agent mode FIRST - agent mode doesn't require DD_API_KEY or DD_SITE
            dd_agent_host: Final = os.getenv("LITELLM_DD_AGENT_HOST")

            self.async_client = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
            self.DD_API_KEY = os.getenv("DD_API_KEY")

            if dd_agent_host:
                self._configure_dd_agent(dd_agent_host=dd_agent_host)
            else:
                # Only require DD_API_KEY and DD_SITE for direct API mode
                if os.getenv("DD_API_KEY", None) is None:
                    raise Exception("DD_API_KEY is not set, set 'DD_API_KEY=<>'")
                if os.getenv("DD_SITE", None) is None:
                    raise Exception("DD_SITE is not set, set 'DD_SITE=<>', example sit = `us5.datadoghq.com`")
                self._configure_dd_direct_api()

            # Optional override for testing
            dd_base_url: Final = get_datadog_base_url_from_env()
            if dd_base_url:
                self.intake_url = f"{dd_base_url}/api/intake/llm-obs/v1/trace/spans"

            self.sync_client = get_httpx_client()
            self.flush_lock = asyncio.Lock()
            self.log_queue: list[LLMObsPayload] = []
            self._periodic_flush_task: asyncio.Task[None] | None = None
            self._periodic_flush_tasks: Final = weakref.WeakSet[asyncio.Task[None]]()
            self._periodic_flush_guard: Final = threading.Lock()
            self._periodic_flush_turn: Final = threading.Lock()
            self._logging_loops: Final = weakref.WeakSet[asyncio.AbstractEventLoop]()
            self._async_queued_sync_calls: Final = _RememberedCalls()
            self._sync_sent_calls: Final = _RememberedCalls()

            #########################################################
            # Handle datadog_llm_observability_params set as litellm.datadog_llm_observability_params
            #########################################################
            dict_datadog_llm_obs_params: Final = self._get_datadog_llm_obs_params()
            kwargs.update(dict_datadog_llm_obs_params)
            CustomBatchLogger.__init__(self, **kwargs, flush_lock=self.flush_lock)
            self._effective_config_key: Final[tuple[object, ...]] = self._current_config_key(
                turn_off_message_logging=bool(self.turn_off_message_logging),
                message_logging=self.message_logging is True,
            )
            self._ensure_periodic_flush()
        except Exception as e:
            verbose_logger.exception("DataDogLLMObs: Error initializing - %s", e)
            raise e

    def _configure_dd_agent(self, dd_agent_host: str):
        """
        Configure the Datadog logger to send traces to the Agent.
        """
        # When using the Agent, LLM Observability Intake does NOT require the API Key
        # Reference: https://docs.datadoghq.com/llm_observability/setup/sdk/#agent-setup

        # Use specific port for LLM Obs (Trace Agent) to avoid conflict with Logs Agent (10518)
        agent_port: Final = os.getenv("LITELLM_DD_LLM_OBS_PORT", "8126")
        self.DD_SITE = "localhost"  # Not used for URL construction in agent mode
        self.intake_url = f"http://{dd_agent_host}:{agent_port}/api/intake/llm-obs/v1/trace/spans"
        verbose_logger.debug("DataDogLLMObs: Using DD Agent at %s", self.intake_url)

    def _configure_dd_direct_api(self):
        """
        Configure the Datadog logger to send traces directly to the Datadog API.
        """
        if not self.DD_API_KEY:
            raise Exception("DD_API_KEY is not set, set 'DD_API_KEY=<>'")

        self.DD_SITE = os.getenv("DD_SITE")
        if not self.DD_SITE:
            raise Exception("DD_SITE is not set, set 'DD_SITE=<>', example site = `us5.datadoghq.com`")

        self.intake_url = f"https://api.{self.DD_SITE}/api/intake/llm-obs/v1/trace/spans"

    def _get_datadog_llm_obs_params(self) -> Mapping[str, object]:
        """
        Get the datadog_llm_observability_params from litellm.datadog_llm_observability_params

        These are params specific to initializing the DataDogLLMObsLogger e.g. turn_off_message_logging
        """
        dict_datadog_llm_obs_params: dict[str, object] = {}
        if litellm.datadog_llm_observability_params is not None:
            if isinstance(litellm.datadog_llm_observability_params, DatadogLLMObsInitParams):
                dict_datadog_llm_obs_params = litellm.datadog_llm_observability_params.model_dump(exclude_unset=True)
            elif isinstance(litellm.datadog_llm_observability_params, dict):
                # only allow params that are of DatadogLLMObsInitParams
                dict_datadog_llm_obs_params = DatadogLLMObsInitParams(
                    **litellm.datadog_llm_observability_params
                ).model_dump(exclude_unset=True)
        return dict_datadog_llm_obs_params

    def _current_config_key(
        self,
        *,
        turn_off_message_logging: bool | None = None,
        message_logging: bool | None = None,
    ) -> tuple[object, ...]:
        dd_agent_host: Final = os.getenv("LITELLM_DD_AGENT_HOST")
        raw_params: Final = self._get_datadog_llm_obs_params()
        effective_turn_off: Final = (
            bool(raw_params.get("turn_off_message_logging", False))
            if turn_off_message_logging is None
            else turn_off_message_logging
        )
        effective_msg_logging: Final = (
            raw_params.get("message_logging", True) is True if message_logging is None else message_logging
        )
        extra_params: Final = tuple(
            sorted((k, v) for k, v in raw_params.items() if k not in {"turn_off_message_logging", "message_logging"})
        )
        return (
            should_use_datadog_mock(),
            dd_agent_host,
            os.getenv("LITELLM_DD_LLM_OBS_PORT", "8126") if dd_agent_host else None,
            os.getenv("DD_API_KEY"),
            None if dd_agent_host else os.getenv("DD_SITE"),
            get_datadog_base_url_from_env(),
            effective_turn_off,
            effective_msg_logging,
            extra_params,
        )

    def matches_current_config(self) -> bool:
        """Return True when this cached logger matches the active Datadog LLM Obs configuration."""
        try:
            return getattr(self, "_effective_config_key", None) == self._current_config_key()
        except ValidationError:
            return False

    def retire(self) -> None:
        """Cancel the background periodic flush task when retiring a replaced logger."""
        task: Final[asyncio.Task[None] | None] = getattr(self, "_periodic_flush_task", None)
        if task is not None:
            task.cancel()
            self._periodic_flush_task = None
    def _ensure_periodic_flush(self) -> None:
        try:
            loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            return
        with self._periodic_flush_guard:
            with contextlib.suppress(TypeError):
                self._logging_loops.add(loop)
            # A paused loop keeps its own timer, so a loop that runs only during its own calls still sends on resume
            if any(timer.get_loop() is loop and not timer.done() for timer in tuple(self._periodic_flush_tasks)):
                return
            task: Final = self._periodic_flush_task
            if task is not None and not task.done() and task.get_loop().is_running():
                return
            self._periodic_flush_task = loop.create_task(self._periodic_flush_until_this_loop_ends())
            self._periodic_flush_tasks.add(self._periodic_flush_task)

    async def _periodic_flush_until_this_loop_ends(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.flush_interval)
                await self._flush_unless_another_loop_is_sending()
        except asyncio.CancelledError:
            # Only a cancelled timer hands over. The garbage collector closing a timer whose loop is gone runs on
            # whichever thread is allocating, which may already hold the guard
            self._hand_periodic_flush_to_another_loop()
            raise

    async def _flush_unless_another_loop_is_sending(self) -> None:
        # flush_lock is an asyncio lock, which cannot wait across event loops, so only one loop's timer sends at a time
        if not self._periodic_flush_turn.acquire(blocking=False):
            return
        try:
            await self.flush_queue()
        finally:
            self._periodic_flush_turn.release()

    def _hand_periodic_flush_to_another_loop(self) -> None:
        try:
            ending_task: Final = asyncio.current_task()
            ending_loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            return
        with self._periodic_flush_guard:
            if self._periodic_flush_task is not ending_task:
                return
            self._periodic_flush_task = None
            for other in tuple(self._logging_loops):
                if other is ending_loop or not other.is_running():
                    continue
                with contextlib.suppress(RuntimeError):
                    _ = other.call_soon_threadsafe(self._ensure_periodic_flush)
                    return

    def _intake_request(self, spans: Sequence[LLMObsPayload]) -> tuple[str, Mapping[str, str]]:
        body: Final = safe_dumps(
            {
                "data": DDIntakePayload(
                    type="span",
                    attributes=DDSpanAttributes(
                        ml_app=get_datadog_service(),
                        # Datadog copies batch tags onto every span, and each span already carries DD_TAGS
                        tags=get_datadog_tags(include_dd_tags=False),
                        spans=list(spans),
                    ),
                ),
            }
        )
        api_key_header: Final = {"DD-API-KEY": self.DD_API_KEY} if self.DD_API_KEY else {}
        return body, {"Content-Type": "application/json", **api_key_header}

    def _log_sync_event(
        self,
        kwargs: dict[str, object],  # mutable-ok: create_llm_obs_payload takes the callback kwargs dict
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        from litellm.litellm_core_utils.litellm_logging import Logging

        if not Logging.is_sync_litellm_request(_mapping_field(kwargs, "litellm_params")):
            return
        span: Final = self.create_llm_obs_payload(  # pyright: ignore[reportUnknownMemberType]  # bare dict param
            self.redact_standard_logging_payload_from_model_call_details(kwargs), start_time, end_time
        )
        call_id: Final = str(kwargs.get("litellm_call_id"))
        if self._async_queued_sync_calls.forget(call_id):
            return
        self._sync_sent_calls.remember(call_id)
        if self._runs_on_event_loop():
            self._ensure_periodic_flush()
            self.log_queue.append(span)
        elif not self._hand_off_sync_span(span):
            self._send_sync_span(span)

    @staticmethod
    def _runs_on_event_loop() -> bool:
        """True where a blocking send would stall every other request, as in a proxy logging a failed MCP tool call."""
        try:
            _ = asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    def _hand_off_sync_span(self, span: LLMObsPayload) -> bool:
        # The executor refuses work when its backlog is full or a script is exiting right after its call
        try:
            return not executor.submit(self._send_sync_span, span).cancelled()
        except RuntimeError:
            return False

    def _send_sync_span(self, span: LLMObsPayload) -> None:
        try:
            body, headers = self._intake_request((span,))
            response: Final = self.sync_client.post(  # pyright: ignore[reportUnknownMemberType]  # bare dict params
                url=self.intake_url, content=body, headers=dict(headers), timeout=_SYNC_INTAKE_TIMEOUT_SECONDS
            )
            if response.status_code != 202:
                verbose_logger.error(
                    "DataDogLLMObs: Unexpected response - status_code: %s, text: %s",
                    response.status_code,
                    response.text,
                )
        except httpx.HTTPStatusError as e:
            verbose_logger.exception("DataDogLLMObs: Error sending sync event - %s", e.response.text)
        except Exception as e:
            verbose_logger.exception("DataDogLLMObs: Error sending sync event - %s", e)

    def log_success_event(
        self,
        kwargs: dict[str, object],  # mutable-ok: the CustomLogger hook receives the callback kwargs dict
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        self._log_sync_event(kwargs, start_time, end_time)

    def log_failure_event(
        self,
        kwargs: dict[str, object],  # mutable-ok: the CustomLogger hook receives the callback kwargs dict
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        self._log_sync_event(kwargs, start_time, end_time)

    def _queues_async_span(self, kwargs: Mapping[str, object]) -> bool:
        """False when the sync hook already sent this call's span, as it does first for a failed MCP tool call."""
        from litellm.litellm_core_utils.litellm_logging import Logging

        if not Logging.is_sync_litellm_request(_mapping_field(kwargs, "litellm_params")):
            return True
        call_id: Final = str(kwargs.get("litellm_call_id"))
        if self._sync_sent_calls.forget(call_id):
            return False
        self._async_queued_sync_calls.remember(call_id)
        return True

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ):
        try:
            self._ensure_periodic_flush()
            verbose_logger.debug("DataDogLLMObs: Logging success event for model %s", kwargs.get("model", "unknown"))
            payload: Final = self.create_llm_obs_payload(kwargs, start_time, end_time)
            if not self._queues_async_span(kwargs):
                return
            verbose_logger.debug("DataDogLLMObs: Payload: %s", payload)
            self.log_queue.append(payload)

            if len(self.log_queue) >= self.batch_size:
                await self.async_send_batch()
        except Exception as e:
            verbose_logger.exception("DataDogLLMObs: Error logging success event - %s", e)

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ):
        try:
            self._ensure_periodic_flush()
            verbose_logger.debug("DataDogLLMObs: Logging failure event for model %s", kwargs.get("model", "unknown"))
            payload: Final = self.create_llm_obs_payload(kwargs, start_time, end_time)
            if not self._queues_async_span(kwargs):
                return
            verbose_logger.debug("DataDogLLMObs: Payload: %s", payload)
            self.log_queue.append(payload)

            if len(self.log_queue) >= self.batch_size:
                await self.async_send_batch()
        except Exception as e:
            verbose_logger.exception("DataDogLLMObs: Error logging failure event - %s", e)

    async def async_send_batch(self):
        try:
            if not self.log_queue:
                return

            verbose_logger.debug("DataDogLLMObs: Flushing %s events", len(self.log_queue))

            if self.is_mock_mode:
                verbose_logger.debug("[DATADOG MOCK] Mock mode enabled - API calls will be intercepted")

            json_payload, headers = self._intake_request(self.log_queue)
            verbose_logger.debug("payload %s", json_payload)

            response: Final = await self.async_client.post(
                url=self.intake_url,
                content=json_payload,
                headers=headers,
            )

            if response.status_code != 202:
                raise Exception(
                    f"DataDogLLMObs: Unexpected response - status_code: {response.status_code}, text: {response.text}"
                )

            if self.is_mock_mode:
                verbose_logger.debug("[DATADOG MOCK] Batch of %s events successfully mocked", len(self.log_queue))
            else:
                verbose_logger.debug("DataDogLLMObs: Successfully sent batch - status_code: %s", response.status_code)
            self.log_queue.clear()
        except httpx.HTTPStatusError as e:
            verbose_logger.exception("DataDogLLMObs: Error sending batch - %s", e.response.text)
        except Exception as e:
            verbose_logger.exception("DataDogLLMObs: Error sending batch - %s", e)

    def create_llm_obs_payload(self, kwargs: dict, start_time: datetime, end_time: datetime) -> LLMObsPayload:
        standard_logging_payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object")
        if standard_logging_payload is None:
            raise Exception("DataDogLLMObs: standard_logging_object is not set")

        litellm_params: Final = as_str_mapping(kwargs.get("litellm_params")) or _EMPTY_MAPPING
        raw_metadata: Final = litellm_params.get("metadata")
        metadata: Final = raw_metadata if isinstance(raw_metadata, dict) else {}
        redact_payload: Final = self._payload_logging_is_off(kwargs)

        input_messages: Final = _to_dd_messages(standard_logging_payload.get("messages"))
        output_messages: Final = self._get_response_messages(
            standard_logging_payload=standard_logging_payload,
            call_type=standard_logging_payload.get("call_type"),
        )
        tool_output_tokens: Final = _tool_output_tokens(input_messages, standard_logging_payload.get("model") or "")
        input_meta: Final = InputMeta(messages=_redact_messages(input_messages) if redact_payload else input_messages)
        output_meta: Final = OutputMeta(
            messages=_redact_messages(output_messages) if redact_payload else output_messages
        )

        error_info: Final = self._assemble_error_info(standard_logging_payload)

        raw_parent_id: Final = metadata.get("parent_id")
        metadata_parent_id: Final[str | None] = f"{raw_parent_id}" if raw_parent_id else None

        tool_definitions: Final = (
            () if redact_payload else _to_dd_tool_definitions(standard_logging_payload.get("model_parameters"))
        )
        span_kind: Final = self._get_datadog_span_kind(standard_logging_payload.get("call_type"), metadata_parent_id)
        router_fields: Final = _router_span_fields(standard_logging_payload, redact_prompt_text=redact_payload)
        span_tags: Final = get_datadog_tags(
            standard_logging_object=standard_logging_payload,
            extra_tags=_cost_dimension_tags(standard_logging_payload, router_fields),
        )
        payload_metadata: Final = self._get_dd_llm_obs_payload_metadata(
            standard_logging_payload,
            router_fields=router_fields,
            cost_tags=_declared_cost_tags(span_tags),
            redact_prompt_text=redact_payload,
        )

        meta: Final[Meta] = {
            "kind": span_kind,
            "input": input_meta,
            "output": output_meta,
            "metadata": payload_metadata,
            "error": error_info,
            **({"tool_definitions": tool_definitions} if tool_definitions else {}),
        }

        metrics: Final = self._assemble_metrics(standard_logging_payload, tool_output_tokens)
        session_id: Final = get_sent_session_id(litellm_params)

        payload: Final[LLMObsPayload] = LLMObsPayload(
            parent_id=metadata_parent_id if metadata_parent_id else "undefined",
            trace_id=standard_logging_payload.get("trace_id", str(uuid.uuid4())),
            span_id=metadata.get("span_id", str(uuid.uuid4())),
            name=metadata.get("name", "litellm_llm_call"),
            meta=meta,
            start_ns=int(start_time.timestamp() * 1e9),
            duration=int((end_time - start_time).total_seconds() * 1e9),
            metrics=metrics,
            status="error" if error_info else "ok",
            tags=span_tags,
            **({"session_id": session_id} if session_id else {}),
        )

        apm_trace_id: Final = self._get_apm_trace_id()
        if apm_trace_id is not None:
            payload["apm_id"] = apm_trace_id

        return payload

    def _get_apm_trace_id(self) -> str | None:
        """Retrieve the current APM trace ID if available."""
        try:
            current_span_fn: Final = getattr(tracer, "current_span", None)
            if callable(current_span_fn):
                current_span: Final = current_span_fn()
                if current_span is not None:
                    trace_id: Final[object] = getattr(current_span, "trace_id", None)
                    if trace_id is not None:
                        return str(trace_id)
        except Exception:
            pass
        return None

    def _assemble_error_info(self, standard_logging_payload: StandardLoggingPayload) -> DDLLMObsError | None:
        """
        Assemble error information for failure cases according to DD LLM Obs API spec
        """
        # Handle error information for failure cases according to DD LLM Obs API spec
        error_info: DDLLMObsError | None = None

        if standard_logging_payload.get("status") == "failure":
            # Try to get structured error information first
            error_information: Final[StandardLoggingPayloadErrorInformation | None] = standard_logging_payload.get(
                "error_information"
            )

            if error_information:
                error_info = DDLLMObsError(
                    message=error_information.get("error_message")
                    or standard_logging_payload.get("error_str")
                    or "Unknown error",
                    type=error_information.get("error_class"),
                    stack=error_information.get("traceback"),
                )
        return error_info

    def redacts_messages_itself(self) -> bool:
        return True

    def _payload_logging_is_off(self, kwargs: Mapping[str, object]) -> bool:
        return (
            bool(self.turn_off_message_logging)
            or self.message_logging is not True
            or should_redact_message_logging(dict(kwargs))
        )

    def _assemble_metrics(
        self, standard_logging_payload: StandardLoggingPayload, tool_output_tokens: float | None
    ) -> LLMMetrics:
        """
        Build the span metrics, including the prompt-cache counts LLM Obs charts cache savings from.

        Cache counts resolve through the same owners the savings dashboard uses, so every provider
        spelling is covered, and `non_cached_input_tokens` subtracts BOTH cache categories because
        litellm's normalized prompt count includes both (the invariant the cost calculator's custom
        pricing helper documents). A zero residual on a fully cached request is real data and is
        emitted; a zero read or write count is absence and is not.
        """
        prompt_tokens: Final = float(standard_logging_payload.get("prompt_tokens", 0))
        completion_tokens: Final = float(standard_logging_payload.get("completion_tokens", 0))
        total_tokens: Final = float(standard_logging_payload.get("total_tokens", 0))
        total_cost: Final = float(standard_logging_payload.get("response_cost", 0))
        time_to_first_token: Final = self._get_time_to_first_token_seconds(standard_logging_payload)

        raw_usage: Final = _metadata_of(standard_logging_payload).get("usage_object")
        usage_object: Final = raw_usage if isinstance(raw_usage, dict) else None
        cache_read: Final = float(extract_cache_read_tokens(usage_object))
        cache_write: Final = float(extract_cache_creation_tokens(usage_object))
        reasoning_output_tokens: Final = _reasoning_output_tokens(usage_object)

        metrics: Final[LLMMetrics] = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "total_cost": total_cost,
            "time_to_first_token": time_to_first_token,
            **(
                {
                    **({"cache_read_input_tokens": cache_read} if cache_read else {}),
                    **({"cache_write_input_tokens": cache_write} if cache_write else {}),
                    "non_cached_input_tokens": max(prompt_tokens - cache_read - cache_write, 0.0),
                }
                if cache_read or cache_write
                else {}
            ),
            **({"reasoning_output_tokens": reasoning_output_tokens} if reasoning_output_tokens else {}),
            **({"tool_output_tokens": tool_output_tokens} if tool_output_tokens is not None else {}),
        }
        return metrics

    def _get_time_to_first_token_seconds(self, standard_logging_payload: StandardLoggingPayload) -> float:
        """
        Get the time to first token in seconds

        CompletionStartTime - StartTime = Time to first token

        For non streaming calls, CompletionStartTime is time we get the response back
        """
        start_time: Final[float | None] = standard_logging_payload.get("startTime")
        completion_start_time: Final[float | None] = standard_logging_payload.get("completionStartTime")
        end_time: Final[float | None] = standard_logging_payload.get("endTime")

        if completion_start_time is not None and start_time is not None:
            return completion_start_time - start_time
        elif end_time is not None and start_time is not None:
            return end_time - start_time
        else:
            return 0.0

    def _get_response_messages(
        self, standard_logging_payload: StandardLoggingPayload, call_type: str | None
    ) -> tuple[Message, ...]:
        """
        Get the messages from the response object

        for now this handles logging /chat/completions responses
        """

        if answers := _decision_answers(standard_logging_payload):
            return (Message(role="assistant", content=safe_dumps(answers)),)

        response_obj = standard_logging_payload.get("response")
        if response_obj is None:
            return ()

        # edge case: handle response_obj is a string representation of a dict
        if isinstance(response_obj, str):
            try:
                import ast

                response_obj = _DECODED_RESPONSE.validate_python(ast.literal_eval(response_obj))
            except (ValueError, SyntaxError):
                try:
                    # fallback to json parsing
                    response_obj = _DECODED_RESPONSE.validate_python(json.loads(str(response_obj)))
                except json.JSONDecodeError:
                    return ()

        if call_type in [
            CallTypes.completion.value,
            CallTypes.acompletion.value,
            CallTypes.text_completion.value,
            CallTypes.atext_completion.value,
            CallTypes.generate_content.value,
            CallTypes.agenerate_content.value,
            CallTypes.generate_content_stream.value,
            CallTypes.agenerate_content_stream.value,
            CallTypes.anthropic_messages.value,
        ]:
            try:
                # Safely extract message from response_obj, handle failure cases
                match parse_logged_response(response_obj):
                    case LoggedChatResponse(choices=(LoggedChoice(message=message, extra=extra), *_)):
                        if message is not None:
                            return _to_dd_messages([message])
                        return _to_dd_messages([extra["message"]]) if "message" in extra else ()
                    case (
                        LoggedChatResponse()
                        | LoggedEmbeddingResponse()
                        | LoggedImageResponse()
                        | LoggedRerankResponse()
                        | LoggedTextResponse()
                        | LoggedItemsResponse()
                        | LoggedOtherResponse()
                        | None
                    ):
                        return ()
            except (KeyError, IndexError, TypeError):
                # In case of any error accessing the response structure, return empty list
                return ()
        return ()

    def _get_datadog_span_kind(
        self, call_type: str | None, parent_id: str | None = None
    ) -> Literal["llm", "tool", "task", "embedding", "retrieval"]:
        """
        Map liteLLM call_type to appropriate DataDog LLM Observability span kind.

        Available DataDog span kinds: "llm", "tool", "task", "embedding", "retrieval"
        see: https://docs.datadoghq.com/ja/llm_observability/terms/
        """
        # Non llm/workflow/agent kinds cannot be root spans, so fallback to "llm" when parent metadata is missing
        if call_type is None or parent_id is None:
            return "llm"

        # Embedding operations
        if call_type in [CallTypes.embedding.value, CallTypes.aembedding.value]:
            return "embedding"

        # LLM completion operations
        if call_type in [
            CallTypes.completion.value,
            CallTypes.acompletion.value,
            CallTypes.text_completion.value,
            CallTypes.atext_completion.value,
            CallTypes.generate_content.value,
            CallTypes.agenerate_content.value,
            CallTypes.generate_content_stream.value,
            CallTypes.agenerate_content_stream.value,
            CallTypes.anthropic_messages.value,
            CallTypes.responses.value,
            CallTypes.aresponses.value,
        ]:
            return "llm"

        # Tool operations
        if call_type in [CallTypes.call_mcp_tool.value]:
            return "tool"

        # Retrieval operations
        if call_type in [
            CallTypes.afile_retrieve.value,
            CallTypes.file_retrieve.value,
            CallTypes.afile_list.value,
            CallTypes.file_list.value,
            CallTypes.afile_content.value,
            CallTypes.file_content.value,
            CallTypes.retrieve_batch.value,
            CallTypes.aretrieve_batch.value,
            CallTypes.retrieve_fine_tuning_job.value,
            CallTypes.aretrieve_fine_tuning_job.value,
            CallTypes.alist_input_items.value,
        ]:
            return "retrieval"

        # Task operations (batch, fine-tuning, file operations, etc.)
        if call_type in [
            CallTypes.create_batch.value,
            CallTypes.acreate_batch.value,
            CallTypes.create_fine_tuning_job.value,
            CallTypes.acreate_fine_tuning_job.value,
            CallTypes.cancel_fine_tuning_job.value,
            CallTypes.acancel_fine_tuning_job.value,
            CallTypes.list_fine_tuning_jobs.value,
            CallTypes.alist_fine_tuning_jobs.value,
            CallTypes.file_delete.value,
            CallTypes.afile_delete.value,
            CallTypes.create_file.value,
            CallTypes.acreate_file.value,
            CallTypes.image_generation.value,
            CallTypes.aimage_generation.value,
            CallTypes.image_edit.value,
            CallTypes.aimage_edit.value,
            CallTypes.moderation.value,
            CallTypes.amoderation.value,
            CallTypes.transcription.value,
            CallTypes.atranscription.value,
            CallTypes.speech.value,
            CallTypes.aspeech.value,
            CallTypes.rerank.value,
            CallTypes.arerank.value,
        ]:
            return "task"

        # Default fallback for unknown or passthrough operations
        return "llm"

    def _get_dd_llm_obs_payload_metadata(
        self,
        standard_logging_payload: StandardLoggingPayload,
        router_fields: Mapping[str, object] | None = None,
        cost_tags: Sequence[str] = (),
        redact_prompt_text: bool = False,
    ) -> Mapping[str, object]:
        """
        Fields to track in DD LLM Observability metadata from litellm standard logging payload
        """
        raw_metadata: Final = _metadata_of(standard_logging_payload)
        standard_logging_metadata: Final = (
            _metadata_without_prompt_carriers(raw_metadata) if redact_prompt_text else raw_metadata
        )
        decision_confidence: Final = (
            _EMPTY_MAPPING if redact_prompt_text else _decision_confidence(standard_logging_payload)
        )
        return {
            "model_name": standard_logging_payload.get("model", "unknown"),
            "model_provider": standard_logging_payload.get("custom_llm_provider", "unknown"),
            "id": standard_logging_payload.get("id", "unknown"),
            "trace_id": standard_logging_payload.get("trace_id", "unknown"),
            "cache_hit": standard_logging_payload.get("cache_hit", "unknown"),
            "cache_key": standard_logging_payload.get("cache_key", "unknown"),
            "saved_cache_cost": standard_logging_payload.get("saved_cache_cost", 0),
            "guardrail_information": (
                _guardrail_information_without_prompt_carriers(standard_logging_payload.get("guardrail_information"))
                if redact_prompt_text
                else standard_logging_payload.get("guardrail_information", None)
            ),
            "is_streamed_request": self._get_stream_value_from_payload(standard_logging_payload),
            "latency_metrics": dict(self._get_latency_metrics(standard_logging_payload)),
            "spend_metrics": dict(self._get_spend_metrics(standard_logging_payload)),
            **standard_logging_metadata,
            **(router_fields or _EMPTY_MAPPING),
            **({"decision_confidence": decision_confidence} if decision_confidence else _EMPTY_MAPPING),
            **(
                {"_dd": {**_mapping_field(standard_logging_metadata, "_dd"), "cost_tags": list(cost_tags)}}
                if cost_tags
                else _EMPTY_MAPPING
            ),
        }

    def _get_latency_metrics(self, standard_logging_payload: StandardLoggingPayload) -> DDLLMObsLatencyMetrics:
        """
        Get the latency metrics from the standard logging payload
        """
        latency_metrics: Final[DDLLMObsLatencyMetrics] = DDLLMObsLatencyMetrics()
        # Add latency metrics to metadata
        # Time to first token (convert from seconds to milliseconds for consistency)
        time_to_first_token_seconds: Final = self._get_time_to_first_token_seconds(standard_logging_payload)
        if time_to_first_token_seconds > 0:
            latency_metrics["time_to_first_token_ms"] = time_to_first_token_seconds * 1000

        # LiteLLM overhead time
        hidden_params: Final = standard_logging_payload.get("hidden_params", {})
        litellm_overhead_ms: Final = hidden_params.get("litellm_overhead_time_ms")
        if litellm_overhead_ms is not None:
            latency_metrics["litellm_overhead_time_ms"] = litellm_overhead_ms

        # Guardrail overhead latency
        guardrail_info: Final = _guardrail_entries(standard_logging_payload.get("guardrail_information"))
        if guardrail_info:
            total_duration = 0.0
            for info in guardrail_info:
                _guardrail_duration_seconds = info.get("duration")
                if isinstance(_guardrail_duration_seconds, (int, float, str)):
                    total_duration += float(_guardrail_duration_seconds)

            if total_duration > 0:
                # Convert from seconds to milliseconds for consistency
                latency_metrics["guardrail_overhead_time_ms"] = total_duration * 1000

        return latency_metrics

    def _get_stream_value_from_payload(self, standard_logging_payload: StandardLoggingPayload) -> bool:
        """
        Extract the stream value from standard logging payload.

        The stream field in StandardLoggingPayload is only set to True for completed streaming responses.
        For non-streaming requests, it's None. The original stream parameter is in model_parameters.

        Returns:
            bool: True if this was a streaming request, False otherwise
        """
        # Check top-level stream field first (only True for completed streaming)
        stream_value = standard_logging_payload.get("stream")
        if stream_value is True:
            return True

        # Fallback to model_parameters.stream for original request parameters
        model_params: Final = as_str_mapping(standard_logging_payload.get("model_parameters", {}))
        if model_params is not None:
            stream_value = model_params.get("stream")
            if stream_value is True:
                return True

        # Default to False for non-streaming requests
        return False

    def _get_spend_metrics(self, standard_logging_payload: StandardLoggingPayload) -> DDLLMObsSpendMetrics:
        """
        Get the spend metrics from the standard logging payload
        """
        spend_metrics: Final[DDLLMObsSpendMetrics] = DDLLMObsSpendMetrics()

        # send response cost
        spend_metrics["response_cost"] = standard_logging_payload.get("response_cost", 0.0)

        # Get budget information from metadata
        metadata: Final = _metadata_of(standard_logging_payload)
        logging_metadata: Final = _logging_metadata_of(standard_logging_payload)

        # API key max budget
        user_api_key_max_budget: Final = (
            logging_metadata["user_api_key_max_budget"]
            if logging_metadata and "user_api_key_max_budget" in logging_metadata
            else None
        )
        if user_api_key_max_budget is not None:
            spend_metrics["user_api_key_max_budget"] = float(user_api_key_max_budget)

        # API key spend
        user_api_key_spend: Final = (
            logging_metadata["user_api_key_spend"]
            if logging_metadata and "user_api_key_spend" in logging_metadata
            else None
        )
        if user_api_key_spend is not None:
            try:
                spend_metrics["user_api_key_spend"] = float(user_api_key_spend)
            except (ValueError, TypeError):
                verbose_logger.debug("Invalid user_api_key_spend value: %s", user_api_key_spend)

        # API key budget reset datetime
        user_api_key_budget_reset_at: Final = metadata.get("user_api_key_budget_reset_at")
        if user_api_key_budget_reset_at is not None:
            try:
                from datetime import datetime, timezone

                budget_reset_at = None
                if isinstance(user_api_key_budget_reset_at, str):
                    # Handle ISO format strings that might have 'Z' suffix
                    iso_string = user_api_key_budget_reset_at.replace("Z", "+00:00")
                    budget_reset_at = datetime.fromisoformat(iso_string)
                elif isinstance(user_api_key_budget_reset_at, datetime):
                    budget_reset_at = user_api_key_budget_reset_at

                if budget_reset_at is not None:
                    # Preserve timezone info if already present
                    if budget_reset_at.tzinfo is None:
                        budget_reset_at = budget_reset_at.replace(tzinfo=timezone.utc)

                    # Convert to ISO string format for JSON serialization
                    # This prevents circular reference issues and ensures proper timezone representation
                    iso_string = budget_reset_at.isoformat()
                    spend_metrics["user_api_key_budget_reset_at"] = iso_string

                    # Debug logging to verify the conversion
                    verbose_logger.debug("Converted budget_reset_at to ISO format: %s", iso_string)
            except Exception as e:
                verbose_logger.debug("Error processing budget reset datetime: %s", e)
                verbose_logger.debug("Original value: %s", user_api_key_budget_reset_at)

        return spend_metrics
