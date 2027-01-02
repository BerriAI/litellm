"""Shadow Eval Logger: samples a shadowed key's successful LLM requests (chat completions,
Anthropic Messages, and Responses API surfaces, each normalized to chat shape), duplicates
each through every shadow arm in one detached task (each candidate auto-router for a
forward job, the fixed baseline model for a reverse one), blind-judges real vs each arm,
and appends one ``LiteLLM_ShadowEvalAttempt`` row per arm (verdict or error) as the
feature's only hot-path write. A multi-router job's arms therefore score the identical
sampled requests against the identical real responses, which is what makes their win
rates comparable head-to-head.
Counts, status, and spend derive from those rows at read time, so nothing can disagree
across pods or stop races; the hook reads active jobs through a short-TTL cache."""

import asyncio
import hashlib
import io
import json
import os
import random
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from operator import itemgetter
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, field_validator, model_validator
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import INTERNAL_CALL_ORIGIN_METADATA_KEY
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.websearch_interception.tools import is_web_search_tool_responses
from litellm.litellm_core_utils.core_helpers import get_litellm_metadata_from_kwargs, independent_snapshot
from litellm.litellm_core_utils.internal_call_metadata import (
    SPEND_ONLY_TEAM_ID_METADATA_KEY,
    sanitized_forwardable_call_metadata,
)
from litellm.litellm_core_utils.llm_judge import (
    default_router_provider,
    extract_text_from_content,
    judge_acompletion,
    parse_json_verdict,
)
from litellm.litellm_core_utils.model_param_helper import ModelParamHelper
from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
from litellm.litellm_core_utils.routing_common_utils import routing_team_id_in
from litellm.llms.anthropic.common_utils import tool_calls_with_server_tool_calls
from litellm.llms.base_llm.base_utils import type_to_response_format_param
from litellm.redis.stores.spend_counters import (
    shadow_eval_counter,
)
from litellm.secret_managers.main import str_to_bool
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.management_endpoints.auto_router_endpoints import SHADOW_EVAL_RUBRIC_VERSION, ShadowEvalDirection
from litellm.types.utils import SHADOW_EVAL_JUDGE_CALL_ORIGIN, SHADOW_EVAL_ROUTER_CALL_ORIGIN, ModelResponse

if TYPE_CHECKING:
    from litellm.proxy.db.shadow_eval_funnel import ShadowEvalFunnelStage
    from litellm.proxy.utils import PrismaClient
    from litellm.router import Router
    from litellm.types.utils import StandardLoggingPayload

# A job starting, stopping, or hitting a budget propagates to sampling within one TTL;
# the spend gate re-checks the cross-pod counter at pipeline entry, so it overshoots
# only by the samples already in flight when the cap is crossed.
_JOBS_CACHE_TTL_SECONDS: Final = 10

# Concurrent shadow+judge pipelines per pod: a traffic spike turns into skipped samples
# rather than an unbounded task pileup.
_MAX_CONCURRENT_SHADOW_TASKS: Final = 16

# Total character budget for the judge's user prompt, however long the conversation and
# the two responses are, so the prompt can never overflow a judge model's context window.
_MAX_JUDGE_RESPONSE_CHARS: Final = 8_000
_MAX_JUDGE_PROMPT_CHARS: Final = 24_000

# Covers the judge's reasoning tokens as well as its small JSON answer: a judge deployment
# carrying an elevated reasoning_effort spends a tight cap before it ever answers.
JUDGE_MAX_OUTPUT_TOKENS: Final = 4096

_MAX_ERROR_CHARS: Final = 500

_EMPTY_METADATA: Final[Mapping[str, object]] = MappingProxyType({})

# Typed boundaries around the owner transformations, which declare untyped returns:
# a request or message that fails this lenient shape check is skipped, never sampled.
_CHAT_REQUEST_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_CHAT_MESSAGES_ADAPTER: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_MESSAGE_ITEMS_ADAPTER: Final = TypeAdapter(tuple[object, ...])


def _chat_messages(kwargs: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    raw: Final = kwargs.get("messages")
    return tuple(m for m in raw if isinstance(m, Mapping)) if isinstance(raw, Sequence) else ()


def _proxy_wire_body(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    litellm_params: Final = kwargs.get("litellm_params")
    request: Final[object] = litellm_params.get("proxy_server_request") if isinstance(litellm_params, Mapping) else None
    body: Final[object] = request.get("body") if isinstance(request, Mapping) else None
    return body if isinstance(body, Mapping) else _EMPTY_METADATA


def _chat_request_from_chat(
    kwargs: Mapping[str, object], model_parameters: Mapping[str, object]
) -> Mapping[str, object]:
    """Chat requests are already chat-shaped: the logged model_parameters forward as-is,
    minus image settings, which a text arm rejects and the text-only judge never sees."""
    image_only_params: Final = ModelParamHelper.get_image_only_llm_api_params()
    return MappingProxyType(
        {
            **{
                k: v
                for k, v in model_parameters.items()
                if k not in image_only_params and not ModelParamHelper.is_image_config_form_field(k)
            },
            "messages": _chat_messages(kwargs),
        }
    )


# Anthropic params the adapter copies through untranslated; the translatable set comes
# from the adapter itself at call time.
_ANTHROPIC_SAMPLING_PARAM_KEYS: Final = frozenset(("max_tokens", "temperature", "top_p", "top_k", "reasoning_effort"))


def _chat_request_from_anthropic_messages(
    kwargs: Mapping[str, object], _model_parameters: Mapping[str, object]
) -> Mapping[str, object]:
    """/v1/messages logs surface-native block messages with ``system`` top-level: the
    native provider path carries it in kwargs, the openai-compatible bridge path only in
    the proxy's snapshot of the client's wire body. Params come from the wire body alone,
    because the logged optional_params switch dialect per provider path (the bridge's
    inner completion rewrites them to chat shape mid-flight); the adapter translates
    them alongside the messages, and sampling params copy through untranslated."""
    from litellm.llms.anthropic.messages.adapters.transformation import (
        LiteLLMAnthropicMessagesAdapter,
    )

    adapter: Final = LiteLLMAnthropicMessagesAdapter()
    wire_body: Final = _proxy_wire_body(kwargs)
    system: Final = kwargs.get("system") or wire_body.get("system")
    param_keys: Final = (
        frozenset(adapter.translatable_anthropic_params()) | _ANTHROPIC_SAMPLING_PARAM_KEYS
    ) - frozenset(("messages", "system", "service_tier"))
    request: Final = MappingProxyType(
        dict(
            (
                *((k, v) for k, v in wire_body.items() if k in param_keys),
                ("model", str(kwargs.get("model") or "")),
                ("messages", _CHAT_MESSAGES_ADAPTER.validate_python(kwargs.get("messages") or ())),
                *((("system", system),) if system is not None else ()),
            )
        )
    )
    translated, _ = adapter.translate_anthropic_to_openai(request)  # pyright: ignore[reportArgumentType]  # wire-body mapping is the surface's native request shape; the adapter is duck-typed and read-only here
    return translated


def _chat_request_from_responses(
    kwargs: Mapping[str, object], _model_parameters: Mapping[str, object]
) -> Mapping[str, object]:
    """/v1/responses logs the raw ``input`` under ``kwargs["messages"]``, an alias
    function_setup creates for responses call types: a bare string, chat-shaped dicts,
    or item dicts; ``instructions`` is the system prompt. Params come from the wire body
    for the same reason as the messages surface; the transformer translates them with
    the input (max_output_tokens to max_tokens, Responses tools to chat tools, reasoning
    to reasoning_effort) and never reads surface-only keys like previous_response_id."""
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )
    from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

    wire_body: Final = _proxy_wire_body(kwargs)
    instructions: Final = kwargs.get("instructions") or wire_body.get("instructions")
    responses_request: Final = MappingProxyType(
        dict(
            (
                *((k, v) for k, v in wire_body.items() if k in ResponsesAPIOptionalRequestParams.__annotations__),
                *((("instructions", instructions),) if instructions is not None else ()),
            )
        )
    )
    return _CHAT_REQUEST_ADAPTER.validate_python(
        LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(  # pyright: ignore[reportUnknownMemberType]  # transformer declares a bare dict return
            model=str(kwargs.get("model") or ""),
            input=kwargs.get("messages"),  # pyright: ignore[reportArgumentType]  # untyped callback kwargs; transformer validates shapes
            responses_api_request=responses_request,  # pyright: ignore[reportArgumentType]  # wire-body dict filtered to the surface's own request keys; the transformer is duck-typed
        )
    )


def _chat_choice(response_obj: object) -> object | None:
    """The response's first choice, from a payload mapping or a duck-typed ModelResponse."""
    try:
        if isinstance(response_obj, Mapping):
            return response_obj["choices"][0]
        return response_obj.choices[0]  # pyright: ignore[reportAttributeAccessIssue]  # duck-typed ModelResponse
    except (AttributeError, KeyError, IndexError, TypeError):
        return None


def _field_reader(obj: object) -> Callable[[str], object]:
    return obj.get if isinstance(obj, Mapping) else lambda key: getattr(obj, key, None)


def _chat_message_reader(response_obj: object) -> Callable[[str], object] | None:
    """Field access over the assistant message of a chat response, or None for a payload
    with no readable message."""
    choice: Final = _chat_choice(response_obj)
    if choice is None:
        return None
    message: Final = _field_reader(choice)("message")
    return _field_reader(message) if message is not None else None


def _chat_final_text(response_obj: object) -> str:
    """The turn's judgeable text: prose, or every tool call serialized alongside it as
    `[tool call] name(arguments)` when the assistant chose to act instead of, or as well
    as, answering directly. A tool call is a real turn, not a gap, so this is what both
    the real arm's sampling decision and the shadow arm's reply compare against."""
    read: Final = _chat_message_reader(response_obj)
    if read is None:
        return ""
    prose: Final = extract_text_from_content(read("content"))
    if not _tool_calls_list(read):
        return prose
    serialized: Final = _serialize_tool_calls(read)
    return f"{prose} {serialized}".strip() if prose else serialized


def _chat_finish_reason(response_obj: object) -> str:
    choice: Final = _chat_choice(response_obj)
    raw: Final = _field_reader(choice)("finish_reason") if choice is not None else None
    return str(raw) if raw else "unknown"


_RESPONSES_TOOL_CALL_TYPES: Final = frozenset(("function_call", "custom_tool_call"))


def _tool_calls_list(read: Callable[[str], object]) -> tuple[object, ...]:
    listed: Final = tool_calls_with_server_tool_calls(
        {"tool_calls": read("tool_calls"), "provider_specific_fields": read("provider_specific_fields")}
    )
    single: Final = read("function_call")
    return listed if listed else ((single,) if single is not None else ())


def _tool_call_invocation(call: object) -> str:
    """One tool call as `name(arguments)`. Custom tool calls name themselves and carry their
    arguments under `custom` rather than `function`."""
    read_call: Final = _field_reader(call)
    payload: Final = read_call("function") or read_call("custom") or call
    read_payload: Final = _field_reader(payload)
    name: Final = read_payload("name")
    arguments: Final = read_payload("arguments") or read_payload("input") or ""
    return f"{name or 'unnamed'}({arguments})"


def _serialize_tool_calls(read: Callable[[str], object]) -> str:
    """Every tool call in a reply as text a judge built for prose can still read."""
    return ", ".join(f"[tool call] {_tool_call_invocation(call)}" for call in _tool_calls_list(read))


def _shadow_empty_reply_error(response_obj: object, routed_model: str) -> str:
    """Why a shadow reply yielded no judgeable text at all: no prose, and no tool call to
    serialize either. The stable sentence comes first and every varying part after the
    semicolon, so grouping rows by error still yields one row per cause."""
    detail: Final = f"finish_reason={_chat_finish_reason(response_obj)}, model={routed_model or 'unknown'}"
    return f"shadow router returned an empty response; {detail}"


def _responses_final_text(response_obj: object) -> str:
    """The turn's judgeable text: the aggregated output plus any tool call serialized
    alongside it, the same way the chat surface renders one. A dict-shaped payload is
    validated into the owner type first, because ``output_text`` is a derived property
    rather than a serialized field, so it never exists on a dict; a dict the owner type
    rejects is unjudgeable and skipped."""
    from litellm.types.llms.openai import ResponsesAPIResponse

    try:
        response: Final = (
            ResponsesAPIResponse.model_validate(response_obj) if isinstance(response_obj, Mapping) else response_obj
        )
    except ValidationError:
        return ""
    output: Final = getattr(response, "output", None)
    if not isinstance(output, Sequence):
        return ""
    items: Final[tuple[object, ...]] = tuple(
        item.model_dump() if isinstance(item, BaseModel) else item for item in output
    )
    if any(not isinstance(item, Mapping) for item in items):
        return ""
    calls: Final = tuple(
        item for item in items if isinstance(item, Mapping) and item.get("type") in _RESPONSES_TOOL_CALL_TYPES
    )
    prose: Final = str(getattr(response, "output_text", "") or "")
    if not calls:
        return prose
    serialized: Final = ", ".join(f"[tool call] {_tool_call_invocation(call)}" for call in calls)
    return f"{prose} {serialized}".strip() if prose else serialized


class _SurfaceOps:
    """One row per sampled call_type: how its logged request becomes a chat-shaped
    request (messages plus translated generation params) and how its response yields
    the judgeable final text. Membership in this table IS the sampling allowlist;
    unknown call types fail closed. ``wire_params`` marks the surfaces whose params
    come from the proxy's native request snapshot. Requests rewritten by guardrails
    require a post-hook snapshot whose guardrail history is still current."""

    __slots__ = ("chat_request", "final_text", "wire_params")

    def __init__(
        self,
        chat_request: Callable[[Mapping[str, object], Mapping[str, object]], Mapping[str, object]],
        final_text: Callable[[object], str],
        wire_params: bool,
    ) -> None:
        self.chat_request = chat_request
        self.final_text = final_text
        self.wire_params = wire_params


_CHAT_OPS: Final = _SurfaceOps(_chat_request_from_chat, _chat_final_text, wire_params=False)
_ANTHROPIC_OPS: Final = _SurfaceOps(_chat_request_from_anthropic_messages, _chat_final_text, wire_params=True)
_RESPONSES_OPS: Final = _SurfaceOps(_chat_request_from_responses, _responses_final_text, wire_params=True)

# Guardrail hooks that never rewrite the outbound request: they run in parallel with
# the call, on the response, or on logged copies. Anything else (pre_call, pre_mcp_call,
# a future mode) counts as request-mutating, failing closed.
_NON_MUTATING_GUARDRAIL_MODES: Final = frozenset(
    ("during_call", "post_call", "logging_only", "during_mcp_call", "post_mcp_call", "realtime_input_transcription")
)


def _guardrail_is_non_mutating(entry: Mapping[str, object], allowed_modes: frozenset[str]) -> bool:
    modes: Final = entry.get("guardrail_mode")
    return all(
        isinstance(mode, str) and mode in allowed_modes
        for mode in (modes if isinstance(modes, list | tuple) else (modes,))
    )


def _request_mutating_guardrail_ran(request_metadata: Mapping[str, object]) -> bool:
    raw: Final = request_metadata.get("standard_logging_guardrail_information")
    entries: Final[Sequence[object]] = raw if isinstance(raw, Sequence) else ()
    return any(
        not _guardrail_is_non_mutating(entry, _NON_MUTATING_GUARDRAIL_MODES)
        for entry in entries
        if isinstance(entry, Mapping)
    )


def request_guardrail_fingerprint(request_metadata: Mapping[str, object]) -> str | None:
    raw: Final = request_metadata.get("standard_logging_guardrail_information")
    entries: Final[Sequence[object]] = raw if isinstance(raw, Sequence) else ()
    replay_safe_modes: Final = _NON_MUTATING_GUARDRAIL_MODES - frozenset(("logging_only",))
    relevant: Final = tuple(
        entry
        for entry in entries
        if isinstance(entry, Mapping) and not _guardrail_is_non_mutating(entry, replay_safe_modes)
    )
    try:
        serialized: Final = json.dumps(relevant, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(serialized.encode()).hexdigest()


_FILE_LIST: Final = TypeAdapter(Sequence[object])


def _is_uploaded_file(value: object) -> bool:
    files: Final = _FILE_LIST.validate_python(value) if type(value) in (list, tuple) else (value,)
    return bool(files) and all(isinstance(file, io.IOBase) for file in files)


@dataclass(frozen=True, slots=True)
class GuardrailRequestSnapshot:
    body: Mapping[str, object]
    fingerprint: str

    @staticmethod
    def capture(body: Mapping[str, object], metadata: Mapping[str, object]) -> "GuardrailRequestSnapshot | None":
        if not _request_mutating_guardrail_ran(metadata):
            return None
        fingerprint: Final = request_guardrail_fingerprint(metadata)
        if fingerprint is None:
            return None
        return GuardrailRequestSnapshot(
            body=MappingProxyType(
                _CHAT_REQUEST_ADAPTER.validate_python(
                    {
                        **body,
                        **independent_snapshot(
                            {key: value for key, value in body.items() if not _is_uploaded_file(value)}
                        ),
                    }
                )
            ),
            fingerprint=fingerprint,
        )


def _post_guardrail_kwargs(
    kwargs: Mapping[str, object],
    request_metadata: Mapping[str, object],
    ops: _SurfaceOps,
    guardrail_snapshot: GuardrailRequestSnapshot | None,
) -> Mapping[str, object] | None:
    if guardrail_snapshot is None or guardrail_snapshot.fingerprint != request_guardrail_fingerprint(request_metadata):
        return None
    raw_params: Final = kwargs.get("litellm_params")
    litellm_params: Final = raw_params if isinstance(raw_params, Mapping) else _EMPTY_METADATA
    raw_request: Final[object] = litellm_params.get("proxy_server_request")
    request: Final = raw_request if isinstance(raw_request, Mapping) else _EMPTY_METADATA
    body: Final = guardrail_snapshot.body
    return MappingProxyType(
        {
            **kwargs,
            "messages": body.get("input" if ops is _RESPONSES_OPS else "messages"),
            "system": body.get("system"),
            "instructions": body.get("instructions"),
            "litellm_params": MappingProxyType(
                {**litellm_params, "proxy_server_request": MappingProxyType({**request, "body": body})}
            ),
        }
    )


# Translated-request keys that never forward to the shadow call: identity and transport,
# not generation. Empty-list values (e.g. tools) carry nothing and are dropped with them.
_UNFORWARDED_REQUEST_KEYS: Final = frozenset(("model", "messages", "stream", "stream_options", "metadata"))


def _forwards_nothing(value: object) -> bool:
    return value is None or (isinstance(value, list) and len(value) == 0)


def _request_has_hosted_web_search(request: Mapping[str, object]) -> bool:
    if request.get("web_search_options") is not None:
        return True
    tools: Final = request.get("tools")
    return isinstance(tools, Sequence) and any(
        isinstance(tool, Mapping) and tool.get("type") != "function" and is_web_search_tool_responses(tool)
        for tool in tools
    )


def _judgeable_sample(
    ops: _SurfaceOps,
    kwargs: Mapping[str, object],
    model_parameters: Mapping[str, object],
    response_obj: object,
) -> tuple[tuple[Mapping[str, object], ...], Mapping[str, object], str] | None:
    """The normalized chat conversation, the forwardable generation params, and the
    judgeable final text; None when this request's shapes cannot be sampled (no text and no
    tool call to serialize, hosted web search the shadow cannot replay comparably,
    or a shape the owner transformations reject)."""
    if _request_has_hosted_web_search(_proxy_wire_body(kwargs) if ops.wire_params else model_parameters):
        return None
    try:
        request: Final = ops.chat_request(kwargs, model_parameters)
        if _request_has_hosted_web_search(request):
            return None
        items: Final = _MESSAGE_ITEMS_ADAPTER.validate_python(request.get("messages"))
        messages: Final = _CHAT_MESSAGES_ADAPTER.validate_python(
            tuple(m.model_dump(exclude_none=True) if isinstance(m, BaseModel) else m for m in items)
        )
    except Exception as e:  # noqa: BLE001  # a rejected shape is skipped, never sampled
        verbose_logger.debug("shadow_eval: request normalization failed, skipping: %s", e)
        return None
    real_text: Final = ops.final_text(response_obj)
    if not messages or not real_text:
        return None
    params: Final = MappingProxyType(
        {k: v for k, v in request.items() if k not in _UNFORWARDED_REQUEST_KEYS and not _forwards_nothing(v)}
    )
    return messages, params, real_text


_SURFACE_OPS: Final[Mapping[str, _SurfaceOps]] = MappingProxyType(
    {
        "completion": _CHAT_OPS,
        "acompletion": _CHAT_OPS,
        "anthropic_messages": _ANTHROPIC_OPS,
        "aresponses": _RESPONSES_OPS,
        "responses": _RESPONSES_OPS,
    }
)

PAIRWISE_JUDGE_SYSTEM_PROMPT: Final = """You are an impartial quality judge comparing two responses to the same conversation.

The responses are labeled A and B in random order. You do not know which system produced which.

A response may be prose, or a tool call shown as `[tool call] name(arguments)` if the
assistant chose to act instead of answering directly. A tool call is not a defect: judge
whether calling that tool was the right response to the conversation, the same as you
would judge prose.

Criteria: correctness, completeness, clarity, conciseness.

Return ONLY valid JSON in this exact format, no other text:
{
  "preference": "A" | "B" | "tie",
  "confidence": <0.0 to 1.0>
}"""


class PairwiseVerdict(LiteLLMBaseModel):
    """The judge's blind A/B verdict: the response_format schema sent with the judge call
    and the validation contract on its reply. Both fields are required and preference is
    closed over the prompt's labels, so a malformed or truncated reply is an
    unparseable-verdict error row, never a defaulted or fabricated verdict."""

    preference: Literal["A", "B", "tie"]
    confidence: float


PAIRWISE_JUDGE_RESPONSE_FORMAT: Final = type_to_response_format_param(PairwiseVerdict)

_RUBRIC_JUDGE_SYSTEM_PROMPT_TEMPLATE: Final = """You are an impartial quality judge grading two responses to the same conversation
against an operator's rubric.

The responses are labeled A and B in random order. You do not know which system produced which.

A response may be prose, or a tool call shown as `[tool call] name(arguments)` if the
assistant chose to act instead of answering directly. A tool call is not a defect: judge
whether calling that tool was the right response to the conversation, the same as you
would judge prose.

Rubric:
<rubric>
{rubric}
</rubric>

Grade each response on its own against the rubric with an integer from 1 to 5:
1 = fails the rubric's criteria
2 = meets few of the criteria
3 = meets about half of the criteria
4 = meets most of the criteria
5 = fully meets the criteria

Then say which response is better overall. Equal grades may still have a better response.

Return ONLY valid JSON in this exact format, no other text:
{{
  "preference": "A" | "B" | "tie",
  "confidence": <0.0 to 1.0>,
  "grade_a": <integer 1 to 5>,
  "grade_b": <integer 1 to 5>
}}"""


def rubric_judge_system_prompt(rubric: str) -> str:
    return _RUBRIC_JUDGE_SYSTEM_PROMPT_TEMPLATE.format(rubric=rubric)


class RubricVerdict(LiteLLMBaseModel):
    """The rubric judge's blind verdict: the pairwise preference plus one grade per label.
    A grade is exactly a JSON integer from 1 to 5; booleans, floats, strings, null, and
    out-of-range values invalidate the whole verdict rather than being coerced."""

    model_config = ConfigDict(frozen=True)

    preference: Literal["A", "B", "tie"]
    confidence: float
    grade_a: Literal[1, 2, 3, 4, 5]
    grade_b: Literal[1, 2, 3, 4, 5]

    @field_validator("grade_a", "grade_b", mode="before")
    @classmethod
    def _exact_integer(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("grade must be a JSON integer")
        return value


RUBRIC_JUDGE_RESPONSE_FORMAT: Final = _CHAT_REQUEST_ADAPTER.validate_python(
    type_to_response_format_param(RubricVerdict)
)

SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR: Final = "LITELLM_SHADOW_EVAL_RUBRIC_ENABLED"


def is_shadow_eval_rubric_enabled() -> bool:
    """Whether this process may start and sample rubric shadow evals. Off by default: a
    worker without rubric support would sample a rubric job as a plain preference job, so
    operators turn this on only once every worker sharing the database runs rubric support."""
    return str_to_bool(os.environ.get(SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR)) is True


def _sample_hits(request_id: str, job_id: str, percentage: float) -> bool:
    """Deterministically decide whether a request falls in the shadowed slice: hash-based
    rather than random so retries sample the same way and pods agree without coordination."""
    digest: Final = hashlib.sha256(f"{job_id}:{request_id}".encode()).digest()
    bucket: Final = int.from_bytes(digest[:8], "big") / float(2**64)
    return bucket * 100.0 < percentage


def _failure_detail(e: BaseException) -> str:
    """Exception class, message, and the raising frame, so an attempt's error row names
    the faulty code path without needing debug logs on the pod."""
    frames: Final = traceback.extract_tb(e.__traceback__)
    location: Final = f" at {frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].lineno}" if frames else ""
    return f"{type(e).__name__}{location}: {e}"


def _judge_reply_shape(response: object) -> str:
    """How an unparseable judge reply was shaped. The parser's own message cannot separate a
    judge that answered with nothing from one truncated mid-object, and those want opposite
    fixes. Shape only, never the reply text: the judge quotes the sampled turns it compares,
    and no attempt row carries sampled content today."""
    read: Final = _chat_message_reader(response)
    if read is None:
        return "unreadable judge reply"
    content: Final = read("content")
    served: Final = str(_field_reader(response)("model") or "unknown")
    body: Final = f"{len(str(content))} chars" if content else "no content"
    return f"finish_reason={_chat_finish_reason(response)}, content={body}, model={served}"


def _legacy_judge_call_failure(e: Exception) -> str:
    return f"judge call failed: {e}"


def _rubric_judge_call_failure(e: Exception) -> str:
    """Provider errors can echo the request or response, which carry the rubric and the
    sampled turns, so a rubric row keeps only the exception type and HTTP status."""
    status: Final = getattr(e, "status_code", None)
    detail: Final = f"type={type(e).__name__}" + (f", status={status}" if isinstance(status, int) else "")
    return f"rubric judge call failed; {detail}"


def _invalid_verdict_detail(e: Exception) -> str:
    """Which verdict fields failed and how, from validation metadata alone, so the row
    never carries the judge's reply text."""
    if not isinstance(e, ValidationError):
        return f"invalid=verdict:{type(e).__name__}"
    fields: Final = ",".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'verdict'}:{error['type']}"
        for error in e.errors(include_url=False, include_context=False, include_input=False)
    )
    return f"invalid={fields}"


def _call_cost(response: object) -> float:
    """Price one eval-arm call with the figure the spend pipeline bills: the router client
    stamps _hidden_params.response_cost from the deployment's own pricing, which the public
    price map lookup below cannot see (it reads 0 for deployment-priced models)."""
    getter: Final = getattr(getattr(response, "_hidden_params", None), "get", None)
    stamped: Final = getter("response_cost") if callable(getter) else None
    if isinstance(stamped, (int, float)):
        return float(stamped)
    return _price_map_cost(response)


def _price_map_cost(response: object) -> float:
    """Public price map fallback, treating an unmapped model as free rather than fatal."""
    import litellm

    try:
        return litellm.completion_cost(completion_response=response) or 0.0
    except Exception:  # noqa: BLE001  # unmapped model: the attempt still counts, cost stays 0
        return 0.0


def _coin_flip() -> bool:
    return random.random() < 0.5


def _unmask_preference(raw_preference: str, real_is_a: bool) -> str:
    """Map the judge's blind A/B/tie verdict back to real/shadow/tie."""
    normalized: Final = raw_preference.strip().lower()
    if normalized == "a":
        return "real" if real_is_a else "shadow"
    if normalized == "b":
        return "shadow" if real_is_a else "real"
    return "tie"


_MAX_JUDGE_TOOL_DEFS_CHARS: Final = 2_000


def _tool_definitions_text(tools: object) -> str:
    """The tools available to both arms, name and description only: enough for the judge
    to tell whether the chosen tool, and not some other one, was the right call, without
    forwarding parameter schemas it does not need to score that."""
    if not isinstance(tools, Sequence) or isinstance(tools, str):
        return ""
    entries: Final[tuple[object, ...]] = tuple(
        _field_reader(t)("function") or _field_reader(t)("custom") or t for t in tools if not isinstance(t, str)
    )
    lines: Final = tuple(
        f"- {_field_reader(e)('name') or 'unnamed'}: {_field_reader(e)('description') or 'no description'}"
        for e in entries
    )
    if not lines:
        return ""
    return ("Tools available to both responses:\n" + "\n".join(lines))[:_MAX_JUDGE_TOOL_DEFS_CHARS]


def _judge_user_prompt(conversation: str, response_a: str, response_b: str, tool_definitions: str = "") -> str:
    """The judge prompt under one total character budget: each response is capped, and
    the conversation tail gets whatever budget the responses and tool definitions left
    over."""
    a: Final = response_a[:_MAX_JUDGE_RESPONSE_CHARS]
    b: Final = response_b[:_MAX_JUDGE_RESPONSE_CHARS]
    prefix: Final = f"{tool_definitions}\n\n" if tool_definitions else ""
    conversation_budget: Final = _MAX_JUDGE_PROMPT_CHARS - len(a) - len(b) - len(prefix)
    return (
        f"{prefix}Conversation:\n{conversation[-conversation_budget:]}\n\n"
        f"Response A:\n{a}\n\n"
        f"Response B:\n{b}\n\n"
        "Which response is better?"
    )


def _leg_eval_spend(sums: Mapping[str, object]) -> float:
    return sum(
        float(raw) if isinstance(raw := sums.get(column), (int, float)) else 0.0
        for column in ("judge_cost", "shadow_cost", "shadow_classifier_cost")
    )


def _job_spend_counter_key(job_id: str) -> str:
    return shadow_eval_counter(job_id)


async def _job_spend_from_counter(counter_key: str, fallback_spend: float, max_budget: float) -> float:
    """The leg's spend through the cross-pod counter the key budget gates read. The owner
    degrades internally to the fill-time DB floor and raises only under fail-closed
    enforcement, which the caller honors by skipping the sample."""
    from litellm.proxy.proxy_server import get_current_spend

    return await get_current_spend(counter_key=counter_key, fallback_spend=fallback_spend, max_budget=max_budget)


async def _add_job_spend_to_counter(counter_key: str, cost: float) -> None:
    """Advance the counter the moment a cost is known, so even a lost row closes the gate.
    Known failure mode: a Redis outage freezes the counter (the owner invalidates it), the
    gate degrades to the fill floor, and overshoot grows to in-flight plus one TTL of
    samples, the same degradation the key budget counters accept."""
    try:
        from litellm.proxy.proxy_server import increment_spend_counter

        await increment_spend_counter(counter_key=counter_key, increment=cost)
    except Exception as e:  # noqa: BLE001  # attempt recording must proceed; the row stays truth and the fill floor gates
        verbose_logger.warning("shadow_eval: spend counter increment failed for %s: %s", counter_key, e)


def _record_funnel_event(job_id: str, stage: "ShadowEvalFunnelStage") -> None:
    try:
        from litellm.proxy.db.shadow_eval_funnel import record_shadow_eval_funnel_event

        record_shadow_eval_funnel_event(job_id, stage)
    except Exception as e:  # noqa: BLE001  # coverage stats are advisory; sampling must proceed
        verbose_logger.debug("shadow_eval: funnel increment failed for %s: %s", job_id, e)


async def _key_or_team_is_over_budget(metadata: Mapping[str, object]) -> bool:
    """Whether the shadowed key or its team is over budget, decided by the same owners
    the request path uses, so counter keys and thresholds can never drift from auth's.

    Advisory and fail-open: real traffic on an over-budget key is already rejected at
    auth (so nothing reaches the success hook), and this gate only closes the race
    where the key crosses its budget while a request is in flight.
    """
    try:
        from litellm.exceptions import BudgetExceededError
        from litellm.proxy.auth.auth_checks import (
            get_team_object,
            team_max_budget_check,
            virtual_key_max_budget_check,
        )
        from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache
        from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    except ImportError:
        return False

    auth: Final = metadata.get("user_api_key_auth")
    if not isinstance(auth, UserAPIKeyAuth):
        return False
    try:
        await virtual_key_max_budget_check(valid_token=auth, proxy_logging_obj=proxy_logging_obj)
        if auth.team_id:
            team: Final = await get_team_object(
                team_id=auth.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                check_cache_only=True,
            )
            await team_max_budget_check(team_object=team, valid_token=auth, proxy_logging_obj=proxy_logging_obj)
    except BudgetExceededError:
        return True
    except Exception as e:  # noqa: BLE001  # advisory gate: a failed read must not block sampling
        verbose_logger.debug("shadow_eval: budget read failed: %s", e)
    return False


def _forwarded_team_id(metadata: Mapping[str, object]) -> str | None:
    """The shadowed key's team, the identity the judge call already carries in its metadata
    and the router already selects deployments with. Read here too so the arm choice, which
    happens before the router sees the call, is made under the same team."""
    team_id: Final = routing_team_id_in(metadata)
    return team_id if isinstance(team_id, str) and team_id else None


def _routing_decision(metadata: Mapping[str, object]) -> Mapping[str, object]:
    """The routing decision a pre-routing strategy wrote to a call's metadata, empty when
    a plain model served it. Read off the sampled request for the control arm, and off the
    shadow call's own write-back for the shadow arm."""
    decision: Final = metadata.get("routing_decision")
    return decision if isinstance(decision, Mapping) else _EMPTY_METADATA


def _routed_tier(metadata: Mapping[str, object]) -> str | None:
    decision: Final = _routing_decision(metadata)
    raw: Final = decision.get("tier_label") or decision.get("tier")
    return str(raw) if raw is not None else None


def _decision_classifier_cost(metadata: Mapping[str, object]) -> float:
    """What the arm's own routing decision says its classifier call billed: the money a
    completion cost alone omits, and 0 for a plain model that never classifies."""
    raw: Final = _routing_decision(metadata).get("classifier_cost")
    return float(raw) if isinstance(raw, (int, float)) else 0.0


def _direction_admits(request_metadata: Mapping[str, object], job: "ActiveShadowEvalJob") -> bool:
    """Whether this request belongs to the job's direction. A forward job skips traffic
    any of its candidate routers served: duplicating a router's own request compares it
    to itself (guaranteed ties), and judging a sibling against another candidate's live
    response would score candidates against each other instead of against the incumbent.
    A reverse job samples exactly its one router's traffic and nothing else."""
    routed_by: Final = _routing_decision(request_metadata).get("router_model_name")
    if job.direction == "reverse":
        return routed_by == job.router_name
    return routed_by not in job.arm_router_names


@dataclass(frozen=True, slots=True)
class _CallFailure:
    """A shadow or judge call that produced no usable response. cost carries any spend
    the failed call still billed, so job-level spend figures never undercount."""

    error: str
    cost: float = 0.0
    classifier_cost: float = 0.0


@dataclass(frozen=True, slots=True)
class _ShadowResponse:
    """A successful shadow call, with what the attempt row records."""

    text: str
    model: str
    tier: str | None
    cost: float
    classifier_cost: float


@dataclass(frozen=True, slots=True)
class _JudgeVerdict:
    """A parsed judge verdict, unmasked back to real/shadow/tie."""

    preference: str
    confidence: float
    cost: float


@dataclass(frozen=True, slots=True)
class _RubricJudgeVerdict:
    """A parsed rubric verdict, preference and grades unmasked back to real/shadow."""

    preference: str
    confidence: float
    cost: float
    real_grade: int
    shadow_grade: int


@dataclass(frozen=True, slots=True)
class _JudgeReply:
    response: ModelResponse
    real_is_a: bool


class ActiveShadowEvalJob(LiteLLMBaseModel):
    """One active job as the sampling path needs it, validated straight off the untyped
    job row: immutable config plus the attempt count as of the cache fill (the turn
    budget's staleness is bounded by the cache TTL). Every way a row can be unsamplable
    is a validation error here, so a bad row is skipped rather than sampled wrongly."""

    model_config = ConfigDict(frozen=True, from_attributes=True)

    id: str
    router_name: str
    router_names: tuple[str, ...] = ()
    models: frozenset[str] = frozenset()
    direction: ShadowEvalDirection = "forward"
    baseline_model: str | None = None
    skip_same_model: bool = False
    shadow_percentage: float
    judge_model: str
    max_turns: int
    max_budget: float | None = None
    ends_at: datetime
    rubric: str | None = None
    rubric_version: int | None = None
    attempts: int = 0
    spend: float = 0.0

    @model_validator(mode="after")
    def _rubric_runs_under_a_known_contract(self) -> "ActiveShadowEvalJob":
        """A rubric row this worker cannot grade under the contract it was created with
        fails closed rather than sampling as a preference-only job."""
        if self.rubric is None and self.rubric_version is None:
            return self
        if self.rubric is None or self.rubric_version != SHADOW_EVAL_RUBRIC_VERSION:
            raise ValueError("a rubric job needs its rubric and a grading version this worker implements")
        return self

    @field_validator("ends_at")
    @classmethod
    def _as_utc(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value

    @model_validator(mode="after")
    def _baseline_model_matches_direction(self) -> "ActiveShadowEvalJob":
        if (self.baseline_model is not None) != (self.direction == "reverse"):
            raise ValueError("baseline_model is set for exactly the reverse jobs")
        return self

    @model_validator(mode="after")
    def _reverse_evaluates_one_router(self) -> "ActiveShadowEvalJob":
        """A reverse row naming several routers is unsamplable (there is no one traffic
        slice they share) and fails closed."""
        if self.direction == "reverse" and len(self.arm_router_names) > 1:
            raise ValueError("a reverse job evaluates exactly one router")
        return self

    @property
    def arm_router_names(self) -> tuple[str, ...]:
        """The job's full router set; rows from before router_names existed hold it in
        router_name alone. The one place that reading lives on the sampling side."""
        return self.router_names or (self.router_name,)

    def arm_target(self, arm_router: str) -> str:
        """The model one duplicated arm calls: the candidate router itself for a forward
        job, the fixed baseline for a reverse one. Total because the validator above pins
        baseline_model to reverse jobs and only those."""
        return self.baseline_model or arm_router


def _canonical_group(router: "Router | None", model_group: str) -> str:
    """A model group in the one spelling both a job's scope and a request's model compare
    under: an alias resolves to its target so the two never fail to match on spelling."""
    return (router.registry().resolve(model_group, kind="alias") if router is not None else None) or model_group


def _scope_admits(router: "Router | None", job: "ActiveShadowEvalJob", model_group: str) -> bool:
    """Whether the request's group is in the job's model scope. Both sides resolve through
    the router's alias map at match time, so a re-pointed alias applies to the next request
    rather than after the jobs cache rolls."""
    return not job.models or any(_canonical_group(router, name) == model_group for name in job.models)


def _served_group(
    router: "Router | None",
    job: "ActiveShadowEvalJob",
    request_metadata: Mapping[str, object],
    model_group: str,
) -> str | None:
    """The canonical group that answered the caller, or None when the request does not say.
    A fallback hop restamps model_group with its own target while routed_model keeps the
    router's first pick, so routed_model is only trusted while model_group is still the
    router's own name and no hop ran."""
    if not model_group:
        return None
    if model_group != _canonical_group(router, job.router_name):
        return model_group
    if request_metadata.get("attempted_fallbacks"):
        return None
    routed: Final = _routing_decision(request_metadata).get("routed_model")
    return _canonical_group(router, routed) if isinstance(routed, str) and routed else None


def _baseline_served_it(
    router: "Router | None",
    job: "ActiveShadowEvalJob",
    request_metadata: Mapping[str, object],
    model_group: str,
) -> bool:
    if not job.skip_same_model or job.baseline_model is None:
        return False
    served: Final = _served_group(router, job, request_metadata, model_group)
    return served is not None and served == _canonical_group(router, job.baseline_model)


class _ShadowEvalJobRow(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def target_type(self) -> str: ...

    @property
    def target_id(self) -> str: ...


class _AttemptCount(TypedDict):
    _all: ReadOnly[int]


class _AttemptGroup(TypedDict):
    job_id: ReadOnly[str]
    _count: ReadOnly[_AttemptCount]
    _sum: ReadOnly[Mapping[str, object] | None]


class _ShadowEvalJobTable(Protocol):
    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_ShadowEvalJobRow]: ...


class _ShadowEvalAttemptTable(Protocol):
    async def group_by(
        self,
        *,
        by: Sequence[str],
        count: bool,
        sum: Mapping[str, bool],
        where: Mapping[str, object],
    ) -> Sequence[_AttemptGroup]: ...

    async def create(self, *, data: Mapping[str, object]) -> object: ...


def _shadow_eval_job_table(prisma: "PrismaClient") -> _ShadowEvalJobTable:
    return prisma.db.litellm_shadowevaljob


def _shadow_eval_attempt_table(prisma: "PrismaClient") -> _ShadowEvalAttemptTable:
    return prisma.db.litellm_shadowevalattempt


def _as_active_job(record: object, attempts: int, spend: float) -> ActiveShadowEvalJob | None:
    """The sampling path's view of one job row, or None for a row it cannot sample: an
    unknown direction, or a reverse job with no baseline model to duplicate against.
    Failing closed here is what keeps the dispatch path total."""
    try:
        job: Final = ActiveShadowEvalJob.model_validate(record)
    except ValidationError as e:
        verbose_logger.debug("shadow_eval: skipping unsamplable job row: %s", e)
        return None
    return job.model_copy(update={"attempts": attempts, "spend": spend})


_jobs_cache: Final = InMemoryCache(max_size_in_memory=4, default_ttl=_JOBS_CACHE_TTL_SECONDS)
_JOBS_CACHE_KEY: Final = "shadow_eval:active_jobs"


class ShadowEvalLogger(CustomLogger):
    """Fires blind pairwise shadow evaluations for targets with an active shadow-eval job.

    A job targets a virtual key, a team, or a user; a request qualifies for a job when
    any of its resolved identities (key hash, team id, user id) matches the job's
    target, so team and user jobs cover JWT-authenticated traffic, which carries no
    key hash at all. A job scoped to model groups further requires the request's
    requested group to be one of them."""

    def __init__(
        self,
        router_provider: Callable[[], "Router | None"] | None = None,
        prisma_provider: Callable[[], "PrismaClient | None"] | None = None,
        jobs_cache: InMemoryCache | None = None,
        job_spend_reader: Callable[[str, float, float], Awaitable[float]] | None = None,
        job_spend_writer: Callable[[str, float], Awaitable[None]] | None = None,
        funnel_recorder: Callable[[str, "ShadowEvalFunnelStage"], None] | None = None,
        real_is_a_draw: Callable[[], bool] | None = None,
        rubric_enabled: Callable[[], bool] | None = None,
    ) -> None:
        """Providers are callables so the proxy's lazily-initialized globals are resolved
        at call time, not at logger construction. The spend reader and writer wrap the
        proxy's cross-pod spend counter; tests inject a plain in-memory pair."""
        self._router_provider = router_provider or default_router_provider
        self._prisma_provider = prisma_provider or _default_prisma_provider
        self._jobs_cache = jobs_cache or _jobs_cache
        self._read_job_spend = job_spend_reader or _job_spend_from_counter
        self._write_job_spend = job_spend_writer or _add_job_spend_to_counter
        self._record_funnel = funnel_recorder or _record_funnel_event
        self._draw_real_is_a = real_is_a_draw or _coin_flip
        self._rubric_enabled = rubric_enabled or is_shadow_eval_rubric_enabled
        self._inflight_shadow_tasks: int = 0
        # Starts per job since the last cache fill, never decremented within a
        # generation; the refill absorbs written rows and resets.
        self._job_starts: dict[str, int] = {}  # mutable-ok: per-generation counter

    async def _active_jobs(self) -> Mapping[tuple[str, str], tuple[ActiveShadowEvalJob, ...]]:
        """Active jobs by (target_type, target_id), cache-first. A target holds at most
        one job per direction, so the value is a collection. A DB fault returns empty
        without caching, so sampling pauses for that request and the next one retries."""
        cached: Final = await self._jobs_cache.async_get_cache(_JOBS_CACHE_KEY)
        if cached is not None:
            return cached  # pyright: ignore[reportReturnType]  # cache stores exactly this mapping shape
        prisma: Final = self._prisma_provider()
        if prisma is None:
            return _EMPTY_JOBS
        try:
            records: Final = await _shadow_eval_job_table(prisma).find_many(
                where={
                    "stopped_at": None,
                    "ends_at": {"gt": datetime.now(timezone.utc)},
                },
            )
            grouped: Final = (
                await _shadow_eval_attempt_table(prisma).group_by(
                    by=["job_id"],
                    count=True,
                    sum={"judge_cost": True, "shadow_cost": True, "shadow_classifier_cost": True},
                    where={"job_id": {"in": [str(record.id) for record in records]}},
                )
                if records
                else ()
            )
            attempt_stats: Final = {
                str(row["job_id"]): (
                    int(row["_count"]["_all"]),
                    _leg_eval_spend(row["_sum"] or _EMPTY_METADATA),
                )
                for row in grouped or []
            }
            by_target: Final = tuple(
                sorted(
                    (
                        ((str(record.target_type), str(record.target_id)), job)
                        for record in records or []
                        if (job := _as_active_job(record, *attempt_stats.get(str(record.id), (0, 0.0)))) is not None
                    ),
                    key=itemgetter(0),
                )
            )
            jobs: Final = MappingProxyType(
                {
                    target: tuple(job for _, job in group)
                    for target, group in groupby(by_target, key=lambda entry: entry[0])
                }
            )
            await self._jobs_cache.async_set_cache(_JOBS_CACHE_KEY, jobs)
            self._job_starts = {}
            return jobs
        except Exception as e:  # noqa: BLE001  # a DB blip must never break request logging
            verbose_logger.debug("shadow_eval: active-job read failed: %s", e)
            return _EMPTY_JOBS

    #### hook ####

    def _sampled_jobs(
        self,
        active_jobs: Sequence[ActiveShadowEvalJob],
        request_metadata: Mapping[str, object],
        request_id: str,
        model_group: str,
    ) -> tuple[ActiveShadowEvalJob, ...]:
        """The jobs that sample this request. A key can hold one job per direction, and a
        request routed by one job's router while bypassing the other's qualifies for both;
        each is separately budgeted, so both fire. An admitting job that loses the sampling
        dice is counted, so results can weigh judged rows against the traffic they stand for.
        A request outside a job's direction or model scope is not that job's traffic and
        goes uncounted, so the funnel stays a fraction of the traffic the job admits."""
        eligible: list[ActiveShadowEvalJob] = []  # mutable-ok: bucketed per-job admission
        now: Final = datetime.now(timezone.utc)
        router: Final = self._router_provider()
        rubric_enabled: Final = self._rubric_enabled()
        for job in active_jobs:
            if (
                (job.rubric is not None and not rubric_enabled)
                or now >= job.ends_at
                or job.attempts + self._job_starts.get(job.id, 0) >= job.max_turns
                or (job.max_budget is not None and job.spend >= job.max_budget)
                or not _direction_admits(request_metadata, job)
                or not _scope_admits(router, job, model_group)
            ):
                continue
            if not _sample_hits(request_id, job.id, job.shadow_percentage):
                self._record_funnel(job.id, "not_sampled")
                continue
            if _baseline_served_it(router, job, request_metadata, model_group):
                self._record_funnel(job.id, "same_model")
                continue
            eligible.append(job)
        return tuple(eligible)

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
        *,
        guardrail_snapshot: GuardrailRequestSnapshot | None = None,
    ) -> None:
        try:
            payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object")  # pyright: ignore[reportAssignmentType]  # untyped callback kwargs
            if payload is None:
                return
            raw_meta: Final = get_litellm_metadata_from_kwargs(dict(kwargs))
            request_metadata: Final = raw_meta if isinstance(raw_meta, Mapping) else _EMPTY_METADATA
            if request_metadata.get(INTERNAL_CALL_ORIGIN_METADATA_KEY):
                return  # internal sub-call (our own shadow/judge, a classifier), not user traffic
            # redaction rewrites logged content before callbacks run, so this hook
            # only ever sees placeholders for a redacted request
            if should_redact_message_logging(dict(kwargs)):
                return
            metadata: Final = payload.get("metadata") or _EMPTY_METADATA
            team_target: Final = (
                None
                if request_metadata.get(SPEND_ONLY_TEAM_ID_METADATA_KEY) is True
                else metadata.get("user_api_key_team_id")
            )
            # Each identity the request resolved to is a candidate target; JWT-auth
            # requests carry no key hash but do carry a team and user.
            targets: Final = tuple(
                (target_type, str(value))
                for target_type, value in (
                    ("key", metadata.get("user_api_key_hash")),
                    ("team", team_target),
                    ("user", metadata.get("user_api_key_user_id")),
                )
                if value
            )
            if not targets:
                return
            request_id: Final = payload.get("id") or ""
            if not request_id:
                return
            ops: Final = _SURFACE_OPS.get(str(payload.get("call_type") or ""))
            if ops is None:
                return  # only surfaces this table can normalize are comparable; unknown types fail closed
            sample_kwargs: Final = (
                _post_guardrail_kwargs(kwargs, request_metadata, ops, guardrail_snapshot)
                if ops.wire_params and _request_mutating_guardrail_ran(request_metadata)
                else kwargs
            )
            if sample_kwargs is None:
                return
            active_jobs: Final = await self._active_jobs()
            eligible: Final = self._sampled_jobs(
                tuple(job for target in targets for job in active_jobs.get(target, ())),
                request_metadata,
                request_id,
                _canonical_group(self._router_provider(), str(payload.get("model_group") or "")),
            )
            if not eligible:
                return
            sample: Final = _judgeable_sample(
                ops,
                sample_kwargs,
                MappingProxyType(dict(payload.get("model_parameters") or {})),
                response_obj,
            )
            if sample is None:
                for job in eligible:
                    self._record_funnel(job.id, "unjudgeable")
                return
            messages, shadow_params, real_text = sample
            control_tier: Final = _routed_tier(request_metadata)
            real_cost: Final = float(payload.get("response_cost") or 0.0)
            real_cache_hit: Final = payload.get("cache_hit") is True
            real_classifier_cost: Final = _decision_classifier_cost(request_metadata)
            for job in eligible:
                if self._inflight_shadow_tasks >= _MAX_CONCURRENT_SHADOW_TASKS:
                    self._record_funnel(job.id, "shed")
                    continue
                # One start writes one attempt row per arm, and max_turns is a row
                # ceiling, so admission must pre-count every arm or a multi-router
                # job overshoots the valve N-fold within a cache generation.
                self._job_starts[job.id] = self._job_starts.get(job.id, 0) + len(job.arm_router_names)
                self._inflight_shadow_tasks += 1
                asyncio.create_task(
                    self._run_shadow_eval(
                        job=job,
                        request_id=request_id,
                        messages=messages,
                        real_text=real_text,
                        real_model=payload.get("model") or "",
                        real_cost=real_cost,
                        real_classifier_cost=real_classifier_cost,
                        real_cache_hit=real_cache_hit,
                        control_tier=control_tier,
                        shadow_params=shadow_params,
                        parent_metadata=MappingProxyType(dict(request_metadata)),
                    )
                ).add_done_callback(self._release_shadow_slot)
        except Exception as e:  # noqa: BLE001  # logging hooks must never fail the request
            verbose_logger.debug("shadow_eval: failed to schedule task: %s", e)

    def _release_shadow_slot(self, _task: "asyncio.Task[None]") -> None:
        self._inflight_shadow_tasks -= 1

    #### the detached pipeline: one attempt row per sampled request, verdict or error ####

    async def _run_shadow_eval(
        self,
        job: ActiveShadowEvalJob,
        request_id: str,
        messages: Sequence[Mapping[str, object]],
        real_text: str,
        real_model: str,
        real_cost: float,
        real_classifier_cost: float,
        real_cache_hit: bool,
        control_tier: str | None,
        shadow_params: Mapping[str, object],
        parent_metadata: Mapping[str, object],
    ) -> None:
        """Budget gates once per sampled request, then every router arm in turn: shadow
        call -> blind judge -> one attempt row stamped with the arm. The gates that
        decline to spend on an admitted sample (no DB to record into, an over-budget key,
        an unverifiable or exhausted eval budget) count the REQUEST withheld before any
        arm runs, so funnel counters stay per-request and a leg's eligible traffic still
        reconciles as not_sampled + same_model + unjudgeable + shed + withheld + sampled requests,
        where each sampled request writes one attempt row per arm. A budget crossed
        mid-loop lets the remaining arms overshoot by one round, the same class of
        overshoot as the samples already in flight when the cap is crossed. The prisma
        gate sits above the dispatch so no provider spend happens without a place to
        record the outcome, and the budget read lives here rather than in the success
        hook."""
        prisma: Final = self._prisma_provider()
        if prisma is None:
            self._record_funnel(job.id, "withheld")
            return
        if await _key_or_team_is_over_budget(parent_metadata):
            self._record_funnel(job.id, "withheld")
            return
        if job.max_budget is not None:
            try:
                spend: Final = await self._read_job_spend(_job_spend_counter_key(job.id), job.spend, job.max_budget)
            except Exception as e:  # noqa: BLE001  # unverifiable budget: skip the sample rather than spend on it
                verbose_logger.warning("shadow_eval: budget unverifiable for %s, sample skipped: %s", job.id, e)
                self._record_funnel(job.id, "withheld")
                return
            if spend >= job.max_budget:
                self._record_funnel(job.id, "withheld")
                return
        for arm_router in job.arm_router_names:
            await self._run_shadow_arm(
                prisma=prisma,
                job=job,
                arm_router=arm_router,
                request_id=request_id,
                messages=messages,
                real_text=real_text,
                real_model=real_model,
                real_cost=real_cost,
                real_classifier_cost=real_classifier_cost,
                real_cache_hit=real_cache_hit,
                control_tier=control_tier,
                shadow_params=shadow_params,
                parent_metadata=parent_metadata,
            )

    async def _run_shadow_arm(
        self,
        prisma: "PrismaClient",
        job: ActiveShadowEvalJob,
        arm_router: str,
        request_id: str,
        messages: Sequence[Mapping[str, object]],
        real_text: str,
        real_model: str,
        real_cost: float,
        real_classifier_cost: float,
        real_cache_hit: bool,
        control_tier: str | None,
        shadow_params: Mapping[str, object],
        parent_metadata: Mapping[str, object],
    ) -> None:
        """One arm's pipeline: shadow call -> blind judge -> one attempt row, every exit
        recording this arm's outcome, so one arm's fault never silences a sibling arm."""
        try:
            shadow: Final = await self._call_router_shadow(
                job.arm_target(arm_router), messages, shadow_params, parent_metadata
            )
        except Exception as e:  # noqa: BLE001  # detached task: nothing billed yet, record and never raise
            verbose_logger.debug("shadow_eval: pipeline failed for %s: %s", request_id, e)
            await self._record_attempt(
                prisma,
                job,
                request_id,
                control_tier,
                router_name=arm_router,
                outcome="error",
                error=f"pipeline error: {e}",
                real_cost=real_cost,
                real_classifier_cost=real_classifier_cost,
                real_cache_hit=real_cache_hit,
            )
            return
        if isinstance(shadow, _CallFailure):
            await self._record_attempt(
                prisma,
                job,
                request_id,
                control_tier,
                router_name=arm_router,
                outcome="error",
                error=shadow.error,
                shadow_cost=shadow.cost,
                shadow_classifier_cost=shadow.classifier_cost,
                real_cost=real_cost,
                real_classifier_cost=real_classifier_cost,
                real_cache_hit=real_cache_hit,
            )
            return
        # From here the shadow call has billed, so every exit records its cost.
        try:
            verdict: Final = (
                await self._call_judge(
                    judge_model=job.judge_model,
                    messages=messages,
                    real_text=real_text,
                    shadow_text=shadow.text,
                    tools=shadow_params.get("tools"),
                    parent_metadata=parent_metadata,
                )
                if job.rubric is None
                else await self._call_rubric_judge(
                    judge_model=job.judge_model,
                    rubric=job.rubric,
                    messages=messages,
                    real_text=real_text,
                    shadow_text=shadow.text,
                    tools=shadow_params.get("tools"),
                    parent_metadata=parent_metadata,
                )
            )
            if isinstance(verdict, _CallFailure):
                await self._record_attempt(
                    prisma,
                    job,
                    request_id,
                    control_tier,
                    router_name=arm_router,
                    outcome="error",
                    error=verdict.error,
                    shadow=shadow,
                    judge_cost=verdict.cost,
                    shadow_cost=shadow.cost,
                    shadow_classifier_cost=shadow.classifier_cost,
                    real_cost=real_cost,
                    real_classifier_cost=real_classifier_cost,
                    real_cache_hit=real_cache_hit,
                )
                return
            await self._record_attempt(
                prisma,
                job,
                request_id,
                control_tier,
                router_name=arm_router,
                outcome=verdict.preference,
                shadow=shadow,
                real_model=real_model,
                confidence=verdict.confidence,
                grades=(
                    (verdict.real_grade, verdict.shadow_grade) if isinstance(verdict, _RubricJudgeVerdict) else None
                ),
                judge_cost=verdict.cost,
                shadow_cost=shadow.cost,
                shadow_classifier_cost=shadow.classifier_cost,
                real_cost=real_cost,
                real_classifier_cost=real_classifier_cost,
                real_cache_hit=real_cache_hit,
            )
        except Exception as e:  # noqa: BLE001  # detached task: the shadow call billed, record its cost, never raise
            verbose_logger.debug("shadow_eval: pipeline failed for %s: %s", request_id, e)
            await self._record_attempt(
                prisma,
                job,
                request_id,
                control_tier,
                router_name=arm_router,
                outcome="error",
                error=f"pipeline error: {e}",
                shadow=shadow,
                shadow_cost=shadow.cost,
                shadow_classifier_cost=shadow.classifier_cost,
                real_cost=real_cost,
                real_classifier_cost=real_classifier_cost,
                real_cache_hit=real_cache_hit,
            )

    async def _record_attempt(
        self,
        prisma: "PrismaClient | None",
        job: ActiveShadowEvalJob,
        request_id: str,
        control_tier: str | None,
        *,
        router_name: str,
        outcome: str,
        real_cost: float,
        real_classifier_cost: float,
        real_cache_hit: bool,
        shadow: _ShadowResponse | None = None,
        real_model: str = "",
        confidence: float | None = None,
        judge_cost: float = 0.0,
        shadow_cost: float = 0.0,
        shadow_classifier_cost: float = 0.0,
        error: str | None = None,
        grades: tuple[int, int] | None = None,
    ) -> None:
        eval_spend: Final = judge_cost + shadow_cost + shadow_classifier_cost
        if eval_spend > 0:
            await self._write_job_spend(_job_spend_counter_key(job.id), eval_spend)
        if prisma is None:
            return
        try:
            await _shadow_eval_attempt_table(prisma).create(
                data={
                    "job_id": job.id,
                    "request_id": request_id,
                    "router_name": router_name,
                    "outcome": outcome,
                    "tier": control_tier if job.direction == "reverse" else (shadow.tier if shadow else None),
                    "real_model": real_model or None,
                    "shadow_model": shadow.model if shadow else None,
                    "confidence": confidence,
                    "judge_cost": judge_cost,
                    "shadow_cost": shadow_cost,
                    "shadow_classifier_cost": shadow_classifier_cost,
                    "real_cost": real_cost,
                    "real_classifier_cost": real_classifier_cost,
                    "real_cache_hit": real_cache_hit,
                    "error": error[:_MAX_ERROR_CHARS] if error else None,
                    **({"real_grade": grades[0], "shadow_grade": grades[1]} if grades is not None else {}),
                }
            )
        except Exception as e:  # noqa: BLE001  # a lost row degrades sample size, nothing can disagree with it
            verbose_logger.debug("shadow_eval: attempt write failed for %s: %s", request_id, e)

    async def _call_router_shadow(
        self,
        target_model: str,
        messages: Sequence[Mapping[str, object]],
        shadow_params: Mapping[str, object],
        parent_metadata: Mapping[str, object],
    ) -> "_ShadowResponse | _CallFailure":
        """Send the prompt through the arm nobody was served: the auto-router under
        evaluation, or a reverse job's fixed baseline model. The metadata carries the
        shadowed key's identity (spend attribution) and receives a routing decision
        write-back, which a plain baseline model simply never makes."""
        router: Final = self._router_provider()
        if router is None:
            return _CallFailure("no router configured on this pod")
        shadow_metadata: Final[dict[str, object]] = (  # mutable-ok: router writes its routing decision back
            sanitized_forwardable_call_metadata(parent_metadata, SHADOW_EVAL_ROUTER_CALL_ORIGIN)
        )
        try:
            response: Final = await router.acompletion(
                model=target_model,
                messages=[dict(m) for m in messages],  # pyright: ignore[reportArgumentType]  # snapshot of the SDK's own message dicts
                metadata=shadow_metadata,
                num_retries=0,
                fallbacks=[],
                **shadow_params,
            )
        except Exception as e:  # noqa: BLE001  # provider errors become error rows, not crashes
            verbose_logger.debug("shadow_eval: router call failed: %s", e)
            return _CallFailure(
                f"shadow router call failed: {_failure_detail(e)}",
                classifier_cost=_decision_classifier_cost(shadow_metadata),
            )
        text: Final = _chat_final_text(response)
        routed_model: Final = str(
            getattr(response, "model", None) or _routing_decision(shadow_metadata).get("routed_model") or ""
        )
        if not text:
            return _CallFailure(
                _shadow_empty_reply_error(response, routed_model),
                cost=_call_cost(response),
                classifier_cost=_decision_classifier_cost(shadow_metadata),
            )
        return _ShadowResponse(
            text=text,
            model=routed_model,
            tier=_routed_tier(shadow_metadata),
            cost=_call_cost(response),
            classifier_cost=_decision_classifier_cost(shadow_metadata),
        )

    async def _judge_reply(
        self,
        judge_model: str,
        system_prompt: str,
        response_format: Mapping[str, object] | None,
        messages: Sequence[Mapping[str, object]],
        real_text: str,
        shadow_text: str,
        tools: object,
        parent_metadata: Mapping[str, object],
        call_failure: Callable[[Exception], str],
    ) -> "_JudgeReply | _CallFailure":
        """One blind judge call with A/B labels randomized to cancel position bias. Both
        arms were offered the same tools, so the judge is shown their definitions too: a
        tool call is only assessable against what else was available to call instead."""
        real_is_a: Final = self._draw_real_is_a()
        response_a: Final = real_text if real_is_a else shadow_text
        response_b: Final = shadow_text if real_is_a else real_text

        conversation: Final = "\n".join(
            f"{str(m.get('role', 'user')).upper()}: {extract_text_from_content(m.get('content'))}"
            for m in messages
            if m.get("content") is not None
        )
        judge_metadata: Final = sanitized_forwardable_call_metadata(parent_metadata, SHADOW_EVAL_JUDGE_CALL_ORIGIN)
        judge_messages: Final = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": _judge_user_prompt(conversation, response_a, response_b, _tool_definitions_text(tools)),
            },
        ]
        try:
            response: Final = await judge_acompletion(
                self._router_provider(),
                judge_model,
                judge_messages,  # pyright: ignore[reportArgumentType]  # plain SDK message dicts
                team_id=_forwarded_team_id(parent_metadata),
                temperature=0,
                max_tokens=JUDGE_MAX_OUTPUT_TOKENS,
                response_format=response_format,
                metadata=judge_metadata,
            )
        except Exception as e:  # noqa: BLE001  # judge outages become error rows, not crashes
            verbose_logger.debug("shadow_eval: judge call failed: %s", e)
            return _CallFailure(call_failure(e))
        return _JudgeReply(response=response, real_is_a=real_is_a)

    async def _call_judge(
        self,
        judge_model: str,
        messages: Sequence[Mapping[str, object]],
        real_text: str,
        shadow_text: str,
        tools: object,
        parent_metadata: Mapping[str, object],
    ) -> "_JudgeVerdict | _CallFailure":
        reply: Final = await self._judge_reply(
            judge_model,
            PAIRWISE_JUDGE_SYSTEM_PROMPT,
            PAIRWISE_JUDGE_RESPONSE_FORMAT,
            messages,
            real_text,
            shadow_text,
            tools,
            parent_metadata,
            _legacy_judge_call_failure,
        )
        if isinstance(reply, _CallFailure):
            return reply
        response: Final = reply.response
        try:
            raw: Final = response["choices"][0]["message"]["content"] or ""
            verdict: Final = PairwiseVerdict.model_validate(parse_json_verdict(raw))
        except Exception as e:  # noqa: BLE001  # malformed verdicts become error rows
            verbose_logger.debug("shadow_eval: unparseable judge verdict: %s", e)
            return _CallFailure(
                f"unparseable judge verdict: {e}; {_judge_reply_shape(response)}", cost=_call_cost(response)
            )
        return _JudgeVerdict(
            preference=_unmask_preference(verdict.preference, reply.real_is_a),
            confidence=max(0.0, min(1.0, verdict.confidence)),
            cost=_call_cost(response),
        )

    async def _call_rubric_judge(
        self,
        judge_model: str,
        rubric: str,
        messages: Sequence[Mapping[str, object]],
        real_text: str,
        shadow_text: str,
        tools: object,
        parent_metadata: Mapping[str, object],
    ) -> "_RubricJudgeVerdict | _CallFailure":
        """The pairwise judge plus a grade per response. The whole verdict validates before
        anything counts, so a malformed grade is an error row carrying the judge's cost,
        never a preference-only or defaulted verdict. Errors name the invalid fields and the
        reply's shape, never the reply or the rubric."""
        reply: Final = await self._judge_reply(
            judge_model,
            rubric_judge_system_prompt(rubric),
            RUBRIC_JUDGE_RESPONSE_FORMAT,
            messages,
            real_text,
            shadow_text,
            tools,
            parent_metadata,
            _rubric_judge_call_failure,
        )
        if isinstance(reply, _CallFailure):
            return reply
        response: Final = reply.response
        try:
            raw: Final = response["choices"][0]["message"]["content"] or ""
            verdict: Final = RubricVerdict.model_validate(parse_json_verdict(raw))
        except Exception as e:  # noqa: BLE001  # malformed verdicts become error rows
            verbose_logger.debug("shadow_eval: unparseable rubric verdict: %s", type(e).__name__)
            return _CallFailure(
                f"unparseable rubric verdict; {_invalid_verdict_detail(e)}, {_judge_reply_shape(response)}",
                cost=_call_cost(response),
            )
        return _RubricJudgeVerdict(
            preference=_unmask_preference(verdict.preference, reply.real_is_a),
            confidence=max(0.0, min(1.0, verdict.confidence)),
            cost=_call_cost(response),
            real_grade=verdict.grade_a if reply.real_is_a else verdict.grade_b,
            shadow_grade=verdict.grade_b if reply.real_is_a else verdict.grade_a,
        )


_EMPTY_JOBS: Final[Mapping[tuple[str, str], tuple[ActiveShadowEvalJob, ...]]] = MappingProxyType({})


def _default_prisma_provider() -> "PrismaClient | None":
    try:
        from litellm.proxy.proxy_server import prisma_client
    except ImportError:
        return None
    return prisma_client
