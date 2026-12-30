from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial, reduce
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    TypeAlias,
    TypeVar,
    cast,
)

from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm._internal_context import resent_on
from litellm._logging import verbose_logger
from litellm.caching.caching import with_caller_message_count
from litellm.constants import OPENAI_CHAT_COMPLETION_PARAMS
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_value
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
from litellm.litellm_core_utils.model_param_helper import peek_reasoning_summary_aliases
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    is_encrypted_reasoning_block,
    rejects_encrypted_reasoning,
    thinking_blocks_with_encrypted_reasoning,
    warn_resending_without_rejected_reasoning,
)
from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_effort_level
from litellm.litellm_core_utils.tool_fields import (
    ROUTES_WITHOUT_MCP_SERVERS,
    drop_policy,
    drops_mcp_servers,
    tools_with_one_claude_toolset,
    tools_without_claude_toolsets,
    tools_without_mcp_servers,
)
from litellm.llms.anthropic.common_utils import (
    is_anthropic_tool_use_id_pattern_error,
    messages_with_renamed_tool_use_ids,
    strip_encrypted_reasoning_blocks_from_anthropic_messages,
    strip_unsignable_thinking_blocks_for_claude,
)
from litellm.llms.anthropic.messages.adapters.transformation import (
    AnthropicAdapter,
    ChatRouteInputs,
    LiteLLMAnthropicMessagesAdapter,
    derived_cache_key_meets_a_chat_endpoint_that_refuses_it,
    openai_thinking_routes_to_responses,
)
from litellm.llms.anthropic.messages.context_management import (
    AnthropicContextManagementError,
    PolyfillResult,
    apply_context_management,
)
from litellm.llms.anthropic.messages.convertible_blocks import reject_malformed_text
from litellm.llms.anthropic.messages.safeguards import (
    SafeguardsEvaluator,
    build_safeguards_evaluator,
    read_classifier_model_setting,
    requested_dangerous_tool_use,
    with_safeguard_results,
)
from litellm.llms.anthropic.messages.utils import (
    KNOWN_REASONING_EFFORTS,
    REASONING_EFFORT_OFF,
    RESPONSES_API_PROVIDERS,
    ProxySubCallLoggingKwargs,
    anthropic_tool_choice_to_send,
    current_messages_key_hash_stamp,
    drops_off_switch,
    is_reasoning_auto_summary_enabled,
    is_unconfirmed_none,
    litellm_logging_obj_from_kwargs,
    local_model_name,
    preserving_original_request_for_replay,
    proxy_sub_call_logging_kwargs,
    proxy_sub_call_trace_id,
    record_recovered_messages_adapter_error,
    requested_reasoning_summary,
)
from litellm.llms.bedrock.common_utils import (
    BEDROCK_CONVERSE_ROUTE_PREFIX,
    BedrockModelInfo,
    bedrock_capability_model,
    bedrock_deployment_may_serve_claude,
    get_bedrock_base_model,
)
from litellm.types.integrations.custom_logger import CONVERTED_STREAM_KEYS
from litellm.types.llms.anthropic import AnthropicMessagesRequestOptionalParams
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
)
from litellm.types.llms.openai import OpenAIWebSearchOptions, ResponsesAPIOptionalRequestParams
from litellm.types.utils import ModelResponse

if TYPE_CHECKING:
    from litellm.chat_completions.dispatch import ChatResult
    from litellm.router import Router
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

# Anthropic-only keys already mapped by the translator; strip on extra_kwargs re-merge.
ANTHROPIC_ONLY_REQUEST_KEYS: Final[frozenset[str]] = frozenset({"output_config", "safeguards"})
# Dropping one would answer from a region the caller ruled out, so the provider refuses it instead.
_DATA_RESIDENCY_FIELDS: Final[frozenset[str]] = frozenset({"inference_geo"})
_MESSAGES_FIELDS_WITHOUT_RESPONSES_EQUIVALENT: Final = frozenset(
    AnthropicMessagesRequestOptionalParams.__annotations__
).difference(ResponsesAPIOptionalRequestParams.__annotations__, OPENAI_CHAT_COMPLETION_PARAMS, _DATA_RESIDENCY_FIELDS)
_REQUEST_KWARGS: Final = TypeAdapter(Mapping[str, object])
_PREPARED_REQUEST_PARAMS: Final = frozenset(
    {
        "max_tokens",
        "messages",
        "model",
        "metadata",
        "stop_sequences",
        "stream",
        "system",
        "temperature",
        "thinking",
        "tool_choice",
        "tools",
        "top_k",
        "top_p",
        "output_format",
    }
)

_AnthropicMessages: TypeAlias = "list[dict[str, object]]"
_AnthropicSystem: TypeAlias = "str | list[dict[str, object]] | None"
_ContextManagementSpec: TypeAlias = "dict[str, object] | list[dict[str, object]] | None"


class _CompletionKwargs(TypedDict, total=False, extra_items=object):
    model: str
    custom_llm_provider: str


_ANTHROPIC_MESSAGES: Final = TypeAdapter(list[dict[str, object]])
_PrepareReplay: TypeAlias = "Callable[[_AnthropicMessages], _CompletionKwargs]"


@dataclass(frozen=True, slots=True)
class _ChatTargetReasoning:
    effort: str
    summary: str | None = None


def model_info_with_request_base_model(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    model_info: Final = as_str_mapping(kwargs.get("model_info"))
    base_model: Final = kwargs.get("base_model")
    if not isinstance(base_model, str) or not base_model:
        return model_info
    return {**(model_info or {}), "base_model": base_model}


def _is_claude_on_bedrock_converse(
    model: str, target_provider: str | None, deployment_model_info: Mapping[str, object] | None
) -> bool:
    return (
        target_provider == "bedrock"
        and model.removeprefix("bedrock/").startswith(BEDROCK_CONVERSE_ROUTE_PREFIX)
        and get_bedrock_base_model(
            bedrock_capability_model(
                model, None if deployment_model_info is None else deployment_model_info.get("base_model")
            )
        ).startswith("anthropic.claude")
    )


_ToolT = TypeVar("_ToolT")


def carries_claude_toolsets(
    model: str, target_provider: str | None, deployment_model_info: Mapping[str, object] | None
) -> bool:
    route_model: Final = model.removeprefix("bedrock/")
    return (
        target_provider == "bedrock"
        and BedrockModelInfo.get_bedrock_route(route_model) in ("converse", "converse_like")
        and bedrock_deployment_may_serve_claude(
            route_model, None if deployment_model_info is None else deployment_model_info.get("base_model")
        )
    )


def tools_with_claude_toolsets_checked(
    tools: Sequence[_ToolT] | None,
    model: str,
    route: str,
    *,
    drop_params: bool,
    carries_claude_toolsets: bool,
) -> Sequence[_ToolT] | None:
    if tools is None:
        return None
    if carries_claude_toolsets:
        return tools_with_one_claude_toolset(tools, model=model, route="bedrock")
    return tools_without_claude_toolsets(tools, model=model, route=route, drop_params=drop_params)


def _fields_the_responses_bridge_cannot_send(completion_kwargs: _CompletionKwargs) -> Sequence[str]:
    from litellm.responses.bridge_check import chat_request_ends_in_responses_api

    sent_fields: Final = sorted(_MESSAGES_FIELDS_WITHOUT_RESPONSES_EQUIVALENT.intersection(completion_kwargs))
    return sent_fields if sent_fields and chat_request_ends_in_responses_api(completion_kwargs) else ()


def _completion_text(completion_kwargs: _CompletionKwargs, key: str) -> str:
    value: Final = completion_kwargs.get(key)
    return value if isinstance(value, str) else ""


def _message_carries_encrypted_reasoning(message: object) -> bool:
    mapping: Final = as_str_mapping(message)
    if mapping is None:
        return False
    blocks: Final = thinking_blocks_with_encrypted_reasoning(
        mapping.get("thinking_blocks"), mapping.get("reasoning_items")
    )
    return any(is_encrypted_reasoning_block(block) for block in blocks)


def _sends_encrypted_reasoning(completion_kwargs: _CompletionKwargs) -> bool:
    messages: Final = as_object_list(completion_kwargs.get("messages")) or ()
    return any(_message_carries_encrypted_reasoning(message) for message in messages)


def _rejects_encrypted_reasoning(error: litellm.BadRequestError) -> bool:
    return rejects_encrypted_reasoning(error.code, error.body, str(error))


def _is_rejected_reasoning(error: Exception) -> bool:
    return isinstance(error, litellm.BadRequestError) and _rejects_encrypted_reasoning(error)


def resent_without_rejected_reasoning(sent_encrypted_reasoning: bool) -> AbstractContextManager[None]:
    return resent_on(_is_rejected_reasoning) if sent_encrypted_reasoning else nullcontext()


def messages_without_rejected_reasoning(
    messages: Sequence[Mapping[str, object]],
    error: litellm.BadRequestError,
    *,
    sent_encrypted_reasoning: bool,
    provider: str,
    model: str,
) -> "_AnthropicMessages | None":
    if not sent_encrypted_reasoning or not _rejects_encrypted_reasoning(error):
        return None
    warn_resending_without_rejected_reasoning(
        provider=provider, model=model, status_code=error.status_code, code=error.code, body=error.body, text=str(error)
    )
    return _ANTHROPIC_MESSAGES.validate_python(
        strip_encrypted_reasoning_blocks_from_anthropic_messages([dict(message) for message in messages])
    )


def _messages_without_rejected_reasoning(
    messages: _AnthropicMessages,
    error: litellm.BadRequestError,
    completion_kwargs: _CompletionKwargs,
    sent_encrypted_reasoning: bool,
) -> "_AnthropicMessages | None":
    return messages_without_rejected_reasoning(
        messages,
        error,
        sent_encrypted_reasoning=sent_encrypted_reasoning,
        provider=_completion_text(completion_kwargs, "custom_llm_provider"),
        model=_completion_text(completion_kwargs, "model"),
    )


def _messages_with_renamed_tool_use_ids(messages: _AnthropicMessages, error: Exception) -> "_AnthropicMessages | None":
    renamed: Final = (
        messages_with_renamed_tool_use_ids(messages)
        if isinstance(error, litellm.BadRequestError) and is_anthropic_tool_use_id_pattern_error(str(error))
        else None
    )
    return None if renamed is None else _ANTHROPIC_MESSAGES.validate_python(list(renamed))


def _is_resent_rejection(messages: _AnthropicMessages, sent_encrypted_reasoning: bool, error: Exception) -> bool:
    return (sent_encrypted_reasoning and _is_rejected_reasoning(error)) or (
        _messages_with_renamed_tool_use_ids(messages, error) is not None
    )


@dataclass(frozen=True, slots=True)
class _MessagesReplay:
    trigger: str
    messages: _AnthropicMessages


def _replayed_messages(
    messages: _AnthropicMessages,
    error: litellm.BadRequestError,
    completion_kwargs: _CompletionKwargs,
    sent_encrypted_reasoning: bool,
) -> _MessagesReplay | None:
    without_reasoning: Final = _messages_without_rejected_reasoning(
        messages, error, completion_kwargs, sent_encrypted_reasoning
    )
    if without_reasoning is not None:
        return _MessagesReplay(trigger="rejected_encrypted_reasoning_strip", messages=without_reasoning)
    renamed_tool_ids: Final = _messages_with_renamed_tool_use_ids(messages, error)
    if renamed_tool_ids is not None:
        return _MessagesReplay(trigger="tool_use_id_rename", messages=renamed_tool_ids)
    return None


async def _acompletion_without_rejected_reasoning(
    completion_kwargs: _CompletionKwargs,
    messages: _AnthropicMessages,
    prepare_replay: _PrepareReplay,
) -> tuple[_CompletionKwargs, "ChatResult"]:
    sent_encrypted_reasoning: Final = _sends_encrypted_reasoning(completion_kwargs)
    try:
        with resent_on(partial(_is_resent_rejection, messages, sent_encrypted_reasoning)):
            return completion_kwargs, await litellm.acompletion(**completion_kwargs)
    except litellm.BadRequestError as error:
        replay: Final = _replayed_messages(messages, error, completion_kwargs, sent_encrypted_reasoning)
        if replay is None:
            raise
        replay_kwargs: Final = prepare_replay(replay.messages)
        logging_obj: Final = litellm_logging_obj_from_kwargs(completion_kwargs)
        record_recovered_messages_adapter_error(
            logging_obj=logging_obj,
            error=error,
            trigger=replay.trigger,
            model=_completion_text(completion_kwargs, "model"),
            retried_request_kwargs=replay_kwargs,
        )
        with preserving_original_request_for_replay(logging_obj):
            return replay_kwargs, await litellm.acompletion(**replay_kwargs)


def _completion_without_rejected_reasoning(
    completion_kwargs: _CompletionKwargs,
    messages: _AnthropicMessages,
    prepare_replay: _PrepareReplay,
) -> tuple[_CompletionKwargs, "ChatResult | Coroutine[object, object, ChatResult]"]:
    sent_encrypted_reasoning: Final = _sends_encrypted_reasoning(completion_kwargs)
    try:
        with resent_on(partial(_is_resent_rejection, messages, sent_encrypted_reasoning)):
            return completion_kwargs, litellm.completion(**completion_kwargs)
    except litellm.BadRequestError as error:
        replay: Final = _replayed_messages(messages, error, completion_kwargs, sent_encrypted_reasoning)
        if replay is None:
            raise
        replay_kwargs: Final = prepare_replay(replay.messages)
        logging_obj: Final = litellm_logging_obj_from_kwargs(completion_kwargs)
        record_recovered_messages_adapter_error(
            logging_obj=logging_obj,
            error=error,
            trigger=replay.trigger,
            model=_completion_text(completion_kwargs, "model"),
            retried_request_kwargs=replay_kwargs,
        )
        with preserving_original_request_for_replay(logging_obj):
            return replay_kwargs, litellm.completion(**replay_kwargs)


def _is_compaction_block(block: object) -> bool:
    mapping: Final = as_str_mapping(block)
    return mapping is not None and mapping.get("type") == "compaction"


def _messages_have_compaction_block(messages: _AnthropicMessages) -> bool:
    """Return True when any message carries a ``compaction`` content block."""
    return any(
        any(map(_is_compaction_block, content))
        for msg in messages
        if (content := as_object_list(msg.get("content"))) is not None
    )


def _proxy_router_fallback() -> "Router | None":
    try:
        from litellm.proxy.proxy_server import llm_router as _proxy_router
    except Exception:
        return None
    return _proxy_router


def _router_or_proxy_fallback(requested: "Router | None") -> "Router | None":
    return requested if requested is not None else _proxy_router_fallback()


def _extract_proxy_litellm_metadata(
    kwargs: Mapping[str, object],
) -> "tuple[dict[str, object], UserAPIKeyAuth | None] | tuple[None, None]":
    """Return ``(kwargs["litellm_metadata"], its user_api_key_auth)`` when it's a dict; ``(None, None)`` otherwise.

    The proxy attaches its auth/spend-attribution fields (``user_api_key``,
    ``user_api_key_team_id``, ``litellm_call_id``, the full ``UserAPIKeyAuth``
    object under ``user_api_key_auth``, ...) to ``data["litellm_metadata"]``
    for ``/v1/messages`` (see
    ``LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata`` and
    ``LITELLM_METADATA_ROUTES``). The Anthropic-shape ``metadata`` arg only
    carries ``user_id`` and must not be conflated. Returns ``None`` for SDK
    callers that bypass the proxy entirely.
    """
    litellm_metadata: Final = kwargs.get("litellm_metadata")
    if not isinstance(litellm_metadata, dict):
        return None, None
    user_api_key_auth: Final[UserAPIKeyAuth | None] = litellm_metadata.get("user_api_key_auth")
    return litellm_metadata, user_api_key_auth


def _requested_router(kwargs: Mapping[str, object]) -> "Router | None":
    from litellm.router import Router

    requested: Final = kwargs.get("litellm_router")
    return requested if isinstance(requested, Router) else None


def request_safeguards_evaluator(
    kwargs: Mapping[str, object], messages: Sequence[Mapping[str, object]]
) -> SafeguardsEvaluator | None:
    safeguards: Final = kwargs.get("safeguards")
    if requested_dangerous_tool_use(safeguards) is None or read_classifier_model_setting() is None:
        return None
    proxy_litellm_metadata, user_api_key_auth = _extract_proxy_litellm_metadata(kwargs)
    return build_safeguards_evaluator(
        safeguards=safeguards,
        messages=messages,
        litellm_metadata=proxy_litellm_metadata,
        user_api_key_auth=user_api_key_auth,
        llm_router=_router_or_proxy_fallback(_requested_router(kwargs)),
        logging_kwargs=proxy_sub_call_logging_kwargs(kwargs),
        parent_trace_id=proxy_sub_call_trace_id(kwargs),
    )


async def prepare_context_managed_request(
    *,
    model: str,
    messages: _AnthropicMessages,
    tools: list[dict[str, object]] | None,
    system: _AnthropicSystem,
    context_management_spec: _ContextManagementSpec,
    litellm_metadata: dict[str, object] | None,
    additional_drop_params: object,
    llm_router: "Router | None",
    user_api_key_auth: "UserAPIKeyAuth | None" = None,
    sub_call_logging_kwargs: ProxySubCallLoggingKwargs | None = None,
    parent_trace_id: str | None = None,
    count_only: bool = False,
    drop_invalid_edits: bool = False,
) -> PolyfillResult | None:
    """Apply client compaction history, then optional context_management polyfill."""
    from litellm.llms.anthropic.messages.context_management.editors.compact import (
        apply_client_compaction_block_history,
        slice_around_compaction_block,
    )

    # Skip the client-history pre-processing when a ``compact_20260112``
    # polyfill spec will run: that editor already slices around any client-sent
    # compaction block in its Phase A (and uses the full post-compaction tail
    # for its token-threshold check). Pre-collapsing to just the latest user
    # question here would starve the polyfill of conversation context and
    # silently drop intermediate turns.
    polyfill_will_run: Final = _polyfill_will_run(
        context_management_spec=context_management_spec,
        additional_drop_params=additional_drop_params,
    )

    if polyfill_will_run:
        history_result: PolyfillResult | None = None
        working_messages: _AnthropicMessages = list(slice_around_compaction_block(messages)[0])
        working_system: _AnthropicSystem = system
    else:
        history_result = apply_client_compaction_block_history(
            messages=messages,
            system=system,
        )
        working_messages = history_result.messages if history_result is not None else messages
        working_system = history_result.system if history_result is not None else system

    polyfill_result: Final = await _run_polyfill_if_enabled(
        model=model,
        messages=working_messages,
        tools=tools,
        system=working_system,
        context_management_spec=context_management_spec,
        litellm_metadata=litellm_metadata,
        additional_drop_params=additional_drop_params,
        llm_router=llm_router,
        user_api_key_auth=user_api_key_auth,
        sub_call_logging_kwargs=sub_call_logging_kwargs,
        parent_trace_id=parent_trace_id,
        count_only=count_only,
        drop_invalid_edits=drop_invalid_edits,
    )

    if polyfill_result is not None:
        return polyfill_result

    # Safety net: if we skipped client-history pre-processing because a
    # ``compact_20260112`` polyfill was expected to handle the compaction
    # block itself but the polyfill ultimately did not produce a result
    # (e.g. it crashed and was best-effort swallowed in
    # ``_run_polyfill_if_enabled``), apply the slice-only fallback now so
    # Anthropic-specific ``compaction`` content blocks don't leak through
    # to non-Anthropic backends that would reject them.
    if polyfill_will_run and history_result is None:
        history_result = apply_client_compaction_block_history(
            messages=messages,
            system=system,
        )
    return history_result


def _polyfill_will_run(
    *,
    context_management_spec: _ContextManagementSpec,
    additional_drop_params: object,
) -> bool:
    """Return True when ``compact_20260112`` will run via the polyfill dispatcher.

    Mirrors the gating in ``_run_polyfill_if_enabled``: an empty spec or an
    explicit ``context_management`` entry in ``additional_drop_params``
    short-circuits the polyfill. The pre-processing skip only applies when the
    dispatcher will actually invoke ``apply_compact_20260112`` (which has its
    own compaction-block slicing).
    """
    edits: Final = _normalize_spec_edits(
        context_management_spec=context_management_spec,
        additional_drop_params=additional_drop_params,
    )
    if edits is None:
        return False

    from litellm.llms.anthropic.messages.context_management.constants import (
        COMPACT_EDIT_TYPE,
    )

    return any(edit.get("type") == COMPACT_EDIT_TYPE for edit in edits)


def _spec_has_non_compact_edits(
    *,
    context_management_spec: _ContextManagementSpec,
    additional_drop_params: object,
) -> bool:
    """Return True when the spec includes edits other than ``compact_20260112``.

    Used to decide whether a polyfill failure can be silently swallowed
    (compact-only specs have a safe compaction-block slicing fallback) or
    must be surfaced (other editors like ``clear_tool_uses_20250919`` have
    no slice-only fallback and would otherwise be dropped without notice).
    """
    edits: Final = _normalize_spec_edits(
        context_management_spec=context_management_spec,
        additional_drop_params=additional_drop_params,
    )
    if edits is None:
        return False

    from litellm.llms.anthropic.messages.context_management.constants import (
        COMPACT_EDIT_TYPE,
    )

    return any(isinstance(edit.get("type"), str) and edit.get("type") != COMPACT_EDIT_TYPE for edit in edits)


def context_management_explicitly_dropped(additional_drop_params: object) -> bool:
    """True when the caller opted out of context_management via ``additional_drop_params``.

    ``drop_params`` deliberately does NOT gate the polyfill: ``context_management``
    is a LiteLLM-supported param (native on Anthropic, polyfilled elsewhere), and
    ``drop_params`` only exists to drop genuinely unsupported params.
    """
    return isinstance(additional_drop_params, list) and "context_management" in additional_drop_params


def _normalize_spec_edits(
    *,
    context_management_spec: _ContextManagementSpec,
    additional_drop_params: object,
) -> list[dict[str, object]] | None:
    """Return the normalized ``edits`` list, or ``None`` if the polyfill won't run.

    Delegates spec-shape normalization to the dispatcher's ``normalize_spec``
    so the prediction here can't drift from what the dispatcher actually does.
    """
    if not context_management_spec:
        return None

    if context_management_explicitly_dropped(additional_drop_params):
        return None

    from litellm.llms.anthropic.messages.context_management.dispatcher import (
        normalize_spec,
    )

    try:
        return normalize_spec(context_management_spec)
    except Exception:
        return None


async def _run_polyfill_if_enabled(
    *,
    model: str,
    messages: _AnthropicMessages,
    tools: list[dict[str, object]] | None,
    system: _AnthropicSystem,
    context_management_spec: _ContextManagementSpec,
    litellm_metadata: dict[str, object] | None,
    additional_drop_params: object,
    llm_router: "Router | None",
    user_api_key_auth: "UserAPIKeyAuth | None" = None,
    sub_call_logging_kwargs: ProxySubCallLoggingKwargs | None = None,
    parent_trace_id: str | None = None,
    count_only: bool = False,
    drop_invalid_edits: bool = False,
) -> PolyfillResult | None:
    """Run the async context_management polyfill if a spec is present.

    Returns ``None`` when the spec is empty or ``context_management`` is
    listed in ``additional_drop_params`` (the explicit opt-out; ``drop_params``
    does not disable a valid spec because context_management is a supported
    param). Raises ``AnthropicContextManagementError`` so the /v1/messages
    endpoint can emit an Anthropic-format 400, unless ``drop_invalid_edits``
    (``drop_params``) drops what is invalid: the malformed fields of a
    ``clear_tool_uses`` edit alone, or the whole spec for an invalid ``compact``
    trigger. All other
    exceptions are best-effort swallowed (matches v0 behavior).
    """
    if not context_management_spec:
        return None

    if context_management_explicitly_dropped(additional_drop_params):
        return None

    try:
        return await apply_context_management(
            model=model,
            messages=messages,
            tools=tools,
            system=system,
            context_management_spec=context_management_spec,
            litellm_metadata=litellm_metadata,
            llm_router=llm_router,
            user_api_key_auth=user_api_key_auth,
            sub_call_logging_kwargs=sub_call_logging_kwargs,
            parent_trace_id=parent_trace_id,
            count_only=count_only,
            drop_invalid_edits=drop_invalid_edits,
        )
    except AnthropicContextManagementError:
        if drop_invalid_edits:
            return None
        # Surface validation errors so the endpoint can emit an Anthropic-format
        # 400. Other exception types fall into the best-effort branch below.
        raise
    except Exception as e:
        log_failure: Final = verbose_logger.debug if count_only else verbose_logger.exception
        log_failure("context_management polyfill: skipping edits due to error: %s", e)
        # Best-effort swallow is only safe for compact-only specs, where the
        # caller's compaction-block-slicing safety net produces a correct
        # (if degraded) result. When the spec also requested non-compact
        # edits (e.g. ``clear_tool_uses_20250919``), the safety net does
        # NOT re-run those editors, so silently returning ``None`` would
        # drop them with no error surface. Raise instead so the endpoint
        # emits an Anthropic-format error.
        if _spec_has_non_compact_edits(
            context_management_spec=context_management_spec,
            additional_drop_params=additional_drop_params,
        ):
            raise AnthropicContextManagementError(
                status_code=500,
                message=f"context_management polyfill failed: {e}",
            ) from e
        return None


########################################################
# init adapter
ANTHROPIC_ADAPTER: Final = AnthropicAdapter()
########################################################


def _record_bridged_model_response(logging_obj: LiteLLMLoggingObject | None, completion_response: object) -> None:
    if logging_obj is not None and isinstance(completion_response, ModelResponse):
        logging_obj.record_bridged_model_response(completion_response)


_CONVERSE_STAMP_PROBE: Final[Mapping[str, object]] = MappingProxyType(
    {"metadata": {"user_id": ""}, "extra_body": {"metadata": {"user_id": ""}}}
)


def _drops_converse_stamp(param: object) -> bool:
    if not isinstance(param, str):
        return False
    return param in _CONVERSE_STAMP_PROBE or delete_nested_value(_CONVERSE_STAMP_PROBE, param) != dict(
        _CONVERSE_STAMP_PROBE
    )


class LiteLLMMessagesToCompletionTransformationHandler:
    @staticmethod
    def _target_takes_cache_key_hint(
        cache_key_hint: str,
        model: str,
        target_provider: str | None,
        deployment_model_info: Mapping[str, object] | None,
        route: ChatRouteInputs,
    ) -> bool:
        return LiteLLMAnthropicMessagesAdapter.supports_prompt_cache_key(
            cache_key_hint, model, target_provider, route.api_base
        ) and not derived_cache_key_meets_a_chat_endpoint_that_refuses_it(
            model, target_provider, deployment_model_info, route
        )

    @staticmethod
    def _route_openai_thinking_to_responses_api_if_needed(
        completion_kwargs: _CompletionKwargs,
        *,
        thinking: Mapping[str, object] | None,
    ) -> None:
        """
        When users call `litellm.anthropic.messages.*` with a non-Anthropic model and
        `thinking={"type": "enabled", ...}`, LiteLLM converts this into OpenAI
        `reasoning_effort`.

        For OpenAI models, Chat Completions typically does not return reasoning text
        (only token accounting). To return a thinking-like content block in the
        Anthropic response format, we route the request through OpenAI's Responses API.
        If the user provides a `summary` field in the thinking dict, it is passed
        through to the OpenAI reasoning params (opt-in per OpenAI spec).
        """
        model: Final = completion_kwargs.get("model")
        custom_llm_provider: Final = completion_kwargs.get("custom_llm_provider")
        api_base: Final = completion_kwargs.get("api_base")
        if not isinstance(model, str) or thinking is None:
            return
        if not openai_thinking_routes_to_responses(
            model,
            custom_llm_provider if isinstance(custom_llm_provider, str) else None,
            thinking,
            model_info_with_request_base_model(completion_kwargs),
            api_base if isinstance(api_base, str) else None,
        ):
            return

        if "responses/" not in model:
            completion_kwargs["model"] = f"openai/responses/{model.removeprefix('openai/')}"

        auto_summary: Final = is_reasoning_auto_summary_enabled()

        reasoning_effort: Final = completion_kwargs.get("reasoning_effort")
        summary: Final = thinking.get("summary")
        if isinstance(reasoning_effort, str) and reasoning_effort:
            reasoning_dict: Final[dict[str, object]] = {"effort": reasoning_effort}
            if summary:
                reasoning_dict["summary"] = summary
            elif auto_summary:
                reasoning_dict["summary"] = "detailed"
            completion_kwargs["reasoning_effort"] = reasoning_dict
        elif isinstance(reasoning_effort, dict):
            if "summary" not in reasoning_effort and "generate_summary" not in reasoning_effort:
                effective_summary: Final = summary if summary else ("detailed" if auto_summary else None)
                if effective_summary:
                    updated_reasoning_effort: Final = dict(reasoning_effort)
                    updated_reasoning_effort["summary"] = effective_summary
                    completion_kwargs["reasoning_effort"] = updated_reasoning_effort

    @staticmethod
    def _chat_target_reasoning(
        completion_kwargs: _CompletionKwargs,
        *,
        thinking: Mapping[str, object] | None,
    ) -> _ChatTargetReasoning | None:
        reasoning_effort: Final = completion_kwargs.get("reasoning_effort")
        if not thinking or reasoning_effort == REASONING_EFFORT_OFF:
            return None
        wraps_summary: Final = isinstance(reasoning_effort, dict) and "summary" in reasoning_effort
        requested_summary: Final = requested_reasoning_summary(thinking)
        if not wraps_summary and requested_summary is None:
            return None
        effort: Final[object] = (
            reasoning_effort.get("effort") if isinstance(reasoning_effort, dict) else reasoning_effort
        )
        model: Final = completion_kwargs.get("model")
        if not isinstance(effort, str) or not isinstance(model, str) or not model:
            return None
        custom_llm_provider: Final = completion_kwargs.get("custom_llm_provider")
        api_base: Final = completion_kwargs.get("api_base")
        api_key: Final = completion_kwargs.get("api_key")
        try:
            local_model, resolved_provider, _, resolved_api_base = litellm.utils.get_llm_provider(
                model=model,
                custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
                api_base=api_base if isinstance(api_base, str) else None,
                api_key=api_key if isinstance(api_key, str) else None,
            )
        except Exception:
            return None
        if resolved_provider == "litellm_proxy":
            return None
        from litellm.responses.bridge_check import (
            chat_target_accepts_reasoning_summary,
            responses_api_bridge_check,
        )

        if requested_summary is not None and chat_target_accepts_reasoning_summary(local_model, resolved_provider):
            return _ChatTargetReasoning(effort=effort, summary=requested_summary)
        if not wraps_summary or not isinstance(reasoning_effort, dict):
            return None

        web_search_options: Final = completion_kwargs.get("web_search_options")
        tools: Final = completion_kwargs.get("tools")
        client_summary: Final = thinking.get("summary")
        deployment_model_info: Final = model_info_with_request_base_model(completion_kwargs)
        declared_base_model: Final = None if deployment_model_info is None else deployment_model_info.get("base_model")
        model_info, _ = responses_api_bridge_check(
            model=local_model,
            custom_llm_provider=resolved_provider,
            web_search_options=(
                cast(OpenAIWebSearchOptions, web_search_options) if isinstance(web_search_options, dict) else None
            ),
            tools=cast("list[dict[str, object]]", tools) if isinstance(tools, list) else None,
            reasoning_effort=effort if client_summary is None else {"effort": effort, "summary": client_summary},
            api_base=resolved_api_base,
            deployment_model_info=deployment_model_info,
            base_model=declared_base_model if isinstance(declared_base_model, str) else None,
        )
        return None if model_info.get("mode") == "responses" else _ChatTargetReasoning(effort=effort)

    @staticmethod
    def _drops_client_off_switch(
        request: Mapping[str, object],
        model: str,
        target_provider: str | None,
        provider_kwargs: Mapping[str, object],
        *,
        drop_params: bool,
    ) -> bool:
        if (
            not drop_params
            or target_provider not in RESPONSES_API_PROVIDERS
            or not drops_off_switch(
                request,
                model,
                target_provider,
                deployment_model_info=provider_kwargs.get("model_info"),
                drop_params=drop_params,
            )
        ):
            return False
        verbose_logger.warning(
            "Dropping reasoning_effort=none for %s, its model cost map entry does not set "
            "supports_none_reasoning_effort, because drop_params is set",
            model,
        )
        return True

    @staticmethod
    def _drops_client_effort(
        completion_kwargs: _CompletionKwargs, target_provider: str | None, *, drop_params: bool
    ) -> bool:
        if not drop_params or target_provider not in RESPONSES_API_PROVIDERS:
            return False
        return LiteLLMMessagesToCompletionTransformationHandler._drops_unknown_client_effort(
            completion_kwargs
        ) or LiteLLMMessagesToCompletionTransformationHandler._drops_unconfirmed_client_none(completion_kwargs)

    @staticmethod
    def _client_effort(completion_kwargs: _CompletionKwargs) -> object:
        reasoning_effort: Final = completion_kwargs.get("reasoning_effort")
        effort_options: Final = as_str_mapping(reasoning_effort)
        return reasoning_effort if effort_options is None else effort_options.get("effort")

    @staticmethod
    def _drops_unknown_client_effort(completion_kwargs: _CompletionKwargs) -> bool:
        effort: Final = LiteLLMMessagesToCompletionTransformationHandler._client_effort(completion_kwargs)
        if not isinstance(effort, str) or effort in KNOWN_REASONING_EFFORTS:
            return False
        verbose_logger.warning(
            "Dropping reasoning_effort=%r for %s, no reasoning API defines it, because drop_params is set",
            effort,
            completion_kwargs.get("model", ""),
        )
        return True

    @staticmethod
    def _drops_unconfirmed_client_none(completion_kwargs: _CompletionKwargs) -> bool:
        effort: Final = LiteLLMMessagesToCompletionTransformationHandler._client_effort(completion_kwargs)
        model: Final = completion_kwargs.get("model", "")
        if not is_unconfirmed_none(
            effort,
            model,
            completion_kwargs.get("custom_llm_provider"),
            deployment_model_info=completion_kwargs.get("model_info"),
        ):
            return False
        verbose_logger.warning(
            "Dropping reasoning_effort=none for %s, its model cost map entry does not set "
            "supports_none_reasoning_effort, because drop_params is set",
            model,
        )
        return True

    @staticmethod
    def _normalize_reasoning_effort(
        completion_kwargs: _CompletionKwargs,
    ) -> None:
        """
        Normalize reasoning_effort values based on target model capabilities.

        Handles both string ("max") and dict ({"effort": "max", "summary": ...})
        formats. Uses model registry to check supports_xhigh/supports_minimal.
        """
        from litellm.llms.anthropic.messages.utils import (
            normalize_reasoning_effort_value,
        )

        reasoning_effort: Final = completion_kwargs.get("reasoning_effort")
        if reasoning_effort is None:
            return

        model: Final = completion_kwargs.get("model", "")
        custom_llm_provider: Final = completion_kwargs.get("custom_llm_provider")
        deployment_model_info: Final = model_info_with_request_base_model(completion_kwargs)

        if isinstance(reasoning_effort, str):
            normalized = normalize_reasoning_effort_value(
                reasoning_effort,
                model=model,
                custom_llm_provider=custom_llm_provider,
                deployment_model_info=deployment_model_info,
            )
            if normalized != reasoning_effort:
                completion_kwargs["reasoning_effort"] = normalized
        elif isinstance(reasoning_effort, dict) and "effort" in reasoning_effort:
            effort: Final = reasoning_effort["effort"]
            normalized = normalize_reasoning_effort_value(
                effort,
                model=model,
                custom_llm_provider=custom_llm_provider,
                deployment_model_info=deployment_model_info,
            )
            if normalized != effort:
                completion_kwargs["reasoning_effort"] = {
                    **reasoning_effort,
                    "effort": normalized,
                }

    @staticmethod
    def _prepare_completion_kwargs(
        *,
        max_tokens: int,
        messages: _AnthropicMessages,
        model: str,
        metadata: dict[str, object] | None = None,
        stop_sequences: list[str] | None = None,
        stream: bool | None = False,
        system: _AnthropicSystem = None,
        temperature: float | None = None,
        thinking: dict[str, object] | None = None,
        tool_choice: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        output_format: dict[str, object] | None = None,
        extra_kwargs: Mapping[str, object] | None = None,
    ) -> tuple[_CompletionKwargs, dict[str, str]]:
        """Prepare kwargs for litellm.completion/acompletion.

        Returns:
            Tuple of (completion_kwargs, tool_name_mapping)
            - tool_name_mapping maps truncated tool names back to original names
              for tools that exceeded OpenAI's 64-char limit
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObject,
        )

        provider_kwargs: Final = extra_kwargs or {}
        base_model: Final = provider_kwargs.get("base_model")
        custom_llm_provider: Final = provider_kwargs.get("custom_llm_provider")
        target_provider: Final = custom_llm_provider if isinstance(custom_llm_provider, str) else None
        api_base: Final = provider_kwargs.get("api_base")
        drop_params: Final = drops_unsupported_params(provider_kwargs.get("drop_params"))
        strips_mcp_servers: Final = target_provider in ROUTES_WITHOUT_MCP_SERVERS
        deployment_model_info: Final = model_info_with_request_base_model(provider_kwargs)
        is_claude_on_bedrock_converse: Final = _is_claude_on_bedrock_converse(
            model, target_provider, deployment_model_info
        )
        mcp_checked_tools: Final = (
            tools_without_mcp_servers(
                provider_kwargs.get("mcp_servers"),
                tools or (),
                model=model,
                route=target_provider,
                drop_params=drops_mcp_servers(provider_kwargs),
            )
            if strips_mcp_servers
            else tools
        )
        request_tools: Final = (
            mcp_checked_tools
            if "tools" in drop_policy(provider_kwargs).additional_drop_params
            else tools_with_claude_toolsets_checked(
                mcp_checked_tools,
                model,
                str(target_provider),
                drop_params=drop_params,
                carries_claude_toolsets=carries_claude_toolsets(model, target_provider, deployment_model_info),
            )
        )

        request_data: Final[dict[str, object]] = {
            "model": model,
            "messages": strip_unsignable_thinking_blocks_for_claude(
                messages,
                model,
                base_model if isinstance(base_model, str) else None,
                custom_llm_provider=target_provider,
                api_base=api_base if isinstance(api_base, str) else None,
            ),
            "max_tokens": max_tokens,
        }

        if metadata:
            request_data["metadata"] = metadata
        if stop_sequences:
            request_data["stop_sequences"] = stop_sequences
        if system:
            request_data["system"] = system
        if temperature is not None:
            request_data["temperature"] = temperature
        if thinking:
            request_data["thinking"] = thinking
        sent_tool_choice: Final = (
            anthropic_tool_choice_to_send(
                tool_choice,
                dropped="tool_choice" in drop_policy(provider_kwargs).additional_drop_params,
                model=model,
                llm_provider=target_provider,
            )
            if request_tools or not tools
            else None
        )
        if sent_tool_choice:
            request_data["tool_choice"] = sent_tool_choice
        if request_tools:
            request_data["tools"] = request_tools
        if top_k is not None:
            request_data["top_k"] = top_k
        if top_p is not None:
            request_data["top_p"] = top_p
        if output_format:
            request_data["output_format"] = output_format

        # Extract output_config from extra_kwargs so the translator can use it
        # (e.g. output_config.effort for adaptive thinking → reasoning_effort,
        # output_config.format → response_format for structured outputs).
        # Use explicit None check rather than `or {}` so an explicit empty dict
        # caller-passed argument is preserved (matters for tests that drive
        # the fallback inference path).
        extra_kwargs = extra_kwargs if extra_kwargs is not None else {}
        if "output_config" in extra_kwargs:
            request_data["output_config"] = extra_kwargs["output_config"]
        if extra_kwargs.get("service_tier") is not None:
            request_data["service_tier"] = extra_kwargs["service_tier"]

        deployment_effort: Final = reasoning_effort_level(extra_kwargs.get("reasoning_effort"))
        drops_deployment_effort: Final = LiteLLMAnthropicMessagesAdapter.drops_deployment_effort(
            request_data,
            model,
            custom_llm_provider=target_provider,
            deployment_model_info=deployment_model_info,
            drop_params=drop_params,
            default_effort=deployment_effort,
        )
        (
            openai_request,
            tool_name_mapping,
        ) = ANTHROPIC_ADAPTER.translate_completion_input_params_with_tool_mapping(
            request_data,
            custom_llm_provider=target_provider,
            api_base=api_base if isinstance(api_base, str) else None,
            deployment_model_info=deployment_model_info,
            reasoning_summary=peek_reasoning_summary_aliases(provider_kwargs),
            drop_params=drop_params,
            translate_bare_output_effort=extra_kwargs.get("reasoning_effort") is None,
            default_effort=deployment_effort,
        )

        if openai_request is None:
            raise ValueError("Failed to translate request to OpenAI format")

        from litellm.responses.bridge_check import empty_user_turn_for_model_turn_end

        completion_kwargs: Final[_CompletionKwargs] = {
            **openai_request,
            "messages": [
                *openai_request["messages"],
                *empty_user_turn_for_model_turn_end(
                    messages[-1] if messages else None,
                    openai_request["messages"],
                    model,
                    target_provider,
                    provider_kwargs,
                ),
            ],
        }

        if stream:
            completion_kwargs["stream"] = stream
            completion_kwargs["stream_options"] = {
                "include_usage": True,
            }

        # Keys that must NOT be forwarded as raw extras into the OpenAI-format
        # ``completion_kwargs`` after translation. The translator above has
        # already consumed the meaningful parts of these inputs (e.g.
        # ``output_config.format`` → ``response_format``, ``output_config.effort``
        # → ``reasoning_effort`` for non-Claude targets). Re-adding the raw
        # Anthropic-shaped key here causes 400 "Extra inputs are not permitted"
        # on non-Anthropic backends (Azure OpenAI, Fireworks, Bedrock Nova,
        # etc.) and is silently lossy on Anthropic-family targets, which would
        # see the translated key ``response_format`` AND a duplicate, conflicting
        # ``output_config``.
        #
        # Maintainability: when adding a new Anthropic-only request param to
        # ``AnthropicMessagesRequestOptionalParams``, also extend
        # ``ANTHROPIC_ONLY_REQUEST_KEYS`` here so it doesn't silently leak.
        excluded_keys: Final = (
            ANTHROPIC_ONLY_REQUEST_KEYS
            | CONVERTED_STREAM_KEYS
            | ({"anthropic_messages", "mcp_servers"} if strips_mcp_servers else {"anthropic_messages"})
            | (
                {"reasoning_effort"}
                if drops_deployment_effort
                or LiteLLMMessagesToCompletionTransformationHandler._drops_client_off_switch(
                    request_data, model, target_provider, provider_kwargs, drop_params=drop_params
                )
                else set()
            )
        )
        from litellm.completion_extras.litellm_responses_transformation.transformation import (
            without_dropped_background_for_chat,
        )

        forwarded_kwargs: Final = without_dropped_background_for_chat(extra_kwargs)
        for key, value in forwarded_kwargs.items():
            if key == "litellm_logging_obj" and value is not None and isinstance(value, LiteLLMLoggingObject):
                from litellm.types.utils import CallTypes

                setattr(value, "call_type", CallTypes.anthropic_messages.value)
                setattr(value, "stream_options", completion_kwargs.get("stream_options"))
            if key not in excluded_keys and key not in completion_kwargs and value is not None:
                completion_kwargs[key] = value

        stamp: Final = current_messages_key_hash_stamp()
        if stamp is not None and is_claude_on_bedrock_converse:
            converse_drops: Final = as_object_list(completion_kwargs.get("additional_drop_params")) or []
            stamp_drops: Final = [param for param in converse_drops if _drops_converse_stamp(param)]
            extra_body: Final = (
                as_str_mapping(
                    reduce(
                        delete_nested_value,
                        (param for param in stamp_drops if isinstance(param, str)),
                        {"extra_body": as_str_mapping(completion_kwargs.get("extra_body")) or {}},
                    ).get("extra_body")
                )
                or {}
            )
            extra_metadata: Final = (
                {} if "metadata" in stamp_drops else as_str_mapping(extra_body.get("metadata")) or {}
            )
            completion_kwargs["extra_body"] = {
                **{key: value for key, value in extra_body.items() if key != "user"},
                "metadata": {**extra_metadata, "user_id": stamp.key_hash},
            }
            if stamp_drops:
                completion_kwargs["additional_drop_params"] = [
                    param for param in converse_drops if param not in stamp_drops
                ]
            completion_kwargs.pop("user", None)
        elif stamp is not None:
            caller_extra_body: Final = as_str_mapping(completion_kwargs.get("extra_body"))
            if caller_extra_body is not None and "user" in caller_extra_body:
                completion_kwargs["extra_body"] = {**caller_extra_body, "user": stamp.key_hash}
            requested_drops: Final = as_object_list(completion_kwargs.get("additional_drop_params"))
            if requested_drops is not None:
                completion_kwargs["additional_drop_params"] = [param for param in requested_drops if param != "user"]

        if (
            "reasoning_effort" in openai_request
            and LiteLLMMessagesToCompletionTransformationHandler._drops_client_effort(
                completion_kwargs, target_provider, drop_params=drop_params
            )
        ):
            del completion_kwargs["reasoning_effort"]

        explicit_prompt_cache_key: Final = extra_kwargs.get("prompt_cache_key")
        cache_key_hint: Final = None if stamp is None else stamp.cache_key_hint
        if explicit_prompt_cache_key is not None:
            completion_kwargs["prompt_cache_key"] = explicit_prompt_cache_key
        elif (
            "prompt_cache_key" not in completion_kwargs
            and cache_key_hint is not None
            and LiteLLMMessagesToCompletionTransformationHandler._target_takes_cache_key_hint(
                cache_key_hint,
                model,
                target_provider,
                deployment_model_info,
                ChatRouteInputs(
                    tools=openai_request.get("tools"),
                    reasoning_effort=openai_request.get("reasoning_effort"),
                    api_base=api_base if isinstance(api_base, str) else None,
                    thinking=thinking,
                    reasoning_summary=peek_reasoning_summary_aliases(provider_kwargs),
                ),
            )
        ):
            completion_kwargs["prompt_cache_key"] = cache_key_hint

        # Normalize reasoning_effort based on model capabilities
        # (e.g. "max" → "xhigh"/"high", "minimal" → "low" if unsupported)
        # Must run BEFORE _route_openai_thinking, which prepends "responses/"
        # to the model name and would break get_model_info() lookups.
        LiteLLMMessagesToCompletionTransformationHandler._normalize_reasoning_effort(completion_kwargs)

        LiteLLMMessagesToCompletionTransformationHandler._route_openai_thinking_to_responses_api_if_needed(
            completion_kwargs,
            thinking=thinking,
        )

        chat_reasoning: Final = LiteLLMMessagesToCompletionTransformationHandler._chat_target_reasoning(
            completion_kwargs,
            thinking=thinking,
        )
        if chat_reasoning is not None:
            completion_kwargs["reasoning_effort"] = chat_reasoning.effort
        if chat_reasoning is not None and chat_reasoning.summary is not None:
            completion_kwargs["reasoning_summary"] = chat_reasoning.summary

        for unsendable_field in _fields_the_responses_bridge_cannot_send(completion_kwargs):
            verbose_logger.debug("Dropping /v1/messages field %s, the Responses API has none", unsendable_field)
            del completion_kwargs[unsendable_field]

        return completion_kwargs, tool_name_mapping

    @staticmethod
    def chat_completion_kwargs(
        litellm_params: Mapping[str, object],
        tools: Sequence[Mapping[str, object]] | None,
        request_options: Mapping[str, object],
        output_format: object,
    ) -> Mapping[str, object] | None:
        model: Final = litellm_params.get("model")
        if not isinstance(model, str):
            return None
        thinking: Final = as_str_mapping(request_options.get("thinking"))
        tool_choice: Final = anthropic_tool_choice_to_send(
            as_str_mapping(request_options.get("tool_choice")), dropped=True, model=model, llm_provider=None
        )
        requested_output_format: Final = as_str_mapping(output_format)
        output_config: Final = request_options.get("output_config")
        try:
            completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
                max_tokens=1,
                messages=[{"role": "user", "content": "."}],
                model=model,
                thinking=None if thinking is None else dict(thinking),
                tool_choice=None if tool_choice is None else dict(tool_choice),
                tools=None if tools is None else [dict(tool) for tool in tools],
                output_format=None if requested_output_format is None else dict(requested_output_format),
                extra_kwargs={
                    **{name: value for name, value in litellm_params.items() if name not in _PREPARED_REQUEST_PARAMS},
                    **({"output_config": output_config} if output_config is not None else {}),
                },
            )
        except (ValueError, litellm.BadRequestError):
            return None
        return completion_kwargs

    @staticmethod
    async def async_anthropic_messages_handler(
        max_tokens: int,
        messages: _AnthropicMessages,
        model: str,
        metadata: dict[str, object] | None = None,
        stop_sequences: list[str] | None = None,
        stream: bool | None = False,
        system: str | None = None,
        temperature: float | None = None,
        thinking: dict[str, object] | None = None,
        tool_choice: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        output_format: dict[str, object] | None = None,
        **kwargs,
    ) -> AnthropicMessagesResponse | AsyncIterator[bytes] | Iterator[bytes]:
        """Handle non-Anthropic models asynchronously using the adapter"""
        context_management: Final = kwargs.pop("context_management", None)
        additional_drop_params: Final = kwargs.get("additional_drop_params", None)
        litellm_router: Final[Router | None] = _router_or_proxy_fallback(kwargs.pop("litellm_router", None))

        proxy_litellm_metadata, user_api_key_auth = _extract_proxy_litellm_metadata(kwargs)
        from litellm.completion_extras.litellm_responses_transformation.transformation import (
            reject_background_on_messages,
        )

        request_kwargs: Final = _REQUEST_KWARGS.validate_python(kwargs)
        reject_malformed_text(messages, model, request_kwargs)
        reject_background_on_messages(model, request_kwargs)
        drop_invalid_edits: Final = drops_unsupported_params(request_kwargs.get("drop_params"))
        sub_call_logging_kwargs: Final = proxy_sub_call_logging_kwargs(request_kwargs)
        sub_call_trace_id: Final = proxy_sub_call_trace_id(request_kwargs)

        polyfill_result: Final = await prepare_context_managed_request(
            model=model,
            messages=messages,
            tools=tools,
            system=system,
            context_management_spec=context_management,
            litellm_metadata=proxy_litellm_metadata,
            additional_drop_params=additional_drop_params,
            llm_router=litellm_router,
            user_api_key_auth=user_api_key_auth,
            sub_call_logging_kwargs=sub_call_logging_kwargs,
            parent_trace_id=sub_call_trace_id,
            drop_invalid_edits=drop_invalid_edits,
        )

        effective_messages: Final = polyfill_result.messages if polyfill_result is not None else messages
        effective_system: Final = polyfill_result.system if polyfill_result is not None else system
        safeguards_evaluator: Final = build_safeguards_evaluator(
            safeguards=kwargs.get("safeguards"),
            messages=messages,
            litellm_metadata=proxy_litellm_metadata,
            user_api_key_auth=user_api_key_auth,
            llm_router=litellm_router,
            logging_kwargs=sub_call_logging_kwargs,
            parent_trace_id=sub_call_trace_id,
        )

        prepare: Final = partial(
            LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs,
            max_tokens=max_tokens,
            model=model,
            metadata=metadata,
            stop_sequences=stop_sequences,
            stream=stream,
            system=effective_system,
            temperature=temperature,
            thinking=thinking,
            tool_choice=tool_choice,
            tools=tools,
            top_k=top_k,
            top_p=top_p,
            output_format=output_format,
            extra_kwargs={**kwargs, **with_caller_message_count(request_kwargs, len(messages))},
        )
        initial_kwargs, tool_name_mapping = prepare(messages=effective_messages)
        completion_kwargs, completion_response = await _acompletion_without_rejected_reasoning(
            initial_kwargs, effective_messages, lambda replayed_messages: prepare(messages=replayed_messages)[0]
        )
        logging_obj: Final = litellm_logging_obj_from_kwargs(kwargs)

        if stream:
            transformed_stream: Final = ANTHROPIC_ADAPTER.translate_completion_output_params_streaming(
                completion_response,
                model=local_model_name(model, kwargs.get("custom_llm_provider")),
                tool_name_mapping=tool_name_mapping,
                polyfill_result=polyfill_result,
                is_async=True,
                completion_request=completion_kwargs,
                litellm_logging_obj=logging_obj,
                safeguards_evaluator=safeguards_evaluator,
            )
            if transformed_stream is not None:
                return transformed_stream
            raise ValueError("Failed to transform streaming response")
        else:
            _record_bridged_model_response(logging_obj, completion_response)
            anthropic_response: Final = ANTHROPIC_ADAPTER.translate_completion_output_params(
                cast(ModelResponse, completion_response),
                tool_name_mapping=tool_name_mapping,
                polyfill_result=polyfill_result,
                completion_request=completion_kwargs,
            )
            if anthropic_response is not None:
                return await with_safeguard_results(anthropic_response, safeguards_evaluator)
            raise ValueError("Failed to transform response to Anthropic format")

    @staticmethod
    def anthropic_messages_handler(
        max_tokens: int,
        messages: _AnthropicMessages,
        model: str,
        metadata: dict[str, object] | None = None,
        stop_sequences: list[str] | None = None,
        stream: bool | None = False,
        system: str | None = None,
        temperature: float | None = None,
        thinking: dict[str, object] | None = None,
        tool_choice: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        output_format: dict[str, object] | None = None,
        _is_async: bool = False,
        **kwargs: object,
    ) -> (
        AnthropicMessagesResponse
        | Iterator[bytes]
        | AsyncIterator[bytes]
        | Coroutine[None, None, AnthropicMessagesResponse | AsyncIterator[bytes] | Iterator[bytes]]
    ):
        """Handle non-Anthropic models using the adapter."""
        if _is_async is True:
            return LiteLLMMessagesToCompletionTransformationHandler.async_anthropic_messages_handler(
                max_tokens=max_tokens,
                messages=messages,
                model=model,
                metadata=metadata,
                stop_sequences=stop_sequences,
                stream=stream,
                system=system,
                temperature=temperature,
                thinking=thinking,
                tool_choice=tool_choice,
                tools=tools,
                top_k=top_k,
                top_p=top_p,
                output_format=output_format,
                **kwargs,
            )

        from litellm.completion_extras.litellm_responses_transformation.transformation import (
            reject_background_on_messages,
        )

        sync_request_kwargs: Final = _REQUEST_KWARGS.validate_python(kwargs)
        reject_malformed_text(messages, model, sync_request_kwargs)
        reject_background_on_messages(model, sync_request_kwargs)

        # Run the context_management polyfill on the sync path too so that
        # ``litellm.messages.create()`` callers don't silently lose edits like
        # ``clear_tool_uses_20250919``. The dispatcher is async (so the
        # ``compact_20260112`` editor can ``await`` the summarization model);
        # bridge to it via ``run_async_function``.
        context_management: Final = kwargs.pop("context_management", None)
        additional_drop_params: Final = kwargs.get("additional_drop_params", None)
        drop_invalid_edits: Final = drops_unsupported_params(sync_request_kwargs.get("drop_params"))
        # Deliberately do NOT auto-attach the proxy ``llm_router`` here:
        # ``run_async_function`` spawns a new event loop in a worker thread
        # to bridge to the async dispatcher, but the proxy router's httpx
        # ``AsyncClient`` instances are bound to the proxy's main event loop.
        # Reusing them from the new thread's loop violates httpx's single-loop
        # invariant and can raise ``RuntimeError: Event loop is closed`` or
        # produce stalled connections. The summary editor falls back to
        # ``litellm.acompletion`` (which creates a fresh client per call) when
        # ``llm_router`` is ``None``, which is safe to call from the bridged
        # loop. The async ``async_anthropic_messages_handler`` path is
        # unaffected because it ``await``s within the original event loop.
        litellm_router: Final = kwargs.pop("litellm_router", None)

        # Skip the async bridge entirely when there is nothing for either the
        # polyfill or the client-history slice-only fallback to do. The vast
        # majority of sync ``litellm.messages.create()`` requests carry no
        # ``context_management`` spec and no client-sent ``compaction`` block,
        # and bridging through a worker-thread event loop just to discover
        # there is no work is pure overhead.
        if context_management is None and not _messages_have_compaction_block(messages):
            polyfill_result: PolyfillResult | None = None
        else:
            proxy_litellm_metadata, user_api_key_auth = _extract_proxy_litellm_metadata(kwargs)
            request_kwargs: Final = _REQUEST_KWARGS.validate_python(kwargs)
            polyfill_result = run_async_function(
                prepare_context_managed_request,
                model=model,
                messages=messages,
                tools=tools,
                system=system,
                context_management_spec=context_management,
                litellm_metadata=proxy_litellm_metadata,
                additional_drop_params=additional_drop_params,
                llm_router=litellm_router,
                user_api_key_auth=user_api_key_auth,
                sub_call_logging_kwargs=proxy_sub_call_logging_kwargs(request_kwargs),
                parent_trace_id=proxy_sub_call_trace_id(request_kwargs),
                drop_invalid_edits=drop_invalid_edits,
            )

        effective_messages: Final = polyfill_result.messages if polyfill_result is not None else messages
        effective_system: Final = polyfill_result.system if polyfill_result is not None else system

        prepare: Final = partial(
            LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs,
            max_tokens=max_tokens,
            model=model,
            metadata=metadata,
            stop_sequences=stop_sequences,
            stream=stream,
            system=effective_system,
            temperature=temperature,
            thinking=thinking,
            tool_choice=tool_choice,
            tools=tools,
            top_k=top_k,
            top_p=top_p,
            output_format=output_format,
            extra_kwargs={**kwargs, **with_caller_message_count(sync_request_kwargs, len(messages))},
        )
        initial_kwargs, tool_name_mapping = prepare(messages=effective_messages)
        completion_kwargs, completion_response = _completion_without_rejected_reasoning(
            initial_kwargs, effective_messages, lambda replayed_messages: prepare(messages=replayed_messages)[0]
        )
        logging_obj: Final = litellm_logging_obj_from_kwargs(kwargs)

        if stream:
            transformed_stream: Final = ANTHROPIC_ADAPTER.translate_completion_output_params_streaming(
                completion_response,
                model=local_model_name(model, kwargs.get("custom_llm_provider")),
                tool_name_mapping=tool_name_mapping,
                polyfill_result=polyfill_result,
                is_async=False,
                completion_request=completion_kwargs,
                litellm_logging_obj=logging_obj,
            )
            if transformed_stream is not None:
                return transformed_stream
            raise ValueError("Failed to transform streaming response")
        else:
            _record_bridged_model_response(logging_obj, completion_response)
            anthropic_response: Final = ANTHROPIC_ADAPTER.translate_completion_output_params(
                cast(ModelResponse, completion_response),
                tool_name_mapping=tool_name_mapping,
                polyfill_result=polyfill_result,
                completion_request=completion_kwargs,
            )
            if anthropic_response is not None:
                return anthropic_response
            raise ValueError("Failed to transform response to Anthropic format")
