from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Protocol, TypeGuard

import httpx
from fastapi import HTTPException
from httpx import Response as HttpxResponse
from pydantic import BaseModel, ConfigDict, SecretStr, TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.compression.compress import get_protected_indices
from litellm.constants import HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, require_attributes
from litellm.litellm_core_utils.prompt_templates.factory import (
    get_attribute_or_key,
    get_tool_calls_from_response,
    group_tool_exchanges,
    has_tool_with_name,
)
from litellm.litellm_core_utils.provider_affinity import get_caller_session_id
from litellm.litellm_core_utils.routing_common_utils import request_user_api_key_auth
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]
    httpxSpecialProvider,
)
from litellm.proxy.guardrails.guardrail_hooks.content_text import (
    assistant_text_from_response,
    content_to_text,
    is_all_text_parts,
    merge_rewritten_text_parts,
)
from litellm.proxy.guardrails.guardrail_hooks.headroom.gateway_turn import (
    ROW_KEYS,
    Failed,
    GatewayOutcome,
    Rewritten,
    TimedOut,
    Unsupported,
    applied_request_fields,
    carries_tool_credentials,
    client_anthropic_beta,
    compression_stats,
    effort_rewrites,
    efforts_within,
    extra_headers_with_beta,
    gateway_payload,
    gateway_session_id,
    read_answer,
    request_rewrites,
)
from litellm.proxy.spend_tracking.compression_savings import HEADROOM_GUARDRAIL_PROVIDER
from litellm.secret_managers.main import get_secret_str
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.integrations.custom_logger import (
    HEADROOM_INTERCEPTION_PREFIX,
    AgenticLoopPlan,
    AgenticLoopRequestPatch,
    as_converted_stream,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.guardrails.guardrail_hooks.headroom import (
    HEADROOM_REQUEST_CONTEXT_KEY,
    HeadroomCompressionMode,
    HeadroomRequestContext,
    HeadroomRequestField,
)
from litellm.types.utils import (
    TRUSTED_CALLBACK_VARS_FIELD,
    AppliedRequestField,
    CallTypes,
    GenericGuardrailAPIInputs,
    GuardrailStatus,
)

if TYPE_CHECKING:
    from litellm import Router
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig
    from litellm.proxy.litellm_pre_call_utils import RequestBodyPolicies
    from litellm.types.guardrails import LitellmParams
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel
    from litellm.types.proxy.policy_engine import PolicyMatchContext

_FALLBACK_LISTS: Final = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
BYPASS_HEADER: Final = "x-headroom-bypass"
_STREAM_CONVERTIBLE_CALL_TYPES: Final = frozenset(
    (CallTypes.completion, CallTypes.acompletion, CallTypes.responses, CallTypes.aresponses)
)
# The shared GuardrailCallback client carries no per-call bound, so without this a
# stalled service holds the caller's request and a pooled connection for 600s or more.
_COMPRESS_TIMEOUT_SECONDS: Final = 60.0
HEADROOM_RETRIEVE_TOOL_NAME: Final = "headroom_retrieve"
_HASH_PATTERN: Final = re.compile(r"[a-f0-9]{12,24}")
_HASH_CACHE_TTL_SECONDS: Final = 15 * 60
_GATEWAY_TURN_RETRY_SECONDS: Final = 300.0
# Narrows the base class's bare-dict ``request_data`` at the boundary so its
# untranslated messages can be read with concrete types (values pass through by
# reference, so this is a shallow top-level reconstruction).
_REQUEST_DATA_ADAPTER: Final = TypeAdapter(dict[str, object])
_OBJECT_TUPLE_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_DECODED_JSON: Final = TypeAdapter(object)


class _JsonResponse(Protocol):
    def json(self) -> object: ...


class _SupportsGet(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


def _json_body(response: _JsonResponse) -> object:
    return response.json()


def _is_str_object_dict(value: object) -> TypeGuard[dict[str, object]]:  # guard-ok: isinstance narrows correctly; predicate is trivially correct  # fmt: skip
    return isinstance(value, dict)


def _is_object_list(value: object) -> TypeGuard[list[object]]:  # guard-ok: isinstance narrows correctly; predicate is trivially correct  # fmt: skip
    return isinstance(value, list)


def _flatten_messages_for_compression(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """Collapse all-text list-of-parts content to plain strings for /v1/compress.

    The compression service's transforms only rewrite string content and skip
    the OpenAI list-of-parts shape, which is what every Anthropic-format
    request translates to. Only rows whose parts are ALL text are flattened:
    cache_control breakpoints are positional (each caches the prefix ending
    at its part), so merging text across a non-text part would move a later
    breakpoint to the other side of it. Rows with non-text parts are sent
    unchanged and pass through the service untouched.
    """
    flattened: Final[list[dict[str, object]]] = []
    for msg in messages:
        content = msg.get("content")
        if is_all_text_parts(content):
            text = content_to_text(content)
            if text:
                flattened.append({**msg, "content": text})
                continue
        flattened.append(msg)
    return flattened


def _restore_content_shapes(
    originals: list[dict[str, object]], returned: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Write compressed text back into each original row's content shape.

    Rows are matched positionally; the pairing is only trusted when the
    service kept the row count and every role lines up. If it restructured
    the conversation (e.g. dropped rows), its output is adopted as-is, which
    is the pre-flattening behavior.
    """
    if len(returned) != len(originals):
        return returned
    for orig, ret in zip(originals, returned):
        if orig.get("role") != ret.get("role"):
            return returned
    restored: Final[list[dict[str, object]]] = []
    for orig, ret in zip(originals, returned):
        orig_content = orig.get("content")
        ret_content = ret.get("content")
        if _is_object_list(orig_content) and isinstance(ret_content, str):
            if ret_content == content_to_text(orig_content):
                # Untouched row: keep the exact original parts, including
                # per-part fields like cache_control on later text parts.
                restored.append({**ret, "content": orig_content})
            else:
                restored.append({**ret, "content": merge_rewritten_text_parts(orig_content, ret_content)})
        else:
            restored.append(ret)
    return restored


def _tool_call_name(tool_call: Mapping[str, object]) -> str | None:
    function: Final = tool_call.get("function")
    if not _is_str_object_dict(function):
        return None
    name: Final = function.get("name")
    return name if isinstance(name, str) else None


def _is_retrieve_tool_name(name: str | None) -> bool:
    """Match the retrieve tool whether called directly or via the MCP gateway.

    Server-side the tool is ``headroom_retrieve``; exposed through LiteLLM's MCP
    gateway a client calls it as ``mcp__<server>__headroom_retrieve``.
    """
    return name is not None and (
        name == HEADROOM_RETRIEVE_TOOL_NAME or name.endswith(f"__{HEADROOM_RETRIEVE_TOOL_NAME}")
    )


def _retrieve_call_ids_in_message(message: Mapping[str, object]) -> frozenset[str]:
    if message.get("role") != "assistant":
        return frozenset()
    tool_calls: Final = message.get("tool_calls")
    if not _is_object_list(tool_calls):
        return frozenset()
    return frozenset(
        str(tool_call["id"])
        for tool_call in tool_calls
        if _is_str_object_dict(tool_call) and tool_call.get("id") and _is_retrieve_tool_name(_tool_call_name(tool_call))
    )


def _anthropic_tool_use_retrieve_id(block: object) -> str | None:
    if not _is_str_object_dict(block) or block.get("type") != "tool_use":
        return None
    name: Final = block.get("name")
    call_id: Final = block.get("id")
    if isinstance(name, str) and call_id is not None and _is_retrieve_tool_name(name):
        return str(call_id)
    return None


def _anthropic_retrieve_ids_in_message(message: Mapping[str, object]) -> frozenset[str]:
    content: Final = message.get("content")
    if not _is_object_list(content):
        return frozenset()
    return frozenset(call_id for block in content if (call_id := _anthropic_tool_use_retrieve_id(block)) is not None)


def _responses_retrieve_call_ids(item: Mapping[str, object]) -> frozenset[str]:
    name: Final = item.get("name")
    call_id: Final = item.get("call_id")
    if item.get("type") != "function_call" or not isinstance(name, str) or call_id is None:
        return frozenset()
    return frozenset({str(call_id)}) if _is_retrieve_tool_name(name) else frozenset()


def _raw_retrieve_call_ids(messages: object) -> frozenset[str]:
    """Retrieve-tool call ids read from the request's own, untranslated messages.

    The guardrail otherwise scans an OpenAI-translated view where a tool name
    over 64 chars is truncated to ``{prefix}_{hash}``, which drops the
    ``__headroom_retrieve`` suffix a long ``mcp__<server>__`` prefix pushes past
    the limit. Tool-call ids are never truncated, so pairing the tool result to
    an id read from the original request keeps the match intact. OpenAI
    ``tool_calls``, Anthropic ``tool_use`` blocks and Responses ``function_call``
    items are handled.
    """
    if not _is_object_list(messages):
        return frozenset()
    return frozenset(
        call_id
        for message in messages
        if _is_str_object_dict(message)
        for call_id in _retrieve_call_ids_in_message(message)
        | _anthropic_retrieve_ids_in_message(message)
        | _responses_retrieve_call_ids(message)
    )


def _retrieval_result_indices(
    messages: Sequence[Mapping[str, object]], extra_retrieve_call_ids: frozenset[str] = frozenset()
) -> frozenset[int]:
    """Indices of tool-result rows that carry ``headroom_retrieve`` output.

    When the retrieve tool is exposed to a client that runs its own tool loop
    (the LiteLLM MCP gateway path), the client executes the call and sends the
    recovered original content back as a tool result on the next turn. That
    content is exactly what a prior compression stubbed, so compressing it again
    re-derives the identical content hash: a no-op that strands the model on the
    marker and loops the agent. Hold those rows back so the expansion survives.

    ``extra_retrieve_call_ids`` carries ids recovered from the untruncated
    request so the pairing survives tool-name truncation (see
    ``_raw_retrieve_call_ids``).
    """
    retrieve_call_ids: Final = extra_retrieve_call_ids | frozenset(
        call_id for message in messages for call_id in _retrieve_call_ids_in_message(message)
    )
    if not retrieve_call_ids:
        return frozenset()
    return frozenset(
        index
        for index, message in enumerate(messages)
        if message.get("role") in ("tool", "function") and str(message.get("tool_call_id")) in retrieve_call_ids
    )


def _protected_indices(
    messages: Sequence[Mapping[str, object]], extra_retrieve_call_ids: frozenset[str] = frozenset()
) -> frozenset[int]:
    """Indices headroom must not send to the compression service.

    ``get_protected_indices`` is litellm's own compression policy: the system
    rows, the last user row, the last assistant row. Rows carrying just-retrieved
    ``headroom_retrieve`` output are added so re-compression can't collapse them
    back to the marker they were expanded from. The union is expanded over whole
    tool exchanges the way ``compress()`` expands it, so a protected assistant
    tool call cannot end up answered by a marker standing in for the result the
    model just asked for.

    Every assistant row is then withheld without expanding its tool exchange:
    the service protects assistant text blocks but has no gate for assistant
    strings, and the Anthropic adapter hands assistant blocks over as strings,
    so the model's own earlier tables came back rewritten and it imitated the
    shape. The tool results those turns asked for stay compressible.
    """
    protected: Final = frozenset(get_protected_indices(messages)) | _retrieval_result_indices(
        messages, extra_retrieve_call_ids
    )
    return (
        protected
        | frozenset(
            index
            for group in group_tool_exchanges(messages)
            if any(member in protected for member in group)
            for index in group
        )
        | frozenset(index for index, message in enumerate(messages) if message.get("role") == "assistant")
    )


def _restore_protected_messages(
    messages: Sequence[dict[str, object]],
    compressed: Sequence[dict[str, object]],
    protected_indices: frozenset[int],
) -> Sequence[dict[str, object]]:
    """Put the rows that were held back from compression at their original positions.

    Requires one returned row per row actually sent, which ``_call_compress``
    enforces; a service that changed the row count is treated as a failure
    there, because a reshaped conversation cannot be re-interleaved.
    """
    sent_positions: Final = tuple(index for index in range(len(messages)) if index not in protected_indices)
    compressed_by_index: Final = dict(zip(sent_positions, compressed))
    return [
        messages[index] if index in protected_indices else compressed_by_index[index] for index in range(len(messages))
    ]


def _build_compress_failure_detail(status_code: int, body: str) -> dict[str, object]:
    """Build error details for failed /v1/compress responses.

    Adds troubleshooting hints for known deployment-related errors while
    preserving the upstream status code and response body.
    """
    if status_code == 404:
        return {
            "status_code": status_code,
            "body": body,
            "hint": (
                "The Headroom compression endpoint returned HTTP 404. "
                "Verify that the configured Headroom endpoint is correct and that "
                "the compression endpoint is available. If you are using a "
                "self-hosted deployment, some deployments require enabling remote "
                "compression (for example, HEADROOM_COMPRESS_ALLOW_REMOTE=1)."
            ),
        }
    return {"status_code": status_code, "body": body}


def _read_ccr_hashes(body: Mapping[str, object]) -> frozenset[str]:
    ccr_hashes: Final = body.get("ccr_hashes")
    if not _is_object_list(ccr_hashes):
        return frozenset()
    return frozenset(
        hash_value.lower()
        for hash_value in ccr_hashes
        if isinstance(hash_value, str) and _HASH_PATTERN.fullmatch(hash_value.lower())
    )


@dataclass(frozen=True, slots=True)
class _CompressResult:
    messages: list[dict[str, object]]
    succeeded: bool
    stats: dict[str, object]
    ccr_hashes: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _GatewayTurnFailed:
    failure: Failed
    start_time: float
    end_time: float


@dataclass(frozen=True, slots=True)
class _Retrieved:
    text: str


@dataclass(frozen=True, slots=True)
class _RetrieveFailed:
    text: str


def _build_headroom_retrieve_tool() -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "description": (
                "Retrieve original content that was compressed by Headroom. "
                "Call this when you encounter a compression marker containing a hash."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "hash": {
                        "type": "string",
                        "description": "The hex hash from the compression marker.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional search query for BM25-ranked retrieval.",
                    },
                },
                "required": ["hash"],
            },
        },
    }


def _request_tenant(request_data: Mapping[str, object]) -> tuple[object, ...] | None:
    auth: Final = request_user_api_key_auth(request_data)
    if not isinstance(auth, UserAPIKeyAuth):
        return None
    tenant: Final = (
        ("key", auth.api_key) if auth.api_key else ("principal", auth.org_id, auth.team_id, auth.user_id, auth.agent_id)
    )
    return tenant if any(tenant[1:]) else None


def _session_affinity(request_data: Mapping[str, object]) -> str | None:
    session_id: Final = get_caller_session_id(request_data)
    tenant: Final = _request_tenant(request_data)
    if not session_id or tenant is None:
        return None
    identity: Final = json.dumps(["headroom-affinity-v1", tenant, session_id], separators=(",", ":"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


async def _caller_may_use(request_data: Mapping[str, object], model: str) -> bool:
    """Whether the proxy serves ``model`` to this caller, checked as a per-request model alias target is: as the
    name the router gets, since no alias is applied after this guardrail. The auth, budget and rate-limit hooks
    already ran on the requested model, so the fields the caller sent are checked as safe for this model (a client
    ``api_base`` one deployment allows must not carry another's key), and the caller's per-model budgets and limits
    apply to it too, as for any model the proxy picks in the caller's place. Policies and per-model rate limits were
    matched and counted on the requested model only, so a model that adds either keeps the requested one."""
    from litellm.llms.anthropic.messages.caller_model_checks import caller_model_verdict
    from litellm.proxy.auth.auth_checks import can_key_call_resolved_model
    from litellm.proxy.auth.auth_utils import is_request_body_safe
    from litellm.proxy.auth.fallback_model_access import is_model_authorized_for_token
    from litellm.proxy.common_utils.http_parsing_utils import ResolvedModelTarget
    from litellm.proxy.hooks.parallel_request_limiter_v3 import caller_has_model_rate_limits
    from litellm.proxy.proxy_server import current_general_settings, llm_router, proxy_logging_obj

    auth: Final = request_user_api_key_auth(request_data)
    if llm_router is None or not isinstance(auth, UserAPIKeyAuth):
        return False
    requested: Final = request_data.get("model")
    if not isinstance(requested, str) or not await is_model_authorized_for_token(
        model=requested, valid_token=auth, llm_router=llm_router
    ):
        verbose_proxy_logger.debug("Headroom: keeping %s; the caller could not fall back to it by name", requested)
        return False
    if _caller_aliases(model, auth, llm_router):
        verbose_proxy_logger.debug("Headroom: keeping the requested model; the caller has an alias for %s", model)
        return False
    try:
        deployments: Final = llm_router.registry().deployments(model, source="for_request", request=request_data)
        if not deployments:
            verbose_proxy_logger.info("Headroom: keeping the requested model; %s is not a model on this proxy", model)
            return False
        if _model_guardrails_change(request_data, model, llm_router):
            verbose_proxy_logger.debug(
                "Headroom: keeping the requested model; %s has guardrails this request lacks", model
            )
            return False
        if not await _tags_reach(request_data, model, llm_router, deployments):
            verbose_proxy_logger.debug("Headroom: keeping the requested model; %s lacks this request's tags", model)
            return False
        if _model_adds_policies(request_data, model, auth):
            verbose_proxy_logger.debug("Headroom: keeping the requested model; %s adds policy guardrails", model)
            return False
        limiter: Final = proxy_logging_obj.get_proxy_hook("parallel_request_limiter")
        if await caller_has_model_rate_limits(limiter, auth, model):
            verbose_proxy_logger.debug("Headroom: keeping the requested model; the caller has rate limits on %s", model)
            return False
        await can_key_call_resolved_model(
            model=ResolvedModelTarget(model),
            llm_model_list=llm_router.registry().all(),
            valid_token=auth,
            llm_router=llm_router,
        )
        _ = is_request_body_safe(
            request_body=_fields_the_caller_sent(request_data),
            general_settings=current_general_settings(),
            llm_router=llm_router,
            model=model,
            team_id=auth.team_id,
        )
    except Exception as e:  # noqa: BLE001  # a model the caller may not use, or cannot be checked for, keeps the requested one
        verbose_proxy_logger.debug("Headroom: keeping the requested model; caller may not use %s: %s", model, e)
        return False
    metadata: Final = as_str_mapping(request_data.get("metadata"))
    verdict: Final = await caller_model_verdict(auth, model, llm_router, metadata)
    if verdict != "allowed":
        verbose_proxy_logger.debug("Headroom: keeping the requested model; %s is %s for this caller", model, verdict)
    return verdict == "allowed"


def _caller_aliases(model: str, auth: UserAPIKeyAuth, llm_router: Router) -> bool:
    """Whether the caller's key or team, or the proxy's alias map, sends ``model`` elsewhere. No alias is applied
    after this guardrail, so a move to that name would skip it and run the shared model."""
    from litellm.proxy.litellm_pre_call_utils import caller_alias_target, global_then_key_alias_target

    targets: Final = (caller_alias_target(model, auth, llm_router), global_then_key_alias_target(model, auth))
    return any(target != model for target in targets)


def _with_router_settings(request_data: Mapping[str, object]) -> Mapping[str, object]:
    """``request_data`` as the router will get it, with the key's or team's router settings merged in."""
    from litellm.proxy.route_llm_request import router_settings_override_updates

    sent: Final = {key: value for key, value in request_data.items() if key != "enable_tag_filtering"}
    return {**sent, **router_settings_override_updates(sent)}


async def _tags_reach(
    request_data: Mapping[str, object], model: str, llm_router: Router, deployments: Sequence[Mapping[str, object]]
) -> bool:
    """Whether tag routing would send this request to any of ``model``'s deployments."""
    from litellm.router_api import RoutingContext
    from litellm.router_strategy.tag_based_routing import (
        get_deployments_for_tag,
        get_tag_metadata_variable_name_from_kwargs,
    )

    field: Final = get_tag_metadata_variable_name_from_kwargs(request_data)
    metadata: Final = as_str_mapping(request_data.get(field)) or {}
    try:
        reached: Final = await get_deployments_for_tag(
            ctx=RoutingContext(llm_router),
            model=model,
            healthy_deployments=deployments,  # pyright: ignore[reportArgumentType]  # deployment dicts
            request_kwargs={**_with_router_settings(request_data), field: {**metadata}},  # pyright: ignore[reportArgumentType]  # the request kwargs
            metadata_variable_name=field,
            request_deployments=deployments,  # pyright: ignore[reportArgumentType]  # deployment dicts
        )
    except ValueError:
        return False
    return bool(reached)


def _holds_no_prompt_text(value: object) -> bool:
    """An effort value without an output format, the one part of an effort object that can quote the prompt. A
    Responses ``reasoning`` object's ``summary`` is a setting, so the caller's object is kept whole."""
    fields: Final = as_str_mapping(value)
    return fields is None or "format" not in fields


def _fallback_hops_allowed(request_data: Mapping[str, object]) -> bool:
    """Whether the router may take at least one fallback hop for this request, the hop back to the requested model."""
    from litellm.proxy.proxy_server import llm_router
    from litellm.router_api import fallbacks_disabled

    if fallbacks_disabled(request_data):
        return False
    limit: Final = _with_router_settings(request_data).get("max_fallbacks", getattr(llm_router, "max_fallbacks", None))
    return not isinstance(limit, int) or isinstance(limit, bool) or limit > 0


def _efforts_the_model_takes(
    request_data: Mapping[str, object], model: object, efforts: Mapping[str, object]
) -> Mapping[str, object]:
    """The lowered efforts ``model`` takes. Under drop_params LiteLLM drops a level the model refuses, running the
    model's default effort, so only a level its model group declares is kept. When the cost map declares none, the
    level is kept only if the router falls back from an unsupported param to the caller's effort."""
    from litellm.proxy.proxy_server import llm_router

    if not efforts:
        return efforts
    auth: Final = request_user_api_key_auth(request_data)
    group: Final = (
        llm_router.registry().group(
            model, include_hidden=True, team_id=auth.team_id if isinstance(auth, UserAPIKeyAuth) else None
        )
        if llm_router is not None and isinstance(model, str)
        else None
    )
    levels: Final = group.supported_reasoning_efforts if group is not None else None
    if levels is not None:
        return efforts_within(efforts, levels)
    fallback_setting: Final = _with_router_settings(request_data).get(
        "fallback_on_unsupported_params", getattr(llm_router, "fallback_on_unsupported_params", True)
    )
    return efforts if fallback_setting is not False else {}


def _fallbacks_to_requested(
    request_data: Mapping[str, object], returned: str, rewritten: Mapping[str, object]
) -> Mapping[str, object]:
    """The request's fallback settings once it moves to ``returned``, or runs at an effort Headroom lowered: first the
    requested model at the caller's effort, then the fallbacks the requested model has, so a returned model or effort
    that is refused, down or too small costs the caller nothing.

    The requested model runs with the caller's own effort, except an effort object that also holds an output format:
    the router prints fallback targets in its errors, and a format is prompt text.
    """
    from litellm.proxy.proxy_server import llm_router
    from litellm.router_api import fallback_chain, fallbacks_name_their_targets

    requested: Final = {key: request_data[key] for key in rewritten if _holds_no_prompt_text(request_data[key])}
    settings: Final = llm_router.settings() if llm_router is not None else None
    overridden: Final = _with_router_settings(request_data)

    def rewritten_list(name: str) -> tuple[str, Sequence[object]] | None:
        current: Final = overridden.get(name, getattr(settings, name, None))
        configured: Final = current if _is_object_list(current) else []
        if not configured and name != "fallbacks":
            return None
        if fallbacks_name_their_targets(configured):
            return name, [{returned: [requested, *configured]}]
        chain, _ = fallback_chain(configured, str(request_data["model"]))  # pyright: ignore[reportArgumentType]  # the fallbacks config shape
        others: Final = (entry for entry in configured if returned not in (as_str_mapping(entry) or {}))
        return name, [{returned: [requested, *(chain or ())]}, *others]

    return dict(filter(None, map(rewritten_list, _FALLBACK_LISTS)))


def _fields_the_caller_sent(request_data: Mapping[str, object]) -> Mapping[str, object]:
    """``request_data`` without what the proxy wrote into it from the key and team: their callback settings and the
    metadata it stamps. The pre-call pipeline already dropped caller-sent copies of both."""
    trusted_callback_vars: Final = as_str_mapping(request_data.get(TRUSTED_CALLBACK_VARS_FIELD)) or {}
    return {
        key: _without_proxy_owned_keys(value) if key in ("metadata", "litellm_metadata") else value
        for key, value in request_data.items()
        if key != TRUSTED_CALLBACK_VARS_FIELD and key not in trusted_callback_vars
    }


def _without_proxy_owned_keys(metadata: object) -> object:
    from litellm.proxy.litellm_pre_call_utils import is_proxy_owned_metadata_key

    fields: Final = as_str_mapping(metadata)
    if fields is None:
        return metadata
    return {key: value for key, value in fields.items() if not is_proxy_owned_metadata_key(key)}


def _model_adds_policies(request_data: Mapping[str, object], model: str, auth: UserAPIKeyAuth) -> bool:
    from litellm.litellm_core_utils.core_helpers import get_metadata_variable_name_from_kwargs
    from litellm.proxy.litellm_pre_call_utils import (
        REQUESTED_POLICIES_METADATA_KEY,
        RequestBodyPolicies,
        metadata_variable_name_for_request,
        policy_match_context,
        request_body_policies,
    )
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry

    if not get_policy_registry().is_initialized():
        return False
    metadata_name: Final = (
        get_metadata_variable_name_from_kwargs(request_data)
        if auth.request_route is None
        else metadata_variable_name_for_request(auth.request_route, request_data)
    )
    requested: Final = policy_match_context(request_data, metadata_name, auth)
    returned: Final = requested.model_copy(update={"model": model})
    in_body: Final = request_body_policies(
        (as_str_mapping(request_data.get(metadata_name)) or {}).get(REQUESTED_POLICIES_METADATA_KEY)
    )
    named: Final = RequestBodyPolicies(
        names=tuple(dict.fromkeys((*_metadata_policy_names(auth), *in_body.names))),
        policies_override=in_body.policies_override,
    )
    return not _policy_controls(returned, named) <= _policy_controls(requested, named)


class _CallerMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    metadata: object = None
    team_metadata: object = None
    project_metadata: object = None


def _metadata_policy_names(auth: UserAPIKeyAuth) -> tuple[str, ...]:
    """The policies set on the caller's key, team, and project metadata, which the proxy resolved on the requested
    model before this guardrail ran."""
    caller: Final = _CallerMetadata.model_validate(auth)
    listed: Final = (
        (as_str_mapping(metadata) or {}).get("policies")
        for metadata in (caller.metadata, caller.team_metadata, caller.project_metadata)
    )
    return tuple(dict.fromkeys(chain.from_iterable(map(_str_items, listed))))


def _str_items(value: object) -> tuple[str, ...]:
    return tuple(item for item in value if isinstance(item, str)) if _is_object_list(value) else ()


def _policy_controls(context: PolicyMatchContext, named: RequestBodyPolicies) -> frozenset[tuple[str, str]]:
    """The policies a request matches, by attachment or by name, with the guardrails and pipelines they resolve to,
    since one policy matched on two models can add a guardrail on only one of them."""
    from litellm.proxy.litellm_pre_call_utils import matched_policies
    from litellm.proxy.policy_engine.policy_resolver import PolicyResolver

    override: Final = dict(named.policies_override) if named.policies_override is not None else None
    names: Final = list(matched_policies(context, named.names, named.policies_override)[0])
    guardrails: Final = PolicyResolver.resolve_guardrails_for_context(
        context=context, policies=override, policy_names=names
    )
    pipelines: Final = PolicyResolver.resolve_pipelines_for_context(
        context=context, policies=override, policy_names=names
    )
    return frozenset(
        (
            *(("policy", name) for name in names),
            *(("guardrail", guardrail) for guardrail in guardrails),
            *(("pipeline", f"{policy}:{pipeline.model_dump_json()}") for policy, pipeline in pipelines),
        )
    )


def _model_guardrails_change(request_data: Mapping[str, object], model: str, llm_router: Router) -> bool:
    """Whether ``model``'s model-level guardrails add to the ones the proxy merged for the requested model, which
    ran before this guardrail and are the only ones the request will run."""
    from litellm.proxy.utils import (
        check_and_merge_model_level_guardrails,  # pyright: ignore[reportUnknownVariableType]  # takes and returns the untyped request dict
    )

    metadata: Final = as_str_mapping(request_data.get("metadata")) or {}
    merged: Final = (
        as_str_mapping(
            check_and_merge_model_level_guardrails(  # pyright: ignore[reportUnknownArgumentType]  # returns the untyped request dict
                data={**request_data, "metadata": {**metadata}},
                llm_router=llm_router,
                trust_client_model_info=False,
                model_alias=model,
            )
        )
        or {}
    )
    return (as_str_mapping(merged.get("metadata")) or {}).get("guardrails") != metadata.get("guardrails")


def _json_or_none(response: HttpxResponse) -> object:
    try:
        return _json_body(response)
    except ValueError:
        return None


def _request_contexts(request_data: object) -> tuple[HeadroomRequestContext, ...]:
    stored: Final = request_data.get(HEADROOM_REQUEST_CONTEXT_KEY) if _is_str_object_dict(request_data) else None
    if not isinstance(stored, tuple):
        return ()
    return tuple(c for c in _OBJECT_TUPLE_ADAPTER.validate_python(stored) if isinstance(c, HeadroomRequestContext))


def _store_request_contexts(
    request_data: MutableMapping[str, object], contexts: tuple[HeadroomRequestContext, ...]
) -> None:
    if contexts:
        request_data[HEADROOM_REQUEST_CONTEXT_KEY] = contexts
        return
    request_data.pop(HEADROOM_REQUEST_CONTEXT_KEY, None)


def _retrieve_hash(tool_call: Mapping[str, object]) -> str:
    arguments: Final = tool_call.get("arguments", {})
    raw_hash: Final = arguments.get("hash", "") if _is_str_object_dict(arguments) else ""
    return str(raw_hash).lower()


def has_headroom_retrieve_tool(tools: object) -> bool:
    return has_tool_with_name(tools, HEADROOM_RETRIEVE_TOOL_NAME)


def _extract_headroom_tool_calls(response: object) -> list[dict[str, object]]:
    return [
        {"id": tc["id"], "type": "function", "name": tc["name"], "arguments": tc["arguments"]}
        for tc in get_tool_calls_from_response(response)
        if tc["name"] == HEADROOM_RETRIEVE_TOOL_NAME
    ]


def _build_assistant_message_from_response(
    response: object,
    retrieved: Sequence[tuple[dict[str, object], str]],
) -> dict[str, object]:
    """Rebuild the chat-completions assistant turn for the retrieval follow-up.

    Only the ``headroom_retrieve`` calls are echoed, each answered by a tool
    result below. Other tool calls made in the same turn are omitted on purpose:
    the follow-up re-runs the model with the recovered content so it re-plans
    them. Echoing them would leave tool_calls with no matching tool result and
    the provider would reject the request.
    """
    return {
        "role": "assistant",
        "content": assistant_text_from_response(response),
        "tool_calls": [
            {
                "id": tool_call.get("id"),
                "type": "function",
                "function": {
                    "name": tool_call.get("name"),
                    "arguments": json.dumps(tool_call.get("arguments", {})),
                },
            }
            for tool_call, _ in retrieved
        ],
    }


def _is_responses_api_response(response: object) -> bool:
    # Real response objects can be plain dicts at runtime (e.g. TypedDict-based
    # response types), so getattr alone would silently miss the key -- use the
    # same dict-or-object accessor as the tool-call extractors.
    return isinstance(get_attribute_or_key(response, "output", None), list)


def _is_anthropic_messages_response(response: object) -> bool:
    return isinstance(get_attribute_or_key(response, "content", None), list)


def _build_anthropic_followup_messages(
    response: object,
    retrieved: list[tuple[dict[str, object], str]],
) -> list[dict[str, object]]:
    """Build Anthropic Messages API follow-up messages for a tool round-trip.

    Anthropic requires the tool_use block to be echoed back in an assistant
    message, paired with a tool_result block in a user message keyed by the
    same tool_use_id -- it does not accept chat-style tool-role messages. Any
    text the model wrote alongside the tool call is preserved, so its reasoning
    survives into the follow-up turn.
    """
    text: Final = assistant_text_from_response(response)
    assistant_message: Final[dict[str, object]] = {
        "role": "assistant",
        "content": ([{"type": "text", "text": text}] if text else [])
        + [
            {
                "type": "tool_use",
                "id": tool_call.get("id"),
                "name": tool_call.get("name"),
                "input": tool_call.get("arguments", {}),
            }
            for tool_call, _ in retrieved
        ],
    }
    user_message: Final[dict[str, object]] = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": tool_call.get("id"), "content": content}
            for tool_call, content in retrieved
        ],
    }
    return [assistant_message, user_message]


def _build_responses_followup_items(
    response: object,
    retrieved: list[tuple[dict[str, object], str]],
) -> list[dict[str, object]]:
    """Build Responses API input items for a tool round-trip.

    The Responses API does not accept chat-style assistant/tool messages as
    follow-up input; it requires the model's function_call to be echoed back
    paired with a function_call_output keyed by the same call_id. Any text the
    model wrote alongside the tool call is preserved.
    """
    text: Final = assistant_text_from_response(response)
    items: Final[list[dict[str, object]]] = [{"role": "assistant", "content": text}] if text else []
    for tool_call, content in retrieved:
        call_id = tool_call.get("id")
        items.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": tool_call.get("name"),
                "arguments": json.dumps(tool_call.get("arguments", {})),
            }
        )
        items.append({"type": "function_call_output", "call_id": call_id, "output": content})
    return items


class HeadroomGuardrail(CustomGuardrail):
    records_own_guardrail_information: ClassVar[bool] = True
    server_fulfilled_tool_names: ClassVar[frozenset[str]] = frozenset({HEADROOM_RETRIEVE_TOOL_NAME})

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        guardrail_name: str | None = None,
        event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None = None,
        default_on: bool = False,
        unreachable_fallback: str | None = None,
        timeout: float | None = None,
        ccr_retrieval: bool = True,
        gateway_turn: bool = False,
        compression_mode: HeadroomCompressionMode = "lossless",
        gateway_turn_request_fields: frozenset[HeadroomRequestField] = frozenset(),
        async_handler: AsyncHTTPHandler | None = None,
        clock: Callable[[], float] = time.monotonic,
        guardrail_id: str | None = None,
    ):
        self.headroom_api_base = (api_base or get_secret_str("HEADROOM_API_BASE") or "").rstrip("/")
        if not self.headroom_api_base:
            raise ValueError(
                "Headroom guardrail requires an API base URL. "
                "Set `api_base` in the guardrail config or HEADROOM_API_BASE env var."
            )
        self.headroom_api_key = api_key or get_secret_str("HEADROOM_API_KEY")
        self.headroom_model = model
        self.unreachable_fallback: Literal["fail_closed", "fail_open"] = (
            "fail_open" if unreachable_fallback == "fail_open" else "fail_closed"
        )
        self.ccr_retrieval = ccr_retrieval
        self.gateway_turn = gateway_turn
        self.compression_mode: HeadroomCompressionMode = compression_mode
        self.gateway_turn_request_fields = gateway_turn_request_fields
        self._gateway_turn_retry_at = 0.0
        self._clock = clock
        self.async_handler = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback,
        )
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            supported_event_hooks=list(self.get_supported_event_hooks()),
        )
        self.request_context_owner: Final = guardrail_id or f"{self.guardrail_name}:{self.headroom_api_base}"
        self.timeout = self._resolve_timeout(timeout)

    def _should_bypass(self, request_data: Mapping[str, object]) -> bool:
        psr: Final = request_data.get("proxy_server_request")
        if not _is_str_object_dict(psr):
            return False
        headers: Final = psr.get("headers")
        if not _is_str_object_dict(headers):
            return False
        value: Final = headers.get(BYPASS_HEADER)
        return str(value).lower() == "true"

    @staticmethod
    def _request_headers(affinity: str | None, api_key: str | None) -> dict[str, str]:
        headers: Final[dict[str, str]] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if affinity is not None:
            headers["x-headroom-affinity"] = affinity
        return headers

    @staticmethod
    def _resolve_timeout(timeout: float | None) -> httpx.Timeout:
        """Budget for one call to the compression service, unset meaning the default.

        Zero, negative and non-finite values are rejected instead of passed through:
        httpx accepts them, and the transport then reads 0 and inf as no deadline at
        all and a negative one as a deadline already past.
        """
        rejected: Final = timeout is not None and not (math.isfinite(timeout) and timeout > 0)
        if rejected:
            verbose_proxy_logger.warning(
                "Headroom: ignoring unusable timeout %s, using %s seconds",
                timeout,
                _COMPRESS_TIMEOUT_SECONDS,
            )
        seconds: Final = _COMPRESS_TIMEOUT_SECONDS if timeout is None or rejected else timeout
        return httpx.Timeout(timeout=seconds, connect=min(seconds, HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS))

    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        """Re-resolve the settings whose unset value the base implementation would otherwise copy over as None."""
        super().update_in_memory_litellm_params(litellm_params)
        self.gateway_turn_request_fields = frozenset(litellm_params.gateway_turn_request_fields or ())
        self.timeout = self._resolve_timeout(litellm_params.timeout)

    def _handle_compress_failure(
        self,
        messages: list[dict[str, object]],
        error: str,
        detail: dict[str, object],
    ) -> list[dict[str, object]]:
        if self.unreachable_fallback == "fail_open":
            verbose_proxy_logger.critical(
                "Headroom: %s; fail_open configured, forwarding request uncompressed. detail=%s",
                error,
                detail,
            )
            return messages
        raise HTTPException(status_code=502, detail={"error": error, **detail})

    async def _call_compress(
        self,
        messages: list[dict[str, object]],
        model: str | None,
        affinity: str | None,
    ) -> _CompressResult:
        payload: Final[dict[str, object]] = {"messages": messages}
        if model:
            payload["model"] = model
        if self.ccr_retrieval:
            payload["config"] = {"mode": "ccr"}

        response: Final = await self._post_compress(payload, affinity)
        if isinstance(response, str):
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service unreachable",
                    {"detail": response},
                ),
                False,
                {},
            )

        if response.status_code != 200:
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service returned an error",
                    _build_compress_failure_detail(response.status_code, response.text),
                ),
                False,
                {},
            )

        try:
            body: Final = _json_body(response)
        except ValueError:
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service returned non-JSON response",
                    {"body": response.text[:500]},
                ),
                False,
                {},
            )
        if not _is_str_object_dict(body):
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service returned unexpected response shape",
                    {"body": response.text[:500]},
                ),
                False,
                {},
            )

        compressed_messages: Final = body.get("messages")
        if not _is_object_list(compressed_messages):
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service response missing 'messages'",
                    {"body": response.text},
                ),
                False,
                {},
            )

        filtered: Final = [item for item in compressed_messages if _is_str_object_dict(item)]
        if not filtered:
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service returned empty message list",
                    {"body": response.text},
                ),
                False,
                {},
            )

        if len(filtered) != len(messages):
            # Rows are matched positionally when the never-compressed messages
            # are put back, so a reshaped conversation cannot be applied at all.
            return _CompressResult(
                self._handle_compress_failure(
                    messages,
                    "Headroom compression service changed the message count",
                    {"sent": len(messages), "returned": len(filtered)},
                ),
                False,
                {},
            )

        verbose_proxy_logger.debug(
            "Headroom: compressed %s tokens -> %s tokens (ratio %.2f)",
            body.get("tokens_before", "?"),
            body.get("tokens_after", "?"),
            body.get("compression_ratio", 0),
        )

        return _CompressResult(filtered, True, dict(compression_stats(body)), _read_ccr_hashes(body))

    async def _post_compress(self, payload: Mapping[str, object], affinity: str | None) -> HttpxResponse | str:
        try:
            sent: Final[HttpxResponse] = await self.async_handler.post(  # pyright: ignore[reportUnknownMemberType]  # AsyncHTTPHandler.post is untyped
                url=f"{self.headroom_api_base}/v1/compress",
                json=dict(payload),
                headers=self._request_headers(affinity, self.headroom_api_key),
                timeout=self.timeout,
            )
        except httpx.HTTPStatusError as e:
            return e.response
        except (httpx.ConnectError, httpx.TimeoutException, httpx.TransportError, litellm.Timeout) as e:
            return str(e)
        return sent

    async def _gateway_turn(self, payload: Mapping[str, object], affinity: str | None, row_key: str) -> GatewayOutcome:
        first: Final = await self._post_compress(payload, affinity)
        session_busy: Final = not isinstance(first, str) and first.status_code == 503
        sent: Final = await self._post_compress(payload, affinity) if session_busy else first
        if isinstance(sent, str):
            return Failed("Headroom compression service unreachable", {"detail": sent})
        return read_answer(sent.status_code, sent.text, _json_or_none(sent), row_key)

    async def _apply_gateway_turn(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: the rewritten request is written back into request_data
    ) -> GenericGuardrailAPIInputs | _GatewayTurnFailed | None:
        """Sends Headroom the provider request as the caller sent it and applies the request Headroom returns.

        None sends the request down the row path: a request with no caller is the auto-router's scratch
        request, a Headroom that 4xxs the turn predates it (a 413 rejects only that request), and a guardrail
        scoped away from system or tool rows, or a tool carrying credentials, must not reach Headroom whole. A
        failed turn goes to the row path too, which blocks or forwards it as a failed row call would, without
        calling Headroom again. A turn Headroom timed out compressing twice goes on uncompressed, as Headroom's
        per-message compression answers a timeout. A 4xx, a timed out, or a failed turn sends later requests
        down the row path for a while, so a hung Headroom stalls one request
        per pause instead of every one, and when the pause ends one request tries the turn while the rest wait
        for its answer on the row path. The inputs returned keep the same structured_messages object and carry
        no texts or tools, so no translation handler writes over the rewritten request.
        """
        tenant: Final = _request_tenant(request_data)
        row_key: Final = next((key for key in ROW_KEYS if key in request_data), None)
        rows: Final = request_data.get(row_key) if row_key else None
        if tenant is None or row_key is None or "structured_messages" not in inputs:
            return None
        if not _is_object_list(rows) or not rows:
            return None
        if self._scoped_away_from_rows() or carries_tool_credentials(request_data.get("tools")):
            return None

        configured_model: Final = self.headroom_model or request_data.get("model")
        model: Final = configured_model if isinstance(configured_model, str) else None
        payload: Final = gateway_payload(
            request_data,
            model,
            self.compression_mode,
            gateway_session_id(request_data, rows, model, self.compression_mode, tenant),
            client_anthropic_beta(request_data),
            self.gateway_turn_request_fields,
        )
        if self._gateway_turn_retry_at:
            self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
        start_time: Final = time.time()
        outcome: Final = await self._gateway_turn(payload, _session_affinity(request_data), row_key)
        end_time: Final = time.time()
        match outcome:
            case Unsupported(status_code=413):
                self._gateway_turn_retry_at = 0.0
                return None
            case Unsupported(status_code=status_code):
                self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
                verbose_proxy_logger.warning(
                    "Headroom at %s answered the gateway turn with HTTP %s, so requests use row compression "
                    "for the next %d seconds. headroom-ai 0.44.0 or later serves the gateway turn.",
                    self.headroom_api_base,
                    status_code,
                    _GATEWAY_TURN_RETRY_SECONDS,
                )
                return None
            case Failed(error=error):
                self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
                verbose_proxy_logger.warning(
                    "Headroom at %s failed the gateway turn (%s), so requests use row compression "
                    "for the next %d seconds.",
                    self.headroom_api_base,
                    error,
                    _GATEWAY_TURN_RETRY_SECONDS,
                )
                return _GatewayTurnFailed(outcome, start_time, end_time)
            case TimedOut(detail=detail):
                self._gateway_turn_retry_at = self._clock() + _GATEWAY_TURN_RETRY_SECONDS
                verbose_proxy_logger.warning(
                    "Headroom at %s timed out compressing the gateway turn, so the request goes on uncompressed "
                    "and requests use row compression for the next %d seconds.",
                    self.headroom_api_base,
                    _GATEWAY_TURN_RETRY_SECONDS,
                )
                self._record_outcome(
                    request_data,
                    "success",
                    {"compression_skipped": True, "skip_reason": "compression_timeout", **detail},
                    start_time,
                    end_time,
                )
                return GenericGuardrailAPIInputs(structured_messages=inputs["structured_messages"])
            case Rewritten(body=body, anthropic_beta=anthropic_beta, stats=stats):
                self._gateway_turn_retry_at = 0.0
                rewrites, dropped = request_rewrites(payload, body)
                fields: Final = await self._request_field_rewrites(request_data, payload, body)
                extra_headers: Final = extra_headers_with_beta(request_data.get("extra_headers"), anthropic_beta)
                applied: Final = applied_request_fields(request_data, fields)
                ran_on: Final = fields.get("model", request_data.get("model"))
                fallbacks: Final[Mapping[str, object]] = (
                    _fallbacks_to_requested(request_data, ran_on, fields) if fields and isinstance(ran_on, str) else {}
                )
                for key in dropped:
                    _ = request_data.pop(key, None)
                request_data.update(
                    {
                        **rewrites,
                        **fields,
                        **({"extra_headers": extra_headers} if extra_headers else {}),
                        **fallbacks,
                    }
                )
                self._record_outcome(
                    request_data,
                    "success",
                    stats,
                    start_time,
                    end_time,
                    applied,
                )
                return GenericGuardrailAPIInputs(structured_messages=inputs["structured_messages"])

    async def _request_field_rewrites(
        self, request_data: Mapping[str, object], payload: Mapping[str, object], body: Mapping[str, object]
    ) -> Mapping[str, object]:
        """The request fields beyond rows and tools that the config lets Headroom change, as Headroom returned them."""
        returned: Final = body.get("model")
        effort_model: Final = returned if isinstance(returned, str) else payload.get("model")
        efforts: Final[Mapping[str, object]] = (
            _efforts_the_model_takes(request_data, effort_model, effort_rewrites(request_data, body))
            if "reasoning_effort" in self.gateway_turn_request_fields
            else {}
        )
        if effort_model == request_data.get("model"):
            # A model may reject the lowered level, so it runs only with a fallback hop to the caller's own.
            return efforts if _fallback_hops_allowed(request_data) else {}
        if not isinstance(returned, str) or "model" not in self.gateway_turn_request_fields:
            return {}  # Headroom chose that effort for another model than the one that runs
        movable: Final = (
            self.headroom_model is None
            and _fallback_hops_allowed(request_data)
            and await _caller_may_use(request_data, returned)
        )
        return {**efforts, "model": returned} if movable else {}

    def _after_failed_gateway_turn(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: guardrail logging writes into request_data
        turned: _GatewayTurnFailed,
        had_rows_to_compress: bool,
    ) -> GenericGuardrailAPIInputs:
        if had_rows_to_compress:
            _ = self._handle_compress_failure([], turned.failure.error, dict(turned.failure.detail))
        self._record_outcome(
            request_data,
            "guardrail_failed_to_respond",
            {"error": "headroom compression unavailable; request forwarded uncompressed"},
            turned.start_time,
            turned.end_time,
        )
        return inputs

    def _scoped_away_from_rows(self) -> bool:
        return (
            effective_skip_system_message_for_guardrail(self)
            or effective_skip_tool_message_for_guardrail(self)
            or effective_scan_only_tool_results_for_guardrail(self)
        )

    def _record_outcome(
        self,
        request_data: dict[str, object],  # mutable-ok: guardrail logging writes into request_data
        status: GuardrailStatus,
        response: Mapping[str, object],
        start_time: float,
        end_time: float,
        applied: Mapping[str, AppliedRequestField] = MappingProxyType({}),
    ) -> None:
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=dict(response),
            request_data=request_data,
            guardrail_status=status,
            guardrail_provider=HEADROOM_GUARDRAIL_PROVIDER,
            start_time=start_time,
            end_time=end_time,
            duration=end_time - start_time,
            tracing_detail={"applied_request_fields": applied} if applied else None,
        )
        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)

    def _retrieve_key(self, context: HeadroomRequestContext) -> str | None:
        if context.owner == self.request_context_owner and context.api_base == self.headroom_api_base:
            return self.headroom_api_key
        return context.api_key.get_secret_value() if context.api_key is not None else None

    async def _call_retrieve(self, hash_value: str, context: HeadroomRequestContext, query: str | None = None) -> str:
        at_compress_address: Final = await self._fetch_retrieve(
            context.api_base, self._retrieve_key(context), context.affinity, hash_value, query
        )
        if (
            isinstance(at_compress_address, _RetrieveFailed)
            and context.owner == self.request_context_owner
            and context.api_base != self.headroom_api_base
        ):
            at_current_address: Final = await self._fetch_retrieve(
                self.headroom_api_base, self.headroom_api_key, context.affinity, hash_value, query
            )
            return at_current_address.text
        return at_compress_address.text

    async def _fetch_retrieve(
        self, api_base: str, api_key: str | None, affinity: str | None, hash_value: str, query: str | None
    ) -> _Retrieved | _RetrieveFailed:
        try:
            raw_response: HttpxResponse = await self.async_handler.get(  # pyright: ignore[reportUnknownMemberType]  # AsyncHTTPHandler.get is untyped
                url=f"{api_base}/v1/retrieve/{hash_value}",
                params={"query": query} if query else {},
                headers=self._request_headers(affinity, api_key),
                timeout=self.timeout,
            )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.TransportError, litellm.Timeout) as e:
            verbose_proxy_logger.warning("Headroom: retrieve failed for hash=%s: %s", hash_value, e)
            return _RetrieveFailed(f"[Headroom: retrieval failed for hash={hash_value}]")

        if raw_response.status_code == 404:
            return _RetrieveFailed(f"[Headroom: hash={hash_value} not found or expired]")

        if raw_response.status_code != 200:
            verbose_proxy_logger.warning(
                "Headroom: retrieve returned %s for hash=%s",
                raw_response.status_code,
                hash_value,
            )
            return _RetrieveFailed(f"[Headroom: retrieval error {raw_response.status_code} for hash={hash_value}]")

        try:
            body: Final = _json_body(raw_response)
        except ValueError:
            return _Retrieved(raw_response.text)

        if _is_str_object_dict(body):
            original_content: Final = body.get("original_content")
            if isinstance(original_content, str):
                return _Retrieved(original_content)

        return _Retrieved(str(body))

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if input_type != "request":
            return inputs

        other_contexts: Final = tuple(
            c for c in _request_contexts(request_data) if c.owner != self.request_context_owner
        )
        _store_request_contexts(request_data, other_contexts)
        if self._should_bypass(request_data):
            verbose_proxy_logger.debug("Headroom: %s header set; skipping compression", BYPASS_HEADER)
            return inputs

        if request_data.get("background"):
            verbose_proxy_logger.debug("Headroom: background request; skipping compression")
            return inputs

        structured_messages: Final = inputs.get("structured_messages")
        messages: Final = (
            [m for m in structured_messages if _is_str_object_dict(m)] if _is_object_list(structured_messages) else []
        )

        # The last user message is the instruction the model is being asked to
        # act on, so replacing it with a marker means the model answers a
        # retrieval result instead of the request. Protected rows are held back
        # from the payload rather than pinned after the fact, so their tokens
        # are not counted as savings we never apply; the Anthropic write-back
        # discards a compressed system prompt outright. Keep it that way unless
        # /v1/compress grows a field for sending the live turn as the retrieval
        # query without compressing it: query-aware compression reads the newest
        # user message, so it is withheld here at some cost to history ranking.
        raw_retrieve_call_ids: Final = _raw_retrieve_call_ids(request_data.get("messages")) | _raw_retrieve_call_ids(
            request_data.get("input")
        )
        protected_indices: Final = _protected_indices(messages, raw_retrieve_call_ids)
        compressible: Final = [m for i, m in enumerate(messages) if i not in protected_indices]
        turned: Final = (
            await self._apply_gateway_turn(inputs, request_data)
            if self.gateway_turn
            and (compressible or request_data.get("tools"))
            and self._clock() >= self._gateway_turn_retry_at
            else None
        )
        if turned is not None and not isinstance(turned, _GatewayTurnFailed):
            return turned
        if not messages:
            return inputs
        if isinstance(turned, _GatewayTurnFailed):
            return self._after_failed_gateway_turn(inputs, request_data, turned, bool(compressible))
        if not compressible:
            return inputs

        model: Final = self.headroom_model or request_data.get("model")
        start_time: Final = time.time()
        affinity: Final = _session_affinity(request_data)
        result: Final = await self._call_compress(
            messages=_flatten_messages_for_compression(compressible),
            model=model if isinstance(model, str) else None,
            affinity=affinity,
        )
        end_time: Final = time.time()

        if not result.succeeded:
            self._record_outcome(
                request_data,
                "guardrail_failed_to_respond",
                {"error": "headroom compression unavailable; request forwarded uncompressed"},
                start_time,
                end_time,
            )
            # Hand back the caller's own inputs object. Translation handlers
            # detect "the guardrail rewrote the messages" by identity, so
            # returning a rebuilt copy sends an unchanged request through the
            # write-back and restructures it for nothing.
            return inputs

        compressed: Final = _restore_protected_messages(
            messages=messages,
            compressed=_restore_content_shapes(originals=compressible, returned=result.messages),
            protected_indices=protected_indices,
        )

        self._record_outcome(request_data, "success", result.stats, start_time, end_time)

        hashes: Final[frozenset[str]] = result.ccr_hashes if self.ccr_retrieval else frozenset()
        if not hashes:
            return {**inputs, "structured_messages": compressed}  # pyright: ignore[reportReturnType]

        expires_at: Final = time.monotonic() + _HASH_CACHE_TTL_SECONDS
        _store_request_contexts(
            request_data,
            (
                *other_contexts,
                HeadroomRequestContext(
                    frozenset(hashes),
                    affinity,
                    expires_at,
                    owner=self.request_context_owner,
                    api_base=self.headroom_api_base,
                    api_key=SecretStr(self.headroom_api_key) if self.headroom_api_key else None,
                ),
            ),
        )

        existing_tools: Final = inputs.get("tools")
        retrieve_tool: Final = _build_headroom_retrieve_tool()
        if isinstance(existing_tools, list) and not has_headroom_retrieve_tool(existing_tools):
            merged_tools: list[object] = list(existing_tools) + [retrieve_tool]
        elif existing_tools is None:
            merged_tools = [retrieve_tool]
        else:
            merged_tools = list(existing_tools) if isinstance(existing_tools, list) else [retrieve_tool]

        return {**inputs, "structured_messages": compressed, "tools": merged_tools}  # pyright: ignore[reportReturnType]

    async def async_pre_call_deployment_hook(
        self,
        kwargs: dict[str, object],
        call_type: CallTypes | None,
    ) -> dict[str, object] | None:  # mutable-ok: overrides CustomLogger hook whose contract is a plain dict
        base_result: Final = await super().async_pre_call_deployment_hook(kwargs, call_type)
        if call_type not in _STREAM_CONVERTIBLE_CALL_TYPES:
            return base_result
        effective: Final = kwargs if base_result is None else _REQUEST_DATA_ADAPTER.validate_python(base_result)
        if not effective.get("stream") or effective.get("background"):
            return base_result
        if not has_headroom_retrieve_tool(effective.get("tools")):
            return base_result
        return as_converted_stream(effective, HEADROOM_INTERCEPTION_PREFIX)

    def _own_context(self, contexts: tuple[HeadroomRequestContext, ...]) -> HeadroomRequestContext | None:
        return next((c for c in contexts if c.owner == self.request_context_owner), None)

    def _issuer_of(self, context: HeadroomRequestContext) -> HeadroomGuardrail | None:
        if context.owner == self.request_context_owner:
            return self
        registered: Final[Sequence[object]] = litellm.callbacks
        return next(
            (
                callback
                for callback in registered
                if isinstance(callback, HeadroomGuardrail) and callback.request_context_owner == context.owner
            ),
            None,
        )

    async def _answer_retrieve(
        self, tool_call: Mapping[str, object], live_contexts: tuple[HeadroomRequestContext, ...]
    ) -> str:
        hash_value: Final = _retrieve_hash(tool_call)
        context: Final = next((c for c in live_contexts if hash_value in c.issued_hashes), None)
        if context is None:
            verbose_proxy_logger.warning(
                "Headroom CCR: rejecting hash=%s not produced by current request compression",
                hash_value,
            )
            return f"[Headroom: hash={hash_value} was not produced by the current request]"
        arguments: Final = tool_call.get("arguments", {})
        query: Final = arguments.get("query") if _is_str_object_dict(arguments) else None
        answerer: Final = self._issuer_of(context) or self
        content: Final = await answerer._call_retrieve(
            hash_value=hash_value, context=context, query=str(query) if query else None
        )
        verbose_proxy_logger.debug("Headroom CCR: retrieved hash=%s (%d chars)", hash_value, len(content))
        return content

    def _claims_retrieve(self, contexts: tuple[HeadroomRequestContext, ...], called_hashes: frozenset[str]) -> bool:
        own: Final = self._own_context(contexts)
        if own is not None and own.issued_hashes & called_hashes:
            return True
        return not any(c.issued_hashes & called_hashes and self._issuer_of(c) is not None for c in contexts)

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: object,
        tools: object,
        stream: bool,
        custom_llm_provider: str,
        kwargs: object,
    ) -> tuple[bool, dict[str, object]]:
        if not has_headroom_retrieve_tool(tools):
            return False, {}

        tool_calls: Final = _extract_headroom_tool_calls(response)
        if not tool_calls:
            return False, {}

        called_hashes: Final = frozenset(_retrieve_hash(tc) for tc in tool_calls)
        if not self._claims_retrieve(_request_contexts(kwargs), called_hashes):
            return False, {}

        return True, {"tool_calls": tool_calls}

    async def async_build_agentic_loop_plan(
        self,
        tools: dict,
        model: str,
        messages: list[dict[str, object]],
        response: object,
        anthropic_messages_provider_config: BaseAnthropicMessagesConfig | None,
        anthropic_messages_optional_request_params: dict,
        logging_obj: LiteLLMLoggingObj | None,
        stream: bool,
        kwargs: dict,
    ) -> AgenticLoopPlan:
        tool_calls: Final[list[dict[str, object]]] = tools.get("tool_calls", [])

        now: Final = time.monotonic()
        live_contexts: Final = tuple(
            c for c in _request_contexts(_REQUEST_DATA_ADAPTER.validate_python(kwargs)) if c.expires_at > now
        )
        retrieved: Final[list[tuple[dict[str, object], str]]] = [
            (tc, await self._answer_retrieve(tc, live_contexts)) for tc in tool_calls
        ]

        if _is_responses_api_response(response):
            follow_up_messages = list(messages) + _build_responses_followup_items(response, retrieved)
        elif _is_anthropic_messages_response(response):
            follow_up_messages = list(messages) + _build_anthropic_followup_messages(response, retrieved)
        else:
            assistant_message: Final = _build_assistant_message_from_response(response, retrieved)
            tool_results: Final = [
                {"role": "tool", "tool_call_id": tc.get("id"), "content": content} for tc, content in retrieved
            ]
            follow_up_messages = list(messages) + [assistant_message] + tool_results

        max_tokens: Final[int | None] = anthropic_messages_optional_request_params.get("max_tokens") or kwargs.get(
            "max_tokens"
        )
        optional_params_without_max_tokens: Final = {
            k: v for k, v in anthropic_messages_optional_request_params.items() if k != "max_tokens"
        }

        full_model_name = model
        if logging_obj is not None:
            model_call_details: Final = require_attributes(
                _DECODED_JSON.validate_python(getattr(logging_obj, "model_call_details", {})), _SupportsGet, "get"
            )
            agentic_params: Final = require_attributes(
                model_call_details.get("agentic_loop_params", {}), _SupportsGet, "get"
            )
            candidate: Final = agentic_params.get("model", model)
            if isinstance(candidate, str) and candidate:
                full_model_name = candidate

        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                model=full_model_name,
                messages=follow_up_messages,
                max_tokens=max_tokens,
                optional_params=optional_params_without_max_tokens,
                kwargs={
                    **{
                        k: v
                        for k, v in _REQUEST_DATA_ADAPTER.validate_python(kwargs).items()
                        if not k.startswith("_headroom") and k != "litellm_logging_obj"
                    },
                    **({HEADROOM_REQUEST_CONTEXT_KEY: live_contexts} if live_contexts else {}),
                },
            ),
            metadata={"tool_type": "headroom_ccr"},
            bills_every_round=True,
        )

    @staticmethod
    def get_config_model() -> type[GuardrailConfigModel[object]] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.headroom import (
            HeadroomGuardrailConfigModel,
        )

        return HeadroomGuardrailConfigModel
