import asyncio
import concurrent.futures
import contextvars
import copy
import hashlib
import json
import logging
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache, reduce
from itertools import chain, groupby, takewhile
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # transform entry points take typed JSON, and validating a message union drops its untyped keys
    runtime_checkable,
)

from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger, verbose_proxy_logger, verbose_router_logger
from litellm.constants import REPLAYED_REASONING_GUARDRAIL_SCOPE, UNSCANNED_REASONING_KWARG
from litellm.integrations.custom_guardrail import (
    count_replayed_reasoning_block,
    during_records,
    fold_replayed_reasoning_scans,
    guardrail_entry_scope,
    guardrail_log_entries,
    guardrail_log_entries_since,
    guardrail_scope,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    get_or_create_metadata_bucket,  # pyright: ignore[reportUnknownVariableType]  # it returns the untyped metadata dict
)
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.litellm_core_utils.guardrail_token_map import (
    GuardrailTokenMaps,
    RefusedTokenMap,
    StagedTokenMap,
    token_maps_of,
    with_placeholders_renamed,
    with_token_maps_held_aside,
)
from litellm.litellm_core_utils.network_fetch_guard import NetworkFetchRefused, without_network_fetches
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import strip_encrypted_reasoning_from_messages
from litellm.litellm_core_utils.routing_common_utils import get_request_team_id
from litellm.llms.anthropic.common_utils import replays_unsigned_thinking, verifies_claude_thinking_signatures
from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts, unappliable_request_rewrite
from litellm.responses.litellm_completion_transformation.reasoning_items import thinking_block_texts, with_thinking_text
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router_api import encrypted_reasoning_origin, fallback_continuation, fallbacks_disabled
from litellm.types.llms.openai import ChatCompletionAssistantMessage
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    GenericGuardrailAPIInputs,
    LlmProviders,
    LlmProvidersSet,
    StandardLoggingGuardrailInformation,
)
from litellm.utils import ProviderConfigManager, filter_out_litellm_params, get_deployment_order

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.chat.transformation import BaseConfig
    from litellm.types.llms.anthropic import AnthropicMessagesRequest
    from litellm.types.llms.openai import AllMessageValues, ResponseInputParam, ResponsesAPIOptionalRequestParams

_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_JSON_OBJECTS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_JSON_LIST: Final = TypeAdapter(list[object])
_PLACEHOLDER_TEXT: Final = "x"
_PLACEHOLDER_IMAGE_DATA: Final = "iVBORw0KGgo="
_UNPROBED_PARAMS: Final = frozenset({"messages", "stream", "stream_options", "user", "metadata", "n"})
_ROUTING_KEYS: Final = ("model", "custom_llm_provider", "api_base", "base_model", "use_litellm_proxy")
_BODY_NEUTRAL_PARAMS: Final = frozenset(
    {"api_key", "rpm", "tpm", "max_parallel_requests", "timeout", "stream_timeout", "num_retries", "max_retries"}
)
_FALLBACK_KINDS: Final = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
_REASONING_ROW_KEYS: Final = ("messages", "input")
_UNREAD_API_KEY: Final = "unread"
_OPENAI_LIKE_CHAT_PROVIDERS: Final = frozenset({LlmProviders.MARITALK.value, LlmProviders.AMAZON_NOVA.value})
_NESTED_TEXT_KEYS: Final = frozenset({"text", "content", "thinking", "summary", "reasoning", "reasoning_content"})
REPLAYED_REASONING_SCOPE: Final = REPLAYED_REASONING_GUARDRAIL_SCOPE
_MARKER_PATTERN: Final = re.compile(r"\[litellm-replayed-reasoning-(\d+)\]")
_OFF_LOOP_ENTRIES: Final = 64
_MainResult = TypeVar("_MainResult")
_Walked = TypeVar("_Walked")
_Ran = TypeVar("_Ran")
_UNREACHED: Final = object()
_probing: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar(
    "litellm_replayed_reasoning_probe", default=False
)


class _QuietDuringProbe(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _probing.get()


_QUIET_DURING_PROBE: Final = _QuietDuringProbe()
for _logger in (verbose_logger, verbose_proxy_logger, verbose_router_logger):
    _logger.addFilter(_QUIET_DURING_PROBE)


class DeploymentLookup(Protocol):
    def deployments(
        self, model_name: str | None = None, *, team_id: str | None = None
    ) -> Sequence[Mapping[str, object]] | None: ...


class FallbackSettings(Protocol):
    @property
    def fallbacks(self) -> object: ...

    @property
    def context_window_fallbacks(self) -> object: ...

    @property
    def content_policy_fallbacks(self) -> object: ...


def proxy_deployments() -> DeploymentLookup | None:
    if "litellm.proxy.proxy_server" not in sys.modules:
        return None
    from litellm.proxy.proxy_server import llm_router

    return llm_router.registry() if llm_router is not None else None


def proxy_router_settings() -> FallbackSettings | None:
    if "litellm.proxy.proxy_server" not in sys.modules:
        return None
    from litellm.proxy.proxy_server import llm_router

    return llm_router.settings() if llm_router is not None else None


@dataclass(frozen=True, slots=True)
class ReasoningLookups:
    deployments: Callable[[], DeploymentLookup | None] = proxy_deployments
    settings: Callable[[], FallbackSettings | None] = proxy_router_settings


@dataclass(frozen=True, slots=True)
class ReplayedReasoningText:
    msg_idx: int
    path: tuple[str | int, ...]
    field: str | int
    text: str
    signed: bool = False


@dataclass(frozen=True, slots=True)
class ProbedReasoning:
    sent: tuple[ReplayedReasoningText, ...] = ()
    skipped_as_signed: tuple[ReplayedReasoningText, ...] = ()
    fallback_only: tuple[ReplayedReasoningText, ...] = ()
    serving_order: int | None = None
    revealed: tuple[tuple[str, ReplayedReasoningText], ...] = ()
    fallback_senders: tuple[tuple[str, ReplayedReasoningText], ...] = ()


@dataclass(frozen=True, slots=True)
class _Target:
    model: str
    provider: str
    api_base: str | None
    base_model: str | None
    litellm_params: Mapping[str, object]
    model_info: Mapping[str, object]
    primary: bool = True
    resolved: bool = True
    fallback_hop: bool = False
    requested: bool = True

    @property
    def probe_key(self) -> str:
        shaping: Final = {key: value for key, value in self.litellm_params.items() if key not in _BODY_NEUTRAL_PARAMS}
        return json.dumps(
            [self.provider, self.model, self.api_base, self.base_model, self.fallback_hop, shaping],
            sort_keys=True,
            default=str,
        )

    @property
    def verifies_signatures(self) -> bool:
        return self.resolved and _may_verify_claude_signatures(
            self.provider, self.model, self.base_model, self.api_base
        )


_CLAUDE_HOSTING_PROVIDERS: Final = frozenset(
    {"anthropic", "bedrock", "vertex_ai", "vertex_ai_beta", "azure_ai", "litellm_proxy", "databricks", "snowflake"}
)
_REGION_PREFIX: Final = re.compile(r"^(?:us|eu|apac|global|us-gov|jp|au|ca)\.")


def _model_name_forms(name: str) -> tuple[str, ...]:
    lowered: Final = name.lower()
    segment: Final = lowered.rsplit("/", 1)[-1]
    return (lowered, segment, _REGION_PREFIX.sub("", segment))


def _is_priced_model(entry: object) -> bool:
    fields: Final = as_str_mapping(entry) or _NO_FIELDS
    return isinstance(fields.get("litellm_provider"), str) and isinstance(fields.get("mode"), str)


def _live_cost_map() -> Mapping[str, object]:
    return as_str_mapping(litellm.model_cost) or _NO_FIELDS  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the cost map is loaded untyped


@lru_cache(maxsize=1)
def _cost_map_models(cost_map_version: tuple[int, int]) -> frozenset[str]:
    return frozenset(
        chain.from_iterable(
            _model_name_forms(name) for name, entry in _live_cost_map().items() if _is_priced_model(entry)
        )
    )


def _names_known_model(name: str) -> bool:
    cost_map: Final = _live_cost_map()
    known: Final = _cost_map_models((id(cost_map), len(cost_map)))
    return any(form in known for form in _model_name_forms(name))


def _may_verify_claude_signatures(provider: str, model: str, base_model: str | None, api_base: str | None) -> bool:
    if base_model and verifies_claude_thinking_signatures(provider, base_model, api_base):
        return True
    if base_model and _names_known_model(base_model):
        return False
    if verifies_claude_thinking_signatures(provider, model, api_base):
        return True
    return (
        provider in _CLAUDE_HOSTING_PROVIDERS
        and not _names_known_model(model)
        and (api_base is None or not replays_unsigned_thinking(api_base))
    )


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _marker(index: int) -> str:
    return f"[litellm-replayed-reasoning-{index}]"


def _fallback_lists(request: Mapping[str, object], settings: FallbackSettings | None) -> tuple[Sequence[object], ...]:
    override: Final = as_str_mapping(request.get("router_settings_override")) or _NO_FIELDS
    configured: Final = (
        ()
        if settings is None
        else (settings.fallbacks, settings.context_window_fallbacks, settings.content_policy_fallbacks)
    )
    sources: Final = (
        *(request.get(kind) for kind in _FALLBACK_KINDS),
        *(override.get(kind) for kind in _FALLBACK_KINDS),
        *configured,
    )
    return tuple(entries for entries in map(as_object_list, sources) if entries)


def _fallback_groups(group: str, fallback_lists: Sequence[Sequence[object]]) -> tuple[str, ...]:
    return tuple(chain.from_iterable(fallback_continuation(list(entries), group) for entries in fallback_lists))


def _drained(queue: "deque[_Walked]") -> Iterator[_Walked]:  # mutable-ok: the walk's own queue, emptied as it goes
    while queue:
        yield queue.popleft()


def _popped(stack: list[_Walked]) -> Iterator[_Walked]:  # mutable-ok: the walk's own stack, emptied as it goes
    while stack:
        yield stack.pop()


def _closure(start: tuple[str, ...], fallback_lists: Sequence[Sequence[object]]) -> tuple[str, ...]:
    pending: Final = deque(start)
    seen: Final[dict[str, None]] = {}  # mutable-ok: the groups visited, in the order they were visited
    for group in _drained(pending):
        if group not in seen:
            seen[group] = None
            pending.extend(_fallback_groups(group, fallback_lists))
    return tuple(seen)


def _model_groups(request: Mapping[str, object], settings: FallbackSettings | None) -> tuple[str, ...]:
    model: Final = _optional_str(request.get("model"))
    if model is None:
        return ()
    if fallbacks_disabled(request):
        return (model,)
    return _closure((model,), _fallback_lists(request, settings))


def _declared_provider_and_model(model: str, provider_hint: str | None) -> tuple[str, str] | None:
    if provider_hint is not None and provider_hint in LlmProvidersSet:
        return provider_hint, model.removeprefix(f"{provider_hint}/")
    prefix, separator, rest = model.partition("/")
    return (prefix, rest) if separator and prefix in LlmProvidersSet else None


def _inferred_provider_and_model(model: str, provider_hint: str | None, api_base: str | None) -> tuple[str, str] | None:
    try:
        resolved_model, provider = resolve_model_and_provider_for_metadata(model, provider_hint, api_base)
    except litellm.BadRequestError:
        return None
    return provider, resolved_model


def _provider_and_model(litellm_params: Mapping[str, object], model: str) -> tuple[str, str] | None:
    if (
        litellm_params.get("use_litellm_proxy") is True
        or litellm.LiteLLMProxyChatConfig.should_use_litellm_proxy_by_default()
    ):
        return LlmProviders.LITELLM_PROXY.value, model.removeprefix(f"{LlmProviders.LITELLM_PROXY.value}/")
    provider_hint: Final = _optional_str(litellm_params.get("custom_llm_provider"))
    api_base: Final = _optional_str(litellm_params.get("api_base"))
    resolved: Final = _declared_provider_and_model(model, provider_hint) or _inferred_provider_and_model(
        model, provider_hint, api_base
    )
    if resolved is None:
        return None
    return _served_provider(resolved[0], resolved[1], api_base), resolved[1]


def _served_provider(provider: str, model: str, api_base: str | None) -> str:
    if provider != LlmProviders.AZURE_AI.value:
        return provider
    _, _, served = litellm.AzureAIStudioConfig().get_openai_compatible_provider_info(
        model, api_base, _UNREAD_API_KEY, provider
    )
    return served


def _unresolved(model: str, model_info: Mapping[str, object], primary: bool, requested: bool) -> _Target:
    return _Target(model, "", None, None, _NO_FIELDS, model_info, primary=primary, resolved=False, requested=requested)


def _target(
    litellm_params: Mapping[str, object],
    model_info: Mapping[str, object],
    primary: bool,
    fallback_hop: bool = False,
    *,
    requested: bool | None = None,
) -> _Target:
    in_requested_group: Final = primary if requested is None else requested
    model: Final = _optional_str(litellm_params.get("model")) or ""
    api_base: Final = _optional_str(litellm_params.get("api_base"))
    resolved: Final = _provider_and_model(litellm_params, model)
    if resolved is None:
        return _unresolved(model, model_info, primary, in_requested_group)
    provider, target_model = resolved
    base_model: Final = _optional_str(litellm_params.get("base_model")) or _optional_str(model_info.get("base_model"))
    return _Target(
        model=target_model,
        provider=provider,
        api_base=api_base,
        base_model=base_model,
        litellm_params=MappingProxyType(
            {
                **litellm_params,
                "custom_llm_provider": provider,
                "api_base": api_base,
                **({"base_model": base_model} if base_model else {}),
            }
        ),
        model_info=model_info,
        primary=primary,
        fallback_hop=fallback_hop,
        requested=in_requested_group,
    )


def _serving_order(deployments: Sequence[Mapping[str, object]]) -> int | None:
    orders: Final = tuple(order for order in map(get_deployment_order, deployments) if order is not None)
    return min(orders) if orders else None


@dataclass(frozen=True, slots=True)
class _RequestTargets:
    targets: tuple[_Target, ...]
    serving_order: int | None


def _group_targets(
    group: str,
    request: Mapping[str, object],
    deployments: Sequence[Mapping[str, object]] | None,
    serving_order: int | None,
) -> Iterator[_Target]:
    requested: Final = group == request.get("model")
    if not deployments:
        routing: Final = {key: request[key] for key in _ROUTING_KEYS if key in request}
        yield _target({**(routing if requested else {}), "model": group}, _NO_FIELDS, requested, not requested)
        return
    for deployment in deployments:
        yield _deployment_target(
            deployment, serves_first=requested and _in_order(deployment, serving_order), requested=requested
        )


def _in_order(deployment: Mapping[str, object], serving_order: int | None) -> bool:
    return serving_order is None or get_deployment_order(deployment) == serving_order


def _deployment_target(deployment: Mapping[str, object], *, serves_first: bool, requested: bool) -> _Target:
    return _target(
        as_str_mapping(deployment.get("litellm_params")) or _NO_FIELDS,
        as_str_mapping(deployment.get("model_info")) or _NO_FIELDS,
        serves_first,
        fallback_hop=not serves_first,
        requested=requested,
    )


def _silent_models(deployment: Mapping[str, object]) -> tuple[str, ...]:
    silent_model: Final = (as_str_mapping(deployment.get("litellm_params")) or _NO_FIELDS).get("silent_model")
    if isinstance(silent_model, str):
        return (silent_model,)
    return tuple(name for name in as_object_list(silent_model) or () if isinstance(name, str))


def _mirror_targets(group: str, deployments: Sequence[Mapping[str, object]] | None) -> Iterator[_Target]:
    if not deployments:
        yield _target({"model": group}, _NO_FIELDS, False, True)
        return
    for deployment in deployments:
        yield _deployment_target(deployment, serves_first=False, requested=False)


def _request_targets(request: Mapping[str, object], lookups: ReasoningLookups) -> _RequestTargets:
    registry: Final = lookups.deployments()
    settings: Final = lookups.settings()
    groups: Final = _model_groups(request, settings)
    team_id: Final = get_request_team_id(request)

    def lookup(group: str) -> Sequence[Mapping[str, object]] | None:
        return registry.deployments(group, team_id=team_id) if registry else None

    deployments: Final = MappingProxyType({group: lookup(group) for group in groups})
    silent_models: Final = tuple(
        chain.from_iterable(map(_silent_models, chain.from_iterable(found or () for found in deployments.values())))
    )
    mirrors: Final = _mirror_groups(silent_models, request, settings)
    requested: Final = deployments.get(_optional_str(request.get("model")) or "")
    serving_order: Final = _serving_order(requested) if requested else None
    return _RequestTargets(
        (
            *chain.from_iterable(_group_targets(group, request, deployments[group], serving_order) for group in groups),
            *chain.from_iterable(_mirror_targets(group, lookup(group)) for group in mirrors),
        ),
        serving_order,
    )


def _mirror_groups(
    silent_models: Sequence[str], request: Mapping[str, object], settings: FallbackSettings | None
) -> tuple[str, ...]:
    if not silent_models:
        return ()
    if fallbacks_disabled(request):
        return tuple(dict.fromkeys(silent_models))
    return _closure(tuple(silent_models), _fallback_lists(request, settings))


def _thinking_text(block: object) -> tuple[str, bool] | None:
    match block:
        case {"type": "thinking", "thinking": str(text), "signature": str(signature)} if text and signature:
            return text, True
        case {"type": "thinking", "thinking": str(text)} if text:
            return text, False
        case _:
            return None


def thinking_texts(msg_idx: int, field: str, blocks: object) -> Iterator[ReplayedReasoningText]:
    for block_idx, block in enumerate(as_object_list(blocks) or ()):
        if (found := _thinking_text(block)) is not None:
            yield ReplayedReasoningText(msg_idx, (field, block_idx), "thinking", found[0], signed=found[1])


def _think_chunk_texts(msg_idx: int, content: object) -> Iterator[ReplayedReasoningText]:
    for part_idx, part in enumerate(as_object_list(content) or ()):
        match part:
            case {"type": "thinking", "thinking": object() as items}:
                for item_idx, item in enumerate(as_object_list(items) or ()):
                    match item:
                        case {"type": "text", "text": str(text)} if text:
                            yield ReplayedReasoningText(
                                msg_idx, ("content", part_idx, "thinking", item_idx), "text", text
                            )
                        case _:
                            pass
            case _:
                pass


_NestedEntry: TypeAlias = tuple[tuple[str | int, ...], str | int, object]


def _nested_entries(path: tuple[str | int, ...], value: object) -> tuple[_NestedEntry, ...]:
    fields: Final = as_str_mapping(value)
    keyed: Final = (
        tuple((key, item) for key, item in fields.items() if key in _NESTED_TEXT_KEYS)
        if fields is not None
        else tuple(enumerate(as_object_list(value) or ()))
    )
    return tuple((path, key, item) for key, item in keyed)


def _nested_texts(
    msg_idx: int, path: tuple[str | int, ...], value: object, *, signed: bool = False
) -> Iterator[ReplayedReasoningText]:
    pending: Final = list(reversed(_nested_entries(path, value)))
    for container_path, key, item in _popped(pending):
        if not isinstance(item, str):
            pending.extend(reversed(_nested_entries((*container_path, key), item)))
        elif item:
            yield ReplayedReasoningText(msg_idx, container_path, key, item, signed=signed)


def _field_texts(
    msg_idx: int, path: tuple[str | int, ...], key: str, value: object, *, signed: bool = False
) -> Iterator[ReplayedReasoningText]:
    if isinstance(value, str):
        if value:
            yield ReplayedReasoningText(msg_idx, path, key, value, signed=signed)
        return
    yield from _nested_texts(msg_idx, (*path, key), value, signed=signed)


def _detail_texts(msg_idx: int, detail_idx: int, detail: object) -> Iterator[ReplayedReasoningText]:
    fields: Final = as_str_mapping(detail) or _NO_FIELDS
    signed: Final = _optional_str(fields.get("signature")) is not None
    for key in ("text", "summary"):
        yield from _field_texts(msg_idx, ("reasoning_details", detail_idx), key, fields.get(key), signed=signed)


def _reasoning_detail_texts(msg_idx: int, details: object) -> Iterator[ReplayedReasoningText]:
    for detail_idx, detail in enumerate(as_object_list(details) or ()):
        yield from _detail_texts(msg_idx, detail_idx, detail)


def _joined(texts: Sequence[str]) -> frozenset[str]:
    return frozenset(("".join(texts), "\n".join(texts))) if texts else frozenset()


def _signed_thinking_copies(blocks: Sequence[ReplayedReasoningText]) -> frozenset[str]:
    return (
        _joined([block.text for block in blocks]) if blocks and all(block.signed for block in blocks) else frozenset()
    )


def _chat_message_texts(msg_idx: int, message: Mapping[str, object]) -> Iterator[ReplayedReasoningText]:
    if message.get("role") != "assistant":
        return
    blocks: Final = tuple(thinking_texts(msg_idx, "thinking_blocks", message.get("thinking_blocks")))
    parts: Final = tuple(thinking_texts(msg_idx, "content", message.get("content")))
    signed_copies: Final = _signed_thinking_copies(blocks) | _signed_thinking_copies(parts)
    for field in ("reasoning_content", "reasoning", "thinking"):
        if (top_level := _optional_str(message.get(field))) is not None:
            yield ReplayedReasoningText(
                msg_idx, (), field, top_level, signed=field == "reasoning_content" and top_level in signed_copies
            )
        else:
            yield from _nested_texts(msg_idx, (field,), message.get(field))
    yield from _reasoning_detail_texts(msg_idx, message.get("reasoning_details"))
    yield from _field_texts(
        msg_idx,
        ("provider_specific_fields",),
        "reasoning_content",
        (as_str_mapping(message.get("provider_specific_fields")) or _NO_FIELDS).get("reasoning_content"),
    )
    yield from blocks
    yield from parts
    yield from _think_chunk_texts(msg_idx, message.get("content"))


def _texts_of(
    entries: Sequence[object], texts_of_entry: Callable[[int, Mapping[str, object]], Iterator[ReplayedReasoningText]]
) -> tuple[ReplayedReasoningText, ...]:
    return tuple(
        chain.from_iterable(
            texts_of_entry(index, fields) for index, fields in enumerate(map(as_str_mapping, entries)) if fields
        )
    )


def _child(value: object, head: str | int) -> object:
    items: Final = as_object_list(value)
    if isinstance(head, int) and items is not None and -len(items) <= head < len(items):
        return items[head]
    mapping: Final = as_str_mapping(value)
    if isinstance(head, str) and mapping is not None and head in mapping:
        return mapping[head]
    return _UNREACHED


def _with_child(value: object, head: str | int, child: object) -> object:
    if isinstance(head, int):
        return [child if index == head else entry for index, entry in enumerate(as_object_list(value) or ())]
    return {**(as_str_mapping(value) or _NO_FIELDS), head: child}


def _path_nodes(value: object, path: tuple[str | int, ...]) -> Iterator[object]:
    return (reduce(_child, path[:depth], value) for depth in range(len(path) + 1))


def _replaced(value: object, path: tuple[str | int, ...], field: str | int, text: str) -> object:
    nodes: Final = tuple(takewhile(lambda node: node is not _UNREACHED, _path_nodes(value, path)))
    reached: Final = len(nodes) - 1
    leaf: Final = _with_field(nodes[-1], field, text) if reached == len(path) else nodes[-1]
    return reduce(
        lambda child, level: _with_child(level[0], level[1], child), reversed(tuple(zip(nodes, path[:reached]))), leaf
    )


def _with_field(value: object, field: str | int, text: str) -> object:
    if isinstance(field, int):
        items: Final = as_object_list(value)
        if items is None or field >= len(items):
            return value
        return [text if index == field else entry for index, entry in enumerate(items)]
    fields: Final = as_str_mapping(value)
    return value if fields is None else {**fields, field: text}


def _field_value(container: object, field: str | int) -> object:
    if isinstance(field, int):
        items: Final = as_object_list(container) or ()
        return items[field] if field < len(items) else None
    return (as_str_mapping(container) or _NO_FIELDS).get(field)


def _with_marker(entry: object, item: ReplayedReasoningText, marker: str) -> object:
    match item.path:
        case ("encrypted_content", int(block_idx)):
            fields: Final = as_str_mapping(entry) or _NO_FIELDS
            encrypted: Final = fields.get("encrypted_content")
            return (
                {**fields, "encrypted_content": with_thinking_text(encrypted, block_idx, marker)}
                if isinstance(encrypted, str)
                else entry
            )
        case _:
            return _replaced(entry, item.path, item.field, marker)


def _placeholder_part(part: object) -> object | None:
    fields: Final = as_str_mapping(part) or _NO_FIELDS
    text: Final = fields.get("text")
    match fields.get("type"):
        case "thinking" | "redacted_thinking":
            return part
        case "image_url":
            return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_PLACEHOLDER_IMAGE_DATA}"}}
        case "image":
            return {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": _PLACEHOLDER_IMAGE_DATA},
            }
        case "tool_use":
            return {**fields, "input": {}}
        case "tool_result":
            return {**fields, "content": _PLACEHOLDER_TEXT}
        case _ if isinstance(text, str):
            return {**fields, "text": _PLACEHOLDER_TEXT if text else ""}
        case _:
            return None


def _placeholder_content(content: object) -> object:
    parts: Final = as_object_list(content)
    if parts is not None:
        return [kept for kept in map(_placeholder_part, parts) if kept is not None]
    if isinstance(content, str):
        return _PLACEHOLDER_TEXT if content else ""
    return content


def _placeholder_tool_call(tool_call: object) -> object:
    fields: Final = as_str_mapping(tool_call)
    function: Final = as_str_mapping(fields.get("function")) if fields is not None else None
    if fields is None or function is None:
        return tool_call
    return {**fields, "function": {**function, "arguments": "{}"}}


def _skeleton_entry(entry: Mapping[str, object]) -> Mapping[str, object]:
    tool_calls: Final = as_object_list(entry.get("tool_calls"))
    return {
        **entry,
        **({"content": _placeholder_content(entry["content"])} if "content" in entry else {}),
        **({"tool_calls": list(map(_placeholder_tool_call, tool_calls))} if tool_calls is not None else {}),
        **({"arguments": "{}"} if entry.get("type") == "function_call" else {}),
        **({"output": _PLACEHOLDER_TEXT} if entry.get("type") == "function_call_output" else {}),
    }


def _skeleton_of(entry: object) -> object:
    fields: Final = as_str_mapping(entry)
    return entry if fields is None else _skeleton_entry(fields)


def _marked_entry(entry: object, marks: Sequence[tuple[int, ReplayedReasoningText]]) -> object:
    return reduce(lambda current, mark: _with_marker(current, mark[1], _marker(mark[0])), marks, entry)


def _entry_of_mark(mark: tuple[int, ReplayedReasoningText]) -> int:
    return mark[1].msg_idx


def _skeleton_json(entries: Sequence[object], texts: Sequence[ReplayedReasoningText]) -> str:
    marks: Final = MappingProxyType(
        {index: tuple(group) for index, group in groupby(enumerate(texts), key=_entry_of_mark)}
    )
    return json.dumps(
        tuple(_skeleton_of(_marked_entry(entry, marks.get(index, ()))) for index, entry in enumerate(entries)),
        default=str,
    )


def _detached_params(target: _Target) -> dict[str, object]:  # mutable-ok: transforms take and may edit a dict
    return copy.deepcopy(dict(target.litellm_params))


def _chat_params(config: "BaseConfig", model: str, request: Mapping[str, object]) -> Mapping[str, object]:
    try:
        supported: Final = frozenset(map(str, config.get_supported_openai_params(model)))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the config API returns an untyped list
        picked: Final = copy.deepcopy(
            {key: value for key, value in request.items() if key in supported - _UNPROBED_PARAMS}
        )
        return _JSON_OBJECT.validate_python(config.map_openai_params(picked, {}, model, True))  # pyright: ignore[reportUnknownMemberType]  # the config API takes and returns untyped dicts
    except (litellm.BadRequestError, litellm.UnsupportedParamsError, ValueError, TypeError, KeyError):
        return _NO_FIELDS


def _provider_specific_params(target: _Target) -> Mapping[str, object]:
    passed: Final = filter_out_litellm_params(target.litellm_params, excluding=litellm.OPENAI_CHAT_COMPLETION_PARAMS)
    return copy.deepcopy({key: value for key, value in passed.items() if key not in _ROUTING_KEYS})


def _chat_messages(
    messages: Sequence[Mapping[str, object]],
) -> "list[AllMessageValues]":  # mutable-ok: transforms take a list
    plain: Final = [dict(message) for message in messages]
    return cast("list[AllMessageValues]", plain)  # cast-ok: the skeleton keeps each message's chat shape


def _openai_like_chat_provider(target: _Target) -> str | None:
    from litellm.llms.vertex_ai.common_utils import VertexAIModelRoute, get_vertex_ai_model_route
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import VertexAIPartnerModels

    if target.provider in _OPENAI_LIKE_CHAT_PROVIDERS:
        return target.provider
    if target.provider != LlmProviders.VERTEX_AI.value:
        return None
    route: Final = get_vertex_ai_model_route(target.model, target.litellm_params)
    calls_handler: Final = route == VertexAIModelRoute.MODEL_GARDEN or (
        route == VertexAIModelRoute.PARTNER_MODELS
        and VertexAIPartnerModels.chat_calls_openai_like_handler(target.model)
    )
    return target.provider if calls_handler else None


async def _chat_body(
    target: _Target, messages: Sequence[Mapping[str, object]], request: Mapping[str, object]
) -> object:
    from litellm.llms.openai_like.chat.handler import openai_like_chat_messages

    handled_as: Final = _openai_like_chat_provider(target)
    if handled_as is not None:
        return {
            "model": target.model,
            "messages": openai_like_chat_messages(_chat_messages(messages), target.model, handled_as),
        }
    config: Final = ProviderConfigManager.get_provider_chat_config(
        model=target.model,
        provider=LlmProviders(target.provider),
        base_model=target.base_model,
    )
    if config is None:
        raise LookupError(f"no chat config for {target.provider}")
    return await config.request_body(
        model=target.model,
        messages=_chat_messages(messages),
        optional_params={
            **_chat_params(config, target.model, {**target.litellm_params, **request}),
            **_provider_specific_params(target),
        },
        litellm_params=_detached_params(target),
    )


_Body: TypeAlias = Callable[[_Target, Sequence[Mapping[str, object]], Mapping[str, object]], Awaitable[object]]


def _scannable(target: _Target, texts: Sequence[ReplayedReasoningText], primary_verifies: bool) -> frozenset[int]:
    skips_signed: Final = primary_verifies or target.verifies_signatures
    return frozenset(index for index, item in enumerate(texts) if not (item.signed and skips_signed))


async def _body_or_error(target: _Target, skeleton_json: str, request: Mapping[str, object], body: _Body) -> object:
    try:
        return await body(target, _JSON_OBJECTS.validate_python(json.loads(skeleton_json)), request)
    except Exception as error:  # noqa: BLE001  # a transform that cannot build this shape fails the real call too
        return error


async def _built(
    target: _Target, skeleton_json: str, request: Mapping[str, object], body: _Body, *, fetches: bool = False
) -> object:
    probing: Final = _probing.set(True)
    try:
        if fetches:
            return await _body_or_error(target, skeleton_json, request, body)
        built, refused = await without_network_fetches(lambda: _body_or_error(target, skeleton_json, request, body))
        return NetworkFetchRefused(target.model) if refused else built
    finally:
        _probing.reset(probing)


async def _every_body_fetching(
    target: _Target, skeletons: Sequence[str], request: Mapping[str, object], body: _Body
) -> tuple[object, ...]:
    return tuple([await _built(target, skeleton_json, request, body, fetches=True) for skeleton_json in skeletons])


def _built_off_loop(
    target: _Target, skeletons: Sequence[str], request: Mapping[str, object], body: _Body
) -> tuple[object, ...]:
    return asyncio.run(_every_body_fetching(target, skeletons, request, body))


@dataclass(frozen=True, slots=True)
class _Observation:
    markers: frozenset[int]
    failure: Exception | None = None


class _Observations:
    """What a target's transform sent for one skeleton, set of params and cost map entry, kept for half a minute,
    since identical inputs build the same body: every guardrail on a request and a burst of the same request then
    probe once."""

    def __init__(self, limit: int, seconds: float) -> None:
        self._limit: Final = limit
        self._seconds: Final = seconds
        self._kept: Final[OrderedDict[str, tuple[_Observation, float]]] = OrderedDict()  # mutable-ok: an LRU cache
        self._lock: Final = threading.Lock()

    def get(self, key: str) -> _Observation | None:
        with self._lock:
            kept: Final = self._kept.get(key)
            if kept is None or kept[1] < time.monotonic():
                return None
            self._kept.move_to_end(key)
            return kept[0]

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()

    def put(self, key: str, observation: _Observation) -> None:
        with self._lock:
            self._kept[key] = (observation, time.monotonic() + self._seconds)
            self._kept.move_to_end(key)
            if len(self._kept) > self._limit:
                self._kept.popitem(last=False)


class _SingleFlight:
    """One off-loop fetch per target at a time: a request that finds one running waits for it, then builds its own
    body from what it fetched, instead of starting another fetch on another thread."""

    def __init__(self) -> None:
        self._running: Final[dict[str, concurrent.futures.Future[None]]] = {}  # mutable-ok: fetches in flight
        self._lock: Final = threading.Lock()

    def join(self, key: str) -> tuple["concurrent.futures.Future[None]", bool]:
        with self._lock:
            running: Final = self._running.get(key)
            if running is not None:
                return running, False
            started: Final = concurrent.futures.Future[None]()
            self._running[key] = started
            return started, True

    def finish(self, key: str, started: "concurrent.futures.Future[None]") -> None:
        with self._lock:
            self._running.pop(key, None)
        started.set_result(None)


_OBSERVATIONS: Final = _Observations(limit=512, seconds=30.0)


def forget_probe_observations() -> None:
    _OBSERVATIONS.clear()


_TEMPLATE_FETCHES: Final = _SingleFlight()
_UNKEYED_REQUEST_FIELDS: Final = _UNPROBED_PARAMS | frozenset(
    {"input", "model", "litellm_parent_otel_span", "standard_logging_object", "user_api_key_dict"}
)


def _observation_key(
    target: _Target, skeletons: Sequence[str], request: Mapping[str, object], body: _Body
) -> str | None:
    params: Final = {
        key: value for key, value in filter_out_litellm_params(request).items() if key not in _UNKEYED_REQUEST_FIELDS
    }
    cost_map: Final = _live_cost_map()
    priced: Final = [
        cost_map.get(name) for name in (target.model, f"{target.provider}/{target.model}", target.base_model) if name
    ]
    try:
        keyed: Final = json.dumps(
            [body.__qualname__, target.probe_key, target.model_info, priced, list(skeletons), params],
            sort_keys=True,
            default=str,
        )
    except (TypeError, ValueError):
        return None
    return _digest(keyed)


def _refused(built: Sequence[object]) -> bool:
    return any(isinstance(error, NetworkFetchRefused) for error in built)


async def _built_bodies(
    target: _Target, skeletons: Sequence[str], request: Mapping[str, object], body: _Body
) -> tuple[object, ...]:
    on_loop: Final = tuple([await _built(target, skeleton_json, request, body) for skeleton_json in skeletons])
    if not _refused(on_loop):
        return on_loop
    started, leads = _TEMPLATE_FETCHES.join(target.probe_key)
    if leads:
        try:
            return await asyncio.to_thread(_built_off_loop, target, tuple(skeletons), request, body)
        finally:
            _TEMPLATE_FETCHES.finish(target.probe_key, started)
    await asyncio.wrap_future(started)
    rebuilt: Final = tuple([await _built(target, skeleton_json, request, body) for skeleton_json in skeletons])
    if not _refused(rebuilt):
        return rebuilt
    return await asyncio.to_thread(_built_off_loop, target, tuple(skeletons), request, body)


def _observation(built: Sequence[object]) -> _Observation:
    failed: Final = next((error for error in built if isinstance(error, Exception)), None)
    if failed is not None:
        return _Observation(frozenset(), failed)
    return _Observation(frozenset(map(int, _MARKER_PATTERN.findall(json.dumps(built, default=str)))))


async def _observed(
    target: _Target, skeletons: Sequence[str], request: Mapping[str, object], body: _Body
) -> _Observation:
    key: Final = _observation_key(target, skeletons, request, body)
    kept: Final = None if key is None else _OBSERVATIONS.get(key)
    if kept is not None:
        return kept
    observation: Final = _observation(await _built_bodies(target, skeletons, request, body))
    if key is not None:
        _OBSERVATIONS.put(key, observation)
    return observation


async def _probe(
    target: _Target, scannable: frozenset[int], skeletons: Sequence[str], request: Mapping[str, object], body: _Body
) -> frozenset[int]:
    if not target.resolved:
        return scannable
    observation: Final = await _observed(target, skeletons, request, body)
    if observation.failure is not None:
        verbose_logger.warning(
            "Scanned all replayed reasoning for %s on %s because its request body could not be built: %r",
            target.model,
            target.provider,
            observation.failure,
        )
        return scannable
    return scannable & observation.markers


_Probed: TypeAlias = tuple[tuple[_Target, frozenset[int], tuple[str, ...]], ...]


async def _probed(probed: _Probed, request: Mapping[str, object], body: _Body) -> tuple[frozenset[int], ...]:
    return tuple([await _probe(target, scannable, skeletons, request, body) for target, scannable, skeletons in probed])


def _probed_in_thread(probed: _Probed, request: Mapping[str, object], body: _Body) -> tuple[frozenset[int], ...]:
    return asyncio.run(_probed(probed, request, body))


def _without_markers(texts: Sequence[ReplayedReasoningText], indices: frozenset[int]) -> Callable[[str], str]:
    if not indices:
        return _unchanged
    skipped: Final = _skipped(
        frozenset(
            _fingerprint(ReplayedReasoningText(item.msg_idx, item.path, item.field, _marker(index)))
            for index, item in enumerate(texts)
            if index in indices
        )
    )

    def without(skeleton_json: str) -> str:
        entries: Final = _JSON_LIST.validate_json(skeleton_json)
        kept: Final = (_entry_without_skipped(entry, skipped) for entry in entries)
        return json.dumps(tuple(entry for entry in kept if entry is not None), default=str)

    return without


def _unchanged(skeleton_json: str) -> str:
    return skeleton_json


def _stripped_skeleton(skeleton_json: str) -> str | None:
    entries: Final = _JSON_LIST.validate_json(skeleton_json)
    ResponsesAPIRequestUtils.strip_encrypted_reasoning_from_input(entries)
    strip_encrypted_reasoning_from_messages(entries)
    stripped: Final = json.dumps(entries, default=str)
    return None if stripped == skeleton_json else stripped


_StripsOnRejection: TypeAlias = Callable[[_Target], bool]


def _distinct(targets: Sequence[_Target]) -> tuple[_Target, ...]:
    return tuple({target.probe_key: target for target in reversed(targets)}.values())


@dataclass(frozen=True, slots=True)
class _Probing:
    target: _Target
    scannable: frozenset[int]
    strips: frozenset[int]


_ProbeRound: TypeAlias = Sequence[tuple[_Target, frozenset[int], frozenset[int]]]
_Probe: TypeAlias = Callable[[_ProbeRound], Awaitable[tuple[frozenset[int], ...]]]


async def _without_reveals(
    stripping: Sequence[_Probing],
    unstripped: Sequence[frozenset[int]],
    revealed: tuple[frozenset[int], ...],
    probe: _Probe,
) -> tuple[tuple[frozenset[int], frozenset[int]], ...]:
    sent: Final = await probe(
        tuple(
            (item.target, item.scannable, item.strips | shown) for item, shown in zip(stripping, revealed, strict=True)
        )
    )
    grown: Final = tuple(shown | (now - before) for shown, now, before in zip(revealed, sent, unstripped, strict=True))
    if grown == revealed:
        return tuple(zip(sent, grown, strict=True))
    return await _without_reveals(stripping, unstripped, grown, probe)


async def _settled_fallback_only(
    fallbacks: Sequence[tuple[_Target, frozenset[int], frozenset[int]]],
    sent_by_fallbacks: Sequence[frozenset[int]],
    by_requested_group: frozenset[int],
    recorded: frozenset[int],
    probe: _Probe,
) -> frozenset[int]:
    grown: Final = frozenset[int]().union(*sent_by_fallbacks) - by_requested_group - recorded
    if not grown:
        return recorded
    widened: Final = recorded | grown
    sent: Final = await probe(tuple((target, scannable, removed | widened) for target, scannable, removed in fallbacks))
    return await _settled_fallback_only(fallbacks, sent, by_requested_group, widened, probe)


def _deployment_id(target: _Target) -> str | None:
    return _optional_str(target.model_info.get("id"))


def _deployment_rows(
    target: _Target, indices: frozenset[int], texts: Sequence[ReplayedReasoningText]
) -> tuple[tuple[str, ReplayedReasoningText], ...]:
    deployment_id: Final = _deployment_id(target)
    if deployment_id is None:
        return ()
    return tuple((deployment_id, texts[index]) for index in sorted(indices))


def _by_deployment(
    targets: Sequence[_Target], indices_by_key: Mapping[str, frozenset[int]], texts: Sequence[ReplayedReasoningText]
) -> tuple[tuple[str, ReplayedReasoningText], ...]:
    return tuple(
        chain.from_iterable(
            _deployment_rows(target, indices_by_key.get(target.probe_key, frozenset()), texts) for target in targets
        )
    )


async def _sent_texts(
    entries: Sequence[object],
    texts: tuple[ReplayedReasoningText, ...],
    request: Mapping[str, object],
    lookups: ReasoningLookups,
    body: _Body,
    strips_on_rejection: _StripsOnRejection | None = None,
    *,
    only_unscanned: bool = False,
) -> "ProbedReasoning":
    if not texts:
        return ProbedReasoning()
    request_targets: Final = _request_targets(request, lookups)
    targets: Final = request_targets.targets
    primary_verifies: Final = any(target.verifies_signatures for target in targets if target.requested)
    skipped_as_signed: Final = tuple(item for item in texts if item.signed) if primary_verifies else ()
    signed_texts: Final = frozenset(skipped_as_signed)
    signed_indices: Final = frozenset(index for index, item in enumerate(texts) if item in signed_texts)
    probing: Final = tuple(
        _Probing(target, scannable, frozenset[int]() if target.verifies_signatures else signed_indices)
        for target in _distinct(targets)
        if (scannable := _scannable(target, texts, primary_verifies))
    )
    stripping: Final = tuple(item for item in probing if item.strips)
    nothing_to_record: Final = only_unscanned and not stripping and all(item.target.primary for item in probing)
    if not probing or nothing_to_record:
        return ProbedReasoning(skipped_as_signed=skipped_as_signed, serving_order=request_targets.serving_order)
    skeleton_json: Final = _skeleton_json(entries, texts)
    stripped_json: Final = _stripped_skeleton(skeleton_json)
    pinned_to_origin: Final = encrypted_reasoning_origin(entries, entries) is not None

    def strips_encrypted_reasoning(target: _Target) -> bool:
        return (
            target.fallback_hop or pinned_to_origin or (strips_on_rejection is not None and strips_on_rejection(target))
        )

    def variants(target: _Target) -> tuple[str, ...]:
        if stripped_json is not None and strips_encrypted_reasoning(target):
            return (skeleton_json, stripped_json)
        return (skeleton_json,)

    off_loop: Final = len(entries) > _OFF_LOOP_ENTRIES

    async def probe(subset: _ProbeRound) -> tuple[frozenset[int], ...]:
        with_skeletons: Final = tuple(
            (target, scannable, tuple(map(_without_markers(texts, removed), variants(target))))
            for target, scannable, removed in subset
        )
        if off_loop:
            return await asyncio.to_thread(_probed_in_thread, with_skeletons, request, body)
        return await _probed(with_skeletons, request, body)

    first: Final = await probe(tuple((item.target, item.scannable, item.strips) for item in probing))
    unstripped: Final = (
        await probe(tuple((item.target, item.scannable, frozenset[int]()) for item in stripping)) if stripping else ()
    )
    first_by_key: Final = MappingProxyType(
        {item.target.probe_key: sent for item, sent in zip(probing, first, strict=True)}
    )
    revealed_first: Final = tuple(
        first_by_key[item.target.probe_key] - before for item, before in zip(stripping, unstripped, strict=True)
    )
    settled: Final = (
        await _without_reveals(stripping, unstripped, revealed_first, probe)
        if any(revealed_first)
        else tuple((first_by_key[item.target.probe_key], frozenset[int]()) for item in stripping)
    )
    revealed_by_key: Final = MappingProxyType(
        {item.target.probe_key: shown for item, (_, shown) in zip(stripping, settled, strict=True) if shown}
    )
    sent_by_key: Final = MappingProxyType(
        {**first_by_key, **{item.target.probe_key: sent for item, (sent, _) in zip(stripping, settled, strict=True)}}
    )
    by_requested_group: Final = frozenset[int]().union(
        *(sent_by_key[item.target.probe_key] for item in probing if item.target.primary)
    )
    fallbacks: Final = tuple(
        (item.target, item.scannable, item.strips | revealed_by_key.get(item.target.probe_key, frozenset()))
        for item in probing
        if not item.target.primary
    )
    sent_by_fallbacks: Final = tuple(sent_by_key[target.probe_key] for target, _, _ in fallbacks)
    fallback_only: Final = (
        await _settled_fallback_only(fallbacks, sent_by_fallbacks, by_requested_group, frozenset(), probe)
        if only_unscanned
        else frozenset[int]().union(*sent_by_fallbacks) - by_requested_group
    )
    fallback_sent: Final = MappingProxyType(
        {target.probe_key: sent_by_key[target.probe_key] & fallback_only for target, _, _ in fallbacks}
    )
    return ProbedReasoning(
        tuple(item for index, item in enumerate(texts) if index in by_requested_group),
        skipped_as_signed,
        tuple(item for index, item in enumerate(texts) if index in fallback_only),
        request_targets.serving_order,
        _by_deployment(targets, revealed_by_key, texts),
        _by_deployment(tuple(target for target in targets if not target.primary), fallback_sent, texts),
    )


async def sent_chat_reasoning(
    request: Mapping[str, object], messages: Sequence[object], lookups: ReasoningLookups
) -> "ProbedReasoning":
    return await _sent_texts(messages, _texts_of(messages, _chat_message_texts), request, lookups, _chat_body)


def _assistant_thinking_texts(msg_idx: int, message: Mapping[str, object]) -> Iterator[ReplayedReasoningText]:
    if message.get("role") == "assistant":
        yield from thinking_texts(msg_idx, "content", message.get("content"))


async def _messages_body(
    target: _Target, skeleton: Sequence[Mapping[str, object]], request: Mapping[str, object]
) -> object:
    from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
    from litellm.llms.anthropic.messages.native.handler import native_messages_config

    max_tokens: Final = request.get("max_tokens")
    params: Final = {
        "max_tokens": max_tokens if isinstance(max_tokens, int) else 1024,
        **(
            {"thinking": copy.deepcopy(thinking)}
            if (thinking := request.get("thinking", target.litellm_params.get("thinking")))
            else {}
        ),
    }
    native: Final = native_messages_config(target.model, target.provider, target.model_info, target.api_base)
    if native is not None:
        return native.transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # the config API takes an untyped headers dict
            model=target.model,
            messages=[dict(message) for message in skeleton],
            anthropic_messages_optional_request_params=dict(params),
            litellm_params=GenericLiteLLMParams.model_validate(_detached_params(target)),
            headers={},
        )
    anthropic_request: Final = cast(  # cast-ok: the skeleton keeps each message's Anthropic shape
        "AnthropicMessagesRequest", {"model": target.model, "messages": [dict(m) for m in skeleton], **params}
    )
    chat_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_request,
        custom_llm_provider=target.provider,
        api_base=target.api_base,
        deployment_model_info=target.model_info,
    )
    chat_fields: Final = _JSON_OBJECT.validate_python(json.loads(json.dumps(chat_request, default=str)))
    chat_messages: Final = _JSON_OBJECTS.validate_python(chat_fields.get("messages") or ())
    return await _chat_body(target, chat_messages, {**chat_fields, "messages": None})


async def sent_messages_thinking(
    request: Mapping[str, object], messages: Sequence[object], lookups: ReasoningLookups
) -> "ProbedReasoning":
    return await _sent_texts(messages, _texts_of(messages, _assistant_thinking_texts), request, lookups, _messages_body)


def _reasoning_item_texts(item_idx: int, item: Mapping[str, object]) -> Iterator[ReplayedReasoningText]:
    if item.get("type") != "reasoning":
        return
    minted: Final = thinking_block_texts(item.get("encrypted_content"))
    summary: Final = tuple(
        (part_idx, text)
        for part_idx, part in enumerate(as_object_list(item.get("summary")) or ())
        if (text := _optional_str((as_str_mapping(part) or _NO_FIELDS).get("text"))) is not None
    )
    copies_minted_thinking: Final = bool(_joined([text for _, text in summary]) & _joined(tuple(minted.values())))
    for part_idx, text in summary:
        yield ReplayedReasoningText(item_idx, ("summary", part_idx), "text", text, signed=copies_minted_thinking)
    for block_idx, text in minted.items():
        yield ReplayedReasoningText(item_idx, ("encrypted_content", block_idx), "thinking", text, signed=True)


def _bridges_responses_to_chat(target: _Target) -> bool:
    from litellm.responses.main import will_bridge_to_chat_completions

    return will_bridge_to_chat_completions(
        target.model,
        target.provider,
        target.litellm_params.get("use_chat_completions_api") is True,
        target.model_info,
        target.api_base,
    )


def _resends_responses_without_encrypted_reasoning(target: _Target) -> bool:
    return not _bridges_responses_to_chat(target)


async def _responses_body(
    target: _Target, skeleton: Sequence[Mapping[str, object]], request: Mapping[str, object]
) -> object:
    from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig

    plain_items: Final = [dict(item) for item in skeleton]
    items: Final = cast("ResponseInputParam", plain_items)  # cast-ok: the skeleton keeps each item's Responses shape
    native: Final = (
        None
        if _bridges_responses_to_chat(target)
        else ProviderConfigManager.get_provider_responses_api_config(
            provider=target.provider, model=target.model, api_base=target.api_base
        )
    )
    if native is not None:
        return native.transform_responses_api_request(  # pyright: ignore[reportUnknownMemberType]  # the config API takes an untyped headers dict
            model=target.model,
            input=items,
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams.model_validate(_detached_params(target)),
            headers={},
        )
    reasoning: Final = copy.deepcopy(request.get("reasoning", target.litellm_params.get("reasoning")))
    responses_request: Final = cast(  # cast-ok: only the reasoning setting changes how replayed reasoning bridges
        "ResponsesAPIOptionalRequestParams", {"reasoning": reasoning} if reasoning is not None else {}
    )
    bridge: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the bridge returns an untyped dict
    chat_request: Final[object] = bridge(  # pyright: ignore[reportUnknownVariableType]  # the bridge returns an untyped dict
        model=target.model, input=items, responses_api_request=responses_request, custom_llm_provider=target.provider
    )
    chat_fields: Final = _JSON_OBJECT.validate_python(json.loads(json.dumps(chat_request, default=str)))
    chat_messages: Final = _JSON_OBJECTS.validate_python(chat_fields.get("messages") or ())
    return await _chat_body(target, chat_messages, {**chat_fields, "messages": None})


async def sent_responses_reasoning(
    request: Mapping[str, object], input_items: Sequence[object], lookups: ReasoningLookups
) -> "ProbedReasoning":
    return await _sent_texts(
        input_items,
        _texts_of(input_items, _reasoning_item_texts),
        request,
        lookups,
        _responses_body,
        _resends_responses_without_encrypted_reasoning,
    )


@runtime_checkable
class _ItemAssignable(Protocol):
    def __setitem__(self, key: str, value: object, /) -> None: ...


def _children_at(value: object, head: str | int) -> tuple[object, ...]:
    if isinstance(head, int):
        return tuple(as_object_list(value) or ())
    fields: Final = as_str_mapping(value)
    return (fields[head],) if fields is not None and head in fields else ()


def _next_containers(containers: tuple[object, ...], head: str | int) -> tuple[object, ...]:
    return tuple(chain.from_iterable(_children_at(container, head) for container in containers))


def _containers(value: object, path: tuple[str | int, ...]) -> Iterator[object]:
    return iter(reduce(_next_containers, path, (value,)))


def _holds(container: object, item: ReplayedReasoningText) -> bool:
    fields: Final = as_str_mapping(container) or _NO_FIELDS
    match item.path:
        case ("encrypted_content", int(block_idx)):
            return thinking_block_texts(fields.get("encrypted_content")).get(block_idx) == item.text
        case _:
            return _field_value(container, item.field) == item.text


def _located(messages: Sequence[object], item: ReplayedReasoningText) -> object | None:
    path: Final = () if item.path[:1] == ("encrypted_content",) else item.path
    own: Final = (messages[item.msg_idx],) if item.msg_idx < len(messages) else ()
    candidates: Final = chain(
        chain.from_iterable(_containers(message, path) for message in own),
        chain.from_iterable(_containers(message, path) for message in messages),
    )
    return next((container for container in candidates if _holds(container, item)), None)


def _write_text(container: object, item: ReplayedReasoningText, text: str) -> bool:
    if isinstance(item.field, int):
        if not isinstance(container, list):
            return False
        container[item.field] = text  # rebind-ok: the provider is sent this request
        return True
    fields: Final = as_str_mapping(container)
    if fields is None or not isinstance(container, _ItemAssignable):
        return False
    match item.path:
        case ("encrypted_content", int(block_idx)):
            encrypted: Final = with_thinking_text(str(fields.get("encrypted_content")), block_idx, text)
            container["encrypted_content"] = encrypted  # rebind-ok: the provider is sent this request
        case _:
            container[item.field] = text  # rebind-ok: the provider is sent this request
    return True


def _write_back(
    messages: Sequence[object],
    scanned: Sequence[ReplayedReasoningText],
    responses: Sequence[str],
    guardrail: "CustomGuardrail",
) -> None:
    for item, response in zip(scanned, responses, strict=True):
        if response == item.text:
            continue
        if (container := _located(messages, item)) is not None and not _write_text(container, item, response):
            raise unappliable_request_rewrite(guardrail.guardrail_name)


def _row_text(row: object) -> str:
    return "".join(message_slot_texts(as_str_mapping(row) or _NO_FIELDS))


def _block_rewrites(opcode: tuple[str, int, int, int, int], row_texts: Sequence[str]) -> tuple[str | None, ...]:
    tag, start, end, row_start, row_end = opcode
    if tag == "equal":
        return (None,) * (end - start)
    if tag == "replace" and end - start == row_end - row_start:
        return tuple(row_texts[row_start:row_end])
    return ("",) * (end - start)


def _row_rewrites(originals: tuple[str, ...], rows: Sequence[object]) -> tuple[str, ...]:
    row_texts: Final = tuple(map(_row_text, rows))
    opcodes: Final = SequenceMatcher(a=originals, b=row_texts, autojunk=False).get_opcodes()
    rewrites: Final = tuple(chain.from_iterable(_block_rewrites(opcode, row_texts) for opcode in opcodes))
    return tuple(
        original if rewrite is None else rewrite for original, rewrite in zip(originals, rewrites, strict=True)
    )


def _reasoning_request(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    rows: "Sequence[AllMessageValues]",
) -> dict[str, object]:  # mutable-ok: guardrails take the request as a dict
    get_or_create_metadata_bucket(request_data)
    return {**request_data, **{key: list(rows) for key in _REASONING_ROW_KEYS if key in request_data}}


@dataclass(frozen=True, slots=True)
class _Answer:
    rewrites: tuple[str, ...]
    token_maps: tuple[StagedTokenMap, ...] = ()


async def _guardrailed(
    guardrail: "CustomGuardrail",
    texts: Sequence[ReplayedReasoningText],
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    logging_obj: "LiteLLMLoggingObj | None",
    model: object,
) -> _Answer:
    guardrail_scope.set(REPLAYED_REASONING_SCOPE)
    assistant_turns: Final[list[AllMessageValues]] = [  # mutable-ok: guardrail inputs take a list
        ChatCompletionAssistantMessage(role="assistant", content=item.text) for item in texts
    ]
    inputs: Final = GenericGuardrailAPIInputs(texts=[item.text for item in texts], structured_messages=assistant_turns)
    reasoning_request: Final = _reasoning_request(request_data, assistant_turns)
    handed_over: Final = MappingProxyType(dict(reasoning_request))
    guardrailed, token_maps = await with_token_maps_held_aside(
        guardrail.apply_guardrail(
            inputs={**inputs, "model": model} if isinstance(model, str) and model else inputs,
            request_data=reasoning_request,
            input_type="request",
            logging_obj=logging_obj,
        )
    )
    for key, value in reasoning_request.items():
        if key not in _REASONING_ROW_KEYS and value is not handed_over.get(key, _REMOVED):
            _keep_field(request_data, key, value)
    return _Answer(_rewrites(tuple(item.text for item in texts), guardrailed, assistant_turns), token_maps)


_KeptField: TypeAlias = tuple[dict[str, object], str, object]


def _nested_fields(kept: dict[str, object], value: Mapping[str, object]) -> list[_KeptField]:  # mutable-ok: pushed
    return [(kept, nested_key, nested_value) for nested_key, nested_value in reversed(tuple(value.items()))]


def _keep_field(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    key: str,
    value: object,
) -> None:
    pending: Final[list[_KeptField]] = [(request_data, key, value)]  # mutable-ok: the fields still to keep
    for target, name, item in _popped(pending):
        if name not in target:
            target[name] = item
        elif isinstance(kept := target[name], dict) and kept is not item and isinstance(item, Mapping):
            pending.extend(
                _nested_fields(
                    cast("dict[str, object]", kept),  # cast-ok: JSON object fields
                    cast("Mapping[str, object]", item),  # cast-ok: JSON object fields
                )
            )


def _rewrites(
    originals: tuple[str, ...], guardrailed: GenericGuardrailAPIInputs, sent_rows: Sequence[object]
) -> tuple[str, ...]:
    returned_texts: Final = tuple(guardrailed.get("texts") or originals)
    returned_rows: Final = guardrailed.get("structured_messages")
    by_rows: Final = (
        None if returned_rows is None or returned_rows is sent_rows else _row_rewrites(originals, returned_rows)
    )
    if len(returned_texts) != len(originals):
        return ("",) * len(originals) if by_rows is None else by_rows
    return tuple(
        text if text != original else row_text
        for text, row_text, original in zip(returned_texts, by_rows or originals, originals, strict=True)
    )


@dataclass(frozen=True, slots=True)
class _HeldTokenMaps:
    """The token_map answers of one reasoning call, held aside until the main call's are kept, and the rewrites, by
    position, that call wrote their placeholders into."""

    positions: range
    token_maps: tuple[StagedTokenMap, ...]


@dataclass(frozen=True, slots=True)
class _ScanOutcome:
    rewrites: tuple[str, ...]
    blocked: tuple[ReplayedReasoningText, ...] = ()
    block_error: Exception | None = None
    unapplied: frozenset[int] = frozenset()
    token_maps: tuple[_HeldTokenMaps, ...] = ()


def _held_token_maps(answer: _Answer, start: int) -> tuple[_HeldTokenMaps, ...]:
    if not answer.token_maps:
        return ()
    return (_HeldTokenMaps(range(start, start + len(answer.rewrites)), answer.token_maps),)


def _with_renames(
    rewrites: tuple[str, ...], held: _HeldTokenMaps, renames: Mapping[str, str], placeholders: Iterable[str]
) -> tuple[str, ...]:
    return tuple(
        with_placeholders_renamed(rewrite, placeholders, renames) if index in held.positions else rewrite
        for index, rewrite in enumerate(rewrites)
    )


def _adopted(rewrites: tuple[str, ...], held: _HeldTokenMaps, token_maps: GuardrailTokenMaps) -> tuple[str, ...]:
    def adopt(so_far: tuple[str, ...], answer: StagedTokenMap) -> tuple[str, ...]:
        guardrail_name, values = answer
        renames: Final = token_maps.adopt(guardrail_name, values)
        if isinstance(renames, str):
            raise RefusedTokenMap(guardrail_name=guardrail_name, message=renames)
        return _with_renames(so_far, held, renames, values)

    return reduce(adopt, held.token_maps, rewrites)


def _rewrites_adopting_token_maps(outcome: _ScanOutcome, logging_obj: object) -> tuple[str, ...]:
    if not outcome.token_maps:
        return outcome.rewrites
    token_maps: Final = token_maps_of(logging_obj)
    return reduce(lambda rewrites, held: _adopted(rewrites, held, token_maps), outcome.token_maps, outcome.rewrites)


async def _scanned_alone(
    guardrail: "CustomGuardrail",
    item: ReplayedReasoningText,
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    logging_obj: "LiteLLMLoggingObj | None",
    model: object,
) -> _Answer | Exception:
    try:
        return await _guardrailed(guardrail, (item,), request_data, logging_obj, model)
    except Exception as error:  # noqa: BLE001  # reasoning only a fallback reads fails only the attempts that send it
        return error


def _reasoning_entries_since(
    request_data: Mapping[str, object],
    logged_before: Sequence[StandardLoggingGuardrailInformation],
    guardrail: "CustomGuardrail",
) -> frozenset[int]:
    return frozenset(
        id(entry)
        for entry in guardrail_log_entries_since(request_data, logged_before, guardrail.guardrail_name)
        if guardrail_entry_scope(entry) == REPLAYED_REASONING_SCOPE
    )


async def _scanned(
    guardrail: "CustomGuardrail",
    reasoning: ProbedReasoning,
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    logging_obj: "LiteLLMLoggingObj | None",
    model: object,
) -> _ScanOutcome:
    logged_before: Final = guardrail_log_entries(request_data)
    try:
        whole: Final = await _guardrailed(
            guardrail, (*reasoning.sent, *reasoning.fallback_only), request_data, logging_obj, model
        )
        return _ScanOutcome(whole.rewrites, token_maps=_held_token_maps(whole, 0))
    except Exception:
        if not reasoning.fallback_only:
            raise
    before_sent: Final = guardrail_log_entries(request_data)
    sent: Final = (
        await _guardrailed(guardrail, reasoning.sent, request_data, logging_obj, model)
        if reasoning.sent
        else _Answer(())
    )
    applied: Final = _reasoning_entries_since(request_data, before_sent, guardrail)
    alone: Final = await _all_of(
        tuple(_scanned_alone(guardrail, item, request_data, logging_obj, model) for item in reasoning.fallback_only)
    )
    first_alone: Final = len(sent.rewrites)
    return _ScanOutcome(
        (
            *sent.rewrites,
            *(
                answer.rewrites[0] if isinstance(answer, _Answer) else item.text
                for item, answer in zip(reasoning.fallback_only, alone, strict=True)
            ),
        ),
        tuple(
            item for item, answer in zip(reasoning.fallback_only, alone, strict=True) if isinstance(answer, Exception)
        ),
        next((answer for answer in alone if isinstance(answer, Exception)), None),
        _reasoning_entries_since(request_data, logged_before, guardrail) - applied,
        (
            *_held_token_maps(sent, 0),
            *chain.from_iterable(
                _held_token_maps(answer, first_alone + index)
                for index, answer in enumerate(alone)
                if isinstance(answer, _Answer)
            ),
        ),
    )


def _started_alongside(run: Coroutine[object, object, _Ran]) -> "asyncio.Task[_Ran]":
    collector: Final = during_records.get()
    return asyncio.ensure_future(run) if collector is None else collector.start_alongside(run)


async def _all_of(runs: Sequence[Coroutine[object, object, _Ran]]) -> tuple[_Ran, ...]:
    tasks: Final = tuple(map(_started_alongside, runs))
    try:
        return tuple([await task for task in tasks])
    except BaseException:
        for task in tasks:
            _ = task.cancel()
        raise


def _retrieve_exception(task: "asyncio.Task[_ScanOutcome]") -> None:
    if not task.cancelled():
        task.exception()


@dataclass(frozen=True, slots=True)
class ReasoningScan:
    texts: tuple[ReplayedReasoningText, ...]
    task: "asyncio.Task[_ScanOutcome] | None"
    request_data: dict[str, object]  # mutable-ok: the scan records what it keeps off fallbacks on the request
    logged_before: tuple[StandardLoggingGuardrailInformation, ...] = ()
    guardrail_name: str | None = None
    reasoning: ProbedReasoning = ProbedReasoning()
    shared_metadata: dict[str, object] | None = None  # mutable-ok: both runs of the guardrail write their state here
    logging_obj: object = None

    async def alongside(self, main_call: Awaitable[_MainResult]) -> _MainResult:
        try:
            return await main_call
        except BaseException:
            if self.task is not None and not self.task.done():
                self.task.cancel()
            elif self.task is not None:
                fold_replayed_reasoning_scans(self.request_data, self.logged_before, self.guardrail_name)
            self._drop_unused_metadata()
            raise

    async def write_back(self, messages: Sequence[object], guardrail: "CustomGuardrail") -> None:
        if self.task is None:
            return
        try:
            outcome: Final = await self.task
        except BaseException:
            fold_replayed_reasoning_scans(self.request_data, self.logged_before, self.guardrail_name)
            raise
        finally:
            self._drop_unused_metadata()
        fold_replayed_reasoning_scans(self.request_data, self.logged_before, self.guardrail_name, outcome.unapplied)
        _write_back(messages, self.texts, _rewrites_adopting_token_maps(outcome, self.logging_obj), guardrail)
        if outcome.block_error is None:
            return
        blocked: Final = frozenset(outcome.blocked)
        _record_unscanned(
            self.request_data,
            ProbedReasoning(serving_order=self.reasoning.serving_order),
            _Refusal(
                frozenset(deployment for deployment, item in self.reasoning.fallback_senders if item in blocked),
                frozenset(map(_fingerprint, blocked)),
                outcome.block_error,
                self.guardrail_name,
            ),
        )

    def _drop_unused_metadata(self) -> None:
        unused: Final = self.shared_metadata is not None and not self.shared_metadata
        if unused and self.request_data.get("metadata") is self.shared_metadata:
            del self.request_data["metadata"]


@dataclass(frozen=True, slots=True)
class _Fingerprint:
    container: str
    field: str
    sha256: str


@dataclass(frozen=True, slots=True, eq=False)
class _Refusal:
    deployments: frozenset[str]
    blocked: frozenset[_Fingerprint]
    error: Exception
    guardrail_name: str | None


@dataclass(frozen=True, slots=True)
class UnscannedReasoning:
    signed: frozenset[_Fingerprint] = frozenset()
    fallback_only: frozenset[_Fingerprint] = frozenset()
    serving_orders: frozenset[int] = frozenset()
    revealed: frozenset[tuple[str, _Fingerprint]] = frozenset()
    refusals: tuple[_Refusal, ...] = ()

    def merged(self, other: "UnscannedReasoning") -> "UnscannedReasoning":
        return UnscannedReasoning(
            self.signed | other.signed,
            self.fallback_only | other.fallback_only,
            self.serving_orders | other.serving_orders,
            self.revealed | other.revealed,
            (*self.refusals, *other.refusals),
        )

    def revealed_on(self, deployment: Mapping[str, object]) -> frozenset[_Fingerprint]:
        deployment_id: Final = (as_str_mapping(deployment.get("model_info")) or _NO_FIELDS).get("id")
        return frozenset(print_ for revealed_on, print_ in self.revealed if revealed_on == deployment_id)

    def stripped_on(self, deployment: Mapping[str, object], *, to_fallback: bool) -> frozenset[_Fingerprint]:
        return (
            (self.fallback_only if to_fallback or self.serves_on_failure(deployment) else frozenset[_Fingerprint]())
            | (self.signed if self.signed and not verifies_claude_signatures(deployment) else frozenset[_Fingerprint]())
            | self.revealed_on(deployment)
        )

    def refusal_for(self, deployment: Mapping[str, object], *, to_fallback: bool) -> "_Refusal | None":
        deployment_id: Final = (as_str_mapping(deployment.get("model_info")) or _NO_FIELDS).get("id")
        stripped: Final = self.stripped_on(deployment, to_fallback=to_fallback)
        return next(
            (
                refusal
                for refusal in self.refusals
                if deployment_id in refusal.deployments and not refusal.blocked <= stripped
            ),
            None,
        )

    def serves_on_failure(self, deployment: Mapping[str, object]) -> bool:
        return bool(self.serving_orders) and get_deployment_order(deployment) not in self.serving_orders


_REMOVED: Final = object()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _fingerprint(item: ReplayedReasoningText) -> _Fingerprint:
    return _Fingerprint(
        container=str(item.path[0]) if item.path else "",
        field=item.field if isinstance(item.field, str) else "",
        sha256=_digest(item.text),
    )


def _record_unscanned(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    reasoning: ProbedReasoning,
    refusal: _Refusal | None = None,
) -> None:
    if not (reasoning.skipped_as_signed or reasoning.fallback_only or reasoning.revealed or refusal):
        return
    added: Final = UnscannedReasoning(
        frozenset(map(_fingerprint, reasoning.skipped_as_signed)),
        frozenset(map(_fingerprint, reasoning.fallback_only)),
        frozenset(() if reasoning.serving_order is None else (reasoning.serving_order,)),
        frozenset((deployment, _fingerprint(item)) for deployment, item in reasoning.revealed),
        () if refusal is None or not refusal.deployments else (refusal,),
    )
    recorded: Final = request_data.get(UNSCANNED_REASONING_KWARG)
    request_data[UNSCANNED_REASONING_KWARG] = (  # rebind-ok: the router reads what the guardrail left unscanned
        recorded.merged(added) if isinstance(recorded, UnscannedReasoning) else added
    )


@dataclass(frozen=True, slots=True)
class _Skipped:
    texts: frozenset[_Fingerprint]
    kinds: frozenset[tuple[str, str]]

    def has(self, container: str, field: str, text: object) -> bool:
        return (
            (container, field) in self.kinds
            and isinstance(text, str)
            and _Fingerprint(container=container, field=field, sha256=_digest(text)) in self.texts
        )


def _skipped(fingerprints: frozenset[_Fingerprint]) -> _Skipped:
    return _Skipped(fingerprints, frozenset((print_.container, print_.field) for print_ in fingerprints))


def _keyed_values(value: object) -> tuple[tuple[str, object], ...]:
    fields: Final = as_str_mapping(value)
    return tuple(fields.items()) if fields is not None else tuple(("", item) for item in as_object_list(value) or ())


def _holds_skipped(container: str, value: object, skipped: _Skipped) -> bool:
    pending: Final[list[object]] = [value]  # mutable-ok: the values still to look through
    for keyed in map(_keyed_values, _popped(pending)):
        if any(skipped.has(container, key, item) for key, item in keyed):
            return True
        pending.extend(item for _, item in keyed)
    return False


def _kept_fields(container: str, fields: Mapping[str, object], skipped: _Skipped) -> object:
    pruned: Final = {
        key: _REMOVED if skipped.has(container, key, item) else _without_skipped_items(container, item, skipped)
        for key, item in fields.items()
    }
    if all(pruned[key] is item for key, item in fields.items()):
        return fields
    kept: Final = {key: item for key, item in pruned.items() if item is not _REMOVED}
    return kept or _REMOVED


def _without_skipped_items(container: str, value: object, skipped: _Skipped) -> object:
    if not any(kind == container for kind, _ in skipped.kinds):
        return value
    fields: Final = as_str_mapping(value)
    if fields is not None:
        return _kept_fields(container, fields, skipped)
    items: Final = as_object_list(value)
    if items is None:
        return value
    kept: Final = [
        item for item in items if not (skipped.has(container, "", item) or _holds_skipped(container, item, skipped))
    ]
    return kept if len(kept) != len(items) else value


def _without_skipped_value(key: str, value: object, skipped: _Skipped) -> object:
    if skipped.has("", key, value):
        return _REMOVED
    if key == "encrypted_content" and any(
        skipped.has("encrypted_content", "thinking", text) for text in thinking_block_texts(value).values()
    ):
        return _REMOVED
    return _without_skipped_items(key, value, skipped)


def _has_content(content: object) -> bool:
    if isinstance(content, str):
        return bool(content)
    parts: Final = as_object_list(content)
    return parts is not None and any(
        (as_str_mapping(part) or _NO_FIELDS).get("type") != "text" or (as_str_mapping(part) or _NO_FIELDS).get("text")
        for part in parts
    )


def _sendable(entry: Mapping[str, object]) -> Mapping[str, object] | None:
    if entry.get("type") == "reasoning" and not entry.get("encrypted_content"):
        return entry if ResponsesAPIRequestUtils.readable_reasoning(entry) is not None else None
    if entry.get("role") != "assistant" or _has_content(entry.get("content")):
        return entry
    if entry.get("tool_calls") or entry.get("function_call"):
        return {**entry, "content": None}
    return None


def _entry_without_skipped(entry: object, skipped: _Skipped) -> object | None:
    fields: Final = as_str_mapping(entry) or _NO_FIELDS
    values: Final = {key: _without_skipped_value(key, value, skipped) for key, value in fields.items()}
    if all(values[key] is value for key, value in fields.items()):
        return entry
    return _sendable({key: value for key, value in values.items() if value is not _REMOVED})


async def record_unscanned_chat_reasoning(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    messages: Sequence[object],
    lookups: ReasoningLookups,
) -> None:
    texts: Final = _texts_of(messages, _chat_message_texts)
    _record_unscanned(
        request_data, await _sent_texts(messages, texts, request_data, lookups, _chat_body, only_unscanned=True)
    )


async def record_unscanned_messages_thinking(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    messages: Sequence[object],
    lookups: ReasoningLookups,
) -> None:
    texts: Final = _texts_of(messages, _assistant_thinking_texts)
    _record_unscanned(
        request_data, await _sent_texts(messages, texts, request_data, lookups, _messages_body, only_unscanned=True)
    )


async def record_unscanned_responses_reasoning(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    input_items: Sequence[object],
    lookups: ReasoningLookups,
) -> None:
    texts: Final = _texts_of(input_items, _reasoning_item_texts)
    _record_unscanned(
        request_data,
        await _sent_texts(
            input_items,
            texts,
            request_data,
            lookups,
            _responses_body,
            _resends_responses_without_encrypted_reasoning,
            only_unscanned=True,
        ),
    )


def verifies_claude_signatures(deployment: Mapping[str, object]) -> bool:
    return _target(
        as_str_mapping(deployment.get("litellm_params")) or _NO_FIELDS,
        as_str_mapping(deployment.get("model_info")) or _NO_FIELDS,
        primary=True,
    ).verifies_signatures


def without_unscanned_reasoning(
    kwargs: Mapping[str, object], deployment: Mapping[str, object], unscanned: object, *, to_fallback: bool
) -> Mapping[str, object]:
    if not isinstance(unscanned, UnscannedReasoning):
        return kwargs
    fingerprints: Final = unscanned.stripped_on(deployment, to_fallback=to_fallback)
    if not fingerprints:
        return kwargs
    skipped: Final = _skipped(fingerprints)
    rewritten: Final = {
        key: [kept for kept in (_entry_without_skipped(entry, skipped) for entry in entries) if kept is not None]
        for key in ("messages", "input")
        if (entries := as_object_list(kwargs.get(key))) is not None
    }
    return {**kwargs, **rewritten}


def refuse_attempt_sending_blocked_reasoning(
    request: Mapping[str, object], deployment: Mapping[str, object], *, to_fallback: bool
) -> Exception | None:
    unscanned: Final = request.get(UNSCANNED_REASONING_KWARG)
    if not isinstance(unscanned, UnscannedReasoning):
        return None
    refusal: Final = unscanned.refusal_for(deployment, to_fallback=to_fallback)
    if refusal is None:
        return None
    count_replayed_reasoning_block(request, refusal.guardrail_name)
    return refusal.error


def start_reasoning_scan(
    guardrail: "CustomGuardrail",
    reasoning: ProbedReasoning,
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    logging_obj: "LiteLLMLoggingObj | None",
    *,
    model: object,
) -> ReasoningScan:
    _record_unscanned(
        request_data,
        ProbedReasoning(
            skipped_as_signed=reasoning.skipped_as_signed,
            serving_order=reasoning.serving_order,
            revealed=reasoning.revealed,
        ),
    )
    texts: Final = (*reasoning.sent, *reasoning.fallback_only)
    if not texts:
        return ReasoningScan(texts, None, request_data)
    logged_before: Final = guardrail_log_entries(request_data)
    shared_metadata: Final = _shared_metadata(request_data)
    task: Final = _started_alongside(_scanned(guardrail, reasoning, request_data, logging_obj, model))
    task.add_done_callback(_retrieve_exception)
    return ReasoningScan(
        texts, task, request_data, logged_before, guardrail.guardrail_name, reasoning, shared_metadata, logging_obj
    )


def _shared_metadata(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
) -> dict[str, object] | None:  # mutable-ok: both runs of the guardrail write their state here
    """Guardrails keep per-request state, such as Presidio's tokens, in ``metadata``. When the request has none yet,
    the main scan and the concurrent reasoning scan would each create their own, so it is created once for both."""
    if "metadata" in request_data:
        return None
    created: Final[dict[str, object]] = {}  # mutable-ok: both runs of the guardrail write their state here
    request_data["metadata"] = created  # rebind-ok: removed again when neither run wrote to it
    return created
