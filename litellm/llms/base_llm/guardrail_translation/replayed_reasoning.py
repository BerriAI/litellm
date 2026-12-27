import asyncio
import contextvars
import copy
import hashlib
import json
import logging
import re
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import reduce
from itertools import chain, groupby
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

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger, verbose_proxy_logger, verbose_router_logger
from litellm.constants import REPLAYED_REASONING_GUARDRAIL_SCOPE, REPLAYED_REASONING_SKIPPED_AS_SIGNED
from litellm.integrations.custom_guardrail import guardrail_scope
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import strip_encrypted_reasoning_from_messages
from litellm.litellm_core_utils.routing_common_utils import get_request_team_id
from litellm.llms.anthropic.common_utils import verifies_claude_thinking_signatures
from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts, unappliable_request_rewrite
from litellm.responses.litellm_completion_transformation.reasoning_items import thinking_block_texts, with_thinking_text
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router_api import fallback_target_name, fallbacks_disabled
from litellm.router_utils.fallback_event_handlers import continuation_fallback_targets
from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import EncryptedContentAffinityCheck
from litellm.types.llms.openai import ChatCompletionAssistantMessage
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import GenericGuardrailAPIInputs, LlmProviders, LlmProvidersSet
from litellm.utils import ProviderConfigManager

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
REPLAYED_REASONING_SCOPE: Final = REPLAYED_REASONING_GUARDRAIL_SCOPE
_MARKER_PATTERN: Final = re.compile(r"\[litellm-replayed-reasoning-(\d+)\]")
_OFF_LOOP_ENTRIES: Final = 64
_MainResult = TypeVar("_MainResult")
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
    field: str
    text: str
    signed: bool = False


@dataclass(frozen=True, slots=True)
class ProbedReasoning:
    sent: tuple[ReplayedReasoningText, ...] = ()
    skipped_as_signed: tuple[ReplayedReasoningText, ...] = ()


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
        return self.resolved and any(
            verifies_claude_thinking_signatures(self.provider, name, self.api_base)
            for name in (self.model, self.base_model)
            if name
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
    chains: Final = (continuation_fallback_targets(list(entries), (group,)) for entries in fallback_lists)
    return tuple(name for name in map(fallback_target_name, chain.from_iterable(chains)) if name)


def _closure(
    pending: tuple[str, ...], seen: tuple[str, ...], fallback_lists: Sequence[Sequence[object]]
) -> tuple[str, ...]:
    if not pending:
        return seen
    if pending[0] in seen:
        return _closure(pending[1:], seen, fallback_lists)
    return _closure((*pending[1:], *_fallback_groups(pending[0], fallback_lists)), (*seen, pending[0]), fallback_lists)


def _model_groups(request: Mapping[str, object], settings: FallbackSettings | None) -> tuple[str, ...]:
    model: Final = _optional_str(request.get("model"))
    if model is None:
        return ()
    if fallbacks_disabled(request):
        return (model,)
    return _closure((model,), (), _fallback_lists(request, settings))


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
    return _declared_provider_and_model(model, provider_hint) or _inferred_provider_and_model(
        model, provider_hint, _optional_str(litellm_params.get("api_base"))
    )


def _unresolved(model: str, model_info: Mapping[str, object], primary: bool) -> _Target:
    return _Target(model, "", None, None, _NO_FIELDS, model_info, primary=primary, resolved=False)


def _target(
    litellm_params: Mapping[str, object], model_info: Mapping[str, object], primary: bool, fallback_hop: bool = False
) -> _Target:
    model: Final = _optional_str(litellm_params.get("model")) or ""
    api_base: Final = _optional_str(litellm_params.get("api_base"))
    resolved: Final = _provider_and_model(litellm_params, model)
    if resolved is None:
        return _unresolved(model, model_info, primary)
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
    )


def _order(deployment: Mapping[str, object]) -> int | None:
    order: Final = (as_str_mapping(deployment.get("litellm_params")) or _NO_FIELDS).get("order")
    return order if isinstance(order, int) else None


def _later_order(order: int | None, first_order: int | None) -> bool:
    return order is not None and first_order is not None and order > first_order


def _group_targets(group: str, request: Mapping[str, object], registry: DeploymentLookup | None) -> Iterator[_Target]:
    deployments: Final = registry.deployments(group, team_id=get_request_team_id(request)) if registry else None
    primary: Final = group == request.get("model")
    if not deployments:
        routing: Final = {key: request[key] for key in _ROUTING_KEYS if key in request}
        yield _target({**(routing if primary else {}), "model": group}, _NO_FIELDS, primary)
        return
    orders: Final = tuple(order for order in map(_order, deployments) if order is not None)
    first_order: Final = min(orders) if orders else None
    for deployment in deployments:
        yield _target(
            as_str_mapping(deployment.get("litellm_params")) or _NO_FIELDS,
            as_str_mapping(deployment.get("model_info")) or _NO_FIELDS,
            primary,
            fallback_hop=not primary or _later_order(_order(deployment), first_order),
        )


def _targets(request: Mapping[str, object], lookups: ReasoningLookups) -> tuple[_Target, ...]:
    registry: Final = lookups.deployments()
    groups: Final = _model_groups(request, lookups.settings())
    return tuple(chain.from_iterable(_group_targets(group, request, registry) for group in groups))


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


def _detail_texts(msg_idx: int, detail_idx: int, detail: object) -> Iterator[ReplayedReasoningText]:
    fields: Final = as_str_mapping(detail) or _NO_FIELDS
    signed: Final = _optional_str(fields.get("signature")) is not None
    for key in ("text", "summary"):
        if (text := _optional_str(fields.get(key))) is not None:
            yield ReplayedReasoningText(msg_idx, ("reasoning_details", detail_idx), key, text, signed=signed)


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
    yield from _reasoning_detail_texts(msg_idx, message.get("reasoning_details"))
    stored: Final = _optional_str(
        (as_str_mapping(message.get("provider_specific_fields")) or _NO_FIELDS).get("reasoning_content")
    )
    if stored is not None:
        yield ReplayedReasoningText(msg_idx, ("provider_specific_fields",), "reasoning_content", stored)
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


def _replaced(value: object, path: tuple[str | int, ...], field: str, text: str) -> object:
    if not path:
        fields: Final = as_str_mapping(value)
        return value if fields is None else {**fields, field: text}
    head: Final = path[0]
    items: Final = as_object_list(value)
    if isinstance(head, int) and items is not None and head < len(items):
        return [
            _replaced(entry, path[1:], field, text) if index == head else entry for index, entry in enumerate(items)
        ]
    mapping: Final = as_str_mapping(value)
    if isinstance(head, str) and mapping is not None and head in mapping:
        return {**mapping, head: _replaced(mapping[head], path[1:], field, text)}
    return value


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


def _chat_messages(
    messages: Sequence[Mapping[str, object]],
) -> "list[AllMessageValues]":  # mutable-ok: transforms take a list
    plain: Final = [dict(message) for message in messages]
    return cast("list[AllMessageValues]", plain)  # cast-ok: the skeleton keeps each message's chat shape


async def _chat_body(
    target: _Target, messages: Sequence[Mapping[str, object]], request: Mapping[str, object]
) -> object:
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
        optional_params=dict(_chat_params(config, target.model, {**target.litellm_params, **request})),
        litellm_params=_detached_params(target),
    )


_Body: TypeAlias = Callable[[_Target, Sequence[Mapping[str, object]], Mapping[str, object]], Awaitable[object]]


def _scannable(target: _Target, texts: Sequence[ReplayedReasoningText], primary_verifies: bool) -> frozenset[int]:
    skips_signed: Final = primary_verifies or target.verifies_signatures
    return frozenset(index for index, item in enumerate(texts) if not (item.signed and skips_signed))


async def _built(target: _Target, skeleton_json: str, request: Mapping[str, object], body: _Body) -> object:
    probing: Final = _probing.set(True)
    try:
        return await body(target, _JSON_OBJECTS.validate_python(json.loads(skeleton_json)), request)
    except Exception as error:  # noqa: BLE001  # a transform that cannot build this shape fails the real call too
        return error
    finally:
        _probing.reset(probing)


async def _probe(
    target: _Target, scannable: frozenset[int], skeletons: Sequence[str], request: Mapping[str, object], body: _Body
) -> frozenset[int]:
    if not target.resolved:
        return scannable
    built: Final = [await _built(target, skeleton_json, request, body) for skeleton_json in skeletons]
    failed: Final = next((error for error in built if isinstance(error, Exception)), None)
    if failed is not None:
        verbose_logger.warning(
            "Scanned all replayed reasoning for %s on %s because its request body could not be built: %r",
            target.model,
            target.provider,
            failed,
        )
        return scannable
    sent: Final = frozenset(map(int, _MARKER_PATTERN.findall(json.dumps(built, default=str))))
    return scannable & sent


_Probed: TypeAlias = tuple[tuple[_Target, frozenset[int], tuple[str, ...]], ...]


async def _probed(probed: _Probed, request: Mapping[str, object], body: _Body) -> frozenset[int]:
    probes: Final = [
        await _probe(target, scannable, skeletons, request, body) for target, scannable, skeletons in probed
    ]
    return frozenset[int]().union(*probes)


def _probed_in_thread(probed: _Probed, request: Mapping[str, object], body: _Body) -> frozenset[int]:
    return asyncio.run(_probed(probed, request, body))


def _without_skipped_markers(
    texts: Sequence[ReplayedReasoningText], skipped_as_signed: Sequence[ReplayedReasoningText]
) -> Callable[[str], str]:
    skipped_texts: Final = frozenset(skipped_as_signed)
    records: Final = frozenset(
        _skipped_signed_text(ReplayedReasoningText(item.msg_idx, item.path, item.field, _marker(index)))
        for index, item in enumerate(texts)
        if item in skipped_texts
    )
    if not records:
        return _unchanged
    skipped: Final = _Skipped(records, frozenset((record.container, record.field) for record in records))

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


async def _sent_texts(
    entries: Sequence[object],
    texts: tuple[ReplayedReasoningText, ...],
    request: Mapping[str, object],
    lookups: ReasoningLookups,
    body: _Body,
    strips_on_rejection: _StripsOnRejection | None = None,
) -> "ProbedReasoning":
    if not texts:
        return ProbedReasoning()
    targets: Final = _targets(request, lookups)
    primary_verifies: Final = any(target.verifies_signatures for target in targets if target.primary)
    skipped_as_signed: Final = tuple(item for item in texts if item.signed) if primary_verifies else ()
    probed: Final = tuple(
        (target, scannable)
        for target in _distinct(targets)
        if (scannable := _scannable(target, texts, primary_verifies))
    )
    if not probed:
        return ProbedReasoning(skipped_as_signed=skipped_as_signed)
    skeleton_json: Final = _skeleton_json(entries, texts)
    stripped_json: Final = _stripped_skeleton(skeleton_json)
    pinned_to_origin: Final = EncryptedContentAffinityCheck.encrypted_reasoning_origin(entries, entries) is not None
    signed_free: Final = _without_skipped_markers(texts, skipped_as_signed)
    with_skeletons: Final = tuple(
        (
            target,
            scannable,
            tuple(
                skeleton if target.verifies_signatures else signed_free(skeleton)
                for skeleton in (
                    (skeleton_json, stripped_json)
                    if stripped_json is not None
                    and (
                        target.fallback_hop
                        or pinned_to_origin
                        or (strips_on_rejection is not None and strips_on_rejection(target))
                    )
                    else (skeleton_json,)
                )
            ),
        )
        for target, scannable in probed
    )
    sent: Final = (
        await asyncio.to_thread(_probed_in_thread, with_skeletons, request, body)
        if len(entries) > _OFF_LOOP_ENTRIES
        else await _probed(with_skeletons, request, body)
    )
    return ProbedReasoning(tuple(item for index, item in enumerate(texts) if index in sent), skipped_as_signed)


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


def _containers(value: object, path: tuple[str | int, ...]) -> Iterator[object]:
    if not path:
        yield value
        return
    head: Final = path[0]
    if isinstance(head, int):
        for entry in as_object_list(value) or ():
            yield from _containers(entry, path[1:])
        return
    fields: Final = as_str_mapping(value)
    if fields is not None and head in fields:
        yield from _containers(fields[head], path[1:])


def _holds(container: object, item: ReplayedReasoningText) -> bool:
    fields: Final = as_str_mapping(container) or _NO_FIELDS
    match item.path:
        case ("encrypted_content", int(block_idx)):
            return thinking_block_texts(fields.get("encrypted_content")).get(block_idx) == item.text
        case _:
            return fields.get(item.field) == item.text


def _located(messages: Sequence[object], item: ReplayedReasoningText) -> object | None:
    path: Final = () if item.path[:1] == ("encrypted_content",) else item.path
    own: Final = (messages[item.msg_idx],) if item.msg_idx < len(messages) else ()
    candidates: Final = chain(
        chain.from_iterable(_containers(message, path) for message in own),
        chain.from_iterable(_containers(message, path) for message in messages),
    )
    return next((container for container in candidates if _holds(container, item)), None)


def _write_text(container: object, item: ReplayedReasoningText, text: str) -> bool:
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


async def _guardrailed(
    guardrail: "CustomGuardrail",
    texts: Sequence[ReplayedReasoningText],
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    logging_obj: "LiteLLMLoggingObj | None",
    model: object,
) -> tuple[str, ...] | None:
    guardrail_scope.set(REPLAYED_REASONING_SCOPE)
    assistant_turns: Final[list[AllMessageValues]] = [  # mutable-ok: guardrail inputs take a list
        ChatCompletionAssistantMessage(role="assistant", content=item.text) for item in texts
    ]
    inputs: Final = GenericGuardrailAPIInputs(texts=[item.text for item in texts], structured_messages=assistant_turns)
    guardrailed: Final = await guardrail.apply_guardrail(
        inputs={**inputs, "model": model} if isinstance(model, str) and model else inputs,
        request_data=request_data,
        input_type="request",
        logging_obj=logging_obj,
    )
    originals: Final = tuple(item.text for item in texts)
    returned_texts: Final = tuple(guardrailed.get("texts") or originals)
    if len(returned_texts) != len(originals):
        return None
    returned_rows: Final = guardrailed.get("structured_messages")
    by_rows: Final = (
        originals
        if returned_rows is None or returned_rows is assistant_turns
        else _row_rewrites(originals, returned_rows)
    )
    return tuple(
        text if text != original else row_text
        for text, row_text, original in zip(returned_texts, by_rows, originals, strict=True)
    )


def _retrieve_exception(task: "asyncio.Task[tuple[str, ...] | None]") -> None:
    if not task.cancelled():
        task.exception()


@dataclass(frozen=True, slots=True)
class ReasoningScan:
    texts: tuple[ReplayedReasoningText, ...]
    task: "asyncio.Task[tuple[str, ...] | None] | None"

    async def alongside(self, main_call: Awaitable[_MainResult]) -> _MainResult:
        try:
            return await main_call
        except BaseException:
            if self.task is not None:
                self.task.cancel()
            raise

    async def write_back(self, messages: Sequence[object], guardrail: "CustomGuardrail") -> None:
        if self.task is None:
            return
        rewrites: Final = await self.task
        if rewrites is None:
            raise unappliable_request_rewrite(guardrail.guardrail_name)
        _write_back(messages, self.texts, rewrites, guardrail)


class _SkippedSignedText(BaseModel):
    model_config = ConfigDict(frozen=True)

    container: str
    field: str
    sha256: str


_SKIPPED_SIGNED_TEXTS: Final = TypeAdapter(tuple[_SkippedSignedText, ...])
_REMOVED: Final = object()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _skipped_signed_text(item: ReplayedReasoningText) -> _SkippedSignedText:
    return _SkippedSignedText(
        container=str(item.path[0]) if item.path else "", field=item.field, sha256=_digest(item.text)
    )


def _skipped_signed_texts(metadata: object) -> tuple[_SkippedSignedText, ...]:
    try:
        return _SKIPPED_SIGNED_TEXTS.validate_python(
            (as_str_mapping(metadata) or _NO_FIELDS).get(REPLAYED_REASONING_SKIPPED_AS_SIGNED, ())
        )
    except ValidationError:
        return ()


def _record_skipped_as_signed(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    skipped: Sequence[ReplayedReasoningText],
    metadata_keys: Sequence[str],
) -> None:
    if not skipped:
        return
    added: Final = tuple(map(_skipped_signed_text, skipped))
    for metadata in (request_data.get(key) for key in metadata_keys):
        if isinstance(metadata, _ItemAssignable):
            metadata[REPLAYED_REASONING_SKIPPED_AS_SIGNED] = _merged_records(metadata, added)


def _merged_records(
    metadata: object, added: Sequence[_SkippedSignedText]
) -> list[dict[str, object]]:  # mutable-ok: request metadata holds JSON
    return [record.model_dump() for record in dict.fromkeys((*_skipped_signed_texts(metadata), *added))]


@dataclass(frozen=True, slots=True)
class _Skipped:
    texts: frozenset[_SkippedSignedText]
    kinds: frozenset[tuple[str, str]]

    def has(self, container: str, field: str, text: object) -> bool:
        return (
            (container, field) in self.kinds
            and isinstance(text, str)
            and _SkippedSignedText(container=container, field=field, sha256=_digest(text)) in self.texts
        )


def _without_skipped_items(container: str, value: object, skipped: _Skipped) -> object:
    items: Final = as_object_list(value)
    fields: Final = tuple(field for kind, field in skipped.kinds if kind == container)
    if items is None or not fields:
        return value
    kept: Final = [
        item
        for item in items
        if not any(skipped.has(container, field, (as_str_mapping(item) or _NO_FIELDS).get(field)) for field in fields)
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


CHAT_METADATA_KEYS: Final = ("metadata", "litellm_metadata")
_METADATA_KEYS: Final = ("litellm_metadata",)


def _record_skips(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    entries: Sequence[object],
    texts_of_entry: Callable[[int, Mapping[str, object]], Iterator[ReplayedReasoningText]],
    lookups: ReasoningLookups,
    metadata_keys: Sequence[str],
) -> None:
    signed: Final = tuple(item for item in _texts_of(entries, texts_of_entry) if item.signed)
    if signed and any(target.verifies_signatures for target in _targets(request_data, lookups) if target.primary):
        _record_skipped_as_signed(request_data, signed, metadata_keys)


def record_skipped_chat_reasoning(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    messages: Sequence[object],
    lookups: ReasoningLookups,
) -> None:
    _record_skips(request_data, messages, _chat_message_texts, lookups, CHAT_METADATA_KEYS)


def record_skipped_messages_thinking(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    messages: Sequence[object],
    lookups: ReasoningLookups,
) -> None:
    _record_skips(request_data, messages, _assistant_thinking_texts, lookups, _METADATA_KEYS)


def record_skipped_responses_reasoning(
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    input_items: Sequence[object],
    lookups: ReasoningLookups,
) -> None:
    _record_skips(request_data, input_items, _reasoning_item_texts, lookups, _METADATA_KEYS)


def verifies_claude_signatures(deployment: Mapping[str, object]) -> bool:
    return _target(
        as_str_mapping(deployment.get("litellm_params")) or _NO_FIELDS,
        as_str_mapping(deployment.get("model_info")) or _NO_FIELDS,
        primary=True,
    ).verifies_signatures


def without_signed_reasoning_the_target_cannot_verify(
    kwargs: Mapping[str, object], deployment: Mapping[str, object]
) -> Mapping[str, object]:
    records: Final = frozenset(
        (*_skipped_signed_texts(kwargs.get("metadata")), *_skipped_signed_texts(kwargs.get("litellm_metadata")))
    )
    if not records or verifies_claude_signatures(deployment):
        return kwargs
    skipped: Final = _Skipped(records, frozenset((record.container, record.field) for record in records))
    rewritten: Final = {
        key: [kept for kept in (_entry_without_skipped(entry, skipped) for entry in entries) if kept is not None]
        for key in ("messages", "input")
        if (entries := as_object_list(kwargs.get(key))) is not None
    }
    return {**kwargs, **rewritten}


def start_reasoning_scan(
    guardrail: "CustomGuardrail",
    reasoning: ProbedReasoning,
    request_data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
    logging_obj: "LiteLLMLoggingObj | None",
    *,
    model: object,
    metadata_keys: Sequence[str] = _METADATA_KEYS,
) -> ReasoningScan:
    _record_skipped_as_signed(request_data, reasoning.skipped_as_signed, metadata_keys)
    texts: Final = reasoning.sent
    if not texts:
        return ReasoningScan(texts, None)
    task: Final = asyncio.ensure_future(_guardrailed(guardrail, texts, request_data, logging_obj, model))
    task.add_done_callback(_retrieve_exception)
    return ReasoningScan(texts, task)
