"""
This hook is used to inject cache control directives into messages.

Users can define
- `cache_control_injection_points` in the completion params and litellm will inject the cache control directives into the messages at the specified injection points.

Supported for both `v1/chat/completions` (via the prompt-management hook) and
`v1/messages` (via `apply_to_anthropic_messages_request`).

"""

import bisect
import copy
import itertools
import os
import re
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, TypeAlias, TypeVar, cast
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.exceptions import UnsupportedParamsError
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.integrations.prompt_management_base import PromptManagementClient
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.prompt_templates.factory import (
    tool_call_ids_answered_by_client,
    tool_call_ids_answered_in,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import string_field
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    PROMPT_CACHE_BREAKPOINT_DROP_PARAMS_HINT,
    cache_control_as_prompt_cache_breakpoint,
    prompt_cache_breakpoint_as_cache_control,
    with_prompt_cache_breakpoint,
    without_prompt_cache_breakpoints,
)
from litellm.llms.anthropic.common_utils import (
    is_claude_code_one_shot_subagent_request,
    supports_anthropic_cache_control,
    tool_call_is_rebuilt_as_server_tool_use,
    tool_config_point_control,
)
from litellm.types.integrations.anthropic_cache_control_hook import (
    GATEWAY_INJECTED_CACHE_METADATA_KEY,
    GATEWAY_INJECTED_FOR_EVERY_DEPLOYMENT,
    CacheControlInjectionPoint,
    CacheControlMessageInjectionPoint,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX,
    ANTHROPIC_TOOL_SEARCH_TOOL_TYPES,
    AllAnthropicToolsValues,
    AnthropicSystemMessageContent,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionCachedContent,
    ChatCompletionTextObject,
    ChatCompletionToolParam,
    PromptCacheBreakpoint,
    PromptCacheOptions,
)
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.utils import StandardCallbackDynamicParams

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


# Anthropic (and Bedrock Claude) reject requests with more than 4 cache_control
# breakpoints: "A maximum of 4 blocks with cache_control may be provided."
MAX_CACHE_CONTROL_BLOCKS: Final = 4

CACHE_BREAKPOINT_KEYS: Final = ("cache_control", "prompt_cache_breakpoint")
OPENAI_PROMPT_CACHE_BREAKPOINT_MIN_GPT_VERSION: Final = (5, 6)
_GPT_VERSION_PATTERN: Final = re.compile(r"^gpt-(\d+)(?:\.(\d+)|-(0|[1-9]\d?)(?![\da-z]))?")
_FINE_TUNED_BASE_PATTERN: Final = re.compile(r"^ft:([^:]+)")
_O_SERIES_PATTERN: Final = re.compile(r"^o\d+(?:-|$)")
OPENAI_PROMPT_CACHE_BREAKPOINT_BLOCK_TYPES: Final = frozenset(
    {"text", "image", "image_url", "file", "input_audio", "input_text", "input_image", "input_file"}
)
OPENAI_API_HOST: Final = "api.openai.com"
OPENAI_API_BASE_ENV_VARS: Final = ("OPENAI_BASE_URL", "OPENAI_API_BASE")
_OBJECT_MAPPING_ADAPTER: Final = TypeAdapter(dict[object, object])
_OBJECT_LIST_ADAPTER: Final = TypeAdapter(list[object])
_CONTENT_PART_ADAPTER: Final = TypeAdapter(dict[str, object])
_ATTRIBUTE_VALUE: Final = TypeAdapter(object)
_MODEL_INFO_ADAPTER: Final = TypeAdapter(Mapping[str, object])

AllToolParamValues = ChatCompletionToolParam | AllAnthropicToolsValues
CostMap: TypeAlias = Mapping[str, Mapping[str, object]]


def routed_model_info(value: object) -> Mapping[str, object] | None:
    try:
        return _MODEL_INFO_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _live_cost_map_unless(model_cost: CostMap | None) -> CostMap:
    import litellm

    if model_cost is not None:
        return model_cost
    return cast(CostMap, litellm.model_cost)  # cast-ok: the live map holds catalog entries


def declared_prompt_cache_breakpoint(model_info: Mapping[str, object] | None) -> bool | None:
    declared: Final = None if model_info is None else _openai_breakpoint_flag(model_info)
    return declared if isinstance(declared, bool) else None


def _openai_breakpoint_flag(entry: Mapping[str, object]) -> object:
    dedicated: Final = entry.get("supports_openai_prompt_cache_breakpoint")
    return entry.get("supports_prompt_cache_breakpoint") if dedicated is None else dedicated


def routed_cost_map() -> CostMap:
    from litellm.utils import catalog_with_runtime_registrations

    return catalog_with_runtime_registrations()


def _catalog_unless_unrouted(model_info: Mapping[str, object] | None) -> CostMap | None:
    return None if model_info is None else routed_cost_map()


def _validated_object_mapping(value: object) -> dict[object, object] | None:
    try:
        return _OBJECT_MAPPING_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _validated_object_list(value: object) -> list[object] | None:
    try:
        return _OBJECT_LIST_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _message_dict(message: AllMessageValues | BaseModel) -> AllMessageValues:
    if isinstance(message, BaseModel):
        return cast(AllMessageValues, message.model_dump())  # cast-ok: SDK messages dump to chat message fields
    return message


_MessageT = TypeVar("_MessageT")
_CacheControlRewrite: TypeAlias = Callable[[object], ChatCompletionCachedContent | None]
_MARK_CARRYING_MESSAGE_FIELDS: Final = ("content", "tool_calls")
_REPLAYED_SERVER_TOOL_RESULT_FIELDS: Final = ("web_search_results", "tool_results")


def _mark_carrying_blocks(fields: Mapping[str, object]) -> Sequence[object]:
    lists: Final = tuple(fields.get(key) for key in _MARK_CARRYING_MESSAGE_FIELDS)
    return tuple(
        itertools.chain.from_iterable(
            _OBJECT_LIST_ADAPTER.validate_python(value) for value in lists if isinstance(value, list)
        )
    )


def _block_carries_cache_control(block: object) -> bool:
    return isinstance(block, dict) and _CONTENT_PART_ADAPTER.validate_python(block).get("cache_control") is not None


_ROLES_SENDING_MESSAGE_MARK_WITH_LIST_CONTENT: Final = frozenset({"tool", "function"})


def _message_mark_reaches_provider(fields: Mapping[str, object]) -> bool:
    if fields.get("cache_control") is None:
        return False
    return (
        not isinstance(fields.get("content"), list)
        or string_field(fields, "role") in _ROLES_SENDING_MESSAGE_MARK_WITH_LIST_CONTENT
    )


def cache_control_count(message: object) -> int:
    if not isinstance(message, dict):
        return 0
    fields: Final = _CONTENT_PART_ADAPTER.validate_python(message)
    block_marks: Final = sum(1 for block in _mark_carrying_blocks(fields) if _block_carries_cache_control(block))
    return int(_message_mark_reaches_provider(fields)) + block_marks


def _fields_with_cache_control(fields: Mapping[str, object], rewrite: _CacheControlRewrite) -> Mapping[str, object]:
    others: Final = {key: value for key, value in fields.items() if key != "cache_control"}
    if "cache_control" not in fields:
        return others
    cache_control: Final = rewrite(fields["cache_control"])
    return others if cache_control is None else {**others, "cache_control": cache_control}


def block_with_cache_control(block: object, rewrite: _CacheControlRewrite) -> object:
    if not isinstance(block, dict):
        return block
    return _fields_with_cache_control(_CONTENT_PART_ADAPTER.validate_python(block), rewrite)


def with_cache_control(message: _MessageT, rewrite: _CacheControlRewrite) -> _MessageT:
    if not isinstance(message, dict):
        return message
    fields: Final = _CONTENT_PART_ADAPTER.validate_python(message)
    blocks_rewritten: Final = {
        key: (
            [block_with_cache_control(block, rewrite) for block in _OBJECT_LIST_ADAPTER.validate_python(value)]
            if key in _MARK_CARRYING_MESSAGE_FIELDS and isinstance(value, list)
            else value
        )
        for key, value in fields.items()
    }
    return cast(  # cast-ok: the same message shape with each cache marker rewritten or dropped
        _MessageT, _fields_with_cache_control(blocks_rewritten, rewrite)
    )


def dropped_cache_control(_: object) -> None:
    return None


_CACHED_CONTENT_ADAPTER: Final = TypeAdapter(ChatCompletionCachedContent)


def validated_cache_control(value: object) -> ChatCompletionCachedContent | None:
    try:
        return _CACHED_CONTENT_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def developer_message_with_valid_cache_control(message: AllMessageValues) -> AllMessageValues:
    if message["role"] != "developer":
        return message
    return with_cache_control(message, validated_cache_control)


def _own_cache_control(value: object) -> tuple[object, ...]:
    fields: Final = as_str_mapping(value)
    return () if fields is None or fields.get("cache_control") is None else (fields["cache_control"],)


def _each_cache_control(
    cache_controls_of: Callable[[object], tuple[object, ...]], values: object
) -> tuple[object, ...]:
    return tuple(itertools.chain.from_iterable(map(cache_controls_of, as_object_list(values) or ())))


def _replayed_server_tool_results(fields: Mapping[str, object]) -> tuple[object, ...]:
    provider_fields: Final = as_str_mapping(fields.get("provider_specific_fields")) or MappingProxyType({})
    return tuple(
        itertools.chain.from_iterable(
            as_object_list(provider_fields.get(key)) or () for key in _REPLAYED_SERVER_TOOL_RESULT_FIELDS
        )
    )


def _message_cache_controls(message: object) -> tuple[object, ...]:
    fields: Final = as_str_mapping(message)
    if fields is None:
        return ()
    return _own_cache_control(fields) + tuple(
        itertools.chain.from_iterable(
            map(_own_cache_control, (*_mark_carrying_blocks(fields), *_replayed_server_tool_results(fields)))
        )
    )


def _tool_cache_controls(tool: object) -> tuple[object, ...]:
    fields: Final = as_str_mapping(tool)
    return () if fields is None else _own_cache_control(fields) + _own_cache_control(fields.get("function"))


def _request_cache_controls(fields: Mapping[str, object]) -> tuple[object, ...]:
    extra_body: Final = as_str_mapping(fields.get("extra_body")) or MappingProxyType({})
    top_level: Final = extra_body.get("cache_control", fields.get("cache_control"))
    return (
        (() if top_level is None else (top_level,))
        + _each_cache_control(
            _tool_cache_controls, extra_body["tools"] if "tools" in extra_body else fields.get("tools")
        )
        + _each_cache_control(_message_cache_controls, extra_body.get("messages"))
    )


def _cache_control_ttl(cache_control: object) -> object:
    fields: Final = as_str_mapping(cache_control)
    return None if fields is None else fields.get("ttl") or "5m"


def messages_cache_control_ttls(messages: object) -> tuple[object, ...]:
    return tuple(map(_cache_control_ttl, _each_cache_control(_message_cache_controls, messages)))


def request_cache_control_ttls(fields: Mapping[str, object]) -> tuple[object, ...]:
    return tuple(map(_cache_control_ttl, _request_cache_controls(fields)))


def tool_config_point_ttls(points: object) -> tuple[object, ...]:
    control: Final = tool_config_point_control(points)
    return () if control is None else (_cache_control_ttl(control),)


def keeps_one_ttl_within_the_cap(ttls: Sequence[object]) -> bool:
    return len(ttls) <= MAX_CACHE_CONTROL_BLOCKS and all(ttl == ttls[0] for ttl in ttls)


def request_keeps_developer_cache_control(
    messages: Sequence[AllMessageValues], other_request_fields: Mapping[str, object]
) -> bool:
    """Anthropic and Bedrock send the system prompt after the tools and reject a 1h mark after a 5m
    one, so a developer mark is kept only while every mark, a ``tool_config`` point's included,
    shares one TTL within the cap."""
    return keeps_one_ttl_within_the_cap(
        (
            *messages_cache_control_ttls(messages),
            *request_cache_control_ttls(other_request_fields),
            *tool_config_point_ttls(other_request_fields.get("cache_control_injection_points")),
        )
    )


def _without_message_cache_control(message: _MessageT) -> _MessageT:
    fields: Final = as_str_mapping(message)
    if fields is None or "cache_control" not in fields:
        return message
    return cast(  # cast-ok: the same message shape without its message-level cache marker
        _MessageT, _fields_with_cache_control(fields, dropped_cache_control)
    )


def _carries_a_developer_cache_control(messages: Sequence[AllMessageValues]) -> bool:
    return any(message["role"] == "developer" and "cache_control" in message for message in messages)


def _without_developer_cache_controls(messages: Sequence[AllMessageValues]) -> Sequence[AllMessageValues]:
    return [
        _without_message_cache_control(message) if message["role"] == "developer" else message for message in messages
    ]


def developer_messages_within_the_cache_limits(
    messages: Sequence[AllMessageValues], other_request_fields: Mapping[str, object]
) -> Sequence[AllMessageValues]:
    if not _carries_a_developer_cache_control(messages):
        return messages
    if request_keeps_developer_cache_control(messages, other_request_fields):
        return messages
    return _without_developer_cache_controls(messages)


def declared_prompt_caching(model_info: Mapping[str, object] | None) -> bool | None:
    declared: Final = None if model_info is None else model_info.get("supports_prompt_caching")
    return declared if isinstance(declared, bool) else None


def _cost_map_caches_prompts(models: Iterable[str], custom_llm_provider: str | None) -> bool:
    from litellm.utils import supports_factory

    return any(
        supports_factory(
            model=name, custom_llm_provider=custom_llm_provider, key="supports_prompt_caching", catalog_only=True
        )
        for name in models
    )


def _caches_prompts(
    model: str, custom_llm_provider: str | None, model_info: Mapping[str, object] | None, base_model: object
) -> bool:
    declared: Final = declared_prompt_caching(model_info)
    if declared is not None:
        return declared
    return _cost_map_caches_prompts(
        dict.fromkeys(name for name in (base_model, model) if isinstance(name, str) and name), custom_llm_provider
    )


def developer_messages_for_a_prompt_caching_model(
    messages: Sequence[AllMessageValues],
    *,
    model: str,
    custom_llm_provider: str | None,
    model_info: Mapping[str, object] | None,
    base_model: object,
) -> Sequence[AllMessageValues]:
    if not _carries_a_developer_cache_control(messages):
        return messages
    if _caches_prompts(model, custom_llm_provider, model_info, base_model):
        return messages
    return _without_developer_cache_controls(messages)


def _first_marked_index(value: object) -> int | None:
    if not isinstance(value, list):
        return None
    blocks: Final = _OBJECT_LIST_ADAPTER.validate_python(value)
    return next((index for index, block in enumerate(blocks) if _block_carries_cache_control(block)), None)


_MarkSlot: TypeAlias = tuple[str, int]
_MESSAGE_MARK_SLOT: Final[_MarkSlot] = ("cache_control", -1)


def _block_mark_slots(fields: Mapping[str, object], key: str) -> tuple[_MarkSlot, ...]:
    value: Final = fields.get(key)
    if not isinstance(value, list):
        return ()
    blocks: Final = _OBJECT_LIST_ADAPTER.validate_python(value)
    return tuple((key, index) for index, block in enumerate(blocks) if _block_carries_cache_control(block))


def _mark_slots_in_wire_order(fields: Mapping[str, object]) -> tuple[_MarkSlot, ...]:
    content_slots: Final = _block_mark_slots(fields, "content")
    tool_call_slots: Final = _block_mark_slots(fields, "tool_calls")
    if not _message_mark_reaches_provider(fields):
        return content_slots + tool_call_slots
    if isinstance(fields.get("content"), list):
        return content_slots + (_MESSAGE_MARK_SLOT,) + tool_call_slots
    return (_MESSAGE_MARK_SLOT,) + content_slots + tool_call_slots


def _blocks_without_marks(key: str, value: object, dropped_slots: frozenset[_MarkSlot]) -> object:
    if key not in _MARK_CARRYING_MESSAGE_FIELDS or not isinstance(value, list):
        return value
    return [
        block_with_cache_control(block, dropped_cache_control) if (key, index) in dropped_slots else block
        for index, block in enumerate(_OBJECT_LIST_ADAPTER.validate_python(value))
    ]


def _without_oldest_marks(message: _MessageT, dropped: int) -> _MessageT:
    if dropped == 0 or not isinstance(message, dict):
        return message
    fields: Final = _CONTENT_PART_ADAPTER.validate_python(message)
    dropped_slots: Final = frozenset(_mark_slots_in_wire_order(fields)[:dropped])
    blocks_unmarked: Final = {key: _blocks_without_marks(key, value, dropped_slots) for key, value in fields.items()}
    return cast(  # cast-ok: the same message with its oldest wire-order marks dropped
        _MessageT,
        _fields_with_cache_control(blocks_unmarked, dropped_cache_control)
        if _MESSAGE_MARK_SLOT in dropped_slots
        else blocks_unmarked,
    )


def tool_message_with_single_cache_mark(message: _MessageT) -> _MessageT:
    if not isinstance(message, dict):
        return message
    fields: Final = _CONTENT_PART_ADAPTER.validate_python(message)
    content: Final = fields.get("content")
    if fields.get("role") != "tool" or not isinstance(content, list):
        return message
    kept_index: Final = None if fields.get("cache_control") is not None else _first_marked_index(content)
    return cast(  # cast-ok: the same tool message keeping only the mark its single cache point reads
        _MessageT,
        {
            **fields,
            "content": [
                block if index == kept_index else block_with_cache_control(block, dropped_cache_control)
                for index, block in enumerate(_OBJECT_LIST_ADAPTER.validate_python(content))
            ],
        },
    )


_BudgetSpend: TypeAlias = Callable[[tuple[int, int], int], tuple[int, int]]


def _newest_marks_kept(state: tuple[int, int], marks: int) -> tuple[int, int]:
    remaining, _ = state
    kept: Final = min(marks, remaining)
    return remaining - kept, marks - kept


def _whole_message_kept(state: tuple[int, int], marks: int) -> tuple[int, int]:
    remaining, _ = state
    if marks > remaining:
        return remaining, marks
    return remaining - marks, 0


def _messages_within_budget(
    messages: Sequence[_MessageT], reserved_marks: int, spend: _BudgetSpend
) -> Sequence[_MessageT]:
    budget: Final = max(MAX_CACHE_CONTROL_BLOCKS - reserved_marks, 0)
    newest_first: Final = tuple(reversed(messages))
    budget_after_each: Final = itertools.accumulate(
        (cache_control_count(message) for message in newest_first), spend, initial=(budget, 0)
    )
    dropped_counts: Final = tuple(dropped for _, dropped in itertools.islice(budget_after_each, 1, None))
    kept_newest_first: Final = tuple(
        _without_oldest_marks(message, dropped) for message, dropped in zip(newest_first, dropped_counts)
    )
    return tuple(reversed(kept_newest_first))


def newest_marks_within_cache_control_limit(messages: Sequence[_MessageT], reserved_marks: int) -> Sequence[_MessageT]:
    return _messages_within_budget(messages, reserved_marks, _newest_marks_kept)


def whole_messages_within_cache_control_limit(
    messages: Sequence[_MessageT], reserved_marks: int
) -> Sequence[_MessageT]:
    return _messages_within_budget(messages, reserved_marks, _whole_message_kept)


def _part_with_cache_control_renamed(part: object) -> object:
    if not _accepts_prompt_cache_breakpoint(part) or _attribute_or_key(part, "cache_control") is None:
        return part
    return cache_control_as_prompt_cache_breakpoint(_CONTENT_PART_ADAPTER.validate_python(part))


def _part_with_prompt_cache_breakpoint_renamed(part: object, drop_params: bool) -> object:
    if not _carries_prompt_cache_breakpoint(part):
        return part
    return prompt_cache_breakpoint_as_cache_control(_CONTENT_PART_ADAPTER.validate_python(part), drop_params)


def configured_injection_points(value: object) -> Sequence[CacheControlInjectionPoint]:
    if not isinstance(value, (list, tuple)):
        return ()
    if all(isinstance(entry, dict) for entry in value):
        return cast(Sequence[CacheControlInjectionPoint], value)
    return tuple(cast(CacheControlInjectionPoint, entry) for entry in value if isinstance(entry, dict))


def _served_provider_for_model(model: str, api_base: object = None) -> str | None:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    try:
        _, provider, _, _ = get_llm_provider(model=model, api_base=api_base if isinstance(api_base, str) else None)
    except BadRequestError:
        return None
    return provider


def supports_openai_prompt_cache_breakpoint(
    model: str, custom_llm_provider: str | None = None, model_info: Mapping[str, object] | None = None
) -> bool:
    return openai_prompt_cache_breakpoint_support(model, custom_llm_provider, model_info) is True


def openai_prompt_cache_breakpoint_support(
    model: str, custom_llm_provider: str | None = None, model_info: Mapping[str, object] | None = None
) -> bool | None:
    declared: Final = declared_prompt_cache_breakpoint(model_info)
    if declared is not None:
        return declared
    model_cost: Final = _catalog_unless_unrouted(model_info)
    hosted_flag: Final = (
        None
        if custom_llm_provider is None
        else _hosted_openai_dialect_flag(model, custom_llm_provider, _served_provider_for_model, model_cost)
    )
    if hosted_flag is not None:
        return hosted_flag
    model_map_flag: Final = _model_map_prompt_cache_breakpoint_flag(model, model_cost)
    if model_map_flag is not None:
        return model_map_flag
    fine_tuned_base: Final = _FINE_TUNED_BASE_PATTERN.match(model.rsplit("/", 1)[-1])
    if fine_tuned_base is not None:
        return False if _named_model_breakpoint_support(fine_tuned_base.group(1)) is False else None
    return _named_model_breakpoint_support(model)


class _DeclaredBaseModels(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    base_model: object = None
    model_info: object = None

    def names(self) -> tuple[str, ...]:
        model_info: Final = _validated_object_mapping(self.model_info) or {}
        candidates: Final = (self.base_model, model_info.get("base_model"))
        return tuple(name for name in candidates if isinstance(name, str) and name)


def deployment_model_info(litellm_params: object) -> Mapping[str, object] | None:
    return routed_model_info(_DeclaredBaseModels.model_validate(litellm_params).model_info)


def deployment_prompt_cache_breakpoint_support(
    model: str, custom_llm_provider: str, litellm_params: object
) -> bool | None:
    """``openai_prompt_cache_breakpoint_support`` for a deployment, read from its declared base model first."""
    declared: Final = _DeclaredBaseModels.model_validate(litellm_params)
    model_info: Final = routed_model_info(declared.model_info)
    supports: Final = (
        openai_prompt_cache_breakpoint_support(name, custom_llm_provider, model_info)
        for name in dict.fromkeys((*declared.names(), model))
    )
    return next((support for support in supports if support is not None), None)


def _named_model_breakpoint_support(model: str) -> bool | None:
    bare_model: Final = model.rsplit("/", 1)[-1].lower()
    if _O_SERIES_PATTERN.match(bare_model) is not None:
        return False
    version_match: Final = _GPT_VERSION_PATTERN.match(bare_model)
    if version_match is None:
        return None
    version: Final = (int(version_match.group(1)), int(version_match.group(2) or version_match.group(3) or 0))
    return version >= OPENAI_PROMPT_CACHE_BREAKPOINT_MIN_GPT_VERSION


def _model_map_prompt_cache_breakpoint_flag(model: str, model_cost: CostMap | None = None) -> bool | None:
    cost_map: Final = _live_cost_map_unless(model_cost)
    entries: Final = (cost_map.get(key) for key in (model, model.rsplit("/", 1)[-1]))
    flags: Final = (_openai_breakpoint_flag(entry) for entry in entries if isinstance(entry, Mapping))
    return next((flag is True for flag in flags if flag is not None), None)


def _hosted_entry_flag(entry: Mapping[str, object], resolve_provider: Callable[[], str | None]) -> bool | None:
    flag: Final = _openai_breakpoint_flag(entry)
    entry_provider: Final = entry.get("litellm_provider")
    if flag is None or entry_provider is None or entry_provider == "openai":
        return None
    return (flag is True) if entry_provider == resolve_provider() else None


def _hosted_openai_dialect_flag(
    model: str,
    custom_llm_provider: str | None,
    resolve_provider: Callable[[str], str | None],
    model_cost: CostMap | None = None,
) -> bool | None:
    """
    Explicit opt-in for an OpenAI-shaped deployment served by another provider.

    ``model_cost`` is keyed per deployment string, so a flag on the deployment's own
    entry states the dialect directly, which a provider name cannot express. A routing
    form the map does not key verbatim (``bedrock_mantle/us-east-1/openai.gpt-5.6-sol``)
    is read through the candidate keys ``get_model_info`` resolves it with, an entry
    keyed with the region outranking the region-free one. A bare name the map does not
    key has no such candidates, so it costs no provider lookup. Entries for the openai
    provider are left to the caller's api_base check, so an OpenAI-compatible
    third-party host is still not assumed to speak the dialect. A bare deployment name
    another provider serves (``gpt-6-astra`` on azure_ai) may collide with the openai
    row of the same name, so an exact entry only speaks for a deployment when it is
    keyed for that deployment's provider.
    """
    cost_map: Final = _live_cost_map_unless(model_cost)
    exact_entry: Final = cost_map.get(model)
    exact_provider: Final = exact_entry.get("litellm_provider") if isinstance(exact_entry, Mapping) else None
    if custom_llm_provider is None and (exact_provider == "openai" or ("/" not in model and exact_provider is None)):
        return None
    provider: Final = custom_llm_provider or resolve_provider(model)
    if provider is None or provider == "openai":
        return None
    if isinstance(exact_entry, Mapping) and exact_provider == provider:
        return _hosted_entry_flag(exact_entry, lambda: provider)
    entries: Final = (cost_map.get(candidate) for candidate in _provider_cost_map_keys(model, provider))
    flags: Final = (_hosted_entry_flag(entry, lambda: provider) for entry in entries if isinstance(entry, Mapping))
    return next((flag for flag in flags if flag is not None), None)


def _provider_cost_map_keys(model: str, provider: str) -> tuple[str, ...]:
    from litellm.utils import get_potential_model_names

    names: Final = get_potential_model_names(model, provider)
    return (
        names["combined_model_name"],
        names["region_free_combined_model_name"],
        names["split_model"],
        names["combined_stripped_model_name"],
        names["stripped_model_name"],
        names["provider_prefixed_model_name"],
    )


def _cost_map_lists_model_for_provider(model: str, provider: str, model_cost: CostMap) -> bool:
    entries: Final = (model_cost.get(key) for key in (model, *_provider_cost_map_keys(model, provider)))
    return any(isinstance(entry, Mapping) and entry.get("litellm_provider") == provider for entry in entries)


_PROVIDERS_READING_THE_FLAG_AS_CACHE_POINT: Final = frozenset(("bedrock", "bedrock_converse"))
_PROVIDERS_HOSTING_OPENAIS_API: Final = frozenset(("azure", "azure_ai", "bedrock_mantle"))


def _declared_hosted_flag(
    declared: bool, model: str, provider: str | None, model_cost: CostMap, deployment_provider: object
) -> bool | None:
    """
    A deployment's own ``supports_openai_prompt_cache_breakpoint`` picks OpenAI's breakpoint only where the
    request goes out OpenAI-shaped. Bedrock decides Converse ``cachePoint`` blocks on every route, and a
    provider building Anthropic messages takes ``cache_control``, so both keep the Anthropic mark. A
    gateway or self-hosted server (OpenRouter, a LiteLLM proxy, vLLM) may pass the request on to Anthropic, so there the flag only picks OpenAI's breakpoint for a model the cost
    map, or the deployment's own ``litellm_provider``, lists under that provider.
    """
    if provider is None or provider == "openai":
        return None
    return (
        declared
        and provider not in _PROVIDERS_READING_THE_FLAG_AS_CACHE_POINT
        and (
            provider in _PROVIDERS_HOSTING_OPENAIS_API
            or deployment_provider == provider
            or _cost_map_lists_model_for_provider(model, provider, model_cost)
        )
        and _sends_openai_shaped_chat(model, provider)
    )


@lru_cache(maxsize=512)
def _sends_openai_shaped_chat(model: str, custom_llm_provider: str) -> bool:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
    from litellm.llms.azure.chat.gpt_transformation import AzureOpenAIConfig
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
    from litellm.llms.openai.openai import OpenAIConfig
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    try:
        served_model, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider)
        chat_config: Final = ProviderConfigManager.get_provider_chat_config(
            model=served_model, provider=LlmProviders(provider)
        )
    except (BadRequestError, ValueError):
        return False
    return isinstance(chat_config, (OpenAIGPTConfig, OpenAIConfig, AzureOpenAIConfig))


def targets_openai_api(api_base: object) -> bool:
    import litellm

    resolved: Final = next(
        (value for value in (api_base, litellm.api_base, *map(os.getenv, OPENAI_API_BASE_ENV_VARS)) if value),
        None,
    )
    if not isinstance(resolved, str):
        return True
    host: Final = urlparse(resolved).hostname
    return host is not None and (host == OPENAI_API_HOST or host.endswith(f".{OPENAI_API_HOST}"))


def _carries_cache_breakpoint(block: object) -> bool:
    return any(_attribute_or_key(block, key) is not None for key in CACHE_BREAKPOINT_KEYS)


def _carries_cache_control(block: object) -> bool:
    return _attribute_or_key(block, "cache_control") is not None


def _attribute_or_key(value: object, key: str) -> object | None:
    if hasattr(value, key):
        return _ATTRIBUTE_VALUE.validate_python(getattr(value, key))
    if isinstance(value, Mapping):
        return value.get(key)
    return None


def _as_object_list(value: object | None) -> list[object] | None:
    if not isinstance(value, list):
        return None
    return _validated_object_list(value)


def _server_tool_call_id(tool_call: object) -> str | None:
    tool_call_id: Final = _attribute_or_key(tool_call, "id")
    if isinstance(tool_call_id, str) and tool_call_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX):
        return tool_call_id
    return None


def _tool_call_carries_cache_breakpoint(tool_call: object, client_tool_call_ids: Container[str]) -> bool:
    if _attribute_or_key(tool_call, "cache_control") is None:
        return False
    server_tool_call_id: Final = _server_tool_call_id(tool_call)
    return server_tool_call_id is None or server_tool_call_id in client_tool_call_ids


def _server_tool_call_ids_without_a_kept_result(message: object) -> Iterator[str]:
    provider_specific_fields: Final = _attribute_or_key(message, "provider_specific_fields")
    tool_calls: Final = _as_object_list(_attribute_or_key(message, "tool_calls")) or ()
    return (
        tool_call_id
        for tool_call in tool_calls
        if (tool_call_id := _server_tool_call_id(tool_call)) is not None
        and not tool_call_is_rebuilt_as_server_tool_use(tool_call_id, provider_specific_fields)
    )


def _client_tool_call_ids_when_a_server_tool_call_is_marked(
    messages: Sequence[object], model: str | None = None, custom_llm_provider: str | None = None
) -> frozenset[str]:
    if not _marks_a_server_tool_call(messages):
        return frozenset()
    if model is not None and not _builds_anthropic_messages(model, custom_llm_provider):
        server_calls_sent_as_client_calls: Final = itertools.chain.from_iterable(
            map(_server_tool_call_ids_without_a_kept_result, messages)
        )
        return tool_call_ids_answered_in(messages) | frozenset(server_calls_sent_as_client_calls)
    return tool_call_ids_answered_by_client(messages, _keeps_mid_conversation_system(model, custom_llm_provider))


def _marks_a_server_tool_call(messages: Sequence[object]) -> bool:
    tool_calls: Final = itertools.chain.from_iterable(
        _as_object_list(_attribute_or_key(message, "tool_calls")) or () for message in messages
    )
    return any(_is_marked_server_tool_call(tool_call) for tool_call in tool_calls)


def _served_chat_config(model: str, custom_llm_provider: str | None) -> tuple[str, object] | None:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    try:
        served_model, provider, _, _ = get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
        return served_model, ProviderConfigManager.get_provider_chat_config(
            model=served_model, provider=LlmProviders(provider)
        )
    except (BadRequestError, ValueError):
        return None


def _builds_anthropic_messages(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_authenticating_provider
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig

    if declared_authenticating_provider(model, custom_llm_provider) is not None:
        return False
    match _served_chat_config(model, custom_llm_provider):
        case None:
            return True
        case (_, chat_config):
            return isinstance(chat_config, AnthropicConfig) and not isinstance(chat_config, OpenAIGPTConfig)


def _translates_prompt_cache_breakpoint(
    model: str, custom_llm_provider: str | None, declared_base_models: tuple[str, ...]
) -> bool:
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_authenticating_provider
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig

    if (custom_llm_provider or _served_provider_for_model(model)) == "bedrock":
        return True
    if declared_authenticating_provider(model, custom_llm_provider) is not None:
        return False
    match _served_chat_config(model, custom_llm_provider):
        case None:
            return True
        case (served_model, OpenAIGPTConfig() as chat_config):
            return chat_config.translates_prompt_cache_breakpoint_to_cache_control(
                served_model, MappingProxyType({"base_model": declared_base_models[0]} if declared_base_models else {})
            )
        case (_, chat_config):
            return isinstance(chat_config, AnthropicConfig)


def _serves_gemini(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_authenticating_provider, get_llm_provider
    from litellm.llms.vertex_ai.common_utils import uses_vertex_gemini_api
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    declared: Final = declared_authenticating_provider(model, custom_llm_provider)
    if declared is not None:
        return _names_gemini_off_the_cost_map(model, model.removeprefix(f"{declared}/"), declared)
    try:
        served_model, provider, _, _ = get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
        chat_config: Final = ProviderConfigManager.get_provider_chat_config(
            model=served_model, provider=LlmProviders(provider)
        )
    except (BadRequestError, ValueError):
        return "gemini" in model.lower()
    if provider in (LlmProviders.VERTEX_AI.value, LlmProviders.VERTEX_AI_BETA.value):
        return uses_vertex_gemini_api(served_model)
    return isinstance(chat_config, VertexGeminiConfig) or _names_gemini_off_the_cost_map(model, served_model, provider)


def _names_gemini_off_the_cost_map(model: str, served_model: str, provider: str) -> bool:
    return "gemini" in model.lower() and not _cost_map_lists_model_for_provider(
        served_model, provider, routed_cost_map()
    )


def _serves_gemini_or_names_a_gemini_base_model(
    model: str, custom_llm_provider: str | None, declared_base_models: tuple[str, ...]
) -> bool:
    return _serves_gemini(model, custom_llm_provider) or any(
        _serves_gemini(base_model, None) for base_model in declared_base_models
    )


def _custom_llm_provider(non_default_params: Mapping[str, object], point: Mapping[str, object]) -> str | None:
    provider: Final = non_default_params.get("custom_llm_provider") or point.get(CUSTOM_LLM_PROVIDER_STAMP)
    return provider if isinstance(provider, str) else None


def _declared_base_models(non_default_params: Mapping[str, object], point: Mapping[str, object]) -> tuple[str, ...]:
    stamped: Final = point.get(BASE_MODEL_STAMP)
    return _DeclaredBaseModels.model_validate(non_default_params).names() or (
        (stamped,) if isinstance(stamped, str) else ()
    )


def _keeps_mid_conversation_system(model: str | None, custom_llm_provider: str | None) -> bool:
    if model is None:
        return True
    from litellm.utils import supports_mid_conversation_system

    if supports_mid_conversation_system(model=model, custom_llm_provider=custom_llm_provider):
        return True
    return _model_info_flags_mid_conversation_system(model, custom_llm_provider)


def _model_info_flags_mid_conversation_system(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.utils import get_model_info

    try:
        model_info: Final = get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:
        return False
    return model_info.get("supports_mid_conversation_system") is True


def _is_marked_server_tool_call(tool_call: object) -> bool:
    return _server_tool_call_id(tool_call) is not None and _attribute_or_key(tool_call, "cache_control") is not None


def _tool_carries_cache_breakpoint(tool: object) -> bool:
    return _carries_cache_breakpoint(tool) or (
        isinstance(tool, dict) and _carries_cache_breakpoint(tool.get("function"))
    )


def _chat_transform_drops_tool_cache_control(tool: object) -> bool:
    return isinstance(tool, dict) and tool.get("type") in ANTHROPIC_TOOL_SEARCH_TOOL_TYPES


def _accepts_prompt_cache_breakpoint(block: object) -> bool:
    return isinstance(block, dict) and block.get("type") in OPENAI_PROMPT_CACHE_BREAKPOINT_BLOCK_TYPES


def _carries_prompt_cache_breakpoint(block: object) -> bool:
    return _accepts_prompt_cache_breakpoint(block) and _attribute_or_key(block, "prompt_cache_breakpoint") is not None


def _may_carry_prompt_cache_breakpoint(message: Mapping[str, object]) -> bool:
    return message.get("role") != "assistant"


def _tool_result_carries_prompt_cache_breakpoint(message: Mapping[str, object]) -> bool:
    return message.get("role") == "tool" and any(
        _carries_prompt_cache_breakpoint(part) for part in _as_object_list(message.get("content")) or ()
    )


def _part_without_prompt_cache_breakpoint(part: object) -> object:
    if not _carries_prompt_cache_breakpoint(part):
        return part
    return {
        key: value
        for key, value in _CONTENT_PART_ADAPTER.validate_python(part).items()
        if key != "prompt_cache_breakpoint"
    }


def _tool_result_without_prompt_cache_breakpoints(message: AllMessageValues) -> AllMessageValues:
    if not _tool_result_carries_prompt_cache_breakpoint(message):
        return message
    parts: Final = _as_object_list(_attribute_or_key(message, "content")) or []
    return cast(  # cast-ok: the same tool message with its part marks removed
        AllMessageValues, {**message, "content": [_part_without_prompt_cache_breakpoint(part) for part in parts]}
    )


def _created_cache_control(original: object, translated: object) -> bool:
    return (
        _attribute_or_key(original, "cache_control") is None
        and _attribute_or_key(translated, "cache_control") is not None
    )


def _created_cache_controls(original: object, translated: object) -> tuple[bool, ...]:
    if translated is original:
        return ()
    original_parts: Final = _as_object_list(_attribute_or_key(original, "content")) or []
    translated_parts: Final = _as_object_list(_attribute_or_key(translated, "content")) or []
    return tuple(_created_cache_control(before, after) for before, after in zip(original_parts, translated_parts))


def _part_without_cache_control(part: object) -> object:
    return {key: value for key, value in _CONTENT_PART_ADAPTER.validate_python(part).items() if key != "cache_control"}


def _message_dropping_created_cache_controls_between(
    message: AllMessageValues, created: Sequence[bool], marks_before: int, first_dropped: int, first_kept_after: int
) -> AllMessageValues:
    if not any(created):
        return message
    parts: Final = _as_object_list(_attribute_or_key(message, "content")) or []
    ordinals: Final = itertools.accumulate((int(flag) for flag in created), initial=marks_before)
    return cast(  # cast-ok: the same message with its middle translated marks removed
        AllMessageValues,
        {
            **message,
            "content": [
                _part_without_cache_control(part)
                if is_created and first_dropped <= ordinal < first_kept_after
                else part
                for part, is_created, ordinal in zip(parts, created, ordinals)
            ],
        },
    )


def _points_with_their_target_roles(
    points: Sequence[CacheControlMessageInjectionPoint], covers_developer: bool
) -> tuple[tuple[CacheControlMessageInjectionPoint, str | None], ...]:
    """A developer message is the system prompt in the OpenAI shapes, so a ``role: system`` point
    covers it too, but only with the breakpoints left after every configured point is placed. Gemini
    is left out, since a mark there opens a context cache that bills storage by the hour."""
    developer_points: Final = (
        tuple((point, "developer") for point in points if point.get("role") == "system" and point.get("index") is None)
        if covers_developer
        else ()
    )
    return (*((point, point.get("role")) for point in points), *developer_points)


# Set by a caller whose message list is not the one that goes upstream -- today the
# Responses API layer, whose `instructions` only becomes a system message further down.
# Tells this hook to hand role-targeted points to the pass holding the final messages
# rather than spending them on a list that is still missing some of their targets.
CARRY_UNMATCHED_MESSAGE_POINTS: Final = "_litellm_carry_unmatched_cache_control_points"

EXTERNAL_BREAKPOINTS_STAMP: Final = "_litellm_external_breakpoints"
OUTSIDE_MESSAGES_TTLS_STAMP: Final = "_litellm_outside_messages_cache_control_ttls"
CUSTOM_LLM_PROVIDER_STAMP: Final = "_litellm_custom_llm_provider"
BASE_MODEL_STAMP: Final = "_litellm_base_model"
PROMPT_CACHING_STAMP: Final = "_litellm_caches_prompts"


def _accepts_cache_control(part: object) -> bool:
    match part:
        case {"type": "thinking" | "redacted_thinking"}:
            return False
        case dict():
            return True
        case _:
            return False


def _last_index_accepting_cache_control(parts: Sequence[object]) -> int | None:
    return next((index for index in reversed(range(len(parts))) if _accepts_cache_control(parts[index])), None)


def _offers_a_cache_slot(message: Mapping[str, object], openai_dialect: bool) -> bool:
    if openai_dialect and not _may_carry_prompt_cache_breakpoint(message):
        return False
    content: Final = message.get("content")
    if isinstance(content, str):
        return True
    parts: Final = _as_object_list(content)
    accepts_part: Final = _accepts_prompt_cache_breakpoint if openai_dialect else _accepts_cache_control
    return parts is not None and any(map(accepts_part, parts))


class AnthropicCacheControlHook(CustomPromptManagement):
    @staticmethod
    def _request_value(request_kwargs: object, key: str) -> object:
        request_mapping: Final = _validated_object_mapping(request_kwargs)
        if request_mapping is None:
            return None
        return request_mapping.get(key)

    @staticmethod
    def _request_user_agent(request_kwargs: object) -> str | None:
        proxy_server_request: Final = AnthropicCacheControlHook._request_value(request_kwargs, "proxy_server_request")
        proxy_server_request_mapping: Final = _validated_object_mapping(proxy_server_request)
        if proxy_server_request_mapping is None:
            return None
        headers: Final = proxy_server_request_mapping.get("headers")
        headers_mapping: Final = _validated_object_mapping(headers)
        if headers_mapping is None:
            return None
        user_agent: Final = next(
            (value for key, value in headers_mapping.items() if isinstance(key, str) and key.lower() == "user-agent"),
            None,
        )
        return user_agent if isinstance(user_agent, str) else None

    @staticmethod
    def _request_system(request_kwargs: object) -> str | list[object] | None:
        system: Final = AnthropicCacheControlHook._request_value(request_kwargs, "system")
        if isinstance(system, str):
            return system
        return _validated_object_list(system)

    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        """
        Apply cache control directives based on specified injection points.

        Returns:
        - model: str - the model to use
        - messages: List[AllMessageValues] - messages with applied cache controls
        - non_default_params: dict - params with any global cache controls
        """
        # Extract cache control injection points
        carry_unmatched: Final = bool(non_default_params.pop(CARRY_UNMATCHED_MESSAGE_POINTS, False))
        injection_points: Final = configured_injection_points(
            non_default_params.pop("cache_control_injection_points", None)
        )
        if not injection_points:
            return model, messages, non_default_params

        message_dicts: Final = [_message_dict(message) for message in messages]
        message_points: Final = tuple(
            cast(CacheControlMessageInjectionPoint, point)
            for point in injection_points
            if point.get("location") == "message"
        )
        remaining_points: Final = tuple(point for point in injection_points if point.get("location") != "message")

        request_params: Final = cast(Mapping[str, object], non_default_params)  # cast-ok: base hook's bare dict
        custom_llm_provider: Final = _custom_llm_provider(request_params, injection_points[0])
        stamped_dialect: Final = injection_points[0].get("_litellm_openai_dialect")
        model_info: Final = routed_model_info(request_params.get("model_info"))
        openai_dialect: Final = (
            stamped_dialect
            if isinstance(stamped_dialect, bool)
            else AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
                model,
                custom_llm_provider,
                request_params.get("api_base") or request_params.get("base_url"),
                request_params.get("prompt_cache_options"),
                model_info,
            )
        )
        processed_messages = copy.deepcopy(
            [without_prompt_cache_breakpoints(message) for message in message_dicts]
            if not openai_dialect
            and message_points
            and _translates_prompt_cache_breakpoint(
                model, custom_llm_provider, _declared_base_models(request_params, injection_points[0])
            )
            else message_dicts
        )
        # A provisional message list defers every role-targeted point to the pass holding
        # the final one: a role with no message here may have one there, and settling all
        # of them in one pass is what lets config order decide the shared breakpoint
        # budget. An ordinal names a different message once a later layer builds its own
        # list, so it is placed here or not at all.
        carried_message_points: Final[Sequence[CacheControlMessageInjectionPoint]] = (
            tuple(point for point in message_points if point.get("index") is None) if carry_unmatched else ()
        )
        applied_message_points: Final[Sequence[CacheControlMessageInjectionPoint]] = (
            tuple(point for point in message_points if point.get("index") is not None)
            if carry_unmatched
            else tuple(message_points)
        )
        stamped_external: Final = injection_points[0].get(EXTERNAL_BREAKPOINTS_STAMP)
        external_breakpoints: Final = stamped_external if isinstance(stamped_external, int) else 0
        reserved_blocks: Final = AnthropicCacheControlHook._blocks_reserved_outside_messages(
            remaining_points, external_breakpoints, openai_dialect
        )
        answered_tool_ids: Final = _client_tool_call_ids_when_a_server_tool_call_is_marked(
            processed_messages, model, custom_llm_provider
        )
        breakpoints_before: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(
            processed_messages, answered_tool_ids=answered_tool_ids
        )
        processed_messages = self._apply_message_injections(
            points=applied_message_points,
            messages=processed_messages,
            max_blocks=MAX_CACHE_CONTROL_BLOCKS - reserved_blocks,
            openai_dialect=openai_dialect,
            answered_tool_ids=answered_tool_ids,
            covers_developer=injection_points[0].get(PROMPT_CACHING_STAMP) is not False
            and not _serves_gemini_or_names_a_gemini_base_model(
                model, custom_llm_provider, _declared_base_models(request_params, injection_points[0])
            ),
            outside_ttls=(
                *(_validated_object_list(injection_points[0].get(OUTSIDE_MESSAGES_TTLS_STAMP)) or ()),
                *tool_config_point_ttls(remaining_points),
            ),
        )
        if (
            openai_dialect
            and AnthropicCacheControlHook.count_request_cache_breakpoints(
                processed_messages, answered_tool_ids=answered_tool_ids
            )
            > breakpoints_before
            and non_default_params.get("prompt_cache_options") is None
        ):
            non_default_params["prompt_cache_options"] = PromptCacheOptions(mode="implicit")

        # Points this pass did not place: non-message ones for the provider transform, and
        # the deferred role-targeted ones. Deferring is what reaches the Responses API's
        # `instructions`, which is only a system message once the bridge builds one. A later
        # pass re-applies them safely: a target that already carries a mark is skipped and
        # the census counts every mark on the wire, litellm's own included.
        carried_points: Final[Sequence[CacheControlInjectionPoint]] = (
            *AnthropicCacheControlHook._points_with_a_slot_left(
                remaining_points,
                AnthropicCacheControlHook.count_request_cache_breakpoints(
                    processed_messages, answered_tool_ids=answered_tool_ids
                )
                + external_breakpoints,
                openai_dialect,
            ),
            *carried_message_points,
        )
        if carried_points:
            non_default_params["cache_control_injection_points"] = list(carried_points)

        return model, processed_messages, non_default_params

    @staticmethod
    def targets_openai_prompt_cache_breakpoint(
        model: str | None,
        custom_llm_provider: str | None,
        api_base: object = None,
        prompt_cache_options: object = None,
        model_info: Mapping[str, object] | None = None,
    ) -> bool:
        if model is None:
            return False
        declared: Final = declared_prompt_cache_breakpoint(model_info)
        hosted_flag: Final = (
            _hosted_openai_dialect_flag(
                model,
                custom_llm_provider,
                lambda name: AnthropicCacheControlHook._resolve_provider(name, api_base),
                _catalog_unless_unrouted(model_info),
            )
            if declared is None
            else _declared_hosted_flag(
                declared,
                model,
                custom_llm_provider or AnthropicCacheControlHook._resolve_provider(model, api_base),
                routed_cost_map(),
                None if model_info is None else model_info.get("litellm_provider"),
            )
        )
        if hosted_flag is not None:
            return hosted_flag and not _translates_prompt_cache_breakpoint(model, custom_llm_provider, ())
        if not supports_openai_prompt_cache_breakpoint(model, model_info=model_info):
            return False
        if (custom_llm_provider or AnthropicCacheControlHook._resolve_provider(model)) != "openai":
            return False
        return prompt_cache_options is not None or targets_openai_api(api_base)

    @staticmethod
    def _resolve_provider(model: str, api_base: object = None) -> str | None:
        return _served_provider_for_model(model, api_base)

    @staticmethod
    def count_request_cache_breakpoints(
        messages: Iterable[object], system: object = None, answered_tool_ids: frozenset[str] | None = None
    ) -> int:
        system_blocks: Final = (
            sum(1 for block in system if _carries_cache_breakpoint(block)) if isinstance(system, list) else 0
        )
        message_list: Final = tuple(messages)
        client_answers: Final = (
            _client_tool_call_ids_when_a_server_tool_call_is_marked(message_list)
            if answered_tool_ids is None
            else answered_tool_ids
        )
        return system_blocks + sum(
            AnthropicCacheControlHook._count_cache_control_blocks(msg, client_answers) for msg in message_list
        )

    @staticmethod
    def count_external_cache_breakpoints(
        tools: Iterable[object] | None, cache_control: object = None, request_kwargs: object = None
    ) -> int:
        """Client breakpoints outside messages and system that the provider cap still counts.

        A tool carries its mark at the top level (Anthropic shape) or under ``function``
        (OpenAI shape). A top-level ``cache_control`` is Anthropic's automatic caching,
        which places one breakpoint of its own on top of the explicit ones. The
        ``extra_body`` envelope of ``request_kwargs`` is merged over the request on the
        wire, so a ``tools`` or ``cache_control`` it carries replaces the direct value
        and is counted in its place. Callers pass only the tools whose mark reaches the
        provider on their path.
        """
        extra_body: Final = (
            _validated_object_mapping(AnthropicCacheControlHook._request_value(request_kwargs, "extra_body")) or {}
        )
        wire_cache_control: Final = extra_body.get("cache_control", cache_control)
        wire_tools: Final = _validated_object_list(extra_body["tools"]) if "tools" in extra_body else tools
        tool_blocks: Final = sum(1 for tool in wire_tools or () if _tool_carries_cache_breakpoint(tool))
        envelope_blocks: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(
            _validated_object_list(extra_body.get("messages")) or (), extra_body.get("system")
        )
        return int(wire_cache_control is not None) + tool_blocks + envelope_blocks

    @staticmethod
    def tools_keeping_cache_control_on_chat(tools: object) -> tuple[object, ...]:
        return tuple(
            tool for tool in _as_object_list(tools) or () if not _chat_transform_drops_tool_cache_control(tool)
        )

    @staticmethod
    def count_chat_external_cache_breakpoints(optional_params: object) -> int:
        params: Final = _validated_object_mapping(optional_params) or {}
        return AnthropicCacheControlHook.count_external_cache_breakpoints(
            _as_object_list(params.get("tools")), params.get("cache_control")
        )

    @staticmethod
    def count_external_cache_breakpoints_on_messages_route(
        tools: Iterable[object] | None, cache_control: object, request_kwargs: object
    ) -> int:
        """The /v1/messages census before the route splits.

        The native messages transforms drop the ``extra_body`` envelope while the
        chat bridge merges it, so the cap reserves for whichever census is larger
        rather than letting an envelope that unmarks a direct tool free a slot the
        provider still counts.
        """
        return max(
            AnthropicCacheControlHook.count_external_cache_breakpoints(tools, cache_control),
            AnthropicCacheControlHook.count_external_cache_breakpoints(tools, cache_control, request_kwargs),
        )

    @staticmethod
    def _blocks_reserved_outside_messages(
        remaining_points: Sequence[CacheControlInjectionPoint], external_breakpoints: int, openai_dialect: bool
    ) -> int:
        """Slots of the provider cap that the message census cannot see.

        The client's breakpoints on tools and its automatic top-level ``cache_control``
        are already on the wire, and a ``tool_config`` point becomes one more cachePoint
        in the Bedrock converse transform. OpenAI's cap counts only its own block markers.
        """
        if openai_dialect:
            return 0
        tool_config_blocks: Final = 1 if any(p.get("location") == "tool_config" for p in remaining_points) else 0
        return external_breakpoints + tool_config_blocks

    @staticmethod
    def _points_with_a_slot_left(
        remaining_points: Sequence[CacheControlInjectionPoint], breakpoints_on_wire: int, openai_dialect: bool
    ) -> tuple[CacheControlInjectionPoint, ...]:
        """A ``tool_config`` point becomes a cachePoint the Bedrock converse transform never
        counts against the cap, so it is forwarded only while the wire still has a slot."""
        if openai_dialect or breakpoints_on_wire < MAX_CACHE_CONTROL_BLOCKS:
            return tuple(remaining_points)
        return tuple(point for point in remaining_points if point.get("location") != "tool_config")

    @staticmethod
    def _apply_message_injections(
        points: Sequence[CacheControlMessageInjectionPoint],
        messages: list[AllMessageValues],
        max_blocks: int,
        openai_dialect: bool = False,
        answered_tool_ids: frozenset[str] | None = None,
        covers_developer: bool = True,
        outside_ttls: Sequence[object] = (),
    ) -> list[AllMessageValues]:
        """Apply message-level cache control injection points in order.

        Anthropic allows at most ``MAX_CACHE_CONTROL_BLOCKS`` cache_control
        breakpoints per request. Client-supplied breakpoints count toward that
        limit, so we never inject onto a message that already carries
        cache_control (preserving the client's TTL) and we stop injecting once
        ``max_blocks`` is reached. Injection points are honored in config order,
        so earlier points win when slots are scarce.
        """
        client_answers: Final = (
            _client_tool_call_ids_when_a_server_tool_call_is_marked(messages)
            if answered_tool_ids is None
            else answered_tool_ids
        )
        used_blocks = AnthropicCacheControlHook.count_request_cache_breakpoints(
            messages, answered_tool_ids=client_answers
        )

        limit_reached = False
        for point, targeted_role in _points_with_their_target_roles(
            points, covers_developer and any(message["role"] == "developer" for message in messages)
        ):
            if used_blocks >= max_blocks:
                limit_reached = True
                break

            control: ChatCompletionCachedContent = point.get("control", None) or ChatCompletionCachedContent(
                type="ephemeral"
            )

            for target_index in AnthropicCacheControlHook._resolve_target_indices(
                point=point, messages=messages, targeted_role=targeted_role
            ):
                if used_blocks >= max_blocks:
                    limit_reached = True
                    break

                if AnthropicCacheControlHook._message_has_cache_control(messages[target_index], client_answers):
                    # Client already marked this message; don't overwrite it.
                    continue

                if targeted_role == "developer" and not _offers_a_cache_slot(messages[target_index], openai_dialect):
                    continue

                if targeted_role == "developer" and not keeps_one_ttl_within_the_cap(
                    (*messages_cache_control_ttls(messages), *outside_ttls, _cache_control_ttl(control))
                ):
                    break

                messages[target_index] = AnthropicCacheControlHook._safe_insert_cache_control_in_message(
                    messages[target_index], control, openai_dialect
                )
                if AnthropicCacheControlHook._message_has_cache_control(messages[target_index], client_answers):
                    used_blocks += 1

            if limit_reached:
                break

        if limit_reached:
            verbose_logger.warning(
                "AnthropicCacheControlHook: Reached the provider limit of %s cache breakpoints. Skipping further injection.",
                MAX_CACHE_CONTROL_BLOCKS,
            )

        return messages

    @staticmethod
    def _resolve_target_indices(
        point: CacheControlMessageInjectionPoint, messages: list[AllMessageValues], targeted_role: str | None
    ) -> list[int]:
        """Resolve which message indices an injection point targets."""
        _targetted_index: Final[int | str | None] = point.get("index", None)
        targetted_index: int | None = None
        if isinstance(_targetted_index, str):
            try:
                targetted_index = int(_targetted_index)
            except ValueError:
                pass
        else:
            targetted_index = _targetted_index

        # Case 1: Target by specific index
        if targetted_index is not None:
            original_index: Final = targetted_index
            if targetted_index < 0:
                targetted_index += len(messages)

            if 0 <= targetted_index < len(messages):
                return [targetted_index]

            verbose_logger.warning(
                "AnthropicCacheControlHook: Provided index %s is out of bounds for message list of length %s. Targeted index was %s. Skipping cache control injection for this point.",
                original_index,
                len(messages),
                targetted_index,
            )
            return []

        # Case 2: Target by role
        if targeted_role is not None:
            return [idx for idx, msg in enumerate(messages) if msg.get("role") == targeted_role]

        return []

    @staticmethod
    def _count_cache_control_blocks(message: object, answered_tool_ids: Container[str] = frozenset()) -> int:
        message_count: Final = 1 if _carries_cache_breakpoint(message) else 0
        content: Final = _as_object_list(_attribute_or_key(message, "content"))
        content_count: Final = sum(1 for block in content if _carries_cache_breakpoint(block)) if content else 0
        tool_calls: Final = _as_object_list(_attribute_or_key(message, "tool_calls"))
        tool_call_count: Final = (
            sum(1 for tool_call in tool_calls if _tool_call_carries_cache_breakpoint(tool_call, answered_tool_ids))
            if tool_calls
            else 0
        )
        return message_count + content_count + tool_call_count

    @staticmethod
    def count_converse_cache_points(message: AllMessageValues) -> int:
        content: Final = _as_object_list(_attribute_or_key(message, "content"))
        tool_calls: Final = _as_object_list(_attribute_or_key(message, "tool_calls")) or []
        marked_parts: Final = sum(1 for block in content or () if _carries_cache_control(block))
        marked_tool_calls: Final = sum(1 for tool_call in tool_calls if _carries_cache_control(tool_call))
        if message.get("role") == "tool":
            return int(_carries_cache_control(message) or marked_parts > 0)
        return (int(_carries_cache_control(message)) if content is None else marked_parts) + marked_tool_calls

    @staticmethod
    def _message_has_cache_control(message: AllMessageValues, answered_tool_ids: Container[str]) -> bool:
        """Return True if the message already carries any cache_control."""
        return AnthropicCacheControlHook._count_cache_control_blocks(message, answered_tool_ids) > 0

    @staticmethod
    def _safe_insert_cache_control_in_message(
        message: AllMessageValues, control: ChatCompletionCachedContent, openai_dialect: bool = False
    ) -> AllMessageValues:
        """
        Safe way to insert cache control in a message

        OpenAI Message content can be either:
            - string
            - list of objects

        This method handles inserting cache control in both cases.
        Per Anthropic's API specification, when using multiple content blocks,
        only the last content block can have cache_control.
        """
        if openai_dialect:
            return AnthropicCacheControlHook._insert_prompt_cache_breakpoint_in_message(message)

        message_content: Final = message.get("content", None)

        # 1. if string, insert cache control in the message
        if isinstance(message_content, str):
            message["cache_control"] = control
        # 2. list of objects - only apply to the last item Claude accepts a breakpoint on
        elif isinstance(message_content, list):
            markable_index: Final = _last_index_accepting_cache_control(message_content)
            if markable_index is not None:
                message_content[markable_index]["cache_control"] = control  # pyright: ignore[reportGeneralTypeIssues]  # loose runtime dict
        return message

    @staticmethod
    def cache_control_as_prompt_cache_breakpoints(message: AllMessageValues) -> AllMessageValues:
        """Every Anthropic ``cache_control`` on the message or its parts moved to OpenAI's ``prompt_cache_breakpoint``,
        placed where the injection hook would put one. Marks with no OpenAI slot are left for the caller to strip."""
        fields: Final[Mapping[str, object]] = dict(message)
        if not _may_carry_prompt_cache_breakpoint(fields):
            return message
        parts: Final = _validated_object_list(fields.get("content"))
        renamed: Final = (
            message
            if parts is None
            else cast(  # cast-ok: the same message with its part marks renamed
                AllMessageValues,
                {
                    **fields,
                    "content": [_part_with_cache_control_renamed(part) for part in parts],
                },
            )
        )
        if fields.get("cache_control") is None:
            return renamed
        return AnthropicCacheControlHook._insert_prompt_cache_breakpoint_in_message(renamed)

    @staticmethod
    def prompt_cache_breakpoints_as_cache_control(message: AllMessageValues, drop_params: bool) -> AllMessageValues:
        """Every OpenAI ``prompt_cache_breakpoint`` on a part OpenAI accepts one on moved to Anthropic's
        ``cache_control``. Marks with no OpenAI slot are left for the caller to strip."""
        if not _may_carry_prompt_cache_breakpoint(message):
            return message
        parts: Final = _as_object_list(_attribute_or_key(message, "content"))
        if parts is None or not any(_carries_prompt_cache_breakpoint(part) for part in parts):
            return message
        return cast(  # cast-ok: the same message with its part marks renamed
            AllMessageValues,
            {**message, "content": [_part_with_prompt_cache_breakpoint_renamed(part, drop_params) for part in parts]},
        )

    @staticmethod
    def prompt_cache_breakpoints_dropped_from_tool_results(
        messages: Sequence[AllMessageValues], drop_params: bool, model: str
    ) -> tuple[AllMessageValues, ...]:
        if not any(_tool_result_carries_prompt_cache_breakpoint(message) for message in messages):
            return tuple(messages)
        if not drop_params:
            raise UnsupportedParamsError(
                message=(
                    f"{model} takes no cache breakpoint on a tool result, so prompt_cache_breakpoint on a tool "
                    f"message has no equivalent. Remove it, or {PROMPT_CACHE_BREAKPOINT_DROP_PARAMS_HINT} to drop it."
                ),
                status_code=400,
            )
        verbose_logger.debug("Dropping prompt_cache_breakpoint from tool results for %s under drop_params", model)
        return tuple(_tool_result_without_prompt_cache_breakpoints(message) for message in messages)

    @staticmethod
    def prompt_cache_breakpoints_as_capped_cache_control(
        messages: Sequence[AllMessageValues],
        drop_params: bool,
        sent_breakpoints: Callable[[AllMessageValues], int],
        external_breakpoints: Callable[[], int],
    ) -> tuple[AllMessageValues, ...]:
        """``prompt_cache_breakpoints_as_cache_control`` over the whole request, held to the provider's
        breakpoint cap, counting each message by the breakpoints ``sent_breakpoints`` says its provider sends.
        Under ``drop_params`` the first and last translated marks fill the slots the client's own
        ``cache_control`` marks leave, the first half taking the odd slot, so the stable prefix and the newest
        turns stay cached, and without it a request over the cap is rejected."""
        translated: Final = tuple(
            AnthropicCacheControlHook.prompt_cache_breakpoints_as_cache_control(message, drop_params)
            for message in messages
        )
        if all(after is before for before, after in zip(messages, translated)):
            return translated
        created: Final = tuple(_created_cache_controls(before, after) for before, after in zip(messages, translated))
        created_marks: Final = sum(sum(flags) for flags in created)
        if created_marks == 0:
            return translated
        external: Final = external_breakpoints()
        breakpoints: Final = sum(map(sent_breakpoints, translated)) + external
        excess: Final = breakpoints - MAX_CACHE_CONTROL_BLOCKS
        if excess <= 0:
            return translated
        if not drop_params:
            raise UnsupportedParamsError(
                message=(
                    f"This model takes at most {MAX_CACHE_CONTROL_BLOCKS} cache breakpoints per request, and this "
                    f"request has {breakpoints} once its prompt_cache_breakpoint marks are translated. Remove {excess} "
                    f"of them, or {PROMPT_CACHE_BREAKPOINT_DROP_PARAMS_HINT} to keep the first and last of them."
                ),
                status_code=400,
            )
        verbose_logger.debug("Dropping the middle prompt_cache_breakpoint marks past the cap under drop_params")
        marks_before: Final = tuple(itertools.accumulate((sum(flags) for flags in created), initial=0))

        def capped_request(kept_marks: int) -> tuple[AllMessageValues, ...]:
            first_dropped: Final = (kept_marks + 1) // 2
            first_kept_after: Final = created_marks - kept_marks // 2
            return tuple(
                _message_dropping_created_cache_controls_between(
                    message, flags, before, first_dropped, first_kept_after
                )
                for message, flags, before in zip(translated, created, marks_before)
            )

        def over_cap(kept_marks: int) -> bool:
            return sum(map(sent_breakpoints, capped_request(kept_marks))) + external > MAX_CACHE_CONTROL_BLOCKS

        first_over_cap: Final = bisect.bisect_left(range(max(0, created_marks - excess) + 1), True, key=over_cap)
        return capped_request(max(0, first_over_cap - 1))

    @staticmethod
    def _insert_prompt_cache_breakpoint_in_message(message: AllMessageValues) -> AllMessageValues:
        if not _may_carry_prompt_cache_breakpoint(message):
            return message
        message_content: Final = message.get("content", None)
        if isinstance(message_content, str):
            marked: Final = copy.copy(message)
            marked["content"] = [
                with_prompt_cache_breakpoint(
                    ChatCompletionTextObject(type="text", text=message_content), PromptCacheBreakpoint(mode="explicit")
                )
            ]
            return marked
        if isinstance(message_content, list):
            target_index: Final = next(
                (
                    index
                    for index in range(len(message_content) - 1, -1, -1)
                    if _accepts_prompt_cache_breakpoint(message_content[index])
                ),
                None,
            )
            if target_index is not None:
                message_content[target_index] = with_prompt_cache_breakpoint(
                    message_content[target_index], PromptCacheBreakpoint(mode="explicit")
                )
        return message

    @staticmethod
    def _system_block_with_breakpoint(
        block: Mapping[str, object], control: ChatCompletionCachedContent, openai_dialect: bool
    ) -> Mapping[str, object]:
        marker: Final = (
            ("prompt_cache_breakpoint", PromptCacheBreakpoint(mode="explicit"))
            if openai_dialect
            else ("cache_control", control)
        )
        return {**block, marker[0]: marker[1]}

    @staticmethod
    def apply_to_anthropic_messages_request(
        messages: list[dict[str, object]],
        system: str | list | None,
        injection_points: Sequence[CacheControlInjectionPoint],
        openai_dialect: bool = False,
        external_breakpoints: int = 0,
    ) -> tuple[list[dict[str, object]], str | list | None, list[CacheControlInjectionPoint]]:
        """Apply cache control injection for the Anthropic-native v1/messages endpoint.

        ``external_breakpoints`` is the client's breakpoint count outside ``messages`` and
        ``system`` (see ``count_external_cache_breakpoints``); it shrinks the budget so
        the request never exceeds the provider cap.

        Returns (messages, system, remaining_non_message_points).
        """
        if not injection_points:
            return messages, system, []

        processed_messages: list[dict] = copy.deepcopy(messages)
        processed_system = copy.deepcopy(system) if system is not None else None

        role_points: Final = tuple(
            cast(CacheControlMessageInjectionPoint, point)
            for point in injection_points
            if point.get("location") == "message"
        )
        system_points: Final = tuple(point for point in role_points if point.get("role") == "system")
        message_points: Final = tuple(point for point in role_points if point.get("role") != "system")
        remaining_points: Final = tuple(point for point in injection_points if point.get("location") != "message")

        reserved_blocks: Final = AnthropicCacheControlHook._blocks_reserved_outside_messages(
            remaining_points, external_breakpoints, openai_dialect
        )
        max_blocks: Final = MAX_CACHE_CONTROL_BLOCKS - reserved_blocks

        message_blocks: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(processed_messages)
        system_blocks = AnthropicCacheControlHook.count_request_cache_breakpoints((), processed_system)

        if system_points and processed_system is not None and message_blocks + system_blocks < max_blocks:
            system_already_has_cc: Final = isinstance(processed_system, list) and any(
                _carries_cache_breakpoint(b) for b in processed_system
            )
            if not system_already_has_cc:
                control: Final = system_points[0].get("control") or ChatCompletionCachedContent(type="ephemeral")
                if isinstance(processed_system, str):
                    processed_system = [
                        AnthropicCacheControlHook._system_block_with_breakpoint(
                            AnthropicSystemMessageContent(type="text", text=processed_system), control, openai_dialect
                        )
                    ]
                    system_blocks += 1
                elif len(processed_system) > 0 and isinstance(processed_system[-1], dict):
                    processed_system[-1] = AnthropicCacheControlHook._system_block_with_breakpoint(
                        processed_system[-1], control, openai_dialect
                    )
                    system_blocks += 1

        for i, msg in enumerate(processed_messages):
            content = msg.get("content")
            if isinstance(content, str):
                processed_messages[i] = {**msg, "content": [{"type": "text", "text": content}]}

        processed_messages = AnthropicCacheControlHook._apply_message_injections(
            points=message_points,
            messages=cast(list[AllMessageValues], processed_messages),
            max_blocks=max_blocks - system_blocks,
            openai_dialect=openai_dialect,
        )
        forwarded_points: Final = AnthropicCacheControlHook._points_with_a_slot_left(
            remaining_points,
            AnthropicCacheControlHook.count_request_cache_breakpoints(processed_messages, processed_system)
            + external_breakpoints,
            openai_dialect,
        )

        return processed_messages, processed_system, list(forwarded_points)

    @staticmethod
    def _default_control() -> ChatCompletionCachedContent:
        """Build the cache_control block for auto-injected breakpoints.

        Defaults to Anthropic's 5-minute ephemeral cache; honors the optional
        ``litellm.anthropic_prompt_caching_ttl`` override ("5m" or "1h").
        """
        import litellm

        ttl: Final = litellm.anthropic_prompt_caching_ttl
        if ttl == "5m" or ttl == "1h":
            return ChatCompletionCachedContent(type="ephemeral", ttl=ttl)
        return ChatCompletionCachedContent(type="ephemeral")

    @staticmethod
    def _stamped_for_prompt_hook(
        points: Sequence[CacheControlInjectionPoint],
        external_breakpoints: int,
        model: str,
        custom_llm_provider: str | None,
        api_base: object,
        prompt_cache_options: object,
        model_info: Mapping[str, object] | None = None,
    ) -> Sequence[Mapping[str, object]]:
        """Carry onto the points what the prompt-management hook never receives.

        The hook sees neither the tools nor the request kwargs, so the target dialect
        and the client's breakpoint count outside the message list ride on the points.
        A zero count replaces an earlier layer's stamp (the chat bridge runs behind the
        Responses layer, whose outside marks sit in the bridge's own message list) and is
        otherwise left off. Only seeding sets the base model stamp, so a copy that arrives
        on the points is dropped. Builds copies because config-owned point dicts are shared
        across requests.
        """
        with_dialect: Final = AnthropicCacheControlHook._without(
            AnthropicCacheControlHook._stamped_with_dialect(
                points, model, custom_llm_provider, api_base, prompt_cache_options, model_info
            ),
            BASE_MODEL_STAMP,
        )
        stamped_earlier: Final = any(EXTERNAL_BREAKPOINTS_STAMP in point for point in with_dialect)
        if external_breakpoints == 0 and not stamped_earlier:
            return with_dialect
        return AnthropicCacheControlHook._stamped(with_dialect, EXTERNAL_BREAKPOINTS_STAMP, external_breakpoints)

    @staticmethod
    def _stamped_with_dialect(
        points: Sequence[CacheControlInjectionPoint],
        model: str,
        custom_llm_provider: str | None,
        api_base: object,
        prompt_cache_options: object,
        model_info: Mapping[str, object] | None = None,
    ) -> Sequence[Mapping[str, object]]:
        if model_info is None and not AnthropicCacheControlHook._may_target_openai_prompt_cache_breakpoint(
            model, custom_llm_provider
        ):
            return points
        return AnthropicCacheControlHook._stamped(
            points,
            "_litellm_openai_dialect",
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
                model, custom_llm_provider, api_base, prompt_cache_options, model_info
            ),
        )

    @staticmethod
    def _may_target_openai_prompt_cache_breakpoint(model: str, custom_llm_provider: str | None) -> bool:
        """Cheap gate before the dialect is resolved: the model's own row or version, or, when the
        serving provider is already known, a row keyed for that provider (``openai.gpt-5.6-sol``
        served by ``bedrock_mantle``), which costs no provider lookup."""
        if supports_openai_prompt_cache_breakpoint(model):
            return True
        if custom_llm_provider is None:
            return False
        return (
            _hosted_openai_dialect_flag(model, custom_llm_provider, AnthropicCacheControlHook._resolve_provider)
            is not None
        )

    @staticmethod
    def _stamped(points: Sequence[Mapping[str, object]], key: str, value: object) -> Sequence[Mapping[str, object]]:
        return [{**point, key: value} for point in points]

    @staticmethod
    def _without(points: Sequence[Mapping[str, object]], key: str) -> Sequence[Mapping[str, object]]:
        if not any(key in point for point in points):
            return points
        return [{name: value for name, value in point.items() if name != key} for point in points]

    @staticmethod
    def _request_has_cache_control(
        messages: list[AllMessageValues],
        system: str | Sequence[object] | None,
        tools: Sequence[object] | None = None,
        cache_control: object = None,
        request_kwargs: object = None,
        on_messages_route: bool = False,
    ) -> bool:
        """Return True if the request already carries any client-supplied cache_control.

        Only the automatic defaults stand down on it: a client that marks its own
        breakpoints (Claude Code does) has a caching strategy the defaults would
        clash with, whether the marks sit in the request or in its ``extra_body``
        envelope. Configured injection points are an explicit instruction and are
        applied alongside the client's marks, bounded by the provider cap.
        """
        external_breakpoints: Final = (
            AnthropicCacheControlHook.count_external_cache_breakpoints_on_messages_route(
                tools, cache_control, request_kwargs
            )
            if on_messages_route
            else AnthropicCacheControlHook.count_external_cache_breakpoints(tools, cache_control, request_kwargs)
        )
        return AnthropicCacheControlHook.count_request_cache_breakpoints(messages, system) + external_breakpoints > 0

    @staticmethod
    def get_default_injection_points(
        messages: list[AllMessageValues],
        system: str | Sequence[object] | None,
        model: str,
        custom_llm_provider: str | None,
        tools: Sequence[object] | None = None,
        enable_prompt_caching: bool | None = None,
        cache_control: object = None,
        request_kwargs: object = None,
        on_messages_route: bool = False,
        model_info: Mapping[str, object] | None = None,
    ) -> list[CacheControlInjectionPoint]:
        """Default breakpoints when ``litellm.enable_anthropic_prompt_caching`` is on.

        ``enable_prompt_caching`` is the per-request override (stamped from key
        metadata by the proxy); True turns auto-injection on for this request
        even when the global flag is off. Caches the system prompt and the
        trailing turn, so the stable prefix (system + tools + history) is
        reused while the breakpoint advances with the conversation. Returns []
        (stand down) when neither flag is on, the model is not Claude on a
        supported explicit-cache transport, the model lacks prompt-caching
        support, or the request already carries client-supplied cache_control.
        """
        import litellm

        if litellm.enable_anthropic_prompt_caching is not True and enable_prompt_caching is not True:
            return []

        if not supports_anthropic_cache_control(model, custom_llm_provider, model_info):
            return []

        if AnthropicCacheControlHook._request_has_cache_control(
            messages, system, tools, cache_control, request_kwargs, on_messages_route
        ):
            return []

        if is_claude_code_one_shot_subagent_request(
            messages, system, tools, AnthropicCacheControlHook._request_user_agent(request_kwargs)
        ):
            return []

        control: Final = AnthropicCacheControlHook._default_control()
        points: Final[list[CacheControlInjectionPoint]] = [
            CacheControlMessageInjectionPoint(location="message", role="system", index=None, control=control),
            CacheControlMessageInjectionPoint(location="message", role=None, index=-1, control=control),
        ]
        return points

    @staticmethod
    def messages_with_default_injections(
        messages: list[AllMessageValues],
        models: Iterable[str],
        tools: list[AllToolParamValues] | None = None,
        enable_prompt_caching: bool | None = None,
        request_kwargs: object = None,
        model_infos: Iterable[Mapping[str, object] | None] = (),
    ) -> list[AllMessageValues]:
        """Return the messages auto prompt caching will send, default breakpoints included.

        Router cache affinity depends on this. Deployment selection runs before the injection in
        `litellm.acompletion`, so it has to reproduce the markers to derive the same cache key the
        success event later writes from the sent messages. `models` is every candidate model of the
        group: the first that would auto-inject decides, since the default breakpoints (system
        prompt and trailing turn) do not depend on which deployment serves the call. Returns the
        input list itself when auto-injection would not apply
        """
        import litellm

        points: Final = next(
            (
                candidate
                for candidate in (
                    AnthropicCacheControlHook.get_default_injection_points(
                        messages=messages,
                        model=litellm.model_alias_map.get(model, model),
                        custom_llm_provider=None,
                        tools=tools,
                        enable_prompt_caching=enable_prompt_caching,
                        system=AnthropicCacheControlHook._request_system(request_kwargs),
                        cache_control=AnthropicCacheControlHook._request_value(request_kwargs, "cache_control"),
                        request_kwargs=request_kwargs,
                        model_info=model_info,
                    )
                    for model, model_info in itertools.zip_longest(models, model_infos)
                    if model is not None
                )
                if candidate
            ),
            None,
        )
        if not points:
            return messages
        return AnthropicCacheControlHook._apply_message_injections(
            points=cast(  # cast-ok: the default points are all message-location points
                list[CacheControlMessageInjectionPoint], points
            ),
            messages=copy.deepcopy(messages),
            max_blocks=MAX_CACHE_CONTROL_BLOCKS,
        )

    @staticmethod
    def maybe_seed_default_injection_points(
        non_default_params: dict[str, object],
        messages: list[AllMessageValues],
        model: str,
        custom_llm_provider: str | None,
        tools: Sequence[object] | None = None,
        enable_prompt_caching: bool | None = None,
        api_base: object = None,
        model_info: Mapping[str, object] | None = None,
        base_model: str | None = None,
    ) -> None:
        """For /chat/completions: resolve the injection points the request should carry.

        Configured injection points win over the automatic defaults and are applied
        even when the client marked its own cache_control elsewhere in the request;
        the provider's four-block cap bounds them, counting the client's marks on
        messages, tools and the top-level ``cache_control``. Only the defaults stand
        down on client marks. Seeding the param lets the existing prompt-management
        gate and the AnthropicCacheControlHook run unchanged.
        """
        import litellm

        configured: Final = configured_injection_points(non_default_params.get("cache_control_injection_points"))
        if configured:
            tools_keeping_marks: Final = AnthropicCacheControlHook.tools_keeping_cache_control_on_chat(tools)
            stamped: Final = AnthropicCacheControlHook._stamped_for_prompt_hook(
                configured,
                AnthropicCacheControlHook.count_external_cache_breakpoints(
                    tools_keeping_marks, non_default_params.get("cache_control"), non_default_params
                ),
                model,
                custom_llm_provider,
                api_base,
                non_default_params.get("prompt_cache_options"),
                model_info,
            )
            outside_ttls: Final = (
                request_cache_control_ttls(
                    MappingProxyType(
                        {
                            "tools": cast(list[object] | None, tools),  # cast-ok: the seed types tools as a bare list
                            "cache_control": non_default_params.get("cache_control"),
                            "extra_body": non_default_params.get("extra_body"),
                        }
                    )
                )
                if any(message["role"] == "developer" for message in messages)
                else ()
            )
            with_outside_ttls: Final = (
                AnthropicCacheControlHook._stamped(stamped, OUTSIDE_MESSAGES_TTLS_STAMP, outside_ttls)
                if outside_ttls
                else stamped
            )
            with_prompt_caching: Final = (
                AnthropicCacheControlHook._stamped(
                    with_outside_ttls,
                    PROMPT_CACHING_STAMP,
                    _caches_prompts(model, custom_llm_provider, model_info, base_model),
                )
                if any(message["role"] == "developer" for message in messages)
                else with_outside_ttls
            )
            with_provider: Final = (
                AnthropicCacheControlHook._stamped(with_prompt_caching, CUSTOM_LLM_PROVIDER_STAMP, custom_llm_provider)
                if custom_llm_provider is not None and _marks_a_server_tool_call(messages)
                else with_prompt_caching
            )
            non_default_params["cache_control_injection_points"] = (
                AnthropicCacheControlHook._stamped(with_provider, BASE_MODEL_STAMP, base_model)
                if base_model
                else with_provider
            )
            return
        points: Final = AnthropicCacheControlHook.get_default_injection_points(
            messages=messages,
            system=None,
            model=litellm.model_alias_map.get(model, model),
            custom_llm_provider=custom_llm_provider,
            tools=tools,
            enable_prompt_caching=enable_prompt_caching,
            cache_control=non_default_params.get("cache_control"),
            request_kwargs=non_default_params,
            model_info=model_info,
        )
        if points:
            non_default_params["cache_control_injection_points"] = points

    @staticmethod
    def record_gateway_injection(
        request_kwargs: Mapping[str, object],
        added: int,
        injected_for_every_deployment: bool = False,
    ) -> None:
        """Name the deployment whose payload the gateway, not the client, put breakpoints on.

        Spend accounting only asks whether litellm acted, so what it needs is which
        deployment, not a count. Recording that is what makes the mark attempt-scoped: the
        metadata bucket is one dict shared by every retry, failover and fallback of a
        request, and ``litellm_call_id`` is shared with it, so anything request-scoped
        written by one attempt is read by all of them and each boundary would have to
        remember to strip it. The deployment is the part that actually changes when the
        request moves, so a leg that injected nothing is never credited for one that did.

        It also makes a zero delta (hook re-entry) and a negative one (a prompt manager
        replacing the messages) harmless, since neither rewrites an earlier mark.

        A pass that runs before a deployment is chosen, which is what the proxy does for
        prompt templates, injects into the payload every leg goes on to send, so it marks
        the request for all of them rather than for one. Such a pass says so with
        ``injected_for_every_deployment`` instead of relying on the shape of
        ``request_kwargs``: the router's prompt-management factory stamps a provisional
        deployment's ``model_info`` into kwargs before the prompt pass runs, and billing
        the request through any other deployment would silently drop the credit. An
        every-deployment mark, once written, also never narrows: a later per-leg stamp
        (the Bedrock converse tool_config one included) describes one leg of a payload
        every leg sends, so narrowing to it would uncredit whichever leg gets billed
        after a failover. Both losses are fail-closed under-crediting, which is why the
        guard only protects the sentinel and per-leg marks still overwrite each other.

        Only what this pass actually placed counts. A ``tool_config`` point is placed by
        the Bedrock converse transform, and only when the request carries tools, so the
        presence of one here says nothing about whether a breakpoint reaches the wire;
        claiming it marked three request shapes out of four that inject nothing. Missing
        that Bedrock credit is the fail-closed direction, and the alternative is a
        provider transform that carries spend-attribution state.

        Reads whichever bucket the request actually carries rather than asking the shared
        name resolver, which answers on key presence: ``litellm_params`` declares
        ``litellm_metadata`` as None on every request, so the resolver names a bucket that
        is not there and the mark is dropped.

        Never CREATES the bucket. The proxy seeds it on every request and is the marker's
        only reader, so a request without one is a bare SDK call nothing would consume it
        from. Creating it would also add a key to a dict call sites splat as ``**kwargs``,
        and on the Responses API ``metadata`` is both this bucket's default name and an
        explicit parameter, so the splat collides with the caller's own value.
        """
        if added <= 0:
            return
        bucket: Final = next(
            (
                candidate
                for candidate in (request_kwargs.get("litellm_metadata"), request_kwargs.get("metadata"))
                if isinstance(candidate, dict)
            ),
            None,
        )
        if bucket is None:
            return
        if bucket.get(GATEWAY_INJECTED_CACHE_METADATA_KEY) == GATEWAY_INJECTED_FOR_EVERY_DEPLOYMENT:
            return
        if injected_for_every_deployment:
            bucket[GATEWAY_INJECTED_CACHE_METADATA_KEY] = GATEWAY_INJECTED_FOR_EVERY_DEPLOYMENT
            return
        model_info: Final = request_kwargs.get("model_info")
        bucket[GATEWAY_INJECTED_CACHE_METADATA_KEY] = (
            model_info.get("id", GATEWAY_INJECTED_FOR_EVERY_DEPLOYMENT)
            if isinstance(model_info, dict)
            else GATEWAY_INJECTED_FOR_EVERY_DEPLOYMENT
        )

    @staticmethod
    def maybe_inject_cache_control(
        messages: list[dict],
        system: str | list | None,
        kwargs: dict[str, object],
        model: str | None = None,
        custom_llm_provider: str | None = None,
        tools: Sequence[object] | None = None,
        api_base: str | None = None,
    ) -> tuple[list[dict[str, object]], str | list | None]:
        """Extract cache_control_injection_points from kwargs and apply if present.

        Configured points are applied even when the client marked its own
        cache_control elsewhere in the request, bounded by the provider cap,
        which counts the client's marks on messages, system, tools and the
        top-level ``cache_control``. When none are configured but
        ``litellm.enable_anthropic_prompt_caching`` or the per-request
        ``enable_prompt_caching`` kwarg (stamped from key metadata) is on,
        synthesize default breakpoints for the native /v1/messages path; those
        defaults alone stand down on client marks. Pops both keys from kwargs;
        if remaining (non-message) points exist they are written back so
        downstream transforms can handle them.
        """
        typed_messages = cast(list[AllMessageValues], messages)  # cast-ok: Anthropic-shaped dicts from v1/messages
        enable_prompt_caching: Final = cast(  # cast-ok: kwargs is untyped; key stamped as bool by the proxy
            bool | None, kwargs.pop("enable_prompt_caching", None)
        )
        cache_control: Final = kwargs.get("cache_control")
        configured: Final = configured_injection_points(kwargs.pop("cache_control_injection_points", None))
        injection_points: Final[Sequence[CacheControlInjectionPoint]] = configured or (
            AnthropicCacheControlHook.get_default_injection_points(
                messages=typed_messages,
                system=system,
                tools=tools,
                model=model,
                custom_llm_provider=custom_llm_provider,
                enable_prompt_caching=enable_prompt_caching,
                cache_control=cache_control,
                request_kwargs=kwargs,
                on_messages_route=True,
                model_info=routed_model_info(kwargs.get("model_info")),
            )
            if model is not None
            else ()
        )
        if not injection_points:
            return messages, system

        openai_dialect: Final = AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            model,
            custom_llm_provider,
            api_base,
            kwargs.get("prompt_cache_options"),
            routed_model_info(kwargs.get("model_info")),
        )
        breakpoints_before: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(messages, system)
        messages, system, remaining = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=system,
            injection_points=injection_points,
            openai_dialect=openai_dialect,
            external_breakpoints=AnthropicCacheControlHook.count_external_cache_breakpoints_on_messages_route(
                tools, cache_control, kwargs
            ),
        )
        breakpoints_added: Final = (
            AnthropicCacheControlHook.count_request_cache_breakpoints(messages, system) - breakpoints_before
        )
        AnthropicCacheControlHook.record_gateway_injection(kwargs, breakpoints_added)
        if openai_dialect and breakpoints_added > 0 and kwargs.get("prompt_cache_options") is None:
            kwargs["prompt_cache_options"] = PromptCacheOptions(mode="implicit")
        if remaining:
            kwargs["cache_control_injection_points"] = remaining
        return messages, system

    @property
    def integration_name(self) -> str:
        """Return the integration name for this hook."""
        return "anthropic_cache_control_hook"

    def should_run_prompt_management(
        self,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
    ) -> bool:
        """Always return False since this is not a true prompt management system."""
        return False

    def _compile_prompt_helper(
        self,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
    ) -> PromptManagementClient:
        """Not used - this hook only modifies messages, doesn't fetch prompts."""
        return PromptManagementClient(
            prompt_id=prompt_id,
            prompt_template=[],
            prompt_template_model=None,
            prompt_template_optional_params=None,
            completed_messages=None,
        )

    async def async_compile_prompt_helper(
        self,
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
    ) -> PromptManagementClient:
        """Not used - this hook only modifies messages, doesn't fetch prompts."""
        return self._compile_prompt_helper(
            prompt_id=prompt_id,
            prompt_spec=prompt_spec,
            prompt_variables=prompt_variables,
            dynamic_callback_params=dynamic_callback_params,
            prompt_label=prompt_label,
            prompt_version=prompt_version,
        )

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: LiteLLMLoggingObj,
        prompt_spec: PromptSpec | None = None,
        tools: Sequence[object] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        """Async version - delegates to sync since no async operations needed."""
        return self.get_chat_completion_prompt(
            model=model,
            messages=messages,
            non_default_params=non_default_params,
            prompt_id=prompt_id,
            prompt_variables=prompt_variables,
            dynamic_callback_params=dynamic_callback_params,
            prompt_spec=prompt_spec,
            prompt_label=prompt_label,
            prompt_version=prompt_version,
            ignore_prompt_manager_model=ignore_prompt_manager_model,
            ignore_prompt_manager_optional_params=ignore_prompt_manager_optional_params,
        )

    @staticmethod
    def should_use_anthropic_cache_control_hook(non_default_params: Mapping[str, object]) -> bool:
        if non_default_params.get("cache_control_injection_points", None):
            return True
        return False

    @staticmethod
    def get_custom_logger_for_anthropic_cache_control_hook(
        non_default_params: Mapping[str, object],
    ) -> CustomLogger | None:
        from litellm.litellm_core_utils.litellm_logging import (
            _init_custom_logger_compatible_class,
        )

        if AnthropicCacheControlHook.should_use_anthropic_cache_control_hook(non_default_params):
            return _init_custom_logger_compatible_class(
                logging_integration="anthropic_cache_control_hook",
                internal_usage_cache=None,
                llm_router=None,
            )
        return None


def messages_within_cache_control_cap(
    messages: Sequence[_MessageT], tools: object, cache_control: object = None, request_kwargs: object = None
) -> Sequence[_MessageT]:
    """Under drop_params, drop the oldest message hints the provider's cache_control cap has no room for.

    Tool hints and a top-level ``cache_control`` stay on the wire, so they are reserved first.
    """
    return messages_within_reserved_cache_control_cap(
        messages,
        AnthropicCacheControlHook.count_external_cache_breakpoints(
            _validated_object_list(tools), cache_control, request_kwargs
        ),
    )


def messages_within_reserved_cache_control_cap(
    messages: Sequence[_MessageT], reserved_marks: int
) -> Sequence[_MessageT]:
    kept: Final = newest_marks_within_cache_control_limit(messages, reserved_marks)
    dropped: Final = sum(map(cache_control_count, messages)) - sum(map(cache_control_count, kept))
    if dropped > 0:
        verbose_logger.warning(
            "Dropped %d cache_control hint(s) from the oldest messages because drop_params is on and the "
            "provider accepts at most %d cache_control blocks per request",
            dropped,
            MAX_CACHE_CONTROL_BLOCKS,
        )
    return kept
