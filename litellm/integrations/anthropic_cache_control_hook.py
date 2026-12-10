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
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias, TypeVar, cast
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.constants import ANTHROPIC_BILLING_METADATA_PREFIX
from litellm.exceptions import UnsupportedParamsError
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.integrations.prompt_management_base import PromptManagementClient
from litellm.litellm_core_utils.prompt_templates.factory import (
    tool_call_ids_answered_by_client,
    tool_call_ids_answered_in,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    anthropic_cache_message_order,
    split_leading_system_run,
    string_field,
)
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
    system_without_claude_code_billing_header,
    tool_call_is_rebuilt_as_server_tool_use,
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


def _builds_anthropic_messages(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_authenticating_provider, get_llm_provider
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    if declared_authenticating_provider(model, custom_llm_provider) is not None:
        return False
    try:
        served_model, provider, _, _ = get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
        chat_config: Final = ProviderConfigManager.get_provider_chat_config(
            model=served_model, provider=LlmProviders(provider)
        )
    except (BadRequestError, ValueError):
        return True
    return isinstance(chat_config, AnthropicConfig) and not isinstance(chat_config, OpenAIGPTConfig)


def _translates_prompt_cache_breakpoint(model: str, custom_llm_provider: str | None) -> bool:
    return (custom_llm_provider or _served_provider_for_model(model)) == "bedrock" or _builds_anthropic_messages(
        model, custom_llm_provider
    )


def _custom_llm_provider(non_default_params: Mapping[str, object], point: Mapping[str, object]) -> str | None:
    provider: Final = non_default_params.get("custom_llm_provider") or point.get(CUSTOM_LLM_PROVIDER_STAMP)
    return provider if isinstance(provider, str) else None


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


# Set by a caller whose message list is not the one that goes upstream -- today the
# Responses API layer, whose `instructions` only becomes a system message further down.
# Tells this hook to hand role-targeted points to the pass holding the final messages
# rather than spending them on a list that is still missing some of their targets.
CARRY_UNMATCHED_MESSAGE_POINTS: Final = "_litellm_carry_unmatched_cache_control_points"
PROVISIONAL_CACHE_ORDER: Final = "_litellm_provisional_cache_order"


class ProvisionalCacheControl(dict[str, object]):
    pass


def provisional_cache_control(control: ChatCompletionCachedContent) -> ChatCompletionCachedContent:
    return cast(  # cast-ok: the marker keeps the cache-control dictionary's shape
        ChatCompletionCachedContent, ProvisionalCacheControl(control)
    )


def _promote_provisional_control(control: object) -> ChatCompletionCachedContent:
    return cast(  # cast-ok: only cache-control values previously placed by the hook are rewritten
        ChatCompletionCachedContent,
        {**control, "ttl": "1h"} if isinstance(control, ProvisionalCacheControl) else control,
    )


def _message_has_provisional_cache_control(message: AllMessageValues) -> bool:
    return isinstance(_attribute_or_key(message, "cache_control"), ProvisionalCacheControl) or any(
        isinstance(_attribute_or_key(block, "cache_control"), ProvisionalCacheControl)
        for block in _mark_carrying_blocks(message)
    )


def _promote_carried_marks(
    messages: Sequence[AllMessageValues], earlier_message_ids: frozenset[int]
) -> tuple[AllMessageValues, ...]:
    return tuple(
        with_cache_control(message, _promote_provisional_control)
        if id(message) in earlier_message_ids and _message_has_provisional_cache_control(message)
        else message
        for message in messages
    )


@dataclass(frozen=True, slots=True)
class ProvisionalCacheOrder:
    visible_count: int
    omitted_messages: tuple[tuple[int, AllMessageValues], ...]
    normalize_content: Callable[[object], object]

    def with_omitted_messages(self, messages: Sequence[AllMessageValues]) -> Sequence[AllMessageValues]:
        if len(messages) != self.visible_count:
            return messages
        omitted: Final = dict(self.omitted_messages)
        provisional: Final = iter(messages)
        return tuple(
            omitted[index] if index in omitted else next(provisional) for index in range(len(messages) + len(omitted))
        )

    def normalized_for_placement(self, message: AllMessageValues) -> AllMessageValues:
        content: Final = _attribute_or_key(message, "content")
        if not isinstance(content, list):
            return message
        return cast(  # cast-ok: the bridge translates the same message's content to chat parts
            AllMessageValues, {**message, "content": self.normalize_content(content)}
        )


EXTERNAL_BREAKPOINTS_STAMP: Final = "_litellm_external_breakpoints"
CUSTOM_LLM_PROVIDER_STAMP: Final = "_litellm_custom_llm_provider"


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


def _block_has_one_hour_control(control: object) -> bool:
    return _attribute_or_key(control, "ttl") == "1h"


def _block_has_one_hour_cache_control(block: object) -> bool:
    if _block_has_one_hour_control(_attribute_or_key(block, "cache_control")):
        return True
    if _attribute_or_key(block, "type") != "tool_result":
        return False
    return any(map(_block_has_one_hour_cache_control, _as_object_list(_attribute_or_key(block, "content")) or ()))


def _blank_text_mark_reaches_provider(message: AllMessageValues, text: str, in_block: bool, converse: bool) -> bool:
    """Whether the provider request keeps a client mark on empty or whitespace-only text.

    Every chat transformation drops one from an assistant turn that carries a tool call or
    another kept block, and from an empty system text. Bedrock Converse also drops one from any other assistant turn, keeps a
    whitespace system text only for certain under ``modify_params``, and for a user turn keeps
    a whitespace string without ``modify_params``; a blank user block is kept under
    ``modify_params`` on chat completions but dropped on ``/v1/messages``, so it never counts.
    """
    import litellm
    from litellm.litellm_core_utils.prompt_templates.factory import carries_non_text_content

    role: Final = string_field(message, "role")
    if role == "tool":
        return True
    if role == "assistant":
        return not converse and not carries_non_text_content(message)
    if role in ("system", "developer"):
        return text != "" and (not converse or bool(litellm.modify_params))
    if role != "user" or not converse:
        return role in ("user", "function")
    return not in_block and text != "" and not litellm.modify_params


def _text_mark_reaches_provider(message: AllMessageValues, text: object, in_block: bool, converse: bool) -> bool:
    if not isinstance(text, str):
        return not in_block and string_field(message, "role") == "tool"
    return bool(text.strip()) or _blank_text_mark_reaches_provider(message, text, in_block, converse)


def _own_mark_reaches_provider(message: AllMessageValues, content: object, converse: bool) -> bool:
    if string_field(message, "role") == "developer" or not _message_mark_reaches_provider(message):
        return False
    return isinstance(content, list) or _text_mark_reaches_provider(message, content, False, converse)


MarkRoute = Literal[
    "messages",
    "messages_stripped",
    "messages_converse",
    "chat",
    "chat_stripped",
    "responses",
    "responses_stripped",
    "converse",
]
_CONVERSE_ROUTES: Final = frozenset({"converse", "messages_converse"})
_ADAPTED_MESSAGES_ROLES: Final = frozenset({"system", "user", "assistant"})
_RESPONSES_ROUTES: Final = frozenset({"responses", "responses_stripped"})
_BILLING_STRIPPED_ROUTES: Final = frozenset({"messages_stripped", "chat_stripped", "responses_stripped"})
_MESSAGES_ROUTES: Final = frozenset({"messages", "messages_stripped"})
_TEXT_BLOCK_TYPES: Final = frozenset({"text", "input_text", "output_text"})
_CONVERSE_MARKED_BLOCK_TYPES: Final = frozenset(
    {"image", "image_url", "file", "guarded_text", "grounding_source", "query"}
)


def _converse_blocks(block: object, system: bool) -> tuple[object, ...]:
    """The part of a non-text block whose mark Bedrock Converse is known to send.

    A tool result sends its own mark, never one nested in its content. A document sends one
    only as base64, and a search result, tool use or thinking block sends none. A system
    message sends only its guarded text.
    """
    block_type: Final = _attribute_or_key(block, "type")
    if system:
        return (block,) if block_type == "guarded_text" else ()
    if block_type == "tool_result":
        return ({"cache_control": _attribute_or_key(block, "cache_control")},)
    if block_type == "document":
        return (block,) if _attribute_or_key(_attribute_or_key(block, "source"), "type") == "base64" else ()
    return (block,) if block_type in _CONVERSE_MARKED_BLOCK_TYPES else ()


_CHAT_RESULT_MEDIA_BLOCK_TYPES: Final = frozenset({"image_url", "file"})
_RESPONSES_MEDIA_BLOCK_TYPES: Final = frozenset({"input_image", "input_file"})
_CHAT_MARKED_BLOCK_TYPES_BY_ROLE: Final[Mapping[str, frozenset[str]]] = {
    "user": _CHAT_RESULT_MEDIA_BLOCK_TYPES | {"document"},
    "tool": _CHAT_RESULT_MEDIA_BLOCK_TYPES,
    "function": _CHAT_RESULT_MEDIA_BLOCK_TYPES,
    "assistant": frozenset({"server_tool_use"}),
}


def _chat_blocks(block: object, role: str | None, responses: bool, leading: bool) -> tuple[object, ...]:
    """The non-text block whose mark the Anthropic chat transformation is known to send.

    A system message in the leading run sends every block and a later one none. A user turn sends an image, file or document, a tool
    result an image or file, and an assistant turn a server tool use or its result. A Responses
    input image or file is sent only when the Responses bridge rebuilds it as a chat one.
    """
    if role in ("system", "developer"):
        return (block,) if leading else ()
    block_type: Final = _attribute_or_key(block, "type")
    if not isinstance(block_type, str):
        return ()
    if role == "assistant" and block_type.endswith("_tool_result"):
        return (block,)
    if responses and role == "user" and block_type in _RESPONSES_MEDIA_BLOCK_TYPES:
        return (block,)
    return (block,) if block_type in _CHAT_MARKED_BLOCK_TYPES_BY_ROLE.get(role or "", ()) else ()


def _non_text_blocks(block: object, role: str | None, route: MarkRoute, leading: bool) -> tuple[object, ...]:
    if route in _CONVERSE_ROUTES:
        return _converse_blocks(block, role in ("system", "developer"))
    return (block,) if route in _MESSAGES_ROUTES else _chat_blocks(block, role, route in _RESPONSES_ROUTES, leading)


def _leading_system_count(messages: Sequence[AllMessageValues]) -> int:
    """How many messages open the request as system or developer ones."""
    return next(
        (
            index
            for index, message in enumerate(messages)
            if string_field(message, "role") not in ("system", "developer")
        ),
        len(messages),
    )


def _is_billing_metadata_text(text: object) -> bool:
    return isinstance(text, str) and text.startswith(ANTHROPIC_BILLING_METADATA_PREFIX)


def _client_marked_blocks(message: AllMessageValues, route: MarkRoute, leading: bool = True) -> Iterator[object]:
    """The message and its content blocks whose client mark is known to reach the provider.

    Only these order an injected point's TTL. Counting a mark the provider never receives
    changes what a request that already worked is billed, so a mark is left out unless the
    provider transformation is known to send it; a developer message's own mark never is,
    Bedrock Converse sends nothing of a function message, a ``/v1/messages`` body adapted
    for Converse keeps only its system, user and assistant entries, and a ``*_stripped``
    route sends no leading system text that opens with the billing header.
    """
    converse: Final = route in _CONVERSE_ROUTES
    role: Final = string_field(message, "role")
    if converse and role == "function":
        return
    if route == "messages_converse" and role not in _ADAPTED_MESSAGES_ROLES:
        return
    strips_billing: Final = leading and route in _BILLING_STRIPPED_ROUTES and role in ("system", "developer")
    content: Final = _attribute_or_key(message, "content")
    if _own_mark_reaches_provider(message, content, converse) and not (
        strips_billing and _is_billing_metadata_text(content)
    ):
        yield message
    for block in _as_object_list(content) or ():
        text: object = _attribute_or_key(block, "text")
        if _attribute_or_key(block, "type") not in _TEXT_BLOCK_TYPES:
            yield from _non_text_blocks(block, role, route, leading)
        elif _text_mark_reaches_provider(message, text, True, converse) and not (
            strips_billing and _is_billing_metadata_text(text)
        ):
            yield block


def _message_has_one_hour_cache_control(
    message: AllMessageValues,
    answered_tool_ids: Container[str],
    route: MarkRoute = "messages",
    leading: bool = True,
) -> bool:
    if any(map(_block_has_one_hour_cache_control, _client_marked_blocks(message, route, leading))):
        return True
    return any(
        _block_has_one_hour_cache_control(call) and _tool_call_carries_cache_breakpoint(call, answered_tool_ids)
        for call in _as_object_list(_attribute_or_key(message, "tool_calls")) or ()
    )


def _block_has_short_cache_control(block: object) -> bool:
    control: Final = _attribute_or_key(block, "cache_control")
    if (
        control is not None
        and not isinstance(control, ProvisionalCacheControl)
        and not _block_has_one_hour_control(control)
    ):
        return True
    if _attribute_or_key(block, "type") != "tool_result":
        return False
    return any(map(_block_has_short_cache_control, _as_object_list(_attribute_or_key(block, "content")) or ()))


def _message_has_short_cache_control(
    message: AllMessageValues,
    answered_tool_ids: Container[str],
    route: MarkRoute = "messages",
    leading: bool = True,
) -> bool:
    if any(map(_block_has_short_cache_control, _client_marked_blocks(message, route, leading))):
        return True
    return any(
        _block_has_short_cache_control(call) and _tool_call_carries_cache_breakpoint(call, answered_tool_ids)
        for call in _as_object_list(_attribute_or_key(message, "tool_calls")) or ()
    )


def _ids_after_first_short_cache_control(
    ordered: Sequence[AllMessageValues], answered_tool_ids: Container[str], leading_short: bool, route: MarkRoute
) -> frozenset[int]:
    leading_count: Final = _leading_system_count(ordered)
    first_short: Final = (
        -1
        if leading_short
        else next(
            (
                index
                for index, message in enumerate(ordered)
                if _message_has_short_cache_control(message, answered_tool_ids, route, index < leading_count)
            ),
            len(ordered),
        )
    )
    return frozenset(map(id, ordered[first_short + 1 :]))


def _control_without_ttl(control: ChatCompletionCachedContent) -> ChatCompletionCachedContent:
    return cast(  # cast-ok: the same cache-control dictionary minus its ttl
        ChatCompletionCachedContent, {key: value for key, value in control.items() if key != "ttl"}
    )


def _last_one_hour_cache_control_index(
    messages: Sequence[AllMessageValues], answered_tool_ids: Container[str] = frozenset(), route: MarkRoute = "messages"
) -> int:
    leading_count: Final = _leading_system_count(messages)
    return next(
        (
            index
            for index in reversed(range(len(messages)))
            if _message_has_one_hour_cache_control(messages[index], answered_tool_ids, route, index < leading_count)
        ),
        -1,
    )


def _developer_as_system(message: AllMessageValues) -> AllMessageValues:
    if string_field(message, "role") != "developer":
        return message
    return cast(  # cast-ok: the system message the provider transform maps a developer message to
        AllMessageValues, {**message, "role": "system"}
    )


def _messages_in_cache_order(
    messages: Sequence[AllMessageValues],
    model: str | None,
    provider: str | None,
    provisional_order: ProvisionalCacheOrder | None,
) -> Sequence[AllMessageValues]:
    complete: Final = messages if provisional_order is None else provisional_order.with_omitted_messages(messages)
    if model is None:
        return complete
    converse: Final = _uses_bedrock_converse(model, provider)
    if not converse and not _builds_anthropic_messages(model, provider):
        return complete
    translated: Final = tuple(map(_developer_as_system, complete))
    _, conversation = split_leading_system_run(translated)
    if not any(string_field(turn, "role") == "system" for turn in conversation):
        return complete
    if any(string_field(turn, "role") is None for turn in conversation):
        return complete

    normalized: Final = (
        translated if provisional_order is None else tuple(map(provisional_order.normalized_for_placement, translated))
    )
    originals_by_id: Final = {id(message): original for message, original in zip(normalized, complete, strict=True)}
    return tuple(
        originals_by_id[id(message)] for message in _adapter_cache_message_order(normalized, model, provider, converse)
    )


def _messages_route_forwards_top_level_cache_control(model: str | None, provider: str | None) -> bool:
    """Bedrock Invoke strips the top-level ``cache_control``, so it marks nothing there."""
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    served: Final = provider or (_served_provider_for_model(model) if model is not None else None)
    if model is None or served not in LlmProviders._value2member_map_:
        return True
    config: Final = ProviderConfigManager.get_provider_anthropic_messages_config(model, LlmProviders(served))
    allowed: Final[object] = getattr(config, "BEDROCK_INVOKE_ALLOWED_TOP_LEVEL_FIELDS", None)
    return not isinstance(allowed, frozenset) or "cache_control" in allowed


def _mark_route(
    model: str | None, provider: str | None, converse_marks: bool = False, responses_items: bool = False
) -> MarkRoute:
    """Which transformation decides the client marks a request keeps.

    A request with no model is a ``/v1/messages`` body, sent as the client wrote it, and
    ``responses_items`` says the messages are Responses input items the bridge has yet to rebuild.
    """
    if converse_marks or (model is not None and _uses_bedrock_converse(model, provider)):
        return "converse"
    if model is None or not _builds_anthropic_messages(model, provider):
        return "messages"
    if _chat_route_strips_billing_metadata(model, provider):
        return "responses_stripped" if responses_items else "chat_stripped"
    return "responses" if responses_items else "chat"


def _chat_route_strips_billing_metadata(model: str, provider: str | None) -> bool:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    try:
        served_model, served, _, _ = get_llm_provider(model=model, custom_llm_provider=provider)
        config: Final = ProviderConfigManager.get_provider_chat_config(
            model=served_model, provider=LlmProviders(served)
        )
    except (BadRequestError, ValueError):
        return False
    return isinstance(config, AnthropicConfig) and config.should_strip_billing_metadata()


def _system_blocks_sent_on_messages_route(
    blocks: Sequence[object], model: str | None, provider: str | None
) -> Sequence[object]:
    """The ``system`` blocks of a ``/v1/messages`` body the provider request keeps.

    A provider that rejects the billing header has it stripped, and one reached through the
    chat adapter loses a leading Claude Code billing header.
    """
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    served: Final = provider or (_served_provider_for_model(model) if model is not None else None)
    if model is None or served not in LlmProviders._value2member_map_:
        return blocks
    config: Final = ProviderConfigManager.get_provider_anthropic_messages_config(model, LlmProviders(served))
    if config is None:
        return _as_object_list(system_without_claude_code_billing_header(list(blocks))) or ()
    if not isinstance(config, AnthropicMessagesConfig) or not config.should_strip_billing_metadata():
        return blocks
    return tuple(block for block in blocks if not _is_billing_metadata_text(_attribute_or_key(block, "text")))


def _messages_mark_route(model: str | None, provider: str | None) -> MarkRoute:
    """Which marks of a ``/v1/messages`` body's ``messages`` the provider request keeps.

    A provider that rejects the billing header hoists the leading system entries into
    ``system`` and strips the header there.
    """
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    if model is None:
        return "messages"
    if _uses_bedrock_converse(model, provider):
        return "messages_converse"
    served: Final = provider or _served_provider_for_model(model)
    if served not in LlmProviders._value2member_map_:
        return "messages"
    config: Final = ProviderConfigManager.get_provider_anthropic_messages_config(model, LlmProviders(served))
    strips: Final = isinstance(config, AnthropicMessagesConfig) and config.should_strip_billing_metadata()
    return "messages_stripped" if strips else "messages"


def _uses_bedrock_converse(model: str, provider: str | None) -> bool:
    if (provider or _served_provider_for_model(model)) != "bedrock":
        return False
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    return BedrockModelInfo.get_bedrock_route(model) in ("converse", "converse_like")


def _adapter_cache_message_order(
    messages: Sequence[AllMessageValues], model: str, provider: str | None, converse: bool
) -> Sequence[AllMessageValues]:
    if converse:
        from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

        return AmazonConverseConfig().cache_message_order(messages)
    from litellm.utils import supports_mid_conversation_system

    return anthropic_cache_message_order(
        messages, supports_mid_conversation_system=supports_mid_conversation_system(model, provider)
    )


def _control_with_minimum_ttl(
    control: ChatCompletionCachedContent | None, later_one_hour: bool
) -> ChatCompletionCachedContent:
    defaulted: Final = control or ChatCompletionCachedContent(type="ephemeral")
    if later_one_hour and defaulted.get("ttl") != "1h":
        return {**defaulted, "ttl": "1h"}
    return defaulted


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
        provisional: Final = non_default_params.pop(PROVISIONAL_CACHE_ORDER, None)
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
            if not openai_dialect and message_points and _translates_prompt_cache_breakpoint(model, custom_llm_provider)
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
        extra_body: Final = _validated_object_mapping(request_params.get("extra_body")) or {}
        trailing_one_hour: Final = (
            _attribute_or_key(extra_body.get("cache_control", request_params.get("cache_control")), "ttl") == "1h"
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
            trailing_one_hour=trailing_one_hour,
            model=model,
            provider=custom_llm_provider,
            provisional_order=provisional if isinstance(provisional, ProvisionalCacheOrder) else None,
            carry_short_injections=any(
                _block_has_one_hour_control(point.get("control")) for point in carried_message_points
            ),
            responses_items=carry_unmatched,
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
                trailing_one_hour
                or (
                    bool(remaining_points)
                    and _last_one_hour_cache_control_index(
                        processed_messages,
                        answered_tool_ids,
                        _mark_route(model, custom_llm_provider, responses_items=carry_unmatched),
                    )
                    >= 0
                ),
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
            return hosted_flag and not _translates_prompt_cache_breakpoint(model, custom_llm_provider)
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
        remaining_points: Sequence[CacheControlInjectionPoint],
        breakpoints_on_wire: int,
        openai_dialect: bool,
        later_one_hour: bool,
    ) -> tuple[CacheControlInjectionPoint, ...]:
        """A ``tool_config`` point becomes a cachePoint the Bedrock converse transform never
        counts against the cap, so it is forwarded only while the wire still has a slot."""
        if openai_dialect:
            return tuple(remaining_points)
        if breakpoints_on_wire >= MAX_CACHE_CONTROL_BLOCKS:
            return tuple(point for point in remaining_points if point["location"] != "tool_config")
        if not later_one_hour:
            return tuple(remaining_points)
        return tuple(
            {**point, "control": _control_with_minimum_ttl(point.get("control"), True)}
            if point["location"] == "tool_config"
            else point
            for point in remaining_points
        )

    @staticmethod
    def _apply_message_injections(
        points: Sequence[CacheControlMessageInjectionPoint],
        messages: list[AllMessageValues],
        max_blocks: int,
        openai_dialect: bool = False,
        answered_tool_ids: frozenset[str] | None = None,
        trailing_one_hour: bool = False,
        model: str | None = None,
        provider: str | None = None,
        provisional_order: ProvisionalCacheOrder | None = None,
        carry_short_injections: bool = False,
        leading_short_mark: bool = False,
        converse_marks: bool = False,
        responses_items: bool = False,
        messages_route: MarkRoute | None = None,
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
        route: Final = messages_route or _mark_route(model, provider, converse_marks, responses_items)
        # A client's shorter mark is never rewritten, so a one-hour point landing after it
        # is placed at the default TTL instead of drawing the provider's ordering error.
        injects_one_hour: Final = not openai_dialect and any(
            _block_has_one_hour_control(point.get("control")) for point in points
        )
        after_client_short_ids: Final = (
            _ids_after_first_short_cache_control(
                _messages_in_cache_order(messages, model, provider, provisional_order),
                client_answers,
                leading_short_mark,
                route,
            )
            if injects_one_hour
            else frozenset[int]()
        )
        short_injections: tuple[tuple[int, ChatCompletionCachedContent], ...] = ()  # rebind-ok: at most four placements

        limit_reached = False
        for point in points:
            if used_blocks >= max_blocks:
                limit_reached = True
                break

            control: ChatCompletionCachedContent = point.get("control", None) or ChatCompletionCachedContent(
                type="ephemeral"
            )
            short = not openai_dialect and control.get("ttl") != "1h"
            placed_control = provisional_cache_control(control) if short and carry_short_injections else control

            for target_index in AnthropicCacheControlHook._resolve_target_indices(point=point, messages=messages):
                if used_blocks >= max_blocks:
                    limit_reached = True
                    break

                if AnthropicCacheControlHook._message_has_cache_control(messages[target_index], client_answers):
                    # Client already marked this message; don't overwrite it.
                    continue

                messages[target_index] = AnthropicCacheControlHook._safe_insert_cache_control_in_message(
                    messages[target_index],
                    _control_without_ttl(control)
                    if id(messages[target_index]) in after_client_short_ids
                    else placed_control,
                    openai_dialect,
                )
                if AnthropicCacheControlHook._message_has_cache_control(messages[target_index], client_answers):
                    used_blocks += 1
                    if short:
                        short_injections = (*short_injections, (target_index, control))

            if limit_reached:
                break

        if limit_reached:
            verbose_logger.warning(
                "AnthropicCacheControlHook: Reached the provider limit of %s cache breakpoints. Skipping further injection.",
                MAX_CACHE_CONTROL_BLOCKS,
            )

        may_promote_carried: Final = not openai_dialect and any(
            _block_has_one_hour_control(point.get("control")) for point in points
        )
        if short_injections or may_promote_carried:
            ordered: Final = _messages_in_cache_order(messages, model, provider, provisional_order)
            last_one_hour: Final = (
                len(ordered)
                if trailing_one_hour
                else _last_one_hour_cache_control_index(ordered, client_answers, route)
            )
            earlier_message_ids: Final = frozenset(map(id, ordered[: max(0, last_one_hour)]))
            for target_index, injected_control in short_injections:
                if id(messages[target_index]) in earlier_message_ids:
                    AnthropicCacheControlHook._safe_insert_cache_control_in_message(
                        messages[target_index], _control_with_minimum_ttl(injected_control, True)
                    )
            return list(_promote_carried_marks(messages, earlier_message_ids)) if may_promote_carried else messages

        return messages

    @staticmethod
    def _resolve_target_indices(
        point: CacheControlMessageInjectionPoint, messages: list[AllMessageValues]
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
        targetted_role: Final = point.get("role", None)
        if targetted_role is not None:
            return [idx for idx, msg in enumerate(messages) if msg.get("role") == targetted_role]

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
        trailing_one_hour: bool = False,
        model: str | None = None,
        provider: str | None = None,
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
        client_system_blocks: Final = _as_object_list(processed_system) or ()
        system_blocks: Final = sum(1 for block in client_system_blocks if _carries_cache_breakpoint(block))
        client_system_is_short: Final = any(
            map(
                _block_has_short_cache_control,
                _system_blocks_sent_on_messages_route(client_system_blocks, model, provider),
            )
        )
        system_target: Final = isinstance(processed_system, str) or (
            isinstance(processed_system, list) and bool(processed_system) and isinstance(processed_system[-1], dict)
        )
        inject_system: Final = (
            bool(system_points) and system_target and not system_blocks and message_blocks < max_blocks
        )

        for i, msg in enumerate(processed_messages):
            content = msg.get("content")
            if isinstance(content, str):
                processed_messages[i] = {**msg, "content": [{"type": "text", "text": content}]}

        messages_route: Final = _messages_mark_route(model, provider)
        converse: Final = messages_route == "messages_converse"
        injected_messages: Final = AnthropicCacheControlHook._apply_message_injections(
            points=message_points,
            messages=cast(list[AllMessageValues], processed_messages),
            max_blocks=max_blocks - system_blocks - int(inject_system),
            openai_dialect=openai_dialect,
            trailing_one_hour=trailing_one_hour,
            leading_short_mark=client_system_is_short,
            converse_marks=converse,
            messages_route=messages_route,
        )
        later_one_hour: Final = not openai_dialect and (
            trailing_one_hour
            or (
                bool(system_points or remaining_points)
                and _last_one_hour_cache_control_index(injected_messages, route=messages_route) >= 0
            )
        )
        if inject_system:
            control: Final = _control_with_minimum_ttl(
                system_points[0].get("control"),
                later_one_hour,
            )
            if isinstance(processed_system, str):
                processed_system = [
                    AnthropicCacheControlHook._system_block_with_breakpoint(
                        AnthropicSystemMessageContent(type="text", text=processed_system), control, openai_dialect
                    )
                ]
            elif isinstance(processed_system, list):
                processed_system[-1] = AnthropicCacheControlHook._system_block_with_breakpoint(
                    processed_system[-1], control, openai_dialect
                )
        system_blocks_for_ttl: Final[object] = processed_system
        forwarded_points: Final = AnthropicCacheControlHook._points_with_a_slot_left(
            remaining_points,
            AnthropicCacheControlHook.count_request_cache_breakpoints(injected_messages, processed_system)
            + external_breakpoints,
            openai_dialect,
            later_one_hour
            or any(
                map(
                    _block_has_one_hour_cache_control,
                    _system_blocks_sent_on_messages_route(
                        _as_object_list(system_blocks_for_ttl) or (), model, provider
                    ),
                )
            ),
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
        otherwise left off. Builds copies because config-owned point dicts are shared
        across requests.
        """
        with_dialect: Final = AnthropicCacheControlHook._stamped_with_dialect(
            points, model, custom_llm_provider, api_base, prompt_cache_options, model_info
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
                    )
                    for model in models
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
            non_default_params["cache_control_injection_points"] = (
                AnthropicCacheControlHook._stamped(stamped, CUSTOM_LLM_PROVIDER_STAMP, custom_llm_provider)
                if custom_llm_provider is not None and _marks_a_server_tool_call(messages)
                else stamped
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
            trailing_one_hour=_attribute_or_key(cache_control, "ttl") == "1h"
            and _messages_route_forwards_top_level_cache_control(model, custom_llm_provider),
            model=model,
            provider=custom_llm_provider,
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
