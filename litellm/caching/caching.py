# +-----------------------------------------------+
# |                                               |
# |           Give Feedback / Get Help            |
# | https://github.com/BerriAI/litellm/issues/new |
# |                                               |
# +-----------------------------------------------+
#
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import ast
import hashlib
import json
import logging
import math
import time
import traceback
from collections.abc import Awaitable, Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._internal_context import current_service_target, service_target
from litellm._logging import verbose_logger
from litellm.constants import (
    CACHE_ENTRY_PROMPT_FOLLOWS_KEY,
    CACHE_ENTRY_STREAM_LOGPROBS_KEY,
    CACHED_STREAMING_CHUNK_DELAY,
    CALLER_MESSAGE_COUNT_KEY,
    EXACT_CACHE_NO_PARTITION,
    EXACT_CACHE_PARTITION_METADATA_KEY,
    JWT_SESSION_KEY_PREFIX,
    LITELLM_MODEL_PREFIX_HIDDEN_PARAM,
    SEMANTIC_CACHE_POLICY_KEY,
)
from litellm.integrations.otel.runtime import phase_span
from litellm.litellm_core_utils.core_helpers import as_str_mapping, has_attributes, require_attributes
from litellm.litellm_core_utils.hidden_params import recorded_model_prefix
from litellm.litellm_core_utils.model_param_helper import (
    ModelParamHelper,
    embeds_thought_signature_in_tool_call_id,
    peek_reasoning_summary_aliases,
)
from litellm.litellm_core_utils.per_call_pricing import unmarked_model_info
from litellm.llms.base_llm.embedding.transformation import extra_body_for_inputs, has_request_items
from litellm.types.caching import *
from litellm.types.caching import CallerMessageCount
from litellm.types.litellm_params import prompt_management_applied
from litellm.types.semantic_cache import response_cache_policy_ttl, semantic_cache_policy
from litellm.types.utils import (
    EmbeddingResponse,
    ModelResponse,
    RebuiltStreamLogprobs,
    Usage,
    is_litellm_owned_kwarg,
)

from .azure_blob_cache import AzureBlobCache
from .base_cache import BaseCache, response_cache_entry_is_fresh
from .dual_cache import DualCache
from .gcs_cache import GCSCache
from .in_memory_cache import InMemoryCache
from .qdrant_semantic_cache import QdrantSemanticCache
from .redis_cache import RedisCache, log_redis_failure
from .redis_cluster_cache import RedisClusterCache
from .redis_semantic_cache import RedisSemanticCache
from .s3_cache import S3Cache

RESPONSE_CACHE_TARGET: Final = "llm_response"
_SHARED_DEFAULT_CALL_TYPES: Final = list(DEFAULT_CACHING_SUPPORTED_CALL_TYPES)
_IN_MEMORY_TIER_CACHE_TYPES: Final = (LiteLLMCacheType.LOCAL, LiteLLMCacheType.REDIS)
_REQUEST_TTL_TYPES: Final = (int, float, str)
_ALWAYS_KEYED_PROVIDER_PARAMS: Final = frozenset(
    {
        "continuation_token",
        "return_prompt_text",
        "return_token_ids",
        "responseFormat",
        "generationConfig",
        "generation_config",
    }
)
_DECODED_LITERAL: Final = TypeAdapter(object)
_REDIS_STARTUP_NODES_ADAPTER: Final = TypeAdapter(
    list[dict[str, object]], config=ConfigDict(strict=True, hide_input_in_errors=True)
)


class _SupportsAsyncPing(Protocol):
    @property
    def ping(self) -> Callable[[], Awaitable[object]] | None: ...


class _SupportsAsyncDeleteCacheKeys(Protocol):
    @property
    def delete_cache_keys(self) -> Callable[[object], Awaitable[object]] | None: ...


class _SupportsModelDump(Protocol):
    def model_dump(self) -> object: ...


class _SupportsFieldLookup(Protocol):
    def get(self, key: str, /) -> object: ...


class _SupportsEmbeddingData(Protocol):
    @property
    def data(self) -> Sequence[object]: ...


class _UnvalidatedCachedEmbedding(TypedDict):
    embedding: ReadOnly[object]
    index: ReadOnly[object]
    model: ReadOnly[str | None]
    prompt_tokens: ReadOnly[int | None]
    prompt_tokens_details: ReadOnly[Mapping[str, object] | None]
    format_version: ReadOnly[int]
    object: ReadOnly[object]
    litellm_model_prefix: ReadOnly[str | None]


def _embedding_item(response: _SupportsEmbeddingData, index: int) -> object:
    return response.data[index]


def _embedding_fields(embedding_response: object) -> _SupportsFieldLookup:
    mapping: Final = as_str_mapping(embedding_response)
    if mapping is not None and isinstance(embedding_response, dict):
        return mapping
    if has_attributes(embedding_response, _SupportsModelDump, "model_dump"):
        return require_attributes(embedding_response.model_dump(), _SupportsFieldLookup, "get")
    return vars(embedding_response)


def _extra_body_mapping(raw_extra_body: object) -> Mapping[str, object] | None:
    mapping: Final = as_str_mapping(raw_extra_body)
    return mapping if isinstance(raw_extra_body, dict) else None


def _concrete_sequence(value: object) -> Sequence[object] | None:
    if not isinstance(value, (list, tuple)):
        return None
    return cast(Sequence[object], value)  # cast-ok: isinstance leaves the item type unknown


def _extra_body_pair(item: object) -> tuple[str, object] | None:
    pair: Final = item if isinstance(item, str) else _concrete_sequence(item)
    if pair is None or len(pair) != 2:
        return None
    key: Final = pair[0]
    return (key, pair[1]) if isinstance(key, str) else None


def _extra_body_from_pairs(raw_extra_body: object) -> Mapping[str, object] | None:
    items: Final = _concrete_sequence(raw_extra_body)
    if items is None:
        return None
    pairs: Final = tuple(pair for pair in map(_extra_body_pair, items) if pair is not None)
    return dict(pairs) if len(pairs) == len(items) else None


def _extra_body_beyond_always_keyed_params(raw_extra_body: object) -> Mapping[str, object]:
    mapping: Final = as_str_mapping(raw_extra_body)
    extra_body: Final = mapping if mapping is not None else _extra_body_from_pairs(raw_extra_body)
    if extra_body is None:
        return {}
    token_ids_keyed_separately: Final = isinstance(raw_extra_body, dict)
    return {
        key: value
        for key, value in extra_body.items()
        if key not in _ALWAYS_KEYED_PROVIDER_PARAMS or (not token_ids_keyed_separately and value)
    }


def _keyed_provider_params_in_extra_body(kwargs: Mapping[str, object]) -> str:
    extra_body: Final = _extra_body_mapping(kwargs.get("extra_body"))
    if extra_body is None:
        return ""
    return "".join(
        f"extra_body.{param}: {extra_body[param]}"
        for param in sorted(_ALWAYS_KEYED_PROVIDER_PARAMS)
        if extra_body.get(param)
    )


_REPR_WALK_MAX_DEPTH: Final = 32
_LARGE_STR_CHARS: Final = 64 * 1024
_RECURSIVE_REPR_PLACEHOLDERS: Final[Mapping[type, str]] = MappingProxyType(
    {dict: "{...}", list: "[...]", tuple: "(...)"}
)
_WALKED_TYPES: Final = frozenset(_RECURSIVE_REPR_PLACEHOLDERS)
_NO_IDS: Final[frozenset[int]] = frozenset()


def _container_children(value: object) -> Iterable[object]:
    match value:
        case dict():
            return cast(dict[object, object], value).values()  # cast-ok: an exact dict of unknown key/value types
        case list() | tuple():
            return cast(Iterable[object], value)  # cast-ok: an exact list or tuple of unknown items
        case _:
            return ()


def _ids_to_walk(value: object, path: frozenset[int], depth: int) -> frozenset[int]:
    value_type: Final = type(value)
    if value_type is str:
        return frozenset((id(value),)) if len(cast(str, value)) > _LARGE_STR_CHARS else _NO_IDS  # cast-ok: exact str
    if value_type not in _WALKED_TYPES or depth >= _REPR_WALK_MAX_DEPTH:
        return _NO_IDS
    if id(value) in path:
        return frozenset((id(value),))
    inner_path: Final = path | frozenset((id(value),))
    below: Final = _NO_IDS.union(*(_ids_to_walk(child, inner_path, depth + 1) for child in _container_children(value)))
    return below | frozenset((id(value),)) if below else _NO_IDS


def _repr_items_fragments(
    items: Iterable[object], walk: frozenset[int], seen: frozenset[int], depth: int
) -> Iterator[str]:
    for index, item in enumerate(items):
        if index:
            yield ", "
        yield from _repr_fragments(item, walk, seen, depth)


def _repr_entries_fragments(
    entries: Iterable[tuple[object, object]], walk: frozenset[int], seen: frozenset[int], depth: int
) -> Iterator[str]:
    for index, (key, item) in enumerate(entries):
        if index:
            yield ", "
        yield repr(key)
        yield ": "
        yield from _repr_fragments(item, walk, seen, depth)


def _repr_fragments(value: object, walk: frozenset[int], seen: frozenset[int], depth: int) -> Iterator[str]:
    """Yields repr(value) in pieces, byte for byte, so cache keys stay stable without building one huge string"""
    placeholder: Final = _RECURSIVE_REPR_PLACEHOLDERS.get(type(value))
    if placeholder is None:
        yield repr(value)
        return
    if id(value) in seen:
        yield placeholder
        return
    if id(value) not in walk or depth >= _REPR_WALK_MAX_DEPTH:
        yield repr(value)
        return
    inner_seen: Final = seen | frozenset((id(value),))
    match value:
        case dict():
            yield "{"
            yield from _repr_entries_fragments(
                cast(dict[object, object], value).items(),  # cast-ok: an exact dict of unknown key/value types
                walk,
                inner_seen,
                depth + 1,
            )
            yield "}"
        case list():
            yield "["
            yield from _repr_items_fragments(
                cast(list[object], value),  # cast-ok: an exact list of unknown items
                walk,
                inner_seen,
                depth + 1,
            )
            yield "]"
        case tuple():
            items: Final = cast(tuple[object, ...], value)  # cast-ok: an exact tuple of unknown items
            yield "("
            yield from _repr_items_fragments(items, walk, inner_seen, depth + 1)
            yield ",)" if len(items) == 1 else ")"
        case _:
            yield repr(value)


def _level_holds_large_str(level: tuple[object, ...], visited: frozenset[int], depth: int) -> bool:
    if not level or depth > _REPR_WALK_MAX_DEPTH:
        return False
    if any(type(item) is str and len(item) > _LARGE_STR_CHARS for item in level):
        return True
    fresh: Final = {id(item): item for item in level if type(item) in _WALKED_TYPES and id(item) not in visited}
    dicts: Final = cast(  # cast-ok: the comprehension keeps only exact dicts
        "Iterable[dict[object, object]]", [item for item in fresh.values() if type(item) is dict]
    )
    sequences: Final = [item for item in fresh.values() if type(item) is not dict]
    children: Final = (
        *chain.from_iterable(map(dict[object, object].values, dicts)),
        *chain.from_iterable(cast(list[Iterable[object]], sequences)),  # cast-ok: exact lists and tuples
    )
    return _level_holds_large_str(children, visited.union(fresh), depth + 1)


def _format_fragments(value: object) -> Iterator[str]:
    if type(value) not in _WALKED_TYPES:
        yield f"{value}"
        return
    if not _level_holds_large_str((value,), _NO_IDS, 0):
        yield repr(value)
        return
    yield from _repr_fragments(value, _ids_to_walk(value, _NO_IDS, 0), _NO_IDS, 0)


def _hash_cache_key_fragments(fragments: Iterable[str]) -> str:
    digest: Final = hashlib.sha256()
    for fragment in fragments:
        digest.update(fragment.encode())
    hash_hex: Final = digest.hexdigest()
    verbose_logger.debug("Hashed cache key (SHA-256): %s", hash_hex)
    return hash_hex


@contextmanager
def response_cache_phase(operation: Literal["get", "set"]) -> Generator[None]:
    """The ``cache.get llm_response`` / ``cache.set llm_response`` span a response-cache read or write runs
    inside, so its datastore spans nest under it and read by purpose. Entered by the facade methods so every
    caller gets it (the native bridge calls them straight); a call already inside the phase keeps it."""
    if current_service_target() == RESPONSE_CACHE_TARGET:
        yield
        return
    with phase_span(f"cache.{operation} {RESPONSE_CACHE_TARGET}"), service_target(RESPONSE_CACHE_TARGET):
        yield


def print_verbose(print_statement: object):
    try:
        verbose_logger.debug(print_statement)
        if litellm.set_verbose:
            print(print_statement)  # noqa: T201
    except Exception:
        pass


class CacheMode(str, Enum):
    default_on = "default_on"
    default_off = "default_off"


#### LiteLLM.Completion / Embedding Cache ####
def _is_conversation_item(item: object) -> bool:
    if isinstance(item, BaseModel):
        return True
    if not isinstance(item, Mapping):
        return False
    block: Final = cast(Mapping[str, object], item)  # cast-ok: isinstance leaves the key and value types unknown
    return block.get("type") not in ("file", "text")


def _trusted_caller_message_count(controls: object) -> int | None:
    fields: Final = as_str_mapping(controls)
    stamped: Final = fields.get(CALLER_MESSAGE_COUNT_KEY) if fields is not None else None
    return stamped.count if isinstance(stamped, CallerMessageCount) else None


def responses_input_message_count(input_items: object) -> int | None:
    if not isinstance(input_items, list):
        return None
    items: Final = cast(list[object], input_items)  # cast-ok: isinstance leaves the element type unknown
    return sum(1 for item in items if _is_conversation_item(item))


def _request_message_count(kwargs: Mapping[str, object]) -> int:
    """A count a bridge stamped for its caller, else Chat and Messages API `messages`, else Responses API `input`
    items; embedding strings and blocks count as none"""
    caller_count: Final = _trusted_caller_message_count(kwargs.get("cache"))
    if caller_count is not None:
        return caller_count
    messages: Final = kwargs.get("messages")
    if isinstance(messages, list):
        return len(messages)
    return responses_input_message_count(kwargs.get("input")) or 0


def with_caller_message_count(request_kwargs: Mapping[str, object], count: int | None) -> Mapping[str, object]:
    """The `cache` kwarg a bridge's inner call takes so `max_messages` counts what the caller sent, keeping a count
    an outer bridge already stamped"""
    controls: Final = request_kwargs.get("cache")
    if count is None or _trusted_caller_message_count(controls) is not None:
        return MappingProxyType({})
    fields: Final[Mapping[str, object] | None] = MappingProxyType({}) if controls is None else as_str_mapping(controls)
    if fields is None:
        return MappingProxyType({})
    return MappingProxyType({"cache": {**fields, CALLER_MESSAGE_COUNT_KEY: CallerMessageCount(count=count)}})


_PER_INPUT_EXTRA_BODY_PROVIDERS: Final = frozenset(("gemini", "vertex_ai", "vertex_ai_beta"))


@dataclass(frozen=True, slots=True)
class SerializedResponse:
    response: str | Mapping[str, object]
    model_prefix: str | None
    stream_logprobs: Sequence[Mapping[str, object] | None] | None = None


def _rebuilt_logprobs(choice: object) -> RebuiltStreamLogprobs | None:
    logprobs: Final = getattr(choice, "logprobs", None)
    return logprobs if isinstance(logprobs, RebuiltStreamLogprobs) else None


def _serialized_whole(result: BaseModel) -> SerializedResponse:
    return SerializedResponse(
        response=result.model_dump_json(exclude_unset=True), model_prefix=recorded_model_prefix(result)
    )


def serialized_response(result: BaseModel) -> SerializedResponse:
    """Logprobs rebuilt from a stream are stored beside the response, where a proxy older than them does not look:
    it would send them all on its first chunk, ahead of a guardrail that stops the stream."""
    if not isinstance(result, ModelResponse):
        return _serialized_whole(result)
    rebuilt: Final = tuple(map(_rebuilt_logprobs, result.choices))
    if not any(rebuilt):
        return _serialized_whole(result)
    without_logprobs: Final = result.model_copy(
        update={
            "choices": [
                choice if logprobs is None else choice.model_copy(update={"logprobs": None})
                for choice, logprobs in zip(result.choices, rebuilt, strict=True)
            ]
        }
    )
    return SerializedResponse(
        response=without_logprobs.model_dump_json(exclude_unset=True),
        model_prefix=recorded_model_prefix(result),
        stream_logprobs=[
            None if logprobs is None else logprobs.model_dump(mode="json", exclude_unset=True) for logprobs in rebuilt
        ],
    )


def _stored_response_fields(result: object) -> Mapping[str, object]:
    if not isinstance(result, SerializedResponse):
        return {"response": result}
    return {
        "response": result.response,
        **({} if result.model_prefix is None else {LITELLM_MODEL_PREFIX_HIDDEN_PARAM: result.model_prefix}),
        **({} if result.stream_logprobs is None else {CACHE_ENTRY_STREAM_LOGPROBS_KEY: result.stream_logprobs}),
    }


def _stored_entry_fields(entry: Mapping[str, object]) -> Mapping[str, object]:
    model_prefix: Final = entry.get(LITELLM_MODEL_PREFIX_HIDDEN_PARAM)
    return {
        **({LITELLM_MODEL_PREFIX_HIDDEN_PARAM: model_prefix} if isinstance(model_prefix, str) else {}),
        **({CACHE_ENTRY_PROMPT_FOLLOWS_KEY: True} if entry.get(CACHE_ENTRY_PROMPT_FOLLOWS_KEY) is True else {}),
    }


_STORED_CHOICES: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_STORED_STREAM_LOGPROBS: Final = TypeAdapter(tuple[Mapping[str, object] | None, ...])


def _with_stream_logprobs(response: Mapping[str, object], entry: Mapping[str, object]) -> Mapping[str, object]:
    try:
        choices: Final = _STORED_CHOICES.validate_python(response.get("choices"))
        stream_logprobs: Final = _STORED_STREAM_LOGPROBS.validate_python(entry.get(CACHE_ENTRY_STREAM_LOGPROBS_KEY))
    except ValidationError:
        return response
    if len(choices) != len(stream_logprobs):
        return response
    return {
        **response,
        "choices": [
            choice if logprobs is None else {**choice, "logprobs": logprobs}
            for choice, logprobs in zip(choices, stream_logprobs, strict=True)
        ],
    }


def _with_stored_entry_fields(response: object, entry: Mapping[str, object]) -> object:
    fields: Final = as_str_mapping(response)
    if fields is None:
        return response
    stored: Final = _stored_entry_fields(entry)
    if not stored and CACHE_ENTRY_STREAM_LOGPROBS_KEY not in entry:
        return response
    return {**_with_stream_logprobs(fields, entry), **stored}


_REQUEST_TOOLS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def prompt_is_filled_after_the_cache_lookup(model: object, request_kwargs: Mapping[str, object]) -> bool:
    from litellm.litellm_core_utils.litellm_logging import prompt_management_hooks_will_run

    if request_kwargs.get("litellm_system_prompt"):
        return True
    if prompt_management_applied(request_kwargs):
        return False
    raw_tools: Final = request_kwargs.get("tools")
    try:
        tools: Final = None if raw_tools is None else _REQUEST_TOOLS.validate_python(raw_tools)
    except ValidationError:
        return True
    prompt_id: Final = request_kwargs.get("prompt_id")
    return prompt_management_hooks_will_run(
        non_default_params={**request_kwargs, "model": model},
        prompt_id=prompt_id if isinstance(prompt_id, str) else None,
        tools=tools,
    )


def has_per_input_extra_body(kwargs: Mapping[str, object]) -> bool:
    """Whether the call's ``extra_body`` holds a list its provider reads as one item per input."""
    model: Final = kwargs.get("model")
    if not isinstance(model, str) or not has_request_items(kwargs.get("extra_body")):
        return False
    custom_llm_provider: Final = kwargs.get("custom_llm_provider")
    api_base: Final = kwargs.get("api_base")
    try:
        provider: Final = litellm.get_llm_provider(
            model=model,
            custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
            api_base=api_base if isinstance(api_base, str) else None,
        )[1]
    except litellm.BadRequestError:
        return False
    return provider in _PER_INPUT_EXTRA_BODY_PROVIDERS


def kwargs_for_input(
    kwargs: Mapping[str, object], input: object, input_index: int
) -> dict[str, object]:  # mutable-ok: spread as the cache key kwargs
    """The call kwargs narrowed to one input and the ``extra_body`` item written for it, so a cached embedding is only
    reused for the same input under the same item."""
    litellm_params: Final = as_str_mapping(kwargs.get("litellm_params"))
    return {
        **kwargs,
        "input": input,
        **(
            {"litellm_params": {k: v for k, v in litellm_params.items() if k != "preset_cache_key"}}
            if litellm_params is not None
            else {}
        ),
        **(
            {"extra_body": extra_body_for_inputs(kwargs["extra_body"], (input_index,))}
            if has_per_input_extra_body(kwargs)
            else {}
        ),
    }


def _is_positive_finite_ttl(value: object) -> bool:
    if not isinstance(value, _REQUEST_TTL_TYPES) or type(value) not in _REQUEST_TTL_TYPES:
        return False
    try:
        seconds: Final = float(value)
    except (ValueError, OverflowError):
        return False
    return math.isfinite(seconds) and seconds > 0


def stamped_exact_cache_partition(request: object) -> str | None:
    """The exact-cache partition the proxy stamped on ``request`` metadata, or ``None`` when none was stamped."""
    fields: Final = as_str_mapping(request) or {}
    buckets: Final = (as_str_mapping(fields.get(name)) for name in ("litellm_metadata", "metadata"))
    partitions: Final = (bucket.get(EXACT_CACHE_PARTITION_METADATA_KEY) for bucket in buckets if bucket is not None)
    return next((partition for partition in partitions if isinstance(partition, str)), None)


_OBJECT_SEQ: Final = TypeAdapter(tuple[object, ...])


class _SupportsToolsAttr(Protocol):
    @property
    def tools(self) -> object: ...


class _SupportsFunctionsAttr(Protocol):
    @property
    def functions(self) -> object: ...


class _SupportsExtraBodyAttr(Protocol):
    @property
    def extra_body(self) -> object: ...


class _SupportsMessageAttr(Protocol):
    @property
    def message(self) -> object: ...


class _SupportsToolCallsAttr(Protocol):
    @property
    def tool_calls(self) -> object: ...


class _SupportsFunctionCallAttr(Protocol):
    @property
    def function_call(self) -> object: ...


class _SupportsTypeAttr(Protocol):
    @property
    def type(self) -> object: ...


class _SupportsCallIdAttr(Protocol):
    @property
    def call_id(self) -> object: ...


class _SupportsChoicesAttr(Protocol):
    @property
    def choices(self) -> object: ...


class _SupportsOutputAttr(Protocol):
    @property
    def output(self) -> object: ...


def _mapping_or_obj_has_tools(obj: object) -> bool:
    mapping: Final = as_str_mapping(obj)
    if mapping is not None:
        if mapping.get("tools") or mapping.get("functions"):
            return True
        nested: Final = as_str_mapping(mapping.get("extra_body"))
        return nested is not None and bool(nested.get("tools") or nested.get("functions"))
    if obj is None:
        return False
    if has_attributes(obj, _SupportsToolsAttr, "tools") and obj.tools:
        return True
    if has_attributes(obj, _SupportsFunctionsAttr, "functions") and obj.functions:
        return True
    if has_attributes(obj, _SupportsExtraBodyAttr, "extra_body"):
        nested_attr: Final = as_str_mapping(obj.extra_body)
        return nested_attr is not None and bool(nested_attr.get("tools") or nested_attr.get("functions"))
    return False


def _request_has_tools(kwargs: Mapping[str, object]) -> bool:
    """Check if request kwargs, extra_body, or nested param dictionaries contain tools or functions."""
    for key in (None, "extra_body", "optional_params", "data"):
        candidate = kwargs if key is None else kwargs.get(key)
        if candidate is not None and _mapping_or_obj_has_tools(candidate):
            return True
    return False


def _read_field(obj: object, name: str) -> object:
    mapping: Final = as_str_mapping(obj)
    if mapping is not None:
        return mapping.get(name)
    if name == "choices" and has_attributes(obj, _SupportsChoicesAttr, "choices"):
        return obj.choices
    if name == "output" and has_attributes(obj, _SupportsOutputAttr, "output"):
        return obj.output
    if name == "message" and has_attributes(obj, _SupportsMessageAttr, "message"):
        return obj.message
    if name == "tool_calls" and has_attributes(obj, _SupportsToolCallsAttr, "tool_calls"):
        return obj.tool_calls
    if name == "function_call" and has_attributes(obj, _SupportsFunctionCallAttr, "function_call"):
        return obj.function_call
    if name == "type" and has_attributes(obj, _SupportsTypeAttr, "type"):
        return obj.type
    if name == "call_id" and has_attributes(obj, _SupportsCallIdAttr, "call_id"):
        return obj.call_id
    return None


def _cached_response_has_tool_calls(cached_response: object) -> bool:
    """Check if cached response contains tool calls or function calls (Chat Completions or Responses API)."""
    choices: Final = _read_field(cached_response, "choices")
    if isinstance(choices, list):
        for choice in _OBJECT_SEQ.validate_python(choices):
            message = _read_field(choice, "message")
            if message is not None and (_read_field(message, "tool_calls") or _read_field(message, "function_call")):
                return True
    output: Final = _read_field(cached_response, "output")
    if isinstance(output, list):
        for item in _OBJECT_SEQ.validate_python(output):
            if _read_field(item, "type") in ("function_call", "tool_call", "custom_tool_call") or _read_field(
                item, "call_id"
            ):
                return True
    return False


class Cache:
    def __init__(
        self,
        type: LiteLLMCacheType | None = LiteLLMCacheType.LOCAL,
        mode: CacheMode
        | None = CacheMode.default_on,  # when default_on cache is always on, when default_off cache is opt in
        host: str | None = None,
        port: str | None = None,
        password: str | None = None,
        namespace: str | None = None,
        ttl: float | None = None,
        default_in_memory_ttl: float | None = None,
        default_in_redis_ttl: float | None = None,
        similarity_threshold: float | None = None,
        supported_call_types: list[CachingSupportedCallTypes] | None = _SHARED_DEFAULT_CALL_TYPES,
        # s3 Bucket, boto3 configuration
        azure_account_url: str | None = None,
        azure_blob_container: str | None = None,
        s3_bucket_name: str | None = None,
        s3_region_name: str | None = None,
        s3_api_version: str | None = None,
        s3_use_ssl: bool | None = True,
        s3_verify: bool | str | None = None,
        s3_endpoint_url: str | None = None,
        s3_aws_access_key_id: str | None = None,
        s3_aws_secret_access_key: str | None = None,
        s3_aws_session_token: str | None = None,
        s3_config: object | None = None,
        s3_path: str | None = None,
        gcs_bucket_name: str | None = None,
        gcs_path_service_account: str | None = None,
        gcs_path: str | None = None,
        redis_semantic_cache_embedding_model: str = "text-embedding-ada-002",
        redis_semantic_cache_index_name: str | None = None,
        valkey_semantic_cache_embedding_model: str = "text-embedding-ada-002",
        valkey_semantic_cache_index_name: str | None = None,
        redis_flush_size: int | None = None,
        redis_startup_nodes: Sequence[object] | None = None,
        disk_cache_dir: str | None = None,
        qdrant_api_base: str | None = None,
        qdrant_api_key: str | None = None,
        qdrant_collection_name: str | None = None,
        qdrant_quantization_config: str | None = None,
        qdrant_semantic_cache_embedding_model: str = "text-embedding-ada-002",
        qdrant_semantic_cache_vector_size: int | None = None,
        semantic_cache_embedding_max_input_tokens: int | None = None,
        semantic_cache_embedding_timeout: float | None = None,
        semantic_cache_scope: str = SemanticCacheScope.KEY.value,
        semantic_cache_allow_tools: bool = False,
        max_messages: int | None = 4,
        # GCP IAM authentication parameters
        gcp_service_account: str | None = None,
        gcp_ssl_ca_certs: str | None = None,
        _backend: BaseCache | None = None,
        excluded_call_types: Sequence[CachingSupportedCallTypes] | None = None,
        **kwargs,
    ):
        """
        Initializes the cache based on the given type.

        Args:
            type (str, optional): The type of cache to initialize. Can be "local", "redis", "redis-semantic", "qdrant-semantic" or "s3". Defaults to "local".

            # Redis Cache Args
            host (str, optional): The host address for the Redis cache. Required if type is "redis".
            port (int, optional): The port number for the Redis cache. Required if type is "redis".
            password (str, optional): The password for the Redis cache. Required if type is "redis".
            namespace (str, optional): The namespace for the Redis cache. Required if type is "redis".
            ttl (float, optional): The ttl for the Redis cache
            redis_flush_size (int, optional): The number of keys to flush at a time. Defaults to 1000. Only used if batch redis set caching is used.
            redis_startup_nodes (list, optional): The list of startup nodes for the Redis cache. Defaults to None.

            # Qdrant Cache Args
            qdrant_api_base (str, optional): The url for your qdrant cluster. Required if type is "qdrant-semantic".
            qdrant_api_key (str, optional): The api_key for the local or cloud qdrant cluster.
            qdrant_collection_name (str, optional): The name for your qdrant collection. Required if type is "qdrant-semantic".
            similarity_threshold (float, optional): The similarity threshold for semantic-caching, Required if type is "redis-semantic" or "qdrant-semantic".
            semantic_cache_embedding_max_input_tokens (int, optional): Truncate prompts to this many tokens before embedding them for semantic caching. Defaults to the embedding deployment's configured max_input_tokens.
            semantic_cache_embedding_timeout (float, optional): Seconds a semantic-cache lookup may spend embedding the prompt before it gives up and lets the request continue to the LLM. Defaults to SEMANTIC_CACHE_EMBEDDING_TIMEOUT_SECONDS.
            semantic_cache_scope (str, optional): "key" isolates semantic-cache buckets per key/team/org. "end_user" additionally isolates per end user (falls back to the key scope when the request carries no end-user id). Defaults to "key".
            max_messages (int, optional): Requests with more `messages` (or Responses API `input` items) than this are neither looked up nor stored, so long agent conversations never serve or create a cache entry. None disables the limit. Defaults to 4.

            # S3 Cache Args
            s3_bucket_name (str, optional): The bucket name for the s3 cache. Defaults to None.
            s3_region_name (str, optional): The region name for the s3 cache. Defaults to None.
            s3_api_version (str, optional): The api version for the s3 cache. Defaults to None.
            s3_use_ssl (bool, optional): The use ssl for the s3 cache. Defaults to True.
            s3_verify (bool, optional): The verify for the s3 cache. Defaults to None.
            s3_endpoint_url (str, optional): The endpoint url for the s3 cache. Defaults to None.
            s3_aws_access_key_id (str, optional): The aws access key id for the s3 cache. Defaults to None.
            s3_aws_secret_access_key (str, optional): The aws secret access key for the s3 cache. Defaults to None.
            s3_aws_session_token (str, optional): The aws session token for the s3 cache. Defaults to None.
            s3_config (dict, optional): The config for the s3 cache. Defaults to None.

            # GCS Cache Args
            gcs_bucket_name (str, optional): The bucket name for the gcs cache. Defaults to None.
            gcs_path_service_account (str, optional): Path to the service account json.
            gcs_path (str, optional): Folder path inside the bucket to store cache files.

            # Common Cache Args
            supported_call_types (list, optional): List of call types to cache for. Defaults to cache == on for all call types.
            excluded_call_types (Sequence, optional): Call types to drop from supported_call_types. Defaults to None.
            **kwargs: Additional keyword arguments for redis.Redis() cache

        Raises:
            ValueError: If an invalid cache type is provided.

        Returns:
            None. Cache is set as a litellm param
        """
        if _backend is not None:
            self.cache: BaseCache = _backend
        elif type == LiteLLMCacheType.REDIS:
            # Check REDIS_CLUSTER_NODES env var if no explicit startup nodes
            if not redis_startup_nodes:
                _env_cluster_nodes: Final = litellm.get_secret("REDIS_CLUSTER_NODES")
                if _env_cluster_nodes is not None and isinstance(_env_cluster_nodes, str):
                    redis_startup_nodes = _REDIS_STARTUP_NODES_ADAPTER.validate_python(json.loads(_env_cluster_nodes))

            if redis_startup_nodes:
                # Only pass GCP parameters if they are provided
                cluster_kwargs: Final = {
                    "host": host,
                    "port": port,
                    "password": password,
                    "redis_flush_size": redis_flush_size,
                    "namespace": namespace,
                    "startup_nodes": redis_startup_nodes,
                    **kwargs,
                }
                if gcp_service_account is not None:
                    cluster_kwargs["gcp_service_account"] = gcp_service_account
                if gcp_ssl_ca_certs is not None:
                    cluster_kwargs["gcp_ssl_ca_certs"] = gcp_ssl_ca_certs

                self.cache = RedisClusterCache(**cluster_kwargs)
            else:
                self.cache = RedisCache(
                    host=host,
                    port=port,
                    password=password,
                    redis_flush_size=redis_flush_size,
                    namespace=namespace,
                    **kwargs,
                )
        elif type == LiteLLMCacheType.REDIS_SEMANTIC:
            self.cache = RedisSemanticCache(
                host=host,
                port=port,
                password=password,
                similarity_threshold=similarity_threshold,
                embedding_model=redis_semantic_cache_embedding_model,
                index_name=redis_semantic_cache_index_name,
                embedding_max_input_tokens=semantic_cache_embedding_max_input_tokens,
                embedding_timeout=semantic_cache_embedding_timeout,
                **kwargs,
            )
        elif type == LiteLLMCacheType.VALKEY_SEMANTIC:
            # Imported here, not at module top, so the optional redis dependency
            # is only required when this backend is actually selected.
            from .valkey_semantic_cache import ValkeySemanticCache

            self.cache = ValkeySemanticCache(
                host=host,
                port=port,
                password=password,
                similarity_threshold=similarity_threshold,
                embedding_model=valkey_semantic_cache_embedding_model,
                index_name=valkey_semantic_cache_index_name,
                startup_nodes=redis_startup_nodes,
                embedding_max_input_tokens=semantic_cache_embedding_max_input_tokens,
                embedding_timeout=semantic_cache_embedding_timeout,
                **kwargs,
            )
        elif type == LiteLLMCacheType.QDRANT_SEMANTIC:
            self.cache = QdrantSemanticCache(
                qdrant_api_base=qdrant_api_base,
                qdrant_api_key=qdrant_api_key,
                collection_name=qdrant_collection_name,
                similarity_threshold=similarity_threshold,
                quantization_config=qdrant_quantization_config,
                embedding_model=qdrant_semantic_cache_embedding_model,
                vector_size=qdrant_semantic_cache_vector_size,
                embedding_max_input_tokens=semantic_cache_embedding_max_input_tokens,
                embedding_timeout=semantic_cache_embedding_timeout,
            )
        elif type == LiteLLMCacheType.LOCAL:
            self.cache = InMemoryCache.for_responses()
        elif type == LiteLLMCacheType.S3:
            self.cache = S3Cache(
                s3_bucket_name=s3_bucket_name,
                s3_region_name=s3_region_name,
                s3_api_version=s3_api_version,
                s3_use_ssl=s3_use_ssl,
                s3_verify=s3_verify,
                s3_endpoint_url=s3_endpoint_url,
                s3_aws_access_key_id=s3_aws_access_key_id,
                s3_aws_secret_access_key=s3_aws_secret_access_key,
                s3_aws_session_token=s3_aws_session_token,
                s3_config=s3_config,
                s3_path=s3_path,
                **kwargs,
            )
        elif type == LiteLLMCacheType.GCS:
            self.cache = GCSCache(
                bucket_name=gcs_bucket_name,
                path_service_account=gcs_path_service_account,
                gcs_path=gcs_path,
            )
        elif type == LiteLLMCacheType.AZURE_BLOB:
            self.cache = AzureBlobCache(
                account_url=azure_account_url,
                container=azure_blob_container,
            )
        else:
            supported_types: Final = ", ".join(member.value for member in LiteLLMCacheType)
            raise ValueError(f"Unsupported cache type {type!r}. Supported types: {supported_types}")
        if disk_cache_dir is not None:
            verbose_logger.warning("Ignoring disk_cache_dir, the disk cache backend was removed")
        if "cache" not in litellm.input_callback:
            litellm.input_callback.append("cache")
        if "cache" not in litellm.success_callback:
            litellm.logging_callback_manager.add_litellm_success_callback("cache")
        if "cache" not in litellm._async_success_callback:
            litellm.logging_callback_manager.add_litellm_async_success_callback("cache")
        own_call_types: Final = (
            list(DEFAULT_CACHING_SUPPORTED_CALL_TYPES)
            if supported_call_types is _SHARED_DEFAULT_CALL_TYPES
            else supported_call_types
        )
        self.supported_call_types = (
            own_call_types
            if own_call_types is None or not excluded_call_types
            else [call_type for call_type in own_call_types if call_type not in excluded_call_types]
        )
        self.type = type
        self.namespace = namespace
        self.redis_flush_size = redis_flush_size
        self.ttl = ttl
        self.mode: CacheMode = mode or CacheMode.default_on
        self.semantic_cache_scope: str = SemanticCacheScope(semantic_cache_scope).value
        self.semantic_cache_allow_tools: bool = semantic_cache_allow_tools
        self.max_messages: int | None = max_messages

        if self.type == LiteLLMCacheType.LOCAL and default_in_memory_ttl is not None:
            self.ttl = default_in_memory_ttl

        if (
            self.type == LiteLLMCacheType.REDIS
            or self.type == LiteLLMCacheType.REDIS_SEMANTIC
            or self.type == LiteLLMCacheType.VALKEY_SEMANTIC
        ) and default_in_redis_ttl is not None:
            self.ttl = default_in_redis_ttl

    # Params whose values carry prompt content. Excluded from semantic-cache
    # scope keys so differently worded prompts share a bucket and match via
    # vector similarity rather than being split into per-wording buckets.
    _SEMANTIC_CACHE_SCOPE_EXCLUDED_PARAMS: frozenset[str] = frozenset({"messages", "prompt", "input"})

    # Server-set identity (from proxy auth) used to isolate semantic-cache
    # buckets per tenant. Required once the prompt is out of the scope key, so a
    # similar prompt from another key/team/org stays in a separate bucket.
    _SEMANTIC_CACHE_TENANT_SCOPE_FIELDS: tuple[str, ...] = (
        "user_api_key",
        "user_api_key_team_id",
        "user_api_key_org_id",
    )
    _SEMANTIC_CACHE_END_USER_SCOPE_FIELD: Final = "user_api_key_end_user_id"
    _PROXY_IDENTITY_STAMP_FIELD: Final = "user_api_key_hash"

    def _is_semantic_cache(self) -> bool:
        return self.type in (
            LiteLLMCacheType.REDIS_SEMANTIC,
            LiteLLMCacheType.QDRANT_SEMANTIC,
            LiteLLMCacheType.VALKEY_SEMANTIC,
        )

    is_semantic_cache: Final = _is_semantic_cache

    def derives_key_from_request(self, request_kwargs: Mapping[str, object]) -> bool:
        return (
            not self.is_semantic_cache()
            and "cache_key" not in request_kwargs
            and "get_cache_key" not in vars(self)
            and type(self).get_cache_key is Cache.get_cache_key
            and (
                (preset_cache_key := self.get_preset_cache_key_from_kwargs(**request_kwargs)) is None
                or self.scoped_cache_key(str(preset_cache_key), request_kwargs)
                == self._hashed_request_cache_key(request_kwargs)
            )
        )

    def _prompt_follows_cache_key(
        self, cache_key: object, request_kwargs: Mapping[str, object]
    ) -> Mapping[str, object]:
        from litellm.litellm_core_utils.redact_messages import asks_for_prompt_derived_fields

        if not asks_for_prompt_derived_fields(request_kwargs):
            return {}
        if prompt_is_filled_after_the_cache_lookup(request_kwargs.get("model"), request_kwargs):
            return {}
        if cache_key != self._hashed_request_cache_key(request_kwargs):
            return {}
        return {CACHE_ENTRY_PROMPT_FOLLOWS_KEY: True}

    def _semantic_cache_scope_fields(self) -> tuple[str, ...]:
        if self.semantic_cache_scope == SemanticCacheScope.END_USER:
            return (*self._SEMANTIC_CACHE_TENANT_SCOPE_FIELDS, self._SEMANTIC_CACHE_END_USER_SCOPE_FIELD)
        return self._SEMANTIC_CACHE_TENANT_SCOPE_FIELDS

    def _get_semantic_cache_tenant_scope(self, kwargs: Mapping[str, object]) -> str:
        litellm_params: Final = cast(  # cast-ok: the request's untyped litellm_params dict, or empty
            Mapping[str, object], kwargs.get("litellm_params") or {}
        )
        request_metadata: Final = self._metadata_buckets(kwargs)
        metadata_sources: Final = (*request_metadata, *self._metadata_buckets(litellm_params))
        proxy_stamp: Final = next(
            (source for source in metadata_sources if self._PROXY_IDENTITY_STAMP_FIELD in source), None
        )
        scope_values: Final = (
            (
                field,
                proxy_stamp[field]
                if proxy_stamp is not None and field in proxy_stamp
                else self._first_set_value(field, metadata_sources if proxy_stamp is None else request_metadata),
            )
            for field in self._semantic_cache_scope_fields()
        )
        return "".join(
            f"{field}: {self._semantic_cache_scope_value(field, value)}"
            for field, value in scope_values
            if value is not None
        )

    @staticmethod
    def _semantic_cache_scope_value(field: str, value: object) -> object:
        """A session key ends in a user id of any text, so it is quoted to keep it inside its own field."""
        if field == "user_api_key" and isinstance(value, str) and value.startswith(f"{JWT_SESSION_KEY_PREFIX}-"):
            return json.dumps(value)
        return value

    @staticmethod
    def _metadata_buckets(source: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
        return tuple(
            cast(Mapping[str, object], source.get(key) or {})  # cast-ok: an untyped request metadata dict, or empty
            for key in ("metadata", "litellm_metadata")
        )

    @staticmethod
    def _first_set_value(field: str, sources: Sequence[Mapping[str, object]]) -> object:
        return next((source[field] for source in sources if source.get(field) is not None), None)

    def scoped_cache_key(self, cache_key: str, kwargs: Mapping[str, object]) -> str:
        """Place ``cache_key`` inside the exact-cache partition stamped on ``kwargs``.

        Every key in a partition ends with ``:<partition>``, so a key the caller chose, or one already scoped,
        stays in the caller's own partition. Semantic caches and unstamped requests keep ``cache_key`` as is.
        """
        partition: Final = None if self._is_semantic_cache() else stamped_exact_cache_partition(kwargs)
        if partition is None or cache_key.endswith(f":{partition}"):
            return cache_key
        return f"{cache_key}:{partition}"

    def _exact_cache_withheld(self, kwargs: Mapping[str, object]) -> bool:
        return stamped_exact_cache_partition(kwargs) == EXACT_CACHE_NO_PARTITION and not self._is_semantic_cache()

    def resolve_cache_key(self, kwargs: Mapping[str, object]) -> object:
        if self._exact_cache_withheld(kwargs):
            return None
        if "cache_key" not in kwargs:
            return self.get_cache_key(**kwargs)
        caller_key: Final = kwargs["cache_key"]
        return caller_key if caller_key is None else self.scoped_cache_key(str(caller_key), kwargs)

    def get_cache_key(self, **kwargs: object) -> str:
        """
        Get the cache key for the given arguments.

        Args:
            **kwargs: kwargs to litellm.completion() or embedding()

        Returns:
            str: The cache key generated from the arguments, or None if no cache key could be generated.
        """
        preset_cache_key: Final = self.get_preset_cache_key_from_kwargs(**kwargs)
        if preset_cache_key is not None:
            verbose_logger.debug("\nReturning preset cache key: %s", preset_cache_key)
            return self.scoped_cache_key(str(preset_cache_key), kwargs)

        hashed_cache_key: Final = self._hashed_request_cache_key(kwargs)
        verbose_logger.debug("\nCreated cache key: %s", hashed_cache_key)
        # Remove preset_cache_key from kwargs to avoid "got multiple values" TypeError
        # when kwargs already contains preset_cache_key from upstream callers
        kwargs_for_preset: Final = {k: v for k, v in kwargs.items() if k != "preset_cache_key"}
        self._set_preset_cache_key_in_kwargs(preset_cache_key=hashed_cache_key, **kwargs_for_preset)
        return hashed_cache_key

    def _hashed_request_cache_key(self, kwargs: Mapping[str, object]) -> str:
        return self.scoped_cache_key(
            self._add_namespace_to_cache_key(
                _hash_cache_key_fragments(self._cache_key_fragments(dict(kwargs))), **kwargs
            ),
            kwargs,
        )

    def _keyed_param_values(self, kwargs: dict[str, object], is_semantic_cache: bool) -> Iterator[tuple[str, object]]:
        combined_kwargs: Final = ModelParamHelper.get_all_llm_api_params()
        scope_excluded_params: Final[frozenset[str]] = (
            self._SEMANTIC_CACHE_SCOPE_EXCLUDED_PARAMS if is_semantic_cache else frozenset()
        )
        for param in kwargs:
            if param in scope_excluded_params:
                continue
            if (
                param in combined_kwargs
                or param in _ALWAYS_KEYED_PROVIDER_PARAMS
                or ModelParamHelper.is_image_config_form_field(param)
            ):
                if (param_value := self._get_param_value(param, kwargs)) is not None and (
                    param not in _ALWAYS_KEYED_PROVIDER_PARAMS or param_value
                ):
                    yield param, param_value
            elif (
                not is_litellm_owned_kwarg(param)
                and litellm.enable_caching_on_provider_specific_optional_params is True
                and kwargs[param] is not None
            ):
                yield param, kwargs[param]
            elif param == "extra_body" and (forwarded := _extra_body_beyond_always_keyed_params(kwargs[param])):
                yield param, forwarded

    def _cache_key_fragments(self, kwargs: dict[str, object]) -> Iterator[str]:
        is_semantic_cache: Final = self._is_semantic_cache()
        for param, param_value in self._keyed_param_values(kwargs, is_semantic_cache):
            yield f"{param}: "
            yield from _format_fragments(param_value)
        if is_semantic_cache:
            yield self._get_semantic_cache_tenant_scope(kwargs)
        yield _keyed_provider_params_in_extra_body(kwargs)
        reasoning_summary: Final = peek_reasoning_summary_aliases(kwargs)
        if reasoning_summary is not None:
            yield f"reasoning_summary: {reasoning_summary}"
        if not embeds_thought_signature_in_tool_call_id(kwargs):
            yield "thought_signature_in_tool_call_id: False"

    def _get_param_value(
        self,
        param: str,
        kwargs: dict[str, object],
    ) -> object:
        """
        Get the value for the given param from kwargs
        """
        if param == "model":
            return self._get_model_param_value(kwargs)
        elif param == "file":
            return self._get_file_param_value(kwargs)
        return kwargs[param]

    def _get_model_param_value(self, kwargs: dict) -> str:
        """
        Handles getting the value for the 'model' param from kwargs

        1. If caching groups are set, then return the caching group as the model https://docs.litellm.ai/docs/routing#caching-across-model-groups
        2. Else if a model_group is set, then return the model_group as the model. This is used for all requests sent through the litellm.Router()
        3. Else use the `model` passed in kwargs, plus `model_id` when set (e.g. a SageMaker inference component)
        """
        litellm_params: Final[dict] = kwargs.get("litellm_params", {}) or {}
        metadata_sources: Final = cast(  # cast-ok: each source is the untyped request's metadata dict or empty
            "tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]",
            (
                kwargs.get("metadata") or {},
                kwargs.get("litellm_metadata") or {},
                litellm_params.get("metadata") or {},
                litellm_params.get("litellm_metadata") or {},
            ),
        )
        metadata, litellm_metadata, params_metadata, params_litellm_metadata = metadata_sources
        call_model_info: Final[object] = unmarked_model_info(kwargs.get("model_info"))
        routed_source: Final = next(
            (
                source
                for source in (litellm_metadata, metadata, params_litellm_metadata, params_metadata)
                if call_model_info and source.get("model_group") and source.get("model_info") == call_model_info
            ),
            None,
        )
        model_group: Final = (
            str(routed_source["model_group"])
            if routed_source is not None
            else next((str(source["model_group"]) for source in metadata_sources if source.get("model_group")), None)
        )
        caching_group_sources: Final = (routed_source,) if routed_source is not None else metadata_sources
        caching_group: Final = next(
            (group for source in caching_group_sources if (group := self._get_caching_group(source, model_group))), None
        )
        model_id_suffix: Final = (
            f" model_id: {kwargs['model_id']}" if "model_id" in kwargs and kwargs["model_id"] is not None else ""
        )
        return caching_group or model_group or f"{kwargs['model']}{model_id_suffix}"

    def _get_caching_group(self, metadata: dict, model_group: str | None) -> str | None:
        caching_groups: Final[list | None] = metadata.get("caching_groups", [])
        if caching_groups:
            for group in caching_groups:
                if model_group in group:
                    return str(group)
        return None

    def _get_file_param_value(self, kwargs: dict) -> str:
        """
        Handles getting the value for the 'file' param from kwargs. Used for `transcription` requests
        """
        file: Final = kwargs.get("file")
        metadata: Final = kwargs.get("metadata", {})
        litellm_params: Final = kwargs.get("litellm_params", {})
        return (
            metadata.get("file_checksum")
            or getattr(file, "name", None)
            or metadata.get("file_name")
            or litellm_params.get("file_name")
        )

    def get_preset_cache_key_from_kwargs(self, **kwargs: object) -> str | None:
        """
        Get the preset cache key from kwargs["litellm_params"]

        We use _get_preset_cache_keys for two reasons

        1. optional params like max_tokens, get transformed for bedrock -> max_new_tokens
        2. avoid doing duplicate / repeated work
        """
        if "litellm_params" in kwargs:
            litellm_params: Final = cast(  # cast-ok: cache kwargs retain dynamic caller values
                Mapping[str, object], kwargs["litellm_params"]
            )
            return cast(  # cast-ok: preserve dynamically supplied cache keys
                str | None, litellm_params.get("preset_cache_key", None)
            )
        return None

    _get_preset_cache_key_from_kwargs = get_preset_cache_key_from_kwargs

    def _set_preset_cache_key_in_kwargs(self, preset_cache_key: str, **kwargs) -> None:
        """
        Set the calculated cache key in kwargs

        This is used to avoid doing duplicate / repeated work

        Placed in kwargs["litellm_params"]
        """
        if kwargs:
            if "litellm_params" in kwargs:
                kwargs["litellm_params"]["preset_cache_key"] = preset_cache_key

    def _add_namespace_to_cache_key(self, hash_hex: str, **kwargs) -> str:
        """
        If a redis namespace is provided, add it to the cache key

        Args:
            hash_hex (str): The hashed cache key.
            **kwargs: Additional keyword arguments.

        Returns:
            str: The final hashed cache key with the redis namespace.
        """
        dynamic_cache_control: Final[Mapping[str, object]] = {} if kwargs.get("cache") is None else kwargs["cache"]
        metadata: Final = kwargs.get("metadata") or {}
        namespace: Final = dynamic_cache_control.get("namespace") or metadata.get("redis_namespace") or self.namespace
        if namespace:
            hash_hex = f"{namespace}:{hash_hex}"
        verbose_logger.debug("Final hashed key: %s", hash_hex)
        return hash_hex

    def generate_streaming_content(self, content: str):
        chunk_size: Final = 5  # Adjust the chunk size as needed
        for i in range(0, len(content), chunk_size):
            yield {
                "choices": [
                    {
                        "delta": {
                            "role": "assistant",
                            "content": content[i : i + chunk_size],
                        }
                    }
                ]
            }
            time.sleep(CACHED_STREAMING_CHUNK_DELAY)

    def get_cache_logic(
        self,
        cached_result: object | None,
        max_age: float | None,
    ) -> object | None:
        """
        Common get cache logic across sync + async implementations
        """
        # Check if a timestamp was stored with the cached response
        if cached_result is not None and isinstance(cached_result, dict) and "timestamp" in cached_result:
            if not response_cache_entry_is_fresh(cached_result, max_age):
                return None

            # If the response is fresh, or there's no max-age requirement, return the cached response
            # cached_response is in `b{} convert it to ModelResponse
            cached_response = cached_result.get("response")
            try:
                if isinstance(cached_response, dict):
                    pass
                else:
                    cached_response = _DECODED_LITERAL.validate_python(
                        json.loads(cached_response)
                    )  # Convert string to dictionary
            except Exception:
                cached_response = _DECODED_LITERAL.validate_python(ast.literal_eval(cached_response))
            if (
                self._is_semantic_cache()
                and not getattr(self, "semantic_cache_allow_tools", False)
                and _cached_response_has_tool_calls(cached_response)
            ):
                verbose_logger.debug(
                    "get_cache_logic: Rejecting cached response containing tool_calls/function_call from semantic cache."
                )
                return None
            return _with_stored_entry_fields(cached_response, cached_result)
        return cached_result

    _get_cache_logic = get_cache_logic

    def response_cache_max_age(self, kwargs: Mapping[str, object], *, sync: bool = False) -> float | None:
        scoped_ttl: Final = response_cache_policy_ttl(kwargs)
        ttl: Final = scoped_ttl if scoped_ttl is not None and not self._is_semantic_cache() else None
        controls: Final = as_str_mapping(kwargs.get("cache")) or {}
        fallback: Final = float("inf") if ttl is None else None
        preferred: Final = "s-maxage" if sync else "s-max-age"
        alternate: Final = "s-max-age" if sync else "s-maxage"
        alternate_age: Final = controls.get(alternate, fallback)
        preferred_age: Final = controls.get(preferred, alternate_age)
        max_age: Final = preferred_age or alternate_age or fallback if sync and ttl is None else preferred_age
        effective_age: Final = alternate_age if ttl is not None and max_age is None else max_age
        request_age: Final = float(effective_age) if isinstance(effective_age, str) else effective_age
        if not isinstance(request_age, (int, float)):
            return ttl
        if ttl is None:
            return request_age
        if isinstance(request_age, float) and math.isnan(request_age):
            return ttl
        return min(request_age, ttl)

    def _response_cache_lookup_kwargs(
        self, backend: BaseCache, kwargs: Mapping[str, object], max_age: float | None
    ) -> Mapping[str, object]:
        if not isinstance(backend, DualCache) or self._is_semantic_cache():
            return kwargs
        scoped_max_age: Final = max_age if response_cache_policy_ttl(kwargs) is not None else None
        return {**kwargs, "_accept_entry": partial(response_cache_entry_is_fresh, max_age=scoped_max_age)}

    @staticmethod
    def _get_safe_cache_lookup_kwargs(kwargs: Mapping[str, object]) -> dict[str, object]:
        cache_lookup_kwargs: Final[dict[str, object]] = {}
        for prompt_kwarg in ("messages", "input"):
            if prompt_kwarg in kwargs:
                cache_lookup_kwargs[prompt_kwarg] = kwargs[prompt_kwarg]

        metadata: Final = kwargs.get("metadata")
        if isinstance(metadata, dict):
            cache_lookup_kwargs["metadata"] = dict(metadata)

        policy: Final = semantic_cache_policy(kwargs)
        if policy is not None:
            cache_lookup_kwargs["cache"] = {SEMANTIC_CACHE_POLICY_KEY: policy}

        return cache_lookup_kwargs

    @staticmethod
    def _update_metadata_from_cache_lookup_kwargs(
        original_kwargs: Mapping[str, object], cache_lookup_kwargs: Mapping[str, object]
    ) -> None:
        original_metadata: Final = original_kwargs.get("metadata")
        cache_lookup_metadata: Final = cache_lookup_kwargs.get("metadata")
        if not isinstance(original_metadata, dict) or not isinstance(cache_lookup_metadata, dict):
            return

        if "semantic-similarity" in cache_lookup_metadata:
            original_metadata["semantic-similarity"] = cache_lookup_metadata["semantic-similarity"]

    def get_cache(self, dynamic_cache_object: BaseCache | None = None, **kwargs: object):
        """
        Retrieves the cached result for the given arguments.

        Args:
            *args: args to litellm.completion() or embedding()
            **kwargs: kwargs to litellm.completion() or embedding()

        Returns:
            The cached result if it exists, otherwise None.
        """
        try:  # never block execution
            if self.should_use_cache(**kwargs) is not True:
                return
            with response_cache_phase("get"):
                cache_key = self.resolve_cache_key(kwargs)
                if cache_key is not None:
                    max_age: Final = self.response_cache_max_age(kwargs, sync=True)
                    backend: Final[BaseCache] = self.cache if dynamic_cache_object is None else dynamic_cache_object
                    cache_lookup_kwargs: Final = self._response_cache_lookup_kwargs(
                        backend, self._get_safe_cache_lookup_kwargs(kwargs), max_age
                    )
                    cached_result: Final[object] = backend.get_cache(cache_key, **cache_lookup_kwargs)
                    self._update_metadata_from_cache_lookup_kwargs(
                        original_kwargs=kwargs,
                        cache_lookup_kwargs=cache_lookup_kwargs,
                    )
                    return self.get_cache_logic(cached_result=cached_result, max_age=max_age)
        except Exception:
            print_verbose(f"An exception occurred: {traceback.format_exc()}")
            return None

    async def async_get_cache(self, dynamic_cache_object: BaseCache | None = None, **kwargs: object):
        """
        Async get cache implementation.

        Used for embedding calls in async wrapper
        """

        try:  # never block execution
            if self.should_use_cache(**kwargs) is not True:
                return

            with response_cache_phase("get"):
                cache_key = self.resolve_cache_key(kwargs)
                if cache_key is not None:
                    max_age: Final = self.response_cache_max_age(kwargs)
                    backend: Final[BaseCache] = self.cache if dynamic_cache_object is None else dynamic_cache_object
                    cache_lookup_kwargs: Final = self._response_cache_lookup_kwargs(backend, kwargs, max_age)
                    cached_result: Final[object] = await backend.async_get_cache(cache_key, **cache_lookup_kwargs)
                    return self.get_cache_logic(cached_result=cached_result, max_age=max_age)
        except Exception:
            print_verbose(f"An exception occurred: {traceback.format_exc()}")
            return None

    def _add_cache_logic(self, result: object, **kwargs: object):
        """
        Common implementation across sync + async add_cache functions
        """
        try:
            cache_key = self.resolve_cache_key(kwargs)
            if cache_key is not None:
                if isinstance(result, BaseModel):
                    result = serialized_response(result)

                ## DEFAULT TTL ##
                if self.ttl is not None:
                    kwargs["ttl"] = self.ttl
                ## Get Cache-Controls ##
                _cache_kwargs: Final = as_str_mapping(kwargs.get("cache"))
                if _cache_kwargs is not None:
                    for k, v in _cache_kwargs.items():
                        if k == "ttl":
                            kwargs["ttl"] = v

                ttl: Final = response_cache_policy_ttl(kwargs)
                entry: Final = {
                    "timestamp": time.time(),
                    **_stored_response_fields(result),
                    **self._prompt_follows_cache_key(cache_key, kwargs),
                    **({"response_cache_ttl": ttl} if ttl is not None and not self._is_semantic_cache() else {}),
                }
                cached_data: Final = (
                    {name: value for name, value in entry.items() if name != CACHE_ENTRY_STREAM_LOGPROBS_KEY}
                    if self._stream_logprobs_pass_memory_limit(entry)
                    else entry
                )
                if ttl is not None:
                    if self.type == LiteLLMCacheType.LOCAL:
                        return cache_key, cached_data, {**kwargs, "ttl": ttl, "replace_ttl": True}
                    return cache_key, cached_data, {**kwargs, "ttl": ttl}
                if self._request_ttl_replaces_live_expiry(kwargs, _cache_kwargs):
                    return cache_key, cached_data, {**kwargs, "replace_ttl": True}
                return cache_key, cached_data, kwargs
            else:
                raise Exception("cache key is None")
        except Exception as e:
            raise e

    def _stream_logprobs_pass_memory_limit(self, entry: Mapping[str, object]) -> bool:
        return (
            CACHE_ENTRY_STREAM_LOGPROBS_KEY in entry
            and isinstance(self.cache, InMemoryCache)
            and not self.cache.check_value_size(entry)
        )

    def _request_ttl_replaces_live_expiry(
        self, write_kwargs: Mapping[str, object], cache_controls: Mapping[str, object] | None
    ) -> bool:
        if cache_controls is None or "replace_ttl" in write_kwargs:
            return False
        if self.type not in _IN_MEMORY_TIER_CACHE_TYPES:
            return False
        return _is_positive_finite_ttl(cache_controls.get("ttl"))

    def add_cache(self, result: object, **kwargs: object):
        """
        Adds a result to the cache.

        Args:
            *args: args to litellm.completion() or embedding()
            **kwargs: kwargs to litellm.completion() or embedding()

        Returns:
            None
        """
        try:
            if self.should_use_cache(**kwargs) is not True:
                return
            with response_cache_phase("set"):
                cache_key, cached_data, kwargs = self._add_cache_logic(result=result, **kwargs)
                self.cache.set_cache(cache_key, cached_data, **kwargs)
        except Exception as e:
            self._log_add_cache_failure(e)

    def _log_add_cache_failure(self, exc: Exception) -> None:
        message: Final = "LiteLLM Cache: exception in add_cache"
        if isinstance(self.cache, RedisCache):
            log_redis_failure(verbose_logger, logging.ERROR, message, exc)
            return
        verbose_logger.error("%s: %s", message, exc)

    async def async_add_cache(self, result: object, dynamic_cache_object: BaseCache | None = None, **kwargs: object):
        """
        Async implementation of add_cache
        """
        try:
            if self.should_use_cache(**kwargs) is not True:
                return
            with response_cache_phase("set"):
                if self.type == "redis" and self.redis_flush_size is not None:
                    # high traffic - fill in results in memory and then flush
                    await self.batch_cache_write(result, **kwargs)
                else:
                    cache_key, cached_data, kwargs = self._add_cache_logic(result=result, **kwargs)
                    if dynamic_cache_object is not None:
                        await dynamic_cache_object.async_set_cache(cache_key, cached_data, **kwargs)
                    else:
                        await self.cache.async_set_cache(cache_key, cached_data, **kwargs)
        except Exception as e:
            self._log_add_cache_failure(e)

    def _convert_to_cached_embedding(
        self,
        embedding_response: object,
        model: str | None,
        prompt_tokens: int | None = None,
        prompt_tokens_details: Mapping[str, object] | None = None,
        model_prefix: str | None = None,
    ) -> _UnvalidatedCachedEmbedding:
        """
        Convert any embedding response into the standardized CachedEmbedding TypedDict format.
        """
        try:
            data: Final = _embedding_fields(embedding_response)
            cached: Final[_UnvalidatedCachedEmbedding] = {
                "embedding": data.get("embedding"),
                "index": data.get("index"),
                "object": data.get("object"),
                "model": model,
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_details": prompt_tokens_details,
                "format_version": EMBEDDING_CACHE_FORMAT_VERSION,
                "litellm_model_prefix": model_prefix,
            }
            return cached
        except KeyError as e:
            raise ValueError(f"Missing expected key in embedding response: {e}")

    @staticmethod
    def _provider_item_usage(result: EmbeddingResponse, idx_in_result_data: int, num_items: int) -> Usage | None:
        item_usages: Final = result.item_usage
        return item_usages[idx_in_result_data] if len(item_usages) == num_items else None

    def _get_per_item_prompt_tokens_details(
        self,
        result: EmbeddingResponse,
        idx_in_result_data: int,
    ) -> dict[str, object] | None:
        """
        Extract per-item prompt_tokens_details from a response for caching.

        For single-item responses (common for multimodal providers like Bedrock Titan,
        Nova, Vertex AI), returns the full prompt_tokens_details.
        For multi-item responses, uses the per-item usage the provider attributed when it
        set one, else distributes integer fields evenly across items so that summing all
        per-item details reconstructs the original totals.
        """
        num_items: Final = len(result.data)
        item_usage: Final = self._provider_item_usage(result, idx_in_result_data, num_items)
        if item_usage is not None and item_usage.prompt_tokens_details is not None:
            return item_usage.prompt_tokens_details.model_dump(exclude_none=True)
        if result.usage is None or result.usage.prompt_tokens_details is None:
            return None

        details: Final = result.usage.prompt_tokens_details
        if hasattr(details, "model_dump"):
            details_dict = details.model_dump(exclude_none=True)
        elif isinstance(details, dict):
            details_dict = {k: v for k, v in details.items() if v is not None}
        else:
            return None

        if not details_dict:
            return None

        if num_items <= 1:
            return details_dict

        # Distribute integer/float fields evenly across items
        per_item: Final[dict[str, object]] = {}
        for key, value in details_dict.items():
            if isinstance(value, int):
                quotient, remainder = divmod(value, num_items)
                per_item[key] = quotient + (1 if idx_in_result_data < remainder else 0)
            elif isinstance(value, float):
                per_item[key] = value / num_items
            else:
                per_item[key] = value
        return per_item if per_item else None

    def _get_per_item_prompt_tokens(
        self,
        result: EmbeddingResponse,
        idx_in_result_data: int,
    ) -> int | None:
        """
        Extract the per-item prompt_tokens from a response for caching.

        Single-item responses store the full usage.prompt_tokens. Multi-item
        responses use the provider's per-item usage when it set one, else
        distribute it evenly (with remainder) so that summing all
        per-item values on retrieval reconstructs the original total.
        """
        num_items: Final = len(result.data)
        item_usage: Final = self._provider_item_usage(result, idx_in_result_data, num_items)
        if item_usage is not None:
            return item_usage.prompt_tokens
        if result.usage is None or result.usage.prompt_tokens is None:
            return None

        total: Final = result.usage.prompt_tokens
        if num_items <= 1:
            return total

        quotient, remainder = divmod(total, num_items)
        return quotient + (1 if idx_in_result_data < remainder else 0)

    def add_embedding_response_to_cache(
        self,
        result: EmbeddingResponse,
        input: str,
        kwargs: dict[str, object],
        idx_in_result_data: int = 0,
    ) -> tuple[str, dict[str, object], dict[str, object]]:
        preset_cache_key: Final = self.get_cache_key(**kwargs_for_input(kwargs, input, idx_in_result_data))
        kwargs["cache_key"] = preset_cache_key
        embedding_response: Final = _embedding_item(result, idx_in_result_data)

        # Extract per-item prompt_tokens + details from response usage
        prompt_tokens: Final = self._get_per_item_prompt_tokens(
            result=result,
            idx_in_result_data=idx_in_result_data,
        )
        prompt_tokens_details: Final = self._get_per_item_prompt_tokens_details(
            result=result,
            idx_in_result_data=idx_in_result_data,
        )

        # Always convert to properly typed CachedEmbedding
        model_name: Final = result.model
        embedding_dict: Final = self._convert_to_cached_embedding(
            embedding_response,
            model_name,
            prompt_tokens=prompt_tokens,
            prompt_tokens_details=prompt_tokens_details,
            model_prefix=recorded_model_prefix(result),
        )

        _, cached_data, kwargs = self._add_cache_logic(
            result=embedding_dict,
            **kwargs,
        )
        return preset_cache_key, cached_data, kwargs

    async def async_add_cache_pipeline(
        self, result: EmbeddingResponse, dynamic_cache_object: BaseCache | None = None, **kwargs: object
    ):
        """
        Async implementation of add_cache for Embedding calls

        Does a bulk write, to prevent using too many clients
        """
        try:
            if self.should_use_cache(**kwargs) is not True:
                return

            with response_cache_phase("set"):
                input_count: Final = len(kwargs["input"]) if isinstance(kwargs["input"], list) else 1
                if len(result.data) != input_count:
                    verbose_logger.debug(
                        "LiteLLM Cache: skipping embedding cache write, %d inputs but %d embeddings in the response",
                        input_count,
                        len(result.data),
                    )
                    return

                # set default ttl if not set
                if self.ttl is not None:
                    kwargs["ttl"] = self.ttl

                cache_list: Final = []
                if isinstance(kwargs["input"], list):
                    for idx, i in enumerate(kwargs["input"]):
                        (
                            cache_key,
                            cached_data,
                            kwargs,
                        ) = self.add_embedding_response_to_cache(result, i, kwargs, idx)
                        cache_list.append((cache_key, cached_data))
                elif isinstance(kwargs["input"], str):
                    cache_key, cached_data, kwargs = self.add_embedding_response_to_cache(
                        result, kwargs["input"], kwargs
                    )
                    cache_list.append((cache_key, cached_data))

                if dynamic_cache_object is not None:
                    await dynamic_cache_object.async_set_cache_pipeline(cache_list=cache_list, **kwargs)
                else:
                    await self.cache.async_set_cache_pipeline(cache_list=cache_list, **kwargs)
        except Exception as e:
            self._log_add_cache_failure(e)

    def should_use_cache(self, **kwargs: object) -> bool:
        """
        Returns true if we should use the cache for LLM API calls

        If cache is default_on then this is True
        If cache is default_off then this is only true when user has opted in to use cache
        Always False once the request carries more than `max_messages` messages
        """
        if self._exact_cache_withheld(kwargs):
            return False
        if self.max_messages is not None and _request_message_count(kwargs) > self.max_messages:
            return False
        policy: Final = semantic_cache_policy(kwargs)
        if policy is not None and policy.params is not None and policy.params.enabled is False:
            return False
        if (
            self._is_semantic_cache()
            and _request_has_tools(kwargs)
            and not getattr(self, "semantic_cache_allow_tools", False)
        ):
            verbose_logger.debug(
                "should_use_cache: Bypassing semantic cache because tools/functions are present in request."
            )
            return False
        if self.mode == CacheMode.default_on:
            return True
        if policy is not None and policy.key_opted_out:
            return False

        # when mode == default_off -> Cache is opt in only
        _cache: Final = as_str_mapping(kwargs.get("cache"))
        verbose_logger.debug("should_use_cache: _cache: %s", _cache)
        if _cache is not None:
            if _cache.get("use-cache", False) is True:
                return True
            if _cache.get("use-cache") is False and not self._is_semantic_cache():
                return False
        return policy is not None and policy.params is not None and policy.params.enabled is True

    async def batch_cache_write(self, result: object, **kwargs: object):
        scoped_ttl: Final = response_cache_policy_ttl(kwargs)
        cache_key, cached_data, kwargs = self._add_cache_logic(result=result, **kwargs)
        await self.cache.batch_cache_write(cache_key, cached_data, **{**kwargs, "scoped_ttl": scoped_ttl})

    async def ping(self) -> object:
        cache_ping: Final = require_attributes(self.cache, _SupportsAsyncPing, "ping").ping
        if cache_ping:
            return await cache_ping()
        return None

    async def delete_cache_keys(self, keys: object) -> object:
        cache_delete_cache_keys: Final = require_attributes(
            self.cache, _SupportsAsyncDeleteCacheKeys, "delete_cache_keys"
        ).delete_cache_keys
        if cache_delete_cache_keys:
            return await cache_delete_cache_keys(keys)
        return None

    async def disconnect(self):
        if hasattr(self.cache, "disconnect"):
            await self.cache.disconnect()

    def supports_async(self) -> bool:
        """
        Internal method to check if the cache type supports async get/set operations

        All cache types now support async operations

        """
        return True

    _supports_async = supports_async


def enable_cache(
    type: LiteLLMCacheType | None = LiteLLMCacheType.LOCAL,
    host: str | None = None,
    port: str | None = None,
    password: str | None = None,
    supported_call_types: list[CachingSupportedCallTypes] | None = _SHARED_DEFAULT_CALL_TYPES,
    excluded_call_types: Sequence[CachingSupportedCallTypes] | None = None,
    **kwargs,
):
    """
    Enable cache with the specified configuration.

    Args:
        type (Optional[Literal["local", "redis", "s3"]]): The type of cache to enable. Defaults to "local".
        host (Optional[str]): The host address of the cache server. Defaults to None.
        port (Optional[str]): The port number of the cache server. Defaults to None.
        password (Optional[str]): The password for the cache server. Defaults to None.
        supported_call_types (Optional[List[Literal["completion", "acompletion", "embedding", "aembedding"]]]):
            The supported call types for the cache. Defaults to ["completion", "acompletion", "embedding", "aembedding"].
        excluded_call_types (Optional[Sequence[str]]): Call types to drop from supported_call_types.
        **kwargs: Additional keyword arguments.

    Returns:
        None

    Raises:
        ValueError: If no cache is set yet and the cache type is unsupported.
    """
    print_verbose("LiteLLM: Enabling Cache")
    if "cache" not in litellm.input_callback:
        litellm.input_callback.append("cache")
    if "cache" not in litellm.success_callback:
        litellm.logging_callback_manager.add_litellm_success_callback("cache")
    if "cache" not in litellm._async_success_callback:
        litellm.logging_callback_manager.add_litellm_async_success_callback("cache")

    if litellm.cache is None:
        litellm.cache = Cache(
            type=type,
            host=host,
            port=port,
            password=password,
            supported_call_types=supported_call_types,
            excluded_call_types=excluded_call_types,
            **kwargs,
        )
    print_verbose(f"LiteLLM: Cache enabled, litellm.cache={litellm.cache}")
    print_verbose(f"LiteLLM Cache: {vars(litellm.cache)}")


def update_cache(
    type: LiteLLMCacheType | None = LiteLLMCacheType.LOCAL,
    host: str | None = None,
    port: str | None = None,
    password: str | None = None,
    supported_call_types: list[CachingSupportedCallTypes] | None = _SHARED_DEFAULT_CALL_TYPES,
    excluded_call_types: Sequence[CachingSupportedCallTypes] | None = None,
    **kwargs,
):
    """
    Update the cache for LiteLLM.

    Args:
        type (Optional[Literal["local", "redis", "s3"]]): The type of cache. Defaults to "local".
        host (Optional[str]): The host of the cache. Defaults to None.
        port (Optional[str]): The port of the cache. Defaults to None.
        password (Optional[str]): The password for the cache. Defaults to None.
        supported_call_types (Optional[List[Literal["completion", "acompletion", "embedding", "aembedding"]]]):
            The supported call types for the cache. Defaults to ["completion", "acompletion", "embedding", "aembedding"].
        excluded_call_types (Optional[Sequence[str]]): Call types to drop from supported_call_types.
        **kwargs: Additional keyword arguments for the cache.

    Returns:
        None

    """
    print_verbose("LiteLLM: Updating Cache")
    litellm.cache = Cache(
        type=type,
        host=host,
        port=port,
        password=password,
        supported_call_types=supported_call_types,
        excluded_call_types=excluded_call_types,
        **kwargs,
    )
    print_verbose(f"LiteLLM: Cache Updated, litellm.cache={litellm.cache}")
    print_verbose(f"LiteLLM Cache: {vars(litellm.cache)}")


def disable_cache():
    """
    Disable the cache used by LiteLLM.

    This function disables the cache used by the LiteLLM module. It removes the cache-related callbacks from the input_callback, success_callback, and _async_success_callback lists. It also sets the litellm.cache attribute to None.

    Parameters:
    None

    Returns:
    None
    """
    from contextlib import suppress

    print_verbose("LiteLLM: Disabling Cache")
    with suppress(ValueError):
        litellm.input_callback.remove("cache")
        litellm.success_callback.remove("cache")
        litellm._async_success_callback.remove("cache")

    litellm.cache = None
    print_verbose(f"LiteLLM: Cache disabled, litellm.cache={litellm.cache}")
