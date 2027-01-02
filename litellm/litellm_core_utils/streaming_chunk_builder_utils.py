import base64
import builtins
import json
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from itertools import accumulate, chain, groupby, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Optional, Protocol, TypeAlias, TypedDict, TypeVar, Union, cast

from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, Required
from typing_extensions import TypedDict as ExtraItemsTypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.constants import STREAM_USAGE_METRICS_FIELD, VLLM_CHOICE_FIELDS, VLLM_STREAM_PROMPT_FIELDS
from litellm.cost.shared.guardrail_cost import BEDROCK_TRACE_FIELDS, object_items, object_mapping
from litellm.cost.shared.response_costs import provider_stated_cost_is_overridden
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import LITELLM_PACKAGES, CustomLogger, subclass_overrides_hook
from litellm.litellm_core_utils.core_helpers import (
    PROVIDERS_BILLED_FROM_THEIR_OWN_USAGE_FIELDS,
    UPSTREAM_USAGE_COST,
    as_str_mapping,
    chunk_usage,
    finite_cost,
    provider_reported_usage_cost,
    require_attributes,
    stamp_litellm_bill_on_usage,
)
from litellm.litellm_core_utils.hidden_params import (
    HIDDEN_PARAMS_ATTR,
    get_hidden_params,
    set_hidden_param,
    set_hidden_params,
)
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import partition_annotations
from litellm.litellm_core_utils.model_cost_table import published
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_content_from_model_response,  # pyright: ignore[reportUnknownVariableType]  # response param accepts an untyped dict
)
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.litellm_core_utils.redact_messages import drop_token_ids
from litellm.litellm_core_utils.token_counter import usage_tokenizer_model
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantContentValue,
    ChatCompletionAudioDelta,
)
from litellm.types.utils import (
    CHOICE_LOGPROBS_OR_JSON,
    CacheCreationTokenDetails,
    ChatCompletionAudioResponse,
    ChatCompletionCustomToolCallPayload,
    ChatCompletionDeltaCustomToolCall,
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    ChoiceLogprobs,
    Choices,
    CompletionTokensDetails,
    CompletionTokensDetailsWrapper,
    Delta,
    Function,
    FunctionCall,
    LlmProviders,
    Logprobs,
    Message,
    ModelResponse,
    ModelResponseStream,
    PromptTokensDetailsWrapper,
    RebuiltStreamLogprobs,
    ServerToolUse,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
    UnreportedUsage,
    Usage,
)
from litellm.utils import get_base_model_from_metadata, print_verbose, token_counter

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.litellm_core_utils.streaming_chunk_builder_utils import (
        UsagePerChunk,
    )
    from litellm.types.llms.openai import (
        ChatCompletionRedactedThinkingBlock,
        ChatCompletionThinkingBlock,
    )


_NON_TOKEN_MODEL_COST_FIELDS: Final = (
    "cost_per_second",
    "input_cost_per_second",
    "output_cost_per_second",
    "input_cost_per_character",
    "output_cost_per_character",
)


def _is_positive_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _model_info_bills_without_tokens(model_info: object) -> bool:
    fields: Final = as_str_mapping(model_info)
    return (
        fields is not None
        and fields.get("tiered_pricing") is None
        and not any(map(_is_positive_number, (fields.get("input_cost_per_token"), fields.get("output_cost_per_token"))))
        and any(fields.get(field) is not None for field in _NON_TOKEN_MODEL_COST_FIELDS)
    )


def _logging_uses_non_token_model_pricing(logging_obj: "Logging") -> bool:
    if logging_obj.custom_model_info is not None:
        return _model_info_bills_without_tokens(logging_obj.custom_model_info)
    catalog: Final = published()
    deployment: Final = logging_obj.get_router_model_id()
    if deployment is not None and _model_info_bills_without_tokens(catalog.get(deployment)):
        return True
    model: Final = get_base_model_from_metadata(logging_obj.model_call_details) or logging_obj.model
    if not model:
        return False
    provider_value: Final[object] = logging_obj.get_router_pricing_provider() or logging_obj.model_call_details.get(
        "custom_llm_provider"
    )
    provider: Final = provider_value if isinstance(provider_value, str) else None
    key: Final = litellm.utils.cached_cost_map_key(model, provider)
    entry: Final = catalog.get(key) if key is not None else None
    if entry is not None and not litellm.utils.looks_up_model_info_at_runtime(model, provider):
        return _model_info_bills_without_tokens(entry)
    try:
        return _model_info_bills_without_tokens(
            litellm.utils.cached_get_model_info_helper(model=model, custom_llm_provider=provider)
        )
    except Exception:  # noqa: BLE001  # unmapped models raise plain Exception
        return False


def has_stream_cost_without_token_usage(logging_obj: "Logging") -> bool:
    options: Final = as_str_mapping(getattr(logging_obj, "optional_params", None))
    return (
        logging_obj.custom_cost_per_second is not None
        or logging_obj.a2a_agent_cost_per_query is not None
        or logging_obj.model_call_details.get("additional_response_cost") is not None
        or getattr(logging_obj, "_provider_reported_cost", None) is not None
        or logging_obj.route_priced_cost is not None
        or any(value is not None for value in logging_obj.standard_built_in_tools_params.values())
        or (options is not None and options.get("web_search_options") is not None)
        or _logging_uses_non_token_model_pricing(logging_obj)
    )


def _reported_usage_from_chunk(chunk: object) -> object:
    reported: Final = chunk_usage(chunk)
    if reported is not None and not isinstance(reported, UnreportedUsage):
        return reported
    hidden: Final = get_hidden_params(chunk)
    usage: Final[object] = hidden.get("usage") if hidden is not None else None
    return None if isinstance(usage, UnreportedUsage) else usage


def chunk_has_reported_usage(chunk: object) -> bool:
    return _reported_usage_from_chunk(chunk) is not None


def _unreported_server_tool_use(chunk: object) -> ServerToolUse | None:
    usage: Final = chunk_usage(chunk)
    server_tool_use: Final[object] = (
        getattr(usage, "server_tool_use", None) if isinstance(usage, UnreportedUsage) else None
    )
    return server_tool_use if isinstance(server_tool_use, ServerToolUse) else None


def _choice_has_annotations(choice: object) -> bool:
    choice_map: Final = as_str_mapping(choice)
    delta: Final[object] = choice_map.get("delta") if choice_map is not None else getattr(choice, "delta", None)
    if delta is None:
        return False
    delta_map: Final = as_str_mapping(delta)
    annotations: Final[object] = (
        delta_map.get("annotations") if delta_map is not None else getattr(delta, "annotations", None)
    )
    return bool(annotations)


def _chunk_has_annotations(chunk: object, as_mapping: Mapping[str, object] | None) -> bool:
    choices: Final[object] = as_mapping.get("choices") if as_mapping is not None else getattr(chunk, "choices", None)
    if not isinstance(choices, (list, tuple)):
        return False
    typed_choices: Final = cast("Sequence[object]", choices)  # cast-ok: runtime-checked list or tuple
    return any(map(_choice_has_annotations, typed_choices))


def chunk_has_reported_spend(chunk: object) -> bool:
    if chunk_has_reported_usage(chunk):
        return True
    hidden: Final = get_hidden_params(chunk)
    if hidden is not None and (hidden.get(UPSTREAM_USAGE_COST) is not None or hidden.get("response_cost") is not None):
        return True
    as_mapping: Final = as_str_mapping(chunk)
    if _chunk_has_annotations(chunk, as_mapping):
        return True
    fields: Final = as_str_mapping(
        as_mapping.get("provider_specific_fields")
        if as_mapping is not None
        else getattr(chunk, "provider_specific_fields", None)
    )
    return fields is not None and any(field in fields for field in BEDROCK_TRACE_FIELDS)


def should_skip_partial_stream_rebuild(chunks: Iterable[object], logging_obj: "Logging") -> bool:
    return (
        litellm.disable_token_counter is True
        and not any(map(chunk_has_reported_spend, chunks))
        and not has_stream_cost_without_token_usage(logging_obj)
    )


class _UsageFields(ExtraItemsTypedDict, total=False, extra_items=object):
    pass


def _usage_fields(fields: Mapping[str, object]) -> _UsageFields:
    return _UsageFields(**fields)


class _SupportsModelDump(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


class _ThinkingBlockFragment(TypedDict, total=False):
    type: str | None
    data: str | None
    thinking: str | None
    signature: str | None
    text_offset: ReadOnly[int]
    index: ReadOnly[int]


def _only_places_a_thinking_block(fragment: "_ThinkingBlockFragment") -> bool:
    """A stream that learns a block's place after the block ended sends it as a fragment with nothing else."""
    return (
        "text_offset" in fragment
        and "index" in fragment
        and not (fragment.get("thinking") or fragment.get("signature") or fragment.get("data"))
    )


def _closes_a_thinking_block(fragment: "_ThinkingBlockFragment") -> bool:
    return bool(fragment.get("data") if fragment.get("type") == "redacted_thinking" else fragment.get("signature"))


def _with_text_offsets(
    thinking_blocks: Sequence[Union["ChatCompletionThinkingBlock", "ChatCompletionRedactedThinkingBlock"]],
    chunks: Sequence["_ThinkingChunk"],
) -> Iterator[Union["ChatCompletionThinkingBlock", "ChatCompletionRedactedThinkingBlock"]]:
    """
    A provider marks a thinking block written after text with the length of
    that text as ``text_offset``, on the block's first fragment. The combined
    block keeps it, so the turn can go back in the order it was written.
    """
    every_fragment: Final = tuple(chain.from_iterable(map(_thinking_fragments, chunks)))
    placed_later: Final = {
        f.get("index"): f.get("text_offset") for f in every_fragment if _only_places_a_thinking_block(f)
    }
    fragments: Final = tuple(f for f in every_fragment if not _only_places_a_thinking_block(f))
    ends: Final = tuple(index + 1 for index, fragment in enumerate(fragments) if _closes_a_thinking_block(fragment))
    if len(ends) != len(thinking_blocks):
        yield from thinking_blocks
        return
    for position, (block, start, end) in enumerate(zip(thinking_blocks, (0, *ends), ends)):
        offset = placed_later.get(
            position, next((f["text_offset"] for f in fragments[start:end] if "text_offset" in f), None)
        )
        if offset is None:
            yield block
        elif block["type"] == "thinking":
            yield {**block, "text_offset": offset}
        else:
            yield {**block, "text_offset": offset}


def _thinking_fragments(chunk: "_ThinkingChunk") -> tuple["_ThinkingBlockFragment", ...]:
    return tuple(
        chain.from_iterable(
            thinking
            for choice in chunk["choices"]
            if isinstance(thinking := choice.get("delta", {}).get("thinking_blocks"), list)
        )
    )


class _ThinkingDelta(TypedDict, total=False):
    thinking_blocks: Sequence[_ThinkingBlockFragment]


class _ThinkingChoice(TypedDict, total=False):
    delta: _ThinkingDelta


class _ThinkingChunk(TypedDict):
    choices: Sequence[_ThinkingChoice]


class _ContentChoice(TypedDict, total=False):
    delta: Mapping[str, str | None]


class _ContentChunk(TypedDict):
    choices: Sequence[_ContentChoice]


class _FunctionCallDelta(TypedDict):
    function_call: ReadOnly[FunctionCall]


class _FunctionCallChoice(TypedDict):
    delta: ReadOnly[_FunctionCallDelta]


class _FunctionCallChunk(TypedDict):
    choices: ReadOnly[Sequence[_FunctionCallChoice]]


class _AudioDelta(TypedDict, total=False):
    audio: ChatCompletionAudioDelta | None


class _AudioChoice(TypedDict, total=False):
    delta: _AudioDelta


class _AudioChunk(TypedDict):
    choices: Sequence[_AudioChoice]


_ChunkHiddenParams: TypeAlias = dict[str, object]


class _BaseChunk(TypedDict, total=False):
    id: ReadOnly[str]
    object: ReadOnly[str]
    created: ReadOnly[int]
    model: ReadOnly[str]
    system_fingerprint: ReadOnly[str | None]
    provider_specific_fields: ReadOnly[Mapping[str, builtins.object] | None]
    service_tier: ReadOnly[str | None]
    choices: ReadOnly[Required[Sequence[StreamingChoices]]]
    _hidden_params: ReadOnly[_ChunkHiddenParams]


class _ToolCallFunctionFragment(TypedDict, total=False):
    name: ReadOnly[str]
    arguments: ReadOnly[str]
    provider_specific_fields: ReadOnly[dict[str, object]]


class _ToolCallCustomFragment(TypedDict, total=False):
    name: ReadOnly[str]
    input: ReadOnly[str]


class _ToolCallFragment(TypedDict, total=False):
    index: ReadOnly[int]
    id: ReadOnly[str | None]
    type: ReadOnly[str | None]
    function: ReadOnly[_ToolCallFunctionFragment | Function | None]
    custom: ReadOnly[_ToolCallCustomFragment | None]
    provider_specific_fields: ReadOnly[dict[str, object] | None]


_ToolCallDeltaItem: TypeAlias = _ToolCallFragment | ChatCompletionDeltaToolCall | ChatCompletionDeltaCustomToolCall


class _ToolCallDelta(TypedDict, total=False):
    tool_calls: ReadOnly[Sequence[_ToolCallDeltaItem]]


class _ToolCallChoice(TypedDict, total=False):
    index: ReadOnly[int]
    delta: ReadOnly[_ToolCallDelta]


_ToolCallKey: TypeAlias = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _ToolCallAccumulator:
    id: str | None = None
    type: str | None = None
    provider_specific_fields: Mapping[str, object] | None = None
    caller: Mapping[str, object] | None = None


_NamePieces: TypeAlias = dict[tuple[_ToolCallKey, Literal["name", "custom_name"]], list[str]]


def _iter_name_pieces(tool_call: object) -> Iterator[tuple[Literal["name", "custom_name"], str]]:
    kinds: Final[tuple[tuple[str, Literal["name", "custom_name"]], ...]] = (
        ("function", "name"),
        ("custom", "custom_name"),
    )
    for field, name_kind in kinds:
        payload = _field_of(tool_call, field)
        name = _field_of(payload, "name")
        if isinstance(name, str) and name:
            yield name_kind, name


def _join_name_pieces(pieces: Sequence[str]) -> str:
    """Join a name split across deltas, keeping a single copy when a relay repeats the whole name on every delta."""
    return pieces[0] if len(set(pieces)) == 1 else "".join(pieces)


class _ToolCallChunk(TypedDict):
    choices: ReadOnly[Sequence[_ToolCallChoice]]


class _CacheTokenFields(Protocol):
    def get(self, key: Literal["cache_creation_input_tokens", "cache_read_input_tokens"], /) -> int | None: ...


class _SystemFingerprintField(Protocol):
    def get(self, key: Literal["system_fingerprint"], default: None, /) -> str | None: ...


class _UsageBearingChunk(TypedDict, total=False):
    usage: Usage | None
    _hidden_params: Mapping[str, str]
    choices: ReadOnly[Sequence[StreamingChoices | Mapping[str, object]]]


class _UsageSummary(TypedDict):
    prompt_tokens: int | None
    completion_tokens: int | None
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None
    completion_tokens_details: CompletionTokensDetails | None
    prompt_tokens_details: PromptTokensDetailsWrapper | None
    cost: float | None


def _reports_prompt_side_usage(usage_summary: "_UsageSummary") -> bool:
    return (
        (usage_summary["prompt_tokens"] or 0) > 0
        or (usage_summary["cache_creation_input_tokens"] or 0) > 0
        or (usage_summary["cache_read_input_tokens"] or 0) > 0
    )


def capture_cache_creation_token_details(
    prompt_tokens_details: PromptTokensDetailsWrapper | None,
    current: CacheCreationTokenDetails | None,
) -> CacheCreationTokenDetails | None:
    incoming: Final = cast(
        CacheCreationTokenDetails | None,
        getattr(prompt_tokens_details, "cache_creation_token_details", None),
    )
    if incoming is not None:
        return incoming
    return current


def attach_cache_creation_token_details(
    prompt_tokens_details: PromptTokensDetailsWrapper | None,
    cache_creation_token_details: CacheCreationTokenDetails | None,
) -> PromptTokensDetailsWrapper | None:
    if prompt_tokens_details is None or cache_creation_token_details is None:
        return prompt_tokens_details
    existing: Final = cast(
        CacheCreationTokenDetails | None,
        getattr(prompt_tokens_details, "cache_creation_token_details", None),
    )
    if existing is not None:
        return prompt_tokens_details
    return prompt_tokens_details.model_copy(update={"cache_creation_token_details": cache_creation_token_details})


def apply_grounding_request_counts(
    prompt_tokens_details: PromptTokensDetailsWrapper | None,
    web_search_requests: int | None,
    google_maps_grounding_requests: int | None,
) -> PromptTokensDetailsWrapper | None:
    updates: Final = MappingProxyType(
        {
            field: value
            for field, value in (
                ("web_search_requests", web_search_requests),
                ("google_maps_grounding_requests", google_maps_grounding_requests),
            )
            if value is not None
        }
    )
    if not updates:
        return prompt_tokens_details
    counted: Final = prompt_tokens_details if prompt_tokens_details is not None else PromptTokensDetailsWrapper()
    return counted.model_copy(update=updates)


_ChunkT = TypeVar("_ChunkT")


class ChunkProcessor:
    def __init__(self, chunks: list, messages: Sequence[object] | None = None):
        self.chunks = self._sort_chunks(chunks)
        self.messages = messages
        self.first_chunk = chunks[0]

    def _sort_chunks(self, chunks: list[_ChunkT]) -> list[_ChunkT]:
        if not chunks:
            return []

        first_chunk: Final = chunks[0]
        first_hidden_params: dict[str, object] = {}
        if isinstance(first_chunk, dict):
            candidate = first_chunk.get("_hidden_params", {})
            if isinstance(candidate, dict):
                first_hidden_params = candidate
        else:
            candidate = getattr(first_chunk, "_hidden_params", {})
            if isinstance(candidate, dict):
                first_hidden_params = candidate

        if first_hidden_params.get("created_at"):

            def _created_at(chunk: object) -> int | float:
                if isinstance(chunk, dict):
                    params = chunk.get("_hidden_params", {})
                else:
                    params = getattr(chunk, "_hidden_params", {})
                if isinstance(params, dict):
                    return cast(int | float, params.get("created_at", float("inf")))
                return float("inf")

            return sorted(chunks, key=_created_at)
        return chunks

    def update_model_response_with_hidden_params(
        self, model_response: ModelResponse, chunk: "_BaseChunk | None" = None
    ) -> ModelResponse:
        if chunk is None:
            return model_response
        # set hidden params from chunk to model_response
        if model_response is not None and hasattr(model_response, "_hidden_params"):
            chunk_hidden_params: Final = chunk.get("_hidden_params", {})
            if isinstance(chunk_hidden_params, dict):
                set_hidden_params(model_response, {**chunk_hidden_params})
            else:
                setattr(model_response, HIDDEN_PARAMS_ATTR, chunk_hidden_params)
        return model_response

    @staticmethod
    def _get_provider_response_model(
        chunks: Sequence["_BaseChunk"],
        first_chunk_model: str,
    ) -> str | None:
        models: Final = tuple(
            model
            for chunk in chunks
            if isinstance((hidden_params := chunk.get("_hidden_params")), Mapping)
            if isinstance((model := hidden_params.get("provider_response_model")), str) and model
        )
        return next(
            (model for model in models if model != first_chunk_model),
            models[0] if models else None,
        )

    @staticmethod
    def _get_upstream_provider(chunks: Sequence[object]) -> str | None:
        def _provider_from_chunk(chunk: object) -> str | None:
            hidden_params: Final = get_hidden_params(chunk)
            if hidden_params is None:
                return None
            provider: Final[object] = hidden_params.get("upstream_provider")
            return provider if isinstance(provider, str) and provider else None

        return next(
            (provider for chunk in chunks if (provider := _provider_from_chunk(chunk)) is not None),
            None,
        )

    @staticmethod
    def apply_provider_assembled_streaming_metadata(
        response: ModelResponse,
        chunks: list[object],
        logging_obj: "Logging | None" = None,
    ) -> None:
        if not chunks:
            return

        model: Final[str | None] = getattr(response, "model", None)
        if not model:
            return

        custom_llm_provider = None
        if logging_obj is not None:
            custom_llm_provider = logging_obj.model_call_details.get("custom_llm_provider")

        try:
            from litellm.litellm_core_utils.get_llm_provider_logic import (
                get_llm_provider,
            )
            from litellm.types.utils import LlmProviders
            from litellm.utils import ProviderConfigManager

            if custom_llm_provider:
                provider = LlmProviders(custom_llm_provider)
            else:
                _, provider_str, _, _ = get_llm_provider(model)
                provider = LlmProviders(provider_str)

            provider_config: Final = ProviderConfigManager.get_provider_chat_config(
                model=model,
                provider=provider,
            )
            if provider_config is not None:
                provider_config.apply_assembled_streaming_response_metadata(
                    response=response,
                    chunks=chunks,
                )
        except Exception as e:
            verbose_logger.debug(
                "apply_provider_assembled_streaming_metadata failed for model=%s: %s",
                model,
                e,
            )

    @staticmethod
    def _get_chunk_id(chunks: Sequence["_BaseChunk"]) -> str:
        """
        Chunks:
        [{"id": ""}, {"id": "1"}, {"id": "1"}]
        """
        for chunk in chunks:
            if chunk_id := chunk.get("id"):
                return chunk_id
        return ""

    @staticmethod
    def _get_role_from_chunks(chunks: Sequence["_BaseChunk"]) -> str:
        return ChunkProcessor._role_of_choice(next((c["choices"][0] for c in chunks if c.get("choices")), None))

    @staticmethod
    def _role_of_choice(choice: object) -> str:
        match choice:
            case StreamingChoices(delta=Delta(role=str() as role)) | {"delta": {"role": str() as role}} if role:
                return role
            case _:
                return "assistant"

    @staticmethod
    def _finish_reason_of_chunks(chunks: Sequence["_BaseChunk"], unreported: str = "stop") -> object:
        finish_reason = unreported
        for chunk in chunks:
            if "choices" in chunk and len(chunk["choices"]) > 0:
                chunk_finish_reason = None
                if hasattr(chunk["choices"][0], "finish_reason"):
                    chunk_finish_reason = chunk["choices"][0].finish_reason
                elif "finish_reason" in chunk["choices"][0]:
                    chunk_finish_reason = _CHOICE_FIELD_VALUE.validate_python(chunk["choices"][0]["finish_reason"])
                if chunk_finish_reason is not None:
                    finish_reason = chunk_finish_reason
        return finish_reason

    @staticmethod
    def build_base_choice(index: int, chunks: Sequence["_BaseChunk"]) -> Choices:
        choices: Final = tuple(chain.from_iterable(chunk.get("choices") or () for chunk in chunks))
        provider_specific_fields: Final = _last_provider_specific_fields(choices)
        return Choices(
            index=index,
            finish_reason=ChunkProcessor._finish_reason_of_chunks(
                chunks, unreported="tool_calls" if _carries_tool_calls(chunks) else "stop"
            ),
            message={"role": ChunkProcessor._get_role_from_chunks(chunks), "content": ""},
            provider_specific_fields=dict(provider_specific_fields) if provider_specific_fields is not None else None,
            logprobs=_joined_choice_logprobs(choices),
            **_streamed_vllm_choice_fields(choices),
        )

    @staticmethod
    def _get_model_from_chunks(chunks: Sequence["_BaseChunk"], first_chunk_model: str) -> str:
        """
        Get the actual model from chunks, preferring a model that differs from the first chunk.

        For Azure Model Router, the first chunk may have the request model (e.g., 'azure-model-router')
        while subsequent chunks have the actual model (e.g., 'gpt-4.1-nano-2025-04-14').
        This method finds the actual model for accurate cost calculation.
        """
        # Look for a model in chunks that differs from the first chunk's model
        for chunk in chunks:
            chunk_model = chunk.get("model")
            if chunk_model and chunk_model != first_chunk_model:
                return chunk_model
        # Fall back to first chunk's model if no different model found
        return first_chunk_model

    @staticmethod
    def _get_service_tier_from_chunks(chunks: Sequence["_BaseChunk"]) -> str | None:
        return next(
            (tier for chunk in reversed(chunks) if isinstance(tier := chunk.get("service_tier"), str) and tier),
            None,
        )

    def build_base_response(
        self,
        chunks: Sequence["_BaseChunk"],
        choice_streams: Sequence[tuple[int, Sequence["_BaseChunk"]]],
    ) -> ModelResponse:
        chunk = self.first_chunk
        id: Final = ChunkProcessor._get_chunk_id(chunks)
        object: Final = chunk["object"]
        created: Final = chunk["created"]
        first_chunk_model: Final = chunk["model"]
        # Get the actual model - for Azure Model Router, this finds the real model from later chunks
        model: Final = ChunkProcessor._get_model_from_chunks(chunks, first_chunk_model)
        system_fingerprint: Final = chunk.get("system_fingerprint", None)
        service_tier: Final = ChunkProcessor._get_service_tier_from_chunks(chunks)

        role: Final = ChunkProcessor._get_role_from_chunks(chunks)
        finish_reason: Final = ChunkProcessor._finish_reason_of_chunks(chunks)
        single_choice_fields: Final = _last_provider_specific_fields(_first_choices(chunks))

        # Initialize the response dictionary
        response = ModelResponse(
            **{
                "id": id,
                "object": object,
                "created": created,
                "model": model,
                "system_fingerprint": system_fingerprint,
                **(
                    {"provider_specific_fields": chunks[0].get("provider_specific_fields")}
                    if system_fingerprint == "fp_ollama"
                    else {}
                ),
                **(
                    MappingProxyType({"service_tier": service_tier})
                    if service_tier is not None
                    else MappingProxyType({})
                ),
                **streamed_prompt_fields(chunks),
                **streamed_metrics(chunks),
                "choices": (
                    [ChunkProcessor.build_base_choice(index, choice_chunks) for index, choice_chunks in choice_streams]
                    if len(choice_streams) > 1
                    else [
                        {
                            "index": 0,
                            "message": {"role": role, "content": ""},
                            "finish_reason": finish_reason,
                            "provider_specific_fields": (
                                dict(single_choice_fields) if single_choice_fields is not None else None
                            ),
                            "logprobs": _joined_choice_logprobs(_first_choices(chunks)),
                            **_streamed_vllm_choice_fields(_first_choices(chunks)),
                        }
                    ]
                ),
                "usage": {
                    "prompt_tokens": 0,  # Modify as needed
                    "completion_tokens": 0,  # Modify as needed
                    "total_tokens": 0,  # Modify as needed
                },
            }
        )

        response = self.update_model_response_with_hidden_params(model_response=response, chunk=chunk)
        provider_response_model: Final = self._get_provider_response_model(
            chunks,
            first_chunk_model,
        )
        upstream_provider: Final = self._get_upstream_provider(chunks)
        provider_hidden_params: Final[Mapping[str, str]] = MappingProxyType(
            {
                key: value
                for key, value in (
                    ("provider_response_model", provider_response_model),
                    ("upstream_provider", upstream_provider),
                )
                if value is not None
            }
        )
        if provider_hidden_params:
            response_hidden_params: Final[Mapping[str, builtins.object]] = get_hidden_params(response) or {}
            set_hidden_params(
                response,
                dict(response_hidden_params, **provider_hidden_params),
            )
        return response

    @staticmethod
    def iter_keyed_tool_calls(
        tool_call_chunks: Sequence["_ToolCallChunk"],
    ) -> Iterator[tuple[_ToolCallKey, _ToolCallDeltaItem]]:
        """Pair each tool call delta with the call it belongs to.

        An upstream that leaves `index` out, as Gemini's OpenAI-compatible endpoint does, sends every parallel call
        on index 0. A function delta with a name, a new id, and arguments that open a JSON object starts another call
        on that index only once the arguments so far are a complete JSON object, since anything else is the same
        call being announced again.
        """
        pending_arguments: Final[dict[tuple[int, int], list[str]]] = {}  # mutable-ok: filled while walking the deltas
        last_ids: Final[dict[tuple[int, int], object]] = {}  # mutable-ok: filled while walking the deltas
        call_counts: Final[dict[tuple[int, int], int]] = {}  # mutable-ok: filled while walking the deltas
        for chunk in tool_call_chunks:
            for choice in chunk["choices"]:
                delta = choice.get("delta")
                if not delta:
                    continue
                choice_index = choice.get("index", 0)
                for tool_call in delta.get("tool_calls") or ():
                    if not tool_call:
                        continue
                    if _field_of(tool_call, "function") is None and _field_of(tool_call, "custom") is None:
                        continue
                    slot = (
                        choice_index,
                        tool_call.get("index", 0) if isinstance(tool_call, dict) else getattr(tool_call, "index", 0),
                    )
                    delta_id = _field_of(tool_call, "id")
                    delta_arguments = _field_of(_field_of(tool_call, "function"), "arguments")
                    if delta_id:
                        announces_a_call = (
                            isinstance(delta_arguments, str)
                            and delta_arguments.lstrip().startswith("{")
                            and any(name_kind == "name" for name_kind, _ in _iter_name_pieces(tool_call))
                        )
                        if (
                            announces_a_call
                            and last_ids.get(slot) not in (None, delta_id)
                            and _is_json_object("".join(pending_arguments.get(slot, ())))
                        ):
                            call_counts[slot] = call_counts.get(slot, 0) + 1
                            pending_arguments.pop(slot, None)
                        last_ids[slot] = delta_id
                    if isinstance(delta_arguments, str):
                        pending_arguments.setdefault(slot, []).append(delta_arguments)
                    yield (*slot, call_counts.get(slot, 0)), tool_call

    @staticmethod
    def _iter_tool_call_fragments(
        keyed_tool_calls: Iterable[tuple[_ToolCallKey, _ToolCallDeltaItem]],
    ) -> Iterator[tuple[_ToolCallKey, str, str]]:
        for key, tool_call in keyed_tool_calls:
            if isinstance(tool_call, dict):
                function = tool_call.get("function")
                if isinstance(function, dict):
                    if fragment_arguments := function.get("arguments"):
                        yield key, "arguments", fragment_arguments
                elif function_arguments := getattr(function, "arguments", None):
                    yield key, "arguments", function_arguments
                custom = tool_call.get("custom")
                if isinstance(custom, dict) and (custom_input := custom.get("input")):
                    yield key, "custom_input", custom_input
            else:
                function = getattr(tool_call, "function", None)
                if object_arguments := getattr(function, "arguments", None):
                    yield key, "arguments", object_arguments
                custom = getattr(tool_call, "custom", None)
                if object_custom_input := getattr(custom, "input", None):
                    yield key, "custom_input", object_custom_input

    @staticmethod
    def _join_fragments_by_key_and_field(
        fragment_records: Iterator[tuple[_ToolCallKey, str, str]],
    ) -> Mapping[tuple[_ToolCallKey, str], str]:
        def group_key(record: tuple[_ToolCallKey, str, str]) -> tuple[_ToolCallKey, str]:
            return record[0], record[1]

        return MappingProxyType(
            {
                key: "".join(fragment for _, _, fragment in group)
                for key, group in groupby(sorted(fragment_records, key=group_key), key=group_key)
            }
        )

    def get_combined_tool_content(
        self, tool_call_chunks: Sequence["_ToolCallChunk"]
    ) -> list[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall]:
        tool_calls_list: list[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall] = []
        tool_call_map: Final[dict[_ToolCallKey, _ToolCallAccumulator]] = {}
        name_pieces: Final[_NamePieces] = {}

        keyed_tool_calls: Final = tuple(self.iter_keyed_tool_calls(tool_call_chunks))
        for index, tool_call in keyed_tool_calls:
            if index not in tool_call_map:
                tool_call_map[index] = _ToolCallAccumulator()

            delta_names = tuple(_iter_name_pieces(tool_call))
            if (
                delta_names
                and (delta_id := _field_of(tool_call, "id"))
                and tool_call_map[index].id not in (None, delta_id)
            ):
                name_pieces.pop((index, "name"), None)
                name_pieces.pop((index, "custom_name"), None)
                tool_call_map[index] = replace(tool_call_map[index], type=None, caller=None)
            for name_kind, piece in delta_names:
                name_pieces.setdefault((index, name_kind), []).append(piece)

            if isinstance(tool_call, dict):
                if fragment_id := tool_call.get("id"):
                    tool_call_map[index] = replace(tool_call_map[index], id=fragment_id)
                if fragment_type := tool_call.get("type"):
                    tool_call_map[index] = replace(tool_call_map[index], type=fragment_type)
            else:
                if hasattr(tool_call, "id") and tool_call.id:
                    tool_call_map[index] = replace(tool_call_map[index], id=tool_call.id)
                if hasattr(tool_call, "type") and tool_call.type:
                    tool_call_map[index] = replace(tool_call_map[index], type=tool_call.type)

            if (fragment_caller := _code_execution_caller(_field_of(tool_call, "caller"))) is not None:
                tool_call_map[index] = replace(tool_call_map[index], caller=fragment_caller)

            # Preserve provider_specific_fields from streaming chunks
            provider_fields: object = None
            if isinstance(tool_call, dict):
                provider_fields = tool_call.get("provider_specific_fields")
                if not provider_fields and isinstance(fragment_function := tool_call.get("function"), dict):
                    provider_fields = fragment_function.get("provider_specific_fields")
            else:
                object_provider_fields: object = getattr(tool_call, "provider_specific_fields", None)
                if object_provider_fields:
                    provider_fields = object_provider_fields
                else:
                    function_provider_fields: object = getattr(
                        getattr(tool_call, "function", None),
                        "provider_specific_fields",
                        None,
                    )
                    if function_provider_fields:
                        provider_fields = function_provider_fields

            if provider_fields:
                # Merge provider_specific_fields if multiple chunks have them
                tool_call_map[index] = replace(
                    tool_call_map[index],
                    provider_specific_fields=(
                        {**(tool_call_map[index].provider_specific_fields or {}), **provider_fields}
                        if isinstance(provider_fields, dict)
                        else dict(tool_call_map[index].provider_specific_fields or {})
                    ),
                )

        joined_fragments: Final = self._join_fragments_by_key_and_field(
            self._iter_tool_call_fragments(keyed_tool_calls)
        )

        # Convert the map to a list of tool calls
        for index in sorted(tool_call_map.keys()):
            tool_call_data = tool_call_map[index]
            if tool_call_data.id and (custom_name_pieces := name_pieces.get((index, "custom_name"))):
                tool_calls_list.append(
                    ChatCompletionMessageCustomToolCall(
                        id=tool_call_data.id,
                        custom=ChatCompletionCustomToolCallPayload(
                            name=_join_name_pieces(custom_name_pieces),
                            input=joined_fragments.get((index, "custom_input"), ""),
                        ),
                    )
                )
            elif tool_call_data.id and (function_name_pieces := name_pieces.get((index, "name"))):
                combined_arguments = joined_fragments.get((index, "arguments"), "") or "{}"

                # Build function - provider_specific_fields should be on tool_call level, not function level
                function = Function(
                    arguments=combined_arguments,
                    name=_join_name_pieces(function_name_pieces),
                )

                # Prepare params for ChatCompletionMessageToolCall
                # Add provider_specific_fields if present (for thought signatures in Gemini 3)
                tool_call = ChatCompletionMessageToolCall(
                    id=tool_call_data.id,
                    function=function,
                    type=tool_call_data.type or "function",
                    **(
                        {"provider_specific_fields": dict(tool_call_data.provider_specific_fields)}
                        if tool_call_data.provider_specific_fields
                        else {}
                    ),
                    **({"caller": dict(tool_call_data.caller)} if tool_call_data.caller is not None else {}),
                )
                tool_calls_list.append(tool_call)

        return tool_calls_list

    def get_combined_function_call_content(self, function_call_chunks: Sequence["_FunctionCallChunk"]) -> FunctionCall:
        argument_list: Final = []
        delta = function_call_chunks[0]["choices"][0]["delta"]
        function_call = delta.get("function_call", "")
        function_call_name: Final = function_call.name

        for chunk in function_call_chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta = choice.get("delta", {})
                function_call = delta.get("function_call", "")

                # Check if a function call is present
                if function_call:
                    # Now, function_call is expected to be a dictionary
                    arguments = function_call.arguments
                    argument_list.append(arguments)

        combined_arguments: Final = "".join(argument_list)

        return FunctionCall(
            name=function_call_name,
            arguments=combined_arguments,
        )

    def get_combined_content(
        self, chunks: Sequence["_ContentChunk"], delta_key: str = "content"
    ) -> ChatCompletionAssistantContentValue:
        content_list: Final[list[str]] = []
        for chunk in chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta = choice.get("delta", {})
                content = delta.get(delta_key, "")
                if content is None:
                    continue  # openai v1.0.0 sets content = None for chunks
                content_list.append(content)

        # Combine the "content" strings into a single string || combine the 'function' strings into a single string
        combined_content: Final = "".join(content_list)

        # Update the "content" field within the response dictionary
        return combined_content

    def get_combined_thinking_content(
        self, chunks: Sequence["_ThinkingChunk"]
    ) -> list[Union["ChatCompletionThinkingBlock", "ChatCompletionRedactedThinkingBlock"]] | None:
        from litellm.types.llms.openai import (
            ChatCompletionRedactedThinkingBlock,
            ChatCompletionThinkingBlock,
        )

        thinking_blocks: Final[list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]] = []
        current_thinking_text_parts: list[str] = []
        current_signature: str | None = None

        def _flush_thinking_block() -> None:
            nonlocal current_thinking_text_parts, current_signature
            if current_signature:
                thinking_blocks.append(
                    ChatCompletionThinkingBlock(
                        type="thinking",
                        thinking="".join(current_thinking_text_parts),
                        signature=current_signature,
                    )
                )
            current_thinking_text_parts = []
            current_signature = None

        for chunk in chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta = choice.get("delta", {})
                thinking = delta.get("thinking_blocks", None)
                if thinking and isinstance(thinking, list):
                    for thinking_block in thinking:
                        thinking_type = thinking_block.get("type", None)
                        if thinking_type and thinking_type == "redacted_thinking":
                            _flush_thinking_block()
                            redacted_data = thinking_block.get("data", None)
                            if redacted_data:
                                thinking_blocks.append(
                                    ChatCompletionRedactedThinkingBlock(
                                        type="redacted_thinking",
                                        data=redacted_data,
                                    )
                                )
                        else:
                            thinking_text = thinking_block.get("thinking", None)
                            if thinking_text:
                                current_thinking_text_parts.append(thinking_text)
                            signature = thinking_block.get("signature", None)
                            if signature:
                                current_signature = signature
                                _flush_thinking_block()

        _flush_thinking_block()

        if len(thinking_blocks) > 0:
            return list(_with_text_offsets(thinking_blocks, chunks))
        return None

    def get_combined_reasoning_content(self, chunks: Sequence["_ContentChunk"]) -> ChatCompletionAssistantContentValue:
        return self.get_combined_content(chunks, delta_key="reasoning_content")

    def get_combined_audio_content(self, chunks: Sequence["_AudioChunk"]) -> ChatCompletionAudioResponse:
        base64_data_list: Final[list[str]] = []
        transcript_list: Final[list[str]] = []
        expires_at: int | None = None
        id: str | None = None

        for chunk in chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta: _AudioDelta = choice.get("delta") or {}
                audio: ChatCompletionAudioDelta | None = delta.get("audio")
                if audio is not None:
                    for k, v in audio.items():
                        if k == "data" and v is not None and isinstance(v, str):
                            base64_data_list.append(v)
                        elif k == "transcript" and v is not None and isinstance(v, str):
                            transcript_list.append(v)
                        elif k == "expires_at" and v is not None and isinstance(v, int):
                            expires_at = v
                        elif k == "id" and v is not None and isinstance(v, str):
                            id = v

        concatenated_audio: Final = concatenate_base64_list(base64_data_list)
        return ChatCompletionAudioResponse(
            data=concatenated_audio,
            expires_at=expires_at or int(time.time() + 3600),
            transcript="".join(transcript_list),
            id=id,
        )

    def _usage_chunk_calculation_helper(self, usage_chunk: Usage) -> "_UsageSummary":
        prompt_tokens = 0
        completion_tokens = 0
        ## anthropic prompt caching information ##
        cache_creation_input_tokens: int | None = None
        cache_read_input_tokens: int | None = None
        completion_tokens_details: CompletionTokensDetails | None = None
        prompt_tokens_details: PromptTokensDetailsWrapper | None = None
        cost: float | None = None

        if "prompt_tokens" in usage_chunk:
            prompt_tokens = usage_chunk.prompt_tokens or 0
        if "completion_tokens" in usage_chunk:
            completion_tokens = usage_chunk.completion_tokens or 0
        cache_token_fields: Final = require_attributes(usage_chunk, _CacheTokenFields, "get")
        if "cache_creation_input_tokens" in usage_chunk:
            cache_creation_input_tokens = cache_token_fields.get("cache_creation_input_tokens")
        if "cache_read_input_tokens" in usage_chunk:
            cache_read_input_tokens = cache_token_fields.get("cache_read_input_tokens")
        if "cost" in usage_chunk:
            cost = usage_chunk.cost
        if hasattr(usage_chunk, "completion_tokens_details"):
            if isinstance(usage_chunk.completion_tokens_details, dict):
                completion_tokens_details = CompletionTokensDetails(**usage_chunk.completion_tokens_details)
            elif isinstance(usage_chunk.completion_tokens_details, CompletionTokensDetails):
                completion_tokens_details = usage_chunk.completion_tokens_details
        if hasattr(usage_chunk, "prompt_tokens_details"):
            if isinstance(usage_chunk.prompt_tokens_details, dict):
                prompt_tokens_details = PromptTokensDetailsWrapper(**usage_chunk.prompt_tokens_details)
            elif isinstance(usage_chunk.prompt_tokens_details, PromptTokensDetailsWrapper):
                prompt_tokens_details = usage_chunk.prompt_tokens_details

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cache_creation_input_tokens": cache_creation_input_tokens,
            "cache_read_input_tokens": cache_read_input_tokens,
            "completion_tokens_details": completion_tokens_details,
            "prompt_tokens_details": prompt_tokens_details,
            "cost": cost,
        }

    def count_reasoning_tokens(self, response: ModelResponse) -> int | None:
        reasoning_tokens: int | None = None
        for choice in response.choices:
            if (
                hasattr(cast(Choices, choice).message, "reasoning_content")
                and cast(Choices, choice).message.reasoning_content
            ):
                if reasoning_tokens is None:
                    reasoning_tokens = 0
                reasoning_tokens += token_counter(
                    text=cast(Choices, choice).message.reasoning_content,
                    count_response_tokens=True,
                )

        return reasoning_tokens

    @staticmethod
    def extract_usage_chunk(
        chunk: "_UsageBearingChunk | ModelResponse | ModelResponseStream | TextCompletionResponse",
    ) -> Usage | None:
        usage_chunk: Final = _reported_usage_from_chunk(chunk)

        if isinstance(usage_chunk, dict):
            return Usage(**_usage_fields(usage_chunk))
        if usage_chunk is None or isinstance(usage_chunk, Usage):
            return usage_chunk
        return Usage(**_usage_fields(require_attributes(usage_chunk, _SupportsModelDump, "model_dump").model_dump()))

    def _calculate_usage_per_chunk(
        self,
        chunks: Sequence["_UsageBearingChunk | ModelResponse"],
    ) -> "UsagePerChunk":
        from litellm.types.litellm_core_utils.streaming_chunk_builder_utils import (
            UsagePerChunk,
        )

        # None means no usage chunk reported the count, which is the only case
        # calculate_usage() estimates with the tokenizer. An explicit provider 0
        # is a reported count and stays 0; a reported count is never replaced by
        # a later chunk's 0 (Ollama sends 0/0 on every chunk before the done one).
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        # Anthropic's `message_start` SSE event carries usage.output_tokens=1 as a
        # cursor/placeholder; the real value only arrives in `message_delta`.
        # If a stream is cancelled before `message_delta` lands, the accumulator
        # below leaves completion_tokens stuck at 1, a reported count that
        # calculate_usage() would keep. Count the completion-bearing
        # usage events so `_reset_anthropic_cursor_completion_tokens` can tell a
        # legitimate single-token reply (Anthropic emits 1 in BOTH message_start
        # AND message_delta, so >=2 events is positive evidence message_delta
        # arrived) from a stale lone cursor.
        completion_usage_updates = 0
        ## anthropic prompt caching information ##
        cache_creation_input_tokens: int | None = None
        cache_read_input_tokens: int | None = None

        server_tool_use: ServerToolUse | None = None
        web_search_requests: int | None = None
        google_maps_grounding_requests: int | None = None
        completion_tokens_details: CompletionTokensDetails | None = None
        prompt_tokens_details: PromptTokensDetailsWrapper | None = None
        # Anthropic emits the cache-creation TTL breakdown (5m/1h split) only on
        # the `message_start` event; the later `message_delta` carries the flat
        # cache-creation count but drops the nested breakdown. prompt_tokens_details
        # is last-wins, so without preserving this separately the 1h breakdown is
        # lost and 1h cache writes get billed at the 5m rate.
        cache_creation_token_details: CacheCreationTokenDetails | None = None
        cost: float | None = None

        usage_chunks: Final = tuple(self.extract_usage_chunk(chunk) for chunk in chunks)
        for usage_chunk in usage_chunks:
            if usage_chunk is not None:
                usage_chunk_dict = self._usage_chunk_calculation_helper(usage_chunk)
                if usage_chunk_dict["prompt_tokens"] is not None and (
                    usage_chunk_dict["prompt_tokens"] > 0 or prompt_tokens is None
                ):
                    prompt_tokens = usage_chunk_dict["prompt_tokens"]
                if usage_chunk_dict["completion_tokens"] is not None and (
                    usage_chunk_dict["completion_tokens"] > 0 or completion_tokens is None
                ):
                    completion_tokens = usage_chunk_dict["completion_tokens"]
                if usage_chunk_dict["completion_tokens"] is not None and usage_chunk_dict["completion_tokens"] > 0:
                    completion_usage_updates += 1
                if usage_chunk_dict["cache_creation_input_tokens"] is not None and (
                    _reports_prompt_side_usage(usage_chunk_dict) or cache_creation_input_tokens is None
                ):
                    cache_creation_input_tokens = usage_chunk_dict["cache_creation_input_tokens"]
                if usage_chunk_dict["cache_read_input_tokens"] is not None and (
                    _reports_prompt_side_usage(usage_chunk_dict) or cache_read_input_tokens is None
                ):
                    cache_read_input_tokens = usage_chunk_dict["cache_read_input_tokens"]
                if usage_chunk_dict["completion_tokens_details"] is not None:
                    completion_tokens_details = usage_chunk_dict["completion_tokens_details"]
                if hasattr(usage_chunk, "server_tool_use") and usage_chunk.server_tool_use is not None:
                    # Coerce dict to ServerToolUse so downstream cost-calc code
                    # (which accesses .web_search_requests as an attribute)
                    # doesn't raise AttributeError. Some providers / streaming
                    # paths leave server_tool_use as a plain dict on the chunk.
                    if isinstance(usage_chunk.server_tool_use, dict):
                        server_tool_use = ServerToolUse(**usage_chunk.server_tool_use)
                    elif isinstance(usage_chunk.server_tool_use, ServerToolUse):
                        server_tool_use = usage_chunk.server_tool_use
                    else:
                        server_tool_use = ServerToolUse.model_validate(usage_chunk.server_tool_use)
                if usage_chunk_dict["prompt_tokens_details"] is not None:
                    chunk_web_search_requests: int | None = getattr(
                        usage_chunk_dict["prompt_tokens_details"],
                        "web_search_requests",
                        None,
                    )
                    if chunk_web_search_requests is not None:
                        web_search_requests = chunk_web_search_requests
                    chunk_google_maps_grounding_requests: int | None = getattr(
                        usage_chunk_dict["prompt_tokens_details"],
                        "google_maps_grounding_requests",
                        None,
                    )
                    if chunk_google_maps_grounding_requests is not None:
                        google_maps_grounding_requests = chunk_google_maps_grounding_requests

                prompt_tokens_details = usage_chunk_dict["prompt_tokens_details"] or prompt_tokens_details

                cache_creation_token_details = capture_cache_creation_token_details(
                    prompt_tokens_details, cache_creation_token_details
                )

                if Usage.dropped_non_finite_cost(usage_chunk):
                    cost = None
                elif usage_chunk_dict["cost"] is not None:
                    cost = usage_chunk_dict["cost"]

        prompt_tokens_details = attach_cache_creation_token_details(prompt_tokens_details, cache_creation_token_details)

        recovered_completion_tokens: Final = self._reset_anthropic_cursor_completion_tokens(
            chunks=chunks,
            completion_tokens=completion_tokens,
            completion_usage_updates=completion_usage_updates,
        )
        cursor_was_reset: Final = recovered_completion_tokens != completion_tokens

        return UsagePerChunk(
            prompt_tokens=prompt_tokens,
            completion_tokens=recovered_completion_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            server_tool_use=(
                server_tool_use
                if server_tool_use is not None
                else next(filter(None, map(_unreported_server_tool_use, chunks)), None)
            ),
            web_search_requests=web_search_requests,
            google_maps_grounding_requests=google_maps_grounding_requests,
            completion_tokens_details=None if cursor_was_reset else completion_tokens_details,
            prompt_tokens_details=prompt_tokens_details,
            cost=cost,
            inference_geo=self._last_provider_pricing_field(usage_chunks, "inference_geo"),
            speed=self._last_provider_pricing_field(usage_chunks, "speed"),
            service_tier=self._last_provider_pricing_field(usage_chunks, "service_tier"),
            iterations=next(
                (
                    attempts
                    for usage_chunk in reversed(usage_chunks)
                    if (attempts := _iterations_of(usage_chunk)) is not None
                ),
                None,
            ),
        )

    @staticmethod
    def _last_provider_pricing_field(usage_chunks: Sequence[Usage | None], field: str) -> str | None:
        """
        Last value of a provider-specific usage field that changes pricing but is not a
        declared ``Usage`` field, e.g. Anthropic's ``speed`` (fast mode multiplies
        non-cache token cost) and ``inference_geo``.
        """
        values: Final = [
            value
            for usage_chunk in usage_chunks
            if usage_chunk is not None and isinstance(value := getattr(usage_chunk, field, None), str)
        ]
        return values[-1] if values else None

    @staticmethod
    def _finish_reason_of_choice(choice: object) -> str | None:
        match choice:
            case StreamingChoices(finish_reason=reason) | Choices(finish_reason=reason):
                return reason
            case {"finish_reason": str() as reason}:
                return reason
            case _:
                return None

    @staticmethod
    def _chunk_choices(chunk: "_UsageBearingChunk | ModelResponse | ModelResponseStream") -> Sequence[object]:
        if isinstance(chunk, dict):
            return chunk.get("choices", ())
        return getattr(chunk, "choices", ())

    @staticmethod
    def choice_indices_with_observed_finish_reason(chunks: Iterable[object]) -> frozenset[int]:
        choices: Final = tuple(chain.from_iterable(object_items(_field_of(chunk, "choices")) for chunk in chunks))
        finished: Final = frozenset(
            _stream_choice_index(choice)
            for choice in choices
            if ChunkProcessor._finish_reason_of_choice(choice) is not None
        )
        if len(frozenset(map(_stream_choice_index, choices))) > 1:
            return finished
        return frozenset({0}) if finished else frozenset()

    @staticmethod
    def _saw_finish_reason(chunks: Sequence["_UsageBearingChunk | ModelResponse"]) -> bool:
        return any(
            ChunkProcessor._finish_reason_of_choice(choice) is not None
            for chunk in chunks
            for choice in ChunkProcessor._chunk_choices(chunk)
        )

    @staticmethod
    def _reset_anthropic_cursor_completion_tokens(
        chunks: Sequence["_UsageBearingChunk | ModelResponse"],
        completion_tokens: int | None,
        completion_usage_updates: int,
    ) -> int | None:
        """Reset a stale Anthropic ``message_start`` cursor placeholder to unreported.

        See the ``completion_usage_updates`` comment in
        ``_calculate_usage_per_chunk``. The accumulated value is NOT a stale
        cursor when we saw >= 2 completion-bearing usage events or any chunk
        carried a ``finish_reason`` (positive evidence ``message_delta``
        arrived). Otherwise the only completion update we ever saw was the
        Anthropic ``message_start`` cursor, a small placeholder whose magnitude
        varies per request (1 and 8 both observed live), so reset to None and let
        ``calculate_usage()``'s ``token_counter(...)`` fallback estimate from
        the actually-received text and reasoning instead. Gated on streams
        parsed from Anthropic's message_start SSE shape (``anthropic``, or a
        chunk Anthropic's parser marked as its message_start on any provider
        that reuses it) so the heuristic does not silently affect other
        providers that legitimately report usage from a single event.
        """
        saw_non_cursor_completion: Final = completion_usage_updates >= 2 or ChunkProcessor._saw_finish_reason(chunks)
        if saw_non_cursor_completion:
            return completion_tokens

        if any(ChunkProcessor._streamed_anthropic_message_start(chunk) for chunk in chunks):
            return None
        return completion_tokens

    @staticmethod
    def _streamed_anthropic_message_start(chunk: "_UsageBearingChunk | ModelResponse") -> bool:
        hidden_params: Final = object_mapping(
            chunk.get("_hidden_params") if isinstance(chunk, dict) else getattr(chunk, "_hidden_params", None)
        )
        return hidden_params is not None and (
            hidden_params.get("custom_llm_provider") == "anthropic"
            or hidden_params.get("anthropic_message_start") is True
        )

    def calculate_usage(
        self,
        chunks: Sequence["_UsageBearingChunk | ModelResponse"],
        model: str,
        completion_output: str,
        messages: Sequence[object] | None = None,
        reasoning_tokens: int | None = None,
        count_prompt_tokens: Callable[[], int] | None = None,
    ) -> Usage:
        """
        Calculate usage for the given chunks.
        """
        returned_usage = Usage()
        # # Update usage information if needed

        calculated_usage_per_chunk: Final = self._calculate_usage_per_chunk(chunks=chunks)
        prompt_tokens: Final = calculated_usage_per_chunk["prompt_tokens"]
        completion_tokens: Final = calculated_usage_per_chunk["completion_tokens"]
        ## anthropic prompt caching information ##
        cache_creation_input_tokens: Final[int | None] = calculated_usage_per_chunk["cache_creation_input_tokens"]
        cache_read_input_tokens: Final[int | None] = calculated_usage_per_chunk["cache_read_input_tokens"]

        server_tool_use: Final[ServerToolUse | None] = calculated_usage_per_chunk["server_tool_use"]
        web_search_requests: Final[int | None] = calculated_usage_per_chunk["web_search_requests"]
        google_maps_grounding_requests: Final[int | None] = calculated_usage_per_chunk["google_maps_grounding_requests"]
        completion_tokens_details: Final[CompletionTokensDetails | None] = calculated_usage_per_chunk[
            "completion_tokens_details"
        ]
        prompt_tokens_details: PromptTokensDetailsWrapper | None = calculated_usage_per_chunk["prompt_tokens_details"]
        cost: Final[float | None] = calculated_usage_per_chunk["cost"]

        try:
            returned_usage.prompt_tokens = (
                prompt_tokens
                if prompt_tokens is not None
                else (count_prompt_tokens() if count_prompt_tokens else token_counter(model=model, messages=messages))
            )
        except Exception:  # don't allow this failing to block a complete streaming response from being returned
            print_verbose("token_counter failed, assuming prompt tokens is 0")
            returned_usage.prompt_tokens = 0
        returned_usage.completion_tokens = (
            completion_tokens
            if completion_tokens is not None
            else (
                token_counter(
                    model=model,
                    text=completion_output,
                    count_response_tokens=True,  # count_response_tokens is a Flag to tell token counter this is a response, No need to add extra tokens we do for input messages
                )
                + (reasoning_tokens or 0)
            )
        )
        returned_usage.total_tokens = returned_usage.prompt_tokens + returned_usage.completion_tokens

        if cache_creation_input_tokens is not None:
            returned_usage._cache_creation_input_tokens = cache_creation_input_tokens
            setattr(
                returned_usage,
                "cache_creation_input_tokens",
                cache_creation_input_tokens,
            )  # for anthropic
        if cache_read_input_tokens is not None:
            returned_usage._cache_read_input_tokens = cache_read_input_tokens
            setattr(returned_usage, "cache_read_input_tokens", cache_read_input_tokens)  # for anthropic
        if completion_tokens_details is not None:
            if isinstance(completion_tokens_details, CompletionTokensDetails):
                returned_usage.completion_tokens_details = CompletionTokensDetailsWrapper.model_validate(
                    completion_tokens_details.model_dump()
                )
            else:
                returned_usage.completion_tokens_details = completion_tokens_details

        if reasoning_tokens is not None:
            capped_reasoning_tokens: Final = min(max(0, reasoning_tokens), returned_usage.completion_tokens)
            if returned_usage.completion_tokens_details is None:
                returned_usage.completion_tokens_details = CompletionTokensDetailsWrapper(
                    reasoning_tokens=capped_reasoning_tokens,
                    text_tokens=returned_usage.completion_tokens - capped_reasoning_tokens,
                )
            elif (
                returned_usage.completion_tokens_details is not None
                and returned_usage.completion_tokens_details.reasoning_tokens is None
            ):
                returned_usage.completion_tokens_details.reasoning_tokens = capped_reasoning_tokens
                if returned_usage.completion_tokens_details.text_tokens is None:
                    returned_usage.completion_tokens_details.text_tokens = (
                        returned_usage.completion_tokens - capped_reasoning_tokens
                    )
        if prompt_tokens_details is not None:
            returned_usage.prompt_tokens_details = prompt_tokens_details

        if server_tool_use is not None:
            returned_usage.server_tool_use = server_tool_use
        returned_usage.prompt_tokens_details = apply_grounding_request_counts(
            returned_usage.prompt_tokens_details,
            web_search_requests,
            google_maps_grounding_requests,
        )

        if cost is not None:
            setattr(returned_usage, "cost", cost)

        # Return a new usage object with the new values

        provider_pricing_fields: Final = {
            field: value
            for field, value in (
                ("inference_geo", calculated_usage_per_chunk["inference_geo"]),
                ("speed", calculated_usage_per_chunk["speed"]),
                ("service_tier", calculated_usage_per_chunk["service_tier"]),
                ("iterations", calculated_usage_per_chunk["iterations"]),
            )
            if value is not None
        }

        returned_usage = Usage(**_usage_fields(returned_usage.model_dump()), **provider_pricing_fields)

        return returned_usage


def concatenate_base64_list(base64_strings: Sequence[str]) -> str:
    """
    Concatenates a list of base64-encoded strings.

    Args:
        base64_strings (List[str]): A list of base64 strings to concatenate.

    Returns:
        str: The concatenated result as a base64-encoded string.
    """
    # Decode each base64 string and collect the resulting bytes
    combined_bytes: Final = b"".join(base64.b64decode(b64_str) for b64_str in base64_strings)

    # Encode the concatenated bytes back to base64
    return base64.b64encode(combined_bytes).decode("utf-8")


_ITERATIONS: Final[TypeAdapter[tuple[object, ...] | None]] = TypeAdapter(tuple[object, ...] | None)


def _iterations_of(usage_chunk: object) -> tuple[object, ...] | None:
    try:
        return _ITERATIONS.validate_python(getattr(usage_chunk, "iterations", None))
    except ValidationError:
        return None


_CHOICE_DICTS: Final = TypeAdapter(list[dict[str, object]])
_CHOICE_FIELD_VALUE: Final = TypeAdapter(object)


def _text_completion_chunk_from_mapping(chunk: Mapping[str, object]) -> TextCompletionResponse:
    try:
        return TextCompletionResponse.model_validate(chunk)
    except ValidationError:
        choices: Final = _CHOICE_DICTS.validate_python(chunk.get("choices", []))
        return TextCompletionResponse.model_validate(
            {**chunk, "choices": [{**choice, "logprobs": None} for choice in choices]}
        )


def _as_text_completion_chunk(
    chunk: TextCompletionResponse | ModelResponseStream | Mapping[str, object],
) -> TextCompletionResponse:
    if isinstance(chunk, TextCompletionResponse):
        return chunk
    if isinstance(chunk, ModelResponseStream):
        return TextCompletionResponse(
            id=chunk.id,
            created=chunk.created,
            model=chunk.model,
            choices=[TextChoices(index=choice.index, finish_reason=choice.finish_reason) for choice in chunk.choices],
            usage=ChunkProcessor.extract_usage_chunk(chunk),
        )
    return _text_completion_chunk_from_mapping(chunk)


_LogprobsValue = TypeVar("_LogprobsValue")


def _joined_or_none(fields: Iterable[Sequence[_LogprobsValue] | None]) -> list[_LogprobsValue] | None:
    sent: Final = tuple(field for field in fields if field is not None)
    return list(chain.from_iterable(sent)) if sent else None


class _CarriesLogprobs(Protocol):
    @property
    def logprobs(self) -> object: ...


def _sent_logprobs(choice: _CarriesLogprobs) -> object:
    return choice.logprobs


def _merged_logprobs(choices: Sequence[TextChoices]) -> object:
    sent: Final = tuple(logprobs for logprobs in map(_sent_logprobs, choices) if logprobs is not None)
    parts: Final = tuple(logprobs for logprobs in sent if isinstance(logprobs, Logprobs))
    if len(parts) < len(sent):
        return sent[-1]
    if not parts:
        return None
    return Logprobs(
        text_offset=_joined_or_none(part.text_offset for part in parts),
        token_logprobs=_joined_or_none(part.token_logprobs for part in parts),
        tokens=_joined_or_none(part.tokens for part in parts),
        top_logprobs=_joined_or_none(part.top_logprobs for part in parts),
    )


def _text_of(choice: TextChoices) -> str:
    return choice.text if isinstance(choice.text, str) else ""


def _index_of(choice: TextChoices) -> int:
    try:
        return int(choice.index or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _rebuilt_text_choice(index: int, choices: Sequence[TextChoices]) -> TextChoices:
    return TextChoices(
        text="".join(map(_text_of, choices)),
        index=index,
        logprobs=_merged_logprobs(choices),
        finish_reason=next((choice.finish_reason for choice in reversed(choices) if choice.finish_reason), None),
        **_streamed_vllm_choice_fields(choices),
    )


def _reported_usage(chunk: TextCompletionResponse) -> Usage | None:
    usage: Final = ChunkProcessor.extract_usage_chunk(chunk)
    return usage if usage is not None and (usage.prompt_tokens or usage.completion_tokens) else None


def stream_chunk_builder_text_completion(
    chunks: Sequence[TextCompletionResponse | ModelResponseStream | Mapping[str, object]],
    messages: Sequence[AllMessageValues | Message] | None = None,
) -> TextCompletionResponse:
    text_chunks: Final = tuple(_as_text_completion_chunk(chunk) for chunk in chunks)
    id: Final = text_chunks[0].id
    object: Final = text_chunks[0].object
    created: Final = text_chunks[0].created
    model: Final = text_chunks[0].model
    system_fingerprint: Final = require_attributes(text_chunks[0], _SystemFingerprintField, "get").get(
        "system_fingerprint", None
    )
    all_choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in text_chunks))
    choices: Final = [
        _rebuilt_text_choice(index, tuple(group))
        for index, group in groupby(sorted(all_choices, key=_index_of), key=_index_of)
    ] or [_rebuilt_text_choice(0, ())]
    combined_content: Final = "".join(map(_text_of, choices))

    reported_usages: Final = tuple(reported for reported in map(_reported_usage, text_chunks) if reported is not None)
    usage: Final = ChunkProcessor(list(text_chunks), messages).calculate_usage(
        chunks=tuple(_UsageBearingChunk(usage=reported) for reported in reported_usages),
        model=model or "",
        completion_output=combined_content,
        messages=messages,
    )

    response: Final = {
        "id": id,
        "object": object,
        "created": created,
        "model": model,
        "system_fingerprint": system_fingerprint,
        "choices": choices,
        "usage": usage,
    }
    return TextCompletionResponse(**response)


def _logged_provider(logging_obj: Optional["Logging"]) -> object:
    if logging_obj is None:
        return None
    provider: Final[object] = logging_obj.model_call_details.get("custom_llm_provider")
    return provider


def _opencode_chunk_usage(chunk: object) -> object:
    chunk_fields: Final = as_str_mapping(chunk)
    raw_metadata: Final = (
        chunk_fields.get("usageMetadata") if chunk_fields is not None else getattr(chunk, "usageMetadata", None)
    )
    metadata: Final = as_str_mapping(raw_metadata)
    if metadata:
        billing: Final = {key: metadata[key] for key in ("cost", "opencode") if key in metadata}
        if billing:
            return billing
    return chunk_usage(chunk)


def _custom_price_beats_provider_cost(response: ModelResponse, logging_obj: Optional["Logging"]) -> bool:
    if logging_obj is None:
        return False
    custom_pricing: Final = logging_obj.custom_pricing_for(response)
    router_model_id: Final = logging_obj.get_router_model_id()
    return provider_stated_cost_is_overridden(
        custom_pricing=custom_pricing,
        custom_cost_per_token=logging_obj.custom_cost_per_token if custom_pricing else None,
        custom_cost_per_second=logging_obj.custom_cost_per_second if custom_pricing else None,
        requested_model_info_override=logging_obj.custom_model_info
        if custom_pricing and logging_obj.per_call_pricing_beats_provider_total
        else None,
        request_set_prices=logging_obj.prices_set_by_request,
        router_model_id=router_model_id if isinstance(router_model_id, str) else None,
        call_type=str(logging_obj.call_type),
    )


def _stream_builder_response_cost(
    response: ModelResponse, logging_obj: Optional["Logging"], chunks: Sequence[object]
) -> float | None:
    logged_provider: Final = _logged_provider(logging_obj)
    if logged_provider in (
        LlmProviders.OPENCODE.value,
        LlmProviders.OPENCODE_GO.value,
    ) and not _custom_price_beats_provider_cost(response, logging_obj):
        # usage.opencode only survives on the chunks, the assembled Usage keeps declared fields
        reported: Final = (
            provider_reported_usage_cost(_opencode_chunk_usage(chunk), logged_provider) for chunk in reversed(chunks)
        )
        return next((cost for cost in reported if cost is not None), None)
    if logging_obj is not None:
        return None
    provider_hint: Final = response._hidden_params.get(  # pyright: ignore[reportPrivateUsage]  # no public accessor
        "custom_llm_provider"
    )
    try:
        return litellm.completion_cost(completion_response=response, custom_llm_provider=provider_hint)
    except Exception:
        return _stream_builder_model_map_cost(response)


def _joined_streamed_citations(streamed_citations: "tuple[object, ...]") -> "list[object]":
    if all(isinstance(citation, list) for citation in streamed_citations):
        return list(streamed_citations)
    return [list(streamed_citations)]


def _stream_builder_model_map_cost(response: ModelResponse) -> float | None:
    model_name: Final = response.model
    usage: Final = getattr(response, "usage", None)
    if not model_name or not isinstance(usage, Usage):
        return None
    try:
        prompt_cost, completion_tokens_cost = litellm.cost_per_token(model=model_name, usage_object=usage)
        return prompt_cost + completion_tokens_cost
    except Exception:  # noqa: BLE001  # cost_per_token raises bare Exception for unpriceable models
        return None


def _set_hidden_response_cost(response: ModelResponse, response_cost: float) -> None:
    hidden_params: Final = response._hidden_params  # pyright: ignore[reportPrivateUsage]  # no public accessor
    hidden_params["response_cost"] = response_cost


def _set_stream_builder_response_cost(
    response: ModelResponse, logging_obj: Optional["Logging"], chunks: Sequence[object]
) -> None:
    response_cost: Final = _stream_builder_response_cost(response, logging_obj, chunks)
    if response_cost is None:
        return
    _set_hidden_response_cost(response, response_cost)


def _carry_upstream_usage_cost(
    response: ModelResponse, chunks: Sequence[object], logging_obj: Optional["Logging"]
) -> None:
    chunk_hidden_params: Final = (get_hidden_params(chunk) for chunk in reversed(chunks))
    stamped: Final = (hidden for hidden in chunk_hidden_params if hidden is not None and UPSTREAM_USAGE_COST in hidden)
    for hidden in stamped:
        set_hidden_param(response, UPSTREAM_USAGE_COST, hidden[UPSTREAM_USAGE_COST])
        return
    if _logged_provider(logging_obj) != LlmProviders.EMPIRIOLABS.value:
        return
    # usage.cost_usd only survives on the chunks, the assembled Usage keeps declared fields
    reported: Final = (
        provider_reported_usage_cost(chunk_usage(chunk), LlmProviders.EMPIRIOLABS.value) for chunk in reversed(chunks)
    )
    cost: Final = next((cost for cost in reported if cost is not None), None)
    if cost is not None:
        set_hidden_param(response, UPSTREAM_USAGE_COST, cost)


def stamp_streaming_usage_cost(usage: Usage, response: ModelResponse, logging_obj: Optional["Logging"]) -> None:
    if logging_obj is None:
        return
    if _logged_provider(logging_obj) in PROVIDERS_BILLED_FROM_THEIR_OWN_USAGE_FIELDS and (
        finite_cost(getattr(usage, "cost", None)) is not None
    ):
        return
    computed_cost: Final = logging_obj.response_cost_calculator(result=response)
    if isinstance(computed_cost, bool) or not isinstance(computed_cost, (int, float)) or computed_cost < 0:
        return
    if (
        computed_cost > 0
        or isinstance(getattr(usage, "cost", None), (int, float))
        or logging_obj.is_usage_explicitly_free(response)
    ):
        stamp_litellm_bill_on_usage(response, usage, float(computed_cost))


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except (ValueError, RecursionError):
        return False


def _field_of(value: object, name: str) -> object:
    if isinstance(value, dict):
        return cast(Mapping[str, object], value).get(name)  # cast-ok: chunk dicts are untyped JSON
    return getattr(value, name, None)


def _code_execution_caller(caller: object) -> Mapping[str, object] | None:
    fields: Final = as_str_mapping(caller)
    return fields if fields is not None and isinstance(fields.get("tool_id"), str) else None


def _first_streamed_value(chunks: Sequence[object], field: str) -> object:
    return next((value for chunk in chunks if (value := _field_of(chunk, field)) is not None), None)


def streamed_prompt_fields(chunks: Sequence[object]) -> Mapping[str, object]:
    return MappingProxyType(
        {
            field: value
            for field in VLLM_STREAM_PROMPT_FIELDS
            if (value := _first_streamed_value(chunks, field)) is not None
        }
    )


def streamed_metrics(chunks: Sequence[object]) -> Mapping[str, object]:
    metrics: Final = next(
        (value for chunk in reversed(chunks) if (value := _field_of(chunk, STREAM_USAGE_METRICS_FIELD)) is not None),
        None,
    )
    return MappingProxyType({} if metrics is None else {STREAM_USAGE_METRICS_FIELD: metrics})


def _first_choices(chunks: Iterable[object]) -> tuple[object, ...]:
    return tuple(next(iter(object_items(_field_of(chunk, "choices"))), None) for chunk in chunks)


def _as_choice_logprobs(logprobs: object) -> ChoiceLogprobs | None:
    try:
        parsed: Final = CHOICE_LOGPROBS_OR_JSON.validate_python(logprobs)
    except ValidationError:
        return None
    return parsed if isinstance(parsed, ChoiceLogprobs) else None


def _joined_choice_logprobs(choices: Iterable[object]) -> RebuiltStreamLogprobs | None:
    sent: Final = tuple(logprobs for choice in choices if (logprobs := _field_of(choice, "logprobs")) is not None)
    parts: Final = tuple(part for part in map(_as_choice_logprobs, sent) if part is not None)
    if not parts or len(parts) < len(sent):
        return None
    content: Final = _joined_or_none(part.content for part in parts)
    refusal: Final = _joined_or_none(part.refusal for part in parts)
    return RebuiltStreamLogprobs(content=content, refusal=refusal) if content or refusal else None


def _choice_extras(choice: object) -> Mapping[str, object]:
    if isinstance(choice, BaseModel):
        return choice.model_extra or {}
    return object_mapping(choice) or {}


def _streamed_vllm_choice_fields(choices: Iterable[object]) -> Mapping[str, object]:
    extras: Final = tuple(map(_choice_extras, choices))
    token_id_runs: Final = tuple(object_items(fields.get("token_ids")) for fields in extras)
    stop_reasons: Final = tuple(reason for fields in extras if (reason := fields.get("stop_reason")) is not None)
    has_token_ids: Final = any(fields.get("token_ids") is not None for fields in extras)
    streamed_values: Final[Mapping[str, object]] = MappingProxyType(
        {
            "token_ids": list(chain.from_iterable(token_id_runs)) if has_token_ids else None,
            "stop_reason": stop_reasons[-1] if stop_reasons else None,
        }
    )
    present_fields: Final = frozenset(chain.from_iterable(fields.keys() for fields in extras))
    return MappingProxyType({field: streamed_values[field] for field in VLLM_CHOICE_FIELDS if field in present_fields})


def invocation_with_half(joined: Mapping[str, object], half: Mapping[str, object]) -> Mapping[str, object]:
    return {**joined, **{key: value for key, value in half.items() if value is not None or key not in joined}}


def _joined_gemini_replay_fields(provider_field_dicts: Iterable[object]) -> Mapping[str, object]:
    """Gemini streams a server-side tool call, its response and each thought signature in separate chunks,
    and the next turn is rejected unless all of them are replayed, so join them instead of keeping the last."""
    fields: Final = tuple(filter(None, map(object_mapping, provider_field_dicts)))
    signatures: Final = list(
        chain.from_iterable(object_items(chunk_fields.get("thought_signatures")) for chunk_fields in fields)
    )
    invocations: Final = tuple(
        invocation
        for item in chain.from_iterable(
            object_items(chunk_fields.get("server_side_tool_invocations")) for chunk_fields in fields
        )
        if (invocation := object_mapping(item))
    )
    invocation_ids: Final = tuple(dict.fromkeys(invocation.get("id") for invocation in invocations))
    joined_invocations: Final = [
        reduce(invocation_with_half, (half for half in invocations if half.get("id") == invocation_id), {})
        for invocation_id in invocation_ids
    ]
    return {
        **({"thought_signatures": signatures} if signatures else {}),
        **({"server_side_tool_invocations": joined_invocations} if joined_invocations else {}),
    }


def _last_provider_specific_fields(choices: Iterable[object]) -> Mapping[str, object] | None:
    carried: Final = tuple(
        fields
        for choice in choices
        if (fields := object_mapping(_choice_extras(choice).get("provider_specific_fields")))
    )
    return carried[-1] if carried else None


def _delta_reasoning_items(delta: object) -> Sequence[object]:
    items: Final = _field_of(delta, "reasoning_items")
    return cast(Sequence[object], items) if isinstance(items, list) else ()  # cast-ok: items forwarded verbatim


def _chunk_first_delta(chunk: object) -> object:
    choices: Final = _field_of(chunk, "choices")
    if not isinstance(choices, list) or not choices:
        return None
    return _field_of(cast(Sequence[object], choices)[0], "delta")  # cast-ok: untyped chunk


def _chunk_reasoning_items(chunk: object) -> Sequence[object]:
    return _delta_reasoning_items(_chunk_first_delta(chunk))


def _chunk_refusal(chunk: object) -> str:
    refusal: Final = _field_of(_chunk_first_delta(chunk), "refusal")
    return refusal if isinstance(refusal, str) else ""


def _without_thought_signature(
    call: ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall,
) -> ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall:
    call_id: Final = _field_of(call, "id")
    if not isinstance(call_id, str) or THOUGHT_SIGNATURE_SEPARATOR not in call_id:
        return call
    return call.model_copy(update={"id": call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0]})


def _locally_counted_output(response: ModelResponse) -> str:
    from litellm.llms.anthropic.common_utils import tool_calls_with_server_tool_calls  # noqa: PLC0415  # import cycle

    return "".join(
        (choice.message.content or "")
        + (choice.message.function_call.model_dump_json() if choice.message.function_call else "")
        + "".join(
            _without_thought_signature(call).model_dump_json(
                exclude={
                    "provider_specific_fields": {"thought_signature"},
                    "function": {"provider_specific_fields": {"thought_signature"}},
                }
            )
            for call in tool_calls_with_server_tool_calls(choice.message)
        )
        for choice in response.choices
    )


def _message_refusal(choice: object) -> str:
    refusal: Final = _field_of(_field_of(choice, "message"), "refusal")
    return refusal if isinstance(refusal, str) else ""


_NON_TEXT_DELTA_FIELDS: Final = (
    "tool_calls",
    "function_call",
    "reasoning_content",
    "reasoning_items",
    "thinking_blocks",
    "annotations",
    "audio",
    "images",
    "provider_specific_fields",
    "refusal",
)


def _stream_choice_delta(choice: object) -> Mapping[str, object]:
    delta: Final = choice.get("delta", {}) if isinstance(choice, dict) else getattr(choice, "delta", {})
    if isinstance(delta, Mapping):
        return delta
    if isinstance(delta, BaseModel):
        return delta.model_dump()
    return {}


def _delta_carries_more_than_text(delta: Mapping[str, object]) -> bool:
    return any(delta.get(field) is not None for field in _NON_TEXT_DELTA_FIELDS)


def _simple_text_part(choices: Sequence[object]) -> str | None:
    deltas: Final = tuple(_stream_choice_delta(choice) for choice in choices)
    if any(_delta_carries_more_than_text(delta) for delta in deltas):
        return None
    content: Final = deltas[0].get("content")
    return content if isinstance(content, str) else ""


_NO_TRACE_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def _carry_bedrock_guardrail_trace(chunks: Sequence[object], response: ModelResponse) -> None:
    """Bedrock reports a guardrail trace once per stream, on the final metadata chunk, so the built response carries it
    under the same field as the non-streaming response (``trace`` on Converse, ``amazon-bedrock-trace`` on Invoke)."""
    traced: Final = map(_bedrock_trace_fields, reversed(chunks))
    carried: Final = next((fields for fields in traced if fields), _NO_TRACE_FIELDS)
    for field, trace in carried.items():
        setattr(response, field, trace)


def _record_bedrock_guardrail_trace(
    chunks: Sequence[object], response: ModelResponse, logging_obj: Optional["Logging"]
) -> None:
    _carry_bedrock_guardrail_trace(chunks, response)
    if logging_obj is not None:
        logging_obj.record_native_bedrock_guardrail(response)


def _bedrock_trace_fields(chunk: object) -> Mapping[str, object]:
    as_mapping: Final = object_mapping(chunk)
    raw: Final = (
        as_mapping.get("provider_specific_fields") if as_mapping else getattr(chunk, "provider_specific_fields", None)
    )
    fields: Final[Mapping[str, object]] = object_mapping(raw) or {}
    return {field: fields[field] for field in BEDROCK_TRACE_FIELDS if field in fields}


def _stream_choice_index(choice: object) -> int:
    index: Final = _field_of(choice, "index")
    return index if isinstance(index, int) else 0


def _carries_tool_calls(chunks: Sequence[_BaseChunk]) -> bool:
    return any(
        "tool_calls" in choice["delta"] and choice["delta"]["tool_calls"]
        for choice in chain.from_iterable(chunk.get("choices") or () for chunk in chunks)
    )


def _choice_streams(chunks: Sequence[_BaseChunk]) -> tuple[tuple[int, Sequence[_BaseChunk]], ...]:
    indices: Final = sorted(
        frozenset(map(_stream_choice_index, chain.from_iterable(chunk.get("choices") or () for chunk in chunks)))
    )
    if len(indices) <= 1:
        return ((0, chunks),)
    return tuple((index, _narrowed_to_choice(chunks, index)) for index in indices)


def combined_stream_tool_calls(
    choices: Sequence[StreamingChoices],
) -> tuple[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall, ...]:
    """One call per call id, in the order the stream first sent them. A fragment naming a new id at an index starts a
    new call, since a streamed MCP auto-run sends each model round's calls from index 0 again."""
    fragments: Final = tuple(chain.from_iterable(choice.delta.tool_calls or () for choice in choices))
    if not fragments:
        return ()
    keys: Final = _stream_call_keys(fragments)
    positions: Final = {key: position for position, key in enumerate(dict.fromkeys(keys))}
    tool_call_chunks: Final = [
        _ToolCallChunk(
            choices=[
                _ToolCallChoice(
                    index=0,
                    delta=_ToolCallDelta(tool_calls=[fragment.model_copy(update={"index": positions[key]})]),
                )
            ]
        )
        for fragment, key in zip(fragments, keys, strict=True)
    ]
    return tuple(ChunkProcessor(tool_call_chunks).get_combined_tool_content(tool_call_chunks))


_NO_CALL_IDS: Final[Mapping[int, str | None]] = MappingProxyType({})


def _stream_call_keys(
    fragments: Sequence[ChatCompletionDeltaToolCall | ChatCompletionDeltaCustomToolCall],
) -> tuple[tuple[int, str | None], ...]:
    call_ids: Final = tuple(accumulate(fragments, _with_fragment_call_id, initial=_NO_CALL_IDS))[1:]
    return tuple((fragment.index, ids.get(fragment.index)) for fragment, ids in zip(fragments, call_ids, strict=True))


def _with_fragment_call_id(
    ids: Mapping[int, str | None], fragment: ChatCompletionDeltaToolCall | ChatCompletionDeltaCustomToolCall
) -> Mapping[int, str | None]:
    if not fragment.id or ids.get(fragment.index) == fragment.id:
        return ids
    return MappingProxyType({**ids, fragment.index: fragment.id})


def _narrowed_to_choice(chunks: Sequence[_BaseChunk], index: int) -> tuple[_BaseChunk, ...]:
    return tuple(
        _BaseChunk(choices=[choice for choice in chunk.get("choices") or () if _stream_choice_index(choice) == index])
        for chunk in chunks
    )


def _simple_text(chunks: Sequence[_BaseChunk]) -> str | None:
    choices_per_chunk: Final = tuple(chunk["choices"] for chunk in chunks if chunk.get("choices"))
    parts: Final = tuple(takewhile(lambda part: part is not None, map(_simple_text_part, choices_per_chunk)))
    return "".join(filter(None, parts)) if len(parts) == len(choices_per_chunk) else None


def _assembled_message_fields(processor: ChunkProcessor, chunks: Sequence) -> Iterator[tuple[str, object]]:
    tool_call_chunks: Final = [
        chunk
        for chunk in chunks
        if any(
            "tool_calls" in choice["delta"] and choice["delta"]["tool_calls"] is not None
            for choice in chunk.get("choices") or ()
        )
    ]

    if tool_call_chunks:
        tool_calls_list: Final = processor.get_combined_tool_content(tool_call_chunks)
        yield "content", None
        yield "tool_calls", tool_calls_list

    function_call_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "function_call" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["function_call"] is not None
    ]

    if function_call_chunks:
        yield "content", None
        yield "function_call", processor.get_combined_function_call_content(function_call_chunks)

    content_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "content" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["content"] is not None
    ]

    if content_chunks:
        yield "content", processor.get_combined_content(content_chunks)

    thinking_blocks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "thinking_blocks" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["thinking_blocks"] is not None
    ]

    if thinking_blocks:
        yield "thinking_blocks", processor.get_combined_thinking_content(thinking_blocks)

    reasoning_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "reasoning_content" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["reasoning_content"] is not None
    ]

    if reasoning_chunks:
        yield "reasoning_content", processor.get_combined_reasoning_content(reasoning_chunks)

    typed_chunks: Final = cast(Sequence[object], chunks)  # cast-ok: chunks are untyped upstream
    combined_refusal: Final = "".join(_chunk_refusal(chunk) for chunk in typed_chunks)
    if combined_refusal:
        yield "refusal", combined_refusal
    reasoning_items: Final = tuple(chain.from_iterable(_chunk_reasoning_items(chunk) for chunk in typed_chunks))
    if reasoning_items:
        yield "reasoning_items", list(reasoning_items)

    annotation_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "annotations" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["annotations"] is not None
    ]

    message_annotations, provider_annotations = (
        partition_annotations(
            list(chain.from_iterable(chunk["choices"][0]["delta"]["annotations"] for chunk in annotation_chunks))
        )
        if annotation_chunks
        else (None, ())
    )
    if message_annotations is not None:
        yield "annotations", message_annotations

    audio_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "audio" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["audio"] is not None
    ]

    if audio_chunks:
        yield "audio", processor.get_combined_audio_content(audio_chunks)

    # Handle image chunks from models like gemini-2.5-flash-image
    # See: https://github.com/BerriAI/litellm/issues/19478
    image_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "images" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["images"] is not None
    ]

    if image_chunks:
        # Images come complete in a single chunk, collect all images from all chunks
        all_images: Final = []
        for chunk in image_chunks:
            all_images.extend(chunk["choices"][0]["delta"]["images"])
        yield "images", all_images

    # Combine provider_specific_fields from streaming chunks (e.g., web_search_results, citations)
    # See: https://github.com/BerriAI/litellm/issues/17737
    provider_specific_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "provider_specific_fields" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["provider_specific_fields"] is not None
    ]

    provider_field_dicts: Final = tuple(
        fields
        for chunk in provider_specific_chunks
        for fields in (chunk["choices"][0]["delta"]["provider_specific_fields"],)
        if isinstance(fields, dict)
    )
    streamed_citations: Final = tuple(
        fields["citation"] for fields in provider_field_dicts if fields.get("citation") is not None
    )
    citation_fields: Final = {"citations": _joined_streamed_citations(streamed_citations)} if streamed_citations else {}
    provider_annotation_fields: Final = {"annotations": list(provider_annotations)} if provider_annotations else {}
    combined_provider_fields: Final = {
        key: value
        for fields in (
            provider_annotation_fields,
            citation_fields,
            *provider_field_dicts,
            _joined_gemini_replay_fields(
                provider_field_dicts  # pyright: ignore[reportUnknownArgumentType]  # chunks is an untyped Sequence
            ),
        )
        for key, value in fields.items()
        if key != "citation"
    }

    if combined_provider_fields:
        yield "provider_specific_fields", combined_provider_fields


_REPLY_REWRITING_HOOKS: Final = (
    "async_post_call_streaming_iterator_hook",
    "async_post_call_streaming_hook",
    "async_post_call_success_hook",
)


def _can_rewrite_replies(callback: CustomLogger) -> bool:
    if isinstance(callback, CustomGuardrail):
        return True
    ships_with_litellm: Final = type(callback).__module__.partition(".")[0] in LITELLM_PACKAGES
    return not ships_with_litellm and any(
        subclass_overrides_hook(type(callback), hook) for hook in _REPLY_REWRITING_HOOKS
    )


def a_callback_can_rewrite_replies() -> bool:
    """A reply's logprobs spell the provider's text, and a copy a guardrail masks and replays cannot be told from one
    read back from a cache, so a rebuilt reply keeps them, and a cached one replays them as a stream, only while no
    guardrail and no callback of the caller's own that hooks the reply is registered"""
    return any(_can_rewrite_replies(callback) for callback in litellm.callbacks if isinstance(callback, CustomLogger))


def stream_chunk_builder(
    chunks: list,
    messages: Sequence | None = None,
    start_time: object = None,
    end_time: object = None,
    logging_obj: Optional["Logging"] = None,
    count_prompt_tokens: Callable[[], int] | None = None,
) -> ModelResponse | TextCompletionResponse | None:
    response: Final = _assembled_stream_response(chunks, messages, logging_obj, count_prompt_tokens)
    if response is None:
        return None
    drops_token_ids: Final = getattr(logging_obj, "drops_stream_token_ids", False) is True
    if drops_token_ids:
        for choice in response.choices:
            drop_token_ids(choice)
    if not (drops_token_ids or a_callback_can_rewrite_replies()):
        return response
    return response.model_copy(update={"choices": [_without_logprobs(choice) for choice in response.choices]})


def _without_logprobs(choice: object) -> object:
    if isinstance(choice, Choices) and getattr(choice, "logprobs", None) is not None:
        return choice.model_copy(update={"logprobs": None})
    return choice


def _assembled_stream_response(
    chunks: Sequence[object],
    messages: Sequence[AllMessageValues | Message] | None,
    logging_obj: Optional["Logging"],
    count_prompt_tokens: Callable[[], int] | None,
) -> ModelResponse | TextCompletionResponse | None:
    try:
        if chunks is None:
            raise litellm.APIError(
                status_code=500,
                message="Error building chunks for logging/streaming usage calculation",
                llm_provider="",
                model="",
            )
        if not chunks:
            return None

        processor: Final = ChunkProcessor(list(chunks), messages)
        chunks = processor.chunks

        ### BASE-CASE ###
        if len(chunks) == 0:
            return None
        ## Route to the text completion logic
        first_chunk_with_choices: Final = next((c for c in chunks if c.get("choices")), None)
        if first_chunk_with_choices is not None and (
            isinstance(first_chunk_with_choices["choices"][0], TextChoices)
            or (
                isinstance(first_chunk_with_choices["choices"][0], Mapping)
                and "text" in first_chunk_with_choices["choices"][0]
                and "delta" not in first_chunk_with_choices["choices"][0]
            )
        ):
            return stream_chunk_builder_text_completion(chunks=chunks, messages=messages)

        model: Final = chunks[0]["model"]
        usage_model: Final = usage_tokenizer_model(
            model, get_base_model_from_metadata(logging_obj.model_call_details) if logging_obj is not None else None
        )
        choice_streams: Final = _choice_streams(chunks)
        response: Final = processor.build_base_response(chunks, choice_streams)
        rebuilt_choices: Final = tuple(zip(response.choices, (choice_chunks for _, choice_chunks in choice_streams)))

        simple_texts: Final = tuple(_simple_text(choice_chunks) for _, choice_chunks in choice_streams)
        if None not in simple_texts:
            for (choice, _), simple_text in zip(rebuilt_choices, simple_texts):
                if simple_text:
                    choice.message.content = simple_text
            completion_output = get_content_from_model_response(response)
            usage = processor.calculate_usage(
                chunks=chunks,
                model=usage_model,
                completion_output=completion_output,
                messages=messages,
                reasoning_tokens=0,
                count_prompt_tokens=count_prompt_tokens,
            )
            setattr(response, "usage", usage)

            # Propagate provider_specific_fields from chunk hidden params when present.
            for chunk in reversed(chunks):
                if isinstance(chunk, dict):
                    hidden = chunk.get("_hidden_params")
                else:
                    hidden = getattr(chunk, HIDDEN_PARAMS_ATTR, None)
                if isinstance(hidden, dict) and "provider_specific_fields" in hidden:
                    response.hidden_params.setdefault("provider_specific_fields", {}).update(
                        hidden["provider_specific_fields"]
                    )
                    break

            _record_bedrock_guardrail_trace(
                object_items(chunks),  # pyright: ignore[reportUnknownArgumentType]  # chunks is an untyped list param
                response,
                logging_obj,
            )
            _carry_upstream_usage_cost(response, chunks, logging_obj)  # pyright: ignore[reportUnknownArgumentType]  # chunks is an untyped list param
            stamp_streaming_usage_cost(usage, response, logging_obj)
            _set_stream_builder_response_cost(
                response,
                logging_obj,
                chunks,  # pyright: ignore[reportUnknownArgumentType]  # legacy chunk list is untyped
            )

            processor.apply_provider_assembled_streaming_metadata(response, chunks, logging_obj)
            return response

        for choice, choice_chunks in rebuilt_choices:
            for field, value in _assembled_message_fields(processor, choice_chunks):
                choice.message[field] = value

        completion_output = _locally_counted_output(response) + "".join(map(_message_refusal, response.choices))

        reasoning_tokens: Final = processor.count_reasoning_tokens(response)

        usage = processor.calculate_usage(
            chunks=chunks,
            model=usage_model,
            completion_output=completion_output,
            messages=messages,
            reasoning_tokens=reasoning_tokens,
            count_prompt_tokens=count_prompt_tokens,
        )

        setattr(response, "usage", usage)

        # Propagate provider_specific_fields from the last chunk (contains provider
        # metadata like traffic_type set during streaming)
        for chunk in reversed(chunks):
            if isinstance(chunk, dict):
                hidden = chunk.get("_hidden_params")
            else:
                hidden = getattr(chunk, HIDDEN_PARAMS_ATTR, None)
            if isinstance(hidden, dict) and "provider_specific_fields" in hidden:
                response.hidden_params.setdefault("provider_specific_fields", {}).update(
                    hidden["provider_specific_fields"]
                )
                break

        _carry_upstream_usage_cost(response, chunks, logging_obj)  # pyright: ignore[reportUnknownArgumentType]  # chunks is an untyped list param
        stamp_streaming_usage_cost(usage, response, logging_obj)
        _set_stream_builder_response_cost(
            response,
            logging_obj,
            chunks,  # pyright: ignore[reportUnknownArgumentType]  # legacy chunk list is untyped
        )

        _record_bedrock_guardrail_trace(
            object_items(chunks),  # pyright: ignore[reportUnknownArgumentType]  # chunks is an untyped list param
            response,
            logging_obj,
        )
        processor.apply_provider_assembled_streaming_metadata(response, chunks, logging_obj)
        return response
    except Exception as e:
        verbose_logger.exception("litellm.main.py::stream_chunk_builder() - Exception occurred - %s", e)
        raise litellm.APIError(
            status_code=500,
            message="Error building chunks for logging/streaming usage calculation",
            llm_provider="",
            model="",
        )
