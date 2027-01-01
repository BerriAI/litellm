from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from typing import Final

from litellm.constants import EMPTY_MAPPING, PROVIDER_REQUEST_ID_HEADERS
from litellm.litellm_core_utils.core_helpers import (
    CONTENT_FILTER_REASONS,
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    map_finish_reason,
)
from litellm.litellm_core_utils.hidden_params import get_hidden_params, served_from_cache
from litellm.litellm_core_utils.internal_call_metadata import is_unbilled_non_inference_call
from litellm.types.utils import ModelResponse, ProviderBlockSource, StandardLoggingProviderBlock, TextCompletionResponse

PROVIDER_GUARDRAIL_FILTER_REASONS: Final[frozenset[str]] = frozenset({"guardrail_intervened", "MODEL_ARMOR"})


def is_remapped_filter_reason(raw: object, mapped: str | None) -> bool:
    return isinstance(raw, str) and raw in CONTENT_FILTER_REASONS and raw != mapped


def _field(value: object, key: str) -> object:
    fields: Final = as_str_mapping(value)
    return fields.get(key) if fields is not None else attribute_or_none(value, key)


def _source(*reasons: object) -> ProviderBlockSource:
    if any(isinstance(reason, str) and reason in PROVIDER_GUARDRAIL_FILTER_REASONS for reason in reasons):
        return "provider_guardrail"
    return "provider_safety_filter"


def _filtered_choice(position: int, choice: object) -> tuple[int, str, tuple[object, object, object, object]] | None:
    fields: Final = as_str_mapping(_field(choice, "provider_specific_fields")) or EMPTY_MAPPING
    block: Final = fields.get("block_reason")
    native: Final = fields.get("native_finish_reason")
    message: Final = _field(choice, "message")
    message_fields: Final = as_str_mapping(_field(message, "provider_specific_fields")) or EMPTY_MAPPING
    message_stop_reason: Final = message_fields.get("stop_reason")
    reasons: Final = (block, native, message_stop_reason, _field(choice, "finish_reason"))
    reason: Final = next(
        (value for value in reasons if isinstance(value, str) and value in CONTENT_FILTER_REASONS),
        None,
    )
    if reason is None:
        return None
    index: Final = _field(choice, "index")
    choice_index: Final = index if isinstance(index, int) and not isinstance(index, bool) else position
    return choice_index, reason, reasons


def _choices_block(choices: Sequence[object]) -> StandardLoggingProviderBlock | None:
    matches: Final = tuple(
        match for position, choice in enumerate(choices) if (match := _filtered_choice(position, choice)) is not None
    )
    if not matches:
        return None
    index, reason, (block, native, message_stop_reason, finish) = matches[0]
    finish_reason: Final = finish if isinstance(finish, str) and finish else "content_filter"
    native_reason: Final = next(
        (value for value in (native, block, message_stop_reason) if isinstance(value, str) and value), None
    )
    return StandardLoggingProviderBlock(
        source=_source(*chain.from_iterable(item[2] for item in matches)),
        reason=reason,
        finish_reason=finish_reason,
        native_finish_reason=native_reason or (reason if reason != finish_reason else None),
        choice_index=index,
        filtered_choice_indices=tuple(item[0] for item in matches),
    )


def extract_provider_block(response: object) -> StandardLoggingProviderBlock | None:
    if response is None:
        return None
    if isinstance(response, (ModelResponse, TextCompletionResponse)):
        return _choices_block(response.choices)
    fields: Final = as_str_mapping(response)
    if fields is not None and "choices" in fields:
        return _choices_block(as_object_list(fields["choices"]) or ())
    incomplete_reason: Final = _field(_field(response, "incomplete_details"), "reason")
    reason: Final = "content_filter" if incomplete_reason == "content_filter" else _field(response, "stop_reason")
    if not isinstance(reason, str) or reason not in CONTENT_FILTER_REASONS:
        return None
    mapped: Final = map_finish_reason(reason)
    return StandardLoggingProviderBlock(
        source=_source(reason),
        reason=reason,
        finish_reason=mapped,
        native_finish_reason=reason if reason != mapped else None,
        choice_index=None,
        filtered_choice_indices=(),
    )


def provider_filter_reason(response: object) -> str | None:
    block: Final = extract_provider_block(response)
    return block["reason"] if block is not None else None


def extract_provider_request_id_from_headers(*header_sources: object) -> str | None:
    entries: Final[Iterable[tuple[object, object]]] = chain.from_iterable(
        source.items() for source in map(as_str_mapping, header_sources) if source is not None
    )
    headers: Final = tuple(
        (name.lower(), stripped)
        for name, value in entries
        if isinstance(name, str) and isinstance(value, str) and (stripped := value.strip())
    )
    for expected in PROVIDER_REQUEST_ID_HEADERS:
        for name, value in headers:
            if name in (expected, f"llm_provider-{expected}"):
                return value
    return None


def snapshotless_provider_fields(
    response_obj: object, kwargs: Mapping[str, object], *, metadata: Mapping[str, object]
) -> tuple[StandardLoggingProviderBlock | None, str | None, str | None]:
    call_type: Final = kwargs.get("call_type")
    if (
        metadata.get("status") == "failure"
        or kwargs.get("cache_hit") is True
        or served_from_cache(response_obj)
        or is_unbilled_non_inference_call(call_type if isinstance(call_type, str) else None, metadata, response_obj)
    ):
        return None, None, None
    block: Final = extract_provider_block(response_obj)
    if block is None:
        return None, None, None
    hidden: Final = get_hidden_params(response_obj) or EMPTY_MAPPING
    request_id: Final = extract_provider_request_id_from_headers(
        kwargs.get("response_headers"), hidden.get("headers"), hidden.get("additional_headers")
    )
    return block, block["finish_reason"], request_id
