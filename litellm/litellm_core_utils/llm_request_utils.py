from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Final, cast

from pydantic import TypeAdapter
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH, DROP_UNSUPPORTED_PARAMS_HINT
from litellm.exceptions import MalformedRequestFieldError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, dict_from_pairs
from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider
from litellm.litellm_core_utils.model_retirement import is_past_deprecation_date


def _form_field_value(value: object) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return str(value)


def _flatten_form_field(key: str, value: object) -> tuple[tuple[str, str], ...]:
    pending_fields: Final[  # mutable-ok: depth-capped stack walks nested JSON into multipart names
        list[tuple[str, object, int]]
    ] = [(key, value, 0)]
    flat_fields: Final[list[tuple[str, str]]] = []  # mutable-ok: local accumulator
    while pending_fields:
        current_key, current_value, depth = pending_fields.pop()
        if depth > DEFAULT_MAX_RECURSE_DEPTH:
            raise ValueError("form field nesting exceeds max depth")
        if isinstance(current_value, Mapping):
            pending_fields.extend(
                (f"{current_key}[{subkey}]", subvalue, depth + 1)
                for subkey, subvalue in reversed(tuple(current_value.items()))
            )
            continue
        if isinstance(current_value, (list, tuple)):
            pending_fields.extend((f"{current_key}[]", entry, depth + 1) for entry in reversed(tuple(current_value)))
            continue
        if current_value is None:
            continue
        serialized = _form_field_value(current_value)
        if serialized:
            flat_fields.append((current_key, serialized))
    return tuple(flat_fields)


def _is_form_scalar(value: object) -> bool:
    return value is not None and not isinstance(value, (Mapping, list, tuple))


def _flatten_form_data_field(key: str, value: object) -> tuple[tuple[str, str | tuple[str, ...]], ...]:
    pending_fields: Final[  # mutable-ok: depth-capped stack walks nested JSON into multipart names
        list[tuple[str, object, int]]
    ] = [(key, value, 0)]
    flat_fields: Final[list[tuple[str, str | tuple[str, ...]]]] = []  # mutable-ok: local accumulator
    while pending_fields:
        current_key, current_value, depth = pending_fields.pop()
        if depth > DEFAULT_MAX_RECURSE_DEPTH:
            raise ValueError("form field nesting exceeds max depth")
        if isinstance(current_value, Mapping):
            pending_fields.extend(
                (f"{current_key}[{subkey}]", subvalue, depth + 1)
                for subkey, subvalue in reversed(tuple(current_value.items()))
            )
            continue
        if isinstance(current_value, (list, tuple)):
            if all(_is_form_scalar(entry) for entry in current_value):
                serialized_fields = tuple(field for entry in current_value if (field := _form_field_value(entry)))
                if serialized_fields:
                    flat_fields.append((current_key, serialized_fields))
                continue
            pending_fields.extend((f"{current_key}[]", entry, depth + 1) for entry in reversed(tuple(current_value)))
            continue
        if current_value is None:
            continue
        serialized = _form_field_value(current_value)
        if serialized:
            flat_fields.append((current_key, serialized))
    return tuple(flat_fields)


def flatten_form_field_values(*sources: Mapping[str, object] | None) -> tuple[tuple[str, str | tuple[str, ...]], ...]:
    """
    Flatten JSON-shaped bodies into ``(name, value)`` form fields for a ``dict``-backed
    multipart body, applying ``sources`` in order so a later source wins on a key collision
    under ``dict.update``. Nested objects become ``key[subkey]`` fields the way the OpenAI SDK
    serializes them, so provider params reach a multipart request without handing the httpx
    encoder a nested value it rejects with ``Invalid type for value``. A scalar list becomes a
    single field carrying a tuple value, which httpx emits as one repeated part per element, so
    every element survives instead of collapsing to the last under ``dict.update``.
    """
    return tuple(
        pair
        for source in sources
        if source is not None
        for top_key, top_value in source.items()
        for pair in _flatten_form_data_field(top_key, top_value)
    )


def serialize_multipart_form_fields(data: Mapping[str, object]) -> tuple[tuple[str, tuple[None, str]], ...]:
    """
    Encode a JSON-shaped body as OpenAI-SDK-style multipart file-tuples so a file-less
    request is still sent as multipart/form-data, working around httpx downgrading a
    file-less ``data=`` payload to application/x-www-form-urlencoded.
    """
    return tuple(
        (key, (None, serialized))
        for top_key, top_value in data.items()
        for key, serialized in _flatten_form_field(top_key, top_value)
    )


def ensure_extra_body_is_safe(extra_body: dict[str, object] | None) -> dict[str, object] | None:
    """
    Ensure that the extra_body sent in the request is safe,  otherwise users will see this error

    "Object of type TextPromptClient is not JSON serializable


    Relevant Issue: https://github.com/BerriAI/litellm/issues/4140
    """
    if extra_body is None:
        return None
    if not isinstance(extra_body, dict):
        return extra_body
    if "metadata" in extra_body and isinstance(extra_body["metadata"], dict):
        if "prompt" in cast(dict[str, object], extra_body["metadata"]):
            prompt: Final = cast(  # cast-ok: request metadata is caller-provided
                dict[str, object], extra_body["metadata"]
            ).get("prompt")
            # users can send Langfuse TextPromptClient objects, so we need to convert them to dicts
            # Langfuse TextPromptClients have .__dict__ attribute
            if prompt is not None and hasattr(prompt, "__dict__"):
                cast(dict[str, object], extra_body["metadata"])["prompt"] = (
                    cast(  # cast-ok: prompt is an external SDK object
                        object, getattr(prompt, "__dict__")
                    )
                )

    return extra_body


_ensure_extra_body_is_safe = ensure_extra_body_is_safe


def object_extra_body(
    extra_body: object, *, custom_llm_provider: str, drop_params: bool, reads_key_value_pairs: bool
) -> Mapping[str, object] | None:
    if extra_body is None:
        return None
    fields: Final = _extra_body_fields(extra_body, reads_key_value_pairs)
    if fields is not None:
        return fields
    if drop_params:
        verbose_logger.warning(
            "drop_params dropped an extra_body that is not an object, got %s", type(extra_body).__name__
        )
        return None
    from litellm.litellm_core_utils.prompt_templates.common_utils import invalid_type_message

    raise MalformedRequestFieldError(
        message=(
            f"{invalid_type_message('extra_body', extra_body, expected='an object')}. "
            f"Send it as a JSON object. {DROP_UNSUPPORTED_PARAMS_HINT}"
        ),
        model=None,
        llm_provider=custom_llm_provider,
        body={"type": "invalid_request_error", "param": "extra_body"},
    )


def _extra_body_fields(extra_body: object, reads_key_value_pairs: bool) -> Mapping[str, object] | None:
    mapping: Final = as_str_mapping(extra_body)
    if mapping is not None or isinstance(extra_body, str) or not reads_key_value_pairs:
        return mapping
    try:
        pairs: Final = dict_from_pairs(extra_body)
    except (TypeError, ValueError):
        return None
    str_keyed: Final = {key: value for key, value in pairs.items() if isinstance(key, str)}
    return str_keyed if len(str_keyed) == len(pairs) else None


def pick_cheapest_chat_models_from_llm_provider(custom_llm_provider: str, n: int = 1):
    """
    Pick the n cheapest chat models from the LLM provider.

    Args:
        custom_llm_provider (str): The name of the LLM provider.
        n (int): The number of cheapest models to return.

    Returns:
        list[str]: A list of the n cheapest chat models.
    """
    return [ranked_model.model for ranked_model in rank_chat_models_from_llm_provider(custom_llm_provider)[:n]]


@dataclass(frozen=True, slots=True)
class RankedChatModel:
    model: str
    route_rank: int
    cost: float
    is_past_deprecation_date: bool


def rank_chat_models_from_llm_provider(custom_llm_provider: str) -> tuple[RankedChatModel, ...]:
    from litellm.utils import bundled_provider_models

    known_models: Final = bundled_provider_models(custom_llm_provider)
    ranked_models: Final = (
        RankedChatModel(
            model=model, route_rank=route_rank, cost=cost, is_past_deprecation_date=is_past_deprecation_date
        )
        for model, cost, is_past_deprecation_date in _chat_row_costs(known_models, custom_llm_provider)
        if (route_rank := _route_rank(model, custom_llm_provider)) is not None
    )
    return tuple(sorted(ranked_models, key=lambda ranked_model: (ranked_model.route_rank, ranked_model.cost)))


class _CostMapDeprecation(TypedDict):
    deprecation_date: NotRequired[ReadOnly[object]]


_COST_MAP_DEPRECATION: Final = TypeAdapter(_CostMapDeprecation)


def is_in_cost_map(cost_map_key: str) -> bool:
    return cost_map_key in litellm.model_cost  # pyright: ignore[reportUnknownMemberType]  # untyped cost map JSON


def is_cost_map_model_past_deprecation_date(cost_map_key: str) -> bool:
    return is_past_deprecation_date(
        _COST_MAP_DEPRECATION.validate_python(
            litellm.model_cost.get(cost_map_key) or {}  # pyright: ignore[reportUnknownMemberType]  # untyped cost map JSON
        )
    )


def _chat_row_costs(models: Iterable[str], custom_llm_provider: str) -> Iterator[tuple[str, float, bool]]:
    for model in models:
        try:
            model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
        except Exception:
            continue
        if model_info.get("mode") != "chat":
            continue
        yield (
            model,
            (model_info.get("input_cost_per_token") or 0.0) + (model_info.get("output_cost_per_token") or 0.0),
            is_cost_map_model_past_deprecation_date(model_info["key"]),
        )


def _route_rank(model: str, custom_llm_provider: str) -> int | None:
    routed_provider: Final = inferred_provider(model)
    if routed_provider is None:
        return 1
    if routed_provider == inferred_provider(f"{custom_llm_provider}/{model}"):
        return 0
    return None


def get_proxy_server_request_headers(litellm_params: dict | None) -> dict:
    """
    Get the `proxy_server_request` headers from the litellm_params.\

    Use this if you want to access the request headers made to LiteLLM proxy server.
    """
    if litellm_params is None:
        return {}

    proxy_request_headers: Final = (litellm_params.get("proxy_server_request") or {}).get("headers") or {}

    return proxy_request_headers
