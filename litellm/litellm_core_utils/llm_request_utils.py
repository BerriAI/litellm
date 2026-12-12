import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

from pydantic import TypeAdapter
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider
from litellm.litellm_core_utils.model_retirement import is_past_deprecation_date

if TYPE_CHECKING:
    from litellm.types.utils import ModelInfo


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
class RankedModel:
    model: str
    route_rank: int
    cost: float
    is_past_deprecation_date: bool


_CHAT_MODES: Final = frozenset({"chat"})


def rank_chat_models_from_llm_provider(
    custom_llm_provider: str, modes: frozenset[str] = _CHAT_MODES
) -> tuple[RankedModel, ...]:
    return _rank_models(custom_llm_provider, modes, _token_price)


def rank_models_from_llm_provider(custom_llm_provider: str, modes: frozenset[str]) -> tuple[RankedModel, ...]:
    return _rank_models(custom_llm_provider, modes, _listed_price)


def _rank_models(
    custom_llm_provider: str, modes: frozenset[str], price: Callable[["ModelInfo"], float]
) -> tuple[RankedModel, ...]:
    from litellm.utils import bundled_provider_models

    known_models: Final = bundled_provider_models(custom_llm_provider)
    ranked_models: Final = (
        RankedModel(model=model, route_rank=route_rank, cost=cost, is_past_deprecation_date=is_past_deprecation_date)
        for model, cost, is_past_deprecation_date in _row_costs(known_models, custom_llm_provider, modes, price)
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


def _row_costs(
    models: Iterable[str], custom_llm_provider: str, modes: frozenset[str], price: Callable[["ModelInfo"], float]
) -> Iterator[tuple[str, float, bool]]:
    for model in models:
        try:
            model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
        except Exception:
            continue
        if model_info.get("mode") not in modes:
            continue
        yield (model, price(model_info), is_cost_map_model_past_deprecation_date(model_info["key"]))


_TOKEN_PRICE_FIELDS: Final = ("input_cost_per_token", "output_cost_per_token")
_UNIT_PRICE_FIELDS: Final = (
    "input_cost_per_query",
    "input_cost_per_second",
    "output_cost_per_second",
    "input_cost_per_character",
    "input_cost_per_image",
    "ocr_cost_per_page",
)
_PRICE_FIELDS: Final = (*_TOKEN_PRICE_FIELDS, *_UNIT_PRICE_FIELDS)


class _CostMapTier(TypedDict):
    input_cost_per_token: NotRequired[ReadOnly[float | None]]
    output_cost_per_token: NotRequired[ReadOnly[float | None]]
    input_cost_per_query: NotRequired[ReadOnly[float | None]]
    input_cost_per_second: NotRequired[ReadOnly[float | None]]
    output_cost_per_second: NotRequired[ReadOnly[float | None]]
    input_cost_per_character: NotRequired[ReadOnly[float | None]]
    input_cost_per_image: NotRequired[ReadOnly[float | None]]
    ocr_cost_per_page: NotRequired[ReadOnly[float | None]]


class _CostMapTiers(TypedDict):
    tiered_pricing: NotRequired[ReadOnly[tuple[_CostMapTier, ...] | None]]


_COST_MAP_ROW: Final = TypeAdapter(Mapping[str, object])
_COST_MAP_TIERS: Final = TypeAdapter(_CostMapTiers)
_UNTIERED: Final[_CostMapTier] = {}


def _token_price(model_info: "ModelInfo") -> float:
    return sum(model_info.get(field) or 0.0 for field in _TOKEN_PRICE_FIELDS)


def _listed_price(model_info: "ModelInfo") -> float:
    cost_map_row: Final = _COST_MAP_ROW.validate_python(
        litellm.model_cost.get(model_info["key"]) or {}  # pyright: ignore[reportUnknownMemberType]  # untyped cost map JSON
    )
    first_tier: Final = next(iter(_COST_MAP_TIERS.validate_python(cost_map_row).get("tiered_pricing") or ()), _UNTIERED)
    price: Final = (
        _token_price(model_info)
        or sum(model_info.get(field) or 0.0 for field in _UNIT_PRICE_FIELDS)
        or sum(first_tier.get(field) or 0.0 for field in _TOKEN_PRICE_FIELDS)
        or sum(first_tier.get(field) or 0.0 for field in _UNIT_PRICE_FIELDS)
    )
    is_listed: Final = any(cost_map_row.get(field) is not None for field in _PRICE_FIELDS) or any(
        first_tier.get(field) is not None for field in _PRICE_FIELDS
    )
    return price if price or is_listed else math.inf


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
