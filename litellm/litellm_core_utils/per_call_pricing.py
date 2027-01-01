"""The price entry for a single call that sets its own custom pricing, built without writing ``litellm.model_cost``."""

import math
from collections.abc import Mapping
from typing import Final, Literal

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.cost.shared.decisions_pricing import decisions_pricing_fields
from litellm.cost.shared.rate_keys import without_cache_thresholds_the_entry_replaces
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.utils import CustomPricingLiteLLMParams, LlmProviders, LlmProvidersSet, ModelInfo

_MODEL_INFO: Final = TypeAdapter(ModelInfo)
_RATE: Final = TypeAdapter(float)
_MARKED_FIELDS: Final = TypeAdapter(tuple[str, ...])
_REQUEST_SET_PRICES: Final = "_request_set_prices"
# Custom pricing fields that adjust or describe a price without being one: sent alone they price nothing.
_NOT_A_RATE: Final = frozenset(
    {
        "output_vector_size",
        "regional_processing_uplift_multiplier_eu",
        "regional_processing_uplift_multiplier_us",
        "fedramp_uplift_multiplier",
        "background_completion_window_discount_multiplier_2h",
        "background_completion_window_discount_multiplier_8h",
        "regional_endpoint_uplift_multiplier",
    }
)
_RATE_FIELDS: Final = tuple(field for field in CustomPricingLiteLLMParams.model_fields if field not in _NOT_A_RATE)


def model_info_with_request_prices(
    model_info: Mapping[str, object], request: Mapping[str, object]
) -> Mapping[str, object]:
    """Remember which rates the caller set before the Router merges deployment defaults into the same kwargs. Only the
    request decides the mark, so one stored in the deployment's own ``model_info`` never counts."""
    sent: Final = tuple(field for field in _RATE_FIELDS if is_billable_price(request.get(field)))
    deployment_model_info: Final = _without_mark(model_info)
    return {**deployment_model_info, _REQUEST_SET_PRICES: sent} if sent else deployment_model_info


def is_billable_price(price: object) -> bool:
    """A price table (tiers, clip sizes) or a finite number of 0 or more, given as a number or as text."""
    if isinstance(price, (Mapping, list, tuple)):
        return True
    if isinstance(price, bool) or not isinstance(price, (int, float, str)):
        return False
    try:
        rate: Final = _RATE.validate_python(price)
    except ValidationError:
        return False
    return math.isfinite(rate) and rate >= 0


def request_price_fields(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    """The custom pricing fields the request itself sent: a Router call's kwargs also carry its deployment's own
    prices, and those equal the entry registered under the deployment's id."""
    return _custom_fields(kwargs, _registered_entry(kwargs))


def _registered_entry(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    deployment: Final = _router_deployment_model_info(kwargs)
    return _cost_map_entry(registered_deployment_id(deployment)) if deployment is not None else None


def registered_deployment_id(model_info: Mapping[str, object]) -> str:
    """The id a Router deployment's prices are registered under. A copy the Router makes for a caller's own
    credentials gets a fresh id it never registers, and keeps the configured deployment's id as ``original_model_id``."""
    model_id: Final = str(model_info["id"])
    original: Final = model_info.get("original_model_id")
    if model_id in litellm.model_cost or not isinstance(original, str) or original not in litellm.model_cost:
        return model_id
    return original


def _custom_fields(kwargs: Mapping[str, object], registered: Mapping[str, object] | None) -> Mapping[str, object]:
    return {
        field: kwargs[field]
        for field in CustomPricingLiteLLMParams.model_fields
        if kwargs.get(field) is not None and (registered is None or registered.get(field) != kwargs[field])
    }


def request_sends_rates(kwargs: Mapping[str, object]) -> bool:
    """Whether the request sent a rate of its own, not only an uplift or a vector size, which price nothing alone."""
    return request_set_prices(kwargs) or any(
        is_billable_price(price) for field, price in request_price_fields(kwargs).items() if field in _RATE_FIELDS
    )


def request_set_prices(kwargs: Mapping[str, object]) -> bool:
    """Whether a Router call's own request sent a price, which beats the provider's total even when it equals the
    deployment's price. The Router marks only the call's own ``model_info`` kwarg, never the request metadata the proxy
    also stores as the request body, and only on a call it stamped with the deployment that served it."""
    model_info: Final = as_str_mapping(kwargs.get("model_info"))
    return (
        model_info is not None
        and len(_marked_fields(model_info)) > 0
        and _router_deployment_model_info(kwargs) is not None
    )


def without_request_prices(kwargs: Mapping[str, object], fields: frozenset[str]) -> Mapping[str, object]:
    """The call's kwargs less request prices it cannot use. The Router's mark loses them too and goes once no rate the
    request sent is left, so a dropped price never decides how the call bills."""
    return {
        key: _model_info_without_marked(value, fields) if key == "model_info" else value
        for key, value in kwargs.items()
        if key not in fields
    }


def _model_info_without_marked(model_info: object, fields: frozenset[str]) -> object:
    info: Final = as_str_mapping(model_info)
    if info is None or _REQUEST_SET_PRICES not in info:
        return model_info
    left: Final = tuple(sorted(_marked_fields(info) - fields))
    return {**_without_mark(info), _REQUEST_SET_PRICES: left} if left else _without_mark(info)


def _marked_fields(model_info: Mapping[str, object]) -> frozenset[str]:
    try:
        return frozenset(_MARKED_FIELDS.validate_python(model_info.get(_REQUEST_SET_PRICES)))
    except ValidationError:
        return frozenset()


def without_request_price_mark(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    """The call's params as its loggers receive them. Only the call's own kwargs keep the mark, where the routes that
    apply request prices read it."""
    return {key: unmarked_model_info(value) if key == "model_info" else value for key, value in litellm_params.items()}


def unmarked_model_info(model_info: object) -> object:
    fields: Final = as_str_mapping(model_info)
    return model_info if fields is None else _without_mark(fields)


def _without_mark(fields: Mapping[str, object]) -> Mapping[str, object]:
    if _REQUEST_SET_PRICES not in fields:
        return fields
    return {key: value for key, value in fields.items() if key != _REQUEST_SET_PRICES}


def _router_deployment_model_info(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    """A Router stamps the deployment's ``model_info`` (with its ``id``) into the call's metadata and registers that
    deployment's full custom pricing under that id when the deployment is added."""
    stamped: Final = (
        as_str_mapping(metadata.get("model_info"))
        for metadata in (as_str_mapping(kwargs.get(key)) for key in ("litellm_metadata", "metadata"))
        if metadata is not None
    )
    return next((info for info in stamped if info is not None and isinstance(info.get("id"), str)), None)


def per_call_model_info(
    model: str, custom_llm_provider: str, kwargs: Mapping[str, object], mode: Literal["chat", "embedding", "decisions"]
) -> ModelInfo | None:
    """The full price entry for one call, or None when the cost map (or the Router's registered deployment entry)
    already prices it. The cost map row for the model is overlaid with the registered deployment entry and then with
    the custom pricing fields the request itself set, so a Router call pays request overrides over deployment prices.
    The entry travels on the logging object and is never written into ``litellm.model_cost``, so the next call for the
    same model name is priced from the cost map again."""
    registered: Final = _registered_entry(kwargs)
    custom: Final = _custom_fields(kwargs, registered)
    if not custom:
        return None
    unmapped: Final[Mapping[str, object]] = {
        "key": model,
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "input_cost_per_token": None,
        "output_cost_per_token": None,
        "litellm_provider": custom_llm_provider,
        "mode": mode,
        "supported_openai_params": None,
    }
    row: Final = _catalog_row(model, custom_llm_provider) or unmapped
    merged: Final = (
        {
            **without_cache_thresholds_the_entry_replaces(
                litellm.utils.without_overridden_price_variants(row, registered), registered
            ),
            **{key: value for key, value in registered.items() if value is not None},
        }
        if registered
        else row
    )
    catalog: Final = litellm.utils.without_overridden_price_variants(
        _priced_for_mode(merged, _cost_map_entry(str(row.get("key"))), registered, mode),
        custom,
    )
    return _MODEL_INFO.validate_python(
        {
            **catalog,
            **_token_rates_cleared_for_per_second_overrides(custom),
            **custom,
            **_tiers_with_flat_overrides(catalog, custom),
            "mode": catalog.get("mode") or mode,
        }
    )


_FLAT_TOKEN_RATE_FIELDS: Final = ("input_cost_per_token", "output_cost_per_token")
_PER_SECOND_RATE_FIELDS: Final = ("cost_per_second", "input_cost_per_second", "output_cost_per_second")
_TIERS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _token_rates_cleared_for_per_second_overrides(custom: Mapping[str, object]) -> Mapping[str, object]:
    """Token rates in the entry make the cost calculator skip per-second pricing, so a caller who sets only a
    per-second rate gets the catalog's token rates and tier table cleared for this call."""
    if not any(key in custom for key in _PER_SECOND_RATE_FIELDS) or any(
        key in custom for key in _FLAT_TOKEN_RATE_FIELDS
    ):
        return {}
    return {"input_cost_per_token": None, "output_cost_per_token": None, "tiered_pricing": None}


def _tiers_with_flat_overrides(catalog: Mapping[str, object], custom: Mapping[str, object]) -> Mapping[str, object]:
    """A ``tiered_pricing`` table wins over flat rates in the cost calculator, so a flat rate the caller set is written
    into every tier of the table in force (the caller's own, else the inherited one) for that direction, and the other
    direction keeps each tier's own rate."""
    overrides: Final = {key: custom[key] for key in _FLAT_TOKEN_RATE_FIELDS if key in custom}
    tiers: Final = custom.get("tiered_pricing", catalog.get("tiered_pricing"))
    if not overrides or not isinstance(tiers, (list, tuple)) or not tiers:
        return {}
    return {"tiered_pricing": [{**tier, **overrides} for tier in _TIERS.validate_python(tiers)]}


def _priced_for_mode(
    row: Mapping[str, object],
    catalog: Mapping[str, object] | None,
    registered: Mapping[str, object] | None,
    mode: Literal["chat", "embedding", "decisions"],
) -> Mapping[str, object]:
    """A Decisions call takes the cost map's ``_decisions`` rate for each field a Router deployment does not price
    itself, never a rate variant of a direction the deployment prices flat, then the deployment's own ``_decisions``
    rates, which its registered entry also inherits for a direction it leaves unpriced and which replace that
    direction's rate variants too."""
    if mode != "decisions":
        return row
    deployment: Final = registered or {}
    inherited: Final = litellm.utils.without_overridden_price_variants(
        {
            field: rate
            for field, rate in decisions_pricing_fields(catalog or {}).items()
            if deployment.get(field) is None
        },
        deployment,
    )
    own: Final = decisions_pricing_fields(deployment)
    return {**litellm.utils.without_overridden_price_variants({**row, **inherited}, own), **own}


def _cost_map_entry(key: str) -> Mapping[str, object] | None:
    return as_str_mapping(litellm.model_cost.get(key))


def _catalog_row(model: str, custom_llm_provider: str) -> ModelInfo | None:
    """A ``litellm_proxy`` model is priced by the cost map row of the model the proxy serves, the row a Router
    registers for it, so the rates a call leaves unset do not depend on whether a Router was built first."""
    row: Final = _model_info(model, custom_llm_provider)
    if custom_llm_provider != LlmProviders.LITELLM_PROXY.value or (
        row is not None and row.get("litellm_provider") != custom_llm_provider
    ):
        return row
    return _served_model_row(model) or row


def _served_model_row(model: str) -> ModelInfo | None:
    provider, _, name = model.partition("/")
    if name and provider in LlmProvidersSet:
        return _model_info(name, provider)
    return _model_info(model, None) if litellm.utils.get_model_cost_key(model) is not None else None


def _model_info(model: str, custom_llm_provider: str | None) -> ModelInfo | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        return None
