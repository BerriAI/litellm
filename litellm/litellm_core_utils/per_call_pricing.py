"""The price entry for a single call that sets its own custom pricing, built without writing ``litellm.model_cost``."""

import functools
import json
from collections.abc import Mapping
from typing import Final, Literal

from pydantic import TypeAdapter

import litellm
from litellm.cost.shared.inherited_cache_reads import cache_reads_capped_at_fresh_rates, is_cache_read_rate
from litellm.cost.shared.rate_keys import without_cache_thresholds_the_entry_replaces
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.utils import CustomPricingLiteLLMParams, ModelInfo

_STR_MAPPING: Final = TypeAdapter(Mapping[str, object])
_MODEL_INFO: Final = TypeAdapter(ModelInfo)
_CAPPING_INPUTS: Final = TypeAdapter(tuple[Mapping[str, object], Mapping[str, object], str | None])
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
    """Remember that the caller set rates before the Router merges deployment defaults into the same kwargs. Only the
    request decides the mark, so one stored in the deployment's own ``model_info`` never counts."""
    sets_prices: Final = any(request.get(field) is not None for field in _RATE_FIELDS)
    deployment_model_info: Final = _without_mark(model_info)
    return {**deployment_model_info, _REQUEST_SET_PRICES: True} if sets_prices else deployment_model_info


def request_set_prices(kwargs: Mapping[str, object]) -> bool:
    """Whether a Router call's own request sent a price, which beats the provider's total even when it equals the
    deployment's price. The Router marks only the call's own ``model_info`` kwarg, never the request metadata the proxy
    also stores as the request body, and only on a call it stamped with the deployment that served it."""
    model_info: Final = as_str_mapping(kwargs.get("model_info"))
    return (
        model_info is not None
        and model_info.get(_REQUEST_SET_PRICES) is True
        and _router_deployment_model_info(kwargs) is not None
    )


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
    for metadata_key in ("litellm_metadata", "metadata"):
        metadata = kwargs.get(metadata_key)
        if not isinstance(metadata, Mapping):
            continue
        model_info = _STR_MAPPING.validate_python(metadata).get("model_info")
        if isinstance(model_info, Mapping) and isinstance(model_info.get("id"), str):
            return _STR_MAPPING.validate_python(model_info)
    return None


def per_call_model_info(
    model: str, custom_llm_provider: str, kwargs: Mapping[str, object], mode: Literal["chat", "embedding"]
) -> ModelInfo | None:
    """The full price entry for one call, or None when the cost map (or the Router's registered deployment entry)
    already prices it. The cost map row for the model is overlaid with the registered deployment entry and then with
    the custom pricing fields the request itself set, so a Router call pays request overrides over deployment prices.
    The entry travels on the logging object and is never written into ``litellm.model_cost``, so the next call for the
    same model name is priced from the cost map again."""
    deployment: Final = _router_deployment_model_info(kwargs)
    registered: Final = (
        as_str_mapping(litellm.model_cost.get(str(deployment["id"]))) if deployment is not None else None
    )
    sent: Final = {
        field: kwargs[field] for field in CustomPricingLiteLLMParams.model_fields if kwargs.get(field) is not None
    }
    custom: Final = {
        field: value for field, value in sent.items() if registered is None or registered.get(field) != value
    }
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
    own: Final = {**_without_mark(deployment or {}), **sent}
    deployment_set: Final = _without_inherited_cache_reads(registered, own, row) if registered else None
    catalog: Final = (
        {
            **without_cache_thresholds_the_entry_replaces(row, deployment_set),
            **{key: value for key, value in deployment_set.items() if value is not None},
        }
        if deployment_set
        else row
    )
    priced: Final = {
        **catalog,
        **_token_rates_cleared_for_per_second_overrides(custom),
        **custom,
        **_tiers_with_flat_overrides(catalog, custom),
        "mode": catalog.get("mode") or mode,
    }
    return _MODEL_INFO.validate_python(_capped_cache_reads(priced, own, custom_llm_provider))


def _capped_cache_reads(
    priced: Mapping[str, object], own: Mapping[str, object], provider: str | None
) -> Mapping[str, object]:
    """``cache_reads_capped_at_fresh_rates`` for one call, reused across calls that carry the same prices, since each
    capping quotes the row in the Rust biller once per prompt band and service tier"""
    try:
        key: Final = json.dumps([priced, own, provider], sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return cache_reads_capped_at_fresh_rates(priced, own, provider)
    return _STR_MAPPING.validate_json(_capped_cache_reads_for_key(key))


@functools.lru_cache(maxsize=256)
def _capped_cache_reads_for_key(key: str) -> str:
    priced, own, provider = _CAPPING_INPUTS.validate_json(key)
    return json.dumps(cache_reads_capped_at_fresh_rates(priced, own, provider))


def _without_inherited_cache_reads(
    registered: Mapping[str, object], own: Mapping[str, object], row: Mapping[str, object]
) -> Mapping[str, object]:
    """The registered deployment entry without the cache read rates neither the deployment nor the call sets, which
    registration capped at the deployment's own fresh rates, so the cost map row's rates come back and are capped
    at the call's instead. Kept when the row prices no cache read, since it then has nothing to restore"""
    if row.get("cache_read_input_token_cost") is None:
        return registered
    return {
        field: value
        for field, value in registered.items()
        if not is_cache_read_rate(field) or own.get(field) is not None
    }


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


def _catalog_row(model: str, custom_llm_provider: str) -> ModelInfo | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        return None
