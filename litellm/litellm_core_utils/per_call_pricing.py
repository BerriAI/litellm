"""The price entry for a single call that sets its own custom pricing, built without writing ``litellm.model_cost``."""

from collections.abc import Iterator, Mapping
from typing import Final, Literal

from pydantic import TypeAdapter

import litellm
from litellm.cost.shared.rate_keys import without_cache_thresholds_the_entry_replaces
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.utils import DEPLOYMENT_SCOPED_PRICING_FIELDS, CustomPricingLiteLLMParams, ModelInfo

_STR_MAPPING: Final = TypeAdapter(Mapping[str, object])
_MODEL_INFO: Final = TypeAdapter(ModelInfo)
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
_MODEL_INFO_RATE_FIELDS: Final = (*_RATE_FIELDS, *DEPLOYMENT_SCOPED_PRICING_FIELDS)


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


def custom_pricing_sets_a_rate(litellm_params: object) -> bool:
    """Whether a call's custom pricing names a price, in its params or the ``model_info`` its metadata carries. An
    uplift or vector size only adjusts a price, so alone it leaves the provider's stated total in force."""
    params: Final = as_str_mapping(litellm_params) or {}
    return _names_a_rate(params, _RATE_FIELDS) or any(
        _names_a_rate(model_info, _MODEL_INFO_RATE_FIELDS) for model_info in _metadata_model_infos(params)
    )


def per_call_prices_beat_provider_total(kwargs: Mapping[str, object]) -> bool:
    """Whether the call's per-call price entry beats the provider's total: on a Router call when its own request sent
    a price, and on any other call when its pricing names one."""
    if _router_deployment_model_info(kwargs) is None:
        return custom_pricing_sets_a_rate(kwargs)
    return request_set_prices(kwargs)


def _names_a_rate(fields: Mapping[str, object], rate_fields: tuple[str, ...]) -> bool:
    return any(fields.get(field) is not None for field in rate_fields)


def _metadata_model_infos(fields: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    model_infos: Final = (
        as_str_mapping((as_str_mapping(fields.get(key)) or {}).get("model_info"))
        for key in ("litellm_metadata", "metadata")
    )
    return (model_info for model_info in model_infos if model_info is not None)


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
    custom: Final = {
        field: kwargs[field]
        for field in CustomPricingLiteLLMParams.model_fields
        if kwargs.get(field) is not None and (registered is None or registered.get(field) != kwargs[field])
    }
    if not custom:
        return None
    row: Final = _catalog_row(model, custom_llm_provider)
    if row is None and not _names_a_rate(custom, _RATE_FIELDS) and not _names_a_rate(registered or {}, _RATE_FIELDS):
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
    priced_row: Final = row or unmapped
    catalog: Final = (
        {
            **without_cache_thresholds_the_entry_replaces(priced_row, registered),
            **{key: value for key, value in registered.items() if value is not None},
        }
        if registered
        else priced_row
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


def _catalog_row(model: str, custom_llm_provider: str) -> ModelInfo | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        return None
