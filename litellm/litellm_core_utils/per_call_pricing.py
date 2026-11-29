"""The price entry for a single call that sets its own custom pricing, built without writing ``litellm.model_cost``."""

from collections.abc import Mapping
from typing import Final, Literal

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.decisions_pricing import DECISIONS_PRICING_SUFFIX, apply_decisions_pricing
from litellm.litellm_core_utils.deployment_pricing_currency import DEPLOYMENT_PRICE_ENTRY_METADATA
from litellm.litellm_core_utils.ptu_pricing import zeroed_ptu_pricing
from litellm.types.utils import CustomPricingLiteLLMParams, ModelInfo

_STR_MAPPING: Final = TypeAdapter(Mapping[str, object])
_MODEL_INFO: Final = TypeAdapter(ModelInfo)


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


def _registered_row(model_id: str) -> Mapping[str, object] | None:
    row: Final[object] = litellm.model_cost.get(model_id)
    if row is None:
        return None
    try:
        return _STR_MAPPING.validate_python(row)
    except ValidationError:
        return None


_NO_PRICES: Final[Mapping[str, object]] = {}


def _held_metadata(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    """The metadata bucket the router stamped this call's held price entry into, if it held one."""
    for metadata_key in ("litellm_metadata", "metadata"):
        metadata = kwargs.get(metadata_key)
        if not isinstance(metadata, Mapping):
            continue
        bucket = _STR_MAPPING.validate_python(metadata)
        if isinstance(bucket.get(DEPLOYMENT_PRICE_ENTRY_METADATA), Mapping):
            return bucket
    return None


def held_price_entry(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    """The USD price entry the router took from the selected deployment when it shaped this call, if it took one."""
    metadata: Final = _held_metadata(kwargs)
    return None if metadata is None else _STR_MAPPING.validate_python(metadata[DEPLOYMENT_PRICE_ENTRY_METADATA])


def _held_deployment_prices(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    """The routed deployment's own prices the router stamped beside a held entry, in that entry's bucket's
    ``model_info``, so a ``model_info`` another bucket carries cannot stand in for them."""
    metadata: Final = _held_metadata(kwargs)
    model_info: Final = None if metadata is None else metadata.get("model_info")
    return _STR_MAPPING.validate_python(model_info) if isinstance(model_info, Mapping) else _NO_PRICES


def held_price_model_info(
    model: str,
    custom_llm_provider: str,
    kwargs: Mapping[str, object],
    mode: Literal["chat", "embedding"],
    *,
    decisions_call: bool = False,
) -> ModelInfo | None:
    """The call's full price entry when the router held one for it, with the call's own price overrides applied the
    way ``per_call_model_info`` applies them, and None for any other call. A Decisions call prices from the held
    entry's maintained ``_decisions`` rates wherever the deployment set no price of its own."""
    if held_price_entry(kwargs) is None:
        return None
    return per_call_model_info(model, custom_llm_provider, kwargs, mode, decisions_call=decisions_call)


def per_call_model_info(
    model: str,
    custom_llm_provider: str,
    kwargs: Mapping[str, object],
    mode: Literal["chat", "embedding"],
    *,
    decisions_call: bool = False,
) -> ModelInfo | None:
    """The full price entry for one call, or None when the cost map (or the Router's registered deployment entry)
    already prices it. The cost map row for the model is overlaid with the registered deployment entry and then with
    the custom pricing fields the request itself set, so a Router call pays request overrides over deployment prices.
    The entry travels on the logging object and is never written into ``litellm.model_cost``, so the next call for the
    same model name is priced from the cost map again. A call the router held a price entry for always gets one, built
    on that entry alone instead of the live catalog and registration, so neither an edit of the deployment nor a
    catalog update while the call runs changes its prices. Its params repeat the deployment's own prices, which the
    router stamped in its ``model_info``, under the request's: a repeated deployment price is no request override,
    since the held entry already applies the request's own prices over the deployment's, conditional rates
    included."""
    deployment: Final = _router_deployment_model_info(kwargs)
    selected: Final = held_price_entry(kwargs)
    held: Final = apply_decisions_pricing(selected) if selected is not None and decisions_call else selected
    registered: Final = (
        held if held is not None else _registered_row(str(deployment["id"])) if deployment is not None else None
    )
    own: Final = _held_deployment_prices(kwargs) if held is not None else _NO_PRICES
    custom: Final = {
        field: kwargs[field]
        for field in CustomPricingLiteLLMParams.model_fields
        if kwargs.get(field) is not None
        and (registered is None or registered.get(field) != kwargs[field])
        and (field not in own or own[field] != kwargs[field])
    }
    if not custom and held is None:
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
    catalog: Final = (
        {**unmapped, **_set_fields(held)}
        if held is not None
        else _live_catalog(model, custom_llm_provider, unmapped, registered)
    )
    zeroed: Final = zeroed_ptu_pricing(deployment, custom) if deployment is not None else None
    priced: Final = {
        **catalog,
        **_token_rates_cleared_for_per_second_overrides(custom),
        **custom,
        **_tiers_with_flat_overrides(catalog, custom),
        **(zeroed or {}),
        "mode": catalog.get("mode") or mode,
    }
    if selected is None or not decisions_call:
        return _MODEL_INFO.validate_python(priced)
    return _MODEL_INFO.validate_python({**priced, _QUERY_RATE: _billed_decisions_query(selected, custom, priced)})


_QUERY_RATE: Final = "input_cost_per_query"
_TOKEN_RATES: Final = ("input_cost_per_token", "output_cost_per_token")


def _billed_decisions_query(
    selected: Mapping[str, object], custom: Mapping[str, object], priced: Mapping[str, object]
) -> object:
    """The query price a held Decisions call bills instead of its token prices, or None when it bills tokens. A query
    price outranks token prices only when declared above them: by the request, then the deployment, then the
    catalog's Decisions rate. The router held that decision when it shaped the call, from the request's own prices,
    and None there means a level above every query price set token prices. Without one, a call bills its query
    price only when it has no token price."""
    held_query: Final = f"{_QUERY_RATE}{DECISIONS_PRICING_SUFFIX}"
    if any(field in custom for field in _TOKEN_RATES) or (held_query in selected and selected[held_query] is None):
        return None
    if _QUERY_RATE in custom:
        return custom[_QUERY_RATE]
    if held_query in selected:
        return selected[held_query]
    return None if any(priced.get(field) for field in _TOKEN_RATES) else priced.get(_QUERY_RATE)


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


def _set_fields(held: Mapping[str, object]) -> Mapping[str, object]:
    """The held entry, without an unknown provider or key that would hide the call's own."""
    return {key: value for key, value in held.items() if value is not None or key not in ("litellm_provider", "key")}


def _live_catalog(
    model: str,
    custom_llm_provider: str,
    unmapped: Mapping[str, object],
    registered: Mapping[str, object] | None,
) -> Mapping[str, object]:
    row: Final = _catalog_row(model, custom_llm_provider) or unmapped
    return {**row, **{key: value for key, value in registered.items() if value is not None}} if registered else row


def _catalog_row(model: str, custom_llm_provider: str) -> ModelInfo | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        return None
