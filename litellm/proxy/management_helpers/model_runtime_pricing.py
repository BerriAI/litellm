"""
The prices the running proxy bills a deployment's calls from, resolved through the functions the cost calculation calls
"""

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm.cost.shared.batch_rates import BATCH_DISCOUNT, DerivedRate, derived_batch_rates, own_batch_rates
from litellm.cost.shared.inherited_cache_reads import fresh_rate_fields, is_cache_read_rate
from litellm.cost.shared.model_resolution import (
    base_model_for_pricing,
    base_model_pricing_provider,
    cost_map_entry_prices_anything,
    pricing_entry_for_cost_calc,
    subscription_api_rate_model,
)
from litellm.cost.shared.response_costs import provider_stated_cost_is_overridden
from litellm.litellm_core_utils.litellm_logging import router_pricing_provider, use_custom_pricing_for_model
from litellm.litellm_core_utils.llm_response_utils.get_api_base import ModelServer, deployment_server
from litellm.litellm_core_utils.ptu_pricing import declares_ptu, is_ptu_cost_attribution_enabled, ptu_terms
from litellm.router_rust.surface.registry import cost_map_backend_model
from litellm.types.utils import DEPLOYMENT_SCOPED_PRICING_FIELDS, CallTypes, is_server_derived_pricing_key
from litellm.utils import get_base_model_from_metadata, get_catalog_model_info

if TYPE_CHECKING:
    from litellm.types.router import Deployment

PriceSource: TypeAlias = Literal["litellm_params", "model_info", "cost_map"]
BilledFrom: TypeAlias = Literal["deployment", "cost_map", "unresolved"]

RUNTIME_PRICING_KEY: Final = "runtime_pricing"

_STR_MAPPING: Final = TypeAdapter(Mapping[str, object])


class RuntimePrice(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    field: str
    value: object
    source: PriceSource


class RuntimePtu(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    ptu_count: float | str | None
    cost_per_ptu_per_hour: float | str | None
    ptu_effective_from: datetime | str | None
    ptu_effective_to: datetime | str | None
    bills_flat_cost: bool


class RuntimePricing(BaseModel):
    """
    - billed_from: "deployment" when the deployment sets a price (the row registered under its id
      bills), "cost_map" when a cost map row bills, "unpriced" when nothing prices it
    - cost_map_key: the cost map row that bills when billed_from is "cost_map"
    - inherits_from: the model whose cost map rates fill the fields the deployment leaves unset
    - request_dependent: true when no price or base_model is set, so the row can change with the
      model, region, or service tier the provider reports on a response. A fixed row still bills a flex,
      priority, or batch call from its own field for that tier, listed in prices
    - provider_cost_beats_custom_price: true when a total cost the provider returns on a response is billed over
      the listed prices, which then bill only a response that carries no total. That holds for every row with no
      price of its own, and for a deployment's own price unless custom_pricing_overrides_provider_returned_cost
      is on. False for an image or video model with its own price, whose calls keep the deployment's price
    - custom_priced: true when the deployment sets a price of its own, which is what
      custom_pricing_overrides_provider_returned_cost acts on, also when a cost map row still bills its calls
    - prices: every price in the billing row with its value and where it came from. A row with no batch rate
      bills a batch at half its standard rate, listed as the batch field with the standard field's source
    - ptu: the provisioned throughput a deployment declares in model_info, else null. bills_flat_cost
      is true when the reservation is valid and PTU cost attribution is on, so the deployment
      accrues an hourly flat cost in place of per-token rates
    """

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    billed_from: BilledFrom
    cost_map_key: str | None
    inherits_from: str | None
    base_model: str | None
    pricing_provider: str | None
    request_dependent: bool
    provider_cost_beats_custom_price: bool
    custom_priced: bool
    prices: tuple[RuntimePrice, ...]
    ptu: RuntimePtu | None


def is_price_field(field: str) -> bool:
    return is_server_derived_pricing_key(field) or field in DEPLOYMENT_SCOPED_PRICING_FIELDS


def _price_source(field: str, params: Mapping[str, object], model_info: Mapping[str, object]) -> PriceSource:
    if params.get(field) is not None:
        return "litellm_params"
    if model_info.get(field) is not None:
        return "model_info"
    return "cost_map"


_PTU_REPORTED_FIELDS: Final = ("ptu_count", "cost_per_ptu_per_hour", "ptu_effective_from", "ptu_effective_to")


def _runtime_ptu(model_info: Mapping[str, object]) -> RuntimePtu | None:
    if not declares_ptu(model_info):
        return None
    return RuntimePtu(
        **{field: model_info.get(field) for field in _PTU_REPORTED_FIELDS},  # pyright: ignore[reportArgumentType]  # validated by the model
        bills_flat_cost=ptu_terms(model_info) is not None and is_ptu_cost_attribution_enabled(),
    )


_MODE_CALL_TYPES: Final[Mapping[object, str]] = {
    "image_generation": CallTypes.image_generation.value,
    "image_edit": CallTypes.image_edit.value,
    "video_generation": CallTypes.create_video.value,
}


def _served_mode(model: object, provider: object, model_info: Mapping[str, object]) -> str | None:
    own_mode: Final = model_info.get("mode")
    if isinstance(own_mode, str):
        return own_mode
    cost_map_mode: Final = _cost_map_mode(model, provider)
    return cost_map_mode if isinstance(cost_map_mode, str) else None


def _cost_map_mode(model: object, provider: object) -> object:
    if not isinstance(model, str):
        return None
    try:
        return get_catalog_model_info(model, provider if isinstance(provider, str) else None).get("mode")
    except Exception:  # noqa: BLE001  # the lookup raises a bare Exception for an unmapped model
        return None


def _serving_provider(model: str | None, provider: object) -> str | None:
    if isinstance(provider, str):
        return provider
    prefix: Final = model.partition("/")[0] if model is not None and "/" in model else None
    return prefix if prefix in litellm.provider_list else None


def _own_model_cost_map_row(
    model: str | None, provider: str | None, server: ModelServer
) -> tuple[str, Mapping[str, object]] | None:
    return pricing_entry_for_cost_calc(
        model=model,
        completion_response=None,
        custom_llm_provider=provider,
        custom_pricing=False,
        base_model=None,
        router_model_id=None,
        region_name=None,
        litellm_logging_obj=None,
        api_base=server.api_base,
        api_key=server.api_key,
    )


def _set_fields(row: Mapping[str, object]) -> Mapping[str, object]:
    return {field: value for field, value in row.items() if value is not None}


_VIDEO_INPUT_IMAGE_RATE_FIELD: Final = "input_cost_per_image"


def _video_input_image_rate(model: str | None, provider: str | None, server: ModelServer) -> Mapping[str, object]:
    row: Final = _own_model_cost_map_row(model, provider, server)
    rate: Final = row[1].get(_VIDEO_INPUT_IMAGE_RATE_FIELD) if row is not None else None
    return {_VIDEO_INPUT_IMAGE_RATE_FIELD: rate} if rate is not None else {}


_INPUT_RATE: Final = "input_cost_per_token"
_BATCH_SUFFIX: Final = "_batches"


def _capped_cache_reads(
    entry: Mapping[str, object], published: Mapping[str, object] | None, own: Mapping[str, object]
) -> frozenset[str]:
    """The cache read prices of a deployment's billing row that registration lowered to the deployment's own input
    price, so they read as priced by that input price rather than by the cost map row that holds more"""
    own_input_rates: Final = frozenset(
        value for field, value in own.items() if field.startswith(_INPUT_RATE) and isinstance(value, int | float)
    )
    if published is None or not own_input_rates:
        return frozenset()
    batch_input_rates: Final = frozenset({*own_input_rates, *(rate * BATCH_DISCOUNT for rate in own_input_rates)})
    lowered: Final = (
        field
        for field, value in entry.items()
        if is_cache_read_rate(field) and own.get(field) is None and value != published.get(field)
    )
    return frozenset(
        field
        for field in lowered
        if entry[field] in (batch_input_rates if field.endswith(_BATCH_SUFFIX) else own_input_rates)
    )


def _capping_input(field: str, entry: Mapping[str, object], own: Mapping[str, object]) -> str:
    """The deployment's input price field that a capped cache read price ``field`` was lowered to"""
    return next(
        (fresh for fresh in fresh_rate_fields(field) if own.get(fresh) is not None and own.get(fresh) == entry[field]),
        _INPUT_RATE,
    )


def _source_field(
    field: str,
    capped: frozenset[str],
    batch_rates: Mapping[str, DerivedRate],
    entry: Mapping[str, object],
    own: Mapping[str, object],
) -> str:
    """The field whose place of setting a listed price ``field`` reports: the input price a capped cache read price was
    lowered to, the price a derived batch rate halves, else the field itself"""
    if field in capped:
        return _capping_input(field, entry, own)
    if field not in batch_rates:
        return field
    discounted: Final = batch_rates[field].discounted_field
    return _capping_input(discounted, entry, own) if discounted in capped else discounted


def runtime_pricing(
    *,
    model_id: str | None,
    litellm_params: Mapping[str, object],
    model_info: Mapping[str, object],
    find_deployment: "Callable[[str], Deployment | None] | None",
) -> RuntimePricing:
    request_params: Final = {**litellm_params, "metadata": {"model_info": model_info}}
    custom_pricing: Final = use_custom_pricing_for_model(request_params)
    base_model: Final = get_base_model_from_metadata({"litellm_params": request_params})
    pricing_provider: Final = router_pricing_provider(request_params)
    model: Final = litellm_params.get("model")
    model_name: Final = model if isinstance(model, str) else None
    provider: Final = _serving_provider(model_name, litellm_params.get("custom_llm_provider"))
    priced_base_model: Final = base_model_for_pricing(base_model) or (
        subscription_api_rate_model(model_name, provider) if not custom_pricing else None
    )
    base_model_provider: Final = (
        base_model_pricing_provider(priced_base_model, provider)
        if priced_base_model is not None and not custom_pricing
        else None
    )
    invoked_model_id: Final = litellm_params.get("model_id")
    server: Final = deployment_server(litellm_params)

    resolved: Final = pricing_entry_for_cost_calc(
        model=model_name,
        completion_response=None,
        custom_llm_provider=base_model_provider or pricing_provider or provider,
        custom_pricing=custom_pricing,
        base_model=priced_base_model,
        router_model_id=model_id,
        region_name=None,
        litellm_logging_obj=None,
        invoked_model_id=invoked_model_id if isinstance(invoked_model_id, str) and invoked_model_id else None,
        api_base=server.api_base,
        api_key=server.api_key,
    )
    is_deployment_row: Final = (
        custom_pricing and resolved is not None and model_id is not None and resolved[0] == model_id
    )
    serving_call_type: Final = _MODE_CALL_TYPES.get(_served_mode(model, provider, model_info))
    from_deployment: Final = (
        is_deployment_row
        and resolved is not None
        and (serving_call_type == CallTypes.create_video.value or cost_map_entry_prices_anything(resolved[1]))
    )
    falls_to_cost_map: Final = is_deployment_row and not from_deployment
    billed: Final = (
        _own_model_cost_map_row(model_name, pricing_provider or provider, server)
        if falls_to_cost_map
        else resolved
        if resolved is not None and (from_deployment or not custom_pricing)
        else None
    )
    key: Final = billed[0] if billed is not None else None
    is_video_deployment: Final = from_deployment and serving_call_type == CallTypes.create_video.value
    entry: Final[Mapping[str, object]] = (
        {}
        if billed is None
        else {**_video_input_image_rate(model_name, pricing_provider or provider, server), **_set_fields(billed[1])}
        if is_video_deployment
        else billed[1]
    )
    deployment: Final = (
        find_deployment(model_id) if from_deployment and model_id is not None and find_deployment is not None else None
    )
    own_params: Final[Mapping[str, object]] = litellm_params if from_deployment else {}
    own_model_info: Final[Mapping[str, object]] = model_info if from_deployment else {}
    published: Final = (
        _own_model_cost_map_row(model_name, pricing_provider or provider, server) if from_deployment else None
    )
    own_batch: Final[Mapping[str, DerivedRate]] = (
        own_batch_rates(entry, published[1] if published is not None else None) if from_deployment else {}
    )
    batch_rates: Final = {
        **derived_batch_rates({**entry, **{field: own.rate for field, own in own_batch.items()}}),
        **own_batch,
    }
    capped: Final = _capped_cache_reads(
        entry, published[1] if published is not None else None, {**own_model_info, **own_params}
    )
    prices: Final = tuple(
        RuntimePrice(
            field=field,
            value=value,
            source=_price_source(
                _source_field(field, capped, batch_rates, entry, {**own_model_info, **own_params}),
                own_params,
                own_model_info,
            ),
        )
        for field, value in sorted({**entry, **{field: derived.rate for field, derived in batch_rates.items()}}.items())
        if value is not None and is_price_field(field)
    )
    return RuntimePricing(
        billed_from="unresolved" if not prices else "deployment" if from_deployment else "cost_map",
        cost_map_key=key if prices and not from_deployment else None,
        inherits_from=cost_map_backend_model(deployment) if deployment is not None else None,
        base_model=base_model,
        pricing_provider=pricing_provider,
        request_dependent=not custom_pricing and base_model is None,
        provider_cost_beats_custom_price=not provider_stated_cost_is_overridden(
            custom_pricing=custom_pricing,
            custom_cost_per_token=None,
            custom_cost_per_second=None,
            requested_model_info_override=None,
            request_set_prices=False,
            router_model_id=model_id,
            call_type=serving_call_type,
        ),
        custom_priced=custom_pricing,
        prices=prices,
        ptu=_runtime_ptu(model_info),
    )


def listed_row_runtime_pricing(
    row: Mapping[str, object],
    *,
    billed_model: str | None,
    other_deployments_bill: bool,
    find_deployment: "Callable[[str], Deployment | None] | None",
) -> RuntimePricing:
    """
    A /model/info row's runtime pricing. `billed_model` is the model a wildcard row's listed name
    routes to, and `other_deployments_bill` says that model is served and billed by other deployments,
    so this row's own prices and base_model do not reach the call
    """
    if other_deployments_bill:
        return runtime_pricing(
            model_id=None, litellm_params={"model": billed_model}, model_info={}, find_deployment=None
        )
    params: Final = _STR_MAPPING.validate_python(row.get("litellm_params") or {})
    model_info: Final = _STR_MAPPING.validate_python(row.get("model_info") or {})
    model_id: Final = model_info.get("id")
    return runtime_pricing(
        model_id=model_id if isinstance(model_id, str) else None,
        litellm_params={**params, "model": billed_model} if billed_model is not None else params,
        model_info=model_info,
        find_deployment=find_deployment,
    )


def with_billed_prices(model_info: Mapping[str, object], pricing: RuntimePricing) -> Mapping[str, object]:
    """
    `model_info` with every price field set to the value that bills, and to None where no rate bills
    (a field that listed 0 keeps 0).
    A row the resolver cannot price without a response keeps the prices it had
    """
    if pricing.billed_from == "unresolved":
        return model_info
    billed: Final = {price.field: price.value for price in pricing.prices}
    return {
        **{k: billed.get(k, 0 if v == 0 else None) if is_price_field(k) else v for k, v in model_info.items()},
        **billed,
    }
