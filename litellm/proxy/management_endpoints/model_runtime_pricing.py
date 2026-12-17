"""
GET /model/{model_id}/runtime_pricing - The prices the running proxy bills a deployment's calls from
"""

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from litellm.cost.shared.model_resolution import pricing_entry_for_cost_calc
from litellm.cost.shared.response_costs import provider_stated_cost_is_overridden
from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_source_info
from litellm.litellm_core_utils.litellm_logging import router_pricing_provider, use_custom_pricing_for_model
from litellm.litellm_core_utils.ptu_pricing import declares_ptu, is_ptu_cost_attribution_enabled, ptu_terms
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.router_rust.surface.registry import cost_map_backend_model
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_has_admin_view
from litellm.types.utils import DEPLOYMENT_SCOPED_PRICING_FIELDS, is_server_derived_pricing_key
from litellm.utils import get_base_model_from_metadata

if TYPE_CHECKING:
    from litellm.types.router import Deployment

router: Final = APIRouter()

PriceSource: TypeAlias = Literal["litellm_params", "model_info", "cost_map"]
BilledFrom: TypeAlias = Literal["deployment", "cost_map", "unpriced"]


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


class RuntimePricingResponse(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    billed_from: BilledFrom
    cost_map_key: str | None
    inherits_from: str | None
    base_model: str | None
    pricing_provider: str | None
    request_dependent: bool
    provider_cost_beats_custom_price: bool
    prices: tuple[RuntimePrice, ...]
    ptu: RuntimePtu | None
    entry: Mapping[str, object]
    cost_map_source: Mapping[str, object]


def _is_price_field(field: str) -> bool:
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


def runtime_pricing(model_id: str, deployment: "Deployment") -> RuntimePricingResponse:
    """Resolve a deployment's prices through the functions the cost calculation calls for a routed request."""
    params: Final = deployment.litellm_params.model_dump(exclude_none=True)
    model_info: Final = deployment.model_info.model_dump(exclude_none=True)
    request_params: Final = {**params, "metadata": {"model_info": model_info}}
    custom_pricing: Final = use_custom_pricing_for_model(request_params)
    base_model: Final = get_base_model_from_metadata({"litellm_params": request_params})
    pricing_provider: Final = router_pricing_provider(request_params)
    resolved: Final = pricing_entry_for_cost_calc(
        model=deployment.litellm_params.model,
        completion_response=None,
        custom_llm_provider=pricing_provider or deployment.litellm_params.custom_llm_provider,
        custom_pricing=custom_pricing,
        base_model=base_model,
        router_model_id=model_id,
        region_name=None,
        litellm_logging_obj=None,
    )
    key: Final = resolved[0] if resolved is not None else None
    entry: Final[Mapping[str, object]] = resolved[1] if resolved is not None else {}
    from_deployment: Final = custom_pricing and key == model_id
    own_params: Final[Mapping[str, object]] = params if from_deployment else {}
    own_model_info: Final[Mapping[str, object]] = model_info if from_deployment else {}
    return RuntimePricingResponse(
        model_id=model_id,
        billed_from="unpriced" if resolved is None else "deployment" if from_deployment else "cost_map",
        cost_map_key=None if from_deployment else key,
        inherits_from=cost_map_backend_model(deployment) if from_deployment else None,
        base_model=base_model,
        pricing_provider=pricing_provider,
        request_dependent=not custom_pricing and base_model is None,
        provider_cost_beats_custom_price=custom_pricing
        and not provider_stated_cost_is_overridden(
            custom_pricing=custom_pricing,
            custom_cost_per_token=None,
            custom_cost_per_second=None,
            requested_model_info_override=None,
            router_model_id=model_id,
            call_type=None,
        ),
        prices=tuple(
            RuntimePrice(field=field, value=value, source=_price_source(field, own_params, own_model_info))
            for field, value in sorted(entry.items())
            if value is not None and _is_price_field(field)
        ),
        ptu=_runtime_ptu(model_info),
        entry=entry,
        cost_map_source=get_model_cost_map_source_info(),
    )


@router.get(
    "/model/{model_id}/runtime_pricing",
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=RuntimePricingResponse,
)
async def model_runtime_pricing(
    model_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> RuntimePricingResponse:
    """
    ADMIN ONLY Endpoint

    The prices this proxy bills a deployment's calls from, read from the same in-memory cost map
    and through the same resolver the cost calculation uses

    - billed_from: "deployment" when the deployment sets a price (the row registered under its id
      bills), "cost_map" when a cost map row bills, "unpriced" when nothing prices it
    - cost_map_key: the cost map row that bills when billed_from is "cost_map"
    - inherits_from: the model whose cost map rates fill the fields the deployment leaves unset
    - request_dependent: true when no price or base_model is set, so the row can change with the
      model, region, or service tier the provider reports on a response
    - provider_cost_beats_custom_price: true when the deployment sets its own price and a total cost the
      provider returns on a response is billed over it (image and video calls keep the deployment's price)
    - prices: every price in the billing row with its value and where it came from
    - ptu: the provisioned throughput a deployment declares in model_info, else null. bills_flat_cost
      is true when the reservation is valid and PTU cost attribution is on, so the deployment
      accrues an hourly flat cost in place of per-token rates
    - entry: the complete billing row
    - cost_map_source: where this pod loaded its cost map from
    """
    if not user_api_key_has_admin_view(user_api_key_dict):
        raise HTTPException(
            status_code=403,
            detail=f"Access denied. Admin role required. Current role: {user_api_key_dict.user_role}",
        )
    from litellm.proxy.proxy_server import llm_router

    deployment: Final = llm_router.registry().deployment(model_id) if llm_router is not None else None
    if deployment is None:
        raise HTTPException(status_code=404, detail=f"Model id {model_id} not found on this proxy")
    return runtime_pricing(model_id, deployment)
