"""Operator-set FOCUS column values: the ``callback_settings.focus`` billing block, provider entity names, and
per-deployment ``model_info.focus`` blocks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, model_validator
from typing_extensions import Self

from .providers import provider_entities
from .settings import BilledBy, FocusBillingSettings

DEFAULT_OPERATOR_NAME: Final = "LiteLLM"


class FocusDeploymentOverrides(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    billed_by: BilledBy | None = None
    billing_account_id: str | None = None
    billing_account_name: str | None = None
    sub_account_id: str | None = None
    sub_account_name: str | None = None
    region_id: str | None = None
    region_name: str | None = None
    service_provider_name: str | None = None
    host_provider_name: str | None = None
    service_name: str | None = None
    invoice_issuer_name: str | None = None

    @model_validator(mode="after")
    def _region_is_set_as_a_pair(self) -> Self:
        if (self.region_id is None) != (self.region_name is None):
            raise ValueError("model_info.focus region_id and region_name must be set together")
        return self


_NO_OVERRIDES: Final = FocusDeploymentOverrides()


@dataclass(frozen=True, slots=True)
class ResolvedColumns:
    """Column values set by configuration. ``None`` keeps the value the transformer derived from usage data."""

    billing_account_id: str | None = None
    billing_account_name: str | None = None
    sub_account_id: str | None = None
    sub_account_name: str | None = None
    region_id: str | None = None
    region_name: str | None = None
    service_provider_name: str | None = None
    host_provider_name: str | None = None
    service_name: str | None = None
    invoice_issuer_name: str | None = None
    billed_by: BilledBy = "operator"


def resolve_columns(
    *,
    billing: FocusBillingSettings | None,
    overrides: FocusDeploymentOverrides | None,
    provider: str | None,
    provider_entity_names: bool,
) -> ResolvedColumns:
    """Deployment overrides win over the billing block, which wins over provider entity names."""
    chosen: Final = overrides or _NO_OVERRIDES
    billing_account_id: Final = chosen.billing_account_id or (billing.billing_account_id if billing else None)
    billing_account_name: Final = chosen.billing_account_name or (billing.billing_account_name if billing else None)
    entities: Final = (
        provider_entities(provider, operator_name=billing_account_name or DEFAULT_OPERATOR_NAME)
        if provider_entity_names
        else None
    )
    billed_by: Final = chosen.billed_by or (billing.billed_by if billing else "operator")
    service_provider_name: Final = chosen.service_provider_name or (
        entities.service_provider_name if entities else None
    )
    operator_issues_invoice: Final = billing_account_name is not None and billed_by == "operator"
    region_overridden: Final = chosen.region_id is not None
    return ResolvedColumns(
        billing_account_id=billing_account_id,
        billing_account_name=billing_account_name,
        sub_account_id=chosen.sub_account_id or (billing.sub_account_id if billing else None),
        sub_account_name=chosen.sub_account_name or (billing.sub_account_name if billing else None),
        region_id=chosen.region_id if region_overridden else (billing.region_id if billing else None),
        region_name=chosen.region_name if region_overridden else (billing.region_name if billing else None),
        service_provider_name=service_provider_name,
        host_provider_name=chosen.host_provider_name or (entities.host_provider_name if entities else None),
        service_name=chosen.service_name or (entities.service_name if entities else None),
        invoice_issuer_name=chosen.invoice_issuer_name
        or (billing.invoice_issuer_name if billing else None)
        or (billing_account_name if operator_issues_invoice else service_provider_name),
        billed_by=billed_by,
    )


class ResolveDeploymentOverrides(Protocol):
    def __call__(self, model_id: str, /) -> FocusDeploymentOverrides | None: ...


class _DeploymentInfo(Protocol):
    @property
    def model_extra(self) -> Mapping[str, object] | None: ...


class _Deployment(Protocol):
    @property
    def model_info(self) -> _DeploymentInfo: ...


class _DeploymentLookup(Protocol):
    def deployment(self, id: str) -> _Deployment | None: ...


class _DeploymentListing(_DeploymentLookup, Protocol):
    def names(self, *, kind: Literal["ids"]) -> Sequence[str]: ...


class SupportsGetDeployment(Protocol):
    def registry(self) -> _DeploymentLookup: ...


class SupportsListDeployments(Protocol):
    def registry(self) -> _DeploymentListing: ...


def deployment_overrides(router: SupportsGetDeployment | None, model_id: str) -> FocusDeploymentOverrides | None:
    """Read and validate ``model_info.focus`` for a deployment the router knows about."""
    deployment: Final = router.registry().deployment(model_id) if router is not None else None
    extra: Final = deployment.model_info.model_extra if deployment is not None else None
    raw: Final = extra.get("focus") if extra is not None else None
    if raw is None:
        return None
    try:
        return FocusDeploymentOverrides.model_validate(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid model_info.focus on deployment {model_id}: {exc}") from exc


def deployments_with_overrides(router: SupportsListDeployments | None) -> tuple[str, ...]:
    """Validate every ``model_info.focus`` block and return the ids of the deployments that have one."""
    if router is None:
        return ()
    return tuple(
        model_id
        for model_id in router.registry().names(kind="ids")
        if deployment_overrides(router, model_id) is not None
    )


def proxy_deployment_overrides(model_id: str) -> FocusDeploymentOverrides | None:
    from litellm.proxy.proxy_server import llm_router

    return deployment_overrides(llm_router, model_id)


__all__ = (
    "DEFAULT_OPERATOR_NAME",
    "FocusDeploymentOverrides",
    "ResolveDeploymentOverrides",
    "ResolvedColumns",
    "SupportsGetDeployment",
    "SupportsListDeployments",
    "deployment_overrides",
    "deployments_with_overrides",
    "proxy_deployment_overrides",
    "resolve_columns",
)
