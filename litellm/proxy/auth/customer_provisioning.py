"""Whether a request may register a customer organization or member the proxy has never seen.

Each app carries the answer for its own requests, and one gateway setting answers for a request that belongs to no
app. A request that may not register runs for the customers the proxy already knows and is refused for any other.

Without a license a customer that would pass the Customer Management free tier limit is not registered, and its request
runs untracked. ``general_settings.reject_on_customer_free_tier_limit`` refuses that request instead.
"""

from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Final, TypeAlias

from fastapi import Request, status

from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.app_auth import authenticated_resource_alias, authenticated_resource_id
from litellm.proxy.auth.auth_checks import missing_required_customer_header
from litellm.proxy.auth.customer_hierarchy_auth import (
    DEFAULT_CUSTOMER_HEADER_NAMES,
    CustomerBudgetExceededError,
    CustomerIdentityHeaderNames,
    MemberRegistrar,
    OrganizationRegistrar,
)
from litellm.proxy.auth.customer_member_auto_create import ensure_customer_member, ensure_customer_organization
from litellm.proxy.management_helpers.apps import AppStore
from litellm.proxy.management_helpers.customer_hierarchy import ErrorCode, Failure
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerRequestIdentity
from litellm.types.proxy.management_endpoints.customer_hierarchy import CustomerMember, Organization

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

RegistrationRefusal: TypeAlias = Callable[[], Awaitable[str | None]]
HierarchyResolver: TypeAlias = Callable[
    [MemberRegistrar, OrganizationRegistrar], Awaitable[CustomerHierarchyAuth | None]
]


async def registration_refusal(
    prisma_client: "PrismaClient | None",
    authenticated: UserAPIKeyAuth,
    request: Request | None,
    route: str,
) -> str | None:
    """Why this request may not register a new customer, or None when it may."""
    if prisma_client is None:
        return None
    from litellm.proxy.proxy_server import user_api_key_cache

    missing_header: Final = await missing_required_customer_header(
        request, route, authenticated, prisma_client, user_api_key_cache
    )
    if missing_header is not None:
        return f"Missing required customer header {missing_header}."
    store: Final = AppStore(prisma_client.db, cache=user_api_key_cache)
    definition: Final = await store.definition()
    resource_id: Final = (
        await authenticated_resource_id(store, definition.resource_type, authenticated)
        if definition.resource_type is not None
        else None
    )
    app: Final = (
        await store.by_resource(
            definition.resource_type,
            resource_id,
            authenticated_resource_alias(definition.resource_type, resource_id, authenticated),
        )
        if definition.resource_type is not None and resource_id is not None
        else None
    )
    if app is None:
        return (
            None
            if definition.auto_create_customers_without_app
            else "Requests that belong to no app may not create customers."
        )
    return None if app.auto_create_customers else f"App {app.alias} may not create customers."


def rejects_over_free_tier(settings: Mapping[str, object]) -> bool:
    return settings.get("reject_on_customer_free_tier_limit") is True


def _free_tier_limit_refusal(header: str) -> ProxyException:
    return ProxyException(
        message=(
            f"Customer Management free tier limit reached, so the customer in {header} is not registered. "
            "Up to 5 customer organizations, 5 teams per organization and 5 members per team are tracked without a "
            "LiteLLM Enterprise license. Upgrade to Enterprise to remove the limits: https://www.litellm.ai/enterprise"
        ),
        type=ProxyErrorTypes.auth_error,
        param=header,
        code=status.HTTP_403_FORBIDDEN,
    )


def _refused_past_free_tier(
    registered: CustomerMember | Organization | Failure, header: str, reject_over_free_tier: bool
) -> None:
    if reject_over_free_tier and isinstance(registered, Failure) and registered.code is ErrorCode.FREE_TIER_LIMIT:
        raise _free_tier_limit_refusal(header)


def gated_registrars(
    refusal: RegistrationRefusal,
    *,
    reject_over_free_tier: bool = False,
    header_names: CustomerIdentityHeaderNames = DEFAULT_CUSTOMER_HEADER_NAMES,
) -> tuple[MemberRegistrar, OrganizationRegistrar]:
    async def member(
        customer_org_id: str, customer_member_id: str, prisma_client: "PrismaClient"
    ) -> CustomerMember | Failure:
        if await refusal() is not None:
            return Failure(ErrorCode.NOT_FOUND)
        registered: Final = await ensure_customer_member(customer_org_id, customer_member_id, prisma_client)
        _refused_past_free_tier(registered, header_names.member_id, reject_over_free_tier)
        return registered

    async def organization(customer_org_alias: str, prisma_client: "PrismaClient") -> Organization | Failure:
        if await refusal() is not None:
            return Failure(ErrorCode.NOT_FOUND)
        registered: Final = await ensure_customer_organization(customer_org_alias, prisma_client)
        _refused_past_free_tier(registered, header_names.org_alias, reject_over_free_tier)
        return registered

    return member, organization


def unknown_customer_header(
    identity: CustomerRequestIdentity,
    hierarchy: CustomerHierarchyAuth | None,
    *,
    header_names: CustomerIdentityHeaderNames = DEFAULT_CUSTOMER_HEADER_NAMES,
) -> str | None:
    """The header naming a customer the resolved hierarchy does not carry, or None when every named one is known."""
    if identity.customer_org_alias is not None and (
        hierarchy is None or hierarchy.customer_org_alias != identity.customer_org_alias
    ):
        return header_names.org_alias
    if identity.customer_member_id is not None and (hierarchy is None or hierarchy.customer_member_id is None):
        return header_names.member_id
    return None


async def refuse_unknown_customer(
    identity: CustomerRequestIdentity,
    hierarchy: CustomerHierarchyAuth | None,
    refusal: RegistrationRefusal,
    *,
    header_names: CustomerIdentityHeaderNames = DEFAULT_CUSTOMER_HEADER_NAMES,
) -> None:
    header: Final = unknown_customer_header(identity, hierarchy, header_names=header_names)
    if header is None:
        return
    reason: Final = await refusal()
    if reason is None:
        return
    raise ProxyException(
        message=f"Unknown customer in {header}. {reason}",
        type=ProxyErrorTypes.auth_error,
        param=header,
        code=status.HTTP_403_FORBIDDEN,
    )


async def resolve_registered_customer(
    identity: CustomerRequestIdentity,
    refusal: RegistrationRefusal,
    resolve: HierarchyResolver,
    *,
    header_names: CustomerIdentityHeaderNames = DEFAULT_CUSTOMER_HEADER_NAMES,
    reject_over_free_tier: bool = False,
) -> CustomerHierarchyAuth | None:
    """The hierarchy ``resolve`` loads, refusing a customer this request names but may not register."""
    register_member, register_organization = gated_registrars(
        refusal, reject_over_free_tier=reject_over_free_tier, header_names=header_names
    )
    try:
        hierarchy: Final = await resolve(register_member, register_organization)
    except CustomerBudgetExceededError as error:
        await refuse_unknown_customer(identity, error.customer_hierarchy, refusal, header_names=header_names)
        raise
    await refuse_unknown_customer(identity, hierarchy, refusal, header_names=header_names)
    return hierarchy
