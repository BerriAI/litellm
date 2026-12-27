"""Customer member and organization rows with the budgets each level links, read through the Rust repository."""

from collections.abc import Mapping
from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustCustomerHierarchyRepository


class CustomerOrgRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    customer_org_id: str
    alias: str | None = None
    spend: float = 0.0
    budget: Mapping[str, object] | None = None


class CustomerTeamRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    customer_team_id: str
    alias: str | None = None
    spend: float = 0.0
    budget: Mapping[str, object] | None = None
    budget_override: Mapping[str, object] | None = None
    budget_override_expires_at: datetime | None = None


class CustomerMemberRow(BaseModel):
    """A member with its organization and, in ``parent_team_ids`` order, the teams that still exist."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    customer_member_id: str
    alias: str | None = None
    spend: float = 0.0
    budget: Mapping[str, object] | None = None
    budget_override: Mapping[str, object] | None = None
    budget_override_expires_at: datetime | None = None
    parent_org: CustomerOrgRow
    teams: tuple[CustomerTeamRow, ...] = ()


async def find_customer_member(customer_member_id: str) -> CustomerMemberRow | None:
    return rust_database.decode(
        CustomerMemberRow,
        await rust_database.required_repository(RustCustomerHierarchyRepository).member(customer_member_id),
    )


async def find_customer_organizations_by_alias(alias: str) -> tuple[CustomerOrgRow, ...]:
    """At most two organizations carrying ``alias``, enough to tell a unique alias from an ambiguous one."""
    payloads: Final = await rust_database.required_repository(RustCustomerHierarchyRepository).organizations(
        alias
    )
    return tuple(CustomerOrgRow.model_validate_json(payload) for payload in payloads)


class CustomerPolicy(BaseModel, frozen=True):
    spend: float
    budget: Mapping[str, object] | None


async def find_team_policy(entity_id: str) -> CustomerPolicy | None:
    return rust_database.decode(
        CustomerPolicy,
        await rust_database.required_repository(RustCustomerHierarchyRepository).team_policy(entity_id),
    )


async def find_organization_policy(entity_id: str) -> CustomerPolicy | None:
    return rust_database.decode(
        CustomerPolicy,
        await rust_database.required_repository(RustCustomerHierarchyRepository).organization_policy(entity_id),
    )
