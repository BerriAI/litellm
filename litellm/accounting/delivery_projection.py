from collections.abc import Iterable
from itertools import chain, groupby
from math import fsum
from typing import TYPE_CHECKING, Final
from urllib.parse import quote

from litellm.accounting.projection import Contribution, project
from litellm.proxy._types import BudgetPeriodCharge
from litellm.proxy.db.budget_period_charges import (
    PERIOD_DURATION_VALUE,
    PERIOD_END_VALUE,
    PERIOD_ENTITY_BY_TABLE,
    budget_period,
    with_charges,
)
from litellm.repositories.accounting_delivery_repository import DeliveryProjection


def _destination(contribution: Contribution) -> tuple[str, tuple[tuple[str, str], ...], str]:
    values: Final = dict(contribution.values)
    if contribution.table == "LiteLLM_BudgetWindowSpend":
        return contribution.table, contribution.key, values.get("window_start") or ""
    return (
        contribution.table,
        contribution.key,
        f"{values.get(PERIOD_END_VALUE) or ''} {values.get(PERIOD_DURATION_VALUE) or ''}",
    )


def _sum(contributions: tuple[Contribution, ...]) -> Contribution:
    first: Final = contributions[0]
    increments: Final = tuple(
        (column, sum(dict(item.increments).get(column, 0) for item in contributions))
        for column in dict.fromkeys(
            column for column, _ in chain.from_iterable(item.increments for item in contributions)
        )
    )
    starts: Final = tuple(
        value
        for column, value in chain.from_iterable(item.values for item in contributions)
        if column == "started_at" and value
    )
    reset: Final = next(
        (
            value
            for column, value in chain.from_iterable(item.values for item in contributions)
            if column == "reset_at" and value
        ),
        None,
    )
    values: Final = tuple(
        (column, min(starts) if column == "started_at" and starts else reset if column == "reset_at" else value)
        for column, value in first.values
    )
    return Contribution(first.table, first.key, increments, values)


def project_deliveries(deliveries: Iterable[DeliveryProjection]) -> tuple[Contribution, ...]:
    ordered: Final = sorted(chain.from_iterable(project(delivery.row) for delivery in deliveries), key=_destination)
    return tuple(_sum(tuple(group)) for _, group in groupby(ordered, key=_destination))


def entity_transactions(
    contributions: tuple[Contribution, ...],
) -> "DBSpendUpdateTransactions":
    base: Final[DBSpendUpdateTransactions] = {
        "user_list_transactions": dict(_entity_totals(contributions, "LiteLLM_UserTable")),
        "end_user_list_transactions": dict(_entity_totals(contributions, "LiteLLM_EndUserTable")),
        "key_list_transactions": dict(_entity_totals(contributions, "LiteLLM_VerificationToken")),
        "team_list_transactions": dict(_entity_totals(contributions, "LiteLLM_TeamTable")),
        "team_member_list_transactions": dict(_entity_totals(contributions, "LiteLLM_TeamMembership")),
        "org_list_transactions": dict(_entity_totals(contributions, "LiteLLM_OrganizationTable")),
        "org_member_list_transactions": dict(_entity_totals(contributions, "LiteLLM_OrganizationMembership")),
        "project_list_transactions": dict(_entity_totals(contributions, "LiteLLM_ProjectTable")),
        "tag_list_transactions": dict(_entity_totals(contributions, "LiteLLM_TagTable")),
        "agent_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AgentsTable")),
        "model_access_group_list_transactions": dict(
            _entity_totals(contributions, "LiteLLM_ModelAccessGroupBudgetTable")
        ),
        "customer_org_list_transactions": dict(_entity_totals(contributions, "LiteLLM_CustomerOrganizationTable")),
        "customer_team_list_transactions": dict(_entity_totals(contributions, "LiteLLM_CustomerTeamTable")),
        "customer_member_list_transactions": dict(_entity_totals(contributions, "LiteLLM_CustomerMemberTable")),
    }
    if not any(item.table == "LiteLLM_AppTable" for item in contributions):
        return with_charges(base, _period_charges(contributions))
    return {
        **with_charges(base, _period_charges(contributions)),
        "app_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AppTable")),
        "app_group_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AppGroupTable")),
        "app_group_customer_org_list_transactions": dict(
            _entity_totals(contributions, "LiteLLM_AppGroupCustomerOrgTable")
        ),
        "app_customer_org_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AppCustomerOrgTable")),
        "app_customer_member_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AppCustomerMemberTable")),
    }


def _entity_totals(contributions: tuple[Contribution, ...], table: str) -> tuple[tuple[str, float], ...]:
    spends: Final = sorted(
        (_entity_key(item), float(dict(item.increments)["spend"])) for item in contributions if item.table == table
    )
    return tuple(
        (entity_id, fsum(spend for _, spend in group)) for entity_id, group in groupby(spends, key=lambda pair: pair[0])
    )


def _period_charge(item: Contribution) -> BudgetPeriodCharge | None:
    entity: Final = PERIOD_ENTITY_BY_TABLE.get(item.table)
    values: Final = dict(item.values)
    period: Final = budget_period(values.get(PERIOD_END_VALUE), values.get(PERIOD_DURATION_VALUE))
    spend: Final = float(dict(item.increments).get("spend", 0))
    if entity is None or period is None or not spend > 0:
        return None
    return BudgetPeriodCharge(
        field=entity.field,
        entity_id=_entity_key(item),
        budget_period_end=period.end,
        budget_duration=period.duration,
        spend=spend,
    )


def _period_charges(contributions: tuple[Contribution, ...]) -> tuple[BudgetPeriodCharge, ...]:
    return tuple(charge for item in contributions if (charge := _period_charge(item)) is not None)


def _entity_key(item: Contribution) -> str:
    fields: Final = dict(item.key)
    if item.table == "LiteLLM_AppGroupCustomerOrgTable":
        return f"{fields['app_group_id']}:{fields['customer_org_id']}"
    if item.table in ("LiteLLM_AppCustomerOrgTable", "LiteLLM_AppCustomerMemberTable"):
        column: Final = "customer_org_id" if item.table == "LiteLLM_AppCustomerOrgTable" else "customer_member_id"
        return f"{fields['app_id']}:{fields[column]}"
    if item.table == "LiteLLM_TeamMembership":
        return f"team_id::{fields['team_id']}::user_id::{fields['user_id']}"
    if item.table == "LiteLLM_OrganizationMembership":
        return f"org_id::{quote(fields['organization_id'], safe='')}::user_id::{quote(fields['user_id'], safe='')}"
    return item.key[0][1]


if TYPE_CHECKING:
    from litellm.proxy._types import DBSpendUpdateTransactions
