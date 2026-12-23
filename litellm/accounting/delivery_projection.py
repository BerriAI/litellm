from collections.abc import Iterable
from datetime import datetime, timezone
from itertools import chain, groupby
from typing import TYPE_CHECKING, Final
from urllib.parse import quote

from litellm.accounting.projection import Contribution, project
from litellm.repositories.accounting_delivery_repository import DeliveryProjection


def _destination(contribution: Contribution) -> tuple[str, tuple[tuple[str, str], ...], str]:
    return (
        contribution.table,
        contribution.key,
        (dict(contribution.values).get("window_start") or "")
        if contribution.table == "LiteLLM_BudgetWindowSpend"
        else "",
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


def _start(delivery: DeliveryProjection) -> datetime | None:
    written: Final = delivery.row.get("startTime")
    if isinstance(written, datetime):
        return written
    if not isinstance(written, str):
        return None
    try:
        return datetime.fromisoformat(written.replace("Z", "+00:00"))
    except ValueError:
        return None


def _started_before(delivery: DeliveryProjection, instant: datetime) -> bool:
    started: Final = _start(delivery)
    if started is None:
        return False
    return (started if started.tzinfo else started.replace(tzinfo=timezone.utc)) < instant


def _projected(delivery: DeliveryProjection, backlog_before: datetime | None) -> tuple[Contribution, ...]:
    contributions: Final = project(delivery.row)
    if backlog_before is None or not _started_before(delivery, backlog_before):
        return contributions
    return tuple(item for item in contributions if item.table != "LiteLLM_BudgetWindowSpend")


def project_deliveries(
    deliveries: Iterable[DeliveryProjection], *, backlog_before: datetime | None = None
) -> tuple[Contribution, ...]:
    """A request that started before `backlog_before` adds to no budget window, since the window it was sent in has
    usually ended and charging it now would count old spend against the current one."""
    ordered: Final = sorted(
        chain.from_iterable(_projected(delivery, backlog_before) for delivery in deliveries), key=_destination
    )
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
        return base
    return {
        **base,
        "app_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AppTable")),
        "app_group_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AppGroupTable")),
        "app_group_customer_org_list_transactions": dict(
            _entity_totals(contributions, "LiteLLM_AppGroupCustomerOrgTable")
        ),
        "app_customer_org_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AppCustomerOrgTable")),
        "app_customer_member_list_transactions": dict(_entity_totals(contributions, "LiteLLM_AppCustomerMemberTable")),
    }


def _entity_totals(contributions: tuple[Contribution, ...], table: str) -> tuple[tuple[str, float], ...]:
    return tuple(
        (_entity_key(item), float(dict(item.increments)["spend"])) for item in contributions if item.table == table
    )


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
