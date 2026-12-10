from collections.abc import Iterator, Mapping, Sequence
from math import inf
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.integrations.SlackAlerting.budget_delivery import BudgetDelivery
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.common_utils.budget_alerts import (
    MAX_BUDGET_ALERT_EMAILS,
    organization_reached_threshold,
    parse_threshold_emails,
)
from litellm.proxy.spend_tracking.organization_alert_retries import OrganizationThresholdEmail, recipient_digest
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType

if TYPE_CHECKING:
    from prisma.models import LiteLLM_OrganizationTable

    from litellm.proxy.utils import PrismaClient, ProxyLogging


def _recipients(org: "LiteLLM_OrganizationTable") -> Mapping[str, Sequence[str]]:
    metadata: Final = as_str_mapping(org.metadata) or {}
    return parse_threshold_emails(metadata.get(MAX_BUDGET_ALERT_EMAILS))


def _crossings(org: "LiteLLM_OrganizationTable") -> Iterator[OrganizationThresholdEmail]:
    budget: Final = org.litellm_budget_table
    if budget is None or budget.max_budget is None or not 0 < budget.max_budget < inf:
        return
    for pct, emails in _recipients(org).items():
        if organization_reached_threshold(org.spend, budget.max_budget * (int(pct) / 100.0)):
            for email in emails:
                yield OrganizationThresholdEmail(
                    organization_id=org.organization_id,
                    budget_reset_at=budget.budget_reset_at,
                    spend=org.spend,
                    max_budget=budget.max_budget,
                    percentage=pct,
                    recipient_hash=recipient_digest(email),
                )


async def email_organization_budget_alerts(
    charges: Mapping[str, float] | None, database: "PrismaClient", logging: "ProxyLogging"
) -> None:
    if not charges or "email" not in (logging.alerting or ()) or logging.email_logging_instance is None:
        return
    charged: Final = [identity for identity, cost in charges.items() if cost > 0]
    if not charged:
        return
    try:
        orgs: Final = await OrganizationRepository(database).charged_with_budgets(charged)
        receipts: Final = BudgetDelivery(logging.internal_usage_cache.dual_cache)
        for org in orgs:
            try:
                pending = [event for event in _crossings(org) if not await receipts.already_sent(event.key)]
                await logging.organization_alert_retries.enqueue(pending)
            except Exception:  # noqa: BLE001  # isolate independent organization configurations
                verbose_proxy_logger.exception("Could not queue budget email for organization %s", org.organization_id)
    except Exception:  # noqa: BLE001  # alert failures must not replay committed spend
        verbose_proxy_logger.exception("Could not load organizations for budget emails after committing spend")


async def retry_organization_budget_alerts(database: "PrismaClient", logging: "ProxyLogging") -> None:
    emailer: Final = logging.email_logging_instance
    if "email" not in (logging.alerting or ()) or emailer is None:
        return
    queue: Final = logging.organization_alert_retries
    deadline, events = await queue.reserve()
    if not events:
        return
    ids: Final = tuple(dict.fromkeys(event.organization_id for event in events))
    rows: Final = await OrganizationRepository(database).charged_with_budgets(ids)
    orgs: Final = {org.organization_id: org for org in rows}
    for event in events:
        try:
            info = _pending_email(event, orgs.get(event.organization_id))
            if info is None or await emailer.budget_alerts(type="max_budget_alert", user_info=info) is not False:
                await queue.acknowledge(deadline, (event.key,))
        except Exception:  # noqa: BLE001  # leave this recipient queued until the lease expires
            verbose_proxy_logger.exception("Could not deliver budget email for organization %s", event.organization_id)


def _pending_email(event: OrganizationThresholdEmail, org: "LiteLLM_OrganizationTable | None") -> CallInfo | None:
    if org is None:
        return None
    recipient: Final = next(
        (
            email
            for email in _recipients(org).get(event.percentage, ())
            if recipient_digest(email) == event.recipient_hash
        ),
        None,
    )
    if recipient is None:
        return None
    return CallInfo(
        event_group=Litellm_EntityType.ORGANIZATION,
        organization_id=org.organization_id,
        organization_alias=org.organization_alias,
        budget_reset_at=event.budget_reset_at,
        spend=event.spend,
        max_budget=event.max_budget,
        max_budget_alert_emails={event.percentage: [recipient]},
    )
