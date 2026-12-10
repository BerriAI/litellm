from collections.abc import Iterator, Mapping
from itertools import chain
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.common_utils.budget_alerts import (
    MAX_BUDGET_ALERT_EMAILS,
    organization_reached_threshold,
    parse_threshold_emails,
    recipient_digest,
)
from litellm.repositories.organization_budget_email_repository import (
    BudgetCrossing,
    BudgetEmailTransaction,
    ChargedOrganization,
    ReservedCrossing,
    acknowledge_recipient,
    charged_organizations,
    record_crossings,
    reserve_crossings,
)
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType

if TYPE_CHECKING:
    from prisma.models import LiteLLM_OrganizationTable

    from litellm.proxy.utils import BudgetAlertEmailer, PrismaClient, ProxyLogging


def _crossings(org: ChargedOrganization, charge: float) -> Iterator[BudgetCrossing]:
    try:
        recipients: Final = parse_threshold_emails(org.recipients)
    except ValueError:
        verbose_proxy_logger.warning("Invalid budget email configuration for organization %s", org.organization_id)
        return
    for pct, emails in recipients.items():
        if _crossed_threshold(org.spend, charge, org.max_budget * (int(pct) / 100.0)):
            yield BudgetCrossing(
                organization_id=org.organization_id,
                period=org.budget_reset_at.isoformat() if org.budget_reset_at else "lifetime",
                budget_reset_at=org.budget_reset_at,
                spend=org.spend,
                max_budget=org.max_budget,
                percentage=pct,
                pending=tuple(dict.fromkeys(map(recipient_digest, emails))),
            )


def _crossed_threshold(spend: float, charge: float, threshold: float) -> bool:
    return organization_reached_threshold(spend, threshold) and not organization_reached_threshold(
        spend - charge, threshold
    )


async def record_organization_budget_alerts(
    tx: BudgetEmailTransaction, charges: Mapping[str, float], logging: "ProxyLogging"
) -> None:
    if "email" not in (logging.alerting or ()) or logging.email_logging_instance is None:
        return
    charged: Final = tuple(identity for identity, cost in charges.items() if cost > 0)
    orgs: Final = await charged_organizations(tx, charged)
    await record_crossings(
        tx, tuple(chain.from_iterable(_crossings(org, charges[org.organization_id]) for org in orgs))
    )


async def retry_organization_budget_alerts(database: "PrismaClient", logging: "ProxyLogging") -> None:
    emailer: Final = logging.email_logging_instance
    if "email" not in (logging.alerting or ()) or emailer is None:
        return
    async with database.tx() as transaction:
        events: Final = await reserve_crossings(transaction)
    orgs: Final = OrganizationRepository(database)
    for event in events:
        for digest in event.pending:
            try:
                if await _deliver_recipient(event, digest, orgs, emailer):
                    async with database.tx() as ack:
                        await acknowledge_recipient(ack, event, digest)
            except Exception:  # noqa: BLE001  # leave this recipient queued until the lease expires
                verbose_proxy_logger.exception(
                    "Could not deliver budget email for organization %s", event.organization_id
                )


async def _deliver_recipient(
    event: ReservedCrossing, digest: str, orgs: OrganizationRepository, emailer: "BudgetAlertEmailer"
) -> bool:
    org: Final = await orgs.for_email_delivery(event.organization_id)
    info: Final = _pending_email(event, digest, org)
    return info is None or await emailer.budget_alerts(type="max_budget_alert", user_info=info) is not False


def _pending_email(event: ReservedCrossing, digest: str, org: "LiteLLM_OrganizationTable | None") -> CallInfo | None:
    if org is None:
        return None
    metadata: Final = as_str_mapping(org.metadata) or {}
    recipients: Final = parse_threshold_emails(metadata.get(MAX_BUDGET_ALERT_EMAILS))
    recipient: Final = next(
        (email for email in recipients.get(event.percentage, ()) if recipient_digest(email) == digest), None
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
