import asyncio
from collections.abc import Iterator, Mapping, Sequence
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
from litellm.repositories import transactions as database_transactions
from litellm.repositories.organization_budget_email_repository import (
    BudgetCrossing,
    ChargedOrganization,
    ReservedCrossing,
    charged_organizations,
    clear_pending_recipient,
    record_crossings,
    renew_recipient,
    reserve_crossings,
)
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType

if TYPE_CHECKING:
    from prisma.models import LiteLLM_OrganizationTable

    from litellm.proxy.utils import BudgetAlertEmailer, PrismaClient, ProxyLogging


def _configured_recipients(organization_id: str, raw: object) -> Mapping[str, Sequence[str]]:
    try:
        return parse_threshold_emails(raw)
    except ValueError:
        verbose_proxy_logger.warning("Invalid budget email configuration for organization %s", organization_id)
        return {}


def _crossings(org: ChargedOrganization, charge: float) -> Iterator[BudgetCrossing]:
    recipients: Final = _configured_recipients(org.organization_id, org.recipients)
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
    tx: database_transactions.QueryTransaction, charges: Mapping[str, float], logging: "ProxyLogging"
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
    async with database_transactions.transaction(database) as transaction:
        events: Final = await reserve_crossings(transaction)
    orgs: Final = OrganizationRepository(database)
    for event in events:
        for digest in event.pending:
            try:
                await _deliver_recipient(database, event, digest, orgs, emailer)
            except Exception:  # noqa: BLE001  # leave this recipient queued until the lease expires
                verbose_proxy_logger.exception(
                    "Could not deliver budget email for organization %s", event.organization_id
                )


async def _keep_reserved(database: "PrismaClient", event: ReservedCrossing, digest: str) -> None:
    while True:
        await asyncio.sleep(20)
        try:
            async with database_transactions.transaction(database) as tx:
                if not await renew_recipient(tx, event, digest):
                    return
        except Exception:  # noqa: BLE001  # retry transient database failures before the 60-second lease expires
            verbose_proxy_logger.exception("Could not renew budget email for organization %s", event.organization_id)


async def _deliver_recipient(
    database: "PrismaClient",
    event: ReservedCrossing,
    digest: str,
    orgs: OrganizationRepository,
    emailer: "BudgetAlertEmailer",
) -> None:
    # A later event in the reserved batch may already belong to a different worker.
    async with database_transactions.transaction(database) as tx:
        if not await renew_recipient(tx, event, digest):
            return
    renewal: Final = asyncio.create_task(_keep_reserved(database, event, digest))
    try:
        org: Final = await orgs.for_email_delivery(event.organization_id)
        info: Final = _pending_email(event, digest, org)
        if info is None:
            verbose_proxy_logger.info(
                "Cancelling budget email for organization %s because the recipient is no longer configured",
                event.organization_id,
            )
        elif await emailer.budget_alerts(type="max_budget_alert", user_info=info) is False:
            return
        async with database_transactions.transaction(database) as completed:
            await clear_pending_recipient(completed, event, digest)
    finally:
        renewal.cancel()
        await asyncio.gather(renewal, return_exceptions=True)


def _pending_email(event: ReservedCrossing, digest: str, org: "LiteLLM_OrganizationTable | None") -> CallInfo | None:
    if org is None:
        return None
    metadata: Final = as_str_mapping(org.metadata) or {}
    recipients: Final = _configured_recipients(org.organization_id, metadata.get(MAX_BUDGET_ALERT_EMAILS))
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
