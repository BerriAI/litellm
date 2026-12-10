from collections.abc import Mapping, Sequence
from math import inf
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.common_utils.budget_alerts import MAX_BUDGET_ALERT_EMAILS, parse_threshold_emails
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType

if TYPE_CHECKING:
    from prisma.models import LiteLLM_OrganizationTable

    from litellm.proxy.utils import PrismaClient, ProxyLogging


async def email_organization_budget_alerts(
    charges: Mapping[str, float] | None, database: "PrismaClient", logging: "ProxyLogging"
) -> None:
    if not charges or "email" not in (logging.alerting or ()):
        return
    if logging.email_logging_instance is None:
        return
    charged: Final = [identity for identity, cost in charges.items() if cost > 0]
    if not charged:
        return
    try:
        failed: Final = await _deliver(charged, database, logging)
        for identity in failed:
            await logging.organization_alert_retries.enqueue(identity)
    except Exception:  # noqa: BLE001  # alert failures must not replay committed spend
        verbose_proxy_logger.exception("Could not queue organization budget emails after committing spend")


async def retry_organization_budget_alerts(database: "PrismaClient", logging: "ProxyLogging") -> None:
    if "email" not in (logging.alerting or ()) or logging.email_logging_instance is None:
        return
    retries: Final = logging.organization_alert_retries
    deadline, ids = await retries.reserve()
    if ids:
        failed: Final = await _deliver(ids, database, logging)
        await retries.acknowledge(deadline, tuple(identity for identity in ids if identity not in failed))


async def _deliver(ids: Sequence[str], database: "PrismaClient", logging: "ProxyLogging") -> frozenset[str]:
    try:
        organizations: Final = await OrganizationRepository(database).charged_with_budgets(ids)
    except Exception:  # noqa: BLE001  # a later retry reloads current budgets and recipients from the writer
        verbose_proxy_logger.exception("Could not load organizations for budget email")
        return frozenset(ids)
    failed: Final[set[str]] = set()  # mutable-ok: aggregate independent delivery failures from this batch
    for org in organizations:
        try:
            if not await _email_thresholds(org, logging):
                failed.add(org.organization_id)
        except Exception:  # noqa: BLE001  # isolate each organization's delivery
            failed.add(org.organization_id)
            verbose_proxy_logger.exception("Could not email budget thresholds for organization %s", org.organization_id)
    return frozenset(failed)


async def _email_thresholds(org: "LiteLLM_OrganizationTable", logging: "ProxyLogging") -> bool:
    budget: Final = org.litellm_budget_table
    if budget is None or budget.max_budget is None or not 0 < budget.max_budget < inf:
        return True
    metadata: Final = as_str_mapping(org.metadata) or {}
    thresholds: Final = parse_threshold_emails(metadata.get(MAX_BUDGET_ALERT_EMAILS))
    emailer: Final = logging.email_logging_instance
    if not thresholds or emailer is None:
        return True
    result: Final = await emailer.budget_alerts(
        type="max_budget_alert",
        user_info=CallInfo(
            event_group=Litellm_EntityType.ORGANIZATION,
            organization_id=org.organization_id,
            organization_alias=org.organization_alias,
            budget_reset_at=budget.budget_reset_at,
            spend=org.spend,
            max_budget=budget.max_budget,
            max_budget_alert_emails={pct: list(emails) for pct, emails in thresholds.items()},
        ),
    )
    return result is not False
