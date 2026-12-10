from collections.abc import Mapping
from math import inf
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.common_utils.budget_alerts import MAX_BUDGET_ALERT_EMAILS, parse_threshold_emails
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient, ProxyLogging


async def email_organization_budget_alerts(
    charges: Mapping[str, float] | None, database: "PrismaClient", logging: "ProxyLogging"
) -> None:
    if not charges or "email" not in (logging.alerting or ()):
        return
    emailer: Final = logging.email_logging_instance
    if emailer is None:
        return
    charged: Final = [identity for identity, cost in charges.items() if cost > 0]
    if not charged:
        return
    try:
        organizations: Final = await OrganizationRepository(database).charged_with_budgets(charged)
    except Exception:  # noqa: BLE001  # alert failures must not replay committed spend
        verbose_proxy_logger.exception("Could not load organization budgets after committing spend")
        return
    for organization in organizations:
        budget = organization.litellm_budget_table
        if budget is None or budget.max_budget is None or not 0 < budget.max_budget < inf:
            continue
        try:
            metadata = as_str_mapping(organization.metadata) or {}
            thresholds = parse_threshold_emails(metadata.get(MAX_BUDGET_ALERT_EMAILS))
            if thresholds:
                await emailer.budget_alerts(
                    type="max_budget_alert",
                    user_info=CallInfo(
                        event_group=Litellm_EntityType.ORGANIZATION,
                        organization_id=organization.organization_id,
                        organization_alias=organization.organization_alias,
                        budget_reset_at=budget.budget_reset_at,
                        spend=organization.spend,
                        max_budget=budget.max_budget,
                        max_budget_alert_emails={pct: list(emails) for pct, emails in thresholds.items()},
                    ),
                )
        except Exception:  # noqa: BLE001  # continue delivering the other organizations' alerts
            verbose_proxy_logger.exception(
                "Could not email budget thresholds for organization %s", organization.organization_id
            )
