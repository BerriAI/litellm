from abc import ABC, abstractmethod
from typing import Final, Literal

from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType


def uses_dedicated_budget_email(type: str) -> bool:
    return type in ("soft_budget", "soft_budget_crossed", "max_budget_alert")


def uses_generic_budget_email(trigger: str, event: str) -> bool:
    return event == "budget_crossed" or not (uses_dedicated_budget_email(trigger) or uses_dedicated_budget_email(event))


class BaseBudgetAlertType(ABC):
    """Base class for different budget alert types"""

    @abstractmethod
    def get_event_message(self) -> str:
        """Return the event message for this alert type"""

    @abstractmethod
    def get_id(self, user_info: CallInfo) -> str:
        """Return the ID to use for caching/tracking this alert"""


class ProxyBudgetAlert(BaseBudgetAlertType):
    def get_event_message(self) -> str:
        return "Proxy Budget: "

    def get_id(self, user_info: CallInfo) -> str:
        return "default_id"


class SoftBudgetAlert(BaseBudgetAlertType):
    def get_event_message(self) -> str:
        return "Soft Budget Crossed: "

    def get_id(self, user_info: CallInfo) -> str:
        if user_info.event_group == Litellm_EntityType.TEAM:
            return user_info.team_id or "default_id"
        if user_info.event_group == Litellm_EntityType.USER:
            return f"user:{user_info.user_id}" if user_info.user_id else "default_id"
        if user_info.event_group == Litellm_EntityType.TAG:
            return f"tag:{user_info.tag}"
        if user_info.event_group == Litellm_EntityType.MODEL_ACCESS_GROUP:
            return f"model_access_group:{user_info.model_access_group}"
        if user_info.event_group == Litellm_EntityType.PROJECT:
            return f"project:{user_info.project_id}" if user_info.project_id else user_info.token or "default_id"
        return user_info.token or "default_id"


class UserBudgetAlert(BaseBudgetAlertType):
    def get_event_message(self) -> str:
        return "User Budget: "

    def get_id(self, user_info: CallInfo) -> str:
        return user_info.user_id or "default_id"


class TeamBudgetAlert(BaseBudgetAlertType):
    def get_event_message(self) -> str:
        return "Team Budget: "

    def get_id(self, user_info: CallInfo) -> str:
        return user_info.team_id or "default_id"


class OrganizationBudgetAlert(BaseBudgetAlertType):
    def get_event_message(self) -> str:
        return "Organization Budget: "

    def get_id(self, user_info: CallInfo) -> str:
        return user_info.organization_id or "default_id"


class TokenBudgetAlert(BaseBudgetAlertType):
    def get_event_message(self) -> str:
        return "Key Budget: "

    def get_id(self, user_info: CallInfo) -> str:
        if user_info.event_group == Litellm_EntityType.TEAM_MEMBER:
            return f"team_member:{user_info.user_id}:{user_info.team_id}"
        return user_info.token or "default_id"


class ProjectedLimitExceededAlert(BaseBudgetAlertType):
    def get_event_message(self) -> str:
        return "Key Budget: Projected Limit Exceeded"

    def get_id(self, user_info: CallInfo) -> str:
        return user_info.token or "default_id"


class ProjectBudgetAlert(BaseBudgetAlertType):
    def get_event_message(self) -> str:
        return "Project Budget: "

    def get_id(self, user_info: CallInfo) -> str:
        return f"project:{user_info.project_id}" if user_info.project_id else user_info.token or "default_id"


def get_budget_alert_type(
    type: Literal[
        "token_budget",
        "user_budget",
        "soft_budget",
        "max_budget_alert",
        "team_budget",
        "organization_budget",
        "proxy_budget",
        "projected_limit_exceeded",
        "project_budget",
    ],
) -> BaseBudgetAlertType:
    """Factory function to get the appropriate budget alert type class"""

    alert_types: Final = {
        "proxy_budget": ProxyBudgetAlert(),
        "soft_budget": SoftBudgetAlert(),
        "user_budget": UserBudgetAlert(),
        "max_budget_alert": TokenBudgetAlert(),
        "team_budget": TeamBudgetAlert(),
        "organization_budget": OrganizationBudgetAlert(),
        "token_budget": TokenBudgetAlert(),
        "projected_limit_exceeded": ProjectedLimitExceededAlert(),
        "project_budget": ProjectBudgetAlert(),
    }

    if type in alert_types:
        return alert_types[type]
    else:
        return ProxyBudgetAlert()


def get_budget_entity_id(user_info: CallInfo) -> str:
    """Resolve one entity identity for structured delivery, independent of the triggering check."""
    match user_info.event_group:
        case Litellm_EntityType.PROXY:
            return ProxyBudgetAlert().get_id(user_info)
        case Litellm_EntityType.USER:
            return UserBudgetAlert().get_id(user_info)
        case Litellm_EntityType.TEAM:
            return TeamBudgetAlert().get_id(user_info)
        case Litellm_EntityType.ORGANIZATION:
            return OrganizationBudgetAlert().get_id(user_info)
        case Litellm_EntityType.PROJECT:
            return ProjectBudgetAlert().get_id(user_info)
        case Litellm_EntityType.TAG | Litellm_EntityType.MODEL_ACCESS_GROUP:
            return SoftBudgetAlert().get_id(user_info)
        case _:
            return TokenBudgetAlert().get_id(user_info)
