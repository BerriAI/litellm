"""
Domain models for LiteLLM backend.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from litellm._lazy_imports import lazy_names, resolve_lazy_attribute

if TYPE_CHECKING:
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.models.autorouter_session import LiteLLM_AutoRouterSession
    from litellm.models.budget import (
        CUSTOMER_ONLY_BUDGET_FIELDS,
        LiteLLM_BudgetTable,
        LiteLLM_BudgetTableFull,
        LiteLLM_TeamMemberTable,
    )
    from litellm.models.config import LiteLLM_Config
    from litellm.models.credentials import (
        CreateCredentialItem,
        CredentialBase,
        CredentialItem,
    )
    from litellm.models.end_user import LiteLLM_EndUserTable
    from litellm.models.managed_files import (
        LiteLLM_ManagedFileTable,
        LiteLLM_ManagedObjectTable,
        LiteLLM_ManagedVectorStoresTable,
        LiteLLM_ManagedVectorStoreTable,
    )
    from litellm.models.mcp_server import LiteLLM_MCPServerTable
    from litellm.models.model import LiteLLM_ProxyModelTable
    from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
    from litellm.models.organization import LiteLLM_OrganizationTable
    from litellm.models.organization_membership import LiteLLM_OrganizationMembershipTable
    from litellm.models.project import LiteLLM_ProjectTable
    from litellm.models.skills import LiteLLM_SkillsTable
    from litellm.models.spend_logs import LiteLLM_ErrorLogs, LiteLLM_SpendLogs
    from litellm.models.subscription_account import LiteLLM_SubscriptionAccountTable
    from litellm.models.tag import LiteLLM_TagTable
    from litellm.models.team import LiteLLM_TeamTable
    from litellm.models.team_membership import LiteLLM_TeamMembership
    from litellm.models.user import LiteLLM_UserTable
    from litellm.models.verification_token import LiteLLM_VerificationToken

__all__ = [
    "CUSTOMER_ONLY_BUDGET_FIELDS",
    "CreateCredentialItem",
    "CredentialBase",
    "CredentialItem",
    "LiteLLM_AccessGroupTable",
    "LiteLLM_AutoRouterSession",
    "LiteLLM_BudgetTable",
    "LiteLLM_BudgetTableFull",
    "LiteLLM_Config",
    "LiteLLM_EndUserTable",
    "LiteLLM_ErrorLogs",
    "LiteLLM_MCPServerTable",
    "LiteLLM_ManagedFileTable",
    "LiteLLM_ManagedObjectTable",
    "LiteLLM_ManagedVectorStoreTable",
    "LiteLLM_ManagedVectorStoresTable",
    "LiteLLM_ObjectPermissionTable",
    "LiteLLM_OrganizationMembershipTable",
    "LiteLLM_OrganizationTable",
    "LiteLLM_ProjectTable",
    "LiteLLM_ProxyModelTable",
    "LiteLLM_SkillsTable",
    "LiteLLM_SpendLogs",
    "LiteLLM_SubscriptionAccountTable",
    "LiteLLM_TagTable",
    "LiteLLM_TeamMemberTable",
    "LiteLLM_TeamMembership",
    "LiteLLM_TeamTable",
    "LiteLLM_UserTable",
    "LiteLLM_VerificationToken",
]


def __getattr__(name: str) -> object:
    return resolve_lazy_attribute(__name__, name)


def __dir__() -> Sequence[str]:
    return sorted(set(globals()) | lazy_names(__name__))
