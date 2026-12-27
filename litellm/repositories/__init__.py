"""
Repository classes for database operations.
"""

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

from litellm.repositories.access_group_repository import AccessGroupRepository
from litellm.repositories.autorouter_session_repository import AutoRouterSessionRepository
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.config_repository import ConfigRepository
from litellm.repositories.credentials_repository import CredentialsRepository
from litellm.repositories.end_user_repository import EndUserRepository
from litellm.repositories.jwt_key_mapping_repository import JWTKeyMappingRepository
from litellm.repositories.managed_file_repository import ManagedFileRepository
from litellm.repositories.model_repository import ModelRepository
from litellm.repositories.object_permission_repository import (
    ObjectPermissionRepository,
)
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.repositories.prisma_protocols import (
    BatchTable,
    PrismaBatch,
    PrismaRecord,
    ReadOnlyTable,
    SpendLinkedTable,
)
from litellm.repositories.project_repository import ProjectRepository
from litellm.repositories.spend_logs_repository import SpendLogsRepository
from litellm.repositories.table_repositories import (
    AdaptiveRouterSessionRepository,
    AdaptiveRouterStateRepository,
    AgentsRepository,
    AuditLogRepository,
    CacheConfigRepository,
    ClaudeCodePluginRepository,
    ConfigOverridesRepository,
    DailyGuardrailMetricsRepository,
    DailyGuardrailUsageUnitsRepository,
    DailyModelUsageRepository,
    DailyPolicyMetricsRepository,
    DailyTagSpendRepository,
    DailyToolSpendRepository,
    DeletedTeamRepository,
    DeletedVerificationTokenRepository,
    DeprecatedVerificationTokenRepository,
    GuardrailsRepository,
    HealthCheckRepository,
    InvitationLinkRepository,
    ManagedObjectRepository,
    ManagedVectorStoreIndexRepository,
    ManagedVectorStoresRepository,
    MCPServerRepository,
    MCPToolsetRepository,
    MCPUserCredentialsRepository,
    MemoryRepository,
    ModelTableRepository,
    OrganizationMembershipRepository,
    PolicyAttachmentRepository,
    PolicyRepository,
    PrismaTableRepository,
    PromptRepository,
    SearchToolsRepository,
    SkillsRepository,
    SpendLogGuardrailIndexRepository,
    SpendLogToolIndexRepository,
    SSOConfigRepository,
    ToolRepository,
    UISettingsRepository,
    UserNotificationsRepository,
    WorkflowEventRepository,
    WorkflowMessageRepository,
    WorkflowRunRepository,
)
from litellm.repositories.tag_repository import TagRepository
from litellm.repositories.team_membership_repository import TeamMembershipRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.unit_of_work import (
    BudgetCascadeUnitOfWork,
    BudgetWindowWrites,
    KeySpendResetWrites,
    LinkedSpendResetWrites,
    SpendResetUnitOfWork,
    TeamSpendResetWrites,
    UserSpendResetWrites,
    budget_cascade_unit_of_work,
    spend_reset_unit_of_work,
)
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)

if TYPE_CHECKING:
    from . import rows as rows
else:

    def __getattr__(name: str) -> ModuleType:
        if name == "rows":
            return import_module("litellm.repositories.rows")
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AccessGroupRepository",
    "AdaptiveRouterSessionRepository",
    "AdaptiveRouterStateRepository",
    "AgentsRepository",
    "AuditLogRepository",
    "AutoRouterSessionRepository",
    "BatchTable",
    "BudgetCascadeUnitOfWork",
    "BudgetRepository",
    "BudgetWindowWrites",
    "CacheConfigRepository",
    "ClaudeCodePluginRepository",
    "ConfigOverridesRepository",
    "ConfigRepository",
    "CredentialsRepository",
    "DailyGuardrailMetricsRepository",
    "DailyGuardrailUsageUnitsRepository",
    "DailyModelUsageRepository",
    "DailyPolicyMetricsRepository",
    "DailyTagSpendRepository",
    "DailyToolSpendRepository",
    "DeletedTeamRepository",
    "DeletedVerificationTokenRepository",
    "DeprecatedVerificationTokenRepository",
    "EndUserRepository",
    "GuardrailsRepository",
    "HealthCheckRepository",
    "InvitationLinkRepository",
    "JWTKeyMappingRepository",
    "KeySpendResetWrites",
    "LinkedSpendResetWrites",
    "MCPServerRepository",
    "MCPToolsetRepository",
    "MCPUserCredentialsRepository",
    "ManagedFileRepository",
    "ManagedObjectRepository",
    "ManagedVectorStoreIndexRepository",
    "ManagedVectorStoresRepository",
    "MemoryRepository",
    "ModelRepository",
    "ModelTableRepository",
    "ObjectPermissionRepository",
    "OrganizationMembershipRepository",
    "OrganizationRepository",
    "PolicyAttachmentRepository",
    "PolicyRepository",
    "PrismaBatch",
    "PrismaRecord",
    "PrismaTableRepository",
    "ProjectRepository",
    "PromptRepository",
    "ReadOnlyTable",
    "SSOConfigRepository",
    "SearchToolsRepository",
    "SkillsRepository",
    "SpendLinkedTable",
    "SpendLogGuardrailIndexRepository",
    "SpendLogToolIndexRepository",
    "SpendLogsRepository",
    "SpendResetUnitOfWork",
    "TagRepository",
    "TeamMembershipRepository",
    "TeamRepository",
    "TeamSpendResetWrites",
    "ToolRepository",
    "UISettingsRepository",
    "UserNotificationsRepository",
    "UserRepository",
    "UserSpendResetWrites",
    "VerificationTokenRepository",
    "WorkflowEventRepository",
    "WorkflowMessageRepository",
    "WorkflowRunRepository",
    "budget_cascade_unit_of_work",
    "spend_reset_unit_of_work",
]
