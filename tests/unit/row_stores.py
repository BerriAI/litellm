"""Serve endpoint tests from their injected table doubles. Database contract tests use real repositories."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import partial
from inspect import getattr_static
from types import MappingProxyType
from typing import Final
from unittest.mock import Mock

import pytest

from litellm.repositories import rows, rust_database, transactions
from tests.unit import row_transactions


@dataclass(frozen=True, slots=True)
class _Read:
    operation: str
    fields: tuple[str, ...] = ()
    order: tuple[tuple[str, str], ...] = ()
    page: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    settings: bool = False
    membership: bool = False
    distinct: tuple[str, ...] = ()
    single: bool = False
    scim: bool = False
    unblocked: bool = False

    async def answer(
        self,
        client: object,
        table: str,
        *args: object,
        use_writer: bool = False,
        prefer_writer: bool = False,
    ) -> object:
        from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient

        writer: Final = rust_database.read_from_writer(use_writer)
        database: Final = client.writer_db if writer and hasattr(client, "writer_db") else client.db
        selected: Final = WriterPinnedClient(database).db if prefer_writer and not writer else database
        values: Final = iter(("ui_settings",) if self.settings else args)
        where: dict[str, object] = {}
        if self.scim:
            column, criterion = next(values), next(values)
            if column == "username":
                where["OR"] = [{"user_email": criterion}, {"user_id": criterion}]
            elif column in ("id", "email"):
                where[f"user_{column}"] = criterion
        if self.unblocked:
            where["OR"] = [{"blocked": False}, {"blocked": None}]
        for expression in self.fields:
            field, _, operator = expression.removesuffix("?").removesuffix(".null").partition(".")
            value: Final = None if expression.endswith(".null") else next(values)
            if expression.endswith("?") and value is None:
                continue
            if expression == "user_id.in?" and isinstance(value, tuple):
                where[field] = {"in": list(value)}
                continue
            if expression == "organization_id.in?" and isinstance(value, tuple) and len(value) == 1:
                where[field] = value[0]
                continue
            if operator == "icontains":
                where[field] = {"contains": value, "mode": "insensitive"}
                continue
            earlier: Final = where.get(field)
            operands: Final = earlier if isinstance(earlier, dict) else {}
            where[field] = {**operands, operator: value} if operator else value
        first: Final = self.fields[0].split(".")[0] if self.membership else None
        filters: Final = (
            {"AND": ({key: value for key, value in where.items() if key != first}, {first: where[first]})}
            if first is not None
            else {"_".join(where): where}
            if self.operation == "find_unique" and len(where) > 1
            else where
        )
        options: Final = {
            **({"where": filters} if filters or self.scim or self.fields else {}),
            **({"include": dict.fromkeys(self.include, True)} if self.include else {}),
            **(
                {"order": dict(self.order) if len(self.order) == 1 else tuple({k: v} for k, v in self.order)}
                if self.order
                else {}
            ),
            **({"take": 1} if self.single else {}),
            **({"distinct": list(self.distinct)} if self.distinct else {}),
            **dict(zip(self.page, values, strict=True)),
        }
        answer: Final = await getattr(getattr(selected, table), self.operation)(**options)
        if self.settings:
            return answer.ui_settings if answer else None
        return answer


@dataclass(frozen=True, slots=True)
class _Table:
    client: object
    table: str
    methods: Mapping[str, _Read]

    def __getattr__(self, name: str) -> Callable[..., Awaitable[object]]:
        from tests.unit.row_changes import WRITES

        action: Final = self.methods.get(name) or WRITES.get((self.table, name))
        if action is None or name == "association":
            return partial(row_transactions.answer, self.client, self.table, name)
        return partial(action.answer, self.client, self.table)


_STORES: Final = MappingProxyType(
    {
        "DailyActivityRowsRepository": ("daily_activity", MappingProxyType({})),
        "StoredSecretRowsRepository": ("litellm_storedsecret", MappingProxyType({})),
        "DailyToolSpendRowsRepository": ("litellm_dailytoolspend", MappingProxyType({})),
        "ShadowEvalFunnelRowsRepository": ("litellm_shadowevalfunnel", MappingProxyType({})),
        "GatewayRequestRowsRepository": ("litellm_dailygatewayrequests", MappingProxyType({})),
        "AdaptiveRouterSessionRowsRepository": ("litellm_adaptiveroutersession", MappingProxyType({})),
        "ManagedVectorStoreRowsRepository": (
            "litellm_managedvectorstoretable",
            MappingProxyType(
                {
                    "first_record_by_unified_resource_id": _Read("find_first", ("unified_resource_id",)),
                }
            ),
        ),
        "ErrorLogsRowsRepository": ("litellm_errorlogs", MappingProxyType({})),
        "ArtifactCommentRowsRepository": ("litellm_artifactcommenttable", MappingProxyType({})),
        "DailyModelUsageRowsRepository": ("litellm_dailymodelusage", MappingProxyType({})),
        "OrganizationBudgetEmailRowsRepository": ("litellm_organizationbudgetemail", MappingProxyType({})),
        "CronJobRowsRepository": ("litellm_cronjob", MappingProxyType({})),
        "DailyTagSpendRowsRepository": ("litellm_dailytagspend", MappingProxyType({})),
        "DailyAgentSpendRowsRepository": ("litellm_dailyagentspend", MappingProxyType({})),
        "DailyOrganizationSpendRowsRepository": ("litellm_dailyorganizationspend", MappingProxyType({})),
        "DailyUserSpendRowsRepository": ("litellm_dailyuserspend", MappingProxyType({})),
        "DailyCustomerMemberSpendRowsRepository": ("litellm_dailycustomermemberspend", MappingProxyType({})),
        "AutoRouterBaselineObservationRowsRepository": ("litellm_autorouterbaselineobservation", MappingProxyType({})),
        "BackgroundInteractionSettlementRowsRepository": (
            "litellm_backgroundinteractionsettlement",
            MappingProxyType({}),
        ),
        "BackgroundResponseSettlementRowsRepository": ("litellm_backgroundresponsesettlement", MappingProxyType({})),
        "BackgroundResponseCreatorRowsRepository": ("litellm_backgroundresponsecreator", MappingProxyType({})),
        "MemoryRowsRepository": ("litellm_memorytable", MappingProxyType({})),
        "PerformanceAlertStateRowsRepository": ("litellm_performancealertstate", MappingProxyType({})),
        "ChatUiMessageRowsRepository": ("litellm_chatuimessage", MappingProxyType({})),
        "SpendLogGuardrailIndexRowsRepository": ("litellm_spendlogguardrailindex", MappingProxyType({})),
        "DailyGuardrailUsageUnitsRowsRepository": ("litellm_dailyguardrailusageunits", MappingProxyType({})),
        "DailyPolicyMetricsRowsRepository": ("litellm_dailypolicymetrics", MappingProxyType({})),
        "ClaudeCodePluginUploadRowsRepository": (
            "litellm_claudecodepluginupload",
            MappingProxyType(
                {
                    "record_by_plugin_name": _Read("find_unique", ("plugin_name",)),
                }
            ),
        ),
        "ClaudeCodePluginVersionRowsRepository": (
            "litellm_claudecodepluginversion",
            MappingProxyType(
                {
                    "published_snapshot_count": _Read("count", ("plugin_id",), single=True),
                }
            ),
        ),
        "RoleAssignmentRowsRepository": ("litellm_roleassignment", MappingProxyType({})),
        "RetentionRowsRepository": ("retention", MappingProxyType({})),
        "RoleRowsRepository": ("litellm_role", MappingProxyType({})),
        "ScheduledJobRunRowsRepository": ("litellm_scheduledjobrun", MappingProxyType({})),
        "SpendLogToolIndexRowsRepository": (
            "litellm_spendlogtoolindex",
            MappingProxyType(
                {
                    "tool_usage": _Read(
                        "find_many",
                        ("tool_name", "start_time.gte?", "start_time.lte?"),
                        order=(("start_time", "desc"),),
                        page=("take", "skip"),
                    ),
                    "count_tool_usage": _Read("count", ("tool_name", "start_time.gte?", "start_time.lte?")),
                }
            ),
        ),
        "HealthCheckRowsRepository": (
            "litellm_healthchecktable",
            MappingProxyType(
                {
                    "health_history": _Read(
                        "find_many", ("model_name?", "status?"), order=(("checked_at", "desc"),), page=("take", "skip")
                    ),
                }
            ),
        ),
        "SubscriptionAccountRowsRepository": (
            "litellm_subscriptionaccounttable",
            MappingProxyType(
                {
                    "record_by_subscription_account_id": _Read("find_unique", ("subscription_account_id",)),
                    "records_by_created_at_asc": _Read("find_many", (), order=(("created_at", "asc"),)),
                }
            ),
        ),
        "McpUserEnvVarsRowsRepository": (
            "litellm_mcpuserenvvars",
            MappingProxyType(
                {
                    "records_by_user_id_and_server_id_in": _Read("find_many", ("user_id", "server_id.in")),
                    "records": _Read("find_many", ()),
                    "record_by_user_id_and_server_id": _Read("find_unique", ("user_id", "server_id")),
                }
            ),
        ),
        "ModelAccessGroupBudgetRowsRepository": (
            "litellm_modelaccessgroupbudgettable",
            MappingProxyType(
                {
                    "records_with_budget": _Read("find_many", (), include=("litellm_budget_table",)),
                    "record_by_access_group_name_with_budget": _Read(
                        "find_unique", ("access_group_name",), include=("litellm_budget_table",)
                    ),
                }
            ),
        ),
        "DailyGuardrailMetricsRowsRepository": (
            "litellm_dailyguardrailmetrics",
            MappingProxyType(
                {
                    "first_record_by_guardrail_id": _Read("find_first", ("guardrail_id",)),
                }
            ),
        ),
        "VerifiedSubjectRowsRepository": (
            "litellm_verifiedsubject",
            MappingProxyType(
                {
                    "record_by_issuer_and_tenant_id_and_oid": _Read("find_unique", ("issuer", "tenant_id", "oid")),
                }
            ),
        ),
        "RetiredAgentRowsRepository": (
            "litellm_retiredagent",
            MappingProxyType(
                {
                    "record_by_original_agent_id": _Read("find_unique", ("original_agent_id",)),
                }
            ),
        ),
        "AgentIdentityRowsRepository": (
            "litellm_agentidentity",
            MappingProxyType(
                {
                    "record_by_provider_and_tenant_id_and_workload_principal_id": _Read(
                        "find_unique", ("provider", "tenant_id", "workload_principal_id")
                    ),
                    "record_by_provider_and_tenant_id_and_client_id": _Read(
                        "find_unique", ("provider", "tenant_id", "client_id")
                    ),
                }
            ),
        ),
        "RetiredAgentIdentityRowsRepository": (
            "litellm_retiredagentidentity",
            MappingProxyType(
                {
                    "record_by_provider_and_tenant_id_and_client_id": _Read(
                        "find_unique", ("provider", "tenant_id", "client_id")
                    ),
                }
            ),
        ),
        "SpendLogDeliveryRowsRepository": ("litellm_spendlogdelivery", MappingProxyType({})),
        "SkillSubmissionRowsRepository": (
            "litellm_skillsubmission",
            MappingProxyType(
                {
                    "owned_submission": _Read("find_first", ("id", "submitted_by?")),
                    "record_by_id": _Read("find_unique", ("id",)),
                }
            ),
        ),
        "DailyGatewayFailedRequestsRowsRepository": ("litellm_dailygatewayfailedrequests", MappingProxyType({})),
        "TelemetryReportRowsRepository": ("litellm_telemetryreport", MappingProxyType({})),
        "ProviderDailyBilledSpendRowsRepository": ("litellm_providerdailybilledspend", MappingProxyType({})),
        "DailyRequestErrorsRowsRepository": ("litellm_dailyrequesterrors", MappingProxyType({})),
        "ProxyWorkerHeartbeatRowsRepository": ("litellm_proxyworkerheartbeat", MappingProxyType({})),
        "DailyEndUserSpendRowsRepository": ("litellm_dailyenduserspend", MappingProxyType({})),
        "ChatUiConversationRowsRepository": ("litellm_chatuiconversation", MappingProxyType({})),
        "AgentRevisionRowsRepository": ("litellm_agentrevision", MappingProxyType({})),
        "CustomerBudgetIncreaseRequestRowsRepository": (
            "litellm_customerbudgetincreaserequest",
            MappingProxyType(
                {
                    "record_by_request_id": _Read("find_unique", ("request_id",)),
                }
            ),
        ),
        "AppGroupCustomerOrgRowsRepository": (
            "litellm_appgroupcustomerorgtable",
            MappingProxyType(
                {
                    "record_by_app_group_id_and_customer_org_id": _Read(
                        "find_unique", ("app_group_id", "customer_org_id")
                    ),
                    "page": _Read(
                        "find_many", ("app_group_id",), order=(("customer_org_id", "asc"),), page=("skip", "take")
                    ),
                    "association": _Read("find_unique", ("app_group_id", "customer_org_id")),
                }
            ),
        ),
        "AppCustomerMemberRowsRepository": (
            "litellm_appcustomermembertable",
            MappingProxyType(
                {
                    "record_by_app_id_and_customer_member_id": _Read("find_unique", ("app_id", "customer_member_id")),
                    "association": _Read("find_unique", ("app_id", "customer_member_id")),
                }
            ),
        ),
        "AppCustomerOrgRowsRepository": (
            "litellm_appcustomerorgtable",
            MappingProxyType(
                {
                    "record_by_app_id_and_customer_org_id": _Read("find_unique", ("app_id", "customer_org_id")),
                    "association": _Read("find_unique", ("app_id", "customer_org_id")),
                }
            ),
        ),
        "BudgetWindowSpendRowsRepository": (
            "litellm_budgetwindowspend",
            MappingProxyType(
                {
                    "records_by_entity_id_in_and_entity_type": _Read("find_many", ("entity_id.in", "entity_type")),
                }
            ),
        ),
        "CustomerTeamRowsRepository": (
            "litellm_customerteamtable",
            MappingProxyType(
                {
                    "budget_alert_details": _Read(
                        "find_unique", ("customer_team_id",), include=("budget", "budget_override", "parent_org")
                    ),
                    "record_by_customer_team_id_with_budget": _Read(
                        "find_unique", ("customer_team_id",), include=("budget",)
                    ),
                    "records_by_customer_team_id_in": _Read("find_many", ("customer_team_id.in",)),
                    "records_by_parent_org_id_take": _Read("find_many", ("parent_org_id",), page=("take",)),
                    "count_records_by_parent_org_id": _Read("count", ("parent_org_id",)),
                    "records_by_customer_team_id_in_with_budgets": _Read(
                        "find_many", ("customer_team_id.in",), include=("budget", "budget_override")
                    ),
                    "record_by_customer_team_id_with_budget_and_budget_override": _Read(
                        "find_unique", ("customer_team_id",), include=("budget", "budget_override")
                    ),
                    "record_by_customer_team_id": _Read("find_unique", ("customer_team_id",)),
                }
            ),
        ),
        "AccessGroupRowsRepository": (
            "litellm_accessgrouptable",
            MappingProxyType(
                {
                    "record_by_access_group_id": _Read("find_unique", ("access_group_id",)),
                    "record_by_access_group_name": _Read("find_unique", ("access_group_name",)),
                    "records_by_access_group_id_in": _Read("find_many", ("access_group_id.in",)),
                    "records_by_created_at_desc": _Read("find_many", order=(("created_at", "desc"),)),
                }
            ),
        ),
        "AdaptiveRouterStateRowsRepository": (
            "litellm_adaptiverouterstate",
            MappingProxyType(
                {
                    "records_by_router_name": _Read("find_many", ("router_name",)),
                }
            ),
        ),
        "AgentRowsRepository": (
            "litellm_agentstable",
            MappingProxyType(
                {
                    "agents_for_access_groups": _Read("find_many", ("agent_access_groups.hasSome",)),
                    "record_by_agent_name_with_object_permission_and_identity": _Read(
                        "find_unique", ("agent_name",), include=("object_permission", "identity")
                    ),
                    "record_by_agent_id": _Read("find_unique", ("agent_id",)),
                    "record_by_agent_id_with_identity": _Read("find_unique", ("agent_id",), include=("identity",)),
                    "record_by_agent_id_with_object_permission_and_identity": _Read(
                        "find_unique", ("agent_id",), include=("object_permission", "identity")
                    ),
                    "records": _Read("find_many"),
                    "records_by_agent_id_in": _Read("find_many", ("agent_id.in",)),
                    "records_by_created_by": _Read("find_many", ("created_by",)),
                    "records_with_object_permission_and_identity_by_created_at_desc": _Read(
                        "find_many", order=(("created_at", "desc"),), include=("object_permission", "identity")
                    ),
                }
            ),
        ),
        "AlertRowsRepository": (
            "litellm_alert",
            MappingProxyType(
                {
                    "record_by_detection_key": _Read("find_unique", ("detection_key",)),
                    "record_by_id": _Read("find_unique", ("id",)),
                }
            ),
        ),
        "AppGroupRowsRepository": (
            "litellm_appgrouptable",
            MappingProxyType(
                {
                    "page": _Read("find_many", (), order=(("app_group_id", "asc"),), page=("skip", "take")),
                    "record_by_name": _Read("find_unique", ("name",)),
                    "record_by_app_group_id": _Read("find_unique", ("app_group_id",)),
                }
            ),
        ),
        "AppRowsRepository": (
            "litellm_apptable",
            MappingProxyType(
                {
                    "records_by_app_group_id": _Read("find_many", ("app_group_id",)),
                    "record_by_app_id": _Read("find_unique", ("app_id",)),
                }
            ),
        ),
        "ArtifactRowsRepository": (
            "litellm_artifacttable",
            MappingProxyType(
                {
                    "record_by_artifact_id": _Read("find_unique", ("artifact_id",)),
                    "count_records_by_user_id": _Read("count", ("user_id",)),
                }
            ),
        ),
        "AuditLogRowsRepository": (
            "litellm_auditlog",
            MappingProxyType(
                {
                    "record_by_id": _Read("find_unique", ("id",)),
                }
            ),
        ),
        "AutoRouterSessionRowsRepository": (
            "litellm_autoroutersession",
            MappingProxyType(
                {
                    "first_record_by_api_key_and_session_id_by_last_turn_at_desc": _Read(
                        "find_first", ("api_key", "session_id"), order=(("last_turn_at", "desc"),)
                    ),
                }
            ),
        ),
        "BudgetRowsRepository": (
            "litellm_budgettable",
            MappingProxyType(
                {
                    "first_record_by_budget_id": _Read("find_first", ("budget_id",)),
                    "record_by_budget_id": _Read("find_unique", ("budget_id",)),
                    "records": _Read("find_many"),
                    "records_by_budget_id_in": _Read("find_many", ("budget_id.in",)),
                }
            ),
        ),
        "CacheConfigRowsRepository": (
            "litellm_cacheconfig",
            MappingProxyType(
                {
                    "record_by_id": _Read("find_unique", ("id",)),
                }
            ),
        ),
        "ClaudeCodePluginDownloadRowsRepository": (
            "litellm_claudecodeplugindownload",
            MappingProxyType(
                {
                    "download_history": _Read(
                        "find_many", ("plugin_id", "id.lt?"), order=(("id", "desc"),), page=("take",)
                    ),
                    "count_records_by_plugin_id": _Read("count", ("plugin_id",)),
                }
            ),
        ),
        "ClaudeCodePluginRowsRepository": (
            "litellm_claudecodeplugintable",
            MappingProxyType(
                {
                    "plugin_metadata": _Read(
                        "find_many", ("enabled?", "name.gt?"), order=(("name", "asc"),), page=("take",)
                    ),
                    "record_by_name": _Read("find_unique", ("name",)),
                    "records_by_enabled": _Read("find_many", ("enabled",)),
                }
            ),
        ),
        "ConfigOverridesRowsRepository": (
            "litellm_configoverrides",
            MappingProxyType(
                {
                    "record_by_config_type": _Read("find_unique", ("config_type",)),
                }
            ),
        ),
        "ConfigRowsRepository": (
            "litellm_config",
            MappingProxyType(
                {
                    "find_many": _Read("find_many", ("param_name.in",)),
                    "first_record_by_param_name": _Read("find_first", ("param_name",)),
                    "record_by_param_name": _Read("find_unique", ("param_name",)),
                    "records": _Read("find_many"),
                }
            ),
        ),
        "CustomerMemberRowsRepository": (
            "litellm_customermembertable",
            MappingProxyType(
                {
                    "budget_alert_details": _Read(
                        "find_unique", ("customer_member_id",), include=("budget", "budget_override", "parent_org")
                    ),
                    "records_by_customer_member_id_in": _Read("find_many", ("customer_member_id.in",)),
                    "count_budgets_in": _Read("count", ("budget_id.in",)),
                    "records_by_budget_id": _Read("find_many", ("budget_id",)),
                    "records_by_parent_org_id_in": _Read("find_many", ("parent_org_id.in",)),
                    "records_by_parent_org_id": _Read("find_many", ("parent_org_id",)),
                    "records_by_parent_team_ids_has": _Read("find_many", ("parent_team_ids.has",)),
                    "count_records_by_budget_id": _Read("count", ("budget_id",)),
                    "count_records_by_parent_team_ids_has": _Read("count", ("parent_team_ids.has",)),
                    "count_records_by_parent_org_id": _Read("count", ("parent_org_id",)),
                    "records_by_customer_member_id_in_with_budgets": _Read(
                        "find_many", ("customer_member_id.in",), include=("budget", "budget_override")
                    ),
                    "record_by_customer_member_id_with_apps": _Read(
                        "find_unique", ("customer_member_id",), include=("apps",)
                    ),
                    "record_by_customer_member_id_with_budget_and_budget_override": _Read(
                        "find_unique", ("customer_member_id",), include=("budget", "budget_override")
                    ),
                    "record_by_customer_member_id": _Read("find_unique", ("customer_member_id",)),
                    "records_by_parent_team_ids_has_some": _Read("find_many", ("parent_team_ids.has_some",)),
                }
            ),
        ),
        "CustomerOrganizationRowsRepository": (
            "litellm_customerorganizationtable",
            MappingProxyType(
                {
                    "records_by_customer_org_id_in": _Read("find_many", ("customer_org_id.in",)),
                    "records_by_budget_id_in": _Read("find_many", ("budget_id.in",)),
                    "records_by_budget_template_ids_has_some": _Read("find_many", ("budget_template_ids.has_some",)),
                    "records_by_alias_take": _Read("find_many", ("alias",), page=("take",)),
                    "count_records": _Read("count", ()),
                    "record_by_customer_org_id_with_apps": _Read(
                        "find_unique", ("customer_org_id",), include=("apps",)
                    ),
                    "record_by_customer_org_id": _Read("find_unique", ("customer_org_id",)),
                    "count_records_by_budget_template_ids_has": _Read("count", ("budget_template_ids.has",)),
                    "record_by_customer_org_id_with_budget": _Read(
                        "find_unique", ("customer_org_id",), include=("budget",)
                    ),
                    "records_by_budget_id": _Read("find_many", ("budget_id",)),
                }
            ),
        ),
        "DailyTeamSpendRowsRepository": (
            "litellm_dailyteamspend",
            MappingProxyType(
                {
                    "records_by_api_key_and_date": _Read("find_many", ("api_key", "date.gte", "date.lte")),
                }
            ),
        ),
        "DeletedTeamRowsRepository": (
            "litellm_deletedteamtable",
            MappingProxyType(
                {
                    "first_record_by_team_id_by_deleted_at_desc": _Read(
                        "find_first", ("team_id",), order=(("deleted_at", "desc"),)
                    ),
                }
            ),
        ),
        "DeletedVerificationTokenRowsRepository": (
            "litellm_deletedverificationtoken",
            MappingProxyType(
                {
                    "records_by_token_in": _Read("find_many", ("token.in",)),
                    "first_record_by_key_id_by_deleted_at_asc": _Read(
                        "find_first", ("key_id",), order=(("deleted_at", "asc"),)
                    ),
                    "first_record_by_token_by_deleted_at_desc": _Read(
                        "find_first", ("token",), order=(("deleted_at", "desc"),)
                    ),
                }
            ),
        ),
        "DeprecatedVerificationTokenRowsRepository": (
            "litellm_deprecatedverificationtoken",
            MappingProxyType(
                {
                    "record_by_token": _Read("find_unique", ("token",)),
                }
            ),
        ),
        "EndUserRowsRepository": (
            "litellm_endusertable",
            MappingProxyType(
                {
                    "first_record_by_user_id_with_budget": _Read(
                        "find_first", ("user_id",), include=("litellm_budget_table",)
                    ),
                    "first_record_by_user_id_with_budget_and_object_permission": _Read(
                        "find_first", ("user_id",), include=("litellm_budget_table", "object_permission")
                    ),
                    "record_by_user_id": _Read("find_unique", ("user_id",)),
                    "records": _Read("find_many"),
                    "records_by_budget_id_in": _Read("find_many", ("budget_id.in",)),
                    "records_by_user_id_in": _Read("find_many", ("user_id.in",)),
                }
            ),
        ),
        "GuardrailRowsRepository": (
            "litellm_guardrailstable",
            MappingProxyType(
                {
                    "first_record_by_guardrail_name_and_status": _Read("find_first", ("guardrail_name", "status")),
                    "records_by_guardrail_name_in_and_status": _Read(
                        "find_many", ("guardrail_name.in", "status"), membership=True
                    ),
                    "record_by_guardrail_id": _Read("find_unique", ("guardrail_id",)),
                    "record_by_guardrail_name": _Read("find_unique", ("guardrail_name",)),
                    "records": _Read("find_many"),
                    "records_by_status_by_created_at_desc": _Read(
                        "find_many", ("status",), order=(("created_at", "desc"),)
                    ),
                }
            ),
        ),
        "InvitationLinkRowsRepository": (
            "litellm_invitationlink",
            MappingProxyType(
                {
                    "first_record_by_user_id_by_created_at_desc": _Read(
                        "find_first", ("user_id",), order=(("created_at", "desc"),)
                    ),
                    "record_by_id": _Read("find_unique", ("id",)),
                    "records_by_user_id_by_created_at_desc": _Read(
                        "find_many", ("user_id",), order=(("created_at", "desc"),)
                    ),
                }
            ),
        ),
        "JwtKeyMappingRowsRepository": (
            "litellm_jwtkeymapping",
            MappingProxyType(
                {
                    "records_by_token_in": _Read("find_many", ("token.in",)),
                    "count_records": _Read("count"),
                    "record_by_id": _Read("find_unique", ("id",)),
                    "records_by_created_at_desc_take_skip": _Read(
                        "find_many", order=(("created_at", "desc"),), page=("take", "skip")
                    ),
                }
            ),
        ),
        "KeyLookupRowsRepository": (
            "litellm_verificationtoken",
            MappingProxyType(
                {
                    "first_record_by_token": _Read("find_first", ("token",)),
                    "unblocked_keys_by_user": _Read("find_many", ("user_id",), unblocked=True),
                    "records_by_user_id_and_team_id": _Read("find_many", ("user_id", "team_id")),
                    "records_by_user_id_and_blocked": _Read("find_many", ("user_id", "blocked")),
                    "app_resource_page": _Read("find_many", (), order=(("token", "asc"),), page=("skip", "take")),
                    "record_by_key_id": _Read("find_unique", ("key_id",)),
                    "record_by_key_id_with_object_permission": _Read(
                        "find_unique", ("key_id",), include=("object_permission",)
                    ),
                    "record_by_token": _Read("find_unique", ("token",)),
                    "record_by_token_with_budget": _Read("find_unique", ("token",), include=("litellm_budget_table",)),
                    "record_by_token_with_object_permission": _Read(
                        "find_unique", ("token",), include=("object_permission",)
                    ),
                    "records_by_agent_id_in": _Read("find_many", ("agent_id.in",)),
                    "records_by_created_at_desc_take": _Read(
                        "find_many", order=(("created_at", "desc"),), page=("take",)
                    ),
                    "records_by_key_alias": _Read("find_many", ("key_alias",)),
                    "records_by_key_alias_in": _Read("find_many", ("key_alias.in",)),
                    "records_by_key_alias_in_with_budget": _Read(
                        "find_many", ("key_alias.in",), include=("litellm_budget_table",)
                    ),
                    "records_by_key_alias_take": _Read("find_many", ("key_alias",), page=("take",)),
                    "records_by_organization_id": _Read("find_many", ("organization_id",)),
                    "records_by_team_id": _Read("find_many", ("team_id",)),
                    "records_by_team_id_and_expires_lt_take": _Read(
                        "find_many", ("team_id", "expires.lt"), page=("take",)
                    ),
                    "records_by_team_id_and_token_in": _Read("find_many", ("team_id", "token.in")),
                    "records_by_team_id_in": _Read("find_many", ("team_id.in",)),
                    "records_by_team_id_in_by_created_at_desc_take": _Read(
                        "find_many", ("team_id.in",), order=(("created_at", "desc"),), page=("take",)
                    ),
                    "records_by_team_id_with_budget_take": _Read(
                        "find_many", ("team_id",), page=("take",), include=("litellm_budget_table",)
                    ),
                    "records_by_token_in": _Read("find_many", ("token.in",)),
                    "records_by_user_id": _Read("find_many", ("user_id",)),
                    "records_by_user_id_with_budget": _Read(
                        "find_many", ("user_id",), include=("litellm_budget_table",)
                    ),
                }
            ),
        ),
        "ManagedFileContentRowsRepository": (
            "litellm_managedfilecontenttable",
            MappingProxyType(
                {
                    "content_by_id": _Read("find_unique", ("id",)),
                }
            ),
        ),
        "ManagedFileRowsRepository": (
            "litellm_managedfiletable",
            MappingProxyType(
                {
                    "records_by_unified_file_id_in": _Read("find_many", ("unified_file_id.in",)),
                    "first_record_by_flat_model_file_ids_has": _Read("find_first", ("flat_model_file_ids.has",)),
                    "first_record_by_unified_file_id": _Read("find_first", ("unified_file_id",)),
                    "records_by_flat_model_file_ids_has": _Read("find_many", ("flat_model_file_ids.has",)),
                    "records_by_flat_model_file_ids_has_by_created_at_asc": _Read(
                        "find_many", ("flat_model_file_ids.has",), order=(("created_at", "asc"),)
                    ),
                }
            ),
        ),
        "ManagedObjectRowsRepository": (
            "litellm_managedobjecttable",
            MappingProxyType(
                {
                    "first_record_by_file_purpose_and_batch_processed": _Read(
                        "find_first", ("file_purpose", "batch_processed")
                    ),
                    "first_record_by_model_object_id": _Read("find_first", ("model_object_id",)),
                    "first_record_by_model_object_id_and_file_purpose": _Read(
                        "find_first", ("model_object_id", "file_purpose")
                    ),
                    "first_record_by_unified_object_id": _Read("find_first", ("unified_object_id",)),
                    "first_record_by_unified_object_id_and_file_purpose": _Read(
                        "find_first", ("unified_object_id", "file_purpose")
                    ),
                    "record_by_model_object_id": _Read("find_unique", ("model_object_id",)),
                    "records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take": _Read(
                        "find_many",
                        ("file_purpose", "batch_processed", "status.not_in"),
                        order=(("created_at", "desc"),),
                        page=("take",),
                    ),
                    "records_by_file_purpose_and_created_by_in": _Read("find_many", ("file_purpose", "created_by.in")),
                    "records_by_status_in_and_file_purpose_by_created_at_asc_take": _Read(
                        "find_many", ("status.in", "file_purpose"), order=(("created_at", "asc"),), page=("take",)
                    ),
                }
            ),
        ),
        "ManagedVectorStoreIndexRowsRepository": (
            "litellm_managedvectorstoreindextable",
            MappingProxyType(
                {
                    "record_by_index_name": _Read("find_unique", ("index_name",)),
                    "records": _Read("find_many"),
                    "records_by_created_at_desc": _Read("find_many", order=(("created_at", "desc"),)),
                }
            ),
        ),
        "ManagedVectorStoresRowsRepository": (
            "litellm_managedvectorstorestable",
            MappingProxyType(
                {
                    "records_by_vector_store_id_in": _Read("find_many", ("vector_store_id.in",)),
                    "record_by_vector_store_id": _Read("find_unique", ("vector_store_id",)),
                    "records_by_created_at_desc": _Read("find_many", order=(("created_at", "desc"),)),
                    "records_by_vector_store_id_in_take": _Read("find_many", ("vector_store_id.in",), page=("take",)),
                    "records_by_vector_store_name_by_created_at_desc": _Read(
                        "find_many", ("vector_store_name",), order=(("created_at", "desc"),)
                    ),
                }
            ),
        ),
        "McpServerOauthClientRowsRepository": (
            "litellm_mcpserveroauthclient",
            MappingProxyType(
                {
                    "records_by_server_id_in": _Read("find_many", ("server_id.in",)),
                    "record_by_server_id": _Read("find_unique", ("server_id",)),
                    "records": _Read("find_many"),
                }
            ),
        ),
        "McpServerRowsRepository": (
            "litellm_mcpservertable",
            MappingProxyType(
                {
                    "first_record_by_auth_type": _Read("find_first", ("auth_type",)),
                    "record_by_server_id": _Read("find_unique", ("server_id",)),
                    "records": _Read("find_many"),
                    "records_by_auth_type_and_oauth2_flow_null": _Read("find_many", ("auth_type", "oauth2_flow.null")),
                    "records_by_server_id_in": _Read("find_many", ("server_id.in",)),
                    "records_by_submitted_at_set_by_submitted_at_desc_take": _Read(
                        "find_many", ("submitted_at.not.null",), order=(("submitted_at", "desc"),), page=("take",)
                    ),
                    "records_by_updated_by_and_auth_type_in": _Read("find_many", ("updated_by", "auth_type.in")),
                }
            ),
        ),
        "McpToolsetRowsRepository": (
            "litellm_mcptoolsettable",
            MappingProxyType(
                {
                    "first_record_by_toolset_name": _Read("find_first", ("toolset_name",)),
                    "record_by_toolset_id": _Read("find_unique", ("toolset_id",)),
                }
            ),
        ),
        "McpUserCredentialsRowsRepository": (
            "litellm_mcpusercredentials",
            MappingProxyType(
                {
                    "records_by_user_id": _Read("find_many", ("user_id",)),
                    "records": _Read("find_many", ()),
                    "record_by_user_id_and_server_id": _Read("find_unique", ("user_id", "server_id")),
                    "records_by_server_id": _Read("find_many", ("server_id",)),
                    "records_by_server_id_in": _Read("find_many", ("server_id.in",)),
                    "records_by_user_id_and_server_id_in": _Read("find_many", ("user_id", "server_id.in")),
                }
            ),
        ),
        "ModelRowsRepository": (
            "litellm_modeltable",
            MappingProxyType(
                {
                    "records_with_team": _Read("find_many", include=("team",)),
                }
            ),
        ),
        "ObjectPermissionRowsRepository": (
            "litellm_objectpermissiontable",
            MappingProxyType(
                {
                    "permissions_for_agents": _Read("find_many", ("agents.has_some",)),
                    "records_by_object_permission_id_in": _Read("find_many", ("object_permission_id.in",)),
                    "record_by_object_permission_id": _Read("find_unique", ("object_permission_id",)),
                    "records": _Read("find_many"),
                    "records_by_blocked_tools_has_with_verification_tokens_and_teams": _Read(
                        "find_many", ("blocked_tools.has",), include=("verification_tokens", "teams")
                    ),
                }
            ),
        ),
        "OrganizationMembershipRowsRepository": (
            "litellm_organizationmembership",
            MappingProxyType(
                {
                    "record_by_user_id_and_organization_id_with_budget": _Read(
                        "find_unique", ("user_id", "organization_id"), include=("litellm_budget_table",)
                    ),
                    "records_by_organization_id_and_user_id_in": _Read("find_many", ("organization_id", "user_id.in")),
                    "record_by_user_id_and_organization_id": _Read("find_unique", ("user_id", "organization_id")),
                    "records_by_user_id": _Read("find_many", ("user_id",)),
                    "records_by_user_id_and_organization_id_and_user_role": _Read(
                        "find_many", ("user_id", "organization_id", "user_role")
                    ),
                    "records_by_user_id_and_user_role": _Read("find_many", ("user_id", "user_role")),
                    "records_by_user_id_in": _Read("find_many", ("user_id.in",)),
                }
            ),
        ),
        "OrganizationRowsRepository": (
            "litellm_organizationtable",
            MappingProxyType(
                {
                    "first_record_by_organization_alias": _Read("find_first", ("organization_alias",)),
                    "organizations_with_members_and_teams": _Read(
                        "find_many",
                        ("organization_id.in?", "organization_alias.icontains?"),
                        include=("litellm_budget_table", "members", "teams"),
                    ),
                    "records": _Read("find_many", ()),
                    "records_by_organization_id_in_with_budget": _Read(
                        "find_many", ("organization_id.in",), include=("litellm_budget_table",)
                    ),
                    "records_by_organization_id_in": _Read("find_many", ("organization_id.in",)),
                    "count_records": _Read("count"),
                    "record_by_organization_id": _Read("find_unique", ("organization_id",)),
                    "record_by_organization_id_with_budget": _Read(
                        "find_unique", ("organization_id",), include=("litellm_budget_table",)
                    ),
                    "record_by_organization_id_with_budget_and_members_and_teams": _Read(
                        "find_unique", ("organization_id",), include=("litellm_budget_table", "members", "teams")
                    ),
                    "records_with_budget_by_created_at_desc_take_skip": _Read(
                        "find_many",
                        order=(("created_at", "desc"),),
                        page=("take", "skip"),
                        include=("litellm_budget_table",),
                    ),
                }
            ),
        ),
        "PolicyAttachmentRowsRepository": (
            "litellm_policyattachmenttable",
            MappingProxyType(
                {
                    "record_by_attachment_id": _Read("find_unique", ("attachment_id",)),
                    "records_by_created_at_desc": _Read("find_many", order=(("created_at", "desc"),)),
                }
            ),
        ),
        "PolicyRowsRepository": (
            "litellm_policytable",
            MappingProxyType(
                {
                    "first_record_by_policy_name_and_version_status": _Read(
                        "find_first", ("policy_name", "version_status")
                    ),
                    "first_record_by_policy_name_by_version_number_desc": _Read(
                        "find_first", ("policy_name",), order=(("version_number", "desc"),)
                    ),
                    "record_by_policy_id": _Read("find_unique", ("policy_id",)),
                    "records": _Read("find_many"),
                    "records_by_policy_name_by_version_number_desc": _Read(
                        "find_many", ("policy_name",), order=(("version_number", "desc"),)
                    ),
                    "records_by_version_status_in_by_created_at_desc": _Read(
                        "find_many", ("version_status.in",), order=(("created_at", "desc"),)
                    ),
                }
            ),
        ),
        "ProjectRowsRepository": (
            "litellm_projecttable",
            MappingProxyType(
                {
                    "first_record_by_project_alias": _Read("find_first", ("project_alias",)),
                    "app_resource_page": _Read("find_many", (), order=(("project_id", "asc"),), page=("skip", "take")),
                    "record_by_project_id": _Read("find_unique", ("project_id",)),
                    "record_by_project_id_with_budget_and_object_permission": _Read(
                        "find_unique", ("project_id",), include=("litellm_budget_table", "object_permission")
                    ),
                    "records_by_team_id": _Read("find_many", ("team_id",)),
                    "records_with_budget_and_object_permission": _Read(
                        "find_many", include=("litellm_budget_table", "object_permission")
                    ),
                }
            ),
        ),
        "PromptRowsRepository": (
            "litellm_prompttable",
            MappingProxyType(
                {
                    "distinct_environments": _Read("find_many", ("prompt_id",), distinct=("environment",)),
                    "versions_for_environment": _Read(
                        "find_many", ("prompt_id", "environment?"), order=(("version", "desc"),)
                    ),
                    "environment_version": _Read(
                        "find_many", ("prompt_id", "environment", "version?"), order=(("version", "desc"),), single=True
                    ),
                    "records": _Read("find_many"),
                    "records_by_prompt_id": _Read("find_many", ("prompt_id",)),
                    "records_by_prompt_id_and_environment": _Read("find_many", ("prompt_id", "environment")),
                }
            ),
        ),
        "ProxyModelRowsRepository": (
            "litellm_proxymodeltable",
            MappingProxyType(
                {
                    "record_by_model_id": _Read("find_unique", ("model_id",)),
                    "records": _Read("find_many"),
                    "records_by_model_id_in": _Read("find_many", ("model_id.in",)),
                    "records_by_model_id_not": _Read("find_many", ("model_id.not",)),
                    "records_by_model_name": _Read("find_many", ("model_name",)),
                    "records_by_model_name_in": _Read("find_many", ("model_name.in",)),
                }
            ),
        ),
        "SearchToolsRowsRepository": (
            "litellm_searchtoolstable",
            MappingProxyType(
                {
                    "record_by_search_tool_id": _Read("find_unique", ("search_tool_id",)),
                    "records": _Read("find_many"),
                    "records_by_created_at_desc": _Read("find_many", order=(("created_at", "desc"),)),
                }
            ),
        ),
        "ShadowEvalAttemptRowsRepository": (
            "litellm_shadowevalattempt",
            MappingProxyType(
                {
                    "first_record_by_job_id_in_and_outcome_by_created_at_desc": _Read(
                        "find_first", ("job_id.in", "outcome"), order=(("created_at", "desc"),)
                    ),
                }
            ),
        ),
        "ShadowEvalJobRowsRepository": (
            "litellm_shadowevaljob",
            MappingProxyType(
                {
                    "records_by_group_id": _Read("find_many", ("group_id",)),
                    "records_by_stopped_at_null_and_ends_at_gt": _Read("find_many", ("stopped_at.null", "ends_at.gt")),
                }
            ),
        ),
        "SkillsRowsRepository": (
            "litellm_skillstable",
            MappingProxyType(
                {
                    "record_by_skill_id": _Read("find_unique", ("skill_id",)),
                }
            ),
        ),
        "SpendLogRowsRepository": (
            "litellm_spendlogs",
            MappingProxyType(
                {
                    "record_by_request_id": _Read("find_unique", ("request_id",)),
                    "records_by_request_id_in": _Read("find_many", ("request_id.in",)),
                    "records_by_start_time_desc": _Read("find_many", order=(("startTime", "desc"),)),
                }
            ),
        ),
        "SsoConfigRowsRepository": (
            "litellm_ssoconfig",
            MappingProxyType(
                {
                    "record_by_id": _Read("find_unique", ("id",)),
                }
            ),
        ),
        "SsoIdentityAssertionRowsRepository": (
            "litellm_ssoidentityassertion",
            MappingProxyType(
                {
                    "record_by_user_id": _Read("find_unique", ("user_id",)),
                    "records": _Read("find_many"),
                }
            ),
        ),
        "TagRowsRepository": (
            "litellm_tagtable",
            MappingProxyType(
                {
                    "record_by_tag_name": _Read("find_unique", ("tag_name",)),
                    "records_by_tag_name_in": _Read("find_many", ("tag_name.in",)),
                    "records_by_tag_name_in_with_budget": _Read(
                        "find_many", ("tag_name.in",), include=("litellm_budget_table",)
                    ),
                }
            ),
        ),
        "TeamMembershipRowsRepository": (
            "litellm_teammembership",
            MappingProxyType(
                {
                    "records_by_user_id_in": _Read("find_many", ("user_id.in",)),
                    "memberships_by_team_and_users": _Read(
                        "find_many", ("team_id.in", "user_id.in?"), include=("litellm_budget_table",)
                    ),
                    "record_by_user_id_and_team_id_with_budget": _Read(
                        "find_unique", ("user_id", "team_id"), include=("litellm_budget_table",)
                    ),
                    "record_by_user_id_and_team_id": _Read("find_unique", ("user_id", "team_id")),
                    "records_by_team_id": _Read("find_many", ("team_id",)),
                    "records_by_team_id_and_budget_id_not_with_budget": _Read(
                        "find_many", ("team_id", "budget_id.not"), include=("litellm_budget_table",)
                    ),
                    "records_by_team_id_in_and_user_id_with_budget": _Read(
                        "find_many", ("team_id.in", "user_id"), include=("litellm_budget_table",)
                    ),
                }
            ),
        ),
        "TeamRowsRepository": (
            "litellm_teamtable",
            MappingProxyType(
                {
                    "record_by_linked_model": _Read("find_unique", ("model_id",)),
                    "count_scim_teams": _Read("count", ("team_alias?",)),
                    "scim_teams": _Read(
                        "find_many",
                        ("team_alias?",),
                        order=(("created_at", "desc"), ("team_id", "asc")),
                        page=("take", "skip"),
                    ),
                    "app_resource_page": _Read("find_many", (), order=(("team_id", "asc"),), page=("skip", "take")),
                    "records_by_organization_id_in": _Read("find_many", ("organization_id.in",)),
                    "count_records": _Read("count"),
                    "first_record_by_team_id": _Read("find_first", ("team_id",)),
                    "record_by_team_id": _Read("find_unique", ("team_id",)),
                    "record_by_team_id_with_model": _Read(
                        "find_unique", ("team_id",), include=("litellm_model_table",)
                    ),
                    "record_by_team_id_with_model_and_object_permission_and_organization": _Read(
                        "find_unique",
                        ("team_id",),
                        include=("litellm_model_table", "object_permission", "litellm_organization_table"),
                    ),
                    "records": _Read("find_many"),
                    "records_by_created_at_desc_take": _Read(
                        "find_many", order=(("created_at", "desc"),), page=("take",)
                    ),
                    "records_by_organization_id_in_with_model": _Read(
                        "find_many", ("organization_id.in",), include=("litellm_model_table",)
                    ),
                    "records_by_team_alias": _Read("find_many", ("team_alias",)),
                    "records_by_team_alias_asc_take_skip": _Read(
                        "find_many", order=(("team_alias", "asc"),), page=("take", "skip")
                    ),
                    "records_by_team_id_in": _Read("find_many", ("team_id.in",)),
                    "records_by_team_id_in_with_model": _Read(
                        "find_many", ("team_id.in",), include=("litellm_model_table",)
                    ),
                    "records_take": _Read("find_many", page=("take",)),
                    "records_with_model": _Read("find_many", include=("litellm_model_table",)),
                }
            ),
        ),
        "ToolRowsRepository": (
            "litellm_tooltable",
            MappingProxyType(
                {
                    "record_by_tool_name": _Read("find_unique", ("tool_name",)),
                    "records": _Read("find_many"),
                    "records_by_tool_name_in": _Read("find_many", ("tool_name.in",)),
                }
            ),
        ),
        "UiSettingsRowsRepository": (
            "litellm_uisettings",
            MappingProxyType(
                {
                    "find": _Read("find_unique", ("id",), settings=True),
                    "record_by_id": _Read("find_unique", ("id",)),
                }
            ),
        ),
        "UserNotificationsRowsRepository": (
            "litellm_usernotifications",
            MappingProxyType(
                {
                    "record_by_request_id": _Read("find_unique", ("request_id",)),
                    "records": _Read("find_many"),
                }
            ),
        ),
        "UserProviderCredentialsRowsRepository": (
            "litellm_userprovidercredentials",
            MappingProxyType(
                {
                    "record_by_user_id_and_credential_name": _Read("find_unique", ("user_id", "credential_name")),
                    "records_by_credential_name_in_and_user_id": _Read(
                        "find_many", ("credential_name.in", "user_id"), membership=True
                    ),
                    "records_by_credential_name": _Read("find_many", ("credential_name",)),
                    "records_by_user_id": _Read("find_many", ("user_id",)),
                }
            ),
        ),
        "UserRowsRepository": (
            "litellm_usertable",
            MappingProxyType(
                {
                    "records_by_organization_id": _Read("find_many", ("organization_id",)),
                    "records_by_teams_has": _Read("find_many", ("teams.has",)),
                    "records_by_user_email": _Read("find_many", ("user_email",)),
                    "record_by_sso_user_id_with_organization_memberships": _Read(
                        "find_unique", ("sso_user_id",), include=("organization_memberships",)
                    ),
                    "record_by_sso_user_id": _Read("find_unique", ("sso_user_id",)),
                    "count_scim_users": _Read("count", (), scim=True),
                    "scim_users": _Read(
                        "find_many",
                        (),
                        scim=True,
                        order=(("created_at", "desc"), ("user_id", "asc")),
                        page=("take", "skip"),
                    ),
                    "records_by_user_id_in_and_user_email": _Read(
                        "find_many", ("user_id.in", "user_email"), membership=True
                    ),
                    "count_records": _Read("count"),
                    "first_record_by_user_email": _Read("find_first", ("user_email",)),
                    "first_record_by_user_id": _Read("find_first", ("user_id",)),
                    "record_by_user_id": _Read("find_unique", ("user_id",)),
                    "record_by_user_id_with_object_permission": _Read(
                        "find_unique", ("user_id",), include=("object_permission",)
                    ),
                    "record_by_user_id_with_organization_memberships": _Read(
                        "find_unique", ("user_id",), include=("organization_memberships",)
                    ),
                    "records_by_created_at_desc": _Read("find_many", order=(("created_at", "desc"),)),
                    "records_by_created_at_desc_take_skip": _Read(
                        "find_many", order=(("created_at", "desc"),), page=("take", "skip")
                    ),
                    "records_by_password_set": _Read("find_many", ("password.not.null",)),
                    "records_by_user_id_in": _Read("find_many", ("user_id.in",)),
                }
            ),
        ),
    }
)


def _table(client: object, table: str, methods: Mapping[str, _Read]) -> _Table:
    if not isinstance(client, Mock) and all(getattr_static(client, name, None) is None for name in ("db", "writer_db")):
        return _Table(row_transactions.DirectClient(client), table, methods)
    return _Table(client, table, methods)


def install_row_stores(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.db import spend_counter_reseed

    monkeypatch.setattr(
        spend_counter_reseed,
        "SpendLogsRepository",
        partial(_table, table="litellm_spendlogs", methods=MappingProxyType({})),
    )
    monkeypatch.setattr(transactions, "transaction", row_transactions.transaction)
    for name, (table, methods) in _STORES.items():
        monkeypatch.setattr(rows, name, partial(_table, table=table, methods=methods))
