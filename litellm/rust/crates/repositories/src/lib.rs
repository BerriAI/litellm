//! Rust repositories for the objects the proxy reads from Postgres: the auth objects it reads when its auth cache
//! misses, the spend log sums it reseeds cold budget window counters from, and the config, model, credential, UI
//! settings and stored object rows the gateway loads its DB config from. The spend log repository also writes the
//! spend logs and their ledger deliveries, and the gateway request repository adds the daily gateway request counts.
//!
//! Each repository is a folder that owns its queries, the shaping of their rows into what their callers consume,
//! and any memory tier private to that object. Queries are private to their folder, so every read goes through a
//! repository and its `Database::run`. The shared auth cache in front of the auth objects is composed with them
//! in `auth-store`, never here. See README.md for the layout.

macro_rules_attribute::attribute_alias! {
    #[apply(db_row)] =
        #[derive(Clone, Debug, PartialEq, sqlx::FromRow)];
}

mod access_group;
mod adaptive_router_session;
mod adaptive_router_state;
mod agent;
mod agent_identity;
mod agent_revision;
mod alert;
mod app;
mod app_customer_member;
mod app_customer_org;
mod app_group;
mod app_group_customer_org;
mod artifact;
mod artifact_comment;
mod audit_log;
mod auto_router_baseline_observation;
mod auto_router_session;
mod background_interaction_settlement;
mod background_response_creator;
mod background_response_settlement;
mod budget;
mod budget_window_spend;
mod cache_config;
mod chat_ui_conversation;
mod chat_ui_message;
mod claude_code_plugin;
mod claude_code_plugin_download;
mod claude_code_plugin_upload;
mod claude_code_plugin_version;
mod config;
mod config_overrides;
mod credential;
mod cron_job;
mod customer_budget_increase_request;
mod customer_hierarchy;
mod customer_member;
mod customer_organization;
mod customer_team;
mod daily_activity;
mod daily_agent_spend;
mod daily_customer_member_spend;
mod daily_end_user_spend;
mod daily_gateway_failed_requests;
mod daily_guardrail_metrics;
mod daily_guardrail_usage_units;
mod daily_model_usage;
mod daily_organization_spend;
mod daily_policy_metrics;
mod daily_request_errors;
mod daily_tag_spend;
mod daily_team_spend;
mod daily_tool_spend;
mod daily_user_spend;
mod database;
mod deleted_team;
mod deleted_verification_token;
mod deprecated_verification_token;
mod discovery;
mod end_user;
mod error_logs;
mod gateway_request;
mod guardrail;
mod health_check;
mod inserted;
mod invitation_link;
mod jwt_key_mapping;
mod key;
mod key_lookup;
mod key_owners;
mod managed_file;
mod managed_file_content;
mod managed_object;
mod managed_vector_store;
mod managed_vector_store_index;
mod managed_vector_stores;
mod mcp_server;
mod mcp_server_oauth_client;
mod mcp_toolset;
mod mcp_user_credentials;
mod mcp_user_env_vars;
mod memory;
mod model;
mod model_access_group;
mod model_access_group_budget;
mod object_permission;
mod organization;
mod organization_budget_email;
mod organization_membership;
mod performance_alert_state;
mod policy;
mod policy_attachment;
mod project;
mod prompt;
mod provider_daily_billed_spend;
mod proxy_model;
mod proxy_worker_heartbeat;
mod raw_json;
mod retention;
mod retired_agent;
mod retired_agent_identity;
mod role;
mod role_assignment;
mod scheduled_job_run;
mod search_tools;
mod shadow_eval_attempt;
mod shadow_eval_funnel;
mod shadow_eval_job;
mod skill_submission;
mod skills;
mod spend_log;
mod spend_log_delivery;
mod spend_log_guardrail_index;
mod spend_log_tool_index;
mod sso_config;
mod sso_identity_assertion;
mod stored_objects;
mod stored_secret;
mod subscription_account;
mod tag;
mod team;
mod team_membership;
mod telemetry_report;
#[cfg(test)]
mod test_support;
mod tool;
mod ui_settings;
mod user;
mod user_notifications;
mod user_provider_credentials;
mod utc_timestamp;
mod verified_subject;
mod workflow;

pub use access_group::{AccessGroup, AccessGroupRepository};
pub use adaptive_router_session::AdaptiveRouterSessionRepository;
pub use adaptive_router_state::AdaptiveRouterStateRepository;
pub use adaptive_router_state::AddSignalsParams;
pub use agent::AgentRepository;
pub use agent_identity::AgentIdentityRepository;
pub use agent_revision::AgentRevisionRepository;
pub use agent_revision::AppendAgentVersionParams;
pub use agent_revision::OwnRecentChangesParams;
pub use agent_revision::ProposeChangeParams;
pub use alert::AlertRepository;
pub use app::AppRepository;
pub use app_customer_member::AppCustomerMemberRepository;
pub use app_customer_org::AppCustomerOrgRepository;
pub use app_group::AppGroupRepository;
pub use app_group_customer_org::AppGroupCustomerOrgRepository;
pub use artifact::ArtifactRepository;
pub use artifact_comment::ArtifactCommentRepository;
pub use audit_log::SearchPageParams;
pub use audit_log::{AuditLogRepository, NewAuditLog};
pub use auto_router_baseline_observation::AutoRouterBaselineObservationRepository;
pub use auto_router_session::AutoRouterSessionRepository;
pub use auto_router_session::BenchmarksParams;
pub use auto_router_session::RecordTurnParams;
pub use auto_router_session::RecordUserTurnParams;
pub use background_interaction_settlement::BackgroundInteractionSettlementRepository;
pub use background_response_creator::BackgroundResponseCreatorRepository;
pub use background_response_settlement::BackgroundResponseSettlementRepository;
pub use budget::ListedBudgetsParams;
pub use budget::{Budget, BudgetRepository};
pub use budget_window_spend::WriteAndReturnWindowParams;
pub use budget_window_spend::WriteWindowParams;
pub use budget_window_spend::{BudgetWindowSpend, BudgetWindowSpendRepository};
pub use cache_config::CacheConfigRepository;
pub use chat_ui_conversation::ChatUiConversationRepository;
pub use chat_ui_conversation::SaveChatParams;
pub use chat_ui_message::ChatUiMessageRepository;
pub use claude_code_plugin::ClaudeCodePluginRepository;
pub use claude_code_plugin_download::ClaudeCodePluginDownloadRepository;
pub use claude_code_plugin_upload::ClaudeCodePluginUploadRepository;
pub use claude_code_plugin_version::ClaudeCodePluginVersionRepository;
pub use config::{ConfigParam, ConfigRepository};
pub use config_overrides::ConfigOverridesRepository;
pub use credential::{Credential, CredentialRepository, StoredCredential};
pub use cron_job::CronJobRepository;
pub use customer_budget_increase_request::CustomerBudgetIncreaseRequestRepository;
pub use customer_hierarchy::{
    CustomerHierarchyRepository, CustomerMemberRow, CustomerOrgRow, CustomerPolicy, CustomerTeamRow,
};
pub use customer_member::CustomerMemberRepository;
pub use customer_organization::CustomerOrganizationRepository;
pub use customer_team::CustomerTeamRepository;
pub use daily_activity::{
    ActivityExport, ActivityExportPage, ActivityPages, ActivityRollup, ActivityScope,
    ActivitySource, DailyActivityRepository,
};
pub use daily_agent_spend::DailyAgentSpendRepository;
pub use daily_customer_member_spend::DailyCustomerMemberSpendRepository;
pub use daily_end_user_spend::DailyEndUserSpendRepository;
pub use daily_gateway_failed_requests::DailyGatewayFailedRequestsRepository;
pub use daily_guardrail_metrics::AddCountsParams;
pub use daily_guardrail_metrics::AddTimedCountsParams;
pub use daily_guardrail_metrics::DailyGuardrailMetricsRepository;
pub use daily_guardrail_usage_units::DailyGuardrailUsageUnitsRepository;
pub use daily_guardrail_usage_units::IncrementGuardrailUsageParams;
pub use daily_model_usage::DailyModelUsageRepository;
pub use daily_model_usage::IncrementModelUsageParams;
pub use daily_organization_spend::DailyOrganizationSpendRepository;
pub use daily_policy_metrics::DailyPolicyMetricsRepository;
pub use daily_request_errors::DailyRequestErrorsRepository;
pub use daily_tag_spend::DailyTagSpendRepository;
pub use daily_tag_spend::MonthlyActiveUsersParams;
pub use daily_tag_spend::WeeklyActiveUsersParams;
pub use daily_team_spend::DailyTeamSpendRepository;
pub use daily_tool_spend::DailyToolSpendRepository;
pub use daily_user_spend::DailyUserSpendRepository;
pub use daily_user_spend::KeysUsingModelParams;
pub use database::{Database, Side, TransactionMode};
pub use deleted_team::DeletedTeamRepository;
pub use deleted_verification_token::DeletedVerificationTokenRepository;
pub use deprecated_verification_token::DeprecatedVerificationTokenRepository;
pub use discovery::{
    DiscoveryCompletion, DiscoveryEdit, DiscoveryPage, DiscoveryRepository, DiscoveryState,
    NewDiscoverySource, ObservedAgent,
};
pub use end_user::{EndUserRecord, EndUserRepository};
pub use error_logs::ErrorLogsRepository;
pub use gateway_request::{GatewayRequestCount, GatewayRequestRepository};
pub use guardrail::GuardrailRepository;
pub use health_check::HealthCheckRepository;
pub use inserted::Inserted;
pub use invitation_link::InvitationLinkRepository;
pub use jwt_key_mapping::{JwtKeyMappingRepository, MappedClaim, NewKeyMapping};
pub use key::{FetchedKey, KeyRepository, KeyView};
pub use key_lookup::CountVisibleAliasesParams;
pub use key_lookup::VisibleAliasesParams;
pub use key_lookup::{KeyLimits, KeyLookupRepository};
pub use key_owners::{KeyOwnerIds, KeyOwners, KeyOwnersRepository};
pub use managed_file::ManagedFileRepository;
pub use managed_file::VisibleFilePageParams;
pub use managed_file_content::ManagedFileContentRepository;
pub use managed_object::AdvanceBatchIfUnchangedParams;
pub use managed_object::LegacyPollingBatchesParams;
pub use managed_object::ManagedObjectRepository;
pub use managed_object::PollingBatchesParams;
pub use managed_object::VisibleBatchPageParams;
pub use managed_vector_store::ManagedVectorStoreRepository;
pub use managed_vector_store::VisibleResourcesParams;
pub use managed_vector_store_index::ManagedVectorStoreIndexRepository;
pub use managed_vector_stores::ManagedVectorStoresRepository;
pub use mcp_server::McpServerRepository;
pub use mcp_server_oauth_client::McpServerOauthClientRepository;
pub use mcp_toolset::McpToolsetRepository;
pub use mcp_user_credentials::McpUserCredentialsRepository;
pub use mcp_user_env_vars::McpUserEnvVarsRepository;
pub use memory::CountLegacyParams;
pub use memory::InsertFactParams;
pub use memory::LegacyPageParams;
pub use memory::MemoryRepository;
pub use memory::RemoveFactParams;
pub use memory::SearchFactsParams;
pub use memory::UpdateFactParams;
pub use memory::VisibleFactParams;
pub use model::ModelRepository;
pub use model_access_group::{ModelAccessGroupBudget, ModelAccessGroupRepository};
pub use model_access_group_budget::ModelAccessGroupBudgetRepository;
pub use object_permission::{ObjectPermission, ObjectPermissionRepository};
pub use organization::{Organization, OrganizationRepository};
pub use organization_budget_email::OrganizationBudgetEmailRepository;
pub use organization_membership::OrganizationMembershipRepository;
pub use performance_alert_state::AdvanceSweepParams;
pub use performance_alert_state::PerformanceAlertStateRepository;
pub use policy::PolicyRepository;
pub use policy_attachment::PolicyAttachmentRepository;
pub use project::{Project, ProjectRepository};
pub use prompt::PromptRepository;
pub use provider_daily_billed_spend::ProviderDailyBilledSpendRepository;
pub use proxy_model::RoutersClaimingCapabilityParams;
pub use proxy_model::SearchedModelsParams;
pub use proxy_model::{NewProxyModel, ProxyModel, ProxyModelRepository};
pub use proxy_worker_heartbeat::ProxyWorkerHeartbeatRepository;
pub use raw_json::RawJson;
pub use retention::{PartitionInfo, RetentionCutoff, RetentionRepository, StorageTotals};
pub use retired_agent::RetiredAgentRepository;
pub use retired_agent_identity::RetiredAgentIdentityRepository;
pub use role::RoleRepository;
pub use role_assignment::RoleAssignmentRepository;
pub use scheduled_job_run::ScheduledJobRunRepository;
pub use search_tools::SearchToolsRepository;
pub use shadow_eval_attempt::ShadowEvalAttemptRepository;
pub use shadow_eval_funnel::AddFunnelEventsParams;
pub use shadow_eval_funnel::ShadowEvalFunnelRepository;
pub use shadow_eval_job::ShadowEvalJobRepository;
pub use skill_submission::SkillSubmissionRepository;
pub use skills::SkillsRepository;
pub use spend_log::CacheActivityErrorsParams;
pub use spend_log::CacheActivityGroupsParams;
pub use spend_log::CacheKeyAliasOptionsParams;
pub use spend_log::CacheModelOptionsParams;
pub use spend_log::CountFilteredLogsParams;
pub use spend_log::CountSessionLogsParams;
pub use spend_log::DailySummaryParams;
pub use spend_log::FilteredLogsParams;
pub use spend_log::LatencyPerTokenParams;
pub use spend_log::LegacyLogsParams;
pub use spend_log::PayloadByCallParams;
pub use spend_log::PayloadByRequestParams;
pub use spend_log::PromptCachingRequestsParams;
pub use spend_log::RecentIdentitiesParams;
pub use spend_log::ReportForKeyParams;
pub use spend_log::ReportForUserParams;
pub use spend_log::ScanLogSessionsParams;
pub use spend_log::SessionLogsParams;
pub use spend_log::SessionRepresentativesParams;
pub use spend_log::SessionTotalsParams;
pub use spend_log::SlowModelResponsesParams;
pub use spend_log::SpendLogFilters;
pub use spend_log::TagBreakdownParams;
pub use spend_log::TeamSpendByUserParams;
pub use spend_log::ToolCallPageParams;
pub use spend_log::{
    JsonText, SpendLogDelivery, SpendLogOwner, SpendLogRecord, SpendLogRepository, SpendLogWrite,
};
pub use spend_log_delivery::SpendLogDeliveryRepository;
pub use spend_log_guardrail_index::SpendLogGuardrailIndexRepository;
pub use spend_log_tool_index::SpendLogToolIndexRepository;
pub use sso_config::SsoConfigRepository;
pub use sso_identity_assertion::SsoIdentityAssertionRepository;
pub use stored_objects::{StoredObjects, StoredObjectsRepository};
pub use stored_secret::StoredSecretRepository;
pub use subscription_account::SubscriptionAccountRepository;
pub use tag::{Tag, TagRepository};
pub use team::RosterPageParams;
pub use team::{InsertedTeam, NewTeam, Team, TeamRepository, TeamRoster};
pub use team_membership::{
    AddedMember, JoinBudget, MemberAdd, MemberBudget, MemberRemove, NewCappedMemberBudget,
    NewMemberBudget, RefusedRoster, RemovedMember, RosterRole, TeamMembership,
    TeamMembershipRepository,
};
pub use telemetry_report::TelemetryReportRepository;
pub use tool::ToolRepository;
pub use ui_settings::UiSettingsRepository;
pub use user::SortedUserIdsParams;
pub use user::{
    LensPrivacy, NewUserDefaults, OrganizationMembership, Resolution, SignIn, SsoLink, User,
    UserRepository,
};
pub use user_notifications::UserNotificationsRepository;
pub use user_provider_credentials::UserProviderCredentialsRepository;
pub use verified_subject::VerifiedSubjectRepository;
pub use workflow::{WorkflowEvent, WorkflowMessage, WorkflowRepository, WorkflowRun};

#[derive(Clone, Copy)]
pub struct PassthroughPageParams<'a> {
    pub all_owners: bool,
    pub creator: Option<&'a str>,
    pub team: Option<&'a str>,
    pub provider_marker: &'a str,
    pub cursor_time: Option<chrono::DateTime<chrono::Utc>>,
    pub cursor_id: Option<&'a str>,
    pub ascending: bool,
    pub take: i64,
}

#[derive(serde::Deserialize)]
pub struct KeyListFilters {
    pub session_team: String,
    pub user_id: Option<String>,
    pub organization_id: Option<String>,
    pub exclude_team_id: Option<String>,
    pub admin_team_ids: Vec<String>,
    pub member_team_ids: Option<Vec<String>>,
    pub include_created_by_keys: bool,
    pub user_substring: bool,
    pub team_id: Option<String>,
    pub project_id: Option<String>,
    pub access_group_id: Option<String>,
    pub agent_id: Option<String>,
    pub key_hash: Option<String>,
    pub key_alias: Option<String>,
    pub alias_substring: bool,
    pub search: Option<String>,
    pub expires_filter: Option<String>,
    pub status: Option<String>,
    pub checked_at: chrono::DateTime<chrono::Utc>,
}
