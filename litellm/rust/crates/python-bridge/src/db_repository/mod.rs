//! Python handles on the Rust repositories. Each wraps one repository built over a `RustDatabase`'s pools and
//! hands its answers to Python as plain values or JSON text for `model_validate_json`.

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
mod deleted_team;
mod deleted_verification_token;
mod deprecated_verification_token;
mod discovery;
mod end_user;
mod error_logs;
mod gateway_request;
mod guardrail;
mod health_check;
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
mod stored_secret;
mod subscription_account;
mod tag;
mod team;
mod team_membership;
mod telemetry_report;
mod tool;
mod ui_settings;
mod user;
mod user_notifications;
mod user_provider_credentials;
mod verified_subject;
mod workflow;

pub(crate) use access_group::RustAccessGroupRepository;
pub(crate) use adaptive_router_session::RustAdaptiveRouterSessionRepository;
pub(crate) use adaptive_router_state::RustAdaptiveRouterStateRepository;
pub(crate) use agent::RustAgentRepository;
pub(crate) use agent_identity::RustAgentIdentityRepository;
pub(crate) use agent_revision::RustAgentRevisionRepository;
pub(crate) use alert::RustAlertRepository;
pub(crate) use app::RustAppRepository;
pub(crate) use app_customer_member::RustAppCustomerMemberRepository;
pub(crate) use app_customer_org::RustAppCustomerOrgRepository;
pub(crate) use app_group::RustAppGroupRepository;
pub(crate) use app_group_customer_org::RustAppGroupCustomerOrgRepository;
pub(crate) use artifact::RustArtifactRepository;
pub(crate) use artifact_comment::RustArtifactCommentRepository;
pub(crate) use audit_log::RustAuditLogRepository;
pub(crate) use auto_router_baseline_observation::RustAutoRouterBaselineObservationRepository;
pub(crate) use auto_router_session::RustAutoRouterSessionRepository;
pub(crate) use background_interaction_settlement::RustBackgroundInteractionSettlementRepository;
pub(crate) use background_response_creator::RustBackgroundResponseCreatorRepository;
pub(crate) use background_response_settlement::RustBackgroundResponseSettlementRepository;
pub(crate) use budget::RustBudgetRepository;
pub(crate) use budget_window_spend::RustBudgetWindowSpendRepository;
pub(crate) use cache_config::RustCacheConfigRepository;
pub(crate) use chat_ui_conversation::RustChatUiConversationRepository;
pub(crate) use chat_ui_message::RustChatUiMessageRepository;
pub(crate) use claude_code_plugin::RustClaudeCodePluginRepository;
pub(crate) use claude_code_plugin_download::RustClaudeCodePluginDownloadRepository;
pub(crate) use claude_code_plugin_upload::RustClaudeCodePluginUploadRepository;
pub(crate) use claude_code_plugin_version::RustClaudeCodePluginVersionRepository;
pub(crate) use config::RustConfigRepository;
pub(crate) use config_overrides::RustConfigOverridesRepository;
pub(crate) use credential::RustCredentialRepository;
pub(crate) use cron_job::RustCronJobRepository;
pub(crate) use customer_budget_increase_request::RustCustomerBudgetIncreaseRequestRepository;
pub(crate) use customer_hierarchy::RustCustomerHierarchyRepository;
pub(crate) use customer_member::RustCustomerMemberRepository;
pub(crate) use customer_organization::RustCustomerOrganizationRepository;
pub(crate) use customer_team::RustCustomerTeamRepository;
pub(crate) use daily_activity::RustDailyActivityRepository;
pub(crate) use daily_agent_spend::RustDailyAgentSpendRepository;
pub(crate) use daily_customer_member_spend::RustDailyCustomerMemberSpendRepository;
pub(crate) use daily_end_user_spend::RustDailyEndUserSpendRepository;
pub(crate) use daily_gateway_failed_requests::RustDailyGatewayFailedRequestsRepository;
pub(crate) use daily_guardrail_metrics::RustDailyGuardrailMetricsRepository;
pub(crate) use daily_guardrail_usage_units::RustDailyGuardrailUsageUnitsRepository;
pub(crate) use daily_model_usage::RustDailyModelUsageRepository;
pub(crate) use daily_organization_spend::RustDailyOrganizationSpendRepository;
pub(crate) use daily_policy_metrics::RustDailyPolicyMetricsRepository;
pub(crate) use daily_request_errors::RustDailyRequestErrorsRepository;
pub(crate) use daily_tag_spend::RustDailyTagSpendRepository;
pub(crate) use daily_team_spend::RustDailyTeamSpendRepository;
pub(crate) use daily_tool_spend::RustDailyToolSpendRepository;
pub(crate) use daily_user_spend::RustDailyUserSpendRepository;
pub(crate) use deleted_team::RustDeletedTeamRepository;
pub(crate) use deleted_verification_token::RustDeletedVerificationTokenRepository;
pub(crate) use deprecated_verification_token::RustDeprecatedVerificationTokenRepository;
pub(crate) use discovery::RustDiscoveryRepository;
pub(crate) use end_user::RustEndUserRepository;
pub(crate) use error_logs::RustErrorLogsRepository;
pub(crate) use gateway_request::RustGatewayRequestRepository;
pub(crate) use guardrail::RustGuardrailRepository;
pub(crate) use health_check::RustHealthCheckRepository;
pub(crate) use invitation_link::RustInvitationLinkRepository;
pub(crate) use jwt_key_mapping::RustJwtKeyMappingRepository;
pub(crate) use key::RustKeyRepository;
pub(crate) use key_lookup::RustKeyLookupRepository;
pub(crate) use key_owners::RustKeyOwnersRepository;
pub(crate) use managed_file::RustManagedFileRepository;
pub(crate) use managed_file_content::RustManagedFileContentRepository;
pub(crate) use managed_object::RustManagedObjectRepository;
pub(crate) use managed_vector_store::RustManagedVectorStoreRepository;
pub(crate) use managed_vector_store_index::RustManagedVectorStoreIndexRepository;
pub(crate) use managed_vector_stores::RustManagedVectorStoresRepository;
pub(crate) use mcp_server::RustMcpServerRepository;
pub(crate) use mcp_server_oauth_client::RustMcpServerOauthClientRepository;
pub(crate) use mcp_toolset::RustMcpToolsetRepository;
pub(crate) use mcp_user_credentials::RustMcpUserCredentialsRepository;
pub(crate) use mcp_user_env_vars::RustMcpUserEnvVarsRepository;
pub(crate) use memory::RustMemoryRepository;
pub(crate) use model::RustModelRepository;
pub(crate) use model_access_group::RustModelAccessGroupRepository;
pub(crate) use model_access_group_budget::RustModelAccessGroupBudgetRepository;
pub(crate) use object_permission::RustObjectPermissionRepository;
pub(crate) use organization::RustOrganizationRepository;
pub(crate) use organization_budget_email::RustOrganizationBudgetEmailRepository;
pub(crate) use organization_membership::RustOrganizationMembershipRepository;
pub(crate) use performance_alert_state::RustPerformanceAlertStateRepository;
pub(crate) use policy::RustPolicyRepository;
pub(crate) use policy_attachment::RustPolicyAttachmentRepository;
pub(crate) use project::RustProjectRepository;
pub(crate) use prompt::RustPromptRepository;
pub(crate) use provider_daily_billed_spend::RustProviderDailyBilledSpendRepository;
pub(crate) use proxy_model::RustProxyModelRepository;
pub(crate) use proxy_worker_heartbeat::RustProxyWorkerHeartbeatRepository;
pub(crate) use retention::RustRetentionRepository;
pub(crate) use retired_agent::RustRetiredAgentRepository;
pub(crate) use retired_agent_identity::RustRetiredAgentIdentityRepository;
pub(crate) use role::RustRoleRepository;
pub(crate) use role_assignment::RustRoleAssignmentRepository;
pub(crate) use scheduled_job_run::RustScheduledJobRunRepository;
pub(crate) use search_tools::RustSearchToolsRepository;
pub(crate) use shadow_eval_attempt::RustShadowEvalAttemptRepository;
pub(crate) use shadow_eval_funnel::RustShadowEvalFunnelRepository;
pub(crate) use shadow_eval_job::RustShadowEvalJobRepository;
pub(crate) use skill_submission::RustSkillSubmissionRepository;
pub(crate) use skills::RustSkillsRepository;
pub(crate) use spend_log::RustSpendLogRepository;
pub(crate) use spend_log_delivery::RustSpendLogDeliveryRepository;
pub(crate) use spend_log_guardrail_index::RustSpendLogGuardrailIndexRepository;
pub(crate) use spend_log_tool_index::RustSpendLogToolIndexRepository;
pub(crate) use sso_config::RustSsoConfigRepository;
pub(crate) use sso_identity_assertion::RustSsoIdentityAssertionRepository;
pub(crate) use stored_secret::RustStoredSecretRepository;
pub(crate) use subscription_account::RustSubscriptionAccountRepository;
pub(crate) use tag::RustTagRepository;
pub(crate) use team::RustTeamRepository;
pub(crate) use team_membership::RustTeamMembershipRepository;
pub(crate) use telemetry_report::RustTelemetryReportRepository;
pub(crate) use tool::RustToolRepository;
pub(crate) use ui_settings::RustUiSettingsRepository;
pub(crate) use user::RustUserRepository;
pub(crate) use user_notifications::RustUserNotificationsRepository;
pub(crate) use user_provider_credentials::RustUserProviderCredentialsRepository;
pub(crate) use verified_subject::RustVerifiedSubjectRepository;
fn record_json(row: litellm_repositories::RawJson) -> String {
    Box::<str>::from(row.0).into_string()
}

pub(crate) use workflow::RustWorkflowRepository;

fn json<T: serde::Serialize>(value: Option<&T>) -> pyo3::PyResult<Option<String>> {
    value.map(litellm_host_python::json_dumps).transpose()
}

/// `(created, row)`: whether this call wrote the row, then the row now stored as JSON text, `None` when the one
/// that beat it no longer answers.
fn inserted_json<T: serde::Serialize>(
    inserted: litellm_repositories::Inserted<T>,
) -> pyo3::PyResult<(bool, Option<String>)> {
    match inserted {
        litellm_repositories::Inserted::Created(row) => Ok((true, json(Some(&row))?)),
        litellm_repositories::Inserted::Conflict(row) => Ok((false, json(row.as_ref())?)),
    }
}

fn json_list<T: serde::Serialize>(values: &[T]) -> pyo3::PyResult<Vec<String>> {
    values.iter().map(litellm_host_python::json_dumps).collect()
}

/// `text` as the JSON a column stores, passed through unparsed.
fn json_document(column: &str, text: String) -> pyo3::PyResult<Box<serde_json::value::RawValue>> {
    serde_json::value::RawValue::from_string(text).map_err(|error| {
        pyo3::exceptions::PyValueError::new_err(format!("{column} is not JSON: {error}"))
    })
}

fn key_list_filters(text: &str) -> pyo3::PyResult<litellm_repositories::KeyListFilters> {
    serde_json::from_str(text)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("invalid key list filters"))
}

fn read_side(use_writer: bool, prefer_writer: bool) -> litellm_repositories::Side {
    if prefer_writer && !use_writer {
        litellm_repositories::Side::PreferWriter
    } else {
        side(use_writer)
    }
}

fn side(use_writer: bool) -> litellm_repositories::Side {
    if use_writer {
        litellm_repositories::Side::Writer
    } else {
        litellm_repositories::Side::Read
    }
}
