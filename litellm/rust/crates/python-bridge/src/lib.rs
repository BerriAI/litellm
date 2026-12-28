mod auth;
mod billable_route;
mod budget_counters;
mod budgets;
mod cache;
mod callable;
mod callbacks_model_capacity;
mod claude_code;
mod coercion;
mod cost;
mod credentials;
mod db;
mod db_repository;
mod diagnostics;
mod errors;
mod execution;
mod http;
mod logger;
mod marshal;
mod model_cost;
mod model_registry;
mod parallel_request_limiter;
mod preflight;
mod python_settings;
mod redaction;
mod redis;
mod router;
mod routes;
mod s3_log;
mod secrets;
mod spend_log;
mod spend_log_rows;
mod spend_log_writer;
mod tokenizer;

#[cfg(feature = "fips")]
fn crypto_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::default_fips_provider()
}

#[cfg(not(feature = "fips"))]
fn crypto_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::aws_lc_rs::default_provider()
}

#[pymodule(gil_used = true)]
mod _rust {
    #[pymodule_export]
    use litellm_host_python::{ForkedAfterRustRuntimeStarted, ProcessReservedForForking};
    use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyModule};

    #[pymodule_export]
    use crate::auth::{
        AuthCall, AuthOutcome, AuthSettings, AuthStep, ClaimIdentityView, DenialView, IdentityView,
        KeyContextView, MappedClaimsView, MappingView, PlanView, TeamGrantView, jwt_claims,
        jwt_is_allowed_domain, jwt_is_jwt, jwt_presents_claims, jwt_unverified_claims,
    };
    #[pymodule_export]
    use crate::auth::{
        auth_allowed_routes_grant, auth_database_unavailable_caller, auth_first_denied_route,
        auth_jwt_team_routes_grant, auth_managed_agent_route_allowed, auth_managed_route,
        auth_route_matches_denied, auth_route_matches_prefix, auth_route_matches_wildcard,
    };
    #[pymodule_export]
    use crate::billable_route::{billable_route_passthrough_prefixes, classify_billable_route};
    #[pymodule_export]
    use crate::budgets::PyBudgets;
    #[pymodule_export]
    use crate::budgets::budget_check_decision;
    #[pymodule_export]
    use crate::callbacks_model_capacity::{ModelCapacityState, PyModelCapacity};
    #[pymodule_export]
    use crate::claude_code::{
        claude_code_listed_id, claude_code_looks_listed, claude_code_picker_accepts,
        claude_code_read_back,
    };
    #[pymodule_export]
    use crate::cost::{
        AdjustedCost, RateCard, RustCallContext, RustPriced, RustPrices, RustQuote, RustTokenUsage,
    };
    #[pymodule_export]
    use crate::cost::{billable_service_tier, cost_per_second};
    #[pymodule_export]
    use crate::db::{
        DatabaseEndpoint, RustDatabase, RustDatabaseFailure, RustForeignKeyViolation,
        RustRecordNotFound, RustUniqueViolation, RustWriteConflict,
    };
    #[pymodule_export]
    use crate::db_repository::{
        RustAccessGroupRepository, RustAdaptiveRouterSessionRepository,
        RustAdaptiveRouterStateRepository, RustAgentIdentityRepository, RustAgentRepository,
        RustAgentRevisionRepository, RustAlertRepository, RustAppCustomerMemberRepository,
        RustAppCustomerOrgRepository, RustAppGroupCustomerOrgRepository, RustAppGroupRepository,
        RustAppRepository, RustArtifactCommentRepository, RustArtifactRepository,
        RustAuditLogRepository, RustAutoRouterBaselineObservationRepository,
        RustAutoRouterSessionRepository, RustBackgroundInteractionSettlementRepository,
        RustBackgroundResponseCreatorRepository, RustBackgroundResponseSettlementRepository,
        RustBudgetRepository, RustBudgetWindowSpendRepository, RustCacheConfigRepository,
        RustChatUiConversationRepository, RustChatUiMessageRepository,
        RustClaudeCodePluginDownloadRepository, RustClaudeCodePluginRepository,
        RustClaudeCodePluginUploadRepository, RustClaudeCodePluginVersionRepository,
        RustConfigOverridesRepository, RustConfigRepository, RustCredentialRepository,
        RustCronJobRepository, RustCustomerBudgetIncreaseRequestRepository,
        RustCustomerHierarchyRepository, RustCustomerMemberRepository,
        RustCustomerOrganizationRepository, RustCustomerTeamRepository,
        RustDailyActivityRepository, RustDailyAgentSpendRepository,
        RustDailyCustomerMemberSpendRepository, RustDailyEndUserSpendRepository,
        RustDailyGatewayFailedRequestsRepository, RustDailyGuardrailMetricsRepository,
        RustDailyGuardrailUsageUnitsRepository, RustDailyModelUsageRepository,
        RustDailyOrganizationSpendRepository, RustDailyPolicyMetricsRepository,
        RustDailyRequestErrorsRepository, RustDailyTagSpendRepository,
        RustDailyTeamSpendRepository, RustDailyToolSpendRepository, RustDailyUserSpendRepository,
        RustDeletedTeamRepository, RustDeletedVerificationTokenRepository,
        RustDeprecatedVerificationTokenRepository, RustDiscoveryRepository, RustEndUserRepository,
        RustErrorLogsRepository, RustGatewayRequestRepository, RustGuardrailRepository,
        RustHealthCheckRepository, RustInvitationLinkRepository, RustJwtKeyMappingRepository,
        RustKeyLookupRepository, RustKeyOwnersRepository, RustKeyRepository,
        RustManagedFileContentRepository, RustManagedFileRepository, RustManagedObjectRepository,
        RustManagedVectorStoreIndexRepository, RustManagedVectorStoreRepository,
        RustManagedVectorStoresRepository, RustMcpServerOauthClientRepository,
        RustMcpServerRepository, RustMcpToolsetRepository, RustMcpUserCredentialsRepository,
        RustMcpUserEnvVarsRepository, RustMemoryRepository, RustModelAccessGroupBudgetRepository,
        RustModelAccessGroupRepository, RustModelRepository, RustObjectPermissionRepository,
        RustOrganizationBudgetEmailRepository, RustOrganizationMembershipRepository,
        RustOrganizationRepository, RustPerformanceAlertStateRepository,
        RustPolicyAttachmentRepository, RustPolicyRepository, RustProjectRepository,
        RustPromptRepository, RustProviderDailyBilledSpendRepository, RustProxyModelRepository,
        RustProxyWorkerHeartbeatRepository, RustRetentionRepository,
        RustRetiredAgentIdentityRepository, RustRetiredAgentRepository,
        RustRoleAssignmentRepository, RustRoleRepository, RustScheduledJobRunRepository,
        RustSearchToolsRepository, RustShadowEvalAttemptRepository, RustShadowEvalFunnelRepository,
        RustShadowEvalJobRepository, RustSkillSubmissionRepository, RustSkillsRepository,
        RustSpendLogDeliveryRepository, RustSpendLogGuardrailIndexRepository,
        RustSpendLogRepository, RustSpendLogToolIndexRepository, RustSsoConfigRepository,
        RustSsoIdentityAssertionRepository, RustStoredSecretRepository,
        RustSubscriptionAccountRepository, RustTagRepository, RustTeamMembershipRepository,
        RustTeamRepository, RustTelemetryReportRepository, RustToolRepository,
        RustUiSettingsRepository, RustUserNotificationsRepository,
        RustUserProviderCredentialsRepository, RustUserRepository, RustVerifiedSubjectRepository,
        RustWorkflowRepository,
    };
    #[cfg(feature = "panic-test")]
    #[pymodule_export]
    use crate::diagnostics::_panic_for_test;
    #[pymodule_export]
    use crate::diagnostics::{
        fips_build, gil_stats, process_state_started, reserve_process_for_forking,
        rust_log_lines_delivered,
    };
    #[pymodule_export]
    use crate::errors::{
        RustBridgeDeclined, RustDocumentFetchError, RustUpstreamError, StsFailure,
    };
    #[pymodule_export]
    use crate::http::unsupported_tls_settings;
    #[pymodule_export]
    use crate::model_cost::{
        CostMapKept, CostMapRefreshStop, CostMapRefreshed, CostMapSource, FetchPolicy,
        ModelCostMap, ModelCostMapState, RustFetchFailed, RustFetched, RustInstalled,
        RustProvenance, RustRegistered, RustRejected, RustTableSwapped,
    };
    #[pymodule_export]
    use crate::model_registry::bundled_model_cost_map;
    #[pymodule_export]
    use crate::parallel_request_limiter::{ParallelRequestLimiterState, PyParallelRequestLimiter};
    #[pymodule_export]
    use crate::redaction::{DiagnosticProcessor, PyTokenRedactor};
    #[pymodule_export]
    use crate::redis::breaker::{RedisBreaker, RustAdmission, redis_breaker_states};
    #[pymodule_export]
    use crate::redis::client::PyRedisClient;
    #[pymodule_export]
    use crate::redis::store::active_teams::{PyActiveMember, PyActiveTeams};
    #[pymodule_export]
    use crate::redis::store::auth_cache::{
        PyAuthCache, PyAuthObject, PyLocalSizes, RustTeamRoster,
    };
    #[pymodule_export]
    use crate::redis::store::cache_invalidation::RustCacheInvalidation;
    #[pymodule_export]
    use crate::redis::store::deployment_health::PyDeploymentHealth;
    #[pymodule_export]
    use crate::redis::store::rate_limits::{
        PyAtomicApplied, PyAtomicOverLimit, PyGaugeOverLimit, PyGaugesAcquired, PyGuardedReply,
        PyRateLimits, PyWindowCount,
    };
    #[pymodule_export]
    use crate::redis::store::request::{PyRequestRedis, RustSend, drain_post_call_redis_batches};
    #[pymodule_export]
    use crate::redis::store::router_session_pins::PyRouterSessionPins;
    #[pymodule_export]
    use crate::redis::store::router_usage::{RustRouterUsage, RustUsageRead};
    #[pymodule_export]
    use crate::redis::store::sensitive_route_pins::PySensitiveRoutePins;
    #[pymodule_export]
    use crate::redis::store::spend_counters::{PySpendCounters, PySpendRead};
    #[pymodule_export]
    use crate::redis::store::transaction_buffer::PyTransactionBuffer;
    #[pymodule_export]
    use crate::redis::store::{
        RedisStoreError, RustPending, router_cooldowns::RustRouterCooldowns,
    };
    #[pymodule_export]
    use crate::router::{AttemptShape, NameServing, RouterCall, RouterCoreHandle, SelectorKey};
    #[pymodule_export]
    use crate::routes::audio_transcription::{atranscription, transcription};
    #[pymodule_export]
    use crate::routes::chat_completions::{acompletion, completion};
    #[pymodule_export]
    use crate::routes::clickhouse_spend::{ClickHouseSpendConfig, RustClickHouseSpendStorage};
    #[pymodule_export]
    use crate::routes::embeddings::{aembedding, embedding};
    #[pymodule_export]
    use crate::routes::messages::{amessages, messages, messages_optional_params};
    #[pymodule_export]
    use crate::routes::ocr::{aocr, ocr, ocr_health_check_document, ocr_passthrough_response};
    #[pymodule_export]
    use crate::routes::responses::{ResponsesWebSocketConnection, aresponses, responses};
    #[pymodule_export]
    use crate::routes::token_counter::TokenCounter;
    #[pymodule_export]
    use crate::routes::traces::trace_encode_error;
    #[pymodule_export]
    use crate::s3_log::PyS3Log;
    #[pymodule_export]
    use crate::spend_log::RustSpendLog;
    #[pymodule_export]
    use crate::spend_log_rows::RustSpendLogRowBuilder;
    #[pymodule_export]
    use crate::spend_log_writer::RustSpendLogWriter;
    #[cfg(feature = "huggingface")]
    #[pymodule_export]
    use crate::tokenizer::HuggingFaceEncoding;
    #[pymodule_export]
    use crate::tokenizer::Tokenizer;
    #[pymodule_export]
    use litellm_callbacks_legacy_python::{PyBilledRates, RustReceipt};

    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        let _ = crate::crypto_provider().install_default();
        litellm_gateway_auth_core::authn::jwt::install_crypto_provider()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let _ = crate::logger::process().install_global();
        module.add(
            "JWT_ID_JAG_TYP",
            litellm_gateway_auth_core::authn::jwt::ID_JAG_TYP,
        )?;
        module.add(
            "BOUND_DEFAULT_MAX_OUTPUT_TOKENS",
            litellm_cost::bound::DEFAULT_MAX_OUTPUT_TOKENS,
        )?;
        let py = module.py();
        let dict = module.dict();
        dict.set_item(
            "_SecretManagerRuntime",
            py.get_type::<crate::secrets::runtime::RustSecretManager>(),
        )
    }
}

use pyo3::prelude::*;

#[cfg(test)]
pub(crate) fn rust_module(py: Python<'_>) -> Bound<'_, PyModule> {
    pyo3::wrap_pymodule!(_rust)(py).into_bound(py)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rstest::rstest]
    fn module_registration_preserves_the_public_surface() {
        Python::initialize();
        Python::attach(|py| {
            let mut expected = vec![
                "RustBridgeDeclined",
                "RustUpstreamError",
                "RustDocumentFetchError",
                "StsFailure",
                "ForkedAfterRustRuntimeStarted",
                "ProcessReservedForForking",
                "ocr",
                "aocr",
                "ocr_health_check_document",
                "ocr_passthrough_response",
                "embedding",
                "aembedding",
                "transcription",
                "atranscription",
                "messages",
                "amessages",
                "messages_optional_params",
                "completion",
                "acompletion",
                "responses",
                "aresponses",
                "ResponsesWebSocketConnection",
                "DiagnosticProcessor",
                "TokenRedactor",
                "RustSpendLogRowBuilder",
                "RedisClient",
                "RedisBreaker",
                "RustAdmission",
                "RequestRedis",
                "RustSend",
                "drain_post_call_redis_batches",
                "AuthCache",
                "RustTeamRoster",
                "DeploymentHealth",
                "RouterSessionPins",
                "AuthObject",
                "RustCacheInvalidation",
                "RateLimits",
                "WindowCount",
                "AtomicApplied",
                "AtomicOverLimit",
                "GuardedReply",
                "GaugesAcquired",
                "GaugeOverLimit",
                "ParallelRequestLimiter",
                "ParallelRequestLimiterState",
                "RustPending",
                "RustRouterCooldowns",
                "RustRouterUsage",
                "RustUsageRead",
                "SensitiveRoutePins",
                "ActiveTeams",
                "ActiveMember",
                "RedisStoreError",
                "SpendCounters",
                "SpendRead",
                "TransactionBuffer",
                "LocalSizes",
                "redis_breaker_states",
                "ClickHouseSpendConfig",
                "RustClickHouseSpendStorage",
                "DatabaseEndpoint",
                "RustDatabase",
                "RustDatabaseFailure",
                "RustForeignKeyViolation",
                "RustRecordNotFound",
                "RustUniqueViolation",
                "RustWriteConflict",
                "RustKeyRepository",
                "RustKeyLookupRepository",
                "RustKeyOwnersRepository",
                "RustJwtKeyMappingRepository",
                "RustModelAccessGroupRepository",
                "RustBudgetRepository",
                "RustBudgetWindowSpendRepository",
                "RustCredentialRepository",
                "RustCustomerHierarchyRepository",
                "RustEndUserRepository",
                "RustUserRepository",
                "RustStoredSecretRepository",
                "RustDailyToolSpendRepository",
                "RustShadowEvalFunnelRepository",
                "RustGatewayRequestRepository",
                "RustAdaptiveRouterSessionRepository",
                "RustManagedVectorStoreRepository",
                "RustErrorLogsRepository",
                "RustArtifactCommentRepository",
                "RustDailyModelUsageRepository",
                "RustOrganizationBudgetEmailRepository",
                "RustCronJobRepository",
                "RustDailyTagSpendRepository",
                "RustDailyActivityRepository",
                "RustDailyAgentSpendRepository",
                "RustDailyOrganizationSpendRepository",
                "RustDailyUserSpendRepository",
                "RustDailyCustomerMemberSpendRepository",
                "RustAutoRouterBaselineObservationRepository",
                "RustBackgroundInteractionSettlementRepository",
                "RustBackgroundResponseSettlementRepository",
                "RustBackgroundResponseCreatorRepository",
                "RustMemoryRepository",
                "RustPerformanceAlertStateRepository",
                "RustChatUiMessageRepository",
                "RustSpendLogGuardrailIndexRepository",
                "RustDailyGuardrailUsageUnitsRepository",
                "RustDailyPolicyMetricsRepository",
                "RustClaudeCodePluginUploadRepository",
                "RustClaudeCodePluginVersionRepository",
                "RustRoleAssignmentRepository",
                "RustRoleRepository",
                "RustScheduledJobRunRepository",
                "RustSpendLogToolIndexRepository",
                "RustHealthCheckRepository",
                "RustSubscriptionAccountRepository",
                "RustMcpUserEnvVarsRepository",
                "RustModelAccessGroupBudgetRepository",
                "RustDailyGuardrailMetricsRepository",
                "RustVerifiedSubjectRepository",
                "RustRetentionRepository",
                "RustRetiredAgentRepository",
                "RustRetiredAgentIdentityRepository",
                "RustSpendLogDeliveryRepository",
                "RustSkillSubmissionRepository",
                "RustDailyGatewayFailedRequestsRepository",
                "RustTelemetryReportRepository",
                "RustProviderDailyBilledSpendRepository",
                "RustDailyRequestErrorsRepository",
                "RustProxyWorkerHeartbeatRepository",
                "RustDailyEndUserSpendRepository",
                "RustChatUiConversationRepository",
                "RustAgentRevisionRepository",
                "RustCustomerBudgetIncreaseRequestRepository",
                "RustAppGroupCustomerOrgRepository",
                "RustAppCustomerMemberRepository",
                "RustAppCustomerOrgRepository",
                "RustCustomerTeamRepository",
                "RustUserProviderCredentialsRepository",
                "RustUserNotificationsRepository",
                "RustUiSettingsRepository",
                "RustToolRepository",
                "RustSkillsRepository",
                "RustShadowEvalJobRepository",
                "RustShadowEvalAttemptRepository",
                "RustSearchToolsRepository",
                "RustSsoIdentityAssertionRepository",
                "RustSsoConfigRepository",
                "RustPromptRepository",
                "RustPolicyRepository",
                "RustPolicyAttachmentRepository",
                "RustOrganizationMembershipRepository",
                "RustModelRepository",
                "RustManagedVectorStoresRepository",
                "RustManagedVectorStoreIndexRepository",
                "RustManagedObjectRepository",
                "RustManagedFileRepository",
                "RustManagedFileContentRepository",
                "RustMcpUserCredentialsRepository",
                "RustMcpToolsetRepository",
                "RustMcpServerRepository",
                "RustMcpServerOauthClientRepository",
                "RustInvitationLinkRepository",
                "RustGuardrailRepository",
                "RustDiscoveryRepository",
                "RustDeprecatedVerificationTokenRepository",
                "RustDeletedVerificationTokenRepository",
                "RustDeletedTeamRepository",
                "RustDailyTeamSpendRepository",
                "RustCustomerOrganizationRepository",
                "RustCustomerMemberRepository",
                "RustConfigOverridesRepository",
                "RustConfigRepository",
                "RustClaudeCodePluginRepository",
                "RustClaudeCodePluginDownloadRepository",
                "RustCacheConfigRepository",
                "RustAutoRouterSessionRepository",
                "RustArtifactRepository",
                "RustAppRepository",
                "RustAppGroupRepository",
                "RustAlertRepository",
                "RustAgentRepository",
                "RustAdaptiveRouterStateRepository",
                "RustWorkflowRepository",
                "RustOrganizationRepository",
                "RustTeamMembershipRepository",
                "RustTeamRepository",
                "RustAccessGroupRepository",
                "RustAgentIdentityRepository",
                "RustAuditLogRepository",
                "RustObjectPermissionRepository",
                "RustProjectRepository",
                "RustProxyModelRepository",
                "RustTagRepository",
                "RustSpendLogRepository",
                "trace_encode_error",
                "bundled_model_cost_map",
                "ModelCostMap",
                "RustPrices",
                "RustTokenUsage",
                "RustCallContext",
                "RustPriced",
                "RustQuote",
                "RustReceipt",
                "BilledRates",
                "RateCard",
                "AdjustedCost",
                "ModelCostMapState",
                "RustInstalled",
                "RustRejected",
                "RustRegistered",
                "RustTableSwapped",
                "RustProvenance",
                "CostMapSource",
                "FetchPolicy",
                "RustFetched",
                "RustFetchFailed",
                "CostMapRefreshed",
                "CostMapRefreshStop",
                "CostMapKept",
                "TokenCounter",
                "Tokenizer",
                "RouterCoreHandle",
                "RouterCall",
                "AttemptShape",
                "SelectorKey",
                "NameServing",
                "fips_build",
                "gil_stats",
                "rust_log_lines_delivered",
                "process_state_started",
                "reserve_process_for_forking",
                "unsupported_tls_settings",
                "Budgets",
                "billable_route_passthrough_prefixes",
                "billable_service_tier",
                "classify_billable_route",
                "claude_code_listed_id",
                "claude_code_looks_listed",
                "claude_code_picker_accepts",
                "claude_code_read_back",
                "cost_per_second",
                "budget_check_decision",
                "ModelCapacity",
                "ModelCapacityState",
                "S3Log",
                "RustSpendLog",
                "RustSpendLogWriter",
                "auth_allowed_routes_grant",
                "auth_database_unavailable_caller",
                "auth_first_denied_route",
                "auth_jwt_team_routes_grant",
                "auth_managed_agent_route_allowed",
                "auth_managed_route",
                "auth_route_matches_denied",
                "auth_route_matches_prefix",
                "auth_route_matches_wildcard",
                "JWT_ID_JAG_TYP",
                "BOUND_DEFAULT_MAX_OUTPUT_TOKENS",
                "RustAuth",
                "RustAuthOutcome",
                "RustAuthSettings",
                "RustAuthStep",
                "RustClaimIdentity",
                "RustDenial",
                "RustIdentity",
                "RustJwtMapping",
                "RustKeyContext",
                "RustMappedClaims",
                "RustPlan",
                "RustTeamGrant",
                "jwt_claims",
                "jwt_is_allowed_domain",
                "jwt_is_jwt",
                "jwt_presents_claims",
                "jwt_unverified_claims",
            ];
            #[cfg(feature = "huggingface")]
            expected.push("HuggingFaceEncoding");
            expected.sort_unstable();

            let mut public_names: Vec<String> = rust_module(py)
                .dict()
                .keys()
                .extract::<Vec<String>>()
                .expect("module names should be strings")
                .into_iter()
                .filter(|name| !name.starts_with('_'))
                .collect();
            public_names.sort_unstable();
            assert_eq!(public_names, expected);
        });
    }
    #[rstest::rstest]
    fn module_import_installs_the_build_crypto_provider() {
        Python::initialize();
        Python::attach(|py| {
            rust_module(py);
        });

        let installed = rustls::crypto::CryptoProvider::get_default()
            .expect("importing _rust should install a process crypto provider");
        assert_eq!(
            format!("{installed:?}"),
            format!("{:?}", crate::crypto_provider())
        );
    }
}
