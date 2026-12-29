//! The keys the config types do not name that Python reads only where no request the Rust app
//! serves goes: in another route, the admin UI, the CLI, or a job of the Python process. Each is
//! honored by reading nothing. A key a Messages call reads never belongs here, whatever else
//! reads it.

/// Keys, sign-in, teams and users. A role only opens a management route to a person, and a custom
/// hook here is called when a key, a team or an SSO user is created or changed, never for a call.
const MANAGEMENT: &[&str] = &[
    "allow_agents_for_team_admins",
    "allow_cli_sso_verification_uri_complete",
    "allow_vector_stores_for_team_admins",
    "auto_redirect_ui_login_to_sso",
    "control_plane_url",
    "custom_key_generate",
    "custom_key_policy",
    "custom_key_update",
    "custom_sso",
    "custom_team_metadata_validate",
    "custom_ui_sso_sign_in_handler",
    "default_team_disabled",
    "disable_agents_for_internal_users",
    "disable_auto_add_proxy_admin_to_teams",
    "disable_custom_api_keys",
    "disable_env_credential_login",
    "disable_key_generate_for_org_admin",
    "disable_master_key_return",
    "disable_model_add_for_internal_users",
    "disable_password_login_when_sso_enabled",
    "disable_vector_stores_for_internal_users",
    "enable_change_requests",
    "enable_roles",
    "failed_login_block_seconds",
    "failed_login_window_seconds",
    "hide_default_credentials_hint",
    "max_failed_login_attempts_per_source",
    "max_failed_login_attempts_per_source_overrides",
    "password_policy_check_breached_passwords",
    "password_policy_min_length",
    "password_policy_require_lowercase",
    "password_policy_require_numbers",
    "password_policy_require_special_characters",
    "password_policy_require_uppercase",
    "self_serve_budget_policy",
    "team_admin_editable_team_fields",
    "team_metadata_schema",
    "team_metadata_validation_error_message",
    "team_metadata_validation_timeout",
    "ui_access_mode",
];

/// Routes only Python serves: files and batches, MCP, health, model listing, pass-throughs, the
/// Responses API and websocket, moderations, vector stores, search, agents and the marketplaces.
const OTHER_ROUTES: &[&str] = &[
    "agent_access_default_deny",
    "allow_public_health_readiness_details",
    "allow_unmanaged_response_ids",
    "allowed_file_extensions",
    "artifacts_enabled",
    "block_robots",
    "blocked_file_extensions",
    "claude_code_gateway_managed_settings",
    "claude_code_marketplace_auth_required",
    "disable_batch_input_file_rate_limiting",
    "disable_bedrock_agent_runtime_passthrough",
    "disable_responses_id_security",
    "drain_endpoint_token",
    "enable_claude_code_gateway",
    "enable_drain_endpoint",
    "enable_mcp_registry",
    "enable_openai_websocket_passthrough",
    "health_check_details",
    "max_batch_file_records",
    "max_batch_file_size_mb",
    "max_batch_file_uploads_per_day",
    "max_file_downloads_per_minute",
    "max_file_size_mb",
    "mcp_advertised_versions",
    "mcp_allow_all_keys_respects_mcp_scope",
    "mcp_allowed_clients",
    "mcp_client_id_header",
    "mcp_disabled_capabilities",
    "mcp_event_max_events_per_minute",
    "mcp_event_max_streams",
    "mcp_event_max_streams_per_caller",
    "mcp_event_max_subscriptions_per_key",
    "mcp_events_enabled",
    "mcp_events_public_base_url",
    "mcp_internal_ip_ranges",
    "mcp_passthrough_trust_team_header",
    "mcp_prefer_client_id_metadata_document",
    "mcp_remove_single_server_prefix",
    "mcp_require_explicit_server_scope",
    "mcp_required_fields",
    "mcp_session_token_signing",
    "mcp_stdio_true_passthrough_key_sign_in",
    "mcp_trusted_proxy_ranges",
    "mcp_user_permissions_mode",
    "mcp_xff_num_trusted_hops",
    "meter_webrtc_calls",
    "model_list_healthy_only",
    "moderation_model",
    "passthrough_managed_object_ids",
    "require_end_user_mcp_access_defined",
    "require_key_mcp_access_defined",
    "responses_websocket_session_limit_seconds",
    "return_wildcard_routes",
    "search_tool_deny_by_default",
    "skill_scanner",
    "skip_batch_input_file_rate_limiting_for_models",
    "skip_batch_input_file_rate_limiting_for_providers",
    "transcribe_media_buckets",
    "user_mcp_management_mode",
    "vertex_ai_pass_through_drop_anthropic_betas",
];

/// When and how the Python process runs its own jobs. `background_health_checks` and `ldap_sync`,
/// which start one, are `PythonEnforced` settings, and the config types do not name the second. The
/// spend log cleanup keys only tune the jobs one of those starts. A guardrail is refused over
/// `guardrails`.
const JOBS: &[&str] = &[
    "background_health_check_model_groups",
    "disable_model_info_refresh",
    "disable_prisma_schema_update",
    "disable_reset_budget",
    "fail_startup_on_invalid_guardrail",
    "health_check_skip_blocked_background_models",
    "health_check_skip_disabled_background_models",
    "key_expiry_alert_days",
    "ldap_sync",
    "maximum_spend_logs_cleanup_batch_size",
    "maximum_spend_logs_cleanup_batch_timeout",
    "maximum_spend_logs_cleanup_cron",
    "maximum_spend_logs_cleanup_max_batches",
    "maximum_spend_logs_cleanup_run_budget",
    "maximum_spend_logs_cleanup_target_size",
    "maximum_spend_logs_size_check_interval",
    "performance_alerts_enabled",
    "proxy_batch_polling_interval",
    "proxy_budget_rescheduler_max_time",
    "proxy_budget_rescheduler_min_time",
    "scheduled_job_stagger",
    "skill_hub_refresh_tokens",
    "spend_capture_rate_check",
    "spend_report_frequency",
    "track_unmanaged_batch_cost",
    "use_shared_health_check",
    "use_spend_logs_partitioning",
];

/// Whether `general_settings.<key>` is read only where no Rust route goes.
pub(super) fn general(key: &str) -> bool {
    [MANAGEMENT, OTHER_ROUTES, JOBS]
        .iter()
        .any(|keys| keys.contains(&key))
}

/// Keys, teams, users, budgets a new one starts with, audit logs and the admin UI.
/// `default_internal_user_params` is not here, since signing in with a JWT can create a user.
const LITELLM_MANAGEMENT: &[&str] = &[
    "audit_log_callbacks",
    "default_key_generate_params",
    "default_max_internal_user_budget",
    "default_team_params",
    "enable_key_alias_format_validation",
    "internal_user_budget_duration",
    "key_alias_pattern",
    "key_generation_settings",
    "max_internal_user_budget",
    "max_ui_session_budget",
    "s3_audit_callback_params",
    "ui_theme_config",
    "upperbound_key_generate_params",
];

/// Batches and files, realtime, MCP, memory, agents, skills and the public hub, and the settings
/// of providers and callbacks `admit` never serves. A callback the Rust app does not run is
/// refused over its own name.
const LITELLM_OTHER_ROUTES: &[&str] = &[
    "agent_search_embedding_model",
    "aws_sqs_callback_params",
    "batch_line_item_callbacks",
    "beta_memory_features_enabled",
    "datadog_llm_observability_params",
    "datadog_params",
    "disable_copilot_system_to_assistant",
    "disable_vertex_batch_output_transformation",
    "enable_gemini_default_thinking_level_low",
    "enable_loadbalancing_on_batch_endpoints",
    "gemini_include_thoughts_default",
    "logged_real_time_event_types",
    "mcp_aliases",
    "mcp_tool_search",
    "memory_embedding_model",
    "memory_s3_vector_index",
    "newrelic_params",
    "openai_system_messages_first",
    "pointfive_params",
    "public_agent_groups",
    "public_mcp_servers",
    "public_model_groups",
    "public_model_groups_links",
    "public_skills_index",
    "require_managed_files",
    "skill_search_embedding_model",
    "vertex_ai_safety_settings",
];

/// What the Python process prints as it starts, and the keys no Python code reads.
/// `model_fallbacks` only logs a warning, since the proxy takes its fallbacks from the router
/// settings.
const UNREAD: &[&str] = &[
    "model_fallbacks",
    "suppress_debug_info",
    "suppress_startup_output",
    "telemetry",
];

/// Whether `litellm_settings.<key>` is read only where no Rust route goes.
pub(super) fn litellm(key: &str) -> bool {
    [LITELLM_MANAGEMENT, LITELLM_OTHER_ROUTES, UNREAD]
        .iter()
        .any(|keys| keys.contains(&key))
}

/// What the model list, the model hub and the admin UI show of a deployment, who wrote it and
/// when, and how `/health` probes it.
const MODEL_INFO: &[&str] = &[
    "access_via_team_ids",
    "created_at",
    "created_by",
    "description",
    "direct_access",
    "disable_background_health_check",
    "discoverable",
    "display_name",
    "health_check_max_tokens",
    "health_check_max_tokens_non_reasoning",
    "health_check_max_tokens_reasoning",
    "health_check_model",
    "health_check_params",
    "health_check_reasoning_effort",
    "health_check_supports_max_tokens",
    "health_check_timeout",
    "health_check_voice",
    "updated_at",
    "updated_by",
];

/// Whether `model_list.model_info.<key>` is read only where no Rust route goes.
pub(super) fn model_info(key: &str) -> bool {
    MODEL_INFO.contains(&key)
}
