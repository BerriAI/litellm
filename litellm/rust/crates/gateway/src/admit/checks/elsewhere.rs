//! The keys the config types do not name that Python reads only where no request the Rust app
//! serves goes: in another route, the admin UI, the CLI, or a job of the Python process. Each is
//! honored by reading nothing. A key a Messages call reads never belongs here, whatever else
//! reads it.

/// Keys, sign-in, teams and users. A custom hook here is called when a key, a team or an SSO user
/// is created or changed, never for a call.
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
/// Responses websocket, vector stores, search, agents and the marketplaces.
const OTHER_ROUTES: &[&str] = &[
    "allow_public_health_readiness_details",
    "allowed_file_extensions",
    "artifacts_enabled",
    "block_robots",
    "blocked_file_extensions",
    "claude_code_gateway_managed_settings",
    "claude_code_marketplace_auth_required",
    "disable_batch_input_file_rate_limiting",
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
    "mcp_advertised_versions",
    "mcp_allowed_clients",
    "mcp_client_id_header",
    "mcp_disabled_capabilities",
    "mcp_internal_ip_ranges",
    "mcp_prefer_client_id_metadata_document",
    "mcp_required_fields",
    "mcp_trusted_proxy_ranges",
    "mcp_xff_num_trusted_hops",
    "model_list_healthy_only",
    "passthrough_managed_object_ids",
    "require_key_mcp_access_defined",
    "responses_websocket_session_limit_seconds",
    "return_wildcard_routes",
    "transcribe_media_buckets",
    "user_mcp_management_mode",
    "vertex_ai_pass_through_drop_anthropic_betas",
];

/// When and how the Python process runs its own jobs. `background_health_checks`, which starts
/// one, is a `PythonEnforced` setting. The spend log cleanup keys only tune the jobs one of those
/// starts.
const JOBS: &[&str] = &[
    "background_health_check_model_groups",
    "disable_model_info_refresh",
    "disable_prisma_schema_update",
    "disable_reset_budget",
    "health_check_skip_blocked_background_models",
    "health_check_skip_disabled_background_models",
    "key_expiry_alert_days",
    "maximum_spend_logs_cleanup_batch_size",
    "maximum_spend_logs_cleanup_batch_timeout",
    "maximum_spend_logs_cleanup_cron",
    "maximum_spend_logs_cleanup_max_batches",
    "maximum_spend_logs_cleanup_run_budget",
    "maximum_spend_logs_cleanup_target_size",
    "maximum_spend_logs_size_check_interval",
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
