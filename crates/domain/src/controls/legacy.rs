//! The A.3.13 migration table: legacy request-body control names and what replaces them, so a
//! rejected legacy field can name its new parameter (§8.4.1.2 item 2). Rows of A.3.13.5 move
//! with their controls (P8/P9, D17); "not applicable" rows have no entry.

/// The replacement of a legacy name with no successor.
pub const REJECTED: &str = "rejected";

const R: &str = REJECTED;
const FALLBACKS: &str = "litellm.fallbacks";
const TIMEOUT: &str = "litellm.timeout";
const PIN: &str = "litellm.deployment_id";
const CACHE: &str = "litellm.cache";
const METADATA: &str = "litellm.metadata";
const TRACE_NAME: &str = "litellm.trace.name";
const UPSTREAM_HEADERS: &str = "litellm.upstream_headers";
const MOCK: &str = "litellm.mock";
const FAULT: &str = "litellm.fault_injection";
const API_BASE: &str = "litellm.credentials.api_base";
const REDACT: &str = "litellm.logging.redact";

/// Exact legacy names (wire spellings where the reference renames a field).
pub const FIELDS: &[(&str, &str)] = &[
    // A.3.13.1
    ("fallbacks", FALLBACKS),
    (
        "context_window_fallbacks",
        "litellm.context_window_fallbacks",
    ),
    (
        "content_policy_fallbacks",
        "litellm.content_policy_fallbacks",
    ),
    ("disable_fallbacks", "litellm.disable_fallbacks"),
    ("num_retries", "litellm.num_retries"),
    ("max_retries", R),
    ("retry_policy", R),
    ("model_group_retry_policy", R),
    ("retry_strategy", R),
    ("timeout", TIMEOUT),
    ("request_timeout", TIMEOUT),
    ("stream_timeout", "litellm.stream_timeout"),
    ("keepalive_seconds", "litellm.keepalive_seconds"),
    ("priority", "litellm.priority"),
    ("specific_deployment", PIN),
    ("model_id", PIN),
    ("custom_llm_provider", R),
    ("fastest_response", "litellm.fastest_response"),
    ("user_config", R),
    ("model_list", R),
    ("allowed_model_region", "litellm.region"),
    ("tags", "litellm.tags"),
    ("enable_tag_filtering", R),
    ("litellm_session_id", "litellm.session_id"),
    ("litellm_trace_id", "x-litellm-trace-id"),
    ("search_tool_name", "litellm.search_tool"),
    ("silent_model", R),
    ("provider_affinity_header", R),
    ("weight", R),
    ("order", R),
    ("rpm", R),
    ("tpm", R),
    ("itpm", R),
    ("otpm", R),
    ("rpd", R),
    ("tpd", R),
    ("daily_reset_time", R),
    ("kubernetes_pod_discovery", R),
    ("default_api_key_rpm_limit", R),
    ("default_api_key_tpm_limit", R),
    ("max_parallel_requests", R),
    ("tag_regex", R),
    ("max_file_size_mb", R),
    // A.3.13.2
    ("cache", CACHE),
    ("ttl", "litellm.cache.ttl"),
    ("caching", CACHE),
    ("enable_prompt_caching", R),
    ("preset_cache_key", R),
    ("cache_key", R),
    // A.3.13.3
    ("litellm_metadata", METADATA),
    ("spend_logs_metadata", "litellm.spend_metadata"),
    ("requester_metadata", METADATA),
    ("generation_name", TRACE_NAME),
    ("trace_name", TRACE_NAME),
    ("trace_user_id", "litellm.trace.user_id"),
    ("trace_version", "litellm.trace.version"),
    ("trace_release", "litellm.trace.release"),
    ("trace_metadata", "litellm.trace.metadata"),
    ("mask_input", "litellm.trace.mask_input"),
    ("mask_output", "litellm.trace.mask_output"),
    ("user_header_name", R),
    ("fireworks_forward_user_id", R),
    // A.3.13.4
    ("drop_params", "litellm.drop_params"),
    ("additional_drop_params", "litellm.drop"),
    ("allowed_openai_params", R),
    ("extra_headers", UPSTREAM_HEADERS),
    ("headers", UPSTREAM_HEADERS),
    ("forward_client_headers_to_llm_api", R),
    ("forward_llm_provider_auth_headers", R),
    ("api_version", "api-version"),
    (
        "merge_reasoning_content_in_choices",
        "litellm.response.merge_reasoning",
    ),
    (
        "thought_signature_in_tool_call_id",
        "litellm.response.signature_in_tool_call_id",
    ),
    (
        "enable_json_schema_validation",
        "litellm.response.validate_json_schema",
    ),
    ("custom_prompt_dict", R),
    ("roles", R),
    ("initial_prompt_value", R),
    ("final_prompt_value", R),
    ("bos_token", R),
    ("eos_token", R),
    ("hf_model_name", R),
    ("supports_system_message", R),
    ("ensure_alternating_roles", R),
    ("user_continue_message", R),
    ("assistant_continue_message", R),
    ("disable_add_transform_inline_image_block", R),
    // A.3.13.5
    (
        "include_guardrail_response",
        "litellm.include_guardrail_response",
    ),
    // A.3.13.6
    ("mock_response", MOCK),
    ("mock_tool_calls", MOCK),
    ("mock_timeout", MOCK),
    ("mock_testing_fallbacks", FAULT),
    ("mock_testing_context_fallbacks", FAULT),
    ("mock_testing_content_policy_fallbacks", FAULT),
    ("mock_testing_rate_limit_error", FAULT),
    // A.3.13.7
    ("api_key", "litellm.credentials.api_key"),
    ("api_base", API_BASE),
    ("base_url", API_BASE),
    ("vertex_credentials", R),
    ("vertex_ai_credentials", R),
    ("vertex_project", R),
    ("vertex_location", R),
    ("azure_ad_token", R),
    ("tenant_id", R),
    ("client_id", R),
    ("client_secret", R),
    ("azure_username", R),
    ("azure_password", R),
    ("litellm_credential_name", R),
    ("s3_endpoint_url", R),
    ("sagemaker_base_url", R),
    ("deployment_url", R),
    ("nvcf_function_id", R),
    ("use_ssl", R),
    ("riva_offline", R),
    ("rust", R),
    ("github_copilot_user_session", R),
    ("user_provider_credentials", R),
    ("github_copilot_auth_type", R),
    ("github_copilot_host", R),
    ("anthropic_organization_id", R),
    ("anthropic_service_account_id", R),
    ("anthropic_identity_token_file", R),
    ("anthropic_identity_token", R),
    ("anthropic_identity_source", R),
    ("anthropic_issuer_url", R),
    ("anthropic_issuer_subject", R),
    ("anthropic_issuer_audience", R),
    ("anthropic_issuer_ttl_seconds", R),
    ("anthropic_issuer_signing_key_ref", R),
    ("anthropic_keycloak_token_url", R),
    ("anthropic_keycloak_client_id", R),
    ("anthropic_keycloak_auth_method", R),
    ("anthropic_keycloak_client_secret_ref", R),
    ("anthropic_keycloak_scope", R),
    ("anthropic_disable_workload_identity_federation", R),
    ("openai_service_account_id", R),
    // A.3.13.8
    ("tiered_pricing", R),
    ("output_vector_size", R),
    ("regional_processing_uplift_multiplier_eu", R),
    ("regional_processing_uplift_multiplier_us", R),
    ("regional_endpoint_uplift_multiplier", R),
    ("base_model", R),
    ("model_info", R),
    ("max_budget", R),
    ("budget_duration", R),
    ("cost_per_query", R),
    ("gcs_bucket_name", R),
    ("gcs_path_service_account", R),
    ("langsmith_api_key", R),
    ("langsmith_project", R),
    ("langsmith_base_url", R),
    ("langsmith_sampling_rate", R),
    ("langsmith_tenant_id", R),
    ("humanloop_api_key", R),
    ("arize_api_key", R),
    ("arize_space_key", R),
    ("arize_space_id", R),
    ("arize_success_sampling_rate", R),
    ("arize_error_sampling_rate", R),
    ("arize_otlp_protocol", R),
    ("posthog_api_key", R),
    ("posthog_api_url", R),
    ("wandb_api_key", R),
    ("weave_project_id", R),
    ("dd_api_key", R),
    ("dd_site", R),
    ("dd_agent_host", R),
    ("dd_agent_port", R),
    ("newrelic_api_key", R),
    ("newrelic_region", R),
    ("signoz_ingestion_endpoint", R),
    ("signoz_ingestion_key", R),
    ("callbacks", R),
    ("service_callback", R),
    ("logger_fn", R),
    ("litellm_disabled_callbacks", R),
    ("turn_off_message_logging", REDACT),
    ("no-log", REDACT),
    ("litellm_request_debug", R),
    ("verbose", R),
    ("log_client_error_tracebacks", R),
    // A.3.13.9
    ("proxy_server_request", R),
    ("secret_fields", R),
    ("standard_logging_object", R),
    ("litellm_call_id", R),
    ("litellm_logging_obj", R),
    ("weights", R),
    ("_router_weights", R),
    ("_encrypted_content_affinity_pinned", R),
    ("fallback_depth", R),
    ("max_fallbacks", R),
    ("attempted_targets", R),
    ("_target_order", R),
    ("_excluded_deployment_ids", R),
    ("_retry_skipped_deployment_ids", R),
    ("routing_decision", R),
    ("client_side_timeout", R),
    ("max_agentic_loops", R),
    ("_headroom_request_context", R),
    ("_agentic_loop_depth", R),
    ("_agentic_loop_fingerprints", R),
    ("_agentic_loop_api_surface", R),
    ("_code_interpreter_interception_active", R),
    ("_code_interpreter_interception_sandbox_key", R),
    ("_code_interpreter_interception_session_scoped", R),
    ("_code_interpreter_interception_converted_stream", R),
    ("_code_interpreter_interception_stream_options", R),
    ("_websearch_interception_emit_native_blocks", R),
    ("_websearch_interception_converted_stream", R),
    ("_websearch_interception_stream_options", R),
    ("_headroom_interception_converted_stream", R),
    ("_headroom_interception_stream_options", R),
    ("model_file_id_mapping", R),
    ("addressed_response_id", R),
    ("_litellm_addressed_response_id", R),
    ("stream_usage_injected", R),
    ("_litellm_stream_usage_injected", R),
    ("strip_stream_usage", R),
    ("_litellm_strip_stream_usage", R),
];

/// Families A.3.13 names with a `*` or as "all fields of" an open-ended reference type: AWS
/// credentials, callback credentials, deployment router options and identity federation.
pub const PREFIX_FAMILIES: &[(&str, &str)] = &[
    ("aws_", R),
    ("langfuse_", R),
    ("auto_router_", R),
    ("complexity_router_", R),
    ("adaptive_router_", R),
    ("quality_router_", R),
    ("anthropic_federation_", R),
    ("openai_identity_", R),
];

/// Every per-request pricing field (`CustomPricingLiteLLMParams`) carries one of these.
pub const INFIX_FAMILIES: &[(&str, &str)] = &[("cost_per", R), ("token_cost", R)];

pub fn replacement_of(root_field: &str) -> Option<&'static str> {
    let exact = FIELDS.iter().find(|(old, _)| *old == root_field);
    let prefixed = || {
        PREFIX_FAMILIES
            .iter()
            .find(|(prefix, _)| root_field.starts_with(prefix))
    };
    let infixed = || {
        INFIX_FAMILIES
            .iter()
            .find(|(infix, _)| root_field.contains(infix))
    };
    exact
        .or_else(prefixed)
        .or_else(infixed)
        .map(|(_, new)| *new)
}

/// Gateway-owned metadata keys (`_ROUTER_RESERVED_METADATA_FIELDS`,
/// `_UNTRUSTED_METADATA_CONTROL_FIELDS`, pricing `model_info`): the gateway writes these facts,
/// so `litellm.metadata` may not carry them (A.3.13.3).
const RESERVED_METADATA_KEYS: &[&str] = &[
    "attempted_fallbacks",
    "original_model_group",
    "previous_models",
    "request_retry_count",
    "_client_output_ceiling",
    "_litellm_router_usage_counted_tokens",
    "disable_global_guardrails",
    "disable_global_guardrail",
    "opted_out_global_guardrails",
    "pillar_response_headers",
    "_pillar_response_headers_trusted",
    "pillar_flagged",
    "pillar_scanners",
    "pillar_evidence",
    "pillar_evidence_truncated",
    "pillar_session_id_response",
    "applied_guardrails",
    "applied_policies",
    "standard_logging_guardrail_information",
    "policy_sources",
    "guardrail_scan_ids",
    "guardrail_scan_metadata",
    "routing_decision",
    "litellm_gateway_injected_cache",
    "_session_deployment_affinity_ttl",
    "_consumed_request_tags",
    "_routing_request_tags",
    "internal_call_origin",
    "billed_retry_attempt",
    "_managed_background_response",
    "standard_logging_object",
    "litellm_roi_estimator",
    "proxy_server_request",
    "secret_fields",
    "_guardrail_pipelines",
    "_pipeline_managed_guardrails",
    "client_disconnected",
    "error_information",
    "_failover_excluded_ids",
    "_pre_call_executed_guardrails",
    "model_info",
];

pub fn is_reserved_metadata_key(key: &str) -> bool {
    key.starts_with("user_api_key_") || RESERVED_METADATA_KEYS.contains(&key)
}

/// Legacy `x-litellm-*` request headers (A.3.13.3, A.3.13.8) and their successors. A legacy
/// header is refused naming its successor, never dropped: a caller must not believe a dropped
/// `x-litellm-disable-callbacks` switched its integrations off.
pub const HEADERS: &[(&str, &str)] = &[
    ("x-litellm-customer-id", "x-litellm-end-user-id"),
    ("x-litellm-spend-logs-metadata", "litellm.spend_metadata"),
    ("x-litellm-enable-message-redaction", REDACT),
    (
        "x-litellm-disable-callbacks",
        "x-litellm-disable-integrations",
    ),
];

/// `header` is lowercase.
pub fn header_replacement_of(header: &str) -> Option<&'static str> {
    HEADERS
        .iter()
        .find(|(old, _)| *old == header)
        .map(|(_, new)| *new)
}
