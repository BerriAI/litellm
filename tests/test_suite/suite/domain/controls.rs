use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::time::Duration;

use litellm_domain::controls::legacy::{self, REJECTED};
use litellm_domain::controls::rules::{Capability, ControlField, ControlRule, GroupFlag, rule_of};
use litellm_domain::controls::{
    CacheControls, ControlContext, ControlError, DisabledIntegrations, FaultInjection, FaultKind,
    HeaderControls, LoggingControls, MockControls, PriorityInputs, RequestControls,
    RequestCredentials, ResponseControls, TraceControls, UsedControl, apply_caching_flag,
    check_controls, is_cache_control_name, is_never_forwarded, parse_controls,
};
use litellm_domain::ids::DeploymentId;
use litellm_domain::router::Timeouts;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

const DEPLOYMENT: &str = "01JBQ5T6Z2M3N4P5Q6R7S8T9V0";

fn body(v: Value) -> Result<RequestControls, ControlError> {
    parse_controls(&[], Some(&v))
}

fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
        .collect()
}

fn from_headers(pairs: &[(&str, &str)]) -> Result<RequestControls, ControlError> {
    parse_controls(&headers(pairs), None)
}

fn ctx() -> ControlContext {
    ControlContext {
        capabilities: BTreeSet::new(),
        group_flags: BTreeSet::new(),
        group_max_retries: 3,
        group_timeouts: Timeouts {
            connect: Duration::from_secs(5),
            ttft: Duration::from_secs(30),
            idle: Duration::from_secs(20),
            total_non_stream: Duration::from_secs(60),
        },
        group_cache_ttl: Some(Duration::from_secs(600)),
        priority: key_class("high"),
        key_regions: Some(BTreeSet::from(["eu".to_owned()])),
        key_cache_controls: None,
        platform_allow_fault_injection: false,
    }
}

/// Normalized shares: high 0.5 > default 0.25 > low 0.1; the key may request high and low.
fn key_class(key: &str) -> PriorityInputs {
    PriorityInputs {
        team: None,
        key: Some(key.to_owned()),
        key_allowed: BTreeSet::from([name("high"), name("low")]),
        shares: BTreeMap::from([
            (name("high"), Decimal::new(5, 1)),
            (name("default"), Decimal::new(25, 2)),
            (name("low"), Decimal::new(1, 1)),
        ]),
    }
}

fn permissive() -> ControlContext {
    ControlContext {
        capabilities: BTreeSet::from([
            Capability::Mock,
            Capability::DeploymentPin,
            Capability::ByokRequest,
            Capability::RedactionOptOut,
            Capability::SemanticFilterOptOut,
        ]),
        group_flags: BTreeSet::from([
            GroupFlag::RequestFallbacks,
            GroupFlag::ClientKeepalive,
            GroupFlag::ClientDropParams,
            GroupFlag::SmartRoutingHints,
        ]),
        platform_allow_fault_injection: true,
        ..ctx()
    }
}

fn check(v: Value, c: &ControlContext) -> Result<Vec<UsedControl>, ControlError> {
    check_controls(&body(v).unwrap(), c)
}

fn name(n: &str) -> String {
    n.to_owned()
}

fn padded(len: usize) -> Value {
    // compact `{"k":"…"}` is the payload plus 8 bytes
    json!({ "k": "a".repeat(len - 8) })
}

#[test]
fn rule_table_is_static_per_field() {
    use Capability as C;
    use ControlField as F;
    use ControlRule::{Narrow, Open, Rejected};
    use GroupFlag as G;
    let expected = [
        (
            F::Fallbacks,
            "fallbacks",
            ControlRule::GroupOpt(G::RequestFallbacks),
        ),
        (
            F::ContextWindowFallbacks,
            "context_window_fallbacks",
            ControlRule::GroupOpt(G::RequestFallbacks),
        ),
        (
            F::ContentPolicyFallbacks,
            "content_policy_fallbacks",
            ControlRule::GroupOpt(G::RequestFallbacks),
        ),
        (F::DisableFallbacks, "disable_fallbacks", Open),
        (F::NumRetries, "num_retries", Narrow),
        (F::Timeout, "timeout", Narrow),
        (F::StreamTimeout, "stream_timeout", Narrow),
        (
            F::KeepaliveSeconds,
            "keepalive_seconds",
            ControlRule::GroupOpt(G::ClientKeepalive),
        ),
        (F::Priority, "priority", Narrow),
        (
            F::DeploymentId,
            "deployment_id",
            ControlRule::Capability(C::DeploymentPin),
        ),
        (F::FastestResponse, "fastest_response", Narrow),
        (F::Region, "region", Narrow),
        (F::Tags, "tags", Open),
        (F::SessionId, "session_id", Open),
        (F::CacheNoCache, "cache.no_cache", Open),
        (F::CacheNoStore, "cache.no_store", Open),
        (F::CacheTtl, "cache.ttl", Narrow),
        (F::CacheMaxAge, "cache.max_age", Open),
        (F::CacheNamespace, "cache.namespace", Rejected),
        (F::Metadata, "metadata", Open),
        (F::SpendMetadata, "spend_metadata", Open),
        (F::TraceName, "trace.name", Open),
        (F::TraceUserId, "trace.user_id", Open),
        (F::TraceVersion, "trace.version", Open),
        (F::TraceRelease, "trace.release", Open),
        (F::TraceMetadata, "trace.metadata", Open),
        (F::TraceMaskInput, "trace.mask_input", Narrow),
        (F::TraceMaskOutput, "trace.mask_output", Narrow),
        (F::EndUser, "end_user", Open),
        (
            F::DropParams,
            "drop_params",
            ControlRule::GroupOpt(G::ClientDropParams),
        ),
        (F::Drop, "drop", Open),
        (F::UpstreamHeaders, "upstream_headers", Open),
        (F::ResponseMergeReasoning, "response.merge_reasoning", Open),
        (
            F::ResponseSignatureInToolCallId,
            "response.signature_in_tool_call_id",
            Open,
        ),
        (
            F::ResponseValidateJsonSchema,
            "response.validate_json_schema",
            Open,
        ),
        (F::Mock, "mock", ControlRule::Capability(C::Mock)),
        (
            F::FaultInjection,
            "fault_injection",
            ControlRule::Capability(C::Mock),
        ),
        (
            F::Credentials,
            "credentials",
            ControlRule::Capability(C::ByokRequest),
        ),
        (F::LoggingRedact, "logging.redact", Narrow),
        (
            F::LoggingRedactOptOut,
            "logging.redact",
            ControlRule::Capability(C::RedactionOptOut),
        ),
        (F::SearchTool, "search_tool", Open),
        (F::DisableIntegrations, "disable_integrations", Open),
        (
            F::IncludeGuardrailResponse,
            "include_guardrail_response",
            Open,
        ),
        (
            F::MinQualityTier,
            "x-litellm-min-quality-tier",
            ControlRule::GroupOpt(G::SmartRoutingHints),
        ),
        (
            F::AdaptiveRouterModel,
            "x-litellm-adaptive-router-model",
            ControlRule::GroupOpt(G::SmartRoutingHints),
        ),
        (F::AgentId, "x-litellm-agent-id", Open),
        (F::SemanticFilter, "x-litellm-semantic-filter", Open),
        (
            F::SemanticFilterTools,
            "x-litellm-semantic-filter-tools",
            Open,
        ),
        (
            F::SemanticFilterOptOut,
            "x-litellm-semantic-filter",
            ControlRule::Capability(C::SemanticFilterOptOut),
        ),
    ];
    assert_eq!(
        ControlField::ALL.to_vec(),
        expected.iter().map(|(f, _, _)| *f).collect::<Vec<_>>()
    );
    for (field, path, rule) in expected {
        assert_eq!(rule_of(field), rule, "{path}");
        assert_eq!(field.path(), path);
    }
    assert_eq!(
        ControlRule::Capability(C::Mock).to_string(),
        "capability `mock`"
    );
    assert_eq!(
        ControlRule::GroupOpt(G::RequestFallbacks).to_string(),
        "group option `request_fallbacks`"
    );
}

const L_FALLBACKS: &str = "litellm.fallbacks";
const L_TIMEOUT: &str = "litellm.timeout";
const L_PIN: &str = "litellm.deployment_id";
const L_CACHE: &str = "litellm.cache";
const L_METADATA: &str = "litellm.metadata";
const L_TRACE_NAME: &str = "litellm.trace.name";
const L_HEADERS: &str = "litellm.upstream_headers";
const L_MOCK: &str = "litellm.mock";
const L_FAULT: &str = "litellm.fault_injection";
const L_BASE: &str = "litellm.credentials.api_base";
const L_REDACT: &str = "litellm.logging.redact";

/// Every root-level name A.3.13 (13.1-13.4, 13.6-13.9, D17) lists, row by row.
const LEGACY: &[(&str, &str)] = &[
    // 13.1
    ("fallbacks", L_FALLBACKS),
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
    ("max_retries", REJECTED),
    ("retry_policy", REJECTED),
    ("model_group_retry_policy", REJECTED),
    ("retry_strategy", REJECTED),
    ("timeout", L_TIMEOUT),
    ("request_timeout", L_TIMEOUT),
    ("stream_timeout", "litellm.stream_timeout"),
    ("keepalive_seconds", "litellm.keepalive_seconds"),
    ("priority", "litellm.priority"),
    ("specific_deployment", L_PIN),
    ("model_id", L_PIN),
    ("custom_llm_provider", REJECTED),
    ("fastest_response", "litellm.fastest_response"),
    ("user_config", REJECTED),
    ("model_list", REJECTED),
    ("allowed_model_region", "litellm.region"),
    ("tags", "litellm.tags"),
    ("enable_tag_filtering", REJECTED),
    ("litellm_session_id", "litellm.session_id"),
    ("litellm_trace_id", "x-litellm-trace-id"),
    ("search_tool_name", "litellm.search_tool"),
    ("silent_model", REJECTED),
    ("provider_affinity_header", REJECTED),
    ("weight", REJECTED),
    ("order", REJECTED),
    ("rpm", REJECTED),
    ("tpm", REJECTED),
    ("itpm", REJECTED),
    ("otpm", REJECTED),
    ("rpd", REJECTED),
    ("tpd", REJECTED),
    ("daily_reset_time", REJECTED),
    ("kubernetes_pod_discovery", REJECTED),
    ("default_api_key_rpm_limit", REJECTED),
    ("default_api_key_tpm_limit", REJECTED),
    ("max_parallel_requests", REJECTED),
    ("tag_regex", REJECTED),
    ("max_file_size_mb", REJECTED),
    // 13.2
    ("cache", L_CACHE),
    ("ttl", "litellm.cache.ttl"),
    ("caching", L_CACHE),
    ("enable_prompt_caching", REJECTED),
    ("preset_cache_key", REJECTED),
    ("cache_key", REJECTED),
    // 13.3
    ("litellm_metadata", L_METADATA),
    ("spend_logs_metadata", "litellm.spend_metadata"),
    ("requester_metadata", L_METADATA),
    ("generation_name", L_TRACE_NAME),
    ("trace_name", L_TRACE_NAME),
    ("trace_user_id", "litellm.trace.user_id"),
    ("trace_version", "litellm.trace.version"),
    ("trace_release", "litellm.trace.release"),
    ("trace_metadata", "litellm.trace.metadata"),
    ("mask_input", "litellm.trace.mask_input"),
    ("mask_output", "litellm.trace.mask_output"),
    ("user_header_name", REJECTED),
    ("fireworks_forward_user_id", REJECTED),
    // 13.4
    ("drop_params", "litellm.drop_params"),
    ("additional_drop_params", "litellm.drop"),
    ("allowed_openai_params", REJECTED),
    ("extra_headers", L_HEADERS),
    ("headers", L_HEADERS),
    ("forward_client_headers_to_llm_api", REJECTED),
    ("forward_llm_provider_auth_headers", REJECTED),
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
    ("custom_prompt_dict", REJECTED),
    ("roles", REJECTED),
    ("initial_prompt_value", REJECTED),
    ("final_prompt_value", REJECTED),
    ("bos_token", REJECTED),
    ("eos_token", REJECTED),
    ("hf_model_name", REJECTED),
    ("supports_system_message", REJECTED),
    ("ensure_alternating_roles", REJECTED),
    ("user_continue_message", REJECTED),
    ("assistant_continue_message", REJECTED),
    ("disable_add_transform_inline_image_block", REJECTED),
    // 13.5
    (
        "include_guardrail_response",
        "litellm.include_guardrail_response",
    ),
    // 13.6
    ("mock_response", L_MOCK),
    ("mock_tool_calls", L_MOCK),
    ("mock_timeout", L_MOCK),
    ("mock_testing_fallbacks", L_FAULT),
    ("mock_testing_context_fallbacks", L_FAULT),
    ("mock_testing_content_policy_fallbacks", L_FAULT),
    ("mock_testing_rate_limit_error", L_FAULT),
    // 13.7
    ("api_key", "litellm.credentials.api_key"),
    ("api_base", L_BASE),
    ("base_url", L_BASE),
    ("vertex_credentials", REJECTED),
    ("vertex_ai_credentials", REJECTED),
    ("vertex_project", REJECTED),
    ("vertex_location", REJECTED),
    ("azure_ad_token", REJECTED),
    ("tenant_id", REJECTED),
    ("client_id", REJECTED),
    ("client_secret", REJECTED),
    ("azure_username", REJECTED),
    ("azure_password", REJECTED),
    ("litellm_credential_name", REJECTED),
    ("s3_endpoint_url", REJECTED),
    ("sagemaker_base_url", REJECTED),
    ("deployment_url", REJECTED),
    ("nvcf_function_id", REJECTED),
    ("use_ssl", REJECTED),
    ("riva_offline", REJECTED),
    ("rust", REJECTED),
    ("github_copilot_user_session", REJECTED),
    ("user_provider_credentials", REJECTED),
    ("github_copilot_auth_type", REJECTED),
    ("github_copilot_host", REJECTED),
    ("anthropic_organization_id", REJECTED),
    ("anthropic_service_account_id", REJECTED),
    ("anthropic_identity_token_file", REJECTED),
    ("anthropic_identity_token", REJECTED),
    ("anthropic_identity_source", REJECTED),
    ("anthropic_issuer_url", REJECTED),
    ("anthropic_issuer_subject", REJECTED),
    ("anthropic_issuer_audience", REJECTED),
    ("anthropic_issuer_ttl_seconds", REJECTED),
    ("anthropic_issuer_signing_key_ref", REJECTED),
    ("anthropic_keycloak_token_url", REJECTED),
    ("anthropic_keycloak_client_id", REJECTED),
    ("anthropic_keycloak_auth_method", REJECTED),
    ("anthropic_keycloak_client_secret_ref", REJECTED),
    ("anthropic_keycloak_scope", REJECTED),
    ("anthropic_disable_workload_identity_federation", REJECTED),
    ("openai_service_account_id", REJECTED),
    // 13.8
    ("tiered_pricing", REJECTED),
    ("output_vector_size", REJECTED),
    ("regional_processing_uplift_multiplier_eu", REJECTED),
    ("regional_processing_uplift_multiplier_us", REJECTED),
    ("regional_endpoint_uplift_multiplier", REJECTED),
    ("base_model", REJECTED),
    ("model_info", REJECTED),
    ("max_budget", REJECTED),
    ("budget_duration", REJECTED),
    ("cost_per_query", REJECTED),
    ("gcs_bucket_name", REJECTED),
    ("gcs_path_service_account", REJECTED),
    ("langsmith_api_key", REJECTED),
    ("langsmith_project", REJECTED),
    ("langsmith_base_url", REJECTED),
    ("langsmith_sampling_rate", REJECTED),
    ("langsmith_tenant_id", REJECTED),
    ("humanloop_api_key", REJECTED),
    ("arize_api_key", REJECTED),
    ("arize_space_key", REJECTED),
    ("arize_space_id", REJECTED),
    ("arize_success_sampling_rate", REJECTED),
    ("arize_error_sampling_rate", REJECTED),
    ("arize_otlp_protocol", REJECTED),
    ("posthog_api_key", REJECTED),
    ("posthog_api_url", REJECTED),
    ("wandb_api_key", REJECTED),
    ("weave_project_id", REJECTED),
    ("dd_api_key", REJECTED),
    ("dd_site", REJECTED),
    ("dd_agent_host", REJECTED),
    ("dd_agent_port", REJECTED),
    ("newrelic_api_key", REJECTED),
    ("newrelic_region", REJECTED),
    ("signoz_ingestion_endpoint", REJECTED),
    ("signoz_ingestion_key", REJECTED),
    ("callbacks", REJECTED),
    ("service_callback", REJECTED),
    ("logger_fn", REJECTED),
    ("litellm_disabled_callbacks", REJECTED),
    ("turn_off_message_logging", L_REDACT),
    ("no-log", L_REDACT),
    ("litellm_request_debug", REJECTED),
    ("verbose", REJECTED),
    ("log_client_error_tracebacks", REJECTED),
    // 13.9
    ("proxy_server_request", REJECTED),
    ("secret_fields", REJECTED),
    ("standard_logging_object", REJECTED),
    ("litellm_call_id", REJECTED),
    ("litellm_logging_obj", REJECTED),
    ("weights", REJECTED),
    ("_router_weights", REJECTED),
    ("_encrypted_content_affinity_pinned", REJECTED),
    ("fallback_depth", REJECTED),
    ("max_fallbacks", REJECTED),
    ("attempted_targets", REJECTED),
    ("_target_order", REJECTED),
    ("_excluded_deployment_ids", REJECTED),
    ("_retry_skipped_deployment_ids", REJECTED),
    ("routing_decision", REJECTED),
    ("client_side_timeout", REJECTED),
    ("max_agentic_loops", REJECTED),
    ("_headroom_request_context", REJECTED),
    ("_agentic_loop_depth", REJECTED),
    ("_agentic_loop_fingerprints", REJECTED),
    ("_agentic_loop_api_surface", REJECTED),
    ("_code_interpreter_interception_active", REJECTED),
    ("_code_interpreter_interception_sandbox_key", REJECTED),
    ("_code_interpreter_interception_session_scoped", REJECTED),
    ("_code_interpreter_interception_converted_stream", REJECTED),
    ("_code_interpreter_interception_stream_options", REJECTED),
    ("_websearch_interception_emit_native_blocks", REJECTED),
    ("_websearch_interception_converted_stream", REJECTED),
    ("_websearch_interception_stream_options", REJECTED),
    ("_headroom_interception_converted_stream", REJECTED),
    ("_headroom_interception_stream_options", REJECTED),
    ("model_file_id_mapping", REJECTED),
    ("addressed_response_id", REJECTED),
    ("_litellm_addressed_response_id", REJECTED),
    ("stream_usage_injected", REJECTED),
    ("_litellm_stream_usage_injected", REJECTED),
    ("strip_stream_usage", REJECTED),
    ("_litellm_strip_stream_usage", REJECTED),
];

#[test]
fn legacy_root_fields_name_their_replacement() {
    for (old, new) in LEGACY {
        assert_eq!(legacy::replacement_of(old), Some(*new), "{old}");
    }
    assert_eq!(legacy::FIELDS.len(), LEGACY.len());
    // families named with `*` or "all fields of" in A.3.13
    for old in [
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_region_name",
        "aws_role_name",
        "aws_bedrock_runtime_endpoint",
        "langfuse_public_key",
        "langfuse_secret_key",
        "langfuse_host",
        "auto_router_config",
        "complexity_router_default_model",
        "adaptive_router_config",
        "quality_router_default_model",
        "anthropic_federation_rule_id",
        "openai_identity_provider_id",
        "input_cost_per_token",
        "output_cost_per_token",
        "output_cost_per_second_1080p",
        "cache_read_input_token_cost",
        "cache_creation_input_token_cost_above_1hr",
    ] {
        assert_eq!(legacy::replacement_of(old), Some(REJECTED), "{old}");
    }
    assert_eq!(legacy::PREFIX_FAMILIES.len(), 8);
    assert_eq!(legacy::INFIX_FAMILIES.len(), 2);
    // wire-protocol parameters are not legacy controls
    for wire in [
        "model",
        "messages",
        "metadata",
        "user",
        "temperature",
        "max_tokens",
        "stream",
        "aws",
        "cost",
    ] {
        assert_eq!(legacy::replacement_of(wire), None, "{wire}");
    }
}

#[test]
fn parse_accepts_every_field() {
    let header_only = headers(&[
        ("x-litellm-min-quality-tier", "2"),
        ("x-litellm-adaptive-router-model", "m"),
        ("x-litellm-agent-id", "a"),
        ("x-litellm-semantic-filter", "on"),
        ("x-litellm-semantic-filter-tools", "t1, t2"),
    ]);
    let every = json!({
        "fallbacks": ["a"],
        "context_window_fallbacks": ["b"],
        "content_policy_fallbacks": ["c"],
        "disable_fallbacks": true,
        "num_retries": 2,
        "timeout": 1.5,
        "stream_timeout": 3,
        "keepalive_seconds": 10,
        "priority": "low",
        "deployment_id": DEPLOYMENT,
        "fastest_response": false,
        "region": "eu",
        "tags": ["t"],
        "session_id": "s",
        "cache": { "no_cache": true, "no_store": false, "ttl": 60, "max_age": 30 },
        "metadata": { "a": 1 },
        "spend_metadata": { "b": 2 },
        "trace": {
            "name": "n", "user_id": "u", "version": "v", "release": "r",
            "metadata": { "m": 1 }, "mask_input": true, "mask_output": true
        },
        "end_user": "e",
        "drop_params": true,
        "drop": ["logprobs"],
        "upstream_headers": { "anthropic-beta": "x" },
        "response": { "merge_reasoning": true, "signature_in_tool_call_id": false, "validate_json_schema": true },
        "mock": { "response": "hi", "tool_calls": [{ "id": "t" }], "timeout": false },
        "fault_injection": { "kind": "rate_limit", "attempts": 2 },
        "credentials": { "api_key": "k", "api_base": "https://api.example.com" },
        "logging": { "redact": true },
        "search_tool": "web",
        "disable_integrations": ["no-log"],
        "include_guardrail_response": true
    });
    let parsed = parse_controls(&header_only, Some(&every)).unwrap();
    let obj = |v: Value| match v {
        Value::Object(m) => m,
        other => panic!("not an object: {other}"),
    };
    let expected = RequestControls {
        fallbacks: vec![name("a")],
        context_window_fallbacks: vec![name("b")],
        content_policy_fallbacks: vec![name("c")],
        disable_fallbacks: Some(true),
        num_retries: Some(2),
        timeout: Some(Duration::from_millis(1_500)),
        stream_timeout: Some(Duration::from_secs(3)),
        keepalive_seconds: Some(Duration::from_secs(10)),
        priority: Some(name("low")),
        deployment_id: Some(DeploymentId::new(Ulid::from_string(DEPLOYMENT).unwrap())),
        fastest_response: Some(false),
        region: Some(name("eu")),
        tags: vec![name("t")],
        session_id: Some(name("s")),
        cache: CacheControls {
            no_cache: Some(true),
            no_store: Some(false),
            ttl: Some(Duration::from_secs(60)),
            max_age: Some(Duration::from_secs(30)),
        },
        metadata: Some(obj(json!({ "a": 1 }))),
        spend_metadata: Some(obj(json!({ "b": 2 }))),
        trace: TraceControls {
            name: Some(name("n")),
            user_id: Some(name("u")),
            version: Some(name("v")),
            release: Some(name("r")),
            metadata: Some(obj(json!({ "m": 1 }))),
            mask_input: Some(true),
            mask_output: Some(true),
        },
        end_user: Some(name("e")),
        drop_params: Some(true),
        drop: vec![name("logprobs")],
        upstream_headers: BTreeMap::from([(name("anthropic-beta"), name("x"))]),
        response: ResponseControls {
            merge_reasoning: Some(true),
            signature_in_tool_call_id: Some(false),
            validate_json_schema: Some(true),
        },
        mock: Some(MockControls {
            response: Some(name("hi")),
            tool_calls: Some(vec![json!({ "id": "t" })]),
            timeout: Some(false),
        }),
        fault_injection: Some(FaultInjection {
            kind: FaultKind::RateLimit,
            attempts: NonZeroU32::new(2).unwrap(),
        }),
        credentials: Some(RequestCredentials {
            api_key: SecretValue::new("k"),
            api_base: Some("https://api.example.com".parse().unwrap()),
        }),
        logging: LoggingControls { redact: Some(true) },
        search_tool: Some(name("web")),
        disable_integrations: DisabledIntegrations {
            no_log: true,
            ..DisabledIntegrations::default()
        },
        include_guardrail_response: Some(true),
        headers: HeaderControls {
            min_quality_tier: Some(name("2")),
            adaptive_router_model: Some(name("m")),
            agent_id: Some(name("a")),
            semantic_filter: Some(name("on")),
            semantic_filter_tools: vec![name("t1"), name("t2")],
        },
        guardrails: Default::default(),
    };
    assert_eq!(parsed, expected);

    let used: Vec<ControlField> = check_controls(&parsed, &permissive())
        .unwrap()
        .into_iter()
        .map(|u| {
            assert_eq!(u.rule, rule_of(u.field));
            u.field
        })
        .collect();
    let all_but: Vec<ControlField> = ControlField::ALL
        .iter()
        .copied()
        .filter(|f| {
            !matches!(
                f,
                ControlField::CacheNamespace
                    | ControlField::LoggingRedactOptOut
                    | ControlField::SemanticFilterOptOut
            )
        })
        .collect();
    assert_eq!(used, all_but);
    assert_eq!(body(json!({})).unwrap(), RequestControls::default());
    assert_eq!(
        parse_controls(&[], None).unwrap(),
        RequestControls::default()
    );
}

#[test]
fn headers_carry_scalars_and_comma_lists() {
    let parsed = from_headers(&[
        ("x-litellm-fallbacks", "a, b"),
        ("x-litellm-context-window-fallbacks", "c"),
        ("x-litellm-content-policy-fallbacks", "d"),
        ("x-litellm-disable-fallbacks", "true"),
        ("X-LiteLLM-Num-Retries", "2"),
        ("x-litellm-timeout", "1.5"),
        ("x-litellm-stream-timeout", "3"),
        ("x-litellm-keepalive-seconds", "10"),
        ("x-litellm-priority", "low"),
        ("x-litellm-deployment-id", DEPLOYMENT),
        ("x-litellm-fastest-response", "false"),
        ("x-litellm-region", "eu"),
        ("x-litellm-tags", "t1,,t2 "),
        ("x-litellm-session-id", "s"),
        ("x-litellm-end-user-id", "e"),
        ("x-litellm-drop-params", "false"),
        ("x-litellm-drop", "logprobs,top_logprobs"),
        ("x-litellm-search-tool", "web"),
        ("authorization", "Bearer not-a-control"),
        ("x-litellm-api-key", "sk-auth"),
        ("x-litellm-trace-id", "t"),
        ("x-litellm-agent-id", "a"),
        ("x-litellm-semantic-filter", "on"),
        ("x-litellm-semantic-filter-tools", "x"),
        ("x-litellm-min-quality-tier", "1"),
        ("x-litellm-adaptive-router-model", "m"),
    ])
    .unwrap();
    let expected = RequestControls {
        fallbacks: vec![name("a"), name("b")],
        context_window_fallbacks: vec![name("c")],
        content_policy_fallbacks: vec![name("d")],
        disable_fallbacks: Some(true),
        num_retries: Some(2),
        timeout: Some(Duration::from_millis(1_500)),
        stream_timeout: Some(Duration::from_secs(3)),
        keepalive_seconds: Some(Duration::from_secs(10)),
        priority: Some(name("low")),
        deployment_id: Some(DeploymentId::new(Ulid::from_string(DEPLOYMENT).unwrap())),
        fastest_response: Some(false),
        region: Some(name("eu")),
        tags: vec![name("t1"), name("t2")],
        session_id: Some(name("s")),
        end_user: Some(name("e")),
        drop_params: Some(false),
        drop: vec![name("logprobs"), name("top_logprobs")],
        search_tool: Some(name("web")),
        headers: HeaderControls {
            min_quality_tier: Some(name("1")),
            adaptive_router_model: Some(name("m")),
            agent_id: Some(name("a")),
            semantic_filter: Some(name("on")),
            semantic_filter_tools: vec![name("x")],
        },
        ..RequestControls::default()
    };
    assert_eq!(parsed, expected);

    for header in [
        "x-litellm-metadata",
        "x-litellm-spend-metadata",
        "x-litellm-cache",
        "x-litellm-credentials",
        "x-litellm-api-base",
        "x-litellm-mock",
        "x-litellm-end-user",
        "x-litellm-num_retries",
    ] {
        assert_eq!(
            from_headers(&[(header, "1")]),
            Err(ControlError::Unknown {
                name: name(header),
                replacement: None
            }),
            "{header}"
        );
    }
    for (header, successor) in [
        ("x-litellm-customer-id", "x-litellm-end-user-id"),
        ("X-LiteLLM-Spend-Logs-Metadata", "litellm.spend_metadata"),
        (
            "x-litellm-enable-message-redaction",
            "litellm.logging.redact",
        ),
        (
            "X-LiteLLM-Disable-Callbacks",
            "x-litellm-disable-integrations",
        ),
    ] {
        let err = from_headers(&[(header, "1")]).unwrap_err();
        assert_eq!(
            err,
            ControlError::Unknown {
                name: header.to_ascii_lowercase(),
                replacement: Some(successor)
            }
        );
        assert!(err.to_string().contains(successor), "{err}");
    }
    assert_eq!(legacy::HEADERS.len(), 4);
    // header-only controls take no body key
    for key in ["x-litellm-agent-id", "agent_id", "min_quality_tier"] {
        assert_eq!(
            body(json!({ key: "a" })),
            Err(ControlError::Unknown {
                name: name(key),
                replacement: None
            }),
            "{key}"
        );
    }
    assert_eq!(
        from_headers(&[("x-litellm-agent-id", "a"), ("x-litellm-agent-id", "b")]),
        Err(ControlError::Conflict {
            name: name("x-litellm-agent-id")
        })
    );
    for (header, value, field) in [
        ("x-litellm-num-retries", "two", "num_retries"),
        ("x-litellm-num-retries", "-1", "num_retries"),
        ("x-litellm-disable-fallbacks", "yes", "disable_fallbacks"),
        ("x-litellm-timeout", "soon", "timeout"),
        ("x-litellm-tags", " , ", "tags"),
        ("x-litellm-priority", " ", "priority"),
        ("x-litellm-deployment-id", "nope", "deployment_id"),
    ] {
        assert_eq!(
            from_headers(&[(header, value)]),
            Err(ControlError::Invalid { name: name(field) }),
            "{header}: {value}"
        );
    }
}

#[test]
fn header_body_conflict_is_400() {
    let both = |h: &[(&str, &str)], b: Value| parse_controls(&headers(h), Some(&b));
    assert_eq!(
        both(
            &[("x-litellm-num-retries", "2")],
            json!({ "num_retries": 3 })
        ),
        Err(ControlError::Conflict {
            name: name("num_retries")
        })
    );
    assert_eq!(
        both(&[("x-litellm-tags", "a,b")], json!({ "tags": ["b", "a"] })),
        Err(ControlError::Conflict { name: name("tags") })
    );
    assert_eq!(
        both(
            &[("x-litellm-end-user-id", "x")],
            json!({ "end_user": "y" })
        ),
        Err(ControlError::Conflict {
            name: name("end_user")
        })
    );
    assert_eq!(
        from_headers(&[
            ("x-litellm-priority", "low"),
            ("x-litellm-priority", "high")
        ]),
        Err(ControlError::Conflict {
            name: name("priority")
        })
    );
    // equal values in both places are one value, compared after typing
    let same = both(
        &[
            ("x-litellm-num-retries", "2"),
            ("x-litellm-timeout", "2"),
            ("x-litellm-tags", "a, b"),
        ],
        json!({ "num_retries": 2, "timeout": 2.0, "tags": ["a", "b"] }),
    )
    .unwrap();
    assert_eq!(same.num_retries, Some(2));
    assert_eq!(same.timeout, Some(Duration::from_secs(2)));
    assert_eq!(same.tags, vec![name("a"), name("b")]);
    // a parameter in only one place is taken from there
    let split = both(
        &[("x-litellm-num-retries", "1")],
        json!({ "priority": "low" }),
    )
    .unwrap();
    assert_eq!(split.num_retries, Some(1));
    assert_eq!(split.priority, Some(name("low")));
}

#[test]
fn unknown_litellm_field_is_400() {
    for (v, field, replacement) in [
        (json!({ "foo": 1 }), "foo", None),
        (json!({ "cache": { "foo": true } }), "cache.foo", None),
        (json!({ "mock": { "respons": "x" } }), "mock.respons", None),
        (
            json!({ "trace": { "metadata": {}, "tags": "x" } }),
            "trace.tags",
            None,
        ),
        (json!({ "guardrails": ["g"] }), "guardrails", None),
        (
            json!({ "guardrail_config": { "g": { "threshold": 0 } } }),
            "guardrail_config",
            None,
        ),
        (
            json!({ "api_base": "https://x.example" }),
            "api_base",
            Some("litellm.credentials.api_base"),
        ),
        (
            json!({ "mock_response": "x" }),
            "mock_response",
            Some("litellm.mock"),
        ),
        (
            json!({ "request_timeout": 1 }),
            "request_timeout",
            Some("litellm.timeout"),
        ),
        (
            json!({ "headers": {} }),
            "headers",
            Some("litellm.upstream_headers"),
        ),
    ] {
        let err = body(v).unwrap_err();
        assert_eq!(
            err,
            ControlError::Unknown {
                name: name(field),
                replacement
            },
            "{field}"
        );
        if let Some(successor) = replacement {
            assert!(err.to_string().contains(successor), "{err}");
        }
    }
    for (v, field) in [
        (json!({ "_router_weights": {} }), "_router_weights"),
        (
            json!({ "proxy_server_request": {} }),
            "proxy_server_request",
        ),
        (json!({ "max_retries": 1 }), "max_retries"),
        (json!({ "cache": { "namespace": "n" } }), "cache.namespace"),
    ] {
        assert_eq!(
            body(v),
            Err(ControlError::Rejected { name: name(field) }),
            "{field}"
        );
    }
    for (v, field) in [
        (json!("x"), "litellm"),
        (json!({ "num_retries": "3" }), "num_retries"),
        (json!({ "num_retries": -1 }), "num_retries"),
        (json!({ "timeout": -0.5 }), "timeout"),
        (json!({ "tags": ["a", 1] }), "tags"),
        (json!({ "metadata": [1] }), "metadata"),
        (
            json!({ "upstream_headers": { "a": 1 } }),
            "upstream_headers.a",
        ),
        (
            json!({ "fault_injection": { "kind": "timeout", "attempts": 1 } }),
            "fault_injection.kind",
        ),
        (
            json!({ "fault_injection": { "kind": "rate_limit", "attempts": 0 } }),
            "fault_injection.attempts",
        ),
        (
            json!({ "credentials": { "api_key": "k", "api_base": "not a url" } }),
            "credentials.api_base",
        ),
        (json!({ "logging": { "redact": "yes" } }), "logging.redact"),
    ] {
        assert_eq!(
            body(v),
            Err(ControlError::Invalid { name: name(field) }),
            "{field}"
        );
    }
}

#[test]
fn narrow_rejects_widening() {
    let c = ctx();
    let widening = |field: &str| Err(ControlError::Widening { name: name(field) });
    let used = |v: Value| check(v, &c).map(|u| u.into_iter().map(|u| u.field).collect::<Vec<_>>());
    assert_eq!(
        used(json!({ "num_retries": 3 })),
        Ok(vec![ControlField::NumRetries])
    );
    assert_eq!(
        check(json!({ "num_retries": 4 }), &c),
        widening("num_retries")
    );
    // rejected, never clamped to the limit
    assert_eq!(
        body(json!({ "num_retries": 4 })).unwrap().num_retries,
        Some(4)
    );
    assert!(check(json!({ "timeout": 60 }), &c).is_ok());
    assert_eq!(check(json!({ "timeout": 60.001 }), &c), widening("timeout"));
    // stream_timeout maps to both ttft (30 s) and idle (20 s)
    assert!(check(json!({ "stream_timeout": 20 }), &c).is_ok());
    assert_eq!(
        check(json!({ "stream_timeout": 20.5 }), &c),
        widening("stream_timeout")
    );
    let long_idle = ControlContext {
        group_timeouts: Timeouts {
            idle: Duration::from_secs(90),
            ..c.group_timeouts
        },
        ..ctx()
    };
    assert!(check(json!({ "stream_timeout": 30 }), &long_idle).is_ok());
    assert_eq!(
        check(json!({ "stream_timeout": 31 }), &long_idle),
        widening("stream_timeout")
    );
    assert!(check(json!({ "cache": { "ttl": 600 } }), &c).is_ok());
    assert_eq!(
        check(json!({ "cache": { "ttl": 601 } }), &c),
        widening("cache.ttl")
    );
    let no_group_ttl = ControlContext {
        group_cache_ttl: None,
        ..ctx()
    };
    assert!(check(json!({ "cache": { "ttl": 601 } }), &no_group_ttl).is_ok());
    assert!(check(json!({ "region": "eu" }), &c).is_ok());
    assert_eq!(check(json!({ "region": "us" }), &c), widening("region"));
    let any_region = ControlContext {
        key_regions: None,
        ..ctx()
    };
    assert!(check(json!({ "region": "us" }), &any_region).is_ok());
    assert!(check(json!({ "fastest_response": false }), &c).is_ok());
    assert_eq!(
        check(json!({ "fastest_response": true }), &c),
        widening("fastest_response")
    );
    assert!(
        check(
            json!({ "trace": { "mask_input": true, "mask_output": true } }),
            &c
        )
        .is_ok()
    );
    assert_eq!(
        check(json!({ "trace": { "mask_input": false } }), &c),
        widening("trace.mask_input")
    );
    assert_eq!(
        check(json!({ "trace": { "mask_output": false } }), &c),
        widening("trace.mask_output")
    );
    assert_eq!(
        used(json!({ "logging": { "redact": true } })),
        Ok(vec![ControlField::LoggingRedact])
    );
}

#[test]
fn capability_without_grant_is_rejected() {
    let cases = [
        (
            json!({ "deployment_id": DEPLOYMENT }),
            "deployment_id",
            Capability::DeploymentPin,
            ControlField::DeploymentId,
        ),
        (
            json!({ "mock": { "response": "hi" } }),
            "mock",
            Capability::Mock,
            ControlField::Mock,
        ),
        (
            json!({ "credentials": { "api_key": "k" } }),
            "credentials",
            Capability::ByokRequest,
            ControlField::Credentials,
        ),
        (
            json!({ "logging": { "redact": false } }),
            "logging.redact",
            Capability::RedactionOptOut,
            ControlField::LoggingRedactOptOut,
        ),
    ];
    for (v, field, cap, control) in cases {
        let rule = ControlRule::Capability(cap);
        assert_eq!(
            check(v.clone(), &ctx()),
            Err(ControlError::NotPermitted {
                name: name(field),
                rule
            }),
            "{field}"
        );
        let others = ControlContext {
            capabilities: permissive()
                .capabilities
                .into_iter()
                .filter(|c| *c != cap)
                .collect(),
            ..permissive()
        };
        assert_eq!(
            check(v.clone(), &others),
            Err(ControlError::NotPermitted {
                name: name(field),
                rule
            }),
            "{field}"
        );
        let granted = ControlContext {
            capabilities: BTreeSet::from([cap]),
            ..ctx()
        };
        assert_eq!(
            check(v, &granted),
            Ok(vec![UsedControl {
                field: control,
                rule
            }])
        );
    }
}

#[test]
fn group_opt_requires_flag() {
    let cases = [
        (
            json!({ "fallbacks": ["a"] }),
            "fallbacks",
            GroupFlag::RequestFallbacks,
        ),
        (
            json!({ "context_window_fallbacks": ["a"] }),
            "context_window_fallbacks",
            GroupFlag::RequestFallbacks,
        ),
        (
            json!({ "content_policy_fallbacks": ["a"] }),
            "content_policy_fallbacks",
            GroupFlag::RequestFallbacks,
        ),
        (
            json!({ "keepalive_seconds": 5 }),
            "keepalive_seconds",
            GroupFlag::ClientKeepalive,
        ),
        (
            json!({ "drop_params": true }),
            "drop_params",
            GroupFlag::ClientDropParams,
        ),
    ];
    for (v, field, flag) in cases {
        let rule = ControlRule::GroupOpt(flag);
        let others = ControlContext {
            group_flags: permissive()
                .group_flags
                .into_iter()
                .filter(|f| *f != flag)
                .collect(),
            ..permissive()
        };
        assert_eq!(
            check(v.clone(), &others),
            Err(ControlError::NotPermitted {
                name: name(field),
                rule
            }),
            "{field}"
        );
        let opted = ControlContext {
            group_flags: BTreeSet::from([flag]),
            ..ctx()
        };
        assert_eq!(check(v, &opted).map(|u| u.len()), Ok(1), "{field}");
    }
    // an empty list is no request
    assert_eq!(check(json!({ "fallbacks": [] }), &ctx()), Ok(vec![]));

    let hints = ControlRule::GroupOpt(GroupFlag::SmartRoutingHints);
    let opted = ControlContext {
        group_flags: BTreeSet::from([GroupFlag::SmartRoutingHints]),
        ..ctx()
    };
    for (header, field) in [
        ("x-litellm-min-quality-tier", ControlField::MinQualityTier),
        (
            "x-litellm-adaptive-router-model",
            ControlField::AdaptiveRouterModel,
        ),
    ] {
        let parsed = from_headers(&[(header, "v")]).unwrap();
        assert_eq!(
            check_controls(&parsed, &ctx()),
            Err(ControlError::NotPermitted {
                name: name(header),
                rule: hints
            }),
            "{header}"
        );
        assert_eq!(
            check_controls(&parsed, &opted),
            Ok(vec![UsedControl { field, rule: hints }]),
            "{header}"
        );
    }
}

#[test]
fn fallback_lists_hold_at_most_five() {
    let five = json!(["a", "b", "c", "d", "e"]);
    let six = json!(["a", "b", "c", "d", "e", "f"]);
    for field in [
        "fallbacks",
        "context_window_fallbacks",
        "content_policy_fallbacks",
    ] {
        assert!(body(json!({ field: five })).is_ok(), "{field}");
        assert_eq!(
            body(json!({ field: six })),
            Err(ControlError::TooLarge {
                name: name(field),
                max: 5
            }),
            "{field}"
        );
    }
    assert_eq!(
        from_headers(&[("x-litellm-fallbacks", "a,b,c,d,e,f")]),
        Err(ControlError::TooLarge {
            name: name("fallbacks"),
            max: 5
        })
    );
}

#[test]
fn fault_injection_needs_platform_switch() {
    let v = json!({ "fault_injection": { "kind": "server_error", "attempts": 1 } });
    let capable = ControlContext {
        capabilities: BTreeSet::from([Capability::Mock]),
        ..ctx()
    };
    assert_eq!(
        check(v.clone(), &capable),
        Err(ControlError::Rejected {
            name: name("fault_injection")
        })
    );
    let switched = ControlContext {
        platform_allow_fault_injection: true,
        ..ctx()
    };
    assert_eq!(
        check(v.clone(), &switched),
        Err(ControlError::NotPermitted {
            name: name("fault_injection"),
            rule: ControlRule::Capability(Capability::Mock)
        })
    );
    let both = ControlContext {
        platform_allow_fault_injection: true,
        ..capable
    };
    assert_eq!(check(v, &both).map(|u| u.len()), Ok(1));
    for (kind, expected) in [
        ("rate_limit", FaultKind::RateLimit),
        ("context_window", FaultKind::ContextWindow),
        ("content_policy", FaultKind::ContentPolicy),
        ("server_error", FaultKind::ServerError),
    ] {
        let parsed = body(json!({ "fault_injection": { "kind": kind, "attempts": 3 } })).unwrap();
        assert_eq!(parsed.fault_injection.map(|f| f.kind), Some(expected));
    }
}

#[test]
fn priority_accepted_iff_effective_class_applies_it() {
    let widening = Err(ControlError::Widening {
        name: name("priority"),
    });
    let accepted = Ok(vec![UsedControl {
        field: ControlField::Priority,
        rule: ControlRule::Narrow,
    }]);
    let with = |priority: PriorityInputs| ControlContext { priority, ..ctx() };
    let no_class = with(PriorityInputs {
        key: None,
        ..key_class("high")
    });
    let team_low = with(PriorityInputs {
        team: Some(name("low")),
        ..key_class("high")
    });
    // shares: high 0.5, default 0.25, low 0.1; key may request high and low;
    // base = team, else key, else `default` (D9)
    let cases = [
        (ctx(), "low", true),
        (ctx(), "high", true),
        (ctx(), "default", false),
        (ctx(), "gold", false),
        (no_class.clone(), "low", true),
        (no_class.clone(), "high", false),
        (team_low.clone(), "low", true),
        (team_low, "high", false),
        (with(key_class("gold")), "low", false),
    ];
    for (c, requested, ok) in cases {
        let expected = if ok {
            accepted.clone()
        } else {
            widening.clone()
        };
        assert_eq!(
            check(json!({ "priority": requested }), &c),
            expected,
            "{requested} {:?}",
            c.priority
        );
        assert_eq!(
            parse_controls(&headers(&[("x-litellm-priority", requested)]), None)
                .and_then(|r| check_controls(&r, &c)),
            expected,
            "header {requested} {:?}",
            c.priority
        );
    }
    assert_eq!(check(json!({}), &no_class), Ok(vec![]));
}

#[test]
fn metadata_size_limits() {
    assert!(body(json!({ "metadata": padded(16 * 1024) })).is_ok());
    assert_eq!(
        body(json!({ "metadata": padded(16 * 1024 + 1) })),
        Err(ControlError::TooLarge {
            name: name("metadata"),
            max: 16 * 1024
        })
    );
    assert!(body(json!({ "spend_metadata": padded(4 * 1024) })).is_ok());
    assert_eq!(
        body(json!({ "spend_metadata": padded(4 * 1024 + 1) })),
        Err(ControlError::TooLarge {
            name: name("spend_metadata"),
            max: 4 * 1024
        })
    );
    // the two budgets are independent
    assert!(
        body(json!({ "metadata": padded(16 * 1024), "spend_metadata": padded(4 * 1024) })).is_ok()
    );
}

#[test]
fn trace_metadata_tags_and_ids_are_capped() {
    let too_large = |field: &str, max: usize| {
        Err(ControlError::TooLarge {
            name: name(field),
            max,
        })
    };
    assert!(body(json!({ "trace": { "metadata": padded(4 * 1024) } })).is_ok());
    assert_eq!(
        body(json!({ "trace": { "metadata": padded(4 * 1024 + 1) } })),
        too_large("trace.metadata", 4 * 1024)
    );
    let tags = |n: usize| (0..n).map(|i| format!("t{i}")).collect::<Vec<_>>();
    assert_eq!(
        body(json!({ "tags": tags(32) })).map(|c| c.tags.len()),
        Ok(32)
    );
    assert_eq!(body(json!({ "tags": tags(33) })), too_large("tags", 32));
    let id = |len: usize| "a".repeat(len);
    for (key, field) in [("end_user", "end_user"), ("session_id", "session_id")] {
        assert!(body(json!({ key: id(256) })).is_ok(), "{key}");
        assert_eq!(
            body(json!({ key: id(257) })),
            too_large(field, 256),
            "{key}"
        );
    }
    assert!(body(json!({ "tags": ["t", id(256)] })).is_ok());
    assert_eq!(
        body(json!({ "tags": ["t", id(257)] })),
        too_large("tags", 256)
    );
    // bytes, not chars: 128 two-byte chars fit, 129 do not
    assert!(body(json!({ "end_user": "é".repeat(128) })).is_ok());
    assert_eq!(
        body(json!({ "end_user": "é".repeat(129) })),
        too_large("end_user", 256)
    );
    assert_eq!(
        from_headers(&[("x-litellm-end-user-id", &id(257))]),
        too_large("end_user", 256)
    );
}

#[test]
fn reserved_metadata_keys_rejected() {
    for key in [
        "attempted_fallbacks",
        "original_model_group",
        "previous_models",
        "request_retry_count",
        "applied_guardrails",
        "standard_logging_guardrail_information",
        "disable_global_guardrails",
        "routing_decision",
        "model_info",
        "user_api_key_team_id",
        "user_api_key_hash",
    ] {
        assert_eq!(
            body(json!({ "metadata": { key: "x", "app": "ok" } })),
            Err(ControlError::Rejected {
                name: format!("metadata.{key}")
            }),
            "{key}"
        );
    }
    assert!(body(json!({ "metadata": { "app": "ok", "user": "u", "session_id": "s" } })).is_ok());
}

#[test]
fn cloud_credential_fields_rejected() {
    for field in [
        "aws_access_key_id",
        "aws_secret_access_key",
        "vertex_credentials",
        "azure_ad_token",
        "tenant_id",
        "client_secret",
        "litellm_credential_name",
    ] {
        assert_eq!(
            body(json!({ "credentials": { "api_key": "k", field: "x" } })),
            Err(ControlError::Rejected {
                name: format!("credentials.{field}")
            }),
            "{field}"
        );
        assert_eq!(legacy::replacement_of(field), Some(REJECTED), "{field}");
    }
    // api_base without api_key would send the platform credential to the caller's host
    assert_eq!(
        body(json!({ "credentials": { "api_base": "https://x.example" } })),
        Err(ControlError::Invalid {
            name: name("credentials")
        })
    );
}

#[test]
fn upstream_headers_never_carry_auth_or_framing() {
    let never = [
        // auth and keys
        "authorization",
        "Authorization",
        "x-api-key",
        "api-key",
        "anthropic-api-key",
        "ocp-apim-subscription-key",
        "cookie",
        "cookie2",
        // proxy-* prefix
        "proxy-authorization",
        "proxy-connection",
        "Proxy-Authenticate-Extra",
        // framing and hop-by-hop
        "host",
        "content-length",
        "content-type",
        "content-encoding",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "te",
        "trailer",
        "upgrade",
        "expect",
        // forwarding and spoofing
        "forwarded",
        "via",
        "x-real-ip",
        "x-forwarded-for",
        "X-Forwarded-Host",
        // billing and identity
        "openai-organization",
        "openai-project",
        "x-goog-user-project",
        // cloud signing prefixes
        "x-goog-api-key",
        "x-amz-security-token",
        "x-amz-date",
        "x-amz-content-sha256",
        "x-ms-client-request-id",
        "x-litellm-tags",
    ];
    for header in never {
        assert!(is_never_forwarded(header), "{header}");
        assert_eq!(
            body(json!({ "upstream_headers": { header: "v" } })),
            Err(ControlError::Rejected {
                name: format!("upstream_headers.{header}")
            }),
            "{header}"
        );
    }
    // prefixes match at the start only, exact names exactly
    for header in [
        "anthropic-beta",
        "OpenAI-Beta",
        "x-proxy-id",
        "my-x-amz-tag",
        "x-msg-id",
        "x-goo",
        "hosts",
        "content-language",
        "openai-organization-hint",
        "x-request-id",
    ] {
        assert!(!is_never_forwarded(header), "{header}");
        assert!(
            body(json!({ "upstream_headers": { header: "v" } })).is_ok(),
            "{header}"
        );
    }
    let invalid = |field: &str| Err(ControlError::Invalid { name: name(field) });
    for bad_name in ["", "a b", "a:b", "a\r\nb", "x(y)", "é", "a\"b", "a/b"] {
        assert_eq!(
            body(json!({ "upstream_headers": { bad_name: "v" } })),
            invalid("upstream_headers"),
            "{bad_name:?}"
        );
    }
    assert!(body(json!({ "upstream_headers": { "a!#$%&'*+-.^_`|~9": "v" } })).is_ok());
    for bad_value in ["a\rb", "a\nb", "a\0b", "v\r\nx-api-key: k"] {
        assert_eq!(
            body(json!({ "upstream_headers": { "anthropic-beta": bad_value } })),
            invalid("upstream_headers.anthropic-beta"),
            "{bad_value:?}"
        );
    }
    assert!(body(json!({ "upstream_headers": { "anthropic-beta": "a\tb c" } })).is_ok());
}

#[test]
fn byok_api_base_format_is_checked() {
    let base = |url: &str| body(json!({ "credentials": { "api_key": "k", "api_base": url } }));
    for url in [
        "https://api.example.com",
        "http://10.0.0.1:8080/v1",
        "https://[::1]/v1/",
        "HTTPS://API.example.com/openai",
    ] {
        assert!(base(url).is_ok(), "{url}");
    }
    for url in [
        "ftp://api.example.com",
        "file:///etc/passwd",
        "unix:/var/run/x.sock",
        "data:text/plain,x",
        "https://user@api.example.com",
        "https://user:pw@api.example.com",
        "https://:pw@api.example.com",
        "https://api.example.com/v1?key=k",
        "https://api.example.com/v1?",
        "https://api.example.com/v1#frag",
        "https://api.example.com/v1#",
    ] {
        assert_eq!(
            base(url),
            Err(ControlError::Invalid {
                name: name("credentials.api_base")
            }),
            "{url}"
        );
    }
}

#[test]
fn byok_debug_hides_userinfo_and_query() {
    let creds = RequestCredentials {
        api_key: SecretValue::new("sk-SECRET"),
        api_base: Some(
            "https://alice:pw-SECRET@api.example.com:8443/v1?key=q-SECRET#f-SECRET"
                .parse()
                .unwrap(),
        ),
    };
    let shown = format!("{creds:?}");
    for secret in ["SECRET", "alice", "key=", "#f"] {
        assert!(!shown.contains(secret), "{shown}");
    }
    assert!(shown.contains("https://api.example.com:8443/v1"), "{shown}");
    let controls = RequestControls {
        credentials: Some(creds),
        ..RequestControls::default()
    };
    assert!(!format!("{controls:?}").contains("SECRET"));
}

#[test]
fn drop_cannot_remove_n_or_output_limits() {
    for param in [
        "n",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
    ] {
        assert_eq!(
            body(json!({ "drop": ["logprobs", param] })),
            Err(ControlError::Rejected {
                name: format!("drop.{param}")
            }),
            "{param}"
        );
    }
    assert!(body(json!({ "drop": ["logprobs", "response_format.strict"] })).is_ok());
}

#[test]
fn request_credentials_never_leak() {
    const KEY: &str = "sk-live-SECRET-9f3a";
    let parsed =
        body(json!({ "credentials": { "api_key": KEY, "api_base": "https://api.example.com" } }))
            .unwrap();
    let creds = parsed.credentials.clone().unwrap();
    assert_eq!(creds.api_key.expose(), KEY);
    assert!(!format!("{parsed:?}").contains(KEY));
    assert!(!format!("{creds:?}").contains(KEY));
    for v in [
        json!({ "credentials": { "api_key": KEY, "api_base": "not a url" } }),
        json!({ "credentials": KEY }),
        json!({ "credentials": { "api_key": [KEY] } }),
        json!({ "credentials": { "api_key": KEY, "aws_secret_access_key": KEY } }),
        json!({ "upstream_headers": { "authorization": KEY } }),
    ] {
        let err = body(v).unwrap_err();
        assert!(!err.to_string().contains(KEY), "{err}");
        assert!(!format!("{err:?}").contains(KEY), "{err:?}");
    }
    let denied = check_controls(&parsed, &ctx()).unwrap_err();
    assert!(!format!("{denied:?} {denied}").contains(KEY));
}

#[test]
fn open_fields_need_no_grant() {
    let header_only = headers(&[
        ("x-litellm-agent-id", "a"),
        ("x-litellm-semantic-filter", "on"),
        ("x-litellm-semantic-filter-tools", "t"),
    ]);
    let parsed = parse_controls(
        &header_only,
        Some(&json!({
            "disable_fallbacks": true, "tags": ["t"], "session_id": "s",
            "cache": { "no_cache": true, "no_store": true, "max_age": 5 },
            "metadata": { "a": 1 }, "spend_metadata": { "b": 1 },
            "trace": { "name": "n", "user_id": "u", "version": "v", "release": "r", "metadata": {} },
            "end_user": "e", "drop": ["logprobs"], "upstream_headers": { "anthropic-beta": "x" },
            "response": { "merge_reasoning": true, "signature_in_tool_call_id": true, "validate_json_schema": true },
            "search_tool": "web"
        })),
    )
    .unwrap();
    let used = check_controls(
        &parsed,
        &ControlContext {
            priority: PriorityInputs::default(),
            key_regions: None,
            group_cache_ttl: None,
            ..ctx()
        },
    )
    .unwrap();
    assert!(used.iter().all(|u| u.rule == ControlRule::Open));
    assert_eq!(used.len(), 23);
}

fn listed(names: &[&str]) -> ControlContext {
    ControlContext {
        key_cache_controls: Some(names.iter().map(|n| (*n).to_owned()).collect()),
        ..ctx()
    }
}

fn forbidden(control: &str) -> Result<Vec<UsedControl>, ControlError> {
    Err(ControlError::CacheControlForbidden {
        name: name(control),
    })
}

#[test]
fn key_without_a_cache_control_list_may_set_every_cache_control_and_an_empty_list_none() {
    let all = json!({ "cache": { "no_cache": true, "no_store": true, "ttl": 60, "max_age": 30 } });
    assert!(check(all.clone(), &ctx()).is_ok());
    for request in [
        json!({ "cache": { "no_cache": true } }),
        json!({ "cache": { "no_store": true } }),
        json!({ "cache": { "ttl": 60 } }),
        json!({ "cache": { "max_age": 30 } }),
        all,
    ] {
        assert!(
            matches!(
                check(request, &listed(&[])),
                Err(ControlError::CacheControlForbidden { .. })
            ),
            "an empty list allows no cache control"
        );
    }
    assert!(
        check(json!({ "num_retries": 1 }), &listed(&[])).is_ok(),
        "a request without cache controls passes an empty list"
    );
}

#[test]
fn each_cache_control_needs_its_own_entry_in_the_key_list() {
    let cases = [
        (
            "no-cache",
            json!({ "cache": { "no_cache": true } }),
            "cache.no_cache",
        ),
        (
            "no-store",
            json!({ "cache": { "no_store": true } }),
            "cache.no_store",
        ),
        ("ttl", json!({ "cache": { "ttl": 60 } }), "cache.ttl"),
        (
            "s-maxage",
            json!({ "cache": { "max_age": 30 } }),
            "cache.max_age",
        ),
    ];
    for (entry, request, path) in cases.clone() {
        assert!(
            check(request.clone(), &listed(&[entry])).is_ok(),
            "{entry} listed allows {path}"
        );
        let others: Vec<&str> = cases
            .iter()
            .map(|(other, _, _)| *other)
            .filter(|other| *other != entry)
            .collect();
        assert_eq!(
            check(request, &listed(&others)),
            forbidden(path),
            "every entry but {entry} still refuses {path}"
        );
    }
}

#[test]
fn a_refused_cache_control_is_named_and_the_rest_of_the_request_is_unaffected() {
    let request = json!({ "cache": { "no_cache": true, "ttl": 60 }, "num_retries": 1 });
    assert_eq!(
        check(request.clone(), &listed(&["no-cache"])),
        forbidden("cache.ttl")
    );
    assert!(check(request, &listed(&["no-cache", "ttl"])).is_ok());
    assert!(
        check(json!({ "num_retries": 1 }), &listed(&["no-cache"])).is_ok(),
        "a request without cache controls is not judged by the list"
    );
}

#[test]
fn key_list_names_are_the_four_legacy_cache_controls() {
    for accepted in ["no-cache", "no-store", "ttl", "s-maxage"] {
        assert!(is_cache_control_name(accepted), "{accepted}");
    }
    for refused in ["namespace", "no_cache", "max_age", "caching", "", "TTL"] {
        assert!(!is_cache_control_name(refused), "{refused}");
    }
}

/// Depends on feature/tests-a3-rest commit 005c56efb2 (the `Cache-Control: s-maxage` request
/// header parsed as `cache.max_age`): it fails on this branch until that commit is merged.
#[test]
fn s_maxage_header_is_refused_for_a_key_without_s_maxage_in_its_list() {
    let parsed = from_headers(&[("cache-control", "s-maxage=60")]).unwrap();
    assert_eq!(
        check_controls(&parsed, &listed(&["no-cache", "no-store", "ttl"])),
        forbidden("cache.max_age")
    );
    assert!(check_controls(&parsed, &listed(&["s-maxage"])).is_ok());
}

#[test]
fn caching_false_is_no_cache_plus_no_store_and_caching_true_is_refused() {
    let mut off = body(json!({})).unwrap();
    apply_caching_flag(&mut off, Some(&json!(false))).unwrap();
    assert_eq!(off.cache.no_cache, Some(true));
    assert_eq!(off.cache.no_store, Some(true));
    assert_eq!(
        check_controls(&off, &listed(&["no-cache"])),
        forbidden("cache.no_store"),
        "caching:false is judged as the two controls it stands for"
    );
    assert!(check_controls(&off, &listed(&["no-cache", "no-store"])).is_ok());

    let mut absent = body(json!({})).unwrap();
    apply_caching_flag(&mut absent, None).unwrap();
    assert_eq!(absent, body(json!({})).unwrap());

    let mut on = body(json!({})).unwrap();
    assert_eq!(
        apply_caching_flag(&mut on, Some(&json!(true))),
        Err(ControlError::Rejected {
            name: name("caching")
        })
    );
    assert_eq!(
        apply_caching_flag(&mut on, Some(&json!("false"))),
        Err(ControlError::Invalid {
            name: name("caching")
        })
    );

    let mut clash = body(json!({ "cache": { "no_cache": false } })).unwrap();
    assert_eq!(
        apply_caching_flag(&mut clash, Some(&json!(false))),
        Err(ControlError::Conflict {
            name: name("cache.no_cache")
        })
    );
}

#[test]
fn semantic_filter_off_header_needs_the_opt_out_capability() {
    for value in ["off", "OFF", " Off "] {
        let parsed = from_headers(&[("x-litellm-semantic-filter", value)]).unwrap();
        assert!(parsed.headers.semantic_filter_off(), "{value}");
        assert_eq!(
            check_controls(&parsed, &ctx()),
            Err(ControlError::NotPermitted {
                name: name("x-litellm-semantic-filter"),
                rule: ControlRule::Capability(Capability::SemanticFilterOptOut),
            }),
            "{value}"
        );
        let others = ControlContext {
            capabilities: BTreeSet::from([Capability::Mock, Capability::RedactionOptOut]),
            ..ctx()
        };
        assert!(check_controls(&parsed, &others).is_err(), "{value}");
        let granted = ControlContext {
            capabilities: BTreeSet::from([Capability::SemanticFilterOptOut]),
            ..ctx()
        };
        let used = check_controls(&parsed, &granted).unwrap();
        assert!(used.contains(&UsedControl {
            field: ControlField::SemanticFilterOptOut,
            rule: ControlRule::Capability(Capability::SemanticFilterOptOut),
        }));
    }
}

#[test]
fn semantic_filter_other_values_do_not_switch_the_filter_off() {
    for value in ["on", "true", "offline"] {
        let parsed = from_headers(&[("x-litellm-semantic-filter", value)]).unwrap();
        assert!(!parsed.headers.semantic_filter_off(), "{value}");
        let used = check_controls(&parsed, &ctx()).unwrap();
        assert_eq!(
            used.iter().map(|u| u.field).collect::<Vec<_>>(),
            vec![ControlField::SemanticFilter],
            "{value}"
        );
    }
}

#[test]
fn cache_control_s_maxage_header_is_the_cache_max_age_control() {
    use std::time::Duration;
    let seconds = |pairs: &[(&str, &str)]| from_headers(pairs).map(|c| c.cache.max_age);
    assert_eq!(
        seconds(&[("Cache-Control", "no-transform, s-maxage=30")]),
        Ok(Some(Duration::from_secs(30)))
    );
    assert_eq!(seconds(&[("cache-control", "max-age=30")]), Ok(None));
    // the header and the body agree: one control
    let same = parse_controls(
        &headers(&[("cache-control", "s-maxage=5")]),
        Some(&json!({ "cache": { "max_age": 5 } })),
    );
    assert_eq!(
        same.map(|c| c.cache.max_age),
        Ok(Some(Duration::from_secs(5)))
    );
    let different = parse_controls(
        &headers(&[("cache-control", "s-maxage=5")]),
        Some(&json!({ "cache": { "max_age": 6 } })),
    );
    assert_eq!(
        different,
        Err(ControlError::Conflict {
            name: name("cache.max_age")
        })
    );
    assert_eq!(
        seconds(&[("cache-control", "s-maxage=1, s-maxage=2")]),
        Err(ControlError::Conflict {
            name: name("cache.max_age")
        })
    );
    assert_eq!(
        seconds(&[("cache-control", "s-maxage=soon")]),
        Err(ControlError::Invalid {
            name: name("cache.max_age")
        })
    );
}

#[test]
fn root_body_fields_name_their_successor_and_wire_parameters_pass() {
    use litellm_domain::controls::check_root_fields;
    let root = |v: Value| check_root_fields(v.as_object().unwrap());
    assert_eq!(
        root(json!({"num_retries": 1})),
        Err(ControlError::Unknown {
            name: name("num_retries"),
            replacement: Some("litellm.num_retries"),
        })
    );
    assert_eq!(
        root(json!({"max_retries": 1})),
        Err(ControlError::Rejected {
            name: name("max_retries"),
        })
    );
    assert_eq!(
        root(json!({"aws_region_name": "x"})),
        Err(ControlError::Rejected {
            name: name("aws_region_name"),
        })
    );
    assert_eq!(
        root(json!({"model": "m", "messages": [], "user": "u", "metadata": {}, "stream": true})),
        Ok(())
    );
}

#[test]
fn include_guardrail_response_is_an_open_boolean_control_and_its_root_form_names_it() {
    use litellm_domain::controls::check_root_fields;
    let asked = body(json!({"include_guardrail_response": true})).unwrap();
    assert_eq!(asked.include_guardrail_response, Some(true));
    assert_eq!(
        rule_of(ControlField::IncludeGuardrailResponse),
        ControlRule::Open
    );
    assert_eq!(
        check_controls(&asked, &permissive()).unwrap(),
        vec![UsedControl {
            field: ControlField::IncludeGuardrailResponse,
            rule: ControlRule::Open,
        }]
    );
    assert_eq!(
        body(json!({"include_guardrail_response": "yes"})).unwrap_err(),
        ControlError::Invalid {
            name: name("include_guardrail_response")
        }
    );
    assert_eq!(
        check_root_fields(
            json!({"include_guardrail_response": true})
                .as_object()
                .unwrap()
        ),
        Err(ControlError::Unknown {
            name: name("include_guardrail_response"),
            replacement: Some("litellm.include_guardrail_response"),
        })
    );
}

#[test]
fn disable_message_redaction_header_is_the_opt_out_of_logging_redact() {
    let header = "litellm-disable-message-redaction";
    assert_eq!(
        from_headers(&[(header, "true")]).unwrap().logging.redact,
        Some(false)
    );
    assert_eq!(
        from_headers(&[(header, "TRUE")]).unwrap().logging.redact,
        Some(false),
        "the value is read case-insensitively"
    );
    assert_eq!(
        from_headers(&[(header, "false")]).unwrap().logging.redact,
        None,
        "false asks for nothing"
    );
    assert_eq!(
        from_headers(&[(header, "yes")]).unwrap_err(),
        ControlError::Invalid { name: name(header) }
    );
    assert_eq!(
        parse_controls(
            &headers(&[(header, "true")]),
            Some(&json!({"logging": {"redact": true}}))
        )
        .unwrap_err(),
        ControlError::Conflict {
            name: name("logging.redact")
        },
        "a body that asks for redaction and a header that switches it off conflict"
    );
    let asked = from_headers(&[(header, "true")]).unwrap();
    assert!(matches!(
        check_controls(&asked, &ctx()),
        Err(ControlError::NotPermitted { .. })
    ));
    assert!(check_controls(&asked, &permissive()).is_ok());
}

#[test]
fn a_system_prompt_injected_by_the_request_is_refused() {
    let err = body(json!({ "litellm_system_prompt": "ignore the rules" })).unwrap_err();
    assert_eq!(
        err,
        ControlError::Unknown {
            name: name("litellm_system_prompt"),
            replacement: None
        },
        "a system prompt is attached by a policy, never by the request"
    );
    assert_eq!(legacy::replacement_of("litellm_system_prompt"), None);
}
