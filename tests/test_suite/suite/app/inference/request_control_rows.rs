//! The request-level parameter table (design appendix A.3.13) row by row through the chat
//! pipeline: a legacy name inside the `litellm` object is refused naming its successor or as
//! rejected, a control that widens a group value or lacks its grant or flag is refused before
//! any upstream call, header and body values must agree, and the `litellm` object never reaches
//! the provider. Rows whose honoured behaviour is covered by `controls.rs` are bound to those
//! tests in the parity ledger; the effects owned by later phases (trace, callbacks) are not
//! asserted here.

use litellm_app::error::AppError;
use litellm_domain::admission::models::{ModelGroupKind, WildcardPolicy};
use litellm_domain::controls::ControlError;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};
use std::sync::atomic::Ordering;

use super::rig::{Rig, STUB, chat, closed_base};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const MODEL: &str = "rows";

fn with(litellm: Value) -> Value {
    let mut body = chat(MODEL);
    body["litellm"] = litellm;
    body
}

async fn world(case: &str) -> (Rig, litellm_domain::ids::DeploymentId) {
    world_with(case, Setup::default()).await
}

async fn world_with(case: &str, setup: Setup) -> (Rig, litellm_domain::ids::DeploymentId) {
    let mut rig = Rig::open(case, setup).await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = rig.deployment(group, STUB, closed_base(), "gpt-4o").await;
    rig.publish().await;
    (rig, deployment)
}

fn refusal<T: std::fmt::Debug>(outcome: Result<T, AppError>, row: &str) -> ControlError {
    match outcome {
        Err(AppError::Control(error)) => error,
        other => panic!("{row}: a control refusal was expected, got {other:?}"),
    }
}

/// `(section, legacy name, successor)`: legacy names the design maps to a new parameter and that
/// are not themselves a control name.
const SUCCESSORS: &[(&str, &str, &str)] = &[
    ("A.3.13.1 timeout", "request_timeout", "litellm.timeout"),
    (
        "A.3.13.1 specific_deployment",
        "specific_deployment",
        "litellm.deployment_id",
    ),
    (
        "A.3.13.1 specific_deployment",
        "model_id",
        "litellm.deployment_id",
    ),
    (
        "A.3.13.1 allowed_model_region",
        "allowed_model_region",
        "litellm.region",
    ),
    (
        "A.3.13.1 session",
        "litellm_session_id",
        "litellm.session_id",
    ),
    ("A.3.13.1 trace", "litellm_trace_id", "x-litellm-trace-id"),
    (
        "A.3.13.1 search_tool_name",
        "search_tool_name",
        "litellm.search_tool",
    ),
    ("A.3.13.2 cache.ttl", "ttl", "litellm.cache.ttl"),
    ("A.3.13.2 caching", "caching", "litellm.cache"),
    ("A.3.13.3 metadata", "litellm_metadata", "litellm.metadata"),
    (
        "A.3.13.3 metadata",
        "requester_metadata",
        "litellm.metadata",
    ),
    (
        "A.3.13.3 spend_logs_metadata",
        "spend_logs_metadata",
        "litellm.spend_metadata",
    ),
    ("A.3.13.3 trace", "generation_name", "litellm.trace.name"),
    ("A.3.13.3 trace", "trace_name", "litellm.trace.name"),
    ("A.3.13.3 trace", "trace_user_id", "litellm.trace.user_id"),
    ("A.3.13.3 trace", "trace_version", "litellm.trace.version"),
    ("A.3.13.3 trace", "trace_release", "litellm.trace.release"),
    ("A.3.13.3 trace", "trace_metadata", "litellm.trace.metadata"),
    (
        "A.3.13.3 mask_input",
        "mask_input",
        "litellm.trace.mask_input",
    ),
    (
        "A.3.13.3 mask_output",
        "mask_output",
        "litellm.trace.mask_output",
    ),
    (
        "A.3.13.4 additional_drop_params",
        "additional_drop_params",
        "litellm.drop",
    ),
    (
        "A.3.13.4 extra_headers",
        "extra_headers",
        "litellm.upstream_headers",
    ),
    (
        "A.3.13.4 extra_headers",
        "headers",
        "litellm.upstream_headers",
    ),
    ("A.3.13.4 api_version", "api_version", "api-version"),
    (
        "A.3.13.4 merge_reasoning",
        "merge_reasoning_content_in_choices",
        "litellm.response.merge_reasoning",
    ),
    (
        "A.3.13.4 thought_signature",
        "thought_signature_in_tool_call_id",
        "litellm.response.signature_in_tool_call_id",
    ),
    (
        "A.3.13.4 json_schema",
        "enable_json_schema_validation",
        "litellm.response.validate_json_schema",
    ),
    ("A.3.13.6 mock_response", "mock_response", "litellm.mock"),
    ("A.3.13.6 mock_response", "mock_tool_calls", "litellm.mock"),
    ("A.3.13.6 mock_timeout", "mock_timeout", "litellm.mock"),
    (
        "A.3.13.6 mock_testing",
        "mock_testing_fallbacks",
        "litellm.fault_injection",
    ),
    (
        "A.3.13.6 mock_testing",
        "mock_testing_context_fallbacks",
        "litellm.fault_injection",
    ),
    (
        "A.3.13.6 mock_testing",
        "mock_testing_content_policy_fallbacks",
        "litellm.fault_injection",
    ),
    (
        "A.3.13.6 mock_testing",
        "mock_testing_rate_limit_error",
        "litellm.fault_injection",
    ),
    ("A.3.13.7 api_key", "api_key", "litellm.credentials.api_key"),
    (
        "A.3.13.7 api_base",
        "api_base",
        "litellm.credentials.api_base",
    ),
    (
        "A.3.13.7 api_base",
        "base_url",
        "litellm.credentials.api_base",
    ),
    (
        "A.3.13.8 redaction",
        "turn_off_message_logging",
        "litellm.logging.redact",
    ),
];

/// `(section, legacy name)`: names with no successor, refused as rejected.
const REJECTED: &[(&str, &str)] = &[
    ("A.3.13.1 max_retries", "max_retries"),
    ("A.3.13.1 retry_policy", "retry_policy"),
    ("A.3.13.1 retry_policy", "model_group_retry_policy"),
    ("A.3.13.1 retry_policy", "retry_strategy"),
    ("A.3.13.1 custom_llm_provider", "custom_llm_provider"),
    ("A.3.13.1 user_config", "user_config"),
    ("A.3.13.1 model_list", "model_list"),
    ("A.3.13.1 enable_tag_filtering", "enable_tag_filtering"),
    ("A.3.13.1 deployment options", "silent_model"),
    ("A.3.13.1 deployment options", "provider_affinity_header"),
    ("A.3.13.1 deployment options", "weight"),
    ("A.3.13.1 deployment options", "order"),
    ("A.3.13.1 deployment options", "rpm"),
    ("A.3.13.1 deployment options", "tpm"),
    ("A.3.13.1 deployment options", "auto_router_config"),
    (
        "A.3.13.1 deployment options",
        "complexity_router_default_model",
    ),
    ("A.3.13.1 deployment options", "adaptive_router_config"),
    (
        "A.3.13.1 deployment options",
        "quality_router_default_model",
    ),
    ("A.3.13.2 enable_prompt_caching", "enable_prompt_caching"),
    ("A.3.13.2 enable_prompt_caching", "preset_cache_key"),
    ("A.3.13.2 enable_prompt_caching", "cache_key"),
    ("A.3.13.3 user_header_name", "user_header_name"),
    (
        "A.3.13.3 fireworks_forward_user_id",
        "fireworks_forward_user_id",
    ),
    ("A.3.13.4 allowed_openai_params", "allowed_openai_params"),
    ("A.3.13.4 forwarding", "forward_client_headers_to_llm_api"),
    ("A.3.13.4 forwarding", "forward_llm_provider_auth_headers"),
    ("A.3.13.4 prompt template", "custom_prompt_dict"),
    ("A.3.13.4 prompt template", "roles"),
    ("A.3.13.4 prompt template", "initial_prompt_value"),
    ("A.3.13.4 prompt template", "final_prompt_value"),
    ("A.3.13.4 prompt template", "bos_token"),
    ("A.3.13.4 prompt template", "eos_token"),
    ("A.3.13.4 prompt template", "hf_model_name"),
    ("A.3.13.4 prompt template", "supports_system_message"),
    ("A.3.13.4 prompt template", "ensure_alternating_roles"),
    ("A.3.13.4 prompt template", "user_continue_message"),
    ("A.3.13.4 prompt template", "assistant_continue_message"),
    (
        "A.3.13.4 prompt template",
        "disable_add_transform_inline_image_block",
    ),
    ("A.3.13.7 aws fields", "aws_access_key_id"),
    ("A.3.13.7 aws fields", "aws_secret_access_key"),
    ("A.3.13.7 aws fields", "aws_session_token"),
    ("A.3.13.7 aws fields", "aws_region_name"),
    ("A.3.13.7 aws fields", "aws_role_name"),
    ("A.3.13.7 aws fields", "aws_bedrock_runtime_endpoint"),
    ("A.3.13.7 vertex fields", "vertex_credentials"),
    ("A.3.13.7 vertex fields", "vertex_ai_credentials"),
    ("A.3.13.7 vertex fields", "vertex_project"),
    ("A.3.13.7 vertex fields", "vertex_location"),
    (
        "A.3.13.7 litellm_credential_name",
        "litellm_credential_name",
    ),
    ("A.3.13.7 endpoint fields", "s3_endpoint_url"),
    ("A.3.13.7 endpoint fields", "sagemaker_base_url"),
    ("A.3.13.7 endpoint fields", "deployment_url"),
    ("A.3.13.7 endpoint fields", "nvcf_function_id"),
    ("A.3.13.7 endpoint fields", "use_ssl"),
    ("A.3.13.7 endpoint fields", "riva_offline"),
    ("A.3.13.7 endpoint fields", "rust"),
    ("A.3.13.7 copilot", "github_copilot_user_session"),
    ("A.3.13.7 copilot", "user_provider_credentials"),
    ("A.3.13.7 copilot", "github_copilot_auth_type"),
    ("A.3.13.7 copilot", "github_copilot_host"),
    ("A.3.13.7 wif", "anthropic_federation_rule_id"),
    ("A.3.13.7 wif", "anthropic_organization_id"),
    ("A.3.13.7 wif", "anthropic_identity_token"),
    ("A.3.13.7 wif", "openai_identity_provider_id"),
    ("A.3.13.7 wif", "openai_service_account_id"),
    ("A.3.13.8 pricing", "input_cost_per_token"),
    ("A.3.13.8 pricing", "output_cost_per_token"),
    ("A.3.13.8 pricing", "output_cost_per_second_1080p"),
    ("A.3.13.8 pricing", "cache_read_input_token_cost"),
    ("A.3.13.8 pricing", "base_model"),
    ("A.3.13.8 pricing", "model_info"),
    ("A.3.13.8 budget", "max_budget"),
    ("A.3.13.8 budget", "budget_duration"),
    ("A.3.13.8 budget", "cost_per_query"),
    ("A.3.13.8 callback credentials", "langfuse_public_key"),
    ("A.3.13.8 callback credentials", "langfuse_secret_key"),
    ("A.3.13.8 callback credentials", "langfuse_host"),
    ("A.3.13.8 callback credentials", "langsmith_api_key"),
    ("A.3.13.8 callback credentials", "dd_api_key"),
    ("A.3.13.8 callback credentials", "arize_api_key"),
    ("A.3.13.8 callback credentials", "posthog_api_key"),
    ("A.3.13.8 callback credentials", "gcs_bucket_name"),
    ("A.3.13.8 callbacks", "callbacks"),
    ("A.3.13.8 callbacks", "service_callback"),
    ("A.3.13.8 callbacks", "logger_fn"),
    ("A.3.13.8 callbacks", "litellm_disabled_callbacks"),
    ("A.3.13.8 debug", "litellm_request_debug"),
    ("A.3.13.8 debug", "verbose"),
    ("A.3.13.8 debug", "log_client_error_tracebacks"),
    ("A.3.13.9 internal", "proxy_server_request"),
    ("A.3.13.9 internal", "secret_fields"),
    ("A.3.13.9 internal", "standard_logging_object"),
    ("A.3.13.9 internal", "litellm_call_id"),
    ("A.3.13.9 internal", "litellm_logging_obj"),
    ("A.3.13.9 internal", "weights"),
    ("A.3.13.9 internal", "_router_weights"),
    ("A.3.13.9 internal", "_encrypted_content_affinity_pinned"),
    ("A.3.13.9 internal", "fallback_depth"),
    ("A.3.13.9 internal", "max_fallbacks"),
    ("A.3.13.9 internal", "attempted_targets"),
    ("A.3.13.9 internal", "_target_order"),
    ("A.3.13.9 internal", "_excluded_deployment_ids"),
    ("A.3.13.9 internal", "_retry_skipped_deployment_ids"),
    ("A.3.13.9 internal", "routing_decision"),
    ("A.3.13.9 internal", "client_side_timeout"),
    ("A.3.13.9 internal", "max_agentic_loops"),
    ("A.3.13.9 agentic loop", "_agentic_loop_depth"),
    ("A.3.13.9 agentic loop", "_agentic_loop_fingerprints"),
    ("A.3.13.9 agentic loop", "_agentic_loop_api_surface"),
    (
        "A.3.13.9 agentic loop",
        "_code_interpreter_interception_active",
    ),
    (
        "A.3.13.9 agentic loop",
        "_websearch_interception_converted_stream",
    ),
    (
        "A.3.13.9 agentic loop",
        "_headroom_interception_stream_options",
    ),
    ("A.3.13.9 model_file_id_mapping", "model_file_id_mapping"),
    ("A.3.13.9 addressed_response_id", "addressed_response_id"),
    (
        "A.3.13.9 addressed_response_id",
        "_litellm_addressed_response_id",
    ),
    ("A.3.13.9 stream_usage_injected", "stream_usage_injected"),
    (
        "A.3.13.9 stream_usage_injected",
        "_litellm_stream_usage_injected",
    ),
    ("A.3.13.9 strip_stream_usage", "strip_stream_usage"),
    ("A.3.13.9 strip_stream_usage", "_litellm_strip_stream_usage"),
];

#[tokio::test]
async fn legacy_name_with_a_successor_is_refused_naming_it_before_any_upstream_call() {
    bounded(async {
        let (rig, _) = world("rows_successor").await;
        for (row, old, new) in SUCCESSORS {
            let error = refusal(rig.call(with(json!({ *old: "x" })), &[]).await, row);
            assert_eq!(
                error,
                ControlError::Unknown {
                    name: (*old).to_owned(),
                    replacement: Some(new),
                },
                "{row}: {old}"
            );
            assert!(error.to_string().contains(new), "{row}: {error}");
        }
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            0,
            "nothing reached the provider"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_disable_callbacks_header_is_refused_naming_its_successor_before_any_upstream_call() {
    bounded(async {
        let (rig, _) = world("rows_disable_callbacks").await;
        let row = "A.3.13.8 x-litellm-disable-callbacks";
        let error = refusal(
            rig.call(chat(MODEL), &[("x-litellm-disable-callbacks", "langfuse")])
                .await,
            row,
        );
        assert_eq!(
            error,
            ControlError::Unknown {
                name: "x-litellm-disable-callbacks".to_owned(),
                replacement: Some("x-litellm-disable-integrations"),
            },
            "{row}: the caller is told its callbacks were not switched off"
        );
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            0,
            "nothing reached the provider"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn legacy_name_without_a_successor_is_refused_as_rejected_before_any_upstream_call() {
    bounded(async {
        let (rig, _) = world("rows_rejected").await;
        for (row, old) in REJECTED {
            let error = refusal(rig.call(with(json!({ *old: "x" })), &[]).await, row);
            assert_eq!(
                error,
                ControlError::Rejected {
                    name: (*old).to_owned(),
                },
                "{row}: {old}"
            );
        }
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            0,
            "nothing reached the provider"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn reserved_gateway_metadata_keys_are_refused_in_the_metadata_container() {
    bounded(async {
        let (rig, _) = world("rows_reserved_metadata").await;
        for key in [
            "proxy_server_request",
            "secret_fields",
            "standard_logging_object",
            "routing_decision",
            "applied_guardrails",
            "model_info",
            "user_api_key_hash",
        ] {
            let error = refusal(
                rig.call(with(json!({"metadata": {key: "x"}})), &[]).await,
                key,
            );
            assert!(
                matches!(error, ControlError::Rejected { .. }),
                "A.3.13.3 metadata / A.3.13.9 {key}: {error:?}"
            );
        }
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn narrow_controls_refuse_a_wider_value_than_the_group_configures() {
    bounded(async {
        let (rig, _) = world("rows_narrow").await;
        for (row, litellm) in [
            ("A.3.13.1 timeout", json!({"timeout": 1_000_000_000.0})),
            (
                "A.3.13.1 stream_timeout",
                json!({"stream_timeout": 1_000_000_000.0}),
            ),
            ("A.3.13.1 num_retries", json!({"num_retries": 1000})),
        ] {
            let error = refusal(rig.call(with(litellm), &[]).await, row);
            assert!(
                matches!(error, ControlError::Widening { .. }),
                "{row}: {error:?}"
            );
        }
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn group_opt_controls_are_refused_while_the_group_has_not_opted_in() {
    bounded(async {
        let (rig, _) = world("rows_group_opt").await;
        let body_cases = [
            ("A.3.13.1 fallbacks", json!({"fallbacks": ["other"]})),
            (
                "A.3.13.1 context_window_fallbacks",
                json!({"context_window_fallbacks": ["other"]}),
            ),
            (
                "A.3.13.1 content_policy_fallbacks",
                json!({"content_policy_fallbacks": ["other"]}),
            ),
            (
                "A.3.13.1 keepalive_seconds",
                json!({"keepalive_seconds": 5}),
            ),
            ("A.3.13.4 drop_params", json!({"drop_params": true})),
        ];
        for (row, litellm) in body_cases {
            let error = refusal(rig.call(with(litellm), &[]).await, row);
            assert!(
                matches!(error, ControlError::NotPermitted { .. }),
                "{row}: {error:?}"
            );
        }
        for (row, header, value) in [
            (
                "A.3.13.1 x-litellm-min-quality-tier",
                "x-litellm-min-quality-tier",
                "2",
            ),
            (
                "A.3.13.1 x-litellm-adaptive-router-model",
                "x-litellm-adaptive-router-model",
                "m",
            ),
            (
                "A.3.13.4 x-litellm-drop-params",
                "x-litellm-drop-params",
                "true",
            ),
        ] {
            let error = refusal(rig.call(chat(MODEL), &[(header, value)]).await, row);
            assert!(
                matches!(error, ControlError::NotPermitted { .. }),
                "{row}: {error:?}"
            );
        }
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn capability_controls_are_refused_without_the_grant() {
    bounded(async {
        let (rig, deployment) = world("rows_capability").await;
        for (row, litellm) in [
            (
                "A.3.13.1 specific_deployment",
                json!({"deployment_id": deployment.to_string()}),
            ),
            ("A.3.13.6 mock_response", json!({"mock": {"response": "x"}})),
            (
                "A.3.13.6 mock_tool_calls",
                json!({"mock": {"tool_calls": []}}),
            ),
            ("A.3.13.6 mock_timeout", json!({"mock": {"timeout": true}})),
            ("A.3.13.7 api_key", json!({"credentials": {"api_key": "k"}})),
            (
                "A.3.13.8 redaction opt-out",
                json!({"logging": {"redact": false}}),
            ),
        ] {
            let error = refusal(rig.call(with(litellm), &[]).await, row);
            assert!(
                matches!(error, ControlError::NotPermitted { .. }),
                "{row}: {error:?}"
            );
        }
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

/// A.3.13.1 "`model` 逗号分隔（批量多模型）": refused, never fanned out to several models and
/// never sent upstream as one name: a 400 naming `model` before any group resolution (ruling 130).
/// The groups of both names exist and a wildcard group would capture the comma, so only a refusal
/// of the comma itself keeps the stub untouched.
#[tokio::test]
async fn a_comma_separated_model_is_refused_before_any_upstream_call_even_when_each_name_resolves()
{
    bounded(async {
        let (mut rig, _) = world("rows_comma_model").await;
        let other = rig
            .group("other", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        rig.deployment(other, STUB, closed_base(), "gpt-4o").await;
        let wild = rig.wildcard("wild/*", WildcardPolicy::default()).await;
        rig.deployment(wild, STUB, closed_base(), "{capture}").await;
        rig.publish().await;
        let row = "A.3.13.1 model comma-separated";
        for model in [
            "rows,other",
            "rows, other",
            "wild/gpt-4o,wild/gpt-4o-mini",
            "wild/gpt-4o,rows",
        ] {
            let outcome = rig.call(chat(model), &[]).await;
            assert!(
                matches!(
                    &outcome,
                    Err(AppError::InvalidRequest { reason }) if reason.contains("`model`")
                ),
                "{row}: {model}: a 400 naming the field: {outcome:?}"
            );
        }
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            0,
            "{row}: nothing reached the provider"
        );
        // each name alone is served, so the refusals above are the comma's
        for model in ["rows", "other", "wild/gpt-4o"] {
            let outcome = rig.call(chat(model), &[]).await;
            assert!(outcome.is_ok(), "{model}: {outcome:?}");
        }
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 3);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_header_and_the_body_with_different_values_conflict_per_row() {
    bounded(async {
        let (rig, _) = world("rows_conflict").await;
        for (row, litellm, header, value) in [
            (
                "A.3.13.1 timeout",
                json!({"timeout": 5}),
                "x-litellm-timeout",
                "6",
            ),
            (
                "A.3.13.1 stream_timeout",
                json!({"stream_timeout": 5}),
                "x-litellm-stream-timeout",
                "6",
            ),
            (
                "A.3.13.1 tags",
                json!({"tags": ["a"]}),
                "x-litellm-tags",
                "b",
            ),
            (
                "A.3.13.1 session",
                json!({"session_id": "one"}),
                "x-litellm-session-id",
                "two",
            ),
            (
                "A.3.13.3 end user",
                json!({"end_user": "one"}),
                "x-litellm-end-user-id",
                "two",
            ),
            (
                "A.3.13.1 search_tool_name",
                json!({"search_tool": "one"}),
                "x-litellm-search-tool",
                "two",
            ),
            (
                "A.3.13.1 disable_fallbacks",
                json!({"disable_fallbacks": true}),
                "x-litellm-disable-fallbacks",
                "false",
            ),
        ] {
            let error = refusal(rig.call(with(litellm), &[(header, value)]).await, row);
            assert!(
                matches!(error, ControlError::Conflict { .. }),
                "{row}: {error:?}"
            );
        }
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn open_controls_are_accepted_and_the_litellm_object_never_reaches_the_provider() {
    bounded(async {
        // Request tags stay under tag trust (design §6.1): the key may use the tags the call names,
        // and the organization has registered them.
        let tags = ["rows-tag", "a", "b"];
        let (mut rig, deployment) = world_with(
            "rows_open",
            Setup {
                key_allowed_tags: tags.iter().map(|t| (*t).to_owned()).collect(),
                tags: tags.iter().map(|t| ((*t).to_owned(), None)).collect(),
                ..Setup::default()
            },
        )
        .await;
        // The deployment serves the tags the calls name: a request whose tags match no deployment
        // is refused unless the deployment opts into fail-open or is the `default` one (design 8.24.8).
        let served_tags: Vec<String> = tags.iter().map(|t| (*t).to_owned()).collect();
        sqlx::query!(
            "UPDATE deployments SET tags = $1 WHERE id = $2",
            &served_tags,
            litellm_infra_postgres::ids::to_uuid(deployment.ulid())
        )
        .execute(&rig.stack.fx.h.pool)
        .await
        .unwrap();
        rig.publish().await;
        let litellm = json!({
            "tags": ["rows-tag"],
            "session_id": "rows-session",
            "end_user": "rows-user",
            "metadata": {"k": "v"},
            "spend_metadata": {"a": 1},
            "trace": {"name": "n", "user_id": "u", "version": "1", "release": "r", "metadata": {"x": 1}},
            "response": {"merge_reasoning": true}
        });
        let served = rig.call(with(litellm), &[]).await;
        assert!(served.is_ok(), "open controls need no grant: {:?}", served.err());
        let by_header = rig
            .call(
                chat(MODEL),
                &[
                    ("x-litellm-tags", "a,b"),
                    ("x-litellm-session-id", "header-session"),
                    ("x-litellm-end-user-id", "header-user"),
                    ("x-litellm-agent-id", "agent"),
                ],
            )
            .await;
        assert!(by_header.is_ok(), "header controls parse: {:?}", by_header.err());
        let seen = rig.stub.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        for request in &seen {
            assert!(
                !format!("{request:?}").contains("litellm"),
                "the control object is removed before the provider call: {request:?}"
            );
        }
        rig.close().await;
    })
    .await;
}

fn at_root(name: &str) -> Value {
    let mut body = chat(MODEL);
    body[name] = json!("x");
    body
}

#[tokio::test]
async fn legacy_root_body_field_is_refused_naming_its_successor_or_as_rejected() {
    bounded(async {
        let (rig, _) = world("rows_root_fields").await;
        // A root `caching` is the legacy flag (A.3.13.2), judged by `apply_caching_flag`, not a renamed field.
        for (row, old, new) in SUCCESSORS.iter().filter(|(_, old, _)| *old != "caching") {
            let error = refusal(rig.call(at_root(old), &[]).await, row);
            assert_eq!(
                error,
                ControlError::Unknown {
                    name: (*old).to_owned(),
                    replacement: Some(new),
                },
                "{row}: root {old}"
            );
        }
        for (row, old) in REJECTED {
            let error = refusal(rig.call(at_root(old), &[]).await, row);
            assert_eq!(
                error,
                ControlError::Rejected {
                    name: (*old).to_owned(),
                },
                "{row}: root {old}"
            );
        }
        let malformed = refusal(rig.call(at_root("caching"), &[]).await, "A.3.13.2 caching");
        assert_eq!(
            malformed,
            ControlError::Invalid {
                name: "caching".to_owned(),
            }
        );
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            0,
            "nothing reached the provider"
        );
        let mut wire = chat(MODEL);
        wire["user"] = json!("u");
        wire["metadata"] = json!({"k": "v"});
        wire["temperature"] = json!(0.5);
        let served = rig.call(wire, &[]).await;
        assert!(
            served.is_ok(),
            "wire parameters are not legacy controls: {:?}",
            served.err()
        );
        rig.close().await;
    })
    .await;
}
