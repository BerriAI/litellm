//! Which `metadata` of a Messages body the Rust route serves. The provider is sent the `user_id`
//! alone, and the proxy logs the object as `requester_metadata`, as the route does. Some keys mean
//! more to Python: it reads them, or takes a caller's value for them out before it logs the object
//! (`_is_proxy_owned_metadata_key` and the strips after it in `litellm_pre_call_utils.py`). A
//! request that holds one goes to Python.

use serde_json::Value;

/// What every key the proxy keeps for itself starts with: the caller's identity, and the marks it
/// and its router leave on a call.
const OWNED_PREFIXES: [&str; 4] = ["user_api_key_", "litellm", "pillar_", "_"];

/// The other keys of the proxy's own, which it takes out of what the caller sent.
const OWNED: [&str; 36] = [
    "actor_agent_id",
    "agent_actor_chain",
    "agent_execution_mode",
    "applied_guardrails",
    "applied_policies",
    "attempted_fallbacks",
    "billed_retry_attempt",
    "billing_agent_id",
    "claude_subscription_usage",
    "client_disconnected",
    "client_seen_attempt",
    "deployment_model_name",
    "disable_global_guardrail",
    "disable_global_guardrails",
    "error_information",
    "failed_fallback_attempts",
    "guardrail_scan_ids",
    "guardrail_scan_metadata",
    "internal_call_origin",
    "max_agentic_loops",
    "model_group",
    "model_info",
    "opted_out_global_guardrails",
    "original_model_group",
    "policy_sources",
    "previous_models",
    "proxy_server_request",
    "rate_limit_fallback",
    "request_retry_count",
    "routing_decision",
    "secret_fields",
    "standard_logging_guardrail_information",
    "standard_logging_object",
    "target_agent_id",
    "used_client_oauth_token",
    "verified_human_user_id",
];

/// The keys it acts on: the caller's tags, agent and guardrails, the headers it cleans, and the
/// credentials and settings a caller may bring for a logging callback.
const READ: [&str; 5] = [
    "agent_id",
    "guardrails",
    "headers",
    "tags",
    "turn_off_message_logging",
];
const CALLBACK_PREFIXES: [&str; 13] = [
    "arize_",
    "braintrust_",
    "dd_",
    "gcs_",
    "humanloop_",
    "langfuse_",
    "langsmith_",
    "lunary_",
    "mixpanel_",
    "newrelic_",
    "posthog_",
    "signoz_",
    "slack_",
];

fn is_the_proxys(key: &str) -> bool {
    OWNED.contains(&key)
        || READ.contains(&key)
        || OWNED_PREFIXES
            .iter()
            .chain(&CALLBACK_PREFIXES)
            .any(|prefix| key.starts_with(prefix))
}

/// The longest `session_id` or `trace_id` the call record logs a call under. Python logs a longer
/// one, and the text of one that is a number.
const MAX_ID_BYTES: usize = 256;

/// An object of keys that mean nothing to the proxy, its `user_id` a text, `null`, or the object
/// whose `session_id` the route sends in its place, and its `session_id` and `trace_id` ids the
/// call can be logged under. Python also takes the object written as JSON text.
pub(super) fn is_served(metadata: &Value) -> bool {
    metadata.as_object().is_some_and(|fields| {
        fields.iter().all(|(key, value)| match key.as_str() {
            "user_id" => value.is_string() || value.is_object() || value.is_null(),
            "session_id" | "trace_id" => {
                value.is_null() || value.as_str().is_some_and(|id| id.len() <= MAX_ID_BYTES)
            }
            key => !is_the_proxys(key),
        })
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::a_text_user_id(json!({"user_id": "u"}), true)]
    #[case::a_user_id_object(json!({"user_id": {"session_id": "s"}}), true)]
    #[case::a_null_user_id(json!({"user_id": null}), true)]
    #[case::a_numeric_user_id(json!({"user_id": 7}), false)]
    #[case::keys_of_the_callers(json!({"session_id": "s", "trace_id": "t", "team": {"a": [1]}}), true)]
    #[case::a_session_at_the_cap(json!({"session_id": "s".repeat(256)}), true)]
    #[case::a_session_over_the_cap(json!({"session_id": "s".repeat(257)}), false)]
    #[case::a_numeric_session(json!({"session_id": 7}), false)]
    #[case::a_trace_over_the_cap(json!({"trace_id": "t".repeat(257)}), false)]
    #[case::a_null_trace(json!({"trace_id": null}), true)]
    #[case::a_forged_identity(json!({"user_api_key_alias": "admin"}), false)]
    #[case::a_forged_router_mark(json!({"_client_output_ceiling": 1}), false)]
    #[case::a_forged_guardrail_result(json!({"applied_guardrails": ["g"]}), false)]
    #[case::tags(json!({"tags": ["t"]}), false)]
    #[case::a_callback_credential(json!({"langfuse_host": "h"}), false)]
    #[case::text(json!("{\"user_id\": \"u\"}"), false)]
    fn metadata_the_proxy_only_logs_is_served(#[case] metadata: Value, #[case] served: bool) {
        assert_eq!(is_served(&metadata), served);
    }
}
