//! The contract fields Python's `custom_logger_v2/derivations.py` reads off a call's
//! `StandardLoggingPayload`, read here off the payload document the gateway built for the hook, so
//! a callback reads them from the one record the logging payload is built from. Each reads the
//! payload's wire JSON as the Python derivation reads the payload dict.

use std::borrow::Cow;

use litellm_callbacks::{Field, FieldValues};
use litellm_python_compat::truthy::json_truthy;
use serde_json::{Map, Value, json};

/// The `user_api_key_*` metadata each `LoggedKeyIdentity` member is read from.
const LOGGED_KEY_MEMBERS: [(&str, &str); 20] = [
    ("key_hash", "user_api_key_hash"),
    ("key_alias", "user_api_key_alias"),
    ("key_spend", "user_api_key_spend"),
    ("key_max_budget", "user_api_key_max_budget"),
    ("key_budget_reset_at", "user_api_key_budget_reset_at"),
    ("user_id", "user_api_key_user_id"),
    ("user_email", "user_api_key_user_email"),
    ("user_spend", "user_api_key_user_spend"),
    ("user_max_budget", "user_api_key_user_max_budget"),
    ("team_id", "user_api_key_team_id"),
    ("team_alias", "user_api_key_team_alias"),
    ("team_spend", "user_api_key_team_spend"),
    ("team_max_budget", "user_api_key_team_max_budget"),
    ("org_id", "user_api_key_org_id"),
    ("org_alias", "user_api_key_org_alias"),
    ("project_id", "user_api_key_project_id"),
    ("project_alias", "user_api_key_project_alias"),
    ("end_user_id", "user_api_key_end_user_id"),
    ("request_route", "user_api_key_request_route"),
    ("agent_id", "agent_id"),
];

const AUTH_METADATA: &str = "user_api_key_auth_metadata";
/// The prefix of the headers the rate limiter adds to a response.
pub(super) const LIMITER_HEADER_PREFIX: &str = "x-ratelimit-";

/// `KNOWN_REQUEST_SERVICE_TIERS` of `service_tier_utils.py`: the `ServiceTier` values and the
/// tiers it adds.
const KNOWN_REQUEST_SERVICE_TIERS: [&str; 12] = [
    "auto",
    "flex",
    "balanced",
    "priority",
    "fast",
    "ultrafast",
    "batch",
    "default",
    "reserved",
    "scale",
    "standard",
    "standard_only",
];

fn get<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&Value::Null)
}

fn object(value: &Value) -> Option<&Map<String, Value>> {
    value.as_object()
}

fn metadata(payload: &Value) -> &Value {
    get(payload, "metadata")
}

/// `logged_key_identity`, with what Python reads off the request rather than the payload, the
/// request's `user` and the end user cost is tracked for, kept from `recorded`.
fn logged_key_identity(payload: &Value, recorded: Option<&Value>) -> Value {
    let raw = metadata(payload);
    let kind = match (payload.get("metadata"), raw) {
        (None, _) => "missing",
        (Some(_), Value::Null) => "null",
        (Some(_), Value::Object(_)) => "mapping",
        (Some(_), _) => "other",
    };
    let mut identity = Map::from_iter([("metadata_kind".to_owned(), Value::from(kind))]);
    if let Some(stamped) = object(raw) {
        let missing: Vec<Value> = LOGGED_KEY_MEMBERS
            .iter()
            .map(|(_, key)| *key)
            .filter(|key| key.starts_with("user_api_key_"))
            .chain([AUTH_METADATA])
            .filter(|key| !stamped.contains_key(*key))
            .map(Value::from)
            .collect();
        if !missing.is_empty() {
            identity.insert("missing_keys".to_owned(), Value::Array(missing));
        }
    }
    for (name, key) in LOGGED_KEY_MEMBERS {
        identity.insert(name.to_owned(), get(raw, key).clone());
    }
    let auth_metadata = get(raw, AUTH_METADATA);
    match auth_metadata {
        Value::Object(members) => {
            identity.insert(
                "auth_metadata_priority".to_owned(),
                members.get("priority").cloned().unwrap_or(Value::Null),
            );
        }
        Value::Null => {}
        _ => {
            identity.insert("rejected".to_owned(), json!(["auth_metadata"]));
        }
    }
    for name in ["request_user", "cost_tracking_end_user_id"] {
        if let Some(kept) = recorded.and_then(|recorded| recorded.get(name)) {
            identity.insert(name.to_owned(), kept.clone());
        }
    }
    Value::Object(identity)
}

/// `usage_record` of a usage mapping.
fn usage_record(source: &Value) -> Value {
    let prompt = get(source, "prompt_tokens_details");
    let completion = get(source, "completion_tokens_details");
    json!({
        "prompt_tokens": get(source, "prompt_tokens"),
        "completion_tokens": get(source, "completion_tokens"),
        "total_tokens": get(source, "total_tokens"),
        "cached_tokens": get(prompt, "cached_tokens"),
        "prompt_audio_tokens": get(prompt, "audio_tokens"),
        "cache_write_tokens": get(prompt, "cache_write_tokens"),
        "cache_creation_tokens": get(prompt, "cache_creation_tokens"),
        "reasoning_tokens": get(completion, "reasoning_tokens"),
        "completion_audio_tokens": get(completion, "audio_tokens"),
        "cache_read_input_tokens": get(source, "cache_read_input_tokens"),
        "cache_creation_input_tokens": get(source, "cache_creation_input_tokens"),
        "duration_seconds": get(source, "duration_seconds"),
        "output_image_count": get(source, "output_image_count"),
    })
}

/// `_logged_usage`: the payload's usage object with its own token counts on top.
fn logged_usage(payload: &Value) -> Value {
    let mut source = object(get(metadata(payload), "usage_object"))
        .cloned()
        .unwrap_or_default();
    for name in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        source.insert(name.to_owned(), get(payload, name).clone());
    }
    usage_record(&Value::Object(source))
}

/// `cost`.
fn cost(payload: &Value) -> Value {
    let zero_cost = match get(payload, "zero_cost_diagnostic") {
        Value::Object(members) => json!({
            "reason": members.get("reason").cloned().unwrap_or(Value::Null),
            "reason_present": members.contains_key("reason"),
        }),
        other => other.clone(),
    };
    let failure = get(
        get(payload, "response_cost_failure_debug_info"),
        "error_str",
    );
    json!({
        "response_cost": get(payload, "response_cost"),
        "zero_cost": zero_cost,
        "cost_finalized": get(payload, "cost_finalized") == &Value::Bool(true),
        "response_cost_failure_debug_info": failure.as_str(),
    })
}

fn guardrail_entry(entry: &Value) -> Value {
    match entry {
        Value::Object(members) => {
            let mode = members
                .get("guardrail_mode")
                .cloned()
                .unwrap_or(Value::Null);
            json!({
                "mapping": true,
                "modes": if mode.is_array() { mode } else { Value::Array(vec![mode]) },
                "duration": members.get("duration").cloned().unwrap_or(Value::Null),
            })
        }
        _ => json!({"mapping": false}),
    }
}

/// `guardrail_info`.
fn guardrail_info(payload: &Value) -> Option<Value> {
    let raw = get(payload, "guardrail_information");
    if !json_truthy(raw) {
        return None;
    }
    Some(match raw {
        Value::Object(_) => Value::Array(vec![guardrail_entry(raw)]),
        Value::Array(entries) => Value::Array(entries.iter().map(guardrail_entry).collect()),
        _ => json!([{"mapping": false}]),
    })
}

pub(super) fn normalize_requested_service_tier(value: &Value) -> Option<String> {
    let requested = value.as_str()?.to_lowercase();
    KNOWN_REQUEST_SERVICE_TIERS
        .contains(&requested.as_str())
        .then_some(requested)
}

pub(super) fn requested_service_tier(payload: &Value) -> Option<String> {
    normalize_requested_service_tier(get(get(payload, "model_parameters"), "service_tier"))
}

/// `get_service_tier_from_standard_logging_payload`: the tier the provider served, else a known
/// tier the caller asked for.
fn service_tier(payload: &Value) -> Option<String> {
    let served = [
        get(get(payload, "response"), "service_tier"),
        get(get(metadata(payload), "usage_object"), "service_tier"),
    ];
    if let Some(tier) = served
        .iter()
        .filter_map(|tier| tier.as_str())
        .find(|tier| !tier.is_empty())
    {
        return Some(tier.to_owned());
    }
    requested_service_tier(payload)
}

/// `logged_request`.
fn logged_request(payload: &Value) -> Value {
    let metadata = metadata(payload);
    json!({
        "client_ip": get(metadata, "requester_ip_address"),
        "user_agent": get(metadata, "user_agent"),
        "service_tier": service_tier(payload),
        "stream": get(payload, "stream"),
    })
}

/// `mcp_tool_call`.
fn mcp_tool_call(payload: &Value) -> Option<Value> {
    let call = object(get(metadata(payload), "mcp_tool_call_metadata"))?;
    Some(json!({
        "name": call.get("name").cloned().unwrap_or(Value::Null),
        "server_name": call.get("mcp_server_name").cloned().unwrap_or(Value::Null),
    }))
}

/// `rate_limit_state`. The model group is the one the payload logs, which is where the logging
/// handlers read it from. The limiter's counts are read from the logged `additional_headers`,
/// which carry them as Python's mirror does, and the key's remaining counts per model group in
/// the request's metadata are left out, since the gateway's limiter stamps none there.
fn rate_limit_state(payload: &Value) -> Value {
    let hidden = get(payload, "hidden_params");
    let headers = object(get(hidden, "additional_headers"));
    let limiter_headers = headers.map(|headers| {
        Value::Object(
            headers
                .iter()
                .filter(|(name, _)| name.starts_with(LIMITER_HEADER_PREFIX))
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
        )
    });
    let header = |name: &str| {
        headers
            .and_then(|headers| headers.get(name))
            .cloned()
            .unwrap_or(Value::Null)
    };
    json!({
        "key_model_group": get(payload, "model_group"),
        "limiter_headers": limiter_headers,
        "provider_remaining_requests": header("x_ratelimit_remaining_requests"),
        "provider_remaining_tokens": header("x_ratelimit_remaining_tokens"),
        "hidden_params_present": hidden.is_object(),
        "additional_headers_present": headers.is_some(),
    })
}

/// Fills into `fields`, from `payload`, the key identity, cost, tags, guardrails, request, MCP
/// call, rate limit state and metadata labels the payload logs, which replace what the record told
/// of them, and the logged usage and overhead, which join it. `custom_prometheus_metadata_labels`
/// is a setting admit leaves to Python, so no metadata label is read.
pub fn derive(payload: &Value, fields: &mut FieldValues) {
    let recorded = fields
        .raw(Field::LoggedKeyIdentity)
        .ok()
        .flatten()
        .map(Cow::into_owned);
    fields.insert(
        Field::LoggedKeyIdentity,
        logged_key_identity(payload, recorded.as_ref()),
    );
    fields.insert(Field::Cost, cost(payload));
    if let Some(tags) = payload.get("request_tags").filter(|tags| !tags.is_null()) {
        fields.insert(Field::RequestTags, tags.clone());
    }
    if let Some(guardrails) = guardrail_info(payload) {
        fields.insert(Field::GuardrailInfo, guardrails);
    }
    fields.insert(Field::LoggedRequest, logged_request(payload));
    if let Some(call) = mcp_tool_call(payload) {
        fields.insert(Field::McpToolCall, call);
    }
    fields.insert(Field::RateLimitState, rate_limit_state(payload));
    fields.insert(Field::MetadataLabels, Value::Array(Vec::new()));
    let mut usage = fields
        .raw(Field::Usage)
        .ok()
        .flatten()
        .and_then(|usage| usage.as_object().cloned())
        .unwrap_or_default();
    usage.insert("logged".to_owned(), logged_usage(payload));
    fields.insert(Field::Usage, Value::Object(usage));
    let overhead = get(get(payload, "hidden_params"), "litellm_overhead_time_ms");
    if !overhead.is_null()
        && let Some(Value::Object(mut timing)) = fields
            .raw(Field::AttemptTiming)
            .ok()
            .flatten()
            .map(Cow::into_owned)
    {
        timing.insert("overhead_ms".to_owned(), overhead.clone());
        fields.insert(Field::AttemptTiming, Value::Object(timing));
    }
}

#[cfg(test)]
mod tests {
    use litellm_callbacks::FieldSet;
    use rstest::rstest;

    use super::*;

    fn payload() -> Value {
        json!({
            "model": "claude-haiku-5-5",
            "model_group": "claude",
            "stream": false,
            "prompt_tokens": 12,
            "completion_tokens": 7,
            "total_tokens": 19,
            "response_cost": 0.000_04,
            "cost_finalized": true,
            "request_tags": ["a"],
            "response": {},
            "model_parameters": {"service_tier": "AUTO"},
            "metadata": {
                "user_api_key_hash": "hash",
                "user_api_key_alias": null,
                "user_api_key_team_id": "team-1",
                "requester_ip_address": "10.0.0.1",
                "user_agent": "curl/8",
                "usage_object": {"prompt_tokens_details": {"cached_tokens": 4}},
                "user_api_key_auth_metadata": {"priority": "high"},
            },
            "hidden_params": {"additional_headers": {
                "x-ratelimit-api_key-remaining-requests": 99,
                "llm_provider-date": "today",
            }},
            "guardrail_information": {"guardrail_mode": "pre_call", "duration": 0.5},
        })
    }

    fn derived() -> FieldValues {
        let mut fields = FieldValues::new(FieldSet::of(&[
            Field::LoggedKeyIdentity,
            Field::Cost,
            Field::RequestTags,
            Field::GuardrailInfo,
            Field::LoggedRequest,
            Field::McpToolCall,
            Field::RateLimitState,
            Field::MetadataLabels,
            Field::Usage,
            Field::AttemptTiming,
        ]));
        fields.insert(
            Field::LoggedKeyIdentity,
            json!({"request_user": "u", "key_hash": "from-the-record"}),
        );
        fields.insert(Field::Usage, json!({"response": {"prompt_tokens": 12}}));
        derive(&payload(), &mut fields);
        fields
    }

    fn raw(fields: &FieldValues, field: Field) -> Value {
        fields
            .raw(field)
            .unwrap()
            .map_or(Value::Null, Cow::into_owned)
    }

    #[rstest]
    fn the_key_identity_is_the_payloads_with_the_requests_user_kept() {
        let identity = raw(&derived(), Field::LoggedKeyIdentity);
        assert_eq!(
            (
                &identity["key_hash"],
                &identity["team_id"],
                &identity["request_user"],
                &identity["auth_metadata_priority"],
                &identity["metadata_kind"],
            ),
            (
                &json!("hash"),
                &json!("team-1"),
                &json!("u"),
                &json!("high"),
                &json!("mapping"),
            )
        );
        assert!(
            identity["missing_keys"]
                .as_array()
                .unwrap()
                .contains(&json!("user_api_key_spend"))
        );
    }

    #[rstest]
    fn the_logged_usage_is_the_usage_object_under_the_payloads_counts() {
        let usage = raw(&derived(), Field::Usage);
        assert_eq!(usage["response"]["prompt_tokens"], 12);
        assert_eq!(
            (
                &usage["logged"]["prompt_tokens"],
                &usage["logged"]["total_tokens"],
                &usage["logged"]["cached_tokens"],
            ),
            (&json!(12), &json!(19), &json!(4))
        );
    }

    #[rstest]
    fn the_request_and_the_limiter_headers_are_read_off_the_payload() {
        let fields = derived();
        assert_eq!(
            raw(&fields, Field::LoggedRequest),
            json!({"client_ip": "10.0.0.1", "user_agent": "curl/8", "service_tier": "auto", "stream": false})
        );
        let state = raw(&fields, Field::RateLimitState);
        assert_eq!(
            state["limiter_headers"],
            json!({"x-ratelimit-api_key-remaining-requests": 99})
        );
        assert_eq!(state["key_model_group"], "claude");
        assert_eq!(
            raw(&fields, Field::GuardrailInfo),
            json!([{"mapping": true, "modes": ["pre_call"], "duration": 0.5}])
        );
        assert_eq!(raw(&fields, Field::Cost)["response_cost"], 0.000_04);
        assert_eq!(raw(&fields, Field::RequestTags), json!(["a"]));
    }

    #[rstest]
    #[case::the_tier_served(json!({"service_tier": "priority"}), json!({"service_tier": "flex"}), Some("priority"))]
    #[case::a_known_tier_asked_for(json!({}), json!({"service_tier": "Flex"}), Some("flex"))]
    #[case::an_unknown_tier_asked_for(json!({}), json!({"service_tier": "gold"}), None)]
    fn the_service_tier_is_the_one_served_else_a_known_one_asked_for(
        #[case] response: Value,
        #[case] parameters: Value,
        #[case] expected: Option<&str>,
    ) {
        let payload = json!({"response": response, "model_parameters": parameters, "metadata": {}});
        assert_eq!(service_tier(&payload).as_deref(), expected);
    }
}
