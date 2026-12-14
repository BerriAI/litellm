//! The `StandardLoggingPayload` of a `/v1/messages` call the gateway served or failed, built from
//! the call's record the way `get_standard_logging_object_payload` in
//! `litellm/litellm_core_utils/litellm_logging.py` builds it for the same call, and its
//! `StandardLoggingPayloadSetup` helpers.
//!
//! The caller keys are the labels of what the call is charged to: the key, its owner's id, the
//! team, organization and project ids and aliases, and the end user. Every input that would change
//! a key from the value set here is one admit sends to Python: a key with a team, owner or project
//! (whose spend, budget and email this logs none of), a budget Python reserves against, any
//! `x-litellm-*` header but the call id, body `metadata` beyond `user_id`, an MCP server that
//! forwards headers, and any `litellm_settings` or `general_settings` key the config types do not
//! name (`request_correlation_in_logs`, cold storage, `extra_spend_tag_headers`, guardrails,
//! prompt management, vector stores). So the keys those inputs fill (`session_id`, the team's and
//! owner's spend, budget and email, the customer and app keys, `spend_logs_metadata`,
//! `cold_storage_object_key`, `guardrail_information`, the autorouter keys, `classifier_*`) keep
//! the values Python logs without them.
//!
//! The cost keys are those of the cost the served attempt's route settled, as Python's
//! `record_route_cost` stores it. A call the route left unpriced logs what Python logs for a call
//! whose cost it could not work out: `response_cost` 0 and no `cost_breakdown`. `saved_cache_cost`
//! is 0 and the served model's cost map key has no entry.

use std::time::SystemTime;

use litellm_gateway_auth_core::record::Label;
use litellm_gateway_inference::record::{
    AttemptRecord, CallFailure, CallState, Charged, Ended, ServedMessage, unix,
};
use litellm_host::interceptors::{Cost as Settled, PricedCost};
use litellm_redaction::SecretRedactor;
use litellm_router_core::Deployment;
use litellm_standard_logging::{
    Budget, CLIENT_DISCONNECTED_MESSAGE, Caller, ClassifierAudit, ClientDisconnected,
    ErrorInformation, GuardrailStatus, HiddenParams, Key, LoggedErrorInformation, Metadata,
    ModelInformation, Named, StandardLoggingPayload, Status, Team, UsageSource, User,
    additional_headers, anthropic_response_headers, api_base, cache_hit_id,
    claude_subscription_usage, httpx_items,
    messages_response::{self, LoggedResponse, ResponseContext},
    reconstruct_model_name, used_client_oauth_token,
};
use serde_json::{Map, Value};

use super::{fields::route, logged_fields::LIMITER_HEADER_PREFIX};

/// What the payload reads besides the call's record.
pub struct Context<'a> {
    /// The deployment a call that ended on an error last ran on, which the caller looks up in the
    /// router's registry by [`failed_on`]. A served call's own deployment is on its record.
    pub failed_on: Option<&'a Deployment>,
    /// Python's `redact_string`, over the logged error message, traceback and `error_str`.
    pub redactor: &'a SecretRedactor,
    /// When the payload is built: the `created` of the logged response and a cache hit's id.
    pub now: SystemTime,
    /// Python's `token_counter(model=..., text=..., count_response_tokens=True)`, which the
    /// logged response's usage counts reasoning with when the answer does not report it, and a
    /// stream's output with when its usage does not count it.
    pub count_tokens: &'a dyn Fn(Option<&str>, &str) -> u64,
}

/// A call the payload is not built for.
#[derive(Debug, thiserror::Error)]
pub enum Unbuilt {
    #[error("the call has not ended")]
    NotEnded,
    #[error("the call's answer is not logged as Python logs it")]
    Response(#[from] messages_response::Error),
}

/// The id of the deployment a call that ended on an error last ran on, for
/// [`Context::failed_on`]. `None` for a call refused before it was routed.
pub fn failed_on(entries: &CallState) -> Option<&str> {
    entries.routing().map(|routing| routing.deployment_id())
}

/// `user_api_key_*` of the key the call is charged to, as `get_sanitized_user_information_from_key`
/// stamps it: the key, its owner, the team, organization and project labels it names and the
/// end user. The team's and owner's spend, budget and email stay unset because admit sends a key
/// with a team or owner row to Python, and no customer or app is served in Rust.
fn caller(charged: &Charged, request_route: Option<&str>) -> Caller {
    let Charged {
        key_hash,
        key_alias,
        user_id,
        team,
        org,
        project,
        end_user_id,
        spend,
        max_budget,
        budget_reset_at,
        metadata,
    } = charged;
    Caller {
        key: Key {
            hash: key_hash.clone(),
            alias: key_alias.clone(),
            budget: Budget {
                spend: *spend,
                max: *max_budget,
            },
            budget_reset_at: budget_reset_at.clone(),
            metadata: metadata.clone(),
        },
        user: User {
            id: user_id.clone(),
            ..User::default()
        },
        team: Team {
            id: team.as_ref().map(|team| team.id.clone()),
            alias: team.as_ref().and_then(|team| team.alias.clone()),
            ..Team::default()
        },
        organization: named_from_label(org.as_ref()),
        project: named_from_label(project.as_ref()),
        end_user_id: end_user_id.clone(),
        request_route: request_route.map(str::to_owned),
        ..Caller::default()
    }
}

fn named_from_label(label: Option<&Label>) -> Named {
    Named {
        id: label.map(|label| label.id.clone()),
        alias: label.and_then(|label| label.alias.clone()),
    }
}

/// `get_error_information(None)`: what a call that raised nothing logs as `error_information`.
fn nothing_raised() -> ErrorInformation {
    ErrorInformation {
        error_code: Some(String::new()),
        error_class: Some(String::new()),
        llm_provider: Some(String::new()),
        traceback: Some(String::new()),
        error_message: Some(String::new()),
        ..ErrorInformation::default()
    }
}

/// `get_error_information_for_logging_payload`: the exception's `error_information` and the
/// failure handler's `redact_string(str(exception))`, or the fixed 499 of a client that left.
fn error(
    failure: Option<&CallFailure>,
    redact: &impl Fn(&str) -> String,
) -> (LoggedErrorInformation, Option<String>) {
    match failure {
        Some(raised @ CallFailure::Raised { .. }) => (
            raised.error_information(redact).into(),
            Some(raised.error_str(redact)),
        ),
        Some(CallFailure::ClientDisconnected) => (
            ClientDisconnected.into(),
            Some(CLIENT_DISCONNECTED_MESSAGE.to_owned()),
        ),
        None => (nothing_raised().into(), None),
    }
}

/// The cost a served call is charged, as its `Charge` holds it, `None` when the route left it unpriced,
/// and the `cost_breakdown` `store_receipt_breakdown` stores for a call the route priced. A
/// provider's own figure is taken as `response_cost_calculator` takes `_provider_reported_cost`,
/// with no breakdown.
fn settled_cost(entries: &CallState) -> Option<(f64, Option<Value>)> {
    let priced = match entries.served_call()?.charge.cost.as_ref()? {
        Settled::Reported { amount } => return Some((amount.as_f64()?, None)),
        Settled::Priced(priced) => &**priced,
        Settled::CacheHit => return Some((0.0, None)),
        Settled::Metered(_) | Settled::Deferred => return None,
    };
    Some((priced.receipt.total, Some(cost_breakdown(priced))))
}

/// `set_cost_breakdown` over the receipt `store_receipt_breakdown` hands it, in the order it sets
/// the keys: a cache or reasoning cost only when it is above 0, and no `additional_costs`, which
/// `store_receipt_breakdown` does not pass.
fn cost_breakdown(priced: &PricedCost) -> Value {
    let receipt = &priced.receipt;
    let mut breakdown = Map::new();
    let mut set = |key: &str, value: Value| breakdown.insert(key.to_owned(), value);
    set("total_cost", receipt.total.into());
    set("service_tier", priced.service_tier.clone().into());
    set("data_residency", priced.data_residency.clone().into());
    set(
        "vertex_location",
        receipt.basis.vertex_location.as_deref().into(),
    );
    set("input_cost", receipt.prompt.get().into());
    set("output_cost", receipt.completion.get().into());
    set("tool_usage_cost", receipt.tools.get().into());
    for (key, cost) in [
        ("cache_read_cost", receipt.breakdown.cache_read),
        ("cache_creation_cost", receipt.breakdown.cache_creation),
        ("reasoning_cost", receipt.breakdown.reasoning),
    ] {
        if cost > 0.0 {
            set(key, cost.into());
        }
    }
    set("original_cost", receipt.original().into());
    set("discount_percent", receipt.discount.percent.into());
    set("discount_amount", receipt.discount.amount.into());
    set("margin_percent", receipt.margin.percent.into());
    set("margin_fixed_amount", receipt.margin.fixed.into());
    set("margin_total_amount", receipt.margin.total.into());
    Value::Object(breakdown)
}

/// Every string a logged message carries, joined by a newline: its role, its content, the text
/// of each content block, and a tool call's input.
fn message_text(value: &Value, text: &mut String) {
    match value {
        Value::String(carried) => {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(carried);
        }
        Value::Array(items) => items.iter().for_each(|item| message_text(item, text)),
        Value::Object(fields) => fields.values().for_each(|value| message_text(value, text)),
        _ => {}
    }
}

/// Python's `count_prompt_tokens` for the call: `token_counter(model=..., messages=...)` over
/// the request as the payload logs it, the `system` prompt in front of the messages
/// (`LoggedRequest::messages`). It is what a stream whose events report no prompt count is
/// billed, in place of the `0` the passthrough handler leaves it with.
///
/// Python counts each message's text with the model's tokenizer and adds its chat framing
/// (three tokens a message and three for the reply), and reads an image block's size; this
/// counts the text each message carries, so the count is close to Python's rather than equal.
fn count_prompt(
    messages: &Value,
    model: &str,
    count_tokens: &dyn Fn(Option<&str>, &str) -> u64,
) -> u64 {
    let Some(messages) = messages.as_array() else {
        return 0;
    };
    messages
        .iter()
        .map(|message| {
            let mut text = String::new();
            message_text(message, &mut text);
            count_tokens(Some(model), &text)
        })
        .sum()
}

/// The `ModelResponse` Python logs for the answer that served the call:
/// `_handle_anthropic_messages_response_logging` over a complete answer or a stream.
/// `model` is `model_call_details["model"]`, which names a stream's response.
fn logged_response(
    served: &ServedMessage,
    entries: &CallState,
    model: &str,
    created: u64,
    count_tokens: &dyn Fn(Option<&str>, &str) -> u64,
) -> Result<LoggedResponse, messages_response::Error> {
    let minted = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let fallback_id = match served {
        ServedMessage::Complete(_) => minted.as_str(),
        ServedMessage::Streamed(_) => entries.call_id.as_deref().unwrap_or_default(),
    };
    let count_prompt_tokens = || count_prompt(&entries.logged_request.messages, model, count_tokens);
    let context = ResponseContext {
        created,
        fallback_id,
        requested_speed: entries
            .logged_request
            .model_parameters
            .get("speed")
            .and_then(Value::as_str),
        count_tokens,
        count_prompt_tokens: &count_prompt_tokens,
    };
    served.logged_response(model, &context)
}

/// A count of the logged usage, `usage_dict.get(name, 0)`.
fn tokens(usage: &Map<String, Value>, name: &str) -> u64 {
    usage.get(name).and_then(Value::as_u64).unwrap_or_default()
}

/// The `hidden_params.additional_headers` Python logs: the exception's response headers on a
/// failure (`_extract_response_obj_and_hidden_params`, none when it carried none), those
/// `AnthropicConfig.transform_response` keeps on a complete answer, and none on a stream, whose
/// joined `ModelResponse` carries no hidden params.
fn logged_headers(
    failure: Option<&CallFailure>,
    served: Option<&ServedMessage>,
    attempt: Option<&AttemptRecord>,
) -> Option<Map<String, Value>> {
    if let Some(CallFailure::Raised { headers, .. }) = failure {
        return (!headers.is_empty()).then(|| additional_headers(&httpx_items(headers)));
    }
    match served? {
        ServedMessage::Complete(_) => {
            let provider_headers = attempt.map_or(&[][..], |attempt| &attempt.provider_headers);
            Some(additional_headers(&anthropic_response_headers(
                provider_headers,
            )))
        }
        ServedMessage::Streamed(_) => None,
    }
}

/// `logged`, with the `x-ratelimit-*` counts the rate limiter added to a successful call's
/// response merged over it, as `_mirror_ratelimit_response_into_logging_payload` in
/// `parallel_request_limiter_v3.py` merges its statuses into the logged `additional_headers`
/// before the success callbacks read them. A call the limiter counted nothing on keeps `logged`.
fn with_limiter_headers(
    logged: Option<Map<String, Value>>,
    added: &Map<String, Value>,
) -> Option<Map<String, Value>> {
    let mut limiter = added
        .iter()
        .filter(|(name, _)| name.starts_with(LIMITER_HEADER_PREFIX))
        .peekable();
    if limiter.peek().is_none() {
        return logged;
    }
    let mut merged = logged.unwrap_or_default();
    merged.extend(limiter.map(|(name, value)| (name.clone(), value.clone())));
    Some(merged)
}

/// The call's `StandardLoggingPayload`, as `get_standard_logging_object_payload` builds it for a
/// `/v1/messages` call that ended: with `status="success"` and the served answer, or
/// `status="failure"` and the exception the call raised.
pub fn standard_logging_payload(
    entries: &CallState,
    context: &Context<'_>,
) -> Result<StandardLoggingPayload, Unbuilt> {
    let end = entries.end().ok_or(Unbuilt::NotEnded)?;
    let served = entries.served_call();
    let deployment = match served {
        Some(served) => Some(served.deployment.as_ref()),
        None => context.failed_on,
    };
    let served_model = deployment.map(Deployment::served_model);
    let provider = served_model
        .and_then(|served| served.provider)
        .map(str::to_owned);
    let raised = matches!(entries.failure, Some(CallFailure::Raised { .. }))
        || entries.ended() == Some(Ended::Failed);
    let call_id = entries.call_id.clone().unwrap_or_default();

    // `model_call_details["model"]`: the deployment's model without its provider once routed,
    // else the model the request named.
    let requested = entries.model().unwrap_or_default();
    let kwargs_model = served_model.map_or(requested, |served| served.model);
    let model = reconstruct_model_name(
        kwargs_model,
        provider.as_deref(),
        deployment.map(|deployment| deployment.params.model.as_str()),
    );

    let served_message = entries.served_message.as_ref().filter(|_| !raised);
    let created = context
        .now
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    let response = served_message
        .map(|message| {
            logged_response(
                message,
                entries,
                kwargs_model,
                created,
                context.count_tokens,
            )
        })
        .transpose()?;
    let usage = match &response {
        Some(response) => match serde_json::to_value(&response.usage) {
            Ok(Value::Object(usage)) => usage,
            _ => Map::new(),
        },
        None => Map::new(),
    };
    // `get_usage_source`: a call logged with no usage at all, which is every call that raised,
    // carried none; a served answer says on its own where its counts came from.
    let usage_source = response
        .as_ref()
        .map_or(UsageSource::None, |response| response.usage_source);

    let cache_hit = entries
        .attempt
        .as_ref()
        .and_then(AttemptRecord::cache_key)
        .is_some();
    let provider_id = response
        .as_ref()
        .map(|response| response.id.as_str())
        .filter(|id| !id.is_empty());
    let id = provider_id.unwrap_or(&call_id);
    let id = match cache_hit {
        true => cache_hit_id(id, unix(context.now)),
        false => id.to_owned(),
    };

    let start = unix(entries.start());
    let end = unix(end);
    let completion_start = served
        .and_then(|served| served.first_event)
        .or(entries.first_event)
        .map_or(end, unix);
    let response_time = match entries.stream() {
        true => completion_start - start,
        false => end - start,
    };

    let attempt = entries
        .attempt
        .as_ref()
        .or_else(|| entries.failed_attempts.last());
    let facts = &entries.request_facts;
    let client_sent_oauth_token = Some(facts.client_sent_oauth_token);
    let served_headers = served
        .and(entries.attempt.as_ref())
        .map_or(&[][..], |attempt| &attempt.provider_headers);
    let logged = &entries.logged_request;
    let redact = |text: &str| context.redactor.redact(text);
    let (error_information, error_str) = error(entries.failure.as_ref(), &redact);

    // A failure logs `response_cost` 0 (`_failure_handler_helper_fn`) and a cache hit its own
    // cost, both copied into the hidden params, as is a served call's settled cost. A cost that
    // is not finite is logged as 0 with no breakdown (`_recorded_response_cost`).
    let settled = match raised || cache_hit {
        true => Some((0.0, None)),
        false => settled_cost(entries),
    };
    let hidden_response_cost = settled
        .as_ref()
        .map(|(cost, _)| if cost.is_finite() { *cost } else { 0.0 });
    let (response_cost, cost_breakdown) = match settled {
        Some((cost, breakdown)) if cost.is_finite() => (cost, breakdown),
        _ => (0.0, None),
    };

    Ok(StandardLoggingPayload {
        classifier_audit: ClassifierAudit::default(),
        id,
        litellm_call_id: entries.call_id.clone(),
        trace_id: entries.trace_id.clone(),
        session_id: String::new(),
        call_type: entries.call_type,
        cache_hit: Some(cache_hit),
        cache_key: None,
        stream: (entries.stream() && response.is_some()).then_some(true),
        status: match raised {
            true => Status::Failure,
            false => Status::Success,
        },
        guardrail_status: GuardrailStatus::NotRun,
        custom_llm_provider: provider.clone(),
        saved_cache_cost: 0.0,
        start_time: start,
        end_time: end,
        completion_start_time: completion_start,
        response_time,
        model,
        caller: caller(&entries.charged, entries.call_type.map(route)),
        requester_ip_address: Some(facts.requester_ip_address.clone()),
        user_agent: Some(facts.user_agent.clone()),
        metadata: Metadata {
            requester_metadata: logged.requester_metadata.clone(),
            requester_custom_headers: facts.requester_custom_headers.clone(),
            usage_object: Some(usage.clone()),
            usage_source: Some(usage_source),
            used_client_oauth_token: used_client_oauth_token(
                client_sent_oauth_token,
                provider.as_deref(),
            ),
            claude_subscription_usage: claude_subscription_usage(
                provider.as_deref(),
                client_sent_oauth_token,
                served_headers,
            ),
            ..Metadata::default()
        },
        cost_finalized: false,
        response_cost,
        cost_breakdown,
        autorouter_savings: None,
        autorouter_savings_estimate: None,
        autorouter_baseline_observation: None,
        total_tokens: tokens(&usage, "total_tokens"),
        prompt_tokens: tokens(&usage, "prompt_tokens"),
        completion_tokens: tokens(&usage, "completion_tokens"),
        request_tags: facts
            .user_agent_tags
            .iter()
            .map(|tag| Value::from(tag.as_str()))
            .collect(),
        request_model_access_groups: Vec::new(),
        end_user: entries.charged.end_user_id.clone(),
        api_base: api_base(attempt.and_then(|attempt| attempt.url.as_deref())),
        model_group: Some(match (served, deployment) {
            (Some(served), _) => served.model_group.clone(),
            (None, Some(deployment)) => deployment.model_name.clone(),
            (None, None) => String::new(),
        }),
        model_id: Some(deployment.map_or_else(String::new, |deployment| deployment.id.clone())),
        messages: logged.messages.clone(),
        response: response
            .map(|response| serde_json::to_value(response).unwrap_or_default())
            .unwrap_or_else(|| Value::Object(Map::new())),
        model_parameters: logged.model_parameters.clone(),
        hidden_params: HiddenParams {
            response_cost: hidden_response_cost,
            additional_headers: {
                let logged = logged_headers(
                    entries.failure.as_ref(),
                    served_message,
                    entries.attempt.as_ref(),
                );
                match raised {
                    true => logged,
                    false => with_limiter_headers(logged, entries.response_headers()),
                }
            },
            litellm_model_name: deployment.map(|deployment| deployment.params.model.clone()),
            ..HiddenParams::default()
        },
        model_map_information: ModelInformation {
            model_map_key: deployment
                .map(|deployment| deployment.params.model.clone())
                .unwrap_or_default(),
            model_map_value: None,
        },
        error_str,
        error_information: Some(error_information),
        response_cost_failure_debug_info: None,
        zero_cost_diagnostic: None,
        guardrail_information: None,
        standard_built_in_tools_params: None,
    })
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc, time::Duration};

    use litellm_cost::{
        money::Usd,
        receipt::{Breakdown, Receipt},
    };
    use litellm_gateway_inference::{
        CallType, Charge, ServedCall,
        record::{self, CallRecord, RequestFacts},
    };
    use litellm_router_core::DeploymentSpec;
    use litellm_standard_logging::{
        ExceptionClass, LoggedException, RateLimitCategory, messages_response::StreamedMessage,
    };
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    const KEY_HASH: &str = "88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b";
    const API_BASE: &str = "https://api.anthropic.com";
    const MODEL_GROUP: &str = "claude-sonnet-4-5";
    const PROVIDER_ERROR: &str = r#"litellm.BadRequestError: AnthropicException - {"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: must be greater than or equal to 1"}}"#;
    const LIMIT: &str = "Limit type: requests. Current limit: 1, Remaining: 0. Limit resets at: 2026-01-01 12:01:00 UTC";

    /// The deployment `record.py` routes its calls to.
    fn deployment() -> Arc<Deployment> {
        let spec = DeploymentSpec {
            model_name: MODEL_GROUP.to_owned(),
            litellm_params: Map::from_iter([
                (
                    "model".to_owned(),
                    json!("anthropic/claude-sonnet-4-5-20250929"),
                ),
                ("api_base".to_owned(), json!(API_BASE)),
            ]),
            model_info: Map::from_iter([("id".to_owned(), json!("deployment-1"))]),
            extra: Map::new(),
            provider: Some("anthropic".to_owned()),
        };
        Arc::new(Deployment::from_spec(spec).unwrap())
    }

    fn pairs(headers: &[(&str, &str)]) -> Vec<(String, String)> {
        headers
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn object(value: Value) -> Map<String, Value> {
        serde_json::from_value(value).unwrap()
    }

    /// The body of the `/v1/messages` request `record.py` makes.
    fn request_body(stream: bool) -> Map<String, Value> {
        let mut body = object(json!({
            "model": MODEL_GROUP,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Hey"}],
        }));
        if stream {
            body.insert("stream".to_owned(), json!(true));
        }
        body
    }

    /// The `/v1/messages` request `record.py` makes with its bare virtual key, as the record
    /// holds it once read and before any attempt. `record.py` logs an empty
    /// `requester_metadata` for its body, which sends no `metadata`.
    fn requested(entries: &mut CallState, stream: bool) {
        entries.call_type = Some(CallType::AnthropicMessages);
        entries.call_id = Some("call-1".to_owned());
        entries.trace_id = "trace-1".to_owned();
        entries.charged = Charged {
            key_hash: Some(KEY_HASH.to_owned()),
            key_alias: Some("ci-key".to_owned()),
            spend: Some(0.25),
            metadata: Some(Map::new()),
            ..Charged::default()
        };
        let body = request_body(stream);
        entries.logged_request.record_request_body(
            &body,
            litellm_standard_logging::MAX_BASE64_LENGTH_FOR_LOGGING,
        );
        entries.logged_request.requester_metadata = Some(Map::new());
        entries.hold(body);
        entries.release();
        entries.request_facts = RequestFacts {
            requester_ip_address: "10.0.0.1".to_owned(),
            user_agent: "curl/8.7.1".to_owned(),
            user_agent_tags: vec![
                "User-Agent: curl".to_owned(),
                "User-Agent: curl/8.7.1".to_owned(),
            ],
            requester_custom_headers: Some(BTreeMap::new()),
            client_sent_oauth_token: false,
        };
    }

    /// What an attempt logs of `record.py`'s request: its messages, and the optional params
    /// `record.py` hands the logging object.
    fn attempted(entries: &mut CallState, stream: bool) {
        let mut model_parameters = object(json!({"max_tokens": 64}));
        if stream {
            model_parameters.insert("stream".to_owned(), json!(true));
        }
        entries.logged_request.messages = json!([{"role": "user", "content": "Hey"}]);
        entries.logged_request.model_parameters = model_parameters;
    }

    fn sent_to_the_provider(deployment: &Arc<Deployment>) -> AttemptRecord {
        AttemptRecord {
            url: Some(API_BASE.to_owned()),
            ..AttemptRecord::on(deployment.clone())
        }
    }

    fn served(entries: &mut CallState, deployment: &Arc<Deployment>, message: ServedMessage) {
        let first_event = entries
            .stream()
            .then(|| entries.start() + Duration::from_millis(750));
        let stream = entries.stream();
        attempted(entries, stream);
        entries.served_message = Some(message);
        entries.attempt = Some(sent_to_the_provider(deployment));
        entries.serve(ServedCall {
            model_group: MODEL_GROUP.to_owned(),
            deployment: deployment.clone(),
            response_id: Some("msg_01".to_owned()),
            charge: Charge {
                usage: None,
                cost: Some(Settled::Priced(Box::new(priced(Breakdown::default())))),
            },
            first_event,
        });
    }

    /// The price of `record.py`'s answer, 10 input and 5 output tokens of the deployment's
    /// model, with `breakdown` as its token-type breakdown.
    fn priced(breakdown: Breakdown) -> PricedCost {
        let prompt = 10.0 * 3e-6;
        let completion = 5.0 * 1.5e-5;
        PricedCost {
            receipt: Receipt {
                prompt: Usd::new(prompt).unwrap(),
                completion: Usd::new(completion).unwrap(),
                breakdown,
                ..Receipt::of_total(prompt + completion)
            },
            service_tier: None,
            data_residency: None,
            output_tokens: None,
        }
    }

    /// The answer `record.py` serves, which it logs for a stream too, as its assembled response.
    fn complete_body() -> Map<String, Value> {
        object(json!({
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5-20250929",
            "content": [{"type": "text", "text": "Hi"}],
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        }))
    }

    fn complete_message() -> ServedMessage {
        ServedMessage::Complete(complete_body())
    }

    fn unary_success(entries: &mut CallState, deployment: &Arc<Deployment>) {
        requested(entries, false);
        served(entries, deployment, complete_message());
    }

    /// `record.py`'s `TEAM_KEY`: the key names a team, organization and project and the call an
    /// end user.
    fn team_key_success(entries: &mut CallState, deployment: &Arc<Deployment>) {
        requested(entries, false);
        let label = |id: &str, alias: &str| Label {
            id: id.to_owned(),
            alias: Some(alias.to_owned()),
        };
        entries.charged.team = Some(label("team-1", "ci-team"));
        entries.charged.org = Some(label("org-1", "ci-org"));
        entries.charged.project = Some(label("project-1", "ci-project"));
        entries.charged.end_user_id = Some("end-user-1".to_owned());
        served(entries, deployment, complete_message());
    }

    fn stream_success(entries: &mut CallState, deployment: &Arc<Deployment>) {
        requested(entries, true);
        served(entries, deployment, complete_message());
    }

    fn failed(
        entries: &mut CallState,
        exception: LoggedException,
        error_str: String,
        headers: Vec<(String, String)>,
    ) {
        entries.fail(
            CallFailure::Raised {
                exception,
                error_str,
                headers,
            },
            None,
        );
    }

    fn provider_4xx(entries: &mut CallState, deployment: &Arc<Deployment>) {
        requested(entries, false);
        attempted(entries, false);
        entries.failed_attempts = vec![sent_to_the_provider(deployment)];
        failed(
            entries,
            LoggedException {
                class: ExceptionClass::BadRequest,
                code: "400".to_owned(),
                llm_provider: "anthropic".to_owned(),
                message: PROVIDER_ERROR.to_owned(),
                provider_request_id: None,
                rate_limit_category: None,
                rate_limit_type: None,
                proxy_type: None,
                traceback: String::new(),
            },
            PROVIDER_ERROR.to_owned(),
            Vec::new(),
        );
    }

    /// The key's rpm limit refused the call before it was routed, with the exception
    /// `record.py` raises, which names no limit type.
    fn key_limit_429(entries: &mut CallState, _: &Arc<Deployment>) {
        requested(entries, false);
        failed(
            entries,
            LoggedException {
                class: ExceptionClass::ProxyRateLimit,
                code: "429".to_owned(),
                llm_provider: "litellm_proxy".to_owned(),
                message: format!(
                    "litellm.RateLimitError: Rate limit exceeded for api_key: {KEY_HASH}. {LIMIT}"
                ),
                provider_request_id: None,
                rate_limit_category: Some(RateLimitCategory::LitellmRateLimit),
                rate_limit_type: None,
                proxy_type: None,
                traceback: String::new(),
            },
            format!("429: Rate limit exceeded for api_key: {KEY_HASH}. {LIMIT}"),
            pairs(&[
                ("retry-after", "60"),
                ("rate_limit_type", "requests"),
                ("rate_limited_by", "api_key"),
                ("reset_at", "2026-01-01 12:01:00 UTC"),
            ]),
        );
    }

    type Scenario = fn(&mut CallState, &Arc<Deployment>);

    /// The payload built for the call `scenario` records, as the JSON document it renders to.
    /// `failed_on` hands the builder the deployment the router registry names for a call that
    /// ended on a failed attempt.
    fn built(scenario: Scenario, failed_on: bool) -> Result<Value, Unbuilt> {
        built_on(deployment(), scenario, failed_on)
    }

    fn built_on(
        deployment: Arc<Deployment>,
        scenario: Scenario,
        failed_on: bool,
    ) -> Result<Value, Unbuilt> {
        built_counting(deployment, scenario, failed_on, &|_, _| 0)
    }

    /// The payload built for the call `scenario` records, with `count_tokens` as the tokenizer
    /// Python's `token_counter` is for it.
    fn built_counting(
        deployment: Arc<Deployment>,
        scenario: Scenario,
        failed_on: bool,
        count_tokens: &dyn Fn(Option<&str>, &str) -> u64,
    ) -> Result<Value, Unbuilt> {
        let redactor = SecretRedactor::new(16);
        let scoped = || {
            record::write(|entries| {
                scenario(entries, &deployment);
                let context = Context {
                    failed_on: failed_on.then_some(&*deployment),
                    redactor: &redactor,
                    now: SystemTime::now(),
                    count_tokens,
                };
                standard_logging_payload(entries, &context)
                    .map(|payload| serde_json::to_value(payload).unwrap())
            })
            .unwrap()
        };
        futures_util::FutureExt::now_or_never(record::scope(CallRecord::new(), async { scoped() }))
            .unwrap()
    }

    /// The values the goldens hold that the record cannot: the times, which `record.py` fixes,
    /// the cache savings and cost map entry, which the record does not carry yet, and the
    /// response's `created`, which the goldens mask to 0.
    const FROM_THE_GOLDEN: [&str; 6] = [
        "/startTime",
        "/endTime",
        "/completionStartTime",
        "/response_time",
        "/saved_cache_cost",
        "/model_map_information/model_map_value",
    ];

    fn masked(mut built: Value, golden: &Value) -> Value {
        for pointer in FROM_THE_GOLDEN {
            *built.pointer_mut(pointer).unwrap() = golden.pointer(pointer).unwrap().clone();
        }
        if let Some(created) = built.pointer_mut("/response/created") {
            *created = json!(0);
        }
        built
    }

    /// The golden as the proxy logs the same call: `add_litellm_data_to_request` always stamps
    /// whether the client sent an OAuth token, which `record.py` leaves out of its metadata, and
    /// the failure handler redacts `error_str`, which `record.py` passes as raised. A call refused
    /// before its first attempt logs `model_parameters` `refused_with`, since
    /// `_handle_logging_proxy_only_error` hands the logging object only the body's `stream`
    /// where `record.py` hands it a routed call's optional params.
    fn as_the_proxy_logs(
        mut golden: Value,
        error_str: Option<&str>,
        refused_with: Option<Value>,
    ) -> Value {
        golden["metadata"]["used_client_oauth_token"] = json!(false);
        if let Some(error_str) = error_str {
            golden["error_str"] = json!(error_str);
        }
        if let Some(model_parameters) = refused_with {
            golden["model_parameters"] = model_parameters;
        }
        golden
    }

    #[rstest]
    #[case::unary_success(
        unary_success,
        false,
        None,
        None,
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../standard-logging/tests/goldens/unary_success.json"))
    )]
    #[case::team_key_success(
        team_key_success,
        false,
        None,
        None,
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../standard-logging/tests/goldens/team_key_success.json"))
    )]
    #[case::stream_success(
        stream_success,
        false,
        None,
        None,
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../standard-logging/tests/goldens/stream_success.json"))
    )]
    #[case::provider_4xx(
        provider_4xx,
        true,
        None,
        None,
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../standard-logging/tests/goldens/provider_4xx.json"))
    )]
    #[case::key_limit_429(
        key_limit_429,
        false,
        Some(concat!("429: Rate limit exceeded for REDACTED ", "Limit type: requests. Current limit: 1, Remaining: 0. Limit resets at: 2026-01-01 12:01:00 UTC")),
        Some(json!({})),
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../standard-logging/tests/goldens/key_limit_429.json"))
    )]
    fn a_messages_call_logs_the_payload_python_logs_for_it(
        #[case] scenario: Scenario,
        #[case] failed_on: bool,
        #[case] redacted_error_str: Option<&str>,
        #[case] refused_with: Option<Value>,
        #[case] golden: &str,
    ) {
        let golden: Value = serde_json::from_str(golden).unwrap();
        let built = masked(built(scenario, failed_on).unwrap(), &golden);
        assert_eq!(
            serde_json::to_string(&built).unwrap(),
            serde_json::to_string(&as_the_proxy_logs(golden, redacted_error_str, refused_with))
                .unwrap()
        );
    }

    fn seconds(document: &Value, key: &str) -> f64 {
        document[key].as_f64().unwrap()
    }

    /// The seconds from the start a call logs as its completion start and its response time.
    fn timed(scenario: Scenario) -> (f64, f64, f64) {
        let document = built(scenario, false).unwrap();
        let start = seconds(&document, "startTime");
        (
            seconds(&document, "completionStartTime") - start,
            seconds(&document, "endTime") - start,
            seconds(&document, "response_time"),
        )
    }

    #[rstest]
    fn a_complete_answer_starts_and_takes_until_it_ends() {
        let (completion_start, end, response_time) = timed(unary_success);
        assert_eq!((completion_start, response_time), (end, end));
    }

    #[rstest]
    fn a_stream_starts_and_takes_until_its_first_event() {
        let (completion_start, _, response_time) = timed(stream_success);
        assert!((completion_start - 0.75).abs() < 1e-3 && (response_time - 0.75).abs() < 1e-3);
    }

    const STREAM_START: &str = r#"{"type":"message_start","message":{"id":"msg_s","model":"claude-sonnet-4-5-20250929","usage":{"input_tokens":3,"output_tokens":1}}}"#;
    const STREAM_TEXT: &str =
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}"#;
    const STREAM_END: &str = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}"#;

    fn streamed(entries: &mut CallState, deployment: &Arc<Deployment>) {
        requested(entries, true);
        let mut stream = StreamedMessage::default();
        for event in [STREAM_START, STREAM_TEXT, STREAM_END] {
            stream.see(event);
        }
        served(
            entries,
            deployment,
            ServedMessage::Streamed(Box::new(stream)),
        );
    }

    /// The same stream with no usage on any event, as a provider that reports none sends it.
    const UNCOUNTED_START: &str =
        r#"{"type":"message_start","message":{"id":"msg_s","model":"claude-sonnet-4-5-20250929"}}"#;
    const UNCOUNTED_END: &str = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#;

    fn uncounted_stream(entries: &mut CallState, deployment: &Arc<Deployment>) {
        requested(entries, true);
        let mut stream = StreamedMessage::default();
        for event in [UNCOUNTED_START, STREAM_TEXT, UNCOUNTED_END] {
            stream.see(event);
        }
        served(
            entries,
            deployment,
            ServedMessage::Streamed(Box::new(stream)),
        );
    }

    /// The answer `record.py` serves with its `usage` block left out.
    fn answer_without_usage(entries: &mut CallState, deployment: &Arc<Deployment>) {
        requested(entries, false);
        let mut body = complete_body();
        body.remove("usage");
        served(entries, deployment, ServedMessage::Complete(body));
    }

    #[rstest]
    #[case::a_complete_answer_the_provider_counted(unary_success as Scenario, "provider")]
    #[case::an_answer_that_carried_no_usage(answer_without_usage as Scenario, "none")]
    #[case::a_stream_its_events_counted(streamed as Scenario, "provider")]
    #[case::a_stream_no_event_counted(uncounted_stream as Scenario, "estimated")]
    #[case::a_call_that_raised(provider_4xx as Scenario, "none")]
    fn a_call_says_where_the_tokens_it_is_billed_for_came_from(
        #[case] scenario: Scenario,
        #[case] source: &str,
    ) {
        assert_eq!(
            built(scenario, false).unwrap()["metadata"]["usage_source"],
            json!(source)
        );
    }

    #[rstest]
    fn an_answer_without_usage_is_still_logged_at_no_tokens() {
        let document = built(answer_without_usage, false).unwrap();
        assert_eq!(
            (
                &document["status"],
                &document["prompt_tokens"],
                &document["total_tokens"],
            ),
            (&json!("success"), &json!(0), &json!(0))
        );
    }

    /// A stream whose events report no prompt count is billed for the request it sent, counted
    /// as Python's `count_prompt_tokens` counts it, instead of the `0` the passthrough handler
    /// leaves the builder with. The counter here counts a character as a token, so the request's
    /// one message (`user` and `Hey`) counts 8 and the `Hi` it answered with counts 2.
    #[rstest]
    fn a_stream_its_events_left_uncounted_bills_the_request_it_sent() {
        let per_character = |_: Option<&str>, text: &str| text.len() as u64;

        let document =
            built_counting(deployment(), uncounted_stream, false, &per_character).unwrap();

        assert_eq!(
            (
                &document["metadata"]["usage_source"],
                &document["prompt_tokens"],
                &document["completion_tokens"],
                &document["total_tokens"],
            ),
            (&json!("estimated"), &json!(8), &json!(2), &json!(10))
        );
    }

    #[rstest]
    #[case::missing_usage(false, false, None)]
    #[case::null_usage(true, false, None)]
    #[case::unmapped_model(false, true, None)]
    #[case::cached(false, false, Some(Settled::CacheHit))]
    #[case::reported_zero(false, false, Some(Settled::Reported { amount: 0.into() }))]
    #[case::priced_free(false, false, Some(Settled::Priced(Box::new(PricedCost {
        receipt: Receipt::of_total(0.0),
        service_tier: None,
        data_residency: None,
        output_tokens: Some(0),
    }))))]
    fn estimated_stream_cost_is_shared_by_the_logged_payload_and_charge(
        #[case] null_usage: bool,
        #[case] unmapped: bool,
        #[case] existing: Option<Settled>,
    ) {
        use litellm_cost::query::{Modalities, TokenUsage};
        use litellm_host::interceptors::StreamMeter;
        use litellm_inference_messages::{PricedCall, PricingIdentity, price_call};
        use litellm_model_catalog::{CostLookup, CostMap, PricingContext};
        use super::super::payloads::LoggingPayloads;

        let test = || {
            record::write(|entries| {
                let deployment = deployment();
                uncounted_stream(entries, &deployment);
                if null_usage {
                    let mut stream = StreamedMessage::default();
                    for event in [
                        r#"{"type":"message_start","message":{"id":"msg_s","model":"claude-sonnet-4-5-20250929","usage":null}}"#,
                        STREAM_TEXT,
                        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":null}"#,
                    ] {
                        stream.see(event);
                    }
                    entries.served_message = Some(ServedMessage::Streamed(Box::new(stream)));
                }
                let meter = StreamMeter::default();
                meter.set_estimator(move |prompt, completion| {
                    let map = CostMap::from_bundled();
                    let context = PricingContext::default();
                    let lookup = CostLookup::new(map.catalog(), &context);
                    let model = if unmapped { "no-such-model" } else { "claude-sonnet-4-5-20250929" };
                    let call = PricedCall {
                        provider: "anthropic".into(),
                        request_model: model.into(),
                        response_model: Some(model.into()),
                        identity: PricingIdentity::default(),
                        usage: TokenUsage {
                            prompt_tokens: prompt,
                            input: Modalities { text: prompt, ..Modalities::default() },
                            output: Modalities { text: completion, ..Modalities::default() },
                            ..TokenUsage::default()
                        },
                        service_tier: None,
                    };
                    let receipt = price_call(&lookup, &call, jiff::Timestamp::now())?;
                    Some(PricedCost { receipt, service_tier: None, data_residency: None, output_tokens: Some(completion) })
                });
                entries.attempt.as_mut().unwrap().cost = Some(Settled::Metered(meter));
                let mut served = entries.served_call().unwrap().clone();
                served.charge.cost = existing.clone();
                entries.serve(served);
                let payloads = LoggingPayloads::default();
                let before = payloads.build(entries).unwrap();
                assert_eq!(before.metadata.usage_source, Some(UsageSource::Estimated));
                assert!(before.prompt_tokens > 0 && before.completion_tokens > 0);
                payloads.price_estimated_stream(entries);
                let after = payloads.build(entries).unwrap();
                let cost = entries.served_call().unwrap().charge.cost.as_ref();
                if unmapped {
                    assert_eq!(cost, None);
                } else if let Some(existing) = &existing {
                    assert_eq!(cost, Some(existing));
                    assert_eq!(after.response_cost, 0.0);
                } else {
                    let expected = before.prompt_tokens as f64 * 3e-6
                        + before.completion_tokens as f64 * 15e-6;
                    assert!((after.response_cost - expected).abs() < 1e-12);
                    let usage = entries.served_call().unwrap().charge.usage.as_ref().unwrap();
                    assert_eq!(usage.prompt_tokens, before.prompt_tokens);
                    assert_eq!(usage.completion_tokens, before.completion_tokens);
                    assert_eq!(usage.total_tokens, before.prompt_tokens + before.completion_tokens);
                    assert!(matches!(cost, Some(Settled::Priced(_))));
                }
            }).unwrap()
        };
        futures_util::FutureExt::now_or_never(record::scope(CallRecord::new(), async { test() })).unwrap();
    }

    const INFERENCE_PROFILE: &str =
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123";

    #[rstest]
    #[case::its_own_provider_prefix_is_dropped(
        "anthropic/claude-sonnet-4-5-20250929",
        Some("anthropic"),
        "claude-sonnet-4-5-20250929",
        "anthropic"
    )]
    #[case::a_bare_bedrock_arn_keeps_its_profile(
        INFERENCE_PROFILE,
        Some("bedrock"),
        INFERENCE_PROFILE,
        "bedrock"
    )]
    #[case::a_model_id_with_a_slash_is_kept_under_a_declared_provider(
        "anthropic/claude-haiku-4.5",
        Some("openrouter"),
        "anthropic/claude-haiku-4.5",
        "openrouter"
    )]
    #[case::an_undeclared_provider_is_the_models_prefix(
        "bedrock/anthropic.claude-x",
        None,
        "anthropic.claude-x",
        "bedrock"
    )]
    #[case::a_declared_mantle_provider_drops_the_region_it_routes_by(
        "us-east-1/anthropic.claude-x",
        Some("bedrock_mantle"),
        "anthropic.claude-x",
        "bedrock_mantle"
    )]
    fn a_stream_is_logged_under_the_model_its_deployment_sends(
        #[case] model: &str,
        #[case] custom_llm_provider: Option<&str>,
        #[case] sent: &str,
        #[case] provider: &str,
    ) {
        let params = [
            ("model", Some(model)),
            ("custom_llm_provider", custom_llm_provider),
        ];
        let spec = DeploymentSpec {
            model_name: MODEL_GROUP.to_owned(),
            litellm_params: params
                .into_iter()
                .filter_map(|(name, value)| Some((name.to_owned(), json!(value?))))
                .collect(),
            model_info: Map::from_iter([("id".to_owned(), json!("deployment-1"))]),
            ..DeploymentSpec::default()
        };
        let deployment = Arc::new(Deployment::from_spec(spec).unwrap());
        let document = built_on(deployment, streamed, false).unwrap();
        assert_eq!(
            (
                &document["response"]["model"],
                &document["custom_llm_provider"]
            ),
            (&json!(sent), &json!(provider))
        );
    }

    #[rstest]
    fn a_stream_logs_the_response_its_events_add_up_to_without_headers() {
        let document = built(streamed, false).unwrap();
        assert_eq!(
            (
                &document["id"],
                &document["stream"],
                &document["response"]["model"],
                &document["total_tokens"],
                &document["hidden_params"]["additional_headers"],
            ),
            (
                &json!("msg_s"),
                &json!(true),
                &json!("claude-sonnet-4-5-20250929"),
                &json!(5),
                &Value::Null,
            )
        );
    }

    fn served_with_headers(entries: &mut CallState, deployment: &Arc<Deployment>) {
        unary_success(entries, deployment);
        if let Some(attempt) = entries.attempt.as_mut() {
            attempt.provider_headers = pairs(&[
                ("request-id", "req_1"),
                ("anthropic-ratelimit-requests-remaining", "99"),
            ]);
        }
    }

    #[rstest]
    fn a_complete_answer_logs_the_provider_headers_as_the_anthropic_transform_keeps_them() {
        assert_eq!(
            built(served_with_headers, false).unwrap()["hidden_params"]["additional_headers"],
            json!({
                "x_ratelimit_remaining_requests": 99,
                "llm_provider-request-id": "req_1",
                "llm_provider-anthropic-ratelimit-requests-remaining": "99",
            })
        );
    }

    /// The headers callbacks add to a limited call's response: the rate limiter's counts, and two
    /// it did not write, which the logged headers leave out.
    fn limited(entries: &mut CallState) {
        for (name, value) in [
            ("x-ratelimit-api_key-remaining-requests", json!(9)),
            ("x-ratelimit-api_key-limit-requests", json!(10)),
            ("x_ratelimit_remaining_requests", json!(4)),
            ("x-litellm-priority", json!("default")),
        ] {
            entries.add_header(name.to_owned(), value).unwrap();
        }
    }

    fn limited_response(entries: &mut CallState, deployment: &Arc<Deployment>) {
        served_with_headers(entries, deployment);
        limited(entries);
    }

    fn limited_stream(entries: &mut CallState, deployment: &Arc<Deployment>) {
        streamed(entries, deployment);
        limited(entries);
    }

    #[rstest]
    #[case::complete_answer(
        limited_response as Scenario,
        json!({
            "x_ratelimit_remaining_requests": 99,
            "llm_provider-request-id": "req_1",
            "llm_provider-anthropic-ratelimit-requests-remaining": "99",
            "x-ratelimit-api_key-remaining-requests": 9,
            "x-ratelimit-api_key-limit-requests": 10,
        })
    )]
    #[case::stream(
        limited_stream as Scenario,
        json!({
            "x-ratelimit-api_key-remaining-requests": 9,
            "x-ratelimit-api_key-limit-requests": 10,
        })
    )]
    fn a_limited_call_logs_the_limiters_counts_beside_the_provider_headers(
        #[case] scenario: Scenario,
        #[case] expected: Value,
    ) {
        assert_eq!(
            built(scenario, false).unwrap()["hidden_params"]["additional_headers"],
            expected
        );
    }

    fn disconnected(entries: &mut CallState, deployment: &Arc<Deployment>) {
        streamed(entries, deployment);
        entries.failure = Some(CallFailure::ClientDisconnected);
    }

    #[rstest]
    fn a_client_that_left_mid_stream_logs_what_was_served_and_pythons_499() {
        let document = built(disconnected, false).unwrap();
        assert_eq!(
            (
                &document["status"],
                &document["error_str"],
                &document["error_information"],
                &document["total_tokens"],
            ),
            (
                &json!("success"),
                &json!("Client disconnected the request"),
                &json!({
                    "error_code": "499",
                    "error_message": "Client disconnected the request",
                    "error_class": "ClientDisconnected",
                }),
                &json!(5),
            )
        );
    }

    fn broke_mid_stream(entries: &mut CallState, deployment: &Arc<Deployment>) {
        provider_4xx(entries, deployment);
        entries.failed_attempts = vec![AttemptRecord {
            url: Some("https://earlier.example".to_owned()),
            ..AttemptRecord::on(deployment.clone())
        }];
        entries.attempt = Some(sent_to_the_provider(deployment));
    }

    #[rstest]
    fn a_stream_that_broke_after_it_was_served_logs_the_api_base_of_its_own_attempt() {
        let document = built(broke_mid_stream, true).unwrap();
        assert_eq!(document["api_base"], json!(API_BASE));
    }

    fn costed_as(entries: &mut CallState, cost: Option<Settled>) {
        if let Some(served) = entries.served_call().cloned() {
            entries.serve(ServedCall {
                charge: Charge {
                    cost,
                    ..served.charge.clone()
                },
                ..served
            });
        }
    }

    fn unpriced(entries: &mut CallState, deployment: &Arc<Deployment>) {
        unary_success(entries, deployment);
        costed_as(entries, Some(Settled::Deferred));
    }

    fn metered_disconnected(entries: &mut CallState, deployment: &Arc<Deployment>) {
        disconnected(entries, deployment);
        costed_as(
            entries,
            Some(Settled::Priced(Box::new(PricedCost {
                output_tokens: Some(5),
                ..priced(Breakdown::default())
            }))),
        );
    }

    fn metered_settled(entries: &mut CallState, deployment: &Arc<Deployment>) {
        stream_success(entries, deployment);
        costed_as(
            entries,
            Some(Settled::Priced(Box::new(priced(Breakdown::default())))),
        );
    }

    fn reported(entries: &mut CallState, deployment: &Arc<Deployment>) {
        unary_success(entries, deployment);
        costed_as(
            entries,
            Some(Settled::Reported {
                amount: serde_json::Number::from_f64(0.5).unwrap(),
            }),
        );
    }

    fn cached_and_reasoned(entries: &mut CallState, deployment: &Arc<Deployment>) {
        unary_success(entries, deployment);
        let breakdown = Breakdown {
            cache_read: 1e-6,
            cache_creation: 0.0,
            reasoning: 2e-6,
        };
        costed_as(entries, Some(Settled::Priced(Box::new(priced(breakdown)))));
    }

    fn not_finite(entries: &mut CallState, deployment: &Arc<Deployment>) {
        unary_success(entries, deployment);
        let mut priced = priced(Breakdown::default());
        priced.receipt.total = f64::INFINITY;
        costed_as(entries, Some(Settled::Priced(Box::new(priced))));
    }

    fn logged_cost(scenario: Scenario) -> (Value, Value, Value) {
        let document = built(scenario, false).unwrap();
        (
            document["response_cost"].clone(),
            document["cost_breakdown"].clone(),
            document["hidden_params"]["response_cost"].clone(),
        )
    }

    fn breakdown_with(extra: &[(&str, f64)]) -> Value {
        let mut breakdown = json!({
            "total_cost": 0.000105, "service_tier": null, "data_residency": null,
            "vertex_location": null, "input_cost": 3e-05, "output_cost": 7.500000000000001e-05,
            "tool_usage_cost": 0.0,
        });
        for (key, value) in extra {
            breakdown[*key] = json!(value);
        }
        for (key, value) in [
            ("original_cost", 0.000105),
            ("discount_percent", 0.0),
            ("discount_amount", 0.0),
            ("margin_percent", 0.0),
            ("margin_fixed_amount", 0.0),
            ("margin_total_amount", 0.0),
        ] {
            breakdown[key] = json!(value);
        }
        breakdown
    }

    #[rstest]
    #[case::a_settled_stream(metered_settled, (json!(0.000105), breakdown_with(&[]), json!(0.000105)))]
    #[case::cache_and_reasoning_lines(
        cached_and_reasoned,
        (json!(0.000105), breakdown_with(&[("cache_read_cost", 1e-6), ("reasoning_cost", 2e-6)]), json!(0.000105))
    )]
    #[case::the_providers_own_figure(reported, (json!(0.5), Value::Null, json!(0.5)))]
    #[case::a_call_the_route_left_unpriced(unpriced, (json!(0.0), Value::Null, Value::Null))]
    #[case::a_stream_its_client_left_before_its_usage(metered_disconnected, (json!(0.000105), breakdown_with(&[]), json!(0.000105)))]
    #[case::a_cost_that_is_not_finite(not_finite, (json!(0.0), Value::Null, json!(0.0)))]
    fn a_served_call_logs_the_cost_its_route_settled(
        #[case] scenario: Scenario,
        #[case] expected: (Value, Value, Value),
    ) {
        assert_eq!(logged_cost(scenario), expected);
    }

    fn unended(entries: &mut CallState, _: &Arc<Deployment>) {
        requested(entries, false);
    }

    #[rstest]
    fn a_call_that_has_not_ended_has_no_payload() {
        assert!(matches!(built(unended, false), Err(Unbuilt::NotEnded)));
    }
}
