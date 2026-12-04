//! Manus agent tasks over the responses protocol (design §7.3.5, plan P5 Task 33,
//! [用户裁定 2026-12-04：ruling 28]). The reference is the gateway's
//! `litellm/llms/manus/responses/transformation.py` (git a713ed6bab) and
//! https://open.manus.im/docs/openai-compatibility: `POST {base}/v1/responses` (a base that already
//! ends in `/v1` takes `/responses`) with the key in the `API_KEY` header, the OpenAI responses body
//! plus `task_mode: "agent"` and `agent_profile` (the model without a `manus/` prefix). The answer
//! is a responses object whose creation time may be `createdAt`; it is read into `created_at`.
//!
//! Billing is one agent task per call at the catalog's `input_cost_per_task`. The reference
//! defaults a missing usage to zero tokens; this adapter never does: the task count is the usage,
//! and a deployment whose model has no per-task price cannot be bounded with
//! [`PRICE_REQUIRED`], so admission refuses the call under every scope before anything is sent.
//! Upstream token counts are not billed. Manus does not stream: a stream call is answered whole
//! and relayed as `response.created`, the output text deltas and the terminal event.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{PRICE_REQUIRED, Unboundable, UpperBound, price_upper_bound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_providers_core::error::ErrorRule;
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::clock::IdGen;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, CostBoundProvider, DeploymentView, FamilyPorts, FrozenRequest,
    Outcome, ParamMatrix, PriceLookup, Protocol, ProtocolSet, Provider, ProviderId, ProviderPorts,
    ResolvedCredentials, ResponsesProvider, StreamItem, UpstreamError, upstream_model_of,
};
use litellm_protocol::responses;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

use crate::rest::{MAX_RESPONSE_BYTES, RestDeps, malformed, refused};

pub const PROVIDER_ID: &str = "manus";
/// The reference's default base (`MANUS_API_BASE`).
pub const MANUS_API_BASE: &str = "https://api.manus.im";
/// The header the key travels in (the reference's `API_KEY`; header names are case-insensitive).
pub const KEY_HEADER: &str = "api_key";
/// The meter label of a task bound: one task, priced `input_cost_per_task`.
pub const TASK_UNIT: &str = "input_tasks";
/// The reason `price_upper_bound` gives for a meter without a price.
const PRICE_MISSING: &str = "price_missing";
const TASK_MODE: &str = "agent";
const MODEL_PREFIX: &str = "manus/";
/// Fields of the request that are the protocol, not parameters.
const PROTOCOL_FIELDS: [&str; 4] = ["model", "input", "stream", "stream_options"];
/// The OpenAI responses parameters the reference forwards to Manus.
const SUPPORTED: [&str; 15] = [
    "instructions",
    "previous_response_id",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "temperature",
    "top_p",
    "max_output_tokens",
    "metadata",
    "store",
    "text",
    "reasoning",
    "include",
    "truncation",
    "user",
];

pub struct ManusAdapter {
    sender: Sender,
    prices: Arc<dyn PriceLookup>,
    ids: Arc<dyn IdGen>,
}

fn code_of(_status: u16, _headers: &HeaderMap, _body: &[u8]) -> Option<String> {
    None
}

pub fn adapter(deps: RestDeps) -> ManusAdapter {
    ManusAdapter {
        sender: Sender::new(
            deps.http,
            deps.global_policy,
            deps.clock,
            Vec::<ErrorRule>::new(),
            code_of,
        ),
        prices: deps.prices,
        ids: deps.ids,
    }
}

impl ManusAdapter {
    /// The responses port and the cost bound over this adapter.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: None,
            messages: None,
            responses: Some(Arc::clone(&adapter) as Arc<dyn ResponsesProvider>),
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts::default(),
            bound: adapter,
        }
    }

    async fn responses_call(
        &self,
        call: Call<'_, responses::Request>,
    ) -> Result<Outcome<responses::Response, responses::StreamEvent>, UpstreamError> {
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model);
        let streaming = call.request.stream == Some(true);
        let body = task_body(&call.request, d, &model)?;
        let mut headers = HeaderMap::new();
        authorize(&mut headers, call.credentials)?;
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(
            d,
            PodRoute::of(&call),
            &responses_url(d.base_url),
            headers,
            body.into(),
            false,
        )?;
        let bytes = self
            .sender
            .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
            .await?;
        let raw: Value = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        let fallback_id = format!("resp_{}", self.ids.ulid().to_string().to_lowercase());
        let (response, raw) = read_response(raw, &model, &fallback_id)?;
        if streaming {
            return Ok(Outcome::Stream(relay(&raw, response)));
        }
        Ok(Outcome::Complete(response, one_task()))
    }
}

/// `{base}/v1/responses`, or `{base}/responses` for a base that already ends in `/v1`.
pub fn responses_url(base: &Url) -> Url {
    let path = base.path().trim_end_matches('/');
    let suffix = if path.ends_with("/v1") {
        "/responses"
    } else {
        "/v1/responses"
    };
    let mut url = base.clone();
    url.set_path(&format!("{path}{suffix}"));
    url
}

/// The agent profile a model names: the model without its `manus/` prefix.
pub fn agent_profile(model: &str) -> &str {
    model.strip_prefix(MODEL_PREFIX).unwrap_or(model)
}

/// The usage of one call: the one agent task it started, a count the gateway knows exactly.
pub fn one_task() -> Usage {
    Usage {
        service: BTreeMap::from([(ServiceUnit::Tasks, Quantity::from_u64(1))]),
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    }
}

fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    match credentials {
        ResolvedCredentials::Header { name, value } => {
            let mut value = HeaderValue::from_str(value.expose())
                .map_err(|_| refused(UpstreamErrorClass::Auth))?;
            value.set_sensitive(true);
            headers.insert(name.clone(), value);
            Ok(())
        }
        _ => Err(refused(UpstreamErrorClass::Auth)),
    }
}

fn matrix() -> ParamMatrix {
    ParamMatrix {
        supported: SUPPORTED.iter().map(|name| (*name).to_owned()).collect(),
    }
}

/// The Manus body of a responses request: its parameters under the deployment's
/// `unsupported_params` policy, the agent profile as the model and `task_mode`. Manus answers
/// whole, so `stream` and `stream_options` are not sent.
fn task_body(
    req: &responses::Request,
    d: &DeploymentView<'_>,
    model: &str,
) -> Result<Value, UpstreamError> {
    let Value::Object(mut body) =
        serde_json::to_value(req).map_err(|_| refused(UpstreamErrorClass::Server))?
    else {
        return Err(refused(UpstreamErrorClass::Server));
    };
    let present: Vec<String> = body
        .keys()
        .filter(|name| !PROTOCOL_FIELDS.contains(&name.as_str()))
        .cloned()
        .collect();
    let present: Vec<&str> = present.iter().map(String::as_str).collect();
    let dropped = matrix()
        .check(&present, d.row.params.unsupported_params)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "manus_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })?;
    for name in dropped.iter().map(String::as_str).chain(["stream", "stream_options"]) {
        body.remove(name);
    }
    let profile = agent_profile(model).to_owned();
    body.insert("model".to_owned(), Value::String(profile.clone()));
    body.insert("task_mode".to_owned(), Value::String(TASK_MODE.to_owned()));
    body.insert("agent_profile".to_owned(), Value::String(profile));
    Ok(Value::Object(body))
}

/// A creation time as whole seconds: a number, a string of digits or an RFC 3339 instant
/// (the reference's `safe_convert_created_field`); anything else is dropped.
fn created_seconds(value: &Value) -> Option<Value> {
    match value {
        Value::Number(_) => Some(value.clone()),
        Value::String(text) => text
            .parse::<i64>()
            .ok()
            .or_else(|| {
                text.parse::<jiff::Timestamp>()
                    .ok()
                    .map(|at| at.as_second())
            })
            .map(Value::from),
        _ => None,
    }
}

/// The responses object of a Manus answer, and the answer as read. `createdAt` becomes
/// `created_at`; a missing `output` is empty and a missing id is the gateway's own (a failed task
/// may carry none). A missing `usage` stays missing: the call is billed by its task.
fn read_response(
    mut raw: Value,
    model: &str,
    fallback_id: &str,
) -> Result<(responses::Response, Value), UpstreamError> {
    let object: &mut Map<String, Value> = raw.as_object_mut().ok_or_else(malformed)?;
    if !object.contains_key("created_at")
        && let Some(created) = object.remove("createdAt")
    {
        object.insert("created_at".to_owned(), created);
    }
    match object.get("created_at").and_then(created_seconds) {
        Some(created) => object.insert("created_at".to_owned(), created),
        None => object.remove("created_at"),
    };
    if object.get("output").is_none_or(Value::is_null) {
        object.insert("output".to_owned(), Value::Array(Vec::new()));
    }
    if object.get("id").is_none_or(Value::is_null) {
        object.insert("id".to_owned(), Value::String(fallback_id.to_owned()));
    }
    if object.get("model").is_none_or(Value::is_null) {
        object.insert("model".to_owned(), Value::String(model.to_owned()));
    }
    let response = serde_json::from_value(raw.clone()).map_err(|_| malformed())?;
    Ok((response, raw))
}

/// The output texts of an answer: `(item id, output index, content index, text)`.
fn output_texts(raw: &Value) -> Vec<(String, usize, usize, String)> {
    let items = raw.get("output").and_then(Value::as_array);
    items
        .into_iter()
        .flatten()
        .enumerate()
        .flat_map(|(output_index, item)| {
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            item.get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .enumerate()
                .filter(|(_, part)| part.get("type").and_then(Value::as_str) == Some("output_text"))
                .filter_map(move |(content_index, part)| {
                    let text = part.get("text").and_then(Value::as_str)?;
                    Some((id.clone(), output_index, content_index, text.to_owned()))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn event(kind: &str, data: Value) -> responses::StreamEvent {
    let data = match data {
        Value::Object(map) => map.into_iter().collect(),
        _ => Default::default(),
    };
    responses::StreamEvent {
        kind: kind.to_owned(),
        data,
    }
}

/// The terminal event of a task's state: `response.failed` for a failed task,
/// `response.incomplete` for an incomplete one, `response.completed` otherwise (the reference's
/// fake stream completes whatever the state).
fn terminal_kind(raw: &Value) -> &'static str {
    match raw.get("status").and_then(Value::as_str) {
        Some("failed") => "response.failed",
        Some("incomplete") => "response.incomplete",
        _ => "response.completed",
    }
}

/// The whole answer relayed as a stream: `response.created`, one delta per output text, the
/// terminal event carrying the answer, then the task usage.
fn relay(
    raw: &Value,
    response: responses::Response,
) -> BoxStream<'static, Result<StreamItem<responses::StreamEvent>, UpstreamError>> {
    let whole = serde_json::to_value(&response).unwrap_or_else(|_| raw.clone());
    let mut events = vec![event("response.created", json!({"response": whole}))];
    events.extend(
        output_texts(raw)
            .into_iter()
            .map(|(item_id, output_index, content_index, delta)| {
                event(
                    "response.output_text.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": content_index,
                        "delta": delta,
                    }),
                )
            }),
    );
    events.push(event(terminal_kind(raw), json!({"response": whole})));
    stream::iter(
        events
            .into_iter()
            .map(|event| Ok(StreamItem::Event(event)))
            .chain([Ok(StreamItem::Usage(one_task()))]),
    )
    .boxed()
}

impl Provider for ManusAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: HeaderName::from_static(KEY_HEADER),
            value: key.clone(),
        })
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY.with(Protocol::Responses);
        Capabilities {
            native,
            params: matrix(),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl ResponsesProvider for ManusAdapter {
    fn responses<'a>(
        &'a self,
        call: Call<'a, responses::Request>,
    ) -> CallResult<'a, responses::Response, responses::StreamEvent> {
        Box::pin(self.responses_call(call))
    }
}

impl CostBoundProvider for ManusAdapter {
    /// One task at the catalog's per-task price. A model the catalog does not price per task is
    /// refused at admission under every scope ([`PRICE_REQUIRED`]): a task is never billed as 0.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let required = Unboundable {
            unit: TASK_UNIT,
            reason: PRICE_REQUIRED,
        };
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(required)?;
        let ctx = PricingContext {
            at: req.priced_at,
            explicit_cache: false,
            price_version: *price,
        };
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &one_task(),
            &ctx,
        )
        .map_err(|refusal| {
            if refusal.reason == PRICE_MISSING {
                required
            } else {
                refusal
            }
        })
    }
}
