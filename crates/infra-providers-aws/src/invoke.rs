//! Messages over InvokeModel (`/invoke`, `/invoke-with-response-stream`) for Claude: the body is
//! the Anthropic request without `model` and `stream` and with `anthropic_version`, the reply is
//! Anthropic's message, and a stream carries Anthropic's events, each one base64 encoded in the
//! `bytes` field of a `chunk` event. Top-level fields are kept as raw JSON, never parsed.

use std::collections::BTreeMap;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_domain::usage::normalize::AnthropicUsage;
use litellm_infra_providers_core::betas::{self, PARAM_ANTHROPIC_BETA};
use litellm_ports::provider::{Call, DeploymentView, Outcome, UpstreamError, upstream_model_of};
use litellm_protocol::messages;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::event_stream::{Accepted, Dialect, Event, parse};
use crate::transport::{ACCEPT_EVENT_STREAM, ACCEPT_JSON, Attempt, MAX_RESPONSE_BYTES};
use crate::{
    BedrockAdapter, DEFAULT_ANTHROPIC_VERSION, INVOKE_SUPPORTED, PARAM_ANTHROPIC_VERSION,
    check_params, is_claude, malformed, refused, sent_failure, unexpressible,
};

/// Fields the gateway answers itself; Bedrock does not accept them and they never count as
/// unsupported.
const GATEWAY_LEVEL: [&str; 2] = ["metadata", "service_tier"];
/// The only fields of an Anthropic usage object a stream merges.
const USAGE_KEYS: [&str; 5] = [
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "cache_creation",
];
const MAX_CODE_CHARS: usize = 64;
/// The provider of the beta header catalog whose column InvokeModel follows.
const PROVIDER_BEDROCK: &str = "bedrock";

/// The names of the optional fields a request sets, and of its unnamed fields, that InvokeModel
/// may not accept.
fn params(req: &messages::Request) -> Vec<String> {
    let named = [
        ("system", req.system.is_some()),
        ("stop_sequences", req.stop_sequences.is_some()),
        ("temperature", req.temperature.is_some()),
        ("top_k", req.top_k.is_some()),
        ("top_p", req.top_p.is_some()),
        ("tool_choice", req.tool_choice.is_some()),
        ("tools", req.tools.is_some()),
        ("thinking", req.thinking.is_some()),
        ("output_config", req.output_config.is_some()),
        ("container", req.container.is_some()),
        ("mcp_servers", req.mcp_servers.is_some()),
        ("context_management", req.context_management.is_some()),
        ("cache_control", req.cache_control.is_some()),
        ("inference_geo", req.inference_geo.is_some()),
        ("speed", req.speed.is_some()),
        ("diagnostics", req.diagnostics.is_some()),
    ];
    named
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| (*name).to_owned())
        .chain(req.extra.keys().cloned())
        .filter(|name| !GATEWAY_LEVEL.contains(&name.as_str()))
        .collect()
}

pub(crate) fn anthropic_version<'a>(d: &DeploymentView<'a>) -> &'a str {
    d.provider_params
        .get(PARAM_ANTHROPIC_VERSION)
        .map_or(DEFAULT_ANTHROPIC_VERSION, String::as_str)
}

/// The InvokeModel body of `req`: its fields as sent, less what Bedrock does not take, with the
/// catalog's `betas` as `anthropic_beta` (a client's own `anthropic_beta` field never goes through).
pub(crate) fn body(
    req: &messages::Request,
    d: &DeploymentView<'_>,
    betas: &[String],
) -> Result<Bytes, UpstreamError> {
    if !is_claude(d) {
        return Err(unexpressible("invoke_model_family"));
    }
    let dropped = check_params(&INVOKE_SUPPORTED, &params(req), d)?;
    let server = || refused(UpstreamErrorClass::Server);
    let encoded = serde_json::to_vec(req).map_err(|_| server())?;
    let mut fields: BTreeMap<String, Box<RawValue>> =
        serde_json::from_slice(&encoded).map_err(|_| server())?;
    for name in ["model", "stream", PARAM_ANTHROPIC_BETA]
        .into_iter()
        .chain(GATEWAY_LEVEL)
        .chain(dropped.iter().map(String::as_str))
    {
        fields.remove(name);
    }
    let version = serde_json::to_string(anthropic_version(d)).map_err(|_| server())?;
    fields.insert(
        "anthropic_version".to_owned(),
        RawValue::from_string(version).map_err(|_| server())?,
    );
    if !betas.is_empty() {
        let betas = serde_json::to_string(betas).map_err(|_| server())?;
        fields.insert(
            PARAM_ANTHROPIC_BETA.to_owned(),
            RawValue::from_string(betas).map_err(|_| server())?,
        );
    }
    serde_json::to_vec(&fields)
        .map(Bytes::from)
        .map_err(|_| server())
}

/// The usage of an Anthropic usage object, or the gateway's estimate when it cannot be read.
fn normalized(fields: Map<String, Value>) -> Usage {
    serde_json::from_value::<AnthropicUsage>(Value::Object(fields))
        .ok()
        .and_then(|usage| usage.normalize().ok())
        .unwrap_or_else(|| {
            tracing::warn!("bedrock_invoke_usage_is_not_normalizable");
            Usage::estimated()
        })
}

fn usage_fields(usage: &messages::Usage) -> Map<String, Value> {
    match serde_json::to_value(usage) {
        Ok(Value::Object(fields)) => fields
            .into_iter()
            .filter(|(key, value)| USAGE_KEYS.contains(&key.as_str()) && !value.is_null())
            .collect(),
        _ => Map::new(),
    }
}

/// The message of an InvokeModel reply and the usage it reports.
pub(crate) fn response(bytes: &[u8]) -> Result<(messages::Response, Usage), UpstreamError> {
    let response: messages::Response = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let usage = normalized(response.usage.value().map(usage_fields).unwrap_or_default());
    Ok((response, usage))
}

/// An error event of an Anthropic stream.
fn event_error(kind: &str) -> UpstreamError {
    let class = match kind {
        "overloaded_error" => UpstreamErrorClass::Overloaded,
        "rate_limit_error" => UpstreamErrorClass::RateLimited,
        "invalid_request_error" => UpstreamErrorClass::BadRequest,
        "authentication_error" | "permission_error" => UpstreamErrorClass::Auth,
        "not_found_error" => UpstreamErrorClass::NotFound,
        "timeout_error" => UpstreamErrorClass::Timeout,
        _ => UpstreamErrorClass::Server,
    };
    UpstreamError {
        provider_code: Some(kind.chars().take(MAX_CODE_CHARS).collect()),
        ..sent_failure(class)
    }
}

#[derive(Deserialize)]
struct ChunkEvent {
    bytes: String,
}

/// The events of an `/invoke-with-response-stream` response. Anthropic's usage is cumulative:
/// `message_start` gives the input side, `message_delta` the output so far, so a later value of
/// a field replaces an earlier one. The stream ends at `message_stop`.
#[derive(Default)]
pub(crate) struct InvokeStream {
    usage: Map<String, Value>,
}

impl InvokeStream {
    fn merge(&mut self, usage: Option<&messages::Usage>) {
        if let Some(usage) = usage {
            self.usage.extend(usage_fields(usage));
        }
    }
}

impl Dialect for InvokeStream {
    type Chunk = messages::StreamEvent;

    fn accept(&mut self, event: &Event) -> Result<Accepted<messages::StreamEvent>, UpstreamError> {
        if event.name != "chunk" {
            return Ok(Accepted::nothing());
        }
        let chunk: ChunkEvent = parse(&event.payload)?;
        let raw = STANDARD.decode(chunk.bytes).map_err(|_| malformed())?;
        let anthropic: messages::StreamEvent = parse(&raw)?;
        match &anthropic {
            messages::StreamEvent::MessageStart(start) => self.merge(start.message.usage.value()),
            messages::StreamEvent::MessageDelta(delta) => self.merge(delta.usage.as_ref()),
            messages::StreamEvent::Error(error) => return Err(event_error(&error.error.kind)),
            _ => {}
        }
        if matches!(anthropic, messages::StreamEvent::MessageStop(_)) {
            return Ok(Accepted {
                items: vec![anthropic],
                done: Some(normalized(std::mem::take(&mut self.usage))),
            });
        }
        Ok(Accepted::one(anthropic))
    }

    fn carries_content(chunk: &messages::StreamEvent) -> bool {
        chunk.carries_content()
    }
}

impl BedrockAdapter {
    pub(crate) async fn messages_call(
        &self,
        call: Call<'_, messages::Request>,
    ) -> Result<Outcome<messages::Response, messages::StreamEvent>, UpstreamError> {
        litellm_infra_providers_core::media::gate_content("bedrock", &call.request.messages)?;
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let requested = betas::requested(
            call.deployment,
            call.client_headers.anthropic_beta.as_deref(),
        );
        let placed = betas::place(&*self.betas, PROVIDER_BEDROCK, &requested);
        let bytes = body(&call.request, call.deployment, &placed.body)?;
        let streaming = call.request.stream == Some(true);
        let (action, accept) = if streaming {
            ("invoke-with-response-stream", ACCEPT_EVENT_STREAM)
        } else {
            ("invoke", ACCEPT_JSON)
        };
        let out = self
            .outbound(&attempt, &model, action, bytes, accept)
            .await?;
        if streaming {
            let stream = self
                .open_stream(out, &attempt, InvokeStream::default())
                .await?;
            return Ok(Outcome::Stream(stream));
        }
        let bytes = self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        let (response, usage) = response(&bytes)?;
        Ok(Outcome::Complete(response, usage))
    }
}
