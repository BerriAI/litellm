//! The `helicone` driver (§8.19.2 A): one log record per successful call, posted to the path
//! of the provider family the call went to. Helicone reads the record the way that family's own
//! API would have answered, so an Anthropic call is mapped to a messages answer. The model that
//! decides the path is the one the deployment served, never what the client asked for.

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use super::run::Run;
use super::{
    API_KEY, BATCH_BYTES, BATCH_LINGER, base_url, invalid, join, missing_secret, named, post, runs,
    secret, secret_header,
};

pub const CONSUMED: [EventKind; 1] = [EventKind::Usage];
const MAX_EVENTS: usize = 1;
const OPENAI_URL: &str = "https://api.openai.com/v1";
const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
const VERTEX_URL: &str = "https://aiplatform.googleapis.com/v1";
const GEMINI_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
}

#[derive(Debug, Clone)]
pub struct HeliconeConfig {
    pub endpoint: Url,
}

impl HeliconeConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        Ok(HeliconeConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Openai,
    Anthropic,
    Custom,
}

impl Family {
    fn path(self) -> &'static str {
        match self {
            Family::Openai => "oai/v1/log",
            Family::Anthropic => "anthropic/v1/log",
            Family::Custom => "custom/v1/log",
        }
    }
}

/// The path family of a call: Claude outside Vertex is Anthropic, Vertex and Gemini are custom,
/// everything else is the OpenAI shape. Decided by the served provider and model only.
pub fn family_of(run: &Run) -> (Family, &'static str) {
    let vertex = run.provider.starts_with("vertex_ai");
    let claude = run.provider == "anthropic" || run.model.contains("claude");
    if claude && !vertex {
        (Family::Anthropic, ANTHROPIC_URL)
    } else if vertex {
        (Family::Custom, VERTEX_URL)
    } else if run.provider == "gemini" || run.model.contains("gemini") {
        (Family::Custom, GEMINI_URL)
    } else {
        (Family::Openai, OPENAI_URL)
    }
}

fn tool_blocks(response: &Value) -> Vec<Value> {
    response
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|call| {
            let (name, input) = match (call.get("function"), call.get("custom")) {
                (Some(function), _) => (function.get("name")?, function.get("arguments")?),
                (None, Some(custom)) => (custom.get("name")?, custom.get("input")?),
                _ => return None,
            };
            Some(json!({ "type": "tool_use", "id": call.get("id"), "name": name, "input": input }))
        })
        .collect()
}

fn anthropic_answer(run: &Run) -> Value {
    let response = run.response.clone().unwrap_or(Value::Null);
    let mut content = tool_blocks(&response);
    if content.is_empty()
        && let Some(text) = run.reply_text().filter(|text| !text.is_empty())
    {
        content.push(json!({ "type": "text", "text": text }));
    }
    json!({
        "id": response.get("id"),
        "type": "message",
        "role": "assistant",
        "model": run.model,
        "content": content,
        "stop_reason": response.pointer("/choices/0/finish_reason"),
        "stop_sequence": null,
        "usage": { "input_tokens": run.prompt_tokens, "output_tokens": run.completion_tokens },
    })
}

fn clock(at: jiff::Timestamp) -> Value {
    let millis = at.as_millisecond();
    json!({ "seconds": millis.div_euclid(1000), "milliseconds": millis.rem_euclid(1000) })
}

/// The log record of `run`. Its own `meta` carries the request id, derived from the event, so a
/// redelivered record is the one Helicone already has. The key goes in the header only.
pub fn record(run: &Run) -> (Family, Value) {
    let (family, provider_url) = family_of(run);
    let answer = if family == Family::Anthropic {
        anthropic_answer(run)
    } else {
        run.response.clone().unwrap_or_else(|| json!({}))
    };
    let body = json!({
        "providerRequest": {
            "url": provider_url,
            "json": { "model": run.model, "messages": run.input_messages() },
            "meta": { "Helicone-Request-Id": run.uuid7("request") },
        },
        "providerResponse": {
            "json": answer,
            "headers": { "openai-version": "2020-10-01" },
            "status": 200,
        },
        "timing": { "startTime": clock(run.start), "endTime": clock(run.end) },
    });
    (family, body)
}

pub struct HeliconeDriver;

impl HeliconeDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = HeliconeConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let key = secret(&cx.cfg.secrets, API_KEY)?;
    let headers = [secret_header("authorization", "Bearer ", key)?];
    for (index, run) in &selected {
        let (family, body) = record(run);
        post(
            cx,
            Method::POST,
            &join(&config.endpoint, family.path()),
            &headers,
            &body,
        )
        .await
        .map_err(|error| named(error, *index))?;
    }
    Ok(())
}

impl IntegrationDriver for HeliconeDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Helicone
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: MAX_EVENTS,
            max_bytes: BATCH_BYTES,
            max_linger: BATCH_LINGER,
        }
    }

    fn send<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, batch))
    }

    fn validate<'a>(&'a self, cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move {
            HeliconeConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
