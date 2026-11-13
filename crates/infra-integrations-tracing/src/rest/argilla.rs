//! The `argilla` driver (§8.19.2 A): one dataset record per usage event, upserted in bulk by the
//! event id as `external_id`, so a redelivery updates the record it already created. The
//! destination's `fields` map names which part of the event fills each dataset field. An event
//! that lacks content a mapped field needs is not sent, a record without it cannot be annotated.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::run::{Run, sampled};
use super::{
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, invalid, is_token, join,
    missing_secret, post, runs, sampling_rate, secret, secret_header,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const MAX_DATASET: usize = 128;
const MAX_FIELD_NAME: usize = 128;
const MAX_FIELDS: usize = 32;

/// The part of an event a dataset field is filled from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldSource {
    Messages,
    Response,
    Model,
    Provider,
    PromptTokens,
    CompletionTokens,
    TotalTokens,
    Cost,
    Status,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    dataset: String,
    fields: BTreeMap<String, FieldSource>,
    sampling_rate: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ArgillaConfig {
    pub endpoint: Url,
    pub dataset: String,
    pub fields: BTreeMap<String, FieldSource>,
    pub sampling_rate: f64,
}

impl ArgillaConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        if !is_token(&wire.dataset, MAX_DATASET) {
            return Err(invalid("dataset"));
        }
        if wire.fields.is_empty() || wire.fields.len() > MAX_FIELDS {
            return Err(invalid("fields"));
        }
        if let Some(name) = wire
            .fields
            .keys()
            .find(|name| !is_token(name, MAX_FIELD_NAME))
        {
            return Err(invalid(&format!("fields.{name}")));
        }
        Ok(ArgillaConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            dataset: wire.dataset,
            fields: wire.fields,
            sampling_rate: sampling_rate(wire.sampling_rate)?,
        })
    }
}

fn messages_of(run: &Run) -> Option<Value> {
    match run.messages.as_ref()? {
        Value::Array(items) if items.iter().all(Value::is_object) => {
            Some(Value::Array(items.clone()))
        }
        object @ Value::Object(_) => Some(Value::Array(vec![object.clone()])),
        _ => None,
    }
}

fn text_of(run: &Run) -> Option<Value> {
    match run.response.as_ref()? {
        Value::String(text) => Some(Value::String(text.clone())),
        other => other
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(|text| Value::String(text.to_owned())),
    }
}

fn value_of(run: &Run, source: FieldSource) -> Option<Value> {
    match source {
        FieldSource::Messages => messages_of(run),
        FieldSource::Response => text_of(run),
        FieldSource::Model => Some(json!(run.model)),
        FieldSource::Provider => Some(json!(run.provider)),
        FieldSource::PromptTokens => Some(json!(run.prompt_tokens)),
        FieldSource::CompletionTokens => Some(json!(run.completion_tokens)),
        FieldSource::TotalTokens => Some(json!(run.total_tokens())),
        FieldSource::Cost => Some(run.cost_number()),
        FieldSource::Status => Some(json!(if run.error_class.is_some() {
            "failure"
        } else {
            "success"
        })),
    }
}

/// The record of `run`, `None` when a mapped field has nothing to fill it with.
fn record(run: &Run, fields: &BTreeMap<String, FieldSource>) -> Option<Value> {
    let filled: Option<Map<String, Value>> = fields
        .iter()
        .map(|(name, source)| value_of(run, *source).map(|value| (name.clone(), value)))
        .collect();
    Some(json!({ "external_id": run.event_id.to_string(), "fields": filled? }))
}

pub struct ArgillaDriver;

impl ArgillaDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = ArgillaConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    let items: Vec<Value> = selected
        .iter()
        .filter(|(_, run)| sampled(run.event_id, config.sampling_rate))
        .filter_map(|(_, run)| record(run, &config.fields))
        .collect();
    if items.is_empty() {
        return Ok(());
    }
    let headers = [secret_header(
        "x-argilla-api-key",
        "",
        secret(&cx.cfg.secrets, API_KEY)?,
    )?];
    post(
        cx,
        Method::PUT,
        &join(
            &config.endpoint,
            &format!("api/v1/datasets/{}/records/bulk", config.dataset),
        ),
        &headers,
        &json!({ "items": items }),
    )
    .await
}

impl IntegrationDriver for ArgillaDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Argilla
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: BATCH_EVENTS,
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
            ArgillaConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
