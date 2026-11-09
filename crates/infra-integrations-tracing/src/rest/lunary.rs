//! The `lunary` driver (§8.19.2 A): a `start` and an `end` or `error` event per usage event,
//! posted together to the run ingest endpoint with the project key as bearer token. The run id
//! comes from the event, so a redelivered run updates itself. No user is named: Lunary would
//! build a profile from it.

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

use super::run::Run;
use super::{
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, invalid, join, missing_secret,
    post, runs, secret, secret_header,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const INGEST_PATH: &str = "v1/runs/ingest";
const RUNTIME: &str = "litellm";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
}

#[derive(Debug, Clone)]
pub struct LunaryConfig {
    pub endpoint: Url,
}

impl LunaryConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        Ok(LunaryConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
        })
    }
}

/// The `start` and the closing event of `run`: `end` with its output and token usage, or
/// `error` carrying the closed error class.
pub fn events(run: &Run) -> [Value; 2] {
    let run_id = run.uuid7("run");
    let mut start = Map::from_iter([
        ("type".to_owned(), json!("llm")),
        ("event".to_owned(), json!("start")),
        ("runId".to_owned(), json!(run_id)),
        ("name".to_owned(), json!(run.model)),
        ("timestamp".to_owned(), json!(run.start.to_string())),
        ("runtime".to_owned(), json!(RUNTIME)),
        ("tags".to_owned(), json!(run.tags)),
        (
            "metadata".to_owned(),
            json!({ "litellm_request_id": run.request_id }),
        ),
    ]);
    if run.messages.is_some() {
        start.insert("input".to_owned(), json!(run.input_messages()));
    }
    let mut end = Map::from_iter([
        ("type".to_owned(), json!("llm")),
        ("runId".to_owned(), json!(run_id)),
        ("timestamp".to_owned(), json!(run.end.to_string())),
        ("runtime".to_owned(), json!(RUNTIME)),
    ]);
    match run.error_class {
        Some(class) => {
            end.insert("event".to_owned(), json!("error"));
            end.insert("error".to_owned(), json!({ "stack": class }));
        }
        None => {
            end.insert("event".to_owned(), json!("end"));
            end.insert(
                "tokenUsage".to_owned(),
                json!({ "completion": run.completion_tokens, "prompt": run.prompt_tokens }),
            );
            if run.response.is_some() {
                end.insert("output".to_owned(), json!(run.output_messages()));
            }
        }
    }
    [Value::Object(start), Value::Object(end)]
}

pub struct LunaryDriver;

impl LunaryDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = LunaryConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let headers = [secret_header(
        "authorization",
        "Bearer ",
        secret(&cx.cfg.secrets, API_KEY)?,
    )?];
    let all: Vec<Value> = selected.iter().flat_map(|(_, run)| events(run)).collect();
    post(
        cx,
        Method::POST,
        &join(&config.endpoint, INGEST_PATH),
        &headers,
        &json!({ "events": all }),
    )
    .await
}

impl IntegrationDriver for LunaryDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Lunary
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
            LunaryConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
