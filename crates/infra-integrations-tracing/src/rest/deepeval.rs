//! The `deepeval` driver (§8.19.2 A): one Confident AI tracing request per usage event, sent in
//! order. The trace and span ids come from the event, so a request repeated after a failure
//! further down the batch changes nothing at the receiver.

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
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, invalid, join, missing_secret,
    post, runs, secret, secret_header,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Environment {
    Production,
    Development,
    Staging,
}

impl Environment {
    fn as_str(self) -> &'static str {
        match self {
            Environment::Production => "production",
            Environment::Development => "development",
            Environment::Staging => "staging",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    environment: Option<Environment>,
}

#[derive(Debug, Clone)]
pub struct DeepevalConfig {
    pub endpoint: Url,
    pub environment: Environment,
}

impl DeepevalConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        Ok(DeepevalConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            environment: wire.environment.unwrap_or(Environment::Development),
        })
    }
}

fn trace(run: &Run, environment: Environment) -> Value {
    let trace_id = run.uuid7("trace");
    let failed = run.error_class.is_some();
    let started = run.start_iso();
    let ended = run.end_iso();
    let mut span = json!({
        "uuid": run.uuid7("span"),
        "name": if failed { "litellm_failure_callback" } else { "litellm_success_callback" },
        "status": if failed { "ERRORED" } else { "SUCCESS" },
        "type": "llm",
        "traceUuid": trace_id,
        "startTime": started,
        "endTime": ended,
        "model": run.model,
    });
    if let Value::Object(fields) = &mut span {
        if run.messages.is_some() {
            fields.insert("input".to_owned(), json!(run.input_messages()));
        }
        if let Some(reply) = run.reply_text() {
            fields.insert("output".to_owned(), json!(reply));
        }
        match run.error_class {
            Some(class) => {
                fields.insert("error".to_owned(), json!(class));
            }
            None => {
                fields.insert("inputTokenCount".to_owned(), json!(run.prompt_tokens));
                fields.insert("outputTokenCount".to_owned(), json!(run.completion_tokens));
            }
        }
    }
    json!({
        "uuid": trace_id,
        "baseSpans": [],
        "agentSpans": [],
        "llmSpans": [span],
        "retrieverSpans": [],
        "toolSpans": [],
        "startTime": started,
        "endTime": ended,
        "environment": environment.as_str(),
    })
}

pub struct DeepevalDriver;

impl DeepevalDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = DeepevalConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let headers = [secret_header(
        "confident_api_key",
        "",
        secret(&cx.cfg.secrets, API_KEY)?,
    )?];
    let url = join(&config.endpoint, "v1/tracing");
    for (index, run) in &selected {
        post(
            cx,
            Method::POST,
            &url,
            &headers,
            &trace(run, config.environment),
        )
        .await
        .map_err(|error| match error {
            DeliveryError::PermanentEvent { index: None } => DeliveryError::PermanentEvent {
                index: Some(*index),
            },
            other => other,
        })?;
    }
    Ok(())
}

impl IntegrationDriver for DeepevalDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Deepeval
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
            DeepevalConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
