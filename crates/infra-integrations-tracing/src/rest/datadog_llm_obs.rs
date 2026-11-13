//! The `datadog_llm_observability` driver (§8.19.2 A): one LLM Observability span per usage
//! event, posted to Datadog's intake or, in agent mode, to a Datadog agent. Datadog counts only
//! `202` as accepted. Agent mode needs no key and speaks plain http to a host that may be on a
//! private network, so only the platform's own (global) destinations may use it. The span ids
//! come from the event, so a redelivery is the same span.

use futures_util::future::BoxFuture;
use http::Method;
use jiff::Timestamp;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::egress::EgressResponse;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use super::run::Run;
use super::{
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, call, invalid, is_label, join,
    missing_secret, outcome, permanent, request, runs, secret, secret_header,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const INTAKE: &str = "api/intake/llm-obs/v1/trace/spans";
const DEFAULT_ML_APP: &str = "litellm-server";
const MAX_LABEL: usize = 256;
const ACCEPTED: u16 = 202;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Api,
    Agent,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    mode: Option<Mode>,
    ml_app: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DatadogLlmObsConfig {
    pub endpoint: Url,
    pub mode: Mode,
    pub ml_app: String,
}

impl DatadogLlmObsConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let mode = wire.mode.unwrap_or(Mode::Api);
        let ml_app = wire.ml_app.unwrap_or_else(|| DEFAULT_ML_APP.to_owned());
        if !is_label(&ml_app, MAX_LABEL) {
            return Err(invalid("ml_app"));
        }
        if mode == Mode::Agent && !matches!(scope, IntegrationScope::Global) {
            return Err(ConfigError::UrlRefused);
        }
        Ok(DatadogLlmObsConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            mode,
            ml_app,
        })
    }

    fn needs_key(&self) -> bool {
        self.mode == Mode::Api
    }
}

fn span(run: &Run) -> Value {
    let mut meta = json!({
        "kind": "llm",
        "metadata": {
            "provider": run.provider,
            "model": run.model,
            "request_id": run.request_id,
            "session_id": run.session_id,
        },
    });
    if let Value::Object(fields) = &mut meta {
        if run.messages.is_some() {
            fields.insert(
                "input".to_owned(),
                json!({ "messages": run.input_messages() }),
            );
        }
        if run.response.is_some() {
            fields.insert(
                "output".to_owned(),
                json!({ "messages": run.output_messages() }),
            );
        }
        if let Some(class) = run.error_class {
            fields.insert(
                "error".to_owned(),
                json!({ "message": class, "type": class }),
            );
        }
    }
    let mut metrics = json!({
        "input_tokens": run.prompt_tokens,
        "output_tokens": run.completion_tokens,
        "total_tokens": run.total_tokens(),
        "total_cost": run.cost_number(),
    });
    if let (Some(first), Value::Object(fields)) = (run.time_to_first_token_seconds(), &mut metrics)
    {
        fields.insert("time_to_first_token".to_owned(), json!(first));
    }
    let mut tags = vec![
        format!("provider:{}", run.provider),
        format!("model:{}", run.model),
    ];
    tags.extend(run.tags.iter().cloned());
    json!({
        "parent_id": "undefined",
        "trace_id": run.hex128("trace"),
        "span_id": run.id64("span").to_string(),
        "name": "litellm_llm_call",
        "meta": meta,
        "start_ns": run.start_nanos(),
        "duration": run.duration_nanos(),
        "metrics": metrics,
        "status": if run.error_class.is_some() { "error" } else { "ok" },
        "tags": tags,
    })
}

/// Only `202` is acceptance. Any other success status means the intake did not take the spans.
fn accepted(answer: &EgressResponse, now: Timestamp) -> Result<(), DeliveryError> {
    match answer.status {
        ACCEPTED => Ok(()),
        200..=299 => Err(permanent("destination_unexpected_status")),
        _ => outcome(answer, now),
    }
}

pub struct DatadogLlmObsDriver;

impl DatadogLlmObsDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = DatadogLlmObsConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let headers = if config.needs_key() {
        vec![secret_header(
            "dd-api-key",
            "",
            secret(&cx.cfg.secrets, API_KEY)?,
        )?]
    } else {
        Vec::new()
    };
    let spans: Vec<Value> = selected.iter().map(|(_, run)| span(run)).collect();
    let body = json!({ "data": { "type": "span", "attributes": {
        "ml_app": config.ml_app,
        "tags": ["source:litellm"],
        "spans": spans,
    } } });
    let answer = call(
        cx,
        request(
            Method::POST,
            &join(&config.endpoint, INTAKE),
            &headers,
            &body,
        )?,
    )
    .await?;
    accepted(&answer, cx.now)
}

impl IntegrationDriver for DatadogLlmObsDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::DatadogLlmObservability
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
            let config = DatadogLlmObsConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            if !config.needs_key() {
                return Ok(());
            }
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
