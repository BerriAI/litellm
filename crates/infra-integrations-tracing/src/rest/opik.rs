//! The `opik` driver (§8.19.2 A): a trace and its one LLM span per usage event. Traces are
//! posted before the spans that point at them, both batches carry the ids the event derives, so
//! a redelivery upserts the rows it already created.

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use super::run::Run;
use super::{
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, invalid, is_label, join,
    plain_header, post, runs, secret_header,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const DEFAULT_PROJECT: &str = "Default Project";
const MAX_LABEL: usize = 256;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    project: Option<String>,
    workspace: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OpikConfig {
    pub endpoint: Url,
    pub project: String,
    pub workspace: Option<String>,
}

impl OpikConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let project = wire.project.unwrap_or_else(|| DEFAULT_PROJECT.to_owned());
        if !is_label(&project, MAX_LABEL) {
            return Err(invalid("project"));
        }
        if wire
            .workspace
            .as_deref()
            .is_some_and(|workspace| !is_label(workspace, MAX_LABEL))
        {
            return Err(invalid("workspace"));
        }
        Ok(OpikConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            project,
            workspace: wire.workspace,
        })
    }
}

fn trace_json(run: &Run, project: &str) -> Value {
    json!({
        "id": run.uuid7("trace"),
        "project_name": project,
        "name": run.model,
        "start_time": run.start.to_string(),
        "end_time": run.end.to_string(),
        "input": run.messages.clone().unwrap_or_else(|| json!({})),
        "output": run.response.clone().unwrap_or_else(|| json!({})),
        "metadata": metadata(run),
        "tags": run.tags,
        "thread_id": run.session_id,
    })
}

fn span_json(run: &Run, project: &str) -> Value {
    json!({
        "id": run.uuid7("span"),
        "trace_id": run.uuid7("trace"),
        "project_name": project,
        "name": run.model,
        "type": "llm",
        "model": run.model,
        "provider": run.provider,
        "start_time": run.start.to_string(),
        "end_time": run.end.to_string(),
        "input": run.messages.clone().unwrap_or_else(|| json!({})),
        "output": run.response.clone().unwrap_or_else(|| json!({})),
        "metadata": metadata(run),
        "tags": run.tags,
        "usage": {
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            "total_tokens": run.total_tokens(),
        },
        "total_cost": run.cost_number(),
    })
}

fn metadata(run: &Run) -> Value {
    json!({
        "request_id": run.request_id,
        "event_id": run.event_id.to_string(),
        "error_class": run.error_class,
    })
}

pub struct OpikDriver;

impl OpikDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config =
        OpikConfig::parse(&cx.cfg.config, &cx.cfg.scope).map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let mut headers = Vec::new();
    if let Some(workspace) = &config.workspace {
        headers.push(plain_header("comet-workspace", workspace)?);
    }
    if let Some(key) = cx
        .cfg
        .secrets
        .get(API_KEY)
        .map(SecretValue::expose)
        .filter(|key| !key.is_empty())
    {
        headers.push(secret_header("authorization", "", key)?);
    }
    let traces: Vec<Value> = selected
        .iter()
        .map(|(_, run)| trace_json(run, &config.project))
        .collect();
    let spans: Vec<Value> = selected
        .iter()
        .map(|(_, run)| span_json(run, &config.project))
        .collect();
    post(
        cx,
        Method::POST,
        &join(&config.endpoint, "v1/private/traces/batch"),
        &headers,
        &json!({ "traces": traces }),
    )
    .await?;
    post(
        cx,
        Method::POST,
        &join(&config.endpoint, "v1/private/spans/batch"),
        &headers,
        &json!({ "spans": spans }),
    )
    .await
}

impl IntegrationDriver for OpikDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Opik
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
        Box::pin(async move { OpikConfig::parse(&cx.cfg.config, &cx.cfg.scope).map(|_| ()) })
    }
}
