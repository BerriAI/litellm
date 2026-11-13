//! The `langsmith` driver (§8.19.2 A): one run per usage event, posted to LangSmith's run
//! batch endpoint. Ids and the dotted order come from the event, so a redelivery overwrites the
//! run it already created, and the sampling decision comes from the event id as well.

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::run::{Run, compact_micros, sampled};
use super::{
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, invalid, is_label, is_token, join,
    missing_secret, plain_header, post, runs, sampling_rate, secret, secret_header,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const DEFAULT_PROJECT: &str = "litellm-completion";
const API_PATH: &str = "/api/v1";
const MAX_LABEL: usize = 256;
const MAX_TENANT_ID: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    project: Option<String>,
    tenant_id: Option<String>,
    sampling_rate: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct LangsmithConfig {
    pub endpoint: Url,
    pub project: String,
    pub tenant_id: Option<String>,
    pub sampling_rate: f64,
}

impl LangsmithConfig {
    pub fn parse(
        config: &Value,
        scope: &litellm_domain::integrations::IntegrationScope,
    ) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let project = wire.project.unwrap_or_else(|| DEFAULT_PROJECT.to_owned());
        if !is_label(&project, MAX_LABEL) {
            return Err(invalid("project"));
        }
        if wire
            .tenant_id
            .as_deref()
            .is_some_and(|tenant| !is_token(tenant, MAX_TENANT_ID))
        {
            return Err(invalid("tenant_id"));
        }
        Ok(LangsmithConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            project,
            tenant_id: wire.tenant_id,
            sampling_rate: sampling_rate(wire.sampling_rate)?,
        })
    }

    fn batch_url(&self) -> String {
        let base = if self.endpoint.path().contains(API_PATH) {
            self.endpoint.as_str().to_owned()
        } else {
            join(&self.endpoint, API_PATH)
        };
        format!("{}/runs/batch", base.trim_end_matches('/'))
    }
}

fn outputs(run: &Run) -> Value {
    let mut outputs: Map<String, Value> = match &run.response {
        Some(Value::Object(fields)) => fields.clone(),
        Some(other) => Map::from_iter([("output".to_owned(), other.clone())]),
        None => Map::new(),
    };
    outputs.insert(
        "usage_metadata".to_owned(),
        json!({
            "input_tokens": run.prompt_tokens,
            "output_tokens": run.completion_tokens,
            "total_tokens": run.total_tokens(),
            "total_cost": run.cost_number(),
        }),
    );
    Value::Object(outputs)
}

fn run_json(run: &Run, project: &str) -> Value {
    let id = run.uuid7("run");
    let mut body = json!({
        "id": id,
        "trace_id": id,
        "dotted_order": format!("{}{id}", compact_micros(run.start)),
        "name": run.model,
        "run_type": "llm",
        "session_name": project,
        "start_time": run.start.to_string(),
        "end_time": run.end.to_string(),
        "inputs": run.messages.as_ref().map_or_else(|| json!({}), |m| json!({ "messages": m })),
        "outputs": outputs(run),
        "tags": run.tags,
        "extra": { "metadata": {
            "ls_provider": run.provider,
            "ls_model_name": run.model,
            "request_id": run.request_id,
            "event_id": run.event_id.to_string(),
            "session_id": run.session_id,
        } },
    });
    if let (Some(class), Value::Object(fields)) = (run.error_class, &mut body) {
        fields.insert("error".to_owned(), Value::String(class.to_owned()));
    }
    body
}

pub struct LangsmithDriver;

impl LangsmithDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = LangsmithConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    let posts: Vec<Value> = selected
        .iter()
        .filter(|(_, run)| sampled(run.event_id, config.sampling_rate))
        .map(|(_, run)| run_json(run, &config.project))
        .collect();
    if posts.is_empty() {
        return Ok(());
    }
    let mut headers = vec![secret_header(
        "x-api-key",
        "",
        secret(&cx.cfg.secrets, API_KEY)?,
    )?];
    if let Some(tenant) = &config.tenant_id {
        headers.push(plain_header("x-tenant-id", tenant)?);
    }
    post(
        cx,
        Method::POST,
        &config.batch_url(),
        &headers,
        &json!({ "post": posts }),
    )
    .await
}

impl IntegrationDriver for LangsmithDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Langsmith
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
            LangsmithConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
