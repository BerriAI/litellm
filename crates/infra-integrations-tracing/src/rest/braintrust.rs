//! The `braintrust` driver (§8.19.2 A): one span row per successful usage event, inserted into
//! the project the destination's own configuration names. The row id is the event id, so a
//! redelivery merges into the row it already wrote. The project is never read from a request.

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
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, call, invalid, is_label, is_token,
    join, missing_secret, outcome, permanent, post, request, runs, secret, secret_header,
};

pub const CONSUMED: [EventKind; 1] = [EventKind::Usage];
const SPAN_NAME: &str = "Chat Completion";
const MAX_LABEL: usize = 256;
const MAX_PROJECT_ID: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    project_id: Option<String>,
    project: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Project {
    Id(String),
    Name(String),
}

#[derive(Debug, Clone)]
pub struct BraintrustConfig {
    pub endpoint: Url,
    pub project: Project,
}

impl BraintrustConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let project = match (wire.project_id, wire.project) {
            (Some(id), None) if is_token(&id, MAX_PROJECT_ID) => Project::Id(id),
            (None, Some(name)) if is_label(&name, MAX_LABEL) => Project::Name(name),
            (Some(_), None) => return Err(invalid("project_id")),
            (None, Some(_)) => return Err(invalid("project")),
            _ => return Err(invalid("project")),
        };
        Ok(BraintrustConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            project,
        })
    }
}

fn row(run: &Run) -> Value {
    let mut metrics = json!({
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "tokens": run.total_tokens(),
        "total_cost": run.cost_number(),
        "start": run.start.as_second(),
        "end": run.end.as_second(),
    });
    if let (Some(first), Value::Object(fields)) = (run.time_to_first_token_seconds(), &mut metrics)
    {
        fields.insert("time_to_first_token".to_owned(), json!(first));
    }
    json!({
        "id": run.event_id.to_string(),
        "input": run.messages.clone().unwrap_or(Value::Null),
        "output": run.response.clone().unwrap_or(Value::Null),
        "metadata": {
            "provider": run.provider,
            "model": run.model,
            "request_id": run.request_id,
            "session_id": run.session_id,
        },
        "span_attributes": { "name": SPAN_NAME, "type": "llm" },
        "metrics": metrics,
        "tags": run.tags,
    })
}

async fn project_id(
    cx: &DeliveryCx<'_>,
    config: &BraintrustConfig,
    headers: &[(http::HeaderName, http::HeaderValue)],
) -> Result<String, DeliveryError> {
    let name = match &config.project {
        Project::Id(id) => return Ok(id.clone()),
        Project::Name(name) => name,
    };
    let answer = call(
        cx,
        request(
            Method::POST,
            &join(&config.endpoint, "project"),
            headers,
            &json!({ "name": name }),
        )?,
    )
    .await?;
    outcome(&answer, cx.now)?;
    serde_json::from_slice::<Value>(&answer.body)
        .ok()
        .and_then(|body| body.get("id")?.as_str().map(str::to_owned))
        .filter(|id| is_token(id, MAX_PROJECT_ID))
        .ok_or_else(|| permanent("project_unresolved"))
}

pub struct BraintrustDriver;

impl BraintrustDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = BraintrustConfig::parse(&cx.cfg.config, &cx.cfg.scope)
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
    let project = project_id(cx, &config, &headers).await?;
    let events: Vec<Value> = selected.iter().map(|(_, run)| row(run)).collect();
    post(
        cx,
        Method::POST,
        &join(&config.endpoint, &format!("project_logs/{project}/insert")),
        &headers,
        &json!({ "events": events }),
    )
    .await
}

impl IntegrationDriver for BraintrustDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Braintrust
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
            BraintrustConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
