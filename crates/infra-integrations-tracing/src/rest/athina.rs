//! The `athina` driver (§8.19.2 A): one inference log per successful call, posted to the
//! `/api/v1/log/inference` path of the base url the tenant named, one request per event.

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
    API_KEY, BATCH_BYTES, BATCH_LINGER, base_url, invalid, join, missing_secret, named, post, runs,
    secret, secret_header,
};

pub const CONSUMED: [EventKind; 1] = [EventKind::Usage];
const MAX_EVENTS: usize = 1;
const LOG_PATH: &str = "api/v1/log/inference";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
}

#[derive(Debug, Clone)]
pub struct AthinaConfig {
    pub endpoint: Url,
}

impl AthinaConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        Ok(AthinaConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
        })
    }
}

pub fn log(run: &Run) -> Value {
    let mut fields = Map::from_iter([
        ("language_model_id".to_owned(), json!(run.model)),
        (
            "external_reference_id".to_owned(),
            json!(run.uuid7("event")),
        ),
        ("prompt_tokens".to_owned(), json!(run.prompt_tokens)),
        ("completion_tokens".to_owned(), json!(run.completion_tokens)),
        ("total_tokens".to_owned(), json!(run.total_tokens())),
        (
            "response_time".to_owned(),
            json!(u64::try_from(run.end.duration_since(run.start).as_millis()).unwrap_or(0)),
        ),
    ]);
    if run.messages.is_some() {
        fields.insert("prompt".to_owned(), json!(run.input_messages()));
        fields.insert(
            "request".to_owned(),
            json!({ "model": run.model, "messages": run.input_messages() }),
        );
    }
    if let Some(response) = &run.response {
        fields.insert("response".to_owned(), response.clone());
    }
    if let Some(session) = &run.session_id {
        fields.insert("session_id".to_owned(), json!(session));
    }
    Value::Object(fields)
}

pub struct AthinaDriver;

impl AthinaDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = AthinaConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let headers = [secret_header(
        "athina-api-key",
        "",
        secret(&cx.cfg.secrets, API_KEY)?,
    )?];
    let url = join(&config.endpoint, LOG_PATH);
    for (index, run) in &selected {
        post(cx, Method::POST, &url, &headers, &log(run))
            .await
            .map_err(|error| named(error, *index))?;
    }
    Ok(())
}

impl IntegrationDriver for AthinaDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Athina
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
            AthinaConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
