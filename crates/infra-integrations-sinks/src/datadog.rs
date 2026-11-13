//! The `datadog` driver (§8.19.2): events posted as logs to the Datadog intake, gzip JSON, at
//! most 1000 records and 4 MiB of JSON per request. A batch that is larger is split here, by
//! bytes. Agent mode posts to a Datadog agent without a key over plain http to a host that may
//! be on a private network, so only the platform's own (global) destinations may use it.
//! Datadog has no idempotency key, every record carries the event id for deduplication.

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

use crate::aws::{ensure_scope, invalid, permanent, root_uri, service_endpoint};
use crate::cloud::{is_name, missing_secret, named, secret, selected, send};
use crate::rows::{USAGE_KINDS, chunked, gzip, json_array, key_header, request};

pub const CONSUMED: [EventKind; 2] = USAGE_KINDS;
const API_KEY: &str = "api_key";
const MAX_RECORDS: usize = 1000;
const MAX_BODY: usize = 4 * 1024 * 1024;
const MAX_BYTES: usize = 8 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);
const DEFAULT_SERVICE: &str = "litellm";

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
    service: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DatadogConfig {
    pub endpoint: Url,
    pub mode: Mode,
    pub service: String,
}

impl DatadogConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let mode = wire.mode.unwrap_or(Mode::Api);
        if mode == Mode::Agent && !matches!(scope, IntegrationScope::Global) {
            return Err(ConfigError::UrlRefused);
        }
        let service = wire.service.unwrap_or_else(|| DEFAULT_SERVICE.to_owned());
        let ok = is_name(&service, 1, 100, b"-_.:/");
        Ok(DatadogConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            mode,
            service: named(service, "service", ok)?,
        })
    }

    fn logs_url(&self) -> String {
        format!("{}api/v2/logs", root_uri(&self.endpoint))
    }

    fn needs_key(&self) -> bool {
        self.mode == Mode::Api
    }
}

fn record(config: &DatadogConfig, event: &IntegrationEvent) -> Result<Vec<u8>, DeliveryError> {
    let message = serde_json::to_string(event).map_err(|_| permanent("unencodable_batch"))?;
    serde_json::to_vec(&json!({
        "ddsource": "litellm",
        "service": config.service,
        "ddtags": format!("kind:{}", event.kind.as_str()),
        "event_id": event.event_id.to_string(),
        "message": message,
    }))
    .map_err(|_| permanent("unencodable_batch"))
}

pub struct DatadogDriver;

impl DatadogDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = DatadogConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let events = selected(batch, &CONSUMED)?;
    if events.is_empty() {
        return Ok(());
    }
    let headers = if config.needs_key() {
        vec![key_header(
            "dd-api-key",
            "",
            secret(&cx.cfg.secrets, API_KEY)?,
        )?]
    } else {
        Vec::new()
    };
    let pieces = events
        .iter()
        .map(|(index, event)| Ok((*index, record(&config, event)?)))
        .collect::<Result<Vec<_>, DeliveryError>>()?;
    for group in chunked(pieces, MAX_RECORDS, MAX_BODY)? {
        let body = gzip(&json_array(&group))?;
        let request = request(
            Method::POST,
            &config.logs_url(),
            &headers,
            "application/json",
            true,
            body,
        )?;
        send(cx, request).await?;
    }
    Ok(())
}

impl IntegrationDriver for DatadogDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Datadog
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: MAX_RECORDS,
            max_bytes: MAX_BYTES,
            max_linger: MAX_LINGER,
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
            let config = DatadogConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            if config.needs_key() {
                missing_secret(&cx.cfg.secrets, &[API_KEY])?;
            }
            Ok(())
        })
    }
}
