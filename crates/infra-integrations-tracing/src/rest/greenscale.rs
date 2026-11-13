//! The `greenscale` driver (§8.19.2 A): one token count record per successful call, posted to
//! the url the tenant named, used as written. There is no vendor default, so a configuration
//! without an endpoint, or with an empty one, is refused.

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
    API_KEY, BATCH_BYTES, BATCH_LINGER, base_url, invalid, missing_secret, named, post, runs,
    secret, secret_header,
};

pub const CONSUMED: [EventKind; 1] = [EventKind::Usage];
const MAX_EVENTS: usize = 1;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
}

#[derive(Debug, Clone)]
pub struct GreenscaleConfig {
    pub endpoint: Url,
}

impl GreenscaleConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        if wire.endpoint.trim().is_empty() {
            return Err(invalid("endpoint"));
        }
        Ok(GreenscaleConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
        })
    }
}

pub fn record(run: &Run) -> Value {
    json!({
        "modelId": run.model,
        "inputTokenCount": run.prompt_tokens,
        "outputTokenCount": run.completion_tokens,
        "timestamp": run.end.strftime("%Y-%m-%dT%H:%M:%SZ").to_string(),
        "invocationLatency": u64::try_from(run.end.duration_since(run.start).as_millis()).unwrap_or(0),
        "tags": [{ "key": "litellm_event_id", "value": run.event_id.to_string() }],
    })
}

pub struct GreenscaleDriver;

impl GreenscaleDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = GreenscaleConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let headers = [secret_header(
        "api-key",
        "",
        secret(&cx.cfg.secrets, API_KEY)?,
    )?];
    for (index, run) in &selected {
        post(
            cx,
            Method::POST,
            config.endpoint.as_str(),
            &headers,
            &record(run),
        )
        .await
        .map_err(|error| named(error, *index))?;
    }
    Ok(())
}

impl IntegrationDriver for GreenscaleDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Greenscale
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
            GreenscaleConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
