//! The `openmeter` driver (§8.19.2 D): one CloudEvent per usage event posted to
//! `{base}/api/v1/events`. The CloudEvent id is the event id, OpenMeter deduplicates on it. The
//! subject is the end user the gateway authenticated, else the authenticated owner of the key.
//! A `user` field of the request body is never read (the legacy `trust_request_user` is gone).
//! A usage event with neither is a rejected event. A price adjustment goes as a CloudEvent of
//! its own (OD-4) with `adjustment` and `adjusts_event_id` in its data. The cost is a decimal
//! string.

use futures_util::future::BoxFuture;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::{clean_endpoint, config_failure, ensure_scope};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::usage::{
    billed, call, invalid, is_token, mark_adjustment, measures, missing_secret, name_event,
    outcome, post,
};

const DEFAULT_TYPE: &str = "litellm_tokens";
const SOURCE: &str = "litellm-proxy";
const MAX_EVENTS: usize = 100;
const MAX_BYTES: usize = 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    event_type: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OpenMeterConfig {
    pub endpoint: Url,
    pub event_type: String,
}

impl OpenMeterConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let event_type = wire.event_type.unwrap_or_else(|| DEFAULT_TYPE.to_owned());
        if !is_token(&event_type, 128) {
            return Err(invalid("event_type"));
        }
        Ok(OpenMeterConfig {
            endpoint: clean_endpoint(&wire.endpoint, scope)?,
            event_type,
        })
    }

    fn url(&self) -> String {
        format!(
            "{}/api/v1/events",
            self.endpoint.as_str().trim_end_matches('/')
        )
    }
}

fn cloud_event(
    config: &OpenMeterConfig,
    event: &IntegrationEvent,
    usage: &litellm_domain::usage::event::UsageEvent,
) -> Option<Value> {
    let subject = usage
        .end_user
        .map(|id| id.to_string())
        .or_else(|| usage.user.map(|id| id.to_string()))?;
    let mut data = measures(usage);
    mark_adjustment(&mut data, usage);
    Some(json!({
        "specversion": "1.0",
        "type": config.event_type,
        "id": event.event_id.to_string(),
        "source": SOURCE,
        "time": usage.event_at.to_string(),
        "subject": subject,
        "data": data,
    }))
}

pub struct OpenMeterDriver;

impl OpenMeterDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = OpenMeterConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let events = billed(batch)?;
    if events.is_empty() {
        return Ok(());
    }
    let key = missing_secret(&cx.cfg.secrets)?;
    let url = config.url();
    for (index, event, usage) in &events {
        let body = cloud_event(&config, event, usage).ok_or(DeliveryError::PermanentEvent {
            index: Some(*index),
        })?;
        let answer = call(cx, post(&url, key, "application/cloudevents+json", &body)?).await?;
        outcome(&answer, cx.now).map_err(|error| name_event(error, *index))?;
    }
    Ok(())
}

impl IntegrationDriver for OpenMeterDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Openmeter
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: MAX_EVENTS,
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
            OpenMeterConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets)
                .map(|_| ())
                .map_err(|_| ConfigError::MissingSecret {
                    name: crate::usage::API_KEY.to_owned(),
                })
        })
    }
}
