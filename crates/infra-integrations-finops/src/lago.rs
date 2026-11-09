//! The `lago` driver (§8.19.2 D): one Lago usage event per usage event, posted to
//! `{base}/api/v1/events`. `transaction_id` is the event id, which Lago deduplicates on, and the
//! answer for a transaction it already holds (`422 value_already_exist`) counts as delivered, so a
//! redelivery is not parked. The customer is the principal the gateway authenticated, picked by
//! `charge_by`, never a `user` field of the request. A price adjustment goes as a usage event of
//! its own (OD-4) carrying `adjustment` and `adjusts_event_id`, Lago's metering rules decide.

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

const MAX_EVENTS: usize = 100;
const MAX_BYTES: usize = 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);
const ALREADY_HELD: &str = "value_already_exist";
const UNPROCESSABLE: u16 = 422;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChargeBy {
    EndUser,
    Team,
    User,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    event_code: String,
    charge_by: Option<ChargeBy>,
}

#[derive(Debug, Clone)]
pub struct LagoConfig {
    pub endpoint: Url,
    pub event_code: String,
    pub charge_by: ChargeBy,
}

impl LagoConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        if !is_token(&wire.event_code, 128) {
            return Err(invalid("event_code"));
        }
        Ok(LagoConfig {
            endpoint: clean_endpoint(&wire.endpoint, scope)?,
            event_code: wire.event_code,
            charge_by: wire.charge_by.unwrap_or(ChargeBy::EndUser),
        })
    }

    fn url(&self) -> String {
        format!(
            "{}/api/v1/events",
            self.endpoint.as_str().trim_end_matches('/')
        )
    }
}

fn event_body(
    config: &LagoConfig,
    event: &IntegrationEvent,
    usage: &litellm_domain::usage::event::UsageEvent,
) -> Option<Value> {
    let customer = match config.charge_by {
        ChargeBy::EndUser => usage.end_user.map(|id| id.to_string()),
        ChargeBy::Team => Some(usage.team.to_string()),
        ChargeBy::User => usage.user.map(|id| id.to_string()),
    }?;
    let mut properties = measures(usage);
    if let Value::Object(fields) = &mut properties
        && let Some(cost) = fields.remove("cost")
    {
        fields.insert("response_cost".to_owned(), cost);
    }
    mark_adjustment(&mut properties, usage);
    Some(json!({
        "event": {
            "transaction_id": event.event_id.to_string(),
            "external_subscription_id": customer,
            "code": config.event_code,
            "timestamp": usage.event_at.as_second(),
            "properties": properties,
        }
    }))
}

pub struct LagoDriver;

impl LagoDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config =
        LagoConfig::parse(&cx.cfg.config, &cx.cfg.scope).map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let events = billed(batch)?;
    if events.is_empty() {
        return Ok(());
    }
    let key = missing_secret(&cx.cfg.secrets)?;
    let url = config.url();
    for (index, event, usage) in &events {
        let body = event_body(&config, event, usage).ok_or(DeliveryError::PermanentEvent {
            index: Some(*index),
        })?;
        let answer = call(cx, post(&url, key, "application/json", &body)?).await?;
        let held = answer.status == UNPROCESSABLE
            && String::from_utf8_lossy(&answer.body).contains(ALREADY_HELD);
        if !held {
            outcome(&answer, cx.now).map_err(|error| name_event(error, *index))?;
        }
    }
    Ok(())
}

impl IntegrationDriver for LagoDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Lago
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
            LagoConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets)
                .map(|_| ())
                .map_err(|_| ConfigError::MissingSecret {
                    name: crate::usage::API_KEY.to_owned(),
                })
        })
    }
}
