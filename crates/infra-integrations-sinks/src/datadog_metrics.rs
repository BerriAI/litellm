//! The `datadog_metrics` driver (§8.19.2): usage counts of the events of a batch as Datadog
//! `series`, gzip JSON posted to `/api/v2/series`. One count of calls, one per token direction
//! and the cost, tagged with the model group, provider, status and team. A series is a delta
//! without an idempotency key, so a redelivery after the destination accepted a request can count
//! it twice. Requests stay under 400 KB of JSON.

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use rust_decimal::prelude::ToPrimitive;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::aws::{ensure_scope, invalid, permanent, root_uri, service_endpoint};
use crate::cloud::{missing_secret, secret, selected, send};
use crate::rows::{USAGE_KINDS, chunked, error_class, facts, gzip, key_header, request, usage_of};

pub const CONSUMED: [EventKind; 2] = USAGE_KINDS;
const API_KEY: &str = "api_key";
const APP_KEY: &str = "app_key";
const MAX_SERIES: usize = 1000;
const MAX_BODY: usize = 400 * 1024;
const MAX_EVENTS: usize = 300;
const MAX_BYTES: usize = 2 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(10);
const COUNT: u8 = 1;
const INTERVAL_SECONDS: u32 = 1;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
}

#[derive(Debug, Clone)]
pub struct DatadogMetricsConfig {
    pub endpoint: Url,
}

impl DatadogMetricsConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        Ok(DatadogMetricsConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
        })
    }

    fn series_url(&self) -> String {
        format!("{}api/v2/series", root_uri(&self.endpoint))
    }
}

fn series(event: &IntegrationEvent) -> Result<Vec<Vec<u8>>, DeliveryError> {
    let Some(usage) = usage_of(event) else {
        return Err(DeliveryError::PermanentEvent { index: None });
    };
    let facts = facts(&usage);
    let mut tags = vec![
        format!("model_group:{}", facts.requested_group),
        format!("provider:{}", facts.provider),
        format!(
            "status:{}",
            if usage.error.is_some() { "error" } else { "ok" }
        ),
        format!("team_id:{}", usage.team),
    ];
    if let Some(error) = &usage.error {
        tags.push(format!("error_class:{}", error_class(error)));
    }
    let timestamp = usage.event_at.as_second();
    let point = |metric: &str, value: f64, extra: Option<&str>| {
        let mut all = tags.clone();
        all.extend(extra.map(str::to_owned));
        json!({
            "metric": metric,
            "type": COUNT,
            "interval": INTERVAL_SECONDS,
            "points": [{ "timestamp": timestamp, "value": value }],
            "tags": all,
        })
    };
    let cost = usage.cost.amount().to_f64().filter(|cost| cost.is_finite());
    let mut all = vec![
        point("litellm.calls", 1.0, None),
        point(
            "litellm.tokens",
            facts.input_tokens as f64,
            Some("direction:input"),
        ),
        point(
            "litellm.tokens",
            facts.output_tokens as f64,
            Some("direction:output"),
        ),
    ];
    all.extend(cost.map(|cost| point("litellm.cost", cost, None)));
    all.iter()
        .map(|value| serde_json::to_vec(value).map_err(|_| permanent("unencodable_batch")))
        .collect()
}

pub struct DatadogMetricsDriver;

impl DatadogMetricsDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = DatadogMetricsConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let events = selected(batch, &CONSUMED)?;
    if events.is_empty() {
        return Ok(());
    }
    let mut headers = vec![key_header(
        "dd-api-key",
        "",
        secret(&cx.cfg.secrets, API_KEY)?,
    )?];
    if let Ok(app_key) = secret(&cx.cfg.secrets, APP_KEY) {
        headers.push(key_header("dd-application-key", "", app_key)?);
    }
    let mut pieces = Vec::new();
    for (index, event) in &events {
        for piece in series(event).map_err(|error| match error {
            DeliveryError::PermanentEvent { index: None } => DeliveryError::PermanentEvent {
                index: Some(*index),
            },
            other => other,
        })? {
            pieces.push((*index, piece));
        }
    }
    for group in chunked(pieces, MAX_SERIES, MAX_BODY)? {
        let mut body = br#"{"series":["#.to_vec();
        for (position, piece) in group.iter().enumerate() {
            if position > 0 {
                body.push(b',');
            }
            body.extend_from_slice(piece);
        }
        body.extend_from_slice(b"]}");
        let request = request(
            Method::POST,
            &config.series_url(),
            &headers,
            "application/json",
            true,
            gzip(&body)?,
        )?;
        send(cx, request).await?;
    }
    Ok(())
}

impl IntegrationDriver for DatadogMetricsDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::DatadogMetrics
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
            DatadogMetricsConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[API_KEY])
        })
    }
}
