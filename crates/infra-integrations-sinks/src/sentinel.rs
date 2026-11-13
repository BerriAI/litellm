//! The `azure_sentinel` driver (§8.19.2): events posted to the Logs Ingestion API of the data
//! collection endpoint the tenant named, usage events to one stream and admin audit events to a
//! second, independent one. Without an audit stream the audit events stay out. The API has no
//! idempotency key, so every record carries the event id for the workspace to deduplicate on.
//! A body the service finds too large (413) is passed on as a rejected batch, the framework
//! halves it down to the event that does not fit.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::destination::config_failure;
use litellm_infra_integrations_core::{CloudTokens, DriverDeps};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::aws::{ensure_scope, invalid, permanent, root_uri, service_endpoint};
use crate::cloud::{
    bearer_request, event_time, is_name, missing_secret, named, secret, selected, send,
    token_failure, tokens_of,
};

pub const CONSUMED: [EventKind; 3] = [
    EventKind::Usage,
    EventKind::UsageFailed,
    EventKind::AdminAudit,
];
const CLIENT_SECRET: &str = "client_secret";
const SCOPE: &str = "https://monitor.azure.com/.default";
const API_VERSION: &str = "2023-01-01";
const MAX_EVENTS: usize = 500;
const MAX_BYTES: usize = 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    dcr_immutable_id: String,
    stream: String,
    audit_stream: Option<String>,
    tenant_id: String,
    client_id: String,
}

#[derive(Debug, Clone)]
pub struct AzureSentinelConfig {
    pub endpoint: Url,
    pub dcr_immutable_id: String,
    pub stream: String,
    pub audit_stream: Option<String>,
    pub tenant_id: String,
    pub client_id: String,
}

fn stream_of(text: String, path: &str) -> Result<String, ConfigError> {
    let ok = text
        .strip_prefix("Custom-")
        .is_some_and(|name| is_name(name, 1, 200, b"_"));
    named(text, path, ok)
}

impl AzureSentinelConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let dcr_ok = wire
            .dcr_immutable_id
            .strip_prefix("dcr-")
            .is_some_and(|hex| is_name(hex, 1, 64, b""));
        let tenant_ok = is_name(&wire.tenant_id, 1, 128, b"-.");
        let client_ok = is_name(&wire.client_id, 1, 128, b"-");
        Ok(AzureSentinelConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            dcr_immutable_id: named(wire.dcr_immutable_id, "dcr_immutable_id", dcr_ok)?,
            stream: stream_of(wire.stream, "stream")?,
            audit_stream: wire
                .audit_stream
                .map(|stream| stream_of(stream, "audit_stream"))
                .transpose()?,
            tenant_id: named(wire.tenant_id, "tenant_id", tenant_ok)?,
            client_id: named(wire.client_id, "client_id", client_ok)?,
        })
    }

    fn stream_url(&self, stream: &str) -> String {
        format!(
            "{}dataCollectionRules/{}/streams/{stream}?api-version={API_VERSION}",
            root_uri(&self.endpoint),
            self.dcr_immutable_id
        )
    }
}

fn record(event: &IntegrationEvent) -> Result<Value, DeliveryError> {
    let payload = serde_json::to_value(&event.body).map_err(|_| permanent("unencodable_batch"))?;
    Ok(json!({
        "TimeGenerated": event_time(event).to_string(),
        "EventId": event.event_id.to_string(),
        "Kind": event.kind.as_str(),
        "Payload": payload,
    }))
}

fn records(events: &[(usize, &IntegrationEvent)]) -> Result<Vec<Value>, DeliveryError> {
    events.iter().map(|(_, event)| record(event)).collect()
}

pub struct SentinelDriver {
    tokens: Arc<dyn CloudTokens>,
}

impl SentinelDriver {
    pub fn new(deps: &DriverDeps) -> Self {
        Self {
            tokens: tokens_of(deps),
        }
    }

    async fn deliver(
        &self,
        cx: &DeliveryCx<'_>,
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let config = AzureSentinelConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        ensure_scope(&cx.cfg.scope, batch)?;
        let (audits, usage): (Vec<_>, Vec<_>) = selected(batch, &CONSUMED)?
            .into_iter()
            .partition(|(_, event)| event.kind == EventKind::AdminAudit);
        let mut posts: Vec<(&str, Vec<Value>)> = Vec::new();
        if !usage.is_empty() {
            posts.push((&config.stream, records(&usage)?));
        }
        if let (Some(stream), false) = (&config.audit_stream, audits.is_empty()) {
            posts.push((stream, records(&audits)?));
        }
        if posts.is_empty() {
            return Ok(());
        }
        let client_secret = secret(&cx.cfg.secrets, CLIENT_SECRET)?;
        let token = self
            .tokens
            .azure(&config.tenant_id, &config.client_id, client_secret, SCOPE)
            .await
            .map_err(token_failure)?;
        for (stream, records) in posts {
            let body = serde_json::to_vec(&records).map_err(|_| permanent("unencodable_batch"))?;
            let request = bearer_request(
                Method::POST,
                &config.stream_url(stream),
                &token,
                Some("application/json"),
                &[],
                body,
            )?;
            send(cx, request).await?;
        }
        Ok(())
    }
}

impl IntegrationDriver for SentinelDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::AzureSentinel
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
        Box::pin(self.deliver(cx, batch))
    }

    fn validate<'a>(&'a self, cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move {
            AzureSentinelConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[CLIENT_SECRET])
        })
    }
}
