//! The `gcs_pubsub` driver (§8.19.2): the events of a batch published together to the topic the
//! tenant named, each message the base64 of its usage record, or of the whole event when the
//! destination asks for it. Pub/Sub has no idempotency key, so every message carries the event
//! id as an attribute for the consumer to deduplicate on.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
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
    bearer_request, is_name, missing_secret, named, secret, selected, send, token_failure,
    tokens_of,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const SERVICE_ACCOUNT: &str = "service_account";
const SCOPE: &str = "https://www.googleapis.com/auth/pubsub";
const MAX_EVENTS: usize = 500;
const MAX_BYTES: usize = 8 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    project: String,
    topic: String,
    #[serde(default)]
    full_event: bool,
}

#[derive(Debug, Clone)]
pub struct GcsPubsubConfig {
    pub endpoint: Url,
    pub project: String,
    pub topic: String,
    pub full_event: bool,
}

impl GcsPubsubConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let project_ok = is_name(&wire.project, 6, 30, b"-");
        let topic_ok = is_name(&wire.topic, 3, 255, b"-_.~+%");
        Ok(GcsPubsubConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            project: named(wire.project, "project", project_ok)?,
            topic: named(wire.topic, "topic", topic_ok)?,
            full_event: wire.full_event,
        })
    }

    fn publish_url(&self) -> String {
        format!(
            "{}v1/projects/{}/topics/{}:publish",
            root_uri(&self.endpoint),
            self.project,
            self.topic
        )
    }

    fn message(&self, event: &IntegrationEvent) -> Result<Value, DeliveryError> {
        let encoded = if self.full_event {
            serde_json::to_vec(event)
        } else {
            serde_json::to_vec(&event.body)
        }
        .map_err(|_| permanent("unencodable_batch"))?;
        Ok(json!({
            "data": STANDARD.encode(encoded),
            "attributes": { "event_id": event.event_id.to_string() },
        }))
    }
}

pub struct PubSubDriver {
    tokens: Arc<dyn CloudTokens>,
}

impl PubSubDriver {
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
        let config = GcsPubsubConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        ensure_scope(&cx.cfg.scope, batch)?;
        let events = selected(batch, &CONSUMED)?;
        if events.is_empty() {
            return Ok(());
        }
        let key = secret(&cx.cfg.secrets, SERVICE_ACCOUNT)?;
        let token = self.tokens.gcp(key, SCOPE).await.map_err(token_failure)?;
        let messages = events
            .iter()
            .map(|(_, event)| config.message(event))
            .collect::<Result<Vec<_>, _>>()?;
        let body = serde_json::to_vec(&json!({ "messages": messages }))
            .map_err(|_| permanent("unencodable_batch"))?;
        let request = bearer_request(
            Method::POST,
            &config.publish_url(),
            &token,
            Some("application/json"),
            &[],
            body,
        )?;
        send(cx, request).await
    }
}

impl IntegrationDriver for PubSubDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::GcsPubsub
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
            GcsPubsubConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[SERVICE_ACCOUNT])
        })
    }
}
