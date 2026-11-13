//! The `pointfive` driver (§8.19.2): a batch uploaded as one gzip NDJSON object through a
//! presigned url. The destination's own API is asked for a single-use url sized to the object
//! (the API key goes only there), then the bytes are PUT to that url without any credential. The
//! url names another origin than the API, so it is sent through the egress of the destination's
//! scope, which applies the same address policy as the API itself: a tenant destination never
//! reaches a private address through a url the API chose. A redirect is never followed. At most
//! 1000 events and 8 MiB of NDJSON go into one object.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::{self, config_failure};
use litellm_ports::egress::{EgressError, EgressProvider};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::aws::{ensure_scope, invalid, permanent, root_uri, service_endpoint};
use crate::cloud::{missing_secret, outcome, secret, selected};
use crate::rows::{USAGE_KINDS, chunked, gzip, key_header, ndjson, request};

pub const CONSUMED: [EventKind; 2] = USAGE_KINDS;
const API_KEY: &str = "api_key";
const UPLOAD_KIND: &str = "LITELLM";
const MAX_EVENTS: usize = 1000;
const MAX_OBJECT: usize = 8 * 1024 * 1024;
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(300);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
}

#[derive(Debug, Clone)]
pub struct PointfiveConfig {
    pub endpoint: Url,
}

impl PointfiveConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        Ok(PointfiveConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
        })
    }
}

pub struct PointfiveDriver {
    egress: Option<Arc<dyn EgressProvider>>,
}

impl PointfiveDriver {
    pub fn new(deps: &DriverDeps) -> Self {
        Self {
            egress: deps.egress.clone(),
        }
    }

    async fn presign(
        cx: &DeliveryCx<'_>,
        config: &PointfiveConfig,
        byte_count: usize,
    ) -> Result<Url, DeliveryError> {
        let key = secret(&cx.cfg.secrets, API_KEY)?;
        let headers = [key_header("authorization", "Bearer ", key)?];
        let body = serde_json::to_vec(&json!({ "kind": UPLOAD_KIND, "byteCount": byte_count }))
            .map_err(|_| permanent("unencodable_batch"))?;
        let url = format!("{}upload-url", root_uri(&config.endpoint));
        let answer = cx
            .egress
            .send(request(
                Method::POST,
                &url,
                &headers,
                "application/json",
                false,
                body,
            )?)
            .await
            .map_err(EgressError::delivery_error)?;
        outcome(&answer, cx.now)?;
        let target: Value = serde_json::from_slice(&answer.body)
            .map_err(|_| permanent("upload_target_unreadable"))?;
        let text = target
            .get("uploadUrl")
            .and_then(Value::as_str)
            .ok_or_else(|| permanent("upload_target_unreadable"))?;
        destination::endpoint(text, &cx.cfg.scope).map_err(|_| permanent("upload_url_refused"))
    }

    async fn put(
        &self,
        cx: &DeliveryCx<'_>,
        target: &Url,
        body: Vec<u8>,
    ) -> Result<(), DeliveryError> {
        let provider = self
            .egress
            .as_ref()
            .ok_or_else(|| permanent("egress_unavailable"))?;
        let egress = provider
            .egress_for(&cx.cfg.scope, target, None)
            .map_err(EgressError::delivery_error)?;
        let answer = egress
            .send(request(
                Method::PUT,
                target.as_str(),
                &[],
                "application/x-ndjson",
                true,
                body,
            )?)
            .await
            .map_err(EgressError::delivery_error)?;
        outcome(&answer, cx.now)
    }

    async fn deliver(
        &self,
        cx: &DeliveryCx<'_>,
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let config = PointfiveConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        ensure_scope(&cx.cfg.scope, batch)?;
        let events = selected(batch, &CONSUMED)?;
        if events.is_empty() {
            return Ok(());
        }
        let lines = events
            .iter()
            .map(|(index, event)| {
                serde_json::to_vec(event)
                    .map(|line| (*index, line))
                    .map_err(|_| permanent("unencodable_batch"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for group in chunked(lines, MAX_EVENTS, MAX_OBJECT)? {
            let object = gzip(&ndjson(&group))?;
            let target = Self::presign(cx, &config, object.len()).await?;
            self.put(cx, &target, object).await?;
        }
        Ok(())
    }
}

impl IntegrationDriver for PointfiveDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Pointfive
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
            PointfiveConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[API_KEY])
        })
    }
}
