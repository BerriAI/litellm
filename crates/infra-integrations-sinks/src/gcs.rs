//! The `gcs_bucket` driver (§8.19.2): one JSON object per event, uploaded to the bucket the
//! tenant named with a Google access token minted from the destination's own service account.
//! The object name carries the event id, so a redelivered event overwrites its object.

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
use serde_json::Value;
use url::Url;

use crate::aws::{ensure_scope, invalid, name_event, permanent, root_uri, service_endpoint};
use crate::cloud::{
    bearer_request, encoded, is_name, missing_secret, named, object_path, prefix_of, secret,
    selected, send, token_failure, tokens_of,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const SERVICE_ACCOUNT: &str = "service_account";
const SCOPE: &str = "https://www.googleapis.com/auth/devstorage.read_write";
const MAX_EVENTS: usize = 64;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    bucket: String,
    prefix: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GcsBucketConfig {
    pub endpoint: Url,
    pub bucket: String,
    pub prefix: String,
}

impl GcsBucketConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let ok = is_name(&wire.bucket, 3, 63, b"-_.");
        Ok(GcsBucketConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            bucket: named(wire.bucket, "bucket", ok)?,
            prefix: prefix_of(wire.prefix)?,
        })
    }

    fn upload_url(&self, event: &IntegrationEvent) -> String {
        format!(
            "{}upload/storage/v1/b/{}/o?uploadType=media&name={}",
            root_uri(&self.endpoint),
            self.bucket,
            encoded(&object_path(&self.prefix, event)),
        )
    }
}

pub struct GcsDriver {
    tokens: Arc<dyn CloudTokens>,
}

impl GcsDriver {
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
        let config = GcsBucketConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        ensure_scope(&cx.cfg.scope, batch)?;
        let events = selected(batch, &CONSUMED)?;
        if events.is_empty() {
            return Ok(());
        }
        let key = secret(&cx.cfg.secrets, SERVICE_ACCOUNT)?;
        let token = self.tokens.gcp(key, SCOPE).await.map_err(token_failure)?;
        for (index, event) in events {
            let body = serde_json::to_vec(event).map_err(|_| permanent("unencodable_batch"))?;
            let request = bearer_request(
                Method::POST,
                &config.upload_url(event),
                &token,
                Some("application/json"),
                &[],
                body,
            )?;
            send(cx, request)
                .await
                .map_err(|error| name_event(error, index))?;
        }
        Ok(())
    }
}

impl IntegrationDriver for GcsDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::GcsBucket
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
            GcsBucketConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[SERVICE_ACCOUNT])
        })
    }
}
