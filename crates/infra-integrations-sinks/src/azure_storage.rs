//! The `azure_blob` driver (§8.19.2): one file per event in an ADLS Gen2 file system, written
//! with the DFS create, append and flush calls under an Azure AD token minted from the
//! destination's own service principal. Admin audit events go under `audit_logs/`. The file
//! name carries the event id and create replaces a file, so a redelivered event rewrites the
//! file it already wrote from the start. Authentication is AAD only: an account key would need
//! SharedKey signing, which is not implemented.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::{HeaderName, Method};
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::destination::config_failure;
use litellm_infra_integrations_core::{CloudTokens, DriverDeps};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;
use url::Url;

use crate::aws::{ensure_scope, invalid, name_event, permanent, root_uri, service_endpoint};
use crate::cloud::{
    bearer_request, is_name, missing_secret, named, object_path, prefix_of, secret, selected, send,
    token_failure, tokens_of,
};

pub const CONSUMED: [EventKind; 3] = [
    EventKind::Usage,
    EventKind::UsageFailed,
    EventKind::AdminAudit,
];
const CLIENT_SECRET: &str = "client_secret";
const SCOPE: &str = "https://storage.azure.com/.default";
const API_VERSION: &str = "2023-11-03";
const VERSION: HeaderName = HeaderName::from_static("x-ms-version");
const MAX_EVENTS: usize = 64;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    file_system: String,
    tenant_id: String,
    client_id: String,
    prefix: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AzureBlobConfig {
    pub endpoint: Url,
    pub file_system: String,
    pub tenant_id: String,
    pub client_id: String,
    pub prefix: String,
}

impl AzureBlobConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let fs_ok = is_name(&wire.file_system, 3, 63, b"-");
        let tenant_ok = is_name(&wire.tenant_id, 1, 128, b"-.");
        let client_ok = is_name(&wire.client_id, 1, 128, b"-");
        Ok(AzureBlobConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            file_system: named(wire.file_system, "file_system", fs_ok)?,
            tenant_id: named(wire.tenant_id, "tenant_id", tenant_ok)?,
            client_id: named(wire.client_id, "client_id", client_ok)?,
            prefix: prefix_of(wire.prefix)?,
        })
    }

    fn file_url(&self, event: &IntegrationEvent, query: &str) -> String {
        format!(
            "{}{}/{}?{query}",
            root_uri(&self.endpoint),
            self.file_system,
            object_path(&self.prefix, event)
        )
    }
}

pub struct AzureStorageDriver {
    tokens: Arc<dyn CloudTokens>,
}

impl AzureStorageDriver {
    pub fn new(deps: &DriverDeps) -> Self {
        Self {
            tokens: tokens_of(deps),
        }
    }

    async fn write(
        cx: &DeliveryCx<'_>,
        config: &AzureBlobConfig,
        token: &SecretValue,
        event: &IntegrationEvent,
    ) -> Result<(), DeliveryError> {
        let body = serde_json::to_vec(event).map_err(|_| permanent("unencodable_batch"))?;
        let length = body.len();
        let steps = [
            (Method::PUT, "resource=file".to_owned(), Vec::new()),
            (Method::PATCH, "action=append&position=0".to_owned(), body),
            (
                Method::PATCH,
                format!("action=flush&position={length}"),
                Vec::new(),
            ),
        ];
        for (method, query, body) in steps {
            let request = bearer_request(
                method,
                &config.file_url(event, &query),
                token,
                Some("application/json"),
                &[(VERSION, API_VERSION)],
                body,
            )?;
            send(cx, request).await?;
        }
        Ok(())
    }

    async fn deliver(
        &self,
        cx: &DeliveryCx<'_>,
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let config = AzureBlobConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        ensure_scope(&cx.cfg.scope, batch)?;
        let events = selected(batch, &CONSUMED)?;
        if events.is_empty() {
            return Ok(());
        }
        let client_secret = secret(&cx.cfg.secrets, CLIENT_SECRET)?;
        let token = self
            .tokens
            .azure(&config.tenant_id, &config.client_id, client_secret, SCOPE)
            .await
            .map_err(token_failure)?;
        for (index, event) in events {
            Self::write(cx, &config, &token, event)
                .await
                .map_err(|error| name_event(error, index))?;
        }
        Ok(())
    }
}

impl IntegrationDriver for AzureStorageDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::AzureBlob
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
            AzureBlobConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[CLIENT_SECRET])
        })
    }
}
