//! The `supabase` driver (§8.19.2): the usage rows of a batch upserted through PostgREST in one
//! request. The conflict key is `event_id`, so a redelivered batch rewrites the rows it already
//! wrote. Every row has the same keys (a bulk upsert needs that), a column without a value is
//! `null`. The project key is sent as `apikey` and as the bearer token, as PostgREST expects.

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::Value;
use url::Url;

use crate::aws::{ensure_scope, invalid, permanent, root_uri, service_endpoint};
use crate::cloud::{missing_secret, named, secret, selected, send};
use crate::rows::{USAGE_KINDS, key_header, request, spend_row, usage_of};

pub const CONSUMED: [EventKind; 2] = USAGE_KINDS;
const API_KEY: &str = "api_key";
const DEFAULT_TABLE: &str = "request_logs";
const CONFLICT_KEY: &str = "event_id";
const MAX_EVENTS: usize = 100;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    table: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SupabaseConfig {
    pub endpoint: Url,
    pub table: String,
}

impl SupabaseConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let table = wire.table.unwrap_or_else(|| DEFAULT_TABLE.to_owned());
        let ok = table.len() <= 63
            && table
                .bytes()
                .next()
                .is_some_and(|first| first.is_ascii_alphabetic() || first == b'_')
            && table
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_');
        Ok(SupabaseConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            table: named(table, "table", ok)?,
        })
    }

    fn upsert_url(&self) -> String {
        format!(
            "{}rest/v1/{}?on_conflict={CONFLICT_KEY}",
            root_uri(&self.endpoint),
            self.table
        )
    }
}

pub struct SupabaseDriver;

impl SupabaseDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = SupabaseConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let events = selected(batch, &CONSUMED)?;
    if events.is_empty() {
        return Ok(());
    }
    let key = secret(&cx.cfg.secrets, API_KEY)?;
    let mut headers = vec![
        key_header("apikey", "", key)?,
        key_header("authorization", "Bearer ", key)?,
    ];
    headers.push((
        http::HeaderName::from_static("prefer"),
        http::HeaderValue::from_static("resolution=merge-duplicates,return=minimal"),
    ));
    let rows = events
        .iter()
        .map(|(index, event)| {
            usage_of(event)
                .map(|usage| Value::Object(spend_row(event, &usage, true)))
                .ok_or(DeliveryError::PermanentEvent {
                    index: Some(*index),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let body = serde_json::to_vec(&rows).map_err(|_| permanent("unencodable_batch"))?;
    let request = request(
        Method::POST,
        &config.upsert_url(),
        &headers,
        "application/json",
        false,
        body,
    )?;
    send(cx, request).await
}

impl IntegrationDriver for SupabaseDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Supabase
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
            SupabaseConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[API_KEY])
        })
    }
}
