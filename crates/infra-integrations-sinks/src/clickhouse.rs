//! The `clickhouse` driver (§8.19.2): one `spend_logs` shaped row per usage event, inserted as
//! gzip `JSONEachRow`. A spend sink, it does not replace the Postgres ledger. The insert carries
//! a deduplication token made of the event ids of the batch, so a redelivered batch (the same
//! bytes) is dropped by a table that deduplicates inserts. Content columns exist only when the
//! event carries content, so a destination under `content = none` never receives them.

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
use sha2::{Digest, Sha256};
use url::Url;

use crate::aws::{ensure_scope, invalid, permanent, root_uri, service_endpoint};
use crate::cloud::{encoded, missing_secret, named, secret, selected, send};
use crate::rows::{USAGE_KINDS, gzip, key_header, ndjson, request, spend_row, usage_of};

pub const CONSUMED: [EventKind; 2] = USAGE_KINDS;
const USER: &str = "user";
const PASSWORD: &str = "password";
const DEFAULT_TABLE: &str = "litellm_spend_logs";
const MAX_EVENTS: usize = 10_000;
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(1);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    database: String,
    table: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ClickhouseConfig {
    pub endpoint: Url,
    pub database: String,
    pub table: String,
}

fn identifier(text: &str) -> bool {
    text.len() <= 64
        && text
            .bytes()
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic() || first == b'_')
        && text.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

impl ClickhouseConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let table = wire.table.unwrap_or_else(|| DEFAULT_TABLE.to_owned());
        let database_ok = identifier(&wire.database);
        let table_ok = identifier(&table);
        Ok(ClickhouseConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            database: named(wire.database, "database", database_ok)?,
            table: named(table, "table", table_ok)?,
        })
    }

    fn insert_url(&self, token: &str) -> String {
        let query = format!(
            "INSERT INTO {}.{} FORMAT JSONEachRow",
            self.database, self.table
        );
        format!(
            "{}?database={}&query={}&date_time_input_format=best_effort&insert_deduplicate=1&insert_deduplication_token={token}",
            root_uri(&self.endpoint),
            self.database,
            encoded(&query),
        )
    }
}

fn token_of(events: &[(usize, &IntegrationEvent)]) -> String {
    let mut digest = Sha256::new();
    for (_, event) in events {
        digest.update(event.event_id.ulid().to_bytes());
    }
    hex::encode(digest.finalize())
}

pub struct ClickhouseDriver;

impl ClickhouseDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = ClickhouseConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let events = selected(batch, &CONSUMED)?;
    if events.is_empty() {
        return Ok(());
    }
    let headers = [
        key_header("x-clickhouse-user", "", secret(&cx.cfg.secrets, USER)?)?,
        key_header("x-clickhouse-key", "", secret(&cx.cfg.secrets, PASSWORD)?)?,
    ];
    let rows = events
        .iter()
        .map(|(index, event)| {
            let usage = usage_of(event).ok_or(DeliveryError::PermanentEvent {
                index: Some(*index),
            })?;
            serde_json::to_vec(&spend_row(event, &usage, false))
                .map_err(|_| permanent("unencodable_batch"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let request = request(
        Method::POST,
        &config.insert_url(&token_of(&events)),
        &headers,
        "application/x-ndjson",
        true,
        gzip(&ndjson(&rows))?,
    )?;
    send(cx, request).await
}

impl IntegrationDriver for ClickhouseDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Clickhouse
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
            ClickhouseConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[USER, PASSWORD])
        })
    }
}
