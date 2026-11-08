//! The `dynamodb` driver (§8.19.2): one SigV4 `PutItem` per event. `event_id` is the primary
//! key, so a redelivery overwrites the item it wrote before.

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Request;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::aws::{
    Signing, ensure_scope, invalid, json_call, missing_credentials, permanent, region_of,
    send_each, service_endpoint, signer,
};

const SERVICE: &str = "dynamodb";
const TARGET: &str = "DynamoDB_20120810.PutItem";
const MAX_ITEM_BYTES: usize = 400 * 1024;
const MAX_EVENTS: usize = 64;
const MAX_BYTES: usize = 2 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    region: String,
    table_name: String,
}

#[derive(Debug, Clone)]
pub struct DynamoDbConfig {
    pub endpoint: Url,
    pub region: String,
    pub table_name: String,
}

fn valid_table(name: &str) -> bool {
    (3..=255).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

impl DynamoDbConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        if !valid_table(&wire.table_name) {
            return Err(invalid("table_name"));
        }
        Ok(DynamoDbConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            region: region_of(&wire.region)?,
            table_name: wire.table_name,
        })
    }
}

fn request(
    config: &DynamoDbConfig,
    event: &IntegrationEvent,
) -> Result<Request<Bytes>, DeliveryError> {
    let unencodable = |_| permanent("unencodable_batch");
    let item = json!({
        "TableName": config.table_name,
        "Item": {
            "event_id": { "S": event.event_id.to_string() },
            "kind": { "S": event.kind.as_str() },
            "seq": { "N": event.seq.to_string() },
            "event": { "S": serde_json::to_string(event).map_err(unencodable)? },
        },
    });
    let body = serde_json::to_vec(&item).map_err(unencodable)?;
    if body.len() > MAX_ITEM_BYTES {
        return Err(DeliveryError::PermanentEvent { index: None });
    }
    json_call(&config.endpoint, TARGET, body)
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = DynamoDbConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let auth = signer(&config.region, &cx.cfg.secrets)?;
    let signing = Signing {
        auth: &auth,
        region: &config.region,
        service: SERVICE,
    };
    send_each(cx, &signing, batch, |event| request(&config, event)).await
}

pub struct DynamoDbDriver;

impl DynamoDbDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

impl IntegrationDriver for DynamoDbDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Dynamodb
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
            DynamoDbConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_credentials(&cx.cfg.secrets) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
