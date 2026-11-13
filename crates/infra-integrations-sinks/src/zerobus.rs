//! The `zerobus` driver (§8.19.2): rows written to a Unity Catalog table through the Zerobus
//! Ingest REST API. Zerobus accepts only a Databricks OAuth token minted for its own resource and
//! scoped to the table's privileges, so the driver mints it with the destination's client
//! credentials at the workspace's token endpoint (another origin than the ingest endpoint, sent
//! through the egress of the destination's scope) and reuses it until a minute before it expires.
//! A `401` drops the token and retries once with a fresh one. Zerobus rejects unknown columns, so
//! a row has exactly [`COLUMNS`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use http::Method;
use jiff::Timestamp;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::egress::{Egress, EgressError, EgressProvider};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use litellm_util::secret::SecretValue;
use rust_decimal::prelude::ToPrimitive;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use crate::aws::{ensure_scope, invalid, permanent, root_uri, service_endpoint};
use crate::cloud::{bearer_request, is_name, missing_secret, named, outcome, secret, selected};
use crate::rows::{USAGE_KINDS, facts, key_header, request, usage_of};

pub const CONSUMED: [EventKind; 2] = USAGE_KINDS;
const CLIENT_SECRET: &str = "client_secret";
const OAUTH_SCOPE: &str = "all-apis";
const LEEWAY_SECONDS: i64 = 60;
const DEFAULT_LIFETIME_SECONDS: f64 = 3600.0;
const MAX_TOKENS: usize = 256;
const MAX_EVENTS: usize = 500;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

/// The columns of a row, the table must have exactly these.
pub const COLUMNS: [&str; 17] = [
    "id",
    "litellm_call_id",
    "status",
    "model_group",
    "custom_llm_provider",
    "start_time",
    "end_time",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "response_cost",
    "team_id",
    "org_id",
    "key_id",
    "error_class",
    "messages",
    "response",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    workspace_url: String,
    workspace_id: String,
    table_name: String,
    client_id: String,
}

#[derive(Debug, Clone)]
pub struct ZerobusConfig {
    pub endpoint: Url,
    pub workspace_url: Url,
    pub workspace_id: String,
    pub table_name: String,
    pub client_id: String,
}

fn table_ok(name: &str) -> bool {
    let parts: Vec<&str> = name.split('.').collect();
    parts.len() == 3 && parts.iter().all(|part| is_name(part, 1, 255, b"_"))
}

impl ZerobusConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let id_ok = !wire.workspace_id.is_empty()
            && wire.workspace_id.len() <= 32
            && wire.workspace_id.bytes().all(|b| b.is_ascii_digit());
        let table = table_ok(&wire.table_name);
        let client = is_name(&wire.client_id, 1, 128, b"-_.");
        Ok(ZerobusConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            workspace_url: service_endpoint(&wire.workspace_url, scope)
                .map_err(|_| invalid("workspace_url"))?,
            workspace_id: named(wire.workspace_id, "workspace_id", id_ok)?,
            table_name: named(wire.table_name, "table_name", table)?,
            client_id: named(wire.client_id, "client_id", client)?,
        })
    }

    fn insert_url(&self) -> String {
        format!(
            "{}zerobus/v1/tables/{}/insert",
            root_uri(&self.endpoint),
            self.table_name
        )
    }

    fn token_url(&self) -> String {
        format!("{}oidc/v1/token", root_uri(&self.workspace_url))
    }

    fn authorization_details(&self) -> String {
        let (catalog, rest) = self.table_name.split_once('.').unwrap_or_default();
        let schema = rest.split_once('.').map_or("", |(schema, _)| schema);
        json!([
            {"type": "unity_catalog_privileges", "privileges": ["USE CATALOG"],
             "object_type": "CATALOG", "object_full_path": catalog},
            {"type": "unity_catalog_privileges", "privileges": ["USE SCHEMA"],
             "object_type": "SCHEMA", "object_full_path": format!("{catalog}.{schema}")},
            {"type": "unity_catalog_privileges", "privileges": ["SELECT", "MODIFY"],
             "object_type": "TABLE", "object_full_path": self.table_name},
        ])
        .to_string()
    }

    fn token_key(&self, secret: &SecretValue) -> [u8; 32] {
        let mut digest = Sha256::new();
        for part in [
            self.workspace_url.as_str(),
            &self.workspace_id,
            &self.table_name,
            &self.client_id,
            secret.expose(),
        ] {
            digest.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_be_bytes());
            digest.update(part.as_bytes());
        }
        digest.finalize().into()
    }
}

fn micros(at: Timestamp) -> i64 {
    at.as_microsecond()
}

/// One row of exactly [`COLUMNS`], `null` where the event has no value.
pub fn row(event: &IntegrationEvent) -> Option<Map<String, Value>> {
    let usage = usage_of(event)?;
    let facts = facts(&usage);
    let (start, end) = usage
        .timeline
        .map_or((usage.event_at, usage.event_at), |t| {
            (t.dispatched, t.completed)
        });
    let total = facts.input_tokens.saturating_add(facts.output_tokens);
    let cost = usage.cost.amount().to_f64().filter(|cost| cost.is_finite());
    let values = [
        json!(event.event_id.to_string()),
        json!(usage.request_id.to_string()),
        json!(if usage.error.is_some() {
            "failure"
        } else {
            "success"
        }),
        json!(facts.requested_group),
        json!(facts.provider),
        json!(micros(start)),
        json!(micros(end)),
        json!(facts.input_tokens),
        json!(facts.output_tokens),
        json!(total),
        cost.map_or(Value::Null, |cost| json!(cost)),
        json!(usage.team.to_string()),
        json!(usage.org.to_string()),
        usage.key.map_or(Value::Null, |key| json!(key.to_string())),
        usage
            .error
            .as_ref()
            .map_or(Value::Null, |error| json!(crate::rows::error_class(error))),
        event
            .content
            .as_ref()
            .map_or(Value::Null, |c| json!(c.messages.to_string())),
        event
            .content
            .as_ref()
            .map_or(Value::Null, |c| json!(c.response.to_string())),
    ];
    Some(
        COLUMNS
            .iter()
            .map(|name| (*name).to_owned())
            .zip(values)
            .collect(),
    )
}

pub struct ZerobusDriver {
    egress: Option<Arc<dyn EgressProvider>>,
    tokens: Mutex<HashMap<[u8; 32], (SecretValue, Timestamp)>>,
}

impl ZerobusDriver {
    pub fn new(deps: &DriverDeps) -> Self {
        Self {
            egress: deps.egress.clone(),
            tokens: Mutex::new(HashMap::new()),
        }
    }

    fn cached(&self, key: &[u8; 32], now: Timestamp) -> Option<SecretValue> {
        let tokens = self.tokens.lock().unwrap_or_else(PoisonError::into_inner);
        let (token, expires) = tokens.get(key)?;
        (expires.as_second() - now.as_second() > LEEWAY_SECONDS).then(|| token.clone())
    }

    fn forget(&self, key: &[u8; 32]) {
        self.tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
    }

    async fn mint(
        &self,
        cx: &DeliveryCx<'_>,
        config: &ZerobusConfig,
        client_secret: &SecretValue,
        key: [u8; 32],
    ) -> Result<SecretValue, DeliveryError> {
        let provider = self
            .egress
            .as_ref()
            .ok_or_else(|| permanent("egress_unavailable"))?;
        let egress: Arc<dyn Egress> = provider
            .egress_for(&cx.cfg.scope, &config.workspace_url, None)
            .map_err(EgressError::delivery_error)?;
        let resource = format!(
            "api://databricks/workspaces/{}/zerobusDirectWriteApi",
            config.workspace_id
        );
        let form = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("grant_type", "client_credentials")
            .append_pair("scope", OAUTH_SCOPE)
            .append_pair("resource", &resource)
            .append_pair("authorization_details", &config.authorization_details())
            .finish();
        let basic = SecretValue::new(STANDARD.encode(format!(
            "{}:{}",
            config.client_id,
            client_secret.expose()
        )));
        let headers = [key_header("authorization", "Basic ", &basic)?];
        let answer = egress
            .send(request(
                Method::POST,
                &config.token_url(),
                &headers,
                "application/x-www-form-urlencoded",
                false,
                form.into_bytes(),
            )?)
            .await
            .map_err(EgressError::delivery_error)?;
        outcome(&answer, cx.now)?;
        let parsed: Value = serde_json::from_slice(&answer.body)
            .map_err(|_| permanent("token_response_unreadable"))?;
        let token = parsed
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|token| !token.is_empty())
            .ok_or_else(|| permanent("token_response_unreadable"))?;
        let lifetime = parsed
            .get("expires_in")
            .and_then(Value::as_f64)
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .unwrap_or(DEFAULT_LIFETIME_SECONDS);
        let expires = cx
            .now
            .checked_add(jiff::SignedDuration::from_secs_f64(lifetime))
            .unwrap_or(Timestamp::MAX);
        let token = SecretValue::new(token);
        let mut tokens = self.tokens.lock().unwrap_or_else(PoisonError::into_inner);
        if tokens.len() >= MAX_TOKENS
            && let Some(evicted) = tokens.keys().next().copied()
        {
            tokens.remove(&evicted);
        }
        tokens.insert(key, (token.clone(), expires));
        Ok(token)
    }

    async fn token(
        &self,
        cx: &DeliveryCx<'_>,
        config: &ZerobusConfig,
        client_secret: &SecretValue,
        key: [u8; 32],
    ) -> Result<(SecretValue, bool), DeliveryError> {
        match self.cached(&key, cx.now) {
            Some(token) => Ok((token, true)),
            None => Ok((self.mint(cx, config, client_secret, key).await?, false)),
        }
    }

    async fn insert(
        cx: &DeliveryCx<'_>,
        config: &ZerobusConfig,
        token: &SecretValue,
        body: &[u8],
    ) -> Result<(), DeliveryError> {
        let request = bearer_request(
            Method::POST,
            &config.insert_url(),
            token,
            Some("application/json"),
            &[],
            body.to_vec(),
        )?;
        let answer = cx
            .egress
            .send(request)
            .await
            .map_err(EgressError::delivery_error)?;
        outcome(&answer, cx.now)
    }

    async fn deliver(
        &self,
        cx: &DeliveryCx<'_>,
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let config = ZerobusConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        ensure_scope(&cx.cfg.scope, batch)?;
        let events = selected(batch, &CONSUMED)?;
        if events.is_empty() {
            return Ok(());
        }
        let rows = events
            .iter()
            .map(|(index, event)| {
                row(event)
                    .map(Value::Object)
                    .ok_or(DeliveryError::PermanentEvent {
                        index: Some(*index),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let body = serde_json::to_vec(&rows).map_err(|_| permanent("unencodable_batch"))?;
        let client_secret = secret(&cx.cfg.secrets, CLIENT_SECRET)?;
        let key = config.token_key(client_secret);
        let (token, kept) = self.token(cx, &config, client_secret, key).await?;
        let sent = Self::insert(cx, &config, &token, &body).await;
        if !(kept
            && matches!(
                sent,
                Err(DeliveryError::PermanentBatch {
                    reason: "destination_unauthorized"
                })
            ))
        {
            return sent;
        }
        self.forget(&key);
        let fresh = self.mint(cx, &config, client_secret, key).await?;
        Self::insert(cx, &config, &fresh, &body).await
    }
}

impl IntegrationDriver for ZerobusDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Zerobus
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
            ZerobusConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            missing_secret(&cx.cfg.secrets, &[CLIENT_SECRET])
        })
    }
}
