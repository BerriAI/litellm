//! The `azure_blob` driver (§8.19.2): one file per event in an ADLS Gen2 file system, written
//! with the DFS create, append and flush calls under an Azure AD token minted from the
//! destination's own service principal. Admin audit events go under `audit_logs/`. The file
//! name carries the event id and create replaces a file, so a redelivered event rewrites the
//! file it already wrote from the start. Authentication is either an Azure AD token (the
//! destination's service principal) or the storage account key, which signs every request with
//! the SharedKey scheme.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use hmac::{Hmac, Mac};
use http::header::{AUTHORIZATION, CONTENT_TYPE};
use http::{HeaderName, HeaderValue, Method, Request};
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::destination::config_failure;
use litellm_infra_integrations_core::{CloudTokens, DriverDeps};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;
use sha2::Sha256;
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
const ACCOUNT_KEY: &str = "account_key";
const DATE: HeaderName = HeaderName::from_static("x-ms-date");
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
    tenant_id: Option<String>,
    client_id: Option<String>,
    account_name: Option<String>,
    prefix: Option<String>,
}

/// How the destination authenticates: an Azure AD service principal, or the storage account key
/// of `account_name`. A destination names exactly one of the two.
#[derive(Debug, Clone)]
pub enum AzureAuth {
    Aad {
        tenant_id: String,
        client_id: String,
    },
    SharedKey {
        account_name: String,
    },
}

#[derive(Debug, Clone)]
pub struct AzureBlobConfig {
    pub endpoint: Url,
    pub file_system: String,
    pub auth: AzureAuth,
    pub prefix: String,
}

impl AzureBlobConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let fs_ok = is_name(&wire.file_system, 3, 63, b"-");
        let auth = match (wire.tenant_id, wire.client_id, wire.account_name) {
            (Some(tenant), Some(client), None) => {
                let tenant_ok = is_name(&tenant, 1, 128, b"-.");
                let client_ok = is_name(&client, 1, 128, b"-");
                AzureAuth::Aad {
                    tenant_id: named(tenant, "tenant_id", tenant_ok)?,
                    client_id: named(client, "client_id", client_ok)?,
                }
            }
            (None, None, Some(account)) => {
                let ok = is_name(&account, 3, 24, b"")
                    && !account.bytes().any(|b| b.is_ascii_uppercase());
                AzureAuth::SharedKey {
                    account_name: named(account, "account_name", ok)?,
                }
            }
            (None, _, None) => return Err(invalid("tenant_id")),
            (Some(_), None, None) => return Err(invalid("client_id")),
            (_, _, Some(_)) => return Err(invalid("account_name")),
        };
        Ok(AzureBlobConfig {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            file_system: named(wire.file_system, "file_system", fs_ok)?,
            auth,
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

/// What a request is authorized with.
enum Credential {
    Bearer(SecretValue),
    Key { account: String, key: SecretValue },
}

/// The parts of a request the SharedKey signature covers (the Azure Storage "Authorize with
/// Shared Key" format for the Blob, Queue and File services, versions after 2014-02-14). The
/// `Date` header is left empty and `x-ms-date` signs the time.
pub struct SharedKeyRequest<'a> {
    pub method: &'a Method,
    pub url: &'a Url,
    pub content_length: usize,
    pub content_type: Option<&'a str>,
    /// Every `x-ms-*` header of the request, `x-ms-date` included.
    pub ms_headers: &'a [(&'a str, &'a str)],
}

/// The string the signature is computed over: the verb, the standard header values (all empty
/// here but `Content-Length`, which is empty when zero, and `Content-Type`), the canonicalized
/// `x-ms-` headers and the canonicalized resource.
pub fn shared_key_string_to_sign(account: &str, request: &SharedKeyRequest<'_>) -> String {
    let length = match request.content_length {
        0 => String::new(),
        n => n.to_string(),
    };
    let mut headers: Vec<(String, String)> = request
        .ms_headers
        .iter()
        .map(|(name, value)| {
            (
                name.to_ascii_lowercase(),
                value.split_whitespace().collect::<Vec<_>>().join(" "),
            )
        })
        .collect();
    headers.sort();
    let canonical_headers: String = headers
        .iter()
        .map(|(name, value)| format!("{name}:{value}\n"))
        .collect();
    // VERB, Content-Encoding, Content-Language, Content-Length, Content-MD5, Content-Type, Date,
    // If-Modified-Since, If-Match, If-None-Match, If-Unmodified-Since, Range.
    format!(
        "{}\n\n\n{length}\n\n{}\n\n\n\n\n\n\n{canonical_headers}{}",
        request.method,
        request.content_type.unwrap_or_default(),
        canonical_resource(account, request.url)
    )
}

/// `/account/path` followed by each query parameter as `\nname:value`, names lowercased and
/// sorted, values decoded and, for a repeated name, sorted and joined by commas.
fn canonical_resource(account: &str, url: &Url) -> String {
    let mut parameters: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    for (name, value) in url.query_pairs() {
        parameters
            .entry(name.to_ascii_lowercase())
            .or_default()
            .push(value.into_owned());
    }
    let mut resource = format!("/{account}{}", url.path());
    for (name, mut values) in parameters {
        values.sort();
        resource.push_str(&format!("\n{name}:{}", values.join(",")));
    }
    resource
}

type HmacSha256 = Hmac<Sha256>;

/// The `Authorization` header value `SharedKey <account>:<signature>`, the signature being
/// `Base64(HMAC-SHA256(Base64-decoded key, string to sign))`. `None` when `key` is not Base64.
pub fn shared_key_authorization(
    account: &str,
    key: &str,
    request: &SharedKeyRequest<'_>,
) -> Option<String> {
    let key = STANDARD.decode(key.trim()).ok()?;
    let mut mac = HmacSha256::new_from_slice(&key).ok()?;
    mac.update(shared_key_string_to_sign(account, request).as_bytes());
    Some(format!(
        "SharedKey {account}:{}",
        STANDARD.encode(mac.finalize().into_bytes())
    ))
}

fn shared_key_request(
    now: jiff::Timestamp,
    (account, key): (&str, &SecretValue),
    (method, url, body): (Method, &str, Vec<u8>),
) -> Result<Request<Bytes>, DeliveryError> {
    let parsed = Url::parse(url).map_err(|_| permanent("request_invalid"))?;
    let date = now
        .to_zoned(jiff::tz::TimeZone::UTC)
        .strftime("%a, %d %b %Y %H:%M:%S GMT")
        .to_string();
    let content_type = "application/json";
    let signed = SharedKeyRequest {
        method: &method,
        url: &parsed,
        content_length: body.len(),
        content_type: Some(content_type),
        ms_headers: &[("x-ms-date", &date), ("x-ms-version", API_VERSION)],
    };
    let authorization = shared_key_authorization(account, key.expose(), &signed)
        .ok_or_else(|| permanent("account_key_invalid"))?;
    let mut value =
        HeaderValue::from_str(&authorization).map_err(|_| permanent("header_value_invalid"))?;
    value.set_sensitive(true);
    Request::builder()
        .method(method)
        .uri(url)
        .header(AUTHORIZATION, value)
        .header(CONTENT_TYPE, content_type)
        .header(DATE, date)
        .header(VERSION, API_VERSION)
        .body(Bytes::from(body))
        .map_err(|_| permanent("request_invalid"))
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
        credential: &Credential,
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
            let url = config.file_url(event, &query);
            let request = match credential {
                Credential::Bearer(token) => bearer_request(
                    method,
                    &url,
                    token,
                    Some("application/json"),
                    &[(VERSION, API_VERSION)],
                    body,
                )?,
                Credential::Key { account, key } => {
                    shared_key_request(cx.now, (account, key), (method, &url, body))?
                }
            };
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
        let credential = match &config.auth {
            AzureAuth::Aad {
                tenant_id,
                client_id,
            } => {
                let client_secret = secret(&cx.cfg.secrets, CLIENT_SECRET)?;
                let token = self
                    .tokens
                    .azure(tenant_id, client_id, client_secret, SCOPE)
                    .await
                    .map_err(token_failure)?;
                Credential::Bearer(token)
            }
            AzureAuth::SharedKey { account_name } => Credential::Key {
                account: account_name.clone(),
                key: secret(&cx.cfg.secrets, ACCOUNT_KEY)?.clone(),
            },
        };
        for (index, event) in events {
            Self::write(cx, &config, &credential, event)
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
            let config = AzureBlobConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            let needed = match config.auth {
                AzureAuth::Aad { .. } => CLIENT_SECRET,
                AzureAuth::SharedKey { .. } => ACCOUNT_KEY,
            };
            missing_secret(&cx.cfg.secrets, &[needed])
        })
    }
}
