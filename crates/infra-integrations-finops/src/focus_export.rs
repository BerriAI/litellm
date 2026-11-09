//! The `focus` export driver (§8.19.2 D): the FOCUS rows of one UTC day written as one parquet or
//! CSV object to the bucket the destination names, S3 with a SigV4 signed PUT from the
//! destination's own keys or GCS with a token minted from its own service account. The object
//! name is `{prefix/}date=YYYY-MM-DD/focus.{ext}`: it depends on the day alone, so every run of a
//! window, the hourly refresh of the open day included, overwrites the same object. Rollups have no
//! hourly granularity, so there is no `hour=` partition. An empty window writes a file with the
//! header only.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, CONTENT_TYPE};
use http::{HeaderName, HeaderValue, Method, Request};
use litellm_domain::integrations::export::Cadence;
use litellm_domain::integrations::{DeliveryError, IntegrationKind, IntegrationScope};
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig, is_valid_region};
use litellm_infra_cloud_auth::gcp::GcpAuth;
use litellm_infra_integrations_core::destination::{clean_endpoint, config_failure};
use litellm_infra_integrations_core::{CloudTokens, DriverDeps, TokenError};
use litellm_ports::integration::{
    ConfigError, DeliveryCx, ExportDriver, ExportReceipt, ExportRow, ExportWindow,
};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;

use crate::focus::{rows_of, to_csv, to_parquet};
use crate::usage::{call, invalid, is_token, outcome, permanent};

const GCS_SCOPE: &str = "https://www.googleapis.com/auth/devstorage.read_write";
const CONTENT_SHA256: HeaderName = HeaderName::from_static("x-amz-content-sha256");
const MAX_ACCOUNTS: usize = 64;
const DEFAULT_CURRENCY: &str = "USD";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Store {
    S3,
    Gcs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    Parquet,
    Csv,
}

impl Format {
    fn extension(self) -> &'static str {
        match self {
            Format::Parquet => "parquet",
            Format::Csv => "csv",
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Format::Parquet => "application/vnd.apache.parquet",
            Format::Csv => "text/csv",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    store: Store,
    bucket: String,
    prefix: Option<String>,
    format: Option<Format>,
    region: Option<String>,
    billing_currency: Option<String>,
    cadence: Option<String>,
    backfill_days: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct FocusConfig {
    pub endpoint: Url,
    pub store: Store,
    pub bucket: String,
    pub prefix: String,
    pub format: Format,
    pub region: Option<String>,
    pub billing_currency: String,
}

fn segment(text: &str) -> bool {
    is_token(text, 256)
}

impl FocusConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let endpoint = clean_endpoint(&wire.endpoint, scope)?;
        if endpoint.path() != "/" {
            return Err(ConfigError::UrlRefused);
        }
        let valid_bucket = (3..=63).contains(&wire.bucket.len())
            && wire.bucket.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'.' | b'_')
            });
        if !valid_bucket {
            return Err(invalid("bucket"));
        }
        let prefix = wire.prefix.unwrap_or_default();
        if !prefix.is_empty() && !(prefix.len() <= 256 && prefix.split('/').all(segment)) {
            return Err(invalid("prefix"));
        }
        if wire
            .cadence
            .as_deref()
            .is_some_and(|name| Cadence::from_name(name).is_none())
        {
            return Err(invalid("cadence"));
        }
        if wire.backfill_days.is_some_and(|days| days > 31) {
            return Err(invalid("backfill_days"));
        }
        let region = match (wire.store, wire.region) {
            (Store::S3, Some(region)) if is_valid_region(&region) => Some(region),
            (Store::S3, _) => return Err(invalid("region")),
            (Store::Gcs, None) => None,
            (Store::Gcs, Some(_)) => return Err(invalid("region")),
        };
        let currency = wire
            .billing_currency
            .unwrap_or_else(|| DEFAULT_CURRENCY.to_owned());
        if currency.len() != 3 || !currency.bytes().all(|b| b.is_ascii_uppercase()) {
            return Err(invalid("billing_currency"));
        }
        Ok(FocusConfig {
            endpoint,
            store: wire.store,
            bucket: wire.bucket,
            prefix,
            format: wire.format.unwrap_or(Format::Parquet),
            region,
            billing_currency: currency,
        })
    }

    /// `{prefix/}date=YYYY-MM-DD/focus.{ext}`.
    pub fn object_key(&self, window: &ExportWindow) -> String {
        let day = window.from.strftime("%Y-%m-%d");
        let lead = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}/", self.prefix)
        };
        format!("{lead}date={day}/focus.{}", self.format.extension())
    }
}

pub struct FocusDriver {
    tokens: Option<Arc<dyn CloudTokens>>,
    gcp: Mutex<HashMap<[u8; 32], Arc<GcpAuth>>>,
}

impl FocusDriver {
    pub fn new(deps: &DriverDeps) -> Self {
        Self {
            tokens: deps.cloud_tokens.clone(),
            gcp: Mutex::new(HashMap::new()),
        }
    }

    async fn gcp_token(&self, key: &SecretValue) -> Result<SecretValue, DeliveryError> {
        if let Some(tokens) = &self.tokens {
            return tokens.gcp(key, GCS_SCOPE).await.map_err(token_failure);
        }
        let digest: [u8; 32] = Sha256::digest(key.expose().as_bytes()).into();
        let auth = {
            let mut accounts = self.gcp.lock().unwrap_or_else(PoisonError::into_inner);
            match accounts.get(&digest) {
                Some(found) => Arc::clone(found),
                None => {
                    let built = Arc::new(
                        GcpAuth::from_service_account_json(key, &[GCS_SCOPE])
                            .map_err(|_| permanent("token_credentials_refused"))?,
                    );
                    if accounts.len() >= MAX_ACCOUNTS
                        && let Some(evicted) = accounts.keys().next().copied()
                    {
                        accounts.remove(&evicted);
                    }
                    accounts.insert(digest, Arc::clone(&built));
                    built
                }
            }
        };
        auth.token()
            .await
            .map_err(|_| DeliveryError::Retryable { retry_after: None })
    }

    async fn put_s3(
        cx: &DeliveryCx<'_>,
        config: &FocusConfig,
        key: &str,
        body: Vec<u8>,
    ) -> Result<(), DeliveryError> {
        let secrets = &cx.cfg.secrets;
        let access = secrets
            .get("access_key_id")
            .ok_or_else(|| permanent("missing_secret"))?;
        let secret = secrets
            .get("secret_access_key")
            .ok_or_else(|| permanent("missing_secret"))?;
        let region = config.region.clone().unwrap_or_default();
        let signer = AwsAuth::new(AwsAuthConfig {
            region: region.clone(),
            static_keys: Some((access.expose().to_owned(), secret.clone(), None)),
            role_arn: None,
            external_id: None,
        })
        .map_err(|_| permanent("signing_failed"))?;
        let uri = format!(
            "{}/{}/{}",
            config.endpoint.as_str().trim_end_matches('/'),
            config.bucket,
            key
        );
        let digest = hex::encode(Sha256::digest(&body));
        let mut request = Request::builder()
            .method(Method::PUT)
            .uri(uri)
            .header(CONTENT_TYPE, config.format.content_type())
            .header(CONTENT_SHA256, digest)
            .body(Bytes::from(body))
            .map_err(|_| permanent("request_invalid"))?;
        signer
            .sign(&mut request, "s3", &region, SystemTime::from(cx.now))
            .await
            .map_err(|_| permanent("signing_failed"))?;
        outcome(&call(cx, request).await?, cx.now)
    }

    async fn put_gcs(
        &self,
        cx: &DeliveryCx<'_>,
        config: &FocusConfig,
        key: &str,
        body: Vec<u8>,
    ) -> Result<(), DeliveryError> {
        let service_account = cx
            .cfg
            .secrets
            .get("service_account")
            .ok_or_else(|| permanent("missing_secret"))?;
        let token = self.gcp_token(service_account).await?;
        let mut bearer = HeaderValue::from_str(&format!("Bearer {}", token.expose()))
            .map_err(|_| permanent("header_value_invalid"))?;
        bearer.set_sensitive(true);
        let name: String = url::form_urlencoded::byte_serialize(key.as_bytes()).collect();
        let uri = format!(
            "{}/upload/storage/v1/b/{}/o?uploadType=media&name={name}",
            config.endpoint.as_str().trim_end_matches('/'),
            config.bucket
        );
        let request = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header(AUTHORIZATION, bearer)
            .header(CONTENT_TYPE, config.format.content_type())
            .body(Bytes::from(body))
            .map_err(|_| permanent("request_invalid"))?;
        outcome(&call(cx, request).await?, cx.now)
    }

    async fn run(
        &self,
        cx: &DeliveryCx<'_>,
        window: ExportWindow,
        rows: &[ExportRow],
    ) -> Result<ExportReceipt, DeliveryError> {
        let config = FocusConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        let focus =
            rows_of(rows, &config.billing_currency).map_err(|_| DeliveryError::PermanentBatch {
                reason: "malformed_rows",
            })?;
        let body = match config.format {
            Format::Csv => to_csv(&focus),
            Format::Parquet => to_parquet(&focus).map_err(|_| permanent("encoding_failed"))?,
        };
        let key = config.object_key(&window);
        match config.store {
            Store::S3 => Self::put_s3(cx, &config, &key, body).await?,
            Store::Gcs => self.put_gcs(cx, &config, &key, body).await?,
        }
        Ok(ExportReceipt {
            rows: u64::try_from(focus.len()).unwrap_or(u64::MAX),
            remote_ref: Some(key),
        })
    }
}

fn token_failure(error: TokenError) -> DeliveryError {
    match error {
        TokenError::Refused => permanent("token_credentials_refused"),
        TokenError::Unavailable => DeliveryError::Retryable { retry_after: None },
    }
}

impl ExportDriver for FocusDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Focus
    }

    fn export<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        window: ExportWindow,
        rows: &'a [ExportRow],
    ) -> BoxFuture<'a, Result<ExportReceipt, DeliveryError>> {
        Box::pin(self.run(cx, window, rows))
    }
}
