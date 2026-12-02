//! The Google Cloud Storage backend over the XML API (`PUT`, `GET`, `DELETE` of
//! `<endpoint>/<bucket>/<object>`), authorized with a bearer token from the GCP credential chain.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use http::{HeaderName, HeaderValue, Method, Request};
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::gcp::GcpAuth;
use litellm_ports::cache::CacheError;
use litellm_ports::clock::Clock;
use litellm_ports::egress::Egress;
use litellm_util::secret::SecretValue;
use url::Url;

use crate::object::{AccessToken, Backend, MetaNames, ObjectCache, credential_error};

const STORED_AT_MS: HeaderName = HeaderName::from_static("x-goog-meta-stored-at-ms");
const TTL_S: HeaderName = HeaderName::from_static("x-goog-meta-ttl-s");

/// The OAuth scope the chain's token is requested with.
pub const GCS_SCOPE: &str = "https://www.googleapis.com/auth/devstorage.read_write";

/// Where the bucket is: the storage endpoint (an origin, no path) and the bucket, both from the
/// bootstrap configuration.
#[derive(Clone)]
pub struct GcsConfig {
    pub endpoint: Url,
    pub bucket: String,
}

impl AccessToken for GcpAuth {
    fn token(&self) -> BoxFuture<'_, Result<SecretValue, CloudAuthError>> {
        Box::pin(GcpAuth::token(self))
    }
}

pub struct GcsBackend {
    cfg: GcsConfig,
    tokens: Arc<dyn AccessToken>,
}

/// [`litellm_ports::cache::CacheStore`] on Google Cloud Storage.
pub type GcsCacheStore = ObjectCache<GcsBackend>;

impl GcsCacheStore {
    pub fn new(
        cfg: GcsConfig,
        tokens: Arc<dyn AccessToken>,
        egress: Arc<dyn Egress>,
        clock: Arc<dyn Clock>,
        max_object_bytes: usize,
    ) -> GcsCacheStore {
        ObjectCache::with_backend(GcsBackend { cfg, tokens }, egress, clock, max_object_bytes)
    }
}

impl Backend for GcsBackend {
    fn meta(&self) -> MetaNames {
        MetaNames {
            stored_at_ms: STORED_AT_MS,
            ttl_s: TTL_S,
        }
    }

    fn request<'a>(
        &'a self,
        method: Method,
        name: &'a str,
        headers: Vec<(HeaderName, String)>,
        body: Bytes,
    ) -> BoxFuture<'a, Result<Request<Bytes>, CacheError>> {
        Box::pin(async move {
            let token = self
                .tokens
                .token()
                .await
                .map_err(|error| credential_error(&error))?;
            let mut bearer = HeaderValue::from_str(&format!("Bearer {}", token.expose()))
                .map_err(|_| CacheError::Backend("the token is not a header value".to_owned()))?;
            bearer.set_sensitive(true);
            let uri = format!(
                "{}/{}/{name}",
                self.cfg.endpoint.origin().ascii_serialization(),
                self.cfg.bucket
            );
            let mut builder = Request::builder()
                .method(method)
                .uri(uri)
                .header(AUTHORIZATION, bearer);
            for (name, value) in headers {
                builder = builder.header(name, value);
            }
            builder
                .body(body)
                .map_err(|_| CacheError::Backend("the request is not valid".to_owned()))
        })
    }
}
