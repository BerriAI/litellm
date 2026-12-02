//! The Google Cloud Storage backend over the XML API (`PUT`, `GET`, `DELETE` of
//! `<endpoint>/<bucket>/<object>`, `GET <endpoint>/<bucket>?prefix=` to list), authorized with a
//! bearer token from the GCP credential chain.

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

use crate::object::{
    AccessToken, Backend, ListPage, MetaNames, ObjectCache, ObjectLimits, credential_error,
    elements, first_element, listing_text, query_encode,
};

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
        limits: ObjectLimits,
    ) -> GcsCacheStore {
        ObjectCache::with_backend(GcsBackend { cfg, tokens }, egress, clock, limits)
    }
}

impl GcsBackend {
    fn base(&self) -> String {
        format!(
            "{}/{}",
            self.cfg.endpoint.origin().ascii_serialization(),
            self.cfg.bucket
        )
    }

    async fn authorized(
        &self,
        method: Method,
        uri: String,
        headers: Vec<(HeaderName, String)>,
        body: Bytes,
    ) -> Result<Request<Bytes>, CacheError> {
        let token = self
            .tokens
            .token()
            .await
            .map_err(|error| credential_error(&error))?;
        let mut bearer = HeaderValue::from_str(&format!("Bearer {}", token.expose()))
            .map_err(|_| CacheError::Backend("the token is not a header value".to_owned()))?;
        bearer.set_sensitive(true);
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
    }
}

impl Backend for GcsBackend {
    fn meta(&self) -> MetaNames {
        MetaNames {
            stored_at_ms: STORED_AT_MS,
            ttl_s: TTL_S,
        }
    }

    fn list<'a>(
        &'a self,
        prefix: &'a str,
        marker: Option<&'a str>,
        page_size: usize,
    ) -> BoxFuture<'a, Result<Request<Bytes>, CacheError>> {
        let mut query = format!("max-keys={page_size}&prefix={}", query_encode(prefix));
        if let Some(marker) = marker {
            query.push_str(&format!("&marker={}", query_encode(marker)));
        }
        let uri = format!("{}?{query}", self.base());
        Box::pin(self.authorized(Method::GET, uri, Vec::new(), Bytes::new()))
    }

    fn parse_page(&self, body: &[u8]) -> Result<ListPage, CacheError> {
        let text = listing_text(body)?;
        let truncated = first_element(text, "IsTruncated").as_deref() == Some("true");
        let next =
            first_element(text, "NextMarker").filter(|marker| truncated && !marker.is_empty());
        if truncated && next.is_none() {
            return Err(CacheError::Corrupt);
        }
        Ok(ListPage {
            names: elements(text, "Key"),
            next,
        })
    }

    fn request<'a>(
        &'a self,
        method: Method,
        name: &'a str,
        headers: Vec<(HeaderName, String)>,
        body: Bytes,
    ) -> BoxFuture<'a, Result<Request<Bytes>, CacheError>> {
        let uri = format!("{}/{name}", self.base());
        Box::pin(self.authorized(method, uri, headers, body))
    }
}
