//! The Azure Blob backend (`PUT` of a block blob, `GET`, `DELETE` of
//! `<endpoint>/<container>/<blob>`), authorized with a bearer token from the Azure credential
//! chain.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use http::{HeaderName, HeaderValue, Method, Request};
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::azure::AzureAuth;
use litellm_ports::cache::CacheError;
use litellm_ports::clock::Clock;
use litellm_ports::egress::Egress;
use litellm_util::secret::SecretValue;
use url::Url;

use crate::object::{AccessToken, Backend, MetaNames, ObjectCache, credential_error};

const STORED_AT_MS: HeaderName = HeaderName::from_static("x-ms-meta-storedatms");
const TTL_S: HeaderName = HeaderName::from_static("x-ms-meta-ttls");
const VERSION: HeaderName = HeaderName::from_static("x-ms-version");
const BLOB_TYPE: HeaderName = HeaderName::from_static("x-ms-blob-type");
/// The storage REST version that accepts bearer tokens.
const API_VERSION: &str = "2021-08-06";

/// The scope the chain's token is requested with.
pub const AZURE_STORAGE_SCOPE: &str = "https://storage.azure.com/.default";

/// Where the container is: the account endpoint (an origin, no path) and the container, both from
/// the bootstrap configuration.
#[derive(Clone)]
pub struct AzureBlobConfig {
    pub endpoint: Url,
    pub container: String,
}

/// The storage token of an Azure credential chain.
pub struct AzureStorageToken(pub Arc<AzureAuth>);

impl AccessToken for AzureStorageToken {
    fn token(&self) -> BoxFuture<'_, Result<SecretValue, CloudAuthError>> {
        Box::pin(async move { self.0.token(AZURE_STORAGE_SCOPE).await })
    }
}

pub struct AzureBlobBackend {
    cfg: AzureBlobConfig,
    tokens: Arc<dyn AccessToken>,
}

/// [`litellm_ports::cache::CacheStore`] on Azure Blob storage.
pub type AzureBlobCacheStore = ObjectCache<AzureBlobBackend>;

impl AzureBlobCacheStore {
    pub fn new(
        cfg: AzureBlobConfig,
        tokens: Arc<dyn AccessToken>,
        egress: Arc<dyn Egress>,
        clock: Arc<dyn Clock>,
        max_object_bytes: usize,
    ) -> AzureBlobCacheStore {
        ObjectCache::with_backend(
            AzureBlobBackend { cfg, tokens },
            egress,
            clock,
            max_object_bytes,
        )
    }
}

impl Backend for AzureBlobBackend {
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
                self.cfg.container
            );
            let put = method == Method::PUT;
            let mut builder = Request::builder()
                .method(method)
                .uri(uri)
                .header(AUTHORIZATION, bearer)
                .header(VERSION, API_VERSION);
            if put {
                builder = builder.header(BLOB_TYPE, "BlockBlob");
            }
            for (name, value) in headers {
                builder = builder.header(name, value);
            }
            builder
                .body(body)
                .map_err(|_| CacheError::Backend("the request is not valid".to_owned()))
        })
    }
}
