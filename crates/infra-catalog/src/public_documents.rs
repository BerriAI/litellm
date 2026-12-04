//! The remote documents behind the public catalog (design §8.23.17): the docs RSS feed and the
//! auto-router preset catalog. Each source is one configured URL fetched through the outbound URL
//! policy (public addresses only), with a time and a size bound; whoever calls it decides what a
//! failure falls back to.

use std::time::Duration;

use bytes::Bytes;
use litellm_infra_http::{HttpClients, OutboundClient, PoolKey, TlsProfile, UrlPolicy};
use litellm_ports::admin::{RemoteDocument, RemoteDocumentError};
use url::Url;

const POOL_PURPOSE: &str = "public_catalog";

/// [`RemoteDocument`] over one URL.
#[derive(Debug, Clone)]
pub struct HttpDocument {
    client: OutboundClient,
    url: Url,
    timeout: Duration,
    max_bytes: usize,
}

impl HttpDocument {
    /// A source of `url`, which must be `https` without userinfo; only public addresses are
    /// reachable.
    pub fn new(
        http: &HttpClients,
        url: Url,
        timeout: Duration,
        max_bytes: usize,
    ) -> Result<HttpDocument, RemoteDocumentError> {
        if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some() {
            return Err(RemoteDocumentError(
                "the url must be https without userinfo".to_owned(),
            ));
        }
        let origin = PoolKey::origin_of(&url).ok_or_else(|| {
            RemoteDocumentError("the url must have a host and a known port".to_owned())
        })?;
        let key = PoolKey {
            purpose: POOL_PURPOSE.to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: None,
        };
        let client = http
            .client(key, UrlPolicy::public_only())
            .map_err(|e| RemoteDocumentError(e.to_string()))?;
        Ok(HttpDocument {
            client,
            url,
            timeout,
            max_bytes,
        })
    }

    async fn attempt(&self) -> Result<Bytes, RemoteDocumentError> {
        let request = http::Request::get(self.url.as_str())
            .body(Bytes::new())
            .map_err(|e| RemoteDocumentError(e.to_string()))?;
        let response = self
            .client
            .send(request)
            .await
            .map_err(|e| RemoteDocumentError(e.to_string()))?;
        if !response.status.is_success() {
            return Err(RemoteDocumentError(format!(
                "status {}",
                response.status.as_u16()
            )));
        }
        response
            .bytes_limited(self.max_bytes)
            .await
            .map_err(|e| RemoteDocumentError(e.to_string()))
    }
}

impl RemoteDocument for HttpDocument {
    async fn fetch(&self) -> Result<Vec<u8>, RemoteDocumentError> {
        tokio::time::timeout(self.timeout, self.attempt())
            .await
            .map_err(|_| RemoteDocumentError("request timed out".to_owned()))?
            .map(|bytes| bytes.to_vec())
    }
}
