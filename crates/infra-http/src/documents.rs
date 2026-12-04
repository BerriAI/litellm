//! Fetching a document a client names by address (OCR, design §8.18.2): the gateway reads it
//! through the outbound URL policy, so that the upstream, which carries the gateway's
//! credentials, only ever receives the bytes.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::CONTENT_TYPE;
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope, FetchedDocument};
use url::Url;

use crate::client::{HttpClients, PoolKey, TlsProfile};
use crate::error::HttpError;
use crate::policy::UrlPolicy;

const PURPOSE: &str = "document_fetch";

/// Fetches documents under the policy of the request's scope: an organization's is always public-only,
/// the platform's is the configured one. The address and every address its host resolves to must
/// pass it, a redirect is an answer and not followed, and the read stops at the byte limit.
pub struct HttpDocumentFetcher {
    clients: Arc<HttpClients>,
    platform: UrlPolicy,
    org: UrlPolicy,
}

impl HttpDocumentFetcher {
    pub fn new(clients: Arc<HttpClients>, policy: UrlPolicy) -> HttpDocumentFetcher {
        HttpDocumentFetcher {
            clients,
            platform: policy,
            org: UrlPolicy::public_only(),
        }
    }
}

fn refusal(error: &HttpError) -> FetchError {
    match error {
        HttpError::Policy(_) => FetchError::Refused,
        HttpError::BodyTooLarge { .. } => FetchError::TooLarge,
        _ => FetchError::Failed,
    }
}

impl DocumentFetcher for HttpDocumentFetcher {
    fn fetch<'a>(
        &'a self,
        scope: FetchScope,
        url: &'a Url,
        max_bytes: u64,
    ) -> BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        Box::pin(async move {
            let policy = match scope {
                FetchScope::Org(_) | FetchScope::Anonymous => &self.org,
                FetchScope::Platform => &self.platform,
            };
            policy.check_url(url).map_err(|_| FetchError::Refused)?;
            let origin = PoolKey::origin_of(url).ok_or(FetchError::Refused)?;
            let client = self
                .clients
                .client(
                    PoolKey {
                        purpose: PURPOSE.to_owned(),
                        origin,
                        tls: TlsProfile::Default,
                        credential: None,
                    },
                    policy.clone(),
                )
                .map_err(|error| refusal(&error))?;
            let request = http::Request::builder()
                .method(http::Method::GET)
                .uri(url.as_str())
                .body(Bytes::new())
                .map_err(|_| FetchError::Failed)?;
            let response = client
                .send(request)
                .await
                .map_err(|error| refusal(&error))?;
            if !response.status.is_success() {
                return Err(FetchError::Failed);
            }
            let content_type = response
                .headers
                .get(CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let limit = usize::try_from(max_bytes).unwrap_or(usize::MAX);
            let data = response
                .bytes_limited(limit)
                .await
                .map_err(|error| refusal(&error))?;
            Ok(FetchedDocument { content_type, data })
        })
    }
}
