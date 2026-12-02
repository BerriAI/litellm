//! What the three object stores share: the object name, the metadata that carries the lifetime,
//! the classification of answers and the `CacheStore` behavior itself. A backend only builds
//! (and signs) the request.

use std::num::NonZeroU32;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::CONTENT_TYPE;
use http::{HeaderMap, HeaderName, Method, Request};
use litellm_domain::ids::TeamId;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_ports::cache::{CacheEntry, CacheError, CacheKey, CacheStore};
use litellm_ports::cache_admin::{KeyDelete, TeamFlush};
use litellm_ports::clock::Clock;
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_util::secret::SecretValue;

const OCTET_STREAM: &str = "application/octet-stream";

/// A bearer token source (GCS and Azure); the production implementations are the cloud
/// credential chains of `infra-cloud-auth`.
pub trait AccessToken: Send + Sync {
    fn token(&self) -> BoxFuture<'_, Result<SecretValue, CloudAuthError>>;
}

/// The names of the two metadata headers of a backend.
#[derive(Debug, Clone, Copy)]
pub struct MetaNames {
    pub stored_at_ms: HeaderName,
    pub ttl_s: HeaderName,
}

/// One page of a listing: the object names and the token of the next page, `None` at the end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListPage {
    pub names: Vec<String>,
    pub next: Option<String>,
}

/// What bounds a team flush and the size of an object; all of it comes from the bootstrap
/// configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectLimits {
    /// The largest payload stored.
    pub max_object_bytes: usize,
    /// Names asked of one listing request.
    pub flush_page_size: usize,
    /// Listing pages one flush walks before it stops with an error to be repeated.
    pub flush_max_pages: usize,
    /// Deletes in flight at once.
    pub flush_concurrency: usize,
}

/// Builds and signs the request of one operation on the object `name`. `headers` carries the
/// metadata and content type of a put; the body is empty for a get and a delete.
pub trait Backend: Send + Sync {
    fn meta(&self) -> MetaNames;

    /// The request that lists the objects whose name starts with `prefix`, from `marker` on.
    fn list<'a>(
        &'a self,
        prefix: &'a str,
        marker: Option<&'a str>,
        page_size: usize,
    ) -> BoxFuture<'a, Result<Request<Bytes>, CacheError>>;

    /// The names and the next token of a listing answer.
    fn parse_page(&self, body: &[u8]) -> Result<ListPage, CacheError>;

    fn request<'a>(
        &'a self,
        method: Method,
        name: &'a str,
        headers: Vec<(HeaderName, String)>,
        body: Bytes,
    ) -> BoxFuture<'a, Result<Request<Bytes>, CacheError>>;
}

/// `CacheStore` over one object store backend.
pub struct ObjectCache<B> {
    backend: B,
    egress: Arc<dyn Egress>,
    clock: Arc<dyn Clock>,
    limits: ObjectLimits,
}

impl<B> std::fmt::Debug for ObjectCache<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectCache")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> ObjectCache<B> {
    pub(crate) fn with_backend(
        backend: B,
        egress: Arc<dyn Egress>,
        clock: Arc<dyn Clock>,
        limits: ObjectLimits,
    ) -> ObjectCache<B> {
        ObjectCache {
            backend,
            egress,
            clock,
            limits,
        }
    }

    async fn send(
        &self,
        method: Method,
        name: &str,
        headers: Vec<(HeaderName, String)>,
        body: Bytes,
    ) -> Result<EgressResponse, CacheError> {
        let request = self.backend.request(method, name, headers, body).await?;
        self.egress.send(request).await.map_err(egress_error)
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.clock.now().as_millisecond()).unwrap_or(0)
    }

    async fn delete_named(&self, name: &str) -> Result<(), CacheError> {
        let answer = self
            .send(Method::DELETE, name, Vec::new(), Bytes::new())
            .await?;
        match answer.status {
            404 => Ok(()),
            _ => status_result(&answer),
        }
    }

    async fn delete_named_key(&self, k: &CacheKey) -> Result<(), CacheError> {
        self.delete_named(&object_name(k)).await
    }

    async fn read(&self, k: &CacheKey) -> Result<Option<CacheEntry>, CacheError> {
        let name = object_name(k);
        let answer = self
            .send(Method::GET, &name, Vec::new(), Bytes::new())
            .await?;
        if answer.status == 404 {
            return Ok(None);
        }
        status_result(&answer)?;
        let (stored_at_ms, ttl_s) = metadata(&answer.headers, &self.backend.meta())?;
        let Some(left) = remaining(stored_at_ms, ttl_s, self.now_ms()) else {
            if let Err(error) = self.delete_named(&name).await {
                tracing::warn!(%error, "expired cache object not deleted");
            }
            return Ok(None);
        };
        Ok(Some(CacheEntry {
            payload: answer.body,
            stored_at_ms,
            ttl_s: left,
        }))
    }

    async fn write(&self, k: &CacheKey, e: CacheEntry) -> Result<(), CacheError> {
        if e.payload.len() > self.limits.max_object_bytes {
            return Err(CacheError::Backend(format!(
                "payload of {} bytes exceeds the object cap of {} bytes",
                e.payload.len(),
                self.limits.max_object_bytes
            )));
        }
        let meta = self.backend.meta();
        let headers = vec![
            (CONTENT_TYPE, OCTET_STREAM.to_owned()),
            (meta.stored_at_ms, e.stored_at_ms.to_string()),
            (meta.ttl_s, e.ttl_s.get().to_string()),
        ];
        let answer = self
            .send(Method::PUT, &object_name(k), headers, e.payload)
            .await?;
        status_result(&answer)
    }
}

impl<B: Backend> CacheStore for ObjectCache<B> {
    async fn get(&self, k: &CacheKey) -> Result<Option<CacheEntry>, CacheError> {
        self.read(k).await
    }

    async fn put(&self, k: &CacheKey, e: CacheEntry) -> Result<(), CacheError> {
        self.write(k, e).await
    }

    async fn delete(&self, k: &CacheKey) -> Result<(), CacheError> {
        self.delete_named(&object_name(k)).await
    }
}

/// `cache/<team>/<digest hex>`: only a team id and hex digits.
pub(crate) fn object_name(k: &CacheKey) -> String {
    format!("cache/{}/{}", k.team, k.digest_hex())
}

fn metadata(headers: &HeaderMap, names: &MetaNames) -> Result<(u64, NonZeroU32), CacheError> {
    let number = |name: &HeaderName| -> Option<u64> {
        headers.get(name)?.to_str().ok()?.trim().parse().ok()
    };
    let stored_at_ms = number(&names.stored_at_ms).ok_or(CacheError::Corrupt)?;
    let ttl_s = number(&names.ttl_s)
        .and_then(|ttl| u32::try_from(ttl).ok())
        .and_then(NonZeroU32::new)
        .ok_or(CacheError::Corrupt)?;
    Ok((stored_at_ms, ttl_s))
}

/// The whole seconds still left of a `ttl_s` lifetime that began at `stored_at_ms`, rounded up;
/// `None` once it has run out.
fn remaining(stored_at_ms: u64, ttl_s: NonZeroU32, now_ms: u64) -> Option<NonZeroU32> {
    let expires_ms = stored_at_ms.saturating_add(u64::from(ttl_s.get()) * 1000);
    let left_ms = expires_ms.checked_sub(now_ms).filter(|left| *left > 0)?;
    let left_s = u32::try_from(left_ms.div_ceil(1000)).ok()?;
    NonZeroU32::new(left_s.min(ttl_s.get()))
}

fn egress_error(error: EgressError) -> CacheError {
    match error {
        EgressError::Connect | EgressError::Timeout | EgressError::Tls => CacheError::Unavailable,
        EgressError::Policy => CacheError::Backend("the endpoint is refused by policy".to_owned()),
        EgressError::TooLarge => CacheError::Backend("the answer is too large".to_owned()),
    }
}

/// Success is a 2xx status. A busy or failing store is unavailable, a refusal of the credentials
/// is named as such, anything else is a rejection. The body takes no part.
fn status_result(answer: &EgressResponse) -> Result<(), CacheError> {
    match answer.status {
        200..=299 => Ok(()),
        408 | 429 | 500..=599 => Err(CacheError::Unavailable),
        401 | 403 => Err(CacheError::Backend(
            "the object store refused the credentials".to_owned(),
        )),
        status => Err(CacheError::Backend(format!(
            "the object store answered status {status}"
        ))),
    }
}

/// A credential failure as a cache error; the cloud error text carries no secret.
pub(crate) fn credential_error(error: &CloudAuthError) -> CacheError {
    tracing::warn!(%error, "object cache credentials unavailable");
    CacheError::Backend("the object store credentials are unavailable".to_owned())
}

/// The sha256 of `body` as lowercase hex.
pub(crate) fn sha256_hex(body: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(body))
}

impl<B: Backend> ObjectCache<B> {
    /// Deletes `names` with at most `flush_concurrency` requests in flight; the first failure is
    /// returned after the batch has finished.
    async fn delete_all(&self, names: &[String]) -> Result<(), CacheError> {
        for batch in names.chunks(self.limits.flush_concurrency.max(1)) {
            let results =
                futures_util::future::join_all(batch.iter().map(|name| self.delete_named(name)))
                    .await;
            if let Some(error) = results.into_iter().find_map(Result::err) {
                return Err(error);
            }
        }
        Ok(())
    }

    async fn flush(&self, team: TeamId) -> Result<u64, CacheError> {
        let prefix = format!("cache/{team}/");
        let mut marker: Option<String> = None;
        let mut removed = 0_u64;
        for _ in 0..self.limits.flush_max_pages {
            let request = self
                .backend
                .list(&prefix, marker.as_deref(), self.limits.flush_page_size)
                .await?;
            let answer = self.egress.send(request).await.map_err(egress_error)?;
            status_result(&answer)?;
            let page = self.backend.parse_page(&answer.body)?;
            if page.names.iter().any(|name| !name.starts_with(&prefix)) {
                tracing::error!(%team, "an object listing answered a name outside the team prefix");
                return Err(CacheError::Corrupt);
            }
            self.delete_all(&page.names).await?;
            removed += u64::try_from(page.names.len()).unwrap_or(u64::MAX);
            match page.next {
                Some(next) => marker = Some(next),
                None => return Ok(removed),
            }
        }
        Err(CacheError::Backend(
            "the team flush stopped at its page bound, repeat it".to_owned(),
        ))
    }
}

impl<B: Backend> KeyDelete for ObjectCache<B> {
    fn delete_key<'a>(&'a self, k: &'a CacheKey) -> BoxFuture<'a, Result<(), CacheError>> {
        Box::pin(self.delete_named_key(k))
    }
}

impl<B: Backend> TeamFlush for ObjectCache<B> {
    fn flush_team<'a>(&'a self, team: TeamId) -> BoxFuture<'a, Result<u64, CacheError>> {
        Box::pin(self.flush(team))
    }
}

/// The text between the first `<tag>` and its `</tag>` at or after `from`, and where it ended.
fn element(text: &str, tag: &str, from: usize) -> Option<(String, usize)> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.get(from..)?.find(&open)? + from + open.len();
    let end = text.get(start..)?.find(&close)? + start;
    Some((text.get(start..end)?.to_owned(), end + close.len()))
}

/// Every `<tag>` text of `text`, in order.
pub(crate) fn elements(text: &str, tag: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut at = 0;
    while let Some((value, end)) = element(text, tag, at) {
        found.push(value);
        at = end;
    }
    found
}

/// The first `<tag>` text of `text`.
pub(crate) fn first_element(text: &str, tag: &str) -> Option<String> {
    element(text, tag, 0).map(|(value, _)| value)
}

/// `value` percent-encoded for a query string: only unreserved characters stay.
pub(crate) fn query_encode(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                char::from(byte).to_string()
            }
            other => format!("%{other:02X}"),
        })
        .collect()
}

/// The listing answer as text; a body that is not UTF-8 is not a listing.
pub(crate) fn listing_text(body: &[u8]) -> Result<&str, CacheError> {
    std::str::from_utf8(body).map_err(|_| CacheError::Corrupt)
}
