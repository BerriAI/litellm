//! Remote price catalog source: one pinned URL fetched through the outbound policy, with bounded
//! retries and optional digest and commit pinning (design §8.8).

use std::time::Duration;

use bytes::Bytes;
use ipnet::IpNet;
use litellm_domain::cost::catalog::content_sha256;
use litellm_infra_http::{HttpClients, HttpError, OutboundClient, PoolKey, TlsProfile, UrlPolicy};
use litellm_ports::catalog::{CatalogSource, CatalogSourceError, FetchedCatalog};
use rand::Rng;
use url::Url;

/// Upstream's price catalog; refreshing is off by default and a URL must be configured
/// explicitly (design §8.8).
pub const DEFAULT_CATALOG_URL: &str =
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json";

const PINNED_HOST: &str = "raw.githubusercontent.com";
const COMMIT_HEX_LEN: usize = 40;
const SHA256_HEX_LEN: usize = 64;
const POOL_PURPOSE: &str = "catalog_refresh";

/// Retry and timeout parameters; the defaults are those of the reference implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetryPolicy {
    /// Attempts in total, the first one included.
    pub max_attempts: u32,
    /// Limit of one attempt (request and body).
    pub timeout: Duration,
    /// Before retry `n` the wait is `min(base^n + jitter, max_wait)` seconds.
    pub backoff_base_seconds: f64,
    pub max_wait: Duration,
    pub jitter_min_seconds: f64,
    pub jitter_max_seconds: f64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            timeout: Duration::from_secs(5),
            backoff_base_seconds: 2.0,
            max_wait: Duration::from_secs(30),
            jitter_min_seconds: 0.0,
            jitter_max_seconds: 1.0,
        }
    }
}

impl RetryPolicy {
    fn validate(&self) -> Result<(), CatalogSourceError> {
        let finite_non_negative = |v: f64| v.is_finite() && v >= 0.0;
        if self.max_attempts == 0 {
            return Err(config("max_attempts must be at least 1"));
        }
        if self.timeout.is_zero() {
            return Err(config("timeout must be positive"));
        }
        if !finite_non_negative(self.backoff_base_seconds) {
            return Err(config(
                "backoff_base_seconds must be finite and not negative",
            ));
        }
        if !finite_non_negative(self.jitter_min_seconds)
            || !finite_non_negative(self.jitter_max_seconds)
            || self.jitter_min_seconds > self.jitter_max_seconds
        {
            return Err(config(
                "jitter bounds must be finite, not negative and ordered",
            ));
        }
        Ok(())
    }

    /// Wait before retry number `retry` (1-based).
    fn wait_before(&self, retry: u32) -> Duration {
        let jitter = if self.jitter_max_seconds > self.jitter_min_seconds {
            rand::thread_rng().gen_range(self.jitter_min_seconds..self.jitter_max_seconds)
        } else {
            self.jitter_min_seconds
        };
        let seconds = self
            .backoff_base_seconds
            .powi(i32::try_from(retry).unwrap_or(i32::MAX))
            + jitter;
        Duration::try_from_secs_f64(seconds).map_or(self.max_wait, |wait| wait.min(self.max_wait))
    }
}

/// Where and how a remote catalog is fetched.
#[derive(Debug, Clone)]
pub struct RefreshSourceConfig {
    pub url: Url,
    /// Lower-case or upper-case hex sha256 the fetched bytes must have.
    pub expected_sha256: Option<String>,
    /// 40-hex commit; when set the URL must be a `raw.githubusercontent.com` URL of that commit.
    pub pinned_commit: Option<String>,
    /// Internal networks the source may be fetched from (empty: public addresses only).
    pub allow_private: Vec<IpNet>,
    pub max_bytes: usize,
    pub retry: RetryPolicy,
}

/// [`CatalogSource`] fetching one URL through [`HttpClients`].
#[derive(Debug, Clone)]
pub struct RemoteCatalogSource {
    client: OutboundClient,
    url: Url,
    expected_sha256: Option<String>,
    max_bytes: usize,
    retry: RetryPolicy,
}

impl RemoteCatalogSource {
    /// Validates the configuration (retry bounds, digest format, commit pin) and builds the
    /// pooled client.
    pub fn new(http: &HttpClients, cfg: RefreshSourceConfig) -> Result<Self, CatalogSourceError> {
        cfg.retry.validate()?;
        if cfg.max_bytes == 0 {
            return Err(config("max_bytes must be positive"));
        }
        // The URL is persisted as the version's source: it must not carry secrets.
        if cfg.url.query().is_some()
            || cfg.url.fragment().is_some()
            || !cfg.url.username().is_empty()
            || cfg.url.password().is_some()
        {
            return Err(config(
                "catalog url must not have a query, fragment or userinfo",
            ));
        }
        let expected_sha256 = cfg
            .expected_sha256
            .as_deref()
            .map(normalize_sha256)
            .transpose()?;
        if let Some(commit) = &cfg.pinned_commit {
            check_pinned(&cfg.url, commit)?;
        }
        let origin = PoolKey::origin_of(&cfg.url)
            .ok_or_else(|| config("catalog url must have a host and a known port"))?;
        let key = PoolKey {
            purpose: POOL_PURPOSE.to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: None,
        };
        let client = http
            .client(key, UrlPolicy::with_allowed(cfg.allow_private))
            .map_err(|e| CatalogSourceError::Http(e.to_string()))?;
        Ok(Self {
            client,
            url: cfg.url,
            expected_sha256,
            max_bytes: cfg.max_bytes,
            retry: cfg.retry,
        })
    }

    async fn attempt(&self) -> Result<Bytes, Attempt> {
        let request = http::Request::get(self.url.as_str())
            .body(Bytes::new())
            .map_err(|e| Attempt::Permanent(CatalogSourceError::Http(e.to_string())))?;
        let response = self.client.send(request).await.map_err(Attempt::from)?;
        let status = response.status;
        if !status.is_success() {
            return Err(Attempt::for_status(status.as_u16()));
        }
        response
            .bytes_limited(self.max_bytes)
            .await
            .map_err(Attempt::from)
    }

    async fn attempt_within_timeout(&self) -> Result<Bytes, Attempt> {
        tokio::time::timeout(self.retry.timeout, self.attempt())
            .await
            .unwrap_or_else(|_| Err(Attempt::Transient(timeout_error())))
    }
}

impl CatalogSource for RemoteCatalogSource {
    async fn fetch(&self) -> Result<FetchedCatalog, CatalogSourceError> {
        let mut retry = 0;
        let bytes = loop {
            match self.attempt_within_timeout().await {
                Ok(bytes) => break bytes,
                Err(Attempt::Transient(_)) if retry + 1 < self.retry.max_attempts => {
                    retry += 1;
                    tokio::time::sleep(self.retry.wait_before(retry)).await;
                }
                Err(Attempt::Transient(error) | Attempt::Permanent(error)) => return Err(error),
            }
        };
        if let Some(expected) = &self.expected_sha256 {
            let actual = content_sha256(&bytes);
            if &actual != expected {
                return Err(CatalogSourceError::ChecksumMismatch {
                    expected: expected.clone(),
                    actual,
                });
            }
        }
        Ok(FetchedCatalog {
            bytes,
            url: self.url.to_string(),
        })
    }
}

/// Outcome class of one failed attempt: only transient failures are retried.
enum Attempt {
    Transient(CatalogSourceError),
    Permanent(CatalogSourceError),
}

impl Attempt {
    fn for_status(code: u16) -> Self {
        let error = CatalogSourceError::Status(code);
        if code >= 500 || code == 408 || code == 429 {
            Self::Transient(error)
        } else {
            Self::Permanent(error)
        }
    }
}

impl From<HttpError> for Attempt {
    fn from(error: HttpError) -> Self {
        match error {
            HttpError::BodyTooLarge { .. } => Self::Permanent(CatalogSourceError::TooLarge),
            HttpError::Timeout => Self::Transient(timeout_error()),
            HttpError::Connect(_) | HttpError::Transport(_) => {
                Self::Transient(CatalogSourceError::Http(error.to_string()))
            }
            HttpError::Policy(_)
            | HttpError::OriginMismatch { .. }
            | HttpError::Tls(_)
            | HttpError::Build(_)
            | HttpError::Request(_) => Self::Permanent(CatalogSourceError::Http(error.to_string())),
        }
    }
}

fn timeout_error() -> CatalogSourceError {
    CatalogSourceError::Http("request timed out".to_owned())
}

fn config(reason: &str) -> CatalogSourceError {
    CatalogSourceError::Config(reason.to_owned())
}

fn is_lower_hex(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn normalize_sha256(text: &str) -> Result<String, CatalogSourceError> {
    let lower = text.to_ascii_lowercase();
    if is_lower_hex(&lower, SHA256_HEX_LEN) {
        Ok(lower)
    } else {
        Err(config("expected_sha256 must be 64 hex digits"))
    }
}

/// `https://raw.githubusercontent.com/<owner>/<repo>/<commit>/<path>` with `commit` equal to
/// the configured pin.
fn check_pinned(url: &Url, commit: &str) -> Result<(), CatalogSourceError> {
    if !is_lower_hex(commit, COMMIT_HEX_LEN) {
        return Err(config("pinned_commit must be 40 lower-case hex digits"));
    }
    let segments: Vec<&str> = url
        .path_segments()
        .map(Iterator::collect)
        .unwrap_or_default();
    let well_formed = url.scheme() == "https"
        && url.host_str() == Some(PINNED_HOST)
        && url.port().is_none()
        && matches!(segments.as_slice(), [owner, repo, _, path, ..] if ![owner, repo, path].iter().any(|s| s.is_empty()));
    if !well_formed {
        return Err(config(
            "pinned_commit requires an https://raw.githubusercontent.com/<owner>/<repo>/<commit>/<path> url",
        ));
    }
    if segments.get(2) != Some(&commit) {
        return Err(config("the commit in the url differs from pinned_commit"));
    }
    Ok(())
}
