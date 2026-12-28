use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use backon::Retryable;
use litellm_auth_gcp::GcpTokenSource;
use litellm_error::Report;
use litellm_http::Client;
use url::Url;

use crate::attempt::{self, Cause, Fetched, Rejected};
use crate::{Location, RetryPolicy};

const UNPARSEABLE_URL: &str = "<unparseable URL>";

/// How an `s3://` fetch reaches S3
#[derive(Clone, Debug)]
pub enum S3Access {
    /// What an AWS SDK finds in the environment and shared config files, loaded on each `s3://` attempt, with
    /// `region` winning over the region it finds
    Environment { region: Option<String> },
    /// A config the caller built with its region, endpoint and credentials
    Config(Box<litellm_s3::sdk::Config>),
}

#[derive(Clone)]
pub enum GcsAccess {
    Environment,
    Config {
        endpoint: String,
        token_source: Arc<dyn GcpTokenSource>,
    },
}

/// How each scheme reaches its store
#[derive(Clone)]
pub struct Access {
    pub s3: S3Access,
    pub gcs: GcsAccess,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failed {
    pub reason: String,
    /// Another attempt could succeed. Only the attempt limit ended the fetch
    pub retryable: bool,
    pub retry_after: Option<Duration>,
}

/// Where a cost map document comes from
pub trait Source {
    fn fetch(&self) -> impl Future<Output = Result<Fetched, Failed>> + Send;

    /// Fetches from a fallback location when the primary document failed validation.
    /// Returns `None` when no fallback is configured.
    fn fetch_fallback(&self) -> impl Future<Output = Option<Result<Fetched, Failed>>> + Send {
        async { None }
    }
}

/// A document behind an http(s), `s3://`, `gs://` or `file://` URL, fetched with retries. A local file is read once
#[derive(Clone)]
pub struct RemoteSource {
    url: String,
    fallback_url: Option<String>,
    client: Client,
    access: Access,
    policy: RetryPolicy,
}

impl RemoteSource {
    pub fn new(
        url: impl Into<String>,
        client: Client,
        access: Access,
        policy: RetryPolicy,
    ) -> Self {
        Self {
            url: url.into(),
            fallback_url: None,
            client,
            access,
            policy,
        }
    }

    /// Optional fallback URL tried if the primary URL fails
    pub fn with_fallback_url(mut self, fallback_url: impl Into<String>) -> Self {
        self.fallback_url = Some(fallback_url.into());
        self
    }

    async fn fetch_url(&self, target_url: &str) -> Result<Fetched, Failed> {
        let Self {
            client,
            access,
            policy,
            ..
        } = self;
        let shown = redact_url(target_url);
        let location = Location::parse(target_url)
            .map_err(|error| Failed::of(&shown, &Rejected::fatal(error), 1))?;
        let made = AtomicU32::new(0);
        let attempt = || {
            made.fetch_add(1, Ordering::Relaxed);
            async {
                match &location {
                    Location::Http(http) => {
                        attempt::http(client, http.clone(), None, policy.timeout).await
                    }
                    Location::S3(object) => {
                        attempt::s3(client, &access.s3, object, policy.timeout).await
                    }
                    Location::Gcs(object) => {
                        attempt::gcs(client, &access.gcs, object, policy.timeout).await
                    }
                    Location::File(path) => attempt::file(path, policy.timeout).await,
                }
            }
        };
        attempt
            .retry(policy.backoff())
            .sleep(tokio::time::sleep)
            .when(|rejected| rejected.retryable)
            .adjust(|rejected, wait| wait.map(|wait| policy.delay(wait, rejected.retry_after)))
            .notify(|rejected, wait| {
                tracing::warn!(
                    "LiteLLM: model cost map fetch attempt {}/{} failed ({}); retrying in {:.1}s",
                    made.load(Ordering::Relaxed),
                    policy.max_attempts,
                    reason(&shown, &rejected.cause),
                    wait.as_secs_f64(),
                );
            })
            .await
            .map_err(|rejected| Failed::of(&shown, &rejected, made.load(Ordering::Relaxed)))
    }
}

impl Source for RemoteSource {
    async fn fetch(&self) -> Result<Fetched, Failed> {
        match self.fetch_url(&self.url).await {
            Ok(fetched) => Ok(fetched),
            Err(primary_err) => {
                let Some(fallback_url) = self.fallback_url.as_deref() else {
                    return Err(primary_err);
                };
                tracing::warn!(
                    "LiteLLM: primary model cost map fetch failed ({}); falling back to {}",
                    primary_err.reason,
                    redact_url(fallback_url),
                );
                self.fetch_url(fallback_url).await.map_err(|_| primary_err)
            }
        }
    }

    async fn fetch_fallback(&self) -> Option<Result<Fetched, Failed>> {
        let fallback_url = self.fallback_url.as_deref()?;
        tracing::warn!(
            "LiteLLM: primary model cost map failed validation; falling back to {}",
            redact_url(fallback_url),
        );
        Some(self.fetch_url(fallback_url).await)
    }
}

impl Failed {
    fn of(url: &str, rejected: &Rejected, attempts: u32) -> Self {
        let reason = reason(url, &rejected.cause);
        Self {
            reason: match rejected.retryable && attempts > 1 {
                true => format!("{reason} (after {attempts} attempts)"),
                false => reason,
            },
            retryable: rejected.retryable,
            retry_after: rejected.retry_after,
        }
    }
}

fn reason(url: &str, cause: &Cause) -> String {
    match cause {
        Cause::Status(status) => format!("HTTP {status} from {url}"),
        Cause::Transport(error) => format!("error fetching {url}: {}", Report::new(error)),
    }
}

/// Drops userinfo, query and fragment, where presigned URLs and tokens carry credentials. A URL that does not parse
/// could carry them anywhere, so it is not shown at all
pub fn redact_url(url: &str) -> Cow<'_, str> {
    let Ok(mut parsed) = Url::parse(url) else {
        return Cow::Borrowed(UNPARSEABLE_URL);
    };
    if parsed.username().is_empty()
        && parsed.password().is_none()
        && parsed.query().is_none()
        && parsed.fragment().is_none()
    {
        return Cow::Borrowed(url);
    }
    let _ = parsed.set_username("");
    let _ = parsed.set_password(None);
    parsed.set_query(None);
    parsed.set_fragment(None);
    Cow::Owned(parsed.into())
}
