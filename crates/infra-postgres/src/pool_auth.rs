//! How the connections of the pools authenticate (design §8.13, [用户裁定 2026-12-06：ruling 92]).
//!
//! With the password of the connection URL, or with an RDS IAM token: a short-lived password a
//! token source issues for one host, port and user. With tokens every new connection is made with
//! the token current when it is opened; a refresh loop replaces the token of every pool before it
//! expires, and the connections already open stay as they are (RDS checks the token only when a
//! connection is opened). A token that cannot be issued refuses the connection with
//! [`PoolError::IamToken`]; nothing ever falls back to a password.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use futures_util::future::BoxFuture;
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::postgres::PgConnectOptions;
use tokio_util::sync::CancellationToken;

use crate::error::PoolError;

/// The shortest wait between two refreshes, so that a source whose tokens expire within
/// `refresh_before` is not asked in a tight loop.
const MIN_REFRESH_WAIT: Duration = Duration::from_secs(1);

/// The database endpoint a token is issued for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbEndpoint {
    pub host: String,
    pub port: u16,
    pub user: String,
}

/// An issued token and the instant after which it no longer opens a connection.
pub struct DbToken {
    pub password: SecretValue,
    pub expires_at: SystemTime,
}

/// Issues the tokens of an endpoint (the RDS signer over the configured AWS identity).
pub trait DbTokenSource: Send + Sync {
    /// A token for `endpoint`; the error says why none could be issued and never carries a token.
    fn issue<'a>(&'a self, endpoint: &'a DbEndpoint) -> BoxFuture<'a, Result<DbToken, String>>;
}

/// When the refresh replaces a token and how long it waits after a failed refresh.
#[derive(Debug, Clone, Copy)]
pub struct RdsIamConfig {
    /// How long before a token expires it is replaced.
    pub refresh_before: Duration,
    /// How long the refresh waits before it tries again after a failure.
    pub retry_interval: Duration,
}

/// RDS IAM authentication: the token source and the refresh timing.
pub struct RdsIam {
    source: Arc<dyn DbTokenSource>,
    cfg: RdsIamConfig,
}

/// How every new connection of the pools authenticates.
#[derive(Clone)]
pub enum PgCredential {
    /// With what the connection URL carries.
    Url,
    /// With an RDS IAM token for the connection's host, port and user.
    RdsIam(Arc<RdsIam>),
}

impl fmt::Debug for PgCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PgCredential::Url => f.write_str("Url"),
            PgCredential::RdsIam(iam) => f
                .debug_struct("RdsIam")
                .field("cfg", &iam.cfg)
                .finish_non_exhaustive(),
        }
    }
}

impl PgCredential {
    /// RDS IAM authentication over `source`; both durations must be non-zero.
    pub fn rds_iam(
        source: Arc<dyn DbTokenSource>,
        cfg: RdsIamConfig,
    ) -> Result<PgCredential, PoolError> {
        if cfg.refresh_before.is_zero() {
            return Err(PoolError::Config("rds iam refresh_before must not be zero"));
        }
        if cfg.retry_interval.is_zero() {
            return Err(PoolError::Config("rds iam retry_interval must not be zero"));
        }
        Ok(PgCredential::RdsIam(Arc::new(RdsIam { source, cfg })))
    }

    /// `base` with the credential a connection opened now authenticates with.
    pub async fn options(&self, base: PgConnectOptions) -> Result<PgConnectOptions, PoolError> {
        Ok(self.issue(base).await?.0)
    }

    /// `base` with the credential of a connection opened now, and when that credential expires
    /// (`None` for the URL's own).
    pub(crate) async fn issue(
        &self,
        base: PgConnectOptions,
    ) -> Result<(PgConnectOptions, Option<SystemTime>), PoolError> {
        match self {
            PgCredential::Url => Ok((base, None)),
            PgCredential::RdsIam(iam) => {
                let (options, expires_at) = iam.issue(base).await?;
                Ok((options, Some(expires_at)))
            }
        }
    }
}

impl RdsIam {
    async fn issue(
        &self,
        base: PgConnectOptions,
    ) -> Result<(PgConnectOptions, SystemTime), PoolError> {
        let endpoint = DbEndpoint {
            host: base.get_host().to_owned(),
            port: base.get_port(),
            user: base.get_username().to_owned(),
        };
        let token = self.source.issue(&endpoint).await.map_err(|reason| {
            tracing::error!(
                event = "db_iam_token_unavailable",
                host = %endpoint.host,
                port = endpoint.port,
                user = %endpoint.user,
                %reason,
                "no token could be issued; the connection is refused"
            );
            PoolError::IamToken(reason)
        })?;
        if token.expires_at <= SystemTime::now() {
            tracing::error!(
                event = "db_iam_token_unavailable",
                host = %endpoint.host,
                "the issued token has already expired; the connection is refused"
            );
            return Err(PoolError::IamToken(
                "the issued token has already expired".to_owned(),
            ));
        }
        Ok((base.password(token.password.expose()), token.expires_at))
    }
}

/// A pool whose new connections the refresh keeps on a current token, with its options before
/// any token was added.
pub(crate) struct Refreshed {
    pub(crate) name: &'static str,
    pub(crate) pool: PgPool,
    pub(crate) base: PgConnectOptions,
}

/// How long the refresh waits before it replaces a token that expires at `expires_at`.
fn until_refresh(expires_at: SystemTime, refresh_before: Duration) -> Duration {
    expires_at
        .duration_since(SystemTime::now())
        .unwrap_or(Duration::ZERO)
        .saturating_sub(refresh_before)
        .max(MIN_REFRESH_WAIT)
}

/// Replaces the token of every pool of `refreshed` `refresh_before` its expiry until `stop`
/// (cancelled by `PgPools::close` or when the last `PgPools` handle drops).
/// Every token is issued before any pool changes, so a failed refresh leaves every pool on its
/// previous token (which RDS refuses once it expired: no connection is made with a password) and
/// is tried again after `retry_interval`.
pub(crate) async fn refresh_tokens(
    iam: Arc<RdsIam>,
    refreshed: Vec<Refreshed>,
    first_expiry: SystemTime,
    stop: CancellationToken,
) {
    let mut wait = until_refresh(first_expiry, iam.cfg.refresh_before);
    loop {
        tokio::select! {
            () = stop.cancelled() => {
                tracing::info!(event = "db_iam_token_refresh_stopped");
                return;
            }
            () = tokio::time::sleep(wait) => {}
        }
        wait = match refresh_all(&iam, &refreshed).await {
            Ok(expires_at) => {
                tracing::info!(
                    event = "db_iam_token_refreshed",
                    pools = refreshed.len(),
                    "new connections use the refreshed token; open connections are kept"
                );
                until_refresh(expires_at, iam.cfg.refresh_before)
            }
            Err(error) => {
                tracing::error!(
                    event = "db_iam_token_refresh_failed",
                    %error,
                    retry_in = ?iam.cfg.retry_interval,
                    "the pools keep their previous token until it expires"
                );
                iam.cfg.retry_interval
            }
        };
    }
}

/// Issues a token for every pool, then hands each pool its new options; the result is the
/// earliest expiry.
async fn refresh_all(iam: &RdsIam, refreshed: &[Refreshed]) -> Result<SystemTime, PoolError> {
    let mut issued = Vec::with_capacity(refreshed.len());
    for pool in refreshed {
        issued.push(iam.issue(pool.base.clone()).await?);
    }
    let mut earliest: Option<SystemTime> = None;
    for (pool, (options, expires_at)) in refreshed.iter().zip(issued) {
        pool.pool.set_connect_options(options);
        tracing::debug!(pool = pool.name, "db_iam_token_installed");
        earliest = Some(earliest.map_or(expires_at, |at| at.min(expires_at)));
    }
    earliest.ok_or(PoolError::Config("rds iam refresh has no pool"))
}
