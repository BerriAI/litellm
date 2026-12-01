//! Isolated connection pools (SPEC §4.1, §5.3).
//!
//! Each workload class owns its pool so that a saturated class cannot starve another one.
//! Every pooled session pins `synchronous_commit = on`, so no session can lower durability.
//! Session settings travel as startup `options=-c ...` parameters, which PgBouncer in
//! transaction pooling mode rejects; connect to PostgreSQL (or a session-mode pooler) directly.

use std::str::FromStr;
use std::time::Duration;

use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};

use litellm_ports::alerting::DbFailureClass;

use crate::error::PoolError;

/// Maximum connections per pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolSizes {
    pub auth: u32,
    pub admission: u32,
    pub admin: u32,
    pub jobs: u32,
    pub analytics: u32,
}

impl Default for PoolSizes {
    fn default() -> Self {
        Self {
            auth: 8,
            admission: 32,
            admin: 8,
            jobs: 4,
            analytics: 4,
        }
    }
}

/// Connections of the request log writer pool (`postgres.pools.logging`, design §8.26.3); the writer
/// has its own pool so a saturated admission pool never delays it and it never takes a connection
/// from admission. The size is not yet a configuration key (recorded in the ledger).
pub const LOGGING_POOL_SIZE: u32 = 4;

/// Connection settings shared by all pools.
#[derive(Debug, Clone)]
pub struct PoolsConfig {
    pub url: SecretValue,
    /// Analytics reads go here when set, otherwise to the primary.
    pub read_replica_url: Option<SecretValue>,
    pub sizes: PoolSizes,
    pub acquire_timeout: Duration,
    pub analytics_statement_timeout: Duration,
    /// `statement_timeout` of the admission pool's sessions: the bound on every statement between a
    /// request and its dispatch (`inference::pre_dispatch_bound`, D11); must not be zero.
    pub admission_statement_timeout: Duration,
    pub application_name: String,
    /// Longest `close` waits for checked-out connections to come back; must not be zero.
    pub close_timeout: Duration,
}

/// The isolated pools: auth, admission, admin, jobs, analytics and logging.
#[derive(Debug, Clone)]
pub struct PgPools {
    close_timeout: Duration,
    auth: PgPool,
    admission: PgPool,
    admin: PgPool,
    jobs: PgPool,
    analytics: PgPool,
    logging: PgPool,
}

impl PgPools {
    /// Opens every pool with one eager connection so an unreachable database fails here.
    pub async fn connect(cfg: &PoolsConfig) -> Result<PgPools, PoolError> {
        if cfg.close_timeout.is_zero() {
            return Err(PoolError::Config("close_timeout must not be zero"));
        }
        if cfg.analytics_statement_timeout.is_zero() {
            // PostgreSQL reads `statement_timeout = 0` as "no limit", the opposite of intent.
            return Err(PoolError::Config(
                "analytics_statement_timeout must not be zero",
            ));
        }
        if cfg.admission_statement_timeout.is_zero() {
            return Err(PoolError::Config(
                "admission_statement_timeout must not be zero",
            ));
        }
        let primary = base_options(&cfg.url, &cfg.application_name)?;
        let analytics_base = match &cfg.read_replica_url {
            Some(url) => base_options(url, &cfg.application_name)?,
            None => primary.clone(),
        };
        let analytics_opts = analytics_base.options([(
            "statement_timeout",
            cfg.analytics_statement_timeout.as_millis().to_string(),
        )]);
        let admission_opts = primary.clone().options([(
            "statement_timeout",
            cfg.admission_statement_timeout.as_millis().to_string(),
        )]);
        let open = |opts: &PgConnectOptions, size: u32| open_pool(opts.clone(), size, cfg);
        Ok(PgPools {
            close_timeout: cfg.close_timeout,
            auth: open(&primary, cfg.sizes.auth).await?,
            admission: open(&admission_opts, cfg.sizes.admission).await?,
            admin: open(&primary, cfg.sizes.admin).await?,
            jobs: open(&primary, cfg.sizes.jobs).await?,
            analytics: open(&analytics_opts, cfg.sizes.analytics).await?,
            logging: open(&primary, LOGGING_POOL_SIZE).await?,
        })
    }

    pub fn auth(&self) -> &PgPool {
        &self.auth
    }

    pub fn admission(&self) -> &PgPool {
        &self.admission
    }

    pub fn admin(&self) -> &PgPool {
        &self.admin
    }

    pub fn jobs(&self) -> &PgPool {
        &self.jobs
    }

    pub fn analytics(&self) -> &PgPool {
        &self.analytics
    }

    /// The request log writer's pool.
    pub fn logging(&self) -> &PgPool {
        &self.logging
    }

    /// Closes every pool, waiting at most `close_timeout` per pool for checked-out connections
    /// to come back (graceful drain, §5.3). A pool that does not drain is logged at WARN and
    /// reported as `PoolError::CloseTimeout`; the other pools are still closed.
    pub async fn close(&self) -> Result<(), PoolError> {
        let t = self.close_timeout;
        let results = tokio::join!(
            close_pool("auth", &self.auth, t),
            close_pool("admission", &self.admission, t),
            close_pool("admin", &self.admin, t),
            close_pool("jobs", &self.jobs, t),
            close_pool("analytics", &self.analytics, t),
            close_pool("logging", &self.logging, t),
        );
        results
            .0
            .and(results.1)
            .and(results.2)
            .and(results.3)
            .and(results.4)
            .and(results.5)
    }
}

async fn close_pool(name: &'static str, pool: &PgPool, timeout: Duration) -> Result<(), PoolError> {
    tokio::time::timeout(timeout, pool.close())
        .await
        .map_err(|_| {
            tracing::warn!(
                pool = name,
                ?timeout,
                "pool did not drain before the close timeout"
            );
            PoolError::CloseTimeout { pool: name }
        })
}

/// Checks that `url` is a PostgreSQL connection URL the pools accept, without connecting.
pub fn check_url(url: &SecretValue) -> Result<(), PoolError> {
    connect_options(url).map(drop)
}

fn connect_options(url: &SecretValue) -> Result<PgConnectOptions, PoolError> {
    let postgres_scheme = url
        .expose()
        .split_once("://")
        .is_some_and(|(scheme, _)| matches!(scheme, "postgres" | "postgresql"));
    if !postgres_scheme {
        return Err(PoolError::InvalidUrl);
    }
    PgConnectOptions::from_str(url.expose()).map_err(|_| PoolError::InvalidUrl)
}

fn base_options(url: &SecretValue, application_name: &str) -> Result<PgConnectOptions, PoolError> {
    Ok(connect_options(url)?
        .application_name(application_name)
        .options([("synchronous_commit", "on")]))
}

async fn open_pool(
    opts: PgConnectOptions,
    max_connections: u32,
    cfg: &PoolsConfig,
) -> Result<PgPool, PoolError> {
    PgPoolOptions::new()
        .max_connections(max_connections)
        .min_connections(1)
        .acquire_timeout(cfg.acquire_timeout)
        .connect_with(opts)
        .await
        .map_err(PoolError::Connect)
}

/// The class a failed transaction is reported under (design §8.22.4), or `None` for an error
/// that says nothing about the database being unwell: a constraint violation, a missing row.
pub fn failure_class(error: &sqlx::Error) -> Option<DbFailureClass> {
    match error {
        sqlx::Error::Io(_)
        | sqlx::Error::Tls(_)
        | sqlx::Error::PoolClosed
        | sqlx::Error::WorkerCrashed => Some(DbFailureClass::Connection),
        sqlx::Error::PoolTimedOut => Some(DbFailureClass::Timeout),
        sqlx::Error::Database(db) => match db.code().as_deref() {
            Some("57014" | "55P03") => Some(DbFailureClass::Timeout),
            Some("40001" | "40P01") => Some(DbFailureClass::Serialization),
            Some(code) if code == "53300" || code.starts_with("08") || code.starts_with("57P") => {
                Some(DbFailureClass::Connection)
            }
            _ => None,
        },
        _ => None,
    }
}
