//! Isolated connection pools (SPEC §4.1, §5.3).
//!
//! Each workload class owns its pool so that a saturated class cannot starve another one.
//! Every pooled session pins `synchronous_commit = on`, so no session can lower durability.
//! Session settings travel as startup `options=-c ...` parameters, which PgBouncer in
//! transaction pooling mode rejects; connect to PostgreSQL (or a session-mode pooler) directly.

use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions, PgSslMode};
use tokio_util::sync::CancellationToken;

use litellm_ports::alerting::DbFailureClass;

use crate::error::PoolError;
use crate::pool_auth::{PgCredential, Refreshed, refresh_tokens};

/// Maximum connections per pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolSizes {
    pub auth: u32,
    pub admission: u32,
    pub admin: u32,
    pub jobs: u32,
    pub analytics: u32,
    /// The request log writer's pool (`postgres.pools.logging`, design §8.26.3).
    pub logging: u32,
}

impl Default for PoolSizes {
    fn default() -> Self {
        Self {
            auth: 8,
            admission: 32,
            admin: 8,
            jobs: 4,
            analytics: 4,
            logging: 4,
        }
    }
}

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

/// One of the isolated pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolName {
    Auth,
    Admission,
    Admin,
    Jobs,
    Analytics,
    Logging,
}

impl PoolName {
    pub const ALL: [PoolName; 6] = [
        PoolName::Auth,
        PoolName::Admission,
        PoolName::Admin,
        PoolName::Jobs,
        PoolName::Analytics,
        PoolName::Logging,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            PoolName::Auth => "auth",
            PoolName::Admission => "admission",
            PoolName::Admin => "admin",
            PoolName::Jobs => "jobs",
            PoolName::Analytics => "analytics",
            PoolName::Logging => "logging",
        }
    }

    /// This pool's entry of a per-pool array kept in `ALL` order.
    pub(crate) fn slot<T>(self, slots: &[T; 6]) -> &T {
        let [auth, admission, admin, jobs, analytics, logging] = slots;
        match self {
            PoolName::Auth => auth,
            PoolName::Admission => admission,
            PoolName::Admin => admin,
            PoolName::Jobs => jobs,
            PoolName::Analytics => analytics,
            PoolName::Logging => logging,
        }
    }

    /// As [`PoolName::slot`], mutable.
    pub(crate) fn slot_mut<T>(self, slots: &mut [T; 6]) -> &mut T {
        let [auth, admission, admin, jobs, analytics, logging] = slots;
        match self {
            PoolName::Auth => auth,
            PoolName::Admission => admission,
            PoolName::Admin => admin,
            PoolName::Jobs => jobs,
            PoolName::Analytics => analytics,
            PoolName::Logging => logging,
        }
    }
}

/// The instant before which a pool's connections are retired: a connection opened earlier is
/// closed when it is next acquired, and the pool opens a new one in its place.
#[derive(Debug, Default)]
struct RetireMark(Mutex<Option<Instant>>);

impl RetireMark {
    fn set(&self, at: Instant) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(at);
    }

    /// Whether a connection of age `age` was opened at or after the mark.
    fn keeps(&self, age: Duration) -> bool {
        match *self.0.lock().unwrap_or_else(PoisonError::into_inner) {
            None => true,
            Some(mark) => Instant::now()
                .checked_sub(age)
                .is_some_and(|opened| opened >= mark),
        }
    }
}

/// Cancels its token when dropped: the refresh task of a pool set ends with the last handle to
/// it, so a set that is never closed (a one-shot command) leaves no task behind.
#[derive(Debug)]
struct StopOnDrop(CancellationToken);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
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
    /// Analytics reads go to the read replica, whose sessions are read only by design.
    analytics_on_replica: bool,
    credential: PgCredential,
    /// One mark per pool, in [`PoolName::ALL`] order.
    retired: Arc<[RetireMark; 6]>,
    /// Stops the token refresh of RDS IAM authentication at `close` or when the last clone of
    /// these pools is dropped ([协调方按推荐裁定 2026-12-06：ruling 105]).
    stop: Arc<StopOnDrop>,
}

impl PgPools {
    /// Opens every pool with one eager connection so an unreachable database fails here; the
    /// connections authenticate with what the URL carries.
    pub async fn connect(cfg: &PoolsConfig) -> Result<PgPools, PoolError> {
        PgPools::connect_with(cfg, PgCredential::Url).await
    }

    /// As [`PgPools::connect`], every connection authenticating with `credential`. With RDS IAM
    /// tokens a refresh task keeps every pool on a current token until [`PgPools::close`]; a token
    /// that cannot be issued fails here with [`PoolError::IamToken`].
    pub async fn connect_with(
        cfg: &PoolsConfig,
        credential: PgCredential,
    ) -> Result<PgPools, PoolError> {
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
        let retired: Arc<[RetireMark; 6]> = Arc::default();
        let open = async |name: PoolName| -> Result<(Refreshed, Option<SystemTime>), PoolError> {
            let (base, size) = match name {
                PoolName::Auth => (&primary, cfg.sizes.auth),
                PoolName::Admission => (&admission_opts, cfg.sizes.admission),
                PoolName::Admin => (&primary, cfg.sizes.admin),
                PoolName::Jobs => (&primary, cfg.sizes.jobs),
                PoolName::Analytics => (&analytics_opts, cfg.sizes.analytics),
                PoolName::Logging => (&primary, cfg.sizes.logging),
            };
            let (options, expires_at) = credential.issue(base.clone()).await?;
            let pool = open_pool(options, size, cfg, Arc::clone(&retired), name).await?;
            let refreshed = Refreshed {
                name: name.as_str(),
                pool,
                base: base.clone(),
            };
            Ok((refreshed, expires_at))
        };
        // Opened one after the other, in `PoolName::ALL` order.
        let opened = [
            open(PoolName::Auth).await?,
            open(PoolName::Admission).await?,
            open(PoolName::Admin).await?,
            open(PoolName::Jobs).await?,
            open(PoolName::Analytics).await?,
            open(PoolName::Logging).await?,
        ];
        let first_expiry = opened.iter().filter_map(|(_, at)| *at).min();
        let [auth, admission, admin, jobs, analytics, logging] =
            opened.map(|(refreshed, _)| refreshed);
        let pools = PgPools {
            close_timeout: cfg.close_timeout,
            auth: auth.pool.clone(),
            admission: admission.pool.clone(),
            admin: admin.pool.clone(),
            jobs: jobs.pool.clone(),
            analytics: analytics.pool.clone(),
            logging: logging.pool.clone(),
            analytics_on_replica: cfg.read_replica_url.is_some(),
            credential: credential.clone(),
            retired,
            stop: Arc::new(StopOnDrop(CancellationToken::new())),
        };
        if let (PgCredential::RdsIam(iam), Some(first_expiry)) = (&credential, first_expiry) {
            tokio::spawn(refresh_tokens(
                Arc::clone(iam),
                vec![auth, admission, admin, jobs, analytics, logging],
                first_expiry,
                pools.stop.0.clone(),
            ));
        }
        Ok(pools)
    }

    /// How the connections of these pools authenticate; a session opened beside them (the
    /// `LISTEN` and job lock sessions) takes its credential from here.
    pub fn credential(&self) -> &PgCredential {
        &self.credential
    }

    /// The pool `name`.
    pub fn pool(&self, name: PoolName) -> &PgPool {
        match name {
            PoolName::Auth => &self.auth,
            PoolName::Admission => &self.admission,
            PoolName::Admin => &self.admin,
            PoolName::Jobs => &self.jobs,
            PoolName::Analytics => &self.analytics,
            PoolName::Logging => &self.logging,
        }
    }

    /// Whether the sessions of pool `name` are on the primary, where they must accept writes.
    pub fn on_primary(&self, name: PoolName) -> bool {
        !(name == PoolName::Analytics && self.analytics_on_replica)
    }

    /// Rebuilds pool `name` without dropping a connection in use: every connection open now is
    /// closed the next time it is acquired, and the pool opens new ones in their place.
    pub fn rebuild(&self, name: PoolName) {
        name.slot(&self.retired).set(Instant::now());
        tracing::warn!(
            event = "db_pool_rebuilt",
            pool = name.as_str(),
            "connections open now are replaced as they are next acquired"
        );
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
        self.stop.0.cancel();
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

/// Checks a connection URL for RDS IAM authentication without connecting: it carries no password
/// (the token is the password, and a URL password would only ever be a silent fallback) and it
/// requires TLS (`sslmode` `require`, `verify-ca` or `verify-full`), so a token never travels in
/// clear. The URL itself is never part of the error.
pub fn check_iam_url(url: &SecretValue) -> Result<(), PoolError> {
    let options = connect_options(url)?;
    let parsed = url::Url::parse(url.expose()).map_err(|_| PoolError::InvalidUrl)?;
    let query_password = parsed.query_pairs().any(|(name, _)| name == "password");
    if parsed.password().is_some() || query_password {
        return Err(PoolError::Config(
            "a connection url carries a password while rds iam authentication is configured",
        ));
    }
    match options.get_ssl_mode() {
        PgSslMode::Require | PgSslMode::VerifyCa | PgSslMode::VerifyFull => Ok(()),
        PgSslMode::Disable | PgSslMode::Allow | PgSslMode::Prefer => Err(PoolError::Config(
            "rds iam authentication needs sslmode require, verify-ca or verify-full",
        )),
    }
}

async fn open_pool(
    opts: PgConnectOptions,
    max_connections: u32,
    cfg: &PoolsConfig,
    retired: Arc<[RetireMark; 6]>,
    name: PoolName,
) -> Result<PgPool, PoolError> {
    PgPoolOptions::new()
        .max_connections(max_connections)
        .min_connections(1)
        .acquire_timeout(cfg.acquire_timeout)
        .before_acquire(move |_, meta| {
            let keep = name.slot(&retired).keeps(meta.age);
            Box::pin(async move { Ok(keep) })
        })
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
