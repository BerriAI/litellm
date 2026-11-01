//! Isolated connection pools (SPEC §4.1, §5.3).
//!
//! Each workload class owns its pool so that a saturated class cannot starve another one.
//! Every pooled session pins `synchronous_commit = on`, so no session can lower durability.

use std::str::FromStr;
use std::time::Duration;

use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};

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

/// Connection settings shared by all pools.
#[derive(Debug, Clone)]
pub struct PoolsConfig {
    pub url: SecretValue,
    /// Analytics reads go here when set, otherwise to the primary.
    pub read_replica_url: Option<SecretValue>,
    pub sizes: PoolSizes,
    pub acquire_timeout: Duration,
    pub analytics_statement_timeout: Duration,
    pub application_name: String,
}

/// The five isolated pools.
#[derive(Debug, Clone)]
pub struct PgPools {
    auth: PgPool,
    admission: PgPool,
    admin: PgPool,
    jobs: PgPool,
    analytics: PgPool,
}

impl PgPools {
    /// Opens every pool with one eager connection so an unreachable database fails here.
    pub async fn connect(cfg: &PoolsConfig) -> Result<PgPools, PoolError> {
        let primary = base_options(&cfg.url, &cfg.application_name)?;
        let analytics_base = match &cfg.read_replica_url {
            Some(url) => base_options(url, &cfg.application_name)?,
            None => primary.clone(),
        };
        let analytics_opts = analytics_base.options([(
            "statement_timeout",
            cfg.analytics_statement_timeout.as_millis().to_string(),
        )]);
        let open = |opts: &PgConnectOptions, size: u32| open_pool(opts.clone(), size, cfg);
        Ok(PgPools {
            auth: open(&primary, cfg.sizes.auth).await?,
            admission: open(&primary, cfg.sizes.admission).await?,
            admin: open(&primary, cfg.sizes.admin).await?,
            jobs: open(&primary, cfg.sizes.jobs).await?,
            analytics: open(&analytics_opts, cfg.sizes.analytics).await?,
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

    /// Closes every pool after in-flight connections are returned (graceful drain, §5.3).
    pub async fn close(&self) {
        tokio::join!(
            self.auth.close(),
            self.admission.close(),
            self.admin.close(),
            self.jobs.close(),
            self.analytics.close(),
        );
    }
}

fn base_options(url: &SecretValue, application_name: &str) -> Result<PgConnectOptions, PoolError> {
    Ok(PgConnectOptions::from_str(url.expose())
        .map_err(PoolError::Connect)?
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
