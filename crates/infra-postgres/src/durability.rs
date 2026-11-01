//! PostgreSQL durability readiness (SPEC §4.1, §13.1; plan D12).

use std::time::Duration;

use sqlx::PgPool;

use crate::error::PoolError;

/// Configured durability requirement (`postgres.durability`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Durability {
    /// Commits must wait for a synchronous standby.
    SyncReplicated,
    /// A single node without replicas; only for development.
    SingleNodeDev,
}

/// Outcome of the durability check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DurabilityStatus {
    Ok,
    SingleNodeDev,
    SyncReplicationUnavailable { reason: String },
}

/// `synchronous_commit` values whose commits wait for a standby.
const REPLICATED_COMMIT_MODES: [&str; 3] = ["on", "remote_write", "remote_apply"];

/// Compares the server's synchronous replication settings with the configured requirement.
pub async fn check(pool: &PgPool, d: Durability) -> Result<DurabilityStatus, PoolError> {
    if d == Durability::SingleNodeDev {
        return Ok(DurabilityStatus::SingleNodeDev);
    }
    let standbys =
        sqlx::query_scalar!(r#"SELECT current_setting('synchronous_standby_names') AS "v!""#)
            .fetch_one(pool)
            .await
            .map_err(PoolError::Db)?;
    if standbys.trim().is_empty() {
        return Ok(unavailable("synchronous_standby_names is empty".to_owned()));
    }
    let commit = sqlx::query_scalar!(r#"SELECT current_setting('synchronous_commit') AS "v!""#)
        .fetch_one(pool)
        .await
        .map_err(PoolError::Db)?;
    if !REPLICATED_COMMIT_MODES.contains(&commit.as_str()) {
        return Ok(unavailable(format!(
            "synchronous_commit is `{commit}`, expected one of on, remote_write, remote_apply"
        )));
    }
    Ok(DurabilityStatus::Ok)
}

fn unavailable(reason: String) -> DurabilityStatus {
    DurabilityStatus::SyncReplicationUnavailable { reason }
}

/// Commits one write transaction (it allocates an xid) and returns that xid. With a synchronous
/// standby the commit only returns once the standby confirmed it.
pub async fn persist_probe(pool: &PgPool, timeout: Duration) -> Result<u64, PoolError> {
    tokio::time::timeout(timeout, probe(pool))
        .await
        .map_err(|_| PoolError::ProbeTimeout)?
}

async fn probe(pool: &PgPool) -> Result<u64, PoolError> {
    let mut tx = pool.begin().await.map_err(PoolError::Acquire)?;
    let xid = sqlx::query_scalar!(r#"SELECT pg_current_xact_id()::text::bigint AS "xid!""#)
        .fetch_one(&mut *tx)
        .await
        .map_err(PoolError::Db)?;
    tx.commit().await.map_err(PoolError::Db)?;
    u64::try_from(xid).map_err(|e| PoolError::Db(sqlx::Error::Decode(Box::new(e))))
}
