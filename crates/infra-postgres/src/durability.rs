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

/// Compares the server's synchronous replication state with the configured requirement.
///
/// Settings and `pg_stat_replication` only; whether commits actually complete is proven by
/// `persist_probe`, and readiness must gate on both. `pg_stat_replication.sync_state` is only
/// visible to superusers and `pg_monitor` members, so the role must have one of them; for any
/// other role the check fails closed.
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
    if !has_sync_standby(pool).await? {
        return Ok(unavailable(
            "no standby is streaming with sync_state sync or quorum".to_owned(),
        ));
    }
    Ok(DurabilityStatus::Ok)
}

fn unavailable(reason: String) -> DurabilityStatus {
    DurabilityStatus::SyncReplicationUnavailable { reason }
}

/// Whether a standby currently streams with a synchronous or quorum role.
pub async fn has_sync_standby(pool: &PgPool) -> Result<bool, PoolError> {
    sqlx::query_scalar!(
        r#"SELECT EXISTS (
               SELECT 1 FROM pg_stat_replication WHERE sync_state IN ('sync', 'quorum')
           ) AS "present!""#
    )
    .fetch_one(pool)
    .await
    .map_err(PoolError::Db)
}

/// Commits one write transaction (it allocates an xid) and returns that xid. With a synchronous
/// standby the commit only returns once the standby confirmed it.
///
/// When the timeout fires the future is dropped mid-commit, so the commit outcome is
/// ambiguous; the xid is only meaningful on success.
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
