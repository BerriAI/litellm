//! `instance_heartbeats`: what every instance reports, read by the KEK rotation gate
//! (design §8.13, §8.16, plan D16).
//!
//! Liveness is judged by the database clock (`last_seen_at > now() - ttl`), so instances with
//! skewed clocks agree on who is live. Timestamps cross the wire as epoch microseconds (PF6).

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_domain::ids::InstanceId;
use litellm_ports::config::RevisionVector;
use litellm_ports::jobs::LeaderLease;
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry, RegistryError, Role};
use litellm_ports::secrets::{KekId, check_loaded};
use sqlx::PgPool;

use crate::credentials::share_active_kek;
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::kek::kek_ids_in_use;
use crate::pools::PgPools;

/// Heartbeat reads and writes on the jobs pool.
#[derive(Debug, Clone)]
pub struct PgInstanceRegistry {
    pool: PgPool,
}

impl PgInstanceRegistry {
    pub fn new(pools: &PgPools) -> PgInstanceRegistry {
        PgInstanceRegistry {
            pool: pools.jobs().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> RegistryError {
    RegistryError::Db(e.to_string())
}

/// `ttl` in whole microseconds, the unit of the interval arithmetic in SQL.
fn ttl_micros(ttl: Duration) -> Result<i64, RegistryError> {
    duration_to_micros(ttl).map_err(db)
}

fn kek_column(kek_ids: &BTreeSet<KekId>) -> Vec<String> {
    kek_ids.iter().map(|id| id.0.clone()).collect()
}

fn revisions_column(revisions: &RevisionVector) -> Result<serde_json::Value, RegistryError> {
    serde_json::to_value(revisions).map_err(db)
}

impl InstanceRegistry for PgInstanceRegistry {
    async fn register(&self, hb: &InstanceHeartbeat) -> Result<(), RegistryError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        // Lock first, then read the KEKs in use in a later statement (a fresh snapshot after any
        // transition this lock waited for), then write (D42 lock-then-check).
        let active = share_active_kek(&mut tx)
            .await
            .map_err(db)?
            .ok_or_else(|| db("kek_state is not initialized"))?;
        let in_use = kek_ids_in_use(&mut tx).await.map_err(db)?;
        check_loaded(&active, &hb.kek_ids, &in_use).map_err(RegistryError::KekNotLoaded)?;
        sqlx::query!(
            "INSERT INTO instance_heartbeats (instance_id, role, binary_version, schema_sha256, \
             kek_ids, applied_revisions, ready, started_at, last_seen_at) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, \
             timestamptz 'epoch' + $8::bigint * interval '1 microsecond', now()) \
             ON CONFLICT (instance_id) DO UPDATE SET role = EXCLUDED.role, \
             binary_version = EXCLUDED.binary_version, schema_sha256 = EXCLUDED.schema_sha256, \
             kek_ids = EXCLUDED.kek_ids, applied_revisions = EXCLUDED.applied_revisions, \
             ready = EXCLUDED.ready, started_at = EXCLUDED.started_at, \
             last_seen_at = EXCLUDED.last_seen_at",
            to_uuid(hb.instance.ulid()),
            hb.role.name(),
            hb.binary_version,
            hb.schema_sha256,
            &kek_column(&hb.kek_ids),
            revisions_column(&hb.applied_revisions)?,
            hb.ready,
            ts_to_micros(hb.started_at)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(())
    }

    async fn beat(
        &self,
        instance: InstanceId,
        kek_ids: &BTreeSet<KekId>,
        revisions: &RevisionVector,
        ready: bool,
    ) -> Result<(), RegistryError> {
        let updated = sqlx::query!(
            "UPDATE instance_heartbeats SET kek_ids = $2, applied_revisions = $3, ready = $4, \
             last_seen_at = now() WHERE instance_id = $1",
            to_uuid(instance.ulid()),
            &kek_column(kek_ids),
            revisions_column(revisions)?,
            ready
        )
        .execute(&self.pool)
        .await
        .map_err(db)?
        .rows_affected();
        if updated == 0 {
            return Err(RegistryError::NotRegistered(instance));
        }
        Ok(())
    }

    async fn live_instances(&self, ttl: Duration) -> Result<Vec<InstanceHeartbeat>, RegistryError> {
        let rows = sqlx::query!(
            "SELECT instance_id, role, binary_version, schema_sha256, kek_ids, applied_revisions, \
             ready, (extract(epoch from started_at) * 1000000)::bigint AS \"started_us!\", \
             (extract(epoch from last_seen_at) * 1000000)::bigint AS \"last_seen_us!\" \
             FROM instance_heartbeats \
             WHERE last_seen_at > now() - $1::bigint * interval '1 microsecond' \
             ORDER BY instance_id",
            ttl_micros(ttl)?
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                let instance = InstanceId::new(from_uuid(r.instance_id));
                let role = r
                    .role
                    .parse::<Role>()
                    .map_err(|e| db(format!("instance {instance}: role {e}")))?;
                let applied_revisions = serde_json::from_value(r.applied_revisions)
                    .map_err(|e| db(format!("instance {instance}: applied_revisions {e}")))?;
                Ok(InstanceHeartbeat {
                    instance,
                    role,
                    binary_version: r.binary_version,
                    schema_sha256: r.schema_sha256,
                    kek_ids: r.kek_ids.into_iter().map(KekId).collect(),
                    applied_revisions,
                    ready: r.ready,
                    started_at: ts_from_micros(r.started_us).map_err(db)?,
                    last_seen_at: ts_from_micros(r.last_seen_us).map_err(db)?,
                })
            })
            .collect()
    }

    async fn delete_expired(
        &self,
        lease: &LeaderLease,
        ttl: Duration,
    ) -> Result<u64, RegistryError> {
        let ttl = ttl_micros(ttl)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(RegistryError::Fenced)?;
        let deleted = sqlx::query!(
            "DELETE FROM instance_heartbeats \
             WHERE last_seen_at <= now() - $1::bigint * interval '1 microsecond'",
            ttl
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        tx.commit().await.map_err(db)?;
        Ok(deleted)
    }
}
