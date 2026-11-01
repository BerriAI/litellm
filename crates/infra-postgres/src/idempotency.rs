//! Idempotency record reads and the fenced expiry cleanup (design §8.11; plan D28, R3). Records
//! are written only by the issuing [`crate::keys::PgKeyRepo`] transactions.

use litellm_ports::idempotency::{IdemState, IdempotencyKey, IdempotencyRepo};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::keys::KeyError;
use sqlx::PgPool;

use crate::jobs::fence;
use crate::pools::PgPools;

/// Idempotency records through the admin pool.
#[derive(Debug, Clone)]
pub struct PgIdempotencyRepo {
    pool: PgPool,
}

impl PgIdempotencyRepo {
    pub fn new(pools: &PgPools) -> PgIdempotencyRepo {
        PgIdempotencyRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> KeyError {
    KeyError::Persistence(e.to_string())
}

impl IdempotencyRepo for PgIdempotencyRepo {
    async fn lookup(&self, k: &IdempotencyKey) -> Result<IdemState, KeyError> {
        let live = sqlx::query!(
            r#"SELECT request_sha256 = encode($3, 'hex') AS "same!", resource_id, response
                 FROM idempotency_keys
                WHERE principal_id = $1 AND key = $2 AND expires_at > clock_timestamp()"#,
            k.principal_id,
            k.key,
            &k.request_sha256[..]
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(match live {
            None => IdemState::New,
            Some(r) if !r.same => IdemState::Mismatch,
            Some(r) => IdemState::InFlightOrCompleted {
                resource_id: r.resource_id,
                response: r.response,
            },
        })
    }

    async fn delete_expired(&self, lease: &LeaderLease) -> Result<u64, KeyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        fence(&mut tx, lease).await.map_err(KeyError::Fenced)?;
        let deleted =
            sqlx::query!("DELETE FROM idempotency_keys WHERE expires_at < clock_timestamp()")
                .execute(&mut *tx)
                .await
                .map_err(persistence)?
                .rows_affected();
        tx.commit().await.map_err(persistence)?;
        Ok(deleted)
    }
}
