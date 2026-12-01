//! Idempotency record reads and the fenced expiry cleanup (design §8.11; plan D28, R3). Records
//! are written only by the issuing [`crate::keys::PgKeyRepo`] transactions.

use litellm_ports::idempotency::{
    IdemError, IdemOutcome, IdemState, IdempotencyKey, IdempotencyLedger, IdempotencyRepo,
    RETENTION,
};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::keys::KeyError;
use sqlx::{PgConnection, PgPool};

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

fn failed(e: impl std::fmt::Display) -> IdemError {
    IdemError(e.to_string())
}

/// Takes the slot of `k` inside the caller's transaction (design §8.11; plan P10 Task 5). The
/// slot is inserted unfinished; a live record of the same key makes the insert wait for the
/// holder's commit or rollback, then the digests are compared; an expired record is replaced.
/// A rolled-back transaction leaves no record, so the key can be retried.
pub async fn claim(conn: &mut PgConnection, k: &IdempotencyKey) -> Result<IdemOutcome, IdemError> {
    let retention = i64::try_from(RETENTION.as_micros()).map_err(failed)?;
    let taken = sqlx::query_scalar!(
        r#"INSERT INTO idempotency_keys (principal_id, key, request_sha256, completed, expires_at)
           VALUES ($1, $2, encode($3, 'hex'), false,
                   clock_timestamp() + $4::bigint * interval '1 microsecond')
           ON CONFLICT (principal_id, key) DO UPDATE
              SET request_sha256 = EXCLUDED.request_sha256, completed = false,
                  resource_id = NULL, response = NULL,
                  created_at = clock_timestamp(), expires_at = EXCLUDED.expires_at
            WHERE idempotency_keys.expires_at <= clock_timestamp()
           RETURNING true AS "taken!""#,
        k.principal_id,
        k.key,
        &k.request_sha256[..],
        retention
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(failed)?;
    if taken.is_some() {
        return Ok(IdemOutcome::Fresh);
    }
    let live = sqlx::query!(
        r#"SELECT request_sha256 = encode($3, 'hex') AS "same!", resource_id, response
             FROM idempotency_keys WHERE principal_id = $1 AND key = $2"#,
        k.principal_id,
        k.key,
        &k.request_sha256[..]
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(failed)?
    .ok_or_else(|| failed("idempotency record vanished while held"))?;
    if !live.same {
        return Ok(IdemOutcome::Mismatch);
    }
    let status = live
        .response
        .as_ref()
        .and_then(|response| response.get("status"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|status| u16::try_from(status).ok())
        .unwrap_or(0);
    let body = live
        .response
        .as_ref()
        .and_then(|response| response.get("body"))
        .filter(|body| !body.is_null())
        .cloned();
    Ok(IdemOutcome::Replay {
        resource_id: live.resource_id,
        status,
        body,
    })
}

/// Completes the record `claim` made, in the same transaction: the id of what the write made, the
/// status it answered and, only when the response carries no secret, its body.
pub async fn finish(
    conn: &mut PgConnection,
    k: &IdempotencyKey,
    resource_id: Option<&str>,
    status: u16,
    body: Option<&serde_json::Value>,
) -> Result<(), IdemError> {
    let response = serde_json::json!({"status": status, "body": body});
    let updated = sqlx::query!(
        "UPDATE idempotency_keys SET completed = true, resource_id = $3, response = $4
          WHERE principal_id = $1 AND key = $2",
        k.principal_id,
        k.key,
        resource_id,
        response
    )
    .execute(&mut *conn)
    .await
    .map_err(failed)?
    .rows_affected();
    if updated == 1 {
        Ok(())
    } else {
        Err(failed("idempotency record to finish is missing"))
    }
}

impl IdempotencyLedger for PgIdempotencyRepo {
    async fn begin(&self, k: &IdempotencyKey) -> Result<IdemOutcome, IdemError> {
        let mut tx = self.pool.begin().await.map_err(failed)?;
        let outcome = claim(&mut tx, k).await?;
        tx.commit().await.map_err(failed)?;
        Ok(outcome)
    }

    async fn complete(
        &self,
        k: &IdempotencyKey,
        status: u16,
        body: &serde_json::Value,
    ) -> Result<(), IdemError> {
        let mut tx = self.pool.begin().await.map_err(failed)?;
        finish(&mut tx, k, None, status, Some(body)).await?;
        tx.commit().await.map_err(failed)
    }

    async fn abandon(&self, k: &IdempotencyKey) -> Result<(), IdemError> {
        sqlx::query!(
            "DELETE FROM idempotency_keys WHERE principal_id = $1 AND key = $2 AND completed = false",
            k.principal_id,
            k.key
        )
        .execute(&self.pool)
        .await
        .map(|_| ())
        .map_err(failed)
    }
}
