//! The standalone `audit_log` writer (design §6.1).

use futures_util::future::BoxFuture;
use litellm_ports::audit::{AuditEntry, AuditError, AuditSink};
use sqlx::PgPool;

use crate::ids::to_uuid;
use crate::pools::PgPools;

/// Audit rows through the admin pool.
#[derive(Debug, Clone)]
pub struct PgAuditSink {
    pool: PgPool,
}

impl PgAuditSink {
    pub fn new(pools: &PgPools) -> PgAuditSink {
        PgAuditSink {
            pool: pools.admin().clone(),
        }
    }
}

impl AuditSink for PgAuditSink {
    fn record(&self, entry: AuditEntry) -> BoxFuture<'_, Result<(), AuditError>> {
        Box::pin(async move {
            sqlx::query!(
                "INSERT INTO audit_log
                   (id, actor_kind, actor_id, action, target_kind, target_id, org_id, details)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                to_uuid(entry.id.ulid()),
                entry.actor_kind.name(),
                entry.actor_id,
                entry.action,
                entry.target_kind,
                entry.target_id,
                entry.org.map(|org| to_uuid(org.ulid())),
                entry.details,
            )
            .execute(&self.pool)
            .await
            .map(|_| ())
            .map_err(|error| {
                tracing::error!(event = "audit_write_failed", %error);
                AuditError::Persistence
            })
        })
    }
}
