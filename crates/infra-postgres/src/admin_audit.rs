//! Reads of `audit_log` for the management API (design §8.9, §8.11.8; plan P10 Task 5b). The
//! visibility predicate is part of the query: a platform scope reads every row, an organization
//! scope its organizations' rows (rows without an organization stay platform-only).

use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{EventId, OrgId};
use litellm_ports::audit::{AuditError, AuditFilter, AuditReadRepo, AuditRow};
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;

/// Audit reads through the admin pool.
#[derive(Debug, Clone)]
pub struct PgAuditReadRepo {
    pool: PgPool,
}

impl PgAuditReadRepo {
    pub fn new(pools: &PgPools) -> PgAuditReadRepo {
        PgAuditReadRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn failed(error: impl std::fmt::Display) -> AuditError {
    tracing::error!(event = "audit_read_failed", %error);
    AuditError::Persistence
}

/// `(every row, the organizations)`; `None` when the scope reads no audit row.
fn reach(scope: &VisibleScope) -> Option<(bool, Vec<Uuid>)> {
    let orgs = |orgs: &std::collections::BTreeSet<OrgId>| {
        orgs.iter().map(|o| to_uuid(o.ulid())).collect::<Vec<_>>()
    };
    match scope {
        VisibleScope::Platform => Some((true, Vec::new())),
        VisibleScope::Orgs(o) | VisibleScope::Scoped { orgs: o, .. } if !o.is_empty() => {
            Some((false, orgs(o)))
        }
        _ => None,
    }
}

struct Raw {
    id: Uuid,
    at_us: i64,
    actor_kind: String,
    actor_id: String,
    action: String,
    target_kind: String,
    target_id: String,
    org_id: Option<Uuid>,
    details: serde_json::Value,
}

fn row_of(raw: Raw) -> Result<AuditRow, AuditError> {
    Ok(AuditRow {
        id: EventId::new(from_uuid(raw.id)),
        at: ts_from_micros(raw.at_us).map_err(failed)?,
        actor_kind: raw.actor_kind,
        actor_id: raw.actor_id,
        action: raw.action,
        target_kind: raw.target_kind,
        target_id: raw.target_id,
        org: raw.org_id.map(|o| OrgId::new(from_uuid(o))),
        details: raw.details,
    })
}

impl AuditReadRepo for PgAuditReadRepo {
    async fn list(
        &self,
        scope: &VisibleScope,
        filter: &AuditFilter,
        after: Option<(jiff::Timestamp, EventId)>,
        limit: u32,
    ) -> Result<Vec<AuditRow>, AuditError> {
        let Some((platform, orgs)) = reach(scope) else {
            return Ok(Vec::new());
        };
        let (after_us, after_id) = match after {
            Some((at, id)) => (Some(ts_to_micros(at)), Some(to_uuid(id.ulid()))),
            None => (None, None),
        };
        let rows = sqlx::query!(
            r#"SELECT id, (extract(epoch from at) * 1000000)::bigint AS "at_us!", actor_kind, actor_id,
                      action, target_kind, target_id, org_id, details
                 FROM audit_log
                WHERE ($1 OR org_id = ANY($2))
                  AND at >= timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
                  AND at <= timestamptz 'epoch' + $4::bigint * interval '1 microsecond'
                  AND ($5::uuid IS NULL OR org_id = $5)
                  AND ($6::text IS NULL OR actor_id = $6)
                  AND ($7::text IS NULL OR target_kind = $7)
                  AND ($8::text IS NULL OR target_id = $8)
                  AND ($9::text IS NULL OR action = $9)
                  AND ($10::bigint IS NULL
                       OR (at, id) < (timestamptz 'epoch' + $10::bigint * interval '1 microsecond', $11::uuid))
                ORDER BY at DESC, id DESC
                LIMIT $12"#,
            platform,
            &orgs,
            ts_to_micros(filter.from),
            ts_to_micros(filter.to),
            filter.org.map(|o| to_uuid(o.ulid())),
            filter.actor_id,
            filter.target_kind,
            filter.target_id,
            filter.action,
            after_us,
            after_id,
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(failed)?;
        rows.into_iter()
            .map(|r| {
                row_of(Raw {
                    id: r.id,
                    at_us: r.at_us,
                    actor_kind: r.actor_kind,
                    actor_id: r.actor_id,
                    action: r.action,
                    target_kind: r.target_kind,
                    target_id: r.target_id,
                    org_id: r.org_id,
                    details: r.details,
                })
            })
            .collect()
    }

    async fn get(&self, scope: &VisibleScope, id: EventId) -> Result<Option<AuditRow>, AuditError> {
        let Some((platform, orgs)) = reach(scope) else {
            return Ok(None);
        };
        let row = sqlx::query!(
            r#"SELECT id, (extract(epoch from at) * 1000000)::bigint AS "at_us!", actor_kind, actor_id,
                      action, target_kind, target_id, org_id, details
                 FROM audit_log
                WHERE id = $1 AND ($2 OR org_id = ANY($3))"#,
            to_uuid(id.ulid()),
            platform,
            &orgs
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(failed)?;
        row.map(|r| {
            row_of(Raw {
                id: r.id,
                at_us: r.at_us,
                actor_kind: r.actor_kind,
                actor_id: r.actor_id,
                action: r.action,
                target_kind: r.target_kind,
                target_id: r.target_id,
                org_id: r.org_id,
                details: r.details,
            })
        })
        .transpose()
    }
}
