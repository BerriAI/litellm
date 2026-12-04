//! End users (design §6.1, §8.2 lock order ②; plan D15, D16, R1).
//!
//! `get` and `resolve_end_user` run on the admission pool (they are on the request path, before
//! the Redis step); `block` is an administrative write on the admin pool. The spans
//! `end_users.get` and `end_users.resolve_txn` (with `db.statements`, `BEGIN` counted) make the
//! request-path round trips observable.

use std::sync::Arc;

use litellm_domain::ids::{EndUserId, EndUserRef, OrgId};
use litellm_domain::limits::LimitPolicy;
use litellm_ports::clock::IdGen;
use litellm_ports::end_users::{EndUserError, EndUserRepo, EndUserRow, NOTIFY_CHANNEL};
use litellm_ports::tenancy::AuditEntry;
use sqlx::{PgConnection, PgPool};
use tracing::Instrument;
use tracing::field::Empty;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit};

/// [`EndUserRepo`] over the admission pool (request path) and the admin pool (writes); new end
/// user and alert ids come from `ids` (D5).
#[derive(Clone)]
pub struct PgEndUserRepo {
    admission: PgPool,
    admin: PgPool,
    ids: Arc<dyn IdGen>,
}

impl std::fmt::Debug for PgEndUserRepo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgEndUserRepo").finish_non_exhaustive()
    }
}

impl PgEndUserRepo {
    pub fn new(pools: &PgPools, ids: Arc<dyn IdGen>) -> PgEndUserRepo {
        PgEndUserRepo {
            admission: pools.admission().clone(),
            admin: pools.admin().clone(),
            ids,
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> EndUserError {
    EndUserError::Persistence(e.to_string())
}

/// The row of a stored end user from its columns.
fn row(
    org: OrgId,
    ext: &EndUserRef,
    id: Uuid,
    policy: Option<serde_json::Value>,
    blocked: bool,
    version: i64,
) -> Result<EndUserRow, EndUserError> {
    let policy = policy
        .map(serde_json::from_value::<LimitPolicy>)
        .transpose()
        .map_err(|e| persistence(format!("end user {id}: unreadable limit_policy: {e}")))?;
    Ok(EndUserRow {
        id: EndUserId::new(from_uuid(id)),
        org,
        external_id: ext.clone(),
        policy,
        blocked,
        version: u64::try_from(version).map_err(persistence)?,
    })
}

async fn select(
    conn: &mut PgConnection,
    org: OrgId,
    ext: &EndUserRef,
) -> Result<Option<EndUserRow>, EndUserError> {
    let found = sqlx::query!(
        "SELECT id, COALESCE(limit_policy, (SELECT p.policy FROM limit_policy_templates p WHERE p.id = end_users.limit_template_id AND p.deleted_at IS NULL)) AS limit_policy, blocked, version FROM end_users
          WHERE org_id = $1 AND external_id = $2",
        to_uuid(org.ulid()),
        ext.as_str()
    )
    .fetch_optional(conn)
    .await
    .map_err(persistence)?;
    found
        .map(|r| row(org, ext, r.id, r.limit_policy, r.blocked, r.version))
        .transpose()
}

/// Queues the end-user change notification of `id` (delivered when the caller's transaction
/// commits); every end-user write calls it in its own transaction (D16). Payload
/// `{"org_id":"<ulid>","external_id":"<identity>"}` (`EndUserNotification::from_payload`).
pub(crate) async fn notify_end_user(
    conn: &mut PgConnection,
    org: OrgId,
    id: EndUserId,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "SELECT pg_notify($1, json_build_object('org_id', $2::text, 'external_id', external_id)::text)
           FROM end_users WHERE id = $3",
        NOTIFY_CHANNEL,
        org.to_string(),
        to_uuid(id.ulid())
    )
    .fetch_all(conn)
    .await
    .map(|_| ())
}

/// The outcome of the insert-or-count statement.
struct Inserted {
    row: Option<EndUserRow>,
    used: Option<i32>,
    cap: Option<i32>,
}

/// S1 (D15, lock order C2: organization, then its quota row): takes `FOR KEY SHARE` on the live
/// organization row, which is re-checked after waiting under READ COMMITTED, so an organization
/// deleted concurrently yields no row and nothing is created or counted; then locks the quota
/// row (its key comes from the organization CTE, so the organization is locked first), inserts
/// the identity while `used < end_user_cap` with no policy of its own (it inherits the
/// organization default, D15-a), and counts it only when this call inserted it.
async fn insert_counted(
    conn: &mut PgConnection,
    org: OrgId,
    ext: &EndUserRef,
    id: Uuid,
) -> Result<Inserted, EndUserError> {
    let r = sqlx::query!(
        r#"WITH o AS (SELECT id, end_user_cap FROM organizations
                       WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE),
                q AS (SELECT used FROM org_end_user_quota
                       WHERE org_id = (SELECT id FROM o) FOR UPDATE),
                ins AS (INSERT INTO end_users (id, org_id, external_id)
                        SELECT $2, $1, $3 FROM q, o
                         WHERE q.used < o.end_user_cap
                        ON CONFLICT (org_id, external_id) DO NOTHING
                        RETURNING id, blocked, version),
                upd AS (UPDATE org_end_user_quota SET used = used + 1
                         WHERE org_id = $1 AND EXISTS (SELECT 1 FROM ins))
           SELECT (SELECT id FROM ins) AS "id?", (SELECT blocked FROM ins) AS "blocked?",
                  (SELECT version FROM ins) AS "version?",
                  (SELECT used FROM q) AS "used?", (SELECT end_user_cap FROM o) AS "cap?""#,
        to_uuid(org.ulid()),
        id,
        ext.as_str()
    )
    .fetch_one(conn)
    .await
    .map_err(persistence)?;
    let inserted = match (r.id, r.blocked, r.version) {
        (Some(id), Some(blocked), Some(version)) => {
            Some(row(org, ext, id, None, blocked, version)?)
        }
        _ => None,
    };
    Ok(Inserted {
        row: inserted,
        used: r.used,
        cap: r.cap,
    })
}

/// S3: the capacity alert, at most one per organization and UTC hour (dedup key, R10).
async fn capacity_alert(
    conn: &mut PgConnection,
    event_id: Uuid,
    org: OrgId,
    used: i32,
    cap: i32,
) -> Result<(), EndUserError> {
    sqlx::query!(
        r#"INSERT INTO event_outbox (event_id, kind, org_id, metadata, dedup_key)
           VALUES ($1, 'end_user_capacity', $2,
                   jsonb_build_object('org_id', $3::text, 'used', $4::integer,
                                      'end_user_cap', $5::integer),
                   'end_user_capacity:' || $3::text || ':'
                     || to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24'))
           ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING"#,
        event_id,
        to_uuid(org.ulid()),
        org.to_string(),
        used,
        cap
    )
    .execute(conn)
    .await
    .map(|_| ())
    .map_err(persistence)
}

/// The resolve transaction; `statements` counts what was sent (`BEGIN` included).
async fn resolve(
    pool: &PgPool,
    ids: &dyn IdGen,
    org: OrgId,
    ext: &EndUserRef,
    statements: &mut u64,
) -> Result<EndUserRow, EndUserError> {
    let mut tx = pool.begin().await.map_err(persistence)?;
    *statements += 1;
    let inserted = insert_counted(&mut tx, org, ext, to_uuid(ids.ulid())).await?;
    *statements += 1;
    if let Some(created) = inserted.row {
        tx.commit().await.map_err(persistence)?;
        tracing::info!(org = %org, end_user = %created.id, "end user created");
        return Ok(created);
    }
    // Not inserted: the organization is gone (deleted or never existed), or the identity exists
    // (created concurrently, counted by its creator), or the organization is at its cap.
    let (Some(used), Some(cap)) = (inserted.used, inserted.cap) else {
        return Err(EndUserError::NotFound);
    };
    let existing = select(&mut tx, org, ext).await?;
    *statements += 1;
    if let Some(found) = existing {
        tx.commit().await.map_err(persistence)?;
        return Ok(found);
    }
    if used < cap {
        // Below the cap the insert can only have conflicted with an existing row, which the
        // lookup did not find: it was removed in between.
        return Err(EndUserError::NotFound);
    }
    capacity_alert(&mut tx, to_uuid(ids.ulid()), org, used, cap).await?;
    *statements += 1;
    tx.commit().await.map_err(persistence)?;
    tracing::warn!(org = %org, used, cap, "end-user capacity exceeded");
    Err(EndUserError::CapacityExceeded)
}

impl EndUserRepo for PgEndUserRepo {
    async fn get(&self, org: OrgId, ext: &EndUserRef) -> Result<Option<EndUserRow>, EndUserError> {
        let span = tracing::info_span!("end_users.get");
        async {
            let mut conn = self.admission.acquire().await.map_err(persistence)?;
            select(&mut conn, org, ext).await
        }
        .instrument(span)
        .await
    }

    async fn resolve_end_user(
        &self,
        org: OrgId,
        ext: &EndUserRef,
    ) -> Result<EndUserRow, EndUserError> {
        let span = tracing::info_span!("end_users.resolve_txn", db.statements = Empty);
        let mut statements = 0;
        let result = resolve(&self.admission, &*self.ids, org, ext, &mut statements)
            .instrument(span.clone())
            .await;
        span.record("db.statements", statements);
        result
    }

    async fn block(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        ext: &EndUserRef,
        blocked: bool,
    ) -> Result<(), EndUserError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        let found = sqlx::query!(
            r#"WITH cur AS (SELECT id, blocked FROM end_users
                             WHERE org_id = $1 AND external_id = $2 FOR UPDATE),
                    upd AS (UPDATE end_users e SET blocked = $3, version = e.version + 1
                              FROM cur WHERE e.id = cur.id AND cur.blocked <> $3
                            RETURNING e.id)
               SELECT cur.id AS "id!", EXISTS (SELECT 1 FROM upd) AS "changed!" FROM cur"#,
            to_uuid(org.ulid()),
            ext.as_str(),
            blocked
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(EndUserError::NotFound)?;
        if found.changed {
            let id = EndUserId::new(from_uuid(found.id));
            let what = Audited {
                action: if blocked {
                    "end_user.block"
                } else {
                    "end_user.unblock"
                },
                target_kind: "end_user",
                target_id: id.to_string(),
                org: Some(org),
                team: None,
            };
            write_audit(&mut tx, audit, what)
                .await
                .map_err(persistence)?;
            notify_end_user(&mut tx, org, id)
                .await
                .map_err(persistence)?;
            tx.commit().await.map_err(persistence)?;
            tracing::info!(org = %org, end_user = %id, blocked, "end user block state changed");
        }
        Ok(())
    }
}
