//! Key issuance, rotation, claim and state writes (design §6.1, §8.11.3; plan Task 16): each
//! method is one transaction. Issuing methods take the idempotency slot first, lock the key's
//! parents `FOR KEY SHARE` in the global order (organization → team → project → owner user →
//! covering membership or ServiceAccount) and re-check them, then lock keys `FOR UPDATE` in id
//! order; the state change goes through `domain::state::api_key::transition`. Only the key's
//! hash and prefix are written; a successor row is copied from its predecessor row.

use std::str::FromStr;

use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::authz::Role;
use litellm_domain::authz::Target;
use litellm_domain::ids::{AgentId, ApiKeyId, EventId, OrgId, ServiceAccountId, TeamId, UserId};
use litellm_domain::keys::{KeyTimes, lifecycle_due};
use litellm_domain::state::api_key::{
    ApiKeyEvent, ApiKeyState, BlockReason, KeyCascade, transition,
};
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::keys::{
    DueKey, IssuedSecret, KeyError, KeyNetworkUse, KeyOwner, KeyRepo, KeyWrite, NewKey,
    ReplaceScope, ServiceAccountInfo, StoredKey, TeamTags,
};
use sqlx::{PgConnection, PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::idempotency::{claim, finish};
use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::tenancy::{Audited, bump_org, key_state, record};

/// Key persistence through the admin pool.
#[derive(Debug, Clone)]
pub struct PgKeyRepo {
    pool: PgPool,
}

impl PgKeyRepo {
    pub fn new(pools: &PgPools) -> PgKeyRepo {
        PgKeyRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> KeyError {
    KeyError::Persistence(e.to_string())
}

/// Foreign key → `NotFound`, check → `Validation`, anything else → `Persistence`.
fn write_error(e: sqlx::Error) -> KeyError {
    let classified = e.as_database_error().and_then(|d| {
        let constraint = d.constraint().unwrap_or_default().to_owned();
        match d.code().as_deref() {
            Some("23503") => Some(KeyError::NotFound),
            Some("23514") => Some(KeyError::Validation(constraint)),
            _ => None,
        }
    });
    classified.unwrap_or_else(|| persistence(e))
}

fn key_id(u: Uuid) -> ApiKeyId {
    ApiKeyId::new(from_uuid(u))
}

fn ts(us: Option<i64>) -> Result<Option<Timestamp>, KeyError> {
    us.map(ts_from_micros).transpose().map_err(persistence)
}

async fn begin(pool: &PgPool) -> Result<Transaction<'static, Postgres>, KeyError> {
    pool.begin().await.map_err(persistence)
}

async fn commit(tx: Transaction<'_, Postgres>) -> Result<(), KeyError> {
    tx.commit().await.map_err(persistence)
}

/// Takes the caller's idempotency slot for `resource` as the transaction's first write. A live
/// record of the same key ends the issue: same request → `SecretAlreadyIssued` (the committed
/// key), different request → `IdempotencyMismatch`. An expired record is replaced. A concurrent
/// issue under the same key waits here until the first one commits or rolls back.
async fn take_slot(
    conn: &mut PgConnection,
    idem: &IdempotencyKey,
    resource: ApiKeyId,
) -> Result<(), KeyError> {
    let found = claim(&mut *conn, idem).await.map_err(persistence)?;
    match found {
        IdemOutcome::Fresh => {
            // The response carries the key plaintext: only the status and the id are kept.
            finish(&mut *conn, idem, Some(&resource.to_string()), 201, None)
                .await
                .map_err(persistence)
        }
        IdemOutcome::Mismatch => Err(KeyError::IdempotencyMismatch),
        IdemOutcome::Replay { resource_id, .. } => {
            let key = resource_id
                .as_deref()
                .map(ApiKeyId::from_str)
                .transpose()
                .map_err(persistence)?
                .ok_or_else(|| persistence("idempotency record without a key id"))?;
            Err(KeyError::SecretAlreadyIssued { key })
        }
    }
}

/// The owner columns of a key row.
#[derive(Debug, Clone, Copy)]
enum OwnerCols {
    User(Uuid),
    ServiceAccount(Uuid),
}

/// What a key hangs off: the rows its issue locks `FOR KEY SHARE`.
#[derive(Debug, Clone, Copy)]
struct Parents {
    org: Uuid,
    team: Uuid,
    project: Option<Uuid>,
    owner: OwnerCols,
}

/// A live key row, read without a lock (its parents and owner never change).
struct KeyRow {
    parents: Parents,
    bound_role: Option<String>,
    predecessor: Option<Uuid>,
    state: ApiKeyState,
    allowed_tags: Vec<String>,
    default_tags: Vec<String>,
    allowed_cidrs: Option<Vec<IpNet>>,
    allowed_routes: Option<Vec<String>>,
}

impl KeyRow {
    fn owner(&self) -> Result<KeyOwner, KeyError> {
        match self.parents.owner {
            OwnerCols::User(u) => Ok(KeyOwner::User(UserId::new(from_uuid(u)))),
            OwnerCols::ServiceAccount(s) => {
                let role = self
                    .bound_role
                    .as_deref()
                    .ok_or_else(|| persistence("ServiceAccount key without bound role"))
                    .and_then(|r| Role::from_str(r).map_err(persistence))?;
                Ok(KeyOwner::ServiceAccount(
                    ServiceAccountId::new(from_uuid(s)),
                    role,
                ))
            }
        }
    }
}

fn owner_cols(user: Option<Uuid>, sa: Option<Uuid>) -> Result<OwnerCols, KeyError> {
    match (user, sa) {
        (Some(u), None) => Ok(OwnerCols::User(u)),
        (None, Some(s)) => Ok(OwnerCols::ServiceAccount(s)),
        _ => Err(persistence("key row without exactly one owner")),
    }
}

async fn key_row(conn: &mut PgConnection, id: ApiKeyId) -> Result<KeyRow, KeyError> {
    let r = sqlx::query!(
        "SELECT org_id, team_id, project_id, owner_user_id, owner_service_account_id, bound_role,
                predecessor_key_id, state, block_reasons, allowed_tags, default_tags,
                allowed_cidrs::text[] AS \"allowed_cidrs?\", allowed_routes AS \"allowed_routes?\"
           FROM api_keys WHERE id = $1 AND deleted_at IS NULL",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(persistence)?
    .ok_or(KeyError::NotFound)?;
    Ok(KeyRow {
        parents: Parents {
            org: r.org_id,
            team: r.team_id,
            project: r.project_id,
            owner: owner_cols(r.owner_user_id, r.owner_service_account_id)?,
        },
        bound_role: r.bound_role,
        predecessor: r.predecessor_key_id,
        state: key_state(&r.state, &r.block_reasons)?,
        allowed_tags: r.allowed_tags,
        default_tags: r.default_tags,
        allowed_cidrs: r
            .allowed_cidrs
            .map(|nets| {
                nets.iter()
                    .map(|n| n.parse::<IpNet>().map_err(persistence))
                    .collect()
            })
            .transpose()?,
        allowed_routes: r.allowed_routes,
    })
}

/// Takes `FOR KEY SHARE` on the key's parents in the global lock order and re-checks them: the
/// organization, team and project live (`NotFound`), the owner user `active` with a membership
/// covering the key's team or project, or the owning ServiceAccount `active` in the team
/// (`OwnerUnavailable`). A cascade holding one of them `FOR UPDATE` makes this wait and then see
/// the parent gone.
async fn lock_parents(conn: &mut PgConnection, p: &Parents) -> Result<(), KeyError> {
    let org = sqlx::query_scalar!(
        "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
        p.org
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?;
    let team = sqlx::query_scalar!(
        "SELECT id FROM teams WHERE id = $1 AND org_id = $2 AND deleted_at IS NULL FOR KEY SHARE",
        p.team,
        p.org
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?;
    if org.is_none() || team.is_none() {
        return Err(KeyError::NotFound);
    }
    if let Some(project) = p.project {
        sqlx::query_scalar!(
            "SELECT id FROM projects WHERE id = $1 AND team_id = $2 AND deleted_at IS NULL
                FOR KEY SHARE",
            project,
            p.team
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .ok_or(KeyError::NotFound)?;
    }
    let available = match p.owner {
        OwnerCols::User(user) => {
            let status = sqlx::query_scalar!(
                "SELECT status FROM users WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
                user
            )
            .fetch_optional(&mut *conn)
            .await
            .map_err(persistence)?;
            let covering = sqlx::query_scalar!(
                "SELECT id FROM memberships
                  WHERE user_id = $1 AND org_id = $2
                    AND (team_id IS NULL
                         OR (team_id = $3 AND (project_id IS NULL OR project_id = $4)))
                  ORDER BY id FOR KEY SHARE",
                user,
                p.org,
                p.team,
                p.project
            )
            .fetch_all(&mut *conn)
            .await
            .map_err(persistence)?;
            status.as_deref() == Some("active") && !covering.is_empty()
        }
        OwnerCols::ServiceAccount(sa) => {
            let status = sqlx::query_scalar!(
                "SELECT status FROM service_accounts
                  WHERE id = $1 AND team_id = $2 AND deleted_at IS NULL FOR KEY SHARE",
                sa,
                p.team
            )
            .fetch_optional(&mut *conn)
            .await
            .map_err(persistence)?;
            status.as_deref() == Some("active")
        }
    };
    if available {
        Ok(())
    } else {
        Err(KeyError::OwnerUnavailable)
    }
}

/// A key locked `FOR UPDATE`.
struct Locked {
    id: Uuid,
    state: ApiKeyState,
    claim_expires_at: Option<Timestamp>,
}

/// Locks `ids` (live keys) in id order.
async fn lock_keys(conn: &mut PgConnection, ids: &[Uuid]) -> Result<Vec<Locked>, KeyError> {
    sqlx::query!(
        r#"SELECT id, state, block_reasons,
                  (extract(epoch from claim_expires_at) * 1000000)::bigint AS "claim_expires_us"
             FROM api_keys WHERE id = ANY($1) AND deleted_at IS NULL
            ORDER BY id FOR UPDATE"#,
        ids
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?
    .into_iter()
    .map(|r| {
        Ok(Locked {
            id: r.id,
            state: key_state(&r.state, &r.block_reasons)?,
            claim_expires_at: ts(r.claim_expires_us)?,
        })
    })
    .collect()
}

/// The pending claims of `predecessor` other than `known`.
async fn pending_of(
    conn: &mut PgConnection,
    predecessor: Uuid,
    known: &[Uuid],
) -> Result<Vec<Uuid>, KeyError> {
    sqlx::query_scalar!(
        "SELECT id FROM api_keys
          WHERE predecessor_key_id = $1 AND state = 'pending_claim' AND NOT (id = ANY($2))",
        predecessor,
        known
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)
}

fn find(locked: &[Locked], id: Uuid) -> Result<&Locked, KeyError> {
    locked.iter().find(|k| k.id == id).ok_or(KeyError::NotFound)
}

fn moved(from: &ApiKeyState, event: &ApiKeyEvent) -> Result<ApiKeyState, KeyError> {
    transition(from, event).map_err(KeyError::InvalidTransition)
}

/// Writes a key's new state; `grace_until` is set when given.
async fn set_state(
    conn: &mut PgConnection,
    id: Uuid,
    to: &ApiKeyState,
    grace_until: Option<Timestamp>,
) -> Result<(), KeyError> {
    let (status, reasons) = to.to_parts();
    let reasons: Vec<String> = reasons.iter().map(|r| r.name().to_owned()).collect();
    sqlx::query!(
        "UPDATE api_keys
            SET state = $2, block_reasons = $3,
                grace_until = COALESCE(timestamptz 'epoch' + $4::bigint * interval '1 microsecond',
                                       grace_until),
                version = version + 1, updated_at = now()
          WHERE id = $1",
        id,
        status.name(),
        &reasons,
        grace_until.map(ts_to_micros)
    )
    .execute(conn)
    .await
    .map(|_| ())
    .map_err(write_error)
}

/// One `key_lifecycle` outbox event: ids and time only, never key material.
struct Lifecycle<'a> {
    id: EventId,
    org: Uuid,
    team: Uuid,
    key: ApiKeyId,
    predecessor: Option<ApiKeyId>,
    /// Pending claims revoked by the same write.
    revoked: &'a [ApiKeyId],
    event: &'a str,
    at: Timestamp,
}

async fn lifecycle(conn: &mut PgConnection, e: Lifecycle<'_>) -> Result<(), KeyError> {
    let revoked: Vec<String> = e.revoked.iter().map(ApiKeyId::to_string).collect();
    sqlx::query!(
        "INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
         VALUES ($1, 'key_lifecycle', $2, $3,
                 jsonb_build_object('key_id', $4::text, 'predecessor_key_id', $5::text,
                                    'revoked_key_ids', to_jsonb($6::text[]),
                                    'event', $7::text, 'at', $8::text))",
        to_uuid(e.id.ulid()),
        e.org,
        e.team,
        e.key.to_string(),
        e.predecessor.map(|p| p.to_string()),
        &revoked,
        e.event,
        e.at.to_string()
    )
    .execute(conn)
    .await
    .map(|_| ())
    .map_err(persistence)
}

/// The audit row of a management write on `key`, plus the revision bump of its organization.
async fn audit_and_bump(
    conn: &mut PgConnection,
    w: &KeyWrite,
    action: &str,
    key: ApiKeyId,
    p: &Parents,
) -> Result<(), KeyError> {
    let what = Audited {
        action,
        target_kind: "key",
        target_id: key.to_string(),
        org: Some(OrgId::new(from_uuid(p.org))),
        team: Some(TeamId::new(from_uuid(p.team))),
    };
    record(&mut *conn, &w.audit, what).await?;
    bump_org(conn, OrgId::new(from_uuid(p.org))).await?;
    Ok(())
}

/// Copies `predecessor` into the successor `new_id`: same organization, team, project, owner,
/// bound role and settings, and the same lineage root (the key-level budget accounts and
/// rate-limit counters stay the lineage's, E-FR-1 ②). The limit policy is not copied: it lives on
/// the lineage root row only (E-FR-2). `secret` and `issued_at` are set for a rotation (state
/// `active`, `next_rotation_at` restarts) and absent for a pending claim (`claim_expires_at`); a
/// predecessor that already has a pending claim keeps it (`false`).
async fn insert_successor(
    conn: &mut PgConnection,
    predecessor: Uuid,
    new_id: ApiKeyId,
    issue: Option<(&IssuedSecret, Timestamp)>,
    claim_expires_at: Option<Timestamp>,
) -> Result<bool, KeyError> {
    let (hash, prefix, issued_us) = match issue {
        Some((s, at)) => (
            Some(s.hash.0.to_vec()),
            Some(s.prefix.to_string()),
            Some(ts_to_micros(at)),
        ),
        None => (None, None, None),
    };
    let inserted = sqlx::query_scalar!(
        "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, project_id, state,
                               owner_user_id, owner_service_account_id, bound_role, name,
                               key_hash, key_prefix, issued_at, scopes, allowed_models,
                               allowed_prompts, allowed_search_tools, policies, allowed_tags, default_tags,
                               end_user_sources, priority_class, kind,
                               origin, expires_at, predecessor_key_id, claim_expires_at,
                               rotation_interval_s, next_rotation_at, allowed_cidrs,
                               allowed_routes, agent_id, allowed_cache_controls)
         SELECT $1, lineage_root_id, org_id, team_id, project_id,
                CASE WHEN $4::bigint IS NULL THEN 'pending_claim' ELSE 'active' END,
                owner_user_id, owner_service_account_id, bound_role, name, $2, $3,
                timestamptz 'epoch' + $4::bigint * interval '1 microsecond',
                scopes, allowed_models, allowed_prompts, allowed_search_tools, policies, allowed_tags, default_tags,
                end_user_sources, priority_class, kind, origin, expires_at, id,
                timestamptz 'epoch' + $5::bigint * interval '1 microsecond', rotation_interval_s,
                timestamptz 'epoch' + $4::bigint * interval '1 microsecond'
                  + rotation_interval_s * interval '1 second',
                allowed_cidrs, allowed_routes, agent_id, allowed_cache_controls
           FROM api_keys WHERE id = $6
         ON CONFLICT (predecessor_key_id) WHERE state = 'pending_claim' DO NOTHING
         RETURNING id",
        to_uuid(new_id.ulid()),
        hash,
        prefix,
        issued_us,
        claim_expires_at.map(ts_to_micros),
        predecessor
    )
    .fetch_optional(conn)
    .await
    .map_err(write_error)?;
    Ok(inserted.is_some())
}

impl KeyRepo for PgKeyRepo {
    async fn gated_networks(&self, org: Option<OrgId>) -> Result<Vec<KeyNetworkUse>, KeyError> {
        let rows = sqlx::query!(
            r#"SELECT id, org_id,
                      coalesce(cardinality(allowed_cidrs) > 0, false) AS "cidrs!",
                      coalesce(cardinality(allowed_routes) > 0, false) AS "routes!"
                 FROM api_keys
                WHERE deleted_at IS NULL AND state NOT IN ('revoked', 'expired')
                  AND ($1::uuid IS NULL OR org_id = $1)
                  AND (cardinality(allowed_cidrs) > 0 OR cardinality(allowed_routes) > 0)
                ORDER BY id"#,
            org.map(|o| to_uuid(o.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| KeyNetworkUse {
                key: key_id(r.id),
                org: OrgId::new(from_uuid(r.org_id)),
                cidrs: r.cidrs,
                routes: r.routes,
            })
            .collect())
    }

    async fn load(&self, id: ApiKeyId) -> Result<StoredKey, KeyError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        let row = key_row(&mut conn, id).await?;
        let owner = row.owner()?;
        let p = row.parents;
        Ok(StoredKey {
            target: Target {
                org: Some(OrgId::new(from_uuid(p.org))),
                team: Some(TeamId::new(from_uuid(p.team))),
                project: p
                    .project
                    .map(|u| litellm_domain::ids::ProjectId::new(from_uuid(u))),
                owner_user: match owner {
                    KeyOwner::User(u) => Some(u),
                    KeyOwner::ServiceAccount(..) => None,
                },
                key: Some(id),
                provider_scope: None,
                owner_reach: None,
            },
            owner,
            predecessor: row.predecessor.map(key_id),
            state: row.state,
            allowed_tags: row.allowed_tags,
            default_tags: row.default_tags,
            allowed_cidrs: row.allowed_cidrs,
            allowed_routes: row.allowed_routes,
        })
    }

    async fn team_tags(&self, team: TeamId) -> Result<TeamTags, KeyError> {
        let r = sqlx::query!(
            r#"SELECT t.allowed_tags,
                      ARRAY(SELECT g.name FROM tags g
                             WHERE g.org_id = t.org_id AND g.deleted_at IS NULL) AS "registered!"
                 FROM teams t WHERE t.id = $1 AND t.deleted_at IS NULL"#,
            to_uuid(team.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(KeyError::NotFound)?;
        Ok(TeamTags {
            allowed: r.allowed_tags.into_iter().collect(),
            registered: r.registered.into_iter().collect(),
        })
    }

    async fn agent_owner(&self, agent: AgentId) -> Result<Option<OrgId>, KeyError> {
        let r = sqlx::query!(
            "SELECT owner_org FROM agents WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(agent.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(KeyError::NotFound)?;
        Ok(r.owner_org.map(|o| OrgId::new(from_uuid(o))))
    }

    async fn service_account(&self, id: ServiceAccountId) -> Result<ServiceAccountInfo, KeyError> {
        let r = sqlx::query!(
            "SELECT team_id, role FROM service_accounts WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(KeyError::NotFound)?;
        Ok(ServiceAccountInfo {
            team: TeamId::new(from_uuid(r.team_id)),
            role: Role::from_str(&r.role).map_err(persistence)?,
        })
    }

    async fn due_keys(
        &self,
        now: Timestamp,
        after: Option<(Timestamp, ApiKeyId)>,
        limit: u32,
    ) -> Result<Vec<DueKey>, KeyError> {
        let (after_us, after_id) = match after {
            Some((at, id)) => (Some(ts_to_micros(at)), Some(to_uuid(id.ulid()))),
            None => (None, None),
        };
        // Each branch is one range scan of its partial index after the cursor; a key found by
        // several branches is due at its earliest deadline, which the outer query recomputes and
        // filters against the cursor again (so it is returned once across pages).
        sqlx::query!(
            r#"WITH p AS (
                 SELECT timestamptz 'epoch' + $1::bigint * interval '1 microsecond' AS now,
                        timestamptz 'epoch' + $2::bigint * interval '1 microsecond' AS at,
                        $3::uuid AS id),
               due AS (
                 (SELECT k.id FROM api_keys k, p
                   WHERE k.state IN ('active', 'blocked') AND k.deleted_at IS NULL
                     AND k.expires_at <= p.now
                     AND (p.at IS NULL OR (k.expires_at, k.id) > (p.at, p.id))
                   ORDER BY k.expires_at, k.id LIMIT $4)
                 UNION
                 (SELECT k.id FROM api_keys k, p
                   WHERE k.state = 'rotating' AND k.deleted_at IS NULL
                     AND k.grace_until <= p.now
                     AND (p.at IS NULL OR (k.grace_until, k.id) > (p.at, p.id))
                   ORDER BY k.grace_until, k.id LIMIT $4)
                 UNION
                 (SELECT k.id FROM api_keys k, p
                   WHERE k.state = 'pending_claim' AND k.deleted_at IS NULL
                     AND k.claim_expires_at <= p.now
                     AND (p.at IS NULL OR (k.claim_expires_at, k.id) > (p.at, p.id))
                   ORDER BY k.claim_expires_at, k.id LIMIT $4)
                 UNION
                 (SELECT k.id FROM api_keys k, p
                   WHERE k.state = 'active' AND k.deleted_at IS NULL
                     AND k.next_rotation_at <= p.now
                     AND (p.at IS NULL OR (k.next_rotation_at, k.id) > (p.at, p.id))
                     AND NOT EXISTS (SELECT 1 FROM api_keys s
                                      WHERE s.predecessor_key_id = k.id
                                        AND s.state = 'pending_claim')
                   ORDER BY k.next_rotation_at, k.id LIMIT $4)),
               keyed AS (
                 SELECT k.id, k.state, k.block_reasons, k.expires_at, k.grace_until,
                        k.claim_expires_at, k.next_rotation_at,
                        EXISTS (SELECT 1 FROM api_keys s
                                 WHERE s.predecessor_key_id = k.id AND s.state = 'pending_claim')
                          AS has_pending
                   FROM api_keys k JOIN due ON due.id = k.id),
               dated AS (
                 SELECT keyed.id, keyed.state, keyed.block_reasons, keyed.expires_at, keyed.grace_until,
                        keyed.claim_expires_at, keyed.next_rotation_at, keyed.has_pending,
                        least(CASE WHEN state IN ('active', 'blocked') AND expires_at <= p.now
                                   THEN expires_at END,
                              CASE WHEN state = 'rotating' AND grace_until <= p.now
                                   THEN grace_until END,
                              CASE WHEN state = 'pending_claim' AND claim_expires_at <= p.now
                                   THEN claim_expires_at END,
                              CASE WHEN state = 'active' AND next_rotation_at <= p.now
                                        AND NOT has_pending THEN next_rotation_at END) AS due_at
                   FROM keyed, p)
               SELECT d.id, d.state, d.block_reasons, d.has_pending AS "has_pending!",
                      (extract(epoch from d.due_at) * 1000000)::bigint AS "due_us!",
                      (extract(epoch from d.expires_at) * 1000000)::bigint AS "expires_us",
                      (extract(epoch from d.grace_until) * 1000000)::bigint AS "grace_us",
                      (extract(epoch from d.claim_expires_at) * 1000000)::bigint AS "claim_us",
                      (extract(epoch from d.next_rotation_at) * 1000000)::bigint AS "rotation_us"
                 FROM dated d, p
                WHERE d.due_at IS NOT NULL
                  AND (p.at IS NULL OR (d.due_at, d.id) > (p.at, p.id))
                ORDER BY d.due_at, d.id LIMIT $4"#,
            ts_to_micros(now),
            after_us,
            after_id,
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?
        .into_iter()
        .map(|r| {
            Ok(DueKey {
                id: key_id(r.id),
                due_at: ts_from_micros(r.due_us).map_err(persistence)?,
                state: key_state(&r.state, &r.block_reasons)?,
                times: KeyTimes {
                    expires_at: ts(r.expires_us)?,
                    grace_until: ts(r.grace_us)?,
                    claim_expires_at: ts(r.claim_us)?,
                    next_rotation_at: ts(r.rotation_us)?,
                },
                has_pending: r.has_pending,
            })
        })
        .collect()
    }

    async fn create(
        &self,
        w: &KeyWrite,
        k: &NewKey,
        s: &IssuedSecret,
        idem: &IdempotencyKey,
    ) -> Result<(), KeyError> {
        let mut tx = begin(&self.pool).await?;
        take_slot(&mut tx, idem, k.id).await?;
        insert_key(&mut tx, w, k, s).await?;
        commit(tx).await
    }

    async fn replace_session_key(
        &self,
        w: &KeyWrite,
        k: &NewKey,
        s: &IssuedSecret,
        scope: ReplaceScope,
        next_write: &(dyn Fn() -> KeyWrite + Send + Sync),
    ) -> Result<Vec<ApiKeyId>, KeyError> {
        let KeyOwner::User(owner) = k.owner else {
            return Err(KeyError::Validation(
                "a session-issued key belongs to a user".to_owned(),
            ));
        };
        let mut tx = begin(&self.pool).await?;
        // One issue per owner and name (and team, for `SameTeam`) at a time: the second waits and
        // then revokes the first's key.
        let lock = match scope {
            ReplaceScope::SameTeam => format!("{}:{owner}:{}:{}", k.origin.name(), k.name, k.team),
            ReplaceScope::AnyTeam => format!("{}:{owner}:{}", k.origin.name(), k.name),
        };
        sqlx::query!(
            r#"SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0)) AS "locked""#,
            lock
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        // Parents are locked by the insert first, keys after them (lock order, ruling C2).
        insert_key(&mut tx, w, k, s).await?;
        let others = sqlx::query_scalar!(
            "SELECT id FROM api_keys
              WHERE owner_user_id = $1 AND ($6 OR team_id = $2) AND origin = $4 AND name = $5
                AND deleted_at IS NULL AND id <> $3
                AND state IN ('active', 'rotating', 'blocked', 'pending_claim')
              ORDER BY id",
            to_uuid(owner.ulid()),
            to_uuid(k.team.ulid()),
            to_uuid(k.id.ulid()),
            k.origin.name(),
            k.name,
            matches!(scope, ReplaceScope::AnyTeam)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(persistence)?;
        let mut revoked = Vec::with_capacity(others.len());
        for other in others {
            let other = key_id(other);
            change_in(&mut tx, &next_write(), other, "key.revoke", |state| {
                KeyCascade::Revoke.event(state)
            })
            .await?;
            revoked.push(other);
        }
        commit(tx).await?;
        Ok(revoked)
    }

    async fn rotate(
        &self,
        w: &KeyWrite,
        predecessor: ApiKeyId,
        new_id: ApiKeyId,
        s: &IssuedSecret,
        grace_until: Timestamp,
        idem: &IdempotencyKey,
    ) -> Result<(), KeyError> {
        let mut tx = begin(&self.pool).await?;
        take_slot(&mut tx, idem, new_id).await?;
        let row = key_row(&mut tx, predecessor).await?;
        lock_parents(&mut tx, &row.parents).await?;
        let pred = to_uuid(predecessor.ulid());
        // The predecessor and its pending claim, if any, in id order. A pending claim is only
        // created under the predecessor's row lock, so once that lock is held the set is final;
        // one created between the read and the lock is picked up by the second pass.
        let mut ids = pending_of(&mut tx, pred, &[]).await?;
        ids.push(pred);
        let mut locked = lock_keys(&mut tx, &ids).await?;
        let late = pending_of(&mut tx, pred, &ids).await?;
        if !late.is_empty() {
            locked.extend(lock_keys(&mut tx, &late).await?);
        }
        let rotating = moved(&find(&locked, pred)?.state, &ApiKeyEvent::Rotate)?;
        let mut revoked = Vec::new();
        for pending in locked.iter().filter(|k| k.id != pred) {
            if matches!(pending.state, ApiKeyState::PendingClaim) {
                let to = moved(&pending.state, &ApiKeyEvent::CancelClaim)?;
                set_state(&mut tx, pending.id, &to, None).await?;
                revoked.push(key_id(pending.id));
            }
        }
        if !insert_successor(&mut tx, pred, new_id, Some((s, w.now)), None).await? {
            return Err(persistence("rotation successor was not inserted"));
        }
        set_state(&mut tx, pred, &rotating, Some(grace_until)).await?;
        let event = Lifecycle {
            id: w.event,
            org: row.parents.org,
            team: row.parents.team,
            key: new_id,
            predecessor: Some(predecessor),
            revoked: &revoked,
            event: ApiKeyEvent::Rotate.name(),
            at: w.now,
        };
        lifecycle(&mut tx, event).await?;
        audit_and_bump(&mut tx, w, "key.rotate", new_id, &row.parents).await?;
        commit(tx).await
    }

    async fn create_pending(
        &self,
        event: EventId,
        predecessor: ApiKeyId,
        new_id: ApiKeyId,
        claim_expires_at: Timestamp,
        lease: &LeaderLease,
        now: Timestamp,
    ) -> Result<bool, KeyError> {
        let mut tx = begin(&self.pool).await?;
        fence(&mut tx, lease).await.map_err(KeyError::Fenced)?;
        let row = key_row(&mut tx, predecessor).await?;
        lock_parents(&mut tx, &row.parents).await?;
        let pred = to_uuid(predecessor.ulid());
        let locked = lock_keys(&mut tx, &[pred]).await?;
        // Only an active key rotates (the transition is checked, not applied: the predecessor
        // keeps authenticating until its successor is claimed).
        moved(&find(&locked, pred)?.state, &ApiKeyEvent::Rotate)?;
        if !insert_successor(&mut tx, pred, new_id, None, Some(claim_expires_at)).await? {
            return Ok(false);
        }
        // The rotation that spawned this claim is done: the next one is one interval later.
        sqlx::query!(
            "UPDATE api_keys
                SET next_rotation_at = next_rotation_at + rotation_interval_s * interval '1 second',
                    updated_at = now()
              WHERE id = $1",
            pred
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        let e = Lifecycle {
            id: event,
            org: row.parents.org,
            team: row.parents.team,
            key: new_id,
            predecessor: Some(predecessor),
            revoked: &[],
            event: "rotation_pending",
            at: now,
        };
        lifecycle(&mut tx, e).await?;
        commit(tx).await?;
        Ok(true)
    }

    async fn claim(
        &self,
        w: &KeyWrite,
        pending: ApiKeyId,
        s: &IssuedSecret,
        grace_until: Timestamp,
        idem: &IdempotencyKey,
    ) -> Result<(), KeyError> {
        let mut tx = begin(&self.pool).await?;
        take_slot(&mut tx, idem, pending).await?;
        let row = key_row(&mut tx, pending).await?;
        lock_parents(&mut tx, &row.parents).await?;
        let id = to_uuid(pending.ulid());
        let pred = row.predecessor.ok_or_else(|| {
            KeyError::InvalidTransition(litellm_domain::state::InvalidTransition {
                from: row.state.name(),
                event: ApiKeyEvent::Claim.name(),
            })
        })?;
        let locked = lock_keys(&mut tx, &[id, pred]).await?;
        let mine = find(&locked, id)?;
        let active = moved(&mine.state, &ApiKeyEvent::Claim)?;
        if mine.claim_expires_at.is_none_or(|at| at <= w.now) {
            return Err(KeyError::ClaimExpired);
        }
        let rotating = moved(&find(&locked, pred)?.state, &ApiKeyEvent::Rotate)?;
        sqlx::query!(
            "UPDATE api_keys
                SET state = $2, key_hash = $3, key_prefix = $4,
                    issued_at = timestamptz 'epoch' + $5::bigint * interval '1 microsecond',
                    next_rotation_at = timestamptz 'epoch' + $5::bigint * interval '1 microsecond'
                                       + rotation_interval_s * interval '1 second',
                    version = version + 1, updated_at = now()
              WHERE id = $1",
            id,
            active.to_parts().0.name(),
            &s.hash.0[..],
            s.prefix.to_string(),
            ts_to_micros(w.now)
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        set_state(&mut tx, pred, &rotating, Some(grace_until)).await?;
        let event = Lifecycle {
            id: w.event,
            org: row.parents.org,
            team: row.parents.team,
            key: pending,
            predecessor: Some(key_id(pred)),
            revoked: &[],
            event: ApiKeyEvent::Claim.name(),
            at: w.now,
        };
        lifecycle(&mut tx, event).await?;
        audit_and_bump(&mut tx, w, "key.claim", pending, &row.parents).await?;
        commit(tx).await
    }

    async fn revoke(&self, w: &KeyWrite, key: ApiKeyId) -> Result<(), KeyError> {
        self.change(w, key, "key.revoke", |state| {
            KeyCascade::Revoke.event(state)
        })
        .await
    }

    async fn block(
        &self,
        w: &KeyWrite,
        key: ApiKeyId,
        reason: BlockReason,
    ) -> Result<(), KeyError> {
        self.change(w, key, "key.block", |_| ApiKeyEvent::Block(reason))
            .await
    }

    async fn unblock(
        &self,
        w: &KeyWrite,
        key: ApiKeyId,
        reason: BlockReason,
    ) -> Result<(), KeyError> {
        self.change(w, key, "key.unblock", |_| ApiKeyEvent::Unblock(reason))
            .await
    }

    async fn apply_lifecycle(
        &self,
        event_id: EventId,
        key: ApiKeyId,
        event: ApiKeyEvent,
        lease: &LeaderLease,
        now: Timestamp,
    ) -> Result<bool, KeyError> {
        let mut tx = begin(&self.pool).await?;
        fence(&mut tx, lease).await.map_err(KeyError::Fenced)?;
        let r = sqlx::query!(
            r#"SELECT org_id, team_id, predecessor_key_id, state, block_reasons,
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us",
                      (extract(epoch from grace_until) * 1000000)::bigint AS "grace_us",
                      (extract(epoch from claim_expires_at) * 1000000)::bigint AS "claim_us",
                      (extract(epoch from next_rotation_at) * 1000000)::bigint AS "rotation_us"
                 FROM api_keys WHERE id = $1 AND deleted_at IS NULL FOR UPDATE"#,
            to_uuid(key.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(KeyError::NotFound)?;
        let state = key_state(&r.state, &r.block_reasons)?;
        let times = KeyTimes {
            expires_at: ts(r.expires_us)?,
            grace_until: ts(r.grace_us)?,
            claim_expires_at: ts(r.claim_us)?,
            next_rotation_at: ts(r.rotation_us)?,
        };
        if lifecycle_due(&state, &times, now) != Some(event) {
            return Ok(false);
        }
        let to = moved(&state, &event)?;
        set_state(&mut tx, to_uuid(key.ulid()), &to, None).await?;
        let e = Lifecycle {
            id: event_id,
            org: r.org_id,
            team: r.team_id,
            key,
            predecessor: r.predecessor_key_id.map(key_id),
            revoked: &[],
            event: event.name(),
            at: now,
        };
        lifecycle(&mut tx, e).await?;
        bump_org(&mut tx, OrgId::new(from_uuid(r.org_id))).await?;
        commit(tx).await?;
        Ok(true)
    }
}

impl PgKeyRepo {
    /// An administrative state change of one key: lock it, move it by `event_of(state)`, record
    /// the lifecycle event and the audit row, bump its organization.
    async fn change(
        &self,
        w: &KeyWrite,
        key: ApiKeyId,
        action: &str,
        event_of: impl Fn(&ApiKeyState) -> ApiKeyEvent,
    ) -> Result<(), KeyError> {
        let mut tx = begin(&self.pool).await?;
        change_in(&mut tx, w, key, action, event_of).await?;
        commit(tx).await
    }
}

/// [`PgKeyRepo::change`] inside the caller's transaction.
pub(crate) async fn change_in(
    tx: &mut PgConnection,
    w: &KeyWrite,
    key: ApiKeyId,
    action: &str,
    event_of: impl Fn(&ApiKeyState) -> ApiKeyEvent,
) -> Result<(), KeyError> {
    let row = key_row(tx, key).await?;
    let id = to_uuid(key.ulid());
    let locked = lock_keys(tx, &[id]).await?;
    let from = &find(&locked, id)?.state;
    let event = event_of(from);
    let to = moved(from, &event)?;
    set_state(tx, id, &to, None).await?;
    let e = Lifecycle {
        id: w.event,
        org: row.parents.org,
        team: row.parents.team,
        key,
        predecessor: row.predecessor.map(key_id),
        revoked: &[],
        event: event.name(),
        at: w.now,
    };
    lifecycle(tx, e).await?;
    audit_and_bump(tx, w, action, key, &row.parents).await?;
    Ok(())
}

/// Writes `k` as an `active` key with its `key_lifecycle` event and audit row inside the
/// caller's transaction.
pub(crate) async fn insert_key(
    tx: &mut PgConnection,
    w: &KeyWrite,
    k: &NewKey,
    s: &IssuedSecret,
) -> Result<(), KeyError> {
    let team = to_uuid(k.team.ulid());
    let org = sqlx::query_scalar!("SELECT org_id FROM teams WHERE id = $1", team)
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(KeyError::NotFound)?;
    let (owner, user, sa, bound_role) = match k.owner {
        KeyOwner::User(u) => {
            let u = to_uuid(u.ulid());
            (OwnerCols::User(u), Some(u), None, None)
        }
        KeyOwner::ServiceAccount(s, role) => {
            let s = to_uuid(s.ulid());
            (
                OwnerCols::ServiceAccount(s),
                None,
                Some(s),
                Some(role.name()),
            )
        }
    };
    let p = Parents {
        org,
        team,
        project: k.project.map(|p| to_uuid(p.ulid())),
        owner,
    };
    lock_parents(&mut *tx, &p).await?;
    let scopes: Vec<String> = k.scopes.iter().map(|s| s.name().to_owned()).collect();
    let policy = k
        .limit_policy
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(persistence)?;
    let interval = k
        .rotation_interval
        .map(|d| i64::try_from(d.as_secs()))
        .transpose()
        .map_err(persistence)?;
    let allowed_cidrs: Option<Vec<String>> = k
        .allowed_cidrs
        .as_ref()
        .map(|nets| nets.iter().map(|net| net.trunc().to_string()).collect());
    sqlx::query!(
        "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, project_id, state,
                                   owner_user_id, owner_service_account_id, bound_role, name,
                                   key_hash, key_prefix, issued_at, scopes, allowed_models,
                                   allowed_prompts, allowed_search_tools, policies, allowed_tags,
                                   default_tags,
                                   limit_policy, expires_at, rotation_interval_s,
                                   next_rotation_at, allowed_cidrs, allowed_routes, kind, origin, agent_id,
                                   allowed_cache_controls)
             VALUES ($1, $1, $2, $3, $4, 'active', $5, $6, $7, $8, $9, $10,
                     timestamptz 'epoch' + $11::bigint * interval '1 microsecond',
                     $12, $13, $14, $23, $15, $16, $17, $18,
                     timestamptz 'epoch' + $19::bigint * interval '1 microsecond', $20,
                     timestamptz 'epoch' + $11::bigint * interval '1 microsecond'
                       + $20::bigint * interval '1 second',
                     $21::text[]::cidr[], $22, $24, $25, $26, $27)",
        to_uuid(k.id.ulid()),
        p.org,
        p.team,
        p.project,
        user,
        sa,
        bound_role,
        k.name,
        &s.hash.0[..],
        s.prefix.to_string(),
        ts_to_micros(w.now),
        &scopes,
        &k.allowed_models,
        &k.allowed_prompts,
        &k.policies,
        &k.allowed_tags,
        &k.default_tags,
        policy,
        k.expires_at.map(ts_to_micros),
        interval,
        allowed_cidrs.as_deref(),
        k.allowed_routes.as_deref(),
        &k.allowed_search_tools,
        k.kind.name(),
        k.origin.name(),
        k.agent.map(|a| to_uuid(a.ulid())),
        k.allowed_cache_controls.as_deref()
    )
    .execute(&mut *tx)
    .await
    .map_err(write_error)?;
    let event = Lifecycle {
        id: w.event,
        org: p.org,
        team: p.team,
        key: k.id,
        predecessor: None,
        revoked: &[],
        event: "create",
        at: w.now,
    };
    lifecycle(&mut *tx, event).await?;
    audit_and_bump(&mut *tx, w, "key.create", k.id, &p).await?;
    Ok(())
}
