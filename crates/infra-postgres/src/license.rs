//! License, revocation-list, clock, state and usage persistence (design §8.17.6–§8.17.9, plan
//! Task 12). Administrative writes run on the admin pool and bump the global configuration
//! revision; leader-only writes run on the jobs pool and start with [`fence`].
//!
//! `licenses.id` is the 128 bits of the signed ULID `LicenseId` (`ids::to_uuid`/`from_uuid`),
//! unique across live and removed rows.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use jiff::Timestamp;
use litellm_domain::ids::{EventId, LicenseId};
use litellm_domain::license::clock::{is_rollback, startup_high_water, t_eval};
use litellm_domain::license::limits::{
    LimitCounter, LimitOutcome, Limits, UsageAfter, counter_cap, counters_for, limit_outcome,
    over_limit,
};
use litellm_domain::state::license::LicenseState;
use litellm_ports::clock::IdGen;
use litellm_ports::config::ConfigScope;
use litellm_ports::idempotency::{IdempotencyKey, RETENTION};
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::license::{
    ClockReading, FeatureAlert, GatedWrite, LicenseAlert, LicenseImport, LicenseInputs,
    LicenseRepo, LicenseRepoError, LimitContext, LimitRejected, NewLicenseRow, NewSrlRow,
    RecordOutcome, SrlImport, StateRecord, StoredLicense, UsageDrift,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry, TenancyError};
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::error::DbError;
use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, persistence, write_audit_details};

/// The core `license_usage` counters recounted by [`LicenseRepo::reconcile_usage`], in the
/// order their rows are locked.
const CORE_COUNTERS: [&str; 4] = ["idp_users", "orgs", "teams", "users"];

#[derive(Clone)]
pub struct PgLicenseRepo {
    admin: PgPool,
    jobs: PgPool,
    ids: Arc<dyn IdGen>,
}

impl PgLicenseRepo {
    pub fn new(pools: &PgPools, ids: Arc<dyn IdGen>) -> PgLicenseRepo {
        PgLicenseRepo {
            admin: pools.admin().clone(),
            jobs: pools.jobs().clone(),
            ids,
        }
    }

    fn system_audit(&self, lease: &LeaderLease) -> AuditEntry {
        AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::System,
            actor_id: lease.job.0.to_owned(),
        }
    }

    /// Audits a rejected import in its own transaction (the import itself rolled back).
    async fn audit_rejection(
        &self,
        audit: &AuditEntry,
        target_id: String,
        details: &Value,
    ) -> Result<(), LicenseRepoError> {
        let mut tx = self.admin.begin().await.map_err(db)?;
        let what = license_target("license.rejected", target_id);
        write_audit_details(&mut tx, audit, what, details)
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    /// Audits that `row.id` already belongs to another envelope; the error to return.
    async fn reject_id_conflict(
        &self,
        audit: &AuditEntry,
        row: &NewLicenseRow,
    ) -> LicenseRepoError {
        tracing::warn!(license_id = %row.id, "license id already belongs to another envelope");
        let details = json!({
            "reason": "license_id_conflict",
            "license_id": row.id.to_string(),
            "envelope_sha256": hex::encode(row.envelope_sha256),
        });
        if let Err(e) = self
            .audit_rejection(audit, row.id.to_string(), &details)
            .await
        {
            tracing::error!(license_id = %row.id, error = %e, "failed to audit a license id conflict");
        }
        LicenseRepoError::IdConflict { id: row.id }
    }

    /// The INSERT of a new license hit a unique constraint: a concurrent import committed the
    /// same id or the same envelope first.
    async fn lost_insert_race(&self, audit: &AuditEntry, row: &NewLicenseRow) -> LicenseRepoError {
        let stored = sqlx::query_scalar!(
            "SELECT envelope_sha256 FROM licenses WHERE id = $1",
            to_uuid(row.id.ulid())
        )
        .fetch_optional(&self.admin)
        .await;
        match stored {
            Ok(Some(sha)) if sha != row.envelope_sha256.as_slice() => {
                self.reject_id_conflict(audit, row).await
            }
            Ok(_) => LicenseRepoError::Duplicate,
            Err(e) => db(e),
        }
    }
}

fn is_unique_violation(e: &sqlx::Error) -> bool {
    e.as_database_error()
        .and_then(|d| d.code())
        .is_some_and(|code| code == "23505")
}

fn db(e: impl std::fmt::Display) -> LicenseRepoError {
    LicenseRepoError::Persistence(e.to_string())
}

fn fenced(e: JobError) -> LicenseRepoError {
    match e {
        JobError::Fenced { mine, current } => LicenseRepoError::Fenced { mine, current },
        other => db(other),
    }
}

fn license_target(action: &str, target_id: String) -> Audited<'_> {
    Audited {
        action,
        target_kind: "license",
        target_id,
        org: None,
        team: None,
    }
}

fn ts(us: i64) -> Result<Timestamp, LicenseRepoError> {
    ts_from_micros(us).map_err(db)
}

fn opt_ts(us: Option<i64>) -> Result<Option<Timestamp>, LicenseRepoError> {
    us.map(ts).transpose()
}

fn to_u64(v: i64, column: &'static str) -> Result<u64, LicenseRepoError> {
    u64::try_from(v).map_err(|_| db(DbError::IntegerOutOfRange(column)))
}

fn parse_state(s: &str) -> Result<LicenseState, LicenseRepoError> {
    match s {
        "community" => Ok(LicenseState::Community),
        "pending" => Ok(LicenseState::Pending),
        "valid" => Ok(LicenseState::Valid),
        "expiring" => Ok(LicenseState::Expiring),
        "grace" => Ok(LicenseState::Grace),
        "over_limit_grace" => Ok(LicenseState::OverLimitGrace),
        "lapsed" => Ok(LicenseState::Lapsed),
        other => Err(db(DbError::Unreadable {
            column: "license_state.state",
            value: other.to_owned(),
        })),
    }
}

async fn bump_global(conn: &mut PgConnection) -> Result<(), LicenseRepoError> {
    bump(conn, &ConfigScope::Global)
        .await
        .map(|_| ())
        .map_err(db)
}

/// Whether the caller's idempotency record was taken or already answers the request.
enum Slot {
    Taken,
    /// The stored outcome of the same request.
    Replay(String),
}

/// Takes the idempotency slot as the transaction's first write (the P2 `take_slot` pattern):
/// a live record of another request is `IdempotencyMismatch`, an expired one is replaced, and a
/// concurrent request under the same key waits here until the first one ends.
async fn take_slot(
    conn: &mut PgConnection,
    idem: &IdempotencyKey,
) -> Result<Slot, LicenseRepoError> {
    let retention = i64::try_from(RETENTION.as_micros()).map_err(db)?;
    let taken = sqlx::query_scalar!(
        r#"INSERT INTO idempotency_keys (principal_id, key, request_sha256, completed, expires_at)
           VALUES ($1, $2, encode($3, 'hex'), true,
                   clock_timestamp() + $4::bigint * interval '1 microsecond')
           ON CONFLICT (principal_id, key) DO UPDATE
              SET request_sha256 = EXCLUDED.request_sha256, completed = true, resource_id = NULL,
                  response = NULL, created_at = clock_timestamp(), expires_at = EXCLUDED.expires_at
            WHERE idempotency_keys.expires_at <= clock_timestamp()
           RETURNING true AS "taken!""#,
        idem.principal_id,
        idem.key,
        &idem.request_sha256[..],
        retention
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    if taken.is_some() {
        return Ok(Slot::Taken);
    }
    let live = sqlx::query!(
        r#"SELECT request_sha256 = encode($3, 'hex') AS "same!", resource_id
             FROM idempotency_keys WHERE principal_id = $1 AND key = $2"#,
        idem.principal_id,
        idem.key,
        &idem.request_sha256[..]
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?
    .ok_or_else(|| db("idempotency record vanished while held"))?;
    if !live.same {
        return Err(LicenseRepoError::IdempotencyMismatch);
    }
    live.resource_id
        .map(Slot::Replay)
        .ok_or_else(|| db("idempotency record without an outcome"))
}

/// Records what the write did, so a retry of the same request gets the same answer.
async fn set_outcome(
    conn: &mut PgConnection,
    idem: &IdempotencyKey,
    outcome: &str,
) -> Result<(), LicenseRepoError> {
    sqlx::query!(
        "UPDATE idempotency_keys SET resource_id = $3 WHERE principal_id = $1 AND key = $2",
        idem.principal_id,
        idem.key,
        outcome
    )
    .execute(conn)
    .await
    .map(drop)
    .map_err(db)
}

/// `<prefix>:<UTC date of t_eval>` (t_eval does not move back with a rolled-back clock).
fn daily_key(prefix: &str, t_eval: Timestamp) -> String {
    format!("{prefix}:{}", t_eval.strftime("%Y-%m-%d"))
}

/// Writes one `license` outbox alert unless `dedup_key` exists; `true` when the row is new.
async fn alert(
    conn: &mut PgConnection,
    ids: &dyn IdGen,
    dedup_key: &str,
    metadata: &Value,
) -> Result<bool, LicenseRepoError> {
    insert_alert(conn, to_uuid(ids.ulid()), dedup_key, metadata).await
}

/// [`alert`] under a caller-chosen event id.
async fn insert_alert(
    conn: &mut PgConnection,
    event_id: Uuid,
    dedup_key: &str,
    metadata: &Value,
) -> Result<bool, LicenseRepoError> {
    let inserted = sqlx::query_scalar!(
        r#"INSERT INTO event_outbox (event_id, kind, metadata, dedup_key)
           VALUES ($1, 'license', $2, $3)
           ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING
           RETURNING event_id"#,
        event_id,
        metadata,
        dedup_key
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    Ok(inserted.is_some())
}

/// Recounts the core counters by the D41 rules, as `(counter, value)` in [`CORE_COUNTERS`]
/// order.
async fn count_usage(
    conn: &mut PgConnection,
) -> Result<[(&'static str, u64); 4], LicenseRepoError> {
    let r = sqlx::query!(
        r#"SELECT
             (SELECT count(*) FROM users u
               WHERE u.deleted_at IS NULL AND u.status = 'active'
                 AND EXISTS (SELECT 1 FROM user_identities i
                              WHERE i.user_id = u.id
                                AND i.channel IN ('saml','org_idp','scim','jwt','custom_sso'))) AS "idp_users!",
             (SELECT count(*) FROM organizations WHERE deleted_at IS NULL AND NOT is_system) AS "orgs!",
             (SELECT count(*) FROM teams WHERE deleted_at IS NULL AND NOT is_system) AS "teams!",
             (SELECT count(*) FROM users WHERE deleted_at IS NULL AND status = 'active') AS "users!""#
    )
    .fetch_one(conn)
    .await
    .map_err(db)?;
    Ok([
        ("idp_users", to_u64(r.idp_users, "count")?),
        ("orgs", to_u64(r.orgs, "count")?),
        ("teams", to_u64(r.teams, "count")?),
        ("users", to_u64(r.users, "count")?),
    ])
}

/// How one entity write moves the usage counters (§8.17.9).
pub(crate) enum UsageChange<'a> {
    /// The entity is created: every counter of the point grows by one.
    Add(&'a LimitContext, &'a AuditEntry),
    /// The entity goes away: each counter shrinks by one, never below zero.
    Release {
        counters: &'a [LimitCounter],
        limits: Option<&'a Limits>,
    },
}

impl UsageChange<'_> {
    fn counters(&self) -> Vec<LimitCounter> {
        match self {
            UsageChange::Add(ctx, _) => counters_for(&ctx.point),
            UsageChange::Release { counters, .. } => counters.to_vec(),
        }
    }

    fn limits(&self) -> Option<&Limits> {
        match self {
            UsageChange::Add(ctx, _) => ctx.limits.as_ref(),
            UsageChange::Release { limits, .. } => *limits,
        }
    }

    fn auto_router_entitled(&self) -> bool {
        matches!(self, UsageChange::Add(ctx, _) if ctx.auto_router_entitled)
    }

    fn outcome(&self, after: &UsageAfter) -> LimitOutcome {
        match self {
            UsageChange::Add(ctx, _) => limit_outcome(
                &ctx.point,
                after,
                ctx.limits.as_ref(),
                ctx.auto_router_entitled,
            ),
            UsageChange::Release { .. } => LimitOutcome::Allow,
        }
    }
}

/// Applies `change` inside an entity write transaction, after its entity rows. The core usage
/// rows (and those of the point) are locked in name order, then `license_state` is written: the
/// order of `clear_over_limit` and `reconcile_usage`. A hard point past its limit is
/// `LicenseLimit` and writes nothing; a core point past it sets `over_limit_since`, alerts and
/// audits `license.limit_exceeded`; whenever the counters are within `limits`, a set
/// `over_limit_since` is cleared.
pub(crate) async fn adjust_usage(
    conn: &mut PgConnection,
    change: UsageChange<'_>,
) -> Result<(), TenancyError> {
    let counters = change.counters();
    let names: Vec<String> = CORE_COUNTERS
        .iter()
        .map(|name| (*name).to_owned())
        .chain(counters.iter().map(LimitCounter::name))
        .collect::<BTreeSet<String>>()
        .into_iter()
        .collect();
    let stored = lock_usage(conn, &names).await?;
    let usage = moved(&stored, &counters, matches!(change, UsageChange::Add(..)))?;
    let after = usage_after(&usage)?;
    let (limits, entitled) = (change.limits(), change.auto_router_entitled());
    match change.outcome(&after) {
        LimitOutcome::Reject { counter } => {
            let (value, limit) = value_and_cap(&usage, &counter, limits, entitled)?;
            Err(TenancyError::LicenseLimit(LimitRejected {
                counter: counter.name(),
                value,
                limit,
            }))
        }
        LimitOutcome::AllowOverLimit { counter } => {
            store_usage(conn, &usage, &counters).await?;
            let (value, limit) = value_and_cap(&usage, &counter, limits, entitled)?;
            enter_over_limit(conn, &change, &counter, (value, limit)).await
        }
        LimitOutcome::Allow => {
            store_usage(conn, &usage, &counters).await?;
            match limits {
                Some(limits) if !over_limit(&after, limits) => leave_over_limit(conn).await,
                _ => Ok(()),
            }
        }
    }
}

async fn lock_usage(
    conn: &mut PgConnection,
    names: &[String],
) -> Result<BTreeMap<String, u64>, TenancyError> {
    sqlx::query!(
        "SELECT name, value FROM license_usage WHERE name = ANY($1) ORDER BY name FOR UPDATE",
        names
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?
    .into_iter()
    .map(|r| Ok((r.name, u64::try_from(r.value).map_err(persistence)?)))
    .collect()
}

fn usage_value(usage: &BTreeMap<String, u64>, name: &str) -> Result<u64, TenancyError> {
    usage
        .get(name)
        .copied()
        .ok_or_else(|| persistence(format!("license_usage row `{name}` is missing")))
}

/// `stored` with each of `counters` one higher, or one lower and clamped at zero.
fn moved(
    stored: &BTreeMap<String, u64>,
    counters: &[LimitCounter],
    grows: bool,
) -> Result<BTreeMap<String, u64>, TenancyError> {
    let mut usage = stored.clone();
    for counter in counters {
        let name = counter.name();
        let before = usage_value(stored, &name)?;
        let after = if grows {
            before
                .checked_add(1)
                .ok_or_else(|| persistence(format!("license usage counter `{name}` overflows")))?
        } else {
            before.checked_sub(1).unwrap_or_else(|| {
                tracing::warn!(counter = %name, "license usage counter released below zero; kept at zero");
                0
            })
        };
        usage.insert(name, after);
    }
    Ok(usage)
}

fn usage_after(usage: &BTreeMap<String, u64>) -> Result<UsageAfter, TenancyError> {
    Ok(UsageAfter {
        users: usage_value(usage, "users")?,
        orgs: usage_value(usage, "orgs")?,
        teams: usage_value(usage, "teams")?,
        idp_users: usage_value(usage, "idp_users")?,
        auto_router: usage
            .iter()
            .filter_map(|(name, value)| {
                name.strip_prefix("auto_router:")
                    .map(|capability| (capability.to_owned(), *value))
            })
            .collect(),
    })
}

fn value_and_cap(
    usage: &BTreeMap<String, u64>,
    counter: &LimitCounter,
    limits: Option<&Limits>,
    auto_router_entitled: bool,
) -> Result<(u64, u64), TenancyError> {
    let name = counter.name();
    let cap = counter_cap(counter, limits, auto_router_entitled)
        .ok_or_else(|| persistence(format!("license counter `{name}` has no limit")))?;
    Ok((usage_value(usage, &name)?, cap))
}

async fn store_usage(
    conn: &mut PgConnection,
    usage: &BTreeMap<String, u64>,
    counters: &[LimitCounter],
) -> Result<(), TenancyError> {
    let names: Vec<String> = counters.iter().map(LimitCounter::name).collect();
    let values = names
        .iter()
        .map(|name| i64::try_from(usage_value(usage, name)?).map_err(persistence))
        .collect::<Result<Vec<i64>, TenancyError>>()?;
    sqlx::query!(
        "UPDATE license_usage u SET value = d.value
           FROM unnest($1::text[], $2::bigint[]) AS d(name, value) WHERE u.name = d.name",
        &names,
        &values
    )
    .execute(conn)
    .await
    .map(drop)
    .map_err(persistence)
}

async fn enter_over_limit(
    conn: &mut PgConnection,
    change: &UsageChange<'_>,
    counter: &LimitCounter,
    (value, limit): (u64, u64),
) -> Result<(), TenancyError> {
    let UsageChange::Add(ctx, audit) = change else {
        return Ok(());
    };
    let name = counter.name();
    let clock = read_clock(conn).await.map_err(persistence)?;
    let metadata = json!({
        "alert_type": LicenseAlert::OverLimit.alert_type(),
        "counter": name,
        "value": value,
        "limit": limit,
    });
    let dedup_key = daily_key(&format!("license_over_limit:{name}"), clock.t_eval());
    insert_alert(conn, to_uuid(ctx.alert_id.ulid()), &dedup_key, &metadata)
        .await
        .map_err(persistence)?;
    sqlx::query!(
        "UPDATE license_state SET over_limit_since = transaction_timestamp(), updated_at = now()
          WHERE id = 1 AND over_limit_since IS NULL"
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    let details = json!({
        "counter": name,
        "value": value,
        "limit": limit,
        "point": format!("{:?}", ctx.point),
    });
    let what = Audited {
        action: "license.limit_exceeded",
        target_kind: "license_usage",
        target_id: name.clone(),
        org: None,
        team: None,
    };
    let audit = AuditEntry {
        id: ctx.audit_id,
        ..(*audit).clone()
    };
    write_audit_details(conn, &audit, what, &details)
        .await
        .map_err(persistence)?;
    tracing::warn!(counter = %name, value, limit, "license usage is over its limit");
    Ok(())
}

async fn leave_over_limit(conn: &mut PgConnection) -> Result<(), TenancyError> {
    let cleared = sqlx::query!(
        "UPDATE license_state SET over_limit_since = NULL, updated_at = now()
          WHERE id = 1 AND over_limit_since IS NOT NULL"
    )
    .execute(conn)
    .await
    .map_err(persistence)?
    .rows_affected();
    if cleared > 0 {
        tracing::info!("license usage is back within its limits");
    }
    Ok(())
}

impl LicenseRepo for PgLicenseRepo {
    async fn load_inputs(&self) -> Result<LicenseInputs, LicenseRepoError> {
        let mut tx = self.admin.begin().await.map_err(db)?;
        sqlx::query!("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let install_id =
            sqlx::query_scalar!("SELECT install_id FROM deployment_identity WHERE id = 1")
                .fetch_one(&mut *tx)
                .await
                .map_err(db)?;
        let licenses =
            sqlx::query!("SELECT id, envelope FROM licenses WHERE removed_at IS NULL ORDER BY id")
                .fetch_all(&mut *tx)
                .await
                .map_err(db)?
                .into_iter()
                .map(|r| StoredLicense {
                    id: LicenseId::new(from_uuid(r.id)),
                    envelope: r.envelope,
                })
                .collect();
        let srl = sqlx::query_scalar!("SELECT envelope FROM license_revocations WHERE id = 1")
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
        let clock = read_clock(&mut tx).await?;
        let state = sqlx::query!(
            r#"SELECT state, (extract(epoch from over_limit_since) * 1000000)::bigint AS over_limit_since_us
               FROM license_state WHERE id = 1"#
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        let usage = sqlx::query!("SELECT name, value FROM license_usage ORDER BY name")
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?
            .into_iter()
            .map(|r| Ok((r.name, to_u64(r.value, "license_usage.value")?)))
            .collect::<Result<BTreeMap<_, _>, LicenseRepoError>>()?;
        tx.commit().await.map_err(db)?;
        Ok(LicenseInputs {
            install_id,
            licenses,
            srl,
            clock,
            over_limit_since: opt_ts(state.over_limit_since_us)?,
            usage,
            recorded_state: parse_state(&state.state)?,
        })
    }

    async fn import_license(
        &self,
        audit: &AuditEntry,
        idem: Option<&IdempotencyKey>,
        row: &NewLicenseRow,
    ) -> Result<LicenseImport, LicenseRepoError> {
        let id = to_uuid(row.id.ulid());
        let sha_hex = hex::encode(row.envelope_sha256);
        let mut tx = self.admin.begin().await.map_err(db)?;
        if let Some(idem) = idem
            && let Slot::Replay(stored) = take_slot(&mut tx, idem).await?
        {
            return LicenseImport::from_name(&stored).ok_or_else(|| {
                db(format!(
                    "idempotency outcome `{stored}` is not a license import"
                ))
            });
        }
        let existing = sqlx::query!(
            r#"SELECT envelope_sha256, removed_at IS NOT NULL AS "removed!"
               FROM licenses WHERE id = $1 FOR UPDATE"#,
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let outcome = match existing {
            None => {
                let inserted = sqlx::query!(
                    "INSERT INTO licenses (id, envelope, envelope_sha256, key_id, licensee_name, issued_at,
                                           not_before, expires_at, features, imported_by)
                     VALUES ($1, $2, $3, $4, $5,
                             timestamptz 'epoch' + $6::bigint * interval '1 microsecond',
                             timestamptz 'epoch' + $7::bigint * interval '1 microsecond',
                             timestamptz 'epoch' + $8::bigint * interval '1 microsecond',
                             $9, $10)",
                    id,
                    row.envelope,
                    row.envelope_sha256.as_slice(),
                    row.key_id,
                    row.licensee_name,
                    ts_to_micros(row.issued_at),
                    ts_to_micros(row.not_before),
                    ts_to_micros(row.expires_at),
                    &row.features,
                    audit.actor_id
                )
                .execute(&mut *tx)
                .await;
                match inserted {
                    Ok(_) => LicenseImport::Inserted,
                    Err(e) if is_unique_violation(&e) => {
                        tx.rollback().await.map_err(db)?;
                        return Err(self.lost_insert_race(audit, row).await);
                    }
                    Err(e) => return Err(db(e)),
                }
            }
            Some(r) if r.envelope_sha256 == row.envelope_sha256.as_slice() => {
                if !r.removed {
                    return Err(LicenseRepoError::Duplicate);
                }
                sqlx::query!(
                    "UPDATE licenses SET removed_at = NULL, removed_by = NULL WHERE id = $1",
                    id
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                LicenseImport::Restored
            }
            Some(_) => {
                tx.rollback().await.map_err(db)?;
                return Err(self.reject_id_conflict(audit, row).await);
            }
        };
        bump_global(&mut tx).await?;
        let details = json!({
            "license_id": row.id.to_string(),
            "key_id": row.key_id,
            "envelope_sha256": sha_hex,
            "restored": outcome == LicenseImport::Restored,
        });
        let what = license_target("license.imported", row.id.to_string());
        write_audit_details(&mut tx, audit, what, &details)
            .await
            .map_err(db)?;
        if let Some(idem) = idem {
            set_outcome(&mut tx, idem, outcome.name()).await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(outcome)
    }

    async fn remove_license(
        &self,
        audit: &AuditEntry,
        id: LicenseId,
    ) -> Result<(), LicenseRepoError> {
        let mut tx = self.admin.begin().await.map_err(db)?;
        let removed = sqlx::query_scalar!(
            "UPDATE licenses SET removed_at = clock_timestamp(), removed_by = $2
             WHERE id = $1 AND removed_at IS NULL RETURNING id",
            to_uuid(id.ulid()),
            audit.actor_id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if removed.is_none() {
            return Err(LicenseRepoError::NotFound);
        }
        bump_global(&mut tx).await?;
        let what = license_target("license.removed", id.to_string());
        write_audit_details(&mut tx, audit, what, &json!({"license_id": id.to_string()}))
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn import_srl(
        &self,
        audit: &AuditEntry,
        idem: Option<&IdempotencyKey>,
        row: &NewSrlRow,
    ) -> Result<SrlImport, LicenseRepoError> {
        let offered = i64::try_from(row.sequence)
            .map_err(|_| db(DbError::IntegerOutOfRange("license_revocations.sequence")))?;
        let mut tx = self.admin.begin().await.map_err(db)?;
        if let Some(idem) = idem
            && let Slot::Replay(stored) = take_slot(&mut tx, idem).await?
        {
            return SrlImport::from_name(&stored).ok_or_else(|| {
                db(format!(
                    "idempotency outcome `{stored}` is not an SRL import"
                ))
            });
        }
        let replaced = sqlx::query_scalar!(
            "INSERT INTO license_revocations (id, envelope, srl_id, sequence, issued_at)
             VALUES (1, $1, $2, $3, timestamptz 'epoch' + $4::bigint * interval '1 microsecond')
             ON CONFLICT (id) DO UPDATE
               SET envelope = EXCLUDED.envelope, srl_id = EXCLUDED.srl_id, sequence = EXCLUDED.sequence,
                   issued_at = EXCLUDED.issued_at, imported_at = clock_timestamp()
               WHERE license_revocations.sequence < EXCLUDED.sequence
             RETURNING sequence",
            row.envelope,
            row.srl_id,
            offered,
            ts_to_micros(row.issued_at)
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if replaced.is_none() {
            let stored =
                sqlx::query!("SELECT sequence, envelope FROM license_revocations WHERE id = 1")
                    .fetch_one(&mut *tx)
                    .await
                    .map_err(db)?;
            if stored.sequence != offered || stored.envelope != row.envelope {
                return Err(LicenseRepoError::SrlRollback {
                    stored: to_u64(stored.sequence, "license_revocations.sequence")?,
                    offered: row.sequence,
                });
            }
            if let Some(idem) = idem {
                set_outcome(&mut tx, idem, SrlImport::AlreadyImported.name()).await?;
            }
            tx.commit().await.map_err(db)?;
            return Ok(SrlImport::AlreadyImported);
        }
        bump_global(&mut tx).await?;
        let what = Audited {
            action: "srl.imported",
            target_kind: "srl",
            target_id: row.srl_id.clone(),
            org: None,
            team: None,
        };
        let details = json!({"srl_id": row.srl_id, "sequence": row.sequence});
        write_audit_details(&mut tx, audit, what, &details)
            .await
            .map_err(db)?;
        if let Some(idem) = idem {
            set_outcome(&mut tx, idem, SrlImport::Imported.name()).await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(SrlImport::Imported)
    }

    async fn record_rejection(
        &self,
        audit: &AuditEntry,
        reason: &str,
        envelope_sha256: [u8; 32],
    ) -> Result<(), LicenseRepoError> {
        let sha_hex = hex::encode(envelope_sha256);
        let details = json!({"reason": reason, "envelope_sha256": sha_hex});
        self.audit_rejection(audit, sha_hex, &details).await
    }

    async fn record_gated_write(
        &self,
        audit: &AuditEntry,
        write: &GatedWrite,
    ) -> Result<(), LicenseRepoError> {
        let what = Audited {
            action: write.verdict.action(),
            target_kind: write.object_kind,
            target_id: write.object_id.clone(),
            org: write.org,
            team: None,
        };
        let details = json!({
            "feature": write.feature.id(),
            "write_class": write.class.as_str(),
        });
        let mut conn = self.admin.acquire().await.map_err(db)?;
        write_audit_details(&mut conn, audit, what, &details)
            .await
            .map_err(db)
    }

    async fn record_feature_alert(&self, a: &FeatureAlert) -> Result<(), LicenseRepoError> {
        let metadata = json!({
            "alert_type": a.kind.alert_type(),
            "feature": a.feature.id(),
            "scope": a.scope_key,
        });
        let mut conn = self.admin.acquire().await.map_err(db)?;
        alert(&mut conn, self.ids.as_ref(), &a.dedup_key, &metadata)
            .await
            .map(drop)
    }

    async fn clock_reading(&self) -> Result<ClockReading, LicenseRepoError> {
        let mut conn = self.admin.acquire().await.map_err(db)?;
        read_clock(&mut conn).await
    }

    async fn tick_clock(&self, lease: &LeaderLease) -> Result<ClockReading, LicenseRepoError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let stored = sqlx::query!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "pg_now!",
                      (extract(epoch from high_water_at) * 1000000)::bigint AS "high_water!",
                      (extract(epoch from rollback_detected_at) * 1000000)::bigint AS detected
                 FROM license_clock WHERE id = 1 FOR UPDATE"#
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        let pg_now = ts(stored.pg_now)?;
        let stored_high_water = ts(stored.high_water)?;
        let stored_detected = opt_ts(stored.detected)?;
        let rolled_back = is_rollback(pg_now, stored_high_water);
        let reading = ClockReading {
            pg_now,
            high_water_at: t_eval(pg_now, stored_high_water),
            rollback_detected_at: if rolled_back && stored_detected.is_none_or(|at| at < pg_now) {
                Some(pg_now)
            } else {
                stored_detected
            },
        };
        sqlx::query!(
            "UPDATE license_clock
                SET high_water_at = timestamptz 'epoch' + $1::bigint * interval '1 microsecond',
                    rollback_detected_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
              WHERE id = 1",
            ts_to_micros(reading.high_water_at),
            reading.rollback_detected_at.map(ts_to_micros)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if rolled_back {
            tracing::warn!(
                pg_now = %reading.pg_now,
                high_water_at = %reading.high_water_at,
                "license clock rollback detected"
            );
            let metadata = json!({
                "alert_type": "license_clock_rollback",
                "pg_now": reading.pg_now.to_string(),
                "high_water_at": reading.high_water_at.to_string(),
            });
            if alert(
                &mut tx,
                self.ids.as_ref(),
                &daily_key("license_clock_rollback", reading.t_eval()),
                &metadata,
            )
            .await?
            {
                let what = Audited {
                    action: "license.clock_rollback",
                    target_kind: "license_clock",
                    target_id: "license_clock".to_owned(),
                    org: None,
                    team: None,
                };
                write_audit_details(&mut tx, &self.system_audit(lease), what, &metadata)
                    .await
                    .map_err(db)?;
            }
        }
        tx.commit().await.map_err(db)?;
        Ok(reading)
    }

    async fn startup_high_water(&self) -> Result<Timestamp, LicenseRepoError> {
        let mut tx = self.admin.begin().await.map_err(db)?;
        let r = sqlx::query!(
            r#"SELECT (extract(epoch from high_water_at) * 1000000)::bigint AS "stored!",
                      (extract(epoch from (SELECT max(at) FROM audit_log)) * 1000000)::bigint AS max_audit,
                      (extract(epoch from (SELECT max(event_at) FROM spend_events)) * 1000000)::bigint AS max_spend
                 FROM license_clock WHERE id = 1 FOR UPDATE"#
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        let high = startup_high_water(ts(r.stored)?, opt_ts(r.max_audit)?, opt_ts(r.max_spend)?);
        sqlx::query!(
            "UPDATE license_clock
                SET high_water_at = timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
              WHERE id = 1",
            ts_to_micros(high)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(high)
    }

    async fn record_state(
        &self,
        lease: &LeaderLease,
        rec: &StateRecord,
    ) -> Result<RecordOutcome, LicenseRepoError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let stored = sqlx::query_scalar!("SELECT state FROM license_state WHERE id = 1 FOR UPDATE")
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
        let stored = parse_state(&stored)?;
        if stored != rec.from {
            tracing::debug!(
                stored = stored.name(),
                from = rec.from.name(),
                "license state record is stale"
            );
            return Ok(RecordOutcome::Stale);
        }
        let transition = stored != rec.to;
        let effective = rec.effective.map(|id| id.to_string());
        if transition {
            sqlx::query!(
                "UPDATE license_state
                    SET state = $1, effective_license_id = $2,
                        t_eval = timestamptz 'epoch' + $3::bigint * interval '1 microsecond', updated_at = now()
                  WHERE id = 1",
                rec.to.name(),
                rec.effective.map(|id| to_uuid(id.ulid())),
                ts_to_micros(rec.t_eval)
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            let details = json!({
                "from": stored.name(),
                "to": rec.to.name(),
                "t_eval": rec.t_eval.to_string(),
                "license_id": effective,
            });
            let what = Audited {
                action: "license.state_changed",
                target_kind: "license_state",
                target_id: "license_state".to_owned(),
                org: None,
                team: None,
            };
            write_audit_details(&mut tx, &self.system_audit(lease), what, &details)
                .await
                .map_err(db)?;
            tracing::info!(
                from = stored.name(),
                to = rec.to.name(),
                "license state changed"
            );
        }
        let alerted = match rec.daily_alert {
            Some(a) => {
                let metadata = json!({
                    "alert_type": a.alert_type(),
                    "state": rec.to.name(),
                    "t_eval": rec.t_eval.to_string(),
                    "license_id": effective,
                });
                alert(
                    &mut tx,
                    self.ids.as_ref(),
                    &daily_key(a.alert_type(), rec.t_eval),
                    &metadata,
                )
                .await?
            }
            None => false,
        };
        tx.commit().await.map_err(db)?;
        Ok(if transition || alerted {
            RecordOutcome::Written
        } else {
            RecordOutcome::Unchanged
        })
    }

    async fn clear_over_limit(
        &self,
        lease: &LeaderLease,
        limits: &Limits,
    ) -> Result<bool, LicenseRepoError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let names = ["orgs", "teams", "users"].map(str::to_owned);
        let usage = sqlx::query!(
            "SELECT name, value FROM license_usage WHERE name = ANY($1) ORDER BY name FOR UPDATE",
            names.as_slice()
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| Ok((r.name, to_u64(r.value, "license_usage.value")?)))
        .collect::<Result<BTreeMap<String, u64>, LicenseRepoError>>()?;
        let set = sqlx::query_scalar!(
            r#"SELECT over_limit_since IS NOT NULL AS "set!" FROM license_state WHERE id = 1 FOR UPDATE"#
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if !set {
            return Ok(false);
        }
        let value = |counter: &str| {
            usage
                .get(counter)
                .copied()
                .ok_or_else(|| db(format!("license_usage row `{counter}` is missing")))
        };
        let after = UsageAfter {
            users: value("users")?,
            orgs: value("orgs")?,
            teams: value("teams")?,
            idp_users: 0,
            auto_router: BTreeMap::new(),
        };
        if over_limit(&after, limits) {
            return Ok(false);
        }
        sqlx::query!(
            "UPDATE license_state SET over_limit_since = NULL, updated_at = now() WHERE id = 1"
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(true)
    }

    async fn reconcile_usage(
        &self,
        lease: &LeaderLease,
    ) -> Result<Vec<UsageDrift>, LicenseRepoError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let clock = read_clock(&mut tx).await?;
        let names = CORE_COUNTERS.map(str::to_owned);
        let stored = sqlx::query!(
            "SELECT name, value FROM license_usage WHERE name = ANY($1) ORDER BY name FOR UPDATE",
            names.as_slice()
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| Ok((r.name, to_u64(r.value, "license_usage.value")?)))
        .collect::<Result<BTreeMap<String, u64>, LicenseRepoError>>()?;
        let recounted = count_usage(&mut tx)
            .await?
            .into_iter()
            .map(|(counter, actual)| {
                let stored = stored
                    .get(counter)
                    .copied()
                    .ok_or_else(|| db(format!("license_usage row `{counter}` is missing")))?;
                Ok(UsageDrift {
                    counter: counter.to_owned(),
                    stored,
                    actual,
                })
            })
            .collect::<Result<Vec<_>, LicenseRepoError>>()?;
        let drifts: Vec<UsageDrift> = recounted
            .into_iter()
            .filter(|d| d.stored != d.actual)
            .collect();
        let counters: Vec<String> = drifts.iter().map(|d| d.counter.clone()).collect();
        let values = drifts
            .iter()
            .map(|d| {
                i64::try_from(d.actual)
                    .map_err(|_| db(DbError::IntegerOutOfRange("license_usage.value")))
            })
            .collect::<Result<Vec<i64>, LicenseRepoError>>()?;
        sqlx::query!(
            "UPDATE license_usage u SET value = d.value
               FROM unnest($1::text[], $2::bigint[]) AS d(name, value) WHERE u.name = d.name",
            &counters,
            &values
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        for d in &drifts {
            tracing::warn!(counter = %d.counter, stored = d.stored, actual = d.actual, "license usage counter drifted");
            let metadata = json!({
                "alert_type": "license_usage_drift",
                "counter": d.counter,
                "stored": d.stored,
                "actual": d.actual,
            });
            alert(
                &mut tx,
                self.ids.as_ref(),
                &daily_key(
                    &format!("license_usage_drift:{}", d.counter),
                    clock.t_eval(),
                ),
                &metadata,
            )
            .await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(drifts)
    }
}

async fn read_clock(conn: &mut PgConnection) -> Result<ClockReading, LicenseRepoError> {
    let r = sqlx::query!(
        r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "pg_now!",
                  (extract(epoch from high_water_at) * 1000000)::bigint AS "high_water!",
                  (extract(epoch from rollback_detected_at) * 1000000)::bigint AS detected
             FROM license_clock WHERE id = 1"#
    )
    .fetch_one(conn)
    .await
    .map_err(db)?;
    Ok(ClockReading {
        pg_now: ts(r.pg_now)?,
        high_water_at: ts(r.high_water)?,
        rollback_detected_at: opt_ts(r.detected)?,
    })
}
