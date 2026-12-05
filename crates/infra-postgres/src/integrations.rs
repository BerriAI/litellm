//! Destination storage (design §8.19.3): the integrations themselves, their delivery cursors
//! and leases, dead letters and gaps, and the writer of `ops` alerts.
//!
//! A cursor is leased by bumping `lease_epoch`; `advance`, `fail`, `renew` and `release` only
//! write when the caller's epoch is still the stored one, so a holder whose lease expired and
//! was taken over can never move the cursor. `integrations.status` is the administrator's
//! intent and `integration_cursors.state` the system's (D22); a destination is claimed only
//! when both allow it.
//!
//! The breaker's `open_until` has no column: while the breaker is not closed the cursor's
//! `next_attempt_at` is the end of the open period (the delivery worker writes it that way), so
//! a claim rebuilds `open_until` from it.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Display;
use std::future::Future;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};

use jiff::{SignedDuration, Timestamp};
use litellm_domain::alerting::{AlertFacts, AlertType, Level, dedup_key};
use litellm_domain::ids::{
    ApiKeyId, CredentialId, EventId, InstanceId, IntegrationId, OrgId, TeamId,
};
use litellm_domain::integrations::binding::inline_secret_path;
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{
    EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_domain::resilience::{BreakerSnapshot, BreakerState};
use litellm_ports::alerting::{
    AlertWriteError, OpsAlert, OpsAlertWriter, SidecarAlert, SidecarLedger,
};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{
    ClaimedCursor, CursorError, CursorRepo, DeferredBacklogRepo, DeferredEviction, DeferredLimits,
    DlqEntry, DlqRepo, ExternalLogRecord, ExternalLogRepo, ExternalScopeRefusal, FailureRecord,
    Gap, GapReason, GapRepo, IntegrationRecord, IntegrationRepo, LEASE_TTL, RepoError,
};
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::tenancy::AuditEntry;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use crate::error::DbError;
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

pub(crate) type Boxed<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// The longest `last_error` kept on a cursor, in characters.
const LAST_ERROR_CHARS: usize = 512;

/// Minimum spacing of the "ops alert write failed" warning per alert type.
const OPS_WARN_INTERVAL: SignedDuration = SignedDuration::from_secs(60);

const UNIQUE_VIOLATION: &str = "23505";

fn cursor_db(e: impl Display) -> CursorError {
    CursorError::Db(e.to_string())
}

pub(crate) fn repo_db(e: impl Display) -> RepoError {
    RepoError::Db(e.to_string())
}

pub(crate) fn to_i64(v: u64, what: &'static str) -> Result<i64, DbError> {
    i64::try_from(v).map_err(|_| DbError::IntegerOutOfRange(what))
}

pub(crate) fn to_u64(v: i64, what: &'static str) -> Result<u64, DbError> {
    u64::try_from(v).map_err(|_| DbError::IntegerOutOfRange(what))
}

fn to_i32(v: u32, what: &'static str) -> Result<i32, DbError> {
    i32::try_from(v).map_err(|_| DbError::IntegerOutOfRange(what))
}

pub(crate) fn to_u32(v: i32, what: &'static str) -> Result<u32, DbError> {
    u32::try_from(v).map_err(|_| DbError::IntegerOutOfRange(what))
}

fn breaker_name(s: BreakerState) -> &'static str {
    match s {
        BreakerState::Closed => "closed",
        BreakerState::Open => "open",
        BreakerState::HalfOpen => "half_open",
    }
}

pub(crate) fn breaker_state(name: &str) -> Result<BreakerState, DbError> {
    match name {
        "closed" => Ok(BreakerState::Closed),
        "open" => Ok(BreakerState::Open),
        "half_open" => Ok(BreakerState::HalfOpen),
        other => Err(DbError::Unreadable {
            column: "breaker_state",
            value: other.to_owned(),
        }),
    }
}

/// A [`BreakerSnapshot`] as the columns it is stored in.
struct BreakerCols {
    state: &'static str,
    failures: i32,
    window_start: i64,
    total: i32,
    failed: i32,
}

fn breaker_cols(b: &BreakerSnapshot) -> Result<BreakerCols, DbError> {
    Ok(BreakerCols {
        state: breaker_name(b.state),
        failures: to_i32(b.consecutive_failures, "consecutive_failures")?,
        window_start: ts_to_micros(b.window_start),
        total: to_i32(b.window_total, "breaker_window_total")?,
        failed: to_i32(b.window_failed, "breaker_window_failed")?,
    })
}

fn truncated(error: &str) -> String {
    error.chars().take(LAST_ERROR_CHARS).collect()
}

/// [`CursorRepo`], [`DlqRepo`], [`GapRepo`] and [`IntegrationRepo`] over the jobs pool (delivery)
/// and the admin pool (destination management).
#[derive(Debug, Clone)]
pub struct PgIntegrations {
    jobs: PgPool,
    pub(crate) admin: PgPool,
}

impl PgIntegrations {
    pub fn new(pools: &PgPools) -> PgIntegrations {
        PgIntegrations {
            jobs: pools.jobs().clone(),
            admin: pools.admin().clone(),
        }
    }

    async fn claim_due(
        &self,
        instance: InstanceId,
        slots: u32,
        now: Timestamp,
    ) -> Result<Vec<ClaimedCursor>, CursorError> {
        let ttl = duration_to_micros(LEASE_TTL).map_err(cursor_db)?;
        let mut rows = sqlx::query!(
            r#"WITH t AS (SELECT timestamptz 'epoch' + $1::bigint * interval '1 microsecond' AS at),
                    due AS (
                      SELECT c.integration_id FROM integration_cursors c
                        JOIN integrations i ON i.id = c.integration_id
                       CROSS JOIN t
                       WHERE c.state IN ('active', 'deferred_unlicensed') AND i.status = 'active'
                         AND (c.lease_until IS NULL OR c.lease_until < t.at)
                         AND c.next_attempt_at <= t.at
                       ORDER BY c.next_attempt_at
                         FOR UPDATE OF c SKIP LOCKED
                       LIMIT $2)
               UPDATE integration_cursors u
                  SET lease_owner = $3, lease_epoch = u.lease_epoch + 1,
                      lease_until = t.at + $4::bigint * interval '1 microsecond'
                 FROM due, t
                WHERE u.integration_id = due.integration_id
               RETURNING u.integration_id, u.cursor_seq, u.lease_epoch, u.consecutive_failures,
                         u.breaker_state, u.breaker_window_total, u.breaker_window_failed,
                         (extract(epoch FROM u.breaker_window_start) * 1000000)::bigint AS window_micros,
                         (extract(epoch FROM u.next_attempt_at) * 1000000)::bigint AS "next_micros!""#,
            ts_to_micros(now),
            i64::from(slots),
            to_uuid(instance.ulid()),
            ttl
        )
        .fetch_all(&self.jobs)
        .await
        .map_err(cursor_db)?;
        rows.sort_by_key(|r| r.next_micros);
        rows.into_iter()
            .map(|r| {
                let state = breaker_state(&r.breaker_state).map_err(cursor_db)?;
                let open_until = match state {
                    BreakerState::Closed => None,
                    BreakerState::Open | BreakerState::HalfOpen => {
                        Some(ts_from_micros(r.next_micros).map_err(cursor_db)?)
                    }
                };
                let window_start = match r.window_micros {
                    Some(us) => ts_from_micros(us).map_err(cursor_db)?,
                    None => Timestamp::UNIX_EPOCH,
                };
                Ok(ClaimedCursor {
                    integration_id: IntegrationId::new(from_uuid(r.integration_id)),
                    cursor_seq: to_u64(r.cursor_seq, "cursor_seq").map_err(cursor_db)?,
                    lease_epoch: to_u64(r.lease_epoch, "lease_epoch").map_err(cursor_db)?,
                    claimed_at: now,
                    breaker: BreakerSnapshot {
                        state,
                        consecutive_failures: to_u32(
                            r.consecutive_failures,
                            "consecutive_failures",
                        )
                        .map_err(cursor_db)?,
                        window_start,
                        window_total: to_u32(r.breaker_window_total, "breaker_window_total")
                            .map_err(cursor_db)?,
                        window_failed: to_u32(r.breaker_window_failed, "breaker_window_failed")
                            .map_err(cursor_db)?,
                        open_until,
                    },
                })
            })
            .collect()
    }

    async fn advance_to(
        &self,
        c: &ClaimedCursor,
        to_seq: u64,
        breaker: BreakerSnapshot,
    ) -> Result<(), CursorError> {
        let b = breaker_cols(&breaker).map_err(cursor_db)?;
        let done = sqlx::query!(
            "UPDATE integration_cursors
                SET cursor_seq = $3, consecutive_failures = $4, breaker_state = $5,
                    breaker_window_start = timestamptz 'epoch' + $6::bigint * interval '1 microsecond',
                    breaker_window_total = $7, breaker_window_failed = $8,
                    next_attempt_at = timestamptz 'epoch' + $9::bigint * interval '1 microsecond',
                    last_error = NULL,
                    state = CASE WHEN state = 'deferred_unlicensed' THEN 'active' ELSE state END
              WHERE integration_id = $1 AND lease_epoch = $2",
            to_uuid(c.integration_id.ulid()),
            to_i64(c.lease_epoch, "lease_epoch").map_err(cursor_db)?,
            to_i64(to_seq, "to_seq").map_err(cursor_db)?,
            b.failures,
            b.state,
            b.window_start,
            b.total,
            b.failed,
            ts_to_micros(c.claimed_at)
        )
        .execute(&self.jobs)
        .await
        .map_err(cursor_db)?;
        held(done.rows_affected())
    }

    async fn record_failure(
        &self,
        c: &ClaimedCursor,
        outcome: FailureRecord,
    ) -> Result<(), CursorError> {
        let b = breaker_cols(&outcome.breaker).map_err(cursor_db)?;
        let done = sqlx::query!(
            "UPDATE integration_cursors
                SET consecutive_failures = $3, breaker_state = $4,
                    breaker_window_start = timestamptz 'epoch' + $5::bigint * interval '1 microsecond',
                    breaker_window_total = $6, breaker_window_failed = $7,
                    next_attempt_at = timestamptz 'epoch' + $8::bigint * interval '1 microsecond',
                    last_error = $9,
                    state = CASE WHEN $10::boolean THEN 'misconfigured'
                                 WHEN state = 'deferred_unlicensed' THEN 'active'
                                 ELSE state END
              WHERE integration_id = $1 AND lease_epoch = $2",
            to_uuid(c.integration_id.ulid()),
            to_i64(c.lease_epoch, "lease_epoch").map_err(cursor_db)?,
            b.failures,
            b.state,
            b.window_start,
            b.total,
            b.failed,
            ts_to_micros(outcome.next_attempt_at),
            truncated(&outcome.error),
            outcome.pause
        )
        .execute(&self.jobs)
        .await
        .map_err(cursor_db)?;
        held(done.rows_affected())
    }

    async fn rewind_to(&self, integration: IntegrationId, to_seq: u64) -> Result<(), CursorError> {
        let id = to_uuid(integration.ulid());
        let target = to_i64(to_seq, "to_seq").map_err(cursor_db)?;
        let mut tx = self.jobs.begin().await.map_err(cursor_db)?;
        let cursor = sqlx::query_scalar!(
            "SELECT cursor_seq FROM integration_cursors WHERE integration_id = $1 FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(cursor_db)?
        .ok_or(CursorError::NotFound)?;
        if target > cursor {
            return Err(CursorError::AheadOfCursor);
        }
        let floor = sqlx::query_scalar!(
            r#"SELECT COALESCE((SELECT min(seq) FROM event_log) - 1,
                               (SELECT high FROM event_log_watermark WHERE singleton)) AS "floor!""#
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(cursor_db)?;
        if target < floor {
            return Err(CursorError::BeforeRetention {
                floor: to_u64(floor, "floor").map_err(cursor_db)?,
            });
        }
        sqlx::query!(
            "UPDATE integration_cursors
                SET cursor_seq = $2, lease_epoch = lease_epoch + 1, lease_owner = NULL,
                    lease_until = NULL
              WHERE integration_id = $1",
            id,
            target
        )
        .execute(&mut *tx)
        .await
        .map_err(cursor_db)?;
        tx.commit().await.map_err(cursor_db)
    }

    async fn resume_cursor(
        &self,
        integration: IntegrationId,
        now: Timestamp,
    ) -> Result<(), CursorError> {
        let id = to_uuid(integration.ulid());
        let done = sqlx::query!(
            "UPDATE integration_cursors
                SET state = 'active', consecutive_failures = 0, breaker_state = 'closed',
                    breaker_window_start = NULL, breaker_window_total = 0,
                    breaker_window_failed = 0, last_error = NULL,
                    next_attempt_at = LEAST(next_attempt_at,
                      timestamptz 'epoch' + $2::bigint * interval '1 microsecond')
              WHERE integration_id = $1 AND state IN ('misconfigured', 'stalled')",
            id,
            ts_to_micros(now)
        )
        .execute(&self.jobs)
        .await
        .map_err(cursor_db)?;
        if done.rows_affected() > 0 {
            return Ok(());
        }
        let exists = sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM integration_cursors WHERE integration_id = $1) AS "exists!""#,
            id
        )
        .fetch_one(&self.jobs)
        .await
        .map_err(cursor_db)?;
        if exists {
            Ok(())
        } else {
            Err(CursorError::NotFound)
        }
    }

    async fn defer_cursor(
        &self,
        c: &ClaimedCursor,
        retry_at: Timestamp,
    ) -> Result<(), CursorError> {
        let done = sqlx::query!(
            "UPDATE integration_cursors
                SET state = 'deferred_unlicensed',
                    next_attempt_at = timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
              WHERE integration_id = $1 AND lease_epoch = $2",
            to_uuid(c.integration_id.ulid()),
            to_i64(c.lease_epoch, "lease_epoch").map_err(cursor_db)?,
            ts_to_micros(retry_at)
        )
        .execute(&self.jobs)
        .await
        .map_err(cursor_db)?;
        held(done.rows_affected())
    }

    async fn resume_kinds(
        &self,
        kinds: &[IntegrationKind],
        now: Timestamp,
    ) -> Result<u64, CursorError> {
        let names: Vec<String> = kinds.iter().map(|kind| kind.id().to_owned()).collect();
        let done = sqlx::query!(
            "UPDATE integration_cursors c
                SET state = 'active',
                    next_attempt_at = LEAST(c.next_attempt_at,
                      timestamptz 'epoch' + $2::bigint * interval '1 microsecond')
               FROM integrations i
              WHERE i.id = c.integration_id AND c.state = 'deferred_unlicensed'
                AND i.kind = ANY($1::text[])",
            &names,
            ts_to_micros(now)
        )
        .execute(&self.jobs)
        .await
        .map_err(cursor_db)?;
        Ok(done.rows_affected())
    }
}

fn held(rows: u64) -> Result<(), CursorError> {
    if rows == 0 {
        Err(CursorError::LeaseLost)
    } else {
        Ok(())
    }
}

impl CursorRepo for PgIntegrations {
    fn claim(
        &self,
        instance: InstanceId,
        slots: u32,
        now: Timestamp,
    ) -> Boxed<'_, Result<Vec<ClaimedCursor>, CursorError>> {
        Box::pin(self.claim_due(instance, slots, now))
    }

    fn advance<'a>(
        &'a self,
        c: &'a ClaimedCursor,
        to_seq: u64,
        breaker: BreakerSnapshot,
    ) -> Boxed<'a, Result<(), CursorError>> {
        Box::pin(self.advance_to(c, to_seq, breaker))
    }

    fn fail<'a>(
        &'a self,
        c: &'a ClaimedCursor,
        outcome: FailureRecord,
    ) -> Boxed<'a, Result<(), CursorError>> {
        Box::pin(self.record_failure(c, outcome))
    }

    fn renew<'a>(
        &'a self,
        c: &'a ClaimedCursor,
        now: Timestamp,
    ) -> Boxed<'a, Result<(), CursorError>> {
        Box::pin(async move {
            let ttl = duration_to_micros(LEASE_TTL).map_err(cursor_db)?;
            let done = sqlx::query!(
                "UPDATE integration_cursors
                    SET lease_until = timestamptz 'epoch' + ($3::bigint + $4::bigint) * interval '1 microsecond'
                  WHERE integration_id = $1 AND lease_epoch = $2",
                to_uuid(c.integration_id.ulid()),
                to_i64(c.lease_epoch, "lease_epoch").map_err(cursor_db)?,
                ts_to_micros(now),
                ttl
            )
            .execute(&self.jobs)
            .await
            .map_err(cursor_db)?;
            held(done.rows_affected())
        })
    }

    fn release<'a>(&'a self, c: &'a ClaimedCursor) -> Boxed<'a, Result<(), CursorError>> {
        Box::pin(async move {
            let done = sqlx::query!(
                "UPDATE integration_cursors SET lease_owner = NULL, lease_until = NULL
                  WHERE integration_id = $1 AND lease_epoch = $2",
                to_uuid(c.integration_id.ulid()),
                to_i64(c.lease_epoch, "lease_epoch").map_err(cursor_db)?
            )
            .execute(&self.jobs)
            .await
            .map_err(cursor_db)?;
            held(done.rows_affected())
        })
    }

    fn rewind(
        &self,
        integration: IntegrationId,
        to_seq: u64,
    ) -> Boxed<'_, Result<(), CursorError>> {
        Box::pin(self.rewind_to(integration, to_seq))
    }

    fn resume(
        &self,
        integration: IntegrationId,
        now: Timestamp,
    ) -> Boxed<'_, Result<(), CursorError>> {
        Box::pin(self.resume_cursor(integration, now))
    }

    fn defer_unlicensed<'a>(
        &'a self,
        c: &'a ClaimedCursor,
        retry_at: Timestamp,
    ) -> Boxed<'a, Result<(), CursorError>> {
        Box::pin(self.defer_cursor(c, retry_at))
    }

    fn resume_deferred<'a>(
        &'a self,
        kinds: &'a [IntegrationKind],
        now: Timestamp,
    ) -> Boxed<'a, Result<u64, CursorError>> {
        Box::pin(self.resume_kinds(kinds, now))
    }
}

/// [`DeferredBacklogRepo`] over the jobs pool.
#[derive(Debug, Clone)]
pub struct PgDeferredBacklog {
    pool: PgPool,
}

/// What a failed sweep shows to operators: the stage and nothing the database said, which can
/// carry statement text or connection details. The cause goes to the log as its SQLSTATE only.
fn sweep_failed(stage: &'static str, error: &sqlx::Error) -> JobError {
    let code = match error {
        sqlx::Error::Database(database) => database.code().map(|code| code.into_owned()),
        _ => None,
    };
    tracing::error!(
        event = "entitlement_sweep_failed",
        stage,
        sqlstate = code.as_deref().unwrap_or("none")
    );
    JobError::Job(format!("entitlement_sweep_failed: {stage}"))
}

impl PgDeferredBacklog {
    pub fn new(pools: &PgPools) -> PgDeferredBacklog {
        PgDeferredBacklog {
            pool: pools.jobs().clone(),
        }
    }

    async fn evict_in_tx(
        &self,
        lease: &LeaderLease,
        now: Timestamp,
        limits: DeferredLimits,
    ) -> Result<Vec<DeferredEviction>, JobError> {
        let retention = duration_to_micros(limits.retention).map_err(|_| {
            JobError::Job("entitlement_sweep_failed: retention_out_of_range".to_owned())
        })?;
        let capacity = to_i64(limits.capacity_bytes, "capacity_bytes").map_err(|_| {
            JobError::Job("entitlement_sweep_failed: capacity_out_of_range".to_owned())
        })?;
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| sweep_failed("begin", &e))?;
        fence(&mut tx, lease).await?;
        let rows = sqlx::query_as!(
            EvictionRow,
            r#"WITH due AS (
                 SELECT c.integration_id, c.cursor_seq, i.scope, i.org_id, i.team_id, i.key_id,
                        i.event_kinds, i.kind
                   FROM integration_cursors c JOIN integrations i ON i.id = c.integration_id
                  WHERE c.state = 'deferred_unlicensed'
                    FOR UPDATE OF c),
               sized AS (
                 SELECT d.integration_id, e.seq, e.sequenced_at,
                        sum(pg_column_size(e.*)::bigint)
                          OVER (PARTITION BY d.integration_id ORDER BY e.seq DESC)::bigint
                          AS newest_first
                   FROM due d JOIN event_log e ON e.seq > d.cursor_seq
                  WHERE (d.scope = 'global'
                         OR (d.scope = 'org' AND e.org_id = d.org_id)
                         OR (d.scope = 'team' AND e.org_id = d.org_id AND e.team_id = d.team_id)
                         OR (d.scope = 'key' AND e.org_id = d.org_id AND e.team_id = d.team_id
                             AND e.key_id = d.key_id))
                    AND (cardinality(d.event_kinds) = 0 OR e.kind = ANY(d.event_kinds))),
               cut AS (
                 SELECT integration_id, max(seq) AS to_seq
                   FROM sized
                  WHERE sequenced_at < timestamptz 'epoch'
                          + ($1::bigint - $2::bigint) * interval '1 microsecond'
                     OR newest_first > $3
                  GROUP BY integration_id),
               counted AS (
                 SELECT k.integration_id, k.to_seq, count(s.seq) AS events
                   FROM cut k JOIN sized s
                     ON s.integration_id = k.integration_id AND s.seq <= k.to_seq
                  GROUP BY k.integration_id, k.to_seq),
               gaps AS (
                 INSERT INTO integration_gaps (integration_id, from_seq, to_seq, reason)
                 SELECT d.integration_id, d.cursor_seq + 1, k.to_seq, 'deferred_evicted'
                   FROM counted k JOIN due d ON d.integration_id = k.integration_id
                 ON CONFLICT (integration_id, from_seq) DO UPDATE
                   SET to_seq = GREATEST(integration_gaps.to_seq, EXCLUDED.to_seq)
                 RETURNING integration_id),
               moved AS (
                 UPDATE integration_cursors c
                    SET cursor_seq = k.to_seq, lease_epoch = c.lease_epoch + 1,
                        lease_owner = NULL, lease_until = NULL
                   FROM counted k
                  WHERE c.integration_id = k.integration_id
                 RETURNING c.integration_id)
               SELECT d.integration_id AS "integration_id!", d.org_id AS "org_id?", d.kind AS "kind!",
                      d.cursor_seq + 1 AS "from_seq!",
                      k.to_seq AS "to_seq!", k.events AS "events!"
                 FROM counted k
                 JOIN due d ON d.integration_id = k.integration_id
                 JOIN moved m ON m.integration_id = k.integration_id
                ORDER BY d.integration_id"#,
            ts_to_micros(now),
            retention,
            capacity
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(|e| sweep_failed("evict", &e))?;
        tx.commit().await.map_err(|e| sweep_failed("commit", &e))?;
        Ok(rows.into_iter().filter_map(eviction_of).collect())
    }
}

struct EvictionRow {
    integration_id: Uuid,
    org_id: Option<Uuid>,
    kind: String,
    from_seq: i64,
    to_seq: i64,
    events: i64,
}

fn eviction_of(row: EvictionRow) -> Option<DeferredEviction> {
    let kind = IntegrationKind::from_str(&row.kind)
        .inspect_err(|_| {
            tracing::error!(integration = %from_uuid(row.integration_id), "evicted destination has an unknown kind");
        })
        .ok()?;
    Some(DeferredEviction {
        integration_id: IntegrationId::new(from_uuid(row.integration_id)),
        org: row.org_id.map(|org| OrgId::new(from_uuid(org))),
        kind,
        from_seq: u64::try_from(row.from_seq).ok()?,
        to_seq: u64::try_from(row.to_seq).ok()?,
        events: u64::try_from(row.events).ok()?,
    })
}

impl DeferredBacklogRepo for PgDeferredBacklog {
    fn evict<'a>(
        &'a self,
        lease: &'a LeaderLease,
        now: Timestamp,
        limits: DeferredLimits,
    ) -> Boxed<'a, Result<Vec<DeferredEviction>, JobError>> {
        Box::pin(self.evict_in_tx(lease, now, limits))
    }
}

/// The metadata copy of an event kept in `integration_dlq.event` (D24). `seq` and `event_id`
/// are columns of the row, the content is never copied.
#[derive(Serialize, Deserialize)]
struct StoredEvent {
    schema_version: u16,
    kind: String,
    org: Option<OrgId>,
    team: Option<TeamId>,
    key: Option<ApiKeyId>,
    body: Value,
    #[serde(default)]
    had_content: bool,
}

fn store_event(ev: &IntegrationEvent, had_content: bool) -> Result<Value, RepoError> {
    serde_json::to_value(StoredEvent {
        schema_version: ev.schema_version,
        kind: ev.kind.as_str().to_owned(),
        org: ev.org,
        team: ev.team,
        key: ev.key,
        body: serde_json::to_value(&ev.body).map_err(repo_db)?,
        had_content,
    })
    .map_err(repo_db)
}

struct DlqRow {
    seq: i64,
    event_id: Uuid,
    event: Value,
    reason: String,
    attempts: i32,
    failed_micros: i64,
}

fn dlq_entry(row: DlqRow) -> Result<DlqEntry, RepoError> {
    let stored: StoredEvent = serde_json::from_value(row.event).map_err(repo_db)?;
    let kind = stored.kind.parse::<EventKind>().map_err(repo_db)?;
    Ok(DlqEntry {
        event: IntegrationEvent {
            schema_version: stored.schema_version,
            seq: to_u64(row.seq, "seq").map_err(repo_db)?,
            event_id: EventId::new(from_uuid(row.event_id)),
            kind,
            org: stored.org,
            team: stored.team,
            key: stored.key,
            body: EventBody::from_metadata(kind, stored.body).map_err(repo_db)?,
            content: None,
        },
        reason: row.reason,
        attempts: to_u32(row.attempts, "attempts").map_err(repo_db)?,
        parked_at: ts_from_micros(row.failed_micros).map_err(repo_db)?,
        had_content: stored.had_content,
    })
}

impl PgIntegrations {
    async fn park(&self, integration: IntegrationId, entry: &DlqEntry) -> Result<(), RepoError> {
        sqlx::query!(
            "INSERT INTO integration_dlq (integration_id, seq, event_id, event, reason, attempts, failed_at)
             VALUES ($1, $2, $3, $4, $5, $6, timestamptz 'epoch' + $7::bigint * interval '1 microsecond')
             ON CONFLICT (integration_id, seq) DO UPDATE
               SET event_id = EXCLUDED.event_id, event = EXCLUDED.event, reason = EXCLUDED.reason,
                   attempts = EXCLUDED.attempts, failed_at = EXCLUDED.failed_at",
            to_uuid(integration.ulid()),
            to_i64(entry.event.seq, "seq").map_err(repo_db)?,
            to_uuid(entry.event.event_id.ulid()),
            store_event(&entry.event, entry.had_content)?,
            entry.reason,
            to_i32(entry.attempts, "attempts").map_err(repo_db)?,
            ts_to_micros(entry.parked_at)
        )
        .execute(&self.jobs)
        .await
        .map_err(repo_db)?;
        Ok(())
    }

    async fn parked(
        &self,
        integration: IntegrationId,
        limit: u32,
    ) -> Result<Vec<DlqEntry>, RepoError> {
        let rows = sqlx::query_as!(
            DlqRow,
            r#"SELECT seq, event_id, event, reason, attempts,
                      (extract(epoch FROM failed_at) * 1000000)::bigint AS "failed_micros!"
                 FROM integration_dlq WHERE integration_id = $1 ORDER BY seq LIMIT $2"#,
            to_uuid(integration.ulid()),
            i64::from(limit)
        )
        .fetch_all(&self.jobs)
        .await
        .map_err(repo_db)?;
        rows.into_iter().map(dlq_entry).collect()
    }

    async fn reset_for_replay(
        &self,
        integration: IntegrationId,
        seq: u64,
    ) -> Result<DlqEntry, RepoError> {
        let row = sqlx::query_as!(
            DlqRow,
            r#"UPDATE integration_dlq SET attempts = 0
                WHERE integration_id = $1 AND seq = $2
            RETURNING seq, event_id, event, reason, attempts,
                      (extract(epoch FROM failed_at) * 1000000)::bigint AS "failed_micros!""#,
            to_uuid(integration.ulid()),
            to_i64(seq, "seq").map_err(repo_db)?
        )
        .fetch_optional(&self.jobs)
        .await
        .map_err(repo_db)?
        .ok_or(RepoError::NotFound)?;
        dlq_entry(row)
    }
}

impl DlqRepo for PgIntegrations {
    fn push<'a>(
        &'a self,
        integration: IntegrationId,
        entry: &'a DlqEntry,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.park(integration, entry))
    }

    fn list(
        &self,
        integration: IntegrationId,
        limit: u32,
    ) -> Boxed<'_, Result<Vec<DlqEntry>, RepoError>> {
        Box::pin(self.parked(integration, limit))
    }

    fn replay(
        &self,
        integration: IntegrationId,
        seq: u64,
    ) -> Boxed<'_, Result<DlqEntry, RepoError>> {
        Box::pin(self.reset_for_replay(integration, seq))
    }

    fn discard(&self, integration: IntegrationId, seq: u64) -> Boxed<'_, Result<(), RepoError>> {
        Box::pin(async move {
            let done = sqlx::query!(
                "DELETE FROM integration_dlq WHERE integration_id = $1 AND seq = $2",
                to_uuid(integration.ulid()),
                to_i64(seq, "seq").map_err(repo_db)?
            )
            .execute(&self.jobs)
            .await
            .map_err(repo_db)?;
            if done.rows_affected() == 0 {
                return Err(RepoError::NotFound);
            }
            Ok(())
        })
    }
}

fn reason_name(r: GapReason) -> &'static str {
    match r {
        GapReason::Retention => "retention",
        GapReason::DeferredEvicted => "deferred_evicted",
    }
}

fn gap_reason(name: &str) -> Result<GapReason, DbError> {
    match name {
        "retention" => Ok(GapReason::Retention),
        "deferred_evicted" => Ok(GapReason::DeferredEvicted),
        other => Err(DbError::Unreadable {
            column: "reason",
            value: other.to_owned(),
        }),
    }
}

impl GapRepo for PgIntegrations {
    fn record(&self, integration: IntegrationId, gap: Gap) -> Boxed<'_, Result<(), RepoError>> {
        Box::pin(async move {
            sqlx::query!(
                "INSERT INTO integration_gaps (integration_id, from_seq, to_seq, reason, recorded_at)
                 VALUES ($1, $2, $3, $4, timestamptz 'epoch' + $5::bigint * interval '1 microsecond')
                 ON CONFLICT (integration_id, from_seq) DO UPDATE
                   SET to_seq = GREATEST(integration_gaps.to_seq, EXCLUDED.to_seq)",
                to_uuid(integration.ulid()),
                to_i64(gap.from_seq, "from_seq").map_err(repo_db)?,
                to_i64(gap.to_seq, "to_seq").map_err(repo_db)?,
                reason_name(gap.reason),
                ts_to_micros(gap.recorded_at)
            )
            .execute(&self.jobs)
            .await
            .map_err(repo_db)?;
            Ok(())
        })
    }

    fn list(&self, integration: IntegrationId) -> Boxed<'_, Result<Vec<Gap>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT from_seq, to_seq, reason,
                          (extract(epoch FROM recorded_at) * 1000000)::bigint AS "recorded_micros!"
                     FROM integration_gaps WHERE integration_id = $1 ORDER BY from_seq"#,
                to_uuid(integration.ulid())
            )
            .fetch_all(&self.jobs)
            .await
            .map_err(repo_db)?;
            rows.into_iter()
                .map(|r| {
                    Ok(Gap {
                        from_seq: to_u64(r.from_seq, "from_seq").map_err(repo_db)?,
                        to_seq: to_u64(r.to_seq, "to_seq").map_err(repo_db)?,
                        reason: gap_reason(&r.reason).map_err(repo_db)?,
                        recorded_at: ts_from_micros(r.recorded_micros).map_err(repo_db)?,
                    })
                })
                .collect()
        })
    }
}

pub(crate) fn check_config(config: &Value) -> Result<(), RepoError> {
    match inline_secret_path(config) {
        Some(path) => Err(RepoError::SecretInConfig { path }),
        None => Ok(()),
    }
}

pub(crate) fn scope_cols(
    scope: &IntegrationScope,
) -> (&'static str, Option<Uuid>, Option<Uuid>, Option<Uuid>) {
    match scope {
        IntegrationScope::Global => ("global", None, None, None),
        IntegrationScope::Org(org) => ("org", Some(to_uuid(org.ulid())), None, None),
        IntegrationScope::Team { org, team } => (
            "team",
            Some(to_uuid(org.ulid())),
            Some(to_uuid(team.ulid())),
            None,
        ),
        IntegrationScope::Key { org, team, key } => (
            "key",
            Some(to_uuid(org.ulid())),
            Some(to_uuid(team.ulid())),
            Some(to_uuid(key.ulid())),
        ),
    }
}

pub(crate) fn content_name(c: ContentMode) -> &'static str {
    match c {
        ContentMode::None => "none",
        ContentMode::Redacted => "redacted",
        ContentMode::Full => "full",
    }
}

fn content_mode(name: &str) -> Result<ContentMode, DbError> {
    match name {
        "none" => Ok(ContentMode::None),
        "redacted" => Ok(ContentMode::Redacted),
        "full" => Ok(ContentMode::Full),
        other => Err(DbError::Unreadable {
            column: "content",
            value: other.to_owned(),
        }),
    }
}

pub(crate) struct IntegrationRow {
    pub(crate) id: Uuid,
    pub(crate) scope: String,
    pub(crate) org_id: Option<Uuid>,
    pub(crate) team_id: Option<Uuid>,
    pub(crate) key_id: Option<Uuid>,
    pub(crate) kind: String,
    pub(crate) name: String,
    pub(crate) config: Value,
    pub(crate) credential_id: Option<Uuid>,
    pub(crate) event_kinds: Vec<String>,
    pub(crate) status: String,
    pub(crate) suppress_inherited: bool,
    pub(crate) content: String,
    pub(crate) version: i64,
    pub(crate) created_by: String,
}

fn unreadable_scope(scope: &str) -> RepoError {
    repo_db(DbError::Unreadable {
        column: "scope",
        value: scope.to_owned(),
    })
}

fn scope_of(row: &IntegrationRow) -> Result<IntegrationScope, RepoError> {
    scope_from(&row.scope, row.org_id, row.team_id, row.key_id)
}

/// The scope a row's `scope` column and its owner columns describe; any other combination is
/// unreadable.
pub(crate) fn scope_from(
    scope: &str,
    org: Option<Uuid>,
    team: Option<Uuid>,
    key: Option<Uuid>,
) -> Result<IntegrationScope, RepoError> {
    let org = org.map(|id| OrgId::new(from_uuid(id)));
    let team = team.map(|id| TeamId::new(from_uuid(id)));
    let key = key.map(|id| ApiKeyId::new(from_uuid(id)));
    match (scope, org, team, key) {
        ("global", None, None, None) => Ok(IntegrationScope::Global),
        ("org", Some(org), None, None) => Ok(IntegrationScope::Org(org)),
        ("team", Some(org), Some(team), None) => Ok(IntegrationScope::Team { org, team }),
        ("key", Some(org), Some(team), Some(key)) => Ok(IntegrationScope::Key { org, team, key }),
        _ => Err(unreadable_scope(scope)),
    }
}

pub(crate) fn record_of(row: IntegrationRow) -> Result<IntegrationRecord, RepoError> {
    let scope = scope_of(&row)?;
    let event_kinds = row
        .event_kinds
        .iter()
        .map(|k| k.parse::<EventKind>().map_err(repo_db))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(IntegrationRecord {
        id: IntegrationId::new(from_uuid(row.id)),
        kind: row.kind.parse::<IntegrationKind>().map_err(repo_db)?,
        scope,
        name: row.name,
        enabled: row.status == "active",
        config: row.config,
        credential_id: row.credential_id.map(|id| CredentialId::new(from_uuid(id))),
        event_kinds,
        suppress_inherited: row.suppress_inherited,
        content: content_mode(&row.content).map_err(repo_db)?,
        version: to_u64(row.version, "version").map_err(repo_db)?,
        created_by: row.created_by,
    })
}

pub(crate) fn status_name(enabled: bool) -> &'static str {
    if enabled { "active" } else { "paused" }
}

pub(crate) fn kind_names(kinds: &[EventKind]) -> Vec<String> {
    kinds.iter().map(|k| k.as_str().to_owned()).collect()
}

pub(crate) fn write_error(e: sqlx::Error) -> RepoError {
    let unique = e
        .as_database_error()
        .and_then(|d| d.code())
        .is_some_and(|code| code == UNIQUE_VIOLATION);
    if unique {
        RepoError::Conflict
    } else {
        repo_db(e)
    }
}

/// The destination row and its cursor, starting at the current watermark.
pub(crate) async fn insert_rows(
    tx: &mut sqlx::PgConnection,
    rec: &IntegrationRecord,
) -> Result<(), RepoError> {
    check_config(&rec.config)?;
    let (scope, org, team, key) = scope_cols(&rec.scope);
    let id = to_uuid(rec.id.ulid());
    sqlx::query!(
        "INSERT INTO integrations (id, scope, org_id, team_id, key_id, kind, name, config,
                                   credential_id, event_kinds, status, suppress_inherited,
                                   content, created_by)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)",
        id,
        scope,
        org,
        team,
        key,
        rec.kind.id(),
        rec.name,
        rec.config,
        rec.credential_id.map(|c| to_uuid(c.ulid())),
        &kind_names(&rec.event_kinds),
        status_name(rec.enabled),
        rec.suppress_inherited,
        content_name(rec.content),
        rec.created_by
    )
    .execute(&mut *tx)
    .await
    .map_err(write_error)?;
    sqlx::query!(
        "INSERT INTO integration_cursors (integration_id, cursor_seq)
         SELECT $1, high FROM event_log_watermark WHERE singleton",
        id
    )
    .execute(&mut *tx)
    .await
    .map_err(repo_db)?;
    Ok(())
}

/// Replaces the editable columns of the destination if `rec.version` is still the stored one
/// and bumps the version: `Conflict` when it is not, `NotFound` when the row is gone.
pub(crate) async fn replace_rows(
    conn: &mut sqlx::PgConnection,
    rec: &IntegrationRecord,
) -> Result<(), RepoError> {
    check_config(&rec.config)?;
    let id = to_uuid(rec.id.ulid());
    let version = to_i64(rec.version, "version").map_err(repo_db)?;
    let done = sqlx::query!(
        "UPDATE integrations
            SET name = $3, config = $4, credential_id = $5, event_kinds = $6, status = $7,
                suppress_inherited = $8, content = $9, version = version + 1, updated_at = now()
          WHERE id = $1 AND version = $2",
        id,
        version,
        rec.name,
        rec.config,
        rec.credential_id.map(|c| to_uuid(c.ulid())),
        &kind_names(&rec.event_kinds),
        status_name(rec.enabled),
        rec.suppress_inherited,
        content_name(rec.content)
    )
    .execute(&mut *conn)
    .await
    .map_err(write_error)?;
    if done.rows_affected() > 0 {
        return Ok(());
    }
    let exists = sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM integrations WHERE id = $1) AS "exists!""#,
        id
    )
    .fetch_one(&mut *conn)
    .await
    .map_err(repo_db)?;
    Err(if exists {
        RepoError::Conflict
    } else {
        RepoError::NotFound
    })
}

impl PgIntegrations {
    async fn insert(&self, rec: &IntegrationRecord) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        insert_rows(&mut tx, rec).await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn replace(&self, rec: &IntegrationRecord) -> Result<(), RepoError> {
        let mut conn = self.admin.acquire().await.map_err(repo_db)?;
        replace_rows(&mut conn, rec).await
    }
}

impl IntegrationRepo for PgIntegrations {
    fn create<'a>(&'a self, rec: &'a IntegrationRecord) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.insert(rec))
    }

    fn by_id(&self, id: IntegrationId) -> Boxed<'_, Result<Option<IntegrationRecord>, RepoError>> {
        Box::pin(async move {
            let row = sqlx::query_as!(
                IntegrationRow,
                "SELECT id, scope, org_id, team_id, key_id, kind, name, config, credential_id,
                        event_kinds, status, suppress_inherited, content, version, created_by
                   FROM integrations WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.admin)
            .await
            .map_err(repo_db)?;
            row.map(record_of).transpose()
        })
    }

    fn list(&self) -> Boxed<'_, Result<Vec<IntegrationRecord>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query_as!(
                IntegrationRow,
                "SELECT id, scope, org_id, team_id, key_id, kind, name, config, credential_id,
                        event_kinds, status, suppress_inherited, content, version, created_by
                   FROM integrations ORDER BY id"
            )
            .fetch_all(&self.admin)
            .await
            .map_err(repo_db)?;
            rows.into_iter().map(record_of).collect()
        })
    }

    fn update<'a>(&'a self, rec: &'a IntegrationRecord) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.replace(rec))
    }

    fn delete(&self, id: IntegrationId) -> Boxed<'_, Result<(), RepoError>> {
        Box::pin(async move {
            let done = sqlx::query!("DELETE FROM integrations WHERE id = $1", to_uuid(id.ulid()))
                .execute(&self.admin)
                .await
                .map_err(repo_db)?;
            if done.rows_affected() == 0 {
                return Err(RepoError::NotFound);
            }
            Ok(())
        })
    }

    fn consenting_orgs(&self, id: IntegrationId) -> Boxed<'_, Result<BTreeSet<OrgId>, RepoError>> {
        Box::pin(async move {
            let orgs = sqlx::query_scalar!(
                "SELECT org_id FROM plugin_consents
                  WHERE target_kind = 'integration' AND target_id = $1",
                to_uuid(id.ulid())
            )
            .fetch_all(&self.admin)
            .await
            .map_err(repo_db)?;
            Ok(orgs
                .into_iter()
                .map(|org| OrgId::new(from_uuid(org)))
                .collect())
        })
    }
}

/// [`OpsAlertWriter`] that inserts one `ops` row into `event_outbox` per alert. A failed write
/// is logged at WARN, at most once per alert type per minute, and never reaches the caller: the
/// state that raised the alert is the source of truth and is replayed (D26).
pub struct PgOpsAlertWriter {
    pool: PgPool,
    clock: Arc<dyn Clock>,
    last_warned: Mutex<HashMap<AlertType, Timestamp>>,
}

impl std::fmt::Debug for PgOpsAlertWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgOpsAlertWriter").finish_non_exhaustive()
    }
}

fn level_name(l: Level) -> &'static str {
    match l {
        Level::Low => "low",
        Level::Medium => "medium",
        Level::High => "high",
    }
}

impl PgOpsAlertWriter {
    pub fn new(pools: &PgPools, clock: Arc<dyn Clock>) -> PgOpsAlertWriter {
        PgOpsAlertWriter {
            pool: pools.jobs().clone(),
            clock,
            last_warned: Mutex::new(HashMap::new()),
        }
    }

    async fn write(&self, a: &OpsAlert, now: Timestamp) -> Result<(), sqlx::Error> {
        let dedup = dedup_key(&AlertFacts::Keyed {
            alert_type: a.alert_type,
            subject: a.summary.clone(),
            at: now,
        });
        let metadata = json!({
            "alert_type": a.alert_type.name(),
            "level": level_name(a.level),
            "summary": a.summary,
            "detail": a.detail,
        });
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, org_id, metadata, dedup_key)
             VALUES ($1, 'ops', $2, $3, $4)
             ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING",
            to_uuid(Ulid::new()),
            a.org.map(|o| to_uuid(o.ulid())),
            metadata,
            dedup
        )
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    fn warn_due(&self, t: AlertType, now: Timestamp) -> bool {
        let mut last = self
            .last_warned
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let due = last
            .get(&t)
            .is_none_or(|at| at.duration_until(now) >= OPS_WARN_INTERVAL);
        if due {
            last.insert(t, now);
        }
        due
    }
}

impl OpsAlertWriter for PgOpsAlertWriter {
    fn emit<'a>(&'a self, a: &'a OpsAlert) -> Boxed<'a, Result<(), AlertWriteError>> {
        Box::pin(async move {
            let now = self.clock.now();
            if let Err(e) = self.write(a, now).await
                && self.warn_due(a.alert_type, now)
            {
                tracing::warn!(
                    alert_type = a.alert_type.name(),
                    error = %e,
                    "ops alert was not written to the outbox"
                );
            }
            Ok(())
        })
    }
}

/// [`SidecarLedger`]: one `ops` row in `event_outbox` per alert the sidecar sent, marked
/// `sidecar = true`. The dedup key is the instance, class and window, so a retry changes nothing.
pub struct PgSidecarLedger {
    pool: PgPool,
}

impl PgSidecarLedger {
    pub fn new(pools: &PgPools) -> PgSidecarLedger {
        PgSidecarLedger {
            pool: pools.jobs().clone(),
        }
    }
}

impl SidecarLedger for PgSidecarLedger {
    fn record<'a>(&'a self, alert: &'a SidecarAlert) -> Boxed<'a, Result<(), AlertWriteError>> {
        Box::pin(async move {
            let dedup = dedup_key(&AlertFacts::Keyed {
                alert_type: AlertType::DbExceptions,
                subject: format!(
                    "sidecar:{}:{}:{}",
                    alert.instance,
                    alert.class.name(),
                    alert.window
                ),
                at: alert.sent_at,
            });
            let metadata = json!({
                "alert_type": AlertType::DbExceptions.name(),
                "level": level_name(Level::High),
                "summary": alert.message,
                "detail": {
                    "sidecar": true,
                    "instance": alert.instance,
                    "error_class": alert.class.name(),
                    "window": alert.window,
                    "operations": alert.operations,
                },
            });
            sqlx::query!(
                "INSERT INTO event_outbox (event_id, kind, org_id, metadata, dedup_key)
                 VALUES ($1, 'ops', NULL, $2, $3)
                 ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING",
                to_uuid(Ulid::new()),
                metadata,
                dedup
            )
            .execute(&self.pool)
            .await
            .map_err(|e| AlertWriteError::Db(e.to_string()))?;
            Ok(())
        })
    }
}

/// [`RequestEndWriter`]: one `request_end` row in `event_outbox` per request that ended with every
/// attempt failed, outside every request transaction. The metadata is the
/// [`RequestEnd`](litellm_domain::usage::event::RequestEnd) itself; the row has no dedup key
/// because the root span it closes has an id derived from the request, so a repeat changes
/// nothing downstream.
pub struct PgRequestEndWriter {
    pool: PgPool,
}

impl PgRequestEndWriter {
    pub fn new(pools: &PgPools) -> PgRequestEndWriter {
        PgRequestEndWriter {
            pool: pools.jobs().clone(),
        }
    }
}

impl litellm_ports::integration::RequestEndWriter for PgRequestEndWriter {
    fn write<'a>(
        &'a self,
        end: &'a litellm_domain::usage::event::RequestEnd,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let metadata = serde_json::to_value(end).map_err(|e| RepoError::Db(e.to_string()))?;
            sqlx::query!(
                "INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
                 VALUES ($1, 'request_end', $2, $3, $4)",
                to_uuid(Ulid::new()),
                to_uuid(end.org.ulid()),
                to_uuid(end.team.ulid()),
                metadata
            )
            .execute(&self.pool)
            .await
            .map(drop)
            .map_err(|e| RepoError::Db(e.to_string()))
        })
    }
}

/// [`ExternalLogRepo`]: the records of `POST /v1/rust_control_plane/logs` (design §8.19.5), one
/// transaction per request. Each accepted record is an `external_log` outbox row without a dedup
/// key; the audit row and its `admin_audit` event go in the same transaction, so a failure leaves
/// nothing behind. Nothing here touches the ledger.
#[derive(Debug, Clone)]
pub struct PgExternalLogRepo {
    pool: PgPool,
}

impl PgExternalLogRepo {
    pub fn new(pools: &PgPools) -> PgExternalLogRepo {
        PgExternalLogRepo {
            pool: pools.admin().clone(),
        }
    }
}

/// Why `record`'s scope is refused, if it is: the organization must be live, and a team must be a
/// live team of that organization.
async fn external_scope_refusal(
    conn: &mut sqlx::PgConnection,
    record: &ExternalLogRecord,
) -> Result<Option<ExternalScopeRefusal>, sqlx::Error> {
    let org_live = sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM organizations WHERE id = $1 AND deleted_at IS NULL) AS "live!""#,
        to_uuid(record.org.ulid())
    )
    .fetch_one(&mut *conn)
    .await?;
    if !org_live {
        return Ok(Some(ExternalScopeRefusal::OrgUnknown));
    }
    let Some(team) = record.team else {
        return Ok(None);
    };
    let team_live = sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM teams WHERE id = $1 AND org_id = $2 AND deleted_at IS NULL) AS "live!""#,
        to_uuid(team.ulid()),
        to_uuid(record.org.ulid())
    )
    .fetch_one(conn)
    .await?;
    Ok((!team_live).then_some(ExternalScopeRefusal::TeamUnknown))
}

impl ExternalLogRepo for PgExternalLogRepo {
    async fn ingest(
        &self,
        audit: &AuditEntry,
        records: &[ExternalLogRecord],
        refused_before: usize,
    ) -> Result<Vec<(usize, ExternalScopeRefusal)>, RepoError> {
        let db = |e: sqlx::Error| RepoError::Db(e.to_string());
        let mut tx = self.pool.begin().await.map_err(db)?;
        let mut refused = Vec::new();
        for record in records {
            if let Some(refusal) = external_scope_refusal(&mut tx, record).await.map_err(db)? {
                refused.push((record.index, refusal));
                continue;
            }
            sqlx::query!(
                "INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
                 VALUES ($1, 'external_log', $2, $3, $4)",
                to_uuid(Ulid::new()),
                to_uuid(record.org.ulid()),
                record.team.map(|team| to_uuid(team.ulid())),
                record.metadata
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "external_logs.ingest",
                target_kind: "external_logs",
                target_id: audit.id.to_string(),
                org: None,
                team: None,
            },
            &json!({
                "processed": records.len() - refused.len(),
                "failed": refused_before + refused.len(),
            }),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(refused)
    }
}
