//! The event log (design §8.19.3): the sequencer moves `event_outbox` rows into the ordered
//! `event_log` in one transaction, and destination workers read contiguous seq ranges back.
//!
//! `seq` is assigned inside the transaction that holds the `event_log_watermark` row `FOR UPDATE`
//! as `high + 1 ..`, never from a sequence, so a rolled back batch leaves no gap (D3). The
//! watermark lock also orders two sequencers that hold the same lease; the job fence orders a
//! deposed leader behind its successor.

use std::collections::BTreeSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use jiff::{SignedDuration, Timestamp};
use litellm_domain::alerting::outbox_dedup_window;
use litellm_domain::ids::{ApiKeyId, EventId, OrgId, TeamId};
use litellm_domain::integrations::{EventBody, EventKind, IntegrationEvent, IntegrationScope};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{
    EVENT_NOTIFY_CHANNEL, EventLogError, EventLogRepo, RangeQuery, SequenceOutcome,
};
use litellm_ports::jobs::{JobError, LeaderEpoch, LeaderLease};
use serde::Deserialize;
use serde_json::Value;
use sqlx::PgPool;
use tracing::Instrument;
use tracing::field::Empty;
use uuid::Uuid;

use crate::error::DbError;
use crate::ids::{from_uuid, to_uuid, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;

/// `IntegrationEvent.schema_version` written by this build (§8.19.4).
pub const EVENT_SCHEMA_VERSION: u16 = 1;

/// How long `event_log` rows are kept when the configuration does not say (§8.19.3, seven days).
pub const DEFAULT_EVENT_LOG_RETENTION: Duration = Duration::from_secs(7 * 86_400);

/// The all-zero uuid stands for "no key" in the arrays handed to the log insert, which cannot
/// carry NULL elements through the static query macros.
const NO_KEY: Uuid = Uuid::nil();

type Boxed<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// [`EventLogRepo`] over the jobs pool.
#[derive(Clone)]
pub struct PgEventLog {
    pool: PgPool,
    clock: Arc<dyn Clock>,
    retention: Duration,
}

impl std::fmt::Debug for PgEventLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgEventLog")
            .field("retention", &self.retention)
            .finish_non_exhaustive()
    }
}

struct OutboxRow {
    created_seq: i64,
    kind: EventKind,
    metadata: Value,
    dedup_key: Option<String>,
}

struct LogRow {
    seq: i64,
    event_id: Uuid,
    kind: String,
    org_id: Option<Uuid>,
    team_id: Option<Uuid>,
    key_id: Option<Uuid>,
    metadata: Value,
}

fn db(e: impl std::fmt::Display) -> EventLogError {
    EventLogError::Db(e.to_string())
}

fn decode(e: impl std::fmt::Display) -> EventLogError {
    EventLogError::Decode(e.to_string())
}

impl PgEventLog {
    pub fn new(pools: &PgPools, clock: Arc<dyn Clock>) -> PgEventLog {
        PgEventLog {
            pool: pools.jobs().clone(),
            clock,
            retention: DEFAULT_EVENT_LOG_RETENTION,
        }
    }

    /// Sets `[integrations] event_log_retention`, the floor of every dedup entry's lifetime.
    pub fn with_retention(mut self, retention: Duration) -> PgEventLog {
        self.retention = retention;
        self
    }

    /// One sequencing transaction: fence, watermark lock, outbox read, dedup, log insert, outbox
    /// delete, watermark update and the notification (delivered when the transaction commits).
    async fn sequence(
        &self,
        lease: &LeaderLease,
        limit: u32,
    ) -> Result<SequenceOutcome, EventLogError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        let mark = sqlx::query!(
            "SELECT high, leader_epoch FROM event_log_watermark WHERE singleton FOR UPDATE"
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        let stored_epoch = u64::try_from(mark.leader_epoch)
            .map_err(|_| db(DbError::IntegerOutOfRange("leader_epoch")))?;
        if stored_epoch > lease.epoch.0 {
            return Err(JobError::Fenced {
                mine: lease.epoch,
                current: LeaderEpoch(stored_epoch),
            }
            .into());
        }
        let high = u64::try_from(mark.high).map_err(|_| db(DbError::IntegerOutOfRange("high")))?;

        let rows = self.read_outbox(&mut tx, limit).await?;
        if rows.is_empty() {
            if stored_epoch < lease.epoch.0 {
                set_watermark(&mut tx, high, lease.epoch).await?;
                tx.commit().await.map_err(db)?;
            }
            return Ok(SequenceOutcome {
                moved: 0,
                deduplicated: 0,
                high,
            });
        }

        let now = self.clock.now();
        let passed = self.claim_dedup_keys(&mut tx, &rows, now).await?;
        let survivors: Vec<&OutboxRow> = rows
            .iter()
            .filter(|r| r.dedup_key.as_ref().is_none_or(|k| passed.contains(k)))
            .collect();
        let moved = u32::try_from(survivors.len())
            .map_err(|_| db(DbError::IntegerOutOfRange("batch size")))?;
        let deduplicated = u32::try_from(rows.len() - survivors.len())
            .map_err(|_| db(DbError::IntegerOutOfRange("batch size")))?;
        let new_high = high + u64::from(moved);
        if !survivors.is_empty() {
            insert_log(&mut tx, &survivors, high, now).await?;
            pin_first_seq(&mut tx, &survivors, high).await?;
        }
        let created: Vec<i64> = rows.iter().map(|r| r.created_seq).collect();
        sqlx::query!(
            "DELETE FROM event_outbox WHERE created_seq = ANY($1::bigint[])",
            &created
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if moved > 0 || stored_epoch < lease.epoch.0 {
            set_watermark(&mut tx, new_high, lease.epoch).await?;
        }
        if moved > 0 {
            sqlx::query!(
                "SELECT pg_notify($1, $2::text)",
                EVENT_NOTIFY_CHANNEL,
                new_high.to_string()
            )
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
        }
        tx.commit().await.map_err(db)?;
        Ok(SequenceOutcome {
            moved,
            deduplicated,
            high: new_high,
        })
    }

    async fn read_outbox(
        &self,
        tx: &mut sqlx::PgConnection,
        limit: u32,
    ) -> Result<Vec<OutboxRow>, EventLogError> {
        let raw = sqlx::query!(
            "SELECT created_seq, kind, metadata, dedup_key FROM event_outbox
              ORDER BY created_seq LIMIT $1 FOR UPDATE SKIP LOCKED",
            i64::from(limit)
        )
        .fetch_all(tx)
        .await
        .map_err(db)?;
        raw.into_iter()
            .map(|r| {
                Ok(OutboxRow {
                    created_seq: r.created_seq,
                    kind: r.kind.parse::<EventKind>().map_err(decode)?,
                    metadata: r.metadata,
                    dedup_key: r.dedup_key,
                })
            })
            .collect()
    }

    /// Records the rows' dedup keys and returns the keys that were new or had expired (D12); a
    /// row whose key is still live is a duplicate and does not enter the log.
    async fn claim_dedup_keys(
        &self,
        tx: &mut sqlx::PgConnection,
        rows: &[OutboxRow],
        now: Timestamp,
    ) -> Result<BTreeSet<String>, EventLogError> {
        let mut keys = Vec::new();
        let mut expiries = Vec::new();
        for row in rows {
            let Some(key) = &row.dedup_key else { continue };
            let window = outbox_dedup_window(row.kind, &row.metadata).max(self.retention);
            let expires = now
                .checked_add(SignedDuration::try_from(window).map_err(decode)?)
                .map_err(decode)?;
            keys.push(key.clone());
            expiries.push(ts_to_micros(expires));
        }
        if keys.is_empty() {
            return Ok(BTreeSet::new());
        }
        let passed = sqlx::query_scalar!(
            r#"INSERT INTO event_dedup (dedup_key, first_seq, expires_at)
               SELECT u.k, 0, timestamptz 'epoch' + u.e * interval '1 microsecond'
                 FROM unnest($1::text[], $2::bigint[]) AS u(k, e)
               ON CONFLICT (dedup_key) DO UPDATE
                 SET first_seq = EXCLUDED.first_seq, expires_at = EXCLUDED.expires_at
                 WHERE event_dedup.expires_at < timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
               RETURNING dedup_key"#,
            &keys,
            &expiries,
            ts_to_micros(now)
        )
        .fetch_all(tx)
        .await
        .map_err(db)?;
        Ok(passed.into_iter().collect())
    }
}

async fn set_watermark(
    tx: &mut sqlx::PgConnection,
    high: u64,
    epoch: LeaderEpoch,
) -> Result<(), EventLogError> {
    let high = i64::try_from(high).map_err(|_| db(DbError::IntegerOutOfRange("high")))?;
    let epoch = i64::try_from(epoch.0).map_err(|_| db(DbError::IntegerOutOfRange("epoch")))?;
    sqlx::query!(
        "UPDATE event_log_watermark SET high = $1, leader_epoch = $2 WHERE singleton",
        high,
        epoch
    )
    .execute(tx)
    .await
    .map_err(db)?;
    Ok(())
}

/// The key of a usage event; other kinds carry none.
fn key_of(row: &OutboxRow) -> Uuid {
    if row.kind != EventKind::Usage {
        return NO_KEY;
    }
    row.metadata
        .get("key")
        .and_then(|v| ApiKeyId::deserialize(v).ok())
        .map_or(NO_KEY, |key| to_uuid(key.ulid()))
}

fn seq_of(high: u64, index: usize) -> Result<i64, EventLogError> {
    let offset = u64::try_from(index).map_err(|_| db(DbError::IntegerOutOfRange("seq")))?;
    i64::try_from(high + offset + 1).map_err(|_| db(DbError::IntegerOutOfRange("seq")))
}

/// Writes the survivors as `high + 1 ..` in outbox order; `sequenced_at` and `event_day` (its
/// UTC date) come from the batch's single clock reading.
async fn insert_log(
    tx: &mut sqlx::PgConnection,
    survivors: &[&OutboxRow],
    high: u64,
    now: Timestamp,
) -> Result<(), EventLogError> {
    let mut created = Vec::with_capacity(survivors.len());
    let mut seqs = Vec::with_capacity(survivors.len());
    let mut keys = Vec::with_capacity(survivors.len());
    for (index, row) in survivors.iter().enumerate() {
        created.push(row.created_seq);
        seqs.push(seq_of(high, index)?);
        keys.push(key_of(row));
    }
    sqlx::query!(
        r#"INSERT INTO event_log (seq, event_day, event_id, kind, org_id, team_id, key_id,
                                  metadata, payload_ref, sequenced_at)
           SELECT u.seq, (t.at AT TIME ZONE 'UTC')::date, o.event_id, o.kind, o.org_id, o.team_id,
                  NULLIF(u.key_id, '00000000-0000-0000-0000-000000000000'::uuid),
                  o.metadata, o.payload_ref, t.at
             FROM unnest($1::bigint[], $2::bigint[], $3::uuid[]) AS u(created_seq, seq, key_id)
             JOIN event_outbox o ON o.created_seq = u.created_seq
            CROSS JOIN (SELECT timestamptz 'epoch' + $4::bigint * interval '1 microsecond' AS at) t"#,
        &created,
        &seqs,
        &keys,
        ts_to_micros(now)
    )
    .execute(tx)
    .await
    .map_err(db)?;
    Ok(())
}

/// Points each new dedup entry at the seq its event received.
async fn pin_first_seq(
    tx: &mut sqlx::PgConnection,
    survivors: &[&OutboxRow],
    high: u64,
) -> Result<(), EventLogError> {
    let mut keys = Vec::new();
    let mut seqs = Vec::new();
    for (index, row) in survivors.iter().enumerate() {
        if let Some(key) = &row.dedup_key {
            keys.push(key.clone());
            seqs.push(seq_of(high, index)?);
        }
    }
    if keys.is_empty() {
        return Ok(());
    }
    sqlx::query!(
        "UPDATE event_dedup d SET first_seq = u.seq
           FROM unnest($1::text[], $2::bigint[]) AS u(k, seq) WHERE d.dedup_key = u.k",
        &keys,
        &seqs
    )
    .execute(tx)
    .await
    .map_err(db)?;
    Ok(())
}

fn event_of(row: LogRow) -> Result<IntegrationEvent, EventLogError> {
    let kind = row.kind.parse::<EventKind>().map_err(decode)?;
    Ok(IntegrationEvent {
        schema_version: EVENT_SCHEMA_VERSION,
        seq: u64::try_from(row.seq).map_err(|_| db(DbError::IntegerOutOfRange("seq")))?,
        event_id: EventId::new(from_uuid(row.event_id)),
        kind,
        org: row.org_id.map(|id| OrgId::new(from_uuid(id))),
        team: row.team_id.map(|id| TeamId::new(from_uuid(id))),
        key: row.key_id.map(|id| ApiKeyId::new(from_uuid(id))),
        body: EventBody::from_metadata(kind, row.metadata).map_err(decode)?,
        content: None,
    })
}

impl PgEventLog {
    async fn range(&self, q: &RangeQuery) -> Result<Vec<IntegrationEvent>, EventLogError> {
        let after =
            i64::try_from(q.after_seq).map_err(|_| db(DbError::IntegerOutOfRange("after_seq")))?;
        let up_to =
            i64::try_from(q.up_to_seq).map_err(|_| db(DbError::IntegerOutOfRange("up_to_seq")))?;
        let limit = i64::from(q.limit);
        let kinds: Vec<String> = q.kinds.iter().map(|k| k.as_str().to_owned()).collect();
        let rows = match q.scope {
            IntegrationScope::Global => {
                sqlx::query_as!(
                    LogRow,
                    "SELECT seq, event_id, kind, org_id, team_id, key_id, metadata FROM event_log
                      WHERE seq > $1 AND seq <= $2 AND (cardinality($3::text[]) = 0 OR kind = ANY($3))
                      ORDER BY seq LIMIT $4",
                    after,
                    up_to,
                    &kinds,
                    limit
                )
                .fetch_all(&self.pool)
                .await
            }
            IntegrationScope::Org(org) => {
                sqlx::query_as!(
                    LogRow,
                    "SELECT seq, event_id, kind, org_id, team_id, key_id, metadata FROM event_log
                      WHERE org_id = $5 AND seq > $1 AND seq <= $2
                        AND (cardinality($3::text[]) = 0 OR kind = ANY($3))
                      ORDER BY seq LIMIT $4",
                    after,
                    up_to,
                    &kinds,
                    limit,
                    to_uuid(org.ulid())
                )
                .fetch_all(&self.pool)
                .await
            }
            IntegrationScope::Team { org, team } => {
                sqlx::query_as!(
                    LogRow,
                    "SELECT seq, event_id, kind, org_id, team_id, key_id, metadata FROM event_log
                      WHERE org_id = $5 AND team_id = $6 AND seq > $1 AND seq <= $2
                        AND (cardinality($3::text[]) = 0 OR kind = ANY($3))
                      ORDER BY seq LIMIT $4",
                    after,
                    up_to,
                    &kinds,
                    limit,
                    to_uuid(org.ulid()),
                    to_uuid(team.ulid())
                )
                .fetch_all(&self.pool)
                .await
            }
            IntegrationScope::Key { org, team, key } => {
                sqlx::query_as!(
                    LogRow,
                    "SELECT seq, event_id, kind, org_id, team_id, key_id, metadata FROM event_log
                      WHERE org_id = $5 AND team_id = $6 AND key_id = $7 AND seq > $1 AND seq <= $2
                        AND (cardinality($3::text[]) = 0 OR kind = ANY($3))
                      ORDER BY seq LIMIT $4",
                    after,
                    up_to,
                    &kinds,
                    limit,
                    to_uuid(org.ulid()),
                    to_uuid(team.ulid()),
                    to_uuid(key.ulid())
                )
                .fetch_all(&self.pool)
                .await
            }
        }
        .map_err(db)?;
        rows.into_iter().map(event_of).collect()
    }
}

impl EventLogRepo for PgEventLog {
    fn sequence_batch<'a>(
        &'a self,
        lease: &'a LeaderLease,
        limit: u32,
    ) -> Boxed<'a, Result<SequenceOutcome, EventLogError>> {
        Box::pin(async move {
            let span = tracing::info_span!(
                "outbox.sequencer_batch",
                rows = Empty,
                deduplicated = Empty,
                high = Empty,
                elapsed_ms = Empty
            );
            let started = Instant::now();
            let outcome = self.sequence(lease, limit).instrument(span.clone()).await;
            if let Ok(o) = &outcome {
                span.record("rows", u64::from(o.moved) + u64::from(o.deduplicated));
                span.record("deduplicated", u64::from(o.deduplicated));
                span.record("high", o.high);
            }
            span.record(
                "elapsed_ms",
                u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            );
            outcome
        })
    }

    fn read_range<'a>(
        &'a self,
        q: &'a RangeQuery,
    ) -> Boxed<'a, Result<Vec<IntegrationEvent>, EventLogError>> {
        Box::pin(self.range(q))
    }

    fn watermark(&self) -> Boxed<'_, Result<u64, EventLogError>> {
        Box::pin(async move {
            let high = sqlx::query_scalar!("SELECT high FROM event_log_watermark WHERE singleton")
                .fetch_one(&self.pool)
                .await
                .map_err(db)?;
            u64::try_from(high).map_err(|_| db(DbError::IntegerOutOfRange("high")))
        })
    }

    fn outbox_depth(&self) -> Boxed<'_, Result<u64, EventLogError>> {
        Box::pin(async move {
            let depth = sqlx::query_scalar!(r#"SELECT count(*) AS "depth!" FROM event_outbox"#)
                .fetch_one(&self.pool)
                .await
                .map_err(db)?;
            u64::try_from(depth).map_err(|_| db(DbError::IntegerOutOfRange("depth")))
        })
    }
}
