//! Execution side of the G3 outbox ingress injector (adr_007 §4, plan ruling E-T31-3), run by the
//! `bench_outbox` binary. Argument parsing, the target database check and the schedule live in
//! `xtask::bench_outbox`. Inserts `usage` rows of the settlement column set into `event_outbox`,
//! one batch every 10 ms on an open-loop schedule. The rows are benchmark load, never test data.

use serde_json::{Value, json};
use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, types::Uuid};
use tokio::time::{Instant, MissedTickBehavior, interval_at};
use xtask::bench_outbox::{
    OutboxArgs, OutboxReport, TICK_PERIOD, TargetPolicy, check_target, due_after, tick_count,
    validate_rate,
};

use crate::SupportError;

/// `metadata->>'bench'` of every injected row.
pub const METADATA_TAG: &str = "outbox_injector";

/// Injects `args.rate` events per second for `args.duration` into the database `policy` allows.
pub async fn run(args: &OutboxArgs, policy: TargetPolicy) -> Result<OutboxReport, SupportError> {
    let rate = validate_rate(args.rate)?;
    let database = check_target(&args.db_url, policy)?;
    let ticks = tick_count(args.duration)?;
    let pool = PgPoolOptions::new()
        .max_connections(1)
        .connect(args.db_url.as_str())
        .await
        .map_err(|err| {
            SupportError::Fixture(format!("connecting to `{database}` failed: {err}"))
        })?;
    let started = Instant::now();
    let result = inject(&pool, rate, ticks, started).await;
    pool.close().await;
    Ok(OutboxReport {
        database,
        inserted: result?,
        elapsed: started.elapsed(),
    })
}

/// The open-loop schedule of the injector: a batch every [`TICK_PERIOD`], sized so the events
/// inserted after tick `n` are `due_after(n, rate)`; a late batch is caught up by the next ones.
pub(crate) struct Schedule {
    ticker: tokio::time::Interval,
    rate: u32,
    ticks: u64,
    tick: u64,
    inserted: u64,
}

impl Schedule {
    pub(crate) fn new(rate: u32, ticks: u64, start: Instant) -> Schedule {
        let mut ticker = interval_at(start, TICK_PERIOD);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Burst);
        Schedule {
            ticker,
            rate,
            ticks,
            tick: 0,
            inserted: 0,
        }
    }

    /// Waits for the next tick and returns how many events are due now; `None` after the last
    /// tick. A tick with nothing due returns `Some(0)`.
    pub(crate) async fn next_due(&mut self) -> Option<u64> {
        if self.tick >= self.ticks {
            return None;
        }
        self.tick += 1;
        self.ticker.tick().await;
        let due = due_after(self.tick, self.rate);
        let size = due.saturating_sub(self.inserted);
        self.inserted = self.inserted.max(due);
        Some(size)
    }
}

async fn inject(pool: &PgPool, rate: u32, ticks: u64, start: Instant) -> Result<u64, SupportError> {
    let org_id = Uuid::from(ulid::Ulid::new());
    let team_id = Uuid::from(ulid::Ulid::new());
    let mut schedule = Schedule::new(rate, ticks, start);
    let mut inserted = 0u64;
    while let Some(size) = schedule.next_due().await {
        if size > 0 {
            insert_batch(pool, size, org_id, team_id).await?;
            inserted += size;
        }
    }
    Ok(inserted)
}

/// An injected event with its outbox insert time, microseconds since the Unix epoch, as the
/// primary's `clock_timestamp()` stamped it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InjectedEvent {
    pub event_id: Uuid,
    pub inserted_us: i64,
}

/// Injects like [`inject`] and keeps every event's insert time, for the outbox lag of adr_007
/// G6c (the lag is `event_log.sequenced_at` minus that time).
pub(crate) async fn inject_timed(
    pool: &PgPool,
    rate: u32,
    ticks: u64,
    start: Instant,
) -> Result<Vec<InjectedEvent>, SupportError> {
    let org_id = Uuid::from(ulid::Ulid::new());
    let team_id = Uuid::from(ulid::Ulid::new());
    let mut schedule = Schedule::new(rate, ticks, start);
    let mut events = Vec::new();
    while let Some(size) = schedule.next_due().await {
        if size > 0 {
            events.extend(insert_batch(pool, size, org_id, team_id).await?);
        }
    }
    Ok(events)
}

/// Inserts `size` rows and returns each row's event id and insert time.
pub(crate) async fn insert_batch(
    pool: &PgPool,
    size: u64,
    org_id: Uuid,
    team_id: Uuid,
) -> Result<Vec<InjectedEvent>, SupportError> {
    let event_ids: Vec<Uuid> = (0..size).map(|_| Uuid::from(ulid::Ulid::new())).collect();
    let metadata: Vec<Value> = event_ids
        .iter()
        .map(|event_id| json!({"bench": METADATA_TAG, "event_id": event_id.to_string()}))
        .collect();
    let rows = sqlx::query!(
        r#"INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
           SELECT e.event_id, 'usage', $2, $3, e.metadata
             FROM unnest($1::uuid[], $4::jsonb[]) AS e(event_id, metadata)
           RETURNING event_id, (extract(epoch FROM created_at) * 1000000)::bigint AS "inserted_us!""#,
        &event_ids,
        org_id,
        team_id,
        &metadata,
    )
    .fetch_all(pool)
    .await?;
    Ok(rows
        .into_iter()
        .map(|row| InjectedEvent {
            event_id: row.event_id,
            inserted_us: row.inserted_us,
        })
        .collect())
}
