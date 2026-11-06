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

async fn inject(pool: &PgPool, rate: u32, ticks: u64, start: Instant) -> Result<u64, SupportError> {
    let org_id = Uuid::from(ulid::Ulid::new());
    let team_id = Uuid::from(ulid::Ulid::new());
    let mut ticker = interval_at(start, TICK_PERIOD);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Burst);
    let mut inserted = 0u64;
    for tick in 1..=ticks {
        ticker.tick().await;
        let due = due_after(tick, rate);
        if due > inserted {
            insert_batch(pool, due - inserted, org_id, team_id).await?;
            inserted = due;
        }
    }
    Ok(inserted)
}

pub(crate) async fn insert_batch(
    pool: &PgPool,
    size: u64,
    org_id: Uuid,
    team_id: Uuid,
) -> Result<(), SupportError> {
    let event_ids: Vec<Uuid> = (0..size).map(|_| Uuid::from(ulid::Ulid::new())).collect();
    let metadata: Vec<Value> = event_ids
        .iter()
        .map(|event_id| json!({"bench": METADATA_TAG, "event_id": event_id.to_string()}))
        .collect();
    sqlx::query!(
        r#"INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
           SELECT e.event_id, 'usage', $2, $3, e.metadata
             FROM unnest($1::uuid[], $4::jsonb[]) AS e(event_id, metadata)"#,
        &event_ids,
        org_id,
        team_id,
        &metadata,
    )
    .execute(pool)
    .await?;
    Ok(())
}
