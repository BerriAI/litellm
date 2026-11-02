//! Outbox ingress injector for the G3 k6 run (adr_007 §4, plan ruling E-T31-2 ②). It inserts
//! `usage` rows into `event_outbox` at a constant open-loop rate so the total outbox ingress
//! reaches the benchmark's 5,000 events/s. The rows are benchmark load, never test data.
//!
//! It only writes to a benchmark database named `litellm_bench_<suffix>` (suffix of lowercase
//! letters, digits and `_`, at most 49 characters), given explicitly with `--db-url`. It never
//! reads the test environment, refuses the maintenance database `litellm_rust_test` and every
//! name of the shared test namespace. Only the library entry with
//! [`TargetPolicy::OwnedTestCase`] accepts a per-case test database, for the test that created it.
//! The URL is never printed.

use std::time::Duration;

use serde_json::{Value, json};
use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, types::Uuid};
use tokio::time::{Instant, MissedTickBehavior, interval_at};
use url::Url;

use crate::XtaskError;
use crate::db::is_case_name;

/// Usage line of `xtask bench-outbox`.
pub const USAGE: &str = "usage: xtask bench-outbox --db-url URL --rate N --duration DUR (database must be named litellm_bench_<suffix>)";

/// Highest accepted `--rate` (events per second).
pub const MAX_RATE: u32 = 100_000;

const TICKS_PER_SECOND: u32 = 100;
const MAINTENANCE_DB: &str = "litellm_rust_test";
const BENCH_PREFIX: &str = "litellm_bench_";
const BENCH_SUFFIX_MAX: usize = 49;
const METADATA_TAG: &str = "outbox_injector";

fn bench_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Bench(message.to_string())
}

/// Which databases a caller may write to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetPolicy {
    /// `litellm_bench_<suffix>` only. The command line always uses this.
    BenchDatabase,
    /// A per-case test database (`litellm_rust_<tag>_t_<ulid>`) created by the calling test.
    OwnedTestCase,
}

/// Input of `xtask bench-outbox`. Holds a secret, so it has no `Debug`.
#[derive(Clone)]
pub struct OutboxArgs {
    /// Connection URL of the benchmark database.
    pub db_url: Url,
    /// Events per second.
    pub rate: u32,
    /// How long to inject.
    pub duration: Duration,
}

impl OutboxArgs {
    /// Parses the flags after the subcommand name.
    pub fn parse(flags: &[String]) -> Result<Self, XtaskError> {
        let mut db_url = None;
        let mut rate = None;
        let mut duration = None;
        let mut iter = flags.iter();
        while let Some(flag) = iter.next() {
            let value = iter
                .next()
                .ok_or_else(|| bench_error(format!("`{flag}` needs a value")))?;
            let taken = match flag.as_str() {
                "--db-url" => db_url
                    .replace(Url::parse(value).map_err(|_| bench_error("`--db-url` is not a URL"))?)
                    .is_some(),
                "--rate" => rate.replace(parse_rate(value)?).is_some(),
                "--duration" => duration.replace(parse_duration(value)?).is_some(),
                other => return Err(bench_error(format!("unknown flag `{other}`"))),
            };
            if taken {
                return Err(bench_error(format!("`{flag}` given twice")));
            }
        }
        let missing = |name: &str| bench_error(format!("missing `{name}`"));
        Ok(Self {
            db_url: db_url.ok_or_else(|| missing("--db-url"))?,
            rate: rate.ok_or_else(|| missing("--rate"))?,
            duration: duration.ok_or_else(|| missing("--duration"))?,
        })
    }
}

fn parse_rate(value: &str) -> Result<u32, XtaskError> {
    value
        .parse::<u32>()
        .map_err(|_| bench_error(format!("`{value}` is not a positive rate")))
        .and_then(validate_rate)
}

fn validate_rate(rate: u32) -> Result<u32, XtaskError> {
    if (1..=MAX_RATE).contains(&rate) {
        return Ok(rate);
    }
    Err(bench_error(format!(
        "rate {rate} is outside 1..={MAX_RATE} events/s"
    )))
}

fn parse_duration(value: &str) -> Result<Duration, XtaskError> {
    match humantime::parse_duration(value) {
        Ok(duration) if !duration.is_zero() => Ok(duration),
        Ok(_) => Err(bench_error("duration must be positive")),
        Err(err) => Err(bench_error(format!("invalid duration `{value}`: {err}"))),
    }
}

/// Returns the database name of `url` when `policy` allows writing to it.
pub fn check_target(url: &Url, policy: TargetPolicy) -> Result<String, XtaskError> {
    let name = url.path().trim_start_matches('/');
    if name.is_empty() || name.contains('/') {
        return Err(bench_error("`--db-url` must name exactly one database"));
    }
    if name == MAINTENANCE_DB {
        return Err(XtaskError::ForeignDatabase(name.to_owned()));
    }
    let allowed = match policy {
        TargetPolicy::BenchDatabase => is_bench_name(name),
        TargetPolicy::OwnedTestCase => is_case_name(name),
    };
    if allowed {
        Ok(name.to_owned())
    } else {
        Err(XtaskError::ForeignDatabase(name.to_owned()))
    }
}

fn is_bench_name(name: &str) -> bool {
    name.strip_prefix(BENCH_PREFIX).is_some_and(|suffix| {
        (1..=BENCH_SUFFIX_MAX).contains(&suffix.len())
            && suffix
                .bytes()
                .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_'))
    })
}

/// Result of one injection run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboxReport {
    /// Database written to.
    pub database: String,
    /// Rows inserted.
    pub inserted: u64,
    /// From the first scheduled batch to the last committed one.
    pub elapsed: Duration,
}

impl OutboxReport {
    /// Whether the run kept at least 99% of the target rate over `duration`.
    pub fn kept_rate(&self, rate: u32, duration: Duration) -> bool {
        let target = u128::from(rate) * duration.as_millis();
        u128::from(self.inserted) * 1000 * 100 >= target * 99
            && self.elapsed.as_millis() * 100 <= duration.as_millis() * 101
    }
}

/// Inserts `rate` events per second for `duration`, in one batch every 10 ms. A batch that
/// commits late does not delay the schedule: the next batches catch up.
pub async fn run(args: &OutboxArgs, policy: TargetPolicy) -> Result<OutboxReport, XtaskError> {
    let rate = u64::from(validate_rate(args.rate)?);
    let database = check_target(&args.db_url, policy)?;
    let pool = PgPoolOptions::new()
        .max_connections(1)
        .connect(args.db_url.as_str())
        .await
        .map_err(|err| bench_error(format!("connecting to `{database}` failed: {err}")))?;
    let result = inject(&pool, rate, args.duration).await;
    pool.close().await;
    let (inserted, elapsed) = result?;
    Ok(OutboxReport {
        database,
        inserted,
        elapsed,
    })
}

async fn inject(
    pool: &PgPool,
    rate: u64,
    duration: Duration,
) -> Result<(u64, Duration), XtaskError> {
    let period = Duration::from_secs(1) / TICKS_PER_SECOND;
    let ticks = u64::try_from(duration.as_nanos() / period.as_nanos()).map_err(bench_error)?;
    let org_id = Uuid::from(ulid::Ulid::new());
    let team_id = Uuid::from(ulid::Ulid::new());
    let start = Instant::now();
    let mut ticker = interval_at(start, period);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Burst);
    let mut inserted = 0u64;
    for tick in 1..=ticks {
        ticker.tick().await;
        let due = tick * rate / u64::from(TICKS_PER_SECOND);
        if due > inserted {
            insert_batch(pool, due - inserted, org_id, team_id).await?;
            inserted = due;
        }
    }
    Ok((inserted, start.elapsed()))
}

async fn insert_batch(
    pool: &PgPool,
    size: u64,
    org_id: Uuid,
    team_id: Uuid,
) -> Result<(), XtaskError> {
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
    .await
    .map_err(|err| bench_error(format!("outbox insert failed: {err}")))?;
    Ok(())
}
