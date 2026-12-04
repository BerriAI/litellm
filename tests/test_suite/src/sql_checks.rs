//! SQL checks of the adr_007 gates that read database state (G9 `backlog`, G6c `outbox-lag`). A check only
//! reads, and the target must pass `xtask::bench_outbox::check_target` for the chosen policy.

use jiff::Timestamp;
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use url::Url;
use xtask::bench_outbox::{TargetPolicy, check_target};

use crate::SupportError;

pub const USAGE: &str =
    "usage: bench_sql_checks backlog --db-url <url> [--policy bench|owned-test-case]";

pub const OUTBOX_LAG_USAGE: &str = "usage: bench_sql_checks outbox-lag --db-url <url> --from <rfc3339> --to <rfc3339> [--policy bench|owned-test-case]";

/// Counts behind the adr_007 G9 gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Backlog {
    /// Operations in the `uncertain` state.
    pub uncertain: i64,
    /// Operations in a non-terminal state older than ten minutes.
    pub old_non_terminal: i64,
}

impl Backlog {
    pub fn to_toml(self) -> String {
        format!(
            "uncertain = {}\nold_non_terminal = {}\n",
            self.uncertain, self.old_non_terminal
        )
    }
}

/// Parsed command line of `bench_sql_checks backlog`.
#[derive(Clone)]
pub struct BacklogArgs {
    pub db_url: Url,
    pub policy: TargetPolicy,
}

impl BacklogArgs {
    pub fn parse(flags: &[String]) -> Result<BacklogArgs, SupportError> {
        let usage = || SupportError::Fixture(USAGE.to_owned());
        let (command, rest) = flags.split_first().ok_or_else(usage)?;
        if command != "backlog" {
            return Err(usage());
        }
        let mut db_url = None;
        let mut policy = TargetPolicy::BenchDatabase;
        let mut iter = rest.iter();
        while let Some(flag) = iter.next() {
            let value = iter.next().ok_or_else(usage)?;
            match flag.as_str() {
                "--db-url" => db_url = Some(Url::parse(value)?),
                "--policy" => policy = parse_policy(value).ok_or_else(usage)?,
                _ => return Err(usage()),
            }
        }
        Ok(BacklogArgs {
            db_url: db_url.ok_or_else(usage)?,
            policy,
        })
    }
}

pub fn parse_policy(value: &str) -> Option<TargetPolicy> {
    match value {
        "bench" => Some(TargetPolicy::BenchDatabase),
        "owned-test-case" => Some(TargetPolicy::OwnedTestCase),
        _ => None,
    }
}

pub async fn backlog(pool: &PgPool) -> Result<Backlog, SupportError> {
    let row = sqlx::query!(
        r#"SELECT
             count(*) FILTER (WHERE state = 'uncertain') AS "uncertain!",
             count(*) FILTER (
               WHERE state IN ('reserved','dispatched','async_pending')
                 AND created_at < clock_timestamp() - interval '10 minutes'
             ) AS "old_non_terminal!"
           FROM billing_operations"#
    )
    .fetch_one(pool)
    .await?;
    Ok(Backlog {
        uncertain: row.uncertain,
        old_non_terminal: row.old_non_terminal,
    })
}

pub async fn run_backlog(args: &BacklogArgs) -> Result<Backlog, SupportError> {
    check_target(&args.db_url, args.policy)?;
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .connect(args.db_url.as_str())
        .await?;
    let result = backlog(&pool).await;
    pool.close().await;
    result
}

/// Parsed command line of `bench_sql_checks outbox-lag`: the events sequenced in `[from, to)`.
#[derive(Clone)]
pub struct OutboxLagArgs {
    pub db_url: Url,
    pub policy: TargetPolicy,
    pub from: Timestamp,
    pub to: Timestamp,
}

impl OutboxLagArgs {
    pub fn parse(flags: &[String]) -> Result<OutboxLagArgs, SupportError> {
        let usage = || SupportError::Fixture(OUTBOX_LAG_USAGE.to_owned());
        let (command, rest) = flags.split_first().ok_or_else(usage)?;
        if command != "outbox-lag" {
            return Err(usage());
        }
        let (mut db_url, mut from, mut to) = (None, None, None);
        let mut policy = TargetPolicy::BenchDatabase;
        let mut iter = rest.iter();
        while let Some(flag) = iter.next() {
            let value = iter.next().ok_or_else(usage)?;
            match flag.as_str() {
                "--db-url" => db_url = Some(Url::parse(value)?),
                "--policy" => policy = parse_policy(value).ok_or_else(usage)?,
                "--from" => from = Some(value.parse::<Timestamp>().map_err(|_| usage())?),
                "--to" => to = Some(value.parse::<Timestamp>().map_err(|_| usage())?),
                _ => return Err(usage()),
            }
        }
        let (from, to) = (from.ok_or_else(usage)?, to.ok_or_else(usage)?);
        if from >= to {
            return Err(usage());
        }
        Ok(OutboxLagArgs {
            db_url: db_url.ok_or_else(usage)?,
            policy,
            from,
            to,
        })
    }
}

/// The lag of the events sequenced in a window, `event_log.sequenced_at` minus the outbox row's
/// `created_at` that the sequencer copied to `enqueued_at`, as nearest-rank quantiles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutboxLag {
    pub events: i64,
    pub p50_ms: f64,
    pub p99_ms: f64,
}

impl OutboxLag {
    pub fn to_toml(self) -> String {
        format!(
            "events = {}\np50_ms = {:.3}\np99_ms = {:.3}\n",
            self.events, self.p50_ms, self.p99_ms
        )
    }
}

/// `percentile_disc` is the nearest-rank quantile: the first value whose cumulative share reaches
/// the fraction. An empty window and an event sequenced before it was enqueued both fail the
/// check instead of reading as a zero lag.
pub async fn outbox_lag(
    pool: &PgPool,
    from: Timestamp,
    to: Timestamp,
) -> Result<OutboxLag, SupportError> {
    let row = sqlx::query!(
        r#"WITH lags AS (
             SELECT (extract(epoch FROM sequenced_at - enqueued_at) * 1000000)::bigint AS us
               FROM event_log
              WHERE sequenced_at >= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                AND sequenced_at <  timestamptz 'epoch' + $2::bigint * interval '1 microsecond')
           SELECT count(*) AS "events!",
                  count(*) FILTER (WHERE us < 0) AS "negative!",
                  percentile_disc(0.5) WITHIN GROUP (ORDER BY us) AS p50_us,
                  percentile_disc(0.99) WITHIN GROUP (ORDER BY us) AS p99_us
             FROM lags"#,
        from.as_microsecond(),
        to.as_microsecond()
    )
    .fetch_one(pool)
    .await?;
    if row.negative > 0 {
        return Err(SupportError::Fixture(format!(
            "{} events were sequenced before they were enqueued",
            row.negative
        )));
    }
    match (row.p50_us, row.p99_us) {
        (Some(p50), Some(p99)) => Ok(OutboxLag {
            events: row.events,
            p50_ms: p50 as f64 / 1000.0,
            p99_ms: p99 as f64 / 1000.0,
        }),
        _ => Err(SupportError::Fixture(
            "no event was sequenced in the window, so there is no lag".to_owned(),
        )),
    }
}

pub async fn run_outbox_lag(args: &OutboxLagArgs) -> Result<OutboxLag, SupportError> {
    check_target(&args.db_url, args.policy)?;
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .connect(args.db_url.as_str())
        .await?;
    let result = outbox_lag(&pool, args.from, args.to).await;
    pool.close().await;
    result
}
