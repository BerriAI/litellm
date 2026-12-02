//! Execution side of the G6 outbox sequencer driver (adr_007 G6, plan D31), run by the
//! `bench_sequencer` binary. Argument parsing, the target database check and the report format
//! live in `xtask::bench_sequencer`. The rows are benchmark load in the shape of the G3 outbox
//! injector, never test data; they are drained by the production sequencing transaction, and the
//! per-batch timings are the `elapsed_ms` of its `outbox.sequencer_batch` spans.

use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_app::SystemClock;
use litellm_infra_postgres::event_log::PgEventLog;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::integration::EventLogRepo;
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use sqlx::types::Uuid;
use xtask::bench_outbox::tick_count;
use xtask::bench_outbox::{TargetPolicy, check_target};
use xtask::bench_sequencer::{
    BatchSample, Injection, Lag, SequencerArgs, SequencerReport, lag_quantiles,
};

use crate::SupportError;
use crate::outbox_injector::{InjectedEvent, inject_timed, insert_batch};
use crate::pg::test_pool_sizes;
use crate::spans::SpanCapture;

/// Rows per prefill statement.
const PREFILL_CHUNK: u64 = 10_000;

/// Rows per sequencing transaction, as in production.
const BATCH_LIMIT: u32 = 5000;

const SEQUENCER_JOB: JobName = JobName("outbox_sequencer");

fn fixture(what: &str, err: impl std::fmt::Display) -> SupportError {
    SupportError::Fixture(format!("{what}: {err}"))
}

/// Prefills `args.prefill` rows into the database `policy` allows and drains them. Captures the
/// spans of the calling thread, so it must run on a current-thread runtime.
pub async fn run(
    args: &SequencerArgs,
    policy: TargetPolicy,
) -> Result<SequencerReport, SupportError> {
    let database = check_target(&args.db_url, policy)?;
    let capture = SpanCapture::install();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(args.db_url.as_str()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(60),
        admission_statement_timeout: Duration::from_secs(60),
        application_name: "litellm-bench-sequencer".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .map_err(|err| fixture(&format!("connecting to `{database}` failed"), err))?;
    let drained = prefill_and_drain(&pools, args).await;
    let closed = pools.close().await;
    let Drained {
        batches,
        elapsed,
        lag,
    } = drained?;
    closed.map_err(|err| fixture("closing the pools failed", err))?;
    let samples = samples_of(&capture)?;
    if samples.len() != batches {
        return Err(SupportError::Fixture(format!(
            "{batches} batches ran but {} spans were captured",
            samples.len()
        )));
    }
    Ok(SequencerReport {
        database,
        prefill: args.prefill,
        samples,
        elapsed,
        lag,
    })
}

/// What a drain run measured besides the spans.
struct Drained {
    batches: usize,
    elapsed: Duration,
    lag: Option<Lag>,
}

/// Wait between two sequencing attempts that found the outbox empty while injection still runs.
const IDLE_POLL: Duration = Duration::from_millis(5);

async fn prefill_and_drain(pools: &PgPools, args: &SequencerArgs) -> Result<Drained, SupportError> {
    let pool = pools.jobs();
    if args.prefill > 0 {
        insert_rows(pool, args.prefill).await?;
    }
    let lease = elect(pool).await?;
    let log = PgEventLog::new(pools, Arc::new(SystemClock));
    let before = watermark(pool).await?;
    let injector = match args.injection {
        Some(injection) => Some(start_injector(&args.db_url, injection).await?),
        None => None,
    };
    let started = Instant::now();
    let mut batches = 0;
    loop {
        // Read before the batch: every insert of a finished injector is committed by then, so an
        // empty batch after it means the outbox is drained.
        let injection_done = injector.as_ref().is_none_or(|(task, _)| task.is_finished());
        let outcome = log
            .sequence_batch(&lease, BATCH_LIMIT)
            .await
            .map_err(|err| fixture("sequencing failed", err))?;
        if outcome.moved + outcome.deduplicated > 0 {
            batches += 1;
        } else if injection_done {
            break;
        } else {
            tokio::time::sleep(IDLE_POLL).await;
        }
    }
    let elapsed = started.elapsed();
    let lag = match injector {
        Some((task, injector_pool)) => {
            let injected = task.await;
            injector_pool.close().await;
            let events = injected.map_err(|err| fixture("the injector task failed", err))??;
            Some(outbox_lag(pool, before, &events).await?)
        }
        None => None,
    };
    Ok(Drained {
        batches,
        elapsed,
        lag,
    })
}

type InjectorTask = tokio::task::JoinHandle<Result<Vec<InjectedEvent>, SupportError>>;

/// Starts the injector of the mixed mode on a connection of its own: the open-loop schedule of
/// the G3 outbox injector, keeping each event's insert time.
async fn start_injector(
    url: &url::Url,
    injection: Injection,
) -> Result<(InjectorTask, PgPool), SupportError> {
    let ticks = tick_count(injection.duration)?;
    let pool = PgPoolOptions::new()
        .max_connections(1)
        .connect(url.as_str())
        .await
        .map_err(|err| fixture("connecting the injector failed", err))?;
    let task_pool = pool.clone();
    let task = tokio::spawn(async move {
        inject_timed(
            &task_pool,
            injection.rate,
            ticks,
            tokio::time::Instant::now(),
        )
        .await
    });
    Ok((task, pool))
}

/// The sequencing watermark: every row sequenced later has a larger `seq`.
async fn watermark(pool: &PgPool) -> Result<i64, SupportError> {
    Ok(
        sqlx::query_scalar!(r#"SELECT high AS "high!" FROM event_log_watermark WHERE singleton"#)
            .fetch_one(pool)
            .await?,
    )
}

/// The lag of every injected event: its `event_log.sequenced_at` read back after the run, minus
/// the insert time the injector kept. An event that never reached `event_log`, or one sequenced
/// before it was inserted, fails the run instead of being left out.
async fn outbox_lag(
    pool: &PgPool,
    after_seq: i64,
    events: &[InjectedEvent],
) -> Result<Lag, SupportError> {
    let inserted: std::collections::HashMap<Uuid, i64> = events
        .iter()
        .map(|event| (event.event_id, event.inserted_us))
        .collect();
    let rows = sqlx::query!(
        r#"SELECT event_id, (extract(epoch FROM sequenced_at) * 1000000)::bigint AS "sequenced_us!"
             FROM event_log WHERE seq > $1"#,
        after_seq
    )
    .fetch_all(pool)
    .await?;
    let mut micros = Vec::with_capacity(events.len());
    for row in rows {
        let Some(at) = inserted.get(&row.event_id) else {
            continue;
        };
        let lag = u64::try_from(row.sequenced_us - at).map_err(|_| {
            SupportError::Fixture("an event was sequenced before its insert".into())
        })?;
        micros.push(lag);
    }
    if micros.len() != events.len() {
        return Err(SupportError::Fixture(format!(
            "{} of {} injected events never reached event_log",
            events.len() - micros.len(),
            events.len()
        )));
    }
    Ok(lag_quantiles(&mut micros)?)
}

async fn insert_rows(pool: &PgPool, rows: u64) -> Result<(), SupportError> {
    let org_id = Uuid::from(ulid::Ulid::new());
    let team_id = Uuid::from(ulid::Ulid::new());
    let mut left = rows;
    while left > 0 {
        let chunk = left.min(PREFILL_CHUNK);
        insert_batch(pool, chunk, org_id, team_id).await?;
        left -= chunk;
    }
    Ok(())
}

/// Starts a new epoch of the sequencer job, as an election does.
async fn elect(pool: &PgPool) -> Result<LeaderLease, SupportError> {
    let epoch = sqlx::query_scalar!(
        r#"INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, 1)
           ON CONFLICT (job_name) DO UPDATE SET leader_epoch = job_runs.leader_epoch + 1
           RETURNING leader_epoch"#,
        SEQUENCER_JOB.0
    )
    .fetch_one(pool)
    .await?;
    let epoch = u64::try_from(epoch).map_err(|err| fixture("leader epoch out of range", err))?;
    Ok(LeaderLease {
        job: SEQUENCER_JOB,
        epoch: LeaderEpoch(epoch),
        instance: litellm_domain::ids::InstanceId::new(ulid::Ulid::new()),
        last_started: None,
    })
}

fn samples_of(capture: &SpanCapture) -> Result<Vec<BatchSample>, SupportError> {
    let field = |fields: &std::collections::BTreeMap<String, String>, name: &str| {
        fields
            .get(name)
            .and_then(|value| value.parse::<u64>().ok())
            .ok_or_else(|| SupportError::Fixture(format!("span field `{name}` is missing")))
    };
    let all = capture
        .closed("outbox.sequencer_batch")
        .iter()
        .map(|fields| {
            Ok(BatchSample {
                rows: field(fields, "rows")?,
                deduplicated: field(fields, "deduplicated")?,
                high: field(fields, "high")?,
                elapsed_ms: field(fields, "elapsed_ms")?,
            })
        })
        .collect::<Result<Vec<_>, SupportError>>()?;
    Ok(all.into_iter().filter(|sample| sample.rows > 0).collect())
}
