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
use sqlx::types::Uuid;
use xtask::bench_outbox::{TargetPolicy, check_target};
use xtask::bench_sequencer::{BatchSample, SequencerArgs, SequencerReport};

use crate::SupportError;
use crate::outbox_injector::insert_batch;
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
    let drained = prefill_and_drain(&pools, args.prefill).await;
    let closed = pools.close().await;
    let (batches, elapsed) = drained?;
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
    })
}

async fn prefill_and_drain(
    pools: &PgPools,
    prefill: u64,
) -> Result<(usize, Duration), SupportError> {
    let pool = pools.jobs();
    insert_rows(pool, prefill).await?;
    let lease = elect(pool).await?;
    let log = PgEventLog::new(pools, Arc::new(SystemClock));
    let started = Instant::now();
    let mut batches = 0;
    loop {
        let outcome = log
            .sequence_batch(&lease, BATCH_LIMIT)
            .await
            .map_err(|err| fixture("sequencing failed", err))?;
        if outcome.moved + outcome.deduplicated == 0 {
            return Ok((batches, started.elapsed()));
        }
        batches += 1;
    }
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
