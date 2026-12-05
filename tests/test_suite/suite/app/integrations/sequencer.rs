//! The outbox sequencer job on the real event log: leader switch, fencing, kill mid-batch,
//! idle polling, batch size, the depth report and role gating (design §8.16, §11 sequencer row).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::SystemClock;
use litellm_app::integrations::{BATCH_LIMIT, OutboxSequencer};
use litellm_app::jobs::{Job, JobScheduler};
use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_domain::ids::InstanceId;
use litellm_domain::integrations::IntegrationEvent;
use litellm_infra_postgres::event_log::PgEventLog;
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{EventLogError, EventLogRepo, RangeQuery, SequenceOutcome};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::ops::Role;
use litellm_ports::telemetry::{
    AttemptOutcome, DeliveryOutcome, DeploymentLabel, NoopServiceMetrics, RequestLabels,
    ServiceMetrics, ShapeLabel, StatusClass, Suppressed,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use uuid::Uuid;

use crate::support::bounded;

const JOB: JobName = JobName("outbox_sequencer");
pub(crate) const ELECTION_INTERVAL: Duration = Duration::from_millis(200);

fn pools_config(db: &TestDb) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-sequencer".to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

fn noop() -> Arc<dyn ServiceMetrics> {
    Arc::new(NoopServiceMetrics)
}

/// A test database with a control pool and the sequencer's own pools.
struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&pools_config(&db)).await.unwrap();
    Env { db, pool, pools }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn log(&self) -> PgEventLog {
        PgEventLog::new(&self.pools, Arc::new(SystemClock))
    }

    /// Starts a new epoch of the job, as an election does.
    async fn elect(&self) -> LeaderLease {
        let epoch = sqlx::query_scalar!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, 1)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = job_runs.leader_epoch + 1
             RETURNING leader_epoch",
            JOB.0
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        lease(epoch)
    }

    async fn seed(&self, label: &str, count: i64) {
        seed(&self.pool, label, count).await;
    }

    async fn outbox_len(&self) -> i64 {
        outbox_len(&self.pool).await
    }

    async fn event_ids(&self) -> BTreeSet<Uuid> {
        sqlx::query_scalar!("SELECT event_id FROM event_log")
            .fetch_all(&self.pool)
            .await
            .unwrap()
            .into_iter()
            .collect()
    }

    async fn outbox_ids(&self) -> BTreeSet<Uuid> {
        sqlx::query_scalar!("SELECT event_id FROM event_outbox")
            .fetch_all(&self.pool)
            .await
            .unwrap()
            .into_iter()
            .collect()
    }
}

fn lease(epoch: i64) -> LeaderLease {
    LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(u64::try_from(epoch).unwrap()),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

pub(crate) async fn seed(pool: &PgPool, label: &str, count: i64) {
    sqlx::query!(
        "INSERT INTO event_outbox (event_id, kind, metadata)
         SELECT gen_random_uuid(), 'ops', jsonb_build_object('label', $1::text, 'n', g)
           FROM generate_series(1, $2::bigint) AS g",
        label,
        count
    )
    .execute(pool)
    .await
    .unwrap();
}

pub(crate) async fn outbox_len(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox"#)
        .fetch_one(pool)
        .await
        .unwrap()
}

pub(crate) async fn high(pool: &PgPool) -> i64 {
    sqlx::query_scalar!("SELECT high FROM event_log_watermark")
        .fetch_one(pool)
        .await
        .unwrap()
}

pub(crate) async fn wait_for_high(pool: &PgPool, target: i64) {
    for _ in 0..500 {
        if high(pool).await >= target {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "the watermark stayed at {} instead of reaching {target}",
        high(pool).await
    );
}

/// The log holds exactly seq `1..=count`, each once.
pub(crate) async fn assert_dense(pool: &PgPool, count: i64) {
    let row = sqlx::query!(
        r#"SELECT count(*) AS "rows!", count(DISTINCT seq) AS "distinct!",
                  min(seq) AS "min", max(seq) AS "max"
             FROM event_log"#
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert_eq!(
        (row.rows, row.distinct, row.min, row.max),
        (count, count, Some(1), Some(count))
    );
}

fn spawn_run<R: EventLogRepo + 'static>(
    sequencer: OutboxSequencer<R>,
    lease: LeaderLease,
) -> JoinHandle<Result<(), JobError>> {
    tokio::spawn(async move { sequencer.run_once(&lease).await })
}

async fn stop(run: JoinHandle<Result<(), JobError>>) {
    run.abort();
    assert!(run.await.unwrap_err().is_cancelled());
}

type Calls = Arc<Mutex<Vec<(u32, u32)>>>;

/// Delegates to a real log and records `(limit, rows consumed)` of every `sequence_batch`.
struct Counting<R> {
    inner: R,
    calls: Calls,
}

impl<R: EventLogRepo> Counting<R> {
    fn new(inner: R) -> (Self, Calls) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                inner,
                calls: Arc::clone(&calls),
            },
            calls,
        )
    }
}

impl<R: EventLogRepo> EventLogRepo for Counting<R> {
    fn sequence_batch<'a>(
        &'a self,
        lease: &'a LeaderLease,
        limit: u32,
    ) -> BoxFuture<'a, Result<SequenceOutcome, EventLogError>> {
        Box::pin(async move {
            let outcome = self.inner.sequence_batch(lease, limit).await;
            let rows = outcome.as_ref().map_or(0, |o| o.moved + o.deduplicated);
            self.calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((limit, rows));
            outcome
        })
    }

    fn read_range<'a>(
        &'a self,
        q: &'a RangeQuery,
    ) -> BoxFuture<'a, Result<Vec<IntegrationEvent>, EventLogError>> {
        self.inner.read_range(q)
    }

    fn watermark(&self) -> BoxFuture<'_, Result<u64, EventLogError>> {
        self.inner.watermark()
    }

    fn outbox_depth(&self) -> BoxFuture<'_, Result<u64, EventLogError>> {
        self.inner.outbox_depth()
    }
}

/// Keeps every reported outbox depth.
#[derive(Default)]
struct DepthRecorder(Mutex<Vec<u64>>);

impl DepthRecorder {
    fn depths(&self) -> Vec<u64> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ServiceMetrics for DepthRecorder {
    fn outbox_depth(&self, depth: u64) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(depth);
    }

    fn integration_delivery(&self, _kind: &'static str, _outcome: DeliveryOutcome) {}

    fn integration_lag(&self, _kind: &'static str, _lag: Duration) {}

    fn integration_dlq(&self, _kind: &'static str) {}

    fn license_deferred_events(&self, _kind: &'static str, _evicted: u64) {}

    fn guardrail(
        &self,
        _driver: &'static str,
        _mode: Mode,
        _status: GuardrailStatus,
        _took: Duration,
    ) {
    }

    fn alert_sent(&self, _t: AlertType, _level: Level) {}

    fn alert_suppressed(&self, _t: AlertType, _why: Suppressed) {}

    fn deployment_cooldown_opened(&self, _provider: &str) {}

    fn deployment_attempt(&self, _deployment: &DeploymentLabel, _outcome: AttemptOutcome) {}

    fn fallback_outcome(&self, _ok: bool) {}

    fn k8s_pods(&self, _deployment: &str, _pods: u32) {}

    fn k8s_dns_error(&self) {}

    fn upstream_failure(&self, _l: &RequestLabels, _status_class: StatusClass) {}

    fn latency_per_output_token(&self, _deployment: &DeploymentLabel, _per_token: Duration) {}

    fn zero_cost_request(&self, _deployment: &litellm_ports::telemetry::DeploymentLabel) {}

    fn ratelimit_rejected(&self, _scope_type: &'static str, _shape: ShapeLabel) {}

    fn dependency_latency(&self, _dependency: &'static str, _took: Duration) {}

    fn overhead_with_guardrails(&self, _l: &RequestLabels, _took: Duration) {}

    fn media_units(
        &self,
        _kind: &'static str,
        _deployment: &litellm_ports::telemetry::DeploymentLabel,
        _units: u64,
    ) {
    }

    fn oversize_input(&self, _driver: &'static str) {}

    fn metric_series_folded(&self, _metric: &'static str) {}

    fn session_summary_write_failed(&self) {}
}

/// One simulated gateway instance: its own pools, lock session and running scheduler.
pub(crate) struct Instance {
    pools: PgPools,
    lock: PgJobLock,
    shutdown: CancellationToken,
    task: JoinHandle<()>,
}

pub(crate) async fn start_instance(db: &TestDb, role: Role) -> Instance {
    let pools = PgPools::connect(&pools_config(db)).await.unwrap();
    let id = InstanceId::new(Ulid::new());
    let lock = PgJobLock::connect(&SecretValue::new(db.url()), id, &pools, ELECTION_INTERVAL)
        .await
        .unwrap();
    let mut scheduler = JobScheduler::new(
        lock.clone(),
        PgJobRunRepo::new(&pools),
        SystemClock,
        role,
        ELECTION_INTERVAL,
    );
    let log = PgEventLog::new(&pools, Arc::new(SystemClock));
    scheduler.register(Box::new(OutboxSequencer::new(log, noop())));
    let shutdown = CancellationToken::new();
    let task = tokio::spawn(scheduler.run(shutdown.clone()));
    Instance {
        pools,
        lock,
        shutdown,
        task,
    }
}

impl Instance {
    pub(crate) async fn stop(self) {
        self.shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(10), self.task)
            .await
            .unwrap()
            .unwrap();
        self.lock.close().await;
        self.pools.close().await.unwrap();
    }
}

#[tokio::test]
async fn leader_switch_leaves_events_in_outbox_until_new_leader_runs() {
    bounded(async {
        let env = env("sequencer_leader_switch").await;
        env.seed("first", 100).await;
        let old_leader = start_instance(&env.db, Role::Admin).await;
        wait_for_high(&env.pool, 100).await;
        old_leader.stop().await;

        env.seed("late", 50).await;
        tokio::time::sleep(ELECTION_INTERVAL * 4).await;
        assert_eq!(
            env.outbox_len().await,
            50,
            "nobody sequences while no leader runs"
        );
        assert_eq!(high(&env.pool).await, 100);

        let new_leader = start_instance(&env.db, Role::Admin).await;
        wait_for_high(&env.pool, 150).await;
        new_leader.stop().await;

        assert_eq!(env.outbox_len().await, 0);
        assert_dense(&env.pool, 150).await;
        let first_late = sqlx::query_scalar!(
            r#"SELECT min(seq) AS "seq" FROM event_log WHERE metadata->>'label' = 'late'"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            first_late,
            Some(101),
            "late events follow the first leader's range"
        );
        let epochs = sqlx::query!(
            "SELECT j.leader_epoch AS job_epoch, w.leader_epoch AS watermark_epoch
               FROM job_runs j, event_log_watermark w WHERE j.job_name = $1",
            JOB.0
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!((epochs.job_epoch, epochs.watermark_epoch), (2, 2));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn killed_leader_mid_batch_loses_no_events() {
    bounded(async {
        let env = env("sequencer_killed_mid_batch").await;
        env.seed("kill", 300).await;
        let seeded = env.outbox_ids().await;
        assert_eq!(seeded.len(), 300);
        sqlx::query!(
            "CREATE FUNCTION p8_hold_log_insert() RETURNS trigger LANGUAGE plpgsql AS
               $$ BEGIN PERFORM pg_sleep(30); RETURN NULL; END $$"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER p8_hold_log_insert BEFORE INSERT ON event_log
               FOR EACH STATEMENT EXECUTE FUNCTION p8_hold_log_insert()"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let lease = env.elect().await;
        let run = spawn_run(OutboxSequencer::new(env.log(), noop()), lease);
        for _ in 0..500 {
            let holding = sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM pg_stat_activity
                    WHERE datname = current_database() AND wait_event = 'PgSleep'"#
            )
            .fetch_one(&env.pool)
            .await
            .unwrap();
            if holding > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let (closed, killed) = env.db.close_to_new_connections().await.unwrap();
        assert!(killed >= 1);
        let ended = tokio::time::timeout(Duration::from_secs(10), run)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(ended, Err(JobError::Job(_))), "{ended:?}");
        closed.reopen().await.unwrap();

        assert_eq!(env.outbox_len().await, 300, "the killed batch rolled back");
        assert_eq!(high(&env.pool).await, 0);
        assert!(env.event_ids().await.is_empty());

        sqlx::query!("DROP TRIGGER p8_hold_log_insert ON event_log")
            .execute(&env.pool)
            .await
            .unwrap();
        let rerun = spawn_run(OutboxSequencer::new(env.log(), noop()), lease);
        wait_for_high(&env.pool, 300).await;
        stop(rerun).await;
        assert_eq!(env.outbox_len().await, 0);
        assert_eq!(env.event_ids().await, seeded, "every event once, none lost");
        assert_dense(&env.pool, 300).await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn empty_outbox_does_not_spin() {
    bounded(async {
        let env = env("sequencer_empty_poll").await;
        let lease = env.elect().await;
        let (log, calls) = Counting::new(env.log());
        let sequencer = OutboxSequencer::new(log, noop());
        let idle = tokio::time::timeout(Duration::from_secs(1), sequencer.run_once(&lease)).await;
        assert!(idle.is_err(), "an idle sequencer keeps running");
        let made = calls.lock().unwrap_or_else(PoisonError::into_inner).len();
        assert!(
            (5..=12).contains(&made),
            "{made} sequencing calls in one idle second"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn backlog_drains_in_full_batches_without_idle_waits() {
    bounded(async {
        let env = env("sequencer_full_batches").await;
        env.seed("backlog", 12_000).await;
        let lease = env.elect().await;
        let (log, calls) = Counting::new(env.log());
        let run = spawn_run(OutboxSequencer::new(log, noop()), lease);
        wait_for_high(&env.pool, 12_000).await;
        // The last batch's commit is visible before its call returns and is recorded: stopping
        // the run at the watermark alone can cancel the call between the two.
        while calls.lock().unwrap_or_else(PoisonError::into_inner).len() < 3 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        stop(run).await;
        let calls = calls.lock().unwrap_or_else(PoisonError::into_inner).clone();
        assert_eq!(
            calls.get(..3),
            Some(
                &[
                    (BATCH_LIMIT, 5000),
                    (BATCH_LIMIT, 5000),
                    (BATCH_LIMIT, 2000)
                ][..]
            )
        );
        assert_dense(&env.pool, 12_000).await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn depth_metric_tracks_backlog() {
    bounded(async {
        let env = env("sequencer_depth").await;
        let lease = env.elect().await;
        for backlog in [40, 70] {
            env.seed("depth", backlog).await;
            let recorder = Arc::new(DepthRecorder::default());
            let sequencer = OutboxSequencer::new(env.log(), recorder.clone())
                .with_depth_period(Duration::from_millis(300));
            let ran =
                tokio::time::timeout(Duration::from_secs(1), sequencer.run_once(&lease)).await;
            assert!(ran.is_err());
            let depths = recorder.depths();
            assert_eq!(
                depths.first(),
                Some(&u64::try_from(backlog).unwrap()),
                "the first report is the backlog before it is drained: {depths:?}"
            );
            assert!(
                depths.len() >= 2 && depths.get(1..).unwrap().iter().all(|d| *d == 0),
                "later reports see the drained outbox: {depths:?}"
            );
            assert!(
                depths.len() <= 5,
                "one report per period, not per batch: {depths:?}"
            );
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_admin_roles_run_it() {
    bounded(async {
        let env = env("sequencer_roles").await;
        env.seed("role", 20).await;
        assert!(Job::admin_only(&OutboxSequencer::new(env.log(), noop())));

        let data_plane = start_instance(&env.db, Role::DataPlane).await;
        tokio::time::sleep(ELECTION_INTERVAL * 5).await;
        data_plane.stop().await;
        assert_eq!(
            env.outbox_len().await,
            20,
            "a data-plane instance never sequences"
        );
        let elected = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM job_runs WHERE job_name = $1"#,
            JOB.0
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(elected, 0);

        let admin = start_instance(&env.db, Role::Admin).await;
        wait_for_high(&env.pool, 20).await;
        admin.stop().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn deposed_leader_run_is_fenced_and_moves_nothing() {
    bounded(async {
        let env = env("sequencer_deposed").await;
        let deposed = env.elect().await;
        let successor = env.elect().await;
        assert!(successor.epoch > deposed.epoch);
        env.seed("fence", 10).await;

        let sequencer = OutboxSequencer::new(env.log(), noop());
        let ended = sequencer.run_once(&deposed).await;
        assert_eq!(
            ended,
            Err(JobError::Fenced {
                mine: deposed.epoch,
                current: successor.epoch
            })
        );
        assert_eq!(env.outbox_len().await, 10);
        assert_eq!(high(&env.pool).await, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn fenced_leader_gives_up_and_the_next_epoch_continues() {
    bounded(async {
        let env = env("sequencer_fenced_rerun").await;
        env.seed("before", 10).await;
        let instance = start_instance(&env.db, Role::Admin).await;
        wait_for_high(&env.pool, 10).await;

        sqlx::query!(
            "UPDATE job_runs SET leader_epoch = leader_epoch + 1 WHERE job_name = $1",
            JOB.0
        )
        .execute(&env.pool)
        .await
        .unwrap();
        env.seed("after", 10).await;
        wait_for_high(&env.pool, 20).await;
        instance.stop().await;

        let job = sqlx::query!(
            "SELECT leader_epoch, consecutive_failures FROM job_runs WHERE job_name = $1",
            JOB.0
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            job.leader_epoch, 3,
            "elected, deposed by the bump, elected again"
        );
        assert_eq!(
            job.consecutive_failures, 0,
            "being fenced is not a job failure"
        );
        assert_dense(&env.pool, 20).await;
        env.close().await;
    })
    .await;
}

struct TestClock(AtomicI64);

impl Clock for TestClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

#[tokio::test]
async fn sequenced_at_is_written_in_every_batch() {
    bounded(async {
        let env = env("sequencer_sequenced_at").await;
        let first: Timestamp = "2026-03-10T10:30:00Z".parse().unwrap();
        let second: Timestamp = "2026-03-10T11:45:00Z".parse().unwrap();
        let clock = Arc::new(TestClock(AtomicI64::new(first.as_microsecond())));
        let log = PgEventLog::new(&env.pools, clock.clone());
        let lease = env.elect().await;
        let run = spawn_run(OutboxSequencer::new(log, noop()), lease);

        env.seed("one", 5).await;
        wait_for_high(&env.pool, 5).await;
        clock.0.store(second.as_microsecond(), Ordering::SeqCst);
        env.seed("two", 5).await;
        wait_for_high(&env.pool, 10).await;
        stop(run).await;

        let stamps = sqlx::query!(
            r#"SELECT metadata->>'label' AS "label!",
                      (extract(epoch FROM sequenced_at) * 1000000)::bigint AS "at!"
                 FROM event_log"#
        )
        .fetch_all(&env.pool)
        .await
        .unwrap();
        assert_eq!(stamps.len(), 10);
        for stamp in stamps {
            let expected = if stamp.label == "one" { first } else { second };
            assert_eq!(stamp.at, expected.as_microsecond(), "{}", stamp.label);
        }
        env.close().await;
    })
    .await;
}
