use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use litellm_app::SystemClock;
use litellm_app::jobs::{DynJob, Job, JobScheduler, Schedule};
use litellm_domain::ids::InstanceId;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros, ts_to_micros};
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo, fence};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobLock, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::ops::Role;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::support::bounded;

const ELECTION_INTERVAL: Duration = Duration::from_millis(200);
const EVERY_200MS: Schedule = Schedule::Every(Duration::from_millis(200));
const HOURLY: Schedule = Schedule::Every(Duration::from_secs(3600));
/// `application_name` of every scheduler instance's pools.
const SCHEDULER_POOLS: &str = "litellm-test-scheduler-pools";

/// One simulated gateway instance: its own pools, lock session and running scheduler.
struct Instance {
    id: InstanceId,
    pools: PgPools,
    lock: PgJobLock,
    shutdown: CancellationToken,
    task: JoinHandle<()>,
}

async fn start_instance(db: &TestDb, role: Role, job: impl Job + 'static) -> Instance {
    start_instance_with(db, role, vec![Box::new(job)]).await
}

fn pools_config(db: &TestDb, application_name: &str) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: application_name.to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

async fn start_instance_with(db: &TestDb, role: Role, jobs: Vec<Box<dyn DynJob>>) -> Instance {
    start_instance_on(db, role, jobs, SystemClock).await
}

async fn start_instance_on(
    db: &TestDb,
    role: Role,
    jobs: Vec<Box<dyn DynJob>>,
    clock: impl Clock + 'static,
) -> Instance {
    let pools = PgPools::connect(&pools_config(db, SCHEDULER_POOLS))
        .await
        .unwrap();
    let id = InstanceId::new(Ulid::new());
    let lock = PgJobLock::connect(&SecretValue::new(db.url()), id, &pools, ELECTION_INTERVAL)
        .await
        .unwrap();
    let mut scheduler = JobScheduler::new(
        lock.clone(),
        PgJobRunRepo::new(&pools),
        clock,
        role,
        ELECTION_INTERVAL,
    );
    for job in jobs {
        scheduler.register(job);
    }
    let shutdown = CancellationToken::new();
    let task = tokio::spawn(scheduler.run(shutdown.clone()));
    Instance {
        id,
        pools,
        lock,
        shutdown,
        task,
    }
}

impl Instance {
    async fn stop(self) {
        self.shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(10), self.task)
            .await
            .unwrap()
            .unwrap();
        self.lock.close().await;
        self.pools.close().await.unwrap();
    }
}

async fn terminate(pool: &PgPool, application_name: &str) {
    let killed = sqlx::query_scalar!(
        "SELECT pg_terminate_backend(pid) AS \"killed!\" FROM pg_stat_activity \
         WHERE datname = current_database() AND application_name = $1",
        application_name
    )
    .fetch_all(pool)
    .await
    .unwrap();
    assert_eq!(killed, vec![true]);
}

/// Opens a transaction on the jobs pool, fences it and commits: the shape of a real job body.
struct FencedJob {
    name: JobName,
    schedule: Schedule,
    pool: PgPool,
    runs: Arc<AtomicU32>,
}

impl Job for FencedJob {
    fn name(&self) -> JobName {
        self.name
    }

    fn schedule(&self) -> Schedule {
        self.schedule
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let db = |e: sqlx::Error| JobError::Db(e.to_string());
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        tx.commit().await.map_err(db)?;
        self.runs.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn job_runs_only_on_the_leader() {
    bounded(async {
        let db = TestDb::fresh("scheduler_only_leader").unwrap();
        let pool = db.pool().await.unwrap();
        let name = JobName("leader_only_job");
        let runs_a = Arc::new(AtomicU32::new(0));
        let runs_b = Arc::new(AtomicU32::new(0));
        let job = |runs: &Arc<AtomicU32>| FencedJob {
            name,
            schedule: EVERY_200MS,
            pool: pool.clone(),
            runs: Arc::clone(runs),
        };
        let a = start_instance(&db, Role::All, job(&runs_a)).await;
        let b = start_instance(&db, Role::Admin, job(&runs_b)).await;
        // Until the leader ran a few times (bounded), then stop both.
        for _ in 0..500 {
            if runs_a
                .load(Ordering::SeqCst)
                .max(runs_b.load(Ordering::SeqCst))
                >= 3
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let (id_a, id_b) = (a.id, b.id);
        tokio::join!(a.stop(), b.stop());

        let (ran_a, ran_b) = (runs_a.load(Ordering::SeqCst), runs_b.load(Ordering::SeqCst));
        assert!(
            (ran_a >= 3 && ran_b == 0) || (ran_b >= 3 && ran_a == 0),
            "runs a={ran_a} b={ran_b}"
        );
        let leader = if ran_a > 0 { id_a } else { id_b };
        let row = sqlx::query!(
            "SELECT leader_epoch, leader_instance_id, consecutive_failures, \
             (extract(epoch from last_success_at) * 1000000)::bigint AS \"success_us?\" \
             FROM job_runs WHERE job_name = $1",
            name.0
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(row.leader_epoch, 1);
        assert_eq!(row.leader_instance_id, Some(to_uuid(leader.ulid())));
        assert_eq!(row.consecutive_failures, 0);
        let success = ts_from_micros(row.success_us.unwrap()).unwrap();
        assert!(success <= jiff::Timestamp::now());
        pool.close().await;
    })
    .await;
}

/// Sleeps five seconds per run; reports each start (with its epoch) and each cancellation.
struct SleepyJob {
    started: mpsc::UnboundedSender<LeaderEpoch>,
    dropped: mpsc::UnboundedSender<LeaderEpoch>,
}

struct DropProbe {
    epoch: LeaderEpoch,
    dropped: mpsc::UnboundedSender<LeaderEpoch>,
    finished: bool,
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        if !self.finished {
            self.dropped.send(self.epoch).unwrap();
        }
    }
}

impl Job for SleepyJob {
    fn name(&self) -> JobName {
        JobName("sleepy_job")
    }

    fn schedule(&self) -> Schedule {
        Schedule::Continuous
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let mut probe = DropProbe {
            epoch: lease.epoch,
            dropped: self.dropped.clone(),
            finished: false,
        };
        self.started.send(lease.epoch).unwrap();
        tokio::time::sleep(Duration::from_secs(5)).await;
        probe.finished = true;
        Ok(())
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lock_loss_cancels_running_job_and_reelects() {
    bounded(async {
        let db = TestDb::fresh("scheduler_lock_loss").unwrap();
        let pool = db.pool().await.unwrap();
        let (started_tx, mut started) = mpsc::unbounded_channel();
        let (dropped_tx, mut dropped) = mpsc::unbounded_channel();
        let job = SleepyJob {
            started: started_tx,
            dropped: dropped_tx,
        };
        let instance = start_instance(&db, Role::DataPlane, job).await;
        let first = tokio::time::timeout(Duration::from_secs(5), started.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first, LeaderEpoch(1));

        terminate(&pool, instance.lock.application_name()).await;
        let cancelled = tokio::time::timeout(Duration::from_secs(1), dropped.recv())
            .await
            .expect("running job was not cancelled within 1s")
            .unwrap();
        assert_eq!(cancelled, first);

        let second = tokio::time::timeout(Duration::from_secs(10), started.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(second > first, "re-elected epoch {second} after {first}");
        instance.stop().await;
        pool.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn data_plane_does_not_elect_admin_jobs() {
    bounded(async {
        let db = TestDb::fresh("scheduler_data_plane").unwrap();
        let pool = db.pool().await.unwrap();
        let name = JobName("admin_only_job");
        let runs = Arc::new(AtomicU32::new(0));
        let job = FencedJob {
            name,
            schedule: EVERY_200MS,
            pool: pool.clone(),
            runs: Arc::clone(&runs),
        };
        let instance = start_instance(&db, Role::DataPlane, job).await;
        tokio::time::sleep(Duration::from_secs(1)).await;
        instance.stop().await;
        assert_eq!(runs.load(Ordering::SeqCst), 0);
        let rows = sqlx::query_scalar!(
            "SELECT count(*) AS \"n!\" FROM job_runs WHERE job_name = $1",
            name.0
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(rows, 0);
        pool.close().await;
    })
    .await;
}

/// Fails every run with `boom`; from the second run on it waits for `gate` before failing.
struct FailingJob {
    runs: AtomicU32,
    started: mpsc::UnboundedSender<u32>,
    gate: Arc<Notify>,
}

impl Job for FailingJob {
    fn name(&self) -> JobName {
        JobName("failing_job")
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(Duration::from_millis(200))
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        let run = self.runs.fetch_add(1, Ordering::SeqCst) + 1;
        self.started.send(run).unwrap();
        if run >= 2 {
            self.gate.notified().await;
        }
        Err(JobError::Job("boom".to_owned()))
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn failure_is_recorded_and_loop_continues() {
    bounded(async {
        let db = TestDb::fresh("scheduler_failure").unwrap();
        let pool = db.pool().await.unwrap();
        let (started_tx, mut started) = mpsc::unbounded_channel();
        let job = FailingJob {
            runs: AtomicU32::new(0),
            started: started_tx,
            gate: Arc::new(Notify::new()),
        };
        let instance = start_instance(&db, Role::All, job).await;
        for expected in 1..=2 {
            let run = tokio::time::timeout(Duration::from_secs(5), started.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(run, expected);
        }
        let row = sqlx::query!(
            "SELECT consecutive_failures, total_failures, last_error, \
             (extract(epoch from last_started_at) * 1000000)::bigint AS \"started_us?\", \
             (extract(epoch from last_success_at) * 1000000)::bigint AS \"success_us?\" \
             FROM job_runs WHERE job_name = 'failing_job'"
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(row.consecutive_failures, 1);
        assert_eq!(row.total_failures, 1);
        assert_eq!(row.last_error.as_deref(), Some("boom"));
        assert!(row.started_us.is_some());
        assert_eq!(row.success_us, None);
        instance.stop().await;
        pool.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn blocked_election_does_not_block_shutdown() {
    bounded(async {
        let db = TestDb::fresh("scheduler_blocked_election").unwrap();
        let pool = db.pool().await.unwrap();
        let name = JobName("blocked_election_job");

        // Instance A: a frozen leader holding a fenced transaction open.
        let holder_pools = PgPools::connect(&pools_config(&db, "litellm-test-scheduler-holder"))
            .await
            .unwrap();
        let holder = PgJobLock::connect(
            &SecretValue::new(db.url()),
            InstanceId::new(Ulid::new()),
            &holder_pools,
            ELECTION_INTERVAL,
        )
        .await
        .unwrap();
        let lease = holder.try_acquire(name).await.unwrap().unwrap();
        let mut frozen = pool.begin().await.unwrap();
        fence(&mut frozen, &lease).await.unwrap();
        holder.release(&lease).await.unwrap();

        let runs = Arc::new(AtomicU32::new(0));
        let job = FencedJob {
            name,
            schedule: EVERY_200MS,
            pool: pool.clone(),
            runs: Arc::clone(&runs),
        };
        let b = start_instance(&db, Role::All, job).await;
        let mut blocked = false;
        for _ in 0..250 {
            let waiting = sqlx::query_scalar!(
                "SELECT count(*) AS \"n!\" FROM pg_stat_activity \
                 WHERE datname = current_database() AND application_name = $1 \
                 AND wait_event_type = 'Lock'",
                SCHEDULER_POOLS
            )
            .fetch_one(&pool)
            .await
            .unwrap();
            if waiting > 0 {
                blocked = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(blocked, "B's election never waited on the job row");

        let mut stop = tokio::spawn(b.stop());
        let stopped_in_time = tokio::time::timeout(Duration::from_secs(2), &mut stop)
            .await
            .is_ok();
        frozen.commit().await.unwrap();
        if !stopped_in_time {
            stop.await.unwrap();
        }
        assert!(stopped_in_time, "shutdown hung behind a blocked election");
        assert_eq!(runs.load(Ordering::SeqCst), 0);
        holder.close().await;
        holder_pools.close().await.unwrap();
        pool.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn new_leader_keeps_the_period_of_the_previous_one() {
    bounded(async {
        let db = TestDb::fresh("scheduler_keeps_period").unwrap();
        let pool = db.pool().await.unwrap();
        let recent = JobName("hourly_started_30s_ago");
        let stale = JobName("hourly_started_2h_ago");
        let now = jiff::Timestamp::now();
        for (name, ago) in [(recent, 30), (stale, 2 * 3600)] {
            let started = now - jiff::SignedDuration::from_secs(ago);
            sqlx::query!(
                "INSERT INTO job_runs (job_name, leader_epoch, last_started_at) \
                 VALUES ($1, 7, timestamptz 'epoch' + $2::bigint * interval '1 microsecond')",
                name.0,
                ts_to_micros(started)
            )
            .execute(&pool)
            .await
            .unwrap();
        }
        let recent_runs = Arc::new(AtomicU32::new(0));
        let stale_runs = Arc::new(AtomicU32::new(0));
        let job = |name, runs: &Arc<AtomicU32>| -> Box<dyn DynJob> {
            Box::new(FencedJob {
                name,
                schedule: HOURLY,
                pool: pool.clone(),
                runs: Arc::clone(runs),
            })
        };
        let instance = start_instance_with(
            &db,
            Role::All,
            vec![job(recent, &recent_runs), job(stale, &stale_runs)],
        )
        .await;
        for _ in 0..250 {
            if stale_runs.load(Ordering::SeqCst) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
        instance.stop().await;

        assert_eq!(stale_runs.load(Ordering::SeqCst), 1);
        assert_eq!(recent_runs.load(Ordering::SeqCst), 0);
        let epochs = sqlx::query_scalar!(
            "SELECT leader_epoch FROM job_runs WHERE job_name = ANY($1) ORDER BY job_name",
            &[recent.0.to_owned(), stale.0.to_owned()][..]
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(epochs, vec![8, 8]);
        pool.close().await;
    })
    .await;
}

/// Business time a fixed offset away from the wall clock (the scheduler sleeps the real time
/// between business instants, so a slot a few hundred milliseconds ahead is reached quickly).
#[derive(Debug, Clone, Copy)]
struct OffsetClock(jiff::SignedDuration);

impl OffsetClock {
    /// A clock whose current time is `at` now.
    fn reading(at: jiff::Timestamp) -> OffsetClock {
        OffsetClock(jiff::Timestamp::now().duration_until(at))
    }
}

impl Clock for OffsetClock {
    fn now(&self) -> jiff::Timestamp {
        jiff::Timestamp::now().checked_add(self.0).unwrap()
    }
}

/// A `DailyAt` job recording the business time of each start.
struct DailyJob {
    name: JobName,
    clock: OffsetClock,
    starts: Arc<std::sync::Mutex<Vec<jiff::Timestamp>>>,
}

impl Job for DailyJob {
    fn name(&self) -> JobName {
        self.name
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(jiff::civil::time(0, 15, 0, 0))
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.starts.lock().unwrap().push(self.clock.now());
        Ok(())
    }
}

/// Runs a `DailyAt(00:15)` job named `name` on a fresh instance whose clock reads `now`, after
/// recording `last_started` as a previous leader's start; returns its starts after `watch`.
async fn daily_starts(
    db: &TestDb,
    name: &'static str,
    last_started: Option<jiff::Timestamp>,
    now: jiff::Timestamp,
    watch: Duration,
) -> Vec<jiff::Timestamp> {
    if let Some(started) = last_started {
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch, last_started_at) \
             VALUES ($1, 1, timestamptz 'epoch' + $2::bigint * interval '1 microsecond')",
            name,
            ts_to_micros(started)
        )
        .execute(&db.pool().await.unwrap())
        .await
        .unwrap();
    }
    let clock = OffsetClock::reading(now);
    let starts = Arc::new(std::sync::Mutex::new(Vec::new()));
    let job = DailyJob {
        name: JobName(name),
        clock,
        starts: Arc::clone(&starts),
    };
    let instance = start_instance_on(db, Role::All, vec![Box::new(job)], clock).await;
    tokio::time::sleep(watch).await;
    instance.stop().await;
    starts.lock().unwrap().clone()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn daily_job_runs_at_its_slot_across_leaders() {
    bounded(async {
        let db = TestDb::fresh("scheduler_daily_at").unwrap();
        let slot = jiff::Timestamp::now()
            .to_zoned(jiff::tz::TimeZone::UTC)
            .date()
            .at(0, 15, 0, 0)
            .to_zoned(jiff::tz::TimeZone::UTC)
            .unwrap()
            .timestamp();
        let ms = jiff::SignedDuration::from_millis;
        let hours = jiff::SignedDuration::from_hours;
        let before_slot = slot.checked_sub(ms(600)).unwrap();
        let watch = Duration::from_millis(2500);

        // No previous start: the first run waits for the slot; the next one is tomorrow.
        let first = daily_starts(&db, "daily_first", None, before_slot, watch).await;
        assert_eq!(first.len(), 1, "{first:?}");
        assert!(first[0] >= slot, "{first:?}");

        // A new leader after an off-slot start (yesterday 14:00) runs at the first slot after
        // it, not 24 h after it.
        let off_slot = slot.checked_sub(hours(10) + ms(15 * 60 * 1000)).unwrap();
        let resumed = daily_starts(&db, "daily_resumed", Some(off_slot), before_slot, watch).await;
        assert_eq!(resumed.len(), 1, "{resumed:?}");
        assert!(resumed[0] >= slot, "{resumed:?}");

        // A new leader after today's run waits for tomorrow.
        let done = daily_starts(
            &db,
            "daily_done",
            Some(slot.checked_add(ms(100)).unwrap()),
            slot.checked_add(ms(600)).unwrap(),
            Duration::from_millis(1500),
        )
        .await;
        assert!(done.is_empty(), "{done:?}");

        // A missed slot (the previous start was two days ago) runs at once.
        let missed = daily_starts(
            &db,
            "daily_missed",
            Some(slot.checked_sub(hours(48)).unwrap()),
            slot.checked_add(hours(3)).unwrap(),
            Duration::from_millis(1500),
        )
        .await;
        assert_eq!(missed.len(), 1, "{missed:?}");
    })
    .await;
}

/// Plays a newer leader in the database while it runs (moves `job_runs.leader_epoch` past its
/// own lease), so its run's bookkeeping is fenced. Odd runs succeed, even runs fail; each run
/// reports its lease epoch.
struct UsurpedJob {
    pool: PgPool,
    runs: AtomicU32,
    started: mpsc::UnboundedSender<LeaderEpoch>,
}

impl Job for UsurpedJob {
    fn name(&self) -> JobName {
        JobName("usurped_job")
    }

    fn schedule(&self) -> Schedule {
        EVERY_200MS
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let run = self.runs.fetch_add(1, Ordering::SeqCst) + 1;
        sqlx::query!(
            "UPDATE job_runs SET leader_epoch = leader_epoch + 1 WHERE job_name = $1",
            lease.job.0
        )
        .execute(&self.pool)
        .await
        .map_err(|e| JobError::Db(e.to_string()))?;
        self.started.send(lease.epoch).unwrap();
        if run % 2 == 1 {
            Ok(())
        } else {
            Err(JobError::Job(
                "failed after a newer leader appeared".to_owned(),
            ))
        }
    }
}

/// A run whose success or failure can no longer be recorded because a newer leader holds the
/// job is fenced: the instance gives the lease up and only a new election runs the job again,
/// under a higher epoch; nothing of the fenced runs is recorded.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fenced_bookkeeping_gives_the_lease_up() {
    bounded(async {
        let db = TestDb::fresh("scheduler_fenced_bookkeeping").unwrap();
        let pool = db.pool().await.unwrap();
        let (started_tx, mut started) = mpsc::unbounded_channel();
        let job = UsurpedJob {
            pool: pool.clone(),
            runs: AtomicU32::new(0),
            started: started_tx,
        };
        let instance = start_instance(&db, Role::All, job).await;
        let mut epochs = Vec::new();
        for _ in 0..3 {
            epochs.push(
                tokio::time::timeout(Duration::from_secs(5), started.recv())
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        instance.stop().await;
        assert!(epochs.windows(2).all(|w| w[0] < w[1]), "{epochs:?}");
        let row = sqlx::query!(
            "SELECT total_failures, \
             (extract(epoch from last_success_at) * 1000000)::bigint AS \"success_us?\" \
             FROM job_runs WHERE job_name = 'usurped_job'"
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(row.total_failures, 0);
        assert_eq!(row.success_us, None);
        pool.close().await;
    })
    .await;
}

/// A continuous job that succeeds, then fails, then succeeds; reports each start.
struct FlakyContinuousJob {
    runs: AtomicU32,
    started: mpsc::UnboundedSender<(u32, std::time::Instant)>,
}

impl Job for FlakyContinuousJob {
    fn name(&self) -> JobName {
        JobName("flaky_continuous_job")
    }

    fn schedule(&self) -> Schedule {
        Schedule::Continuous
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        let run = self.runs.fetch_add(1, Ordering::SeqCst) + 1;
        self.started.send((run, std::time::Instant::now())).unwrap();
        if run == 2 {
            Err(JobError::Job("transient".to_owned()))
        } else {
            Ok(())
        }
    }
}

/// A continuous job runs again as soon as a run ends well, and one election interval after a
/// failed run.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continuous_job_backs_off_only_after_a_failure() {
    bounded(async {
        let db = TestDb::fresh("scheduler_continuous_backoff").unwrap();
        let (started_tx, mut started) = mpsc::unbounded_channel();
        let job = FlakyContinuousJob {
            runs: AtomicU32::new(0),
            started: started_tx,
        };
        let instance = start_instance(&db, Role::All, job).await;
        let mut starts = Vec::new();
        for _ in 0..3 {
            starts.push(
                tokio::time::timeout(Duration::from_secs(5), started.recv())
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        instance.stop().await;
        assert_eq!(
            starts.iter().map(|(run, _)| *run).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        let after_failure = starts[2].1.duration_since(starts[1].1);
        assert!(after_failure >= ELECTION_INTERVAL, "{after_failure:?}");
    })
    .await;
}

/// Panics in its first run (a job defect); later runs succeed.
struct PanickingJob {
    runs: AtomicU32,
    started: mpsc::UnboundedSender<u32>,
}

impl Job for PanickingJob {
    fn name(&self) -> JobName {
        JobName("panicking_job")
    }

    fn schedule(&self) -> Schedule {
        HOURLY
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        let run = self.runs.fetch_add(1, Ordering::SeqCst) + 1;
        self.started.send(run).unwrap();
        assert!(run > 1, "a defect in the job's first run");
        Ok(())
    }
}

/// A job task that panics does not take the scheduler down: the slot keeps its lease and the
/// job runs again one election interval later (not a full period), and that run is recorded.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn panicking_job_is_retried_after_the_election_interval() {
    bounded(async {
        let db = TestDb::fresh("scheduler_panicking_job").unwrap();
        let pool = db.pool().await.unwrap();
        let (started_tx, mut started) = mpsc::unbounded_channel();
        let job = PanickingJob {
            runs: AtomicU32::new(0),
            started: started_tx,
        };
        let instance = start_instance(&db, Role::All, job).await;
        for expected in 1..=2 {
            let run = tokio::time::timeout(Duration::from_secs(5), started.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(run, expected);
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let success = sqlx::query_scalar!(
                "SELECT last_success_at IS NOT NULL AS \"done!\" FROM job_runs \
                 WHERE job_name = 'panicking_job'"
            )
            .fetch_one(&pool)
            .await
            .unwrap();
            if success {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the retry was not recorded"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        instance.stop().await;
        pool.close().await;
    })
    .await;
}
