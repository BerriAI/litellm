//! Job leader election over session advisory locks with `leader_epoch` fencing (design §8.16,
//! ADR-020, plan D21).
//!
//! Every job lock of one instance lives on a single direct session (`postgres.listen_url`, never
//! a transaction pooler) named `litellm_jobs_<instance ulid>`. An actor task owns that session:
//! it serializes lock commands, notices a dropped session as soon as the socket closes, and
//! probes it with `SELECT 1` every five seconds. Losing the session releases every lock it held,
//! so `lost` turns `true` and every lease obtained on it is void.
//!
//! Winning a lock starts a new epoch (`job_runs.leader_epoch + 1`) in a jobs-pool transaction.
//! Business transactions begin with [`fence`], which holds the job row `FOR SHARE` until they
//! end: an election's `UPDATE` therefore waits for every in-flight fenced transaction, and once a
//! new epoch is committed no transaction fenced with an older epoch can commit.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::InstanceId;
use litellm_ports::jobs::{JobError, JobLock, JobName, JobRunRepo, LeaderEpoch, LeaderLease};
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};
use sqlx::postgres::{PgConnectOptions, PgListener, PgPoolOptions};
use sqlx::{PgConnection, PgPool};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio::time::{Instant, Interval, MissedTickBehavior};

use crate::ids::{to_uuid, ts_from_micros};
use crate::pool_auth::PgCredential;
use crate::pools::PgPools;

/// Period of the `SELECT 1` probe on the lock session; a probe slower than this counts as lost.
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);

/// Longest wait for a lock session's pool to close.
const SESSION_CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

/// Queued lock commands; callers wait when the actor is busy.
const COMMAND_QUEUE: usize = 16;

/// Advisory lock key of a job: the first 8 bytes of `sha256("litellm-job:" + job)` read as a
/// big-endian `i64`.
pub fn job_lock_key(job: &str) -> i64 {
    let digest = Sha256::digest(format!("litellm-job:{job}").as_bytes());
    let mut prefix = [0u8; 8];
    for (dst, src) in prefix.iter_mut().zip(digest.iter()) {
        *dst = *src;
    }
    i64::from_be_bytes(prefix)
}

/// Checks, as the first statement of a business transaction, that `lease` is still the job's
/// current epoch. The row stays locked `FOR SHARE` until the transaction ends, which makes a
/// concurrent election wait. On `Fenced` the caller must roll back. `conn` must be inside a
/// transaction: in autocommit mode the share lock ends with the statement and fences nothing.
pub async fn fence(conn: &mut PgConnection, lease: &LeaderLease) -> Result<(), JobError> {
    let current = sqlx::query_scalar!(
        "SELECT leader_epoch FROM job_runs WHERE job_name = $1 FOR SHARE",
        lease.job.0
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    let current = match current {
        Some(raw) => epoch_from_db(raw)?,
        None => LeaderEpoch(0),
    };
    if current == lease.epoch {
        Ok(())
    } else {
        Err(JobError::Fenced {
            mine: lease.epoch,
            current,
        })
    }
}

/// The lock session of one instance; clones share it. Call [`PgJobLock::close`] to end it.
#[derive(Debug, Clone)]
pub struct PgJobLock {
    shared: Arc<Shared>,
}

#[derive(Debug)]
struct Shared {
    instance: InstanceId,
    application_name: String,
    jobs: PgPool,
    /// `lock_timeout` of an election transaction.
    election_timeout: Duration,
    commands: mpsc::Sender<Command>,
    lost: watch::Receiver<bool>,
    actor: Mutex<Option<JoinHandle<()>>>,
}

impl PgJobLock {
    /// Opens the lock session on the direct `listen_url`; elections run on the jobs pool and
    /// give up after waiting `election_timeout` (the scheduler's election interval) for in-flight
    /// fenced transactions, so a frozen former leader cannot block an election forever.
    pub async fn connect(
        listen_url: &SecretValue,
        instance: InstanceId,
        pools: &PgPools,
        election_timeout: Duration,
    ) -> Result<PgJobLock, JobError> {
        let application_name = format!(
            "litellm_jobs_{}",
            instance.ulid().to_string().to_lowercase()
        );
        let options = PgConnectOptions::from_str(listen_url.expose())
            .map_err(db)?
            .application_name(&application_name);
        let credential = pools.credential().clone();
        let session = Session::open(&credential.options(options.clone()).await.map_err(db)?)
            .await
            .map_err(db)?;
        let (lost_tx, lost_rx) = watch::channel(false);
        let (commands, inbox) = mpsc::channel(COMMAND_QUEUE);
        let actor = Actor {
            options,
            credential,
            application_name: application_name.clone(),
            session: Some(session),
            lost: lost_tx,
            inbox,
        };
        let handle = tokio::spawn(actor.run());
        Ok(PgJobLock {
            shared: Arc::new(Shared {
                instance,
                application_name,
                jobs: pools.jobs().clone(),
                election_timeout,
                commands,
                lost: lost_rx,
                actor: Mutex::new(Some(handle)),
            }),
        })
    }

    /// `application_name` of the lock session: `litellm_jobs_<instance ulid, lowercase>`.
    pub fn application_name(&self) -> &str {
        &self.shared.application_name
    }

    /// Ends the lock session (releasing every lock) and waits for it to close; `lost` turns
    /// `true`. Later calls to `try_acquire` fail with `LockLost`.
    pub async fn close(&self) {
        let handle = self
            .shared
            .actor
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let (reply, closed) = oneshot::channel();
        if self
            .shared
            .commands
            .send(Command::Close { reply })
            .await
            .is_ok()
            && closed.await.is_err()
        {
            tracing::warn!(
                application_name = %self.shared.application_name,
                "job lock actor stopped before confirming close"
            );
        }
        if let Some(handle) = handle
            && let Err(error) = handle.await
        {
            tracing::error!(%error, "job lock actor failed");
        }
    }

    async fn request<T>(
        &self,
        command: impl FnOnce(oneshot::Sender<Result<T, JobError>>) -> Command,
    ) -> Result<T, JobError> {
        let (reply, response) = oneshot::channel();
        self.shared
            .commands
            .send(command(reply))
            .await
            .map_err(|_| JobError::LockLost)?;
        response.await.map_err(|_| JobError::LockLost)?
    }

    async fn unlock(&self, key: i64, epoch: Option<LeaderEpoch>) -> Result<(), JobError> {
        self.request(|reply| Command::Unlock { key, epoch, reply })
            .await
    }
}

impl JobLock for PgJobLock {
    async fn try_acquire(&self, job: JobName) -> Result<Option<LeaderLease>, JobError> {
        let key = job_lock_key(job.0);
        if !self.request(|reply| Command::Lock { key, reply }).await? {
            return Ok(None);
        }
        let (epoch, last_started) = match elect(
            &self.shared.jobs,
            job,
            self.shared.instance,
            self.shared.election_timeout,
        )
        .await
        {
            Ok(elected) => elected,
            Err(error) => {
                if let Err(unlock) = self.unlock(key, None).await {
                    tracing::warn!(%job, error = %unlock, "cannot release a lock after a failed election");
                }
                return Err(error);
            }
        };
        self.request(|reply| Command::Bind { key, epoch, reply })
            .await?;
        tracing::info!(%job, %epoch, instance = %self.shared.instance, "elected job leader");
        Ok(Some(LeaderLease {
            job,
            epoch,
            instance: self.shared.instance,
            last_started,
        }))
    }

    async fn release(&self, lease: &LeaderLease) -> Result<(), JobError> {
        self.unlock(job_lock_key(lease.job.0), Some(lease.epoch))
            .await
    }

    fn lost(&self) -> watch::Receiver<bool> {
        self.shared.lost.clone()
    }
}

/// Starts a new epoch for `job` led by `instance` and reads the job's last start. Waits at most
/// `lock_timeout` for in-flight fenced transactions; on timeout the transaction rolls back and
/// the epoch is unchanged.
async fn elect(
    pool: &PgPool,
    job: JobName,
    instance: InstanceId,
    lock_timeout: Duration,
) -> Result<(LeaderEpoch, Option<Timestamp>), JobError> {
    // `0` would mean "wait forever" to PostgreSQL.
    let lock_timeout = format!("{}ms", lock_timeout.as_millis().max(1));
    let mut tx = pool.begin().await.map_err(db)?;
    sqlx::query_scalar!(
        "SELECT set_config('lock_timeout', $1, true) AS \"lock_timeout!\"",
        lock_timeout
    )
    .fetch_one(&mut *tx)
    .await
    .map_err(db)?;
    sqlx::query!(
        "INSERT INTO job_runs (job_name) VALUES ($1) ON CONFLICT DO NOTHING",
        job.0
    )
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    let row = sqlx::query!(
        "UPDATE job_runs SET leader_epoch = leader_epoch + 1, leader_instance_id = $2, \
         elected_at = now() WHERE job_name = $1 RETURNING leader_epoch, \
         (extract(epoch from last_started_at) * 1000000)::bigint AS \"last_started_us?\"",
        job.0,
        to_uuid(instance.ulid())
    )
    .fetch_one(&mut *tx)
    .await
    .map_err(db)?;
    tx.commit().await.map_err(db)?;
    let last_started = row
        .last_started_us
        .map(ts_from_micros)
        .transpose()
        .map_err(db)?;
    Ok((epoch_from_db(row.leader_epoch)?, last_started))
}

enum Command {
    /// `pg_try_advisory_lock`; opens a new session first when the previous one was lost.
    Lock {
        key: i64,
        reply: oneshot::Sender<Result<bool, JobError>>,
    },
    /// Attaches the election's epoch to a lock this session holds.
    Bind {
        key: i64,
        epoch: LeaderEpoch,
        reply: oneshot::Sender<Result<(), JobError>>,
    },
    /// Unlocks `key` when this session holds it under exactly `epoch` (`None`: unbound).
    Unlock {
        key: i64,
        epoch: Option<LeaderEpoch>,
        reply: oneshot::Sender<Result<(), JobError>>,
    },
    Close {
        reply: oneshot::Sender<()>,
    },
}

/// One lock session. `PgListener` is used for its passive read: with no `LISTEN` issued, the only
/// thing `try_recv` can observe is the session ending.
struct Session {
    pool: PgPool,
    /// Backend pid, for logs.
    pid: i32,
    listener: PgListener,
    held: HashMap<i64, Option<LeaderEpoch>>,
    heartbeat: Interval,
}

impl Session {
    async fn open(options: &PgConnectOptions) -> Result<Session, sqlx::Error> {
        let pool = PgPoolOptions::new()
            .max_connections(1)
            .min_connections(0)
            .connect_lazy_with(options.clone());
        let mut listener = match PgListener::connect_with(&pool).await {
            Ok(listener) => listener,
            Err(error) => {
                pool.close().await;
                return Err(error);
            }
        };
        // A dropped session must surface as lost, never be replaced behind our back.
        listener.eager_reconnect(false);
        let pid = match sqlx::query_scalar!("SELECT pg_backend_pid() AS \"pid!\"")
            .fetch_one(&mut listener)
            .await
        {
            Ok(pid) => pid,
            Err(error) => {
                drop(listener);
                pool.close().await;
                return Err(error);
            }
        };
        let mut heartbeat =
            tokio::time::interval_at(Instant::now() + HEARTBEAT_INTERVAL, HEARTBEAT_INTERVAL);
        heartbeat.set_missed_tick_behavior(MissedTickBehavior::Delay);
        Ok(Session {
            pool,
            listener,
            pid,
            held: HashMap::new(),
            heartbeat,
        })
    }

    /// Drops the connection (ending the backend and its locks) and waits for the pool to close.
    async fn close(self, application_name: &str) {
        drop(self.listener);
        if tokio::time::timeout(SESSION_CLOSE_TIMEOUT, self.pool.close())
            .await
            .is_err()
        {
            tracing::warn!(
                application_name,
                pid = self.pid,
                "job lock session did not close in time"
            );
        }
    }
}

enum Event {
    Command(Option<Command>),
    /// A notification, impossible without `LISTEN`; carries its channel for the log.
    Ignored(String),
    Ended(Result<(), sqlx::Error>),
    Heartbeat,
}

struct Actor {
    options: PgConnectOptions,
    /// How a reopened session authenticates (an RDS IAM token is issued anew for each).
    credential: PgCredential,
    application_name: String,
    session: Option<Session>,
    lost: watch::Sender<bool>,
    inbox: mpsc::Receiver<Command>,
}

impl Actor {
    async fn run(mut self) {
        loop {
            let event = match self.session.as_mut() {
                Some(session) => tokio::select! {
                    command = self.inbox.recv() => Event::Command(command),
                    ended = session.listener.try_recv() => match ended {
                        Ok(Some(notification)) => Event::Ignored(notification.channel().to_owned()),
                        Ok(None) => Event::Ended(Ok(())),
                        Err(error) => Event::Ended(Err(error)),
                    },
                    _ = session.heartbeat.tick() => Event::Heartbeat,
                },
                None => Event::Command(self.inbox.recv().await),
            };
            match event {
                Event::Command(Some(command)) => {
                    if !self.handle(command).await {
                        return;
                    }
                }
                Event::Ignored(channel) => {
                    tracing::debug!(channel, "ignoring a notification on the job lock session");
                }
                Event::Command(None) => {
                    self.shutdown().await;
                    return;
                }
                Event::Ended(Ok(())) => self.lose("connection closed").await,
                Event::Ended(Err(error)) => self.lose(&error.to_string()).await,
                Event::Heartbeat => self.heartbeat().await,
            }
        }
    }

    /// Handles one command; `false` once the session is closed for good.
    async fn handle(&mut self, command: Command) -> bool {
        match command {
            Command::Lock { key, reply } => {
                let result = self.lock(key).await;
                // The requester gave up (cancelled): do not keep a lock nobody knows about.
                if let Err(Ok(true)) = reply.send(result) {
                    self.unlock(key, None).await;
                }
            }
            Command::Bind { key, epoch, reply } => {
                let result = self.bind(key, epoch);
                if reply.send(result).is_err() {
                    tracing::debug!(key, "job lock bind requester went away");
                }
            }
            Command::Unlock { key, epoch, reply } => {
                self.unlock(key, epoch).await;
                if reply.send(Ok(())).is_err() {
                    tracing::debug!(key, "job lock release requester went away");
                }
            }
            Command::Close { reply } => {
                self.shutdown().await;
                if reply.send(()).is_err() {
                    tracing::debug!("job lock close requester went away");
                }
                return false;
            }
        }
        true
    }

    async fn lock(&mut self, key: i64) -> Result<bool, JobError> {
        if self.session.is_none() {
            let options = self
                .credential
                .options(self.options.clone())
                .await
                .map_err(db)?;
            let session = Session::open(&options).await.map_err(db)?;
            self.session = Some(session);
            self.lost.send_replace(false);
            tracing::info!(application_name = %self.application_name, "job lock session reopened");
        }
        let Some(session) = self.session.as_mut() else {
            return Err(JobError::LockLost);
        };
        if session.held.contains_key(&key) {
            return Err(JobError::Db(format!(
                "job lock {key} is already held by this session"
            )));
        }
        let locked = sqlx::query_scalar!("SELECT pg_try_advisory_lock($1) AS \"locked!\"", key)
            .fetch_one(&mut session.listener)
            .await;
        match locked {
            Ok(true) => {
                session.held.insert(key, None);
                Ok(true)
            }
            Ok(false) => Ok(false),
            Err(error) => {
                self.lose(&error.to_string()).await;
                Err(JobError::LockLost)
            }
        }
    }

    fn bind(&mut self, key: i64, epoch: LeaderEpoch) -> Result<(), JobError> {
        match self
            .session
            .as_mut()
            .and_then(|session| session.held.get_mut(&key))
        {
            Some(slot @ None) => {
                *slot = Some(epoch);
                Ok(())
            }
            _ => Err(JobError::LockLost),
        }
    }

    /// Unlocks `key` if this session holds it under `epoch`; otherwise the lock is already gone
    /// (or belongs to a newer election) and nothing happens.
    async fn unlock(&mut self, key: i64, epoch: Option<LeaderEpoch>) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if session.held.get(&key) != Some(&epoch) {
            return;
        }
        let unlocked = sqlx::query_scalar!("SELECT pg_advisory_unlock($1) AS \"unlocked!\"", key)
            .fetch_one(&mut session.listener)
            .await;
        match unlocked {
            Ok(true) => {
                session.held.remove(&key);
            }
            Ok(false) => {
                session.held.remove(&key);
                tracing::warn!(key, "job lock was not held by its session");
            }
            // The session is gone, and its locks with it.
            Err(error) => self.lose(&error.to_string()).await,
        }
    }

    async fn heartbeat(&mut self) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        let probe = tokio::time::timeout(
            HEARTBEAT_INTERVAL,
            sqlx::query_scalar!("SELECT 1 AS \"one!\"").fetch_one(&mut session.listener),
        )
        .await;
        match probe {
            Ok(Ok(_)) => {}
            Ok(Err(error)) => self.lose(&error.to_string()).await,
            Err(_) => self.lose("heartbeat timed out").await,
        }
    }

    /// Marks every lease void first, so schedulers cancel at once, then discards the session.
    async fn lose(&mut self, reason: &str) {
        self.lost.send_replace(true);
        tracing::warn!(application_name = %self.application_name, reason, "job lock session lost");
        if let Some(session) = self.session.take() {
            session.close(&self.application_name).await;
        }
    }

    async fn shutdown(&mut self) {
        if let Some(session) = self.session.take() {
            session.close(&self.application_name).await;
        }
        self.lost.send_replace(true);
    }
}

/// `job_runs` bookkeeping on the jobs pool; every write is fenced.
#[derive(Debug, Clone)]
pub struct PgJobRunRepo {
    pool: PgPool,
}

impl PgJobRunRepo {
    pub fn new(pools: &PgPools) -> PgJobRunRepo {
        PgJobRunRepo {
            pool: pools.jobs().clone(),
        }
    }
}

impl JobRunRepo for PgJobRunRepo {
    async fn record_start(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        sqlx::query!(
            "UPDATE job_runs SET last_started_at = now() WHERE job_name = $1",
            lease.job.0
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn record_success(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        sqlx::query!(
            "UPDATE job_runs SET last_success_at = now(), consecutive_failures = 0 \
             WHERE job_name = $1",
            lease.job.0
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn record_failure(&self, lease: &LeaderLease, error: &str) -> Result<(), JobError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        sqlx::query!(
            "UPDATE job_runs SET last_error = $2, consecutive_failures = consecutive_failures + 1, \
             total_failures = total_failures + 1 WHERE job_name = $1",
            lease.job.0,
            error
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }
}

fn epoch_from_db(raw: i64) -> Result<LeaderEpoch, JobError> {
    u64::try_from(raw)
        .map(LeaderEpoch)
        .map_err(|_| JobError::Db(format!("negative leader_epoch {raw}")))
}

fn db(error: impl std::fmt::Display) -> JobError {
    JobError::Db(error.to_string())
}
