//! Elects, runs and fences background jobs (design §8.16).
//!
//! One loop owns every job slot. A slot whose job this role runs is elected every
//! `election_interval` while not led; a led slot runs when due, each run in its own task under a
//! cancellation token. Losing the lock session voids every lease and cancels every running job at
//! once; a fenced run gives its lease up so that the next election round can start a new epoch.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobLock, JobRunRepo, LeaderLease};
use litellm_ports::ops::Role;
use litellm_ports::telemetry::JobRunStats;
use tokio::sync::watch;
use tokio::task::{Id, JoinSet};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use super::metrics::{JobMetricsSource, LeaderBoard};
use super::{DynJob, Schedule, align_daily};

/// Runs registered jobs on this instance while it leads them.
pub struct JobScheduler<L: JobLock, R: JobRunRepo, C: Clock> {
    lock: L,
    runs: Arc<R>,
    clock: C,
    role: Role,
    election_interval: Duration,
    jobs: Vec<Arc<dyn DynJob>>,
    leaders: LeaderBoard,
}

/// How one run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunOutcome {
    Succeeded,
    Failed,
    Fenced,
    Cancelled,
}

struct Slot {
    job: Arc<dyn DynJob>,
    lease: Option<LeaderLease>,
    /// Token of the run in flight, if any.
    running: Option<CancellationToken>,
    next_due: Option<Timestamp>,
}

impl Slot {
    /// Drops the lease (its session is gone) and cancels the run in flight.
    fn void(&mut self) {
        self.lease = None;
        self.next_due = None;
        if let Some(token) = &self.running {
            token.cancel();
        }
    }
}

type Finished = (usize, LeaderLease, RunOutcome);

struct Runs {
    tasks: JoinSet<Finished>,
    slots_by_task: HashMap<Id, usize>,
}

impl<L: JobLock, R: JobRunRepo + 'static, C: Clock> JobScheduler<L, R, C> {
    /// `election_interval` is how often unled jobs try to win their lock (5 s in production).
    pub fn new(lock: L, runs: R, clock: C, role: Role, election_interval: Duration) -> Self {
        JobScheduler {
            lock,
            runs: Arc::new(runs),
            clock,
            role,
            election_interval,
            jobs: Vec::new(),
            leaders: LeaderBoard::default(),
        }
    }

    pub fn register(&mut self, job: Box<dyn DynJob>) {
        self.jobs.push(Arc::from(job));
    }

    /// The gauges of every job registered so far, whichever role runs it. Call it after the last
    /// `register`: a job registered later has no series.
    pub fn metrics_source(&self, stats: Arc<dyn JobRunStats>) -> JobMetricsSource {
        JobMetricsSource::new(
            self.jobs.iter().map(|job| job.name()).collect(),
            self.leaders.clone(),
            stats,
        )
    }

    /// Runs until `shutdown`; then cancels running jobs, waits for them and releases every lock.
    pub async fn run(self, shutdown: CancellationToken) {
        let leaders = self.leaders.clone();
        let mut slots = self.slots();
        let mut lost = self.lock.lost();
        lost.mark_unchanged();
        let mut lock_open = true;
        let mut election = tokio::time::interval(self.election_interval);
        election.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut runs = Runs {
            tasks: JoinSet::new(),
            slots_by_task: HashMap::new(),
        };
        loop {
            leaders.publish(
                slots
                    .iter()
                    .filter(|slot| slot.lease.is_some())
                    .map(|slot| slot.job.name()),
            );
            self.start_due(&mut slots, &mut runs);
            let wake = self.next_wake(&slots);
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                changed = lost.changed(), if lock_open => {
                    if changed.is_err() {
                        lock_open = false;
                    }
                    if changed.is_err() || *lost.borrow_and_update() {
                        tracing::warn!("job lock lost; cancelling every led job");
                        slots.iter_mut().for_each(Slot::void);
                    }
                }
                Some(done) = runs.tasks.join_next_with_id(), if !runs.tasks.is_empty() => {
                    self.finish(&mut slots, &mut runs, done).await;
                }
                _ = election.tick() => self.elect(&mut slots, &mut lost).await,
                () = tokio::time::sleep(wake.unwrap_or_default()), if wake.is_some() => {}
            }
        }
        self.stop(slots, runs).await;
        leaders.publish(std::iter::empty());
    }

    fn slots(&self) -> Vec<Slot> {
        self.jobs
            .iter()
            .filter(|job| {
                let runs_here = !job.admin_only() || self.role.runs_admin_jobs();
                if !runs_here {
                    tracing::info!(job = %job.name(), role = self.role.name(), "job not run by this role");
                }
                runs_here
            })
            .map(|job| Slot {
                job: Arc::clone(job),
                lease: None,
                running: None,
                next_due: None,
            })
            .collect()
    }

    /// One election round over the unled, idle slots.
    async fn elect(&self, slots: &mut [Slot], lost: &mut watch::Receiver<bool>) {
        let now = self.clock.now();
        let mut session_changed_at = None;
        for (idx, slot) in slots.iter_mut().enumerate() {
            if slot.lease.is_some() || slot.running.is_some() {
                continue;
            }
            let name = slot.job.name();
            match self.lock.try_acquire(name).await {
                Ok(Some(lease)) => {
                    // The last start recorded by any leader keeps the period across failovers and rollouts.
                    // `last_started` is the database's `now()` while `now` is this instance's
                    // clock, so clock skew between the two shifts the first due time of a newly
                    // elected leader by the skew; later periods use the instance clock only.
                    // Instances are expected to be clock-synchronised (skew far below the
                    // shortest period); a skew beyond one period advances or delays one run.
                    slot.next_due = Some(match (slot.job.schedule(), lease.last_started) {
                        (Schedule::Every(period), Some(started)) => after(started, period),
                        (Schedule::DailyAt(at), Some(started)) => {
                            after(started, align_daily(started, at))
                        }
                        (Schedule::DailyAt(at), None) => after(now, align_daily(now, at)),
                        _ => now,
                    });
                    slot.lease = Some(lease);
                }
                Ok(None) => {}
                Err(error) => tracing::warn!(job = %name, %error, "job election failed"),
            }
            // A session change during this acquire voids the leases taken before it.
            if lost.has_changed().unwrap_or(true) {
                session_changed_at = Some(idx);
                break;
            }
        }
        let Some(changed_idx) = session_changed_at else {
            return;
        };
        let lost_now = *lost.borrow_and_update();
        tracing::warn!(lost = lost_now, "job lock session changed during election");
        for (idx, slot) in slots.iter_mut().enumerate() {
            // Unless the session is lost again, the lease just taken is on the new session.
            if lost_now || idx != changed_idx {
                slot.void();
            }
        }
    }

    /// Starts every led, idle slot whose run is due.
    fn start_due(&self, slots: &mut [Slot], runs: &mut Runs) {
        let now = self.clock.now();
        for (idx, slot) in slots.iter_mut().enumerate() {
            let Some(lease) = slot.lease else { continue };
            if slot.running.is_some() || slot.next_due.is_none_or(|due| due > now) {
                continue;
            }
            let token = CancellationToken::new();
            let execution = execute(
                Arc::clone(&slot.job),
                Arc::clone(&self.runs),
                lease,
                token.clone(),
            );
            let handle = runs
                .tasks
                .spawn(async move { (idx, lease, execution.await) });
            runs.slots_by_task.insert(handle.id(), idx);
            slot.running = Some(token);
            slot.next_due = match slot.job.schedule() {
                Schedule::Every(period) => Some(after(now, period)),
                Schedule::DailyAt(at) => Some(after(now, align_daily(now, at))),
                Schedule::Continuous => None,
            };
        }
    }

    async fn finish(
        &self,
        slots: &mut [Slot],
        runs: &mut Runs,
        done: Result<(Id, Finished), tokio::task::JoinError>,
    ) {
        let (idx, lease, outcome) = match done {
            Ok((id, finished)) => {
                runs.slots_by_task.remove(&id);
                finished
            }
            Err(error) => {
                tracing::error!(%error, "job task failed");
                if let Some(slot) = runs
                    .slots_by_task
                    .remove(&error.id())
                    .and_then(|idx| slots.get_mut(idx))
                {
                    slot.running = None;
                    slot.next_due = slot
                        .lease
                        .map(|_| after(self.clock.now(), self.election_interval));
                }
                return;
            }
        };
        let Some(slot) = slots.get_mut(idx) else {
            return;
        };
        slot.running = None;
        if slot.lease != Some(lease) {
            // The lease was voided while this run was cancelled.
            return;
        }
        let now = self.clock.now();
        match (outcome, slot.job.schedule()) {
            (RunOutcome::Fenced, _) => {
                tracing::warn!(job = %lease.job, epoch = %lease.epoch, "job fenced by a newer leader; giving the lease up");
                slot.void();
                if let Err(error) = self.lock.release(&lease).await {
                    tracing::warn!(job = %lease.job, %error, "cannot release a fenced job lock");
                }
            }
            (RunOutcome::Succeeded | RunOutcome::Cancelled, Schedule::Continuous) => {
                slot.next_due = Some(now);
            }
            (RunOutcome::Failed, Schedule::Continuous) => {
                slot.next_due = Some(after(now, self.election_interval));
            }
            (_, Schedule::Every(_) | Schedule::DailyAt(_)) => {}
        }
    }

    /// Time until the next led, idle slot is due; `None` when nothing is pending.
    fn next_wake(&self, slots: &[Slot]) -> Option<Duration> {
        let now = self.clock.now();
        slots
            .iter()
            .filter(|slot| slot.lease.is_some() && slot.running.is_none())
            .filter_map(|slot| slot.next_due)
            .min()
            .map(|due| Duration::try_from(due.duration_since(now)).unwrap_or(Duration::ZERO))
    }

    async fn stop(self, mut slots: Vec<Slot>, mut runs: Runs) {
        for slot in &slots {
            if let Some(token) = &slot.running {
                token.cancel();
            }
        }
        while let Some(done) = runs.tasks.join_next().await {
            if let Err(error) = done {
                tracing::error!(%error, "job task failed during shutdown");
            }
        }
        for slot in &mut slots {
            if let Some(lease) = slot.lease.take()
                && let Err(error) = self.lock.release(&lease).await
            {
                tracing::warn!(job = %lease.job, %error, "cannot release a job lock on shutdown");
            }
        }
    }
}

/// One run: fenced bookkeeping around the job body; `token` cancels all of it.
async fn execute<R: JobRunRepo>(
    job: Arc<dyn DynJob>,
    runs: Arc<R>,
    lease: LeaderLease,
    token: CancellationToken,
) -> RunOutcome {
    let body = async {
        if let Err(error) = runs.record_start(&lease).await {
            return bookkeeping_failed(&lease, &error, "start");
        }
        match job.run_once(&lease).await {
            Ok(()) => match runs.record_success(&lease).await {
                Ok(()) => RunOutcome::Succeeded,
                Err(error) => bookkeeping_failed(&lease, &error, "success"),
            },
            Err(JobError::Fenced { .. }) => RunOutcome::Fenced,
            Err(error) => {
                tracing::warn!(job = %lease.job, %error, "job run failed");
                match runs.record_failure(&lease, &error.to_string()).await {
                    Ok(()) => RunOutcome::Failed,
                    Err(JobError::Fenced { .. }) => RunOutcome::Fenced,
                    Err(record) => {
                        tracing::warn!(job = %lease.job, error = %record, "cannot record a job failure");
                        RunOutcome::Failed
                    }
                }
            }
        }
    };
    tokio::select! {
        biased;
        () = token.cancelled() => RunOutcome::Cancelled,
        outcome = body => outcome,
    }
}

fn bookkeeping_failed(lease: &LeaderLease, error: &JobError, what: &str) -> RunOutcome {
    match error {
        JobError::Fenced { .. } => RunOutcome::Fenced,
        _ => {
            tracing::warn!(job = %lease.job, %error, what, "cannot record a job run");
            RunOutcome::Failed
        }
    }
}

/// `t + d`, saturating at the largest timestamp.
fn after(t: Timestamp, d: Duration) -> Timestamp {
    SignedDuration::try_from(d)
        .ok()
        .and_then(|d| t.checked_add(d).ok())
        .unwrap_or(Timestamp::MAX)
}
