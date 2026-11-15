//! The bounded thread pool CEL programs run on (§8.20.8). The interpreter cannot be
//! interrupted, so a call that outlives its hard deadline is abandoned: the caller gets an
//! error, the thread is marked runaway and replaced, and the late result is dropped. Runaway
//! threads count toward the cap of twice the pool size; at the cap the pool refuses new work.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use tokio::sync::oneshot;

const STACK_BYTES: usize = 16 * 1024 * 1024;
const MAX_QUEUED_PER_THREAD: usize = 64;
const DEFAULT_THREADS: usize = 4;

const QUEUED: u8 = 0;
const RUNNING: u8 = 1;
const DONE: u8 = 2;
const ABANDONED: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolConfig {
    pub threads: usize,
    pub soft_deadline: Duration,
    pub hard_deadline: Duration,
}

impl Default for PoolConfig {
    fn default() -> PoolConfig {
        let cpus = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        PoolConfig {
            threads: cpus.min(DEFAULT_THREADS),
            soft_deadline: Duration::from_millis(50),
            hard_deadline: Duration::from_secs(1),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PoolError {
    #[error("the evaluation pool is at its thread cap or queue limit")]
    Saturated,
    #[error("the evaluation outlived its hard deadline")]
    HardDeadline,
    #[error("the evaluation did not produce a result")]
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolStats {
    pub soft_deadline_exceeded: u64,
    pub hard_deadline_exceeded: u64,
    pub saturated: u64,
    pub panicked: u64,
    pub runaway_total: u64,
    pub live_threads: usize,
    pub runaway_threads: usize,
}

struct Job {
    ctl: Arc<AtomicU8>,
    work: Box<dyn FnOnce() + Send>,
}

struct State {
    queue: VecDeque<Job>,
    live: usize,
    runaway: usize,
    shutdown: bool,
}

struct Shared {
    threads: usize,
    soft_deadline: Duration,
    hard_deadline: Duration,
    state: Mutex<State>,
    wake: Condvar,
    soft: AtomicU64,
    hard: AtomicU64,
    saturated: AtomicU64,
    panicked: AtomicU64,
    runaway_total: AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn cap(&self) -> usize {
        self.threads.saturating_mul(2)
    }

    fn healthy(&self, state: &State) -> usize {
        state.live.saturating_sub(state.runaway)
    }

    fn top_up(self: &Arc<Self>, state: &mut State) {
        while self.healthy(state) < self.threads && state.live < self.cap() {
            let shared = Arc::clone(self);
            let spawned = thread::Builder::new()
                .name("cel-eval".to_owned())
                .stack_size(STACK_BYTES)
                .spawn(move || worker(&shared));
            if let Err(error) = spawned {
                tracing::error!(%error, "cel evaluation thread could not be started");
                return;
            }
            state.live += 1;
        }
    }

    fn abandon(self: &Arc<Self>, ctl: &AtomicU8) {
        let mut state = self.lock();
        loop {
            match ctl.load(Ordering::Acquire) {
                QUEUED => {
                    if ctl
                        .compare_exchange(QUEUED, ABANDONED, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        return;
                    }
                }
                RUNNING => {
                    if ctl
                        .compare_exchange(RUNNING, ABANDONED, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        state.runaway += 1;
                        self.runaway_total.fetch_add(1, Ordering::Relaxed);
                        self.top_up(&mut state);
                        tracing::warn!(
                            live = state.live,
                            runaway = state.runaway,
                            "cel evaluation thread marked runaway and replaced"
                        );
                        return;
                    }
                }
                _ => return,
            }
        }
    }
}

fn next_job(shared: &Shared) -> Option<Job> {
    let mut state = shared.lock();
    loop {
        if state.shutdown {
            state.live = state.live.saturating_sub(1);
            return None;
        }
        if let Some(job) = state.queue.pop_front() {
            return Some(job);
        }
        state = shared
            .wake
            .wait(state)
            .unwrap_or_else(PoisonError::into_inner);
    }
}

fn worker(shared: &Arc<Shared>) {
    while let Some(job) = next_job(shared) {
        if job
            .ctl
            .compare_exchange(QUEUED, RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            continue;
        }
        (job.work)();
        if job
            .ctl
            .compare_exchange(RUNNING, DONE, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            let mut state = shared.lock();
            state.runaway = state.runaway.saturating_sub(1);
            state.live = state.live.saturating_sub(1);
            shared.top_up(&mut state);
            return;
        }
    }
}

struct AbandonOnDrop<'a> {
    shared: &'a Arc<Shared>,
    ctl: Arc<AtomicU8>,
    armed: bool,
}

impl Drop for AbandonOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.shared.abandon(&self.ctl);
        }
    }
}

pub struct EvalPool {
    shared: Arc<Shared>,
}

impl EvalPool {
    pub fn new(cfg: PoolConfig) -> EvalPool {
        EvalPool {
            shared: Arc::new(Shared {
                threads: cfg.threads.max(1),
                soft_deadline: cfg.soft_deadline,
                hard_deadline: cfg.hard_deadline,
                state: Mutex::new(State {
                    queue: VecDeque::new(),
                    live: 0,
                    runaway: 0,
                    shutdown: false,
                }),
                wake: Condvar::new(),
                soft: AtomicU64::new(0),
                hard: AtomicU64::new(0),
                saturated: AtomicU64::new(0),
                panicked: AtomicU64::new(0),
                runaway_total: AtomicU64::new(0),
            }),
        }
    }

    pub fn stats(&self) -> PoolStats {
        let (live_threads, runaway_threads) = {
            let state = self.shared.lock();
            (state.live, state.runaway)
        };
        PoolStats {
            soft_deadline_exceeded: self.shared.soft.load(Ordering::Relaxed),
            hard_deadline_exceeded: self.shared.hard.load(Ordering::Relaxed),
            saturated: self.shared.saturated.load(Ordering::Relaxed),
            panicked: self.shared.panicked.load(Ordering::Relaxed),
            runaway_total: self.shared.runaway_total.load(Ordering::Relaxed),
            live_threads,
            runaway_threads,
        }
    }

    fn admit(&self, job: Job) -> Result<(), PoolError> {
        let mut state = self.shared.lock();
        self.shared.top_up(&mut state);
        let refused = state.live >= self.shared.cap()
            || self.shared.healthy(&state) == 0
            || state.queue.len() >= self.shared.threads.saturating_mul(MAX_QUEUED_PER_THREAD);
        if refused {
            self.shared.saturated.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                live = state.live,
                runaway = state.runaway,
                queued = state.queue.len(),
                "cel evaluation pool refused work"
            );
            return Err(PoolError::Saturated);
        }
        state.queue.push_back(job);
        drop(state);
        self.shared.wake.notify_one();
        Ok(())
    }

    pub async fn run<T, F>(&self, work: F) -> Result<T, PoolError>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        self.run_within(self.shared.hard_deadline, work).await
    }

    pub async fn run_within<T, F>(&self, hard_deadline: Duration, work: F) -> Result<T, PoolError>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let started = Instant::now();
        let (tx, rx) = oneshot::channel();
        let ctl = Arc::new(AtomicU8::new(QUEUED));
        let job = Job {
            ctl: Arc::clone(&ctl),
            work: Box::new(move || {
                let result = catch_unwind(AssertUnwindSafe(work));
                if tx.send(result).is_err() {
                    tracing::debug!("cel evaluation finished after its caller gave up");
                }
            }),
        };
        self.admit(job)?;
        let mut guard = AbandonOnDrop {
            shared: &self.shared,
            ctl,
            armed: true,
        };
        let received = tokio::time::timeout(hard_deadline, rx).await;
        guard.armed = received.is_err();
        let elapsed = started.elapsed();
        if elapsed > self.shared.soft_deadline {
            self.shared.soft.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
                "cel evaluation exceeded its soft deadline"
            );
        }
        match received {
            Err(_) => {
                self.shared.hard.fetch_add(1, Ordering::Relaxed);
                tracing::warn!("cel evaluation exceeded its hard deadline and was discarded");
                Err(PoolError::HardDeadline)
            }
            Ok(Err(_)) => Err(PoolError::Failed),
            Ok(Ok(Err(_))) => {
                self.shared.panicked.fetch_add(1, Ordering::Relaxed);
                tracing::error!("cel evaluation panicked");
                Err(PoolError::Failed)
            }
            Ok(Ok(Ok(value))) => Ok(value),
        }
    }
}

impl Drop for EvalPool {
    fn drop(&mut self) {
        self.shared.lock().shutdown = true;
        self.shared.wake.notify_all();
    }
}
