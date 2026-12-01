//! The jobs `proxy_startup_event` schedules every `PROXY_BATCH_WRITE_AT` seconds, such as
//! `update_gateway_requests_job`: a pass that runs on a fixed interval in the background and one
//! last time on shutdown, so what it buffers is written before the process exits.

use std::{future::Future, pin::Pin, sync::Arc, time::Duration};

use litellm_config::{Environment, GeneralSettings};
use parking_lot::Mutex;
use rand::Rng;
use tokio::{sync::watch, task::JoinHandle};

/// `PROXY_BATCH_WRITE_AT`'s default.
const DEFAULT_BATCH_WRITE_SECONDS: u64 = 10;
/// `_BATCH_WRITE_JITTER_MAX_SECONDS`.
const MAX_JITTER_SECONDS: u64 = 5;

type Pass = Arc<dyn Fn() -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

/// A pass run every `interval` on the current runtime until [`PeriodicJob::close`].
pub struct PeriodicJob {
    pass: Pass,
    stop: watch::Sender<bool>,
    job: Mutex<Option<JoinHandle<()>>>,
}

impl PeriodicJob {
    /// Starts running `pass` every `interval`, the first one an interval from now.
    pub fn start<F, Fut>(interval: Duration, pass: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let pass: Pass = Arc::new(move || Box::pin(pass()));
        let (stop, mut stopped) = watch::channel(false);
        let job = litellm_call_scope::spawn_detached({
            let pass = pass.clone();
            async move {
                loop {
                    tokio::select! {
                        () = tokio::time::sleep(interval) => pass().await,
                        _ = stopped.changed() => return,
                    }
                }
            }
        });
        Self {
            pass,
            stop,
            job: Mutex::new(Some(job)),
        }
    }

    /// `_flush_request_accumulators` on shutdown: stops the schedule, waits out a pass already
    /// running, then runs one last pass.
    pub async fn close(&self) {
        let _ = self.stop.send(true);
        let job = self.job.lock().take();
        if let Some(job) = job {
            let _ = job.await;
        }
        (self.pass)().await;
    }
}

/// `proxy_batch_write_at`, which `general_settings.proxy_batch_write_at` sets over
/// `PROXY_BATCH_WRITE_AT`. Python reads both once at startup, so a reloaded config keeps the
/// interval boot read. A configured value that is not [`schedulable`] refuses native, so it
/// falls back here.
pub(crate) fn batch_write_at(settings: &GeneralSettings, environment: &Environment) -> Duration {
    settings
        .proxy_batch_write_at
        .flatten()
        .and_then(schedulable)
        .unwrap_or_else(|| {
            Duration::from_secs(
                environment
                    .proxy_batch_write_at
                    .unwrap_or(DEFAULT_BATCH_WRITE_SECONDS),
            )
        })
}

/// A configured `proxy_batch_write_at` as the interval APScheduler runs, or `None` for a negative
/// or non-finite value, which it cannot schedule.
pub(crate) fn schedulable(seconds: f64) -> Option<Duration> {
    Duration::try_from_secs_f64(seconds).ok()
}

/// `proxy_batch_write_at + random.randint(0, 5)`, the jitter picked once per job.
pub fn batch_write_interval(batch_write_at: Duration) -> Duration {
    interval(
        batch_write_at,
        rand::thread_rng().gen_range(0..=MAX_JITTER_SECONDS),
    )
}

/// `batch_write_at` plus `jitter_seconds`, and a second when that is zero, as APScheduler runs a
/// zero interval every second.
pub(crate) fn interval(batch_write_at: Duration, jitter_seconds: u64) -> Duration {
    let interval = batch_write_at.saturating_add(Duration::from_secs(jitter_seconds));
    if interval.is_zero() {
        Duration::from_secs(1)
    } else {
        interval
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rstest::rstest;

    use super::*;

    fn settings(proxy_batch_write_at: Option<Option<f64>>) -> GeneralSettings {
        GeneralSettings {
            proxy_batch_write_at,
            ..GeneralSettings::default()
        }
    }

    #[rstest]
    #[case::default(None, None, 10.0)]
    #[case::from_the_variable(None, Some(30), 30.0)]
    #[case::from_the_config(Some(Some(5.0)), None, 5.0)]
    #[case::the_config_over_the_variable(Some(Some(5.0)), Some(30), 5.0)]
    #[case::fractional(Some(Some(0.5)), Some(30), 0.5)]
    #[case::zero(Some(Some(0.0)), Some(30), 0.0)]
    #[case::null_falls_back(Some(None), Some(30), 30.0)]
    #[case::negative_falls_back(Some(Some(-1.0)), Some(30), 30.0)]
    fn the_batch_write_interval_is_the_config_over_the_variable(
        #[case] configured: Option<Option<f64>>,
        #[case] variable: Option<u64>,
        #[case] expected_seconds: f64,
    ) {
        let environment = Environment {
            proxy_batch_write_at: variable,
            ..Environment::default()
        };

        assert_eq!(
            batch_write_at(&settings(configured), &environment),
            Duration::from_secs_f64(expected_seconds)
        );
    }

    #[rstest]
    #[case::configured(30.0, 0, 30.0)]
    #[case::jittered(10.0, 5, 15.0)]
    #[case::fractional(0.5, 0, 0.5)]
    #[case::zero(0.0, 0, 1.0)]
    #[case::zero_jittered(0.0, 3, 3.0)]
    fn the_interval_is_the_batch_write_interval_plus_jitter(
        #[case] batch_write_at: f64,
        #[case] jitter_seconds: u64,
        #[case] expected_seconds: f64,
    ) {
        assert_eq!(
            interval(Duration::from_secs_f64(batch_write_at), jitter_seconds),
            Duration::from_secs_f64(expected_seconds)
        );
    }

    #[rstest]
    #[case::whole(60.0, true)]
    #[case::fractional(60.5, true)]
    #[case::zero(0.0, true)]
    #[case::negative(-1.0, false)]
    #[case::infinite(f64::INFINITY, false)]
    #[case::not_a_number(f64::NAN, false)]
    fn only_a_value_apscheduler_can_schedule_is_schedulable(
        #[case] seconds: f64,
        #[case] expected: bool,
    ) {
        assert_eq!(schedulable(seconds).is_some(), expected);
    }

    fn counting(passes: &Arc<AtomicUsize>) -> impl Fn() -> std::future::Ready<()> + use<> {
        let passes = passes.clone();
        move || {
            passes.fetch_add(1, Ordering::SeqCst);
            std::future::ready(())
        }
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn a_pass_runs_every_interval_and_once_more_on_close() {
        let passes = Arc::new(AtomicUsize::new(0));
        let job = PeriodicJob::start(Duration::from_secs(10), counting(&passes));

        tokio::time::sleep(Duration::from_secs(25)).await;
        let scheduled = passes.load(Ordering::SeqCst);
        job.close().await;

        assert_eq!((scheduled, passes.load(Ordering::SeqCst)), (2, 3));
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn close_waits_out_a_running_pass_before_the_last_one() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let job = PeriodicJob::start(Duration::from_secs(1), {
            let order = order.clone();
            move || {
                let order = order.clone();
                async move {
                    order.lock().push("started");
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    order.lock().push("finished");
                }
            }
        });

        tokio::time::sleep(Duration::from_millis(1500)).await;
        job.close().await;

        assert_eq!(
            *order.lock(),
            ["started", "finished", "started", "finished"]
        );
    }
}
