//! Gauges of the background jobs (design §8.9): the last success, the failure count and whether
//! this instance leads the job. The `job` label is a [`JobName`] of the scheduler's registry, so
//! the label set is the set of registered jobs and nothing a tenant or a database row can add to.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_ports::jobs::JobName;
use litellm_ports::telemetry::{GaugeSample, JobRunStat, JobRunStats, ScrapeSource};
use rust_decimal::prelude::ToPrimitive;

/// The jobs this instance holds the lease of, published by the scheduler loop.
#[derive(Clone, Default)]
pub(crate) struct LeaderBoard {
    led: Arc<Mutex<BTreeSet<JobName>>>,
}

impl LeaderBoard {
    pub(crate) fn publish(&self, led: impl Iterator<Item = JobName>) {
        *self.led.lock().unwrap_or_else(PoisonError::into_inner) = led.collect();
    }

    fn led(&self) -> BTreeSet<JobName> {
        self.led
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// `litellm_job_last_success_timestamp_seconds`, `litellm_job_failures_total` and
/// `litellm_job_leader` of every registered job. A job that never succeeded reports `0`. When
/// `job_runs` cannot be read the first two are left out of that scrape and the leadership, which
/// is local, is still reported.
pub struct JobMetricsSource {
    jobs: Vec<JobName>,
    leaders: LeaderBoard,
    stats: Arc<dyn JobRunStats>,
}

impl JobMetricsSource {
    pub(crate) fn new(
        jobs: Vec<JobName>,
        leaders: LeaderBoard,
        stats: Arc<dyn JobRunStats>,
    ) -> JobMetricsSource {
        JobMetricsSource {
            jobs,
            leaders,
            stats,
        }
    }
}

fn sample(name: &'static str, job: JobName, value: f64) -> GaugeSample {
    GaugeSample {
        name,
        labels: vec![("job", job.0.to_owned())],
        value,
    }
}

fn job_samples(
    job: JobName,
    led: &BTreeSet<JobName>,
    runs: Option<&[JobRunStat]>,
) -> Vec<GaugeSample> {
    let leader = if led.contains(&job) { 1.0 } else { 0.0 };
    let mut samples = vec![sample("litellm_job_leader", job, leader)];
    if let Some(runs) = runs {
        let row = runs.iter().find(|row| row.job == job.0);
        samples.push(sample(
            "litellm_job_last_success_timestamp_seconds",
            job,
            row.and_then(|row| row.last_success_epoch_seconds)
                .unwrap_or(0.0),
        ));
        samples.push(sample(
            "litellm_job_failures_total",
            job,
            row.map_or(0.0, |row| row.total_failures.to_f64().unwrap_or(f64::MAX)),
        ));
    }
    samples
}

impl ScrapeSource for JobMetricsSource {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async move {
            let led = self.leaders.led();
            let runs = match self.stats.runs().await {
                Ok(runs) => Some(runs),
                Err(error) => {
                    tracing::warn!(%error, "job_runs_scrape_failed");
                    None
                }
            };
            self.jobs
                .iter()
                .flat_map(|job| job_samples(*job, &led, runs.as_deref()))
                .collect()
        })
    }
}
