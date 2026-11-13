//! Gauges read at scrape time (plan D1): a source reports the state of something outside the
//! process (the route health in Redis, say), so the value is the state now and not the last write.
//! Every source is polled under the scrape timeout; one that does not answer in time is absent from
//! that scrape and counted in `litellm_scrape_source_timeouts_total{source}`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use litellm_ports::telemetry::{GaugeSample, ScrapeSource};
use prometheus::{CounterVec, Opts, Registry};

pub(crate) struct ScrapeSources {
    timeout: Duration,
    registered: Mutex<Vec<(&'static str, Arc<dyn ScrapeSource>)>>,
    timeouts: CounterVec,
}

impl ScrapeSources {
    pub(crate) fn new(
        registry: &Registry,
        timeout: Duration,
    ) -> Result<ScrapeSources, prometheus::Error> {
        let timeouts = CounterVec::new(
            Opts::new(
                "litellm_scrape_source_timeouts_total",
                "Scrapes in which a gauge source did not answer within the scrape timeout.",
            ),
            &["source"],
        )?;
        registry.register(Box::new(timeouts.clone()))?;
        Ok(ScrapeSources {
            timeout,
            registered: Mutex::new(Vec::new()),
            timeouts,
        })
    }

    pub(crate) fn set_timeout(&mut self, timeout: Duration) {
        self.timeout = timeout;
    }

    pub(crate) fn register(&self, name: &'static str, source: Arc<dyn ScrapeSource>) {
        self.registered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((name, source));
    }

    /// The samples of every source that answered in time, polled concurrently.
    pub(crate) async fn collect(&self) -> Vec<GaugeSample> {
        let sources = self
            .registered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let polls = sources.iter().map(|(name, source)| self.poll(name, source));
        futures_util::future::join_all(polls)
            .await
            .into_iter()
            .flatten()
            .collect()
    }

    async fn poll(&self, name: &'static str, source: &Arc<dyn ScrapeSource>) -> Vec<GaugeSample> {
        match tokio::time::timeout(self.timeout, source.collect()).await {
            Ok(samples) => samples,
            Err(_) => {
                self.timeouts.with_label_values(&[name]).inc();
                tracing::warn!(source = name, "scrape_source_timeout");
                Vec::new()
            }
        }
    }
}

/// The samples in the Prometheus text exposition format, one `# TYPE` line per metric.
pub(crate) fn exposition(samples: &[GaugeSample]) -> String {
    let mut by_name: BTreeMap<&str, Vec<&GaugeSample>> = BTreeMap::new();
    for sample in samples {
        by_name.entry(sample.name).or_default().push(sample);
    }
    let mut text = String::new();
    for (name, series) in by_name {
        text += &format!("# TYPE {name} gauge\n");
        for sample in series {
            text += &format!(
                "{name}{} {}\n",
                label_set(&sample.labels),
                sample_value(sample.value)
            );
        }
    }
    text
}

fn label_set(labels: &[(&'static str, String)]) -> String {
    if labels.is_empty() {
        return String::new();
    }
    let pairs: Vec<String> = labels
        .iter()
        .map(|(name, value)| format!("{name}=\"{}\"", escape(value)))
        .collect();
    format!("{{{}}}", pairs.join(","))
}

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn sample_value(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_owned()
    } else if value == f64::INFINITY {
        "+Inf".to_owned()
    } else if value == f64::NEG_INFINITY {
        "-Inf".to_owned()
    } else {
        value.to_string()
    }
}
