//! The bounded hand-off from the request path to the platform exporters (OTLP, Sentry). The
//! request path only ever calls `offer`, which never blocks and never grows the queue: when the
//! queue is full the item is dropped and counted, so a slow or dead collector cannot slow a
//! request down or use unbounded memory.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_ports::telemetry::{GaugeSample, ScrapeSource};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Counters of one exporter. They are written by the request path (`dropped`) and by the
/// delivery task (`sent`, `failed`).
#[derive(Debug)]
pub struct ExportStats {
    exporter: &'static str,
    dropped: AtomicU64,
    sent: AtomicU64,
    failed: AtomicU64,
}

impl ExportStats {
    pub fn new(exporter: &'static str) -> Arc<ExportStats> {
        Arc::new(ExportStats {
            exporter,
            dropped: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            failed: AtomicU64::new(0),
        })
    }

    /// Items discarded because the queue was full.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Items delivered to the collector.
    pub fn sent(&self) -> u64 {
        self.sent.load(Ordering::Relaxed)
    }

    /// Items lost because the collector refused or did not answer.
    pub fn failed(&self) -> u64 {
        self.failed.load(Ordering::Relaxed)
    }

    pub(crate) fn record_sent(&self, items: usize) {
        self.sent.fetch_add(items as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_failed(&self, items: usize) {
        self.failed.fetch_add(items as u64, Ordering::Relaxed);
    }
}

/// The producing end of a bounded queue; cheap to clone.
pub struct ExportQueue<T> {
    sender: mpsc::Sender<T>,
    stats: Arc<ExportStats>,
}

impl<T> Clone for ExportQueue<T> {
    fn clone(&self) -> Self {
        ExportQueue {
            sender: self.sender.clone(),
            stats: Arc::clone(&self.stats),
        }
    }
}

impl<T> ExportQueue<T> {
    /// Queues `item` unless the queue is full or closed, in which case it is counted as dropped.
    pub fn offer(&self, item: T) {
        if self.sender.try_send(item).is_err() {
            self.stats.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn stats(&self) -> &Arc<ExportStats> {
        &self.stats
    }
}

/// A queue of at most `capacity` items and the receiving end for the delivery task.
pub fn bounded<T>(stats: Arc<ExportStats>, capacity: usize) -> (ExportQueue<T>, mpsc::Receiver<T>) {
    let (sender, receiver) = mpsc::channel(capacity.max(1));
    (ExportQueue { sender, stats }, receiver)
}

/// Takes items from `receiver` in batches of at most `batch`, and hands each batch to `deliver`
/// when it is full or `interval` after its first item. A cancelled `stop` flushes what is
/// queued once and ends the loop.
pub(crate) async fn deliver_batches<T, F, Fut>(
    mut receiver: mpsc::Receiver<T>,
    batch: usize,
    interval: Duration,
    stop: CancellationToken,
    deliver: F,
) where
    F: Fn(Vec<T>) -> Fut,
    Fut: Future<Output = ()>,
{
    let mut pending: Vec<T> = Vec::with_capacity(batch);
    loop {
        let flush_at = tokio::time::sleep(interval);
        tokio::pin!(flush_at);
        loop {
            tokio::select! {
                next = receiver.recv() => match next {
                    Some(item) => {
                        pending.push(item);
                        if pending.len() >= batch {
                            break;
                        }
                    }
                    None => {
                        flush(&mut pending, &deliver).await;
                        return;
                    }
                },
                () = &mut flush_at => break,
                () = stop.cancelled() => {
                    while let Ok(item) = receiver.try_recv() {
                        pending.push(item);
                    }
                    flush(&mut pending, &deliver).await;
                    return;
                }
            }
        }
        flush(&mut pending, &deliver).await;
    }
}

async fn flush<T, F, Fut>(pending: &mut Vec<T>, deliver: &F)
where
    F: Fn(Vec<T>) -> Fut,
    Fut: Future<Output = ()>,
{
    if !pending.is_empty() {
        deliver(std::mem::take(pending)).await;
    }
}

/// `litellm_platform_export_{dropped,sent,failed}_total{exporter}` of the configured exporters.
pub struct ExportSource {
    exporters: Vec<Arc<ExportStats>>,
}

impl ExportSource {
    pub fn new(exporters: Vec<Arc<ExportStats>>) -> ExportSource {
        ExportSource { exporters }
    }
}

impl ScrapeSource for ExportSource {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async move {
            self.exporters
                .iter()
                .flat_map(|stats| {
                    let sample = |name: &'static str, value: u64| GaugeSample {
                        name,
                        labels: vec![("exporter", stats.exporter.to_owned())],
                        value: value as f64,
                    };
                    [
                        sample("litellm_platform_export_dropped_total", stats.dropped()),
                        sample("litellm_platform_export_sent_total", stats.sent()),
                        sample("litellm_platform_export_failed_total", stats.failed()),
                    ]
                })
                .collect()
        })
    }
}
