//! The bounded queue between the request path and the writer (design §8.26.3). `try_record`
//! never waits: a full queue drops the record and counts it.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::request_log::{RequestLogRecord, RollupAccumulator};
use litellm_ports::request_log::{
    BodyPayload, DropReason, Queued, RecordSource, RequestLogMetrics, RequestLogSink,
};
use tokio::sync::mpsc;

/// Default capacity of the queue.
pub const DEFAULT_CAPACITY: usize = 50_000;

pub struct RequestLogQueue;

impl RequestLogQueue {
    /// A queue of `capacity` records (at least one); the sink end is cloned into the request
    /// path, the receiver end belongs to the writer. `rollups` is counted by the sink before the
    /// queue is tried, so a full queue never makes a count inexact.
    pub fn channel(
        capacity: usize,
        metrics: Arc<dyn RequestLogMetrics>,
        rollups: Arc<RollupAccumulator>,
    ) -> (QueueSink, QueueReceiver) {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        (
            QueueSink {
                tx,
                metrics: Arc::clone(&metrics),
                rollups,
            },
            QueueReceiver { rx, metrics },
        )
    }
}

#[derive(Clone)]
pub struct QueueSink {
    tx: mpsc::Sender<Queued>,
    metrics: Arc<dyn RequestLogMetrics>,
    rollups: Arc<RollupAccumulator>,
}

impl RequestLogSink for QueueSink {
    fn try_record(&self, record: RequestLogRecord, body: Option<BodyPayload>) {
        self.rollups.add(&record);
        if record.sample_weight == 0 {
            // Sampled away or over the failed-authentication detail limit: only the count remains.
            return;
        }
        match self.tx.try_send(Queued { record, body }) {
            Ok(()) => self
                .metrics
                .queue_depth(self.tx.max_capacity() - self.tx.capacity()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.metrics.dropped(DropReason::QueueFull, 1);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.metrics.dropped(DropReason::Shutdown, 1);
            }
        }
    }

    fn stream_body_over_bound(&self) {
        self.metrics.stream_body_over_bound();
    }
}

pub struct QueueReceiver {
    rx: mpsc::Receiver<Queued>,
    metrics: Arc<dyn RequestLogMetrics>,
}

impl RecordSource for QueueReceiver {
    fn recv(&mut self) -> BoxFuture<'_, Option<Queued>> {
        Box::pin(async move {
            let next = self.rx.recv().await;
            self.metrics.queue_depth(self.rx.len());
            next
        })
    }

    fn try_recv(&mut self) -> Option<Queued> {
        let next = self.rx.try_recv().ok();
        self.metrics.queue_depth(self.rx.len());
        next
    }

    fn len(&self) -> usize {
        self.rx.len()
    }
}

/// Reports the log's counters through the service metrics (`litellm_request_log_*`).
pub struct ServiceLogMetrics(pub Arc<dyn litellm_ports::telemetry::ServiceMetrics>);

impl RequestLogMetrics for ServiceLogMetrics {
    fn dropped(&self, reason: DropReason, records: u64) {
        self.0.request_log_dropped(reason.name(), records);
    }

    fn written(&self, rows: u64) {
        self.0.request_log_written(rows);
    }

    fn queue_depth(&self, _depth: usize) {}

    fn stream_body_over_bound(&self) {
        self.0.request_log_stream_body_over_bound();
    }
}
