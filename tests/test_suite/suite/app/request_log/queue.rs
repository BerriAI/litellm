use std::sync::Arc;
use std::sync::atomic::Ordering;

use litellm_app::request_log::RequestLogQueue;
use litellm_domain::request_log::{Outcome, RollupAccumulator};
use litellm_ports::request_log::{RecordSource, RequestLogSink};

use super::{CountingMetrics, record};

#[test]
fn queue_full_drops_and_counts_without_blocking() {
    let metrics = Arc::new(CountingMetrics::default());
    let rollups = Arc::new(RollupAccumulator::new());
    let (sink, mut rx) = RequestLogQueue::channel(2, metrics.clone(), rollups.clone());
    // Called from a plain thread with no runtime: it must return at once whatever the state.
    for _ in 0..5 {
        sink.try_record(record(Outcome::Success, 200), None);
    }
    assert_eq!(rx.len(), 2);
    assert_eq!(metrics.queue_full.load(Ordering::SeqCst), 3);
    // The tally counted every record, the dropped ones too.
    let drained = rollups.drain();
    let total: i64 = drained.requests.iter().map(|(_, c)| c.requests).sum();
    assert_eq!(total, 5);
    assert!(rx.try_recv().is_some());
}

#[tokio::test]
async fn order_is_preserved_per_producer_and_metrics_track_depth() {
    let metrics = Arc::new(CountingMetrics::default());
    let (sink, mut rx) =
        RequestLogQueue::channel(10, metrics.clone(), Arc::new(RollupAccumulator::new()));
    let sent: Vec<_> = (0..4)
        .map(|_| {
            let r = record(Outcome::Success, 200);
            let id = r.request_id;
            sink.try_record(r, None);
            id
        })
        .collect();
    let mut got = Vec::new();
    while let Some(queued) = rx.try_recv() {
        got.push(queued.record.request_id);
    }
    assert_eq!(got, sent);
    let depths = metrics.depths.lock().expect("depths").clone();
    assert_eq!(depths.iter().copied().max(), Some(4));
    assert_eq!(depths.last().copied(), Some(0));
}

#[test]
fn a_record_with_zero_weight_only_counts() {
    let metrics = Arc::new(CountingMetrics::default());
    let rollups = Arc::new(RollupAccumulator::new());
    let (sink, rx) = RequestLogQueue::channel(10, metrics, rollups.clone());
    let mut r = record(Outcome::RejectedAuth, 401);
    r.sample_weight = 0;
    sink.try_record(r, None);
    assert!(rx.is_empty());
    let drained = rollups.drain();
    assert_eq!(drained.requests.len(), 1);
    let (key, counts) = &drained.requests[0];
    assert_eq!(
        (counts.requests, counts.errors, counts.sampled_logs),
        (1, 1, 0)
    );
    assert_eq!(key.http_status, 401);
}

#[test]
fn a_stream_body_over_the_bound_is_counted_through_the_queue_sink() {
    let metrics = Arc::new(CountingMetrics::default());
    let (sink, _rx) =
        RequestLogQueue::channel(2, metrics.clone(), Arc::new(RollupAccumulator::new()));
    sink.stream_body_over_bound();
    sink.stream_body_over_bound();
    assert_eq!(metrics.over_bound.load(Ordering::SeqCst), 2);
}
