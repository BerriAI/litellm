//! The adaptive router's accumulator and flusher (design §8.24.4). The store here only records
//! what it is given and can be told to fail once: the SQL itself (commutative add, cap) is
//! covered on real PostgreSQL by `infra_postgres::adaptive`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use litellm_app::router::smart::adaptive::{AdaptiveAccumulator, AdaptiveFlusher, MAX_PENDING};
use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::adaptive::request_type::RequestType;
use litellm_domain::smart_routing::adaptive::signals::Signals;
use litellm_ports::adaptive::{
    AdaptiveStore, AdaptiveStoreError, CellDelta, FlushReport, SessionTotals, SessionWrite,
    StoredCell,
};
use ulid::Ulid;

#[derive(Default)]
struct Inner {
    fail_next: AtomicBool,
    flushed: Mutex<Vec<CellDelta>>,
}

#[derive(Clone, Default)]
struct Recording(Arc<Inner>);

impl AdaptiveStore for Recording {
    async fn flush_cells(&self, deltas: &[CellDelta]) -> Result<FlushReport, AdaptiveStoreError> {
        if self.0.fail_next.swap(false, Ordering::SeqCst) {
            return Err(AdaptiveStoreError::Db("down".to_owned()));
        }
        self.0
            .flushed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(deltas.iter().cloned());
        Ok(FlushReport {
            applied: deltas.len() as u64,
            ..FlushReport::default()
        })
    }

    async fn cells(&self, _: RouterProfileId) -> Result<Vec<StoredCell>, AdaptiveStoreError> {
        Ok(Vec::new())
    }

    async fn session_totals(
        &self,
        _: RouterProfileId,
    ) -> Result<Vec<SessionTotals>, AdaptiveStoreError> {
        Ok(Vec::new())
    }

    async fn record_session(&self, _: &SessionWrite) -> Result<bool, AdaptiveStoreError> {
        Ok(false)
    }
}

fn profile() -> RouterProfileId {
    RouterProfileId::new(Ulid::new())
}

fn signal(satisfaction: u32, misalignment: u32, loop_calls: u32, exhaustion: u32) -> Signals {
    Signals {
        satisfaction,
        misalignment,
        loop_calls,
        exhaustion,
        ..Signals::default()
    }
}

#[test]
fn only_signals_that_teach_quality_are_recorded() {
    let acc = AdaptiveAccumulator::default();
    let id = profile();
    acc.record(id, RequestType::Writing, "fast", &Signals::default());
    acc.record(id, RequestType::Writing, "fast", &signal(0, 0, 0, 1));
    assert_eq!(
        acc.counters().pending,
        0,
        "no signal and exhaustion teach nothing"
    );
    acc.record(id, RequestType::Writing, "fast", &signal(1, 0, 0, 0));
    acc.record(id, RequestType::Writing, "fast", &signal(0, 1, 0, 0));
    acc.record(id, RequestType::Writing, "fast", &signal(0, 0, 1, 0));
    assert_eq!(acc.counters().pending, 3);
}

#[tokio::test]
async fn a_flush_hands_over_the_updates_in_order_with_their_increments() {
    let acc = Arc::new(AdaptiveAccumulator::default());
    let store = Recording::default();
    let id = profile();
    acc.record(id, RequestType::Writing, "fast", &signal(1, 0, 0, 0));
    acc.record(id, RequestType::Writing, "fast", &signal(0, 0, 1, 0));
    AdaptiveFlusher::new(Arc::clone(&acc), store.clone())
        .flush_once()
        .await;
    let flushed = store
        .0
        .flushed
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    assert_eq!((flushed[0].alpha, flushed[0].beta), (1.0, 0.0));
    assert_eq!(
        (flushed[1].alpha, flushed[1].beta),
        (0.0, 0.5),
        "a loop is half a failure"
    );
    assert_eq!(acc.counters().pending, 0);
    assert_eq!(acc.counters().flushed, 2);
}

#[tokio::test]
async fn a_failed_flush_keeps_its_updates_ahead_of_newer_ones() {
    let acc = Arc::new(AdaptiveAccumulator::default());
    let store = Recording::default();
    let id = profile();
    acc.record(id, RequestType::Writing, "old", &signal(1, 0, 0, 0));
    store.0.fail_next.store(true, Ordering::SeqCst);
    let flusher = AdaptiveFlusher::new(Arc::clone(&acc), store.clone());
    flusher.flush_once().await;
    assert_eq!(acc.counters().failed_flushes, 1);
    assert_eq!(acc.counters().pending, 1, "the update is kept");
    acc.record(id, RequestType::Writing, "new", &signal(1, 0, 0, 0));
    flusher.flush_once().await;
    let flushed = store
        .0
        .flushed
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let order: Vec<&str> = flushed.iter().map(|d| d.model.as_str()).collect();
    assert_eq!(order, ["old", "new"]);
}

#[test]
fn updates_beyond_the_pending_bound_are_dropped_and_counted() {
    let acc = AdaptiveAccumulator::default();
    let id = profile();
    for _ in 0..MAX_PENDING + 3 {
        acc.record(id, RequestType::General, "fast", &signal(1, 0, 0, 0));
    }
    let counters = acc.counters();
    assert_eq!(counters.pending, MAX_PENDING as u64);
    assert_eq!(counters.dropped_pending_full, 3);
}
