//! The byte-bounded spend log queue, which keeps a long database outage from growing the proxy's
//! memory without bound. It ports `enqueue_spend_logs` and `dequeue_spend_logs`.

use std::{collections::VecDeque, sync::Mutex};

use crate::QueuedSpendLog;

#[derive(Debug, Default)]
struct State {
    rows: VecDeque<QueuedSpendLog>,
    bytes: usize,
}

/// The in-memory spend log queue, bounded by the bytes its rows dump to.
#[derive(Debug, Default)]
pub struct SpendLogQueue {
    state: Mutex<State>,
}

impl SpendLogQueue {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Adds `rows` at the head (a replay of rows the database refused) or the tail, then drops
    /// the oldest rows until the queue fits `max_bytes`, always keeping the newest row. A dropped
    /// row that carries a charge leaves its accounting-only row in its place, so the request is
    /// still charged. An accounting-only row is passed over rather than dropped: it cannot shrink,
    /// and dropping and re-keeping every one of them on each enqueue made a queue held over budget
    /// cost O(kept charges) per request. Returns how many rows were dropped.
    pub fn enqueue(&self, rows: Vec<QueuedSpendLog>, at_head: bool, max_bytes: usize) -> usize {
        let mut state = self.state();
        state.bytes += rows.iter().map(QueuedSpendLog::bytes).sum::<usize>();
        if at_head {
            for row in rows.into_iter().rev() {
                state.rows.push_front(row);
            }
        } else {
            state.rows.extend(rows);
        }
        let mut dropped = 0;
        let mut index = 0;
        while state.bytes > max_bytes && index + 1 < state.rows.len() {
            let oldest = &state.rows[index];
            if oldest.row().is_none() && oldest.charge().is_some() {
                index += 1;
                continue;
            }
            let freed = oldest.bytes();
            let charge = oldest.accounting_only();
            dropped += 1;
            state.bytes -= freed;
            match charge {
                Some(charge) => {
                    state.bytes += charge.bytes();
                    state.rows[index] = charge;
                    index += 1;
                }
                None => {
                    state.rows.remove(index);
                }
            }
        }
        drop(state);
        if dropped > 0 {
            tracing::error!(
                "Spend tracking - spend log queue is at its {} byte budget; dropped the {} oldest spend logs",
                max_bytes,
                dropped
            );
        }
        dropped
    }

    /// Takes up to `limit` rows off the head.
    pub fn dequeue(&self, limit: usize) -> Vec<QueuedSpendLog> {
        let mut state = self.state();
        let take = limit.min(state.rows.len());
        let popped: Vec<QueuedSpendLog> = state.rows.drain(..take).collect();
        state.bytes -= popped.iter().map(QueuedSpendLog::bytes).sum::<usize>();
        popped
    }

    pub(crate) fn dequeue_failed_pass(&self, pass: u64) -> Vec<QueuedSpendLog> {
        let mut state = self.state();
        let Some(start) = state
            .rows
            .iter()
            .position(|row| row.failed_pass == Some(pass))
        else {
            return Vec::new();
        };
        let count = state
            .rows
            .iter()
            .skip(start)
            .take_while(|row| row.failed_pass == Some(pass))
            .count();
        let popped: Vec<_> = state.rows.drain(start..start + count).collect();
        state.bytes -= popped.iter().map(QueuedSpendLog::bytes).sum::<usize>();
        popped
    }

    pub fn len(&self) -> usize {
        self.state().rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes(&self) -> usize {
        self.state().bytes
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::SpendLogQueue;
    use crate::{QueuedSpendLog, test_support::python_row};

    fn row(request_id: &str, charged: bool) -> QueuedSpendLog {
        let ledger = if charged {
            r#", "accounting_payload": {"spend": 1.0}"#
        } else {
            ""
        };
        QueuedSpendLog::from_python(&python_row(request_id, ledger)).expect("row is queued")
    }

    fn ids(rows: &[QueuedSpendLog]) -> Vec<(String, bool)> {
        rows.iter()
            .map(|row| (row.request_id().to_owned(), row.row().is_some()))
            .collect()
    }

    #[rstest]
    #[case::appends(false, ["old", "new"])]
    #[case::replays_at_head(true, ["new", "old"])]
    fn keeps_order_within_budget(#[case] at_head: bool, #[case] expected: [&str; 2]) {
        let queue = SpendLogQueue::default();
        queue.enqueue(vec![row("old", false)], false, usize::MAX);

        assert_eq!(
            queue.enqueue(vec![row("new", false)], at_head, usize::MAX),
            0
        );
        assert_eq!(
            ids(&queue.dequeue(10)),
            expected.map(|id| (id.to_owned(), true))
        );
        assert_eq!(queue.bytes(), 0);
    }

    #[rstest]
    #[case::drops_oldest_log_only(false, vec![("c", true)])]
    #[case::keeps_the_charge_of_a_dropped_row(true, vec![("a", false), ("c", true)])]
    fn past_the_budget_drops_the_oldest(
        #[case] charged: bool,
        #[case] expected: Vec<(&str, bool)>,
    ) {
        let queue = SpendLogQueue::default();
        let budget = row("c", false).bytes() + row("b", false).bytes() / 2;
        queue.enqueue(vec![row("a", charged), row("b", false)], false, usize::MAX);

        assert_eq!(queue.enqueue(vec![row("c", false)], false, budget), 2);
        let kept = queue.dequeue(10);
        assert_eq!(
            ids(&kept),
            expected
                .iter()
                .map(|(id, logged)| ((*id).to_owned(), *logged))
                .collect::<Vec<_>>()
        );
        assert_eq!(queue.bytes(), 0);
    }

    #[rstest]
    fn a_kept_charge_is_not_dropped_again() {
        let queue = SpendLogQueue::default();
        let budget = 3 * row("r00", true).bytes();
        let dropped: Vec<usize> = (0..12)
            .map(|i| queue.enqueue(vec![row(&format!("r{i:02}"), true)], false, budget))
            .collect();

        assert_eq!(&dropped[..3], &[0, 0, 0]);
        assert!(
            dropped[3..].iter().all(|&n| (1..=2).contains(&n)),
            "each enqueue past the budget drops one log, not every kept charge again: {dropped:?}"
        );
        let kept = queue.dequeue(100);
        assert_eq!(
            kept.iter().map(|row| row.request_id()).collect::<Vec<_>>(),
            (0..12).map(|i| format!("r{i:02}")).collect::<Vec<_>>()
        );
        assert_eq!(queue.bytes(), 0);
    }

    #[rstest]
    fn keeps_the_newest_row_whatever_it_costs() {
        let queue = SpendLogQueue::default();

        assert_eq!(queue.enqueue(vec![row("a", false)], false, 1), 0);
        assert_eq!(queue.len(), 1);
    }

    #[rstest]
    #[case::partial(1, 1, 1)]
    #[case::everything(5, 2, 0)]
    fn dequeues_the_oldest_rows(#[case] limit: usize, #[case] popped: usize, #[case] left: usize) {
        let queue = SpendLogQueue::default();
        queue.enqueue(vec![row("a", false), row("b", false)], false, usize::MAX);

        assert_eq!(queue.dequeue(limit).len(), popped);
        assert_eq!(queue.len(), left);
        assert_eq!(queue.bytes(), left * row("b", false).bytes());
    }
}
